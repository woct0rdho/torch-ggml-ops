"""Single-source-of-truth catalogs for workloads, HIP specs, and fastest kernels.

Every category maintains one authoritative catalog of its fastest kernel per
problem shape:
- `mmq:hip`:       `tools/configs/catalog_mmq_hip.json`
- `mmb:hip`:       `tools/configs/catalog_mmb_hip.json`
- `mmq:ggtensile`: `tools/ggtensile/configs/mmq_*_catalog.json`

Build specifications for all HIP kernels (`mmq:hip` and `mmb:hip`) live in
`tools/configs/hip_kernels.json`. Model-family workloads live in
`tools/configs/workloads.json`.

Public MMQ selection keeps the policy that `mmq:ggtensile` wins over `mmq:hip`
when both catalogs cover an exact key. Direct callers (tests and benchmarks)
can resolve and launch any category orthogonally via `select_kernel(...)`.
"""

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self, get_args, get_type_hints

from tools.hip_wrapper_codegen import (
    DenseBackwardConfig,
    ForwardConfig,
    ForwardKind,
    GroupedBackwardConfig,
    KernelConfig,
    MmbConfig,
    SplitKReduceConfig,
)
from tools.launch_plan import (
    ROW_TASK_SETUP_SYMBOL,
    SPLIT_K_REDUCE_SYMBOL,
    LaunchPlan,
    plan_for_ggtensile_instance,
    plan_for_hip_config,
)
from tools.quant_formats import QuantType, quant_format, quant_type_id
from tools.schema import (
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Category,
    Operation,
    ProblemKey,
    ProblemType,
)
from torch_ggml_ops._contract import row_task_capacity

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
GGTENSILE_CONFIG_DIR = Path(__file__).resolve().parent / "ggtensile" / "configs"

WORKLOADS_PATH = CONFIG_DIR / "workloads.json"
HIP_KERNELS_PATH = CONFIG_DIR / "hip_kernels.json"
MMQ_HIP_CATALOG_PATH = CONFIG_DIR / "catalog_mmq_hip.json"
MMB_HIP_CATALOG_PATH = CONFIG_DIR / "catalog_mmb_hip.json"

# Adapter boundary between canonical Operation and GGTensile's internal KernelFamily.
_GGT_FAMILY_TO_OPERATION: Mapping[str, Operation] = MappingProxyType(
    {
        "OrdinaryForward": Operation.DENSE_FWD,
        "OrdinaryBackward": Operation.DENSE_BWD,
        "GroupedForward": Operation.GROUPED_FWD,
        "GroupedBackward": Operation.GROUPED_BWD,
        "GroupedForwardPair": Operation.GROUPED_PAIR_FWD,
        "GroupedBackwardPair": Operation.GROUPED_PAIR_BWD,
        "FixedGroupedForward": Operation.BATCHED_FWD,
        "FixedGroupedBackward": Operation.BATCHED_BWD,
    }
)


def operation_from_ggtensile(family_name: str) -> Operation:
    op = _GGT_FAMILY_TO_OPERATION.get(family_name)
    if op is None:
        raise ValueError(f"unknown GGTensile kernel family {family_name!r}")
    return op


@dataclass(frozen=True)
class WorkloadEntry:
    problem_type: ProblemType
    quant_type: str
    out_features: int
    in_features: int
    families: tuple[str, ...]
    groups: int = 1
    experts: int = 0
    rows: tuple[int, ...] = ()

    @property
    def shape_key(self) -> tuple[ProblemType, str, int, int]:
        return (self.problem_type, self.quant_type, self.out_features, self.in_features)


@lru_cache(maxsize=1)
def workloads() -> Mapping[tuple[ProblemType, str, int, int], WorkloadEntry]:
    payload = json.loads(WORKLOADS_PATH.read_text(encoding="utf-8"))
    table: dict[tuple[ProblemType, str, int, int], WorkloadEntry] = {}
    for ptype in ProblemType:
        for raw in payload.get(ptype.value, ()):
            entry = WorkloadEntry(
                problem_type=ptype,
                quant_type=str(raw["quant_type"]),
                out_features=int(raw["n"]),
                in_features=int(raw["k"]),
                families=tuple(str(f) for f in raw["families"]),
                groups=int(raw.get("groups", 1)),
                experts=int(raw.get("experts", 0)),
                rows=tuple(int(r) for r in raw.get("rows", ())),
            )
            if entry.shape_key in table:
                raise ValueError(f"duplicate workload entry {entry.shape_key}")
            table[entry.shape_key] = entry
    return MappingProxyType(table)


def workload_for(
    operation: Operation, quant_type: str, out_features: int, in_features: int
) -> WorkloadEntry:
    key = (operation.problem_type, quant_type, out_features, in_features)
    entry = workloads().get(key)
    if entry is None:
        raise ValueError(
            f"no workload entry for {operation.value} {quant_type} "
            f"N={out_features} K={in_features}"
        )
    return entry


@dataclass(frozen=True)
class HIPKernelSpec:
    symbol: str
    config: KernelConfig

    @property
    def filename(self) -> str:
        return f"{self.symbol}.hsaco"


_CONFIG_TYPES: Mapping[str, type[Any]] = MappingProxyType(
    {
        "forward": ForwardConfig,
        "dense_backward": DenseBackwardConfig,
        "grouped_backward": GroupedBackwardConfig,
        "split_k_reduce": SplitKReduceConfig,
        "mmb": MmbConfig,
    }
)


def _enum_of(hint: Any) -> type[Enum] | None:
    for candidate in get_args(hint) or (hint,):
        if isinstance(candidate, type) and issubclass(candidate, Enum):
            return candidate
    return None


def _parse_hip_config(record: Mapping[str, Any], source_name: str) -> KernelConfig:
    kind = record.get("config")
    config_type = _CONFIG_TYPES.get(kind) if isinstance(kind, str) else None
    if config_type is None:
        raise ValueError(f"unknown config kind {kind!r} in {source_name}")
    declared = dataclasses.fields(config_type)
    fields = {field.name for field in declared}
    unknown = set(record) - fields - {"symbol", "config"}
    if unknown:
        raise ValueError(
            f"{record['symbol']} ({kind}) has unknown fields {sorted(unknown)}"
        )
    values: dict[str, Any] = {
        name: value for name, value in record.items() if name in fields
    }
    hints = get_type_hints(config_type)
    for field in declared:
        if field.name not in values:
            continue
        if isinstance(field.default, tuple):
            values[field.name] = tuple(values[field.name])
            continue
        enumeration = _enum_of(hints[field.name])
        if enumeration is not None and values[field.name] is not None:
            raw_value = values[field.name]
            try:
                values[field.name] = enumeration(raw_value)
            except ValueError:
                values[field.name] = enumeration[raw_value]
    return config_type(**values)


def support_kernel_specs() -> tuple[HIPKernelSpec, ...]:
    """Return the fixed runtime support kernels (3 Q8_1 quantizers, task setup, split-K reduce)."""

    return (
        HIPKernelSpec(
            "quantize_bf16_q8_1_f32_d4",
            ForwardConfig(kind=ForwardKind.QUANTIZE, quant_type=QuantType.Q8_0),
        ),
        HIPKernelSpec(
            "quantize_bf16_q8_1_f16_d4s4",
            ForwardConfig(kind=ForwardKind.QUANTIZE, quant_type=QuantType.Q4_K),
        ),
        HIPKernelSpec(
            "quantize_bf16_q8_1_f16_d2s6",
            ForwardConfig(kind=ForwardKind.QUANTIZE, quant_type=QuantType.Q2_K),
        ),
        HIPKernelSpec(
            ROW_TASK_SETUP_SYMBOL,
            ForwardConfig(kind=ForwardKind.ROW_TASK_SETUP),
        ),
        HIPKernelSpec(
            SPLIT_K_REDUCE_SYMBOL,
            SplitKReduceConfig(),
        ),
    )


@lru_cache(maxsize=1)
def _base_hip_kernel_specs() -> Mapping[str, HIPKernelSpec]:
    records = json.loads(HIP_KERNELS_PATH.read_text(encoding="utf-8"))
    specs: dict[str, HIPKernelSpec] = {}
    for record in records:
        symbol = str(record["symbol"])
        if symbol in specs:
            raise ValueError(f"duplicate HIP kernel symbol {symbol!r}")
        specs[symbol] = HIPKernelSpec(
            symbol=symbol, config=_parse_hip_config(record, HIP_KERNELS_PATH.name)
        )
    return MappingProxyType(specs)


def hip_kernel_inventory(
    *, extra_specs_path: Path | None = None
) -> Mapping[str, HIPKernelSpec]:
    """Return all catalogued HIP kernel build specs indexed by symbol."""

    if extra_specs_path is None:
        return _base_hip_kernel_specs()
    merged = dict(_base_hip_kernel_specs())
    extra_records = json.loads(extra_specs_path.read_text(encoding="utf-8"))
    for record in extra_records:
        symbol = str(record["symbol"])
        if symbol in merged:
            raise ValueError(f"extra spec duplicates symbol {symbol!r}")
        merged[symbol] = HIPKernelSpec(
            symbol=symbol, config=_parse_hip_config(record, extra_specs_path.name)
        )
    return MappingProxyType(merged)


@dataclass(frozen=True)
class MmqHipRoutedRule:
    operation: Operation
    quant_type: str
    out_features: int
    in_features: int
    when: str
    value: int | None
    symbol: str

    @property
    def shape_key(self) -> tuple[Operation, str, int, int]:
        return (self.operation, self.quant_type, self.out_features, self.in_features)


def _match_routed_predicate(
    when: str, rows: int, route_entries: int, value: int | None
) -> bool:
    if when == "always":
        return True
    assert value is not None
    if when == "rows_eq":
        return rows == value
    if when == "rows_lt_per_entry":
        return rows < value * route_entries
    if when == "rows_at_least":
        return rows >= value
    raise ValueError(f"unknown routed predicate {when!r}")


@lru_cache(maxsize=1)
def mmq_hip_exact_catalog() -> Mapping[ProblemKey, str]:
    payload = json.loads(MMQ_HIP_CATALOG_PATH.read_text(encoding="utf-8"))
    inventory = _base_hip_kernel_specs()
    table: dict[ProblemKey, str] = {}
    for family in payload.get("exact", ()):
        op = Operation.parse(family["operation"])
        quant_type = str(family["quant_type"])
        groups = int(family.get("groups", 1))
        for entry in family["entries"]:
            symbol = str(entry["symbol"])
            if symbol not in inventory:
                raise ValueError(
                    f"{MMQ_HIP_CATALOG_PATH.name} references unbuilt symbol {symbol!r}"
                )
            key = ProblemKey(
                operation=op,
                quant_type=quant_type,
                rows=int(entry["m"]),
                out_features=int(entry["n"]),
                in_features=int(entry["k"]),
                groups=groups,
            )
            if key in table:
                raise ValueError(f"duplicate mmq:hip exact key {key}")
            table[key] = symbol
    return MappingProxyType(table)


@lru_cache(maxsize=1)
def mmq_hip_routed_rules() -> tuple[MmqHipRoutedRule, ...]:
    payload = json.loads(MMQ_HIP_CATALOG_PATH.read_text(encoding="utf-8"))
    inventory = _base_hip_kernel_specs()
    rules: list[MmqHipRoutedRule] = []
    for family in payload.get("routed", ()):
        op = Operation.parse(family["operation"])
        quant_type = str(family["quant_type"])
        out_features = int(family["n"])
        in_features = int(family["k"])
        for rule in family["rules"]:
            when = str(rule["when"])
            if when not in {"rows_eq", "rows_lt_per_entry", "rows_at_least", "always"}:
                raise ValueError(f"unknown routed predicate {when!r}")
            symbol = str(rule["symbol"])
            if symbol not in inventory:
                raise ValueError(
                    f"{MMQ_HIP_CATALOG_PATH.name} references unbuilt symbol {symbol!r}"
                )
            value = rule.get("value")
            rules.append(
                MmqHipRoutedRule(
                    operation=op,
                    quant_type=quant_type,
                    out_features=out_features,
                    in_features=in_features,
                    when=when,
                    value=None if value is None else int(value),
                    symbol=symbol,
                )
            )
    return tuple(rules)


def select_mmq_hip_symbol(
    operation: Operation,
    quant_type: str,
    rows: int,
    out_features: int,
    in_features: int,
    *,
    groups: int = 1,
    route_entries: int | None = None,
) -> str:
    if operation.is_routed:
        if route_entries is None or route_entries <= 0:
            raise ValueError(
                f"selecting routed mmq:hip kernel for {operation.value} requires "
                "positive route_entries"
            )
        key = (operation, quant_type, out_features, in_features)
        matched_family = False
        for rule in mmq_hip_routed_rules():
            if rule.shape_key != key:
                continue
            matched_family = True
            if _match_routed_predicate(rule.when, rows, route_entries, rule.value):
                return rule.symbol
        if not matched_family:
            raise ValueError(
                f"no mmq:hip routed kernel for {operation.value} {quant_type} "
                f"N={out_features} K={in_features}"
            )
        raise ValueError(
            f"no mmq:hip routed rule matched {operation.value} {quant_type} "
            f"N={out_features} K={in_features} M={rows} route_entries={route_entries}"
        )
    key = ProblemKey(operation, quant_type, rows, out_features, in_features, groups)
    symbol = mmq_hip_exact_catalog().get(key)
    if symbol is None:
        raise ValueError(f"no mmq:hip kernel for {key}")
    return symbol


@dataclass(frozen=True)
class MmbCatalogEntry:
    operation: Operation
    quant_type: str
    out_features: int
    in_features: int
    m_min: int
    m_max: int | None
    symbol: str
    config: MmbConfig

    @property
    def shape_key(self) -> tuple[Operation, str, int, int]:
        return (self.operation, self.quant_type, self.out_features, self.in_features)

    @property
    def shape_wide(self) -> bool:
        return self.m_min == 0 and self.m_max is None

    @property
    def reach(self) -> int:
        return self.m_max if self.m_max is not None else 1 << 62

    def overlaps(self, other: Self) -> bool:
        return max(self.m_min, other.m_min) <= min(self.reach, other.reach)

    def serves(self, rows: int | None) -> bool:
        if rows is None:
            return self.shape_wide
        if rows < self.m_min:
            return False
        return self.m_max is None or rows <= self.m_max


@lru_cache(maxsize=1)
def mmb_hip_catalog() -> tuple[MmbCatalogEntry, ...]:
    payload = json.loads(MMB_HIP_CATALOG_PATH.read_text(encoding="utf-8"))
    inventory = _base_hip_kernel_specs()
    entries: list[MmbCatalogEntry] = []
    for raw in payload.get("entries", ()):
        op = Operation.parse(raw["operation"])
        if not op.is_routed:
            raise ValueError(f"MMB catalog only supports routed operations, got {op}")
        symbol = str(raw["symbol"])
        spec = inventory.get(symbol)
        if spec is None or not isinstance(spec.config, MmbConfig):
            raise ValueError(
                f"{MMB_HIP_CATALOG_PATH.name} references non-MMB or unbuilt symbol "
                f"{symbol!r}"
            )
        quant_type = str(raw["quant_type"])
        if not quant_format(quant_type).supports_mmb_prepack:
            raise ValueError(f"quant type {quant_type!r} does not support MMB prepack")
        if spec.config.quant_type.name != quant_type:
            raise ValueError(f"MMB entry {symbol!r} quant_type disagrees with spec")
        entries.append(
            MmbCatalogEntry(
                operation=op,
                quant_type=quant_type,
                out_features=int(raw["n"]),
                in_features=int(raw["k"]),
                m_min=int(raw["m_min"]),
                m_max=None if raw["m_max"] is None else int(raw["m_max"]),
                symbol=symbol,
                config=spec.config,
            )
        )
    # Validate: unique symbols, every partial entry has a shape-wide fallback,
    # and no two partial entries for the same shape overlap.
    symbols = [e.symbol for e in entries]
    if len(symbols) != len(set(symbols)):
        raise ValueError("duplicate symbol in catalog_mmb_hip.json")
    wide_keys: set[tuple[Operation, str, int, int]] = set()
    for entry in entries:
        if entry.shape_wide:
            if entry.shape_key in wide_keys:
                raise ValueError(
                    f"duplicate shape-wide mmb:hip entry for {entry.shape_key}"
                )
            wide_keys.add(entry.shape_key)
    partials = [entry for entry in entries if not entry.shape_wide]
    for idx, left in enumerate(partials):
        if left.shape_key not in wide_keys:
            raise ValueError(
                f"{left.symbol} is partial for {left.shape_key} with no shape-wide fallback"
            )
        for right in partials[idx + 1 :]:
            if left.shape_key == right.shape_key and left.overlaps(right):
                raise ValueError(
                    f"overlapping mmb:hip batch ranges: {left.symbol} vs {right.symbol}"
                )
    return tuple(entries)


def select_mmb_hip_entry(
    operation: Operation,
    quant_type: str,
    out_features: int,
    in_features: int,
    rows: int | None = None,
) -> MmbCatalogEntry:
    key = (operation, quant_type, out_features, in_features)
    covering = [
        entry
        for entry in mmb_hip_catalog()
        if entry.shape_key == key and entry.serves(rows)
    ]
    if not covering:
        raise ValueError(
            f"no mmb:hip kernel for {operation.value} {quant_type} "
            f"N={out_features} K={in_features} M={rows}"
        )
    return min(covering, key=lambda entry: (-entry.m_min, entry.reach))


@dataclass(frozen=True)
class GGTensileCatalogEntry:
    key: ProblemKey
    symbol: str
    instance: Any


@lru_cache(maxsize=1)
def mmq_ggtensile_catalog() -> Mapping[ProblemKey, GGTensileCatalogEntry]:
    from tools.ggtensile.campaign import load_catalog
    from tools.ggtensile.family_registry import (
        family_for_instance,
        instance_name,
        problem_size_for_instance,
    )

    table: dict[ProblemKey, GGTensileCatalogEntry] = {}
    for path in sorted(GGTENSILE_CONFIG_DIR.glob("mmq_*_catalog.json")):
        catalog = load_catalog(path)
        for entry in catalog.entries:
            instance = entry.instance
            op = operation_from_ggtensile(family_for_instance(instance).value)
            ps = problem_size_for_instance(instance)
            groups = int(getattr(instance.problem, "groups", 1)) if op.is_batched else 1
            key = ProblemKey(
                operation=op,
                quant_type=instance.problem_type.quant_data_type,
                rows=ps.m,
                out_features=ps.n,
                in_features=ps.k,
                groups=groups,
            )
            if key in table:
                raise ValueError(f"duplicate mmq:ggtensile key {key}")
            table[key] = GGTensileCatalogEntry(
                key=key,
                symbol=instance_name(instance),
                instance=instance,
            )
    return MappingProxyType(table)


@dataclass(frozen=True)
class ResolvedKernel:
    """One resolved kernel selection for a specific `(ProblemKey, Category)`."""

    key: ProblemKey
    category: Category
    symbol: str
    plan: LaunchPlan
    hip_spec: HIPKernelSpec | None = None
    ggtensile_instance: Any = None


def select_kernel(
    key: ProblemKey,
    category: Category,
    *,
    route_entries: int | None = None,
) -> ResolvedKernel:
    """Resolve the fastest kernel for `(key, category)` and derive its LaunchPlan."""

    if category == MMQ_GGTENSILE:
        entry = mmq_ggtensile_catalog().get(key)
        if entry is None:
            raise ValueError(f"no mmq:ggtensile kernel for {key}")
        plan = plan_for_ggtensile_instance(key.operation, entry.instance)
        return ResolvedKernel(
            key=key,
            category=MMQ_GGTENSILE,
            symbol=entry.symbol,
            plan=plan,
            ggtensile_instance=entry.instance,
        )

    if category == MMQ_HIP:
        effective_entries = route_entries
        if key.operation.is_routed and effective_entries is None:
            effective_entries = workload_for(
                key.operation, key.quant_type, key.out_features, key.in_features
            ).experts
        symbol = select_mmq_hip_symbol(
            key.operation,
            key.quant_type,
            key.rows,
            key.out_features,
            key.in_features,
            groups=key.groups,
            route_entries=effective_entries,
        )
        spec = _base_hip_kernel_specs()[symbol]
        plan = plan_for_hip_config(
            key.operation,
            symbol,
            spec.config,
            rows=key.rows,
            out_features=key.out_features,
            in_features=key.in_features,
            groups=key.groups,
        )
        if plan.row_task_rows and effective_entries:
            plan = dataclasses.replace(
                plan,
                row_task_capacity=row_task_capacity(
                    key.rows, effective_entries, plan.row_task_rows
                ),
            )
        return ResolvedKernel(
            key=key,
            category=MMQ_HIP,
            symbol=symbol,
            plan=plan,
            hip_spec=spec,
        )

    if category == MMB_HIP:
        entry = select_mmb_hip_entry(
            key.operation,
            key.quant_type,
            key.out_features,
            key.in_features,
            key.rows,
        )
        spec = _base_hip_kernel_specs()[entry.symbol]
        plan = plan_for_hip_config(
            key.operation,
            entry.symbol,
            spec.config,
            rows=key.rows,
            out_features=key.out_features,
            in_features=key.in_features,
        )
        experts = (
            route_entries
            if route_entries is not None
            else workload_for(
                key.operation, key.quant_type, key.out_features, key.in_features
            ).experts
        )
        if plan.row_task_rows and experts:
            plan = dataclasses.replace(
                plan,
                row_task_capacity=row_task_capacity(
                    key.rows, experts, plan.row_task_rows
                ),
            )
        return ResolvedKernel(
            key=key,
            category=MMB_HIP,
            symbol=entry.symbol,
            plan=plan,
            hip_spec=spec,
        )

    raise ValueError(f"unsupported category {category}")


@lru_cache(maxsize=1)
def mmq_hip_all_keys() -> tuple[ProblemKey, ...]:
    """Return every exact problem key served by `mmq:hip` (exact + materialized routed)."""

    keys: list[ProblemKey] = list(mmq_hip_exact_catalog().keys())
    seen_routed: set[tuple[Operation, str, int, int]] = set()
    for rule in mmq_hip_routed_rules():
        if rule.shape_key in seen_routed:
            continue
        seen_routed.add(rule.shape_key)
        wl = workload_for(
            rule.operation, rule.quant_type, rule.out_features, rule.in_features
        )
        for rows in wl.rows:
            keys.append(
                ProblemKey(
                    operation=rule.operation,
                    quant_type=rule.quant_type,
                    rows=rows,
                    out_features=rule.out_features,
                    in_features=rule.in_features,
                )
            )
    return tuple(
        sorted(
            keys,
            key=lambda k: (
                k.operation.cpp_index,
                k.quant_type,
                k.groups,
                k.out_features,
                k.in_features,
                k.rows,
            ),
        )
    )


@lru_cache(maxsize=1)
def public_mmq_deployments() -> tuple[ResolvedKernel, ...]:
    """Return resolved public MMQ deployments: `mmq:ggtensile` wins over `mmq:hip`."""

    gt = mmq_ggtensile_catalog()
    resolved: list[ResolvedKernel] = []
    # Emit GGTensile entries first in deterministic catalog order, then HIP-only keys.
    for key in gt:
        resolved.append(select_kernel(key, MMQ_GGTENSILE))
    covered = set(gt.keys())
    for key in mmq_hip_all_keys():
        if key in covered:
            continue
        resolved.append(select_kernel(key, MMQ_HIP))
    resolved.sort(
        key=lambda item: (
            item.key.operation.cpp_index,
            quant_type_id(item.key.quant_type),
            item.key.groups,
            item.key.rows,
            item.key.out_features,
            item.key.in_features,
        )
    )
    return tuple(resolved)


@lru_cache(maxsize=1)
def catalog_referenced_hip_symbols() -> frozenset[str]:
    """Return every HIP kernel symbol referenced by `catalog_mmq_hip` or `catalog_mmb_hip`."""

    symbols = set(mmq_hip_exact_catalog().values())
    symbols.update(rule.symbol for rule in mmq_hip_routed_rules())
    symbols.update(entry.symbol for entry in mmb_hip_catalog())
    return frozenset(symbols)
