"""The HIP kernel catalog: which body serves which key, and how it is built.

`tools/configs/hip_deployment.json` is the single source of truth for the
deployed matrix: its families and routed tables name the body each exact key
selects, and its `helpers` list names the bodies the direct launchers use
outside a key. `tools/configs/hip_kernel_catalog.json` holds the build
parameters of those bodies and of the candidates a running screen needs, one
record per symbol.

Both files are data. The schema is the config dataclasses in
`tools/mmq_bundle_wrapper_source.py`, and the kernel source is generated from
them by `render_wrapper`. An experiment that screens a new candidate adds its
record to the catalog, so the catalog is a superset of the deployment while a
screen is running, and a screened-out candidate is dropped again with its
measurement living in the experiment record. Once a campaign lands, the catalog
holds exactly the bodies the deployment references -
`test_the_catalog_holds_exactly_the_deployed_bodies` enforces it - so the
records under `docs/experiment_hip/` are the only place a superseded candidate
survives, and `tools/audit_doc_kernels.py` checks that the kernel a record's
results table names is the one the deployment selects.
"""

import dataclasses
import json
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, get_args, get_type_hints

from tools.mmb_kernels import mmb_catalog
from tools.mmq_bundle_wrapper_source import (
    DenseBackwardConfig,
    ForwardConfig,
    GroupedBackwardConfig,
    MmbConfig,
    SplitKReduceConfig,
    render_wrapper,
)

_CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEPLOYMENT_PATH = _CONFIG_DIR / "hip_deployment.json"
CATALOG_PATH = _CONFIG_DIR / "hip_kernel_catalog.json"

_CONFIG_TYPES: dict[str, Any] = {
    "dense_backward": DenseBackwardConfig,
    "forward": ForwardConfig,
    "grouped_backward": GroupedBackwardConfig,
    "split_k_reduce": SplitKReduceConfig,
}


@dataclass(frozen=True)
class HIPKernelSpec:
    symbol: str
    config: (
        ForwardConfig
        | DenseBackwardConfig
        | GroupedBackwardConfig
        | SplitKReduceConfig
        | MmbConfig
    )

    @property
    def filename(self) -> str:
        return kernel_filename(self.symbol)


def kernel_filename(symbol: str) -> str:
    return f"{symbol}.hsaco"


def _payload(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path.name} must hold a JSON object")
    return data


def _enum_of(hint: Any) -> type[Enum] | None:
    """Return the enumeration a config field names, if it names one."""

    for candidate in get_args(hint) or (hint,):
        if isinstance(candidate, type) and issubclass(candidate, Enum):
            return candidate
    return None


@lru_cache(maxsize=1)
def retained_symbols() -> frozenset[str]:
    """Return every symbol the bundle has to carry."""

    payload = _payload(DEPLOYMENT_PATH)
    symbols = set(payload.get("helpers", ()))
    for family in payload.get("families", ()):
        for kernel in family.get("kernels", ()):
            symbols.add(kernel["symbol"])
    for family in payload.get("routed", ()):
        for rule in family.get("rules", ()):
            symbols.add(rule["symbol"])
    return frozenset(symbols)


def _config(record: dict[str, Any]) -> Any:
    kind = record.get("config")
    if kind not in _CONFIG_TYPES:
        raise ValueError(f"unknown config kind {kind!r} in {CATALOG_PATH.name}")
    config_type = _CONFIG_TYPES[kind]
    declared = dataclasses.fields(config_type)
    fields = {field.name for field in declared}
    unknown = set(record) - fields - {"symbol", "config"}
    if unknown:
        raise ValueError(
            f"{record['symbol']} ({kind}) has unknown fields {sorted(unknown)}"
        )
    values = {name: value for name, value in record.items() if name in fields}
    hints = get_type_hints(config_type)
    for field in declared:
        if field.name not in values:
            continue
        hint = hints[field.name]
        if isinstance(field.default, tuple):
            values[field.name] = tuple(values[field.name])
        else:
            enumeration = _enum_of(hint)
            if enumeration is not None and values[field.name] is not None:
                values[field.name] = enumeration[values[field.name]]
    return config_type(**values)


def mmb_config(kernel) -> MmbConfig:
    """Return the wrapper configuration of one MMB catalog row.

    The build and the tests both go through here, so a knob that reaches the
    rendered kernel in one place reaches it in the other.
    """

    return MmbConfig(
        body=kernel.body,
        pair=kernel.pair,
        forward="Forward" in kernel.operation,
        out_features=kernel.out_features,
        in_features=kernel.in_features,
        threads=kernel.threads,
        n_tiles=kernel.n_tiles,
        k_stage=kernel.k_stage,
        stages=kernel.stages,
        m_tiles_per_wave=kernel.m_tiles_per_wave,
        swizzle=kernel.swizzle,
        grain=kernel.grain,
        padding=kernel.padding,
        a_all_k=kernel.a_all_k,
        waves_per_eu=kernel.waves_per_eu,
    )


@lru_cache(maxsize=1)
def mmb_kernel_specs() -> tuple[HIPKernelSpec, ...]:
    """Return the MMB prepacked kernels, from the MMB category's own table.

    MMB is a separate category with a separate source of truth. It shares the
    code-object builder and the installed kernel directory, so a launch looks the
    same from outside, but none of these rows is registered in the HIP catalog and
    the HIP bundle's `catalog == deployed` invariant does not see them.
    """

    return tuple(
        HIPKernelSpec(symbol=kernel.symbol, config=mmb_config(kernel))
        for kernel in mmb_catalog()
    )


@lru_cache(maxsize=1)
def hip_kernel_specs() -> tuple[HIPKernelSpec, ...]:
    """Return the catalog entries the bundle compiles."""

    records = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    specs = tuple(
        HIPKernelSpec(record["symbol"], _config(record)) for record in records
    )
    symbols = [spec.symbol for spec in specs]
    if len(symbols) != len(set(symbols)):
        raise ValueError("HIP kernel symbols must be unique")
    missing = sorted(retained_symbols() - set(symbols))
    if missing:
        raise ValueError(
            f"{DEPLOYMENT_PATH.name} names bodies {CATALOG_PATH.name} does not "
            f"build: {missing[:4]}"
        )
    return specs


def render_kernel(spec: HIPKernelSpec) -> str:
    return render_wrapper(spec.symbol, spec.config)
