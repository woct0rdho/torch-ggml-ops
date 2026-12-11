"""External-oracle numerical verification across all public MMQ, MMB, and HIP kernels."""

import gc
from collections.abc import Iterator

import pytest
import torch

import torch_ggml_ops
from tools.case_data import PreparedCase, RouteData, prepare_correctness_case
from tools.cases import Case, all_cases, case_for_key, cases_for_category
from tools.catalogs import (
    MmbCatalogEntry,
    mmb_hip_catalog,
    mmq_ggtensile_catalog,
    public_mmq_deployments,
    select_kernel,
)
from tools.correctness import assert_external_reference, external_reference
from tools.public_runner import run_direct, run_public
from tools.schema import (
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Algorithm,
    Operation,
)

_REFERENCE = torch.Tensor | tuple[torch.Tensor, ...]
_CASE_STATE: dict[tuple[str, str], tuple[PreparedCase, _REFERENCE]] = {}


@pytest.fixture(scope="module", autouse=True)
def release_cuda_memory() -> Iterator[None]:
    yield
    _CASE_STATE.clear()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _case_state(case: Case, family: str) -> tuple[PreparedCase, _REFERENCE]:
    key = (case.identity, family)
    state = _CASE_STATE.get(key)
    if state is None:
        _CASE_STATE.clear()
        torch.cuda.empty_cache()
        prepared = prepare_correctness_case(
            case, device=torch.device("cuda"), family=family
        )
        state = (prepared, external_reference(prepared))
        _CASE_STATE[key] = state
    return state


def _assert_reference(actual: object, expected: _REFERENCE, label: str) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for idx, (item, ref) in enumerate(zip(actual, expected, strict=True)):
            assert_external_reference(item, ref, f"{label}[{idx}]")
    else:
        assert isinstance(actual, torch.Tensor)
        assert_external_reference(actual, expected, label)


_PUBLIC_MMQ_CASES = tuple(case_for_key(item.key) for item in public_mmq_deployments())
_PUBLIC_MMQ_FAMILIES = tuple(
    (case, family) for case in _PUBLIC_MMQ_CASES for family in case.families
)


@pytest.mark.parametrize(
    ("case", "family"),
    _PUBLIC_MMQ_FAMILIES,
    ids=tuple(
        f"{c.operation.value}-{c.quant_type}-M{c.rows}-{c.identity[:8]}-{f}"
        for c, f in _PUBLIC_MMQ_FAMILIES
    ),
)
def test_public_mmq_deployment_matches_oracle(case: Case, family: str) -> None:
    prepared, expected = _case_state(case, family)
    actual = run_public(case, prepared, Algorithm.MMQ)
    _assert_reference(actual, expected, f"public-mmq/{case.identity}")


def _mmb_entry_case(entry: MmbCatalogEntry) -> Case:
    matching = [
        case
        for case in all_cases()
        if case.operation is entry.operation
        and case.quant_type == entry.quant_type
        and case.out_features == entry.out_features
        and case.in_features == entry.in_features
        and select_kernel(case.key, MMB_HIP).symbol == entry.symbol
    ]
    assert matching, f"no workload case selects MMB kernel {entry.symbol}"
    return min(matching, key=lambda c: c.rows)


_MMB_ENTRY_CASES = tuple((entry, _mmb_entry_case(entry)) for entry in mmb_hip_catalog())


@pytest.mark.parametrize(
    ("entry", "case"),
    _MMB_ENTRY_CASES,
    ids=tuple(f"{entry.symbol}-M{case.rows}" for entry, case in _MMB_ENTRY_CASES),
)
def test_all_mmb_kernels_match_oracle_via_public_and_direct(
    entry: MmbCatalogEntry, case: Case
) -> None:
    prepared, expected = _case_state(case, case.families[0])
    quant = int(prepared.tensor_types[0])
    prepacked = tuple(
        torch_ggml_ops.prepack_mmb_weight(w, quant) for w in prepared.packed_weights
    )
    public_out = run_public(case, prepared, Algorithm.MMB, prepacked_weights=prepacked)
    direct_out = run_direct(case, prepared, MMB_HIP, prepacked_weights=prepacked)
    _assert_reference(public_out, expected, f"public-mmb/{entry.symbol}")
    _assert_reference(direct_out, expected, f"direct-mmb/{entry.symbol}")
    if isinstance(public_out, tuple):
        assert isinstance(direct_out, tuple)
        for p, d in zip(public_out, direct_out, strict=True):
            assert torch.equal(p, d)
    else:
        assert isinstance(direct_out, torch.Tensor)
        assert torch.equal(public_out, direct_out)


def _hip_mmq_symbol_cases() -> tuple[tuple[str, Case, int | None], ...]:
    """Pick one smallest-M `(symbol, case, route_entries)` per distinct HIP MMQ symbol."""

    by_symbol: dict[str, tuple[Case, int | None]] = {}
    for case in cases_for_category(MMQ_HIP):
        entry_options: tuple[int | None, ...] = (
            (8, 256) if case.operation.is_routed else (None,)
        )
        for route_entries in entry_options:
            resolved = select_kernel(case.key, MMQ_HIP, route_entries=route_entries)
            sym = resolved.symbol
            existing = by_symbol.get(sym)
            if existing is None or case.rows < existing[0].rows:
                by_symbol[sym] = (case, route_entries)
    return tuple(
        (sym, case, entries) for sym, (case, entries) in sorted(by_symbol.items())
    )


_HIP_MMQ_SYMBOL_CASES = _hip_mmq_symbol_cases()


def _route_with_entries(case: Case, entries: int, device: torch.device) -> RouteData:
    experts = tuple(range(entries))
    base, rem = divmod(case.rows, entries)
    sizes = tuple(base + (i < rem) for i in range(entries))
    idx = torch.tensor(experts, device=device, dtype=torch.int64).contiguous()
    gs = torch.tensor(sizes, device=device, dtype=torch.int32).contiguous()
    off = gs.cumsum(0).to(dtype=torch.int32).contiguous()
    return RouteData(idx, off, gs, experts, sizes)


@pytest.mark.parametrize(
    ("symbol", "case", "route_entries"),
    _HIP_MMQ_SYMBOL_CASES,
    ids=tuple(
        f"{sym}-M{case.rows}-r{entries}" for sym, case, entries in _HIP_MMQ_SYMBOL_CASES
    ),
)
def test_every_distinct_mmq_hip_kernel_matches_oracle(
    symbol: str, case: Case, route_entries: int | None
) -> None:
    prepared, expected = _case_state(case, case.families[0])
    if (
        case.operation.is_routed
        and route_entries is not None
        and prepared.route is not None
        and int(prepared.route.expert_indices.numel()) != route_entries
    ):
        # Rebuild route & active logical weights to trigger the exact route_entries rule.
        from tools.gguf_dequant_compat import dequantize_logical

        device = prepared.packed_weights[0].device
        custom_route = _route_with_entries(case, route_entries, device)
        logical_shape = (
            route_entries,
            case.out_features,
            case.in_features,
        )
        custom_logical = tuple(
            dequantize_logical(
                w.index_select(0, custom_route.expert_indices),
                ggml_type,
                logical_shape,
                device=device,
            )
            for w, ggml_type in zip(
                prepared.packed_weights, prepared.tensor_types, strict=True
            )
        )
        prepared = PreparedCase(
            case=prepared.case,
            packed_weights=prepared.packed_weights,
            logical_weights=custom_logical,
            tensor_types=prepared.tensor_types,
            input=prepared.input,
            grad_outputs=prepared.grad_outputs,
            route=custom_route,
            family=prepared.family,
            expert_prior=prepared.expert_prior,
            logical_weights_are_active_subset=True,
        )
        expected = external_reference(prepared)

    actual = run_direct(case, prepared, MMQ_HIP)
    _assert_reference(actual, expected, f"direct-mmq-hip/{symbol}")


def _ggtensile_representative_cases() -> tuple[Case, ...]:
    by_op: dict[Operation, Case] = {}
    for key in mmq_ggtensile_catalog():
        case = case_for_key(key)
        existing = by_op.get(case.operation)
        if existing is None or case.rows < existing.rows:
            by_op[case.operation] = case
    return tuple(by_op[op] for op in sorted(by_op, key=lambda o: o.cpp_index))


_GGT_REPRESENTATIVE_CASES = _ggtensile_representative_cases()


@pytest.mark.parametrize(
    "case",
    _GGT_REPRESENTATIVE_CASES,
    ids=tuple(
        f"{c.operation.value}-{c.quant_type}-M{c.rows}"
        for c in _GGT_REPRESENTATIVE_CASES
    ),
)
def test_direct_ggtensile_matches_public_bitwise(case: Case) -> None:
    prepared, _ = _case_state(case, case.families[0])
    public_out = run_public(case, prepared, Algorithm.MMQ)
    direct_out = run_direct(case, prepared, MMQ_GGTENSILE)
    if isinstance(public_out, tuple):
        assert isinstance(direct_out, tuple)
        for p, d in zip(public_out, direct_out, strict=True):
            assert torch.equal(p, d)
    else:
        assert isinstance(direct_out, torch.Tensor)
        assert torch.equal(public_out, direct_out)
