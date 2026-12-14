"""Every GGTensile kernel body is free of static AMDGPU control-flow hazards."""

import copy
import re
from typing import Any

import pytest

from tools.ggtensile.asm_hazards import (
    REDUNDANCY_RULES,
    HazardConfig,
    lint_assembly,
    lint_catalog,
    lint_instance,
)
from tools.ggtensile.campaign import catalog_instances
from tools.ggtensile.family_registry import (
    emission_plan_for_instance,
    instance_name,
    mapping_for_instance,
    parse_instance,
)
from tools.ggtensile.model import KernelInstance

_CATALOG_INSTANCES = tuple(catalog_instances())

# One variant is (label, problem patch, pipeline patch, geometry patch, projection patch).
_Variant = tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]

_GROUPED_BACKWARD_VARIANTS: tuple[_Variant, ...] = (
    (
        "double-even-k",
        {},
        {
            "LdsBuffering": "Double",
            "PrefetchLocalRead": 1,
            "PrefetchNextPackedWeight": False,
        },
        {},
        {},
    ),
    (
        "double-odd-k",
        {"N": 96},
        {
            "LdsBuffering": "Double",
            "PrefetchLocalRead": 1,
            "PrefetchNextPackedWeight": False,
        },
        {},
        {},
    ),
    (
        "double-single-k",
        {"N": 32},
        {
            "LdsBuffering": "Double",
            "PrefetchLocalRead": 1,
            "PrefetchNextPackedWeight": False,
        },
        {},
        {},
    ),
    (
        "double-wide-wg",
        {"N": 96},
        {
            "LdsBuffering": "Double",
            "PrefetchLocalRead": 1,
            "PrefetchNextPackedWeight": False,
        },
        {"WorkGroup": [32, 8, 1], "MIWaveTile": [1, 4]},
        {},
    ),
    (
        "prefetch-next-packed",
        {},
        {"LdsBuffering": "Single", "PrefetchNextPackedWeight": True},
        {},
        {},
    ),
    (
        "prefetch-next-packed-wide-wg",
        {},
        {"LdsBuffering": "Single", "PrefetchNextPackedWeight": True},
        {"WorkGroup": [32, 8, 1], "MIWaveTile": [1, 4]},
        {},
    ),
    (
        "no-prefetch-a",
        {},
        {
            "LdsBuffering": "Single",
            "PrefetchActivation": False,
            "InterleaveWmmaWaits": False,
            "PrefetchGlobalRead": 1,
            "PrefetchLocalRead": 1,
        },
        {},
        {},
    ),
)
_GROUPED_BACKWARD_PAIR_VARIANTS: tuple[_Variant, ...] = (
    (
        "pipeline-k-no-split-full",
        {},
        {},
        {},
        {"DualLds": True, "PipelineK": True, "SplitFullTiles": False},
    ),
    (
        "no-pipeline-k-concurrent-with-prefetch-next-packed",
        {},
        {"PrefetchNextPackedWeight": True},
        {},
        {
            "DualLds": True,
            "PipelineK": False,
            "ReadConcurrency": "Concurrent",
            "PointerMode": "Direct",
        },
    ),
    (
        "single-lds-swapped-no-prefetch",
        {},
        {
            "PrefetchGlobalRead": 1,
            "PrefetchLocalRead": 1,
            "PrefetchActivation": False,
            "InterleaveWmmaWaits": False,
            "PrefetchNextPackedWeight": False,
        },
        {},
        {
            "DualLds": False,
            "PipelineK": False,
            "SplitFullTiles": False,
            "PointerMode": "Swapped",
            "ReadConcurrency": "Serial",
        },
    ),
)


def _problems(instance: KernelInstance) -> list[str]:
    return [str(finding) for finding in lint_instance(instance)]


def _base_mapping(family: str, marker: str) -> dict[str, Any]:
    return next(
        mapping_for_instance(instance)
        for instance in _CATALOG_INSTANCES
        if instance.family.value == family and marker in instance_name(instance)
    )


def _variant(
    base: dict[str, Any],
    *,
    problem: dict[str, Any],
    pipeline: dict[str, Any],
    geometry: dict[str, Any],
    projection: dict[str, Any],
    kernel_spec: dict[str, Any] | None = None,
) -> KernelInstance:
    mapping: dict[str, Any] = copy.deepcopy(base)
    mapping["Problem"].update(problem)
    if kernel_spec is not None:
        mapping["KernelSpec"].update(kernel_spec)
    mapping["KernelSpec"]["Compute"]["Pipeline"].update(pipeline)
    mapping["KernelSpec"]["Compute"]["Geometry"].update(geometry)
    if projection:
        mapping["KernelSpec"]["Projection"].update(projection)
    return parse_instance(mapping)


def _strip_inter_tile_barrier(body: str) -> str:
    lines = body.splitlines()
    stripped: list[str] = []
    pending = 0
    for line in lines:
        if "Retire the previous tile's LDS readers" in line:
            pending = 2
            continue
        if pending:
            pending -= 1
            continue
        stripped.append(line)
    return "\n".join(stripped)


@pytest.mark.parametrize(
    "instance",
    _CATALOG_INSTANCES,
    ids=[instance_name(instance) for instance in _CATALOG_INSTANCES],
)
def test_catalog_kernel_has_no_static_asm_hazards(instance: KernelInstance) -> None:
    problems = _problems(instance)
    assert problems == [], f"{instance_name(instance)} hazards:\n" + "\n".join(
        problems[:10]
    )


@pytest.mark.parametrize(
    ("label", "problem", "pipeline", "geometry", "projection"),
    _GROUPED_BACKWARD_VARIANTS,
    ids=[variant[0] for variant in _GROUPED_BACKWARD_VARIANTS],
)
def test_grouped_backward_variant_has_no_static_asm_hazards(
    label: str,
    problem: dict[str, Any],
    pipeline: dict[str, Any],
    geometry: dict[str, Any],
    projection: dict[str, Any],
) -> None:
    instance = _variant(
        _base_mapping("GroupedBackward", "q4_k_r16384"),
        problem=problem,
        pipeline=pipeline,
        geometry=geometry,
        projection=projection,
        kernel_spec={"RowTail": {"Kind": "Masked"}},
    )
    problems = _problems(instance)
    assert problems == [], f"GroupedBackward {label}:\n" + "\n".join(problems[:10])


@pytest.mark.parametrize(
    ("label", "problem", "pipeline", "geometry", "projection"),
    _GROUPED_BACKWARD_PAIR_VARIANTS,
    ids=[variant[0] for variant in _GROUPED_BACKWARD_PAIR_VARIANTS],
)
def test_grouped_backward_pair_variant_has_no_static_asm_hazards(
    label: str,
    problem: dict[str, Any],
    pipeline: dict[str, Any],
    geometry: dict[str, Any],
    projection: dict[str, Any],
) -> None:
    instance = _variant(
        _base_mapping("GroupedBackwardPair", "iq2_xxs_r12288"),
        problem=problem,
        pipeline=pipeline,
        geometry=geometry,
        projection=projection,
    )
    problems = _problems(instance)
    assert problems == [], f"GroupedBackwardPair {label}:\n" + "\n".join(problems[:10])


def test_linter_reports_a_stripped_inter_tile_barrier() -> None:
    instance = parse_instance(_base_mapping("GroupedBackwardPair", "iq2_s_r16384"))
    body = emission_plan_for_instance(instance).lowering.body
    stripped = _strip_inter_tile_barrier(body)
    assert stripped != body
    findings = lint_assembly(stripped, config=HazardConfig.for_body(stripped))
    assert {finding.code for finding in findings} == {"LDS_WAR"}
    assert len(findings) == 64


def test_linter_reports_a_short_vmem_wait() -> None:
    instance = parse_instance(_base_mapping("GroupedBackward", "q4_k_r16384"))
    body = emission_plan_for_instance(instance).lowering.body
    lines = body.splitlines()
    index = next(
        number
        for number, line in enumerate(lines)
        if line.strip() == "s_waitcnt vmcnt(8)"
    )
    assert lines[index + 1].strip().startswith("s_branch")
    assert lint_assembly(body) == []
    # Read one of the newest scalar metadata loads before it is waited for.
    stale_read = next(
        number
        for number in range(index + 1, len(lines))
        if re.search(r"\bv11[6-9]\b", lines[number]) is not None
    )
    lines[index] = "  s_waitcnt vmcnt(11)"
    findings = lint_assembly("\n".join(lines))
    assert {finding.code for finding in findings} == {"VM_RAW", "VM_WAW"}
    assert ("VM_RAW", stale_read + 1) in {
        (finding.code, finding.line_no) for finding in findings
    }


def test_linter_reports_injected_waitcnt_and_barrier_hazards() -> None:
    body = """\
  v_mov_b32 v10, v0
  v_readfirstlane_b32 s12, v10
  global_load_b128 v[32:35], v10, s[4:5]
  v_wmma_f32_16x16x16_bf16 v[0:7], v[32:39], v[40:47], v[0:7]
  ds_store_b16 v10, v32 offset:0
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .LDone
  s_barrier
.LDone:
  s_endpgm
  s_nop 0
  s_nop 0
"""
    codes = {finding.code for finding in lint_assembly(body)}
    assert {"VM_RAW", "BARRIER_PEND_W", "BARRIER_DIV"} <= codes


def test_linter_reports_an_over_wait() -> None:
    wasted = """\
  global_load_b128 v[32:35], v10, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32 v32, 0
  s_endpgm
"""
    assert [finding.code for finding in lint_assembly(wasted)] == ["OVER_WAIT_VM"]

    consumed = """\
  global_load_b128 v[32:35], v10, s[4:5]
  s_waitcnt vmcnt(0)
  v_wmma_f32_16x16x16_bf16 v[0:7], v[32:39], v[40:47], v[0:7]
  s_endpgm
"""
    assert lint_assembly(consumed) == []


@pytest.mark.parametrize(
    ("count", "expected"),
    ((63, "VM_RAW"), (62, None)),
)
def test_linter_treats_a_wait_at_the_counter_depth_as_a_no_op(
    count: int, expected: str | None
) -> None:
    body = "\n".join(
        [
            *(f"  global_load_b32 v{index}, v70, s[4:5]" for index in range(63)),
            f"  s_waitcnt vmcnt({count})",
            "  v_mov_b32 v100, v0",
            "  s_endpgm",
        ]
    )
    codes = {finding.code for finding in lint_assembly(body)}
    assert codes == (set() if expected is None else {expected})


def test_linter_reports_a_saturated_counter() -> None:
    loads = [f"  global_load_b32 v{index}, v70, s[4:5]" for index in range(64)]
    partial = "\n".join(
        [*loads, "  s_waitcnt vmcnt(2)", "  v_mov_b32 v100, v0", "  s_endpgm"]
    )
    # Past the counter depth the hardware cannot distinguish the older loads, so
    # a partial wait proves nothing about them.
    assert [finding.code for finding in lint_assembly(partial)] == ["VM_RAW"]

    full = "\n".join(
        [*loads, "  s_waitcnt vmcnt(0)", "  v_mov_b32 v100, v0", "  s_endpgm"]
    )
    assert lint_assembly(full) == []


@pytest.mark.parametrize(
    ("count", "expected"),
    ((1, "LGKM_RAW"), (0, None)),
)
def test_linter_treats_a_scalar_load_as_out_of_order(
    count: int, expected: str | None
) -> None:
    body = "\n".join(
        [
            "  s_load_dword s4, s[0:1], 0",
            "  ds_read_b32 v10, v0",
            f"  s_waitcnt lgkmcnt({count})",
            "  v_mov_b32 v11, s4",
            "  s_endpgm",
        ]
    )
    codes = {finding.code for finding in lint_assembly(body)}
    assert codes == (set() if expected is None else {expected})


def test_redundant_waits_do_not_grow() -> None:
    """Waits whose counter is already empty cost an instruction, not correctness.

    Known instruction-count debt: the `s_waitcnt lgkmcnt(0); s_barrier` pairs and
    the trailing `vmcnt(0)` wait of the staged-decode blocks, where the preceding
    code drained the counter on that path. Lower these counts when an emitter is
    cleaned up. Never raise them.
    """
    catalog = lint_catalog(rules=REDUNDANCY_RULES)
    counts: dict[str, int] = {}
    for findings in catalog.values():
        for finding in findings:
            counts[finding.code] = counts.get(finding.code, 0) + 1
    assert counts == {"REDUNDANT_WAIT_LGKM": 80, "REDUNDANT_WAIT_VM": 33}
