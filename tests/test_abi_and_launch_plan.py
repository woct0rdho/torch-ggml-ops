"""ABI layout contracts and LaunchPlan parity with generated C++ bundle records."""

import re

import pytest

from tools.abi import ALL_ABIS, KernelAbi
from tools.bundle_codegen import GENERATED_HEADER_PATH
from tools.catalogs import mmb_hip_catalog, public_mmq_deployments, select_kernel
from tools.schema import MMB_HIP, MMQ_HIP, Operation, ProblemKey


@pytest.mark.parametrize(("name", "abi"), tuple(ALL_ABIS.items()), ids=list(ALL_ABIS))
def test_every_abi_has_aligned_non_overlapping_layout_and_packs_strictly(
    name: str, abi: KernelAbi
) -> None:
    del name
    cursor = 0
    for item in abi.layout:
        assert item.offset % item.argument.alignment == 0
        assert item.offset >= cursor
        cursor = item.offset + item.argument.size
    assert abi.segment_size >= cursor
    assert abi.segment_size % abi.segment_alignment == 0

    sample_values = {arg.name: idx + 1 for idx, arg in enumerate(abi.arguments)}
    packed = abi.pack(sample_values)
    assert len(packed.arguments) == len(abi.arguments)
    assert [int(a.value) for a in packed.arguments] == [
        idx + 1 for idx in range(len(abi.arguments))
    ]

    missing = dict(sample_values)
    missing.pop(abi.arguments[0].name)
    with pytest.raises(ValueError, match="missing"):
        abi.pack(missing)

    extra = dict(sample_values)
    extra["unexpected_extra_field"] = 0
    with pytest.raises(ValueError, match="unknown"):
        abi.pack(extra)


def test_batched_bwd_hip_launch_geometry_matches_fixed_kernel_contract() -> None:
    # Regression guard for the old broken (32, 4, 1) / (8, 16, 8) launch geometry.
    key = ProblemKey(Operation.BATCHED_BWD, "Q8_0", 2048, 1024, 4096, groups=8)
    resolved = select_kernel(key, MMQ_HIP)
    plan = resolved.plan
    assert plan.symbol == "grouped_bwd_tuned_fixed_q8_0_g8_k4096_mt192_nt64"
    assert plan.block == (128, 1, 1)
    assert plan.grid() == (64, 11, 8)


def test_generated_bundle_header_matches_launch_plans() -> None:
    header = GENERATED_HEADER_PATH.read_text(encoding="utf-8")
    symbol_match = re.search(r"kKernelSymbols\{\{(.*?)\}\};", header, flags=re.DOTALL)
    assert symbol_match is not None
    symbols = re.findall(r'"([^"]+)"', symbol_match.group(1))

    mmq_section = header.split("kMmqDeployments", 1)[1].split("kMmbDeployments", 1)[0]
    mmq_rows = re.findall(
        r"\{(" + r",\s*".join([r"\d+"] * 20) + r")\}",
        mmq_section,
    )
    deployments = public_mmq_deployments()
    assert len(mmq_rows) == len(deployments)
    for row_str, item in zip(mmq_rows, deployments, strict=True):
        vals = [int(v.strip()) for v in row_str.split(",")]
        plan = item.plan
        assert symbols[vals[6]] == item.symbol
        assert vals[7] == plan.grid_x
        assert vals[8] == plan.grid_y
        assert vals[9] == plan.grid_z
        assert (vals[10], vals[11], vals[12]) == plan.block
        assert vals[13] == plan.dynamic_shared_bytes
        assert vals[14] == plan.row_task_rows
        assert vals[15] == plan.row_task_capacity
        assert vals[16] == plan.grid_y_scale
        assert vals[18] == plan.split_slices
        assert vals[19] == plan.split_chunk

    mmb_section = header.split("kMmbDeployments", 1)[1]
    mmb_rows = re.findall(
        r"\{(" + r",\s*".join([r"\d+"] * 11) + r")\}",
        mmb_section,
    )
    mmb_entries = mmb_hip_catalog()
    assert len(mmb_rows) == len(mmb_entries)
    for row_str, entry in zip(mmb_rows, mmb_entries, strict=True):
        vals = [int(v.strip()) for v in row_str.split(",")]
        rows = 65536 if entry.shape_wide else (entry.m_min or 16384)
        key = ProblemKey(
            entry.operation,
            entry.quant_type,
            rows,
            entry.out_features,
            entry.in_features,
        )
        plan = select_kernel(key, MMB_HIP).plan
        assert symbols[vals[6]] == entry.symbol
        assert vals[7] == plan.grid_x
        assert vals[8] == plan.block[0]
        assert vals[9] == plan.row_task_rows
