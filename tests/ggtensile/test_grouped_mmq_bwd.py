from dataclasses import replace
from pathlib import Path

import pytest

from tools.abi import GROUPED_BWD_ABI
from tools.ggtensile.campaign import load_catalog
from tools.ggtensile.family_registry import (
    emission_plan_for_instance,
    instance_hash,
    instance_name,
    launch_for_instance,
    mapping_for_instance,
    parse_instance,
)
from tools.ggtensile.grouped_mmq_bwd_physical import (
    derive_grouped_backward_physical_plan,
)
from tools.ggtensile.grouped_mmq_bwd_spec import (
    DerivedGroupedBackwardState,
    GroupedBackwardKernelSpec,
    GroupedBackwardOwnership,
    GroupedBackwardRowTail,
)
from tools.ggtensile.identity import KernelFamily
from tools.ggtensile.inspection import inspect_artifact
from tools.ggtensile.mmq_bwd_spec import (
    BackwardBitfieldShiftPlacement,
    BackwardExtraction,
    BackwardMetadataLoad,
)
from tools.ggtensile.model import (
    GroupedBackwardProblem,
    KernelInstance,
    ProblemSize,
    ProblemType,
)
from tools.ggtensile.schema import SchemaError
from tools.ggtensile.toolchain import Toolchain
from tools.ggtensile.validation import validate_grouped_backward_solution
from tools.launch_plan import plan_for_ggtensile_instance
from tools.schema import Operation

_CONFIG = Path(__file__).resolve().parents[2] / "tools/ggtensile/configs"
_CATALOG_INSTANCE = (
    load_catalog(_CONFIG / "mmq_grouped_bwd_q4_k_catalog.json").entries[1].instance
)
assert isinstance(_CATALOG_INSTANCE.kernel_spec, GroupedBackwardKernelSpec)
_PILOT_SPEC = replace(
    _CATALOG_INSTANCE.kernel_spec,
    compute=replace(
        _CATALOG_INSTANCE.kernel_spec.compute,
        pipeline=replace(
            _CATALOG_INSTANCE.kernel_spec.compute.pipeline,
            global_read_prefetch=1,
            iteration=replace(
                _CATALOG_INSTANCE.kernel_spec.compute.pipeline.iteration,
                prefetch_activation=False,
                interleave_wmma_waits=False,
            ),
        ),
        memory=replace(
            _CATALOG_INSTANCE.kernel_spec.compute.memory,
            lds_pad_b=0,
        ),
        decode=replace(
            _CATALOG_INSTANCE.kernel_spec.compute.decode,
            dependency_width=1,
        ),
    ),
    ownership=GroupedBackwardOwnership.from_mapping(
        {"Kind": "Serial", "EmptyTilePolicy": "Suppress"}
    ),
    row_tail=GroupedBackwardRowTail.from_mapping({"Kind": "Masked"}),
)


def _key(rows: int | None = None, quant_type: str = "Q4_K") -> KernelInstance:
    if quant_type == "Q2_K":
        problem = GroupedBackwardProblem(
            quant_type, 12_288 if rows is None else rows, 4096, 2048
        )
    else:
        problem = GroupedBackwardProblem(
            quant_type, 16_384 if rows is None else rows, 2048, 512
        )
    spec = _PILOT_SPEC
    if quant_type == "Q5_K":
        spec = replace(
            spec,
            compute=replace(
                spec.compute,
                decode=replace(
                    spec.compute.decode,
                    extraction=BackwardExtraction.Packed,
                    bitfield_shift_placement=BackwardBitfieldShiftPlacement.Inline,
                    metadata_load=BackwardMetadataLoad.Scalar,
                ),
            ),
        )
    return KernelInstance.for_gfx1151(
        KernelFamily.GroupedBackward,
        ProblemType.grouped_mmq_backward(quant_type),
        problem,
        spec,
    )


def _spec(key: KernelInstance) -> GroupedBackwardKernelSpec:
    assert isinstance(key.kernel_spec, GroupedBackwardKernelSpec)
    return key.kernel_spec


def _with_spec(key: KernelInstance, spec: GroupedBackwardKernelSpec) -> KernelInstance:
    return replace(key, kernel_spec=spec)


def _mixed_key(rows: int = 16_384) -> KernelInstance:
    base = _key(rows)
    spec = _spec(base)
    compute = replace(
        spec.compute,
        pipeline=replace(
            spec.compute.pipeline,
            global_read_prefetch=2,
            iteration=replace(
                spec.compute.pipeline.iteration,
                prefetch_activation=True,
                interleave_wmma_waits=True,
            ),
        ),
        memory=replace(spec.compute.memory, lds_pad_b=8),
        decode=replace(spec.compute.decode, dependency_width=4),
    )
    return _with_spec(
        base,
        replace(
            spec,
            compute=compute,
            row_tail=GroupedBackwardRowTail.from_mapping(
                {"Kind": "SecondaryTile", "ThresholdRows": 64, "TileRows": 64}
            ),
        ),
    )


def _problem(key: KernelInstance) -> GroupedBackwardProblem:
    assert isinstance(key.problem, GroupedBackwardProblem)
    return key.problem


def _validate(key: KernelInstance) -> None:
    validate_grouped_backward_solution(_problem(key), _spec(key))


def _state(key: KernelInstance) -> DerivedGroupedBackwardState:
    return DerivedGroupedBackwardState.from_problem_spec(_problem(key), _spec(key))


def _writer(key: KernelInstance, _toolchain: Toolchain | None = None):
    return emission_plan_for_instance(key)


def test_grouped_backward_identity_roundtrip_and_formula_compatible_rows() -> None:
    first = _key()
    assert parse_instance(mapping_for_instance(first)) == first
    _validate(first)
    assert instance_name(first).startswith("grouped_mmq_bwd_q4_k_")
    for rows in (16_384, 65_536, 262_144):
        _validate(_key(rows))
    for rows in (16_383, 32_768, 262_145):
        key = _key(rows)
        assert parse_instance(mapping_for_instance(key)) == key
        _validate(key)


def test_grouped_backward_q2_identity_and_source() -> None:
    for rows in (12_288, 49_152, 196_608):
        _validate(_key(rows, "Q2_K"))
    for rows in (12_287, 16_384, 196_609):
        key = _key(rows, "Q2_K")
        assert parse_instance(mapping_for_instance(key)) == key
        _validate(key)

    q2 = _key(quant_type="Q2_K")
    assert parse_instance(mapping_for_instance(q2)) == q2
    _validate(q2)
    assert "grouped_mmq_bwd_q2_k" in instance_name(q2)
    state = _state(q2)
    assert state.contract.quant_format.block_bytes == 84

    physical = derive_grouped_backward_physical_plan(state)
    source = _writer(q2, Toolchain.discover()).render()
    assert "GGTensile Q2_K grouped MMQ backward" in source
    assert "Decode Q2_K two-bit payload" in source
    assert f"s_cmp_lg_u32 s{physical.route.bytes_per_expert}, 2752512" in source
    assert (
        f"s_lshl_b32 s{physical.route.route_output_bytes}, "
        f"s{physical.route.route_rows}, 13" in source
    )
    assert source.count("v_wmma_f32_16x16x16_bf16") == 32
    assert source.count("s_barrier") == 2


def test_grouped_backward_q2_dependency_batch_identity_and_source() -> None:
    key = _key(quant_type="Q2_K")
    spec = _spec(key)
    candidate = replace(
        key,
        kernel_spec=replace(
            spec,
            compute=replace(
                spec.compute,
                decode=replace(spec.compute.decode, dependency_width=4),
            ),
        ),
    )
    assert parse_instance(mapping_for_instance(candidate)) == candidate
    _validate(candidate)
    spec = mapping_for_instance(candidate)["KernelSpec"]
    assert isinstance(spec, dict)
    compute = spec["Compute"]
    assert isinstance(compute, dict)
    assert compute["Decode"] == {"DecodeDependencyWidth": 4}

    physical = derive_grouped_backward_physical_plan(_state(candidate)).primary
    assert physical.dependency_decode.dependency_width == 4
    values = physical.dependency_decode.value_registers
    assert values == tuple(physical.registers.valu_b + 2 * slot for slot in range(4))

    source = _writer(candidate, Toolchain.discover()).render()
    conversions = [
        source.index(f"v_cvt_f32_ubyte{slot}_e32 v{value}")
        for slot, value in enumerate(values)
    ]
    first_fma = source.index(f"v_fma_f32 v{values[0]}", conversions[-1])
    assert max(conversions) < first_fma


def test_grouped_backward_q5_identity_and_source() -> None:
    q4 = _key()
    q5 = _key(quant_type="Q5_K")
    assert parse_instance(mapping_for_instance(q5)) == q5
    _validate(q5)
    assert instance_hash(q4) != instance_hash(q5)
    assert "grouped_mmq_bwd_q5_k" in instance_name(q5)
    state = _state(q5)
    assert state.contract.quant_format.block_bytes == 176

    physical = derive_grouped_backward_physical_plan(state)
    source = _writer(q5, Toolchain.discover()).render()
    assert "GGTensile Q5_K grouped MMQ backward" in source
    assert "Build Q5_K payload and scale-byte addresses." in source
    assert "Decode Q5_K low nibbles and high payload bits into LDS." in source
    assert f"s_cmp_lg_u32 s{physical.route.bytes_per_expert}, 720896" in source
    assert source.count("v_wmma_f32_16x16x16_bf16") == 32
    assert source.count("s_barrier") == 2


def test_grouped_backward_accepts_formula_compatible_noncatalog_shape() -> None:
    key = replace(
        _key(12_345), problem=GroupedBackwardProblem("Q4_K", 12_345, 1024, 1024)
    )
    assert parse_instance(mapping_for_instance(key)) == key
    _validate(key)
    state = _state(key)
    assert state.contract.problem_size == ProblemSize(12_345, 1024, 1024)


def test_grouped_backward_rejects_incomplete_formula_dimensions() -> None:
    with pytest.raises(SchemaError, match="quant blocks"):
        _state(
            replace(_key(), problem=GroupedBackwardProblem("Q4_K", 16_384, 2048, 513))
        )
    with pytest.raises(SchemaError, match="DepthU32"):
        _state(
            replace(_key(), problem=GroupedBackwardProblem("Q4_K", 16_384, 2049, 512))
        )


def test_grouped_backward_iq2_s_identity_source_and_inspection(tmp_path) -> None:
    for rows in (16_384, 65_536, 262_144):
        _validate(_key(rows, "IQ2_S"))
    for rows in (16_383, 32_768, 262_145):
        key = _key(rows, "IQ2_S")
        assert parse_instance(mapping_for_instance(key)) == key
        _validate(key)

    key = _key(quant_type="IQ2_S")
    assert parse_instance(mapping_for_instance(key)) == key
    assert "grouped_mmq_bwd_iq2_s" in instance_name(key)
    state = _state(key)
    assert state.contract.quant_format.block_bytes == 82

    physical = derive_grouped_backward_physical_plan(state)
    codebook = physical.primary.registers.codebook_base
    input_half = physical.primary.registers.input_half
    toolchain = Toolchain.discover()
    writer = _writer(key, toolchain)
    source = writer.render()
    assert "GGTensile IQ2_S grouped MMQ backward" in source
    assert "Map each lane to one IQ2_S aligned 16-value group." in source
    assert "Decode IQ2_S codebook values and signed scales into LDS." in source
    assert f"s_getpc_b64 s[{codebook}:{codebook + 1}]" in source
    assert f"s_mov_b32 s{input_half}, 0x03020100" in source
    assert f"s_cmp_lg_u32 s{physical.route.bytes_per_expert}, 335872" in source
    assert source.count("global_load_b64") == 0
    assert source.count("ds_load_b64") == 4
    assert "Stage the IQ2_S codebook once in disjoint LDS." in source
    assert source.count("v_perm_b32") >= 8
    assert "buffer_store_b64" in source
    assert source.count(".quad") == 256
    assert ".size .LGGTensileIQ2SGrid, 8192" in source

    assembly = tmp_path / "iq2_s.s"
    object_path = tmp_path / "iq2_s.o"
    code_object = tmp_path / "iq2_s.hsaco"
    writer.write(assembly)
    toolchain.assemble(assembly, object_path)
    toolchain.link(object_path, code_object)
    result = inspect_artifact(key, code_object, toolchain)
    assert result.vgpr_count == 196
    assert result.sgpr_count == 30
    assert result.lds_num_bytes == 16384
    assert result.private_segment_bytes == 0
    assert result.vgpr_spill_count == 0
    assert result.sgpr_spill_count == 0
    assert result.wmma_count == 32
    assert result.barrier_count == 3


def test_grouped_backward_rejects_unsupported_quant_type() -> None:
    with pytest.raises(ValueError, match="does not implement"):
        ProblemType.grouped_mmq_backward("Q3_K")


def test_grouped_backward_secondary_tail_roundtrip_and_schema() -> None:
    key = _mixed_key()
    assert parse_instance(mapping_for_instance(key)) == key
    mapping = mapping_for_instance(key)
    spec = mapping["KernelSpec"]
    assert isinstance(spec, dict)
    ownership = spec["Ownership"]
    assert isinstance(ownership, dict)
    assert ownership == {"Kind": "Serial", "EmptyTilePolicy": "Suppress"}
    spec["RowTail"] = {
        "Kind": "SecondaryTile",
        "ThresholdRows": "96",
        "TileRows": 48,
    }
    with pytest.raises(SchemaError, match="RowTail"):
        parse_instance(mapping)


def _parameterized_key() -> KernelInstance:
    base = _key()
    spec = _spec(base)
    compute = replace(
        spec.compute,
        geometry=replace(
            spec.compute.geometry,
            matrix_instruction=(16, 16, 16, 1, 1, 4, 4, 4, 1),
            macro_tile0=256,
            macro_tile1=64,
        ),
        pipeline=replace(
            spec.compute.pipeline,
            global_read_prefetch=2,
            iteration=replace(
                spec.compute.pipeline.iteration,
                prefetch_activation=True,
                interleave_wmma_waits=True,
            ),
        ),
        memory=replace(spec.compute.memory, lds_pad_b=8),
        decode=replace(spec.compute.decode, dependency_width=4),
    )
    return replace(
        base,
        kernel_spec=replace(
            spec,
            compute=compute,
            row_tail=GroupedBackwardRowTail.from_mapping(
                {"Kind": "SecondaryTile", "ThresholdRows": 96, "TileRows": 128}
            ),
        ),
    )


def test_grouped_backward_parameterized_tail_roundtrip() -> None:
    key = _parameterized_key()
    mapping = mapping_for_instance(key)
    assert parse_instance(mapping) == key
    _validate(key)
    spec = mapping["KernelSpec"]
    assert isinstance(spec, dict)
    row_tail = spec["RowTail"]
    assert row_tail == {
        "Kind": "SecondaryTile",
        "ThresholdRows": 96,
        "TileRows": 128,
    }


def test_grouped_backward_parameterized_tail_build_and_inspect(tmp_path) -> None:
    key = _parameterized_key()
    toolchain = Toolchain.discover()
    assembly = tmp_path / "parameterized.s"
    object_path = tmp_path / "parameterized.o"
    code_object = tmp_path / "parameterized.hsaco"
    writer = _writer(key, toolchain)
    writer.write(assembly)
    toolchain.assemble(assembly, object_path)
    toolchain.link(object_path, code_object)
    result = inspect_artifact(key, code_object, toolchain)
    assert result.vgpr_count == 234
    assert result.sgpr_count == 28
    assert result.lds_num_bytes == 5120
    assert result.wmma_count == 48
    assert result.barrier_count == 4


@pytest.mark.parametrize(
    ("threshold_rows", "tile_rows"),
    ((0, 64), (65, 64), (96, 48)),
)
def test_grouped_backward_parameterized_tail_rejects_incompatible_geometry(
    threshold_rows: int, tile_rows: int
) -> None:
    base = _key()
    spec = _spec(base)
    mapping = mapping_for_instance(base)
    spec = mapping["KernelSpec"]
    assert isinstance(spec, dict)
    spec["RowTail"] = {
        "Kind": "SecondaryTile",
        "ThresholdRows": threshold_rows,
        "TileRows": tile_rows,
    }
    with pytest.raises(SchemaError):
        parse_instance(mapping)


def test_grouped_backward_mixed_tail_source_is_namespaced() -> None:
    key = _mixed_key()
    source = _writer(key, Toolchain.discover()).render()
    labels = tuple(
        line.strip() for line in source.splitlines() if line.startswith(".L")
    )
    assert len(labels) == len(set(labels))
    assert source.count("v_wmma_f32_16x16x16_bf16") == 48
    assert source.count("s_barrier") == 4
    assert source.count(".LDepthULoop:") == 1
    assert source.count(".LDepthULoopTail:") == 1
    assert source.count(".LScaleOdd:") == 1
    assert source.count(".LScaleOddTail:") == 1
    assert "v_mov_b32 v127, v207" in source


def test_grouped_backward_mixed_tail_rejects_invalid_primary_geometry() -> None:
    pilot = _PILOT_SPEC
    invalid = replace(
        _key(),
        kernel_spec=replace(
            pilot,
            row_tail=GroupedBackwardRowTail.from_mapping(
                {"Kind": "SecondaryTile", "ThresholdRows": 64, "TileRows": 64}
            ),
            compute=replace(
                pilot.compute,
                geometry=replace(pilot.compute.geometry, macro_tile0=64),
            ),
        ),
    )
    with pytest.raises(ValueError):
        _validate(invalid)


def test_grouped_backward_secondary_tail_rejects_work_group_mapping() -> None:
    key = _mixed_key()
    spec = _spec(key)
    mapped = replace(
        key,
        kernel_spec=replace(
            spec,
            compute=replace(
                spec.compute,
                geometry=replace(spec.compute.geometry, work_group_mapping=2),
            ),
        ),
    )
    with pytest.raises(ValueError):
        _validate(mapped)


def test_grouped_backward_rejects_unknown_ownership_and_decodes_mapping() -> None:
    mapping = mapping_for_instance(_key())
    spec = mapping["KernelSpec"]
    assert isinstance(spec, dict)
    ownership = spec["Ownership"]
    assert isinstance(ownership, dict)
    ownership["Kind"] = "ImplicitTasks"
    with pytest.raises(SchemaError, match="ownership"):
        parse_instance(mapping)

    spec = _spec(_key())
    mapped = replace(
        _key(),
        kernel_spec=replace(
            spec,
            compute=replace(
                spec.compute,
                geometry=replace(spec.compute.geometry, work_group_mapping=2),
            ),
        ),
    )
    _validate(mapped)
    assert launch_for_instance(mapped).grid == (8, 256, 1)
    mapped_physical = derive_grouped_backward_physical_plan(_state(mapped))
    source = _writer(mapped, Toolchain.discover()).render()
    assert "Decode WGM-packed grid X into N and an M-task lane." in source
    assert f"s_and_b32 s{mapped_physical.primary.registers.input_half}, s2, 1" in source
    assert "s_lshr_b32 s2, s2, 1" in source
    assert "s_add_u32 s2, s2, 2" in source
    assert f"s_mul_i32 s{mapped_physical.route.tile_end}, s4, 2" not in source

    invalid = replace(
        mapped,
        kernel_spec=replace(
            _spec(mapped),
            compute=replace(
                _spec(mapped).compute,
                geometry=replace(
                    _spec(mapped).compute.geometry,
                    work_group_mapping=3,
                ),
            ),
        ),
    )
    with pytest.raises(ValueError):
        _validate(invalid)


@pytest.mark.parametrize(
    ("ownership", "split_factor"),
    (
        ("SplitRoutes2", 2),
        ("SplitRoutes4", 4),
        ("SplitRoutes8", 8),
        ("SplitRoutes16", 16),
        ("SplitRoutes32", 32),
    ),
)
def test_grouped_backward_split_route_identity_and_source(
    ownership: str, split_factor: int
) -> None:
    pilot = _PILOT_SPEC
    key = _with_spec(
        _key(),
        replace(
            pilot,
            ownership=GroupedBackwardOwnership.from_mapping(
                {
                    "Kind": "RouteSplit",
                    "RouteSplitFactor": split_factor,
                    "EmptyTilePolicy": "Suppress",
                }
            ),
        ),
    )
    assert parse_instance(mapping_for_instance(key)) == key
    _validate(key)

    physical = derive_grouped_backward_physical_plan(_state(key))
    source = _writer(key, Toolchain.discover()).render()
    assert ".amdhsa_system_sgpr_workgroup_id_z 1" in source
    assert "s_mov_b32 s2, s4" in source
    assert f"s_add_u32 s2, s2, {split_factor}" in source
    assert (
        f"s_cmp_ge_u32 s{physical.route.tile_end}, s{physical.route.route_rows}"
        in source
    )


def test_grouped_split64_route_ownership_is_format_neutral() -> None:
    iq2 = _key(quant_type="IQ2_S")
    split64 = _with_spec(
        iq2,
        replace(
            _spec(iq2),
            ownership=GroupedBackwardOwnership.from_mapping(
                {
                    "Kind": "RouteSplit",
                    "RouteSplitFactor": 64,
                    "EmptyTilePolicy": "Suppress",
                }
            ),
        ),
    )
    _validate(split64)
    assert parse_instance(mapping_for_instance(split64)) == split64
    source = _writer(split64, Toolchain.discover()).render()
    assert ".amdhsa_system_sgpr_workgroup_id_z 1" in source
    assert "s_add_u32 s2, s2, 64" in source

    q4 = _key()
    q4_split64 = _with_spec(
        q4,
        replace(
            _spec(q4),
            ownership=GroupedBackwardOwnership.from_mapping(
                {
                    "Kind": "RouteSplit",
                    "RouteSplitFactor": 64,
                    "EmptyTilePolicy": "Suppress",
                }
            ),
        ),
    )
    _validate(q4_split64)


def test_grouped_backward_runtime_launch_configuration_uses_typed_geometry() -> None:
    key = _key()
    plan = plan_for_ggtensile_instance(Operation.GROUPED_BWD, key)
    assert (plan.grid(7), plan.block, plan.dynamic_shared_bytes) == (
        (4, 7, 1),
        (32, 4, 1),
        0,
    )


def test_grouped_backward_physical_plan_is_deterministic() -> None:
    state = _state(_key())
    first = derive_grouped_backward_physical_plan(state)
    second = derive_grouped_backward_physical_plan(state)
    assert first == second
    assert first.primary.resources.vgprs == 192
    assert first.primary.resources.sgprs == 28
    assert first.primary.resources.lds_bytes == 8192
    assert first.primary.resources.private_bytes == 0
    assert first.route.grad_output_srd % 4 == 0
    assert first.route.grad_input_srd % 4 == 0
    assert first.route.grad_output_srd != first.route.grad_input_srd


def test_grouped_backward_abi_matches_specialized_launcher() -> None:
    assert GROUPED_BWD_ABI.segment_size == 56
    assert GROUPED_BWD_ABI.metadata_arguments == (
        ("grad_output", 0, 8, "global_buffer", "bf16"),
        ("packed_weight", 8, 8, "global_buffer", "struct"),
        ("grad_input", 16, 8, "global_buffer", "bf16"),
        ("expert_indices", 24, 8, "global_buffer", "i64"),
        ("expert_offsets", 32, 8, "global_buffer", "i32"),
        ("num_experts", 40, 4, "by_value", "i32"),
        ("rows", 44, 4, "by_value", "i32"),
        ("bytes_per_expert", 48, 8, "by_value", "i64"),
    )


def test_grouped_backward_source_has_route_and_tail_guards() -> None:
    key = _key()
    physical = derive_grouped_backward_physical_plan(_state(key))
    route = physical.route
    source = _writer(key, Toolchain.discover()).render()
    assert "Load the routed 56-byte grouped backward ABI" in source
    assert f"s_cmp_lg_u32 s{route.num_experts}, 256" not in source
    assert f"s_cmp_lg_u32 s{route.rows}, 16384" in source
    assert f"s_cmp_lg_u32 s{route.bytes_per_expert}, 589824" in source
    assert (
        f"s_load_dwordx2 s[{route.expert}:{route.expert + 1}], "
        f"s[{route.expert_indices}:{route.expert_indices + 1}]" in source
    )
    assert (
        f"s_mul_hi_u32 s{route.pointer_temporary + 1}, "
        f"s{route.expert}, s{route.bytes_per_expert}" in source
    )
    assert f"s_mov_b32 s{route.grad_output_srd + 3}, 0x31016000" in source
    assert f"s_mov_b32 s{route.grad_input_srd + 3}, 0x31016000" in source
    assert "buffer_load_b128" in source
    assert "buffer_store_b64" in source
    assert "Count active 16-row M consumers for this wave and route tile." in source
    assert "s_cbranch_scc1 .LGroupedBackwardInactiveWave0" in source
    assert "s_cbranch_scc1 .LGroupedBackwardInactiveM1" in source
    assert "s_cbranch_scc1 .LGroupedBackwardInactiveStoreWave" in source
    assert source.count(".LGroupedBackwardRowTile:") == 1
    assert source.count("v_wmma_f32_16x16x16_bf16") == 32


def test_grouped_backward_build_is_deterministic_and_inspectable(tmp_path) -> None:
    key = _key()
    toolchain = Toolchain.discover()
    first = _writer(key, toolchain)
    second = _writer(key, toolchain)
    assert first.render() == second.render()

    assembly = tmp_path / "kernel.s"
    object_path = tmp_path / "kernel.o"
    code_object = tmp_path / "kernel.hsaco"
    first.write(assembly)
    toolchain.assemble(assembly, object_path)
    toolchain.link(object_path, code_object)
    result = inspect_artifact(key, code_object, toolchain)
    assert result.kernarg_segment_size == 56
    assert result.max_flat_workgroup_size == 128
    assert result.vgpr_count == 192
    assert result.sgpr_count == 28
    assert result.lds_num_bytes == 8192
    assert result.private_segment_bytes == 0
    assert result.vgpr_spill_count == 0
    assert result.sgpr_spill_count == 0
    assert result.wmma_count == 32
    assert result.barrier_count == 2


def test_grouped_backward_mixed_tail_inspection_counts(tmp_path) -> None:
    key = _mixed_key()
    toolchain = Toolchain.discover()
    assembly = tmp_path / "mixed.s"
    object_path = tmp_path / "mixed.o"
    code_object = tmp_path / "mixed.hsaco"
    writer = _writer(key, toolchain)
    writer.write(assembly)
    toolchain.assemble(assembly, object_path)
    toolchain.link(object_path, code_object)
    result = inspect_artifact(key, code_object, toolchain)
    assert result.vgpr_count == 208
    assert result.sgpr_count == 28
    assert result.lds_num_bytes == 10240
    assert result.private_segment_bytes == 0
    assert result.vgpr_spill_count == 0
    assert result.sgpr_spill_count == 0
    assert result.wmma_count == 48
    assert result.barrier_count == 4


def test_grouped_backward_device_row_tasks_round_trip_and_inspect(tmp_path) -> None:
    base = _key(rows=16_384, quant_type="Q4_K")
    spec = _spec(base)
    row_task = replace(
        base,
        kernel_spec=replace(
            spec,
            ownership=GroupedBackwardOwnership(
                "DeviceRowTasks",
                1,
                spec.ownership.empty_tile_policy,
                row_task_rows=spec.compute.geometry.macro_tile0,
            ),
        ),
    )
    assert parse_instance(mapping_for_instance(row_task)) == row_task
    _validate(row_task)
    toolchain = Toolchain.discover()
    assembly = tmp_path / "bwd_rt.s"
    object_path = tmp_path / "bwd_rt.o"
    code_object = tmp_path / "bwd_rt.hsaco"
    _writer(row_task, toolchain).write(assembly)
    toolchain.assemble(assembly, object_path)
    toolchain.link(object_path, code_object)
    result = inspect_artifact(row_task, code_object, toolchain)
    assert result.kernarg_segment_size == 64
    assert result.vgpr_spill_count == 0
    assert result.sgpr_spill_count == 0
