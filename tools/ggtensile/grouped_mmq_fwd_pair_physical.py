"""Deterministic physical ownership for paired grouped forward."""

from dataclasses import dataclass

from .grouped_mmq_fwd_pair_model import GroupedPairRouteOwnership
from .kernel_writer_assembly import RegisterAssignment, RegisterLifetime, RegisterRole
from .physical_resources import PhysicalResourceUsage
from .schema import require


def _fixed(
    name: str,
    width: int,
    first: int,
    first_stage: int,
    last_stage: int,
    alignment: int = 1,
) -> RegisterAssignment:
    return RegisterAssignment(
        RegisterRole(
            name,
            width,
            RegisterLifetime(first_stage, last_stage),
            alignment=alignment,
            minimum_register=first if alignment > 1 else 0,
        ),
        first,
    )


@dataclass(frozen=True)
class GroupedPairHalfLdsLayout:
    """Shared half-K LDS plane layout for paired grouped forward tiles."""

    activation_rows: int = 64

    def __post_init__(self) -> None:
        require(
            self.activation_rows in (64, 80),
            "failed requirement: self.activation_rows in (64, 80)",
        )

    @property
    def weight_rows(self) -> int:
        return 64

    @property
    def activation_row_stride(self) -> int:
        return 144

    @property
    def weight_row_stride(self) -> int:
        return 160

    @property
    def weight_scale_offset(self) -> int:
        return 128

    @property
    def activation_bytes(self) -> int:
        return self.activation_rows * self.activation_row_stride

    @property
    def weight_base(self) -> int:
        return self.activation_bytes

    @property
    def weight_bytes(self) -> int:
        return self.weight_rows * self.weight_row_stride

    @property
    def total_bytes(self) -> int:
        return self.activation_bytes + self.weight_bytes


@dataclass(frozen=True)
class GroupedPairCodebookVectorRegisterPlan:
    """Vector register ownership for paired codebook (IQ2_S / IQ2_XXS) tiles."""

    sums_first: RegisterAssignment
    sums_second: RegisterAssignment
    activation_stage: RegisterAssignment
    producer_d: RegisterAssignment
    producer_qh: RegisterAssignment
    producer_scales: RegisterAssignment
    producer_indices: RegisterAssignment
    producer_signs: RegisterAssignment
    codebook_payload: RegisterAssignment
    decoded_payload: RegisterAssignment
    decode_auxiliary: RegisterAssignment
    producer_address: RegisterAssignment
    producer_lds_address: RegisterAssignment
    c: RegisterAssignment
    weight_payload: RegisterAssignment
    activation_payload: RegisterAssignment
    weight_scales: RegisterAssignment
    zero_accumulator: RegisterAssignment
    temporary: RegisterAssignment
    weight_scale_address: RegisterAssignment
    output_address: RegisterAssignment
    weight_address: RegisterAssignment
    activation_lds_address: RegisterAssignment
    activation_read_address: RegisterAssignment
    weight_lds_address: RegisterAssignment
    lane: RegisterAssignment
    wave: RegisterAssignment
    activation_scale: RegisterAssignment
    register_count: int
    declared_vgprs: int

    @classmethod
    def allocate(cls, row_tile: int = 64) -> "GroupedPairCodebookVectorRegisterPlan":
        require(row_tile in (64, 80), "failed requirement: row_tile in (64, 80)")
        if row_tile == 64:
            sums_width = 32
            stage_width = 18
            m_tiles = 4
            declared_vgprs = 148
        else:
            sums_width = 40
            stage_width = 24
            m_tiles = 5
            declared_vgprs = 180
        stage_base = 2 * sums_width
        compute_base = stage_base + sums_width
        act_payload_width = 4 * m_tiles
        scales_base = compute_base + 4 + act_payload_width
        zero_base = scales_base + 8
        temp_base = zero_base + 8
        scale_addr_base = temp_base + 2
        addr_base = scale_addr_base + 4
        act_scale_base = addr_base + 6
        return cls(
            sums_first=_fixed("sums_first", sums_width, 0, 0, 5),
            sums_second=_fixed("sums_second", sums_width, sums_width, 0, 5),
            activation_stage=_fixed("activation_stage", stage_width, stage_base, 2, 2),
            producer_d=_fixed("producer_d", 1, stage_base, 1, 1),
            producer_qh=_fixed("producer_qh", 1, stage_base + 1, 1, 1),
            producer_scales=_fixed("producer_scales", 1, stage_base + 2, 1, 1),
            producer_indices=_fixed("producer_indices", 4, stage_base + 3, 1, 1),
            producer_signs=_fixed("producer_signs", 4, stage_base + 7, 1, 1),
            codebook_payload=_fixed("codebook_payload", 16, stage_base + 11, 1, 1),
            decoded_payload=_fixed("decoded_payload", 4, stage_base + 27, 1, 1),
            decode_auxiliary=_fixed("decode_auxiliary", 5, stage_base + 31, 1, 1),
            producer_address=_fixed("producer_address", 1, stage_base + 36, 1, 1),
            producer_lds_address=_fixed(
                "producer_lds_address", 1, stage_base + 37, 1, 1
            ),
            c=_fixed("c", sums_width, stage_base, 3, 3),
            weight_payload=_fixed("weight_payload", 4, compute_base, 3, 3),
            activation_payload=_fixed(
                "activation_payload", act_payload_width, compute_base + 4, 3, 3
            ),
            weight_scales=_fixed("weight_scales", 8, scales_base, 3, 3),
            zero_accumulator=_fixed("zero_accumulator", 8, zero_base, 0, 3),
            temporary=_fixed("temporary", 2, temp_base, 0, 5),
            weight_scale_address=_fixed(
                "weight_scale_address", 4, scale_addr_base, 0, 3
            ),
            output_address=_fixed("output_address", 1, compute_base, 5, 5),
            weight_address=_fixed("weight_address", 1, addr_base, 0, 5),
            activation_lds_address=_fixed(
                "activation_lds_address", 1, addr_base + 1, 0, 3
            ),
            activation_read_address=_fixed(
                "activation_read_address", 1, addr_base + 2, 0, 3
            ),
            weight_lds_address=_fixed("weight_lds_address", 1, addr_base + 3, 0, 3),
            lane=_fixed("lane", 1, addr_base + 4, 0, 5),
            wave=_fixed("wave", 1, addr_base + 5, 0, 5),
            activation_scale=_fixed("activation_scale", m_tiles, act_scale_base, 3, 3),
            register_count=act_scale_base + m_tiles,
            declared_vgprs=declared_vgprs,
        )


@dataclass(frozen=True)
class GroupedPairQ3KVectorRegisterPlan:
    """Vector register ownership for paired Q3_K J64 tiles."""

    sums_first: RegisterAssignment
    sums_second: RegisterAssignment
    activation_stage: RegisterAssignment
    producer_low_raw: RegisterAssignment
    producer_high_raw: RegisterAssignment
    producer_metadata: RegisterAssignment
    producer_high_raw_second: RegisterAssignment
    producer_metadata_second: RegisterAssignment
    decoded_payload: RegisterAssignment
    decode_payload_high: RegisterAssignment
    decode_scale_frontier: RegisterAssignment
    decode_scale_auxiliary_frontier: RegisterAssignment
    decode_auxiliary: RegisterAssignment
    decode_d: RegisterAssignment
    producer_address: RegisterAssignment
    producer_lds_address: RegisterAssignment
    c: RegisterAssignment
    weight_payload: RegisterAssignment
    activation_payload: RegisterAssignment
    weight_scales: RegisterAssignment
    zero_accumulator: RegisterAssignment
    temporary: RegisterAssignment
    weight_scale_address: RegisterAssignment
    output_address: RegisterAssignment
    weight_address: RegisterAssignment
    activation_lds_address: RegisterAssignment
    activation_read_address: RegisterAssignment
    weight_lds_address: RegisterAssignment
    lane: RegisterAssignment
    wave: RegisterAssignment
    activation_scale: RegisterAssignment
    register_count: int
    declared_vgprs: int

    @classmethod
    def allocate(cls) -> "GroupedPairQ3KVectorRegisterPlan":
        return cls(
            sums_first=_fixed("sums_first", 32, 0, 0, 5),
            sums_second=_fixed("sums_second", 32, 32, 0, 5),
            activation_stage=_fixed("activation_stage", 18, 64, 2, 2),
            producer_low_raw=_fixed("producer_low_raw", 4, 64, 1, 1),
            producer_high_raw=_fixed("producer_high_raw", 4, 148, 1, 3),
            producer_metadata=_fixed("producer_metadata", 4, 152, 1, 3),
            producer_high_raw_second=_fixed("producer_high_raw_second", 4, 156, 1, 3),
            producer_metadata_second=_fixed("producer_metadata_second", 4, 160, 1, 3),
            decoded_payload=_fixed("decoded_payload", 4, 68, 1, 1),
            decode_payload_high=_fixed("decode_payload_high", 4, 78, 1, 1),
            decode_scale_frontier=_fixed("decode_scale_frontier", 4, 78, 1, 1),
            decode_scale_auxiliary_frontier=_fixed(
                "decode_scale_auxiliary_frontier", 4, 82, 1, 1
            ),
            decode_auxiliary=_fixed("decode_auxiliary", 2, 72, 1, 1),
            decode_d=_fixed("decode_d", 1, 74, 1, 1),
            producer_address=_fixed("producer_address", 1, 76, 1, 1),
            producer_lds_address=_fixed("producer_lds_address", 1, 77, 1, 1),
            c=_fixed("c", 32, 64, 3, 3),
            weight_payload=_fixed("weight_payload", 4, 96, 3, 3),
            activation_payload=_fixed("activation_payload", 16, 100, 3, 3),
            weight_scales=_fixed("weight_scales", 8, 116, 3, 3),
            zero_accumulator=_fixed("zero_accumulator", 8, 124, 0, 3),
            temporary=_fixed("temporary", 2, 132, 0, 5),
            weight_scale_address=_fixed("weight_scale_address", 4, 134, 0, 3),
            output_address=_fixed("output_address", 1, 96, 5, 5),
            weight_address=_fixed("weight_address", 1, 138, 0, 5),
            activation_lds_address=_fixed("activation_lds_address", 1, 139, 0, 3),
            activation_read_address=_fixed("activation_read_address", 1, 140, 0, 3),
            weight_lds_address=_fixed("weight_lds_address", 1, 141, 0, 3),
            lane=_fixed("lane", 1, 142, 0, 5),
            wave=_fixed("wave", 1, 143, 0, 5),
            activation_scale=_fixed("activation_scale", 4, 144, 3, 3),
            register_count=164,
            declared_vgprs=164,
        )


GroupedPairVectorRegisterPlan = (
    GroupedPairCodebookVectorRegisterPlan | GroupedPairQ3KVectorRegisterPlan
)


def _common_pair_scalar_assignments(
    *,
    index_role_name: str,
) -> dict[str, RegisterAssignment]:
    return {
        "kernarg": _fixed("kernarg", 2, 0, 0, 5, alignment=2),
        "workgroup_tile": _fixed("workgroup_tile", 1, 2, 0, 5),
        "gemm_index": _fixed(index_role_name, 1, 3, 0, 5),
        "weights_first": _fixed("weights_first", 2, 4, 0, 5, alignment=2),
        "weights_second": _fixed("weights_second", 2, 6, 0, 5, alignment=2),
        "activations": _fixed("activations", 2, 8, 0, 5, alignment=2),
        "output_first": _fixed("output_first", 2, 10, 0, 5, alignment=2),
        "output_second": _fixed("output_second", 2, 12, 0, 5, alignment=2),
        "row_start": _fixed("row_start", 1, 28, 1, 5),
        "activation_plane_stride": _fixed("activation_plane_stride", 1, 29, 1, 5),
        "packed_block_offset": _fixed("packed_block_offset", 1, 30, 1, 4),
        "loop_counter": _fixed("loop_counter", 1, 31, 1, 4),
        "pointer_offset": _fixed("pointer_offset", 2, 32, 0, 0),
        "exec_mask": _fixed("exec_mask", 1, 32, 2, 5),
        "group_offset": _fixed("group_offset", 1, 34, 2, 4),
        "activation_plane_end": _fixed("activation_plane_end", 1, 35, 1, 4),
        "row_tile_end": _fixed("row_tile_end", 1, 36, 1, 5),
        "row_tile_rows": _fixed("row_tile_rows", 1, 37, 1, 5),
        "grid_base": _fixed("grid_base", 2, 42, 0, 5, alignment=2),
    }


@dataclass(frozen=True)
class GroupedPairSerialScalarRegisterPlan:
    """Scalar register ownership for serial-route paired grouped forward."""

    kernarg: RegisterAssignment
    workgroup_tile: RegisterAssignment
    gemm_index: RegisterAssignment
    weights_first: RegisterAssignment
    weights_second: RegisterAssignment
    activations: RegisterAssignment
    output_first: RegisterAssignment
    output_second: RegisterAssignment
    expert_indices: RegisterAssignment
    expert_offsets: RegisterAssignment
    num_experts: RegisterAssignment
    nrows_weight: RegisterAssignment
    nrows_activation: RegisterAssignment
    blocks_per_weight_row: RegisterAssignment
    bytes_per_expert: RegisterAssignment
    row_begin: RegisterAssignment
    row_end: RegisterAssignment
    expert: RegisterAssignment
    route_offset: RegisterAssignment
    row_start: RegisterAssignment
    activation_plane_stride: RegisterAssignment
    packed_block_offset: RegisterAssignment
    loop_counter: RegisterAssignment
    pointer_offset: RegisterAssignment
    exec_mask: RegisterAssignment
    group_offset: RegisterAssignment
    activation_plane_end: RegisterAssignment
    row_tile_end: RegisterAssignment
    row_tile_rows: RegisterAssignment
    grid_base: RegisterAssignment
    register_count: int
    declared_sgprs: int

    @classmethod
    def allocate(cls) -> "GroupedPairSerialScalarRegisterPlan":
        assignments = _common_pair_scalar_assignments(index_role_name="gemm_index")
        assignments.update(
            expert_indices=_fixed("expert_indices", 2, 14, 0, 5, alignment=2),
            expert_offsets=_fixed("expert_offsets", 2, 16, 0, 5, alignment=2),
            num_experts=_fixed("num_experts", 1, 18, 0, 5),
            nrows_weight=_fixed("nrows_weight", 1, 19, 0, 5),
            nrows_activation=_fixed("nrows_activation", 1, 20, 0, 5),
            blocks_per_weight_row=_fixed("blocks_per_weight_row", 1, 21, 0, 5),
            bytes_per_expert=_fixed("bytes_per_expert", 2, 22, 0, 5, alignment=2),
            row_begin=_fixed("row_begin", 1, 24, 0, 5),
            row_end=_fixed("row_end", 1, 25, 0, 5),
            expert=_fixed("expert", 2, 26, 0, 5, alignment=2),
            route_offset=_fixed("route_offset", 1, 28, 0, 0),
        )
        return cls(**assignments, register_count=44, declared_sgprs=44)


@dataclass(frozen=True)
class GroupedPairRowTaskScalarRegisterPlan:
    """Scalar register ownership for device-row-task paired grouped forward."""

    kernarg: RegisterAssignment
    workgroup_tile: RegisterAssignment
    gemm_index: RegisterAssignment
    weights_first: RegisterAssignment
    weights_second: RegisterAssignment
    activations: RegisterAssignment
    output_first: RegisterAssignment
    output_second: RegisterAssignment
    task_count: RegisterAssignment
    task_experts: RegisterAssignment
    task_row_starts: RegisterAssignment
    task_row_ends: RegisterAssignment
    nrows_activation: RegisterAssignment
    bytes_per_expert: RegisterAssignment
    row_begin: RegisterAssignment
    row_end: RegisterAssignment
    expert: RegisterAssignment
    route_offset: RegisterAssignment
    row_start: RegisterAssignment
    activation_plane_stride: RegisterAssignment
    packed_block_offset: RegisterAssignment
    loop_counter: RegisterAssignment
    pointer_offset: RegisterAssignment
    exec_mask: RegisterAssignment
    group_offset: RegisterAssignment
    activation_plane_end: RegisterAssignment
    row_tile_end: RegisterAssignment
    row_tile_rows: RegisterAssignment
    grid_base: RegisterAssignment
    register_count: int
    declared_sgprs: int

    @classmethod
    def allocate(cls) -> "GroupedPairRowTaskScalarRegisterPlan":
        assignments = _common_pair_scalar_assignments(index_role_name="task_index")
        assignments.update(
            task_count=_fixed("task_count", 2, 14, 0, 5, alignment=2),
            task_experts=_fixed("task_experts", 2, 16, 0, 5, alignment=2),
            task_row_starts=_fixed("task_row_starts", 2, 18, 0, 5, alignment=2),
            task_row_ends=_fixed("task_row_ends", 2, 20, 0, 5, alignment=2),
            nrows_activation=_fixed("nrows_activation", 1, 24, 0, 1),
            bytes_per_expert=_fixed("bytes_per_expert", 2, 26, 0, 0, alignment=2),
            row_begin=_fixed("row_begin", 1, 28, 0, 5),
            row_end=_fixed("row_end", 1, 23, 0, 5),
            expert=_fixed("expert", 1, 30, 0, 5),
            route_offset=_fixed("task_offset", 1, 31, 0, 0),
        )
        return cls(**assignments, register_count=44, declared_sgprs=44)


GroupedPairScalarRegisterPlan = (
    GroupedPairSerialScalarRegisterPlan | GroupedPairRowTaskScalarRegisterPlan
)


@dataclass(frozen=True)
class GroupedPairPhysicalPlan:
    layout: GroupedPairHalfLdsLayout
    registers: GroupedPairVectorRegisterPlan
    scalar_registers: GroupedPairScalarRegisterPlan
    resources: PhysicalResourceUsage


def grouped_pair_physical_plan(
    quant_type: str,
    route_ownership: GroupedPairRouteOwnership = GroupedPairRouteOwnership.SerialRoutes,
    row_tile: int = 64,
) -> GroupedPairPhysicalPlan:
    """Derive the unified physical plan for paired IQ2_S, IQ2_XXS, or Q3_K."""
    require(
        quant_type in {"IQ2_S", "IQ2_XXS", "Q3_K"},
        'failed requirement: quant_type in {"IQ2_S", "IQ2_XXS", "Q3_K"}',
    )
    layout = GroupedPairHalfLdsLayout(activation_rows=row_tile)
    vector: GroupedPairVectorRegisterPlan = (
        GroupedPairQ3KVectorRegisterPlan.allocate()
        if quant_type == "Q3_K"
        else GroupedPairCodebookVectorRegisterPlan.allocate(row_tile)
    )
    scalar: GroupedPairScalarRegisterPlan = (
        GroupedPairRowTaskScalarRegisterPlan.allocate()
        if route_ownership is GroupedPairRouteOwnership.DeviceRowTasks
        else GroupedPairSerialScalarRegisterPlan.allocate()
    )
    return GroupedPairPhysicalPlan(
        layout=layout,
        registers=vector,
        scalar_registers=scalar,
        resources=PhysicalResourceUsage(
            vector.declared_vgprs,
            scalar.declared_sgprs,
            layout.total_bytes,
        ),
    )
