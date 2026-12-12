"""Pure physical planning for MMQ forward assembly lowerings."""

from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from .kernel_writer_assembly import (
    DeterministicRegisterPlan,
    RegisterAssignment,
    RegisterLifetime,
    RegisterRole,
)
from .mmq_fwd_lds import (
    DecodedLdsLayout,
    Q3FullWeightTiledLdsLayout,
    SignedInt8CompactDepth32TiledLdsLayout,
    SignedInt8SmallMTiledLdsLayout,
    SignedInt8WaveNTiledLdsLayout,
)
from .mmq_fwd_physical_q6 import (
    Q6StructuredPhysicalPlan,
    q6_structured_physical_plan,
)
from .mmq_fwd_spec import (
    ForwardDataMovementPolicy,
    ForwardDecodeProducerPlan,
    ForwardKernelSpec,
    ForwardPipelinePolicy,
    forward_mechanism_contract,
)
from .physical_resources import PhysicalResourceUsage
from .schema import require


@dataclass(frozen=True)
class SignedInt8WaveNTiledLdsRegisterPlan:
    """Deterministic registers for the wave-N 128x64 signed-int8 LDS tile."""

    c: RegisterAssignment
    sums: RegisterAssignment
    weight_payload: RegisterAssignment
    activation_payloads: RegisterAssignment
    weight_scales: RegisterAssignment
    activation_scales: RegisterAssignment
    activation_scale_copies: RegisterAssignment
    zero_accumulator: RegisterAssignment
    weight_stage_payload: RegisterAssignment
    weight_scale_address: RegisterAssignment
    weight_address: RegisterAssignment
    activation_address: RegisterAssignment
    activation_lds_address: RegisterAssignment
    weight_lds_address: RegisterAssignment
    weight_stage_address: RegisterAssignment
    paired_weight_scale_address: RegisterAssignment
    weight_lane_offset: RegisterAssignment
    weight_payload_lds_address: RegisterAssignment
    weight_scale_lds_address: RegisterAssignment
    temporary: RegisterAssignment
    lane: RegisterAssignment
    wave: RegisterAssignment
    activation_row: RegisterAssignment
    activation_read_address: RegisterAssignment
    weight_row: RegisterAssignment
    output_address: RegisterAssignment
    store_auxiliary: RegisterAssignment
    register_count: int
    declared_vgprs: int

    @classmethod
    def allocate(cls):
        roles = {
            "c": RegisterRole("c", 16, RegisterLifetime(2, 3), minimum_register=0),
            "sums": RegisterRole(
                "sums", 64, RegisterLifetime(0, 5), minimum_register=16
            ),
            "weight_payload": RegisterRole(
                "weight_payload", 8, RegisterLifetime(1, 3), minimum_register=80
            ),
            "activation_payloads": RegisterRole(
                "activation_payloads",
                64,
                RegisterLifetime(1, 3),
                minimum_register=88,
            ),
            "weight_scales": RegisterRole(
                "weight_scales", 8, RegisterLifetime(1, 4), minimum_register=152
            ),
            "activation_scales": RegisterRole(
                "activation_scales", 8, RegisterLifetime(1, 3), minimum_register=160
            ),
            "zero_accumulator": RegisterRole(
                "zero_accumulator",
                8,
                RegisterLifetime(0, 4),
                minimum_register=168,
            ),
            "weight_stage_payload": RegisterRole(
                "weight_stage_payload", 8, RegisterLifetime(1, 1), minimum_register=0
            ),
            "weight_address": RegisterRole(
                "weight_address", 1, RegisterLifetime(0, 4), minimum_register=176
            ),
            "activation_address": RegisterRole(
                "activation_address", 1, RegisterLifetime(0, 4), minimum_register=177
            ),
            "activation_lds_address": RegisterRole(
                "activation_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=178,
            ),
            "weight_lds_address": RegisterRole(
                "weight_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=179,
            ),
            "weight_stage_address": RegisterRole(
                "weight_stage_address",
                1,
                RegisterLifetime(1, 1),
                minimum_register=8,
            ),
            "temporary": RegisterRole(
                "temporary", 1, RegisterLifetime(0, 5), minimum_register=180
            ),
            "lane": RegisterRole(
                "lane", 1, RegisterLifetime(0, 5), minimum_register=181
            ),
            "wave": RegisterRole(
                "wave", 1, RegisterLifetime(0, 5), minimum_register=182
            ),
            "activation_row": RegisterRole(
                "activation_row", 1, RegisterLifetime(0, 0), minimum_register=183
            ),
            "activation_read_address": RegisterRole(
                "activation_read_address",
                1,
                RegisterLifetime(1, 4),
                minimum_register=183,
            ),
            "weight_scale_address": RegisterRole(
                "weight_scale_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=184,
            ),
            "paired_weight_scale_address": RegisterRole(
                "paired_weight_scale_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=185,
            ),
            "weight_lane_offset": RegisterRole(
                "weight_lane_offset",
                1,
                RegisterLifetime(0, 4),
                minimum_register=186,
            ),
            "weight_payload_lds_address": RegisterRole(
                "weight_payload_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=187,
            ),
            "weight_scale_lds_address": RegisterRole(
                "weight_scale_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=188,
            ),
            # Odd register base preserves opposite VOPD bank parity against
            # even-aligned activation_scales (v160..v167).
            "activation_scale_copies": RegisterRole(
                "activation_scale_copies",
                2,
                RegisterLifetime(2, 3),
                minimum_register=189,
            ),
            "weight_row": RegisterRole(
                "weight_row", 1, RegisterLifetime(0, 0), minimum_register=10
            ),
            "output_address": RegisterRole(
                "output_address", 8, RegisterLifetime(5, 5), minimum_register=0
            ),
            "store_auxiliary": RegisterRole(
                "store_auxiliary", 1, RegisterLifetime(5, 5), minimum_register=176
            ),
        }
        order = tuple(roles)
        declared_vgprs = 192
        plan = DeterministicRegisterPlan.allocate(
            roles,
            order,
            max_registers=declared_vgprs,
        )
        assignments = {name: plan.assignment(name) for name in order}
        return cls(
            **assignments,
            register_count=plan.register_count,
            declared_vgprs=declared_vgprs,
        )


@dataclass(frozen=True)
class SignedInt8SmallMTiledLdsRegisterPlan:
    """Deterministic registers for exact M32/M64 signed-int8 LDS tiles."""

    c: RegisterAssignment
    sums: RegisterAssignment
    weight_payload: RegisterAssignment
    activation_payloads: RegisterAssignment
    weight_scales: RegisterAssignment
    activation_scales: RegisterAssignment
    activation_scale_copies: RegisterAssignment
    zero_accumulator: RegisterAssignment
    weight_stage_payload: RegisterAssignment
    weight_scale_address: RegisterAssignment
    weight_address: RegisterAssignment
    activation_address: RegisterAssignment
    activation_scale_stage_address: RegisterAssignment
    activation_lds_address: RegisterAssignment
    activation_scale_lds_address: RegisterAssignment
    weight_lds_address: RegisterAssignment
    weight_stage_address: RegisterAssignment
    paired_weight_scale_address: RegisterAssignment
    weight_lane_offset: RegisterAssignment
    weight_payload_lds_address: RegisterAssignment
    weight_scale_lds_address: RegisterAssignment
    temporary: RegisterAssignment
    lane: RegisterAssignment
    wave: RegisterAssignment
    activation_row: RegisterAssignment
    activation_group: RegisterAssignment
    activation_read_address: RegisterAssignment
    weight_row: RegisterAssignment
    output_address: RegisterAssignment
    store_auxiliary: RegisterAssignment
    register_count: int
    declared_vgprs: int

    @classmethod
    def allocate(cls, m_fragments: int):
        require(m_fragments in (2, 4), "failed requirement: m_fragments in (2, 4)")
        c_width = 16
        sums_width = 8 * m_fragments
        sums_base = c_width
        weight_payload_base = sums_base + sums_width
        activation_payload_base = weight_payload_base + 8
        weight_scales_base = activation_payload_base + sums_width
        activation_scales_base = weight_scales_base + 8
        scale_copies_base = activation_scales_base + m_fragments + 1
        zero_base = (scale_copies_base + 2 + 7) // 8 * 8
        address_base = zero_base + 8
        max_registers = 96 if m_fragments == 2 else 128
        roles = {
            "c": RegisterRole("c", c_width, RegisterLifetime(2, 3), minimum_register=0),
            "sums": RegisterRole(
                "sums",
                sums_width,
                RegisterLifetime(0, 5),
                minimum_register=sums_base,
            ),
            "weight_payload": RegisterRole(
                "weight_payload",
                8,
                RegisterLifetime(1, 3),
                minimum_register=weight_payload_base,
            ),
            "activation_payloads": RegisterRole(
                "activation_payloads",
                sums_width,
                RegisterLifetime(1, 3),
                minimum_register=activation_payload_base,
            ),
            "weight_scales": RegisterRole(
                "weight_scales",
                8,
                RegisterLifetime(1, 4),
                minimum_register=weight_scales_base,
            ),
            "activation_scales": RegisterRole(
                "activation_scales",
                m_fragments,
                RegisterLifetime(1, 3),
                minimum_register=activation_scales_base,
            ),
            "activation_scale_copies": RegisterRole(
                "activation_scale_copies",
                2,
                RegisterLifetime(2, 3),
                minimum_register=scale_copies_base,
            ),
            "zero_accumulator": RegisterRole(
                "zero_accumulator",
                8,
                RegisterLifetime(0, 4),
                alignment=8,
                minimum_register=zero_base,
            ),
            "weight_stage_payload": RegisterRole(
                "weight_stage_payload", 8, RegisterLifetime(1, 1)
            ),
            "weight_scale_address": RegisterRole(
                "weight_scale_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "weight_address": RegisterRole(
                "weight_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "activation_address": RegisterRole(
                "activation_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "activation_scale_stage_address": RegisterRole(
                "activation_scale_stage_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "activation_lds_address": RegisterRole(
                "activation_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "activation_scale_lds_address": RegisterRole(
                "activation_scale_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "weight_lds_address": RegisterRole(
                "weight_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "weight_stage_address": RegisterRole(
                "weight_stage_address",
                1,
                RegisterLifetime(1, 1),
                minimum_register=8,
            ),
            "paired_weight_scale_address": RegisterRole(
                "paired_weight_scale_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "weight_lane_offset": RegisterRole(
                "weight_lane_offset",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "weight_payload_lds_address": RegisterRole(
                "weight_payload_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "weight_scale_lds_address": RegisterRole(
                "weight_scale_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base,
            ),
            "temporary": RegisterRole(
                "temporary",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base,
            ),
            "lane": RegisterRole(
                "lane",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base,
            ),
            "wave": RegisterRole(
                "wave",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base,
            ),
            "activation_row": RegisterRole(
                "activation_row",
                1,
                RegisterLifetime(0, 0),
                minimum_register=address_base,
            ),
            "activation_group": RegisterRole(
                "activation_group", 1, RegisterLifetime(0, 0), minimum_register=8
            ),
            "activation_read_address": RegisterRole(
                "activation_read_address",
                1,
                RegisterLifetime(1, 4),
                minimum_register=address_base,
            ),
            "weight_row": RegisterRole(
                "weight_row", 1, RegisterLifetime(0, 0), minimum_register=10
            ),
            "output_address": RegisterRole(
                "output_address", m_fragments, RegisterLifetime(5, 5)
            ),
            "store_auxiliary": RegisterRole(
                "store_auxiliary",
                1,
                RegisterLifetime(5, 5),
                minimum_register=address_base,
            ),
        }
        order = tuple(roles)
        plan = DeterministicRegisterPlan.allocate(
            roles,
            order,
            max_registers=max_registers,
        )
        assignments = {name: plan.assignment(name) for name in order}
        return cls(
            **assignments,
            register_count=plan.register_count,
            declared_vgprs=max_registers,
        )


class SignedInt8TiledLdsRegisters(Protocol):
    """Register roles required by shared signed-int8 tiled-LDS emitters."""

    @property
    def c(self) -> RegisterAssignment: ...

    @property
    def sums(self) -> RegisterAssignment: ...

    @property
    def weight_payload(self) -> RegisterAssignment: ...

    @property
    def activation_payloads(self) -> RegisterAssignment: ...

    @property
    def weight_scales(self) -> RegisterAssignment: ...

    @property
    def activation_scales(self) -> RegisterAssignment: ...

    @property
    def activation_scale_copies(self) -> RegisterAssignment: ...

    @property
    def zero_accumulator(self) -> RegisterAssignment: ...

    @property
    def weight_stage_payload(self) -> RegisterAssignment: ...

    @property
    def weight_scale_address(self) -> RegisterAssignment: ...

    @property
    def weight_address(self) -> RegisterAssignment: ...

    @property
    def activation_address(self) -> RegisterAssignment: ...

    @property
    def activation_lds_address(self) -> RegisterAssignment: ...

    @property
    def weight_lds_address(self) -> RegisterAssignment: ...

    @property
    def weight_stage_address(self) -> RegisterAssignment: ...

    @property
    def paired_weight_scale_address(self) -> RegisterAssignment: ...

    @property
    def weight_lane_offset(self) -> RegisterAssignment: ...

    @property
    def weight_payload_lds_address(self) -> RegisterAssignment: ...

    @property
    def weight_scale_lds_address(self) -> RegisterAssignment: ...

    @property
    def temporary(self) -> RegisterAssignment: ...

    @property
    def lane(self) -> RegisterAssignment: ...

    @property
    def wave(self) -> RegisterAssignment: ...

    @property
    def activation_read_address(self) -> RegisterAssignment: ...

    @property
    def weight_row(self) -> RegisterAssignment: ...

    @property
    def output_address(self) -> RegisterAssignment: ...

    @property
    def store_auxiliary(self) -> RegisterAssignment: ...


@dataclass(frozen=True)
class Q3FullWeightTiledLdsRegisterPlan:
    """Explicit typed register ownership for the full-weight Q3 tile."""

    sums: RegisterAssignment
    activation_stage: RegisterAssignment
    weight_low_raw: RegisterAssignment
    weight_high_raw: RegisterAssignment
    weight_low1_raw: RegisterAssignment
    weight_metadata: RegisterAssignment
    decoded_payload: RegisterAssignment
    decode_payload_high: RegisterAssignment
    decode_d: RegisterAssignment
    decode_scale_frontier: RegisterAssignment
    decode_scale_auxiliary_frontier: RegisterAssignment
    weight_stage_address: RegisterAssignment
    half_shift: RegisterAssignment
    c: RegisterAssignment
    zero_accumulator: RegisterAssignment
    weight_payload: RegisterAssignment
    weight_scales: RegisterAssignment
    activation_scale: RegisterAssignment
    weight_scale_address: RegisterAssignment
    output_address: RegisterAssignment
    weight_address: RegisterAssignment
    activation_lds_address: RegisterAssignment
    activation_read_address: RegisterAssignment
    weight_lds_address: RegisterAssignment
    temporary: RegisterAssignment
    lane: RegisterAssignment
    wave: RegisterAssignment
    register_count: int
    declared_vgprs: int

    def __post_init__(self) -> None:
        assignments = (
            self.sums,
            self.activation_stage,
            self.weight_low_raw,
            self.weight_high_raw,
            self.weight_low1_raw,
            self.weight_metadata,
            self.decoded_payload,
            self.decode_payload_high,
            self.decode_d,
            self.decode_scale_frontier,
            self.decode_scale_auxiliary_frontier,
            self.weight_stage_address,
            self.half_shift,
            self.c,
            self.zero_accumulator,
            self.weight_payload,
            self.weight_scales,
            self.activation_scale,
            self.weight_scale_address,
            self.output_address,
            self.weight_address,
            self.activation_lds_address,
            self.activation_read_address,
            self.weight_lds_address,
            self.temporary,
            self.lane,
            self.wave,
        )
        require(
            not (
                self.register_count != self.declared_vgprs or self.register_count <= 0
            ),
            "failed requirement: not ( self.register_count != self.declared_vgprs or self.register_count <= 0 )",
        )
        require(
            not (
                any(
                    assignment.first_register < 0
                    or assignment.first_register + assignment.role.width
                    > self.register_count
                    for assignment in assignments
                )
            ),
            "failed requirement: not ( any( assignment.first_register < 0 or assignment.first_register + assignment.role.width > self.register_count for assignment in assignments ) )",
        )

    @staticmethod
    def _fixed(
        name: str,
        width: int,
        first: int,
        first_stage: int,
        last_stage: int,
    ) -> RegisterAssignment:
        return RegisterAssignment(
            RegisterRole(name, width, RegisterLifetime(first_stage, last_stage)),
            first,
        )

    @classmethod
    def allocate(cls):
        fixed = cls._fixed
        return cls(
            sums=fixed("sums", 64, 0, 0, 5),
            activation_stage=fixed("activation_stage", 36, 64, 1, 1),
            # Place next-block raw weight prefetch quads in the unused tail
            # of the 216-VGPR hardware granule (v200..v215) so prefetch loads
            # can be hoisted before half-1 compute at zero occupancy cost.
            weight_metadata=fixed("weight_metadata", 4, 200, 1, 3),
            weight_low_raw=fixed("weight_low_raw", 4, 204, 1, 3),
            weight_high_raw=fixed("weight_high_raw", 4, 208, 1, 3),
            weight_low1_raw=fixed("weight_low1_raw", 4, 212, 1, 3),
            decoded_payload=fixed("decoded_payload", 4, 126, 2, 2),
            decode_payload_high=fixed("decode_payload_high", 4, 118, 2, 2),
            decode_d=fixed("decode_d", 1, 130, 2, 2),
            decode_scale_frontier=fixed("decode_scale_frontier", 4, 133, 2, 2),
            decode_scale_auxiliary_frontier=fixed(
                "decode_scale_auxiliary_frontier", 4, 137, 2, 2
            ),
            weight_stage_address=fixed("weight_stage_address", 1, 109, 1, 2),
            half_shift=fixed("half_shift", 1, 104, 1, 2),
            c=fixed("c", 64, 96, 3, 3),
            zero_accumulator=fixed("zero_accumulator", 8, 183, 0, 3),
            weight_payload=fixed("weight_payload", 4, 164, 3, 3),
            weight_scales=fixed("weight_scales", 8, 168, 3, 3),
            activation_scale=fixed("activation_scale", 8, 192, 3, 3),
            weight_scale_address=fixed("weight_scale_address", 4, 179, 0, 3),
            output_address=fixed("output_address", 1, 64, 5, 5),
            weight_address=fixed("weight_address", 1, 191, 0, 5),
            activation_lds_address=fixed("activation_lds_address", 1, 162, 0, 5),
            activation_read_address=fixed("activation_read_address", 1, 161, 0, 3),
            weight_lds_address=fixed("weight_lds_address", 1, 178, 0, 5),
            temporary=fixed("temporary", 2, 176, 0, 5),
            lane=fixed("lane", 1, 163, 0, 5),
            wave=fixed("wave", 1, 160, 0, 5),
            register_count=216,
            declared_vgprs=216,
        )


@dataclass(frozen=True)
class Q3FullWeightTiledLdsPhysicalPlan:
    layout: Q3FullWeightTiledLdsLayout
    registers: Q3FullWeightTiledLdsRegisterPlan
    resources: PhysicalResourceUsage
    pipeline: ForwardPipelinePolicy
    data_movement: ForwardDataMovementPolicy


class SignedInt8TiledLdsScaleLayout(Protocol):
    """Scale-plane facts shared by ordinary, small-M, and compact-KV LDS."""

    @property
    def weight_scale_offset(self) -> int: ...

    @property
    def weight_scale_element_stride(self) -> int: ...

    @property
    def weight_scale_pair_base_delta(self) -> int | None: ...


@dataclass(frozen=True)
class SignedInt8TiledLdsPolicy:
    """Independent staging and scale-read policies for a tiled Q8 layout."""

    stage_order: Literal["Interleaved", "WeightThenActivation"]
    scale_read: Literal["Scalar", "PairedHoistedSecondBase"]


@dataclass(frozen=True)
class DecodedWeightLdsRegisterPlan:
    """Stage-aware ownership for decoded 32-, 64-, and 128-row paths."""

    zero_accumulator: RegisterAssignment
    sums: RegisterAssignment
    decode_scratch: RegisterAssignment
    epilogue_scratch: RegisterAssignment
    weight_payload: RegisterAssignment
    metadata_addresses: RegisterAssignment
    staged_payload: RegisterAssignment
    c_fragments: RegisterAssignment
    low_activation_tail: RegisterAssignment
    high_activation: RegisterAssignment
    product: RegisterAssignment
    activation_scale_sum: RegisterAssignment
    scaled_dm: RegisterAssignment
    temporary: RegisterAssignment
    lds_address: RegisterAssignment
    auxiliary: RegisterAssignment
    metadata_lds_address: RegisterAssignment
    output_address: RegisterAssignment
    activation_plane_address: RegisterAssignment
    output_column: RegisterAssignment
    wave_column_base: RegisterAssignment
    wave: RegisterAssignment
    activation_base: RegisterAssignment
    lane: RegisterAssignment
    serial: RegisterAssignment
    register_count: int
    declared_vgprs: int

    @classmethod
    def allocate(cls, row_tiles: int = 8):
        require(row_tiles in (2, 4, 8), "failed requirement: row_tiles in (2, 4, 8)")
        if row_tiles == 8:
            sums_width = 64
            decode_base = 72
            staged_base = 112
            staged_width = 64
            c_width = 64
            low_activation_base = 176
            high_activation_base = 180
            activation_scale_sum_base = 212
            scaled_dm_base = 220
            address_base = 228
            declared_vgprs = 239
        elif row_tiles == 4:
            sums_width = 32
            decode_base = 40
            staged_base = 72
            staged_width = 52
            c_width = 32
            low_activation_base = 104
            high_activation_base = 108
            activation_scale_sum_base = 136
            scaled_dm_base = 140
            address_base = 148
            declared_vgprs = 159
        else:
            sums_width = 16
            decode_base = 24
            staged_base = 56
            staged_width = 52
            c_width = 16
            low_activation_base = 72
            high_activation_base = 76
            activation_scale_sum_base = 88
            scaled_dm_base = 90
            address_base = 124
            declared_vgprs = 135
        roles = {
            "zero_accumulator": RegisterRole(
                "zero_accumulator", 8, RegisterLifetime(0, 3), minimum_register=0
            ),
            "sums": RegisterRole(
                "sums", sums_width, RegisterLifetime(0, 5), minimum_register=8
            ),
            "decode_scratch": RegisterRole(
                "decode_scratch",
                32,
                RegisterLifetime(1, 1),
                minimum_register=decode_base,
            ),
            "epilogue_scratch": RegisterRole(
                "epilogue_scratch",
                32,
                RegisterLifetime(5, 5),
                minimum_register=decode_base,
            ),
            "weight_payload": RegisterRole(
                "weight_payload",
                8,
                RegisterLifetime(2, 3),
                minimum_register=decode_base,
            ),
            "metadata_addresses": RegisterRole(
                "metadata_addresses",
                4,
                RegisterLifetime(2, 3),
                minimum_register=decode_base + 8,
            ),
            "staged_payload": RegisterRole(
                "staged_payload",
                staged_width,
                RegisterLifetime(1, 1),
                minimum_register=staged_base,
            ),
            "c_fragments": RegisterRole(
                "c_fragments",
                c_width,
                RegisterLifetime(2, 3),
                minimum_register=staged_base,
            ),
            "low_activation_tail": RegisterRole(
                "low_activation_tail",
                4,
                RegisterLifetime(2, 2),
                minimum_register=low_activation_base,
            ),
            "high_activation": RegisterRole(
                "high_activation",
                4 * row_tiles,
                RegisterLifetime(2, 2),
                minimum_register=high_activation_base,
            ),
            "product": RegisterRole(
                "product",
                8 * min(4, row_tiles),
                RegisterLifetime(3, 3),
                minimum_register=low_activation_base,
            ),
            "activation_scale_sum": RegisterRole(
                "activation_scale_sum",
                row_tiles,
                RegisterLifetime(2, 3),
                minimum_register=activation_scale_sum_base,
            ),
            "scaled_dm": RegisterRole(
                "scaled_dm",
                8,
                RegisterLifetime(2, 3),
                minimum_register=scaled_dm_base,
            ),
            "temporary": RegisterRole(
                "temporary",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base,
            ),
            "lds_address": RegisterRole(
                "lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base + 1,
            ),
            "auxiliary": RegisterRole(
                "auxiliary",
                2,
                RegisterLifetime(0, 5),
                minimum_register=address_base + 2,
            ),
            "metadata_lds_address": RegisterRole(
                "metadata_lds_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base + 4,
            ),
            "output_address": RegisterRole(
                "output_address",
                1,
                RegisterLifetime(5, 5),
                minimum_register=address_base + 4,
            ),
            "activation_plane_address": RegisterRole(
                "activation_plane_address",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base + 5,
            ),
            "output_column": RegisterRole(
                "output_column",
                1,
                RegisterLifetime(0, 4),
                minimum_register=address_base + 6,
            ),
            "wave_column_base": RegisterRole(
                "wave_column_base",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base + 7,
            ),
            "wave": RegisterRole(
                "wave",
                1,
                RegisterLifetime(0, 0),
                minimum_register=address_base + 8,
            ),
            "activation_base": RegisterRole(
                "activation_base",
                1,
                RegisterLifetime(1, 4),
                minimum_register=address_base + 8,
            ),
            "lane": RegisterRole(
                "lane",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base + 9,
            ),
            "serial": RegisterRole(
                "serial",
                1,
                RegisterLifetime(0, 5),
                minimum_register=address_base + 10,
            ),
        }
        order = tuple(roles)
        plan = DeterministicRegisterPlan.allocate(
            roles,
            order,
            max_registers=declared_vgprs,
        )
        assignments = {name: plan.assignment(name) for name in order}
        return cls(
            **assignments,
            register_count=plan.register_count,
            declared_vgprs=declared_vgprs,
        )


@dataclass(frozen=True)
class DecodedWeightLdsScalarRegisterPlan:
    weights: RegisterAssignment
    activations: RegisterAssignment
    output: RegisterAssignment
    loop_counter: RegisterAssignment
    packed_block_offset: RegisterAssignment
    wave: RegisterAssignment
    group_loop: RegisterAssignment
    group_offset: RegisterAssignment
    activation_lds_base: RegisterAssignment

    @staticmethod
    def _fixed(name: str, width: int, first: int) -> RegisterAssignment:
        return RegisterAssignment(
            RegisterRole(name, width, RegisterLifetime(0, 5)),
            first,
        )

    @classmethod
    def allocate(cls) -> "DecodedWeightLdsScalarRegisterPlan":
        fixed = cls._fixed
        return cls(
            weights=fixed("weights", 2, 4),
            activations=fixed("activations", 2, 6),
            output=fixed("output", 2, 8),
            loop_counter=fixed("loop_counter", 1, 10),
            packed_block_offset=fixed("packed_block_offset", 1, 11),
            wave=fixed("wave", 1, 12),
            group_loop=fixed("group_loop", 1, 13),
            group_offset=fixed("group_offset", 1, 14),
            activation_lds_base=fixed("activation_lds_base", 1, 15),
        )


@dataclass(frozen=True)
class DecodedWeightLdsPhysicalPlan:
    layout: DecodedLdsLayout
    registers: DecodedWeightLdsRegisterPlan
    scalar_registers: DecodedWeightLdsScalarRegisterPlan
    resources: PhysicalResourceUsage
    pipeline: ForwardPipelinePolicy
    data_movement: ForwardDataMovementPolicy
    producer_plan: ForwardDecodeProducerPlan


@dataclass(frozen=True)
class SignedInt8WaveNTiledLdsPhysicalPlan:
    layout: SignedInt8WaveNTiledLdsLayout | SignedInt8CompactDepth32TiledLdsLayout
    registers: SignedInt8WaveNTiledLdsRegisterPlan
    policy: SignedInt8TiledLdsPolicy
    resources: PhysicalResourceUsage
    pipeline: ForwardPipelinePolicy
    data_movement: ForwardDataMovementPolicy


SignedInt8SmallLdsLayout: TypeAlias = (
    SignedInt8SmallMTiledLdsLayout | SignedInt8CompactDepth32TiledLdsLayout
)


@dataclass(frozen=True)
class SignedInt8SmallMTiledLdsPhysicalPlan:
    layout: SignedInt8SmallLdsLayout
    registers: SignedInt8SmallMTiledLdsRegisterPlan
    policy: SignedInt8TiledLdsPolicy
    resources: PhysicalResourceUsage
    pipeline: ForwardPipelinePolicy
    data_movement: ForwardDataMovementPolicy


ForwardPhysicalPlan: TypeAlias = (
    DecodedWeightLdsPhysicalPlan
    | Q6StructuredPhysicalPlan
    | Q3FullWeightTiledLdsPhysicalPlan
    | SignedInt8WaveNTiledLdsPhysicalPlan
    | SignedInt8SmallMTiledLdsPhysicalPlan
)


def q3_full_weight_tiled_lds_physical_plan(
    *, activation_row_padding: int = 0, weight_row_padding: int = 0
) -> Q3FullWeightTiledLdsPhysicalPlan:
    layout = Q3FullWeightTiledLdsLayout(
        activation_row_padding=activation_row_padding,
        weight_row_padding=weight_row_padding,
    )
    registers = Q3FullWeightTiledLdsRegisterPlan.allocate()
    return Q3FullWeightTiledLdsPhysicalPlan(
        layout=layout,
        registers=registers,
        resources=PhysicalResourceUsage(
            vgprs=registers.declared_vgprs,
            sgprs=16,
            lds_bytes=layout.total_bytes,
        ),
        pipeline=ForwardPipelinePolicy.canonical(),
        data_movement=ForwardDataMovementPolicy.canonical(decode_producer_count=None),
    )


def _require_forward_staged_policies(
    spec: ForwardKernelSpec,
) -> tuple[ForwardPipelinePolicy, ForwardDataMovementPolicy]:
    pipeline = spec.pipeline
    data_movement = spec.data_movement
    if pipeline is None:
        raise ValueError("failed requirement: pipeline is not None")
    if data_movement is None:
        raise ValueError("failed requirement: data_movement is not None")
    return pipeline, data_movement


def derive_forward_physical_plan(spec: ForwardKernelSpec) -> ForwardPhysicalPlan:
    """Derive one complete mechanism plan without emitting instructions."""
    weight_staging = spec.global_memory.weight_staging
    mechanism = forward_mechanism_contract(weight_staging)
    mechanism.dataflow.validate_physical(spec.lds.address_hoist)
    require(
        spec.geometry.matrix_instruction == (16, 16, 16, 1),
        "failed requirement: spec.geometry.matrix_instruction == (16, 16, 16, 1)",
    )
    plan_kind = mechanism.physical_plan
    if plan_kind == "StructuredQ6":
        return q6_structured_physical_plan(
            spec.ownership.mi_wave_tile[0],
            spec.ownership.mi_wave_group[0],
        )
    if plan_kind == "Packed3BitFullWeightTiledLds":
        require(
            spec.geometry.work_group == (32, 4, 1),
            "failed requirement: spec.geometry.work_group == (32, 4, 1)",
        )
        require(
            spec.macro_tile == (128, 64),
            "failed requirement: spec.macro_tile == (128, 64)",
        )
        require(
            spec.geometry.depth_u == 16,
            "failed requirement: spec.geometry.depth_u == 16",
        )
        physical = q3_full_weight_tiled_lds_physical_plan(
            activation_row_padding=spec.lds.row_padding_a,
            weight_row_padding=spec.lds.row_padding_b,
        )
        pipeline, data_movement = _require_forward_staged_policies(spec)
        return Q3FullWeightTiledLdsPhysicalPlan(
            physical.layout,
            physical.registers,
            physical.resources,
            pipeline,
            data_movement,
        )
    if plan_kind == "DecodedWeightLds":
        require(
            spec.geometry.work_group == (128, 1, 1),
            "failed requirement: spec.geometry.work_group == (128, 1, 1)",
        )
        require(
            spec.macro_tile == (128, 64),
            "failed requirement: spec.macro_tile == (128, 64)",
        )
        require(
            spec.geometry.depth_u == 32,
            "failed requirement: spec.geometry.depth_u == 32",
        )
        layout = DecodedLdsLayout.for_activation_block_bytes(
            mechanism.activation_block_bytes,
            layout=spec.lds.layout,
            pad_a=spec.lds.pad_a,
            pad_b=spec.lds.pad_b,
        )
        registers = DecodedWeightLdsRegisterPlan.allocate()
        scalar_registers = DecodedWeightLdsScalarRegisterPlan.allocate()
        pipeline, data_movement = _require_forward_staged_policies(spec)
        return DecodedWeightLdsPhysicalPlan(
            layout,
            registers,
            scalar_registers,
            PhysicalResourceUsage(
                registers.declared_vgprs,
                16,
                layout.total_bytes,
            ),
            pipeline,
            data_movement,
            ForwardDecodeProducerPlan.for_mechanism(
                physical_plan=plan_kind,
                work_group=spec.geometry.work_group,
                producer_count=data_movement.decode_producer_count,
            ),
        )
    if plan_kind == "SignedInt8WaveNTiledLds":
        require(
            spec.geometry.work_group == (32, 4, 1),
            "failed requirement: spec.geometry.work_group == (32, 4, 1)",
        )
        require(
            spec.macro_tile == (128, 64),
            "failed requirement: spec.macro_tile == (128, 64)",
        )
        require(
            spec.geometry.depth_u in (32, 64),
            "failed requirement: spec.geometry.depth_u in (32, 64)",
        )
        if spec.lds.address_hoist == "CompactDepth32WeightRows":
            layout = SignedInt8CompactDepth32TiledLdsLayout(
                activation_rows=spec.macro_tile[0],
                activation_row_padding=spec.lds.row_padding_a,
                weight_row_padding=spec.lds.row_padding_b,
            )
            policy = SignedInt8TiledLdsPolicy(
                "WeightThenActivation", "PairedHoistedSecondBase"
            )
        else:
            layout = SignedInt8WaveNTiledLdsLayout(
                activation_row_padding=spec.lds.row_padding_a,
                weight_row_padding=spec.lds.row_padding_b,
            )
            policy = SignedInt8TiledLdsPolicy("Interleaved", "Scalar")
        registers = SignedInt8WaveNTiledLdsRegisterPlan.allocate()
        pipeline, data_movement = _require_forward_staged_policies(spec)
        return SignedInt8WaveNTiledLdsPhysicalPlan(
            layout,
            registers,
            policy,
            PhysicalResourceUsage(
                registers.declared_vgprs,
                16,
                layout.total_bytes,
            ),
            pipeline,
            data_movement,
        )
    if plan_kind != "SignedInt8SmallMTiledLds":
        raise ValueError(f"unsupported forward physical plan {plan_kind!r}")
    macro_tile_m, macro_tile_n = spec.macro_tile
    require(
        spec.geometry.work_group == (32, 4, 1),
        "failed requirement: spec.geometry.work_group == (32, 4, 1)",
    )
    require(macro_tile_m in (32, 64), "failed requirement: macro_tile_m in (32, 64)")
    require(macro_tile_n == 64, "failed requirement: macro_tile_n == 64")
    require(
        spec.geometry.depth_u == 32, "failed requirement: spec.geometry.depth_u == 32"
    )
    if spec.lds.address_hoist == "SmallMTile":
        layout: SignedInt8SmallLdsLayout = SignedInt8SmallMTiledLdsLayout(
            macro_tile_m,
            spec.lds.row_padding_a,
            spec.lds.row_padding_b,
        )
        policy = SignedInt8TiledLdsPolicy("WeightThenActivation", "Scalar")
    else:
        layout = SignedInt8CompactDepth32TiledLdsLayout(
            activation_rows=macro_tile_m,
            activation_row_padding=spec.lds.row_padding_a,
            weight_row_padding=spec.lds.row_padding_b,
        )
        policy = SignedInt8TiledLdsPolicy(
            "WeightThenActivation", "PairedHoistedSecondBase"
        )
    registers = SignedInt8SmallMTiledLdsRegisterPlan.allocate(macro_tile_m // 16)
    pipeline, data_movement = _require_forward_staged_policies(spec)
    return SignedInt8SmallMTiledLdsPhysicalPlan(
        layout,
        registers,
        policy,
        PhysicalResourceUsage(
            registers.declared_vgprs,
            16,
            layout.total_bytes,
        ),
        pipeline,
        data_movement,
    )
