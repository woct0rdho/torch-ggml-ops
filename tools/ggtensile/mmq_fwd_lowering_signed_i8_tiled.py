"""Shared signed-int8 tiled-LDS staging and MMA mechanics."""

from dataclasses import dataclass

from .kernel_writer_assembly import (
    Assembly,
    RegisterAssignment,
    emit_bf16_rne_batch,
    emit_zero_vgpr_pairs,
)
from .mmq_fwd_lowering_common import (
    emit_chunked_global_load,
    emit_chunked_lds_write,
    emit_signed_i8_wmma,
)
from .mmq_fwd_physical import (
    SignedInt8SmallMTiledLdsRegisterPlan,
    SignedInt8TiledLdsPolicy,
    SignedInt8TiledLdsRegisters,
    SignedInt8TiledLdsScaleLayout,
)
from .mmq_fwd_spec import ForwardDataMovementPolicy
from .schema import require


@dataclass(frozen=True)
class SignedInt8TiledLdsMechanics:
    """Emit tiled-LDS operations independent of kernel ownership and ABI shape."""

    kernarg: int
    activation_block_bytes: int
    activation_row_stride: int
    data_movement: ForwardDataMovementPolicy

    def emit_lane_wave_weight_row(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        row_stride: int,
    ) -> None:
        """Decode packed workitem lane/wave and compute this lane's weight-row byte offset."""
        wave = registers.wave.first_register
        lane = registers.lane.first_register
        temporary = registers.temporary.first_register
        weight_row = registers.weight_row.first_register
        weight_address = registers.weight_address.first_register
        asm.inst(f"v_bfe_u32 v{wave}, v0, 10, 10")
        asm.inst(f"v_and_b32 v{lane}, 0x3ff, v0")
        asm.inst(f"v_and_b32 v{temporary}, 15, v{lane}")
        asm.inst(f"v_lshlrev_b32 v{weight_row}, 4, v{wave}")
        asm.inst(f"v_add_nc_u32 v{weight_row}, v{weight_row}, v{temporary}")
        asm.inst(f"v_lshlrev_b32 v{temporary}, 6, s2")
        asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary}, v{weight_row}")
        asm.inst(f"v_mul_lo_u32 v{weight_address}, {row_stride}, v{temporary}")

    def emit_weight_scale_address_setup(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        weight_lds_base: int,
        weight_lds_row_stride: int,
    ) -> None:
        """Compute the lane's base LDS byte offset into the staged weight-scale table."""
        temporary = registers.temporary.first_register
        lane = registers.lane.first_register
        wave = registers.wave.first_register
        weight_scale_address = registers.weight_scale_address.first_register
        asm.inst(f"v_lshrrev_b32 v{temporary}, 4, v{lane}")
        asm.inst(f"v_and_b32 v{temporary}, 1, v{temporary}")
        asm.inst(f"v_lshlrev_b32 v{weight_scale_address}, 4, v{wave}")
        asm.inst(
            f"v_add_nc_u32 v{weight_scale_address}, "
            f"v{weight_scale_address}, v{temporary}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{weight_scale_address}, "
            f"{weight_lds_row_stride}, v{weight_scale_address}"
        )
        asm.inst(
            f"v_add_nc_u32 v{weight_scale_address}, {weight_lds_base}, "
            f"v{weight_scale_address}"
        )

    def emit_activation_loads(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        payload_address_role: RegisterAssignment,
        scale_address_role: RegisterAssignment,
        groups_per_lane: int,
    ) -> None:
        """Load one lane's formula-derived share of an activation stage."""
        payload_address = payload_address_role.first_register
        scale_address = scale_address_role.first_register
        activation_payloads = registers.activation_payloads.first_register
        activation_scales = registers.activation_scales.first_register
        asm.inst(f"s_clause {3 * groups_per_lane - 1}")
        for group in range(groups_per_lane):
            payload = activation_payloads + 8 * group
            asm.inst(
                f"global_load_b128 v[{payload}:{payload + 3}], "
                f"v{payload_address}, "
                f"s[{self.kernarg + 2}:{self.kernarg + 3}] "
                f"offset:{16 + 32 * group}"
            )
            asm.inst(
                f"global_load_b128 v[{payload + 4}:{payload + 7}], "
                f"v{payload_address}, "
                f"s[{self.kernarg + 2}:{self.kernarg + 3}] "
                f"offset:{32 + 32 * group}"
            )
            asm.inst(
                f"global_load_b32 v{activation_scales + group}, "
                f"v{scale_address}, "
                f"s[{self.kernarg + 2}:{self.kernarg + 3}] offset:{4 * group}"
            )

    def emit_activation_writes(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        payload_lds_address_role: RegisterAssignment,
        scale_lds_address_role: RegisterAssignment,
        groups_per_lane: int,
        *,
        trailing_vmem: int = 6,
    ) -> None:
        """Commit ready activation loads at their producer-derived waits."""
        payload_lds_address = payload_lds_address_role.first_register
        scale_lds_address = scale_lds_address_role.first_register
        activation_payloads = registers.activation_payloads.first_register
        activation_scales = registers.activation_scales.first_register
        for group in range(groups_per_lane):
            wait_count = 3 * (groups_per_lane - group - 1) + trailing_vmem
            asm.inst(f"s_waitcnt vmcnt({wait_count})")
            payload = activation_payloads + 8 * group
            asm.inst(
                f"ds_write_b128 v{payload_lds_address}, "
                f"v[{payload}:{payload + 3}] offset:{16 + 32 * group}"
            )
            asm.inst(
                f"ds_write_b128 v{payload_lds_address}, "
                f"v[{payload + 4}:{payload + 7}] offset:{32 + 32 * group}"
            )
            asm.inst(
                f"ds_write_b32 v{scale_lds_address}, "
                f"v{activation_scales + group} offset:{4 * group}"
            )

    @property
    def weight_group_load_count(self) -> int:
        payload_width = self.data_movement.payload_global_read_vector_width
        metadata_width = self.data_movement.metadata_load_vector_width
        require(metadata_width == 2, "failed requirement: metadata_width == 2")
        return 2 * (16 // payload_width) + 2 // metadata_width

    def weight_then_activation_wait_counts(
        self, groups_per_lane: int
    ) -> tuple[int, int]:
        """Return exact (w0, w1) VMEM wait counts when activation loads follow weights."""
        w_loads = self.weight_group_load_count
        act_loads = 3 * groups_per_lane
        return (w_loads + act_loads, act_loads)

    def emit_hoisted_weight_stage_setup(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        layout: SignedInt8TiledLdsScaleLayout,
        *,
        weight_lds_base: int,
        weight_lds_row_stride: int,
        paired_scale_reads: bool,
    ) -> None:
        """Hoist loop-invariant weight staging and scale LDS addresses into prologue."""
        self.emit_weight_scale_address_setup(
            asm, registers, weight_lds_base, weight_lds_row_stride
        )
        if paired_scale_reads:
            delta = layout.weight_scale_pair_base_delta
            if delta is None:
                raise ValueError(
                    "failed requirement: layout.weight_scale_pair_base_delta is not None"
                )
            asm.inst(
                f"v_add_nc_u32 v{registers.paired_weight_scale_address.first_register}, "
                f"{delta}, v{registers.weight_scale_address.first_register}"
            )
        lane = registers.lane.first_register
        weight_lds_address = registers.weight_lds_address.first_register
        weight_lane_offset = registers.weight_lane_offset.first_register
        weight_payload_lds = registers.weight_payload_lds_address.first_register
        weight_scale_lds = registers.weight_scale_lds_address.first_register
        asm.inst(f"v_lshrrev_b32 v{weight_lane_offset}, 4, v{lane}")
        asm.inst(f"v_and_b32 v{weight_lane_offset}, 1, v{weight_lane_offset}")
        asm.inst(f"v_lshlrev_b32 v{weight_payload_lds}, 6, v{weight_lane_offset}")
        asm.inst(
            f"v_add_nc_u32 v{weight_payload_lds}, "
            f"v{weight_lds_address}, v{weight_payload_lds}"
        )
        asm.inst(f"v_lshlrev_b32 v{weight_scale_lds}, 3, v{weight_lane_offset}")
        asm.inst(
            f"v_add_nc_u32 v{weight_scale_lds}, "
            f"{layout.weight_scale_offset}, v{weight_scale_lds}"
        )
        asm.inst(
            f"v_add_nc_u32 v{weight_scale_lds}, "
            f"v{weight_lds_address}, v{weight_scale_lds}"
        )
        asm.inst(f"v_mul_lo_u32 v{weight_lane_offset}, 68, v{weight_lane_offset}")

    def emit_hoisted_weight_loads(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        *,
        group_base: int,
    ) -> None:
        """Compute lane weight global address from hoisted offset and issue loads."""
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_stage_address.first_register}, "
            f"v{registers.weight_address.first_register}, "
            f"v{registers.weight_lane_offset.first_register}"
        )
        self.emit_weight_loads(asm, registers, group_base=group_base)

    def emit_weight_loads(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        *,
        group_base: int,
    ) -> None:
        """Load two packed signed-int8 groups from a ready global address."""
        weight_stage_address = registers.weight_stage_address.first_register
        weight_payload = registers.weight_payload.first_register
        weight_stage_payload = registers.weight_stage_payload.first_register
        weight_scales = registers.weight_scales.first_register
        movement = self.data_movement
        payload_width = movement.payload_global_read_vector_width
        metadata_width = movement.metadata_load_vector_width
        require(metadata_width == 2, "failed requirement: metadata_width == 2")
        load_count = 2 * (2 * (16 // payload_width) + 2 // metadata_width)
        asm.inst(f"s_clause {load_count - 1}")
        for group in range(2):
            payload = weight_payload if group == 0 else weight_stage_payload
            for part, offset in enumerate((2, 18)):
                emit_chunked_global_load(
                    asm,
                    payload + part * 4,
                    weight_stage_address,
                    self.kernarg,
                    byte_offset=offset + 34 * (group_base + group),
                    total_bytes=16,
                    vector_width=payload_width,
                    explicit_zero_offset=True,
                )
            for chunk in range(0, 2, metadata_width):
                first = weight_scales + group + chunk // 2
                asm.inst(
                    f"global_load_d16_b16 v{first}, "
                    f"v{weight_stage_address}, s[{self.kernarg}:{self.kernarg + 1}] "
                    f"offset:{34 * (group_base + group) + chunk}"
                )

    def emit_weight_writes(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        *,
        group_base: int,
        wait_counts: tuple[int, int] | None = None,
    ) -> None:
        """Commit packed-weight loads to hoisted payload and scale LDS addresses."""
        resolved_waits = (
            (self.weight_group_load_count, 0) if wait_counts is None else wait_counts
        )
        self.emit_weight_writes_to_addresses(
            asm,
            registers,
            group_base=group_base,
            wait_counts=resolved_waits,
            lds_address=registers.weight_payload_lds_address.first_register,
            scale_lds_address=registers.weight_scale_lds_address.first_register,
        )

    def emit_weight_writes_to_addresses(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        *,
        group_base: int,
        wait_counts: tuple[int, int],
        lds_address: int,
        scale_lds_address: int,
    ) -> None:
        """Commit packed-weight loads to ready payload and scale LDS addresses."""
        weight_payload = registers.weight_payload.first_register
        weight_stage_payload = registers.weight_stage_payload.first_register
        weight_scales = registers.weight_scales.first_register
        movement = self.data_movement
        payload_width = movement.payload_lds_write_vector_width
        metadata_width = movement.metadata_lds_write_vector_width
        for group, wait_count in enumerate(wait_counts):
            asm.inst(f"s_waitcnt vmcnt({wait_count})")
            payload = weight_payload if group == 0 else weight_stage_payload
            for part, offset in enumerate((0, 16)):
                emit_chunked_lds_write(
                    asm,
                    lds_address,
                    payload + part * 4,
                    byte_offset=offset + 32 * (group_base + group),
                    total_bytes=16,
                    vector_width=payload_width,
                    explicit_zero_offset=True,
                )
            asm.inst(
                f"v_cvt_f32_f16 v{weight_scales + group}, v{weight_scales + group}"
            )
            if metadata_width == 4:
                asm.inst(
                    f"ds_write_b32 v{scale_lds_address}, "
                    f"v{weight_scales + group} offset:{4 * (group_base + group)}"
                )
            else:
                raise ValueError("signed-int8 scale writes require 32-bit transactions")

    def emit_group(
        self,
        asm: Assembly,
        group: int,
        registers: SignedInt8TiledLdsRegisters,
        layout: SignedInt8TiledLdsScaleLayout,
        policy: SignedInt8TiledLdsPolicy,
        *,
        activation_group: int | None = None,
        m_fragments: int = 8,
        paired_weight_scale_address: int | None = None,
    ) -> None:
        """Read one staged Q8 group and accumulate activation fragments."""
        require(
            m_fragments in (2, 4, 8), "failed requirement: m_fragments in (2, 4, 8)"
        )
        c = registers.c.first_register
        sums = registers.sums.first_register
        weight_payload = registers.weight_payload.first_register
        activation_payloads = registers.activation_payloads.first_register
        weight_scales = registers.weight_scales.first_register
        activation_scales = registers.activation_scales.first_register
        activation_scale_copies = registers.activation_scale_copies.first_register
        weight_scale_address = registers.weight_scale_address.first_register
        weight_lds_address = registers.weight_lds_address.first_register
        activation_read_address = registers.activation_read_address.first_register
        zero_accumulator = registers.zero_accumulator.first_register
        activation_group = group if activation_group is None else activation_group
        weight_offset = 32 * group
        asm.inst(
            f"ds_read_b128 v[{weight_payload}:{weight_payload + 3}], "
            f"v{weight_lds_address} "
            f"offset:{weight_offset}"
        )
        asm.inst(
            f"ds_read_b128 v[{weight_payload + 4}:{weight_payload + 7}], "
            f"v{weight_lds_address} "
            f"offset:{weight_offset + 16}"
        )
        if policy.scale_read == "PairedHoistedSecondBase":
            if layout.weight_scale_pair_base_delta is None:
                raise ValueError(
                    "failed requirement: layout.weight_scale_pair_base_delta is not None"
                )
            second_scale_address = (
                registers.paired_weight_scale_address.first_register
                if paired_weight_scale_address is None
                else paired_weight_scale_address
            )
            for pair in range(4):
                relative_element = 2 * (pair % 2)
                address = weight_scale_address if pair < 2 else second_scale_address
                offset0 = (
                    layout.weight_scale_offset
                    + layout.weight_scale_element_stride * relative_element
                    + 4 * group
                ) // 4
                offset1 = offset0 + layout.weight_scale_element_stride // 4
                asm.inst(
                    f"ds_read2_b32 "
                    f"v[{weight_scales + 2 * pair}:{weight_scales + 2 * pair + 1}], "
                    f"v{address} offset0:{offset0} offset1:{offset1}"
                )
        elif policy.scale_read == "Scalar":
            for element in range(8):
                asm.inst(
                    f"ds_read_b32 v{weight_scales + element}, "
                    f"v{weight_scale_address} "
                    f"offset:{layout.weight_scale_offset + layout.weight_scale_element_stride * element + 4 * group}"
                )
        else:
            raise ValueError(f"unsupported m_fragments {m_fragments}")
        for m_index in range(m_fragments):
            payload = activation_payloads + 8 * m_index
            row_stride = self.activation_row_stride or self.activation_block_bytes
            activation_row_offset = 16 * m_index * row_stride
            asm.inst(
                f"ds_read_b128 v[{payload}:{payload + 3}], "
                f"v{activation_read_address} "
                f"offset:{activation_row_offset + 16 + 32 * activation_group}"
            )
            asm.inst(
                f"ds_read_b128 v[{payload + 4}:{payload + 7}], "
                f"v{activation_read_address} "
                f"offset:{activation_row_offset + 32 + 32 * activation_group}"
            )
            asm.inst(
                f"ds_read_b32 v{activation_scales + m_index}, "
                f"v{activation_read_address} "
                f"offset:{activation_row_offset + 4 * activation_group}"
            )
        for m_pair in range(0, m_fragments, 2):
            asm.inst(f"s_waitcnt lgkmcnt({3 * (m_fragments - m_pair - 2)})")
            asm.inst(
                f"v_dual_mov_b32 v{activation_scale_copies}, "
                f"v{activation_scales + m_pair} :: "
                f"v_dual_mov_b32 v{activation_scale_copies + 1}, "
                f"v{activation_scales + m_pair + 1}"
            )
            payload0 = activation_payloads + 8 * m_pair
            payload1 = activation_payloads + 8 * (m_pair + 1)
            c0 = c
            c1 = c + 8
            emit_signed_i8_wmma(
                asm,
                destination=c0,
                weight=weight_payload,
                activation=payload0,
                accumulator=zero_accumulator,
                clamp=False,
            )
            emit_signed_i8_wmma(
                asm,
                destination=c1,
                weight=weight_payload,
                activation=payload1,
                accumulator=zero_accumulator,
                clamp=False,
            )
            emit_signed_i8_wmma(
                asm,
                destination=c0,
                weight=weight_payload + 4,
                activation=payload0 + 4,
                accumulator=c0,
                clamp=False,
            )
            emit_signed_i8_wmma(
                asm,
                destination=c1,
                weight=weight_payload + 4,
                activation=payload1 + 4,
                accumulator=c1,
                clamp=False,
            )
            for offset_m, c_fragment in ((0, c0), (1, c1)):
                m_index = m_pair + offset_m
                sum_fragment = sums + 8 * m_index
                for element in range(8):
                    asm.inst(
                        f"v_cvt_f32_i32 v{c_fragment + element}, "
                        f"v{c_fragment + element}"
                    )
                for element in range(0, 8, 2):
                    asm.inst(
                        f"v_dual_mul_f32 v{c_fragment + element}, "
                        f"v{weight_scales + element}, v{c_fragment + element} :: "
                        f"v_dual_mul_f32 v{c_fragment + element + 1}, "
                        f"v{weight_scales + element + 1}, "
                        f"v{c_fragment + element + 1}"
                    )
                for element in range(0, 8, 2):
                    asm.inst(
                        f"v_dual_fmac_f32 v{sum_fragment + element}, "
                        f"v{activation_scales + m_index}, v{c_fragment + element} :: "
                        f"v_dual_fmac_f32 v{sum_fragment + element + 1}, "
                        f"v{activation_scale_copies + offset_m}, "
                        f"v{c_fragment + element + 1}"
                    )

    def emit_small_m_split_workitems(
        self,
        asm: Assembly,
        registers: SignedInt8SmallMTiledLdsRegisterPlan,
        *,
        macro_tile_m: int,
    ) -> int:
        """Split 128 workitems across small-M activation rows. Return groups_per_lane."""
        activation_row_share = 128 // macro_tile_m
        groups_per_lane = 4 // activation_row_share
        temporary = registers.temporary.first_register
        lane = registers.lane.first_register
        wave = registers.wave.first_register
        activation_row = registers.activation_row.first_register
        activation_group = registers.activation_group.first_register
        asm.inst(f"v_lshlrev_b32 v{temporary}, 5, v{wave}")
        asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary}, v{lane}")
        asm.inst(
            f"v_and_b32 v{activation_group}, {activation_row_share - 1}, v{temporary}"
        )
        asm.inst(
            f"v_lshrrev_b32 v{activation_row}, "
            f"{activation_row_share.bit_length() - 1}, v{temporary}"
        )
        if groups_per_lane > 1:
            asm.inst(
                f"v_lshlrev_b32 v{activation_group}, "
                f"{groups_per_lane.bit_length() - 1}, v{activation_group}"
            )
        return groups_per_lane

    def emit_small_m_lds_setup_and_loop(
        self,
        asm: Assembly,
        registers: SignedInt8SmallMTiledLdsRegisterPlan,
        layout: SignedInt8TiledLdsScaleLayout,
        policy: SignedInt8TiledLdsPolicy,
        *,
        weight_lds_base: int,
        weight_lds_row_stride: int,
        m_fragments: int,
        groups_per_lane: int,
        packed_weight_block_bytes: int,
        activation_plane_stride: int | str,
        iteration_count: int,
        loop_counter: int,
        loop_label: str,
    ) -> None:
        """Finish small-M activation/weight LDS setup and emit the K block loop."""
        require(
            policy.stage_order == "WeightThenActivation",
            'failed requirement: policy.stage_order == "WeightThenActivation"',
        )
        sums = registers.sums.first_register
        zero_accumulator = registers.zero_accumulator.first_register
        weight_address = registers.weight_address.first_register
        activation_address = registers.activation_address.first_register
        activation_scale_stage_address = (
            registers.activation_scale_stage_address.first_register
        )
        activation_lds_address = registers.activation_lds_address.first_register
        activation_scale_lds_address = (
            registers.activation_scale_lds_address.first_register
        )
        weight_lds_address = registers.weight_lds_address.first_register
        temporary = registers.temporary.first_register
        lane = registers.lane.first_register
        activation_row = registers.activation_row.first_register
        activation_group = registers.activation_group.first_register
        activation_read_address = registers.activation_read_address.first_register
        weight_row = registers.weight_row.first_register
        tiled_registers: SignedInt8TiledLdsRegisters = registers

        asm.inst(
            f"v_lshlrev_b32 v{activation_scale_stage_address}, 2, v{activation_group}"
        )
        asm.inst(
            f"v_add_nc_u32 v{activation_scale_stage_address}, "
            f"v{activation_address}, v{activation_scale_stage_address}"
        )
        asm.inst(f"v_lshlrev_b32 v{temporary}, 5, v{activation_group}")
        asm.inst(
            f"v_add_nc_u32 v{activation_address}, v{activation_address}, v{temporary}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{activation_lds_address}, "
            f"{self.activation_row_stride}, v{activation_row}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{activation_scale_lds_address}, 2, v{activation_group}"
        )
        asm.inst(
            f"v_add_nc_u32 v{activation_scale_lds_address}, "
            f"v{activation_lds_address}, v{activation_scale_lds_address}"
        )
        asm.inst(f"v_lshlrev_b32 v{temporary}, 5, v{activation_group}")
        asm.inst(
            f"v_add_nc_u32 v{activation_lds_address}, "
            f"v{activation_lds_address}, v{temporary}"
        )
        asm.inst(f"v_and_b32 v{activation_read_address}, 15, v{lane}")
        asm.inst(
            f"v_mul_lo_u32 v{activation_read_address}, "
            f"{self.activation_row_stride}, v{activation_read_address}"
        )
        asm.inst(f"v_mul_lo_u32 v{temporary}, {weight_lds_row_stride}, v{weight_row}")
        asm.inst(f"v_add_nc_u32 v{weight_lds_address}, {weight_lds_base}, v{temporary}")
        self.emit_hoisted_weight_stage_setup(
            asm,
            tiled_registers,
            layout,
            weight_lds_base=weight_lds_base,
            weight_lds_row_stride=weight_lds_row_stride,
            paired_scale_reads=policy.scale_read == "PairedHoistedSecondBase",
        )

        emit_zero_vgpr_pairs(asm, sums, 8 * m_fragments)
        emit_zero_vgpr_pairs(asm, zero_accumulator, 8)
        asm.inst(f"s_mov_b32 s{loop_counter}, 0")

        asm.label(loop_label)
        self.emit_hoisted_weight_loads(asm, tiled_registers, group_base=0)
        self.emit_activation_loads(
            asm,
            tiled_registers,
            registers.activation_address,
            registers.activation_scale_stage_address,
            groups_per_lane,
        )
        self.emit_weight_writes(
            asm,
            tiled_registers,
            group_base=0,
            wait_counts=self.weight_then_activation_wait_counts(groups_per_lane),
        )
        self.emit_activation_writes(
            asm,
            tiled_registers,
            registers.activation_lds_address,
            registers.activation_scale_lds_address,
            groups_per_lane,
            trailing_vmem=0,
        )
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        for group in range(4):
            self.emit_group(
                asm,
                group,
                tiled_registers,
                layout,
                policy,
                m_fragments=m_fragments,
            )
        asm.inst("s_barrier")
        asm.inst(
            f"v_add_nc_u32 v{weight_address}, "
            f"{4 * packed_weight_block_bytes}, v{weight_address}"
        )
        for address in (activation_address, activation_scale_stage_address):
            asm.inst(f"v_add_nc_u32 v{address}, {activation_plane_stride}, v{address}")
        asm.inst(f"s_add_u32 s{loop_counter}, s{loop_counter}, 1")
        asm.inst(f"s_cmp_lt_u32 s{loop_counter}, {iteration_count}")
        asm.inst(f"s_cbranch_scc1 {loop_label}")

    def emit_tiled_bf16_store(
        self,
        asm: Assembly,
        registers: SignedInt8TiledLdsRegisters,
        *,
        m_fragments: int,
        row_byte_stride: int | str,
    ) -> None:
        """Add wave-N column byte offset, batch-round BF16 RNE, and store."""
        require(
            m_fragments in (2, 4, 8), "failed requirement: m_fragments in (2, 4, 8)"
        )
        sums = registers.sums.first_register
        output_address = registers.output_address.first_register
        store_auxiliary = registers.store_auxiliary.first_register
        lane = registers.lane.first_register
        wave = registers.wave.first_register
        temporary = registers.temporary.first_register
        rne_scratch = tuple(registers.c.first_register + 8 + i for i in range(8))

        asm.inst(f"v_lshlrev_b32 v{store_auxiliary}, 6, s2")
        asm.inst(f"v_lshlrev_b32 v{temporary}, 4, v{wave}")
        asm.inst(f"v_add_nc_u32 v{store_auxiliary}, v{store_auxiliary}, v{temporary}")
        asm.inst(f"v_lshrrev_b32 v{temporary}, 4, v{lane}")
        asm.inst(f"v_and_b32 v{temporary}, 1, v{temporary}")
        asm.inst(f"v_add_nc_u32 v{store_auxiliary}, v{store_auxiliary}, v{temporary}")
        asm.inst(f"v_lshlrev_b32 v{store_auxiliary}, 1, v{store_auxiliary}")
        asm.inst(
            f"v_add_nc_u32 v{output_address}, v{output_address}, v{store_auxiliary}"
        )
        for m_index in range(m_fragments):
            address_reg = output_address + m_index
            if m_index:
                asm.inst(
                    f"v_add_nc_u32 v{address_reg}, {row_byte_stride}, "
                    f"v{address_reg - 1}"
                )
            fragment = sums + 8 * m_index
            emit_bf16_rne_batch(
                asm,
                tuple(fragment + element for element in range(8)),
                rne_scratch,
            )
        asm.inst(f"s_clause {8 * m_fragments - 1}")
        for m_index in range(m_fragments):
            address_reg = output_address + m_index
            fragment = sums + 8 * m_index
            for element in range(8):
                offset = f" offset:{4 * element}" if element else ""
                asm.inst(
                    f"global_store_d16_hi_b16 v{address_reg}, "
                    f"v{fragment + element}, s[{self.kernarg + 4}:{self.kernarg + 5}]{offset}"
                )
