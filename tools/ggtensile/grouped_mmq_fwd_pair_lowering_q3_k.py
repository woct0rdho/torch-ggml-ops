"""K128-interleaved paired Q3_K lowering."""

from dataclasses import dataclass

from .grouped_mmq_fwd_pair_lowering_common import (
    GroupedForwardPairLoweringContext,
    GroupedK128Mechanics,
    emit_paired_k128_body,
)
from .grouped_mmq_fwd_pair_physical import (
    GroupedPairHalfLdsLayout,
    GroupedPairPhysicalPlan,
    GroupedPairQ3KVectorRegisterPlan,
)
from .kernel_writer_assembly import Assembly, LoweringResult
from .mmq_fwd_lowering_common import (
    emit_q3_k_payload_decode_ready_frontier,
    emit_q3_k_scale_decode_ready_frontier,
)
from .schema import require


@dataclass(frozen=True)
class GroupedQ3KPairedK128Lowering:
    """Emit one J64 tile that interleaves both Q3_K projections at K128."""

    context: GroupedForwardPairLoweringContext

    def _physical_plan(self) -> GroupedPairPhysicalPlan:
        return self.context.state.physical_plan

    def _registers(self) -> GroupedPairQ3KVectorRegisterPlan:
        registers = self._physical_plan().registers
        if not isinstance(registers, GroupedPairQ3KVectorRegisterPlan):
            raise TypeError("expected GroupedPairQ3KVectorRegisterPlan")
        return registers

    def _mechanics(self) -> GroupedK128Mechanics:
        physical = self._physical_plan()
        return GroupedK128Mechanics(
            layout=physical.layout,
            registers=physical.registers,
            scalar=physical.scalar_registers,
            packed_weight_row_bytes=self.context.state.packed_weight_row_bytes,
            activation_label_token="PairQ3K",
        )

    def emission(self) -> LoweringResult:
        return LoweringResult(self.body())

    def body(self) -> str:
        physical = self._physical_plan()
        mechanics = self._mechanics()
        return emit_paired_k128_body(
            self.context,
            physical,
            mechanics,
            quant_type="Q3_K",
            label_token="Q3K",
            block_bytes=110,
            emit_weight_half_decode=self._emit_weight_half_decode,
            emit_compute_projection=mechanics.emit_compute_projection,
        )

    def _emit_weight_half_decode(
        self,
        asm: Assembly,
        layout: GroupedPairHalfLdsLayout,
        weight_scalar: int,
        half: int,
    ) -> None:
        require(half in (0, 1), "failed requirement: half in (0, 1)")
        registers = self._registers()
        semantics = self.context.state.semantics
        part = registers.decode_auxiliary.first_register
        shift = part + 1
        address = registers.producer_address.first_register
        lds_address = registers.producer_lds_address.first_register
        scalar = self._physical_plan().scalar_registers
        is_second = weight_scalar == scalar.weights_second.first_register
        low_base = registers.producer_low_raw.first_register
        high_base = (
            registers.producer_high_raw_second.first_register
            if is_second
            else registers.producer_high_raw.first_register
        )
        metadata = (
            registers.producer_metadata_second.first_register
            if is_second
            else registers.producer_metadata.first_register
        )
        decoded = registers.decoded_payload.first_register

        asm.comment(f"Decode paired Q3_K selected K128 half {half} in two lane groups.")
        asm.inst(f"v_bfe_u32 v{part}, v{registers.lane.first_register}, 4, 1")
        asm.inst(f"v_lshlrev_b32 v{address}, 4, v{part}")
        asm.inst(
            f"v_add_nc_u32 v{address}, v{registers.weight_address.first_register}, v{address}"
        )
        if half == 0:
            asm.inst("s_clause 2")
        asm.inst(
            f"global_load_b128 v[{low_base}:{low_base + 3}], v{address}, "
            f"s[{weight_scalar}:{weight_scalar + 1}] offset:{32 + 32 * half}"
        )
        if half == 0:
            asm.inst(
                f"global_load_b128 v[{high_base}:{high_base + 3}], v{address}, "
                f"s[{weight_scalar}:{weight_scalar + 1}] offset:0"
            )
            asm.inst(
                f"global_load_b128 v[{metadata}:{metadata + 3}], "
                f"v{registers.weight_address.first_register}, "
                f"s[{weight_scalar}:{weight_scalar + 1}] offset:94"
            )
        asm.inst("s_waitcnt vmcnt(0)")
        asm.inst(f"v_lshlrev_b32 v{address}, 4, v{part}")
        asm.inst(
            f"v_add_nc_u32 v{lds_address}, v{registers.weight_lds_address.first_register}, v{address}"
        )
        for local_group in range(4):
            logical_group = 4 * half + local_group
            low_shift = 2 * local_group
            high_shift = (logical_group + 6) % 8
            emit_q3_k_payload_decode_ready_frontier(
                asm,
                low_base=low_base,
                high_base=high_base,
                decoded_base=decoded,
                high_tmp_base=registers.decode_payload_high.first_register,
                low_shift=low_shift,
                high_shift=high_shift,
            )
            asm.inst(
                f"ds_write_b128 v{lds_address}, v[{decoded}:{decoded + 3}] "
                f"offset:{32 * local_group}"
            )

        asm.inst(
            f"v_cvt_f32_f16 v{registers.decode_d.first_register}, v{metadata + 3}.h"
        )
        asm.inst(f"v_lshlrev_b32 v{address}, 2, v{part}")
        asm.inst(
            f"v_add_nc_u32 v{lds_address}, v{registers.weight_lds_address.first_register}, v{address}"
        )
        asm.inst(f"v_lshlrev_b32 v{shift}, 3, v{part}")
        emit_q3_k_scale_decode_ready_frontier(
            asm,
            semantics,
            half=half,
            metadata_base=metadata,
            half_shift_reg=shift,
            decode_d_reg=registers.decode_d.first_register,
            scales_base=registers.decode_scale_frontier.first_register,
            auxiliary_base=registers.decode_scale_auxiliary_frontier.first_register,
            lds_address=lds_address,
            weight_scale_offset=layout.weight_scale_offset,
        )
