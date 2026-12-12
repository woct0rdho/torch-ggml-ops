"""Half-LDS K128 lowering for grouped IQ2_S MMQ forward."""

from dataclasses import dataclass
from typing import ClassVar, cast

from .codebooks import iq2_s_grid_rodata
from .grouped_mmq_fwd_pair_lowering_common import (
    GroupedK128Mechanics,
    emit_codebook_address,
)
from .grouped_mmq_fwd_pair_lowering_iq2_s import emit_iq2_s_weight_half_decode
from .grouped_mmq_fwd_physical import GroupedIQ2SFullWeightPhysicalPlan
from .grouped_mmq_fwd_spec import GroupedForwardLoweringContext
from .grouped_route import GroupedRouteEmitter
from .kernel_writer_assembly import (
    Assembly,
    LoweringResult,
    emit_kernel_trailer,
    emit_zero_vgpr_pairs,
)


@dataclass(frozen=True)
class GroupedIQ2SFullWeightLdsLowering:
    """Emit a J64 routed tile sharing the K128 half-LDS IQ2_S codebook decode."""

    context: GroupedForwardLoweringContext

    GRID_SYMBOL: ClassVar[str] = ".LGGTensileIQ2SGrid"

    def _physical_plan(self) -> GroupedIQ2SFullWeightPhysicalPlan:
        return cast(GroupedIQ2SFullWeightPhysicalPlan, self.context.state.physical_plan)

    def _mechanics(self) -> GroupedK128Mechanics:
        physical = self._physical_plan()
        return GroupedK128Mechanics(
            layout=physical.layout,
            registers=physical.registers,
            scalar=physical.scalar_registers,
            packed_weight_row_bytes=self.context.state.packed_weight_row_bytes,
            activation_label_token="IQ2S",
        )

    def emission(self) -> LoweringResult:
        return LoweringResult(
            self.body(),
            (iq2_s_grid_rodata(self.GRID_SYMBOL),),
        )

    def body(self) -> str:
        physical = self._physical_plan()
        mechanics = self._mechanics()
        layout = physical.layout
        registers = physical.registers
        scalar = physical.scalar_registers
        state = self.context.state
        asm = Assembly()
        name = self.context.kernel_name
        GroupedRouteEmitter(scalar, state.route).emit(asm)

        emit_codebook_address(
            asm,
            scalar.grid_base.first_register,
            self.GRID_SYMBOL,
            "Materialize the local IQ2_S codebook address without an ABI pointer.",
        )
        asm.inst(
            f"s_mul_i32 s{scalar.activation_plane_stride.first_register}, "
            f"s{scalar.nrows_activation.first_register}, "
            f"{state.contract.activation_block_bytes}"
        )
        asm.inst(
            f"s_mov_b32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_begin.first_register}"
        )
        mechanics.emit_invariant_addresses(
            asm,
            comment="Map four waves to 64 output columns and split each K128 half.",
        )
        asm.inst(f"s_mov_b32 s{scalar.group_offset.first_register}, 0x03020100")
        emit_zero_vgpr_pairs(asm, registers.zero_accumulator.first_register, 8)

        asm.label(".LGroupedIQ2SRowLoop")
        asm.inst(
            f"s_sub_u32 s{scalar.row_tile_rows.first_register}, "
            f"s{scalar.row_end.first_register}, s{scalar.row_start.first_register}"
        )
        asm.inst(f"s_cmp_le_u32 s{scalar.row_tile_rows.first_register}, 64")
        asm.inst("s_cbranch_scc1 .LGroupedIQ2SRowsReady")
        asm.inst(f"s_mov_b32 s{scalar.row_tile_rows.first_register}, 64")
        asm.label(".LGroupedIQ2SRowsReady")
        asm.inst(
            f"s_add_u32 s{scalar.row_tile_end.first_register}, "
            f"s{scalar.row_start.first_register}, s{scalar.row_tile_rows.first_register}"
        )
        asm.inst(
            f"s_mul_i32 s{scalar.packed_block_offset.first_register}, "
            f"s{scalar.row_start.first_register}, "
            f"{state.contract.activation_block_bytes}"
        )
        emit_zero_vgpr_pairs(asm, registers.sums.first_register, 32)
        asm.inst(f"s_mov_b32 s{scalar.loop_counter.first_register}, 0")

        asm.label(".LGroupedIQ2SBlockLoop")
        for half in (0, 1):
            if half:
                asm.inst(
                    f"s_add_u32 s{scalar.packed_block_offset.first_register}, "
                    f"s{scalar.packed_block_offset.first_register}, "
                    f"s{scalar.activation_plane_stride.first_register}"
                )
            emit_iq2_s_weight_half_decode(
                asm,
                layout=layout,
                registers=registers,
                mechanics=mechanics,
                semantics=state.semantics,
                weight_scalar=scalar.weights.first_register,
                grid_base=scalar.grid_base.first_register,
                half=half,
            )
            mechanics.emit_linear_activation_stage(asm, stage_index=half)
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
            mechanics.emit_compute_projection(asm, registers.sums.first_register)
            asm.inst("s_barrier")

        asm.inst(
            f"s_add_u32 s{scalar.packed_block_offset.first_register}, "
            f"s{scalar.packed_block_offset.first_register}, "
            f"s{scalar.activation_plane_stride.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_address.first_register}, "
            f"{state.contract.packed_weight_block_bytes}, "
            f"v{registers.weight_address.first_register}"
        )
        asm.inst(
            f"s_add_u32 s{scalar.loop_counter.first_register}, "
            f"s{scalar.loop_counter.first_register}, 1"
        )
        asm.inst(
            f"s_cmp_lt_u32 s{scalar.loop_counter.first_register}, "
            f"{state.blocks_per_weight_row}"
        )
        asm.inst("s_cbranch_scc1 .LGroupedIQ2SBlockLoop")
        asm.inst(
            f"v_sub_nc_u32 v{registers.weight_address.first_register}, "
            f"v{registers.weight_address.first_register}, {state.packed_weight_row_bytes}"
        )

        mechanics.emit_store_projection(
            asm,
            registers.sums.first_register,
            scalar.output.first_register,
            out_features=state.problem.out_features,
            comment="Store four route-bounds-masked J64 BF16 fragments.",
        )
        asm.inst(
            f"s_add_u32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_start.first_register}, 64"
        )
        asm.inst(
            f"s_cmp_lt_u32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_end.first_register}"
        )
        asm.inst("s_cbranch_scc1 .LGroupedIQ2SRowLoop")
        asm.label(".LGroupedQ4KExit")
        emit_kernel_trailer(asm, name)
        return asm.text()
