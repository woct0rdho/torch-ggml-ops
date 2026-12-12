"""Signed-int8 tiled-LDS forward lowerings."""

from dataclasses import dataclass
from typing import ClassVar

from tools.abi import DENSE_FWD_ABI

from .kernel_writer_assembly import (
    Assembly,
    emit_kernel_trailer,
    emit_pointer_kernarg_loads,
    emit_zero_vgpr_pairs,
)
from .mmq_fwd_lowering_common import ForwardLoweringContext
from .mmq_fwd_lowering_signed_i8_tiled import SignedInt8TiledLdsMechanics
from .mmq_fwd_physical import (
    SignedInt8SmallMTiledLdsPhysicalPlan,
    SignedInt8TiledLdsRegisters,
    SignedInt8TiledLdsScaleLayout,
    SignedInt8WaveNTiledLdsPhysicalPlan,
)
from .model import ProblemSize


@dataclass(frozen=True)
class SignedInt8ForwardLowering:
    """Emit one validated signed-int8 mechanism without exact-key selection."""

    context: ForwardLoweringContext

    KERNARG: ClassVar[int] = 4
    LOOP_COUNTER: ClassVar[int] = 10

    def body(self) -> str:
        physical = self.context.state.physical_plan
        if isinstance(physical, SignedInt8WaveNTiledLdsPhysicalPlan):
            return self._body_signed_int8_wave_n_tiled_lds(physical)
        if isinstance(physical, SignedInt8SmallMTiledLdsPhysicalPlan):
            return self._body_signed_int8_small_m_tiled_lds(physical)
        raise TypeError(
            f"unsupported signed-int8 physical plan {type(physical).__name__}"
        )

    def _body_signed_int8_small_m_tiled_lds(
        self, physical: SignedInt8SmallMTiledLdsPhysicalPlan
    ) -> str:
        """Lower an exact M32/M64 wave-N Q8 tile with split-row staging."""
        asm = Assembly()
        mechanics = SignedInt8TiledLdsMechanics(
            self.KERNARG,
            self.context.state.contract.activation_block_bytes,
            physical.layout.activation_row_stride,
            physical.data_movement,
        )
        macro_tile_m = self.context.state.kernel_spec.macro_tile[0]
        m_fragments = macro_tile_m // 16
        registers = physical.registers
        name = self.context.kernel_name
        size = self.context.state.problem_size
        row_stride = self.context.state.packed_weight_row_bytes
        activation_plane_stride = self.context.state.activation_plane_stride_bytes
        iteration_count = self.context.state.activation_blocks_per_row
        activation_address = registers.activation_address.first_register
        temporary = registers.temporary.first_register
        activation_row = registers.activation_row.first_register

        layout = physical.layout
        policy = physical.policy
        tiled_registers: SignedInt8TiledLdsRegisters = registers
        tiled_scale_layout: SignedInt8TiledLdsScaleLayout = layout
        activation_global_row_stride = (
            self.context.state.contract.activation_block_bytes
        )

        asm.comment("Load pointers for an exact small-M wave-N Q8 tile.")
        emit_pointer_kernarg_loads(asm, self.KERNARG, DENSE_FWD_ABI)
        asm.comment("Map four waves to sixteen output-feature rows each.")
        mechanics.emit_lane_wave_weight_row(asm, tiled_registers, row_stride)

        asm.comment("Split each activation row across all 128 workitems.")
        groups_per_lane = mechanics.emit_small_m_split_workitems(
            asm, registers, macro_tile_m=macro_tile_m
        )
        asm.inst(
            f"v_mul_lo_u32 v{activation_address}, "
            f"{activation_global_row_stride}, v{activation_row}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{temporary}, "
            f"{activation_global_row_stride * macro_tile_m}, s3"
        )
        asm.inst(
            f"v_add_nc_u32 v{activation_address}, v{temporary}, v{activation_address}"
        )
        mechanics.emit_small_m_lds_setup_and_loop(
            asm,
            registers,
            tiled_scale_layout,
            policy,
            weight_lds_base=layout.weight_base,
            weight_lds_row_stride=layout.weight_row_stride,
            m_fragments=m_fragments,
            groups_per_lane=groups_per_lane,
            packed_weight_block_bytes=self.context.state.contract.packed_weight_block_bytes,
            activation_plane_stride=activation_plane_stride,
            iteration_count=iteration_count,
            loop_counter=self.LOOP_COUNTER,
            loop_label=".LForwardQ80SmallMTiledLdsBlockLoop",
        )

        self._emit_signed_int8_tiled_store(
            asm,
            mechanics,
            tiled_registers,
            size,
            m_fragments=m_fragments,
        )
        emit_kernel_trailer(asm, name)
        return asm.text()

    def _body_signed_int8_wave_n_tiled_lds(
        self, physical: SignedInt8WaveNTiledLdsPhysicalPlan
    ) -> str:
        """Lower a wave-N 128x64 Q8 tile with cooperative LDS operands."""
        asm = Assembly()
        layout = physical.layout
        mechanics = SignedInt8TiledLdsMechanics(
            self.KERNARG,
            self.context.state.contract.activation_block_bytes,
            layout.activation_row_stride,
            physical.data_movement,
        )
        registers = physical.registers
        policy = physical.policy
        tiled_registers: SignedInt8TiledLdsRegisters = registers
        tiled_scale_layout: SignedInt8TiledLdsScaleLayout = layout
        name = self.context.kernel_name
        size = self.context.state.problem_size
        row_stride = self.context.state.packed_weight_row_bytes
        activation_plane_stride = self.context.state.activation_plane_stride_bytes
        depth_u = self.context.state.kernel_spec.geometry.depth_u
        groups_per_iteration = depth_u // 8
        activation_planes_per_iteration = groups_per_iteration // 4
        iteration_count = (
            self.context.state.activation_blocks_per_row
            // activation_planes_per_iteration
        )
        sums = registers.sums.first_register
        zero_accumulator = registers.zero_accumulator.first_register
        weight_address = registers.weight_address.first_register
        activation_address = registers.activation_address.first_register
        activation_lds_address = registers.activation_lds_address.first_register
        weight_lds_address = registers.weight_lds_address.first_register
        temporary = registers.temporary.first_register
        lane = registers.lane.first_register
        wave = registers.wave.first_register
        activation_row = registers.activation_row.first_register
        activation_read_address = registers.activation_read_address.first_register
        weight_row = registers.weight_row.first_register

        activation_global_row_stride = (
            self.context.state.contract.activation_block_bytes
        )
        activation_lds_row_stride = layout.activation_row_stride
        weight_lds_base = layout.weight_base
        weight_lds_row_stride = layout.weight_row_stride
        weight_first = policy.stage_order == "WeightThenActivation"

        asm.comment("Load pointers for the HIP-shaped wave-N Q8 tile.")
        emit_pointer_kernarg_loads(asm, self.KERNARG, DENSE_FWD_ABI)
        asm.comment("Map each wave to sixteen output-feature rows.")
        mechanics.emit_lane_wave_weight_row(asm, tiled_registers, row_stride)
        asm.inst(f"v_lshlrev_b32 v{temporary}, 5, v{wave}")
        asm.inst(f"v_add_nc_u32 v{activation_row}, v{temporary}, v{lane}")
        asm.inst(
            f"v_mul_lo_u32 v{activation_address}, "
            f"{activation_global_row_stride}, v{activation_row}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{temporary}, "
            f"{activation_global_row_stride * self.context.state.kernel_spec.macro_tile[0]}, s3"
        )
        asm.inst(
            f"v_add_nc_u32 v{activation_address}, v{temporary}, v{activation_address}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{activation_lds_address}, "
            f"{activation_lds_row_stride}, v{activation_row}"
        )
        asm.comment("Hoist the lane-local activation LDS row base across all groups.")
        asm.inst(f"v_and_b32 v{activation_read_address}, 15, v{lane}")
        asm.inst(
            f"v_mul_lo_u32 v{activation_read_address}, "
            f"{activation_lds_row_stride}, v{activation_read_address}"
        )
        asm.inst(f"v_mul_lo_u32 v{temporary}, {weight_lds_row_stride}, v{weight_row}")
        asm.inst(f"v_add_nc_u32 v{weight_lds_address}, {weight_lds_base}, v{temporary}")
        mechanics.emit_hoisted_weight_stage_setup(
            asm,
            tiled_registers,
            tiled_scale_layout,
            weight_lds_base=weight_lds_base,
            weight_lds_row_stride=weight_lds_row_stride,
            paired_scale_reads=policy.scale_read == "PairedHoistedSecondBase",
        )

        emit_zero_vgpr_pairs(asm, sums, 64)
        asm.comment("Keep one zero WMMA fragment live across all reduction loops.")
        emit_zero_vgpr_pairs(asm, zero_accumulator, 8)
        asm.inst(f"s_mov_b32 s{self.LOOP_COUNTER}, 0")

        asm.label(".LForwardQ80HipTiledLdsBlockLoop")
        if weight_first:
            mechanics.emit_hoisted_weight_loads(asm, tiled_registers, group_base=0)
            mechanics.emit_activation_loads(
                asm,
                tiled_registers,
                registers.activation_address,
                registers.activation_address,
                4,
            )
            mechanics.emit_weight_writes(
                asm,
                tiled_registers,
                group_base=0,
                wait_counts=mechanics.weight_then_activation_wait_counts(4),
            )
            mechanics.emit_activation_writes(
                asm,
                tiled_registers,
                registers.activation_lds_address,
                registers.activation_lds_address,
                4,
                trailing_vmem=0,
            )
        elif policy.stage_order == "Interleaved":
            mechanics.emit_activation_loads(
                asm,
                tiled_registers,
                registers.activation_address,
                registers.activation_address,
                4,
            )
            mechanics.emit_hoisted_weight_loads(asm, tiled_registers, group_base=0)
            mechanics.emit_activation_writes(
                asm,
                tiled_registers,
                registers.activation_lds_address,
                registers.activation_lds_address,
                4,
                trailing_vmem=2 * mechanics.weight_group_load_count,
            )
            mechanics.emit_weight_writes(
                asm,
                tiled_registers,
                group_base=0,
            )
        else:
            raise ValueError(f"unsupported stage_order {policy.stage_order!r}")
        if groups_per_iteration == 8:
            mechanics.emit_hoisted_weight_loads(asm, tiled_registers, group_base=4)
            mechanics.emit_weight_writes(
                asm,
                tiled_registers,
                group_base=4,
            )
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        for group in range(4):
            mechanics.emit_group(
                asm,
                group,
                tiled_registers,
                tiled_scale_layout,
                policy,
            )
        if groups_per_iteration == 8:
            asm.inst(
                f"v_add_nc_u32 v{temporary}, {activation_plane_stride}, "
                f"v{activation_address}"
            )
            mechanics.emit_activation_loads(
                asm,
                tiled_registers,
                registers.temporary,
                registers.temporary,
                4,
            )
            asm.inst("s_barrier")
            mechanics.emit_activation_writes(
                asm,
                tiled_registers,
                registers.activation_lds_address,
                registers.activation_lds_address,
                4,
                trailing_vmem=0,
            )
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
            for group in range(4, 8):
                mechanics.emit_group(
                    asm,
                    group,
                    tiled_registers,
                    tiled_scale_layout,
                    policy,
                    activation_group=group - 4,
                )
        asm.inst("s_barrier")
        asm.inst(
            f"v_add_nc_u32 v{weight_address}, "
            f"{groups_per_iteration * self.context.state.contract.packed_weight_block_bytes}, "
            f"v{weight_address}"
        )
        asm.inst(
            f"v_add_nc_u32 v{activation_address}, "
            f"{activation_planes_per_iteration * activation_plane_stride}, "
            f"v{activation_address}"
        )
        asm.inst(f"s_add_u32 s{self.LOOP_COUNTER}, s{self.LOOP_COUNTER}, 1")
        asm.inst(f"s_cmp_lt_u32 s{self.LOOP_COUNTER}, {iteration_count}")
        asm.inst("s_cbranch_scc1 .LForwardQ80HipTiledLdsBlockLoop")

        self._emit_signed_int8_tiled_store(
            asm,
            mechanics,
            tiled_registers,
            size,
        )
        emit_kernel_trailer(asm, name)
        return asm.text()

    def _emit_signed_int8_tiled_store(
        self,
        asm: Assembly,
        mechanics: SignedInt8TiledLdsMechanics,
        registers: SignedInt8TiledLdsRegisters,
        size: ProblemSize,
        *,
        m_fragments: int = 8,
    ) -> None:
        """Store wave-N fragments as row-major BF16 with batched RNE."""
        output_address = registers.output_address.first_register
        lane = registers.lane.first_register
        temporary = registers.temporary.first_register
        asm.comment("Store eight wave-N fragments as row-major BF16.")
        asm.inst(f"v_and_b32 v{temporary}, 15, v{lane}")
        asm.inst(
            f"v_lshlrev_b32 v{output_address}, "
            f"{self.context.state.kernel_spec.macro_tile[0].bit_length() - 1}, s3"
        )
        asm.inst(f"v_add_nc_u32 v{output_address}, v{output_address}, v{temporary}")
        asm.inst(f"v_mul_lo_u32 v{output_address}, {2 * size.n}, v{output_address}")
        mechanics.emit_tiled_bf16_store(
            asm,
            registers,
            m_fragments=m_fragments,
            row_byte_stride=32 * size.n,
        )
