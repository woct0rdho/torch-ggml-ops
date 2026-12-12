"""Dedicated six-argument lowering for batched Q8_0 forward."""

from dataclasses import dataclass
from typing import ClassVar

from tools.abi import BATCHED_FWD_ABI

from .batched_mmq_fwd_spec import DerivedBatchedForwardState
from .kernel_writer_assembly import (
    Assembly,
    emit_kernel_trailer,
    emit_pointer_kernarg_loads,
    emit_scale_sgpr_u32,
    emit_scale_u32,
    emit_u64_stride_pointer_rebase,
)
from .mmq_fwd_lowering_signed_i8_tiled import SignedInt8TiledLdsMechanics
from .mmq_fwd_physical import (
    SignedInt8TiledLdsRegisters,
    SignedInt8TiledLdsScaleLayout,
)
from .schema import require


@dataclass(frozen=True)
class BatchedForwardLoweringContext:
    kernel_name: str
    state: DerivedBatchedForwardState


@dataclass(frozen=True)
class BatchedQ8ForwardLowering:
    """Emit the batched ABI around composed signed-int8 tiled-LDS mechanics."""

    context: BatchedForwardLoweringContext
    KERNARG: ClassVar[int] = 6
    LOOP_COUNTER: ClassVar[int] = 5

    def body(self) -> str:
        return self._body_batched_small_m_tiled_lds()

    def _body_batched_small_m_tiled_lds(self) -> str:
        asm = Assembly()
        state = self.context.state
        physical = state.physical.ordinary
        mechanics = SignedInt8TiledLdsMechanics(
            self.KERNARG,
            state.contract.activation_block_bytes,
            physical.layout.activation_row_stride,
            physical.data_movement,
        )
        macro_tile_m = state.ordinary.kernel_spec.macro_tile[0]
        m_fragments = macro_tile_m // 16
        registers = physical.registers
        name = self.context.kernel_name
        row_stride = state.ordinary.packed_weight_row_bytes
        iteration_count = state.ordinary.activation_blocks_per_row
        activation_address = registers.activation_address.first_register
        temporary = registers.temporary.first_register
        activation_row = registers.activation_row.first_register

        layout = physical.layout
        policy = physical.policy
        require(
            policy.scale_read == "PairedHoistedSecondBase",
            'failed requirement: policy.scale_read == "PairedHoistedSecondBase"',
        )
        tiled_registers: SignedInt8TiledLdsRegisters = registers
        tiled_scale_layout: SignedInt8TiledLdsScaleLayout = layout
        groups = state.problem.groups
        activation_global_row_stride = state.contract.activation_block_bytes
        activation_stride_sgpr = state.physical.activation_plane_stride_sgpr

        asm.comment("Load the batched Q8_0 pointers and scalar dimensions.")
        emit_pointer_kernarg_loads(asm, self.KERNARG, BATCHED_FWD_ABI, wait=False)
        asm.inst(
            f"s_load_dword s{self.KERNARG + 6}, s[0:1], "
            f"0x{BATCHED_FWD_ABI.offset('tokens'):x}"
        )
        asm.inst(
            f"s_load_dword s{self.KERNARG + 7}, s[0:1], "
            f"0x{BATCHED_FWD_ABI.offset('out_features'):x}"
        )
        asm.inst(
            f"s_load_dwordx2 s[{self.KERNARG + 8}:{self.KERNARG + 9}], "
            f"s[0:1], 0x{BATCHED_FWD_ABI.offset('bytes_per_group'):x}"
        )
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.comment(
            "Select the packed weight group with workgroup z via 64-bit rebase."
        )
        bpg_lo = self.KERNARG + 8
        emit_u64_stride_pointer_rebase(
            asm,
            index_sgpr=4,
            stride_sgpr=bpg_lo,
            temporary_lo=bpg_lo,
            temporary_hi=bpg_lo + 1,
            pointers=(self.KERNARG,),
            scratch_sgpr=self.LOOP_COUNTER,
        )
        asm.comment("Map four waves to sixteen output-feature rows each.")
        mechanics.emit_lane_wave_weight_row(asm, tiled_registers, row_stride)

        asm.comment("Map the activation tile to token rows within one batched group.")
        groups_per_lane = mechanics.emit_small_m_split_workitems(
            asm, registers, macro_tile_m=macro_tile_m
        )
        emit_scale_u32(asm, temporary, groups, activation_row)
        asm.inst(f"v_add_nc_u32 v{temporary}, s4, v{temporary}")
        asm.inst(
            f"v_mul_lo_u32 v{activation_address}, "
            f"{activation_global_row_stride}, v{temporary}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{temporary}, "
            f"{activation_global_row_stride * macro_tile_m * groups}, s3"
        )
        asm.inst(
            f"v_add_nc_u32 v{activation_address}, v{temporary}, v{activation_address}"
        )
        asm.inst(
            f"s_mul_i32 s{activation_stride_sgpr}, s{self.KERNARG + 6}, "
            f"{activation_global_row_stride * groups}"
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
            packed_weight_block_bytes=state.contract.packed_weight_block_bytes,
            activation_plane_stride=f"s{activation_stride_sgpr}",
            iteration_count=iteration_count,
            loop_counter=self.LOOP_COUNTER,
            loop_label=".LBatchedQ80BlockLoop",
        )

        self._emit_batched_tiled_store(asm, mechanics, tiled_registers, m_fragments)
        emit_kernel_trailer(asm, name)
        return asm.text()

    def _emit_batched_tiled_store(
        self,
        asm: Assembly,
        mechanics: SignedInt8TiledLdsMechanics,
        registers: SignedInt8TiledLdsRegisters,
        m_fragments: int,
    ) -> None:
        """Store the tile through the flattened [tokens*groups, N] view."""
        output_address = registers.output_address.first_register
        lane = registers.lane.first_register
        temporary = registers.temporary.first_register
        groups = self.context.state.problem.groups
        macro_tile_m = self.context.state.ordinary.kernel_spec.macro_tile[0]
        asm.comment("Store batched rows as BF16 RNE in [tokens, groups, N].")
        asm.inst(f"v_and_b32 v{temporary}, 15, v{lane}")
        emit_scale_u32(asm, temporary, groups, temporary)
        emit_scale_sgpr_u32(asm, self.LOOP_COUNTER, macro_tile_m * groups, 3)
        asm.inst(f"s_add_u32 s{self.LOOP_COUNTER}, s4, s{self.LOOP_COUNTER}")
        asm.inst(f"v_add_nc_u32 v{output_address}, s{self.LOOP_COUNTER}, v{temporary}")
        asm.inst(
            f"v_mul_lo_u32 v{output_address}, s{self.KERNARG + 7}, v{output_address}"
        )
        asm.inst(f"v_lshlrev_b32 v{output_address}, 1, v{output_address}")
        emit_scale_sgpr_u32(asm, self.LOOP_COUNTER, 32 * groups, self.KERNARG + 7)
        mechanics.emit_tiled_bf16_store(
            asm,
            registers,
            m_fragments=m_fragments,
            row_byte_stride=f"s{self.LOOP_COUNTER}",
        )
