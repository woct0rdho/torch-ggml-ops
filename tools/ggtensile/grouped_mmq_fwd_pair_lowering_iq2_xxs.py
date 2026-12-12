"""K128-interleaved paired IQ2_XXS lowering."""

from dataclasses import dataclass
from typing import ClassVar

from .codebooks import iq2_xxs_grid_rodata
from .grouped_mmq_fwd_pair_lowering_common import (
    GroupedForwardPairLoweringContext,
    GroupedK128Mechanics,
    emit_paired_k128_body,
)
from .grouped_mmq_fwd_pair_physical import (
    GroupedPairCodebookVectorRegisterPlan,
    GroupedPairHalfLdsLayout,
    GroupedPairPhysicalPlan,
)
from .kernel_writer_assembly import Assembly, LoweringResult
from .schema import require


@dataclass(frozen=True)
class GroupedIQ2XXSPairedK128Lowering:
    """Emit one typed row tile with explicit IQ2_XXS grid/sign reconstruction."""

    context: GroupedForwardPairLoweringContext

    GRID_SYMBOL: ClassVar[str] = ".LGGTensilePairIQ2XXSGrid"

    def _physical_plan(self) -> GroupedPairPhysicalPlan:
        return self.context.state.physical_plan

    def _registers(self) -> GroupedPairCodebookVectorRegisterPlan:
        registers = self._physical_plan().registers
        if not isinstance(registers, GroupedPairCodebookVectorRegisterPlan):
            raise TypeError("expected GroupedPairCodebookVectorRegisterPlan")
        return registers

    def _mechanics(self) -> GroupedK128Mechanics:
        physical = self._physical_plan()
        return GroupedK128Mechanics(
            layout=physical.layout,
            registers=physical.registers,
            scalar=physical.scalar_registers,
            packed_weight_row_bytes=self.context.state.packed_weight_row_bytes,
            activation_label_token="PairIQ2XXS",
        )

    def emission(self) -> LoweringResult:
        return LoweringResult(self.body(), (iq2_xxs_grid_rodata(self.GRID_SYMBOL),))

    def body(self) -> str:
        mechanics = self._mechanics()
        return emit_paired_k128_body(
            self.context,
            self._physical_plan(),
            mechanics,
            quant_type="IQ2_XXS",
            label_token="IQ2XXS",
            block_bytes=66,
            emit_weight_half_decode=self._emit_weight_half_decode,
            emit_compute_projection=lambda asm, sums: mechanics.emit_compute_projection(
                asm, sums, groups_per_scale=2
            ),
            codebook_symbol=self.GRID_SYMBOL,
            init_group_offset=True,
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
        grid_base = self._physical_plan().scalar_registers.grid_base.first_register
        mechanics = self._mechanics()
        d = registers.producer_d.first_register
        packed = registers.producer_indices.first_register
        part = registers.decode_auxiliary.first_register
        address = registers.producer_address.first_register
        lds_address = registers.producer_lds_address.first_register
        decoded = registers.decoded_payload.first_register
        codebook = registers.codebook_payload.first_register

        asm.comment(
            f"Decode paired IQ2_XXS selected K128 half {half} in two lane groups."
        )
        asm.inst(f"v_bfe_u32 v{part}, v{registers.lane.first_register}, 4, 1")
        asm.inst(f"v_lshlrev_b32 v{address}, 4, v{part}")
        asm.inst(
            f"v_add_nc_u32 v{address}, v{registers.weight_address.first_register}, "
            f"v{address}"
        )
        asm.inst("s_clause 2")
        asm.inst(
            f"global_load_ushort v{d}, "
            f"v{registers.weight_address.first_register}, "
            f"s[{weight_scalar}:{weight_scalar + 1}] offset:0"
        )
        for local in range(2):
            asm.inst(
                f"global_load_b64 v[{packed + 2 * local}:{packed + 2 * local + 1}], "
                f"v{address}, s[{weight_scalar}:{weight_scalar + 1}] "
                f"offset:{2 + 32 * half + 8 * local}"
            )
        asm.inst("s_waitcnt vmcnt(0)")
        asm.inst(f"v_cvt_f32_f16 v{d}, v{d}.l")
        asm.inst(f"v_mul_f32 v{d}, 0.125, v{d}")

        # Precompute all eight codebook byte offsets and issue one s_clause 7 burst.
        addr_regs = (
            decoded,
            decoded + 1,
            decoded + 2,
            decoded + 3,
            part + 1,
            part + 2,
            part + 3,
            part + 4,
        )
        for local in range(2):
            index_register = packed + 2 * local
            for subgroup in range(4):
                dst = addr_regs[4 * local + subgroup]
                if subgroup == 0:
                    asm.inst(f"v_and_b32 v{dst}, 0xff, v{index_register}")
                else:
                    asm.inst(f"v_bfe_u32 v{dst}, v{index_register}, {8 * subgroup}, 8")
                asm.inst(f"v_lshlrev_b32 v{dst}, 3, v{dst}")
        asm.inst("s_clause 7")
        for entry, addr_reg in enumerate(addr_regs):
            grid = codebook + 2 * entry
            asm.inst(
                f"global_load_b64 v[{grid}:{grid + 1}], v{addr_reg}, "
                f"s[{grid_base}:{grid_base + 1}]"
            )
        asm.inst("s_waitcnt vmcnt(0)")

        # Hoist payload and scale LDS lane bases once before the two-group loop.
        asm.inst(f"v_lshlrev_b32 v{address}, 6, v{part}")
        asm.inst(
            f"v_add_nc_u32 v{lds_address}, v{registers.weight_lds_address.first_register}, "
            f"v{address}"
        )
        asm.inst(f"v_lshlrev_b32 v{address}, 4, v{part}")
        asm.inst(
            f"v_add_nc_u32 v{address}, v{registers.weight_lds_address.first_register}, "
            f"v{address}"
        )

        scale_dword_offset = layout.weight_scale_offset // 4
        for local in range(2):
            sign_register = packed + 2 * local + 1
            for start in (0, 2):
                for subgroup in range(start, start + 2):
                    sign_byte = part + 1
                    asm.inst(
                        f"v_bfe_u32 v{sign_byte}, v{sign_register}, {7 * subgroup}, 7"
                    )
                    parity = part + 4
                    asm.inst(f"v_bcnt_u32_b32 v{parity}, v{sign_byte}, 0")
                    asm.inst(f"v_and_b32 v{parity}, 1, v{parity}")
                    asm.inst(f"v_lshlrev_b32 v{parity}, 7, v{parity}")
                    asm.inst(f"v_xor_b32 v{sign_byte}, v{sign_byte}, v{parity}")
                    grid = codebook + 8 * local + 2 * subgroup
                    mechanics.emit_signed_grid_dword(
                        asm,
                        grid,
                        sign_byte,
                        0,
                        decoded + 2 * (subgroup - start),
                    )
                    mechanics.emit_signed_grid_dword(
                        asm,
                        grid + 1,
                        sign_byte,
                        4,
                        decoded + 2 * (subgroup - start) + 1,
                    )
                payload_offset = 32 * local + 16 * (start // 2)
                offset_text = f" offset:{payload_offset}" if payload_offset else ""
                asm.inst(
                    f"ds_write_b128 v{lds_address}, v[{decoded}:{decoded + 3}]{offset_text}"
                )

            scale = part + 3
            asm.inst(f"v_lshrrev_b32 v{scale}, 27, v{sign_register}")
            asm.inst(f"v_or_b32 v{scale}, 1, v{scale}")
            asm.inst(f"v_cvt_f32_u32 v{scale}, v{scale}")
            asm.inst(f"v_mul_f32 v{scale}, v{d}, v{scale}")
            asm.inst(
                f"ds_write2_b32 v{address}, v{scale}, v{scale} "
                f"offset0:{scale_dword_offset + 2 * local} "
                f"offset1:{scale_dword_offset + 2 * local + 1}"
            )
