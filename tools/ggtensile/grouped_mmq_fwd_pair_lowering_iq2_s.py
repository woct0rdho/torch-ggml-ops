"""K128-interleaved IQ2_S half-decode and paired lowering."""

from dataclasses import dataclass
from typing import ClassVar, Protocol

from .codebooks import iq2_s_grid_rodata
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
from .kernel_writer_assembly import Assembly, LoweringResult, RegisterAssignment
from .quant_semantics import QuantForwardSemantics


class K128IQ2SProducerRegisters(Protocol):
    @property
    def producer_d(self) -> RegisterAssignment: ...

    @property
    def producer_qh(self) -> RegisterAssignment: ...

    @property
    def producer_scales(self) -> RegisterAssignment: ...

    @property
    def producer_indices(self) -> RegisterAssignment: ...

    @property
    def producer_signs(self) -> RegisterAssignment: ...

    @property
    def codebook_payload(self) -> RegisterAssignment: ...

    @property
    def decoded_payload(self) -> RegisterAssignment: ...

    @property
    def decode_auxiliary(self) -> RegisterAssignment: ...

    @property
    def producer_address(self) -> RegisterAssignment: ...

    @property
    def producer_lds_address(self) -> RegisterAssignment: ...

    @property
    def weight_address(self) -> RegisterAssignment: ...

    @property
    def weight_lds_address(self) -> RegisterAssignment: ...

    @property
    def lane(self) -> RegisterAssignment: ...


def emit_iq2_s_weight_half_decode(
    asm: Assembly,
    *,
    layout: GroupedPairHalfLdsLayout,
    registers: K128IQ2SProducerRegisters,
    mechanics: GroupedK128Mechanics,
    semantics: QuantForwardSemantics,
    weight_scalar: int,
    grid_base: int,
    half: int,
) -> None:
    """Decode one K128 half of IQ2_S weights in two lane groups into half-LDS."""
    d_offset = semantics.payload_plane("d").byte_offset
    index_offset = semantics.payload_plane("grid_indices").byte_offset
    sign_offset = semantics.payload_plane("signs").byte_offset
    qh_offset = semantics.payload_plane("qh").byte_offset
    scale_offset = semantics.payload_plane("scales").byte_offset

    d = registers.producer_d.first_register
    qh = registers.producer_qh.first_register
    scales = registers.producer_scales.first_register
    idx_base = registers.producer_indices.first_register
    sgn_base = registers.producer_signs.first_register
    codebook = registers.codebook_payload.first_register
    decoded = registers.decoded_payload.first_register
    aux = registers.decode_auxiliary.first_register
    address = registers.producer_address.first_register
    lds_address = registers.producer_lds_address.first_register

    asm.comment(f"Decode IQ2_S selected K128 half {half} in two lane groups.")
    asm.inst(f"v_bfe_u32 v{aux}, v{registers.lane.first_register}, 4, 1")
    asm.inst(f"v_lshlrev_b32 v{address}, 3, v{aux}")
    asm.inst(
        f"v_add_nc_u32 v{address}, v{registers.weight_address.first_register}, v{address}"
    )
    asm.inst("s_clause 4")
    asm.inst(
        f"global_load_ushort v{d}, v{registers.weight_address.first_register}, "
        f"s[{weight_scalar}:{weight_scalar + 1}] offset:{d_offset}"
    )
    asm.inst(
        f"global_load_b32 v{qh}, v{registers.weight_address.first_register}, "
        f"s[{weight_scalar}:{weight_scalar + 1}] offset:{qh_offset + 4 * half}"
    )
    asm.inst(
        f"global_load_b32 v{scales}, v{registers.weight_address.first_register}, "
        f"s[{weight_scalar}:{weight_scalar + 1}] offset:{scale_offset + 4 * half}"
    )
    asm.inst(
        f"global_load_b64 v[{idx_base}:{idx_base + 1}], v{address}, "
        f"s[{weight_scalar}:{weight_scalar + 1}] offset:{index_offset + 16 * half}"
    )
    asm.inst(
        f"global_load_b64 v[{sgn_base}:{sgn_base + 1}], v{address}, "
        f"s[{weight_scalar}:{weight_scalar + 1}] offset:{sign_offset + 16 * half}"
    )
    asm.inst("s_waitcnt vmcnt(0)")

    asm.inst(f"v_cvt_f32_f16 v{d}, v{d}.l")
    asm.inst(f"v_mul_f32 v{d}, 0.25, v{d}")
    # Shift qh and scales once by 16*part so all four local groups use static bit offsets,
    # and hoist payload/scale LDS lane bases once before the decode loops.
    shift_tmp = aux + 1
    asm.inst(f"v_lshlrev_b32 v{shift_tmp}, 4, v{aux}")
    asm.inst(f"v_lshrrev_b32 v{qh}, v{shift_tmp}, v{qh}")
    asm.inst(f"v_lshrrev_b32 v{scales}, v{shift_tmp}, v{scales}")
    asm.inst(f"v_lshlrev_b32 v{shift_tmp}, 6, v{aux}")
    asm.inst(
        f"v_add_nc_u32 v{lds_address}, v{registers.weight_lds_address.first_register}, "
        f"v{shift_tmp}"
    )
    asm.inst(f"v_lshlrev_b32 v{shift_tmp}, 4, v{aux}")
    asm.inst(f"v_add_nc_u32 v{address}, {layout.weight_scale_offset}, v{shift_tmp}")
    asm.inst(
        f"v_add_nc_u32 v{address}, v{registers.weight_lds_address.first_register}, "
        f"v{address}"
    )

    addr_regs = (
        decoded,
        decoded + 1,
        decoded + 2,
        decoded + 3,
        aux,
        aux + 1,
        aux + 2,
        aux + 3,
    )
    high = aux + 4
    for local in range(4):
        idx_reg = idx_base + local // 2
        byte0_shift = 16 * (local % 2)
        dst0 = addr_regs[2 * local]
        if local == 0:
            asm.inst(f"v_and_b32 v{high}, 3, v{qh}")
        else:
            asm.inst(f"v_bfe_u32 v{high}, v{qh}, {4 * local}, 2")
        if byte0_shift == 0:
            asm.inst(f"v_and_b32 v{dst0}, 0xff, v{idx_reg}")
        else:
            asm.inst(f"v_bfe_u32 v{dst0}, v{idx_reg}, {byte0_shift}, 8")
        asm.inst(f"v_lshl_or_b32 v{dst0}, v{high}, 8, v{dst0}")
        asm.inst(f"v_lshlrev_b32 v{dst0}, 3, v{dst0}")

        dst1 = addr_regs[2 * local + 1]
        asm.inst(f"v_bfe_u32 v{high}, v{qh}, {4 * local + 2}, 2")
        asm.inst(f"v_bfe_u32 v{dst1}, v{idx_reg}, {byte0_shift + 8}, 8")
        asm.inst(f"v_lshl_or_b32 v{dst1}, v{high}, 8, v{dst1}")
        asm.inst(f"v_lshlrev_b32 v{dst1}, 3, v{dst1}")

    asm.inst("s_clause 7")
    for entry, addr_reg in enumerate(addr_regs):
        grid = codebook + 2 * entry
        asm.inst(
            f"global_load_b64 v[{grid}:{grid + 1}], v{addr_reg}, "
            f"s[{grid_base}:{grid_base + 1}]"
        )
    asm.inst("s_waitcnt vmcnt(0)")

    for local in range(4):
        signs = sgn_base + local // 2
        byte0_shift = 16 * (local % 2)
        grid = codebook + 4 * local
        sign_byte = aux
        for group in range(2):
            shift = byte0_shift + 8 * group
            if shift == 0:
                asm.inst(f"v_and_b32 v{sign_byte}, 0xff, v{signs}")
            else:
                asm.inst(f"v_bfe_u32 v{sign_byte}, v{signs}, {shift}, 8")
            mechanics.emit_signed_grid_dword(
                asm, grid + 2 * group, sign_byte, 0, decoded + 2 * group
            )
            mechanics.emit_signed_grid_dword(
                asm, grid + 2 * group + 1, sign_byte, 4, decoded + 2 * group + 1
            )
        payload_offset = f" offset:{16 * local}" if local else ""
        asm.inst(
            f"ds_write_b128 v{lds_address}, v[{decoded}:{decoded + 3}]{payload_offset}"
        )
        scale = aux + 1
        if local == 0:
            asm.inst(f"v_and_b32 v{scale}, 0xf, v{scales}")
        else:
            asm.inst(f"v_bfe_u32 v{scale}, v{scales}, {4 * local}, 4")
        asm.inst(f"v_cvt_f32_u32 v{scale}, v{scale}")
        asm.inst(f"v_add_f32 v{scale}, 0.5, v{scale}")
        asm.inst(f"v_mul_f32 v{scale}, v{d}, v{scale}")
        scale_offset_text = f" offset:{4 * local}" if local else ""
        asm.inst(f"ds_write_b32 v{address}, v{scale}{scale_offset_text}")


@dataclass(frozen=True)
class GroupedIQ2SPairedK128Lowering:
    """Emit one J64 tile that interleaves both projections at K128."""

    context: GroupedForwardPairLoweringContext

    GRID_SYMBOL: ClassVar[str] = ".LGGTensilePairIQ2SGrid"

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
        return emit_paired_k128_body(
            self.context,
            physical,
            mechanics,
            quant_type="IQ2_S",
            label_token="IQ2S",
            block_bytes=82,
            emit_weight_half_decode=self._emit_weight_half_decode,
            emit_compute_projection=mechanics.emit_compute_projection,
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
        emit_iq2_s_weight_half_decode(
            asm,
            layout=layout,
            registers=self._registers(),
            mechanics=self._mechanics(),
            semantics=self.context.state.semantics,
            weight_scalar=weight_scalar,
            grid_base=self._physical_plan().scalar_registers.grid_base.first_register,
            half=half,
        )
