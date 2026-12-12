"""Codebook (IQ2_S, IQ2_XXS) backward weight codecs.

Uses scaled 3-magnitude BF16 palette decoding (`v_perm_b32 + v_bfi_b32`,
`csrc/mmb/mmb_perm_grids.cuh`) for `IQ2_XXS` (4 KiB perm grid in LDS) and
global-codebook `IQ2_S` (16 KiB perm grid in `.rodata`), and 4-wide VOPD
FP32->BF16 decoding for LDS-codebook `IQ2_S` (preserving the 8 KiB LDS grid).
"""

from collections.abc import Callable

from .kernel_writer_assembly import (
    Assembly,
    emit_bf16_rne_batch,
    pick_bank_safe_vgpr,
)
from .mmq_bwd_physical import BackwardPhysicalPlan, BackwardRegisterPlan
from .mmq_bwd_spec import DerivedBackwardState
from .schema import require


class BackwardIQCodecsMixin:
    """Mixin implementing IQ2_S and IQ2_XXS backward codebook codecs."""

    state: DerivedBackwardState
    physical: BackwardPhysicalPlan
    registers: BackwardRegisterPlan

    def _emit_block_addresses(
        self,
        asm: Assembly,
        quant_type: str,
        *,
        emit_all_rows: bool = True,
    ) -> tuple[int, int]:
        raise NotImplementedError

    def _emit_bf16_lds_store_batch(
        self,
        asm: Assembly,
        elements: tuple[int, ...],
        row: int,
        k_span: int,
        values: tuple[int, ...],
        roundings: tuple[int, ...],
    ) -> None:
        raise NotImplementedError

    def _emit_iq2_apply_signs_batch(
        self,
        asm: Assembly,
        payload: int,
        sign_fields: tuple[tuple[int, int], ...],
        *,
        sign_bits: tuple[int, ...],
        selectors: tuple[int, ...],
    ) -> None:
        """Apply packed 4-bit sign fields to signed IQ2 grid bytes in a batch."""
        r = self.registers
        for output, (signs, shift) in zip(sign_bits, sign_fields, strict=True):
            asm.inst(f"v_bfe_u32 v{output}, v{signs}, {shift}, 4")
        for selector, bits in zip(selectors, sign_bits, strict=True):
            asm.inst(f"v_mul_lo_u32 v{selector}, 0x810204, v{bits}")
        for selector in selectors:
            asm.inst(
                f"v_and_or_b32 v{selector}, v{selector}, 0x04040404, s{r.input_half}"
            )
        for item, negative in enumerate(sign_bits):
            asm.inst(f"v_sub_nc_u32 v{negative}, 0x01010100, v{payload + item}")
        for item, (negative, selector) in enumerate(
            zip(sign_bits, selectors, strict=True)
        ):
            asm.inst(
                f"v_perm_b32 v{payload + item}, v{negative}, "
                f"v{payload + item}, v{selector}"
            )

    def _emit_iq2_palette_build(
        self,
        asm: Assembly,
        *,
        db_reg: int,
        sign_lo: int,
        sign_hi: int,
        p0_dst: int,
        p1_dst: int,
        t0: int,
        t1: int,
        t2: int,
        t3: int,
    ) -> None:
        """Build 3-magnitude BF16 palette `{bf16(43*|db|), {bf16(25*|db|), bf16(8*|db|)}}`.

        Absorbs negative `db` by flipping the sign bits so palette magnitudes
        are guaranteed non-negative for 1-instruction `v_bfi_b32` sign injection.
        """
        asm.inst(f"v_ashrrev_i32 v{t0}, 31, v{db_reg}")
        asm.inst(f"v_xor_b32 v{sign_lo}, v{sign_lo}, v{t0}")
        if sign_hi != sign_lo:
            asm.inst(f"v_xor_b32 v{sign_hi}, v{sign_hi}, v{t0}")
        asm.inst(f"v_and_b32 v{db_reg}, 0x7fffffff, v{db_reg}")

        asm.inst(f"v_mul_f32 v{t0}, 8.0, v{db_reg}")
        asm.inst(f"v_mul_f32 v{t1}, 25.0, v{db_reg}")
        asm.inst(f"v_mul_f32 v{p1_dst}, 43.0, v{db_reg}")
        emit_bf16_rne_batch(asm, (t0, t1, p1_dst), (t2, t3, p0_dst))
        asm.inst(f"v_perm_b32 v{p0_dst}, v{t1}, v{t0}, 0x07060302")

    def _emit_iq2_palette_store_pair(
        self,
        asm: Assembly,
        *,
        row: int,
        k_span: int,
        first_element: int,
        packed_bf16_reg: int,
    ) -> None:
        """Write one packed BF16 pair `{el+1, el}` into two consecutive LDS rows."""
        lds_addr_lo, lds_off_lo = self.physical.lds.decoded_store_location(
            self.registers, self.physical.address, first_element, row, k_span
        )
        lds_addr_hi, lds_off_hi = self.physical.lds.decoded_store_location(
            self.registers, self.physical.address, first_element + 1, row, k_span
        )
        asm.inst(f"ds_store_b16 v{lds_addr_lo}, v{packed_bf16_reg} offset:{lds_off_lo}")
        asm.inst(
            f"ds_store_b16_d16_hi v{lds_addr_hi}, v{packed_bf16_reg} offset:{lds_off_hi}"
        )

    def _emit_iq2_palette_decode_row(
        self,
        asm: Assembly,
        *,
        row: int,
        db_reg: int,
        sign_lo: int,
        sign_hi: int,
        packed_16bit_signs: bool,
        sel_base: int,
        scratch: int,
        smask_sgpr: int,
    ) -> None:
        """Decode one 16-value IQ2 row via scaled BF16 palette `v_perm_b32 + v_bfi_b32`."""
        k_span = self.state.spec.geometry.depth_u // self.physical.decoder.rows
        p0, p1 = scratch, scratch + 1
        m3, m2, m1, m0 = scratch + 2, scratch + 3, scratch + 4, scratch + 5
        self._emit_iq2_palette_build(
            asm,
            db_reg=db_reg,
            sign_lo=sign_lo,
            sign_hi=sign_hi,
            p0_dst=p0,
            p1_dst=p1,
            t0=m3,
            t1=m2,
            t2=m1,
            t3=m0,
        )
        for group in range(2):
            if group == 0:
                asm.inst(f"v_and_b32 v{m3}, 0xff, v{sign_lo}")
            elif packed_16bit_signs:
                asm.inst(f"v_bfe_u32 v{m3}, v{sign_hi}, 8, 8")
            else:
                asm.inst(f"v_and_b32 v{m3}, 0xff, v{sign_hi}")
            asm.inst(f"v_lshlrev_b32 v{m2}, 9, v{m3}")
            asm.inst(f"v_lshl_or_b32 v{m3}, v{m3}, 24, v{m2}")
            asm.inst(f"v_lshlrev_b32 v{m2}, 2, v{m3}")
            asm.inst(f"v_lshlrev_b32 v{m1}, 4, v{m3}")
            asm.inst(f"v_lshlrev_b32 v{m0}, 6, v{m3}")
            sels = tuple(sel_base + 4 * group + k for k in range(4))
            for sel in sels:
                asm.inst(f"v_perm_b32 v{sel}, v{p1}, v{p0}, v{sel}")
            for sel, mask in zip(sels, (m0, m1, m2, m3), strict=True):
                asm.inst(f"v_bfi_b32 v{sel}, s{smask_sgpr}, v{mask}, v{sel}")
            for k, sel in enumerate(sels):
                self._emit_iq2_palette_store_pair(
                    asm,
                    row=row,
                    k_span=k_span,
                    first_element=8 * group + 2 * k,
                    packed_bf16_reg=sel,
                )

    def _emit_iq2_s_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        r = self.registers
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        a = r.address
        t = r.temporary
        self._emit_block_addresses(asm, "IQ2_S")

        asm.comment("Map each lane to one IQ2_S aligned 16-value group.")
        asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
        asm.inst(f"v_lshlrev_b32 v{t}, 4, v{t}")
        asm.inst(f"v_add_nc_u32 v{t}, s{r.scalar_temporary}, v{t}")
        asm.inst(f"v_lshrrev_b32 v{t + 1}, 4, v{t}")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 1, v{t + 1}")
        for row in range(self.physical.decoder.rows):
            block_address = a + row
            metadata = r.quant_scale + 4 * row
            asm.inst(f"v_add_nc_u32 v{t + 2}, v{block_address}, v{t + 1}")
            asm.inst(
                f"global_load_ushort v{metadata}, v{t + 2}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:2"
            )
            asm.inst(
                f"global_load_ushort v{metadata + 1}, v{t + 2}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:34"
            )
            asm.inst(f"v_lshrrev_b32 v{t + 2}, 2, v{t + 1}")
            asm.inst(f"v_add_nc_u32 v{t + 3}, v{block_address}, v{t + 2}")
            asm.inst(
                f"global_load_d16_u8 v{metadata + 2}, v{t + 3}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:66"
            )
            asm.inst(
                f"global_load_d16_u8 v{metadata + 3}, v{t + 3}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:74"
            )
            asm.inst(
                f"global_load_d16_b16 v{r.quant_dm + row}, v{block_address}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_iq2_s_global_reads_from_current_addresses(self, asm: Assembly) -> None:
        """Issue IQ2_S reads using addresses derived by a paired projection."""
        r = self.registers
        a = r.address
        t = r.temporary
        for row in range(self.physical.decoder.rows):
            block_address = a + row
            metadata = r.quant_scale + 4 * row
            asm.inst(f"v_add_nc_u32 v{t + 3}, v{block_address}, v{t + 1}")
            asm.inst(
                f"global_load_ushort v{metadata}, v{t + 3}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:2"
            )
            asm.inst(
                f"global_load_ushort v{metadata + 1}, v{t + 3}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:34"
            )
            asm.inst(f"v_add_nc_u32 v{t + 3}, v{block_address}, v{t + 2}")
            asm.inst(
                f"global_load_d16_u8 v{metadata + 2}, v{t + 3}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:66"
            )
            asm.inst(
                f"global_load_d16_u8 v{metadata + 3}, v{t + 3}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:74"
            )
            asm.inst(
                f"global_load_d16_b16 v{r.quant_dm + row}, v{block_address}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )

    def _emit_iq2_s_decode(self, asm: Assembly, *, label_suffix: str = "") -> None:
        if not self.physical.lds.codebook_in_lds:
            del label_suffix
            self._emit_iq2_s_decode_prepare_addresses(asm)
            rows = self.physical.decoder.rows
            for row_start in range(0, rows, 2):
                batch = min(2, rows - row_start)
                asm.inst(f"s_clause {2 * batch - 1}")
                for slot in range(batch):
                    self._emit_iq2_s_global_perm_reads(
                        asm,
                        dst_base=self.registers.valu_b + 8 * slot,
                        row=row_start + slot,
                    )
                asm.inst("s_waitcnt vmcnt(0)")
                for slot in range(batch):
                    self._emit_iq2_s_global_perm_decode_row(
                        asm,
                        row=row_start + slot,
                        sel_base=self.registers.valu_b + 8 * slot,
                    )
            return
        self._emit_iq2_s_decode_prepare(asm, label_suffix=label_suffix)
        self._emit_iq2_s_decode_chunks(asm)

    def _emit_iq2_s_decode_prepare(self, asm: Assembly, *, label_suffix: str) -> None:
        del label_suffix
        require(
            self.physical.lds.codebook_in_lds,
            "failed requirement: pipelined IQ2_S decode expects LDS codebook",
        )
        self._emit_iq2_s_decode_prepare_rows(asm, direct_global=False)
        asm.inst("s_waitcnt lgkmcnt(0)")
        self._emit_iq2_s_decode_prepare_finish(asm)

    def _emit_iq2_s_decode_prepare_addresses(self, asm: Assembly) -> None:
        self._emit_iq2_s_decode_prepare_rows(asm, direct_global=True)

    def _emit_iq2_s_decode_prepare_rows(
        self,
        asm: Assembly,
        *,
        direct_global: bool,
    ) -> None:
        r = self.registers
        t = r.temporary
        asm.comment(
            "Materialize direct IQ2_S perm-grid offsets before issuing reads."
            if direct_global
            else "Load the two IQ2_S codebook entries for each lane-owned group."
        )
        asm.inst(f"v_and_b32 v{t}, 1, v{r.serial}")
        asm.inst(f"v_lshlrev_b32 v{t}, 2, v{t}")
        for row in range(self.physical.decoder.rows):
            metadata = r.quant_scale + 4 * row
            payload = r.global_read_b + 4 * row
            asm.inst(f"v_lshrrev_b32 v{t + 1}, v{t}, v{metadata + 2}")
            asm.inst(f"v_and_b32 v{t + 3}, 3, v{t + 1}")
            asm.inst(f"v_and_b32 v{t + 2}, 0xff, v{metadata}")
            asm.inst(f"v_lshl_or_b32 v{t + 2}, v{t + 3}, 8, v{t + 2}")
            if direct_global:
                asm.inst(f"v_lshlrev_b32 v{payload}, 4, v{t + 2}")
            else:
                asm.inst(f"v_lshlrev_b32 v{t + 4}, 3, v{t + 2}")
                self._emit_iq2_s_codebook_load(asm, payload, t + 4)
            asm.inst(f"v_bfe_u32 v{t + 2}, v{metadata}, 8, 8")
            asm.inst(f"v_bfe_u32 v{t + 3}, v{t + 1}, 2, 2")
            asm.inst(f"v_lshl_or_b32 v{t + 2}, v{t + 3}, 8, v{t + 2}")
            if direct_global:
                asm.inst(f"v_lshlrev_b32 v{payload + 2}, 4, v{t + 2}")
            else:
                asm.inst(f"v_lshlrev_b32 v{t + 4}, 3, v{t + 2}")
                self._emit_iq2_s_codebook_load(asm, payload + 2, t + 4)
            asm.inst(f"v_cvt_f32_f16 v{r.quant_dm + row}, v{r.quant_dm + row}.l")
            asm.inst(f"v_bfe_u32 v{t + 1}, v{metadata + 3}, v{t}, 4")
            asm.inst(f"v_cvt_f32_u32 v{t + 1}, v{t + 1}")
            asm.inst(f"v_add_f32 v{t + 1}, 0.5, v{t + 1}")
            asm.inst(f"v_mul_f32 v{metadata + 2}, 0.25, v{r.quant_dm + row}")
            asm.inst(f"v_mul_f32 v{metadata + 2}, v{t + 1}, v{metadata + 2}")
            asm.inst(f"v_mov_b32 v{metadata + 3}, v{metadata + 1}")

    def _emit_iq2_s_global_perm_reads(
        self,
        asm: Assembly,
        *,
        dst_base: int,
        row: int = 0,
    ) -> None:
        base = self.registers.codebook_base
        addr_base = self.registers.global_read_b + 4 * row
        asm.inst(
            f"global_load_b128 v[{dst_base}:{dst_base + 3}], "
            f"v{addr_base}, s[{base}:{base + 1}]"
        )
        asm.inst(
            f"global_load_b128 v[{dst_base + 4}:{dst_base + 7}], "
            f"v{addr_base + 2}, s[{base}:{base + 1}]"
        )

    def _emit_iq2_s_global_perm_decode_row(
        self,
        asm: Assembly,
        *,
        row: int,
        sel_base: int,
    ) -> None:
        r = self.registers
        metadata = r.quant_scale + 4 * row
        asm.comment("Decode IQ2_S scaled BF16 palette via v_perm_b32 + v_bfi_b32.")
        self._emit_iq2_palette_decode_row(
            asm,
            row=row,
            db_reg=metadata + 2,
            sign_lo=metadata + 3,
            sign_hi=metadata + 3,
            packed_16bit_signs=True,
            sel_base=sel_base,
            scratch=r.temporary,
            smask_sgpr=r.input_half,
        )

    def _emit_iq2_s_decode_prepare_finish(self, asm: Assembly) -> None:
        r = self.registers
        t = r.temporary
        for row in range(self.physical.decoder.rows):
            metadata = r.quant_scale + 4 * row
            payload = r.global_read_b + 4 * row
            self._emit_iq2_apply_signs_batch(
                asm,
                payload,
                tuple((metadata + 3, 4 * dword) for dword in range(4)),
                sign_bits=tuple(t + item for item in range(4)),
                selectors=tuple(t + 4 + item for item in range(4)),
            )

    def _emit_iq2_s_decode_chunks(self, asm: Assembly) -> None:
        asm.comment("Decode IQ2_S codebook values and signed scales into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_iq2_s_decode_chunk(asm, chunk)

    def _emit_iq2_s_codebook_load(
        self,
        asm: Assembly,
        destination: int,
        address: int,
    ) -> None:
        asm.inst(
            f"ds_load_b64 v[{destination}:{destination + 1}], v{address} "
            f"offset:{self.physical.lds.effective_codebook_offset}"
        )

    def _emit_iq2_s_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        row = chunk // 4
        element_start = 4 * (chunk % 4)
        k_span = self.state.spec.geometry.depth_u // self.physical.decoder.rows
        packed = r.global_read_b + 4 * row + chunk % 4
        value = r.temporary
        db = r.quant_scale + 4 * row + 2
        scale_copy = pick_bank_safe_vgpr(db, (value + 6, value + 7))
        if chunk % 4 == 0:
            asm.inst(f"v_mov_b32 v{scale_copy}, v{db}")
        values = tuple(value + item for item in range(4))
        for item, output in enumerate(values):
            asm.inst(f"v_bfe_i32 v{output}, v{packed}, {8 * item}, 8")
        for output in values:
            asm.inst(f"v_cvt_f32_i32_e32 v{output}, v{output}")
        for first, second in ((values[0], values[1]), (values[2], values[3])):
            asm.inst(
                f"v_dual_mul_f32 v{first}, v{db}, v{first} :: "
                f"v_dual_mul_f32 v{second}, v{scale_copy}, v{second}"
            )
        roundings = tuple(
            reg for reg in range(value + 4, value + 9) if reg != scale_copy
        )
        self._emit_bf16_lds_store_batch(
            asm,
            tuple(range(element_start, element_start + 4)),
            row,
            k_span,
            values,
            roundings,
        )

    def _emit_iq2_xxs_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        r = self.registers
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        t = r.temporary
        self._emit_block_addresses(asm, "IQ2_XXS")

        asm.comment("Map each lane to one IQ2_XXS aligned 16-value group.")
        asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
        asm.inst(f"v_lshlrev_b32 v{t}, 4, v{t}")
        asm.inst(f"v_add_nc_u32 v{t}, s{r.scalar_temporary}, v{t}")
        asm.inst(f"v_lshrrev_b32 v{t + 1}, 5, v{t}")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 3, v{t + 1}")
        self._emit_iq2_xxs_global_reads_from_current_addresses(asm)
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_iq2_xxs_global_reads_from_current_addresses(self, asm: Assembly) -> None:
        """Issue IQ2_XXS reads using addresses derived by a paired projection."""
        r = self.registers
        a = r.address
        t = r.temporary
        for row in range(self.physical.decoder.rows):
            metadata = r.quant_scale + 2 * row
            asm.inst(f"v_add_nc_u32 v{t + 2}, v{a + row}, v{t + 1}")
            asm.inst(
                f"global_load_b64 v[{metadata}:{metadata + 1}], v{t + 2}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:2"
            )
            asm.inst(
                f"global_load_d16_b16 v{r.quant_dm + row}, v{a + row}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )

    def _emit_iq2_xxs_perm_codebook_reads(
        self,
        asm: Assembly,
        *,
        lane_group: int,
        sel_base: int,
        row_start: int,
        row_count: int,
    ) -> None:
        require(
            self.physical.lds.codebook_in_lds,
            "failed requirement: self.physical.lds.codebook_in_lds",
        )
        r = self.registers
        t = r.temporary
        asm.comment("Load IQ2_XXS perm-grid selectors from disjoint LDS.")
        asm.inst(f"v_and_b32 v{lane_group}, 1, v{r.serial}")
        asm.inst(f"v_lshlrev_b32 v{lane_group}, 4, v{lane_group}")
        for slot in range(row_count):
            row = row_start + slot
            metadata = r.quant_scale + 2 * row
            dst = sel_base + 8 * slot
            asm.inst(f"v_bfe_u32 v{t}, v{metadata}, v{lane_group}, 8")
            asm.inst(f"v_add_nc_u32 v{t + 1}, 8, v{lane_group}")
            asm.inst(f"v_bfe_u32 v{t + 1}, v{metadata}, v{t + 1}, 8")
            asm.inst(f"v_lshlrev_b32 v{t + 2}, 4, v{t}")
            asm.inst(f"v_lshlrev_b32 v{t + 3}, 4, v{t + 1}")
            asm.inst(
                f"ds_load_b128 v[{dst}:{dst + 3}], v{t + 2} "
                f"offset:{self.physical.lds.effective_codebook_offset}"
            )
            asm.inst(
                f"ds_load_b128 v[{dst + 4}:{dst + 7}], v{t + 3} "
                f"offset:{self.physical.lds.effective_codebook_offset}"
            )

    def _emit_iq2_xxs_reconstruct_signs_and_scale(
        self,
        asm: Assembly,
        *,
        row: int,
        lane_group: int,
        sign_lo: int,
        sign_hi: int,
    ) -> None:
        """Reconstruct parity-adjusted 8-bit signs and FP32 scale `db` for one row."""
        r = self.registers
        t = r.temporary
        metadata = r.quant_scale + 2 * row
        asm.inst(f"v_lshrrev_b32 v{t}, 3, v{lane_group}")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 3, v{t}")
        asm.inst(f"v_sub_nc_u32 v{t + 1}, v{t + 1}, v{t}")
        asm.inst(f"v_bfe_u32 v{sign_lo}, v{metadata + 1}, v{t + 1}, 7")
        asm.inst(f"v_add_nc_u32 v{t + 1}, 7, v{t + 1}")
        asm.inst(f"v_bfe_u32 v{sign_hi}, v{metadata + 1}, v{t + 1}, 7")
        asm.inst(f"v_bcnt_u32_b32 v{t + 2}, v{sign_lo}, 0")
        asm.inst(f"v_bcnt_u32_b32 v{t + 3}, v{sign_hi}, 0")
        asm.inst(f"v_and_b32 v{t + 2}, 1, v{t + 2}")
        asm.inst(f"v_and_b32 v{t + 3}, 1, v{t + 3}")
        asm.inst(f"v_lshlrev_b32 v{t + 2}, 7, v{t + 2}")
        asm.inst(f"v_lshlrev_b32 v{t + 3}, 7, v{t + 3}")
        asm.inst(f"v_xor_b32 v{sign_lo}, v{sign_lo}, v{t + 2}")
        asm.inst(f"v_xor_b32 v{sign_hi}, v{sign_hi}, v{t + 3}")
        # Bits 28-31 hold scale. Bit 27 is discarded by forcing oddness.
        asm.inst(f"v_lshrrev_b32 v{t + 4}, 27, v{metadata + 1}")
        asm.inst(f"v_or_b32 v{t + 4}, 1, v{t + 4}")
        asm.inst(f"v_cvt_f32_u32 v{t + 4}, v{t + 4}")
        asm.inst(f"v_cvt_f32_f16 v{r.quant_dm + row}, v{r.quant_dm + row}.l")
        asm.inst(f"v_mul_f32 v{r.quant_dm + row}, v{t + 4}, v{r.quant_dm + row}")
        asm.inst(f"v_mul_f32 v{r.quant_dm + row}, 0.125, v{r.quant_dm + row}")

    def _emit_iq2_xxs_decode(self, asm: Assembly, *, label_suffix: str = "") -> None:
        del label_suffix
        r = self.registers
        rows = self.physical.decoder.rows
        lane_group = r.global_read_b
        for row_start in range(0, rows, 2):
            batch = min(2, rows - row_start)
            self._emit_iq2_xxs_perm_codebook_reads(
                asm,
                lane_group=lane_group,
                sel_base=r.valu_b,
                row_start=row_start,
                row_count=batch,
            )
            asm.comment("Decode IQ2_XXS scaled BF16 palette into LDS.")
            for slot in range(batch):
                row = row_start + slot
                sign_lo = r.global_read_b + 4 * row + 1
                sign_hi = r.global_read_b + 4 * row + 2
                self._emit_iq2_xxs_reconstruct_signs_and_scale(
                    asm,
                    row=row,
                    lane_group=lane_group,
                    sign_lo=sign_lo,
                    sign_hi=sign_hi,
                )
            asm.inst("s_waitcnt lgkmcnt(0)")
            for slot in range(batch):
                row = row_start + slot
                self._emit_iq2_palette_decode_row(
                    asm,
                    row=row,
                    db_reg=r.quant_dm + row,
                    sign_lo=r.global_read_b + 4 * row + 1,
                    sign_hi=r.global_read_b + 4 * row + 2,
                    packed_16bit_signs=False,
                    sel_base=r.valu_b + 8 * slot,
                    scratch=r.temporary,
                    smask_sgpr=r.input_half,
                )

    def _emit_iq2_xxs_paired_codebook_decode(
        self,
        asm: Assembly,
        second: "BackwardIQCodecsMixin",
        *,
        emit_second_wait: Callable[[], None],
    ) -> None:
        """Overlap IQ2_XXS perm-grid LDS reads and palette decodes across a pair."""
        rows = self.physical.decoder.rows
        if rows == 1 and second.physical.decoder.rows == 1:
            first_lg = self.registers.global_read_b
            second_lg = second.registers.global_read_b
            self._emit_iq2_xxs_perm_codebook_reads(
                asm,
                lane_group=first_lg,
                sel_base=self.registers.valu_b,
                row_start=0,
                row_count=1,
            )
            emit_second_wait()
            second._emit_iq2_xxs_perm_codebook_reads(
                asm,
                lane_group=second_lg,
                sel_base=self.registers.valu_b + 8,
                row_start=0,
                row_count=1,
            )
            self._emit_iq2_xxs_reconstruct_signs_and_scale(
                asm,
                row=0,
                lane_group=first_lg,
                sign_lo=first_lg + 1,
                sign_hi=first_lg + 2,
            )
            asm.inst("s_waitcnt lgkmcnt(2)")
            self._emit_iq2_palette_decode_row(
                asm,
                row=0,
                db_reg=self.registers.quant_dm,
                sign_lo=first_lg + 1,
                sign_hi=first_lg + 2,
                packed_16bit_signs=False,
                sel_base=self.registers.valu_b,
                scratch=self.registers.temporary,
                smask_sgpr=self.registers.input_half,
            )
            second._emit_iq2_xxs_reconstruct_signs_and_scale(
                asm,
                row=0,
                lane_group=second_lg,
                sign_lo=second_lg + 1,
                sign_hi=second_lg + 2,
            )
            asm.inst("s_waitcnt lgkmcnt(16)")
            second._emit_iq2_palette_decode_row(
                asm,
                row=0,
                db_reg=second.registers.quant_dm,
                sign_lo=second_lg + 1,
                sign_hi=second_lg + 2,
                packed_16bit_signs=False,
                sel_base=self.registers.valu_b + 8,
                scratch=second.registers.temporary,
                smask_sgpr=second.registers.input_half,
            )
            return
        self._emit_iq2_xxs_decode(asm)
        emit_second_wait()
        second._emit_iq2_xxs_decode(asm)

    def _emit_iq2_xxs_decode_prepare(self, asm: Assembly, *, label_suffix: str) -> None:
        """Prepare IQ2_XXS perm-grid addresses, palettes, and signs for Double LDS."""
        del label_suffix
        require(
            self.physical.lds.codebook_in_lds,
            "failed requirement: self.physical.lds.codebook_in_lds",
        )
        r = self.registers
        t = r.temporary
        lane_group = t + 6
        asm.comment("Prepare IQ2_XXS perm-grid offsets, palettes, and parity signs.")
        asm.inst(f"v_and_b32 v{lane_group}, 1, v{r.serial}")
        asm.inst(f"v_lshlrev_b32 v{lane_group}, 4, v{lane_group}")
        for row in range(self.physical.decoder.rows):
            metadata = r.quant_scale + 2 * row
            payload = r.global_read_b + 4 * row
            asm.inst(f"v_bfe_u32 v{t}, v{metadata}, v{lane_group}, 8")
            asm.inst(f"v_add_nc_u32 v{t + 1}, 8, v{lane_group}")
            asm.inst(f"v_bfe_u32 v{t + 1}, v{metadata}, v{t + 1}, 8")
            asm.inst(f"v_lshlrev_b32 v{payload}, 4, v{t}")
            asm.inst(f"v_lshlrev_b32 v{payload + 1}, 4, v{t + 1}")
            sign_lo = payload + 2
            sign_hi = payload + 3
            self._emit_iq2_xxs_reconstruct_signs_and_scale(
                asm,
                row=row,
                lane_group=lane_group,
                sign_lo=sign_lo,
                sign_hi=sign_hi,
            )
            # Reuse metadata[0..1] (dead after sign/scale extract) to hold {p0, p1}.
            self._emit_iq2_palette_build(
                asm,
                db_reg=r.quant_dm + row,
                sign_lo=sign_lo,
                sign_hi=sign_hi,
                p0_dst=metadata,
                p1_dst=metadata + 1,
                t0=t,
                t1=t + 1,
                t2=t + 2,
                t3=t + 3,
            )

    def _emit_iq2_xxs_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        """Decode 4 IQ2_XXS elements (2 BF16 pairs) from prebuilt palette + LDS perm grid."""
        r = self.registers
        t = r.temporary
        row = chunk // 4
        sub = chunk % 4
        k_span = self.state.spec.geometry.depth_u // self.physical.decoder.rows
        payload = r.global_read_b + 4 * row
        p0 = r.quant_scale + 2 * row
        p1 = p0 + 1
        grid_addr = payload + (sub // 2)
        sign_reg = payload + 2 + (sub // 2)
        sel0, sel1 = r.valu_b, r.valu_b + 1
        asm.inst(
            f"ds_load_b64 v[{sel0}:{sel1}], v{grid_addr} "
            f"offset:{self.physical.lds.effective_codebook_offset + 8 * (sub % 2)}"
        )
        # Extract the 4 relevant sign bits into two sign-bit masks (bits 31 and 15).
        sign_shift = 4 * (sub % 2)
        asm.inst(f"v_bfe_u32 v{t}, v{sign_reg}, {sign_shift}, 4")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 13, v{t}")
        asm.inst(f"v_lshl_or_b32 v{t}, v{t}, 28, v{t + 1}")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 2, v{t}")
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst(f"v_perm_b32 v{sel0}, v{p1}, v{p0}, v{sel0}")
        asm.inst(f"v_perm_b32 v{sel1}, v{p1}, v{p0}, v{sel1}")
        asm.inst(f"v_bfi_b32 v{sel0}, s{r.input_half}, v{t + 1}, v{sel0}")
        asm.inst(f"v_bfi_b32 v{sel1}, s{r.input_half}, v{t}, v{sel1}")
        self._emit_iq2_palette_store_pair(
            asm,
            row=row,
            k_span=k_span,
            first_element=4 * sub,
            packed_bf16_reg=sel0,
        )
        self._emit_iq2_palette_store_pair(
            asm,
            row=row,
            k_span=k_span,
            first_element=4 * sub + 2,
            packed_bf16_reg=sel1,
        )
