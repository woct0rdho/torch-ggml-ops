"""K-quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) and Q8_0 backward weight codecs."""

from .kernel_writer_assembly import Assembly, pick_bank_safe_vgpr
from .mmq_bwd_physical import BackwardPhysicalPlan, BackwardRegisterPlan
from .mmq_bwd_spec import BackwardExtraction, DerivedBackwardState


class BackwardKQuantCodecsMixin:
    """Mixin implementing Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, and Q8_0 backward codecs."""

    state: DerivedBackwardState
    physical: BackwardPhysicalPlan
    registers: BackwardRegisterPlan

    def _packed_row_geometry(self) -> tuple[int, int, int, int]:
        raise NotImplementedError

    def _emit_block_addresses(
        self,
        asm: Assembly,
        quant_type: str,
        *,
        emit_all_rows: bool = True,
    ) -> tuple[int, int]:
        raise NotImplementedError

    def _emit_bf16_lds_store(
        self,
        asm: Assembly,
        element: int,
        row: int,
        k_span: int,
        value: int,
        rounding: int,
    ) -> None:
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

    def _emit_superblock_lane_offset(self, asm: Assembly, destination: int) -> None:
        """Compute lane's 16-value element offset inside a 256-value superblock."""
        r = self.registers
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        asm.inst(f"v_and_b32 v{destination}, {n_tiles - 1}, v{r.serial}")
        asm.inst(f"v_lshlrev_b32 v{destination}, 4, v{destination}")
        asm.inst(f"v_add_nc_u32 v{destination}, s{r.scalar_temporary}, v{destination}")

    def _emit_lane_pair_share_guard_begin(
        self,
        asm: Assembly,
        scratch: int,
        comment: str,
    ) -> None:
        raise NotImplementedError

    def _emit_lane_pair_share_guard_end(self, asm: Assembly) -> None:
        raise NotImplementedError

    def _emit_ubyte_affine_bf16_stores(
        self,
        asm: Assembly,
        packed: int,
        row: int,
        first_element: int,
        *,
        use_dependency_plan: bool,
        scalar_bits: int | None = None,
    ) -> None:
        raise NotImplementedError

    def _emit_q2_k_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        q = r.global_read_b
        a = r.address
        t = r.temporary
        self._emit_block_addresses(asm, "Q2_K")

        asm.comment("Map each lane to one Q2_K 16-value scale/minimum group.")
        asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
        asm.inst(f"v_add_nc_u32 v{t}, s{r.scalar_temporary}, v{t}")
        asm.inst(f"v_lshrrev_b32 v{t + 1}, 3, v{t}")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 5, v{t + 1}")
        asm.inst(f"v_and_b32 v{t + 2}, 1, v{t}")
        asm.inst(f"v_lshl_add_u32 v{t + 1}, v{t + 2}, 4, v{t + 1}")
        asm.inst(f"v_lshrrev_b32 v{self.physical.address.quant_shift}, 1, v{t}")
        asm.inst(
            f"v_and_b32 v{self.physical.address.quant_shift}, 3, "
            f"v{self.physical.address.quant_shift}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{self.physical.address.quant_shift}, 1, "
            f"v{self.physical.address.quant_shift}"
        )

        for row in range(decoder_rows):
            asm.inst(f"v_add_nc_u32 v{t + 3}, v{a + row}, v{t + 1}")
            asm.inst(
                f"global_load_b128 v[{q + 4 * row}:{q + 4 * row + 3}], "
                f"v{t + 3}, s[{r.kernarg + 2}:{r.kernarg + 3}] offset:16"
            )
            asm.inst(f"v_add_nc_u32 v{t + 4}, v{a + row}, v{t}")
            asm.inst(
                f"global_load_d16_u8 v{r.quant_scale + row}, v{t + 4}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )
            asm.inst(
                f"global_load_b32 v{r.quant_dm + row}, v{a + row}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:80"
            )
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_q2_k_decode(
        self,
        asm: Assembly,
        *,
        label_suffix: str = "",
    ) -> None:
        self._emit_q2_k_decode_prepare(asm, label_suffix=label_suffix)
        asm.comment("Decode Q2_K two-bit payload and scale/minimum metadata into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_q2_k_decode_chunk(asm, chunk)

    def _emit_q2_k_decode_prepare(
        self,
        asm: Assembly,
        *,
        label_suffix: str,
    ) -> None:
        del label_suffix
        r = self.registers
        t = r.temporary
        asm.comment("Convert and scale Q2_K FP16 d/dmin metadata in FP32.")
        for row in range(self.physical.decoder.rows):
            dm = r.quant_dm + row
            scale = r.quant_scale + row
            d_scaled = t + 1 + 2 * row
            min_scaled = d_scaled + 1
            asm.inst(f"v_lshrrev_b32 v{min_scaled}, 16, v{dm}")
            asm.inst(f"v_lshrrev_b32 v{t}, 4, v{scale}")
            asm.inst(f"v_and_b32 v{scale}, 0x0f, v{scale}")
            asm.inst(f"v_and_b32 v{t}, 0x0f, v{t}")
            asm.inst(f"v_cvt_f32_ubyte0_e32 v{scale}, v{scale}")
            asm.inst(f"v_cvt_f32_ubyte0_e32 v{t}, v{t}")
            asm.inst(
                f"v_fma_mix_f32 v{d_scaled}, v{dm}, v{scale}, neg(0) op_sel_hi:[1,0,0]"
            )
            asm.inst(
                f"v_fma_mix_f32 v{min_scaled}, v{min_scaled}, v{t}, "
                "neg(0) op_sel_hi:[1,0,0]"
            )

    def _emit_q2_k_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        row = chunk // 4
        first_element = 4 * (chunk % 4)
        packed = r.global_read_b + 4 * row + first_element // 4
        asm.inst(
            f"v_lshrrev_b32 v{packed}, v{self.physical.address.quant_shift}, v{packed}"
        )
        asm.inst(f"v_and_b32 v{packed}, 0x03030303, v{packed}")
        self._emit_ubyte_affine_bf16_stores(
            asm,
            packed,
            row,
            first_element,
            use_dependency_plan=True,
        )

    def _emit_q3_k_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        r = self.registers
        t = r.temporary
        self._emit_block_addresses(asm, "Q3_K")

        asm.comment("Map each lane to a Q3_K 16-value group in the 256-value block.")
        self._emit_superblock_lane_offset(asm, t + 1)
        self._emit_q3_k_global_reads_from_current_addresses(asm)
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_q3_k_global_reads_from_current_addresses(self, asm: Assembly) -> None:
        """Issue Q3_K reads using block addresses and lane offset in t+1."""
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        q_low = r.global_read_b
        q_high = q_low + 4 * decoder_rows
        a = r.address
        t = r.temporary

        asm.inst(f"v_and_b32 v{t + 2}, 31, v{t + 1}")
        asm.inst(f"v_and_b32 v{t + 4}, 128, v{t + 1}")
        asm.inst(f"v_lshrrev_b32 v{t + 4}, 2, v{t + 4}")
        asm.inst(f"v_add_nc_u32 v{t + 3}, v{t + 2}, v{t + 4}")
        asm.inst(f"v_lshrrev_b32 v{t + 5}, 4, v{t + 1}")
        asm.inst(f"v_and_b32 v{t + 6}, 7, v{t + 5}")
        asm.inst(f"v_and_b32 v{t + 5}, 3, v{t + 5}")
        addr = t + 4
        for row in range(decoder_rows):
            block_address = a + row
            asm.inst(f"v_add_nc_u32 v{addr}, v{block_address}, v{t + 2}")
            asm.inst(
                f"global_load_b128 v[{q_high + 4 * row}:{q_high + 4 * row + 3}], "
                f"v{addr}, s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )
            asm.inst(f"v_add_nc_u32 v{addr}, v{block_address}, v{t + 3}")
            asm.inst(
                f"global_load_b128 v[{q_low + 4 * row}:{q_low + 4 * row + 3}], "
                f"v{addr}, s[{r.kernarg + 2}:{r.kernarg + 3}] offset:32"
            )
            asm.inst(f"v_add_nc_u32 v{addr}, v{block_address}, v{t + 6}")
            asm.inst(
                f"global_load_d16_u8 v{r.quant_scale + 2 * row}, v{addr}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:96"
            )
            asm.inst(f"v_add_nc_u32 v{addr}, v{block_address}, v{t + 5}")
            asm.inst(
                f"global_load_d16_u8 v{r.quant_scale + 2 * row + 1}, v{addr}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:104"
            )
            asm.inst(
                f"global_load_d16_b16 v{r.quant_dm + row}, v{block_address}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:108"
            )

    def _emit_q3_k_decode(
        self,
        asm: Assembly,
        *,
        label_suffix: str = "",
    ) -> None:
        self._emit_q3_k_decode_prepare(asm, label_suffix=label_suffix)
        asm.comment("Decode Q3_K 2-bit payload and high mask into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_q3_k_decode_chunk(asm, chunk)

    def _emit_q3_k_decode_prepare(
        self,
        asm: Assembly,
        *,
        label_suffix: str,
    ) -> None:
        del label_suffix
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        scale = r.quant_scale
        t = r.temporary

        asm.comment("Reconstruct Q3_K signed scale and d in FP32.")
        self._emit_superblock_lane_offset(asm, t)
        if self.physical.address.low_bitfield_shift == r.address + 2:
            asm.inst(f"v_and_b32 v{t + 1}, 127, v{t}")
            asm.inst(f"v_lshrrev_b32 v{t + 1}, 5, v{t + 1}")
            asm.inst(
                f"v_lshlrev_b32 v{self.physical.address.low_bitfield_shift}, 1, v{t + 1}"
            )
        asm.inst(f"v_lshrrev_b32 v{t + 1}, 4, v{t}")
        asm.inst(f"v_lshrrev_b32 v{t + 2}, 2, v{t + 1}")
        asm.inst(f"v_lshlrev_b32 v{t + 2}, 1, v{t + 2}")
        asm.inst(f"v_lshrrev_b32 v{t + 1}, 3, v{t + 1}")
        asm.inst(f"v_lshlrev_b32 v{t + 1}, 2, v{t + 1}")
        for row in range(decoder_rows):
            low = scale + 2 * row
            high = low + 1
            asm.inst(f"v_bfe_u32 v{low}, v{low}, v{t + 1}, 4")
            asm.inst(f"v_bfe_u32 v{high}, v{high}, v{t + 2}, 2")
            asm.inst(f"v_lshlrev_b32 v{t}, 4, v{high}")
            asm.inst(f"v_or_b32 v{low}, v{low}, v{t}")
            asm.inst(f"v_sub_nc_u32 v{low}, v{low}, 32")
            asm.inst(f"v_cvt_f32_i32_e32 v{low}, v{low}")
        for row in range(decoder_rows):
            low = scale + 2 * row
            d_scaled = t + 3 + row if row < 2 else r.quant_dm + row
            asm.inst(
                f"v_fma_mix_f32 v{d_scaled}, v{r.quant_dm + row}, v{low}, "
                "neg(0) op_sel_hi:[1,0,0]"
            )
        if self.physical.decoder.full_instruction_pairing:
            if decoder_rows == 1:
                asm.inst(f"v_mov_b32 v{t + 9}, v{t + 3}")
            else:
                asm.inst(
                    f"v_dual_mov_b32 v{t + 9}, v{t + 3} :: "
                    f"v_dual_mov_b32 v{t + 10}, v{t + 4}"
                )
        if self.state.spec.decode.extraction is BackwardExtraction.Packed:
            asm.inst(f"v_mov_b32 v{t + 2}, 4.0")
            if self.physical.decoder.full_instruction_pairing:
                asm.inst(f"v_mov_b32 v{t + 1}, 4.0")

    def _emit_q3_k_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        row = chunk // 4
        first_element = 4 * (chunk % 4)
        k_span = self.state.spec.geometry.depth_u // decoder_rows
        t = r.temporary
        low = r.global_read_b + 4 * row + first_element // 4
        high = r.global_read_b + 4 * decoder_rows + 4 * row + first_element // 4
        asm.inst(
            f"v_lshrrev_b32 v{low}, v{self.physical.address.low_bitfield_shift}, v{low}"
        )
        asm.inst(f"v_and_b32 v{low}, 0x03030303, v{low}")
        asm.inst(
            f"v_lshrrev_b32 v{high}, v{self.physical.address.quant_shift}, v{high}"
        )
        asm.inst(f"v_and_b32 v{high}, 0x01010101, v{high}")
        if self.state.spec.decode.extraction is BackwardExtraction.Packed:
            asm.inst(f"v_lshl_or_b32 v{low}, v{high}, 2, v{low}")
        else:
            asm.inst(f"v_xor_b32 v{high}, 0x01010101, v{high}")
            asm.inst(f"v_lshlrev_b32 v{high}, 2, v{high}")

        d_scaled = t + 3 + row if row < 2 else r.quant_dm + row
        if self.state.spec.decode.extraction is BackwardExtraction.Scalar:
            value = t + 5
            rounding = t + 6
            for element in range(first_element, first_element + 4):
                asm.inst(f"v_bfe_u32 v{rounding}, v{high}, {8 * (element % 4)}, 3")
                asm.inst(f"v_cvt_f32_u32_e32 v{rounding}, v{rounding}")
                asm.inst(f"v_bfe_u32 v{value}, v{low}, {8 * (element % 4)}, 2")
                asm.inst(f"v_cvt_f32_u32_e32 v{value}, v{value}")
                asm.inst(f"v_sub_f32 v{value}, v{value}, v{rounding}")
                asm.inst(f"v_mul_f32 v{value}, v{d_scaled}, v{value}")
                self._emit_bf16_lds_store(asm, element, row, k_span, value, rounding)
            return

        d_scaled_copy = t + 9 + row
        full_vopd = self.physical.decoder.full_instruction_pairing
        values = tuple(r.valu_b + item for item in range(4))
        roundings = tuple(r.valu_b + 4 + item for item in range(4))
        for item, output in enumerate(values):
            asm.inst(f"v_cvt_f32_ubyte{item}_e32 v{output}, v{low}")
        if full_vopd:
            for first, second in ((values[0], values[1]), (values[2], values[3])):
                asm.inst(
                    f"v_dual_sub_f32 v{first}, v{first}, v{t + 1} :: "
                    f"v_dual_sub_f32 v{second}, v{second}, v{t + 2}"
                )
            for first, second in ((values[0], values[1]), (values[2], values[3])):
                asm.inst(
                    f"v_dual_mul_f32 v{first}, v{d_scaled}, v{first} :: "
                    f"v_dual_mul_f32 v{second}, v{d_scaled_copy}, v{second}"
                )
        else:
            for output in values:
                asm.inst(f"v_sub_f32 v{output}, v{output}, v{t + 2}")
            for output in values:
                asm.inst(f"v_mul_f32 v{output}, v{d_scaled}, v{output}")
        self._emit_bf16_lds_store_batch(
            asm,
            tuple(range(first_element, first_element + 4)),
            row,
            k_span,
            values,
            roundings,
        )

    def _emit_q4_k_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        self._emit_q45_global_reads(
            asm, quant_type="Q4_K", wait_for_reads=wait_for_reads
        )

    def _emit_q5_k_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        self._emit_q45_global_reads(
            asm, quant_type="Q5_K", wait_for_reads=wait_for_reads
        )

    def _emit_q45_global_reads(
        self,
        asm: Assembly,
        *,
        quant_type: str,
        wait_for_reads: bool,
    ) -> None:
        is_q5 = quant_type == "Q5_K"
        r = self.registers
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        decoder_rows = self.physical.decoder.rows
        q_low = r.global_read_b
        q_high = q_low + 4 * decoder_rows
        dm = r.quant_dm
        scale = r.quant_scale
        a = r.address
        t = r.temporary
        _, row_delta = self._emit_block_addresses(
            asm,
            quant_type,
            emit_all_rows=(decoder_rows == 2),
        )

        asm.comment(
            "Build Q5_K payload and scale-byte addresses."
            if is_q5
            else "Build quant and scale-byte addresses."
        )
        direct_quant_mapping = self.state.spec.geometry.macro_tile1 == 128
        if direct_quant_mapping:
            asm.inst(f"v_and_b32 v{t}, 1, v{r.serial}")
            asm.inst(f"v_lshlrev_b32 v{t}, 4, v{t}")
            asm.inst(f"v_bfe_u32 v{t + 1}, v{r.serial}, 2, 1")
            asm.inst(f"v_lshl_add_u32 v{t + 1}, v{t + 1}, 5, v{t}")
            asm.inst(f"v_add_nc_u32 v{t + 1}, s{r.scalar_temporary}, v{t + 1}")
        else:
            asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
            asm.inst(f"v_lshlrev_b32 v{t}, 4, v{t}")
            asm.inst(f"v_add_nc_u32 v{t}, s{r.scalar_temporary}, v{t}")
            asm.inst(f"v_lshrrev_b32 v{t + 1}, 6, v{t}")
            asm.inst(f"v_lshlrev_b32 v{t + 1}, 5, v{t + 1}")
            asm.inst(f"v_and_b32 v{t + 5}, 31, v{t}")
            asm.inst(f"v_add_nc_u32 v{t + 1}, v{t + 1}, v{t + 5}")

        if decoder_rows > 2:
            if direct_quant_mapping:
                asm.inst(f"v_bfe_u32 v{t + 2}, v{r.serial}, 1, 2")
            else:
                asm.inst(f"v_lshrrev_b32 v{t + 2}, 5, v{t}")
                asm.inst(f"v_and_b32 v{t + 2}, 3, v{t + 2}")
            high_offset = t if direct_quant_mapping else t + 5
            for row in range(decoder_rows):
                block_address = a
                if row:
                    asm.inst(f"v_add_nc_u32 v{a + row}, {row * row_delta}, v{a}")
                    block_address = a + row
                if is_q5:
                    asm.inst(f"v_add_nc_u32 v{t + 3}, v{block_address}, v{high_offset}")
                    asm.inst(
                        f"global_load_b128 v[{q_high + 4 * row}:{q_high + 4 * row + 3}], "
                        f"v{t + 3}, s[{r.kernarg + 2}:{r.kernarg + 3}] offset:16"
                    )
                    asm.inst(f"v_add_nc_u32 v{t + 3}, v{block_address}, v{t + 1}")
                    asm.inst(
                        f"global_load_b128 v[{q_low + 4 * row}:{q_low + 4 * row + 3}], "
                        f"v{t + 3}, s[{r.kernarg + 2}:{r.kernarg + 3}] offset:48"
                    )
                    asm.inst(f"v_add_nc_u32 v{t + 4}, v{block_address}, v{t + 2}")
                    self._emit_q5_k_metadata_loads(asm, block_address, t + 4, row)
                else:
                    asm.inst(f"v_add_nc_u32 v{t + 3}, v{block_address}, v{t + 1}")
                    asm.inst(
                        f"global_load_b128 v[{q_low + 4 * row}:{q_low + 4 * row + 3}], "
                        f"v{t + 3}, s[{r.kernarg + 2}:{r.kernarg + 3}] offset:16"
                    )
                    asm.inst(
                        f"global_load_b32 v{dm + row}, "
                        f"v{block_address}, s[{r.kernarg + 2}:{r.kernarg + 3}]"
                    )
                    asm.inst(f"v_add_nc_u32 v{t + 4}, v{block_address}, v{t + 2}")
                    for scale_offset in (4, 8, 12):
                        scale_register = scale + 3 * row + scale_offset // 4 - 1
                        asm.inst(
                            f"global_load_d16_u8 v{scale_register}, "
                            f"v{t + 4}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                            f"offset:{scale_offset}"
                        )
            if wait_for_reads:
                asm.inst("s_waitcnt vmcnt(0)")
            return

        for row in range(decoder_rows):
            asm.inst(f"v_add_nc_u32 v{a + 2 + row}, v{a + row}, v{t + 1}")
        lane_share = self.state.spec.pipeline.packed_load_grouping.lane_share
        if lane_share == 2:
            self._emit_lane_pair_share_guard_begin(
                asm,
                t + 2,
                "Load Q5_K payload planes on one lane from each lane pair."
                if is_q5
                else "Load packed q bytes on one lane from each nibble pair.",
            )
        for row in range(decoder_rows):
            if is_q5:
                high_offset = t if direct_quant_mapping else t + 5
                asm.inst(f"v_add_nc_u32 v{t + 3}, v{a + row}, v{high_offset}")
                asm.inst(
                    f"global_load_b128 v[{q_high + 4 * row}:{q_high + 4 * row + 3}], "
                    f"v{t + 3}, s[{r.kernarg + 2}:{r.kernarg + 3}] offset:16"
                )
            asm.inst(
                f"global_load_b128 v[{q_low + 4 * row}:{q_low + 4 * row + 3}], "
                f"v{a + 2 + row}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                f"offset:{48 if is_q5 else 16}"
            )
        if lane_share == 2:
            self._emit_lane_pair_share_guard_end(asm)

        if direct_quant_mapping:
            asm.inst(f"v_bfe_u32 v{t + 1}, v{r.serial}, 1, 2")
        else:
            asm.inst(f"v_lshrrev_b32 v{t + 1}, 5, v{t}")
            asm.inst(f"v_and_b32 v{t + 1}, 3, v{t + 1}")
        asm.inst(f"v_add_nc_u32 v{a + 2}, v{a}, v{t + 1}")
        if is_q5:
            for row in range(decoder_rows):
                address_pair = a + 2
                if row:
                    asm.inst(f"v_add_nc_u32 v{a + 3}, {row * row_delta}, v{a + 2}")
                    address_pair = a + 3
                self._emit_q5_k_metadata_loads(asm, a + row, address_pair, row)
        else:
            for row in range(decoder_rows):
                asm.inst(
                    f"global_load_b32 v{dm + row}, v{a + row}, "
                    f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
                )
            for row in range(decoder_rows):
                address_pair = a + 2
                if row:
                    asm.inst(f"v_add_nc_u32 v{a + 3}, {row * row_delta}, v{a + 2}")
                    address_pair = a + 3
                for offset_idx, scale_offset in enumerate((4, 8, 12)):
                    asm.inst(
                        f"global_load_d16_u8 v{scale + 3 * row + offset_idx}, "
                        f"v{address_pair}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                        f"offset:{scale_offset}"
                    )
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_q5_k_metadata_loads(
        self,
        asm: Assembly,
        block_address: int,
        scale_address: int,
        row: int,
    ) -> None:
        r = self.registers
        if self.state.spec.decode.uses_vector_metadata_load:
            metadata = r.quant_dm + 4 * row
            asm.inst(
                f"global_load_b128 v[{metadata}:{metadata + 3}], "
                f"v{block_address}, s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )
            return
        scale = r.quant_scale + 3 * row
        asm.inst(
            f"global_load_b32 v{r.quant_dm + row}, v{block_address}, "
            f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
        )
        for scale_offset, scale_register in zip((4, 8, 12), range(3)):
            asm.inst(
                f"global_load_d16_u8 v{scale + scale_register}, "
                f"v{scale_address}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                f"offset:{scale_offset}"
            )

    def _emit_q45_metadata_prepare(
        self,
        asm: Assembly,
        *,
        label_suffix: str,
        quant_type: str,
    ) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        scale = r.quant_scale
        t = r.temporary
        is_q5 = quant_type == "Q5_K"
        vector_metadata = is_q5 and self.state.spec.decode.uses_vector_metadata_load
        asm.comment(f"Unpack {quant_type} six-bit scale/min fields.")
        if vector_metadata:
            asm.comment("Select the lane-owned Q5_K scale-byte triplet.")
            asm.inst(f"v_and_b32 v{t + 1}, 3, v{self.physical.address.quant_shift}")
            asm.inst(f"v_lshlrev_b32 v{t + 2}, 3, v{t + 1}")
            for row in range(decoder_rows):
                metadata = r.quant_dm + 4 * row
                for offset in (1, 2, 3):
                    asm.inst(
                        f"v_bfe_u32 v{metadata + offset}, "
                        f"v{metadata + offset}, v{t + 2}, 8"
                    )
        scale_odd = f".LScaleOdd{label_suffix}"
        scale_ready = f".LScaleReady{label_suffix}"
        asm.inst(f"s_cmp_eq_u32 s{r.input_half}, 0")
        asm.inst(f"s_cbranch_scc0 {scale_odd}")
        for row in range(decoder_rows):
            lo = r.quant_dm + 4 * row + 1 if vector_metadata else scale + 3 * row
            asm.inst(f"v_and_b32 v{lo}, 0x3f, v{lo}")
            asm.inst(f"v_and_b32 v{lo + 1}, 0x3f, v{lo + 1}")
        asm.inst(f"s_branch {scale_ready}")
        asm.label(scale_odd)
        for row in range(decoder_rows):
            lo = r.quant_dm + 4 * row + 1 if vector_metadata else scale + 3 * row
            minimum = lo + 1
            high = lo + 2
            asm.inst(f"v_lshrrev_b32 v{t}, 2, v{lo}")
            asm.inst(f"v_and_b32 v{t}, 0x30, v{t}")
            asm.inst(f"v_and_b32 v{lo}, 0x0f, v{high}")
            asm.inst(f"v_or_b32 v{lo}, v{lo}, v{t}")
            asm.inst(f"v_lshrrev_b32 v{t}, 2, v{minimum}")
            asm.inst(f"v_and_b32 v{t}, 0x30, v{t}")
            asm.inst(f"v_lshrrev_b32 v{minimum}, 4, v{high}")
            asm.inst(f"v_or_b32 v{minimum}, v{minimum}, v{t}")
        asm.label(scale_ready)

        asm.comment(
            "Convert and scale Q5_K d/dmin values in FP32."
            if is_q5
            else "Convert and scale packed FP16 d/dmin values in FP32."
        )
        for row in range(decoder_rows):
            if vector_metadata:
                dm = r.quant_dm + 4 * row
                lo = dm + 1
            else:
                dm = r.quant_dm + row
                lo = scale + 3 * row
            d_scaled = t + 1 + 2 * row
            min_scaled = d_scaled + 1
            asm.inst(f"v_lshrrev_b32 v{min_scaled}, 16, v{dm}")
            asm.inst(f"v_cvt_f32_ubyte0_e32 v{lo}, v{lo}")
            asm.inst(f"v_cvt_f32_ubyte0_e32 v{lo + 1}, v{lo + 1}")
            asm.inst(
                f"v_fma_mix_f32 v{d_scaled}, v{dm}, v{lo}, neg(0) op_sel_hi:[1,0,0]"
            )
            asm.inst(
                f"v_fma_mix_f32 v{min_scaled}, v{min_scaled}, v{lo + 1}, "
                "neg(0) op_sel_hi:[1,0,0]"
            )

    def _emit_q45_nibble_shift(self, asm: Assembly) -> None:
        t = self.registers.temporary
        asm.comment("Hoist the Q5_K low-payload nibble-half shift.")
        asm.inst(f"v_and_b32 v{t}, 1, v{self.physical.address.quant_shift}")
        asm.inst(f"v_lshlrev_b32 v{t}, 2, v{t}")

    def _emit_q4_k_decode_prepare(self, asm: Assembly, *, label_suffix: str) -> None:
        self._emit_q45_metadata_prepare(
            asm, label_suffix=label_suffix, quant_type="Q4_K"
        )

    def _emit_q4_k_decode(self, asm: Assembly, *, label_suffix: str = "") -> None:
        self._emit_q4_k_decode_prepare(asm, label_suffix=label_suffix)
        asm.comment("Decode 16 nibbles from each packed output row into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_q4_k_decode_chunk(asm, chunk)

    def _emit_q4_k_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        row = chunk // 4
        first_element = 4 * (chunk % 4)
        packed = r.global_read_b + 4 * row + first_element // 4
        asm.inst(
            f"v_lshrrev_b32 v{packed}, v{self.physical.address.quant_shift}, v{packed}"
        )
        asm.inst(f"v_and_b32 v{packed}, 0x0f0f0f0f, v{packed}")
        self._emit_ubyte_affine_bf16_stores(
            asm,
            packed,
            row,
            first_element,
            use_dependency_plan=True,
        )

    def _emit_q5_k_decode_prepare(self, asm: Assembly, *, label_suffix: str) -> None:
        self._emit_q45_metadata_prepare(
            asm, label_suffix=label_suffix, quant_type="Q5_K"
        )
        if self.state.spec.decode.hoists_bitfield_shift:
            self._emit_q45_nibble_shift(asm)

    def _emit_q5_k_decode(self, asm: Assembly, *, label_suffix: str = "") -> None:
        self._emit_q5_k_decode_prepare(asm, label_suffix=label_suffix)
        asm.comment("Decode Q5_K low nibbles and high payload bits into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_q5_k_decode_chunk(asm, chunk)

    def _emit_q5_k_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        row = chunk // 4
        first_element = 4 * (chunk % 4)
        t = r.temporary
        low = r.global_read_b + 4 * row + first_element // 4
        high = r.global_read_b + 4 * decoder_rows + 4 * row + first_element // 4
        if not self.state.spec.decode.hoists_bitfield_shift:
            asm.inst(f"v_and_b32 v{t}, 1, v{self.physical.address.quant_shift}")
            asm.inst(f"v_lshlrev_b32 v{t}, 2, v{t}")
        asm.inst(f"v_lshrrev_b32 v{low}, v{t}, v{low}")
        asm.inst(f"v_and_b32 v{low}, 0x0f0f0f0f, v{low}")
        asm.inst(
            f"v_lshrrev_b32 v{high}, v{self.physical.address.quant_shift}, v{high}"
        )
        asm.inst(f"v_and_b32 v{high}, 0x01010101, v{high}")
        asm.inst(f"v_lshl_or_b32 v{low}, v{high}, 4, v{low}")
        scalar_bits = (
            5
            if self.state.spec.decode.extraction is BackwardExtraction.Scalar
            else None
        )
        if scalar_bits is None:
            k_span = self.state.spec.geometry.depth_u // decoder_rows
            d_scaled = t + 1 + 2 * row
            min_scaled = d_scaled + 1
            values = tuple(r.valu_b + item for item in range(4))
            roundings = tuple(r.valu_b + 4 + item for item in range(4))
            for item, output in enumerate(values):
                asm.inst(f"v_cvt_f32_ubyte{item}_e32 v{output}, v{low}")
            for output in values:
                asm.inst(f"v_fma_f32 v{output}, v{d_scaled}, v{output}, -v{min_scaled}")
            self._emit_bf16_lds_store_batch(
                asm,
                tuple(range(first_element, first_element + 4)),
                row,
                k_span,
                values,
                roundings,
            )
            return
        self._emit_ubyte_affine_bf16_stores(
            asm,
            low,
            row,
            first_element,
            use_dependency_plan=False,
            scalar_bits=scalar_bits,
        )

    def _emit_q6_k_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        q_low = r.global_read_b
        q_high = q_low + 4 * decoder_rows
        a = r.address
        t = r.temporary
        self._emit_block_addresses(asm, "Q6_K")

        asm.comment("Map each lane to one Q6_K 16-value scale group.")
        self._emit_superblock_lane_offset(asm, t)
        asm.inst(f"v_and_b32 v{t + 1}, 63, v{t}")
        asm.inst(f"v_lshrrev_b32 v{t + 2}, 7, v{t}")
        asm.inst(f"v_lshl_add_u32 v{t + 1}, v{t + 2}, 6, v{t + 1}")
        asm.inst(f"v_and_b32 v{t + 3}, 31, v{t}")
        asm.inst(f"v_lshl_add_u32 v{t + 3}, v{t + 2}, 5, v{t + 3}")
        asm.inst(f"v_lshrrev_b32 v{t + 4}, 4, v{t}")
        payload_address = t + 5
        lane_share = self.state.spec.pipeline.packed_load_grouping.lane_share
        if lane_share == 1:
            for row in range(decoder_rows):
                block_address = a + row
                asm.inst(f"v_add_nc_u32 v{payload_address}, v{block_address}, v{t + 1}")
                asm.inst(
                    f"global_load_b128 v[{q_low + 4 * row}:{q_low + 4 * row + 3}], "
                    f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}]"
                )
                asm.inst(f"v_add_nc_u32 v{payload_address}, v{block_address}, v{t + 3}")
                asm.inst(
                    f"global_load_b128 v[{q_high + 4 * row}:{q_high + 4 * row + 3}], "
                    f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                    "offset:128"
                )
        else:
            asm.comment("Load unique Q6_K low planes on every lane.")
            for row in range(decoder_rows):
                block_address = a + row
                asm.inst(f"v_add_nc_u32 v{payload_address}, v{block_address}, v{t + 1}")
                asm.inst(
                    f"global_load_b128 v[{q_low + 4 * row}:{q_low + 4 * row + 3}], "
                    f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}]"
                )
            self._emit_lane_pair_share_guard_begin(
                asm, t + 6, "Load shared Q6_K high planes on lane-pair owners."
            )
            for row in range(decoder_rows):
                block_address = a + row
                asm.inst(f"v_add_nc_u32 v{payload_address}, v{block_address}, v{t + 3}")
                asm.inst(
                    f"global_load_b128 v[{q_high + 4 * row}:{q_high + 4 * row + 3}], "
                    f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                    "offset:128"
                )
            self._emit_lane_pair_share_guard_end(asm)
        for row in range(decoder_rows):
            block_address = a + row
            asm.inst(f"v_add_nc_u32 v{payload_address}, v{block_address}, v{t + 4}")
            asm.inst(
                f"global_load_d16_u8 v{r.quant_scale + row}, "
                f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                "offset:192"
            )
            asm.inst(
                f"global_load_d16_b16 v{r.quant_dm + row}, v{block_address}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}] offset:208"
            )
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_q6_k_decode(self, asm: Assembly, *, label_suffix: str = "") -> None:
        self._emit_q6_k_decode_prepare(asm, label_suffix=label_suffix)
        asm.comment("Decode Q6_K low/high payload planes into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_q6_k_decode_chunk(asm, chunk)

    def _emit_q6_k_decode_prepare(self, asm: Assembly, *, label_suffix: str) -> None:
        del label_suffix
        r = self.registers
        t = r.temporary
        low_shift = self.physical.address.low_bitfield_shift
        asm.comment("Derive Q6_K signed scaled d values.")
        if low_shift == r.address + 2:
            self._emit_superblock_lane_offset(asm, t)
            asm.inst(f"v_lshrrev_b32 v{t + 1}, 6, v{t}")
            asm.inst(f"v_and_b32 v{t + 1}, 1, v{t + 1}")
            asm.inst(f"v_lshlrev_b32 v{low_shift}, 2, v{t + 1}")
        for row in range(self.physical.decoder.rows):
            scale = r.quant_scale + row
            d_scaled = t + 1 + 2 * row
            asm.inst(f"v_bfe_i32 v{scale}, v{scale}, 0, 8")
            asm.inst(f"v_cvt_f32_i32_e32 v{scale}, v{scale}")
            asm.inst(
                f"v_fma_mix_f32 v{d_scaled}, v{r.quant_dm + row}, v{scale}, "
                "neg(0) op_sel_hi:[1,0,0]"
            )

    def _emit_q6_k_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        row = chunk // 4
        first_element = 4 * (chunk % 4)
        k_span = self.state.spec.geometry.depth_u // decoder_rows
        t = r.temporary
        low = r.global_read_b + 4 * row + first_element // 4
        high = r.global_read_b + 4 * decoder_rows + 4 * row + first_element // 4
        asm.inst(
            f"v_lshrrev_b32 v{low}, v{self.physical.address.low_bitfield_shift}, v{low}"
        )
        asm.inst(f"v_and_b32 v{low}, 0x0f0f0f0f, v{low}")
        asm.inst(
            f"v_lshrrev_b32 v{high}, v{self.physical.address.quant_shift}, v{high}"
        )
        asm.inst(f"v_and_b32 v{high}, 0x03030303, v{high}")
        asm.inst(f"v_lshl_or_b32 v{low}, v{high}, 4, v{low}")
        extraction = self.state.spec.decode.extraction
        d_scaled = t + 1 + 2 * row
        value = t + 1 + 2 * decoder_rows
        if extraction is BackwardExtraction.PackedVopd:
            values = tuple(r.valu_b + item for item in range(4))
            roundings = tuple(r.valu_b + 4 + item for item in range(4))
            alternate_d = pick_bank_safe_vgpr(d_scaled, (value + 3, value + 2))
            first_subtrahend = value + 4
            second_subtrahend = value + 5
            if first_element == 0:
                asm.inst(f"v_mov_b32 v{alternate_d}, v{d_scaled}")
                if row == 0:
                    asm.inst(f"v_mov_b32 v{first_subtrahend}, 32.0")
                    asm.inst(f"v_mov_b32 v{second_subtrahend}, 32.0")
            for item, output in enumerate(values):
                asm.inst(f"v_cvt_f32_ubyte{item}_e32 v{output}, v{low}")
            for first, second in ((values[0], values[1]), (values[2], values[3])):
                asm.inst(
                    f"v_dual_sub_f32 v{first}, v{first}, v{first_subtrahend} :: "
                    f"v_dual_sub_f32 v{second}, v{second}, v{second_subtrahend}"
                )
            for first, second in ((values[0], values[1]), (values[2], values[3])):
                asm.inst(
                    f"v_dual_mul_f32 v{first}, v{d_scaled}, v{first} :: "
                    f"v_dual_mul_f32 v{second}, v{alternate_d}, v{second}"
                )
            self._emit_bf16_lds_store_batch(
                asm,
                tuple(range(first_element, first_element + 4)),
                row,
                k_span,
                values,
                roundings,
            )
            return
        if extraction is BackwardExtraction.Packed:
            values = tuple(r.valu_b + item for item in range(4))
            roundings = tuple(r.valu_b + 4 + item for item in range(4))
            for item, output in enumerate(values):
                asm.inst(f"v_cvt_f32_ubyte{item}_e32 v{output}, v{low}")
            for output in values:
                asm.inst(f"v_sub_f32 v{output}, v{output}, 32.0")
            for output in values:
                asm.inst(f"v_mul_f32 v{output}, v{d_scaled}, v{output}")
            self._emit_bf16_lds_store_batch(
                asm,
                tuple(range(first_element, first_element + 4)),
                row,
                k_span,
                values,
                roundings,
            )
            return
        rounding = value + 1
        for element in range(first_element, first_element + 4):
            asm.inst(f"v_bfe_u32 v{value}, v{low}, {8 * (element % 4)}, 6")
            asm.inst(f"v_cvt_f32_u32_e32 v{value}, v{value}")
            asm.inst(f"v_sub_f32 v{value}, v{value}, 32.0")
            asm.inst(f"v_mul_f32 v{value}, v{d_scaled}, v{value}")
            self._emit_bf16_lds_store(asm, element, row, k_span, value, rounding)

    def _emit_q8_0_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        quant_format = self.state.contract.quant_format
        q = r.global_read_b
        a = r.address
        t = r.temporary
        self._emit_block_addresses(asm, "Q8_0")

        asm.comment("Map each lane to a Q8_0 16-value block half.")
        asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
        asm.inst(f"v_lshrrev_b32 v{t + 1}, 1, v{t}")
        asm.inst(f"v_mul_lo_u32 v{t + 1}, {quant_format.block_bytes}, v{t + 1}")
        asm.inst(f"v_and_b32 v{t + 2}, 1, v{t}")
        asm.inst(f"v_lshlrev_b32 v{t + 2}, 4, v{t + 2}")
        asm.inst(f"v_add_nc_u32 v{t + 2}, 2, v{t + 2}")
        payload_address = t + 3
        for row in range(decoder_rows):
            asm.inst(f"v_add_nc_u32 v{a + row}, v{a + row}, v{t + 1}")
            asm.inst(f"v_add_nc_u32 v{payload_address}, v{a + row}, v{t + 2}")
            if self.state.spec.decode.extraction is not BackwardExtraction.Scalar:
                asm.inst(
                    f"global_load_b128 v[{q + 4 * row}:{q + 4 * row + 3}], "
                    f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}]"
                )
            else:
                for index in range(4):
                    asm.inst(
                        f"global_load_b32 v{q + 4 * row + index}, "
                        f"v{payload_address}, s[{r.kernarg + 2}:{r.kernarg + 3}] "
                        f"offset:{4 * index}"
                    )
            asm.inst(
                f"global_load_d16_b16 v{r.quant_dm + row}, v{a + row}, "
                f"s[{r.kernarg + 2}:{r.kernarg + 3}]"
            )
        if wait_for_reads:
            asm.inst("s_waitcnt vmcnt(0)")

    def _emit_q8_0_decode(self, asm: Assembly, *, label_suffix: str = "") -> None:
        self._emit_q8_0_decode_prepare(asm, label_suffix=label_suffix)
        asm.comment("Decode Q8_0 signed int8 payload and scale into LDS.")
        for chunk in range(4 * self.physical.decoder.rows):
            self._emit_q8_0_decode_chunk(asm, chunk)

    def _emit_q8_0_decode_prepare(self, asm: Assembly, *, label_suffix: str) -> None:
        del label_suffix
        r = self.registers
        t = r.temporary
        asm.comment("Convert Q8_0 FP16 scales to FP32.")
        for row in range(self.physical.decoder.rows):
            asm.inst(f"v_cvt_f32_f16 v{t + 1 + 2 * row}, v{r.quant_dm + row}")

    def _emit_q8_0_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        row = chunk // 4
        first_element = 4 * (chunk % 4)
        k_span = self.state.spec.geometry.depth_u // decoder_rows
        t = r.temporary
        packed = r.global_read_b + 4 * row + first_element // 4
        d_scaled = t + 1 + 2 * row
        value = t + 1 + 2 * decoder_rows
        rounding = value + 1
        if self.state.spec.decode.extraction is BackwardExtraction.PackedVopd:
            values = tuple(r.valu_b + item for item in range(4))
            roundings = tuple(r.valu_b + 4 + item for item in range(4))
            alternate_d = pick_bank_safe_vgpr(d_scaled, (value + 3, value + 2))
            if first_element == 0:
                asm.inst(f"v_mov_b32 v{alternate_d}, v{d_scaled}")
            for item, output in enumerate(values):
                asm.inst(f"v_bfe_i32 v{output}, v{packed}, {8 * item}, 8")
            for output in values:
                asm.inst(f"v_cvt_f32_i32_e32 v{output}, v{output}")
            for first, second in ((values[0], values[1]), (values[2], values[3])):
                asm.inst(
                    f"v_dual_mul_f32 v{first}, v{d_scaled}, v{first} :: "
                    f"v_dual_mul_f32 v{second}, v{alternate_d}, v{second}"
                )
            self._emit_bf16_lds_store_batch(
                asm,
                tuple(range(first_element, first_element + 4)),
                row,
                k_span,
                values,
                roundings,
            )
            return
        if self.state.spec.decode.extraction is BackwardExtraction.Packed:
            values = tuple(r.valu_b + item for item in range(4))
            roundings = tuple(r.valu_b + 4 + item for item in range(4))
            for item, output in enumerate(values):
                asm.inst(f"v_bfe_i32 v{output}, v{packed}, {8 * item}, 8")
            for output in values:
                asm.inst(f"v_cvt_f32_i32_e32 v{output}, v{output}")
            for output in values:
                asm.inst(f"v_mul_f32 v{output}, v{d_scaled}, v{output}")
            self._emit_bf16_lds_store_batch(
                asm,
                tuple(range(first_element, first_element + 4)),
                row,
                k_span,
                values,
                roundings,
            )
            return
        for element in range(first_element, first_element + 4):
            asm.inst(f"v_bfe_i32 v{value}, v{packed}, {8 * (element % 4)}, 8")
            asm.inst(f"v_cvt_f32_i32_e32 v{value}, v{value}")
            asm.inst(f"v_mul_f32 v{value}, v{d_scaled}, v{value}")
            self._emit_bf16_lds_store(asm, element, row, k_span, value, rounding)
