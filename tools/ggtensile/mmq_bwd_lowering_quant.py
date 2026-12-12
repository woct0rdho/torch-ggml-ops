"""Packed-weight readers, shared decode helpers, and dispatch for MMQ backward."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Protocol

from .codebooks import (
    IQ2_S_GRID_BYTES,
    IQ2_XXS_PERM_GRID_BYTES,
    emit_codebook_address,
    iq2_s_grid_rodata,
    iq2_s_perm_grid_rodata,
    iq2_xxs_perm_grid_rodata,
)
from .kernel_writer_assembly import Assembly, emit_bf16_rne, emit_bf16_rne_batch
from .mmq_bwd_codecs_iq import BackwardIQCodecsMixin
from .mmq_bwd_codecs_k import BackwardKQuantCodecsMixin
from .mmq_bwd_physical import BackwardPhysicalPlan, BackwardRegisterPlan
from .mmq_bwd_spec import BackwardPackedRowAddress, DerivedBackwardState
from .schema import require

IQ2_S_GRID_SYMBOL = ".LGGTensileIQ2SGrid"
IQ2_XXS_GRID_SYMBOL = ".LGGTensileIQ2XXSGrid"


def emit_unbounded_a_global_loads(
    asm: Assembly,
    registers: BackwardRegisterPlan,
    valu_a: int,
    address: int,
    *,
    address_pair: bool,
) -> None:
    source = (
        f"v[{address}:{address + 1}], off"
        if address_pair
        else f"v{address}, s[{registers.kernarg}:{registers.kernarg + 1}]"
    )
    asm.inst(f"global_load_b128 v[{valu_a}:{valu_a + 3}], {source}")
    asm.inst(f"global_load_b128 v[{valu_a + 4}:{valu_a + 7}], {source} offset:16")


class BackwardTileAccess(Protocol):
    """Direction-owned A-load and output-row bounds behavior."""

    def activation_row_stride_bytes(self, contiguous_stride: int) -> int: ...

    def output_row_stride_bytes(self, contiguous_stride: int) -> int: ...

    def input_srd_sgpr(self) -> int | None: ...

    def output_srd_sgpr(self) -> int | None: ...

    def emit_a_global_loads(
        self,
        asm: Assembly,
        registers: BackwardRegisterPlan,
        valu_a: int,
        address: int,
        *,
        address_pair: bool,
    ) -> None: ...


class UnboundedBackwardTileAccess:
    """Ordinary MMQ owns complete rows and needs no per-row masks."""

    def activation_row_stride_bytes(self, contiguous_stride: int) -> int:
        return contiguous_stride

    def output_row_stride_bytes(self, contiguous_stride: int) -> int:
        return contiguous_stride

    def input_srd_sgpr(self) -> int | None:
        return None

    def output_srd_sgpr(self) -> int | None:
        return None

    def emit_a_global_loads(
        self,
        asm: Assembly,
        registers: BackwardRegisterPlan,
        valu_a: int,
        address: int,
        *,
        address_pair: bool,
    ) -> None:
        emit_unbounded_a_global_loads(
            asm,
            registers,
            valu_a,
            address,
            address_pair=address_pair,
        )


@dataclass(frozen=True)
class _BackwardQuantCodec:
    global_reads: Callable[..., None]
    decode: Callable[..., None]
    decode_prepare: Callable[..., None]
    decode_chunk: Callable[..., None]


class BackwardQuantLowering(BackwardKQuantCodecsMixin, BackwardIQCodecsMixin):
    """Shared packed-weight access, codebook staging, and codec dispatch."""

    state: DerivedBackwardState
    physical: BackwardPhysicalPlan
    registers: BackwardRegisterPlan
    access: BackwardTileAccess

    _CODECS: ClassVar[dict[str, _BackwardQuantCodec]] = {
        "Q2_K": _BackwardQuantCodec(
            BackwardKQuantCodecsMixin._emit_q2_k_global_reads,
            BackwardKQuantCodecsMixin._emit_q2_k_decode,
            BackwardKQuantCodecsMixin._emit_q2_k_decode_prepare,
            BackwardKQuantCodecsMixin._emit_q2_k_decode_chunk,
        ),
        "Q3_K": _BackwardQuantCodec(
            BackwardKQuantCodecsMixin._emit_q3_k_global_reads,
            BackwardKQuantCodecsMixin._emit_q3_k_decode,
            BackwardKQuantCodecsMixin._emit_q3_k_decode_prepare,
            BackwardKQuantCodecsMixin._emit_q3_k_decode_chunk,
        ),
        "Q4_K": _BackwardQuantCodec(
            BackwardKQuantCodecsMixin._emit_q4_k_global_reads,
            BackwardKQuantCodecsMixin._emit_q4_k_decode,
            BackwardKQuantCodecsMixin._emit_q4_k_decode_prepare,
            BackwardKQuantCodecsMixin._emit_q4_k_decode_chunk,
        ),
        "Q5_K": _BackwardQuantCodec(
            BackwardKQuantCodecsMixin._emit_q5_k_global_reads,
            BackwardKQuantCodecsMixin._emit_q5_k_decode,
            BackwardKQuantCodecsMixin._emit_q5_k_decode_prepare,
            BackwardKQuantCodecsMixin._emit_q5_k_decode_chunk,
        ),
        "Q6_K": _BackwardQuantCodec(
            BackwardKQuantCodecsMixin._emit_q6_k_global_reads,
            BackwardKQuantCodecsMixin._emit_q6_k_decode,
            BackwardKQuantCodecsMixin._emit_q6_k_decode_prepare,
            BackwardKQuantCodecsMixin._emit_q6_k_decode_chunk,
        ),
        "Q8_0": _BackwardQuantCodec(
            BackwardKQuantCodecsMixin._emit_q8_0_global_reads,
            BackwardKQuantCodecsMixin._emit_q8_0_decode,
            BackwardKQuantCodecsMixin._emit_q8_0_decode_prepare,
            BackwardKQuantCodecsMixin._emit_q8_0_decode_chunk,
        ),
        "IQ2_S": _BackwardQuantCodec(
            BackwardIQCodecsMixin._emit_iq2_s_global_reads,
            BackwardIQCodecsMixin._emit_iq2_s_decode,
            BackwardIQCodecsMixin._emit_iq2_s_decode_prepare,
            BackwardIQCodecsMixin._emit_iq2_s_decode_chunk,
        ),
        "IQ2_XXS": _BackwardQuantCodec(
            BackwardIQCodecsMixin._emit_iq2_xxs_global_reads,
            BackwardIQCodecsMixin._emit_iq2_xxs_decode,
            BackwardIQCodecsMixin._emit_iq2_xxs_decode_prepare,
            BackwardIQCodecsMixin._emit_iq2_xxs_decode_chunk,
        ),
    }

    def _codec(self) -> _BackwardQuantCodec:
        return self._CODECS[self.state.contract.quant_type]

    def trailing_sections(self) -> tuple[str, ...]:
        quant_type = self.state.contract.quant_type
        if quant_type == "IQ2_S":
            if self.physical.lds.codebook_in_lds:
                return (iq2_s_grid_rodata(IQ2_S_GRID_SYMBOL),)
            return (iq2_s_perm_grid_rodata(IQ2_S_GRID_SYMBOL),)
        if quant_type == "IQ2_XXS":
            return (iq2_xxs_perm_grid_rodata(IQ2_XXS_GRID_SYMBOL),)
        return ()

    def _emit_quant_constants(self, asm: Assembly) -> None:
        quant_type = self.state.contract.quant_type
        symbol = {
            "IQ2_S": IQ2_S_GRID_SYMBOL,
            "IQ2_XXS": IQ2_XXS_GRID_SYMBOL,
        }.get(quant_type)
        if symbol is None:
            return
        emit_codebook_address(
            asm,
            self.registers.codebook_base,
            symbol,
            f"Materialize the local {quant_type} codebook address.",
        )

    def _emit_quant_codebook_stage(self, asm: Assembly) -> None:
        quant_type = self.state.contract.quant_type
        codebook_bytes = {
            "IQ2_S": IQ2_S_GRID_BYTES,
            "IQ2_XXS": IQ2_XXS_PERM_GRID_BYTES,
        }.get(quant_type)
        if codebook_bytes is None or not self.physical.lds.codebook_in_lds:
            return
        r = self.registers
        threads = self.state.spec.geometry.num_threads
        staging_threads = min(threads, codebook_bytes // 16)
        bytes_per_thread = codebook_bytes // staging_threads
        loads_per_thread = bytes_per_thread // 16
        address = r.temporary
        lds_address = address + 1
        asm.comment(f"Stage the {quant_type} codebook once in disjoint LDS.")
        done_label = f".LCodebookStageDone{quant_type}"
        if staging_threads < threads:
            asm.inst(f"v_readfirstlane_b32 s{r.scalar_temporary + 1}, v{r.serial}")
            asm.inst(f"s_cmp_lt_u32 s{r.scalar_temporary + 1}, {staging_threads}")
            asm.inst(f"s_cbranch_scc0 {done_label}")
        asm.inst(
            f"v_lshlrev_b32 v{address}, {bytes_per_thread.bit_length() - 1}, "
            f"v{r.serial}"
        )
        asm.inst(
            f"v_add_nc_u32 v{lds_address}, "
            f"{self.physical.lds.effective_codebook_offset}, v{address}"
        )
        for batch in range(0, loads_per_thread, 4):
            batch_loads = min(4, loads_per_thread - batch)
            for item in range(batch_loads):
                destination = r.valu_b + 4 * item
                offset = 16 * (batch + item)
                asm.inst(
                    f"global_load_b128 v[{destination}:{destination + 3}], "
                    f"v{address}, s[{r.codebook_base}:{r.codebook_base + 1}] "
                    f"offset:{offset}"
                )
            asm.inst("s_waitcnt vmcnt(0)")
            for item in range(batch_loads):
                source = r.valu_b + 4 * item
                offset = 16 * (batch + item)
                asm.inst(
                    f"ds_write_b128 v{lds_address}, v[{source}:{source + 3}] "
                    f"offset:{offset}"
                )
            asm.inst("s_waitcnt lgkmcnt(0)")
        if staging_threads < threads:
            asm.label(done_label)
        asm.inst("s_barrier")

    def _packed_row_geometry(self) -> tuple[int, int, int, int]:
        decoder_rows = self.physical.decoder.rows
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        quant_format = self.state.contract.quant_format
        k_shift = n_tiles.bit_length() - 1
        k_span = self.state.spec.geometry.depth_u // decoder_rows
        packed_row_bytes = (
            self.state.contract.problem_size.k
            // quant_format.block_values
            * quant_format.block_bytes
        )
        return k_shift, k_span, packed_row_bytes, k_span * packed_row_bytes

    def _emit_block_addresses(
        self,
        asm: Assembly,
        quant_type: str,
        *,
        emit_all_rows: bool = True,
    ) -> tuple[int, int]:
        """Compute base packed-weight block addresses for decoder-owned output rows."""
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        k_shift, _, packed_row_bytes, row_delta = self._packed_row_geometry()
        a = r.address
        t = r.temporary
        asm.comment(
            f"Build {quant_type} block addresses for decoder-owned output rows."
        )
        asm.inst(f"v_lshrrev_b32 v{t}, {k_shift}, v{r.serial}")
        asm.inst(f"v_add_nc_u32 v{t}, s{r.loop_counter}, v{t}")
        asm.inst(f"v_mul_lo_u32 v{t}, {packed_row_bytes}, v{t}")
        asm.inst(f"v_add_nc_u32 v{t}, s{r.block_offset}, v{t}")
        asm.inst(f"v_mov_b32 v{a}, v{t}")
        if emit_all_rows:
            for row in range(1, decoder_rows):
                asm.inst(f"v_add_nc_u32 v{a + row}, {row * row_delta}, v{a}")
        return packed_row_bytes, row_delta

    def _emit_quant_static_packed_coordinates(self, asm: Assembly) -> None:
        """Emit loop-invariant per-tile packed-row and sub-block scalar coordinates."""
        r = self.registers
        quant_type = self.state.contract.quant_type
        quant_format = self.state.contract.quant_format
        n_per_block = self.state.spec.geometry.macro_tile1
        if quant_type == "Q2_K":
            tiles_per_weight_block = 256 // n_per_block
            tile_shift = tiles_per_weight_block.bit_length() - 1
            group_shift = (n_per_block // 16).bit_length() - 1
            asm.comment("Static Q2_K packed-row and scale-group coordinates.")
            asm.inst(f"s_lshr_b32 s{r.block_offset}, s3, {tile_shift}")
            asm.inst(
                f"s_mul_i32 s{r.block_offset}, s{r.block_offset}, "
                f"{quant_format.block_bytes}"
            )
            asm.inst(f"s_mov_b32 s{r.input_half}, 0")
            asm.inst(
                f"s_and_b32 s{r.scalar_temporary}, s3, {tiles_per_weight_block - 1}"
            )
            asm.inst(
                f"s_lshl_b32 s{r.scalar_temporary}, "
                f"s{r.scalar_temporary}, {group_shift}"
            )
            return
        if (
            self.state.contract.mechanism.decoder.row_address
            is BackwardPackedRowAddress.Block32
        ):
            blocks_per_tile = n_per_block // 32
            asm.comment("Static Q8_0 packed-row coordinates.")
            asm.inst(
                f"s_mul_i32 s{r.block_offset}, s3, "
                f"{blocks_per_tile * quant_format.block_bytes}"
            )
            asm.inst(f"s_mov_b32 s{r.input_half}, 0")
            asm.inst(f"s_mov_b32 s{r.scalar_temporary}, 0")
            return
        tiles_per_weight_block = 256 // n_per_block
        tile_shift = tiles_per_weight_block.bit_length() - 1
        n_shift = n_per_block.bit_length() - 1
        asm.comment("Static packed-row and input-half coordinates.")
        asm.inst(f"s_lshr_b32 s{r.block_offset}, s3, {tile_shift}")
        asm.inst(
            f"s_mul_i32 s{r.block_offset}, s{r.block_offset}, "
            f"{quant_format.block_bytes}"
        )
        if quant_type == "IQ2_XXS" or (
            quant_type == "IQ2_S" and not self.physical.lds.codebook_in_lds
        ):
            asm.inst(f"s_mov_b32 s{r.input_half}, 0x80008000")
        elif quant_type == "IQ2_S":
            asm.inst(f"s_mov_b32 s{r.input_half}, 0x03020100")
        elif quant_type in ("Q4_K", "Q5_K"):
            asm.inst(f"s_lshr_b32 s{r.input_half}, s3, {tile_shift - 1}")
            asm.inst(f"s_and_b32 s{r.input_half}, s{r.input_half}, 1")
        else:
            asm.inst(f"s_mov_b32 s{r.input_half}, 0")
        asm.inst(f"s_and_b32 s{r.scalar_temporary}, s3, {tiles_per_weight_block - 1}")
        quant_tile_shift = (
            n_shift
            if quant_type in ("IQ2_S", "IQ2_XXS", "Q3_K", "Q6_K")
            else n_shift - 1
            if n_per_block == 128
            else n_shift
        )
        asm.inst(
            f"s_lshl_b32 s{r.scalar_temporary}, s{r.scalar_temporary}, "
            f"{quant_tile_shift}"
        )

    def _emit_quant_static_thread_shift(self, asm: Assembly) -> None:
        """Emit loop-invariant per-lane quant bit-shift / scale-group state."""
        r = self.registers
        t = r.temporary
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        quant_shift = self.physical.address.quant_shift
        quant_type = self.state.contract.quant_type
        if self.state.contract.mechanism.extended_quant_address_state:
            # Q3_K and Q6_K derive loop-invariant bitfield shifts from lane offset.
            asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
            asm.inst(f"v_lshlrev_b32 v{t}, 4, v{t}")
            asm.inst(f"v_add_nc_u32 v{t}, s{r.scalar_temporary}, v{t}")
            if quant_type == "Q3_K":
                asm.inst(f"v_lshrrev_b32 v{quant_shift}, 5, v{t}")
                if self.physical.address.low_bitfield_shift != r.address + 2:
                    asm.inst(f"v_and_b32 v{t + 1}, 127, v{t}")
                    asm.inst(f"v_lshrrev_b32 v{t + 1}, 5, v{t + 1}")
                    asm.inst(
                        f"v_lshlrev_b32 v{self.physical.address.low_bitfield_shift}, "
                        f"1, v{t + 1}"
                    )
            else:
                asm.inst(f"v_lshrrev_b32 v{t + 1}, 5, v{t}")
                asm.inst(f"v_and_b32 v{t + 1}, 3, v{t + 1}")
                asm.inst(f"v_lshlrev_b32 v{quant_shift}, 1, v{t + 1}")
                if self.physical.address.low_bitfield_shift != r.address + 2:
                    asm.inst(f"v_lshrrev_b32 v{t + 1}, 6, v{t}")
                    asm.inst(f"v_and_b32 v{t + 1}, 1, v{t + 1}")
                    asm.inst(
                        f"v_lshlrev_b32 v{self.physical.address.low_bitfield_shift}, "
                        f"2, v{t + 1}"
                    )
        elif quant_type == "Q4_K" and n_tiles == 2:
            asm.inst(f"v_and_b32 v{quant_shift}, 1, s3")
            asm.inst(f"v_lshlrev_b32 v{quant_shift}, 2, v{quant_shift}")
        else:
            asm.inst(f"v_and_b32 v{quant_shift}, 2, v{r.serial}")
            asm.inst(f"v_lshlrev_b32 v{quant_shift}, 1, v{quant_shift}")
        if quant_type == "Q5_K":
            asm.comment("Derive the Q5_K scale-group index for the high plane.")
            if n_tiles == 8:
                asm.inst(f"v_and_b32 v{t}, 1, s3")
                asm.inst(f"v_lshlrev_b32 v{t}, 2, v{t}")
                asm.inst(f"v_bfe_u32 v{t + 1}, v{r.serial}, 2, 1")
                asm.inst(f"v_lshlrev_b32 v{t + 1}, 1, v{t + 1}")
                asm.inst(f"v_add_nc_u32 v{t}, v{t}, v{t + 1}")
                asm.inst(f"v_bfe_u32 v{t + 1}, v{r.serial}, 1, 1")
                asm.inst(f"v_add_nc_u32 v{quant_shift}, v{t}, v{t + 1}")
            elif n_tiles == 2:
                asm.inst(f"v_and_b32 v{quant_shift}, 7, s3")
            else:
                asm.inst(f"v_and_b32 v{t}, {n_tiles - 1}, v{r.serial}")
                asm.inst(f"v_lshrrev_b32 v{t}, 1, v{t}")
                asm.inst(f"v_and_b32 v{t + 1}, {n_tiles - 1}, s3")
                asm.inst(f"v_lshlrev_b32 v{t + 1}, 1, v{t + 1}")
                asm.inst(f"v_add_nc_u32 v{quant_shift}, v{t}, v{t + 1}")

    def _emit_lane_pair_share_guard_begin(
        self,
        asm: Assembly,
        scratch: int,
        comment: str,
    ) -> None:
        r = self.registers
        asm.comment(comment)
        asm.inst(f"v_and_b32 v{scratch}, 2, v{r.serial}")
        asm.inst(f"v_cmp_eq_u32_e32 vcc_lo, 0, v{scratch}")
        asm.inst(f"s_and_saveexec_b32 s{r.scalar_temporary + 1}, vcc_lo")

    def _emit_lane_pair_share_guard_end(self, asm: Assembly) -> None:
        asm.inst(f"s_mov_b32 exec_lo, s{self.registers.scalar_temporary + 1}")

    def _emit_bf16_lds_store(
        self,
        asm: Assembly,
        element: int,
        row: int,
        k_span: int,
        value: int,
        rounding: int,
    ) -> None:
        lds_address, lds_offset = self.physical.lds.decoded_store_location(
            self.registers, self.physical.address, element, row, k_span
        )
        emit_bf16_rne(asm, value, rounding)
        asm.inst(f"ds_store_b16_d16_hi v{lds_address}, v{value} offset:{lds_offset}")

    def _emit_bf16_lds_store_batch(
        self,
        asm: Assembly,
        elements: tuple[int, ...],
        row: int,
        k_span: int,
        values: tuple[int, ...],
        roundings: tuple[int, ...],
    ) -> None:
        """Batch BF16 RNE and ds_store_b16_d16_hi for a group of decoded elements."""
        r = self.registers
        locations = tuple(
            self.physical.lds.decoded_store_location(
                r, self.physical.address, element, row, k_span
            )
            for element in elements
        )
        emit_bf16_rne_batch(asm, values, roundings)
        for value, (lds_address, lds_offset) in zip(values, locations, strict=True):
            asm.inst(
                f"ds_store_b16_d16_hi v{lds_address}, v{value} offset:{lds_offset}"
            )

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
        """Convert 4 packed unsigned bytes via `fma(d, q, -min)` -> BF16 RNE -> LDS."""
        r = self.registers
        decoder_rows = self.physical.decoder.rows
        k_span = self.state.spec.geometry.depth_u // decoder_rows
        d_scaled = r.temporary + 1 + 2 * row
        min_scaled = d_scaled + 1
        decode_plan = self.physical.dependency_decode
        if use_dependency_plan and decode_plan.dependency_width > 1:
            elements = tuple(range(first_element, first_element + 4))
            width = decode_plan.dependency_width
            for first in range(0, 4, width):
                group = elements[first : first + width]
                for element, value in zip(
                    group, decode_plan.value_registers, strict=True
                ):
                    asm.inst(f"v_cvt_f32_ubyte{element % 4}_e32 v{value}, v{packed}")
                for value in decode_plan.value_registers:
                    asm.inst(
                        f"v_fma_f32 v{value}, v{d_scaled}, v{value}, -v{min_scaled}"
                    )
                self._emit_bf16_lds_store_batch(
                    asm,
                    group,
                    row,
                    k_span,
                    decode_plan.value_registers,
                    decode_plan.rounding_registers,
                )
            return
        value = decode_plan.value_registers[0]
        rounding = decode_plan.rounding_registers[0]
        for element in range(first_element, first_element + 4):
            lds_address, lds_offset = self.physical.lds.decoded_store_location(
                r, self.physical.address, element, row, k_span
            )
            if scalar_bits is not None:
                asm.inst(
                    f"v_bfe_u32 v{value}, v{packed}, {8 * (element % 4)}, {scalar_bits}"
                )
                asm.inst(f"v_cvt_f32_u32_e32 v{value}, v{value}")
            else:
                asm.inst(f"v_cvt_f32_ubyte{element % 4}_e32 v{value}, v{packed}")
            asm.inst(f"v_fma_f32 v{value}, v{d_scaled}, v{value}, -v{min_scaled}")
            emit_bf16_rne(asm, value, rounding)
            asm.inst(
                f"ds_store_b16_d16_hi v{lds_address}, v{value} offset:{lds_offset}"
            )

    def _emit_quant_global_reads(
        self,
        asm: Assembly,
        *,
        wait_for_reads: bool = True,
    ) -> None:
        self._codec().global_reads(self, asm, wait_for_reads=wait_for_reads)

    def _emit_quant_global_reads_from_current_addresses(self, asm: Assembly) -> None:
        quant_type = self.state.contract.quant_type
        if quant_type == "IQ2_S":
            self._emit_iq2_s_global_reads_from_current_addresses(asm)
            return
        if quant_type == "IQ2_XXS":
            self._emit_iq2_xxs_global_reads_from_current_addresses(asm)
            return
        if quant_type == "Q3_K":
            self._emit_q3_k_global_reads_from_current_addresses(asm)
            return
        raise ValueError(
            f"concurrent reads from current addresses unsupported for {quant_type!r}"
        )

    def _emit_quant_decode(
        self,
        asm: Assembly,
        *,
        label_suffix: str = "",
    ) -> None:
        self._codec().decode(self, asm, label_suffix=label_suffix)

    def _emit_quant_decode_prepare(
        self,
        asm: Assembly,
        *,
        label_suffix: str,
    ) -> None:
        self._codec().decode_prepare(self, asm, label_suffix=label_suffix)

    def _emit_quant_decode_chunk(self, asm: Assembly, chunk: int) -> None:
        self._codec().decode_chunk(self, asm, chunk)

    def _emit_paired_lds_concurrent_decode(
        self,
        asm: Assembly,
        second: "BackwardQuantLowering",
        *,
        first_suffix: str,
        second_suffix: str,
        active_a_loads: int,
        emit_wait: Callable[[int, int], None],
    ) -> None:
        """Decode two concurrently fetched packed projections into disjoint LDS."""
        second_packed = second.physical.decoder.packed_load_count
        emit_wait(second_packed + active_a_loads, second_packed)
        self._emit_packed_load_grouping(asm)
        if self.state.contract.quant_type == "IQ2_XXS":
            self._emit_iq2_xxs_paired_codebook_decode(
                asm,
                second,
                emit_second_wait=lambda: emit_wait(active_a_loads, 0),
            )
            return
        self._emit_quant_decode(asm, label_suffix=first_suffix)
        emit_wait(active_a_loads, 0)
        second._emit_packed_load_grouping(asm)
        second._emit_quant_decode(asm, label_suffix=second_suffix)

    def _emit_paired_global_codebook_issue(
        self,
        asm: Assembly,
        second: "BackwardQuantLowering",
    ) -> None:
        """Issue batched global perm-grid codebook loads for a pair of IQ2_S projections."""
        self._emit_packed_load_grouping(asm)
        second._emit_packed_load_grouping(asm)
        self._emit_iq2_s_decode_prepare_addresses(asm)
        second._emit_iq2_s_decode_prepare_addresses(asm)
        rows = self.physical.decoder.rows
        if rows == 1 and second.physical.decoder.rows == 1:
            asm.inst("s_clause 3")
            self._emit_iq2_s_global_perm_reads(asm, dst_base=self.registers.valu_b)
            second._emit_iq2_s_global_perm_reads(
                asm, dst_base=self.registers.valu_b + 8
            )
            return
        require(
            rows <= 2 and second.physical.decoder.rows <= 2,
            "failed requirement: paired global perm-grid batching expects rows <= 2",
        )
        asm.inst(f"s_clause {2 * rows - 1}")
        for row in range(rows):
            self._emit_iq2_s_global_perm_reads(
                asm, dst_base=self.registers.valu_b + 8 * row, row=row
            )

    def _emit_paired_global_codebook_finish(
        self,
        asm: Assembly,
        second: "BackwardQuantLowering",
    ) -> None:
        """Finish batched global perm-grid decode for a pair of IQ2_S projections."""
        rows = self.physical.decoder.rows
        if rows == 1 and second.physical.decoder.rows == 1:
            self._emit_iq2_s_global_perm_decode_row(
                asm, row=0, sel_base=self.registers.valu_b
            )
            second._emit_iq2_s_global_perm_decode_row(
                asm, row=0, sel_base=self.registers.valu_b + 8
            )
            return
        for row in range(rows):
            self._emit_iq2_s_global_perm_decode_row(
                asm, row=row, sel_base=self.registers.valu_b + 8 * row
            )
        second_rows = second.physical.decoder.rows
        asm.inst(f"s_clause {2 * second_rows - 1}")
        for row in range(second_rows):
            second._emit_iq2_s_global_perm_reads(
                asm, dst_base=self.registers.valu_b + 8 * row, row=row
            )
        asm.inst("s_waitcnt vmcnt(0)")
        for row in range(second_rows):
            second._emit_iq2_s_global_perm_decode_row(
                asm, row=row, sel_base=self.registers.valu_b + 8 * row
            )

    def _emit_packed_load_grouping(self, asm: Assembly) -> None:
        if self.state.spec.pipeline.packed_load_grouping.lane_share == 1:
            return

        r = self.registers
        decoder_rows = self.physical.decoder.rows
        lane_pair = r.temporary
        shifted = lane_pair + 1
        asm.comment("Replicate packed q bytes across low/high-nibble lane pairs.")
        asm.inst(f"v_and_b32 v{lane_pair}, 2, v{r.serial}")
        asm.inst(f"v_cmp_eq_u32_e32 vcc_lo, 0, v{lane_pair}")
        first_payload = r.global_read_b
        if self.state.contract.quant_type == "Q6_K":
            first_payload += 4 * decoder_rows
        for register in range(
            first_payload,
            r.global_read_b
            + self.physical.decoder.payload_register_count * decoder_rows,
        ):
            asm.inst(
                f"v_mov_b32_dpp v{shifted}, v{register} row_shr:2 "
                "row_mask:0xf bank_mask:0xf"
            )
            asm.inst(f"v_cndmask_b32 v{register}, v{shifted}, v{register}, vcc_lo")

    def _emit_first_a_global_reads(self, asm: Assembly) -> None:
        r = self.registers
        geometry = self.state.spec.geometry
        m_tiles = geometry.matrix_instruction[5]
        a = r.address
        a_row_base = self.physical.address.a_row_base

        asm.comment("Prefetch A fragments while Q4_K data is pending.")
        row_pointers = tuple(
            (a_row_base + m_tile, a + m_tile) for m_tile in range(m_tiles)
        )

        asm.inst(f"s_lshl_b32 s{r.scalar_temporary + 1}, s{r.loop_counter}, 1")
        for row_offset, pointer in row_pointers:
            asm.inst(
                f"v_add_nc_u32 v{pointer}, s{r.scalar_temporary + 1}, v{row_offset}"
            )
        for k_half in range(self.state.spec.pipeline.global_read_prefetch):
            if k_half:
                for _, pointer in row_pointers:
                    asm.inst(f"v_add_nc_u32 v{pointer}, 32, v{pointer}")
            for m_tile, (_, pointer) in enumerate(row_pointers):
                valu_a = r.valu_a + 8 * (k_half * m_tiles + m_tile)
                self._emit_a_global_loads(asm, valu_a, pointer)

    def _emit_a_global_loads(
        self,
        asm: Assembly,
        valu_a: int,
        address: int,
        *,
        address_pair: bool = False,
    ) -> None:
        self.access.emit_a_global_loads(
            asm,
            self.registers,
            valu_a,
            address,
            address_pair=address_pair,
        )
