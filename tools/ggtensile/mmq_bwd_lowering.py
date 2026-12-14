"""Typed lowering boundary for the existing MMQ backward instruction stream."""

from collections.abc import Callable

from tools.abi import DENSE_BWD_ABI

from .bf16_tile_primitives import (
    Bf16LdsReadPlan,
    Bf16LdsTile,
    emit_interleaved_bf16_wmma_pair,
    emit_narrow_bf16_epilogue,
    emit_quad_transpose_bf16_epilogue,
)
from .kernel_writer_assembly import (
    Assembly,
    LoweringResult,
    emit_add_pointer,
    emit_flatten_workitem_xy,
    emit_kernel_trailer,
    emit_pointer_kernarg_loads,
    emit_scale_sgpr_to_vgpr_u32,
    emit_scale_u32,
    emit_zero_vgpr_pairs,
)
from .mmq_bwd_lowering_quant import (
    BackwardQuantLowering,
    BackwardTileAccess,
    UnboundedBackwardTileAccess,
)
from .mmq_bwd_physical import (
    BackwardPhysicalPlan,
)
from .mmq_bwd_spec import DerivedBackwardState
from .schema import require

# Emitted after each WMMA N-tile pair as `(k_tile, n_tile, decode_pass)`.
# `decode_pass` numbers the emission sites that share one logical pair loop: `0` is the
# primary schedule and `1` the inactive-wave re-emission, so generated labels stay
# unique within a single kernel body without mutable closure state.
AfterWmmaPair = Callable[[int, int, int], None]


class BackwardTileComputeEmitter(BackwardQuantLowering):
    """Emit the reusable BF16-WMMA backward tile mechanism."""

    def __init__(
        self,
        state: DerivedBackwardState,
        physical: BackwardPhysicalPlan,
        *,
        access: BackwardTileAccess | None = None,
        label_suffix: str = "",
        clause_batch_store: bool = False,
    ) -> None:
        self.state = state
        self.physical = physical
        self.access = access or UnboundedBackwardTileAccess()
        self.label_suffix = label_suffix
        self.clause_batch_store = clause_batch_store
        self.registers = self.physical.registers
        self.lds_tile = Bf16LdsTile(
            num_bytes=self.physical.lds.num_bytes,
            row_stride_bytes=self.physical.lds.row_stride_bytes,
            swizzle_chunk=self.physical.lds.swizzle_chunk,
            n_tiles=self.state.spec.geometry.matrix_instruction[6],
            base_offset=self.physical.lds.base_offset,
        )

    def _label(self, name: str) -> str:
        return f".L{name}{self.label_suffix}"

    def _decode_label_suffix(self, suffix: str) -> str:
        return f"{suffix}{self.label_suffix}"

    def ordinary_body(self, kernel_name: str) -> str:
        asm = Assembly()
        r = self.registers

        emit_flatten_workitem_xy(asm, r.serial, r.temporary)
        group_m = self.state.spec.geometry.work_group_mapping
        asm.comment("Map grouped M launch coordinates to the logical M tile.")
        if group_m == 1:
            asm.inst("s_mov_b32 s2, s4")
        else:
            asm.inst(f"s_mul_i32 s4, s4, {group_m}")
            asm.inst("s_add_u32 s2, s4, s2")
        kernarg = r.kernarg
        emit_pointer_kernarg_loads(asm, kernarg, DENSE_BWD_ABI)
        self._emit_quant_constants(asm)
        self._emit_quant_codebook_stage(asm)
        self._emit_accumulator_zero(asm)
        self._emit_static_packed_coordinates(asm)
        self._emit_compute_tile(asm)
        emit_kernel_trailer(asm, kernel_name)
        return asm.text()

    def ordinary_emission(self, kernel_name: str) -> LoweringResult:
        return LoweringResult(self.ordinary_body(kernel_name), self.trailing_sections())

    def emit_quant_constants(self, asm: Assembly) -> None:
        self._emit_quant_constants(asm)

    def emit_quant_codebook_stage(self, asm: Assembly) -> None:
        self._emit_quant_codebook_stage(asm)

    def emit_static_coordinates(self, asm: Assembly) -> None:
        self._emit_static_packed_coordinates(asm)

    @property
    def needs_inter_tile_lds_barrier(self) -> bool:
        """Whether `_emit_compute_tile` exits without a trailing LDS retirement barrier."""
        pipeline = self.state.spec.pipeline
        return pipeline.decoded_b_pipeline or pipeline.prefetches_next_packed_tile

    def _emit_active_vmem_wait(
        self,
        asm: Assembly,
        *,
        active_vmcnt: int,
        inactive_vmcnt: int,
    ) -> None:
        del inactive_vmcnt
        asm.inst(f"s_waitcnt vmcnt({active_vmcnt})")

    def emit_tile(self, asm: Assembly) -> None:
        self._emit_accumulator_zero(asm)
        self._emit_compute_tile(asm)

    def _emit_accumulator_zero(self, asm: Assembly) -> None:
        r = self.registers
        accumulator_count = (
            8
            * self.state.spec.geometry.matrix_instruction[5]
            * self.state.spec.geometry.matrix_instruction[6]
        )
        asm.comment("Zero FP32 accumulators with VOPD dual moves.")
        emit_zero_vgpr_pairs(asm, r.accum, accumulator_count)

    def _emit_static_packed_coordinates(self, asm: Assembly) -> None:
        self._emit_quant_static_packed_coordinates(asm)

    def _emit_compute_tile(self, asm: Assembly) -> None:
        r = self.registers
        size = self.state.contract.problem_size
        asm.inst(f"s_mov_b32 s{r.loop_counter}, 0")

        self._emit_static_thread_coordinates(asm)
        if self.state.spec.pipeline.decoded_b_pipeline:
            self._emit_decoded_b_pipeline(asm)
        elif self.state.spec.pipeline.prefetches_next_packed_tile:
            self._emit_packed_weight_pipeline(asm)
        else:
            asm.label(self._label("DepthULoop"))
            if self.state.spec.geometry.num_threads > 128:
                asm.comment("Only the first four waves cooperatively decode B.")
                asm.inst(f"v_readfirstlane_b32 s{r.scalar_temporary + 1}, v{r.serial}")
                asm.inst(f"s_cmp_lt_u32 s{r.scalar_temporary + 1}, 128")
                asm.inst(f"s_cbranch_scc0 {self._label('DecodeReady')}")
            iteration = self.state.spec.pipeline.iteration
            self._emit_quant_global_reads(
                asm, wait_for_reads=not iteration.prefetch_activation
            )
            if iteration.prefetch_activation:
                self._emit_first_a_global_reads(asm)
                a_load_count = (
                    2
                    * self.state.spec.geometry.matrix_instruction[5]
                    * self.state.spec.pipeline.global_read_prefetch
                )
                self._emit_active_vmem_wait(
                    asm, active_vmcnt=a_load_count, inactive_vmcnt=0
                )
            self._emit_packed_load_grouping(asm)
            self._emit_quant_decode(asm, label_suffix=self._decode_label_suffix(""))
            if self.state.spec.geometry.num_threads > 128:
                asm.label(self._label("DecodeReady"))
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
            self._emit_wmma(asm)
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
            asm.inst(
                f"s_add_u32 s{r.loop_counter}, s{r.loop_counter}, "
                f"{self.state.spec.geometry.depth_u}"
            )
            asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
            asm.inst(f"s_cbranch_scc1 {self._label('DepthULoop')}")
        self._emit_store(asm)

    def _emit_decoder_wave_guard_begin(self, asm: Assembly, label: str) -> None:
        if self.state.spec.geometry.num_threads <= 128:
            return
        r = self.registers
        asm.inst(f"v_readfirstlane_b32 s{r.scalar_temporary + 1}, v{r.serial}")
        asm.inst(f"s_cmp_lt_u32 s{r.scalar_temporary + 1}, 128")
        asm.inst(f"s_cbranch_scc0 {label}")

    def _emit_packed_weight_pipeline(self, asm: Assembly) -> None:
        r = self.registers
        size = self.state.contract.problem_size
        geometry = self.state.spec.geometry
        a_load_count = (
            2
            * self.state.spec.geometry.matrix_instruction[5]
            * self.state.spec.pipeline.global_read_prefetch
        )
        wide_wg = geometry.num_threads > 128

        asm.comment("Prime decoded B and both A fragments.")
        self._emit_decoder_wave_guard_begin(asm, self._label("PackedPrimeReadSkip"))
        self._emit_quant_global_reads(asm, wait_for_reads=False)
        if wide_wg:
            asm.label(self._label("PackedPrimeReadSkip"))
        self._emit_first_a_global_reads(asm)
        self._emit_decoder_wave_guard_begin(asm, self._label("PackedPrimeDecodeSkip"))
        self._emit_active_vmem_wait(asm, active_vmcnt=a_load_count, inactive_vmcnt=0)
        self._emit_packed_load_grouping(asm)
        self._emit_quant_decode(asm, label_suffix=self._decode_label_suffix("Initial"))
        if wide_wg:
            asm.label(self._label("PackedPrimeDecodeSkip"))
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")

        asm.label(self._label("PackedDepthULoop"))
        asm.inst("s_waitcnt vmcnt(0)", "current A before next packed reads")
        asm.inst(f"s_add_u32 s{r.loop_counter}, s{r.loop_counter}, {geometry.depth_u}")
        if geometry.depth_u != 64:
            asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
            asm.inst(f"s_cbranch_scc0 {self._label('PackedNoPrefetch')}")
            self._emit_decoder_wave_guard_begin(asm, self._label("PackedNoPrefetch"))
            self._emit_quant_global_reads(asm, wait_for_reads=False)
            asm.label(self._label("PackedNoPrefetch"))

        self._emit_wmma(asm, a_preawaited=True)
        if geometry.depth_u == 64:
            asm.comment("Preserve current A addresses through the second DepthU half.")
            asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
            asm.inst(f"s_cbranch_scc0 {self._label('PackedNoLatePrefetch')}")
            self._emit_decoder_wave_guard_begin(
                asm, self._label("PackedNoLatePrefetch")
            )
            self._emit_quant_global_reads(asm, wait_for_reads=False)
            asm.label(self._label("PackedNoLatePrefetch"))
        asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
        asm.inst(f"s_cbranch_scc0 {self._label('PackedDepthUDone')}")
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")

        self._emit_first_a_global_reads(asm)
        self._emit_decoder_wave_guard_begin(asm, self._label("PackedSteadyDecodeSkip"))
        self._emit_active_vmem_wait(asm, active_vmcnt=a_load_count, inactive_vmcnt=0)
        self._emit_packed_load_grouping(asm)
        self._emit_quant_decode(asm, label_suffix=self._decode_label_suffix("Steady"))
        if wide_wg:
            asm.label(self._label("PackedSteadyDecodeSkip"))
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        asm.inst(f"s_branch {self._label('PackedDepthULoop')}")
        asm.label(self._label("PackedDepthUDone"))

    def _emit_decoded_b_pipeline(self, asm: Assembly) -> None:
        r = self.registers
        size = self.state.contract.problem_size
        geometry = self.state.spec.geometry
        require(
            self.state.spec.pipeline.iteration.prefetch_activation,
            "failed requirement: self.state.spec.pipeline.iteration.prefetch_activation",
        )
        a_load_count = (
            2
            * geometry.matrix_instruction[5]
            * self.state.spec.pipeline.global_read_prefetch
        )
        packed_load_count = self.physical.decoder.packed_load_count
        final_pair = geometry.depth_u // 16 * (geometry.matrix_instruction[6] // 2) - 1
        wide_wg = geometry.num_threads > 128

        asm.comment("Prime decoded B0 and current-tile A.")
        self._emit_decoder_wave_guard_begin(asm, self._label("PipePrimeReadSkip"))
        self._emit_quant_global_reads(asm, wait_for_reads=False)
        if wide_wg:
            asm.label(self._label("PipePrimeReadSkip"))
        self._emit_first_a_global_reads(asm)
        self._emit_decoder_wave_guard_begin(asm, self._label("PipePrimeDecodeSkip"))
        self._emit_active_vmem_wait(asm, active_vmcnt=a_load_count, inactive_vmcnt=0)
        self._emit_packed_load_grouping(asm)
        self._emit_quant_decode(
            asm, label_suffix=self._decode_label_suffix("PipelinePrime")
        )
        if wide_wg:
            asm.label(self._label("PipePrimeDecodeSkip"))
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        self._emit_toggle_lds_write_buffer(asm)

        if size.n > geometry.depth_u:
            asm.label(self._label("DecodedBPipelineLoop"))
            asm.inst(
                f"s_add_u32 s{r.loop_counter}, s{r.loop_counter}, {geometry.depth_u}"
            )

            asm.comment("Issue next packed tile behind current-tile A.")
            if wide_wg:
                self._emit_decoder_wave_guard_begin(
                    asm, self._label("PipeSteadyNonDecoderWait")
                )
                self._emit_quant_global_reads(asm, wait_for_reads=False)
                asm.inst(f"s_waitcnt vmcnt({packed_load_count})")
                asm.inst(f"s_branch {self._label('PipeSteadyWaitDone')}")
                asm.label(self._label("PipeSteadyNonDecoderWait"))
                asm.inst("s_waitcnt vmcnt(0)")
                asm.label(self._label("PipeSteadyWaitDone"))
            else:
                self._emit_quant_global_reads(asm, wait_for_reads=False)
                asm.inst(f"s_waitcnt vmcnt({packed_load_count})")

            def after_wmma_pair(k_tile: int, n_tile: int, decode_pass: int) -> None:
                pair = (k_tile // 16) * (geometry.matrix_instruction[6] // 2)
                pair += n_tile // 2
                pass_token = "" if decode_pass == 0 else f"Pass{decode_pass + 1}"
                skip_decode = self._label(f"PipeDecodeSkip{pair}{pass_token}")
                if wide_wg:
                    self._emit_decoder_wave_guard_begin(asm, skip_decode)
                if pair == 0:
                    asm.inst("s_waitcnt vmcnt(0)")
                    self._emit_packed_load_grouping(asm)
                    self._emit_quant_decode_prepare(
                        asm,
                        label_suffix=self._decode_label_suffix(
                            f"PipelineSteady{pass_token}"
                        ),
                    )
                self._emit_quant_decode_chunk(asm, pair)
                if wide_wg:
                    asm.label(skip_decode)
                if pair == final_pair:
                    self._emit_next_a_half(asm, 0)
                    self._emit_next_a_half(asm, 1)

            self._emit_wmma(
                asm,
                pipeline=True,
                a_preawaited=True,
                after_pair=after_wmma_pair,
                current_a_loop_offset=-geometry.depth_u,
            )
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
            self._emit_swap_lds_buffers(asm)
            asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n - geometry.depth_u}")
            asm.inst(f"s_cbranch_scc1 {self._label('DecodedBPipelineLoop')}")

        asm.label(self._label("DecodedBPipelineFinal"))
        asm.inst("s_waitcnt vmcnt(0)")
        self._emit_wmma(asm, pipeline=True, a_preawaited=True)

    def _emit_next_a_half(self, asm: Assembly, k_half: int) -> None:
        r = self.registers
        geometry = self.state.spec.geometry
        m_tiles = geometry.matrix_instruction[5]
        a_row_base = self.physical.address.a_row_base
        pointers = tuple(r.global_read_b + m_tile for m_tile in range(m_tiles))
        if k_half == 0:
            asm.comment("Reload next-tile A0 after current A0 becomes dead.")
            asm.inst(f"s_lshl_b32 s{r.scalar_temporary + 1}, s{r.loop_counter}, 1")
            for m_tile, pointer in enumerate(pointers):
                asm.inst(
                    f"v_add_nc_u32 v{pointer}, s{r.scalar_temporary + 1}, "
                    f"v{a_row_base + m_tile}"
                )
        else:
            asm.comment("Reload next-tile A1 after current A1 becomes dead.")
            for pointer in pointers:
                asm.inst(f"v_add_nc_u32 v{pointer}, 32, v{pointer}")
        for m_tile, pointer in enumerate(pointers):
            valu_a = r.valu_a + 8 * (k_half * m_tiles + m_tile)
            self._emit_a_global_loads(asm, valu_a, pointer)
        if k_half == 1 and geometry.depth_u == 64:
            for m_tile, pointer in enumerate(pointers):
                asm.inst(f"v_mov_b32 v{r.address + m_tile}, v{pointer}")

    def _emit_toggle_lds_write_buffer(self, asm: Assembly) -> None:
        r = self.registers
        self.lds_tile.emit_toggle_write_buffer(
            asm,
            lds_address=self.physical.address.lds,
            swizzle_bases=r.lds_address,
            lds_buffer_delta=r.lds_buffer_delta,
        )

    def _emit_swap_lds_buffers(self, asm: Assembly) -> None:
        r = self.registers
        read_lds = self.physical.address.pipeline_read_lds
        if read_lds is None:
            read_lds = self.physical.address.lds
        self.lds_tile.emit_swap_buffers(
            asm,
            read_lds=read_lds,
            lds_address=self.physical.address.lds,
            swizzle_bases=r.lds_address,
            lds_buffer_delta=r.lds_buffer_delta,
        )

    def _emit_static_thread_coordinates(self, asm: Assembly) -> None:
        r = self.registers
        t = r.temporary
        asm.comment(
            "State registers after the A row pointers hold LDS and quant state."
        )
        self.lds_tile.emit_write_base_setup(
            asm,
            serial=r.serial,
            lds_address=self.physical.address.lds,
            temporary=t,
            swizzle_bases=r.lds_address,
            pipeline_read_lds=self.physical.address.pipeline_read_lds,
            lds_buffer_delta=r.lds_buffer_delta,
            init_swizzle_pipeline_read_lds=self.state.spec.pipeline.decoded_b_pipeline,
        )
        self._emit_quant_static_thread_shift(asm)

        geometry = self.state.spec.geometry
        if not self.state.spec.pipeline.iteration.prefetch_activation:
            return
        m_tiles = geometry.matrix_instruction[5]
        m_per_wave = 16 * m_tiles
        asm.comment("Precompute A row coordinates shared by every DepthU iteration.")
        asm.inst(f"v_lshrrev_b32 v{t}, 5, v{r.serial}")
        emit_scale_u32(asm, t, m_per_wave, t)
        a_row_base = self.physical.address.a_row_base
        asm.inst(f"v_and_b32 v{t + 1}, 15, v{r.serial}")
        asm.inst(f"v_add_nc_u32 v{a_row_base}, v{t}, v{t + 1}")
        emit_scale_sgpr_to_vgpr_u32(asm, t + 2, geometry.macro_tile0, 2)
        asm.inst(f"v_add_nc_u32 v{a_row_base}, v{a_row_base}, v{t + 2}")
        for m_tile in range(1, m_tiles):
            asm.inst(
                f"v_add_nc_u32 v{a_row_base + m_tile}, {16 * m_tile}, v{a_row_base}"
            )
        row_stride_a = self.access.activation_row_stride_bytes(
            2 * self.state.contract.problem_size.n
        )
        for m_tile in range(m_tiles):
            pointer = a_row_base + m_tile
            emit_scale_u32(asm, pointer, row_stride_a, pointer)

    def _emit_wmma(
        self,
        asm: Assembly,
        *,
        pipeline: bool = False,
        a_preawaited: bool = False,
        after_pair: AfterWmmaPair | None = None,
        after_k_half: Callable[[int], None] | None = None,
        current_a_loop_offset: int = 0,
        pending_vmem_by_k_tile: dict[int, int] | None = None,
    ) -> None:
        r = self.registers
        geometry = self.state.spec.geometry
        m_tiles = geometry.matrix_instruction[5]
        n_tiles = geometry.matrix_instruction[6]
        m_per_wave = 16 * m_tiles
        size = self.state.contract.problem_size
        a = r.address
        a_row_base = self.physical.address.a_row_base
        t = r.temporary
        asm.comment("Load A and issue two DepthU=16 WMMA halves.")
        if not self.state.spec.pipeline.iteration.prefetch_activation:
            asm.inst(f"v_lshrrev_b32 v{t}, 5, v{r.serial}")
            emit_scale_u32(asm, t, m_per_wave, t)
            asm.inst(f"v_and_b32 v{t + 1}, 15, v{r.serial}")
            asm.inst(f"v_add_nc_u32 v{a_row_base}, v{t}, v{t + 1}")
            emit_scale_sgpr_to_vgpr_u32(asm, t + 2, geometry.macro_tile0, 2)
            asm.inst(f"v_add_nc_u32 v{a_row_base}, v{a_row_base}, v{t + 2}")
            if m_tiles == 2:
                asm.inst(f"v_add_nc_u32 v{a_row_base + 1}, 16, v{a_row_base}")
        else:
            asm.comment("Reuse prefetched A pointers across fused B decode.")
        for k_tile in range(0, geometry.depth_u, 16):
            if self.state.spec.pipeline.iteration.prefetch_activation:
                if k_tile and self.state.spec.pipeline.global_read_prefetch == 1:
                    for m_tile in range(m_tiles):
                        pointer = a + m_tile
                        asm.inst(f"v_add_nc_u32 v{pointer}, 32, v{pointer}")
                        valu_a = r.valu_a + 8 * m_tile
                        self._emit_a_global_loads(asm, valu_a, pointer)
                elif (
                    geometry.depth_u == 64
                    and self.state.spec.pipeline.global_read_prefetch == 2
                    and k_tile == 32
                ):
                    if current_a_loop_offset:
                        asm.comment(
                            "Restore current-tile A pointers after next-B address setup."
                        )
                        asm.inst(
                            f"s_lshl_b32 s{r.scalar_temporary + 1}, "
                            f"s{r.loop_counter}, 1"
                        )
                        byte_rewind = -2 * current_a_loop_offset - 32
                        asm.inst(
                            f"s_sub_u32 s{r.scalar_temporary + 1}, "
                            f"s{r.scalar_temporary + 1}, {byte_rewind}"
                        )
                        for m_tile in range(m_tiles):
                            asm.inst(
                                f"v_add_nc_u32 v{a + m_tile}, "
                                f"s{r.scalar_temporary + 1}, v{a_row_base + m_tile}"
                            )
                    for k_half in range(2):
                        for m_tile in range(m_tiles):
                            pointer = a + m_tile
                            asm.inst(f"v_add_nc_u32 v{pointer}, 32, v{pointer}")
                            valu_a = r.valu_a + 8 * (k_half * m_tiles + m_tile)
                            self._emit_a_global_loads(asm, valu_a, pointer)
            elif m_tiles == 2:
                asm.inst(f"s_lshl_b32 s{r.scalar_temporary + 1}, s{r.loop_counter}, 1")
                uses_srd = self.access.input_srd_sgpr() is not None
                for m_tile, row, pointer in (
                    (0, a_row_base, a),
                    (1, a_row_base + 1, a + 1 if uses_srd else a + 2),
                ):
                    offset_reg = pointer if uses_srd else t
                    emit_scale_u32(
                        asm,
                        offset_reg,
                        self.access.activation_row_stride_bytes(2 * size.n),
                        row,
                    )
                    asm.inst(
                        f"v_add_nc_u32 v{offset_reg}, s{r.scalar_temporary + 1}, "
                        f"v{offset_reg}"
                    )
                    if k_tile:
                        asm.inst(
                            f"v_add_nc_u32 v{offset_reg}, {2 * k_tile}, v{offset_reg}"
                        )
                    if not uses_srd:
                        emit_add_pointer(asm, pointer, r.kernarg, t)
                for m_tile, pointer in (
                    (0, a),
                    (1, a + 1 if uses_srd else a + 2),
                ):
                    valu_a = r.valu_a + 8 * m_tile
                    self._emit_a_global_loads(
                        asm,
                        valu_a,
                        pointer,
                        address_pair=not uses_srd,
                    )
            else:
                asm.inst(f"s_lshl_b32 s{r.scalar_temporary + 1}, s{r.loop_counter}, 1")
                uses_srd = self.access.input_srd_sgpr() is not None
                for m_tile in range(m_tiles):
                    if m_tile:
                        asm.inst(f"v_add_nc_u32 v{t}, {16 * m_tile}, v{a_row_base}")
                        row = t
                    else:
                        row = a_row_base
                    emit_scale_u32(
                        asm,
                        t,
                        self.access.activation_row_stride_bytes(2 * size.n),
                        row,
                    )
                    asm.inst(f"v_add_nc_u32 v{t}, s{r.scalar_temporary + 1}, v{t}")
                    if k_tile:
                        asm.inst(f"v_add_nc_u32 v{t}, {2 * k_tile}, v{t}")
                    valu_a = r.valu_a + 8 * m_tile
                    if uses_srd:
                        self._emit_a_global_loads(asm, valu_a, t, address_pair=False)
                    else:
                        emit_add_pointer(asm, a, r.kernarg, t)
                        self._emit_a_global_loads(asm, valu_a, a, address_pair=True)
            lds_plan = self._emit_lds_read_plan(asm, k_tile, pipeline=pipeline)
            valu_a_base = r.valu_a
            if self.state.spec.pipeline.uses_two_global_reads:
                k_half = (k_tile // 16) % self.state.spec.pipeline.global_read_prefetch
                valu_a_base += 8 * m_tiles * k_half
            trailing_a_loads = (
                pending_vmem_by_k_tile[k_tile]
                if pending_vmem_by_k_tile is not None
                and k_tile in pending_vmem_by_k_tile
                else (
                    2 * m_tiles
                    if self.state.spec.pipeline.uses_two_global_reads
                    and k_tile % 32 == 0
                    else 0
                )
            )
            wait_for_a = not (
                a_preawaited and k_tile < 32 and pending_vmem_by_k_tile is None
            )
            if self.state.spec.pipeline.uses_prefetched_local_read:
                self._emit_prefetched_wmma_pairs(
                    asm,
                    k_tile,
                    n_tiles,
                    lds_plan,
                    valu_a_base=valu_a_base,
                    trailing_a_loads=trailing_a_loads,
                    wait_for_a=wait_for_a,
                    after_pair=after_pair,
                )
            else:
                for n_tile in range(0, n_tiles, 2):
                    first = r.valu_b
                    second = r.valu_b + 8
                    load_count = self.lds_tile.emit_read_pair(
                        asm, n_tile, first, second, lds_plan
                    )
                    if self.state.spec.pipeline.iteration.interleave_wmma_waits:
                        emit_interleaved_bf16_wmma_pair(
                            asm,
                            m_tiles=m_tiles,
                            n_tile=n_tile,
                            first_b=first,
                            second_b=second,
                            valu_a_base=valu_a_base,
                            first_pair=n_tile == 0 and wait_for_a,
                            pending_next_loads=0,
                            loads_per_tile=load_count // 2,
                            trailing_a_loads=trailing_a_loads,
                            emit_wmma=self._emit_wmma_instruction,
                        )
                    else:
                        if self.state.spec.pipeline.iteration.uses_prefetch_activation_waits:
                            needs_depth64_a_wait = (
                                a_preawaited
                                and geometry.depth_u == 64
                                and self.state.spec.pipeline.uses_two_global_reads
                                and k_tile >= 32
                                and n_tile == 0
                            )
                            if needs_depth64_a_wait:
                                pending_a = 2 * m_tiles if k_tile % 32 == 0 else 0
                                asm.inst(f"s_waitcnt vmcnt({pending_a}) lgkmcnt(0)")
                            elif a_preawaited and pending_vmem_by_k_tile is None:
                                asm.inst("s_waitcnt lgkmcnt(0)")
                            elif n_tile == 0:
                                pending_a = (
                                    2
                                    * m_tiles
                                    * (
                                        self.state.spec.pipeline.global_read_prefetch
                                        - 1
                                    )
                                    if k_tile
                                    % (
                                        16
                                        * self.state.spec.pipeline.global_read_prefetch
                                    )
                                    == 0
                                    else 0
                                )
                                if pending_vmem_by_k_tile is not None:
                                    pending_a = pending_vmem_by_k_tile.get(
                                        k_tile, pending_a
                                    )
                                asm.inst(f"s_waitcnt vmcnt({pending_a}) lgkmcnt(0)")
                            else:
                                asm.inst("s_waitcnt lgkmcnt(0)")
                        else:
                            asm.inst("s_waitcnt vmcnt(0) lgkmcnt(0)")
                        self._emit_wmma_pair(
                            asm,
                            n_tile,
                            first,
                            valu_a_base=valu_a_base,
                        )
                        self._emit_wmma_pair(
                            asm,
                            n_tile + 1,
                            second,
                            valu_a_base=valu_a_base,
                        )
                    if after_pair is not None:
                        after_pair(k_tile, n_tile, 0)
            if after_k_half is not None:
                after_k_half(k_tile)

    def _emit_lds_read_plan(
        self,
        asm: Assembly,
        k_tile: int,
        *,
        pipeline: bool,
    ) -> Bf16LdsReadPlan:
        r = self.registers
        if pipeline:
            read_lds = self.physical.address.pipeline_read_lds
            if read_lds is None:
                read_lds = self.physical.address.lds
            return self.lds_tile.emit_read_addresses(
                asm,
                k_tile,
                serial=r.serial,
                target_addrs=self.physical.address.pipeline_read_addrs,
                read_buffer_lds=read_lds,
            )
        t = r.temporary
        swizzle = self.state.spec.memory.lds_swizzle_chunk_b
        target_addrs = (
            (t, t + 1, t + 2, t + 3)
            if swizzle == 4
            else (t, t + 1)
            if swizzle in (8, 16)
            else (t,)
        )
        return self.lds_tile.emit_read_addresses(
            asm,
            k_tile,
            serial=r.serial,
            target_addrs=target_addrs,
        )

    def _emit_prefetched_wmma_pairs(
        self,
        asm: Assembly,
        k_tile: int,
        n_tiles: int,
        lds_plan: Bf16LdsReadPlan,
        *,
        valu_a_base: int,
        trailing_a_loads: int,
        wait_for_a: bool = True,
        after_pair: AfterWmmaPair | None = None,
    ) -> None:
        r = self.registers
        m_tiles = self.state.spec.geometry.matrix_instruction[5]
        n_pairs = n_tiles // 2
        pair_load_count = self.lds_tile.emit_read_pair(
            asm, 0, r.valu_b, r.valu_b + 8, lds_plan
        )
        loads_per_tile = pair_load_count // 2
        for pair in range(n_pairs):
            n_tile = 2 * pair
            buffer = 16 * (pair % 2)
            first = r.valu_b + buffer
            second = first + 8
            pending_loads = 0
            if pair + 1 < n_pairs:
                next_buffer = 16 * ((pair + 1) % 2)
                pending_loads = self.lds_tile.emit_read_pair(
                    asm,
                    n_tile + 2,
                    r.valu_b + next_buffer,
                    r.valu_b + next_buffer + 8,
                    lds_plan,
                )
            emit_interleaved_bf16_wmma_pair(
                asm,
                m_tiles=m_tiles,
                n_tile=n_tile,
                first_b=first,
                second_b=second,
                valu_a_base=valu_a_base,
                first_pair=pair == 0 and wait_for_a,
                pending_next_loads=pending_loads,
                loads_per_tile=loads_per_tile,
                trailing_a_loads=trailing_a_loads,
                emit_wmma=self._emit_wmma_instruction,
            )
            if after_pair is not None:
                after_pair(k_tile, n_tile, 0)

    def _emit_wmma_pair(
        self,
        asm: Assembly,
        n_tile: int,
        valu_b: int,
        *,
        valu_a_base: int | None = None,
    ) -> None:
        r = self.registers
        m_tiles = self.state.spec.geometry.matrix_instruction[5]
        if valu_a_base is None:
            valu_a_base = r.valu_a
        for m_tile in range(m_tiles):
            valu_a = valu_a_base + 8 * m_tile
            self._emit_wmma_instruction(asm, m_tile, n_tile, valu_a, valu_b)

    def _emit_wmma_instruction(
        self,
        asm: Assembly,
        m_tile: int,
        n_tile: int,
        valu_a: int,
        valu_b: int,
    ) -> None:
        r = self.registers
        n_tiles = self.state.spec.geometry.matrix_instruction[6]
        accum = r.accum + (n_tiles * m_tile + n_tile) * 8
        asm.inst(
            f"v_wmma_f32_16x16x16_bf16 v[{accum}:{accum + 7}], "
            f"v[{valu_a}:{valu_a + 7}], v[{valu_b}:{valu_b + 7}], "
            f"v[{accum}:{accum + 7}]"
        )

    def _emit_store(self, asm: Assembly) -> None:
        r = self.registers
        geometry = self.state.spec.geometry
        m_tiles = geometry.matrix_instruction[5]
        n_tiles = geometry.matrix_instruction[6]
        size = self.state.contract.problem_size
        row_stride_c = self.access.output_row_stride_bytes(2 * size.k)
        out_srd_sgpr = self.access.output_srd_sgpr()
        if n_tiles % 4 == 0:
            emit_quad_transpose_bf16_epilogue(
                asm,
                accum_base=r.accum,
                serial=r.serial,
                m_tiles=m_tiles,
                n_tiles=n_tiles,
                macro_tile0=geometry.macro_tile0,
                macro_tile1=geometry.macro_tile1,
                row_stride_c=row_stride_c,
                address_reg=r.address,
                scratch_base=r.valu_b,
                sgpr_round_const=r.loop_counter,
                sgpr_perm_const=r.scalar_temporary + 1,
                sgpr_lo_pair_mask=4,
                out_pointer_sgpr=r.kernarg + 4,
                raises_priority=self.state.spec.store.raises_priority,
                clause_batch_store=self.clause_batch_store,
                out_srd_sgpr=out_srd_sgpr,
            )
            return
        emit_narrow_bf16_epilogue(
            asm,
            accum_base=r.accum,
            serial=r.serial,
            m_tiles=m_tiles,
            n_tiles=n_tiles,
            macro_tile0=geometry.macro_tile0,
            macro_tile1=geometry.macro_tile1,
            row_stride_c=row_stride_c,
            address_reg=r.address,
            temporary_base=r.temporary,
            out_pointer_sgpr=r.kernarg + 4,
            raises_priority=self.state.spec.store.raises_priority,
            clause_batch_store=self.clause_batch_store,
            out_srd_sgpr=out_srd_sgpr,
        )
