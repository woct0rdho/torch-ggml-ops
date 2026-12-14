"""Fused two-projection lowering for grouped MMQ backward."""

from tools.abi import GROUPED_PAIR_BWD_ABI, GROUPED_PAIR_BWD_ROW_TASK_ABI
from tools.work_group_mapping import mapped_route_stride, work_group_mapping_shift

from .grouped_mmq_bwd_lowering import (
    GroupedBackwardTileAccess,
    GroupedBackwardTileComputeEmitter,
)
from .grouped_mmq_bwd_pair_model import GroupedBackwardPairProjectionPolicy
from .grouped_mmq_bwd_pair_physical import (
    GroupedBackwardPairPhysicalPlan,
    GroupedBackwardPairScalarPlan,
)
from .grouped_mmq_bwd_pair_spec import DerivedGroupedBackwardPairState
from .grouped_route import (
    emit_exact_shape_guard,
    emit_grouped_backward_kernarg_loads,
    emit_grouped_pointer_rebase,
    emit_row_task_load_and_guard,
    emit_serial_route_load_and_guard,
)
from .kernel_writer_assembly import (
    Assembly,
    LoweringResult,
    emit_flatten_workitem_xy,
    emit_kernel_trailer,
    emit_scale_sgpr_u32,
    emit_srd_setup,
)
from .mmq_bwd_lowering_quant import UnboundedBackwardTileAccess


class GroupedBackwardPairTileComputeEmitter(GroupedBackwardTileComputeEmitter):
    """Accumulate two interleaved projections before one final store."""

    def __init__(
        self,
        state,
        physical,
        *,
        route: GroupedBackwardPairScalarPlan,
        policy: GroupedBackwardPairProjectionPolicy,
        label_suffix: str = "",
        bounded: bool = True,
        a_srd_sgpr: int | None = None,
    ) -> None:
        super().__init__(
            state,
            physical,
            access=(
                GroupedBackwardTileAccess(route, a_srd_sgpr=a_srd_sgpr)
                if bounded
                else UnboundedBackwardTileAccess()
            ),
            route=route,
            enabled=bounded,
            label_suffix=label_suffix,
            clause_batch_store=(
                policy.pipeline_k and not physical.lds.codebook_in_lds and not bounded
            ),
        )
        self.pair_route = route
        self.policy = policy
        self.concurrent_reads = policy.concurrent_reads
        self.prefetch_pair_a = state.spec.pipeline.iteration.prefetch_activation
        self.direct_second_pointers = policy.direct_second_pointers
        self.overlap_second_read_prefetch_a = policy.overlaps_second_read
        self.k_pipeline = policy.pipeline_k
        self.second_projection: GroupedBackwardPairTileComputeEmitter | None = None

    @property
    def needs_inter_tile_lds_barrier(self) -> bool:
        """Dual-LDS K-pipelined tiles exit without a trailing LDS retirement barrier."""
        return self.second_projection is not None and self.k_pipeline

    def _emit_compute_tile(self, asm: Assembly) -> None:
        if self.second_projection is not None:
            self._emit_dual_lds_compute_tile(asm, self.second_projection)
            return
        r = self.registers
        size = self.state.contract.problem_size
        geometry = self.state.spec.geometry
        asm.inst(f"s_mov_b32 s{r.loop_counter}, 0")
        self._emit_static_thread_coordinates(asm)

        asm.label(self._label("PairDepthULoop"))
        self._emit_projection(asm, "First")
        self._swap_projection_pointers(asm)
        self._emit_projection(asm, "Second")
        self._swap_projection_pointers(asm)
        asm.inst(f"s_add_u32 s{r.loop_counter}, s{r.loop_counter}, {geometry.depth_u}")
        asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
        asm.inst(f"s_cbranch_scc1 {self._label('PairDepthULoop')}")
        self._emit_store(asm)

    def _emit_dual_lds_compute_tile(
        self,
        asm: Assembly,
        second: "GroupedBackwardPairTileComputeEmitter",
    ) -> None:
        if self.k_pipeline:
            self._emit_dual_lds_k_pipeline(asm, second)
            return
        r = self.registers
        size = self.state.contract.problem_size
        geometry = self.state.spec.geometry
        asm.inst(f"s_mov_b32 s{r.loop_counter}, 0")
        self._emit_static_thread_coordinates(asm)

        asm.label(self._label("PairDepthULoop"))
        if self.concurrent_reads:
            self._emit_concurrent_projection_decodes(asm, second)
        elif self.direct_second_pointers:
            self._emit_projection_decode(asm, "First")
            if self.overlap_second_read_prefetch_a:
                asm.comment(
                    "Issue the second packed projection reads alongside first A prefetch."
                )
                a_load_count = (
                    2
                    * self.state.spec.geometry.matrix_instruction[5]
                    * self.state.spec.pipeline.global_read_prefetch
                )
                second._emit_quant_global_reads(asm, wait_for_reads=False)
                self._emit_first_a_global_reads(asm)
                self._emit_active_vmem_wait(
                    asm, active_vmcnt=a_load_count, inactive_vmcnt=0
                )
                second._emit_packed_load_grouping(asm)
                second._emit_quant_decode(
                    asm,
                    label_suffix=second._decode_label_suffix("PairSecond"),
                )
            else:
                second._emit_projection_decode(asm, "Second")
                if self.prefetch_pair_a:
                    self._emit_first_a_global_reads(asm)
        else:
            self._emit_projection_decode(asm, "First")
            self._swap_projection_pointers(asm)
            second._emit_projection_decode(asm, "Second")
            self._swap_projection_pointers(asm)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        if self.prefetch_pair_a:

            def prefetch_second_a(k_tile: int) -> None:
                if self.direct_second_pointers:
                    second._emit_next_a_half(asm, k_tile // 16)
                else:
                    self._swap_grad_output_pointer(asm)
                    self._emit_next_a_half(asm, k_tile // 16)
                    self._swap_grad_output_pointer(asm)

            pending_second_a_half = 2 * self.state.spec.geometry.matrix_instruction[5]
            self._emit_wmma(
                asm,
                after_k_half=prefetch_second_a,
                pending_vmem_by_k_tile={16: pending_second_a_half},
            )
        else:
            self._emit_wmma(asm)
        if self.direct_second_pointers:
            second._emit_wmma(asm)
        elif self.concurrent_reads:
            self._swap_grad_output_pointer(asm)
            second._emit_wmma(asm)
            self._swap_grad_output_pointer(asm)
        else:
            self._swap_projection_pointers(asm)
            second._emit_wmma(asm)
            self._swap_projection_pointers(asm)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        asm.inst(f"s_add_u32 s{r.loop_counter}, s{r.loop_counter}, {geometry.depth_u}")
        asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
        asm.inst(f"s_cbranch_scc1 {self._label('PairDepthULoop')}")
        self._emit_store(asm)

    def _emit_dual_lds_k_pipeline(
        self,
        asm: Assembly,
        second: "GroupedBackwardPairTileComputeEmitter",
    ) -> None:
        r = self.registers
        size = self.state.contract.problem_size
        depth_u = self.state.spec.geometry.depth_u
        asm.inst(f"s_mov_b32 s{r.loop_counter}, 0")
        self._emit_static_thread_coordinates(asm)

        asm.comment("Prime packed weights and first-projection A for K0.")
        self._emit_concurrent_projection_decodes(asm, second)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")

        asm.label(self._label("PairKPipelineCompute"))

        def prefetch_second_a(k_tile: int) -> None:
            second._emit_next_a_half(asm, k_tile // 16)

        pending_second_a_half = 2 * self.state.spec.geometry.matrix_instruction[5]
        self._emit_wmma(
            asm,
            after_k_half=prefetch_second_a,
            pending_vmem_by_k_tile={16: pending_second_a_half},
        )

        asm.inst(f"s_add_u32 s{r.loop_counter}, s{r.loop_counter}, {depth_u}")
        asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
        asm.inst(f"s_cbranch_scc1 {self._label('PairKPipelineNextPacked')}")
        asm.inst("s_waitcnt vmcnt(0)")
        asm.inst(f"s_branch {self._label('PairKPipelinePackedDone')}")
        asm.label(self._label("PairKPipelineNextPacked"))
        self._emit_quant_global_reads(asm, wait_for_reads=False)
        second._emit_quant_global_reads_from_current_addresses(asm)
        asm.label(self._label("PairKPipelinePackedDone"))

        def prefetch_next_a(k_tile: int) -> None:
            k_half = k_tile // 16
            asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
            asm.inst(f"s_cbranch_scc0 {self._label(f'PairKPipelineNoNextA{k_half}')}")
            if self.physical.lds.codebook_in_lds:
                self._emit_a_half_with_safe_pointers(asm, k_half)
            asm.label(self._label(f"PairKPipelineNoNextA{k_half}"))

        packed_total = (
            self.physical.decoder.packed_load_count
            + second.physical.decoder.packed_load_count
        )
        next_a_loads = 4 * self.state.spec.geometry.matrix_instruction[5]
        second._emit_wmma(
            asm,
            after_k_half=(
                prefetch_next_a if self.physical.lds.codebook_in_lds else None
            ),
            pending_vmem_by_k_tile={
                0: min(63, pending_second_a_half + packed_total),
                16: min(
                    63,
                    packed_total
                    + (
                        pending_second_a_half
                        if self.physical.lds.codebook_in_lds
                        else 0
                    ),
                ),
            },
        )
        asm.inst(f"s_cmp_lt_u32 s{r.loop_counter}, {size.n}")
        asm.inst(f"s_cbranch_scc0 {self._label('PairKPipelineDone')}")
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")

        asm.comment("Decode prefetched banks after their LDS consumers retire.")
        if self.physical.lds.codebook_in_lds:
            self._emit_paired_lds_concurrent_decode(
                asm,
                second,
                first_suffix=self._decode_label_suffix("PairPipelineFirst"),
                second_suffix=second._decode_label_suffix("PairPipelineSecond"),
                active_a_loads=next_a_loads,
                emit_wait=lambda active, inactive: self._emit_active_vmem_wait(
                    asm, active_vmcnt=active, inactive_vmcnt=inactive
                ),
            )
        else:
            asm.inst("s_waitcnt vmcnt(0)")
            self._emit_paired_global_codebook_issue(asm, second)
            if self.enabled:
                skip_a = self._consumer_label("InactivePipelineNextA")
                asm.inst(f"s_cmp_eq_u32 s{self._active_m_tiles}, 0")
                asm.inst(f"s_cbranch_scc1 {skip_a}")
                self._emit_a_half_with_safe_pointers(asm, 0)
                self._emit_a_half_with_safe_pointers(asm, 1)
                asm.label(skip_a)
            else:
                self._emit_a_half_with_safe_pointers(asm, 0)
                self._emit_a_half_with_safe_pointers(asm, 1)
            self._emit_active_vmem_wait(
                asm,
                active_vmcnt=next_a_loads,
                inactive_vmcnt=0,
            )
            self._emit_paired_global_codebook_finish(asm, second)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        asm.inst(f"s_branch {self._label('PairKPipelineCompute')}")

        asm.label(self._label("PairKPipelineDone"))
        self._emit_store(asm)

    def _emit_a_half_with_safe_pointers(self, asm: Assembly, k_half: int) -> None:
        r = self.registers
        m_tiles = self.state.spec.geometry.matrix_instruction[5]
        a_row_base = self.physical.address.a_row_base
        pointers = tuple(r.temporary + 4 + m_tile for m_tile in range(m_tiles))
        if k_half == 0:
            asm.inst(f"s_lshl_b32 s{r.scalar_temporary + 1}, s{r.loop_counter}, 1")
            for m_tile, pointer in enumerate(pointers):
                asm.inst(
                    f"v_add_nc_u32 v{pointer}, s{r.scalar_temporary + 1}, "
                    f"v{a_row_base + m_tile}"
                )
        else:
            for pointer in pointers:
                asm.inst(f"v_add_nc_u32 v{pointer}, 32, v{pointer}")
        for m_tile, pointer in enumerate(pointers):
            valu_a = r.valu_a + 8 * (k_half * m_tiles + m_tile)
            self._emit_a_global_loads(asm, valu_a, pointer)

    def _emit_concurrent_projection_decodes(
        self,
        asm: Assembly,
        second: "GroupedBackwardPairTileComputeEmitter",
    ) -> None:
        asm.comment("Issue both packed projection reads before either decode.")
        self._emit_quant_global_reads(asm, wait_for_reads=False)
        if self.direct_second_pointers:
            second._emit_quant_global_reads_from_current_addresses(asm)
        else:
            self._swap_packed_weight_pointer(asm)
            second._emit_quant_global_reads(asm, wait_for_reads=False)
            self._swap_packed_weight_pointer(asm)
        a_load_count = 0
        if self.prefetch_pair_a:
            a_load_count = (
                2
                * self.state.spec.geometry.matrix_instruction[5]
                * self.state.spec.pipeline.global_read_prefetch
            )
        if not self.physical.lds.codebook_in_lds:
            asm.inst("s_waitcnt vmcnt(0)")
            self._emit_paired_global_codebook_issue(asm, second)
            if self.prefetch_pair_a:
                self._emit_first_a_global_reads(asm)
            self._emit_active_vmem_wait(
                asm,
                active_vmcnt=a_load_count,
                inactive_vmcnt=0,
            )
            self._emit_paired_global_codebook_finish(asm, second)
            return
        if self.prefetch_pair_a:
            self._emit_first_a_global_reads(asm)
        self._emit_paired_lds_concurrent_decode(
            asm,
            second,
            first_suffix=self._decode_label_suffix("PairFirst"),
            second_suffix=second._decode_label_suffix("PairSecond"),
            active_a_loads=a_load_count,
            emit_wait=lambda active, inactive: self._emit_active_vmem_wait(
                asm, active_vmcnt=active, inactive_vmcnt=inactive
            ),
        )

    def _emit_projection_decode(self, asm: Assembly, name: str) -> None:
        asm.comment(f"Decode the {name.lower()} pair projection into disjoint LDS.")
        self._emit_quant_global_reads(asm, wait_for_reads=True)
        self._emit_packed_load_grouping(asm)
        self._emit_quant_decode(
            asm,
            label_suffix=self._decode_label_suffix(f"Pair{name}"),
        )

    def _emit_projection(self, asm: Assembly, name: str) -> None:
        asm.comment(f"Decode and accumulate the {name.lower()} pair projection.")
        self._emit_quant_global_reads(asm, wait_for_reads=True)
        self._emit_packed_load_grouping(asm)
        self._emit_quant_decode(
            asm,
            label_suffix=self._decode_label_suffix(f"Pair{name}"),
        )
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        self._emit_wmma(asm)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")

    def _swap_projection_pointers(self, asm: Assembly) -> None:
        r = self.registers
        route = self.pair_route
        asm.comment("Swap the active gradient and packed-bank pointer pairs.")
        self._swap_active_grad_output_pair(asm)
        self._swap_pointer_pair(asm, r.kernarg + 2, route.second_packed_weight)

    def _swap_grad_output_pointer(self, asm: Assembly) -> None:
        asm.comment("Swap only the active gradient pointer pair.")
        self._swap_active_grad_output_pair(asm)

    def _swap_active_grad_output_pair(self, asm: Assembly) -> None:
        if self.access.input_srd_sgpr() is not None:
            self._swap_pointer_pair(
                asm,
                self.pair_route.grad_output_srd,
                self.pair_route.second_grad_output_srd,
            )
            return
        self._swap_pointer_pair(
            asm,
            self.registers.kernarg,
            self.pair_route.second_grad_output,
        )

    def _swap_packed_weight_pointer(self, asm: Assembly) -> None:
        asm.comment("Swap only the active packed-bank pointer pair.")
        self._swap_pointer_pair(
            asm,
            self.registers.kernarg + 2,
            self.pair_route.second_packed_weight,
        )

    def _swap_pointer_pair(self, asm: Assembly, first: int, second: int) -> None:
        temporary = self.pair_route.pointer_temporary
        asm.inst(f"s_mov_b64 s[{temporary}:{temporary + 1}], s[{first}:{first + 1}]")
        asm.inst(f"s_mov_b64 s[{first}:{first + 1}], s[{second}:{second + 1}]")
        asm.inst(f"s_mov_b64 s[{second}:{second + 1}], s[{temporary}:{temporary + 1}]")


class GroupedBackwardPairKernelLowering:
    """Emit one exact serial-route packed backward pair."""

    EXIT_LABEL = ".LGroupedBackwardPairExit"

    def __init__(
        self,
        kernel_name: str,
        state: DerivedGroupedBackwardPairState,
        physical: GroupedBackwardPairPhysicalPlan,
    ) -> None:
        self.kernel_name = kernel_name
        self.state = state
        self.physical = physical
        self.route_split_factor = state.kernel_spec.route_ownership.split_factor
        self.work_group_mapping = state.kernel_spec.compute.geometry.work_group_mapping
        self.effective_route_split_factor = mapped_route_stride(
            self.route_split_factor,
            self.work_group_mapping,
        )
        policy = state.kernel_spec.projection_policy
        split_full_tiles = policy.split_full_tiles

        def make_emitter(
            plan,
            label_suffix: str,
            *,
            bounded: bool = True,
            is_second: bool = False,
        ) -> GroupedBackwardPairTileComputeEmitter:
            a_srd = (
                physical.scalar.second_grad_output_srd
                if is_second and policy.direct_second_pointers
                else physical.scalar.grad_output_srd
            )
            return GroupedBackwardPairTileComputeEmitter(
                state.ordinary,
                plan,
                route=physical.scalar,
                policy=policy,
                label_suffix=label_suffix,
                bounded=bounded,
                a_srd_sgpr=a_srd,
            )

        self.compute = make_emitter(
            physical.ordinary,
            "Tail" if split_full_tiles else "",
        )
        self.second_compute = (
            make_emitter(
                physical.second_projection,
                "TailSecondLds" if split_full_tiles else "SecondLds",
                is_second=True,
            )
            if physical.second_projection is not None
            else None
        )
        self.compute.second_projection = self.second_compute
        self.full_compute = (
            make_emitter(physical.ordinary, "Full", bounded=False)
            if split_full_tiles
            else None
        )
        self.full_second_compute = (
            make_emitter(
                physical.second_projection,
                "FullSecondLds",
                bounded=False,
                is_second=True,
            )
            if split_full_tiles and physical.second_projection is not None
            else None
        )
        if self.full_compute is not None:
            self.full_compute.second_projection = self.full_second_compute

    def body(self) -> str:
        asm = Assembly()
        r = self.compute.registers
        route = self.physical.scalar

        emit_flatten_workitem_xy(asm, r.serial, r.temporary)

        self._emit_kernarg_loads(asm)
        self._emit_exact_shape_guard(asm)
        mapping = self.work_group_mapping
        packed_split = self.route_split_factor > 1 or mapping > 1
        if self.route_split_factor > 1:
            split_shift = self.route_split_factor.bit_length() - 1
            asm.comment("Split grid Y into a route index and strided M-tile task.")
            asm.inst(f"s_and_b32 s{r.input_half}, s3, {self.route_split_factor - 1}")
            asm.inst(f"s_lshr_b32 s3, s3, {split_shift}")
        elif mapping > 1:
            asm.inst(f"s_mov_b32 s{r.input_half}, 0")
        if mapping > 1:
            mapping_shift = work_group_mapping_shift(mapping)
            asm.comment("Decode WGM-packed grid X into N and an M-task lane.")
            asm.inst(f"s_and_b32 s{route.tile_end}, s2, {mapping - 1}")
            asm.inst(f"s_lshr_b32 s2, s2, {mapping_shift}")
            asm.inst(f"s_mul_i32 s{r.input_half}, s{r.input_half}, {mapping}")
            asm.inst(f"s_add_u32 s{r.input_half}, s{r.input_half}, s{route.tile_end}")
        self._emit_route_load_and_guard(asm)
        self._emit_pointer_rebase(asm)
        self._emit_srd_setup(asm)
        self.compute.emit_quant_constants(asm)

        asm.comment("Map grid X to N and walk this grid-Y route in M tiles.")
        asm.inst(f"s_mov_b32 s{route.gemm_index}, s3")
        asm.inst("s_mov_b32 s3, s2")
        if packed_split:
            asm.inst(f"s_mov_b32 s2, s{r.input_half}")
        else:
            asm.inst("s_mov_b32 s2, 0")
        n_tiles = (
            self.state.contract.in_features
            // self.compute.state.spec.geometry.macro_tile1
        )
        asm.inst(f"s_cmp_ge_u32 s3, {n_tiles}")
        asm.inst(f"s_cbranch_scc1 {self.EXIT_LABEL}")
        if self.effective_route_split_factor > 1:
            emit_scale_sgpr_u32(
                asm,
                route.tile_end,
                self.compute.state.spec.geometry.macro_tile0,
                2,
            )
            asm.inst(f"s_cmp_ge_u32 s{route.tile_end}, s{route.route_rows}")
            asm.inst(f"s_cbranch_scc1 {self.EXIT_LABEL}")

        self.compute.emit_quant_codebook_stage(asm)
        self.compute.emit_static_coordinates(asm)
        if self.state.kernel_spec.route_ownership.is_row_tasks:
            if self.full_compute is None:
                self.compute.emit_tile(asm)
            else:
                tile_rows = self.compute.state.spec.geometry.macro_tile0
                tail_label = ".LGroupedBackwardPairTailRowTile"
                done_label = ".LGroupedBackwardPairRowTileDone"
                asm.inst(f"s_cmp_lt_u32 s{route.route_rows}, {tile_rows}")
                asm.inst(f"s_cbranch_scc1 {tail_label}")
                self.full_compute.emit_tile(asm)
                asm.inst(f"s_branch {done_label}")
                asm.label(tail_label)
                self.compute.emit_tile(asm)
                asm.label(done_label)
        elif self.full_compute is None:
            asm.label(".LGroupedBackwardPairRowTile")
            self.compute.emit_tile(asm)
            asm.inst(f"s_add_u32 s2, s2, {self.effective_route_split_factor}")
            emit_scale_sgpr_u32(
                asm,
                route.tile_end,
                self.compute.state.spec.geometry.macro_tile0,
                2,
            )
            asm.inst(f"s_cmp_lt_u32 s{route.tile_end}, s{route.route_rows}")
            if self.compute.needs_inter_tile_lds_barrier:
                asm.inst("s_cbranch_scc0 .LGroupedBackwardPairRowTileLoopDone")
                asm.comment(
                    "Retire the previous tile's LDS readers before the next tile "
                    "restages decoded banks."
                )
                asm.inst("s_waitcnt lgkmcnt(0)")
                asm.inst("s_barrier")
                asm.inst("s_branch .LGroupedBackwardPairRowTile")
                asm.label(".LGroupedBackwardPairRowTileLoopDone")
            else:
                asm.inst("s_cbranch_scc1 .LGroupedBackwardPairRowTile")
        else:
            self._emit_full_and_tail_route_tiles(
                asm,
                split=self.effective_route_split_factor > 1,
            )

        asm.label(self.EXIT_LABEL)
        emit_kernel_trailer(asm, self.kernel_name)
        return asm.text()

    def emission(self) -> LoweringResult:
        return LoweringResult(
            self.body(),
            self.compute.trailing_sections(),
        )

    def _emit_full_and_tail_route_tiles(
        self,
        asm: Assembly,
        *,
        split: bool,
    ) -> None:
        if self.full_compute is None:
            raise RuntimeError("full-tile split emitter is not configured")
        route = self.physical.scalar
        tile_rows = self.compute.state.spec.geometry.macro_tile0
        token = "Split" if split else ""
        full_label = f".LGroupedBackwardPair{token}FullRowTile"
        tail_label = f".LGroupedBackwardPair{token}TailRowTile"
        done_label = f".LGroupedBackwardPair{token}RowTileDone"

        if split:
            emit_scale_sgpr_u32(asm, route.tile_end, tile_rows, 2)
            asm.inst(f"s_add_u32 s{route.gemm_index}, s{route.tile_end}, {tile_rows}")
            asm.inst(f"s_cmp_le_u32 s{route.gemm_index}, s{route.route_rows}")
            asm.inst(f"s_cbranch_scc0 {tail_label}")
        else:
            asm.inst(f"s_cmp_lt_u32 s{route.route_rows}, {tile_rows}")
            asm.inst(f"s_cbranch_scc1 {tail_label}")
        asm.label(full_label)
        self.full_compute.emit_tile(asm)
        stride = self.effective_route_split_factor if split else 1
        asm.inst(f"s_add_u32 s2, s2, {stride}")
        emit_scale_sgpr_u32(asm, route.tile_end, tile_rows, 2)
        asm.inst(f"s_cmp_ge_u32 s{route.tile_end}, s{route.route_rows}")
        asm.inst(f"s_cbranch_scc1 {done_label}")
        if self.full_compute.needs_inter_tile_lds_barrier:
            asm.comment(
                "Retire the previous tile's LDS readers before the next tile "
                "restages decoded banks."
            )
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
        asm.inst(f"s_add_u32 s{route.gemm_index}, s{route.tile_end}, {tile_rows}")
        asm.inst(f"s_cmp_le_u32 s{route.gemm_index}, s{route.route_rows}")
        asm.inst(f"s_cbranch_scc1 {full_label}")
        asm.label(tail_label)
        self.compute.emit_tile(asm)
        asm.label(done_label)

    def _emit_kernarg_loads(self, asm: Assembly) -> None:
        r = self.compute.registers
        route = self.physical.scalar
        if self.state.kernel_spec.route_ownership.is_row_tasks:
            abi = GROUPED_PAIR_BWD_ROW_TASK_ABI
            emit_grouped_backward_kernarg_loads(
                asm,
                abi=abi,
                comment=f"Load the device row-task {abi.segment_size}-byte backward-pair ABI.",
                pointer_pairs=(
                    (r.kernarg, "first_grad_output"),
                    (route.second_grad_output, "second_grad_output"),
                    (r.kernarg + 2, "first_packed_weight"),
                    (route.second_packed_weight, "second_packed_weight"),
                    (r.kernarg + 4, "grad_input"),
                    (route.task_count, "task_count"),
                    (route.task_experts, "task_experts"),
                    (route.task_row_starts, "task_row_starts"),
                    (route.task_row_ends, "task_row_ends"),
                ),
                scalar_dwords=(
                    (route.num_experts, "num_experts"),
                    (route.rows, "rows"),
                ),
                bytes_per_expert=route.bytes_per_expert,
            )
            return
        abi = GROUPED_PAIR_BWD_ABI
        emit_grouped_backward_kernarg_loads(
            asm,
            abi=abi,
            comment=f"Load the routed {abi.segment_size}-byte backward-pair ABI.",
            pointer_pairs=(
                (r.kernarg, "first_grad_output"),
                (route.second_grad_output, "second_grad_output"),
                (r.kernarg + 2, "first_packed_weight"),
                (route.second_packed_weight, "second_packed_weight"),
                (r.kernarg + 4, "grad_input"),
                (route.expert_indices, "expert_indices"),
                (route.expert_offsets, "expert_offsets"),
            ),
            scalar_dwords=(
                (route.num_experts, "num_experts"),
                (route.rows, "rows"),
            ),
            bytes_per_expert=route.bytes_per_expert,
        )

    def _emit_exact_shape_guard(self, asm: Assembly) -> None:
        route = self.physical.scalar
        emit_exact_shape_guard(
            asm,
            (
                (route.rows, self.state.ordinary.contract.problem_size.m),
                (route.bytes_per_expert, self.state.bytes_per_expert),
                (route.bytes_per_expert + 1, 0),
            ),
            self.EXIT_LABEL,
            "Reject arguments outside this exact paired grouped key.",
        )

    def _emit_route_load_and_guard(self, asm: Assembly) -> None:
        route = self.physical.scalar
        asm.inst(f"s_mov_b32 s{route.gemm_index}, s3")
        if self.state.kernel_spec.route_ownership.is_row_tasks:
            emit_row_task_load_and_guard(
                asm,
                task_index=route.gemm_index,
                offset_reg=route.tile_end,
                task_count=route.task_count,
                task_experts=route.task_experts,
                task_row_starts=route.task_row_starts,
                task_row_ends=route.task_row_ends,
                expert=route.expert,
                row_begin=route.row_begin,
                row_end=route.row_end,
                num_experts=route.num_experts,
                rows_reg=route.rows,
                expected_rows=self.state.ordinary.contract.problem_size.m,
                route_rows=route.route_rows,
                route_output_bytes=route.route_output_bytes,
                row_stride_bytes=self.state.contract.out_features * 2,
                exit_label=self.EXIT_LABEL,
                load_comment="Load one bounded device-built paired row task.",
            )
            return
        emit_serial_route_load_and_guard(
            asm,
            gemm_index=route.gemm_index,
            offset_reg=route.tile_end,
            expert_indices=route.expert_indices,
            expert_offsets=route.expert_offsets,
            expert=route.expert,
            row_begin=route.row_begin,
            row_end=route.row_end,
            num_experts=route.num_experts,
            rows_reg=route.rows,
            route_rows=route.route_rows,
            route_output_bytes=route.route_output_bytes,
            row_stride_bytes=self.state.contract.out_features * 2,
            label_prefix=".LGroupedBackwardPair",
            exit_label=self.EXIT_LABEL,
            load_comment="Load cumulative row bounds and the shared physical expert.",
        )

    def _emit_pointer_rebase(self, asm: Assembly) -> None:
        r = self.compute.registers
        route = self.physical.scalar
        emit_grouped_pointer_rebase(
            asm,
            expert=route.expert,
            bytes_per_expert=route.bytes_per_expert,
            row_begin=route.row_begin,
            temporary_lo=route.pointer_temporary,
            temporary_hi=route.pointer_temporary + 1,
            weight_pointers=(r.kernarg + 2, route.second_packed_weight),
            row_rebased_groups=(
                (
                    self.state.contract.out_features * 2,
                    (r.kernarg, route.second_grad_output),
                ),
                (self.state.contract.in_features * 2, (r.kernarg + 4,)),
            ),
            weight_comment="Rebase both packed banks with one full u64 expert stride.",
            row_comment="Rebase both gradients and the shared destination by route start.",
        )

    def _emit_srd_setup(self, asm: Assembly) -> None:
        r = self.compute.registers
        route = self.physical.scalar
        asm.comment(
            "Populate gfx11 MUBUF SRDs for hardware OOB clamping on both A banks and C."
        )
        emit_srd_setup(
            asm,
            route.grad_output_srd,
            r.kernarg,
            f"s{route.route_output_bytes}",
        )
        emit_srd_setup(
            asm,
            route.second_grad_output_srd,
            route.second_grad_output,
            f"s{route.route_output_bytes}",
        )
        emit_scale_sgpr_u32(
            asm,
            route.grad_input_srd + 2,
            self.state.contract.in_features * 2,
            route.route_rows,
        )
        emit_srd_setup(
            asm,
            route.grad_input_srd,
            r.kernarg + 4,
            f"s{route.grad_input_srd + 2}",
        )
