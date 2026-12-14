"""Routed ownership around the reusable ordinary MMQ backward arithmetic."""

from dataclasses import dataclass

from tools.abi import GROUPED_BWD_ABI, GROUPED_BWD_ROW_TASK_ABI
from tools.work_group_mapping import mapped_route_stride, work_group_mapping_shift

from .grouped_mmq_bwd_physical import (
    GroupedBackwardPhysicalPlan,
    GroupedBackwardScalarPlan,
)
from .grouped_mmq_bwd_spec import (
    DerivedGroupedBackwardState,
    GroupedBackwardEmptyTilePolicy,
)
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
    emit_buffer_load,
    emit_flatten_workitem_xy,
    emit_kernel_trailer,
    emit_scale_sgpr_u32,
    emit_srd_setup,
)
from .mmq_bwd_lowering import BackwardTileComputeEmitter
from .mmq_bwd_lowering_quant import BackwardTileAccess
from .mmq_bwd_physical import BackwardRegisterPlan
from .schema import require


@dataclass(frozen=True)
class GroupedBackwardTileAccess:
    """Hardware-OOB MUBUF SRD access for bounded grouped backward tiles."""

    route: GroupedBackwardScalarPlan
    a_srd_sgpr: int | None = None

    def activation_row_stride_bytes(self, contiguous_stride: int) -> int:
        return contiguous_stride

    def output_row_stride_bytes(self, contiguous_stride: int) -> int:
        return contiguous_stride

    def input_srd_sgpr(self) -> int:
        return (
            self.route.grad_output_srd if self.a_srd_sgpr is None else self.a_srd_sgpr
        )

    def output_srd_sgpr(self) -> int | None:
        return self.route.grad_input_srd

    def emit_a_global_loads(
        self,
        asm: Assembly,
        registers: BackwardRegisterPlan,
        valu_a: int,
        address: int,
        *,
        address_pair: bool,
    ) -> None:
        del registers
        require(not address_pair, "failed requirement: not address_pair")
        srd = self.input_srd_sgpr()
        emit_buffer_load(
            asm,
            "buffer_load_b128",
            f"v[{valu_a}:{valu_a + 3}]",
            address,
            srd,
            0,
            offset=0,
            offen=True,
        )
        emit_buffer_load(
            asm,
            "buffer_load_b128",
            f"v[{valu_a + 4}:{valu_a + 7}]",
            address,
            srd,
            0,
            offset=16,
            offen=True,
        )


class GroupedBackwardTileComputeEmitter(BackwardTileComputeEmitter):
    """Add route-tail consumer guards around the reusable compute body."""

    def __init__(
        self,
        state,
        physical,
        *,
        access: BackwardTileAccess,
        route: GroupedBackwardScalarPlan,
        enabled: bool,
        label_suffix: str = "",
        clause_batch_store: bool = False,
    ) -> None:
        super().__init__(
            state,
            physical,
            access=access,
            label_suffix=label_suffix,
            clause_batch_store=clause_batch_store,
        )
        self.route = route
        self.enabled = enabled
        self._consumer_label_index = 0
        self._in_inactive_wave_decode = False

    @property
    def _active_m_tiles(self) -> int:
        # gemm_index is dead after the route prologue and N-coordinate handoff.
        return self.route.gemm_index

    def _consumer_label(self, stem: str) -> str:
        index = self._consumer_label_index
        self._consumer_label_index += 1
        return self._label(f"GroupedBackward{stem}{index}")

    def emit_tile(self, asm: Assembly) -> None:
        if not self.enabled:
            super().emit_tile(asm)
            return
        r = self.registers
        geometry = self.state.spec.geometry
        m_tiles = geometry.matrix_instruction[5]
        m_per_wave = 16 * m_tiles
        active = self._active_m_tiles
        scratch = self.route.tile_end

        asm.comment("Count active 16-row M consumers for this wave and route tile.")
        asm.inst(f"v_lshrrev_b32 v{r.temporary}, 5, v{r.serial}")
        asm.inst(f"v_readfirstlane_b32 s{active}, v{r.temporary}")
        emit_scale_sgpr_u32(asm, active, m_per_wave, active)
        emit_scale_sgpr_u32(asm, scratch, geometry.macro_tile0, 2)
        asm.inst(f"s_add_u32 s{active}, s{active}, s{scratch}")
        asm.inst(f"s_sub_u32 s{scratch}, s{self.route.route_rows}, s{active}")
        asm.inst(f"s_cmp_ge_u32 s{active}, s{self.route.route_rows}")
        asm.inst(f"s_cselect_b32 s{active}, 0, s{scratch}")
        asm.inst(f"s_add_u32 s{active}, s{active}, 15")
        asm.inst(f"s_lshr_b32 s{active}, s{active}, 4")
        asm.inst(f"s_cmp_gt_u32 s{active}, {m_tiles}")
        asm.inst(f"s_cselect_b32 s{active}, {m_tiles}, s{active}")
        super().emit_tile(asm)

    def _emit_active_vmem_wait(
        self,
        asm: Assembly,
        *,
        active_vmcnt: int,
        inactive_vmcnt: int,
    ) -> None:
        if not self.enabled or active_vmcnt == inactive_vmcnt:
            asm.inst(f"s_waitcnt vmcnt({active_vmcnt})")
            return
        inactive = self._consumer_label(f"VmemWaitInactive{active_vmcnt}")
        done = self._consumer_label(f"VmemWaitDone{active_vmcnt}")
        asm.inst(f"s_cmp_eq_u32 s{self._active_m_tiles}, 0")
        asm.inst(f"s_cbranch_scc1 {inactive}")
        asm.inst(f"s_waitcnt vmcnt({active_vmcnt})")
        asm.inst(f"s_branch {done}")
        asm.label(inactive)
        asm.inst(f"s_waitcnt vmcnt({inactive_vmcnt})")
        asm.label(done)

    def _emit_first_a_global_reads(self, asm: Assembly) -> None:
        if not self.enabled:
            super()._emit_first_a_global_reads(asm)
            return
        done = self._consumer_label("InactiveFirstA")
        asm.inst(f"s_cmp_eq_u32 s{self._active_m_tiles}, 0")
        asm.inst(f"s_cbranch_scc1 {done}")
        super()._emit_first_a_global_reads(asm)
        asm.label(done)

    def _emit_next_a_half(self, asm: Assembly, k_half: int) -> None:
        if self._in_inactive_wave_decode:
            return
        super()._emit_next_a_half(asm, k_half)

    def _emit_wmma(self, asm: Assembly, **kwargs) -> None:
        if not self.enabled:
            super()._emit_wmma(asm, **kwargs)
            return
        after_pair = kwargs.get("after_pair")
        if after_pair is None:
            done = self._consumer_label("InactiveWave")
            asm.inst(f"s_cmp_eq_u32 s{self._active_m_tiles}, 0")
            asm.inst(f"s_cbranch_scc1 {done}")
            super()._emit_wmma(asm, **kwargs)
            asm.label(done)
            return
        # Double-buffered B decode runs inside after_pair across all waves.
        # Inactive waves skip WMMA/A loads but must still execute after_pair.
        # Decode pass 1 labels the re-emission apart from the primary schedule.
        inactive = self._consumer_label("InactiveWaveDecode")
        done = self._consumer_label("InactiveWave")
        asm.inst(f"s_cmp_eq_u32 s{self._active_m_tiles}, 0")
        asm.inst(f"s_cbranch_scc1 {inactive}")
        super()._emit_wmma(asm, **kwargs)
        asm.inst(f"s_branch {done}")
        asm.label(inactive)
        geometry = self.state.spec.geometry
        n_tiles = geometry.matrix_instruction[6]
        self._in_inactive_wave_decode = True
        try:
            for k_tile in range(0, geometry.depth_u, 16):
                for n_tile in range(0, n_tiles, 2):
                    after_pair(k_tile, n_tile, 1)
        finally:
            self._in_inactive_wave_decode = False
        asm.label(done)

    def _emit_wmma_instruction(
        self,
        asm: Assembly,
        m_tile: int,
        n_tile: int,
        valu_a: int,
        valu_b: int,
    ) -> None:
        if not self.enabled:
            super()._emit_wmma_instruction(asm, m_tile, n_tile, valu_a, valu_b)
            return
        if m_tile == 0:
            super()._emit_wmma_instruction(asm, m_tile, n_tile, valu_a, valu_b)
            return
        done = self._consumer_label(f"InactiveM{m_tile}")
        asm.inst(f"s_cmp_le_u32 s{self._active_m_tiles}, {m_tile}")
        asm.inst(f"s_cbranch_scc1 {done}")
        super()._emit_wmma_instruction(asm, m_tile, n_tile, valu_a, valu_b)
        asm.label(done)

    def _emit_store(self, asm: Assembly) -> None:
        if not self.enabled:
            super()._emit_store(asm)
            return
        done = self._consumer_label("InactiveStoreWave")
        asm.inst(f"s_cmp_eq_u32 s{self._active_m_tiles}, 0")
        asm.inst(f"s_cbranch_scc1 {done}")
        super()._emit_store(asm)
        asm.label(done)


class GroupedBackwardKernelLowering:
    """Emit routed packed backward with typed aggregate-row tails."""

    EXIT_LABEL = ".LGroupedBackwardExit"

    def __init__(
        self,
        kernel_name: str,
        state: DerivedGroupedBackwardState,
        physical: GroupedBackwardPhysicalPlan,
    ) -> None:
        self.kernel_name = kernel_name
        self.state = state
        self.physical = physical
        access = GroupedBackwardTileAccess(physical.route)
        suppress_empty_m = (
            state.spec.ownership.empty_tile_policy
            is GroupedBackwardEmptyTilePolicy.Suppress
        )
        self.primary = GroupedBackwardTileComputeEmitter(
            state.primary,
            physical.primary,
            access=access,
            route=physical.route,
            enabled=suppress_empty_m,
        )
        self.secondary = (
            GroupedBackwardTileComputeEmitter(
                state.secondary,
                physical.secondary,
                access=access,
                route=physical.route,
                enabled=suppress_empty_m,
                label_suffix="Tail",
            )
            if state.secondary is not None and physical.secondary is not None
            else None
        )

    def body(self) -> str:
        asm = Assembly()
        r = self.primary.registers
        route = self.physical.route

        emit_flatten_workitem_xy(asm, r.serial, r.temporary)

        self._emit_kernarg_loads(asm)
        self._emit_exact_shape_guard(asm)
        self._emit_route_load_and_guard(asm)
        self._emit_pointer_rebase(asm)
        self._emit_srd_setup(asm)
        self.primary.emit_quant_constants(asm)

        split_factor = self.state.spec.ownership.split_factor
        mapping = self.state.spec.compute.geometry.work_group_mapping
        effective_split = mapped_route_stride(split_factor, mapping)
        if mapping > 1:
            mapping_shift = work_group_mapping_shift(mapping)
            asm.comment("Decode WGM-packed grid X into N and an M-task lane.")
            asm.inst(f"s_and_b32 s{r.input_half}, s2, {mapping - 1}")
            asm.inst(f"s_lshr_b32 s2, s2, {mapping_shift}")
        asm.comment("Map grid X to N and walk this grid-Y route in M tiles.")
        asm.inst(f"s_mov_b32 s{route.gemm_index}, s3")
        asm.inst("s_mov_b32 s3, s2")
        if mapping > 1:
            if split_factor > 1:
                asm.inst(f"s_mul_i32 s{route.tile_end}, s4, {mapping}")
                asm.inst(
                    f"s_add_u32 s{r.input_half}, s{route.tile_end}, s{r.input_half}"
                )
            asm.inst(f"s_mov_b32 s2, s{r.input_half}")
        else:
            asm.inst("s_mov_b32 s2, s4" if split_factor > 1 else "s_mov_b32 s2, 0")
        n_tiles = (
            self.state.contract.problem_size.k
            // self.state.spec.compute.geometry.macro_tile1
        )
        asm.inst(f"s_cmp_ge_u32 s3, {n_tiles}")
        asm.inst(f"s_cbranch_scc1 {self.EXIT_LABEL}")
        if effective_split > 1:
            asm.inst(
                f"s_mul_i32 s{route.tile_end}, s2, "
                f"{self.state.spec.compute.geometry.macro_tile0}"
            )
            asm.inst(f"s_cmp_ge_u32 s{route.tile_end}, s{route.route_rows}")
            asm.inst(f"s_cbranch_scc1 {self.EXIT_LABEL}")

        self.primary.emit_quant_codebook_stage(asm)

        if self.state.spec.ownership.is_row_tasks:
            self.primary.emit_static_coordinates(asm)
            self.primary.emit_tile(asm)
        elif self.secondary is None:
            self.primary.emit_static_coordinates(asm)
            self._emit_main_route_tiles(asm, effective_split)
        else:
            tail_label = f".LGroupedBackwardTail{self.state.spec.row_tail.tile_rows}"
            done_label = ".LGroupedBackwardTailDone"
            asm.inst(
                f"s_cmp_le_u32 s{route.route_rows}, "
                f"{self.state.spec.row_tail.threshold_rows}"
            )
            asm.inst(f"s_cbranch_scc1 {tail_label}")
            self.primary.emit_static_coordinates(asm)
            self._emit_main_route_tiles(asm, effective_split)
            asm.inst(f"s_branch {done_label}")
            asm.label(tail_label)
            asm.inst(f"v_mov_b32 v{self.secondary.registers.serial}, v{r.serial}")
            self.secondary.emit_static_coordinates(asm)
            self.secondary.emit_tile(asm)
            asm.label(done_label)

        asm.label(self.EXIT_LABEL)
        emit_kernel_trailer(asm, self.kernel_name)
        return asm.text()

    def emission(self) -> LoweringResult:
        return LoweringResult(self.body(), self.primary.trailing_sections())

    def _emit_main_route_tiles(self, asm: Assembly, split_factor: int) -> None:
        route = self.physical.route
        asm.label(".LGroupedBackwardRowTile")
        self.primary.emit_tile(asm)
        asm.inst(f"s_add_u32 s2, s2, {split_factor}")
        asm.inst(
            f"s_mul_i32 s{route.tile_end}, s2, "
            f"{self.state.spec.compute.geometry.macro_tile0}"
        )
        asm.inst(f"s_cmp_lt_u32 s{route.tile_end}, s{route.route_rows}")
        if self.primary.needs_inter_tile_lds_barrier:
            asm.inst("s_cbranch_scc0 .LGroupedBackwardRowTileDone")
            asm.comment(
                "Retire the previous tile's LDS readers before the next tile "
                "restages decoded banks."
            )
            asm.inst("s_waitcnt lgkmcnt(0)")
            asm.inst("s_barrier")
            asm.inst("s_branch .LGroupedBackwardRowTile")
            asm.label(".LGroupedBackwardRowTileDone")
        else:
            asm.inst("s_cbranch_scc1 .LGroupedBackwardRowTile")

    def _emit_kernarg_loads(self, asm: Assembly) -> None:
        r = self.primary.registers
        route = self.physical.route
        if self.state.spec.ownership.is_row_tasks:
            abi = GROUPED_BWD_ROW_TASK_ABI
            emit_grouped_backward_kernarg_loads(
                asm,
                abi=abi,
                comment=f"Load the device row-task {abi.segment_size}-byte grouped backward ABI.",
                base_kernarg=r.kernarg,
                pointer_pairs=(
                    (route.task_count, "task_count"),
                    (route.task_experts, "task_experts"),
                    (route.task_row_starts, "task_row_starts"),
                    (route.task_row_ends, "task_row_ends"),
                ),
                scalar_dwords=(),
                bytes_per_expert=route.bytes_per_expert,
            )
            return
        abi = GROUPED_BWD_ABI
        emit_grouped_backward_kernarg_loads(
            asm,
            abi=abi,
            comment=f"Load the routed {abi.segment_size}-byte grouped backward ABI.",
            base_kernarg=r.kernarg,
            pointer_pairs=(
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
        route = self.physical.route
        contract = self.state.contract
        bytes_per_expert = (
            contract.problem_size.n
            * (contract.problem_size.k // contract.quant_format.block_values)
            * contract.quant_format.block_bytes
        )
        if self.state.spec.ownership.is_row_tasks:
            emit_exact_shape_guard(
                asm,
                (
                    (route.bytes_per_expert, bytes_per_expert),
                    (route.bytes_per_expert + 1, 0),
                ),
                self.EXIT_LABEL,
                "Reject row-task launch arguments outside this exact grouped key.",
            )
            return
        emit_exact_shape_guard(
            asm,
            (
                (route.rows, contract.problem_size.m),
                (route.bytes_per_expert, bytes_per_expert),
                (route.bytes_per_expert + 1, 0),
            ),
            self.EXIT_LABEL,
            "Reject launch arguments outside this exact grouped key.",
        )

    def _emit_route_load_and_guard(self, asm: Assembly) -> None:
        route = self.physical.route
        asm.inst(f"s_mov_b32 s{route.gemm_index}, s3")
        if self.state.spec.ownership.is_row_tasks:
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
                expected_rows=self.state.contract.problem_size.m,
                route_rows=route.route_rows,
                route_output_bytes=route.route_output_bytes,
                row_stride_bytes=self.state.contract.problem_size.n * 2,
                exit_label=self.EXIT_LABEL,
                load_comment="Load one bounded device-built row task.",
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
            row_stride_bytes=self.state.contract.problem_size.n * 2,
            label_prefix=".LGroupedBackward",
            exit_label=self.EXIT_LABEL,
            load_comment="Load cumulative row bounds and the selected physical expert.",
        )

    def _emit_pointer_rebase(self, asm: Assembly) -> None:
        r = self.primary.registers
        route = self.physical.route
        emit_grouped_pointer_rebase(
            asm,
            expert=route.expert,
            bytes_per_expert=route.bytes_per_expert,
            row_begin=route.row_begin,
            temporary_lo=route.pointer_temporary,
            temporary_hi=route.pointer_temporary + 1,
            weight_pointers=(r.kernarg + 2,),
            row_rebased_groups=(
                (self.state.contract.problem_size.n * 2, (r.kernarg,)),
                (self.state.contract.problem_size.k * 2, (r.kernarg + 4,)),
            ),
            weight_comment="Rebase the packed bank with the full u64 expert stride.",
        )

    def _emit_srd_setup(self, asm: Assembly) -> None:
        r = self.primary.registers
        route = self.physical.route
        asm.comment("Populate gfx11 MUBUF SRDs for hardware OOB clamping on A and C.")
        emit_srd_setup(
            asm,
            route.grad_output_srd,
            r.kernarg,
            f"s{route.route_output_bytes}",
        )
        emit_scale_sgpr_u32(
            asm,
            route.grad_input_srd + 2,
            self.state.contract.problem_size.k * 2,
            route.route_rows,
        )
        emit_srd_setup(
            asm,
            route.grad_input_srd,
            r.kernarg + 4,
            f"s{route.grad_input_srd + 2}",
        )
