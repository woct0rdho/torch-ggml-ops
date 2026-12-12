"""Grouped row-tiled decoded-weight LDS lowering for Q4_K forward."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, cast

from .grouped_mmq_fwd_lowering_row_dispatch import (
    GroupedRowDispatchLabels,
    GroupedRowTileDispatchEmitter,
)
from .grouped_mmq_fwd_model import GroupedWeightStaging
from .grouped_mmq_fwd_physical import GroupedDecodedPhysicalPlan
from .grouped_mmq_fwd_spec import GroupedForwardLoweringContext
from .grouped_route import GroupedRouteEmitter
from .kernel_writer_assembly import (
    Assembly,
    LoweringResult,
    emit_bf16_rne,
    emit_bf16_rne_batch,
    emit_kernel_trailer,
)
from .mmq_fwd_lowering_decoded_stage import (
    DecodedWeightLdsStageEmitter,
    DecodedWeightLdsStageInputs,
    emit_decoded_bf16_tile_store,
)
from .mmq_fwd_spec import (
    ForwardDataMovementPolicy,
    ForwardDecodeProducerPlan,
    ForwardPipelinePolicy,
)
from .schema import require


@dataclass(frozen=True)
class GroupedDecodedWeightLdsLowering:
    """Emit routed decoded arithmetic under grouped row ownership."""

    context: GroupedForwardLoweringContext

    WEIGHT_STAGING: ClassVar[GroupedWeightStaging] = (
        GroupedWeightStaging.GroupedDecodedWeightLds
    )

    def _physical_plan(self) -> GroupedDecodedPhysicalPlan:
        return cast(GroupedDecodedPhysicalPlan, self.context.state.physical_plan)

    def _row_tile_count(self) -> int:
        return self.context.state.kernel_spec.row_dispatch.body_row_tiles[0]

    def _row_dispatch(self) -> GroupedRowTileDispatchEmitter:
        physical = self._physical_plan()
        return GroupedRowTileDispatchEmitter(
            self.context.state.kernel_spec.row_dispatch,
            physical.scalar_registers.row_tile_rows,
        )

    def emission(self) -> LoweringResult:
        return LoweringResult(self.body())

    def body(self) -> str:
        require(
            self.context.state.kernel_spec.weight_staging is self.WEIGHT_STAGING,
            "failed requirement: self.context.state.kernel_spec.weight_staging is self.WEIGHT_STAGING",
        )
        return self._body_grouped()

    def _body_grouped(self) -> str:
        state = self.context.state
        physical = self._physical_plan()
        registers = physical.registers
        scalar = physical.scalar_registers
        layout = physical.layout
        stage_emitter = DecodedWeightLdsStageEmitter(
            DecodedWeightLdsStageInputs(
                quant_type=state.contract.quant_type,
                packed_weight_row_bytes=state.packed_weight_row_bytes,
                semantics=state.semantics,
                wmma_clamp=state.contract.wmma_clamp,
                layout=layout,
                registers=registers,
                scalar_registers=scalar,
                allocated_row_tiles=self._row_tile_count(),
                pipeline=ForwardPipelinePolicy.canonical(),
                data_movement=ForwardDataMovementPolicy.canonical(),
                producer_plan=ForwardDecodeProducerPlan.canonical(),
            )
        )

        return self._emit_decoded_grouped_body(
            tile_comment="Map four waves to one 128-row by 64-column grouped tile.",
            label_prefix=".LGroupedQ4KDecoded",
            emit_decode_and_metadata=stage_emitter.emit_weight_decode_stage,
            emit_compute_half=lambda asm, half: self._emit_grouped_mma_dispatch(
                asm, stage_emitter, group_base=4 * half
            ),
            pre_block_loop=stage_emitter.emit_metadata_lds_address_setup,
        )

    def _emit_decoded_grouped_body(
        self,
        *,
        tile_comment: str,
        label_prefix: str,
        emit_decode_and_metadata: Callable[[Assembly], None],
        emit_compute_half: Callable[[Assembly, int], None],
        post_prologue: Callable[[Assembly], None] | None = None,
        pre_block_loop: Callable[[Assembly], None] | None = None,
        pair_zero_source: bool = False,
        extra_exit_label: str | None = None,
    ) -> str:
        state = self.context.state
        physical = self._physical_plan()
        registers = physical.registers
        scalar = physical.scalar_registers
        layout = physical.layout
        activation_metadata = layout.activation_metadata
        asm = Assembly()
        name = self.context.kernel_name
        zero_accumulator = registers.zero_accumulator.first_register
        sum_base = registers.sums.first_register
        temporary = registers.temporary.first_register
        activation_plane_address = registers.activation_plane_address.first_register
        output_column = registers.output_column.first_register
        wave_column_base = registers.wave_column_base.first_register
        wave = registers.wave.first_register
        activation_base = registers.activation_base.first_register
        lane = registers.lane.first_register
        serial = registers.serial.first_register
        activation_lds_base = scalar.activation_lds_base.first_register
        activation_plane_end = scalar.activation_plane_end.first_register
        loop_counter = scalar.loop_counter.first_register
        packed_block_offset = scalar.packed_block_offset.first_register

        GroupedRouteEmitter(scalar, state.route).emit(asm)
        asm.inst(
            f"s_mul_i32 s{scalar.activation_plane_stride.first_register}, "
            f"s{scalar.nrows_activation.first_register}, "
            f"{state.contract.activation_block_bytes}"
        )
        asm.inst(
            f"s_mov_b32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_begin.first_register}"
        )
        asm.inst(f"s_mov_b32 s{activation_lds_base}, {layout.activation_base}")

        asm.comment(tile_comment)
        asm.inst(f"v_mov_b32 v{serial}, v0")
        asm.inst(f"v_and_b32 v{lane}, 15, v{serial}")
        asm.inst(f"v_lshrrev_b32 v{wave}, 5, v{serial}")
        asm.inst(f"v_lshlrev_b32 v{wave_column_base}, 4, v{wave}")
        asm.inst(
            f"v_lshlrev_b32 v{temporary}, 6, s{scalar.workgroup_tile.first_register}"
        )
        asm.inst(f"v_add_nc_u32 v{wave_column_base}, v{temporary}, v{wave_column_base}")
        asm.inst(f"v_lshlrev_b32 v{output_column}, 4, v{wave}")
        asm.inst(f"v_add_nc_u32 v{output_column}, v{lane}, v{output_column}")
        asm.inst(
            f"v_mul_lo_u32 v{output_column}, {layout.weight_row_stride}, "
            f"v{output_column}"
        )
        asm.inst(
            f"v_add_nc_u32 v{output_column}, {layout.weight_data_base}, "
            f"v{output_column}"
        )
        asm.inst(f"v_readfirstlane_b32 s{scalar.wave.first_register}, v{wave}")
        asm.inst(
            f"v_mad_u32_u24 v{activation_base}, {activation_metadata.block_bytes}, "
            f"v{lane}, s{activation_lds_base}"
        )
        if post_prologue is not None:
            post_prologue(asm)

        row_loop = f"{label_prefix}RowLoop"
        block_loop = f"{label_prefix}BlockLoop"
        asm.label(row_loop)
        asm.inst(
            f"v_mul_lo_u32 v{activation_plane_address}, "
            f"{activation_metadata.block_bytes}, s{scalar.row_start.first_register}"
        )
        asm.inst(
            f"s_mul_i32 s{activation_plane_end}, "
            f"s{scalar.row_end.first_register}, {activation_metadata.block_bytes}"
        )
        asm.inst(
            f"s_sub_u32 s{scalar.row_tile_rows.first_register}, "
            f"s{scalar.row_end.first_register}, s{scalar.row_start.first_register}"
        )
        for register in range(zero_accumulator, zero_accumulator + 8):
            asm.inst(f"v_mov_b32 v{register}, 0")
        for offset in range(8 * self._row_tile_count()):
            source = zero_accumulator + (offset % 2 if pair_zero_source else 0)
            asm.inst(f"v_mov_b32 v{sum_base + offset}, v{source}")
        asm.inst(f"s_mov_b32 s{loop_counter}, 0")
        asm.inst(f"s_mov_b32 s{packed_block_offset}, 0")
        if pre_block_loop is not None:
            pre_block_loop(asm)

        asm.label(block_loop)
        emit_decode_and_metadata(asm)
        for half in (0, 1):
            self._emit_grouped_activation_stage_dispatch(asm, stage=half)
            emit_compute_half(asm, half)
            asm.inst("s_barrier")
        asm.inst(
            f"s_add_u32 s{packed_block_offset}, s{packed_block_offset}, "
            f"{state.contract.packed_weight_block_bytes}"
        )
        asm.inst(f"s_add_u32 s{loop_counter}, s{loop_counter}, 1")
        asm.inst(f"s_cmp_lt_u32 s{loop_counter}, {state.blocks_per_weight_row}")
        asm.inst(f"s_cbranch_scc1 {block_loop}")

        self._emit_grouped_epilogue_dispatch(asm)
        asm.inst(
            f"s_add_u32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_start.first_register}, "
            f"{state.kernel_spec.geometry.macro_tile[0]}"
        )
        asm.inst(
            f"s_cmp_lt_u32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_end.first_register}"
        )
        asm.inst(f"s_cbranch_scc1 {row_loop}")
        asm.label(".LGroupedQ4KExit")
        if extra_exit_label is not None:
            asm.label(extra_exit_label)
        emit_kernel_trailer(asm, name)
        return asm.text()

    def _emit_grouped_activation_stage_dispatch(
        self, asm: Assembly, *, stage: int
    ) -> None:
        policy = self.context.state.kernel_spec.row_dispatch

        def emit_body(target: Assembly, row_tile_rows: int, label_suffix: str) -> None:
            self._emit_grouped_activation_stage(
                target,
                stage=stage,
                row_tile_rows=row_tile_rows,
                label_suffix=label_suffix,
            )

        self._row_dispatch().emit(
            asm,
            GroupedRowDispatchLabels.activation(policy, stage),
            emit_body,
            self._emit_grouped_activation_stage_finalize,
        )

    def _emit_grouped_mma_dispatch(
        self,
        asm: Assembly,
        stage_emitter: DecodedWeightLdsStageEmitter,
        *,
        group_base: int,
    ) -> None:
        policy = self.context.state.kernel_spec.row_dispatch

        def emit_body(target: Assembly, row_tile_rows: int, label_suffix: str) -> None:
            stage_emitter.emit_i8_mma_group_loop(
                target,
                group_base=group_base,
                row_tiles=row_tile_rows // 16,
                label_suffix=label_suffix,
            )

        self._row_dispatch().emit(
            asm,
            GroupedRowDispatchLabels.decoded_mma(policy, group_base),
            emit_body,
        )

    def _emit_grouped_epilogue_dispatch(self, asm: Assembly) -> None:
        policy = self.context.state.kernel_spec.row_dispatch

        def emit_body(target: Assembly, row_tile_rows: int, label_suffix: str) -> None:
            del label_suffix
            self._emit_grouped_bf16_epilogue(target, row_tiles=row_tile_rows // 16)

        self._row_dispatch().emit(
            asm,
            GroupedRowDispatchLabels.epilogue(policy),
            emit_body,
        )

    def _emit_grouped_activation_stage(
        self,
        asm: Assembly,
        *,
        stage: int,
        row_tile_rows: int,
        label_suffix: str,
    ) -> None:
        physical = self._physical_plan()
        registers = physical.registers
        scalar = physical.scalar_registers
        layout = physical.layout
        activation_plane_address = registers.activation_plane_address.first_register
        temporary = registers.temporary.first_register
        auxiliary = registers.auxiliary.first_register
        staging_base = registers.staged_payload.first_register
        lane_stride = layout.activation_lane_stride
        stage_plan = physical.activation_staging.stage(row_tile_rows)
        stage_dwords = stage_plan.stage_dwords
        force_mask = stage_plan.requires_bounds_mask
        full_label = f".LGroupedQ4KActivationFull{stage}{label_suffix}"
        done_label = f".LGroupedQ4KActivationLoaded{stage}{label_suffix}"

        row_tile_end = scalar.row_tile_end.first_register
        activation_plane_end = scalar.activation_plane_end.first_register
        exec_mask = scalar.exec_mask.first_register
        asm.comment("Stage one full or masked aggregate-row Q8_1 plane.")
        if not force_mask:
            asm.inst(
                f"s_add_u32 s{row_tile_end}, s{scalar.row_start.first_register}, "
                f"{row_tile_rows}"
            )
            asm.inst(f"s_cmp_le_u32 s{row_tile_end}, s{scalar.row_end.first_register}")
            asm.inst(f"s_cbranch_scc1 {full_label}")

        for item in range(stage_dwords):
            asm.inst(f"v_mov_b32 v{staging_base + item}, 0")
        lds_address = registers.lds_address.first_register
        serial = registers.serial.first_register
        asm.inst(f"v_lshlrev_b32 v{lds_address}, 2, v{serial}")
        asm.inst(
            f"v_add_nc_u32 v{lds_address}, v{lds_address}, v{activation_plane_address}"
        )
        asm.inst(
            f"v_sub_co_u32 v{temporary}, vcc_lo, "
            f"s{activation_plane_end}, v{lds_address}"
        )
        asm.inst(f"v_cndmask_b32_e64 v{temporary}, v{temporary}, 0, vcc_lo")
        for chunk in range((stage_dwords + 7) // 8):
            chunk_start = 8 * chunk
            chunk_count = min(8, stage_dwords - chunk_start)
            for item in range(chunk_count):
                register = staging_base + chunk_start + item
                offset = 8 * lane_stride * chunk + lane_stride * item
                asm.inst(f"v_cmp_lt_u32_e32 vcc_lo, {offset}, v{temporary}")
                asm.inst(f"s_and_saveexec_b32 s{exec_mask}, vcc_lo")
                asm.inst(f"v_add_nc_u32 v{auxiliary}, {offset}, v{lds_address}")
                asm.inst(
                    f"global_load_b32 v{register}, v{auxiliary}, "
                    f"s[{scalar.activations.first_register}:"
                    f"{scalar.activations.first_register + 1}]"
                )
                asm.inst(f"s_mov_b32 exec_lo, s{exec_mask}")
        asm.inst("s_waitcnt vmcnt(0)")
        self._emit_activation_lds_writes(
            asm, pipelined=False, row_tile_rows=row_tile_rows
        )
        if not force_mask:
            asm.inst(f"s_branch {done_label}")
            asm.label(full_label)
            n_b128 = stage_dwords // 4
            rem_dwords = stage_dwords % 4
            total_loads = n_b128 + (1 if rem_dwords else 0)
            act_sgpr = scalar.activations.first_register
            asm.inst(f"v_lshlrev_b32 v{lds_address}, 4, v{serial}")
            asm.inst(
                f"v_add_nc_u32 v{auxiliary}, v{lds_address}, v{activation_plane_address}"
            )
            for chunk in range((n_b128 + 1) // 2):
                chunk_start = 2 * chunk
                chunk_count = min(2, n_b128 - chunk_start)
                base_reg = auxiliary
                if chunk:
                    asm.inst(f"v_add_nc_u32 v{temporary}, {4096 * chunk}, v{auxiliary}")
                    base_reg = temporary
                for item in range(chunk_count):
                    reg = staging_base + 4 * (chunk_start + item)
                    offset = f" offset:{2048 * item}" if item else ""
                    asm.inst(
                        f"global_load_b128 v[{reg}:{reg + 3}], v{base_reg}, "
                        f"s[{act_sgpr}:{act_sgpr + 1}]{offset}"
                    )
            if rem_dwords == 2:
                asm.inst(f"v_lshlrev_b32 v{auxiliary}, 3, v{serial}")
                asm.inst(
                    f"v_add_nc_u32 v{temporary}, {2048 * n_b128}, "
                    f"v{activation_plane_address}"
                )
                asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary}, v{auxiliary}")
                reg = staging_base + 4 * n_b128
                asm.inst(
                    f"global_load_b64 v[{reg}:{reg + 1}], v{temporary}, "
                    f"s[{act_sgpr}:{act_sgpr + 1}]"
                )
            elif rem_dwords == 1:
                asm.inst(f"v_lshlrev_b32 v{auxiliary}, 2, v{serial}")
                asm.inst(
                    f"v_add_nc_u32 v{temporary}, {2048 * n_b128}, "
                    f"v{activation_plane_address}"
                )
                asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary}, v{auxiliary}")
                reg = staging_base + 4 * n_b128
                asm.inst(
                    f"global_load_b32 v{reg}, v{temporary}, "
                    f"s[{act_sgpr}:{act_sgpr + 1}]"
                )
            if layout.activation_base:
                asm.inst(
                    f"v_add_nc_u32 v{lds_address}, {layout.activation_base}, "
                    f"v{lds_address}"
                )
            for item in range(n_b128):
                asm.inst(f"s_waitcnt vmcnt({total_loads - 1 - item})")
                reg = staging_base + 4 * item
                offset = f" offset:{2048 * item}" if item else ""
                asm.inst(f"ds_write_b128 v{lds_address}, v[{reg}:{reg + 3}]{offset}")
            if rem_dwords == 2:
                asm.inst("s_waitcnt vmcnt(0)")
                if layout.activation_base:
                    asm.inst(
                        f"v_add_nc_u32 v{auxiliary}, {layout.activation_base}, "
                        f"v{auxiliary}"
                    )
                reg = staging_base + 4 * n_b128
                asm.inst(
                    f"ds_write_b64 v{auxiliary}, v[{reg}:{reg + 1}] "
                    f"offset:{2048 * n_b128}"
                )
            elif rem_dwords == 1:
                asm.inst("s_waitcnt vmcnt(0)")
                if layout.activation_base:
                    asm.inst(
                        f"v_add_nc_u32 v{auxiliary}, {layout.activation_base}, "
                        f"v{auxiliary}"
                    )
                reg = staging_base + 4 * n_b128
                asm.inst(f"ds_write_b32 v{auxiliary}, v{reg} offset:{2048 * n_b128}")
            asm.label(done_label)
        asm.inst("s_waitcnt lgkmcnt(0)")

    def _emit_grouped_activation_stage_finalize(self, asm: Assembly) -> None:
        scalar = self._physical_plan().scalar_registers
        registers = self._physical_plan().registers
        activation_plane_address = registers.activation_plane_address.first_register
        asm.inst("s_barrier")
        asm.inst(
            f"v_add_nc_u32 v{activation_plane_address}, "
            f"s{scalar.activation_plane_stride.first_register}, "
            f"v{activation_plane_address}"
        )
        activation_plane_end = scalar.activation_plane_end.first_register
        asm.inst(
            f"s_add_u32 s{activation_plane_end}, "
            f"s{activation_plane_end}, "
            f"s{scalar.activation_plane_stride.first_register}"
        )

    def _emit_activation_lds_writes(
        self, asm: Assembly, *, pipelined: bool, row_tile_rows: int
    ) -> None:
        physical = self._physical_plan()
        registers = physical.registers
        serial = registers.serial.first_register
        lds_address = registers.lds_address.first_register
        staging_base = registers.staged_payload.first_register
        stage_plan = physical.activation_staging.stage(row_tile_rows)
        stage_dwords = stage_plan.stage_dwords
        asm.inst(f"v_lshlrev_b32 v{lds_address}, 2, v{serial}")
        asm.inst(
            f"v_add_nc_u32 v{lds_address}, {physical.layout.activation_base}, "
            f"v{lds_address}"
        )
        write_dwords = stage_plan.lds_write_dwords
        paired_dwords = stage_dwords // write_dwords * write_dwords
        for item in range(0, paired_dwords, write_dwords):
            if pipelined:
                asm.inst(f"s_waitcnt vmcnt({stage_dwords - 2 - item})")
            asm.inst(
                f"ds_write2st64_b32 v{lds_address}, v{staging_base + item}, "
                f"v{staging_base + item + 1} offset0:{2 * item} "
                f"offset1:{2 * (item + 1)}"
            )
        if paired_dwords != stage_dwords:
            if pipelined:
                asm.inst("s_waitcnt vmcnt(0)")
            asm.inst(
                f"ds_write_b32 v{lds_address}, v{staging_base + paired_dwords} "
                f"offset:{physical.layout.activation_lane_stride * paired_dwords}"
            )

    def _emit_grouped_bf16_epilogue(
        self, asm: Assembly, *, row_tiles: int | None = None
    ) -> None:
        state = self.context.state
        physical = self._physical_plan()
        registers = physical.registers
        sum_base = registers.sums.first_register
        temporary = registers.temporary.first_register
        auxiliary = registers.auxiliary.first_register
        output_address = registers.output_address.first_register
        epilogue_scratch = registers.epilogue_scratch.first_register
        epilogue = state.kernel_spec.epilogue

        row_tiles = row_tiles or self._row_tile_count()
        scheduled = epilogue.scheduled_for(row_tiles)
        asm.comment("Store the valid rows of the grouped BF16 tile.")
        if not scheduled:
            for total in range(sum_base, sum_base + 8 * row_tiles):
                emit_bf16_rne(asm, total, temporary)
            self._emit_grouped_output_address(asm)
            for tile in range(row_tiles):
                if tile:
                    asm.inst(
                        f"v_add_nc_u32 v{output_address}, "
                        f"{32 * state.problem_size.n}, v{output_address}"
                    )
                    asm.inst(f"v_add_nc_u32 v{auxiliary}, 16, v{auxiliary}")
                self._emit_grouped_masked_tile_store(asm, tile=tile)
            return

        if epilogue.priority:
            asm.inst(f"s_setprio {epilogue.priority}")
        self._emit_grouped_output_address(asm)
        tiles_ahead = epilogue.tiles_ahead
        dependency_width = epilogue.dependency_width
        for first_tile in range(0, row_tiles, tiles_ahead):
            tile_count = min(tiles_ahead, row_tiles - first_tile)
            first_element = 8 * first_tile
            element_count = 8 * tile_count
            for batch in range(
                first_element,
                first_element + element_count,
                dependency_width,
            ):
                batch_count = min(
                    dependency_width,
                    first_element + element_count - batch,
                )
                if batch_count == 1:
                    emit_bf16_rne(asm, sum_base + batch, temporary)
                    continue
                emit_bf16_rne_batch(
                    asm,
                    tuple(sum_base + batch + item for item in range(batch_count)),
                    tuple(epilogue_scratch + item for item in range(batch_count)),
                )
            for relative_tile in range(tile_count):
                tile = first_tile + relative_tile
                if tile:
                    asm.inst(
                        f"v_add_nc_u32 v{output_address}, "
                        f"{32 * state.problem_size.n}, v{output_address}"
                    )
                    asm.inst(f"v_add_nc_u32 v{auxiliary}, 16, v{auxiliary}")
                self._emit_grouped_masked_tile_store(asm, tile=tile)
        if epilogue.priority:
            asm.inst("s_setprio 0")

    def _emit_grouped_output_address(self, asm: Assembly) -> None:
        state = self.context.state
        physical = self._physical_plan()
        registers = physical.registers
        scalar = physical.scalar_registers
        temporary = registers.temporary.first_register
        auxiliary = registers.auxiliary.first_register
        output_address = registers.output_address.first_register
        wave_column_base = registers.wave_column_base.first_register
        lane = registers.lane.first_register
        serial = registers.serial.first_register
        asm.inst(
            f"v_add_nc_u32 v{auxiliary}, s{scalar.row_start.first_register}, v{lane}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{output_address}, {2 * state.problem_size.n}, v{auxiliary}"
        )
        asm.inst(f"v_lshrrev_b32 v{temporary}, 4, v{serial}")
        asm.inst(f"v_and_b32 v{temporary}, 1, v{temporary}")
        asm.inst(f"v_add_nc_u32 v{temporary}, v{wave_column_base}, v{temporary}")
        asm.inst(f"v_lshlrev_b32 v{temporary}, 1, v{temporary}")
        asm.inst(f"v_add_nc_u32 v{output_address}, v{output_address}, v{temporary}")

    def _emit_grouped_masked_tile_store(self, asm: Assembly, *, tile: int) -> None:
        physical = self._physical_plan()
        registers = physical.registers
        scalar = physical.scalar_registers
        auxiliary = registers.auxiliary.first_register
        exec_mask = scalar.exec_mask.first_register
        asm.inst(
            f"v_cmp_gt_u32_e32 vcc_lo, s{scalar.row_end.first_register}, v{auxiliary}"
        )
        asm.inst(f"s_and_saveexec_b32 s{exec_mask}, vcc_lo")
        emit_decoded_bf16_tile_store(
            asm,
            registers=registers,
            output=scalar.output,
            tile=tile,
        )
        asm.inst(f"s_mov_b32 exec_lo, s{exec_mask}")


def grouped_decoded_lowering(
    context: GroupedForwardLoweringContext,
) -> GroupedDecodedWeightLdsLowering:
    return GroupedDecodedWeightLdsLowering(context)
