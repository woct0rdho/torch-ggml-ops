"""Full-weight Q3_K forward lowering with typed LDS ownership."""

from dataclasses import dataclass
from typing import ClassVar, cast

from tools.abi import DENSE_FWD_ABI

from .kernel_writer_assembly import (
    Assembly,
    emit_bf16_rne_batch,
    emit_kernel_trailer,
    emit_pointer_kernarg_loads,
    emit_zero_vgpr_pairs,
)
from .mmq_fwd_lds import Q3FullWeightTiledLdsLayout
from .mmq_fwd_lowering_common import (
    ForwardLoweringContext,
    emit_chunked_global_load,
    emit_chunked_lds_write,
    emit_q3_k_payload_decode_ready_frontier,
    emit_q3_k_scale_decode_ready_frontier,
    emit_signed_i8_wmma,
)
from .mmq_fwd_physical import (
    Q3FullWeightTiledLdsPhysicalPlan,
    Q3FullWeightTiledLdsRegisterPlan,
)
from .mmq_fwd_spec import ForwardDataMovementPolicy
from .schema import require
from .tuning_policy import PipelineStage


@dataclass(frozen=True)
class FullWeightQ3TiledLdsLowering:
    """Emit the qualified full-block Q3 dataflow from typed ownership facts."""

    context: ForwardLoweringContext

    KERNARG: ClassVar[int] = 4
    LOOP_COUNTER: ClassVar[int] = 10
    ACTIVATION_PLANE_SGPR: ClassVar[int] = 11

    @property
    def _movement(self) -> ForwardDataMovementPolicy:
        physical = cast(
            Q3FullWeightTiledLdsPhysicalPlan, self.context.state.physical_plan
        )
        return physical.data_movement

    @property
    def _prefetch_global_read(self) -> bool:
        physical = cast(
            Q3FullWeightTiledLdsPhysicalPlan, self.context.state.physical_plan
        )
        return physical.pipeline.prefetch_global_read is PipelineStage.DoubleStage

    def _global_load_bytes(
        self, asm: Assembly, destination: int, address: int, offset: int
    ) -> None:
        emit_chunked_global_load(
            asm,
            destination,
            address,
            self.KERNARG,
            byte_offset=offset,
            total_bytes=16,
            vector_width=self._movement.payload_global_read_vector_width,
            explicit_zero_offset=True,
        )

    def _lds_write_bytes(
        self, asm: Assembly, address: int, source: int, offset: int
    ) -> None:
        emit_chunked_lds_write(
            asm,
            address,
            source,
            byte_offset=offset,
            total_bytes=16,
            vector_width=self._movement.payload_lds_write_vector_width,
            explicit_zero_offset=True,
        )

    def _metadata_load_bytes(
        self, asm: Assembly, destination: int, address: int
    ) -> None:
        emit_chunked_global_load(
            asm,
            destination,
            address,
            self.KERNARG,
            byte_offset=94,
            total_bytes=16,
            vector_width=self._movement.metadata_load_vector_width,
            explicit_zero_offset=True,
        )

    @property
    def _registers(self) -> Q3FullWeightTiledLdsRegisterPlan:
        physical = cast(
            Q3FullWeightTiledLdsPhysicalPlan,
            self.context.state.physical_plan,
        )
        return physical.registers

    def body(self) -> str:
        physical = self.context.state.physical_plan
        if not isinstance(physical, Q3FullWeightTiledLdsPhysicalPlan):
            raise TypeError("expected Q3FullWeightTiledLdsPhysicalPlan")
        layout = physical.layout
        registers = physical.registers
        state = self.context.state
        asm = Assembly()
        name = self.context.kernel_name
        row_stride = state.packed_weight_row_bytes
        activation_plane_stride = state.activation_plane_stride_bytes
        blocks = state.blocks_per_weight_row

        asm.comment("Load pointers for the typed full-weight Q3 tile.")
        emit_pointer_kernarg_loads(asm, self.KERNARG, DENSE_FWD_ABI)
        asm.comment("Map each wave to sixteen output-feature rows.")
        asm.inst(f"v_bfe_u32 v{registers.wave.first_register}, v0, 10, 10")
        asm.inst(f"v_and_b32 v{registers.lane.first_register}, 0x3ff, v0")
        asm.comment("Hoist the invariant activation LDS lane base.")
        asm.inst(
            f"v_and_b32 v{registers.activation_read_address.first_register}, 15, v{registers.lane.first_register}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{registers.activation_read_address.first_register}, "
            f"{layout.activation_row_stride}, v{registers.activation_read_address.first_register}"
        )
        asm.inst(
            f"v_and_b32 v{registers.temporary.first_register}, 15, v{registers.lane.first_register}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 4, v{registers.wave.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 6, s2")
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{registers.weight_address.first_register}, {row_stride}, v{registers.temporary.first_register}"
        )

        asm.comment("Build global and LDS addresses for all activation rows.")
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register}, 5, v{registers.wave.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.lane.first_register}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{registers.activation_lds_address.first_register}, "
            f"{layout.activation_row_stride}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"s_mul_i32 s{self.ACTIVATION_PLANE_SGPR}, {layout.activation_bytes}, s3"
        )

        asm.comment("Build one decoded-weight LDS row per output feature.")
        asm.inst(
            f"v_and_b32 v{registers.temporary.first_register}, 15, v{registers.lane.first_register}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 4, v{registers.wave.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{registers.weight_lds_address.first_register}, "
            f"{layout.weight_row_stride}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_lds_address.first_register}, {layout.weight_base}, "
            f"v{registers.weight_lds_address.first_register}"
        )

        emit_zero_vgpr_pairs(asm, registers.sums.first_register, 64)
        asm.comment("Initialize one persistent zero source for all Q3 WMMAs.")
        emit_zero_vgpr_pairs(asm, registers.zero_accumulator.first_register, 8)
        if self._prefetch_global_read:
            self._emit_weight_prefetch(asm, half=0)
        self._emit_weight_scale_bases(asm, layout)
        asm.inst(f"s_mov_b32 s{self.LOOP_COUNTER}, 0")
        asm.label(".LForwardQ3KFullWeightBlockLoop")

        self._emit_activation_stage(asm, layout)
        self._emit_weight_decode(
            asm,
            layout,
            half=0,
            wait_for_vmem=self._prefetch_global_read,
            preloaded=self._prefetch_global_read,
        )
        self._emit_weight_decode(
            asm,
            layout,
            half=1,
            wait_for_vmem=False,
            preloaded=True,
        )
        asm.inst("s_waitcnt vmcnt(0)")
        self._emit_activation_stores(asm, layout)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        self._emit_compute_half(asm, layout, half=0)
        asm.inst("s_barrier")

        asm.inst(
            f"s_add_u32 s{self.ACTIVATION_PLANE_SGPR}, "
            f"s{self.ACTIVATION_PLANE_SGPR}, {activation_plane_stride}"
        )
        self._emit_activation_stage(asm, layout)
        asm.inst("s_waitcnt vmcnt(0)")
        self._emit_activation_stores(asm, layout)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        if self._prefetch_global_read:
            # Overlap next-block raw weight global loads with half-1's 64 WMMAs.
            asm.inst(f"s_add_u32 s{self.LOOP_COUNTER}, s{self.LOOP_COUNTER}, 1")
            asm.inst(f"s_cmp_lt_u32 s{self.LOOP_COUNTER}, {blocks}")
            asm.inst("s_cbranch_scc0 .LForwardQ3KFullWeightSkipPrefetch")
            asm.inst(
                f"v_add_nc_u32 v{registers.weight_address.first_register}, "
                f"{self.context.state.contract.packed_weight_block_bytes}, "
                f"v{registers.weight_address.first_register}"
            )
            self._emit_weight_prefetch(asm, half=0)
            asm.label(".LForwardQ3KFullWeightSkipPrefetch")
        self._emit_compute_half(asm, layout, half=1)
        asm.inst("s_barrier")
        asm.inst(
            f"s_add_u32 s{self.ACTIVATION_PLANE_SGPR}, "
            f"s{self.ACTIVATION_PLANE_SGPR}, {activation_plane_stride}"
        )

        if self._prefetch_global_read:
            asm.inst(f"s_cmp_lt_u32 s{self.LOOP_COUNTER}, {blocks}")
            asm.inst("s_cbranch_scc1 .LForwardQ3KFullWeightBlockLoop")
        else:
            asm.inst(f"s_add_u32 s{self.LOOP_COUNTER}, s{self.LOOP_COUNTER}, 1")
            asm.inst(f"s_cmp_lt_u32 s{self.LOOP_COUNTER}, {blocks}")
            asm.inst("s_cbranch_scc0 .LForwardQ3KFullWeightEnd")
            asm.inst(
                f"v_add_nc_u32 v{registers.weight_address.first_register}, "
                f"{self.context.state.contract.packed_weight_block_bytes}, "
                f"v{registers.weight_address.first_register}"
            )
            asm.inst("s_branch .LForwardQ3KFullWeightBlockLoop")
            asm.label(".LForwardQ3KFullWeightEnd")
        self._emit_store(asm)
        emit_kernel_trailer(asm, name)
        return asm.text()

    def _emit_activation_stage(
        self,
        asm: Assembly,
        layout: Q3FullWeightTiledLdsLayout,
    ) -> None:
        registers = self._registers
        asm.comment("Stage 128 contiguous Q8_1 F32_D4 rows into LDS.")
        base = registers.activation_stage.first_register
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, s{self.ACTIVATION_PLANE_SGPR}, "
            f"v{registers.activation_lds_address.first_register}"
        )
        chunks = self.context.state.contract.activation_block_bytes // 16
        asm.inst(f"s_clause {chunks - 1}")
        for chunk in range(chunks):
            payload = base + 4 * chunk
            asm.inst(
                f"global_load_b128 v[{payload}:{payload + 3}], "
                f"v{registers.temporary.first_register}, s[{self.KERNARG + 2}:{self.KERNARG + 3}] offset:{16 * chunk}"
            )

    def _emit_activation_stores(
        self,
        asm: Assembly,
        layout: Q3FullWeightTiledLdsLayout,
    ) -> None:
        registers = self._registers
        base = registers.activation_stage.first_register
        for chunk in range(self.context.state.contract.activation_block_bytes // 16):
            payload = base + 4 * chunk
            self._lds_write_bytes(
                asm,
                registers.activation_lds_address.first_register,
                payload,
                16 * chunk,
            )

    def _emit_weight_prefetch(self, asm: Assembly, *, half: int) -> None:
        registers = self._registers
        require(half == 0, "failed requirement: half == 0")
        asm.comment("Prefetch Q3_K half 0 raw operands for the next block.")
        asm.inst(
            f"v_bfe_u32 v{registers.temporary.first_register}, v{registers.lane.first_register}, 4, 1"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 4, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_stage_address.first_register}, "
            f"v{registers.temporary.first_register + 1}, v{registers.weight_address.first_register}"
        )
        total_loads = (
            3 * (16 // self._movement.payload_global_read_vector_width)
            + 16 // self._movement.metadata_load_vector_width
        )
        asm.inst(f"s_clause {total_loads - 1}")
        self._global_load_bytes(
            asm,
            registers.weight_low_raw.first_register,
            registers.weight_stage_address.first_register,
            32,
        )
        self._global_load_bytes(
            asm,
            registers.weight_high_raw.first_register,
            registers.weight_stage_address.first_register,
            0,
        )
        self._metadata_load_bytes(
            asm,
            registers.weight_metadata.first_register,
            registers.weight_address.first_register,
        )
        self._global_load_bytes(
            asm,
            registers.weight_low1_raw.first_register,
            registers.weight_stage_address.first_register,
            64,
        )

    def _emit_weight_scale_bases(
        self,
        asm: Assembly,
        layout: Q3FullWeightTiledLdsLayout,
    ) -> None:
        registers = self._registers
        asm.comment(
            "Hoist invariant weight-scale LDS row bases across both halves and all K blocks."
        )
        asm.inst(
            f"v_bfe_u32 v{registers.temporary.first_register}, v{registers.lane.first_register}, 4, 1"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 4, v{registers.wave.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{registers.weight_scale_address.first_register}, "
            f"{layout.weight_row_stride}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_scale_address.first_register}, {layout.weight_base}, "
            f"v{registers.weight_scale_address.first_register}"
        )
        for index in range(1, 4):
            asm.inst(
                f"v_add_nc_u32 v{registers.weight_scale_address.first_register + index}, "
                f"{index * 4 * layout.weight_row_stride}, "
                f"v{registers.weight_scale_address.first_register}"
            )

    def _emit_weight_decode(
        self,
        asm: Assembly,
        layout: Q3FullWeightTiledLdsLayout,
        *,
        half: int,
        wait_for_vmem: bool,
        preloaded: bool,
    ) -> None:
        registers = self._registers
        asm.comment(
            f"Decode Q3_K half {half} into signed int8 payloads and FP32 scales."
        )
        asm.inst(
            f"v_bfe_u32 v{registers.temporary.first_register}, v{registers.lane.first_register}, 4, 1"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 4, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.half_shift.first_register}, 3, v{registers.temporary.first_register}"
        )
        if not preloaded:
            self._emit_weight_prefetch(asm, half=half)
        if wait_for_vmem:
            asm.inst("s_waitcnt vmcnt(9)")
        elif not preloaded:
            asm.inst("s_waitcnt vmcnt(0)")
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_stage_address.first_register}, "
            f"v{registers.temporary.first_register + 1}, v{registers.weight_lds_address.first_register}"
        )
        if half:
            asm.inst(
                f"v_add_nc_u32 v{registers.weight_stage_address.first_register}, "
                f"{layout.half_payload_stride}, v{registers.weight_stage_address.first_register}"
            )
        low_base = (
            registers.weight_low_raw.first_register
            if half == 0
            else registers.weight_low1_raw.first_register
        )
        high_base = registers.weight_high_raw.first_register
        for local_group in range(4):
            # Q3 payload groups are interleaved by two logical groups per lane.
            # The top bit wraps after groups 0 and 2, so derive its position from
            # the logical group rather than from the half-local loop index.
            logical_group = 4 * half + local_group
            low_shift = 2 * local_group
            high_shift = (logical_group + 6) % 8
            emit_q3_k_payload_decode_ready_frontier(
                asm,
                low_base=low_base,
                high_base=high_base,
                decoded_base=registers.decoded_payload.first_register,
                high_tmp_base=registers.decode_payload_high.first_register,
                low_shift=low_shift,
                high_shift=high_shift,
            )
            self._lds_write_bytes(
                asm,
                registers.weight_stage_address.first_register,
                registers.decoded_payload.first_register,
                32 * local_group,
            )

        asm.inst(
            f"v_cvt_f32_f16 v{registers.decode_d.first_register}, v{registers.weight_metadata.first_register + 3}.h"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 2, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_stage_address.first_register}, "
            f"v{registers.temporary.first_register + 1}, v{registers.weight_lds_address.first_register}"
        )
        if half:
            asm.inst(
                f"v_add_nc_u32 v{registers.weight_stage_address.first_register}, "
                f"{layout.half_payload_stride}, v{registers.weight_stage_address.first_register}"
            )
        emit_q3_k_scale_decode_ready_frontier(
            asm,
            self.context.state.semantics,
            half=half,
            metadata_base=registers.weight_metadata.first_register,
            half_shift_reg=registers.half_shift.first_register,
            decode_d_reg=registers.decode_d.first_register,
            scales_base=registers.decode_scale_frontier.first_register,
            auxiliary_base=registers.decode_scale_auxiliary_frontier.first_register,
            lds_address=registers.weight_stage_address.first_register,
            weight_scale_offset=layout.weight_scale_offset,
        )

    def _emit_compute_half(
        self,
        asm: Assembly,
        layout: Q3FullWeightTiledLdsLayout,
        *,
        half: int,
    ) -> None:
        registers = self._registers
        waits_even = (15, 14, 5, 4, 3, 2, 1, 0)
        waits_odd = (11, 10, 5, 4, 3, 2, 1, 0)
        pair_order = ((0, 3), (1, 2), (4, 7), (5, 6))
        for group in range(8):
            group_spec = self.context.state.semantics.q3_payload_group(group)
            asm.comment(f"Q3_K half group {group}: signed WMMA and FP32 correction.")
            asm.inst(
                f"ds_read_b128 v[{registers.activation_stage.first_register}:{registers.activation_stage.first_register + 3}], "
                f"v{registers.activation_read_address.first_register} "
                f"offset:{group_spec.activation_payload_offset}"
            )
            asm.inst(
                f"ds_read_b128 v[{registers.weight_payload.first_register}:{registers.weight_payload.first_register + 3}], "
                f"v{registers.weight_lds_address.first_register} offset:{layout.half_payload_stride * half + 16 * group}"
            )
            asm.inst(
                f"ds_read_b128 v[{registers.activation_stage.first_register + 4}:{registers.activation_stage.first_register + 7}], "
                f"v{registers.activation_read_address.first_register} "
                f"offset:{16 * layout.activation_row_stride + group_spec.activation_payload_offset}"
            )
            weight_offset0 = 32 + 40 * half + group
            weight_offset1 = 200 + 40 * half + group
            for index in range(4):
                base = registers.weight_scale_address.first_register + index
                destination = registers.weight_scales.first_register + 2 * index
                asm.inst(
                    f"ds_read2_b32 v[{destination}:{destination + 1}], v{base} "
                    f"offset0:{weight_offset0} offset1:{weight_offset1}"
                )
            if group % 2 == 0:
                asm.inst(
                    f"v_add_nc_u32 v{registers.temporary.first_register}, {4 * (group // 2)}, "
                    f"v{registers.activation_read_address.first_register}"
                )
                for index, (offset0, offset1) in enumerate(
                    ((0, 9), (18, 27), (36, 45), (54, 63))
                ):
                    destination = registers.activation_scale.first_register + 2 * index
                    asm.inst(
                        f"ds_read2st64_b32 v[{destination}:{destination + 1}], "
                        f"v{registers.temporary.first_register} offset0:{offset0} offset1:{offset1}"
                    )
            for m_index in range(2, 8):
                payload = registers.activation_stage.first_register + 4 * m_index
                asm.inst(
                    f"ds_read_b128 v[{payload}:{payload + 3}], "
                    f"v{registers.activation_read_address.first_register} "
                    f"offset:{16 * m_index * layout.activation_row_stride + group_spec.activation_payload_offset}"
                )
            for wait, m_index in zip(
                waits_even if group % 2 == 0 else waits_odd,
                range(8),
            ):
                asm.inst(f"s_waitcnt lgkmcnt({wait})")
                emit_signed_i8_wmma(
                    asm,
                    destination=registers.c.first_register + 8 * m_index,
                    weight=registers.weight_payload.first_register,
                    activation=registers.activation_stage.first_register + 4 * m_index,
                    accumulator=registers.zero_accumulator.first_register,
                    clamp=False,
                )
            for first, second in pair_order:
                self._emit_fragment_correction(asm, first, second)

    def _emit_fragment_correction(
        self,
        asm: Assembly,
        first: int,
        second: int,
    ) -> None:
        registers = self._registers
        for fragment in (first, second):
            base = registers.c.first_register + 8 * fragment
            for element in range(8):
                asm.inst(f"v_cvt_f32_i32 v{base + element}, v{base + element}")
            for element in range(0, 8, 2):
                asm.inst(
                    f"v_dual_mul_f32 v{base + element}, "
                    f"v{registers.weight_scales.first_register + element}, v{base + element} :: "
                    f"v_dual_mul_f32 v{base + element + 1}, "
                    f"v{registers.weight_scales.first_register + element + 1}, "
                    f"v{base + element + 1}"
                )
        first_sum = registers.sums.first_register + 8 * first
        second_sum = registers.sums.first_register + 8 * second
        first_scale = registers.activation_scale.first_register + first
        second_scale = registers.activation_scale.first_register + second
        second_base = registers.c.first_register + 8 * second
        for element in range(8):
            asm.inst(
                f"v_dual_fmac_f32 v{first_sum + element}, v{first_scale}, "
                f"v{registers.c.first_register + 8 * first + element} :: "
                f"v_dual_fmac_f32 v{second_sum + (element ^ 3)}, v{second_scale}, "
                f"v{second_base + (element ^ 3)}"
            )

    def _emit_store(self, asm: Assembly) -> None:
        registers = self._registers
        size = self.context.state.problem_size
        asm.comment("Store the Q3 wave-N fragments as row-major BF16.")
        asm.inst(
            f"v_and_b32 v{registers.temporary.first_register}, 15, v{registers.lane.first_register}"
        )
        asm.inst(f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 7, s3")
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_mul_lo_u32 v{registers.output_address.first_register}, {2 * size.n}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_bfe_u32 v{registers.temporary.first_register}, v{registers.lane.first_register}, 4, 1"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 4, v{registers.wave.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(f"v_lshlrev_b32 v{registers.temporary.first_register + 1}, 6, s2")
        asm.inst(
            f"v_add_nc_u32 v{registers.temporary.first_register}, v{registers.temporary.first_register + 1}, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{registers.temporary.first_register}, 1, v{registers.temporary.first_register}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.output_address.first_register}, v{registers.temporary.first_register}, "
            f"v{registers.output_address.first_register}"
        )
        rne_scratch = tuple(registers.c.first_register + i for i in range(8))
        for m_index in range(8):
            fragment = registers.sums.first_register + 8 * m_index
            emit_bf16_rne_batch(
                asm,
                tuple(fragment + element for element in range(8)),
                rne_scratch,
            )
            asm.inst("s_clause 7")
            for element in range(8):
                asm.inst(
                    f"global_store_d16_hi_b16 v{registers.output_address.first_register}, "
                    f"v{fragment + element}, s[8:9] offset:{4 * element}"
                )
            if m_index != 7:
                asm.inst(
                    f"v_add_nc_u32 v{registers.output_address.first_register}, {32 * size.n}, "
                    f"v{registers.output_address.first_register}"
                )
