"""Grouped Q2_K decoded-LDS forward lowering."""

from typing import cast

from .grouped_mmq_fwd_lowering_decoded_lds import GroupedDecodedWeightLdsLowering
from .grouped_mmq_fwd_lowering_row_dispatch import GroupedRowDispatchLabels
from .grouped_mmq_fwd_spec import GroupedForwardLoweringContext
from .kernel_writer_assembly import Assembly
from .mmq_fwd_lds import F16D2S6ActivationMetadata
from .mmq_fwd_lowering_common import emit_signed_i8_wmma
from .schema import require


class GroupedQ2KDecodedWeightLdsLowering(GroupedDecodedWeightLdsLowering):
    """Emit non-paired Q2_K 32- or 64-row decoded-LDS kernels."""

    def body(self) -> str:
        spec = self.context.state.kernel_spec
        require(
            spec.weight_staging is self.WEIGHT_STAGING,
            "failed requirement: spec.weight_staging is self.WEIGHT_STAGING",
        )
        require(
            self.context.problem.quant_data_type == "Q2_K",
            'failed requirement: self.context.problem.quant_data_type == "Q2_K"',
        )
        return self._body_q2()

    def _body_q2(self) -> str:
        physical = self._physical_plan()
        registers = physical.registers
        scalar = physical.scalar_registers
        layout = physical.layout

        def post_prologue(asm: Assembly) -> None:
            for register in range(
                registers.weight_payload.first_register + 4,
                registers.weight_payload.first_register + 8,
            ):
                asm.inst(f"v_mov_b32 v{register}, 0x01010101")

        def emit_decode_and_metadata(asm: Assembly) -> None:
            temporary = registers.temporary.first_register
            serial = registers.serial.first_register
            metadata_address = registers.metadata_lds_address.first_register
            self._emit_q2_distributed_weight_decode_stage(asm)
            asm.inst(f"v_lshrrev_b32 v{temporary}, 4, v{serial}")
            asm.inst(f"v_and_b32 v{temporary}, 1, v{temporary}")
            asm.inst(
                f"v_lshlrev_b32 v{metadata_address}, 4, s{scalar.wave.first_register}"
            )
            asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary}, v{metadata_address}")
            asm.inst(
                f"v_mul_lo_u32 v{metadata_address}, {layout.weight_row_stride}, "
                f"v{temporary}"
            )
            asm.inst(
                f"v_add_nc_u32 v{metadata_address}, {layout.weight_metadata_base}, "
                f"v{metadata_address}"
            )

        return self._emit_decoded_grouped_body(
            tile_comment="Map four waves to one 32-row by 64-column grouped tile.",
            label_prefix=".LGroupedQ2KDecoded",
            emit_decode_and_metadata=emit_decode_and_metadata,
            emit_compute_half=lambda asm, half: self._emit_q2_group_dispatch(
                asm, group_base=8 * half
            ),
            post_prologue=post_prologue,
            pair_zero_source=True,
            extra_exit_label=".LGroupedQ2KExit",
        )

    def _emit_q2_distributed_weight_decode_stage(self, asm: Assembly) -> None:
        """Distribute Q2 payload and metadata conversion across all four waves."""
        physical = self._physical_plan()
        layout = physical.layout
        registers = physical.registers
        weights = physical.scalar_registers.weights.first_register
        state = self.context.state
        staged = registers.staged_payload.first_register
        decode = registers.decode_scratch.first_register
        decoded = decode + 8
        serial = registers.serial.first_register
        payload_address = registers.temporary.first_register
        scale_address = registers.auxiliary.first_register
        dm_address = scale_address + 1
        scratch = registers.metadata_lds_address.first_register
        payload_lds = registers.lds_address.first_register
        row_stride = state.packed_weight_row_bytes
        decoded_row_stride = layout.weight_row_stride
        pair_metadata_rows = 8 * decoded_row_stride % 256 == 0
        weight_base = layout.weight_data_base

        asm.comment(
            "Queue eight distributed Q2 payload/scale/dm rows before conversion."
        )
        asm.inst(f"v_lshrrev_b32 v{payload_address}, 4, v{serial}")
        asm.inst(f"v_lshlrev_b32 v{scratch}, 6, s2")
        asm.inst(f"v_add_nc_u32 v{payload_address}, v{scratch}, v{payload_address}")
        asm.inst(f"v_mul_lo_u32 v{payload_address}, {row_stride}, v{payload_address}")
        asm.inst(
            f"v_add_nc_u32 v{payload_address}, "
            f"s{physical.scalar_registers.packed_block_offset.first_register}, "
            f"v{payload_address}"
        )
        asm.inst(f"v_mov_b32 v{scale_address}, v{payload_address}")
        asm.inst(f"v_mov_b32 v{dm_address}, v{payload_address}")
        asm.inst(f"v_and_b32 v{scratch}, 15, v{serial}")
        asm.inst(f"v_add_nc_u32 v{scale_address}, v{scratch}, v{scale_address}")
        asm.inst(f"v_lshlrev_b32 v{scratch}, 2, v{scratch}")
        asm.inst(f"v_add3_u32 v{payload_address}, 16, v{scratch}, v{payload_address}")
        asm.inst(f"v_add_nc_u32 v{dm_address}, 80, v{dm_address}")

        for item in range(8):
            asm.inst(
                f"global_load_b32 v{staged + item}, v{payload_address}, "
                f"s[{weights}:{weights + 1}]"
            )
            asm.inst(
                f"global_load_u8 v{staged + 8 + item}, v{scale_address}, "
                f"s[{weights}:{weights + 1}]"
            )
            asm.inst(
                f"global_load_b32 v{staged + 16 + item}, v{dm_address}, "
                f"s[{weights}:{weights + 1}]"
            )
            if item != 7:
                advance = 8 * row_stride
                asm.inst(
                    f"v_add_nc_u32 v{payload_address}, {advance}, v{payload_address}"
                )
                asm.inst(f"v_add_nc_u32 v{scale_address}, {advance}, v{scale_address}")
                asm.inst(f"v_add_nc_u32 v{dm_address}, {advance}, v{dm_address}")

        asm.inst(f"v_lshrrev_b32 v{payload_lds}, 4, v{serial}")
        asm.inst(f"v_mul_lo_u32 v{payload_lds}, {decoded_row_stride}, v{payload_lds}")
        asm.inst(f"v_and_b32 v{scratch}, 15, v{serial}")
        asm.inst(f"v_lshrrev_b32 v{scale_address}, 3, v{scratch}")
        asm.inst(f"v_lshlrev_b32 v{scale_address}, 7, v{scale_address}")
        asm.inst(f"v_and_b32 v{dm_address}, 7, v{scratch}")
        asm.inst(f"v_lshlrev_b32 v{dm_address}, 2, v{dm_address}")
        asm.inst(
            f"v_add3_u32 v{payload_lds}, v{scale_address}, v{dm_address}, "
            f"v{payload_lds}"
        )
        asm.inst(f"v_add_nc_u32 v{payload_lds}, {weight_base}, v{payload_lds}")

        asm.inst(f"v_lshrrev_b32 v{scratch}, 4, v{serial}")
        asm.inst(f"v_mul_lo_u32 v{scratch}, {decoded_row_stride}, v{scratch}")
        asm.inst(f"v_and_b32 v{scale_address}, 15, v{serial}")
        asm.inst(f"v_lshlrev_b32 v{scale_address}, 2, v{scale_address}")
        asm.inst(
            f"v_add3_u32 v{scratch}, {weight_base + 256}, v{scale_address}, v{scratch}"
        )

        for item in range(8):
            asm.inst(f"s_waitcnt vmcnt({21 - 3 * item})")
            if item:
                row_advance = 8 * decoded_row_stride
                asm.inst(f"v_add_nc_u32 v{payload_lds}, {row_advance}, v{payload_lds}")
                if pair_metadata_rows:
                    if item % 2 == 0:
                        asm.inst(
                            f"v_add_nc_u32 v{scratch}, {2 * row_advance}, v{scratch}"
                        )
                else:
                    asm.inst(f"v_add_nc_u32 v{scratch}, {row_advance}, v{scratch}")
            raw = staged + item
            for shift, target in (
                (0, decoded),
                (2, decoded + 1),
                (4, decoded + 2),
                (6, decoded + 3),
            ):
                if shift == 0:
                    asm.inst(f"v_and_b32 v{target}, 0x03030303, v{raw}")
                else:
                    asm.inst(f"v_lshrrev_b32 v{target}, {shift}, v{raw}")
                    asm.inst(f"v_and_b32 v{target}, 0x03030303, v{target}")
            asm.inst(
                f"ds_write2_b32 v{payload_lds}, v{decoded}, v{decoded + 1} "
                "offset0:0 offset1:8"
            )
            asm.inst(
                f"ds_write2_b32 v{payload_lds}, v{decoded + 2}, v{decoded + 3} "
                "offset0:16 offset1:24"
            )

            scale = staged + 8 + item
            dm = staged + 16 + item
            metadata_value = decoded + 6 + (item % 2 if pair_metadata_rows else 0)
            asm.inst(f"v_and_b32 v{decoded + 4}, 15, v{scale}")
            asm.inst(f"v_lshrrev_b32 v{decoded + 5}, 4, v{scale}")
            asm.inst(f"v_cvt_f16_u16_e32 v{metadata_value}.l, v{decoded + 4}.l")
            asm.inst(f"v_cvt_f16_u16_e32 v{metadata_value}.h, v{decoded + 5}.l")
            asm.inst(f"v_pk_mul_f16 v{dm}, 0xbc003c00, v{dm}")
            asm.inst(f"v_pk_mul_f16 v{metadata_value}, v{dm}, v{metadata_value}")
            if pair_metadata_rows:
                if item % 2:
                    asm.inst(
                        f"ds_write2st64_b32 v{scratch}, v{decoded + 6}, "
                        f"v{decoded + 7} offset0:0 "
                        f"offset1:{8 * decoded_row_stride // 256}"
                    )
            else:
                asm.inst(f"ds_write_b32 v{scratch}, v{metadata_value}")

    def _emit_q2_group_dispatch(self, asm: Assembly, *, group_base: int) -> None:
        policy = self.context.state.kernel_spec.row_dispatch

        def emit_body(target: Assembly, row_tile_rows: int, label_suffix: str) -> None:
            del label_suffix
            row_tiles = row_tile_rows // 16
            for local_group in range(8):
                self._emit_q2_static_group_partial_lds(
                    target,
                    group=group_base + local_group,
                    local_group=local_group,
                    row_tiles=row_tiles,
                )

        self._row_dispatch().emit(
            asm,
            GroupedRowDispatchLabels.q2_mma(policy, group_base),
            emit_body,
        )

    def _emit_q2_static_group_partial_lds(
        self,
        asm: Assembly,
        *,
        group: int,
        local_group: int,
        row_tiles: int,
    ) -> None:
        physical = self._physical_plan()
        registers = physical.registers
        layout = physical.layout
        activation_metadata = cast(
            F16D2S6ActivationMetadata, layout.activation_metadata
        )
        weight_q = registers.weight_payload.first_register
        c_base = registers.c_fragments.first_register
        activation_scale_sum = registers.activation_scale_sum.first_register
        activation_sum = registers.high_activation.first_register
        scaled_dm = registers.scaled_dm.first_register
        lds_address = registers.lds_address.first_register
        activation_base = registers.activation_base.first_register
        weight_base = registers.output_column.first_register
        metadata_base = registers.metadata_lds_address.first_register

        asm.comment(f"Partial-LDS Q2_K group {group}.")
        for tile in range(row_tiles):
            asm.inst(
                f"ds_read_b32 v{activation_scale_sum + tile}, "
                f"v{activation_base} "
                f"offset:{16 * tile * activation_metadata.block_bytes}"
            )
            if local_group < 6:
                sum_word_offset = 4 + 4 * (local_group // 2)
                asm.inst(
                    f"ds_read_b32 v{activation_sum + tile}, v{activation_base} "
                    f"offset:{sum_word_offset + 16 * tile * activation_metadata.block_bytes}"
                )

        asm.inst(f"v_add_nc_u32 v{lds_address}, {16 * group}, v{weight_base}")
        asm.inst(f"ds_read_b128 v[{weight_q}:{weight_q + 3}], v{lds_address}")
        for tile in range(row_tiles):
            activation = (
                c_base + 8 * (tile + 1)
                if tile < row_tiles - 1
                else registers.low_activation_tail.first_register
            )
            asm.inst(
                f"ds_read_b128 v[{activation}:{activation + 3}], "
                f"v{activation_base} offset:"
                f"{activation_metadata.payload_offset(local_group) + 16 * tile * activation_metadata.block_bytes}"
            )

        metadata_address = registers.metadata_addresses.first_register
        asm.inst(f"v_add_nc_u32 v{metadata_address}, {4 * group}, v{metadata_base}")
        for pair in range(1, 4):
            asm.inst(
                f"v_add_nc_u32 v{metadata_address + pair}, "
                f"{4 * layout.weight_row_stride * pair}, v{metadata_address}"
            )
        for element in range(0, 8, 2):
            asm.inst(
                f"ds_read2_b32 v[{scaled_dm + element}:{scaled_dm + element + 1}], "
                f"v{metadata_address + element // 2} offset0:0 "
                f"offset1:{layout.weight_row_stride // 2}"
            )

        # The first reads provide scales, sums, and WMMA payloads.
        # Keep the four trailing d/dmin reads in flight.
        asm.inst("s_waitcnt lgkmcnt(4)")
        for tile in range(row_tiles):
            scale = activation_scale_sum + tile
            if local_group >= 4:
                asm.inst(f"v_lshrrev_b32 v{scale}, 16, v{scale}")
            asm.inst(f"v_and_b32 v{scale}, 0x0000ffff, v{scale}")
            if local_group < 6:
                total = activation_sum + tile
                if local_group % 2:
                    asm.inst(f"v_lshrrev_b32 v{total}, 16, v{total}")
                asm.inst(f"v_and_b32 v{total}, 0x0000ffff, v{total}")
                asm.inst(f"v_lshl_or_b32 v{scale}, v{total}, 16, v{scale}")

        self._emit_q2_static_wmma_path(
            asm,
            row_tiles=row_tiles,
            missing_sum=local_group >= 6,
        )

    def _emit_q2_static_wmma_path(
        self,
        asm: Assembly,
        *,
        row_tiles: int,
        missing_sum: bool,
    ) -> None:
        registers = self._physical_plan().registers
        c_base = registers.c_fragments.first_register
        weight_q = registers.weight_payload.first_register
        zero = registers.zero_accumulator.first_register
        low_last = registers.low_activation_tail.first_register
        high = registers.high_activation.first_register
        scale_sum = registers.activation_scale_sum.first_register
        scaled_dm = registers.scaled_dm.first_register
        sums = registers.sums.first_register

        if not missing_sum:
            for tile in range(row_tiles):
                activation = (
                    c_base + 8 * (tile + 1) if tile < row_tiles - 1 else low_last
                )
                emit_signed_i8_wmma(
                    asm,
                    destination=c_base + 8 * tile,
                    weight=weight_q,
                    activation=activation,
                    accumulator=zero,
                    clamp=True,
                )
            asm.inst("s_waitcnt lgkmcnt(0)")
            for tile in range(row_tiles):
                c_fragment = c_base + 8 * tile
                for element in range(8):
                    asm.inst(
                        f"v_cvt_f32_i32 v{c_fragment + element}, "
                        f"v{c_fragment + element}"
                    )
                for element in range(8):
                    asm.inst(
                        f"v_fma_mix_f32 v{low_last + element}, "
                        f"v{c_fragment + element}, v{scaled_dm + element}, "
                        f"0 op_sel_hi:[0,1,0]"
                    )
                for element in range(8):
                    asm.inst(
                        f"v_fma_mix_f32 v{sums + 8 * tile + element}, "
                        f"v{low_last + element}, v{scale_sum + tile}, "
                        f"v{sums + 8 * tile + element} "
                        f"op_sel_hi:[0,1,0]"
                    )
                for element in range(8):
                    asm.inst(
                        f"v_fma_mix_f32 v{sums + 8 * tile + element}, "
                        f"v{scaled_dm + element}, v{scale_sum + tile}, "
                        f"v{sums + 8 * tile + element} op_sel:[1,1,0] "
                        f"op_sel_hi:[1,1,0]"
                    )
            return

        correction_temporary = (
            registers.staged_payload.first_register + 42
            if self._row_tile_count() <= 2
            else high + 8
        )
        for tile in range(row_tiles):
            activation = c_base + 8 * (tile + 1) if tile < row_tiles - 1 else low_last
            emit_signed_i8_wmma(
                asm,
                destination=c_base + 8 * tile,
                weight=weight_q,
                activation=activation,
                accumulator=zero,
                clamp=True,
            )
            emit_signed_i8_wmma(
                asm,
                destination=high,
                weight=weight_q + 4,
                activation=activation,
                accumulator=zero,
                clamp=True,
            )
            if tile == 0:
                asm.inst("s_waitcnt lgkmcnt(0)")
            for element in range(8):
                asm.inst(
                    f"v_cvt_f32_i32 v{c_base + 8 * tile + element}, "
                    f"v{c_base + 8 * tile + element}"
                )
            for element in range(8):
                asm.inst(f"v_cvt_f32_i32 v{high + element}, v{high + element}")
            for element in range(8):
                asm.inst(
                    f"v_fma_mix_f32 v{correction_temporary + element}, "
                    f"v{c_base + 8 * tile + element}, "
                    f"v{scaled_dm + element}, 0 op_sel_hi:[0,1,0]"
                )
            for element in range(8):
                asm.inst(
                    f"v_fma_mix_f32 v{correction_temporary + element}, "
                    f"v{high + element}, v{scaled_dm + element}, "
                    f"v{correction_temporary + element} "
                    f"op_sel:[0,1,0] op_sel_hi:[0,1,0]"
                )
            for element in range(8):
                asm.inst(
                    f"v_fma_mix_f32 v{sums + 8 * tile + element}, "
                    f"v{correction_temporary + element}, "
                    f"v{scale_sum + tile}, "
                    f"v{sums + 8 * tile + element} op_sel_hi:[0,1,0]"
                )


def grouped_q2_decoded_lowering(
    context: GroupedForwardLoweringContext,
) -> GroupedQ2KDecodedWeightLdsLowering:
    return GroupedQ2KDecodedWeightLdsLowering(context)
