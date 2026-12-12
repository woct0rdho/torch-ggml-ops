"""Shared mechanical emitters for K128 single and paired grouped forward lowerings."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .codebooks import emit_codebook_address
from .grouped_mmq_fwd_pair_model import (
    GroupedForwardPairProblem,
    GroupedPairRouteOwnership,
)
from .grouped_mmq_fwd_pair_physical import (
    GroupedPairHalfLdsLayout,
    GroupedPairPhysicalPlan,
)
from .grouped_mmq_fwd_pair_spec import DerivedGroupedForwardPairState
from .grouped_route import GroupedPairRouteEmitter
from .kernel_writer_assembly import (
    Assembly,
    RegisterAssignment,
    emit_bf16_rne_batch,
    emit_kernel_trailer,
    emit_scale_u32,
    emit_zero_vgpr_pairs,
)
from .mmq_fwd_lowering_common import emit_signed_i8_wmma
from .schema import require


class K128LdsLayout(Protocol):
    @property
    def activation_rows(self) -> int: ...

    @property
    def activation_row_stride(self) -> int: ...

    @property
    def weight_row_stride(self) -> int: ...

    @property
    def weight_scale_offset(self) -> int: ...

    @property
    def activation_bytes(self) -> int: ...

    @property
    def weight_base(self) -> int: ...


class K128VectorRegisters(Protocol):
    @property
    def activation_stage(self) -> RegisterAssignment: ...

    @property
    def decode_auxiliary(self) -> RegisterAssignment: ...

    @property
    def c(self) -> RegisterAssignment: ...

    @property
    def weight_payload(self) -> RegisterAssignment: ...

    @property
    def activation_payload(self) -> RegisterAssignment: ...

    @property
    def weight_scales(self) -> RegisterAssignment: ...

    @property
    def zero_accumulator(self) -> RegisterAssignment: ...

    @property
    def temporary(self) -> RegisterAssignment: ...

    @property
    def weight_scale_address(self) -> RegisterAssignment: ...

    @property
    def output_address(self) -> RegisterAssignment: ...

    @property
    def weight_address(self) -> RegisterAssignment: ...

    @property
    def activation_lds_address(self) -> RegisterAssignment: ...

    @property
    def activation_read_address(self) -> RegisterAssignment: ...

    @property
    def weight_lds_address(self) -> RegisterAssignment: ...

    @property
    def lane(self) -> RegisterAssignment: ...

    @property
    def wave(self) -> RegisterAssignment: ...

    @property
    def activation_scale(self) -> RegisterAssignment: ...


class K128ScalarRegisters(Protocol):
    @property
    def workgroup_tile(self) -> RegisterAssignment: ...

    @property
    def activations(self) -> RegisterAssignment: ...

    @property
    def row_start(self) -> RegisterAssignment: ...

    @property
    def packed_block_offset(self) -> RegisterAssignment: ...

    @property
    def exec_mask(self) -> RegisterAssignment: ...

    @property
    def group_offset(self) -> RegisterAssignment: ...

    @property
    def activation_plane_end(self) -> RegisterAssignment: ...

    @property
    def row_tile_rows(self) -> RegisterAssignment: ...


@dataclass(frozen=True)
class GroupedForwardPairLoweringContext:
    kernel_name: str
    problem: GroupedForwardPairProblem
    state: DerivedGroupedForwardPairState


@dataclass(frozen=True)
class GroupedK128Mechanics:
    """Shared K128 addressing, activation staging, WMMA, correction, and store."""

    layout: K128LdsLayout
    registers: K128VectorRegisters
    scalar: K128ScalarRegisters
    packed_weight_row_bytes: int
    activation_label_token: str

    def emit_invariant_addresses(
        self,
        asm: Assembly,
        *,
        comment: str = "Map four waves to 64 rows and split each selected K half.",
    ) -> None:
        layout = self.layout
        registers = self.registers
        scalar = self.scalar
        temporary = registers.temporary.first_register
        asm.comment(comment)
        asm.inst(f"v_and_b32 v{registers.lane.first_register}, 31, v0")
        asm.inst(f"v_lshrrev_b32 v{registers.wave.first_register}, 5, v0")
        asm.inst(f"v_and_b32 v{temporary}, 15, v{registers.lane.first_register}")
        asm.inst(f"v_lshlrev_b32 v{temporary + 1}, 4, v{registers.wave.first_register}")
        asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary + 1}, v{temporary}")
        asm.inst(
            f"v_mul_lo_u32 v{registers.weight_lds_address.first_register}, "
            f"{layout.weight_row_stride}, v{temporary}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_lds_address.first_register}, "
            f"{layout.weight_base}, v{registers.weight_lds_address.first_register}"
        )
        asm.inst(
            f"v_lshlrev_b32 v{temporary + 1}, 6, "
            f"s{scalar.workgroup_tile.first_register}"
        )
        asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary + 1}, v{temporary}")
        asm.inst(
            f"v_mul_lo_u32 v{registers.weight_address.first_register}, "
            f"{self.packed_weight_row_bytes}, v{temporary}"
        )
        asm.inst(f"v_and_b32 v{temporary}, 15, v{registers.lane.first_register}")
        asm.inst(
            f"v_mul_lo_u32 v{registers.activation_read_address.first_register}, "
            f"{layout.activation_row_stride}, v{temporary}"
        )
        asm.inst(f"v_bfe_u32 v{temporary}, v{registers.lane.first_register}, 4, 1")
        asm.inst(f"v_lshlrev_b32 v{temporary + 1}, 4, v{registers.wave.first_register}")
        asm.inst(f"v_add_nc_u32 v{temporary}, v{temporary + 1}, v{temporary}")
        asm.inst(
            f"v_mul_lo_u32 v{registers.weight_scale_address.first_register}, "
            f"{layout.weight_row_stride}, v{temporary}"
        )
        asm.inst(
            f"v_add_nc_u32 v{registers.weight_scale_address.first_register}, "
            f"{layout.weight_base}, v{registers.weight_scale_address.first_register}"
        )
        for index in range(1, 4):
            asm.inst(
                f"v_add_nc_u32 v{registers.weight_scale_address.first_register + index}, "
                f"{index * 4 * layout.weight_row_stride}, "
                f"v{registers.weight_scale_address.first_register}"
            )

    def emit_linear_activation_stage(
        self,
        asm: Assembly,
        *,
        stage_index: int,
    ) -> None:
        layout = self.layout
        if layout.activation_rows == 80:
            self._emit_linear_activation_stage_j80(asm, stage_index=stage_index)
            return
        registers = self.registers
        scalar = self.scalar
        serial = registers.temporary.first_register
        global_address = serial + 1
        local_address = registers.activation_lds_address.first_register
        payload = registers.activation_stage.first_register
        activations = scalar.activations.first_register
        partial_label = (
            f".LGrouped{self.activation_label_token}ActivationPartial{stage_index}"
        )
        store_label = (
            f".LGrouped{self.activation_label_token}ActivationStore{stage_index}"
        )
        done_label = (
            f".LGrouped{self.activation_label_token}ActivationDone{stage_index}"
        )

        asm.comment("Linearly stage one coalesced 9,216-byte F32_D4 activation tile.")
        asm.inst(f"v_lshlrev_b32 v{serial}, 5, v{registers.wave.first_register}")
        asm.inst(f"v_add_nc_u32 v{serial}, v{registers.lane.first_register}, v{serial}")
        asm.inst(f"v_lshlrev_b32 v{local_address}, 4, v{serial}")
        asm.inst(f"s_cmp_eq_u32 s{scalar.row_tile_rows.first_register}, 64")
        asm.inst(f"s_cbranch_scc0 {partial_label}")
        asm.inst(
            f"v_add_nc_u32 v{global_address}, "
            f"s{scalar.packed_block_offset.first_register}, v{local_address}"
        )
        for chunk in range(4):
            destination = payload + 4 * chunk
            if chunk == 2:
                asm.inst(f"v_add_nc_u32 v{global_address}, 4096, v{global_address}")
            asm.inst(
                f"global_load_b128 v[{destination}:{destination + 3}], "
                f"v{global_address}, s[{activations}:{activations + 1}] "
                f"offset:{2048 * (chunk % 2)}"
            )
        asm.inst(f"v_lshlrev_b32 v{local_address}, 3, v{serial}")
        asm.inst(f"v_add_nc_u32 v{local_address}, 8192, v{local_address}")
        asm.inst(
            f"v_add_nc_u32 v{global_address}, "
            f"s{scalar.packed_block_offset.first_register}, v{local_address}"
        )
        asm.inst(
            f"global_load_b64 v[{payload + 16}:{payload + 17}], "
            f"v{global_address}, s[{activations}:{activations + 1}]"
        )
        asm.inst(f"s_branch {store_label}")

        asm.label(partial_label)
        asm.inst(
            f"s_mul_i32 s{scalar.activation_plane_end.first_register}, "
            f"s{scalar.row_tile_rows.first_register}, {layout.activation_row_stride}"
        )
        for chunk in range(4):
            destination = payload + 4 * chunk
            asm.inst(
                f"v_cmp_lt_u32 vcc_lo, v{local_address}, "
                f"s{scalar.activation_plane_end.first_register}"
            )
            asm.inst(f"s_and_saveexec_b32 s{scalar.exec_mask.first_register}, vcc_lo")
            asm.inst(
                f"v_add_nc_u32 v{global_address}, "
                f"s{scalar.packed_block_offset.first_register}, v{local_address}"
            )
            asm.inst(
                f"global_load_b128 v[{destination}:{destination + 3}], "
                f"v{global_address}, s[{activations}:{activations + 1}]"
            )
            asm.inst(f"s_mov_b32 exec_lo, s{scalar.exec_mask.first_register}")
            if chunk != 3:
                asm.inst(f"v_add_nc_u32 v{local_address}, 2048, v{local_address}")
        asm.inst(f"v_lshlrev_b32 v{local_address}, 3, v{serial}")
        asm.inst(f"v_add_nc_u32 v{local_address}, 8192, v{local_address}")
        asm.inst(
            f"v_cmp_lt_u32 vcc_lo, v{local_address}, "
            f"s{scalar.activation_plane_end.first_register}"
        )
        asm.inst(f"s_and_saveexec_b32 s{scalar.exec_mask.first_register}, vcc_lo")
        asm.inst(
            f"v_add_nc_u32 v{global_address}, "
            f"s{scalar.packed_block_offset.first_register}, v{local_address}"
        )
        asm.inst(
            f"global_load_b64 v[{payload + 16}:{payload + 17}], "
            f"v{global_address}, s[{activations}:{activations + 1}]"
        )
        asm.inst(f"s_mov_b32 exec_lo, s{scalar.exec_mask.first_register}")

        asm.label(store_label)
        asm.inst("s_waitcnt vmcnt(0)")
        asm.inst(f"v_lshlrev_b32 v{local_address}, 4, v{serial}")
        for chunk in range(4):
            source = payload + 4 * chunk
            asm.inst(
                f"ds_write_b128 v{local_address}, v[{source}:{source + 3}] "
                f"offset:{2048 * chunk}"
            )
        asm.inst(f"v_lshlrev_b32 v{local_address}, 3, v{serial}")
        asm.inst(f"v_add_nc_u32 v{local_address}, 8192, v{local_address}")
        asm.inst(f"ds_write_b64 v{local_address}, v[{payload + 16}:{payload + 17}]")
        asm.label(done_label)

    def _emit_linear_activation_stage_j80(
        self,
        asm: Assembly,
        *,
        stage_index: int,
    ) -> None:
        layout = self.layout
        registers = self.registers
        scalar = self.scalar
        serial = registers.temporary.first_register
        global_address = serial + 1
        local_address = registers.activation_lds_address.first_register
        payload = registers.activation_stage.first_register
        activations = scalar.activations.first_register
        plane_end = scalar.activation_plane_end.first_register
        exec_mask = scalar.exec_mask.first_register
        partial_label = f".LGroupedPairIQ2XXSActivationPartial80_{stage_index}"
        done_label = f".LGroupedPairIQ2XXSActivationDone80_{stage_index}"

        asm.comment("Linearly stage one 11,520-byte F32_D4 activation tile for J80.")
        asm.inst(
            f"s_mul_i32 s{plane_end}, s{scalar.row_tile_rows.first_register}, "
            f"{layout.activation_row_stride}"
        )
        asm.inst(f"v_lshlrev_b32 v{serial}, 5, v{registers.wave.first_register}")
        asm.inst(f"v_add_nc_u32 v{serial}, v{registers.lane.first_register}, v{serial}")
        asm.inst(f"v_lshlrev_b32 v{local_address}, 4, v{serial}")
        asm.inst(f"s_cmp_eq_u32 s{scalar.row_tile_rows.first_register}, 80")
        asm.inst(f"s_cbranch_scc0 {partial_label}")
        asm.inst(
            f"v_add_nc_u32 v{global_address}, "
            f"s{scalar.packed_block_offset.first_register}, v{local_address}"
        )
        for band in range(5):
            if band in (2, 4):
                asm.inst(f"v_add_nc_u32 v{global_address}, 4096, v{global_address}")
            destination = payload + 4 * band
            offset = f" offset:{2048 * (band % 2)}" if band % 2 else ""
            asm.inst(
                f"global_load_b128 v[{destination}:{destination + 3}], "
                f"v{global_address}, s[{activations}:{activations + 1}]{offset}"
            )
        asm.inst(f"v_add_nc_u32 v{local_address}, 10240, v{local_address}")
        asm.inst(f"v_cmp_lt_u32 vcc_lo, v{local_address}, {layout.activation_bytes}")
        asm.inst(f"s_and_saveexec_b32 s{exec_mask}, vcc_lo")
        asm.inst(
            f"global_load_b128 v[{payload + 20}:{payload + 23}], "
            f"v{global_address}, s[{activations}:{activations + 1}] offset:2048"
        )
        asm.inst(f"s_mov_b32 exec_lo, s{exec_mask}")
        asm.inst(f"s_branch {done_label}")

        asm.label(partial_label)
        for band in range(6):
            asm.inst(f"v_cmp_lt_u32 vcc_lo, v{local_address}, s{plane_end}")
            asm.inst(f"s_and_saveexec_b32 s{exec_mask}, vcc_lo")
            asm.inst(
                f"v_add_nc_u32 v{global_address}, "
                f"s{scalar.packed_block_offset.first_register}, v{local_address}"
            )
            destination = payload + 4 * band
            asm.inst(
                f"global_load_b128 v[{destination}:{destination + 3}], "
                f"v{global_address}, s[{activations}:{activations + 1}]"
            )
            asm.inst(f"s_mov_b32 exec_lo, s{exec_mask}")
            if band != 5:
                asm.inst(f"v_add_nc_u32 v{local_address}, 2048, v{local_address}")

        asm.label(done_label)
        asm.inst("s_waitcnt vmcnt(0)")
        asm.inst(f"v_lshlrev_b32 v{local_address}, 4, v{serial}")
        for band in range(5):
            source = payload + 4 * band
            offset = f" offset:{2048 * band}" if band else ""
            asm.inst(
                f"ds_write_b128 v{local_address}, v[{source}:{source + 3}]{offset}"
            )
        asm.inst(f"v_add_nc_u32 v{local_address}, 10240, v{local_address}")
        asm.inst(f"v_cmp_lt_u32 vcc_lo, v{local_address}, s{plane_end}")
        asm.inst(f"s_and_saveexec_b32 s{exec_mask}, vcc_lo")
        asm.inst(f"ds_write_b128 v{local_address}, v[{payload + 20}:{payload + 23}]")
        asm.inst(f"s_mov_b32 exec_lo, s{exec_mask}")

    def emit_signed_grid_dword(
        self,
        asm: Assembly,
        positive: int,
        sign_byte: int,
        sign_shift: int,
        destination: int,
        *,
        perm_comment: str | None = None,
    ) -> None:
        auxiliary = self.registers.decode_auxiliary.first_register
        sign_bits = auxiliary + 2
        selector = auxiliary + 3
        negative = auxiliary + 4
        asm.inst(f"v_bfe_u32 v{sign_bits}, v{sign_byte}, {sign_shift}, 4")
        asm.inst(f"v_mul_lo_u32 v{selector}, 0x810204, v{sign_bits}")
        asm.inst(
            f"v_and_or_b32 v{selector}, v{selector}, 0x04040404, "
            f"s{self.scalar.group_offset.first_register}"
        )
        asm.inst(f"v_sub_nc_u32 v{negative}, 0x01010100, v{positive}")
        if perm_comment is not None:
            asm.comment(perm_comment)
        asm.inst(f"v_perm_b32 v{destination}, v{negative}, v{positive}, v{selector}")

    def emit_compute_projection(
        self,
        asm: Assembly,
        sums: int,
        *,
        groups_per_scale: int = 1,
    ) -> None:
        require(
            groups_per_scale in (1, 2),
            "failed requirement: groups_per_scale in (1, 2)",
        )
        m_tiles = self.layout.activation_rows // 16
        even_pending_scales = 4 + (m_tiles + 1) // 2
        self.emit_compute_group_payload_reads(
            asm,
            0,
            comment=f"Prefetch {self.activation_label_token} group 0 payloads.",
        )
        self.emit_compute_group_scale_reads(asm, 0)
        asm.inst("s_waitcnt lgkmcnt(0)")
        if groups_per_scale == 2:
            for group in range(0, 8, 2):
                self.emit_compute_group_wmmas(asm, accumulate=False)
                self.emit_compute_group_payload_reads(asm, group + 1)
                asm.inst("s_waitcnt lgkmcnt(0)")
                self.emit_compute_group_wmmas(asm, accumulate=True)
                if group + 2 < 8:
                    self.emit_compute_group_payload_reads(asm, group + 2)
                self._emit_all_fragment_corrections(asm, sums)
                if group + 2 < 8:
                    self.emit_compute_group_scale_reads(asm, group + 2)
                    asm.inst(f"s_waitcnt lgkmcnt({even_pending_scales})")
            return
        self.emit_compute_group_wmmas(asm)
        for group in range(8):
            if group != 7:
                self.emit_compute_group_payload_reads(
                    asm,
                    group + 1,
                    comment=(
                        f"Prefetch {self.activation_label_token} "
                        f"group {group + 1} payloads."
                    ),
                )
            self._emit_all_fragment_corrections(asm, sums)
            if group == 7:
                continue
            next_group = group + 1
            self.emit_compute_group_scale_reads(asm, next_group)
            pending_scales = even_pending_scales if next_group % 2 == 0 else 4
            asm.inst(f"s_waitcnt lgkmcnt({pending_scales})")
            self.emit_compute_group_wmmas(asm)
            asm.inst("s_waitcnt lgkmcnt(0)")

    def _emit_all_fragment_corrections(self, asm: Assembly, sums: int) -> None:
        self.emit_fragment_correction(asm, 0, 3, sums)
        self.emit_fragment_correction(asm, 1, 2, sums)
        if self.layout.activation_rows == 80:
            self.emit_single_fragment_correction(asm, sums, 4)

    def emit_compute_group_payload_reads(
        self,
        asm: Assembly,
        group: int,
        *,
        comment: str | None = None,
    ) -> None:
        layout = self.layout
        registers = self.registers
        activation_offset = 16 + 16 * group
        if comment is not None:
            asm.comment(comment)
        for m_index in range(layout.activation_rows // 16):
            payload = registers.activation_payload.first_register + 4 * m_index
            asm.inst(
                f"ds_read_b128 v[{payload}:{payload + 3}], "
                f"v{registers.activation_read_address.first_register} "
                f"offset:{16 * m_index * layout.activation_row_stride + activation_offset}"
            )
        asm.inst(
            f"ds_read_b128 v[{registers.weight_payload.first_register}:"
            f"{registers.weight_payload.first_register + 3}], "
            f"v{registers.weight_lds_address.first_register} "
            f"offset:{16 * group}"
        )

    def emit_compute_group_scale_reads(
        self,
        asm: Assembly,
        group: int,
    ) -> None:
        registers = self.registers
        layout = self.layout
        first_row_offset = layout.weight_scale_offset // 4 + group
        second_row_offset = (
            2 * layout.weight_row_stride + layout.weight_scale_offset
        ) // 4 + group
        for index in range(4):
            base = registers.weight_scale_address.first_register + index
            destination = registers.weight_scales.first_register + 2 * index
            asm.inst(
                f"ds_read2_b32 v[{destination}:{destination + 1}], v{base} "
                f"offset0:{first_row_offset} offset1:{second_row_offset}"
            )
        if group % 2 == 0:
            temporary = registers.temporary.first_register
            asm.inst(
                f"v_add_nc_u32 v{temporary}, {4 * (group // 2)}, "
                f"v{registers.activation_read_address.first_register}"
            )
            for index, (offset0, offset1) in enumerate(((0, 9), (18, 27))):
                destination = registers.activation_scale.first_register + 2 * index
                asm.inst(
                    f"ds_read2st64_b32 v[{destination}:{destination + 1}], "
                    f"v{temporary} offset0:{offset0} offset1:{offset1}"
                )
            if layout.activation_rows == 80:
                destination = registers.activation_scale.first_register + 4
                asm.inst(
                    f"ds_read_b32 v{destination}, v{temporary} "
                    f"offset:{64 * layout.activation_row_stride}"
                )

    def emit_compute_group_wmmas(
        self,
        asm: Assembly,
        *,
        accumulate: bool = False,
    ) -> None:
        registers = self.registers
        for m_index in range(self.layout.activation_rows // 16):
            destination = registers.c.first_register + 8 * m_index
            emit_signed_i8_wmma(
                asm,
                destination=destination,
                weight=registers.weight_payload.first_register,
                activation=registers.activation_payload.first_register + 4 * m_index,
                accumulator=(
                    destination
                    if accumulate
                    else registers.zero_accumulator.first_register
                ),
                clamp=False,
            )

    def emit_fragment_correction(
        self,
        asm: Assembly,
        first: int,
        second: int,
        sums: int,
    ) -> None:
        registers = self.registers
        for fragment in (first, second):
            base = registers.c.first_register + 8 * fragment
            for element in range(8):
                asm.inst(f"v_cvt_f32_i32 v{base + element}, v{base + element}")
            for element in range(0, 8, 2):
                asm.inst(
                    f"v_dual_mul_f32 v{base + element}, "
                    f"v{registers.weight_scales.first_register + element}, "
                    f"v{base + element} :: v_dual_mul_f32 v{base + element + 1}, "
                    f"v{registers.weight_scales.first_register + element + 1}, "
                    f"v{base + element + 1}"
                )
        first_sum = sums + 8 * first
        second_sum = sums + 8 * second
        first_scale = registers.activation_scale.first_register + first
        second_scale = registers.activation_scale.first_register + second
        second_base = registers.c.first_register + 8 * second
        for element in range(8):
            asm.inst(
                f"v_dual_fmac_f32 v{first_sum + element}, v{first_scale}, "
                f"v{registers.c.first_register + 8 * first + element} :: "
                f"v_dual_fmac_f32 v{second_sum + (element ^ 3)}, "
                f"v{second_scale}, v{second_base + (element ^ 3)}"
            )

    def emit_single_fragment_correction(
        self,
        asm: Assembly,
        sums: int,
        fragment: int,
    ) -> None:
        registers = self.registers
        base = registers.c.first_register + 8 * fragment
        for element in range(8):
            asm.inst(f"v_cvt_f32_i32 v{base + element}, v{base + element}")
        for element in range(0, 8, 2):
            asm.inst(
                f"v_dual_mul_f32 v{base + element}, "
                f"v{registers.weight_scales.first_register + element}, "
                f"v{base + element} :: v_dual_mul_f32 v{base + element + 1}, "
                f"v{registers.weight_scales.first_register + element + 1}, "
                f"v{base + element + 1}"
            )
        scale = registers.activation_scale.first_register + fragment
        for element in range(8):
            asm.inst(
                f"v_fmac_f32 v{sums + 8 * fragment + element}, "
                f"v{scale}, v{base + element}"
            )

    def emit_store_projection(
        self,
        asm: Assembly,
        sums: int,
        output: int,
        *,
        out_features: int,
        comment: str,
    ) -> None:
        registers = self.registers
        scalar = self.scalar
        temporary = registers.temporary.first_register
        column = registers.decode_auxiliary.first_register
        output_address = registers.output_address.first_register
        rne_scratch = tuple(registers.c.first_register + i for i in range(8))
        m_tiles = self.layout.activation_rows // 16
        asm.comment(comment)
        asm.inst(f"v_bfe_u32 v{column}, v{registers.lane.first_register}, 4, 1")
        asm.inst(f"v_lshlrev_b32 v{temporary}, 4, v{registers.wave.first_register}")
        asm.inst(f"v_add_nc_u32 v{column}, v{temporary}, v{column}")
        asm.inst(
            f"v_lshlrev_b32 v{temporary}, 6, s{scalar.workgroup_tile.first_register}"
        )
        asm.inst(f"v_add_nc_u32 v{column}, v{temporary}, v{column}")
        asm.inst(f"v_lshlrev_b32 v{column}, 1, v{column}")
        # Compute row-0 output byte address once and advance by 16*2*N per M tile.
        asm.inst(f"v_and_b32 v{temporary}, 15, v{registers.lane.first_register}")
        asm.inst(
            f"v_add_nc_u32 v{temporary + 1}, s{scalar.row_start.first_register}, "
            f"v{temporary}"
        )
        emit_scale_u32(asm, output_address, 2 * out_features, temporary + 1)
        asm.inst(f"v_add_nc_u32 v{output_address}, v{column}, v{output_address}")
        for m_index in range(m_tiles):
            fragment = sums + 8 * m_index
            emit_bf16_rne_batch(
                asm,
                tuple(fragment + element for element in range(8)),
                rne_scratch,
            )
            asm.inst(
                f"v_cmp_lt_u32 vcc_lo, v{temporary}, s{scalar.row_tile_rows.first_register}"
            )
            asm.inst(f"s_and_saveexec_b32 s{scalar.exec_mask.first_register}, vcc_lo")
            asm.inst("s_clause 7")
            for element in range(8):
                asm.inst(
                    f"global_store_d16_hi_b16 v{output_address}, "
                    f"v{fragment + element}, s[{output}:{output + 1}] offset:{4 * element}"
                )
            asm.inst(f"s_mov_b32 exec_lo, s{scalar.exec_mask.first_register}")
            if m_index + 1 < m_tiles:
                asm.inst(f"v_add_nc_u32 v{temporary}, 16, v{temporary}")
                asm.inst(
                    f"v_add_nc_u32 v{output_address}, {32 * out_features}, "
                    f"v{output_address}"
                )


def emit_paired_k128_body(
    context: GroupedForwardPairLoweringContext,
    physical: GroupedPairPhysicalPlan,
    mechanics: GroupedK128Mechanics,
    *,
    quant_type: str,
    label_token: str,
    block_bytes: int,
    emit_weight_half_decode: Callable[
        [Assembly, GroupedPairHalfLdsLayout, int, int], None
    ],
    emit_compute_projection: Callable[[Assembly, int], None],
    codebook_symbol: str | None = None,
    init_group_offset: bool = False,
) -> str:
    """Shared K128-interleaved paired grouped forward kernel skeleton."""
    layout = physical.layout
    row_tile = layout.activation_rows
    registers = physical.registers
    scalar = physical.scalar_registers
    state = context.state
    asm = Assembly()
    name = context.kernel_name
    prefix = f".LGroupedPair{label_token}"

    GroupedPairRouteEmitter(scalar, state.route, quant_type, label_token).emit(asm)
    if codebook_symbol is not None:
        emit_codebook_address(
            asm,
            scalar.grid_base.first_register,
            codebook_symbol,
            f"Materialize the paired local {quant_type} codebook address.",
        )
    asm.inst(
        f"s_mul_i32 s{scalar.activation_plane_stride.first_register}, "
        f"s{scalar.nrows_activation.first_register}, "
        f"{state.contract.activation_block_bytes}"
    )
    if scalar.row_start.first_register != scalar.row_begin.first_register:
        asm.inst(
            f"s_mov_b32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_begin.first_register}"
        )
    if init_group_offset:
        asm.inst(f"s_mov_b32 s{scalar.group_offset.first_register}, 0x03020100")
    mechanics.emit_invariant_addresses(asm)
    emit_zero_vgpr_pairs(asm, registers.zero_accumulator.first_register, 8)

    single_row_tile_task = (
        state.kernel_spec.route_ownership is GroupedPairRouteOwnership.DeviceRowTasks
        and state.kernel_spec.row_task_rows is not None
        and state.kernel_spec.row_task_rows <= row_tile
    )
    if not single_row_tile_task:
        asm.label(f"{prefix}RowLoop")
    asm.inst(
        f"s_sub_u32 s{scalar.row_tile_rows.first_register}, "
        f"s{scalar.row_end.first_register}, s{scalar.row_start.first_register}"
    )
    if single_row_tile_task:
        asm.inst(
            f"s_mov_b32 s{scalar.row_tile_end.first_register}, "
            f"s{scalar.row_end.first_register}"
        )
    else:
        asm.inst(f"s_cmp_le_u32 s{scalar.row_tile_rows.first_register}, {row_tile}")
        asm.inst(f"s_cbranch_scc1 {prefix}RowsReady")
        asm.inst(f"s_mov_b32 s{scalar.row_tile_rows.first_register}, {row_tile}")
        asm.label(f"{prefix}RowsReady")
        asm.inst(
            f"s_add_u32 s{scalar.row_tile_end.first_register}, "
            f"s{scalar.row_start.first_register}, s{scalar.row_tile_rows.first_register}"
        )
    asm.inst(
        f"s_mul_i32 s{scalar.packed_block_offset.first_register}, "
        f"s{scalar.row_start.first_register}, "
        f"{state.contract.activation_block_bytes}"
    )
    emit_zero_vgpr_pairs(
        asm, registers.sums_first.first_register, len(registers.sums_first.registers)
    )
    emit_zero_vgpr_pairs(
        asm, registers.sums_second.first_register, len(registers.sums_second.registers)
    )
    asm.inst(f"s_mov_b32 s{scalar.loop_counter.first_register}, 0")

    asm.label(f"{prefix}BlockLoop")
    for half in (0, 1):
        if half:
            asm.inst(
                f"s_add_u32 s{scalar.packed_block_offset.first_register}, "
                f"s{scalar.packed_block_offset.first_register}, "
                f"s{scalar.activation_plane_stride.first_register}"
            )
        emit_weight_half_decode(asm, layout, scalar.weights_first.first_register, half)
        mechanics.emit_linear_activation_stage(asm, stage_index=half)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        emit_compute_projection(asm, registers.sums_first.first_register)
        asm.inst("s_barrier")

        emit_weight_half_decode(asm, layout, scalar.weights_second.first_register, half)
        asm.inst("s_waitcnt lgkmcnt(0)")
        asm.inst("s_barrier")
        emit_compute_projection(asm, registers.sums_second.first_register)
        asm.inst("s_barrier")

    asm.inst(
        f"s_add_u32 s{scalar.packed_block_offset.first_register}, "
        f"s{scalar.packed_block_offset.first_register}, "
        f"s{scalar.activation_plane_stride.first_register}"
    )
    asm.inst(
        f"v_add_nc_u32 v{registers.weight_address.first_register}, {block_bytes}, "
        f"v{registers.weight_address.first_register}"
    )
    asm.inst(
        f"s_add_u32 s{scalar.loop_counter.first_register}, "
        f"s{scalar.loop_counter.first_register}, 1"
    )
    asm.inst(
        f"s_cmp_lt_u32 s{scalar.loop_counter.first_register}, "
        f"{state.blocks_per_weight_row}"
    )
    asm.inst(f"s_cbranch_scc1 {prefix}BlockLoop")
    if not single_row_tile_task:
        asm.inst(
            f"v_sub_nc_u32 v{registers.weight_address.first_register}, "
            f"v{registers.weight_address.first_register}, {state.packed_weight_row_bytes}"
        )

    for projection, sums, output in (
        (0, registers.sums_first.first_register, scalar.output_first.first_register),
        (1, registers.sums_second.first_register, scalar.output_second.first_register),
    ):
        mechanics.emit_store_projection(
            asm,
            sums,
            output,
            out_features=state.problem.out_features,
            comment=f"Store paired {quant_type} projection {projection} J{row_tile} BF16 fragments.",
        )
    if not single_row_tile_task:
        asm.inst(
            f"s_add_u32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_start.first_register}, {row_tile}"
        )
        asm.inst(
            f"s_cmp_lt_u32 s{scalar.row_start.first_register}, "
            f"s{scalar.row_end.first_register}"
        )
        asm.inst(f"s_cbranch_scc1 {prefix}RowLoop")
    asm.label(f"{prefix}Exit")
    emit_kernel_trailer(asm, name)
    return asm.text()
