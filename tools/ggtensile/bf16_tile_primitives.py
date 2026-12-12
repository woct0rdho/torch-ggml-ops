"""Composable BF16-WMMA LDS tile, WMMA-pair schedule, and epilogue primitives.

Designed to be shared by MMQ backward kernels and future prepacked BF16-WMMA
(MMB) GGTensile kernels without depending on MMQ-specific physical plans.
"""

from collections.abc import Callable
from dataclasses import dataclass

from .kernel_writer_assembly import (
    Assembly,
    emit_bf16_rne,
    emit_bf16_rne_batch,
    emit_buffer_store,
    emit_scale_sgpr_to_vgpr_u32,
    emit_scale_u32,
)
from .schema import require


@dataclass(frozen=True)
class Bf16LdsReadPlan:
    """Resolved per-k-tile LDS address registers for BF16 tile-pair loads."""

    swizzle: int
    chunk_addresses: tuple[int, ...]
    first_address: int
    second_address: int
    second_chunk_offset: int
    row_stride: int


@dataclass(frozen=True)
class Bf16LdsTile:
    """Swizzled/padded/linear BF16 LDS tile addressing and transfer primitives."""

    num_bytes: int
    row_stride_bytes: int
    swizzle_chunk: int
    n_tiles: int
    base_offset: int = 0

    @property
    def segment_stride_bytes(self) -> int:
        return 16 * self.row_stride_bytes

    @property
    def half_buffer_bytes(self) -> int:
        return self.num_bytes // 2

    def emit_write_base_setup(
        self,
        asm: Assembly,
        *,
        serial: int,
        lds_address: int,
        temporary: int,
        swizzle_bases: int = -1,
        pipeline_read_lds: int | None = None,
        lds_buffer_delta: int | None = None,
        init_swizzle_pipeline_read_lds: bool = False,
    ) -> None:
        """Compute static per-thread LDS write base, swizzle residues, and buffer delta."""
        k_shift = self.n_tiles.bit_length() - 1
        asm.inst(f"v_and_b32 v{lds_address}, {self.n_tiles - 1}, v{serial}")
        emit_scale_u32(asm, lds_address, self.segment_stride_bytes, lds_address)
        asm.inst(f"v_lshrrev_b32 v{temporary}, {k_shift}, v{serial}")
        asm.inst(f"v_lshlrev_b32 v{temporary}, 1, v{temporary}")
        asm.inst(f"v_add_nc_u32 v{lds_address}, v{lds_address}, v{temporary}")
        if pipeline_read_lds is not None:
            asm.inst(f"v_mov_b32 v{pipeline_read_lds}, 0")
        if lds_buffer_delta is not None:
            asm.inst(f"s_mov_b32 s{lds_buffer_delta}, {self.half_buffer_bytes}")

        if not self.swizzle_chunk:
            return
        require(swizzle_bases >= 0, "failed requirement: swizzle_bases >= 0")
        residues = 32 // self.swizzle_chunk
        swizzle_shift = (2 * self.swizzle_chunk).bit_length() - 1
        asm.comment(
            f"Precompute XOR-{self.swizzle_chunk} LDS store bases for "
            f"N row residues 0-{residues - 1}."
        )
        asm.inst(
            f"v_lshrrev_b32 v{temporary}, "
            f"{k_shift + self.swizzle_chunk.bit_length() - 1}, v{serial}"
        )
        asm.inst(f"v_lshlrev_b32 v{temporary + 1}, {swizzle_shift}, v{temporary}")
        asm.inst(f"v_sub_nc_u32 v{temporary + 1}, v{lds_address}, v{temporary + 1}")
        nt_mask = min(self.n_tiles - 1, 3) if self.swizzle_chunk in (4, 8) else 0
        if nt_mask:
            asm.inst(f"v_and_b32 v{temporary + 2}, {nt_mask}, v{serial}")
            asm.inst(f"v_xor_b32 v{temporary}, v{temporary}, v{temporary + 2}")
        for residue in range(residues):
            asm.inst(f"v_xor_b32 v{swizzle_bases + residue}, {residue}, v{temporary}")
            asm.inst(
                f"v_lshlrev_b32 v{swizzle_bases + residue}, {swizzle_shift}, "
                f"v{swizzle_bases + residue}"
            )
            asm.inst(
                f"v_add_nc_u32 v{swizzle_bases + residue}, v{temporary + 1}, "
                f"v{swizzle_bases + residue}"
            )
        if init_swizzle_pipeline_read_lds:
            asm.comment("Initialize the decoded-B read buffer to LDS0.")
            asm.inst(f"v_mov_b32 v{lds_address}, 0")

    def emit_toggle_write_buffer(
        self,
        asm: Assembly,
        *,
        lds_address: int,
        swizzle_bases: int,
        lds_buffer_delta: int | None,
    ) -> None:
        """Flip double-buffered LDS write pointer(s) between LDS0 and LDS1."""
        buffer_bytes = self.half_buffer_bytes
        if self.swizzle_chunk:
            residues = 32 // self.swizzle_chunk
            targets = range(swizzle_bases, swizzle_bases + residues)
        else:
            targets = range(lds_address, lds_address + 1)
        for register in targets:
            if lds_buffer_delta is not None:
                asm.inst(f"v_add_nc_u32 v{register}, s{lds_buffer_delta}, v{register}")
            else:
                asm.inst(f"v_xor_b32 v{register}, {buffer_bytes}, v{register}")
        if lds_buffer_delta is not None:
            asm.inst(f"s_sub_i32 s{lds_buffer_delta}, 0, s{lds_buffer_delta}")

    def emit_swap_buffers(
        self,
        asm: Assembly,
        *,
        read_lds: int,
        lds_address: int,
        swizzle_bases: int,
        lds_buffer_delta: int | None,
    ) -> None:
        """Swap double-buffered LDS read and write banks after barrier retirement."""
        if lds_buffer_delta is not None:
            asm.inst(f"v_sub_nc_u32 v{read_lds}, v{read_lds}, s{lds_buffer_delta}")
        else:
            asm.inst(f"v_xor_b32 v{read_lds}, {self.half_buffer_bytes}, v{read_lds}")
        self.emit_toggle_write_buffer(
            asm,
            lds_address=lds_address,
            swizzle_bases=swizzle_bases,
            lds_buffer_delta=lds_buffer_delta,
        )

    def emit_read_addresses(
        self,
        asm: Assembly,
        k_tile: int,
        *,
        serial: int,
        target_addrs: tuple[int, ...],
        read_buffer_lds: int | None = None,
    ) -> Bf16LdsReadPlan:
        """Derive conflict-free LDS read addresses for one K=16 tile."""
        swizzle = self.swizzle_chunk
        row_stride = self.row_stride_bytes
        base = target_addrs[0]
        asm.inst(f"v_and_b32 v{base}, 15, v{serial}")
        emit_scale_u32(asm, base, row_stride, base)
        if self.base_offset:
            asm.inst(f"v_add_nc_u32 v{base}, {self.base_offset}, v{base}")
        if read_buffer_lds is not None:
            asm.inst(f"v_add_nc_u32 v{base}, v{read_buffer_lds}, v{base}")

        if swizzle == 4:
            p0, p1, p2, p3 = target_addrs
            chunk_in_32 = (k_tile % 32) // 4
            asm.inst(f"v_bfe_u32 v{p1}, v{serial}, 1, 3")
            if chunk_in_32:
                asm.inst(f"v_xor_b32 v{p1}, {chunk_in_32}, v{p1}")
            asm.inst(f"v_lshlrev_b32 v{p1}, 3, v{p1}")
            asm.inst(f"v_add_nc_u32 v{p0}, v{p0}, v{p1}")
            if k_tile >= 32:
                asm.inst(f"v_add_nc_u32 v{p0}, {64 * (k_tile // 32)}, v{p0}")
            asm.inst(f"v_xor_b32 v{p1}, 8, v{p0}")
            asm.inst(f"v_xor_b32 v{p2}, 16, v{p0}")
            asm.inst(f"v_xor_b32 v{p3}, 24, v{p0}")
            return Bf16LdsReadPlan(4, target_addrs, -1, -1, 0, row_stride)

        if swizzle in (8, 16):
            first, second = target_addrs[0], target_addrs[1]
            residue_bits = (32 // swizzle).bit_length() - 1
            byte_shift = (2 * swizzle).bit_length() - 1
            asm.inst(f"v_bfe_u32 v{second}, v{serial}, 1, {residue_bits}")
            asm.inst(f"v_lshlrev_b32 v{second}, {byte_shift}, v{second}")
            asm.inst(f"v_add_nc_u32 v{first}, v{first}, v{second}")
            if k_tile >= 32:
                asm.inst(f"v_add_nc_u32 v{first}, {2 * (k_tile // 32) * 32}, v{first}")
            if k_tile % 32:
                asm.inst(f"v_xor_b32 v{first}, 32, v{first}")
            asm.inst(f"v_xor_b32 v{second}, 16, v{first}")
            return Bf16LdsReadPlan(swizzle, (), first, second, 0, row_stride)

        if k_tile:
            asm.inst(f"v_add_nc_u32 v{base}, {2 * k_tile}, v{base}")
        return Bf16LdsReadPlan(0, (), base, base, 16, row_stride)

    def emit_read_pair(
        self,
        asm: Assembly,
        n_tile: int,
        first: int,
        second: int,
        plan: Bf16LdsReadPlan,
    ) -> int:
        """Issue LDS loads for one pair of 16x16 BF16 B tiles. Return load count."""
        swizzle = plan.swizzle
        nt_mask = min(self.n_tiles - 1, 3) if swizzle in (4, 8) else 0
        tile_stride = 16 * plan.row_stride
        first_offset = tile_stride * n_tile
        second_offset = first_offset + tile_stride
        if swizzle == 4:
            first_xor = n_tile & nt_mask
            second_xor = (n_tile + 1) & nt_mask
            for chunk in range(4):
                destination = first + 2 * chunk
                asm.inst(
                    f"ds_load_b64 v[{destination}:{destination + 1}], "
                    f"v{plan.chunk_addresses[chunk ^ first_xor]} offset:{first_offset}"
                )
            for chunk in range(4):
                destination = second + 2 * chunk
                asm.inst(
                    f"ds_load_b64 v[{destination}:{destination + 1}], "
                    f"v{plan.chunk_addresses[chunk ^ second_xor]} offset:{second_offset}"
                )
            return 8

        first_address = plan.first_address
        second_address = plan.second_address
        if swizzle == 8 and n_tile > 0 and (nt_mask & 2):
            asm.inst(f"v_xor_b32 v{first_address}, 32, v{first_address}")
            asm.inst(f"v_xor_b32 v{second_address}, 32, v{second_address}")
        second_a0, second_a1 = (
            (second_address, first_address)
            if swizzle == 8 and (nt_mask & 1)
            else (first_address, second_address)
        )
        asm.inst(
            f"ds_load_b128 v[{first}:{first + 3}], "
            f"v{first_address} offset:{first_offset}"
        )
        asm.inst(
            f"ds_load_b128 v[{first + 4}:{first + 7}], "
            f"v{second_address} offset:{first_offset + plan.second_chunk_offset}"
        )
        asm.inst(
            f"ds_load_b128 v[{second}:{second + 3}], "
            f"v{second_a0} offset:{second_offset}"
        )
        asm.inst(
            f"ds_load_b128 v[{second + 4}:{second + 7}], "
            f"v{second_a1} offset:{second_offset + plan.second_chunk_offset}"
        )
        return 4


def emit_interleaved_bf16_wmma_pair(
    asm: Assembly,
    *,
    m_tiles: int,
    n_tile: int,
    first_b: int,
    second_b: int,
    valu_a_base: int,
    first_pair: bool,
    pending_next_loads: int,
    loads_per_tile: int,
    trailing_a_loads: int,
    emit_wmma: Callable[[Assembly, int, int, int, int], None],
) -> None:
    """Issue fine-grained interleaved vmcnt/lgkmcnt waits and WMMA for one N-tile pair.

    Unifies both single-buffered (`pending_next_loads == 0`, SIA3) and
    prefetched (`pending_next_loads > 0`) local-read WMMA pair schedules.
    """
    if first_pair:
        pending_a_loads = 2 * (m_tiles - 1) + trailing_a_loads
        asm.inst(
            f"s_waitcnt vmcnt({pending_a_loads}) "
            f"lgkmcnt({pending_next_loads + loads_per_tile})"
        )
        emit_wmma(asm, 0, n_tile, valu_a_base, first_b)
        asm.inst(f"s_waitcnt lgkmcnt({pending_next_loads})")
        emit_wmma(asm, 0, n_tile + 1, valu_a_base, second_b)
        for m_tile in range(1, m_tiles):
            pending_a_loads -= 2
            asm.inst(f"s_waitcnt vmcnt({pending_a_loads})")
            valu_a = valu_a_base + 8 * m_tile
            emit_wmma(asm, m_tile, n_tile, valu_a, first_b)
            emit_wmma(asm, m_tile, n_tile + 1, valu_a, second_b)
        return

    asm.inst(f"s_waitcnt lgkmcnt({pending_next_loads + loads_per_tile})")
    for m_tile in range(m_tiles):
        emit_wmma(asm, m_tile, n_tile, valu_a_base + 8 * m_tile, first_b)
    asm.inst(f"s_waitcnt lgkmcnt({pending_next_loads})")
    for m_tile in range(m_tiles):
        emit_wmma(asm, m_tile, n_tile + 1, valu_a_base + 8 * m_tile, second_b)


def emit_quad_transpose_bf16_epilogue(
    asm: Assembly,
    *,
    accum_base: int,
    serial: int,
    m_tiles: int,
    n_tiles: int,
    macro_tile0: int,
    macro_tile1: int,
    row_stride_c: int,
    address_reg: int,
    scratch_base: int,
    sgpr_round_const: int,
    sgpr_perm_const: int,
    sgpr_lo_pair_mask: int,
    out_pointer_sgpr: int,
    raises_priority: bool,
    clause_batch_store: bool = False,
    out_srd_sgpr: int | None = None,
) -> None:
    """Store BF16 WMMA C fragments via register-only 4-lane DPP quad transpose (b64).

    Requires `n_tiles % 4 == 0` and 10 dead epilogue VGPRs at `scratch_base..scratch_base+9`.
    Each half-wave packs 4 consecutive `n_tiles` into 4 consecutive BF16 columns
    (8 bytes/lane -> 128B full-cache-line coalesced `b64` stores, 4x fewer stores,
    zero LDS and zero barriers).
    """
    require(n_tiles % 4 == 0, "failed requirement: n_tiles % 4 == 0")
    m_per_wave = 16 * m_tiles
    # Scratch layout (all K-loop VGPRs such as valu_b are dead in epilogue):
    #   s0: quad_perm_sel (live across store loop)
    #   s1, s2: p01, p23
    #   s3, s4: other01, other23
    #   s5, s6: g01, g23
    #   s7: send / recv
    #   s8, s9: out_lo, out_hi (2-VGPR aligned pair if scratch_base + 8 is even.
    #           global_store_b64 / buffer_store_b64 only need consecutive VGPRs on gfx11)
    quad_perm_sel = scratch_base
    p01 = scratch_base + 1
    p23 = scratch_base + 2
    other01 = scratch_base + 3
    other23 = scratch_base + 4
    g01 = scratch_base + 5
    g23 = scratch_base + 6
    dpp_tmp = scratch_base + 7
    out_lo = scratch_base + 8
    out_hi = scratch_base + 9

    asm.comment(
        "Map gfx11 physical C fragments to row-major coalesced b64 quad-transpose stores."
    )
    asm.inst(f"s_mov_b32 s{sgpr_round_const}, 0x7fff")
    asm.inst(f"s_mov_b32 s{sgpr_perm_const}, 0x07060302")
    # Row = wave * m_per_wave + (lane >> 4) + macro_tile0 * s2
    asm.inst(f"v_lshrrev_b32 v{p01}, 5, v{serial}")
    emit_scale_u32(asm, p01, m_per_wave, p01)
    asm.inst(f"v_lshrrev_b32 v{p23}, 4, v{serial}")
    asm.inst(f"v_and_b32 v{p23}, 1, v{p23}")
    asm.inst(f"v_add_nc_u32 v{p01}, v{p01}, v{p23}")
    emit_scale_sgpr_to_vgpr_u32(asm, p23, macro_tile0, 2)
    asm.inst(f"v_add_nc_u32 v{p01}, v{p01}, v{p23}")
    emit_scale_u32(asm, p01, row_stride_c, p01)

    # Col base: s3 * (2 * macro_tile1) + quad_col_bytes
    # quad_col_bytes = ((lane & 3) * 16 + ((lane & 15) >> 2) * 4) * 2
    #                = (lane & 3) * 32 + ((lane & 12) * 2)
    asm.inst(f"v_lshlrev_b32 v{p23}, {(2 * macro_tile1).bit_length() - 1}, s3")
    asm.inst(f"v_add_nc_u32 v{p01}, v{p01}, v{p23}")
    asm.inst(f"v_and_b32 v{p23}, 3, v{serial}")  # lane_q2 in 0..3
    asm.inst(f"v_cmp_gt_u32_e64 s{sgpr_lo_pair_mask}, 2, v{p23}")
    # quad_perm_sel = (lane_q2 & 1) == 0 ? 0x05040100 : 0x03020706
    asm.inst(f"v_and_b32 v{other01}, 1, v{p23}")
    asm.inst(f"v_cmp_eq_u32_e32 vcc_lo, 0, v{other01}")
    asm.inst(f"v_mov_b32 v{other01}, 0x03020706")
    asm.inst(f"v_mov_b32 v{other23}, 0x05040100")
    asm.inst(f"v_cndmask_b32 v{quad_perm_sel}, v{other01}, v{other23}, vcc_lo")

    asm.inst(f"v_lshlrev_b32 v{other01}, 5, v{p23}")  # lane_q2 * 32
    asm.inst(f"v_and_b32 v{other23}, 12, v{serial}")  # (lane_in_half >> 2) * 4
    asm.inst(f"v_lshl_add_u32 v{other01}, v{other23}, 1, v{other01}")
    asm.inst(f"v_add_nc_u32 v{address_reg}, v{p01}, v{other01}")

    round_s = f"s{sgpr_round_const}"
    perm_s = f"s{sgpr_perm_const}"
    n_quads = n_tiles // 4

    def emit_one_quad_transpose(
        m_tile: int, element: int, n_base: int, dst_lo: int, dst_hi: int
    ) -> None:
        base_acc = accum_base + (n_tiles * m_tile + n_base) * 8 + element
        a0 = base_acc
        a1 = base_acc + 8
        a2 = base_acc + 16
        a3 = base_acc + 24
        emit_bf16_rne_batch(
            asm,
            (a0, a1, a2, a3),
            (other01, other23, g01, g23),
            round_const=round_s,
        )
        asm.inst(f"v_perm_b32 v{p01}, v{a1}, v{a0}, {perm_s}")
        asm.inst(f"v_perm_b32 v{p23}, v{a3}, v{a2}, {perm_s}")
        asm.inst(
            f"v_mov_b32_dpp v{other01}, v{p01} quad_perm:[1,0,3,2] "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1"
        )
        asm.inst(
            f"v_mov_b32_dpp v{other23}, v{p23} quad_perm:[1,0,3,2] "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1"
        )
        asm.inst(f"v_perm_b32 v{g01}, v{other01}, v{p01}, v{quad_perm_sel}")
        asm.inst(f"v_perm_b32 v{g23}, v{other23}, v{p23}, v{quad_perm_sel}")
        asm.inst(f"v_cndmask_b32_e64 v{dpp_tmp}, v{g01}, v{g23}, s{sgpr_lo_pair_mask}")
        asm.inst(
            f"v_mov_b32_dpp v{dpp_tmp}, v{dpp_tmp} quad_perm:[2,3,0,1] "
            "row_mask:0xf bank_mask:0xf bound_ctrl:1"
        )
        asm.inst(
            f"v_cndmask_b32_e64 v{dst_lo}, v{dpp_tmp}, v{g01}, s{sgpr_lo_pair_mask}"
        )
        asm.inst(
            f"v_cndmask_b32_e64 v{dst_hi}, v{g23}, v{dpp_tmp}, s{sgpr_lo_pair_mask}"
        )

    def emit_b64_store(vsrc_lo: int, addr_reg: int, byte_offset: int) -> None:
        if out_srd_sgpr is not None:
            emit_buffer_store(
                asm,
                "buffer_store_b64",
                f"v[{vsrc_lo}:{vsrc_lo + 1}]",
                addr_reg,
                out_srd_sgpr,
                0,
                offset=byte_offset,
                offen=True,
            )
        else:
            offset_str = f" offset:{byte_offset}" if byte_offset else ""
            asm.inst(
                f"global_store_b64 v{addr_reg}, v[{vsrc_lo}:{vsrc_lo + 1}], "
                f"s[{out_pointer_sgpr}:{out_pointer_sgpr + 1}]{offset_str}"
            )

    if raises_priority:
        asm.inst("s_setprio 1")
    for m_tile in range(m_tiles):
        for element in range(8):
            if clause_batch_store and n_quads >= 2:
                for q_start in range(0, n_quads, 4):
                    chunk = min(4, n_quads - q_start)
                    packed_regs = tuple(out_lo + 2 * i for i in range(chunk))
                    for i in range(chunk):
                        emit_one_quad_transpose(
                            m_tile,
                            element,
                            4 * (q_start + i),
                            packed_regs[i],
                            packed_regs[i] + 1,
                        )
                    if chunk > 1:
                        asm.inst(f"s_clause {chunk - 1}")
                    for i in range(chunk):
                        emit_b64_store(packed_regs[i], address_reg, 128 * (q_start + i))
            else:
                for q in range(n_quads):
                    emit_one_quad_transpose(m_tile, element, 4 * q, out_lo, out_hi)
                    emit_b64_store(out_lo, address_reg, 128 * q)
            if not (m_tile == m_tiles - 1 and element == 7):
                asm.inst(
                    f"v_add_nc_u32 v{address_reg}, {2 * row_stride_c}, v{address_reg}"
                )
    if raises_priority:
        asm.inst("s_setprio 0")


def emit_narrow_bf16_epilogue(
    asm: Assembly,
    *,
    accum_base: int,
    serial: int,
    m_tiles: int,
    n_tiles: int,
    macro_tile0: int,
    macro_tile1: int,
    row_stride_c: int,
    address_reg: int,
    temporary_base: int,
    out_pointer_sgpr: int,
    raises_priority: bool,
    clause_batch_store: bool,
    out_srd_sgpr: int | None = None,
) -> None:
    """Store BF16 WMMA C fragments element-wise (`d16_hi_b16`) for any `n_tiles`."""
    m_per_wave = 16 * m_tiles
    a = address_reg
    t = temporary_base
    asm.comment("Map gfx11 physical C fragments to row-major grad_input.")
    asm.inst(f"v_lshrrev_b32 v{t}, 5, v{serial}")
    emit_scale_u32(asm, t, m_per_wave, t)
    asm.inst(f"v_lshrrev_b32 v{t + 1}, 4, v{serial}")
    asm.inst(f"v_and_b32 v{t + 1}, 1, v{t + 1}")
    asm.inst(f"v_add_nc_u32 v{t}, v{t}, v{t + 1}")
    emit_scale_sgpr_to_vgpr_u32(asm, t + 1, macro_tile0, 2)
    asm.inst(f"v_add_nc_u32 v{t}, v{t}, v{t + 1}")
    emit_scale_u32(asm, t, row_stride_c, t)
    asm.inst(f"v_lshlrev_b32 v{t + 1}, {(2 * macro_tile1).bit_length() - 1}, s3")
    asm.inst(f"v_add_nc_u32 v{t}, v{t}, v{t + 1}")
    asm.inst(f"v_and_b32 v{t + 1}, 15, v{serial}")
    asm.inst(f"v_lshlrev_b32 v{t + 1}, 1, v{t + 1}")
    asm.inst(f"v_add_nc_u32 v{t}, v{t}, v{t + 1}")
    asm.inst(f"v_mov_b32 v{a}, v{t}")
    if raises_priority:
        asm.inst("s_setprio 1")

    def emit_d16_store(addr: int, accum: int, n_tile: int) -> None:
        if out_srd_sgpr is not None:
            emit_buffer_store(
                asm,
                "buffer_store_d16_hi_b16",
                f"v{accum}",
                addr,
                out_srd_sgpr,
                0,
                offset=32 * n_tile,
                offen=True,
            )
        else:
            asm.inst(
                f"global_store_d16_hi_b16 v{addr}, v{accum}, "
                f"s[{out_pointer_sgpr}:{out_pointer_sgpr + 1}] "
                f"offset:{32 * n_tile}"
            )

    for m_tile in range(m_tiles):
        if clause_batch_store:
            second_address = t + 3
            for element in range(0, 8, 2):
                asm.inst(f"v_add_nc_u32 v{second_address}, {2 * row_stride_c}, v{a}")
                rows = tuple(
                    tuple(
                        accum_base + (n_tiles * m_tile + n_tile) * 8 + row_element
                        for n_tile in range(n_tiles)
                    )
                    for row_element in (element, element + 1)
                )
                for accumulators in rows:
                    for accum in accumulators:
                        emit_bf16_rne(asm, accum, t + 2)
                asm.inst(f"s_clause {2 * n_tiles - 1}")
                for address, accumulators in zip((a, second_address), rows):
                    for n_tile, accum in enumerate(accumulators):
                        emit_d16_store(address, accum, n_tile)
                if not (m_tile == m_tiles - 1 and element == 6):
                    asm.inst(f"v_add_nc_u32 v{a}, {4 * row_stride_c}, v{a}")
            continue
        for element in range(8):
            for n_tile in range(n_tiles):
                accum = accum_base + (n_tiles * m_tile + n_tile) * 8 + element
                emit_bf16_rne(asm, accum, t + 2)
                emit_d16_store(a, accum, n_tile)
            if not (m_tile == m_tiles - 1 and element == 7):
                asm.inst(f"v_add_nc_u32 v{a}, {2 * row_stride_c}, v{a}")
    if raises_priority:
        asm.inst("s_setprio 0")
