// MMB: bf16 WMMA in both directions over prepacked IQ2/IQ3 weight tiles.
// Forward and input-gradient differ only in which weight axis is contracted, so
// one body covers both, and the quantization layout is a `ggml_type` trait.
// Prepacked byte layouts match `torch_ggml_ops/prepack.py`:
// - `d_plane`: `[in_features / 256][out_features]` uint16 fp16 block scales
// - `q_plane`: `[out_features / 16][in_features / 32]` tiles, each starting
//   with an 8B-aligned `[16][8]` payload strip followed by format metadata.

#pragma once

#include "mmb_perm_grids.cuh"

#include "../common/bf16_wmma.cuh"
#include "../common/gguf_types.cuh"
#include "../common/shared_tile.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace torch_ggml_ops::mmb {

using namespace torch_ggml_ops::common;

// One prepacked tile is 16 weight rows by 32 weight columns (one 32-value
// group of each row).
static constexpr int MMB_TILE_ROWS = 16;
static constexpr int MMB_TILE_VALUES = 32;
static constexpr int MMB_PRIMARY_STRIP_BYTES = MMB_TILE_ROWS * 8;

// Canonical GFX11 raw buffer descriptor word 3 (from LLVM AMDGPU
// `getDefaultRsrcDataFormat()`): `UFMT_32_FLOAT` (0x16 << 12) |
// `RESOURCE_LEVEL` (1 << 24) | `OOB_SELECT = 3` (byte range check, 3 << 28).
static constexpr int MMB_GFX11_RAW_RSRC_FLAGS = 0x31016000;

// Keep 32-bit masks/constants in SGPRs so VOP3 instructions stay 64-bit
// instead of expanding to 96-bit inline-literal instructions.
static __device__ __forceinline__ uint32_t sgpr_const(uint32_t value) {
    asm("" : "+s"(value));
    return value;
}

// Deliberately NaN/Inf-free round-to-nearest-even f32-to-bf16 rounding:
// prepacked weights and training activations/gradients remain strictly finite
// (see docs/mmb_f16_tile.md for measured training ranges).
static __device__ __forceinline__ uint32_t mmb_bf16_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    bits += sgpr_const(0x7fffu) + ((bits >> 16) & 1u);
    return bits;
}

static __device__ __forceinline__ uint32_t mmb_bf16_pair(float low, float high) {
    return __builtin_amdgcn_perm(
        mmb_bf16_bits(high), mmb_bf16_bits(low), sgpr_const(0x07060302u));
}

static __device__ __forceinline__ __hip_bfloat16 mmb_bf16(float value) {
    const uint16_t bits = static_cast<uint16_t>(mmb_bf16_bits(value) >> 16);
    __hip_bfloat16 out;
    __builtin_memcpy(&out, &bits, sizeof(bits));
    return out;
}

// 4x4 bf16 transpose within each 4-lane quad (`lane & 3` in {0..3}):
// lane `j` starts with `{[r0, r1], [r2, r3]}` at column `j` and returns
// 4 consecutive bf16 values of row `r_j` across columns `0..3` as `uint2`.
static __device__ __forceinline__ uint2 mmb_quad_transpose_bf16(
        uint32_t p01,
        uint32_t p23,
        uint32_t perm_sel,
        bool lo_pair) {
    const uint32_t other01 = static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(p01), 0xb1, 0xf, 0xf, true));
    const uint32_t other23 = static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(p23), 0xb1, 0xf, 0xf, true));
    const uint32_t g01 = __builtin_amdgcn_perm(other01, p01, perm_sel);
    const uint32_t g23 = __builtin_amdgcn_perm(other23, p23, perm_sel);
    const uint32_t send = lo_pair ? g23 : g01;
    const uint32_t recv = static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(send), 0x4e, 0xf, 0xf, true));
    return make_uint2(lo_pair ? g01 : recv, lo_pair ? recv : g23);
}

// Load a 16-byte `v_perm_b32` selector entry using a 32-bit byte offset from
// the table's scalar base address.
static __device__ __forceinline__ uint4 mmb_load_perm_grid(
        const uint4 * table, uint32_t index) {
    return *reinterpret_cast<const uint4 *>(
        reinterpret_cast<const char *>(table) + (index << 4));
}

// 7-bit IQ2/IQ3 sign code with parity placed at bit 7. Upper bits of the
// popcount (bits 8..9) are harmless because `mmb_expand_sign_masks` only reads
// bits 15 and 31 after shifts <= 6.
static __device__ __forceinline__ uint32_t mmb_ksigns_raw(uint32_t code7) {
    return (static_cast<uint32_t>(__popc(code7)) << 7) | code7;
}

// Build the 3-magnitude bf16 palette for IQ2_S / IQ2_XS / IQ2_XXS:
//   p0 = {bf16(25*db) [bytes 3:2], bf16(8*db) [bytes 1:0]}
//   p1 = {bf16(43*db) [bytes 7:6], unused [bytes 5:4]}
static __device__ __forceinline__ void mmb_iq2_palette(
        float db, uint32_t & p0, uint32_t & p1) {
    p0 = mmb_bf16_pair(db * 8.0f, db * 25.0f);
    p1 = mmb_bf16_bits(db * 43.0f);
}

// Select 8 bf16 magnitudes from `{p1, p0}` via `v_perm_b32` and apply 8 sign
// bits via `v_bfi_b32` with SGPR mask `0x80008000` (all palette values are >= 0).
// The inline barriers on `t` and `m3` stop LLVM from folding shifts into
// quarter-rate 96-bit `v_mul_lo_u32` instructions.
static __device__ __forceinline__ uint4 mmb_apply_iq2_group(
        uint32_t p0,
        uint32_t p1,
        uint4 sel,
        uint32_t signs) {
    uint32_t t = signs << 9;
    asm("" : "+v"(t));
    uint32_t m3 = (signs << 24) | t;
    asm("" : "+v"(m3));
    const uint32_t m2 = m3 << 2;
    const uint32_t m1 = m3 << 4;
    const uint32_t m0 = m3 << 6;
    const uint32_t smask = sgpr_const(0x80008000u);
    auto apply = [&](uint32_t m, uint32_t s) {
        const uint32_t mag = __builtin_amdgcn_perm(p1, p0, s);
        return (smask & m) | (~smask & mag);
    };
    return make_uint4(
        apply(m0, sel.x), apply(m1, sel.y), apply(m2, sel.z), apply(m3, sel.w));
}

// Build the 8-magnitude bf16 palette for IQ3_XXS split into two 64-bit banks:
//   {lo1, lo0} = {28, 20, 12, 4} * db
//   {hi1, hi0} = {62, 52, 44, 36} * db
static __device__ __forceinline__ void mmb_iq3_palette(
        float db,
        uint32_t & lo0,
        uint32_t & lo1,
        uint32_t & hi0,
        uint32_t & hi1) {
    lo0 = mmb_bf16_pair(db * 4.0f, db * 12.0f);
    lo1 = mmb_bf16_pair(db * 20.0f, db * 28.0f);
    hi0 = mmb_bf16_pair(db * 36.0f, db * 44.0f);
    hi1 = mmb_bf16_pair(db * 52.0f, db * 62.0f);
}

static __device__ __forceinline__ uint4 mmb_apply_iq3_group(
        uint32_t lo0,
        uint32_t lo1,
        uint32_t hi0,
        uint32_t hi1,
        uint4 sa,
        uint4 sb,
        uint32_t signs) {
    uint32_t t = signs << 9;
    asm("" : "+v"(t));
    uint32_t m3 = (signs << 24) | t;
    asm("" : "+v"(m3));
    const uint32_t m2 = m3 << 2;
    const uint32_t m1 = m3 << 4;
    const uint32_t m0 = m3 << 6;
    const uint32_t smask = sgpr_const(0x80008000u);
    auto apply = [&](uint32_t m, uint32_t slo, uint32_t shi) {
        const uint32_t mag = __builtin_amdgcn_perm(lo1, lo0, slo) |
            __builtin_amdgcn_perm(hi1, hi0, shi);
        return (smask & m) | (~smask & mag);
    };
    return make_uint4(
        apply(m0, sa.x, sa.y),
        apply(m1, sa.z, sa.w),
        apply(m2, sb.x, sb.y),
        apply(m3, sb.z, sb.w));
}

// IQ2_S: 128 B [16][8] payload (`[q0,q1,s0,s1, q2,q3,s2,s3]`) + 32 B [16][2]
// (`[qh, scales]`). Streams each 8-value group (`uint4`) directly to LDS so
// neither `values[16]` nor both groups' outputs stay live simultaneously.
template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_s_half_from_words(
        uint32_t word,
        uint32_t qh4,
        uint32_t scale,
        float d,
        int half,
        StoreGroup && store_group) {
    const uint32_t idx0 = (word & 0xffu) | ((qh4 & 0x03u) << 8);
    const uint32_t idx1 = ((word >> 8) & 0xffu) | (((qh4 >> 2) & 0x03u) << 8);
    const uint4 sel0 = mmb_load_perm_grid(iq2s_perm_grid, idx0);
    const uint4 sel1 = mmb_load_perm_grid(iq2s_perm_grid, idx1);
    const float db = d * fmaf(static_cast<float>(scale), 0.25f, 0.125f);
    uint32_t p0;
    uint32_t p1;
    mmb_iq2_palette(db, p0, p1);
    store_group(half, 0, mmb_apply_iq2_group(p0, p1, sel0, (word >> 16) & 0xffu));
    store_group(half, 1, mmb_apply_iq2_group(p0, p1, sel1, word >> 24));
}

template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_s_row_half(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        int half,
        StoreGroup && store_group) {
    const uint32_t word = *reinterpret_cast<const uint32_t *>(
        q_plane + (tile_offset + row_in_tile * 8u + static_cast<uint32_t>(half) * 4u));
    const uint32_t meta = *reinterpret_cast<const uint16_t *>(
        q_plane + (tile_offset + MMB_PRIMARY_STRIP_BYTES + row_in_tile * 2u));
    const uint32_t qh4 = (meta >> (4 * half)) & 0x0fu;
    const uint32_t scale = (meta >> (8 + 4 * half)) & 0x0fu;
    mmb_decode_iq2_s_half_from_words(word, qh4, scale, d, half, store_group);
}

template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_s_slot(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        StoreGroup && store_group) {
    const uint64_t words = *reinterpret_cast<const uint64_t *>(
        q_plane + (tile_offset + row_in_tile * 8u));
    const uint32_t meta = *reinterpret_cast<const uint16_t *>(
        q_plane + (tile_offset + MMB_PRIMARY_STRIP_BYTES + row_in_tile * 2u));
    mmb_decode_iq2_s_half_from_words(
        static_cast<uint32_t>(words), meta & 0x0fu, (meta >> 8) & 0x0fu, d, 0, store_group);
    mmb_decode_iq2_s_half_from_words(
        static_cast<uint32_t>(words >> 32), (meta >> 4) & 0x0fu, meta >> 12, d, 1, store_group);
}

// IQ2_XXS: 128 B [16][8] (`indices[4], sign_word(4)`), one `db` per 32 values.
template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_xxs_row_half(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        int half,
        StoreGroup && store_group) {
    const uint64_t row = *reinterpret_cast<const uint64_t *>(
        q_plane + (tile_offset + row_in_tile * 8u));
    const uint32_t indices = static_cast<uint32_t>(row);
    const uint32_t sign_word = static_cast<uint32_t>(row >> 32);
    const uint32_t idx0 = (indices >> (16 * half)) & 0xffu;
    const uint32_t idx1 = (indices >> (16 * half + 8)) & 0xffu;
    const uint4 sel0 = mmb_load_perm_grid(iq2xxs_perm_grid, idx0);
    const uint4 sel1 = mmb_load_perm_grid(iq2xxs_perm_grid, idx1);
    const float db = d * fmaf(static_cast<float>(sign_word >> 28), 0.25f, 0.125f);
    uint32_t p0;
    uint32_t p1;
    mmb_iq2_palette(db, p0, p1);
    const uint32_t s0 = mmb_ksigns_raw((sign_word >> (14 * half)) & 0x7fu);
    const uint32_t s1 = mmb_ksigns_raw((sign_word >> (14 * half + 7)) & 0x7fu);
    store_group(half, 0, mmb_apply_iq2_group(p0, p1, sel0, s0));
    store_group(half, 1, mmb_apply_iq2_group(p0, p1, sel1, s1));
}

template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_xxs_slot(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        StoreGroup && store_group) {
    const uint64_t row = *reinterpret_cast<const uint64_t *>(
        q_plane + (tile_offset + row_in_tile * 8u));
    const uint32_t indices = static_cast<uint32_t>(row);
    const uint32_t sign_word = static_cast<uint32_t>(row >> 32);
    const float db = d * fmaf(static_cast<float>(sign_word >> 28), 0.25f, 0.125f);
    uint32_t p0;
    uint32_t p1;
    mmb_iq2_palette(db, p0, p1);
    {
        const uint4 sel0 = mmb_load_perm_grid(iq2xxs_perm_grid, indices & 0xffu);
        const uint4 sel1 = mmb_load_perm_grid(iq2xxs_perm_grid, (indices >> 8) & 0xffu);
        store_group(0, 0, mmb_apply_iq2_group(p0, p1, sel0, mmb_ksigns_raw(sign_word & 0x7fu)));
        store_group(0, 1, mmb_apply_iq2_group(p0, p1, sel1, mmb_ksigns_raw((sign_word >> 7) & 0x7fu)));
    }
    {
        const uint4 sel2 = mmb_load_perm_grid(iq2xxs_perm_grid, (indices >> 16) & 0xffu);
        const uint4 sel3 = mmb_load_perm_grid(iq2xxs_perm_grid, indices >> 24);
        store_group(1, 0, mmb_apply_iq2_group(p0, p1, sel2, mmb_ksigns_raw((sign_word >> 14) & 0x7fu)));
        store_group(1, 1, mmb_apply_iq2_group(p0, p1, sel3, mmb_ksigns_raw((sign_word >> 21) & 0x7fu)));
    }
}

// IQ2_XS: 128 B [16][8] words + 16 B [16][1] scale strip.
template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_xs_half_from_word(
        uint32_t words,
        uint32_t scale,
        float d,
        int half,
        StoreGroup && store_group) {
    const uint32_t w0 = words & 0xffffu;
    const uint32_t w1 = words >> 16;
    const uint4 sel0 = mmb_load_perm_grid(iq2xs_perm_grid, w0 & 511u);
    const uint4 sel1 = mmb_load_perm_grid(iq2xs_perm_grid, w1 & 511u);
    const float db = d * fmaf(static_cast<float>(scale), 0.25f, 0.125f);
    uint32_t p0;
    uint32_t p1;
    mmb_iq2_palette(db, p0, p1);
    store_group(half, 0, mmb_apply_iq2_group(p0, p1, sel0, mmb_ksigns_raw(w0 >> 9)));
    store_group(half, 1, mmb_apply_iq2_group(p0, p1, sel1, mmb_ksigns_raw(w1 >> 9)));
}

template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_xs_row_half(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        int half,
        StoreGroup && store_group) {
    const uint32_t words = *reinterpret_cast<const uint32_t *>(
        q_plane + (tile_offset + row_in_tile * 8u + static_cast<uint32_t>(half) * 4u));
    const uint32_t scales = static_cast<uint8_t>(
        q_plane[tile_offset + MMB_PRIMARY_STRIP_BYTES + row_in_tile]);
    mmb_decode_iq2_xs_half_from_word(words, (scales >> (4 * half)) & 0x0fu, d, half, store_group);
}

template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq2_xs_slot(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        StoreGroup && store_group) {
    const uint64_t words = *reinterpret_cast<const uint64_t *>(
        q_plane + (tile_offset + row_in_tile * 8u));
    const uint32_t scales = static_cast<uint8_t>(
        q_plane[tile_offset + MMB_PRIMARY_STRIP_BYTES + row_in_tile]);
    mmb_decode_iq2_xs_half_from_word(
        static_cast<uint32_t>(words), scales & 0x0fu, d, 0, store_group);
    mmb_decode_iq2_xs_half_from_word(
        static_cast<uint32_t>(words >> 32), scales >> 4, d, 1, store_group);
}

// IQ3_XXS: 128 B [16][8] indices + 64 B [16][4] sign_word, one `db` per 32 values.
template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq3_xxs_row_half(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        int half,
        StoreGroup && store_group) {
    const uint32_t indices = *reinterpret_cast<const uint32_t *>(
        q_plane + (tile_offset + row_in_tile * 8u + static_cast<uint32_t>(half) * 4u));
    const uint32_t sign_word = *reinterpret_cast<const uint32_t *>(
        q_plane + (tile_offset + MMB_PRIMARY_STRIP_BYTES + row_in_tile * 4u));
    const float db = d * fmaf(static_cast<float>(sign_word >> 28), 0.5f, 0.25f);
    uint32_t lo0;
    uint32_t lo1;
    uint32_t hi0;
    uint32_t hi1;
    mmb_iq3_palette(db, lo0, lo1, hi0, hi1);
    {
        const uint4 s0a = mmb_load_perm_grid(iq3xxs_perm_grid, indices & 0xffu);
        const uint4 s0b = mmb_load_perm_grid(iq3xxs_perm_grid, (indices >> 8) & 0xffu);
        store_group(half, 0, mmb_apply_iq3_group(
            lo0, lo1, hi0, hi1, s0a, s0b, mmb_ksigns_raw((sign_word >> (14 * half)) & 0x7fu)));
    }
    {
        const uint4 s1a = mmb_load_perm_grid(iq3xxs_perm_grid, (indices >> 16) & 0xffu);
        const uint4 s1b = mmb_load_perm_grid(iq3xxs_perm_grid, indices >> 24);
        store_group(half, 1, mmb_apply_iq3_group(
            lo0, lo1, hi0, hi1, s1a, s1b, mmb_ksigns_raw((sign_word >> (14 * half + 7)) & 0x7fu)));
    }
}

template <typename StoreGroup>
static __device__ __forceinline__ void mmb_decode_iq3_xxs_slot(
        const char * __restrict__ q_plane,
        uint32_t tile_offset,
        uint32_t row_in_tile,
        float d,
        StoreGroup && store_group) {
    const uint64_t idx64 = *reinterpret_cast<const uint64_t *>(
        q_plane + (tile_offset + row_in_tile * 8u));
    const uint32_t sign_word = *reinterpret_cast<const uint32_t *>(
        q_plane + (tile_offset + MMB_PRIMARY_STRIP_BYTES + row_in_tile * 4u));
    const uint32_t idx_lo = static_cast<uint32_t>(idx64);
    const uint32_t idx_hi = static_cast<uint32_t>(idx64 >> 32);
    const float db = d * fmaf(static_cast<float>(sign_word >> 28), 0.5f, 0.25f);
    uint32_t lo0;
    uint32_t lo1;
    uint32_t hi0;
    uint32_t hi1;
    mmb_iq3_palette(db, lo0, lo1, hi0, hi1);
    {
        const uint4 s0a = mmb_load_perm_grid(iq3xxs_perm_grid, idx_lo & 0xffu);
        const uint4 s0b = mmb_load_perm_grid(iq3xxs_perm_grid, (idx_lo >> 8) & 0xffu);
        store_group(0, 0, mmb_apply_iq3_group(
            lo0, lo1, hi0, hi1, s0a, s0b, mmb_ksigns_raw(sign_word & 0x7fu)));
    }
    {
        const uint4 s1a = mmb_load_perm_grid(iq3xxs_perm_grid, (idx_lo >> 16) & 0xffu);
        const uint4 s1b = mmb_load_perm_grid(iq3xxs_perm_grid, idx_lo >> 24);
        store_group(0, 1, mmb_apply_iq3_group(
            lo0, lo1, hi0, hi1, s1a, s1b, mmb_ksigns_raw((sign_word >> 7) & 0x7fu)));
    }
    {
        const uint4 s2a = mmb_load_perm_grid(iq3xxs_perm_grid, idx_hi & 0xffu);
        const uint4 s2b = mmb_load_perm_grid(iq3xxs_perm_grid, (idx_hi >> 8) & 0xffu);
        store_group(1, 0, mmb_apply_iq3_group(
            lo0, lo1, hi0, hi1, s2a, s2b, mmb_ksigns_raw((sign_word >> 14) & 0x7fu)));
    }
    {
        const uint4 s3a = mmb_load_perm_grid(iq3xxs_perm_grid, (idx_hi >> 16) & 0xffu);
        const uint4 s3b = mmb_load_perm_grid(iq3xxs_perm_grid, idx_hi >> 24);
        store_group(1, 1, mmb_apply_iq3_group(
            lo0, lo1, hi0, hi1, s3a, s3b, mmb_ksigns_raw((sign_word >> 21) & 0x7fu)));
    }
}

template <ggml_type QUANT>
struct mmb_format;

template <>
struct mmb_format<GGML_TYPE_IQ2_S> {
    static constexpr uint32_t TILE_BYTES = MMB_TILE_ROWS * 10;

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, int half, StoreGroup && store_group) {
        mmb_decode_iq2_s_row_half(q_plane, tile_offset, row_in_tile, d, half, store_group);
    }

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_slot(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, StoreGroup && store_group) {
        mmb_decode_iq2_s_slot(q_plane, tile_offset, row_in_tile, d, store_group);
    }
};

template <>
struct mmb_format<GGML_TYPE_IQ2_XXS> {
    static constexpr uint32_t TILE_BYTES = MMB_TILE_ROWS * 8;

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, int half, StoreGroup && store_group) {
        mmb_decode_iq2_xxs_row_half(q_plane, tile_offset, row_in_tile, d, half, store_group);
    }

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_slot(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, StoreGroup && store_group) {
        mmb_decode_iq2_xxs_slot(q_plane, tile_offset, row_in_tile, d, store_group);
    }
};

template <>
struct mmb_format<GGML_TYPE_IQ2_XS> {
    static constexpr uint32_t TILE_BYTES = MMB_TILE_ROWS * 9;

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, int half, StoreGroup && store_group) {
        mmb_decode_iq2_xs_row_half(q_plane, tile_offset, row_in_tile, d, half, store_group);
    }

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_slot(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, StoreGroup && store_group) {
        mmb_decode_iq2_xs_slot(q_plane, tile_offset, row_in_tile, d, store_group);
    }
};

template <>
struct mmb_format<GGML_TYPE_IQ3_XXS> {
    static constexpr uint32_t TILE_BYTES = MMB_TILE_ROWS * 12;

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, int half, StoreGroup && store_group) {
        mmb_decode_iq3_xxs_row_half(q_plane, tile_offset, row_in_tile, d, half, store_group);
    }

    template <typename StoreGroup>
    static __device__ __forceinline__ void decode_slot(
            const char * __restrict__ q_plane, uint32_t tile_offset,
            uint32_t row_in_tile, float d, StoreGroup && store_group) {
        mmb_decode_iq3_xxs_slot(q_plane, tile_offset, row_in_tile, d, store_group);
    }
};

// Unified MMB body parameterized by direction (`FORWARD`), prepacked quant type
// (`QUANT`), bank structure (`BANKS`, `BANK_IN_GRID`), and tile geometry.
template <
    bool FORWARD,
    int OUT_FEATURES,
    int IN_FEATURES,
    int STAGES,
    bool SKIP_INACTIVE_M,
    int K_STAGE,
    int N_TILES,
    int THREADS,
    int PADDING,
    int M_TILES_PER_WAVE,
    int SWIZZLE,
    int GRAIN,
    bool A_ALL_K,
    int BANKS,
    bool BANK_IN_GRID,
    ggml_type QUANT>
static __device__ __forceinline__ void grouped_mmb_body(
        const __hip_bfloat16 * __restrict__ activations_first,
        const __hip_bfloat16 * __restrict__ activations_second,
        const char * __restrict__ prepacked_first,
        const char * __restrict__ prepacked_second,
        __hip_bfloat16 * __restrict__ output_first,
        __hip_bfloat16 * __restrict__ output_second,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    constexpr int WRITTEN = FORWARD ? OUT_FEATURES : IN_FEATURES;
    constexpr int CONTRACTED = FORWARD ? IN_FEATURES : OUT_FEATURES;
    constexpr int K = K_STAGE;
    constexpr int COLUMNS = N_TILES * WMMA_N;
    constexpr int ITERATIONS = CONTRACTED / K;
    constexpr int M_TILES = M_TILES_PER_WAVE;
    constexpr uint32_t TILE_BYTES = mmb_format<QUANT>::TILE_BYTES;
    constexpr uint32_t TILE_COLS = static_cast<uint32_t>(IN_FEATURES / MMB_TILE_VALUES);
    constexpr uint32_t D_PLANE_BYTES =
        static_cast<uint32_t>(OUT_FEATURES * (IN_FEATURES / 256) * 2);

    static_assert(STAGES >= 2, "MMB requires at least two LDS stages");
    static_assert(IN_FEATURES % 256 == 0, "IN_FEATURES must be a multiple of 256");
    static_assert(OUT_FEATURES % MMB_TILE_ROWS == 0, "OUT_FEATURES must divide 16");
    static_assert(K % 16 == 0 && CONTRACTED % K == 0, "CONTRACTED must divide K_STAGE");
    static_assert(WRITTEN % COLUMNS == 0, "WRITTEN must divide output column tile");
    static_assert(FORWARD || (256 % COLUMNS == 0), "backward column tile must stay within one 256-value block");
    static_assert(THREADS > 0 && THREADS % WMMA_WAVE_SIZE == 0);
    static_assert(BANKS == 1 || BANKS == 2, "BANKS must be 1 or 2");

    using tile_type = shared_bf16_tile<COLUMNS, K, PADDING, SWIZZLE, GRAIN>;

    const int task = blockIdx.y;
    if (task >= task_count[0]) {
        return;
    }
    const int expert = task_experts[task];
    const int row_start = task_row_starts[task];
    const int row_end = task_row_ends[task];
    if (expert < 0 || row_start < 0 || row_end <= row_start) {
        return;
    }

    constexpr bool FUSED = BANKS == 2 && !BANK_IN_GRID;
    constexpr int TILE_BANKS = FUSED ? 2 : 1;
    const int bank = BANK_IN_GRID ? (blockIdx.x & 1) : 0;
    const int panel = BANK_IN_GRID ? (blockIdx.x >> 1) : blockIdx.x;
    const int written_start = panel * COLUMNS;
    const int task_rows = row_end - row_start;

    // Workgroup-uniform scalar base pointers (preserve global addrspace via
    // direct ternaries on kernel params rather than local pointer arrays).
    const int64_t expert_offset = static_cast<int64_t>(expert) * bytes_per_expert;
    const char * __restrict__ expert0 =
        (BANK_IN_GRID && bank != 0 ? prepacked_second : prepacked_first) + expert_offset;
    const char * __restrict__ expert1 = prepacked_second + expert_offset;
    const uint16_t * __restrict__ d_plane0 =
        reinterpret_cast<const uint16_t *>(expert0);
    const uint16_t * __restrict__ d_plane1 =
        reinterpret_cast<const uint16_t *>(expert1);
    const char * __restrict__ q_plane0 = expert0 + D_PLANE_BYTES;
    const char * __restrict__ q_plane1 = expert1 + D_PLANE_BYTES;

    const int64_t act_task_offset = static_cast<int64_t>(row_start) * CONTRACTED;
    const __hip_bfloat16 * __restrict__ task_act0 = activations_first + act_task_offset;
    const __hip_bfloat16 * __restrict__ task_act1 = activations_second + act_task_offset;

    const int wave = __builtin_amdgcn_readfirstlane(
        static_cast<int>(threadIdx.x) / WMMA_WAVE_SIZE);
    const int lane = static_cast<int>(threadIdx.x) & (WMMA_WAVE_SIZE - 1);
    const int m_per_wave = M_TILES * WMMA_M;
    const int wave_local_row_start = wave * m_per_wave;
    const bool wave_has_rows = wave_local_row_start < task_rows;
    const int a_local_row_base = wave_local_row_start + wmma_ab_lane_index(lane);

    __shared__ tile_type tiles[TILE_BANKS][STAGES];

    constexpr int HALVES_PER_SLOT = MMB_TILE_VALUES / 16;
    constexpr int DECODE_SLOTS = COLUMNS * K / MMB_TILE_VALUES;
    constexpr int DECODE_UNITS = DECODE_SLOTS * HALVES_PER_SLOT;
    constexpr int DECODE_PASSES = (DECODE_UNITS + THREADS - 1) / THREADS;
    constexpr int WRITTEN_RUNS = COLUMNS / MMB_TILE_VALUES;
    constexpr int STAGE_RUNS = K / MMB_TILE_VALUES;
    static_assert(
        DECODE_SLOTS * MMB_TILE_VALUES == COLUMNS * K,
        "the slots must cover the stage exactly");

    // One full 32-value slot per thread whenever total slots across active
    // banks match `THREADS` (covers both single-forward `k64` and pair-backward).
    constexpr bool WIDE_DECODE = DECODE_SLOTS * TILE_BANKS == THREADS;
    // Coalesce backward tile/scale loads along `K` whenever rows are unswizzled
    // (`PADDING > 0`, where 2x2 DPP `ds_store_b32` halves LDS stores with no
    // swizzle math) or wide `N_TILES >= 8` (4 written runs).
    constexpr bool BWD_COALESCED = !FORWARD && (PADDING > 0 || N_TILES >= 8);
    constexpr bool BWD_TRANSPOSE_2X2 = !FORWARD && (PADDING > 0);
    const uint32_t bwd_pair_sel =
        (lane & 1) == 0 ? 0x05040100u : 0x03020706u;

    auto bwd_slot_coords = [&](int slot, int & written_run, int & local_contracted) {
        if constexpr (BWD_COALESCED) {
            written_run = slot / K;
            local_contracted = slot % K;
        } else {
            written_run = slot % WRITTEN_RUNS;
            local_contracted = slot / WRITTEN_RUNS;
        }
    };

    auto store_group = [&](int slot, int half, int group, uint4 packed,
                           tile_type & tile) {
        if constexpr (FORWARD) {
            const int local_written = slot / STAGE_RUNS;
            const int local_contracted = (slot % STAGE_RUNS) * MMB_TILE_VALUES;
            tile.store_row_8(
                local_written, local_contracted + 16 * half + 8 * group, packed);
        } else if constexpr (BWD_TRANSPOSE_2X2) {
            int written_run;
            int local_contracted;
            bwd_slot_coords(slot, written_run, local_contracted);
            const int row_base =
                written_run * MMB_TILE_VALUES + 16 * half + 8 * group;
            const int col_even = local_contracted & ~1;
            const int row_parity = lane & 1;
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t other = static_cast<uint32_t>(
                    __builtin_amdgcn_mov_dpp(
                        static_cast<int>(words[p]), 0xb1, 0xf, 0xf, true));
                const uint32_t pair =
                    __builtin_amdgcn_perm(other, words[p], bwd_pair_sel);
                *reinterpret_cast<uint32_t *>(
                    tile.values +
                    tile_type::physical_index(
                        row_base + 2 * p + row_parity, col_even)) = pair;
            }
        } else {
            int written_run;
            int local_contracted;
            bwd_slot_coords(slot, written_run, local_contracted);
            const int local_written =
                written_run * MMB_TILE_VALUES + 16 * half + 8 * group;
            __hip_bfloat16 values[8];
            __builtin_memcpy(values, &packed, sizeof(values));
#pragma unroll
            for (int index = 0; index < 8; ++index) {
                tile.at(local_written + index, local_contracted) = values[index];
            }
        }
    };

    auto tile_byte_offset = [&](int weight_row, int weight_column) -> uint32_t {
        const uint32_t tile_idx =
            static_cast<uint32_t>(weight_row / MMB_TILE_ROWS) * TILE_COLS +
            static_cast<uint32_t>(weight_column / MMB_TILE_VALUES);
        return tile_idx * TILE_BYTES;
    };

    // Forward caches `d` across all K-stages sharing a 256-value block because
    // each thread's `weight_row` is loop-invariant. For `K = 512`, both `d`
    // values are preloaded once before the loop.
    constexpr bool PRELOAD_TWO_D =
        FORWARD && CONTRACTED == 512 && (WIDE_DECODE || DECODE_PASSES == 1);
    constexpr bool CACHE_FORWARD_D =
        FORWARD && !PRELOAD_TWO_D && (WIDE_DECODE || DECODE_PASSES == 1) && (256 % K == 0);
    float preloaded_d0 = 0.0f;
    float preloaded_d1 = 0.0f;
    float cached_d = 0.0f;
    const uint32_t forward_cached_row = static_cast<uint32_t>(
        written_start +
        (WIDE_DECODE
             ? static_cast<int>(threadIdx.x) / STAGE_RUNS
             : (static_cast<int>(threadIdx.x) / HALVES_PER_SLOT) / STAGE_RUNS));
    if constexpr (PRELOAD_TWO_D) {
        const char * __restrict__ dp0 = reinterpret_cast<const char *>(d_plane0);
        preloaded_d0 = __half2float(__ushort_as_half(
            *reinterpret_cast<const uint16_t *>(dp0 + (forward_cached_row << 1))));
        preloaded_d1 = __half2float(__ushort_as_half(
            *reinterpret_cast<const uint16_t *>(
                dp0 + ((static_cast<uint32_t>(OUT_FEATURES) + forward_cached_row) << 1))));
    } else if constexpr (CACHE_FORWARD_D) {
        const char * __restrict__ dp0 = reinterpret_cast<const char *>(d_plane0);
        cached_d = __half2float(__ushort_as_half(
            *reinterpret_cast<const uint16_t *>(dp0 + (forward_cached_row << 1))));
    }

    // For backward, all columns in a panel lie in the same 256-value block.
    const uint32_t bwd_d_base =
        static_cast<uint32_t>(written_start / 256) * static_cast<uint32_t>(OUT_FEATURES);

    auto load_d_for = [&](int tile_bank, int weight_row, int weight_column) -> float {
        if constexpr (PRELOAD_TWO_D) {
            return (weight_column < 256) ? preloaded_d0 : preloaded_d1;
        } else if constexpr (CACHE_FORWARD_D) {
            return cached_d;
        } else {
            const uint32_t k256_off = FORWARD
                ? static_cast<uint32_t>(weight_column / 256) *
                    static_cast<uint32_t>(OUT_FEATURES)
                : bwd_d_base;
            const uint32_t idx = k256_off + static_cast<uint32_t>(weight_row);
            const char * __restrict__ dp = reinterpret_cast<const char *>(
                (FUSED && tile_bank != 0) ? d_plane1 : d_plane0);
            const uint16_t raw = *reinterpret_cast<const uint16_t *>(dp + (idx << 1));
            return __half2float(__ushort_as_half(raw));
        }
    };

    auto maybe_refresh_forward_d = [&](int iteration) {
        if constexpr (CACHE_FORWARD_D) {
            constexpr int STEPS_PER_BLOCK = 256 / K;
            if ((iteration & (STEPS_PER_BLOCK - 1)) == 0) {
                const uint32_t idx =
                    static_cast<uint32_t>(iteration / STEPS_PER_BLOCK) *
                        static_cast<uint32_t>(OUT_FEATURES) +
                    forward_cached_row;
                const char * __restrict__ dp0 = reinterpret_cast<const char *>(d_plane0);
                cached_d = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t *>(dp0 + (idx << 1))));
            }
        }
    };

    auto decode_slot_into = [&](int slot, int iteration, int tile_bank,
                                tile_type & tile) {
        int weight_row;
        int weight_column;
        if constexpr (FORWARD) {
            weight_row = written_start + slot / STAGE_RUNS;
            weight_column = iteration * K + (slot % STAGE_RUNS) * MMB_TILE_VALUES;
        } else {
            int written_run;
            int local_contracted;
            bwd_slot_coords(slot, written_run, local_contracted);
            weight_row = iteration * K + local_contracted;
            weight_column = written_start + written_run * MMB_TILE_VALUES;
        }
        const char * __restrict__ qp = (FUSED && tile_bank != 0) ? q_plane1 : q_plane0;
        const uint32_t toff = tile_byte_offset(weight_row, weight_column);
        const uint32_t row_in_tile = static_cast<uint32_t>(weight_row % MMB_TILE_ROWS);
        const float d = load_d_for(tile_bank, weight_row, weight_column);
        mmb_format<QUANT>::decode_slot(
            qp, toff, row_in_tile, d,
            [&](int half, int group, uint4 packed) {
                store_group(slot, half, group, packed, tile);
            });
    };

    auto decode_unit_into = [&](int unit, int iteration, int tile_bank,
                                tile_type & tile) {
        const int slot = BWD_COALESCED ? (unit % DECODE_SLOTS) : (unit / HALVES_PER_SLOT);
        const int half = BWD_COALESCED ? (unit / DECODE_SLOTS) : (unit % HALVES_PER_SLOT);
        int weight_row;
        int weight_column;
        if constexpr (FORWARD) {
            weight_row = written_start + slot / STAGE_RUNS;
            weight_column = iteration * K + (slot % STAGE_RUNS) * MMB_TILE_VALUES;
        } else {
            int written_run;
            int local_contracted;
            bwd_slot_coords(slot, written_run, local_contracted);
            weight_row = iteration * K + local_contracted;
            weight_column = written_start + written_run * MMB_TILE_VALUES;
        }
        const char * __restrict__ qp = (FUSED && tile_bank != 0) ? q_plane1 : q_plane0;
        const uint32_t toff = tile_byte_offset(weight_row, weight_column);
        const uint32_t row_in_tile = static_cast<uint32_t>(weight_row % MMB_TILE_ROWS);
        const float d = load_d_for(tile_bank, weight_row, weight_column);
        mmb_format<QUANT>::decode_row_half(
            qp, toff, row_in_tile, d, half,
            [&](int h, int group, uint4 packed) {
                store_group(slot, h, group, packed, tile);
            });
    };

    auto decode_all = [&](int iteration, int stage) {
        if constexpr (WIDE_DECODE) {
            if constexpr (FUSED) {
                const int decode_bank = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(threadIdx.x) / DECODE_SLOTS);
                const int slot = static_cast<int>(threadIdx.x) % DECODE_SLOTS;
                decode_slot_into(slot, iteration, decode_bank, tiles[decode_bank][stage]);
            } else {
                decode_slot_into(static_cast<int>(threadIdx.x), iteration, 0, tiles[0][stage]);
            }
        } else {
#pragma unroll
            for (int tb = 0; tb < TILE_BANKS; ++tb) {
#pragma unroll
                for (int pass = 0; pass < DECODE_PASSES; ++pass) {
                    const int unit = threadIdx.x + pass * THREADS;
                    if constexpr (DECODE_UNITS % THREADS == 0) {
                        decode_unit_into(unit, iteration, FUSED ? tb : 0, tiles[tb][stage]);
                    } else if (unit < DECODE_UNITS) {
                        decode_unit_into(unit, iteration, FUSED ? tb : 0, tiles[tb][stage]);
                    }
                }
            }
        }
    };

    constexpr int A_FRAGMENTS = A_ALL_K ? K / 16 : 1;
    bf16_fragment a[A_FRAGMENTS][M_TILES];

    // Precompute 32-bit byte offsets of each m-tile's clamped row within
    // the task's scalar base `task_act` (avoids 64-bit `v_add_co` in loop).
    uint32_t a_row_byte_offset[M_TILES];
#pragma unroll
    for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
        const int local_row = min(a_local_row_base + m_tile * WMMA_M, task_rows - 1);
        a_row_byte_offset[m_tile] =
            static_cast<uint32_t>(local_row) * static_cast<uint32_t>(CONTRACTED * 2);
    }

    // Use raw buffer resource loads where scalar `soffset` + 32-bit `voffset`
    // removes 64-bit address pairs (single-bank backward, `aux=0`) or adds
    // MALL no-allocate (`dlc`, `aux=4`) when activations fit inside 4 MiB L2
    // (`s3` single forward and `mt1` pair forward).
    constexpr int BUF_LOAD_A_AUX =
        (!FORWARD && !FUSED) ? 0
        : (FORWARD && !BANK_IN_GRID && N_TILES == 4 && STAGES == 3) ? 4
        : (FORWARD && BANK_IN_GRID && M_TILES == 1) ? 4
        : -1;
    const uint32_t act_task_bytes =
        static_cast<uint32_t>(task_rows) * static_cast<uint32_t>(CONTRACTED * 2);

    auto load_a_slice = [&](int iteration, int tile_bank, int k_tile, int dst_slot) {
        if constexpr (BUF_LOAD_A_AUX >= 0) {
            using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
            const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
                const_cast<__hip_bfloat16 *>(
                    (FUSED && tile_bank != 0) ? task_act1 : task_act0),
                0, act_task_bytes, MMB_GFX11_RAW_RSRC_FLAGS);
            const int soff = (iteration * K + k_tile) * 2;
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                const int voff = static_cast<int>(a_row_byte_offset[m_tile]);
                const u32x4 v0 = __builtin_amdgcn_raw_buffer_load_b128(
                    rsrc, voff, soff, BUF_LOAD_A_AUX);
                const u32x4 v1 = __builtin_amdgcn_raw_buffer_load_b128(
                    rsrc, voff, soff + 16, BUF_LOAD_A_AUX);
                auto * dst_vec = reinterpret_cast<u32x4 *>(&a[dst_slot][m_tile]);
                dst_vec[0] = v0;
                dst_vec[1] = v1;
            }
        } else {
            const char * __restrict__ src_base = reinterpret_cast<const char *>(
                (FUSED && tile_bank != 0) ? task_act1 : task_act0);
            const uint32_t step_k_bytes =
                static_cast<uint32_t>((iteration * K + k_tile) * 2);
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                const uint32_t byte_off = a_row_byte_offset[m_tile] + step_k_bytes;
                const auto * src_vec = reinterpret_cast<const uint4 *>(src_base + byte_off);
                auto * dst_vec = reinterpret_cast<uint4 *>(&a[dst_slot][m_tile]);
                dst_vec[0] = src_vec[0];
                dst_vec[1] = src_vec[1];
            }
        }
    };

    auto load_a = [&](int iteration, int tile_bank, int first_k_tile) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
#pragma unroll
        for (int index = 0; index < A_FRAGMENTS; ++index) {
            const int k_tile = first_k_tile + 16 * index;
            if (k_tile >= K) {
                break;
            }
            load_a_slice(iteration, tile_bank, k_tile, index);
        }
    };

    f32_accumulator accumulators[M_TILES][N_TILES];

    auto multiply = [&](const tile_type & tile, int iteration, int tile_bank) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
        // Double-buffer `b` across `(k_index, n_tile)` on forward and paired
        // kernels (caps live `b` to 16 VGPRs, unlocking 10/16-wave occupancy
        // and removing LDS bubbles). Single-bank backward keeps a per-`k_index`
        // barrier so burst `ds_load_b128` scheduling wins.
        constexpr bool B_PINGPONG = A_ALL_K && (FORWARD || FUSED);
        if constexpr (B_PINGPONG) {
            constexpr int TOTAL_KN = (K / 16) * N_TILES;
            const int b_lane = wmma_ab_lane_index(lane);
            bf16_fragment b[2];
            tile.load_fragment_vector(b[0], b_lane, 0);
#pragma unroll
            for (int step_kn = 0; step_kn < TOTAL_KN; ++step_kn) {
                const int cur = step_kn & 1;
                if (step_kn + 1 < TOTAL_KN) {
                    const int nk = (step_kn + 1) / N_TILES;
                    const int nn = (step_kn + 1) % N_TILES;
                    tile.load_fragment_vector(
                        b[cur ^ 1], nn * WMMA_N + b_lane, 16 * nk);
                }
                const int k_index = step_kn / N_TILES;
                const int n_tile = step_kn % N_TILES;
#pragma unroll
                for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                    wmma_f32_16x16x16_bf16(
                        accumulators[m_tile][n_tile],
                        a[k_index][m_tile],
                        b[cur]);
                }
                if (step_kn + 1 < TOTAL_KN) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else {
#pragma unroll
            for (int k_index = 0; k_index < K / 16; ++k_index) {
                const int k_tile = 16 * k_index;
                const int a_slot = A_ALL_K ? k_index : 0;
                if constexpr (!A_ALL_K) {
                    if (k_index > 0) {
                        load_a_slice(iteration, tile_bank, k_tile, 0);
                    }
                }
#pragma unroll
                for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                    bf16_fragment b;
                    tile.load_fragment_vector(
                        b, n_tile * WMMA_N + wmma_ab_lane_index(lane), k_tile);
#pragma unroll
                    for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                        wmma_f32_16x16x16_bf16(
                            accumulators[m_tile][n_tile],
                            a[a_slot][m_tile],
                            b);
                    }
                }
                if (k_index + 1 < K / 16) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    };

    // Prologue: fill stage 0 of every bank the workgroup owns.
    decode_all(0, 0);

    auto run_step = [&](int step) {
        const int next = step + 1;
        if constexpr (STAGES == 2) {
            if constexpr (!FUSED) {
                load_a(step, 0, 0);
            }
            lds_barrier();
            if (next < ITERATIONS) {
                maybe_refresh_forward_d(next);
                decode_all(next, next % STAGES);
            }
#pragma unroll
            for (int slot = 0; slot < TILE_BANKS; ++slot) {
                const int tile_bank = FUSED ? slot : 0;
                if constexpr (FUSED) {
                    load_a(step, tile_bank, 0);
                }
                multiply(tiles[slot][step % STAGES], step, tile_bank);
            }
        } else {
            if constexpr (!FUSED) {
                load_a(step, 0, 0);
            }
            if (next < ITERATIONS) {
                maybe_refresh_forward_d(next);
                decode_all(next, next % STAGES);
            }
            lds_barrier();
#pragma unroll
            for (int slot = 0; slot < TILE_BANKS; ++slot) {
                const int tile_bank = FUSED ? slot : 0;
                if constexpr (FUSED) {
                    load_a(step, tile_bank, 0);
                }
                multiply(tiles[slot][step % STAGES], step, tile_bank);
            }
        }
    };

    // Unroll by `STAGES` (peeling any remainder when `ITERATIONS % STAGES != 0`)
    // so `step % STAGES` is always a compile-time constant and LDS stage offsets
    // fold into immediates.
    constexpr int MAIN_ITERS = (ITERATIONS / STAGES) * STAGES;
#pragma unroll STAGES
    for (int step = 0; step < MAIN_ITERS; ++step) {
        run_step(step);
    }
#pragma unroll
    for (int step = MAIN_ITERS; step < ITERATIONS; ++step) {
        run_step(step);
    }

    if (!wave_has_rows) {
        return;
    }

    __hip_bfloat16 * __restrict__ task_out =
        (BANK_IN_GRID && bank != 0 ? output_second : output_first) +
        static_cast<int64_t>(row_start) * WRITTEN + written_start;

    if constexpr (N_TILES % 4 == 0) {
        // Register-only 4-lane quad transpose: each half-wave (same row) packs
        // 4 `n_tile` bf16 outputs into 4 consecutive columns (8 bytes) per lane
        // -> coalesced 128B full-cache-line `global_store_b64`s per wave, with
        // zero LDS and zero barriers.
        const int lane_in_half = lane & 15;
        const int lane_q2 = lane_in_half & 3;
        const uint32_t quad_perm_sel =
            (lane_q2 & 1) == 0 ? 0x05040100u : 0x03020706u;
        const bool quad_lo_pair = lane_q2 < 2;
        const uint32_t quad_col_bytes =
            static_cast<uint32_t>(lane_q2 * WMMA_N + (lane_in_half >> 2) * 4) * 2u;
        char * __restrict__ out_bytes = reinterpret_cast<char *>(task_out);
        // Single-bank backward uses raw buffer stores with `glc slc dlc` (`aux=7`)
        // and hardware OOB bounds checking (zero epilogue bounds branches).
        constexpr int BUF_STORE_OUT_AUX = (!FORWARD && !FUSED) ? 7 : -1;
        if constexpr (BUF_STORE_OUT_AUX >= 0) {
            using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
            const uint32_t out_task_bytes =
                static_cast<uint32_t>(task_rows) * static_cast<uint32_t>(WRITTEN * 2);
            const auto out_rsrc = __builtin_amdgcn_make_buffer_rsrc(
                out_bytes, 0, out_task_bytes, MMB_GFX11_RAW_RSRC_FLAGS);
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
                for (int element = 0; element < 8; ++element) {
                    const int local_row = wave_local_row_start + m_tile * WMMA_M +
                        wmma_c_row(lane, element);
                    const int row_off = static_cast<int>(
                        static_cast<uint32_t>(local_row) * static_cast<uint32_t>(WRITTEN * 2) +
                        quad_col_bytes);
#pragma unroll
                    for (int n_base = 0; n_base < N_TILES; n_base += 4) {
                        const uint32_t p01 = mmb_bf16_pair(
                            accumulators[m_tile][n_base + 0].values[element],
                            accumulators[m_tile][n_base + 1].values[element]);
                        const uint32_t p23 = mmb_bf16_pair(
                            accumulators[m_tile][n_base + 2].values[element],
                            accumulators[m_tile][n_base + 3].values[element]);
                        const uint2 packed = mmb_quad_transpose_bf16(
                            p01, p23, quad_perm_sel, quad_lo_pair);
                        const u32x2 v = {packed.x, packed.y};
                        __builtin_amdgcn_raw_buffer_store_b64(
                            v, out_rsrc, row_off, n_base * WMMA_N * 2, BUF_STORE_OUT_AUX);
                    }
                }
            }
        } else {
            auto emit_quad_stores = [&](auto check_bounds) {
                constexpr bool CHECK = decltype(check_bounds)::value;
#pragma unroll
                for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
                    for (int element = 0; element < 8; ++element) {
                        const int local_row = wave_local_row_start + m_tile * WMMA_M +
                            wmma_c_row(lane, element);
                        const uint32_t row_off =
                            static_cast<uint32_t>(local_row) *
                                static_cast<uint32_t>(WRITTEN * 2) +
                            quad_col_bytes;
#pragma unroll
                        for (int n_base = 0; n_base < N_TILES; n_base += 4) {
                            const uint32_t p01 = mmb_bf16_pair(
                                accumulators[m_tile][n_base + 0].values[element],
                                accumulators[m_tile][n_base + 1].values[element]);
                            const uint32_t p23 = mmb_bf16_pair(
                                accumulators[m_tile][n_base + 2].values[element],
                                accumulators[m_tile][n_base + 3].values[element]);
                            const uint2 packed = mmb_quad_transpose_bf16(
                                p01, p23, quad_perm_sel, quad_lo_pair);
                            if (!CHECK || local_row < task_rows) {
                                const uint32_t out_off =
                                    row_off + static_cast<uint32_t>(n_base * WMMA_N * 2);
                                // Bypass L2/MALL on write-light, high-input-reuse shapes
                                // (`CONTRACTED > WRITTEN`, except small-batch `M_TILES == 1`
                                // pair forward) so outputs do not evict shared activations.
                                constexpr bool NONTEMPORAL_STORE =
                                    (CONTRACTED > WRITTEN) && (!FORWARD || M_TILES > 1);
                                if constexpr (NONTEMPORAL_STORE) {
                                    using u32x2 =
                                        uint32_t __attribute__((ext_vector_type(2)));
                                    const u32x2 nt_packed = {packed.x, packed.y};
                                    __builtin_nontemporal_store(
                                        nt_packed,
                                        reinterpret_cast<u32x2 *>(out_bytes + out_off));
                                } else {
                                    *reinterpret_cast<uint2 *>(out_bytes + out_off) = packed;
                                }
                            }
                        }
                    }
                }
            };
            if (wave_local_row_start + m_per_wave <= task_rows) {
                emit_quad_stores(std::false_type{});
            } else {
                emit_quad_stores(std::true_type{});
            }
        }
    } else {
        const uint32_t col_in_panel = static_cast<uint32_t>(wmma_c_col(lane));
#pragma unroll
        for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int local_row = wave_local_row_start + m_tile * WMMA_M +
                    wmma_c_row(lane, element);
                if (local_row >= task_rows) {
                    continue;
                }
                const uint32_t row_base =
                    static_cast<uint32_t>(local_row) * static_cast<uint32_t>(WRITTEN) +
                    col_in_panel;
#pragma unroll
                for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                    task_out[row_base + static_cast<uint32_t>(n_tile * WMMA_N)] =
                        mmb_bf16(accumulators[m_tile][n_tile].values[element]);
                }
            }
        }
    }
}

template <
    ggml_type QUANT,
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_forward_body(
        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    grouped_mmb_body<
        true, OUT_FEATURES, IN_FEATURES, STAGES, true, K_STAGE, N_TILES,
        THREADS, PADDING, M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K, 1, false,
        QUANT>(
        activations, activations, prepacked, prepacked, output, output,
        task_count, task_experts, task_row_starts, task_row_ends,
        bytes_per_expert);
}

template <
    ggml_type QUANT,
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_backward_body(
        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    grouped_mmb_body<
        false, OUT_FEATURES, IN_FEATURES, STAGES, true, K_STAGE, N_TILES,
        THREADS, PADDING, M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K, 1, false,
        QUANT>(
        activations, activations, prepacked, prepacked, output, output,
        task_count, task_experts, task_row_starts, task_row_ends,
        bytes_per_expert);
}

template <
    ggml_type QUANT,
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_forward_body(
        const char * __restrict__ prepacked_first,
        const char * __restrict__ prepacked_second,
        const __hip_bfloat16 * __restrict__ activations,
        __hip_bfloat16 * __restrict__ output_first,
        __hip_bfloat16 * __restrict__ output_second,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    grouped_mmb_body<
        true, OUT_FEATURES, IN_FEATURES, STAGES, true, K_STAGE, N_TILES,
        THREADS, PADDING, M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K, 2, true,
        QUANT>(
        activations, activations, prepacked_first, prepacked_second,
        output_first, output_second, task_count, task_experts,
        task_row_starts, task_row_ends, bytes_per_expert);
}

template <
    ggml_type QUANT,
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_backward_body(
        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ prepacked_first,
        const char * __restrict__ prepacked_second,
        __hip_bfloat16 * __restrict__ output,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    grouped_mmb_body<
        false, OUT_FEATURES, IN_FEATURES, STAGES, true, K_STAGE, N_TILES,
        THREADS, PADDING, M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K, 2, false,
        QUANT>(
        first_grad_output, second_grad_output, prepacked_first,
        prepacked_second, output, output, task_count, task_experts,
        task_row_starts, task_row_ends, bytes_per_expert);
}

} // namespace torch_ggml_ops::mmb
