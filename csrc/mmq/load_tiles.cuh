#pragma once

#include "../common/gguf_decode.cuh"
#include "../common/gguf_types.cuh"
#include "../common/iq2_s_grid.cuh"
#include "../common/iq2_s_sign_masks.cuh"
#include "../common/iq2_xxs_grid.cuh"
#include "../common/iq2_xxs_sign_masks.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::mmq {

using namespace torch_ggml_ops::common;

static constexpr int MMQ_ITER_K = 256;
static constexpr int MMQ_TILE_NE_K = 32;
static constexpr int MMQ_TILE_Y_K = MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1;
static constexpr int MMQ_QUANT_INTS = 2 * MMQ_TILE_NE_K;
static constexpr int MMQ_I = 64;
static constexpr int MMQ_NTHREADS = 128;
static constexpr int MMQ_NWARPS = MMQ_NTHREADS / WARP_SIZE;
static constexpr int MMQ_ROWS_PER_WARP = 16;

static constexpr int MMQ_J = 128;
static constexpr int MMQ_J_MEDIUM = 80;
static constexpr int MMQ_J_SMALL = 64;
static constexpr int MMQ_J_TINY = 32;
static constexpr int MMQ_J_MIN = 16;

// Compact single-stage Q2_K weight tile: 32 quant ints for 128 values plus
// 8 scale/min half2 pairs.
static constexpr int MMQ_COMPACT_QUANT_INTS = 32;
static constexpr int MMQ_COMPACT_STRIDE_Q2_K = 40;

// Compile-time policy replacing all legacy `#define MMQ_*` macro injections.
template <
    bool COMPACT_TILE = false,
    bool FRAGMENT_ACT = false,
    bool PREFETCH_ACT = false,
    bool HOISTED_EPILOGUE = false,
    bool STAGED_EPILOGUE = false>
struct MmqForwardPolicy {
    static constexpr bool compact_tile = COMPACT_TILE;
    static constexpr bool fragment_act = FRAGMENT_ACT;
    static constexpr bool prefetch_act = PREFETCH_ACT;
    static constexpr bool hoisted_epilogue = HOISTED_EPILOGUE;
    static constexpr bool staged_epilogue = STAGED_EPILOGUE;
    static constexpr int meta_stride = FRAGMENT_ACT ? 4 : MMQ_TILE_Y_K;
};

template <ggml_type TYPE, bool COMPACT_TILE = false>
static constexpr __host__ __device__ int mmq_sram_stride() {
    if constexpr (COMPACT_TILE && TYPE == GGML_TYPE_Q2_K) {
        return MMQ_COMPACT_STRIDE_Q2_K;
    } else if constexpr (TYPE == GGML_TYPE_Q2_K) {
        return 2 * MMQ_TILE_NE_K + MMQ_TILE_NE_K + 4;
    } else if constexpr (TYPE == GGML_TYPE_Q3_K || TYPE == GGML_TYPE_IQ2_S) {
        return 2 * MMQ_TILE_NE_K + MMQ_TILE_NE_K / 2 + 4;
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        return 2 * MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI6_K + MMQ_TILE_NE_K / 8 + 7;
    } else {
        return 2 * MMQ_TILE_NE_K + 2 * MMQ_TILE_NE_K / QI8_0 + 4;
    }
}

static __device__ __forceinline__ int unpack_scales_q45_K(
        const uint8_t * scales, const int ksc) {
    // ksc == 0: sc0..3 | ksc == 1: sc4..7 | ksc == 2: m0..3 | ksc == 3: m4..7
    const int low_word = get_int_b4(scales, (ksc % 2) + (ksc != 0));
    const int high_word = get_int_b4(scales, ksc / 2);
    return ((low_word >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) |
           ((high_word >> (2 * (ksc % 2))) & 0x30303030);
}

// Expand one Q2_0 payload byte into four signed int8 levels in {-1, 0, 1, 2}.
static __device__ __forceinline__ int q2_0_spread_levels(const int byte) {
    const uint32_t spread =
        static_cast<uint32_t>(
            (byte & 0x03) | ((byte & 0x0C) << 6) |
            ((byte & 0x30) << 12) | ((byte & 0xC0) << 18));
    return sub_u8x4_bias(spread, 0x01010101u);
}

// Place the four fifth bits of one Q5_0 group at bit 4 of four consecutive bytes.
static __device__ __forceinline__ int q5_0_spread_bits(const int bits) {
    return ((bits & 0x01) << 4) | ((bits & 0x02) << 11) |
           ((bits & 0x04) << 18) | ((bits & 0x08) << 25);
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q8_0(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_tile + MMQ_QUANT_INTS);

    const int txi = threadIdx.x;
    const int kbx = txi / QI8_0;
    const int kqsx = txi % QI8_0;

    const auto * base = reinterpret_cast<const block_q8_0 *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbx;
        x_qs[i * sram_stride + txi] = get_int_b2(bxi[0].qs, kqsx);
        x_qs[i * sram_stride + MMQ_TILE_NE_K + txi] =
            get_int_b2(bxi[MMQ_TILE_NE_K / QI8_0].qs, kqsx);
    }

    constexpr int blocks_per_tile_x_row = 2 * MMQ_TILE_NE_K / QI8_0;
    constexpr int rows_per_warp = WARP_SIZE / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp +
            threadIdx.x / blocks_per_tile_x_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbxd;
        x_df[i * sram_stride + kbxd] = __half2float(bxi->d);
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q2_K(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    half2 * x_dm = reinterpret_cast<half2 *>(x_qs + MMQ_QUANT_INTS);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR2_K);
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    const auto * base = reinterpret_cast<const block_q2_K *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += nrows * MMQ_NWARPS) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int x_ql_0 = get_int_b2(bxi->qs, kqsx);
#pragma unroll
        for (int l = 0; l < QR2_K; ++l) {
            const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
            x_qs[i * sram_stride + k] = (x_ql_0 >> (2 * l)) & 0x03030303;
        }
        const int sc_m = bxi->scales[kqsx];
        const float2 bxi_dmf = __half22float2(bxi->dm);
        x_dm[i * sram_stride + kqsx] =
            make_half2(bxi_dmf.x * (sc_m & 0x0F), bxi_dmf.y * (sc_m >> 4));
    }
}

template <ggml_type TYPE, bool FALLBACK>
static __device__ __forceinline__ void load_tiles_q2_K_compact(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride,
        const int stage) {
    constexpr int sram_stride = MMQ_COMPACT_STRIDE_Q2_K;
    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR2_K) / 2;
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    int * x_qs = x_tile;
    half2 * x_dm = reinterpret_cast<half2 *>(x_qs + MMQ_COMPACT_QUANT_INTS);

    const auto * base = reinterpret_cast<const block_q2_K *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += nrows * MMQ_NWARPS) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int x_ql_0 = get_int_b2(bxi->qs, kqsx + threads_per_row * stage);
#pragma unroll
        for (int l = 0; l < QR2_K; ++l) {
            const int k = l * threads_per_row + kqsx;
            x_qs[i * sram_stride + k] = (x_ql_0 >> (2 * l)) & 0x03030303;
        }
        const int sc_m = bxi->scales[kqsx + threads_per_row * stage];
        x_dm[i * sram_stride + kqsx] =
            __hmul2(bxi->dm, make_half2(sc_m & 0x0F, sc_m >> 4));
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q3_K(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR3_K);
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    const auto * base = reinterpret_cast<const block_q3_K *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += nrows * MMQ_NWARPS) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int x_ql_0 = get_int_b2(bxi->qs, kqsx);
        const int x_qh_0 =
            get_int_b2(bxi->hmask, kqsx % (QI3_K / 2)) >> (4 * (kqsx / (QI3_K / 2)));

#pragma unroll
        for (int l = 0; l < QR3_K; ++l) {
            const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
            const uint32_t x_ql_k =
                static_cast<uint32_t>(x_ql_0 >> (2 * l)) & 0x03030303u;
            const uint32_t x_qh_k =
                (static_cast<uint32_t>(x_qh_0 >> l) << 2) & 0x04040404u;
            x_qs[i * sram_stride + k] =
                sub_u8x4_bias(x_ql_k | x_qh_k, 0x04040404u);
        }
    }

    constexpr int rows_per_warp = WARP_SIZE / 4;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / 4;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int ksc = threadIdx.x % 4;
        const int ksc_low = ksc % (QI3_K / 8);
        const int shift_low = 4 * (ksc / (QI3_K / 8));
        const uint32_t sc_low =
            static_cast<uint32_t>(get_int_b2(bxi->scales, ksc_low) >> shift_low) &
            0x0F0F0F0Fu;
        const int ksc_high = QI3_K / 8;
        const int shift_high = 2 * ksc;
        const uint32_t sc_high =
            (static_cast<uint32_t>(get_int_b2(bxi->scales, ksc_high) >> shift_high) << 4) &
            0x30303030u;
        const int sc = sub_u8x4_bias(sc_low | sc_high, 0x20202020u);
        const auto * sc8 = reinterpret_cast<const int8_t *>(&sc);
        const float d = __half2float(bxi->d);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            x_df[i * sram_stride + 4 * ksc + l] = d * sc8[l];
        }
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q4_K(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    half2 * x_dm = reinterpret_cast<half2 *>(x_qs + MMQ_QUANT_INTS);

    const auto * base = reinterpret_cast<const block_q4_K *>(x) + kbx0;

    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int qs0 = get_int_b4(bxi->qs, txi);
        x_qs[i * sram_stride + 16 * (txi / 8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i * sram_stride + 16 * (txi / 8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
    }

    constexpr int rows_per_warp = WARP_SIZE / 2;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / 2;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int ksc = threadIdx.x % 2;
        const int sc32 = unpack_scales_q45_K(bxi->scales, ksc + 0);
        const int m32 = unpack_scales_q45_K(bxi->scales, ksc + 2);
        const auto * sc8 = reinterpret_cast<const uint8_t *>(&sc32);
        const auto * m8 = reinterpret_cast<const uint8_t *>(&m32);
        const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            x_dm[i * sram_stride + 4 * ksc + l] = dm * make_half2(sc8[l], m8[l]);
        }
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q5_K(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    half2 * x_dm = reinterpret_cast<half2 *>(x_qs + MMQ_QUANT_INTS);

    const auto * base = reinterpret_cast<const block_q5_K *>(x) + kbx0;

    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int ky = QR5_K * txi;
        const int ql = get_int_b4(bxi->qs, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;
        const int qh = get_int_b4(bxi->qh, txi % (QI5_K / 4));
        const int qh0 = ((qh >> (2 * (txi / (QI5_K / 4)) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (txi / (QI5_K / 4)) + 1)) << 4) & 0x10101010;
        const int kq0 = ky - ky % (QI5_K / 2) + txi % (QI5_K / 4);
        const int kq1 = kq0 + QI5_K / 4;
        x_qs[i * sram_stride + kq0] = ql0 | qh0;
        x_qs[i * sram_stride + kq1] = ql1 | qh1;
    }

    constexpr int rows_per_warp = WARP_SIZE / 2;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / 2;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int ksc = threadIdx.x % 2;
        const int sc32 = unpack_scales_q45_K(bxi->scales, ksc + 0);
        const int m32 = unpack_scales_q45_K(bxi->scales, ksc + 2);
        const auto * sc8 = reinterpret_cast<const uint8_t *>(&sc32);
        const auto * m8 = reinterpret_cast<const uint8_t *>(&m32);
        const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            x_dm[i * sram_stride + 4 * ksc + l] = dm * make_half2(sc8[l], m8[l]);
        }
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q6_K(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);
    int * x_sc = reinterpret_cast<int *>(x_df + MMQ_TILE_NE_K / QI6_K);

    const auto * base = reinterpret_cast<const block_q6_K *>(x) + kbx0;

    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int ql = get_int_b2(bxi->ql, txi);
        const uint32_t ql0 = static_cast<uint32_t>(ql >> 0) & 0x0F0F0F0Fu;
        const uint32_t ql1 = static_cast<uint32_t>(ql >> 4) & 0x0F0F0F0Fu;
        const int qh = get_int_b2(
            bxi->qh, (QI6_K / 4) * (txi / (QI6_K / 2)) + txi % (QI6_K / 4));
        const uint32_t qh0 =
            (static_cast<uint32_t>(qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030u;
        const uint32_t qh1 =
            static_cast<uint32_t>(qh >> ((txi & 0x08) >> 2)) & 0x30303030u;
        const int kq0 = 2 * txi - txi % (QI6_K / 2);
        const int kq1 = kq0 + QI6_K / 2;
        x_qs[i * sram_stride + kq0] = sub_u8x4_bias(ql0 | qh0, 0x20202020u);
        x_qs[i * sram_stride + kq1] = sub_u8x4_bias(ql1 | qh1, 0x20202020u);
    }

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * WARP_SIZE) {
        int i = (i0 + threadIdx.y * WARP_SIZE + threadIdx.x) % MMQ_I;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        x_df[i * sram_stride] = __half2float(bxi->d);
    }

    constexpr int rows_per_warp = WARP_SIZE / 4;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = (i0 + threadIdx.y * rows_per_warp + threadIdx.x / 4) % MMQ_I;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        x_sc[i * sram_stride + threadIdx.x % 4] =
            get_int_b2(bxi->scales, threadIdx.x % 4);
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_iq2_xxs(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XXS)) / 2;
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    const auto * base = reinterpret_cast<const block_iq2_xxs *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int q2 = get_int_b2(bxi->qs, 2 * kqsx + 0);
        const auto * aux8 = reinterpret_cast<const uint8_t *>(&q2);
        const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bxi->qs, 2 * kqsx + 1));

#pragma unroll
        for (int l = 0; l < QR2_XXS; ++l) {
            const uint2 grid_pos =
                reinterpret_cast<const uint2 *>(iq2xxs_grid)[aux8[l]];
            const int2 sign_masks =
                iq2xxs_sign_masks[static_cast<uint8_t>(aux32 >> (7 * l))];
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] =
                apply_sign_masks_i8x4(grid_pos.x, static_cast<uint32_t>(sign_masks.x));
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] =
                apply_sign_masks_i8x4(grid_pos.y, static_cast<uint32_t>(sign_masks.y));
        }

        const int ls = static_cast<int>((aux32 >> 27) | 1u);
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + kqsx] = d * static_cast<float>(ls) * 0.125f;
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_iq2_s(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_S)) / 2;
    constexpr int nrows = WARP_SIZE / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    const auto * base = reinterpret_cast<const block_iq2_s *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int qs_packed = get_int_b2(bxi->qs, kqsx);
        const auto * qs = reinterpret_cast<const uint8_t *>(&qs_packed);
        const int qh = bxi->qh[kqsx];
        const int signs_packed_32 = get_int_b2(bxi->qs, QK_K / 32 + kqsx);
        const auto * signs_packed_8 =
            reinterpret_cast<const uint8_t *>(&signs_packed_32);

#pragma unroll
        for (int l = 0; l < QR2_S; ++l) {
            const uint2 grid_pos = reinterpret_cast<const uint2 *>(
                iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)))[0];
            const int2 sign_masks = iq2s_sign_masks[signs_packed_8[l]];
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] =
                apply_sign_masks_i8x4(grid_pos.x, static_cast<uint32_t>(sign_masks.x));
            x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] =
                apply_sign_masks_i8x4(grid_pos.y, static_cast<uint32_t>(sign_masks.y));
        }

        const int ls = bxi->scales[kqsx];
        const float d = __half2float(bxi->d);
        x_df[i * sram_stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d * 0.5f) * 0.25f;
        x_df[i * sram_stride + 2 * kqsx + 1] = ((ls >> 4) * d + d * 0.5f) * 0.25f;
    }
}

template <ggml_type TYPE, bool FALLBACK, bool TABLE_DECODE, typename Policy>
static __device__ __forceinline__ void load_tiles_q2_0(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int blocks_per_iteration = MMQ_ITER_K / QK2_0;
    constexpr int threads_per_row = blocks_per_iteration * QI2_0;
    constexpr int nrows = WARP_SIZE / threads_per_row;
    constexpr int scale_entries_per_block = QK2_0 / QK8_1;
    constexpr int scale_entries_per_row =
        blocks_per_iteration * scale_entries_per_block;

    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / QI2_0;
    const int kqsx = txi % QI2_0;

    const auto * base = reinterpret_cast<const block_q2_0 *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += nrows * MMQ_NWARPS) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbx;
        const auto * qxi = reinterpret_cast<const uint16_t *>(bxi->qs) + 4 * kqsx;
        const int dst = kbx * (scale_entries_per_block * QI8_0) + kqsx * QI8_0;

        if constexpr (TABLE_DECODE) {
            const int * levels = x_tile + MMQ_I * sram_stride;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int word = qxi[j];
                x_qs[i * sram_stride + dst + 2 * j + 0] = levels[word & 0xFF];
                x_qs[i * sram_stride + dst + 2 * j + 1] = levels[(word >> 8) & 0xFF];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int word = qxi[j];
                x_qs[i * sram_stride + dst + 2 * j + 0] =
                    q2_0_spread_levels(word & 0xFF);
                x_qs[i * sram_stride + dst + 2 * j + 1] =
                    q2_0_spread_levels((word >> 8) & 0xFF);
            }
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + scale_block;
        x_df[i * sram_stride + ksx] = __half2float(bxi->d);
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_q4_0(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int blocks_per_iteration = MMQ_ITER_K / QK4_0;
    const int txi = threadIdx.x;
    const int kbx = txi / QI4_0;
    const int kqsx = txi % QI4_0;

    const auto * base = reinterpret_cast<const block_q4_0 *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbx;
        const int qs0 = get_int_b2(bxi->qs, kqsx);
        x_qs[i * sram_stride + kbx * (2 * QI4_0) + kqsx] =
            sub_u8x4_bias(static_cast<uint32_t>(qs0 >> 0) & 0x0F0F0F0Fu, 0x08080808u);
        x_qs[i * sram_stride + kbx * (2 * QI4_0) + kqsx + QI4_0] =
            sub_u8x4_bias(static_cast<uint32_t>(qs0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
    }

    constexpr int rows_per_warp = WARP_SIZE / blocks_per_iteration;
    const int kbxd = threadIdx.x % blocks_per_iteration;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp +
            threadIdx.x / blocks_per_iteration;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbxd;
        x_df[i * sram_stride + kbxd] = __half2float(bxi->d);
    }
}

template <ggml_type TYPE, bool FALLBACK, bool TABLE_DECODE, typename Policy>
static __device__ __forceinline__ void load_tiles_q5_0(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_0;
    const int txi = threadIdx.x;
    const int kbx = txi / QI5_0;
    const int kqsx = txi % QI5_0;

    const auto * base = reinterpret_cast<const block_q5_0 *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbx;
        const int ql = get_int_b2(bxi->qs, kqsx);
        const int qh = get_int_b2(bxi->qh, 0) >> (4 * kqsx);

        if constexpr (TABLE_DECODE) {
            const int * bit_table = x_tile + MMQ_I * sram_stride;
            const uint32_t bits_lo = static_cast<uint32_t>(bit_table[qh & 0xF]);
            const uint32_t bits_hi = static_cast<uint32_t>(bit_table[(qh >> 16) & 0xF]);
            x_qs[i * sram_stride + kbx * (2 * QI5_0) + kqsx] = sub_u8x4_bias(
                (static_cast<uint32_t>(ql >> 0) & 0x0F0F0F0Fu) | bits_lo, 0x10101010u);
            x_qs[i * sram_stride + kbx * (2 * QI5_0) + kqsx + QI5_0] = sub_u8x4_bias(
                (static_cast<uint32_t>(ql >> 4) & 0x0F0F0F0Fu) | bits_hi, 0x10101010u);
        } else {
            uint32_t qs0 = static_cast<uint32_t>(ql >> 0) & 0x0F0F0F0Fu;
            qs0 |= static_cast<uint32_t>(qh << 4) & 0x00000010u;
            qs0 |= static_cast<uint32_t>(qh << 11) & 0x00001000u;
            qs0 |= static_cast<uint32_t>(qh << 18) & 0x00100000u;
            qs0 |= static_cast<uint32_t>(qh << 25) & 0x10000000u;
            x_qs[i * sram_stride + kbx * (2 * QI5_0) + kqsx] =
                sub_u8x4_bias(qs0, 0x10101010u);

            uint32_t qs1 = static_cast<uint32_t>(ql >> 4) & 0x0F0F0F0Fu;
            qs1 |= static_cast<uint32_t>(qh >> 12) & 0x00000010u;
            qs1 |= static_cast<uint32_t>(qh >> 5) & 0x00001000u;
            qs1 |= static_cast<uint32_t>(qh << 2) & 0x00100000u;
            qs1 |= static_cast<uint32_t>(qh << 9) & 0x10000000u;
            x_qs[i * sram_stride + kbx * (2 * QI5_0) + kqsx + QI5_0] =
                sub_u8x4_bias(qs1, 0x10101010u);
        }
    }

    constexpr int rows_per_warp = WARP_SIZE / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp +
            threadIdx.x / blocks_per_tile_x_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbxd;
        x_df[i * sram_stride + kbxd] = __half2float(bxi->d);
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_iq4_nl(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_NL;
    const int txi = threadIdx.x;
    const int kbx = txi / QI4_NL;
    const int kqsx = txi % QI4_NL;

    const auto * base = reinterpret_cast<const block_iq4_nl *>(x) + kbx0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbx;
        const int2 v = iq4_table_lookup_16(get_int_b2(bxi->qs, kqsx), kvalues_iq4nl);
        x_qs[i * sram_stride + kbx * (2 * QI4_NL) + kqsx] = v.x;
        x_qs[i * sram_stride + kbx * (2 * QI4_NL) + kqsx + QI4_NL] = v.y;
    }

    constexpr int rows_per_warp = WARP_SIZE / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp +
            threadIdx.x / blocks_per_tile_x_row;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride + kbxd;
        x_df[i * sram_stride + kbxd] = __half2float(bxi->d);
    }
}

template <ggml_type TYPE, bool FALLBACK, typename Policy>
static __device__ __forceinline__ void load_tiles_iq4_xs(
        const char * __restrict__ x,
        int * __restrict__ x_tile,
        const int64_t kbx0,
        const int i_max,
        const int stride) {
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    int * x_qs = x_tile;
    float * x_df = reinterpret_cast<float *>(x_qs + MMQ_QUANT_INTS);

    const auto * base = reinterpret_cast<const block_iq4_xs *>(x) + kbx0;

    const int kqsx = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS) {
        int i = i0 + threadIdx.y;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int2 v = iq4_table_lookup_16(get_int_b4(bxi->qs, kqsx), kvalues_iq4nl);
        const int k0 = 8 * (kqsx / 4) + kqsx % 4;
        x_qs[i * sram_stride + k0 + 0] = v.x;
        x_qs[i * sram_stride + k0 + 4] = v.y;
    }

    constexpr int rows_per_warp = WARP_SIZE / 8;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / 8;
        if constexpr (FALLBACK) {
            i = min(i, i_max);
        }
        const auto * bxi = base + i * stride;
        const int scale_index = threadIdx.x % 8;
        const int ls = iq4_xs_scale(*bxi, scale_index);
        x_df[i * sram_stride + scale_index] = __half2float(bxi->d) * ls;
    }
}

template <ggml_type TYPE, bool FALLBACK, bool TABLE_DECODE, typename Policy>
static __device__ __forceinline__ void mmq_load_target(
        const char * x,
        int * tile,
        int64_t block_offset,
        int i_max,
        int row_stride,
        int stage = 0) {
    if constexpr (Policy::compact_tile && TYPE == GGML_TYPE_Q2_K) {
        load_tiles_q2_K_compact<TYPE, FALLBACK>(
            x, tile, block_offset, i_max, row_stride, stage);
    } else if constexpr (TYPE == GGML_TYPE_Q8_0) {
        constexpr int blocks_per_iteration = MMQ_ITER_K / QK8_0;
        load_tiles_q8_0<TYPE, FALLBACK, Policy>(
            x, tile, block_offset * blocks_per_iteration, i_max,
            row_stride * blocks_per_iteration);
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        constexpr int blocks_per_iteration = MMQ_ITER_K / QK4_0;
        load_tiles_q4_0<TYPE, FALLBACK, Policy>(
            x, tile, block_offset * blocks_per_iteration, i_max,
            row_stride * blocks_per_iteration);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        load_tiles_iq4_xs<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        constexpr int blocks_per_iteration = MMQ_ITER_K / QK4_NL;
        load_tiles_iq4_nl<TYPE, FALLBACK, Policy>(
            x, tile, block_offset * blocks_per_iteration, i_max,
            row_stride * blocks_per_iteration);
    } else if constexpr (TYPE == GGML_TYPE_Q5_0) {
        constexpr int blocks_per_iteration = MMQ_ITER_K / QK5_0;
        load_tiles_q5_0<TYPE, FALLBACK, TABLE_DECODE, Policy>(
            x, tile, block_offset * blocks_per_iteration, i_max,
            row_stride * blocks_per_iteration);
    } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        constexpr int blocks_per_iteration = MMQ_ITER_K / QK2_0;
        load_tiles_q2_0<TYPE, FALLBACK, TABLE_DECODE, Policy>(
            x, tile, block_offset * blocks_per_iteration, i_max,
            row_stride * blocks_per_iteration);
    } else if constexpr (TYPE == GGML_TYPE_Q2_K) {
        load_tiles_q2_K<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_Q3_K) {
        load_tiles_q3_K<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        load_tiles_q4_K<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_Q5_K) {
        load_tiles_q5_K<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        load_tiles_q6_K<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        load_tiles_iq2_xxs<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        load_tiles_iq2_s<TYPE, FALLBACK, Policy>(
            x, tile, block_offset, i_max, row_stride);
    } else {
        static_assert(unsupported_quant_type_v<TYPE>, "unsupported ggml_type for mmq_load_target");
    }
}

// Window load for a packed row whose contraction is not a multiple of 256.
// Offsets and lengths are counted in quantized values.
template <ggml_type TYPE, bool FALLBACK, bool TABLE_DECODE, typename Policy>
static __device__ __forceinline__ void mmq_load_window(
        const char * x,
        int * tile,
        int64_t value_offset,
        int value_end,
        int i_max) {
    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        load_tiles_q8_0<TYPE, FALLBACK, Policy>(
            x, tile, value_offset / QK8_0, i_max, value_end / QK8_0);
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        load_tiles_q4_0<TYPE, FALLBACK, Policy>(
            x, tile, value_offset / QK4_0, i_max, value_end / QK4_0);
    } else if constexpr (TYPE == GGML_TYPE_Q5_0) {
        load_tiles_q5_0<TYPE, FALLBACK, TABLE_DECODE, Policy>(
            x, tile, value_offset / QK5_0, i_max, value_end / QK5_0);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        load_tiles_iq4_nl<TYPE, FALLBACK, Policy>(
            x, tile, value_offset / QK4_NL, i_max, value_end / QK4_NL);
    } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        load_tiles_q2_0<TYPE, FALLBACK, TABLE_DECODE, Policy>(
            x, tile, value_offset / QK2_0, i_max, value_end / QK2_0);
    } else {
        static_assert(
            unsupported_quant_type_v<TYPE>,
            "mmq_load_window requires a fine-grained quant type");
    }
}

} // namespace torch_ggml_ops::mmq
