#pragma once

#include "../common/gguf_types.cuh"

#include <hip/hip_runtime.h>

namespace torch_ggml_ops::mmq {

enum data_layout {
    DATA_LAYOUT_J_MAJOR = 10,          // int matrix C accumulator for gfx11
    DATA_LAYOUT_I_MAJOR_MIRRORED = 20, // int8 matrix A and B operands for gfx11
};

template <int I_, int J_, typename T, data_layout DL>
struct tile;

template <int I_, int J_, typename T>
struct tile<I_, J_, T, DATA_LAYOUT_J_MAJOR> {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr data_layout dl = DATA_LAYOUT_J_MAJOR;
    static constexpr int ne = I * J / 32;
    static_assert(I == 16 && J == 16, "only 16x16 J-major C tiles are used on gfx11");

    alignas(32) T x[ne] = {0};

    static __device__ __forceinline__ int get_i(const int l) {
        return 2 * l + (threadIdx.x / 16);
    }

    static __device__ __forceinline__ int get_j(const int) {
        return threadIdx.x % 16;
    }
};

template <int I_, int J_, typename T>
struct tile<I_, J_, T, DATA_LAYOUT_I_MAJOR_MIRRORED> {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr data_layout dl = DATA_LAYOUT_I_MAJOR_MIRRORED;
    static constexpr int ne = I * J / 32 * 2;
    static_assert(
        I == 16 && (J == 4 || J == 8),
        "only 16x4 and 16x8 mirrored A/B tiles are used on gfx11");

    alignas(16) T x[ne] = {0};

    static __device__ __forceinline__ int get_i(const int) {
        return threadIdx.x % 16;
    }

    static __device__ __forceinline__ int get_j(const int l) {
        return l;
    }
};

template <typename T, data_layout DL>
static __device__ __forceinline__ void load_ldmatrix(
        tile<16, 4, T, DL> & t, const T * __restrict__ xs0, const int stride) {
    static_assert(DL == DATA_LAYOUT_I_MAJOR_MIRRORED, "bad data layout");
    static_assert(sizeof(t.x) == 16, "bad tile size");
    *reinterpret_cast<int4 *>(t.x) =
        *reinterpret_cast<const int4 *>(xs0 + t.get_i(0) * stride);
}

template <typename T, data_layout DL>
static __device__ __forceinline__ void load_ldmatrix(
        tile<16, 8, T, DL> & t, const T * __restrict__ xs0, const int stride) {
    static_assert(DL == DATA_LAYOUT_I_MAJOR_MIRRORED, "bad data layout");
    static_assert(sizeof(t.x) == 32, "bad tile size");
    const T * base = xs0 + t.get_i(0) * stride;
    *reinterpret_cast<int4 *>(t.x + 0) = *reinterpret_cast<const int4 *>(base + 0);
    *reinterpret_cast<int4 *>(t.x + 4) = *reinterpret_cast<const int4 *>(base + 4);
}

// Fragment-order global activation reads for MMQ_FRAGMENT_ACT. Each token's
// 32-value (or 16-value) group is already contiguous in `block_q8_1_mmq::qs`
// on a 16-byte boundary, so the wave reads it directly via 128-bit loads.
template <bool FULL_J, typename T, data_layout DL>
static __device__ __forceinline__ void load_fragment_global(
        tile<16, 8, T, DL> & t,
        const T * __restrict__ xs0,
        const int j0,
        const int j_max,
        const int stride) {
    static_assert(DL == DATA_LAYOUT_I_MAJOR_MIRRORED, "bad data layout");
    static_assert(sizeof(t.x) == 32, "bad tile size");
    const int row = FULL_J ? (j0 + t.get_i(0)) : min(j0 + t.get_i(0), j_max);
    const T * base = xs0 + static_cast<int64_t>(row) * stride;
    __builtin_memcpy(t.x + 0, base + 0, 16);
    __builtin_memcpy(t.x + 4, base + 4, 16);
}

template <bool FULL_J, typename T, data_layout DL>
static __device__ __forceinline__ void load_fragment_global(
        tile<16, 4, T, DL> & t,
        const T * __restrict__ xs0,
        const int j0,
        const int j_max,
        const int stride) {
    static_assert(DL == DATA_LAYOUT_I_MAJOR_MIRRORED, "bad data layout");
    static_assert(sizeof(t.x) == 16, "bad tile size");
    const int row = FULL_J ? (j0 + t.get_i(0)) : min(j0 + t.get_i(0), j_max);
    const T * base = xs0 + static_cast<int64_t>(row) * stride;
    __builtin_memcpy(t.x, base, 16);
}

template <data_layout DL_D, data_layout DL_AB>
static __device__ __forceinline__ void mma(
        tile<16, 16, int, DL_D> & D,
        const tile<16, 8, int, DL_AB> & A,
        const tile<16, 8, int, DL_AB> & B) {
    using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    auto & acc = *reinterpret_cast<int32x8_t *>(D.x);
    const auto * a_vec = reinterpret_cast<const int32x4_t *>(A.x);
    const auto * b_vec = reinterpret_cast<const int32x4_t *>(B.x);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec[0], true, b_vec[0], acc, true);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec[1], true, b_vec[1], acc, true);
}

template <data_layout DL_D, data_layout DL_AB>
static __device__ __forceinline__ void mma(
        tile<16, 16, int, DL_D> & D,
        const tile<16, 4, int, DL_AB> & A,
        const tile<16, 4, int, DL_AB> & B) {
    using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
    using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    auto & acc = *reinterpret_cast<int32x8_t *>(D.x);
    const auto & a_vec = *reinterpret_cast<const int32x4_t *>(A.x);
    const auto & b_vec = *reinterpret_cast<const int32x4_t *>(B.x);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_vec, true, b_vec, acc, false);
}

} // namespace torch_ggml_ops::mmq
