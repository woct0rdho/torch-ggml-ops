#pragma once

#include <hip/hip_bf16.h>

namespace torch_ggml_ops::common {

static constexpr int WMMA_WAVE_SIZE = 32;
static constexpr int WMMA_M = 16;
static constexpr int WMMA_N = 16;
static constexpr int WMMA_K = 16;

using bf16x16_t = __attribute__((ext_vector_type(16))) __bf16;
using floatx8_t = __attribute__((ext_vector_type(8))) float;

struct alignas(32) bf16_fragment {
    __hip_bfloat162 values[8];
};

struct alignas(32) f32_accumulator {
    float values[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

static __device__ __forceinline__ __hip_bfloat16 * fragment_data(
        bf16_fragment & fragment) {
    return reinterpret_cast<__hip_bfloat16 *>(fragment.values);
}

static __device__ __forceinline__ void wmma_f32_16x16x16_bf16(
        f32_accumulator & accumulator,
        const bf16_fragment & a,
        const bf16_fragment & b) {
    auto & acc = reinterpret_cast<floatx8_t &>(accumulator.values[0]);
    const auto & a_vec = reinterpret_cast<const bf16x16_t &>(a.values[0]);
    const auto & b_vec = reinterpret_cast<const bf16x16_t &>(b.values[0]);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vec, b_vec, acc);
}

// gfx11 wave32 WMMA (`D[16,16] = A[16,16] * B[16,16]^T + C[16,16]`):
// - A/B operands: lane L holds all 16 K elements of A row (L & 15) and B row (L & 15).
// - C accumulator: lane L, element e in [0, 8) holds row (2 * e + (L >> 4)),
//   column (L & 15) of the logical row-major 16x16 output tile.
static __device__ __forceinline__ int wmma_ab_lane_index(int lane) {
    return lane & 15;
}

static __device__ __forceinline__ int wmma_c_row(int lane, int element) {
    return 2 * element + (lane >> 4);
}

static __device__ __forceinline__ int wmma_c_col(int lane) {
    return lane & 15;
}

} // namespace torch_ggml_ops::common
