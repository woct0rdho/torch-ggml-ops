#pragma once

#include "../common/gguf_types.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::mmq {

using torch_ggml_ops::common::GGML_TYPE_Q2_K;
using torch_ggml_ops::common::GGML_TYPE_Q4_K;
using torch_ggml_ops::common::GGML_TYPE_Q5_K;
using torch_ggml_ops::common::QK8_1;
using torch_ggml_ops::common::WARP_SIZE;
using torch_ggml_ops::common::ggml_type;

struct block_q8_1_mmq {
    union {
        float scales_f32[4];
        half2 scale_sum_pairs_f16[4];
        struct {
            half scales[2];
            half sums[6];
        } scales2_sums6_f16;
    };
    int8_t qs[4 * QK8_1];
};
static_assert(sizeof(block_q8_1_mmq) == 144, "unexpected MMQ Q8_1 block size");

enum mmq_q8_1_metadata_layout {
    MMQ_Q8_1_METADATA_F32_D4,
    MMQ_Q8_1_METADATA_F16_D4S4,
    MMQ_Q8_1_METADATA_F16_D2S6,
};

template <ggml_type TYPE>
static constexpr __host__ __device__ mmq_q8_1_metadata_layout
mmq_activation_metadata_layout() {
    return TYPE == GGML_TYPE_Q2_K
        ? MMQ_Q8_1_METADATA_F16_D2S6
        : (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K
               ? MMQ_Q8_1_METADATA_F16_D4S4
               : MMQ_Q8_1_METADATA_F32_D4);
}

// Quantize one BF16 activation row `[rows, k]` into the MMQ Q8_1 block layout.
// Host launches `blockDim.x = clamp(next_mult_32(k / 4), 32, 512)` so small-K
// shapes keep high wave occupancy without idle warps.
template <ggml_type TYPE>
static __device__ __forceinline__ void quantize_bf16_mmq_q8_1_body(
        const __hip_bfloat16 * __restrict__ x,
        block_q8_1_mmq * __restrict__ y,
        int64_t rows,
        int64_t rows_padded,
        int64_t k) {
    (void) rows;
    constexpr mmq_q8_1_metadata_layout metadata_layout =
        mmq_activation_metadata_layout<TYPE>();
    constexpr int values_per_scale =
        metadata_layout == MMQ_Q8_1_METADATA_F16_D2S6 ? 64 : 32;
    constexpr int values_per_sum =
        metadata_layout == MMQ_Q8_1_METADATA_F16_D2S6 ? 16 : 32;
    const int64_t row = blockIdx.x;

    for (int64_t i0 = static_cast<int64_t>(threadIdx.x) * 4;
         i0 < k;
         i0 += static_cast<int64_t>(blockDim.x) * 4) {
        // Four consecutive BF16 values are 8-byte aligned (k % 128 == 0, x is
        // 16-byte aligned). Shifting BF16 bits to the upper 16 bits of FP32 is
        // bit-exact for all IEEE-754 encodings.
        const uint2 raw = *reinterpret_cast<const uint2 *>(x + row * k + i0);
        const float4 xi = make_float4(
            __uint_as_float(raw.x << 16),
            __uint_as_float(raw.x & 0xffff0000u),
            __uint_as_float(raw.y << 16),
            __uint_as_float(raw.y & 0xffff0000u));

        float amax = fmaxf(
            fmaxf(fabsf(xi.x), fabsf(xi.y)),
            fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
        for (int offset = values_per_scale / 8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
        }

        float sum = 0.0f;
        if constexpr (metadata_layout != MMQ_Q8_1_METADATA_F32_D4) {
            sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
            for (int offset = values_per_sum / 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor(sum, offset, WARP_SIZE);
            }
        }

        const float d = amax == 0.0f ? 0.0f : amax / 127.0f;
        const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
        const char4 q = make_char4(
            static_cast<int8_t>(roundf(xi.x * d_inv)),
            static_cast<int8_t>(roundf(xi.y * d_inv)),
            static_cast<int8_t>(roundf(xi.z * d_inv)),
            static_cast<int8_t>(roundf(xi.w * d_inv)));

        const int64_t block_k = i0 / (4 * QK8_1);
        const int iqs = static_cast<int>(i0 % (4 * QK8_1));
        block_q8_1_mmq & out = y[block_k * rows_padded + row];
        reinterpret_cast<char4 *>(out.qs)[iqs / 4] = q;

        if constexpr (metadata_layout == MMQ_Q8_1_METADATA_F16_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                out.scales2_sums6_f16.sums[iqs / 16] = sum;
                if (iqs % 64 == 0) {
                    out.scales2_sums6_f16.scales[iqs / 64] = d;
                }
            }
        } else if (iqs % 32 == 0) {
            if constexpr (metadata_layout == MMQ_Q8_1_METADATA_F16_D4S4) {
                out.scale_sum_pairs_f16[iqs / 32] = make_half2(d, sum);
            } else {
                out.scales_f32[iqs / 32] = d;
            }
        }
    }
}

} // namespace torch_ggml_ops::mmq
