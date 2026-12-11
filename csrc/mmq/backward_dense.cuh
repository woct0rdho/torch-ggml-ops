#pragma once

#include "../common/bf16_wmma.cuh"
#include "../common/gguf_decode.cuh"
#include "../common/gguf_types.cuh"
#include "../common/shared_tile.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::mmq {

using namespace torch_ggml_ops::common;

static constexpr int BACKWARD_WAVES = 4;
static constexpr int BACKWARD_THREADS = WMMA_WAVE_SIZE * BACKWARD_WAVES;

// Unified dense input-gradient body covering single-buffered (`STAGES == 1`),
// multi-stage pipelined (`STAGES >= 2`), and split-K (`PARTIAL_STORE == true`).
//
// `N_TILES` and `K_ITERATION` follow the WMMA instruction `D[M,N] = A[M,K] * B[N,K]^T`:
// - `N` is the written axis (`in_features`), tiled in 16-column groups (`N_TILES`).
// - `K` is the contracted axis (`out_features`), staged in `K_ITERATION` rows.
template <
    ggml_type TYPE,
    int EXACT_OUT_FEATURES,
    int EXACT_IN_FEATURES,
    int N_TILES,
    int K_ITERATION,
    int GROUP_M,
    int M_TILES_PER_WAVE,
    int ACTIVE_WAVES,
    int LDS_PADDING,
    int LDS_SWIZZLE_CHUNK,
    bool FULL_TILES,
    bool PREFETCH_LOCAL,
    bool VECTOR_LOCAL_LOAD,
    bool PREFETCH_A_FRAGMENTS,
    int STAGES,
    bool PREFETCH_PACKED,
    bool PACK_Q5_QUANT_BYTES,
    bool PACK_Q6_QUANT_BYTES,
    bool PARTIAL_STORE>
static __device__ __forceinline__ void dense_mmq_grad_input_body(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        float * __restrict__ partials,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int split_begin,
        int split_end) {
    constexpr int DECODER_WIDTH = 16;
    constexpr int N_PER_BLOCK = N_TILES * WMMA_N;
    constexpr int WEIGHT_BLOCK_VALUES = gguf_block_values<TYPE>();
    constexpr int DECODE_GROUPS = N_PER_BLOCK / DECODER_WIDTH;
    constexpr int M_PER_WAVE = M_TILES_PER_WAVE * WMMA_M;
    constexpr int M_PER_BLOCK = M_PER_WAVE * ACTIVE_WAVES;
    // Plain `row & 31` swizzle keeps the chunk phase invariant across 16-row
    // N tiles (`(n_tile * 16) % chunks == 0`), avoiding extra VGPRs on sw16.
    constexpr int SWIZZLE_GRAIN = 0;

    static_assert(N_TILES > 0 && N_PER_BLOCK % DECODER_WIDTH == 0);
    static_assert(K_ITERATION % 16 == 0);
    static_assert(ACTIVE_WAVES > 0 && ACTIVE_WAVES <= BACKWARD_WAVES);
    static_assert(STAGES >= 1 && STAGES <= 4);
    static_assert(
        !PARTIAL_STORE || FULL_TILES,
        "split-K dense backward stages whole M/N tiles");

    const int kernel_out_features =
        EXACT_OUT_FEATURES > 0 ? EXACT_OUT_FEATURES : out_features;
    const int kernel_in_features =
        EXACT_IN_FEATURES > 0 ? EXACT_IN_FEATURES : in_features;
    const int kernel_blocks_per_weight_row = EXACT_IN_FEATURES > 0
        ? EXACT_IN_FEATURES / WEIGHT_BLOCK_VALUES
        : blocks_per_weight_row;

    const int wave = threadIdx.x / WMMA_WAVE_SIZE;
    const int lane = threadIdx.x % WMMA_WAVE_SIZE;
    const int m_block =
        GROUP_M > 0 ? blockIdx.z * GROUP_M + blockIdx.x : blockIdx.x;
    const int block_row_start = m_block * M_PER_BLOCK;
    const int wave_row_start = block_row_start + wave * M_PER_WAVE;
    const int input_column_start = blockIdx.y * N_PER_BLOCK;
    const int64_t packed_row_bytes =
        static_cast<int64_t>(kernel_blocks_per_weight_row) *
        gguf_block_bytes<TYPE>();

    using tile_type = shared_bf16_tile<
        N_PER_BLOCK, K_ITERATION, LDS_PADDING, LDS_SWIZZLE_CHUNK, SWIZZLE_GRAIN>;
    __shared__ tile_type shared_b[STAGES];
    f32_accumulator accumulators[M_TILES_PER_WAVE][N_TILES];

    const auto decode_stage = [&](tile_type & tile, int output_start, int stage_end) {
#pragma unroll
        for (int group_index = threadIdx.x;
             group_index < DECODE_GROUPS * K_ITERATION;
             group_index += BACKWARD_THREADS) {
            const int k = group_index / DECODE_GROUPS;
            const int local_input_column =
                DECODER_WIDTH * (group_index % DECODE_GROUPS);
            const int output_column = output_start + k;
            const int input_column = input_column_start + local_input_column;
            const bool in_bounds = PARTIAL_STORE
                ? (output_column < stage_end)
                : (FULL_TILES ||
                   (input_column + DECODER_WIDTH - 1 < kernel_in_features &&
                    output_column < kernel_out_features));
            if (in_bounds) {
                const char * packed_row = packed_weight +
                    static_cast<int64_t>(output_column) * packed_row_bytes;
                __hip_bfloat16 values[DECODER_WIDTH];
                decode_gguf_group16<
                    TYPE, PREFETCH_PACKED, PACK_Q5_QUANT_BYTES, PACK_Q6_QUANT_BYTES>(
                    packed_row,
                    input_column / WEIGHT_BLOCK_VALUES,
                    input_column % WEIGHT_BLOCK_VALUES,
                    values);
#pragma unroll
                for (int index = 0; index < DECODER_WIDTH; ++index) {
                    tile.at(local_input_column + index, k) = values[index];
                }
            } else {
#pragma unroll
                for (int index = 0; index < DECODER_WIDTH; ++index) {
                    tile.at(local_input_column + index, k) = __float2bfloat16(0.0f);
                }
            }
        }
    };

    const auto load_a_fragments = [&](bf16_fragment (&a_fragments)[M_TILES_PER_WAVE],
                                      int output_start,
                                      int stage_end) {
#pragma unroll
        for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
            __hip_bfloat16 * a = fragment_data(a_fragments[m_tile]);
            const int a_row = wave_row_start + m_tile * WMMA_M +
                wmma_ab_lane_index(lane);
            if constexpr (FULL_TILES && !PARTIAL_STORE) {
                const __hip_bfloat16 * row_ptr = grad_output +
                    static_cast<int64_t>(a_row) * kernel_out_features +
                    output_start;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    a[k] = row_ptr[k];
                }
            } else {
                const bool row_ok = FULL_TILES || a_row < rows;
                if (row_ok && output_start + 16 <= stage_end) {
                    const __hip_bfloat16 * row_ptr = grad_output +
                        static_cast<int64_t>(a_row) * kernel_out_features +
                        output_start;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        a[k] = row_ptr[k];
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const int output_column = output_start + k;
                        a[k] = row_ok && output_column < stage_end
                            ? grad_output[
                                static_cast<int64_t>(a_row) * kernel_out_features +
                                output_column]
                            : __float2bfloat16(0.0f);
                    }
                }
            }
        }
    };

    const auto load_b_fragment = [&](const tile_type & tile,
                                     bf16_fragment & b_fragment,
                                     int n_tile,
                                     int k_tile) {
        const int b_row = n_tile * WMMA_N + wmma_ab_lane_index(lane);
        if constexpr (VECTOR_LOCAL_LOAD) {
            tile.load_fragment_vector(b_fragment, b_row, k_tile);
        } else {
            __hip_bfloat16 * b = fragment_data(b_fragment);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                b[k] = tile.at(b_row, k_tile + k);
            }
        }
    };

    const auto multiply_stage = [&](const tile_type & tile,
                                    int output_start,
                                    int stage_end) {
        if (ACTIVE_WAVES < BACKWARD_WAVES && wave >= ACTIVE_WAVES) {
            return;
        }
        bf16_fragment a_fragments[PREFETCH_A_FRAGMENTS ? 2 : 1][M_TILES_PER_WAVE];
        if constexpr (PREFETCH_A_FRAGMENTS) {
            load_a_fragments(a_fragments[0], output_start, stage_end);
        }
#pragma unroll
        for (int k_tile = 0; k_tile < K_ITERATION; k_tile += 16) {
            const int a_buffer = PREFETCH_A_FRAGMENTS ? ((k_tile / 16) & 1) : 0;
            if constexpr (!PREFETCH_A_FRAGMENTS) {
                load_a_fragments(a_fragments[0], output_start + k_tile, stage_end);
            }
            if constexpr (PREFETCH_LOCAL) {
#pragma unroll
                for (int n_tile = 0; n_tile < N_TILES - 1; n_tile += 2) {
                    bf16_fragment b_first{};
                    bf16_fragment b_second{};
                    load_b_fragment(tile, b_first, n_tile, k_tile);
                    load_b_fragment(tile, b_second, n_tile + 1, k_tile);
#pragma unroll
                    for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                        wmma_f32_16x16x16_bf16(
                            accumulators[m_tile][n_tile],
                            a_fragments[a_buffer][m_tile],
                            b_first);
                    }
                    if constexpr (PREFETCH_A_FRAGMENTS) {
                        // Issue next k_tile's activation reads once per k_tile so
                        // their global latency overlaps with the remaining WMMAs.
                        if (n_tile == 0 && k_tile + 16 < K_ITERATION) {
                            load_a_fragments(
                                a_fragments[((k_tile / 16) + 1) & 1],
                                output_start + k_tile + 16,
                                stage_end);
                        }
                    }
#pragma unroll
                    for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                        wmma_f32_16x16x16_bf16(
                            accumulators[m_tile][n_tile + 1],
                            a_fragments[a_buffer][m_tile],
                            b_second);
                    }
                }
                if constexpr (N_TILES % 2 != 0) {
                    constexpr int n_tile = N_TILES - 1;
                    bf16_fragment b_fragment{};
                    load_b_fragment(tile, b_fragment, n_tile, k_tile);
#pragma unroll
                    for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                        wmma_f32_16x16x16_bf16(
                            accumulators[m_tile][n_tile],
                            a_fragments[a_buffer][m_tile],
                            b_fragment);
                    }
                }
            } else {
#pragma unroll
                for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                    bf16_fragment b_fragment{};
                    load_b_fragment(tile, b_fragment, n_tile, k_tile);
#pragma unroll
                    for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                        wmma_f32_16x16x16_bf16(
                            accumulators[m_tile][n_tile],
                            a_fragments[a_buffer][m_tile],
                            b_fragment);
                    }
                }
            }
        }
    };

    const int contraction_begin = PARTIAL_STORE ? split_begin : 0;
    const int contraction_end = PARTIAL_STORE ? split_end : kernel_out_features;
    const int stage_count = contraction_end > contraction_begin
        ? (contraction_end - contraction_begin + K_ITERATION - 1) / K_ITERATION
        : 0;
    const auto stage_end_of = [&](int stage) {
        return min(
            contraction_begin + (stage + 1) * K_ITERATION, contraction_end);
    };

    if (stage_count > 0) {
        if constexpr (STAGES > 1) {
#pragma unroll
            for (int stage = 0; stage < STAGES - 1; ++stage) {
                if (stage < stage_count) {
                    decode_stage(
                        shared_b[stage],
                        contraction_begin + stage * K_ITERATION,
                        stage_end_of(stage));
                }
            }
            lds_barrier();
            for (int stage = 0; stage < stage_count; ++stage) {
                const int lookahead = stage + STAGES - 1;
                if (lookahead < stage_count) {
                    decode_stage(
                        shared_b[lookahead % STAGES],
                        contraction_begin + lookahead * K_ITERATION,
                        stage_end_of(lookahead));
                }
                multiply_stage(
                    shared_b[stage % STAGES],
                    contraction_begin + stage * K_ITERATION,
                    stage_end_of(stage));
                if (stage + 1 < stage_count) {
                    lds_barrier();
                }
            }
        } else {
            for (int stage = 0; stage < stage_count; ++stage) {
                const int stage_begin = contraction_begin + stage * K_ITERATION;
                const int stage_end = stage_end_of(stage);
                decode_stage(shared_b[0], stage_begin, stage_end);
                lds_barrier();
                multiply_stage(shared_b[0], stage_begin, stage_end);
                if (stage + 1 < stage_count) {
                    lds_barrier();
                }
            }
        }
    }

    if (ACTIVE_WAVES == BACKWARD_WAVES || wave < ACTIVE_WAVES) {
#pragma unroll
        for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
#pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int output_row = wave_row_start + m_tile * WMMA_M +
                    wmma_c_row(lane, element);
                const int64_t row_base =
                    static_cast<int64_t>(output_row) * kernel_in_features;
#pragma unroll
                for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                    const int output_column = input_column_start +
                        n_tile * WMMA_N + wmma_c_col(lane);
                    const int64_t target = row_base + output_column;
                    if constexpr (PARTIAL_STORE) {
                        partials[target] =
                            accumulators[m_tile][n_tile].values[element];
                    } else if constexpr (FULL_TILES) {
                        grad_input[target] = __float2bfloat16(
                            accumulators[m_tile][n_tile].values[element]);
                    } else if (
                        output_row < rows &&
                        output_column < kernel_in_features) {
                        grad_input[target] = __float2bfloat16(
                            accumulators[m_tile][n_tile].values[element]);
                    }
                }
            }
        }
    }
}

// Split-K wrapper forwarding to `dense_mmq_grad_input_body` with `PARTIAL_STORE = true`.
template <
    ggml_type TYPE,
    int EXACT_OUT_FEATURES,
    int EXACT_IN_FEATURES,
    int N_TILES,
    int K_ITERATION,
    int M_TILES_PER_WAVE,
    int ACTIVE_WAVES,
    int LDS_SWIZZLE_CHUNK,
    bool PREFETCH_LOCAL,
    bool VECTOR_LOCAL_LOAD,
    int STAGES,
    bool PREFETCH_PACKED,
    bool PACK_Q5_QUANT_BYTES,
    bool PACK_Q6_QUANT_BYTES>
static __device__ __forceinline__ void dense_mmq_grad_input_splitk_body(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        float * __restrict__ partials,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int split_chunk) {
    const int kernel_out_features =
        EXACT_OUT_FEATURES > 0 ? EXACT_OUT_FEATURES : out_features;
    const int kernel_in_features =
        EXACT_IN_FEATURES > 0 ? EXACT_IN_FEATURES : in_features;
    const int split_begin = blockIdx.z * split_chunk;
    const int split_end = min(split_begin + split_chunk, kernel_out_features);
    dense_mmq_grad_input_body<
        TYPE,
        EXACT_OUT_FEATURES,
        EXACT_IN_FEATURES,
        N_TILES,
        K_ITERATION,
        0,
        M_TILES_PER_WAVE,
        ACTIVE_WAVES,
        0,
        LDS_SWIZZLE_CHUNK,
        true,
        PREFETCH_LOCAL,
        VECTOR_LOCAL_LOAD,
        false,
        STAGES,
        PREFETCH_PACKED,
        PACK_Q5_QUANT_BYTES,
        PACK_Q6_QUANT_BYTES,
        true>(
        grad_output,
        packed_weight,
        nullptr,
        partials + static_cast<int64_t>(blockIdx.z) * rows * kernel_in_features,
        rows,
        out_features,
        in_features,
        blocks_per_weight_row,
        split_begin,
        split_end);
}

// Deterministic split-K reduction in ascending split order.
static __device__ __forceinline__ void dense_mmq_grad_input_splitk_reduce_body(
        const float * __restrict__ partials,
        __hip_bfloat16 * __restrict__ grad_input,
        int rows,
        int in_features,
        int splits) {
    const int64_t count = static_cast<int64_t>(rows) * in_features;
    const int64_t stride_threads = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // 32 contiguous FP32 loads per wave already form one 128 B cache line per
    // slice. Keeping one element per thread maximizes workgroups in flight and
    // keeps per-wave cache footprint small across 40-80 slices.
    for (int64_t index = tid; index < count; index += stride_threads) {
        float total = 0.0f;
        for (int split = 0; split < splits; ++split) {
            total += partials[static_cast<int64_t>(split) * count + index];
        }
        grad_input[index] = __float2bfloat16(total);
    }
}

} // namespace torch_ggml_ops::mmq
