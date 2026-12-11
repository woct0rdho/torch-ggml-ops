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

// Batched Q8_0 input-gradient body: 2-stage pipelined LDS with swizzled +
// grained bank conflict avoidance, A-before-barrier global latency hiding,
// vectorized uint4 Q8_0 decode, and clamped token rows.
template <
    int GROUPS,
    int OUT_FEATURES,
    int IN_FEATURES,
    int N_TILES,
    int M_TILES_PER_WAVE,
    int THREADS = 128,
    int K_STAGE = 32,
    int STAGES = 2,
    int SWIZZLE = 16,
    int SWIZZLE_GRAIN = 4,
    int PADDING = 0>
static __device__ __forceinline__ void batched_mmq_q8_0_grad_input_body(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int tokens,
        int64_t bytes_per_group) {
    static_assert(GROUPS > 0);
    static_assert(STAGES >= 2, "batched backward requires at least two LDS stages");
    static_assert(K_STAGE % 16 == 0 && OUT_FEATURES % K_STAGE == 0);
    static_assert(N_TILES > 0 && N_TILES % 2 == 0);
    static_assert(THREADS > 0 && THREADS % WMMA_WAVE_SIZE == 0);
    static_assert(IN_FEATURES % (N_TILES * WMMA_N) == 0);
    static_assert(IN_FEATURES % QK8_0 == 0);

    constexpr int WAVES = THREADS / WMMA_WAVE_SIZE;
    constexpr int COLUMNS = N_TILES * WMMA_N;
    constexpr int M_PER_WAVE = M_TILES_PER_WAVE * WMMA_M;
    constexpr int M_PER_BLOCK = M_PER_WAVE * WAVES;
    constexpr int ITERATIONS = OUT_FEATURES / K_STAGE;
    constexpr int PACKED_ROW_BYTES = (IN_FEATURES / QK8_0) * sizeof(block_q8_0);
    constexpr int DECODE_SLOTS = N_TILES * K_STAGE;
    constexpr int DECODE_PASSES = (DECODE_SLOTS + THREADS - 1) / THREADS;

    const int block_row_start = blockIdx.y * M_PER_BLOCK;
    if (block_row_start >= tokens) {
        return;
    }
    const int group = blockIdx.z;
    const int input_column_start = blockIdx.x * COLUMNS;
    const char * group_weight =
        packed_weight + static_cast<int64_t>(group) * bytes_per_group;

    using tile_type = shared_bf16_tile<
        COLUMNS, K_STAGE, PADDING, SWIZZLE, SWIZZLE_GRAIN>;
    __shared__ tile_type tiles[STAGES];

    const int wave = threadIdx.x / WMMA_WAVE_SIZE;
    const int lane = threadIdx.x % WMMA_WAVE_SIZE;
    const int wave_row_start = block_row_start + wave * M_PER_WAVE;
    const int a_row_base = wave_row_start + wmma_ab_lane_index(lane);
    const bool wave_has_rows = wave_row_start < tokens;
    f32_accumulator accumulators[M_TILES_PER_WAVE][N_TILES];

    auto decode_slot = [&](int slot, int iteration, tile_type & tile) {
        const int column_group = slot % N_TILES;
        const int k_index = slot / N_TILES;
        const int local_input_column = WMMA_N * column_group;
        const int input_column = input_column_start + local_input_column;
        const char * packed_row = group_weight +
            static_cast<int64_t>(iteration * K_STAGE + k_index) * PACKED_ROW_BYTES;
        __hip_bfloat16 values[WMMA_N];
        decode_gguf_group16<GGML_TYPE_Q8_0, true>(
            packed_row, input_column / QK8_0, input_column % QK8_0, values);
#pragma unroll
        for (int index = 0; index < WMMA_N; ++index) {
            tile.at(local_input_column + index, k_index) = values[index];
        }
    };

    auto decode_stage = [&](int iteration, tile_type & tile) {
#pragma unroll
        for (int pass = 0; pass < DECODE_PASSES; ++pass) {
            const int slot = threadIdx.x + pass * THREADS;
            if constexpr (DECODE_SLOTS % THREADS == 0) {
                decode_slot(slot, iteration, tile);
            } else if (slot < DECODE_SLOTS) {
                decode_slot(slot, iteration, tile);
            }
        }
    };

    auto load_a = [&](int iteration, bf16_fragment (&a)[K_STAGE / 16][M_TILES_PER_WAVE]) {
        if (!wave_has_rows) {
            return;
        }
#pragma unroll
        for (int k_tile = 0; k_tile < K_STAGE; k_tile += 16) {
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                const int row = min(a_row_base + m_tile * WMMA_M, tokens - 1);
                __hip_bfloat16 * fragment = fragment_data(a[k_tile / 16][m_tile]);
                const int64_t offset =
                    (static_cast<int64_t>(row) * GROUPS + group) * OUT_FEATURES +
                    iteration * K_STAGE + k_tile;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    fragment[k] = grad_output[offset + k];
                }
            }
        }
    };

    auto multiply = [&](const tile_type & tile,
                        const bf16_fragment (&a)[K_STAGE / 16][M_TILES_PER_WAVE]) {
        if (!wave_has_rows) {
            return;
        }
#pragma unroll
        for (int k_tile = 0; k_tile < K_STAGE; k_tile += 16) {
#pragma unroll
            for (int n_tile = 0; n_tile < N_TILES; n_tile += 2) {
                bf16_fragment b_first{};
                bf16_fragment b_second{};
                tile.load_fragment_vector(
                    b_first, n_tile * WMMA_N + wmma_ab_lane_index(lane), k_tile);
                tile.load_fragment_vector(
                    b_second, (n_tile + 1) * WMMA_N + wmma_ab_lane_index(lane), k_tile);
#pragma unroll
                for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                    wmma_f32_16x16x16_bf16(
                        accumulators[m_tile][n_tile],
                        a[k_tile / 16][m_tile],
                        b_first);
                }
#pragma unroll
                for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
                    wmma_f32_16x16x16_bf16(
                        accumulators[m_tile][n_tile + 1],
                        a[k_tile / 16][m_tile],
                        b_second);
                }
            }
        }
    };

    bf16_fragment a[K_STAGE / 16][M_TILES_PER_WAVE];
    decode_stage(0, tiles[0]);
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        load_a(iteration, a);
        lds_barrier();
        if (iteration + 1 < ITERATIONS) {
            decode_stage(iteration + 1, tiles[(iteration + 1) % STAGES]);
        }
        multiply(tiles[iteration % STAGES], a);
    }

    if (!wave_has_rows) {
        return;
    }

#pragma unroll
    for (int m_tile = 0; m_tile < M_TILES_PER_WAVE; ++m_tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
            const int row = wave_row_start + m_tile * WMMA_M +
                wmma_c_row(lane, element);
            if (row >= tokens) {
                continue;
            }
            const int64_t row_base =
                (static_cast<int64_t>(row) * GROUPS + group) * IN_FEATURES;
#pragma unroll
            for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                const int column = input_column_start +
                    n_tile * WMMA_N + wmma_c_col(lane);
                grad_input[row_base + column] = __float2bfloat16(
                    accumulators[m_tile][n_tile].values[element]);
            }
        }
    }
}

} // namespace torch_ggml_ops::mmq
