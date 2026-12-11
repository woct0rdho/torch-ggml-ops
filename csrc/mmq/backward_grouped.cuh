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

// Unified staged device row-task grouped backward engine covering both single
// (`PROJECTIONS == 1`) and fused paired (`PROJECTIONS == 2`) projections.
template <
    ggml_type TYPE,
    int PROJECTIONS,
    int OUT_FEATURES,
    int IN_FEATURES,
    int STAGES,
    int K_STAGE,
    int N_TILES,
    int M_TILES,
    int THREADS,
    int PADDING,
    int SWIZZLE,
    int SWIZZLE_GRAIN,
    bool SKIP_INACTIVE_M>
static __device__ __forceinline__ void grouped_mmq_grad_input_staged_tile(
        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_expert_weight,
        const char * __restrict__ second_expert_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int row_start,
        int row_end,
        int input_column_start) {
    static_assert(PROJECTIONS == 1 || PROJECTIONS == 2, "PROJECTIONS must be 1 or 2");
    static_assert(STAGES >= 2, "staged grouped backward requires at least two LDS stages");
    static_assert(K_STAGE % 16 == 0 && OUT_FEATURES % K_STAGE == 0);
    static_assert(N_TILES > 0 && N_TILES % 2 == 0, "N_TILES must be a positive even count");
    static_assert(THREADS > 0 && THREADS % WMMA_WAVE_SIZE == 0);

    constexpr int BLOCK_VALUES = gguf_block_values<TYPE>();
    constexpr int COLUMNS = N_TILES * WMMA_N;
    constexpr int ITERATIONS = OUT_FEATURES / K_STAGE;
    static_assert(IN_FEATURES % COLUMNS == 0, "IN_FEATURES must be divisible by column tile");
    static_assert(IN_FEATURES % BLOCK_VALUES == 0, "IN_FEATURES must hold whole quant blocks");
    constexpr int PACKED_ROW_BYTES =
        (IN_FEATURES / BLOCK_VALUES) * gguf_block_bytes<TYPE>();
    constexpr int DECODE_SLOTS = N_TILES * K_STAGE;
    constexpr int DECODE_PASSES = (DECODE_SLOTS + THREADS - 1) / THREADS;

    using tile_type = shared_bf16_tile<
        COLUMNS, K_STAGE, PADDING, SWIZZLE, SWIZZLE_GRAIN>;
    __shared__ tile_type tiles[STAGES][PROJECTIONS];

    const int wave = threadIdx.x / WMMA_WAVE_SIZE;
    const int lane = threadIdx.x % WMMA_WAVE_SIZE;
    const int wave_row_start = row_start + wave * M_TILES * WMMA_M;
    const int a_row_base = wave_row_start + wmma_ab_lane_index(lane);
    const bool wave_has_rows = wave_row_start < row_end;
    f32_accumulator accumulators[M_TILES][N_TILES];

    auto decode_one = [&](const char * expert_weight,
                          int slot,
                          int iteration,
                          tile_type & tile) {
        const int column_group = slot % N_TILES;
        const int k_index = slot / N_TILES;
        const int local_input_column = WMMA_N * column_group;
        const int input_column = input_column_start + local_input_column;
        const int block_index = input_column / BLOCK_VALUES;
        const int value_index = input_column % BLOCK_VALUES;
        const char * packed_row = expert_weight +
            static_cast<int64_t>(iteration * K_STAGE + k_index) * PACKED_ROW_BYTES;
        __hip_bfloat16 values[WMMA_N];
        decode_gguf_group16<TYPE, true, true, false>(
            packed_row, block_index, value_index, values);
#pragma unroll
        for (int index = 0; index < WMMA_N; ++index) {
            tile.at(local_input_column + index, k_index) = values[index];
        }
    };

    auto decode_stage = [&](int iteration, int stage_idx) {
#pragma unroll
        for (int pass = 0; pass < DECODE_PASSES; ++pass) {
            const int slot = threadIdx.x + pass * THREADS;
            if constexpr (DECODE_SLOTS % THREADS == 0) {
                decode_one(first_expert_weight, slot, iteration, tiles[stage_idx][0]);
                if constexpr (PROJECTIONS == 2) {
                    decode_one(
                        second_expert_weight, slot, iteration, tiles[stage_idx][1]);
                }
            } else if (slot < DECODE_SLOTS) {
                decode_one(first_expert_weight, slot, iteration, tiles[stage_idx][0]);
                if constexpr (PROJECTIONS == 2) {
                    decode_one(
                        second_expert_weight, slot, iteration, tiles[stage_idx][1]);
                }
            }
        }
    };

    auto load_a = [&](const __hip_bfloat16 * grad_output,
                      int iteration,
                      bf16_fragment (&a)[K_STAGE / 16][M_TILES]) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
#pragma unroll
        for (int k_tile = 0; k_tile < K_STAGE; k_tile += 16) {
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                const int row = min(a_row_base + m_tile * WMMA_M, row_end - 1);
                __hip_bfloat16 * fragment = fragment_data(a[k_tile / 16][m_tile]);
                const int64_t offset = static_cast<int64_t>(row) * OUT_FEATURES +
                    iteration * K_STAGE + k_tile;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    fragment[k] = grad_output[offset + k];
                }
            }
        }
    };

    auto multiply = [&](const tile_type & tile,
                        const bf16_fragment (&a)[K_STAGE / 16][M_TILES]) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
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
                for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                    wmma_f32_16x16x16_bf16(
                        accumulators[m_tile][n_tile],
                        a[k_tile / 16][m_tile],
                        b_first);
                }
#pragma unroll
                for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                    wmma_f32_16x16x16_bf16(
                        accumulators[m_tile][n_tile + 1],
                        a[k_tile / 16][m_tile],
                        b_second);
                }
            }
        }
    };

    bf16_fragment a[K_STAGE / 16][M_TILES];
    decode_stage(0, 0);
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        load_a(first_grad_output, iteration, a);
        lds_barrier();
        if (iteration + 1 < ITERATIONS) {
            decode_stage(iteration + 1, (iteration + 1) % STAGES);
        }
        multiply(tiles[iteration % STAGES][0], a);
        if constexpr (PROJECTIONS == 2) {
            load_a(second_grad_output, iteration, a);
            multiply(tiles[iteration % STAGES][1], a);
        }
    }

    if (!wave_has_rows) {
        return;
    }

#pragma unroll
    for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
            const int output_row = wave_row_start + m_tile * WMMA_M +
                wmma_c_row(lane, element);
            if (output_row >= row_end) {
                continue;
            }
            const int64_t row_base =
                static_cast<int64_t>(output_row) * IN_FEATURES;
#pragma unroll
            for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                const int output_column = input_column_start +
                    n_tile * WMMA_N + wmma_c_col(lane);
                grad_input[row_base + output_column] = __float2bfloat16(
                    accumulators[m_tile][n_tile].values[element]);
            }
        }
    }
}

template <
    ggml_type TYPE,
    int OUT_FEATURES,
    int IN_FEATURES,
    int STAGES,
    int K_STAGE,
    int N_TILES,
    int M_TILES,
    int THREADS,
    int PADDING,
    int SWIZZLE,
    int SWIZZLE_GRAIN,
    bool SKIP_INACTIVE_M>
static __device__ __forceinline__ void grouped_mmq_row_task_grad_input_body(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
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
    const int input_column_start = blockIdx.x * (N_TILES * WMMA_N);
    const char * expert_weight =
        packed_weight + static_cast<int64_t>(expert) * bytes_per_expert;
    grouped_mmq_grad_input_staged_tile<
        TYPE, 1, OUT_FEATURES, IN_FEATURES, STAGES, K_STAGE, N_TILES, M_TILES,
        THREADS, PADDING, SWIZZLE, SWIZZLE_GRAIN, SKIP_INACTIVE_M>(
        grad_output,
        grad_output,
        expert_weight,
        expert_weight,
        grad_input,
        row_start,
        row_end,
        input_column_start);
}

template <
    ggml_type TYPE,
    int OUT_FEATURES,
    int IN_FEATURES,
    int STAGES,
    int K_STAGE,
    int N_TILES,
    int M_TILES,
    int THREADS,
    int PADDING,
    int SWIZZLE,
    int SWIZZLE_GRAIN,
    bool SKIP_INACTIVE_M>
static __device__ __forceinline__ void grouped_mmq_pair_row_task_grad_input_body(
        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_packed_weight,
        const char * __restrict__ second_packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int num_experts,
        int rows,
        int64_t bytes_per_expert) {
    const int task = blockIdx.y;
    if (task >= task_count[0]) {
        return;
    }
    const int expert = task_experts[task];
    const int row_start = task_row_starts[task];
    const int row_end = task_row_ends[task];
    if (expert < 0 || expert >= num_experts || row_start < 0 ||
        row_end <= row_start || row_end > rows) {
        return;
    }
    const int input_column_start = blockIdx.x * (N_TILES * WMMA_N);
    const int64_t expert_offset = static_cast<int64_t>(expert) * bytes_per_expert;
    grouped_mmq_grad_input_staged_tile<
        TYPE, 2, OUT_FEATURES, IN_FEATURES, STAGES, K_STAGE, N_TILES, M_TILES,
        THREADS, PADDING, SWIZZLE, SWIZZLE_GRAIN, SKIP_INACTIVE_M>(
        first_grad_output,
        second_grad_output,
        first_packed_weight + expert_offset,
        second_packed_weight + expert_offset,
        grad_input,
        row_start,
        row_end,
        input_column_start);
}

} // namespace torch_ggml_ops::mmq
