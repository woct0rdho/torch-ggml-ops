#pragma once

#include "grouped_mmq_backward_tiled_common.cuh"

namespace torch_ggml_ops::ck {

// Column-private grouped-backward body.
//
// The staged body partitions the rows of a task across the workgroup's waves and
// shares one decoded column tile between them, which is what makes its stage
// handoff a workgroup barrier: a wave consumes columns its neighbours decoded.
// This body partitions the columns instead. Each wave owns sixteen output
// columns of the whole task row range, decodes that slice itself, and consumes
// it itself, so the handoff is the wave's own LDS completion rather than a
// barrier. The work is unchanged - the same decode calls, the same fragment
// reads, the same matrix steps and the same stores - so it measures the barrier
// against nothing.
template <
    typename Decoder,
    int STAGES,
    bool SKIP_INACTIVE_M = false,
    int K_STAGE = GROUPED_BACKWARD_TILED_K,
    int M_TILES = 8,
    int PADDING = 0,
    int THREADS = BACKWARD_THREADS>
static __device__ __forceinline__ void grouped_mmq_grad_input_row_task_column_body(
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
    constexpr int K = K_STAGE;
    constexpr int OUT_FEATURES = Decoder::out_features;
    constexpr int IN_FEATURES = Decoder::in_features;
    constexpr int ITERATIONS = OUT_FEATURES / K;
    constexpr int ROWS = M_TILES * BACKWARD_M_PER_TILE;
    constexpr int COLUMNS_PER_WAVE = BACKWARD_N_PER_TILE;
    constexpr int BLOCK_COLUMNS = COLUMNS_PER_WAVE * BACKWARD_WAVES;
    constexpr int packed_row_bytes =
        Decoder::blocks_per_weight_row * gguf_block_bytes<Decoder::type>();
    using tile_type = backward_shared_b_tile<
        COLUMNS_PER_WAVE,
        K,
        PADDING,
        Decoder::swizzle,
        Decoder::swizzle_grain>;

    const int wave = threadIdx.x / BACKWARD_WAVE_SIZE;
    const int lane = threadIdx.x % BACKWARD_WAVE_SIZE;
    const int expert = task_experts[task];
    const int row_start = task_row_starts[task];
    const int row_end = task_row_ends[task];
    const int wave_column = blockIdx.x * BLOCK_COLUMNS +
        wave * COLUMNS_PER_WAVE;
    const char * expert_weight = packed_weight +
        static_cast<int64_t>(expert) * bytes_per_expert;
    __shared__ tile_type tiles[STAGES][BACKWARD_WAVES];

    f32_accumulator accumulators[M_TILES][1];
    const bool wave_has_rows = row_start < row_end;

    auto decode_slot = [&](int k_index, int iteration, tile_type & tile) {
        constexpr int BLOCK_VALUES =
            IN_FEATURES / Decoder::blocks_per_weight_row;
        const int block_index = wave_column / BLOCK_VALUES;
        const int value_index = wave_column % BLOCK_VALUES;
        const char * packed_row = expert_weight +
            static_cast<int64_t>(iteration * K + k_index) * packed_row_bytes;
        __hip_bfloat16 values[COLUMNS_PER_WAVE];
        Decoder::decode(packed_row, block_index, value_index, values);
#pragma unroll
        for (int index = 0; index < COLUMNS_PER_WAVE; ++index) {
            tile[index * K + k_index] = values[index];
        }
    };

    auto decode_stage = [&](int iteration, tile_type & tile) {
        // One slot per lane: the wave decodes its own sixteen columns across the
        // stage's contraction depth, which is the same number of decode calls
        // the shared tile spreads over the whole workgroup.
        static_assert(K <= BACKWARD_WAVE_SIZE, "a private stage is one slot per lane");
#pragma unroll
        for (int index = lane; index < K; index += BACKWARD_WAVE_SIZE) {
            decode_slot(index, iteration, tile);
        }
    };

    auto stage_ready = [&]() { __builtin_amdgcn_s_waitcnt(0); };

    auto load_a = [&](int iteration, bf16_fragment (&a)[K / 16][M_TILES]) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
#pragma unroll
        for (int k_tile = 0; k_tile < K; k_tile += 16) {
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                const int row = min(
                    row_start + m_tile * BACKWARD_M_PER_TILE + c_row(lane),
                    row_end - 1);
                __hip_bfloat16 * fragment = fragment_data(a[k_tile / 16][m_tile]);
                const int64_t offset = static_cast<int64_t>(row) * OUT_FEATURES +
                    iteration * K + k_tile;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    fragment[k] = grad_output[offset + k];
                }
            }
        }
    };

    auto multiply = [&](tile_type & tile, bf16_fragment (&a)[K / 16][M_TILES]) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
#pragma unroll
        for (int k_tile = 0; k_tile < K; k_tile += 16) {
            bf16_fragment b_fragment{};
            tile.load_fragment_vector(b_fragment, c_row(lane), k_tile);
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                wmma_f32_16x16x16_bf16(
                    accumulators[m_tile][0],
                    a[k_tile / 16][m_tile],
                    b_fragment);
            }
        }
    };

    bf16_fragment a[K / 16][M_TILES];
    auto stage_tile = [&](int index) -> tile_type & {
        return tiles[index][wave];
    };
    decode_stage(0, stage_tile(0));
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        stage_ready();
        if (iteration + 1 < ITERATIONS) {
            decode_stage(iteration + 1, stage_tile((iteration + 1) % STAGES));
        }
        load_a(iteration, a);
        multiply(stage_tile(iteration % STAGES), a);
    }

    if (SKIP_INACTIVE_M && !wave_has_rows) {
        return;
    }
#pragma unroll
    for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
            const int output_row = row_start + m_tile * BACKWARD_M_PER_TILE +
                c_column(lane, element);
            const int output_column = wave_column + c_row(lane);
            if (output_row < row_end) {
                grad_input[
                    static_cast<int64_t>(output_row) * IN_FEATURES +
                    output_column] = __float2bfloat16(
                        accumulators[m_tile][0].values[element]);
            }
        }
    }
    (void)ROWS;
}

}  // namespace torch_ggml_ops::ck
