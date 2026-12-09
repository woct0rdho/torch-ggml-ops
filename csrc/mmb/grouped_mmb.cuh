// MMB: bf16 WMMA in both directions over the prepacked IQ2_S layout. The
// forward and the input gradient differ only in which weight axis the loop
// walks, so one body covers both. The format is `tools/mmb_prepack.py`.

#pragma once

#include <hip/hip_bf16.h>

#include "ck/bf16_wmma.cuh"
#include "ck/mmq_backward.cuh"
#include "vendor/llama_cpp/iq2_s_grid.cuh"

namespace torch_ggml_ops::mmb {

using torch_ggml_ops::ck::bf16_fragment;
using torch_ggml_ops::ck::c_column;
using torch_ggml_ops::ck::c_row;
using torch_ggml_ops::ck::f32_accumulator;
using torch_ggml_ops::ck::fragment_data;
using torch_ggml_ops::ck::wmma_f32_16x16x16_bf16;

// One prepacked tile is 16 weight rows by 32 weight columns of one IQ2_S row,
// ten bytes per row: four grid indices, four sign bytes, one high-bit byte and
// one scale-nibble byte.
static constexpr int MMB_TILE_ROWS = 16;
static constexpr int MMB_TILE_VALUES = 32;
static constexpr int MMB_TILE_ROW_BYTES = 10;
static constexpr int MMB_TILE_BYTES = MMB_TILE_ROWS * MMB_TILE_ROW_BYTES;

// Sixteen values of one prepacked tile row. This is `decode_iq2_s_group_16`
// applied to permuted bytes, so the values are bit-identical to the canonical
// decode of the same weights.
static __device__ __forceinline__ void mmb_decode_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(tile) +
        row_in_tile * MMB_TILE_ROW_BYTES;
    const uint32_t qh = bytes[8];
    const uint32_t scales = bytes[9];
    const float d = __half2float(__ushort_as_half(d_bits));
    // Sixteen values are two eight-value groups. The scale nibble covers
    // sixteen values, so the half picks it once for both groups.
    const int scale =
        static_cast<int>((scales >> (4 * half)) & 0x0f);
    const float db = d * (0.5f + static_cast<float>(scale)) * 0.25f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = 2 * half + part;
        const int grid_index =
            static_cast<int>(bytes[group]) |
            (static_cast<int>((qh >> (2 * group)) & 0x03) << 8);
        const uint64_t grid = iq2s_grid[grid_index];
        // Split so an extraction from the upper half is a 32-bit shift.
        const uint32_t grid_low = static_cast<uint32_t>(grid);
        const uint32_t grid_high = static_cast<uint32_t>(grid >> 32);
        const uint32_t signs = bytes[4 + group];
#pragma unroll
        for (int index = 0; index < 8; ++index) {
            const uint32_t word = index < 4 ? grid_low : grid_high;
            const uint32_t magnitude =
                (word >> (8 * (index & 3))) & 0xffu;
            // Negation is exact, so this is the same value as multiplying the
            // magnitude by a signed one, without the integer multiply.
            const float scaled = ((signs >> index) & 0x01u) == 0u ? db : -db;
            values[8 * part + index] =
                __float2bfloat16(scaled * static_cast<float>(magnitude));
        }
    }
}

// The tile's parameters are `(ROWS, COLUMNS)`, so these arguments hand the
// body's written extent to the tile's row count and its stage depth to the tile
// row. Swapping them still compiles and still reads back for the forward, and
// scrambles the backward.
template <int COLUMNS, int K_STAGE, int PADDING, int SWIZZLE, int GRAIN>
using mmb_tile = torch_ggml_ops::ck::backward_shared_b_tile<
    COLUMNS, K_STAGE, PADDING, SWIZZLE, GRAIN>;

struct mmb_geometry {
    // One expert's buffer is the `d` plane then the `q` plane.
    int out_features;
    int in_features;

    // One expert's block is a few hundred KiB, so the offsets below are 32-bit
    // and only the base pointer is 64-bit.
    __device__ __forceinline__ constexpr int d_plane_bytes() const {
        return out_features * (in_features / 256) * 2;
    }

    __device__ __forceinline__ uint16_t d_bits(
            const char * __restrict__ expert, int row, int column) const {
        const uint16_t * plane = reinterpret_cast<const uint16_t *>(expert);
        return plane[row * (in_features / 256) + column / 256];
    }

    __device__ __forceinline__ const char * tile(
            const char * __restrict__ expert, int row, int column) const {
        const int columns = in_features / MMB_TILE_VALUES;
        const int index = (row / MMB_TILE_ROWS) * columns +
            (column / MMB_TILE_VALUES);
        return expert + d_plane_bytes() + index * MMB_TILE_BYTES;
    }
};

// The MMB body. `FORWARD` selects the direction. Everything else is shared.
//
// forward:  out[rows, out_features] = x[rows, in_features] @ w^T
// backward: out[rows, in_features] = grad[rows, out_features] @ w
//
// Both walk one expert's rows in `K_STAGE`-deep contraction stages and own
// `N_TILES` sixteen-column output tiles.
template <
    bool FORWARD,
    int OUT_FEATURES,
    int IN_FEATURES,
    int STAGES = 2,
    bool SKIP_INACTIVE_M = true,
    int K_STAGE = 32,
    int N_TILES = 4,
    int THREADS = 128,
    int PADDING = 0,
    int M_TILES_PER_WAVE = 2,
    int SWIZZLE = 16,
    int GRAIN = 4,
    bool A_ALL_K = true>
static __device__ __forceinline__ void grouped_mmb_body(
        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    // The activation panel's offsets are 32-bit element counts: the largest is
    // one row's stride times the row count.
    //
    // The written axis is the weight row for the forward and its column for the
    // backward. The contraction is the other one.
    constexpr int WRITTEN = FORWARD ? OUT_FEATURES : IN_FEATURES;
    constexpr int CONTRACTED = FORWARD ? IN_FEATURES : OUT_FEATURES;
    constexpr int K = K_STAGE;
    constexpr int COLUMNS = N_TILES * torch_ggml_ops::ck::BACKWARD_N_PER_TILE;
    constexpr int ITERATIONS = CONTRACTED / K;
    constexpr int M_TILES = M_TILES_PER_WAVE;
    static_assert(CONTRACTED % K == 0, "the contraction must divide the stage");
    static_assert(
        WRITTEN % COLUMNS == 0, "the written axis must divide the output tile");
    using tile_type = mmb_tile<COLUMNS, K, PADDING, SWIZZLE, GRAIN>;

    const int task = blockIdx.y;
    if (task >= task_count[0]) {
        return;
    }
    const int expert = task_experts[task];
    const int row_start = task_row_starts[task];
    const int row_end = task_row_ends[task];
    const char * expert_weight =
        prepacked + static_cast<int64_t>(expert) * bytes_per_expert;
    const mmb_geometry geometry{OUT_FEATURES, IN_FEATURES};
    const int written_start = blockIdx.x * COLUMNS;

    const int wave = threadIdx.x / torch_ggml_ops::ck::BACKWARD_WAVE_SIZE;
    const int lane = threadIdx.x % torch_ggml_ops::ck::BACKWARD_WAVE_SIZE;
    const int m_per_wave = M_TILES * torch_ggml_ops::ck::BACKWARD_M_PER_TILE;
    const int wave_row_start = row_start + wave * m_per_wave;
    const bool wave_has_rows = wave_row_start < row_end;
    const int a_row_base =
        wave_row_start + torch_ggml_ops::ck::c_row(lane);

    __shared__ tile_type tiles[STAGES];

    // Sixteen values per unit. A thirty-two value unit, the width of a
    // prepacked tile row, leaves half the threads idle in the backward, whose
    // stage is only thirty-two contraction values deep.
    constexpr int HALVES_PER_SLOT = MMB_TILE_VALUES / 16;
    constexpr int DECODE_SLOTS = COLUMNS * K / MMB_TILE_VALUES;
    constexpr int DECODE_UNITS = DECODE_SLOTS * HALVES_PER_SLOT;
    constexpr int DECODE_PASSES = (DECODE_UNITS + THREADS - 1) / THREADS;
    // A slot is one row's thirty-two consecutive weight columns. `written_runs`
    // of them sit along the written axis of a stage.
    constexpr int WRITTEN_RUNS = COLUMNS / MMB_TILE_VALUES;
    constexpr int STAGE_RUNS = K / MMB_TILE_VALUES;
    static_assert(
        DECODE_SLOTS * MMB_TILE_VALUES == COLUMNS * K,
        "the slots must cover the stage exactly");

    auto decode_values = [&](int unit, int iteration, __hip_bfloat16 (&values)[16]) {
        const int slot = unit / HALVES_PER_SLOT;
        const int half = unit % HALVES_PER_SLOT;
        int weight_row;
        int weight_column;
        if constexpr (FORWARD) {
            // A slot is a written row plus its place in the stage.
            const int written_local = slot / STAGE_RUNS;
            const int stage_run = slot % STAGE_RUNS;
            weight_row = written_start + written_local;
            weight_column = iteration * K + stage_run * MMB_TILE_VALUES;
        } else {
            // A slot is a contracted row plus its written run.
            const int contracted_local = slot / WRITTEN_RUNS;
            const int written_run = slot % WRITTEN_RUNS;
            weight_row = iteration * K + contracted_local;
            weight_column = written_start + written_run * MMB_TILE_VALUES;
        }
        mmb_decode_row_half(
            geometry.tile(expert_weight, weight_row, weight_column),
            weight_row % MMB_TILE_ROWS,
            geometry.d_bits(expert_weight, weight_row, weight_column),
            half,
            values);
    };

    auto store_values = [&](int unit, const __hip_bfloat16 (&values)[16],
                            tile_type & tile) {
        const int slot = unit / HALVES_PER_SLOT;
        const int half = unit % HALVES_PER_SLOT;
        int local_written;
        int local_contracted;
        if constexpr (FORWARD) {
            local_written = slot / STAGE_RUNS;
            local_contracted = (slot % STAGE_RUNS) * MMB_TILE_VALUES;
        } else {
            local_written = (slot % WRITTEN_RUNS) * MMB_TILE_VALUES;
            local_contracted = slot / WRITTEN_RUNS;
        }
#pragma unroll
        for (int index = 0; index < 16; ++index) {
            // The tile is always [written][contracted].
            if constexpr (FORWARD) {
                tile[local_written * K + local_contracted + 16 * half + index] =
                    values[index];
            } else {
                tile[(local_written + 16 * half + index) * K + local_contracted] =
                    values[index];
            }
        }
    };

    auto decode_unit = [&](int unit, int iteration, tile_type & tile) {
        __hip_bfloat16 values[16];
        decode_values(unit, iteration, values);
        store_values(unit, values, tile);
    };

    auto decode_stage = [&](int iteration, tile_type & tile) {
#pragma unroll
        for (int pass = 0; pass < DECODE_PASSES; ++pass) {
            const int unit = threadIdx.x + pass * THREADS;
            if constexpr (DECODE_UNITS % THREADS == 0) {
                decode_unit(unit, iteration, tile);
            } else if (unit < DECODE_UNITS) {
                decode_unit(unit, iteration, tile);
            }
        }
    };

    // `A_ALL_K` holds every k-tile of the stage, which covers their global
    // latency across the barrier. One k-tile at a time costs less register space
    // and exposes that latency.
    constexpr int A_FRAGMENTS = A_ALL_K ? K / 16 : 1;
    bf16_fragment a[A_FRAGMENTS][M_TILES];

    auto load_a = [&](int iteration, int first_k_tile) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
#pragma unroll
        for (int index = 0; index < A_FRAGMENTS; ++index) {
            const int k_tile = first_k_tile + 16 * index;
            if (k_tile >= K) {
                break;
            }
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                const int row = min(a_row_base + m_tile * 16, row_end - 1);
                __hip_bfloat16 * fragment = fragment_data(a[index][m_tile]);
                const int offset = row * CONTRACTED + iteration * K + k_tile;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    fragment[k] = activations[offset + k];
                }
            }
        }
    };

    f32_accumulator accumulators[M_TILES][N_TILES];

    auto multiply = [&](tile_type & tile, int iteration) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
        auto one_fragment = [&](int k_tile, int k_index, int n_tile) {
            // The reader fills all four chunks, so this needs no initialiser.
            bf16_fragment b;
            tile.load_fragment_vector(
                b,
                n_tile * torch_ggml_ops::ck::BACKWARD_N_PER_TILE +
                    torch_ggml_ops::ck::c_row(lane),
                k_tile);
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                wmma_f32_16x16x16_bf16(
                    accumulators[m_tile][n_tile],
                    a[A_ALL_K ? k_index : 0][m_tile],
                    b);
            }
        };
#pragma unroll
        for (int k_index = 0; k_index < K / 16; ++k_index) {
            const int k_tile = 16 * k_index;
            if constexpr (!A_ALL_K) {
                // The first k-tile came across the barrier. The rest are loaded
                // here, where the previous k-tile's MMA issue covers them.
                if (k_index > 0) {
                    load_a(iteration, k_tile);
                }
            }
                // The hoist of a whole iteration's reads is what hides their
                // latency, so this loop is not a serialisation knob.
#pragma unroll
            for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                one_fragment(k_tile, k_index, n_tile);
            }
        }
    };

    // The direct handoff decodes the next chunk into its shared tile before the
    // barrier, so the barrier waits on those stores.
    decode_stage(0, tiles[0]);
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        load_a(iteration, 0);
        if constexpr (STAGES == 2) {
            // Two stages rotate between "being decoded" and "being multiplied",
            // so the decode of the next stage would overwrite the tile the
            // previous multiply is still reading and needs a barrier of its own.
            __syncthreads();
            if (iteration + 1 < ITERATIONS) {
                decode_stage(iteration + 1, tiles[(iteration + 1) % STAGES]);
            }
            multiply(tiles[iteration % STAGES], iteration);
            if (iteration + 1 < ITERATIONS) {
                __syncthreads();
            }
        } else {
            if (iteration + 1 < ITERATIONS) {
                decode_stage(iteration + 1, tiles[(iteration + 1) % STAGES]);
            }
            __syncthreads();
            multiply(tiles[iteration % STAGES], iteration);
        }
    }

#pragma unroll
    for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
        for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
#pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int output_row = wave_row_start + m_tile * 16 +
                    c_column(lane, element);
                const int output_column = written_start +
                    n_tile * torch_ggml_ops::ck::BACKWARD_N_PER_TILE +
                    c_row(lane);
                if (output_row < row_end) {
                    output[output_row * WRITTEN + output_column] =
                        __float2bfloat16(accumulators[m_tile][n_tile].values[element]);
                }
            }
        }
    }
}

// The two direction wrappers, parameterised: a catalog row pins every knob the
// body exposes, so a tuning candidate is one table row and one code object.
template <
    int STAGES, int K_STAGE, int N_TILES, int THREADS, int PADDING,
    int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN, bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_forward_iq2_s_body(
        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    grouped_mmb_body<
        true, 2048, 512, STAGES, true, K_STAGE, N_TILES, THREADS, PADDING,
        M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K>(
            activations, prepacked, output, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

template <
    int STAGES, int K_STAGE, int N_TILES, int THREADS, int PADDING,
    int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN, bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_backward_iq2_s_body(
        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert) {
    grouped_mmb_body<
        false, 2048, 512, STAGES, true, K_STAGE, N_TILES, THREADS, PADDING,
        M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K>(
            activations, prepacked, output, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}


} // namespace torch_ggml_ops::mmb
