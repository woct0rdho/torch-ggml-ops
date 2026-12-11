// MMB: bf16 WMMA in both directions over prepacked IQ2/IQ3 weight tiles.
// Forward and input-gradient differ only in which weight axis is contracted, so
// one body covers both, and the quantization layout is a `ggml_type` trait.
// Prepacked byte layouts match `torch_ggml_ops/prepack.py`.

#pragma once

#include "../common/bf16_wmma.cuh"
#include "../common/gguf_types.cuh"
#include "../common/iq2_s_grid.cuh"
#include "../common/iq2_xs_grid.cuh"
#include "../common/iq2_xxs_grid.cuh"
#include "../common/iq3_xxs_grid.cuh"
#include "../common/shared_tile.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::mmb {

using namespace torch_ggml_ops::common;

// One prepacked tile is 16 weight rows by 32 weight columns (one 32-value
// group of each row).
static constexpr int MMB_TILE_ROWS = 16;
static constexpr int MMB_TILE_VALUES = 32;

// Deliberately NaN/Inf-free round-to-nearest-even f32-to-bf16 rounding:
// prepacked weights and training activations/gradients remain strictly finite
// (see docs/mmb_f16_tile.md for measured training ranges).
static __device__ __forceinline__ uint32_t mmb_bf16_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return bits;
}

static __device__ __forceinline__ uint32_t mmb_bf16_pair(float low, float high) {
    return __builtin_amdgcn_perm(
        mmb_bf16_bits(high), mmb_bf16_bits(low), 0x07060302u);
}

static __device__ __forceinline__ __hip_bfloat16 mmb_bf16(float value) {
    const uint16_t bits = static_cast<uint16_t>(mmb_bf16_bits(value) >> 16);
    __hip_bfloat16 out;
    __builtin_memcpy(&out, &bits, sizeof(bits));
    return out;
}

// Eight values of one grid group: low dword's four unsigned magnitudes then
// high dword's four, scaled by `db` with `signs` holding one bit per value.
static __device__ __forceinline__ void mmb_store_grid_group(
        uint32_t grid_low,
        uint32_t grid_high,
        uint32_t signs,
        float db,
        __hip_bfloat16 * out) {
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const uint32_t magnitudes =
            ((pair < 2 ? grid_low : grid_high) >> (16 * (pair & 1))) & 0xffffu;
        const int index = 2 * pair;
        const float low = ((signs >> index) & 1u) == 0u ? db : -db;
        const float high = ((signs >> (index + 1)) & 1u) == 0u ? db : -db;
        const uint32_t packed = mmb_bf16_pair(
            low * static_cast<float>(magnitudes & 0xffu),
            high * static_cast<float>(magnitudes >> 8));
        __builtin_memcpy(out + index, &packed, sizeof(packed));
    }
}

// Sixteen values of one prepacked IQ2_S tile row (10 bytes/row).
static __device__ __forceinline__ void mmb_decode_iq2_s_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(tile) +
        row_in_tile * 10;
    const uint32_t qh = bytes[8];
    const uint32_t scales = bytes[9];
    const float d = __half2float(__ushort_as_half(d_bits));
    const int scale = static_cast<int>((scales >> (4 * half)) & 0x0f);
    const float db = d * (0.5f + static_cast<float>(scale)) * 0.25f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = 2 * half + part;
        const int grid_index =
            static_cast<int>(bytes[group]) |
            (static_cast<int>((qh >> (2 * group)) & 0x03) << 8);
        const uint64_t grid = iq2s_grid[grid_index];
        const uint32_t grid_low = static_cast<uint32_t>(grid);
        const uint32_t grid_high = static_cast<uint32_t>(grid >> 32);
        mmb_store_grid_group(
            grid_low, grid_high, bytes[4 + group], db, values + 8 * part);
    }
}

// Sixteen values of one prepacked IQ2_XXS tile row (8 bytes/row).
static __device__ __forceinline__ void mmb_decode_iq2_xxs_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const uint64_t row = load_uint64_unaligned(tile + row_in_tile * 8);
    const uint32_t sign_word = static_cast<uint32_t>(row >> 32);
    const float d = __half2float(__ushort_as_half(d_bits));
    const float db = d * (0.5f + static_cast<float>(sign_word >> 28)) * 0.25f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = 2 * half + part;
        const uint32_t signs = unpack_ksigns(
            static_cast<uint8_t>(sign_word >> (7 * group)));
        const int grid_index =
            static_cast<int>((row >> (8 * group)) & 0xffu);
        const uint64_t grid = iq2xxs_grid[grid_index];
        const uint32_t grid_low = static_cast<uint32_t>(grid);
        const uint32_t grid_high = static_cast<uint32_t>(grid >> 32);
        mmb_store_grid_group(
            grid_low, grid_high, signs, db, values + 8 * part);
    }
}

static constexpr int MMB_IQ2_XS_QS_BYTES = MMB_TILE_ROWS * 8;
static constexpr int MMB_IQ2_XS_TILE_BYTES = MMB_IQ2_XS_QS_BYTES + MMB_TILE_ROWS;

// Sixteen values of one prepacked IQ2_XS tile row (8 bytes of words + 1-byte
// scale strip behind the 16 rows).
static __device__ __forceinline__ void mmb_decode_iq2_xs_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const uint32_t words =
        load_uint32_unaligned(tile + row_in_tile * 8 + 4 * half);
    const float d = __half2float(__ushort_as_half(d_bits));
    const int scale = static_cast<int>(
        (static_cast<uint8_t>(tile[MMB_IQ2_XS_QS_BYTES + row_in_tile]) >>
         (4 * half)) & 0x0f);
    const float db = d * (0.5f + static_cast<float>(scale)) * 0.25f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const uint32_t word = (words >> (16 * part)) & 0xffffu;
        const uint64_t grid = iq2xs_grid[static_cast<int>(word & 511u)];
        const uint32_t signs = unpack_ksigns(static_cast<uint8_t>(word >> 9));
        const uint32_t grid_low = static_cast<uint32_t>(grid);
        const uint32_t grid_high = static_cast<uint32_t>(grid >> 32);
        mmb_store_grid_group(
            grid_low, grid_high, signs, db, values + 8 * part);
    }
}

// Sixteen values of one prepacked IQ3_XXS tile row (12 bytes/row).
static __device__ __forceinline__ void mmb_decode_iq3_xxs_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const char * row = tile + row_in_tile * 12;
    const uint32_t indices = load_uint32_unaligned(row + 4 * half);
    const uint32_t sign_word = load_uint32_unaligned(row + 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const float db = d * (0.5f + static_cast<float>(sign_word >> 28)) * 0.5f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = 2 * half + part;
        const uint32_t signs = unpack_ksigns(
            static_cast<uint8_t>(sign_word >> (7 * group)));
        const int first =
            static_cast<int>((indices >> (8 * 2 * part)) & 0xffu);
        const int second =
            static_cast<int>((indices >> (8 * (2 * part + 1))) & 0xffu);
        mmb_store_grid_group(
            iq3xxs_grid[first], iq3xxs_grid[second], signs, db,
            values + 8 * part);
    }
}

template <ggml_type QUANT>
struct mmb_format;

template <>
struct mmb_format<GGML_TYPE_IQ2_S> {
    static constexpr int TILE_BYTES = MMB_TILE_ROWS * 10;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq2_s_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <>
struct mmb_format<GGML_TYPE_IQ2_XXS> {
    static constexpr int TILE_BYTES = MMB_TILE_ROWS * 8;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq2_xxs_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <>
struct mmb_format<GGML_TYPE_IQ2_XS> {
    static constexpr int TILE_BYTES = MMB_IQ2_XS_TILE_BYTES;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq2_xs_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <>
struct mmb_format<GGML_TYPE_IQ3_XXS> {
    static constexpr int TILE_BYTES = MMB_TILE_ROWS * 12;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq3_xxs_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <ggml_type QUANT>
struct mmb_geometry {
    static constexpr int TILE_BYTES = mmb_format<QUANT>::TILE_BYTES;

    int out_features;
    int in_features;

    __device__ __forceinline__ constexpr int d_plane_bytes() const {
        return out_features * (in_features / 256) * 2;
    }

    __device__ __forceinline__ uint16_t d_bits(
            const char * __restrict__ expert, int row, int column) const {
        const auto * plane = reinterpret_cast<const uint16_t *>(expert);
        return plane[row * (in_features / 256) + column / 256];
    }

    __device__ __forceinline__ const char * tile(
            const char * __restrict__ expert, int row, int column) const {
        const int columns = in_features / MMB_TILE_VALUES;
        const int index = (row / MMB_TILE_ROWS) * columns +
            (column / MMB_TILE_VALUES);
        return expert + d_plane_bytes() +
            static_cast<int64_t>(index) * TILE_BYTES;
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

    static_assert(STAGES >= 2, "MMB requires at least two LDS stages");
    static_assert(IN_FEATURES % 256 == 0, "IN_FEATURES must be a multiple of 256");
    static_assert(OUT_FEATURES % MMB_TILE_ROWS == 0, "OUT_FEATURES must divide 16");
    static_assert(K % 16 == 0 && CONTRACTED % K == 0, "CONTRACTED must divide K_STAGE");
    static_assert(WRITTEN % COLUMNS == 0, "WRITTEN must divide output column tile");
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
    const mmb_geometry<QUANT> geometry{OUT_FEATURES, IN_FEATURES};

    constexpr bool FUSED = BANKS == 2 && !BANK_IN_GRID;
    constexpr int TILE_BANKS = FUSED ? 2 : 1;
    const int bank = BANK_IN_GRID ? (blockIdx.x & 1) : 0;
    const int panel = BANK_IN_GRID ? (blockIdx.x >> 1) : blockIdx.x;
    const int64_t expert_offset = static_cast<int64_t>(expert) * bytes_per_expert;
    const char * bank_weight[2] = {
        prepacked_first + expert_offset, prepacked_second + expert_offset};
    const __hip_bfloat16 * bank_activations[2] = {
        activations_first, activations_second};
    __hip_bfloat16 * bank_outputs[2] = {output_first, output_second};
    const int written_start = panel * COLUMNS;

    const int wave = threadIdx.x / WMMA_WAVE_SIZE;
    const int lane = threadIdx.x % WMMA_WAVE_SIZE;
    const int m_per_wave = M_TILES * WMMA_M;
    const int wave_row_start = row_start + wave * m_per_wave;
    const bool wave_has_rows = wave_row_start < row_end;
    const int a_row_base = wave_row_start + wmma_ab_lane_index(lane);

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
        if constexpr (FORWARD) {
            tile.store_row_16(local_written, local_contracted + 16 * half, values);
        } else {
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                tile.at(local_written + 16 * half + index, local_contracted) =
                    values[index];
            }
        }
    };

    auto slot_place = [&](int slot, int iteration, int & weight_row,
                          int & weight_column) {
        if constexpr (FORWARD) {
            weight_row = written_start + slot / STAGE_RUNS;
            weight_column = iteration * K + (slot % STAGE_RUNS) * MMB_TILE_VALUES;
        } else {
            weight_row = iteration * K + slot / WRITTEN_RUNS;
            weight_column = written_start + (slot % WRITTEN_RUNS) * MMB_TILE_VALUES;
        }
    };

    auto decode_unit = [&](int unit, int iteration, int tile_bank,
                           tile_type & tile) {
        const int decode_bank = BANK_IN_GRID ? bank : tile_bank;
        const int slot = unit / HALVES_PER_SLOT;
        const int half = unit % HALVES_PER_SLOT;
        int weight_row;
        int weight_column;
        slot_place(slot, iteration, weight_row, weight_column);
        const char * expert_ptr = bank_weight[decode_bank];
        alignas(16) __hip_bfloat16 values[16];
        mmb_format<QUANT>::decode_row_half(
            geometry.tile(expert_ptr, weight_row, weight_column),
            weight_row % MMB_TILE_ROWS,
            geometry.d_bits(expert_ptr, weight_row, weight_column),
            half,
            values);
        store_values(unit, values, tile);
    };

    auto decode_stage = [&](int iteration, int tile_bank, tile_type & tile) {
#pragma unroll
        for (int pass = 0; pass < DECODE_PASSES; ++pass) {
            const int unit = threadIdx.x + pass * THREADS;
            if constexpr (DECODE_UNITS % THREADS == 0) {
                decode_unit(unit, iteration, tile_bank, tile);
            } else if (unit < DECODE_UNITS) {
                decode_unit(unit, iteration, tile_bank, tile);
            }
        }
    };

    constexpr bool WIDE_DECODE = FUSED && DECODE_SLOTS * TILE_BANKS == THREADS;
    auto decode_wide_stage = [&](int iteration, int stage) {
        const int decode_bank = threadIdx.x / DECODE_SLOTS;
        const int slot = threadIdx.x % DECODE_SLOTS;
        int weight_row;
        int weight_column;
        slot_place(slot, iteration, weight_row, weight_column);
        const char * expert_ptr = bank_weight[decode_bank];
        const char * source =
            geometry.tile(expert_ptr, weight_row, weight_column);
        const uint16_t d_bits =
            geometry.d_bits(expert_ptr, weight_row, weight_column);
        const int row_in_tile = weight_row % MMB_TILE_ROWS;
        alignas(16) __hip_bfloat16 values[16];
#pragma unroll
        for (int half = 0; half < HALVES_PER_SLOT; ++half) {
            mmb_format<QUANT>::decode_row_half(
                source, row_in_tile, d_bits, half, values);
            store_values(
                slot * HALVES_PER_SLOT + half, values,
                tiles[decode_bank][stage]);
        }
    };

    constexpr int A_FRAGMENTS = A_ALL_K ? K / 16 : 1;
    bf16_fragment a[A_FRAGMENTS][M_TILES];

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
#pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
                const int row = min(a_row_base + m_tile * WMMA_M, row_end - 1);
                __hip_bfloat16 * fragment = fragment_data(a[index][m_tile]);
                const int64_t offset =
                    static_cast<int64_t>(row) * CONTRACTED +
                    iteration * K + k_tile;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    fragment[k] =
                        bank_activations[BANK_IN_GRID ? bank : tile_bank][offset + k];
                }
            }
        }
    };

    f32_accumulator accumulators[M_TILES][N_TILES];

    auto multiply = [&](const tile_type & tile, int iteration, int tile_bank) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
#pragma unroll
        for (int k_index = 0; k_index < K / 16; ++k_index) {
            const int k_tile = 16 * k_index;
            if constexpr (!A_ALL_K) {
                if (k_index > 0) {
                    load_a(iteration, tile_bank, k_tile);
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
                        a[A_ALL_K ? k_index : 0][m_tile],
                        b);
                }
            }
        }
    };

    // Prologue: fill stage 0 of every bank the workgroup owns.
    if constexpr (WIDE_DECODE) {
        decode_wide_stage(0, 0);
    } else {
#pragma unroll
        for (int slot = 0; slot < TILE_BANKS; ++slot) {
            decode_stage(0, FUSED ? slot : 0, tiles[slot][0]);
        }
    }

    for (int step = 0; step < ITERATIONS; ++step) {
        const int next = step + 1;
        if constexpr (STAGES == 2) {
            // Two stages alternate between decode and multiply: a single
            // `lds_barrier()` before both retires the previous stage's decode
            // and the previous iteration's multiply without a second barrier.
            if constexpr (!FUSED) {
                load_a(step, 0, 0);
            }
            lds_barrier();
            if (next < ITERATIONS) {
                if constexpr (WIDE_DECODE) {
                    decode_wide_stage(next, next % STAGES);
                } else {
#pragma unroll
                    for (int slot = 0; slot < TILE_BANKS; ++slot) {
                        decode_stage(
                            next, FUSED ? slot : 0, tiles[slot][next % STAGES]);
                    }
                }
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
            // With STAGES >= 3, decoding `step + 1` before the barrier never
            // overwrites the stage `step - 1` tile currently being read.
            if constexpr (!FUSED) {
                load_a(step, 0, 0);
            }
            if (next < ITERATIONS) {
                if constexpr (WIDE_DECODE) {
                    decode_wide_stage(next, next % STAGES);
                } else {
#pragma unroll
                    for (int slot = 0; slot < TILE_BANKS; ++slot) {
                        decode_stage(
                            next, FUSED ? slot : 0, tiles[slot][next % STAGES]);
                    }
                }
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
    }

    if (!wave_has_rows) {
        return;
    }

    __hip_bfloat16 * dst = bank_outputs[BANK_IN_GRID ? bank : 0];
#pragma unroll
    for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
            const int output_row = wave_row_start + m_tile * WMMA_M +
                wmma_c_row(lane, element);
            if (output_row >= row_end) {
                continue;
            }
            const int64_t row_base = static_cast<int64_t>(output_row) * WRITTEN;
#pragma unroll
            for (int n_tile = 0; n_tile < N_TILES; ++n_tile) {
                const int output_column = written_start +
                    n_tile * WMMA_N + wmma_c_col(lane);
                dst[row_base + output_column] =
                    mmb_bf16(accumulators[m_tile][n_tile].values[element]);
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
