// MMB: bf16 WMMA in both directions over a prepacked IQ2 layout. The forward
// and the input gradient differ only in which weight axis the loop walks, so one
// body covers both, and the quantization type is a format trait of the same
// body: IQ2_S needs ten bytes per thirty-two values and IQ2_XXS needs eight. The
// formats are `torch_ggml_ops/_mmb_prepack.py`.

#pragma once

#include <hip/hip_bf16.h>

#include "ck/bf16_wmma.cuh"
#include "ck/mmq_backward.cuh"
#include "vendor/llama_cpp/iq2_s_grid.cuh"
#include "vendor/llama_cpp/iq2_xs_grid.cuh"
#include "vendor/llama_cpp/iq3_xxs_grid.cuh"
#include "vendor/llama_cpp/iq2_xxs_grid.cuh"

namespace torch_ggml_ops::mmb {

using torch_ggml_ops::ck::bf16_fragment;
using torch_ggml_ops::ck::c_column;
using torch_ggml_ops::ck::c_row;
using torch_ggml_ops::ck::f32_accumulator;
using torch_ggml_ops::ck::fragment_data;
using torch_ggml_ops::ck::wmma_f32_16x16x16_bf16;

// One prepacked tile is 16 weight rows by 32 weight columns, which is one
// thirty-two value group of each row. The group's bytes are what differ between
// the quantization types: IQ2_S gathers them from three fields of its block into
// ten bytes, IQ2_XXS keeps them in eight contiguous bytes.
static constexpr int MMB_TILE_ROWS = 16;
static constexpr int MMB_TILE_VALUES = 32;

// Round-to-nearest-even f32 to bf16 bits without the conversion instruction and
// without NaN handling: every value the decode produces is a finite scale times
// a finite magnitude, so nothing here can be NaN or infinite, and the rounding
// is the same RNE that `__float2bfloat16` would do.
static __device__ __forceinline__ uint32_t mmb_bf16_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return bits;
}

// Two of those in one dword: `v_perm_b32` truncates both and joins the two high
// halves, so a pair costs one instruction where the conversion would cost a
// compare, a select and a half-word move.
static __device__ __forceinline__ uint32_t mmb_bf16_pair(float low, float high) {
    return __builtin_amdgcn_perm(
        mmb_bf16_bits(high), mmb_bf16_bits(low), 0x07060302u);
}

// The same rounding for one value, used by the epilogue's stores.
static __device__ __forceinline__ __hip_bfloat16 mmb_bf16(float value) {
    // The pair path lets v_perm_b32 do the truncation. Here the high half has to
    // be shifted down explicitly.
    const uint16_t bits = static_cast<uint16_t>(mmb_bf16_bits(value) >> 16);
    __hip_bfloat16 out;
    __builtin_memcpy(&out, &bits, sizeof(bits));
    return out;
}

// Eight values of one grid group: the low dword's four unsigned magnitudes and
// then the high dword's four, each times the group's scale, with the group's
// sign bits applied in value order. `signs` holds one bit per value.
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

static constexpr int MMB_IQ2_S = 0;
static constexpr int MMB_IQ2_XXS = 1;
static constexpr int MMB_IQ2_XS = 2;
static constexpr int MMB_IQ3_XXS = 3;

// Sixteen values of one prepacked IQ2_S tile row, ten bytes per row: four grid
// indices, four sign bytes, one high-bit byte and one scale-nibble byte. This is
// `decode_iq2_s_group_16` applied to permuted bytes, so the values are
// bit-identical to the canonical decode of the same weights.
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
        mmb_store_grid_group(
            grid_low, grid_high, bytes[4 + group], db, values + 8 * part);
    }
}

// Sixteen values of one prepacked IQ2_XXS tile row, eight bytes per row: four
// grid indices and one thirty-two bit word holding four seven-bit sign codes and
// the scale nibble. A group's eight bytes are contiguous in the canonical block,
// so this row is a copy rather than a gather. This is `decode_iq2_xxs_group_16`
// applied to permuted bytes, so the values are bit-identical to the canonical
// decode of the same weights.
static __device__ __forceinline__ void mmb_decode_iq2_xxs_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(tile) +
        row_in_tile * 8;
    const uint64_t row = *reinterpret_cast<const uint64_t *>(bytes);
    const uint32_t sign_word = static_cast<uint32_t>(row >> 32);
    const float d = __half2float(__ushort_as_half(d_bits));
    // The scale nibble covers thirty-two values, so both halves read the same
    // one, and the four sign codes are seven bits each in the word above.
    const float db = d *
        (0.5f + static_cast<float>(sign_word >> 28)) * 0.25f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = 2 * half + part;
        // A seven-bit code is a sign pattern, and the eighth sign is its parity:
        // `unpack_ksigns`, which is what the canonical decode of this type does.
        const uint32_t code = (sign_word >> (7 * group)) & 0x7fu;
        const uint32_t signs = code ^ ((__popc(code) & 1u) << 7);
        const int grid_index =
            static_cast<int>((row >> (8 * group)) & 0xffu);
        const uint64_t grid = iq2xxs_grid[grid_index];
        // Split so an extraction from the upper half is a 32-bit shift.
        const uint32_t grid_low = static_cast<uint32_t>(grid);
        const uint32_t grid_high = static_cast<uint32_t>(grid >> 32);
        mmb_store_grid_group(
            grid_low, grid_high, signs, db, values + 8 * part);
    }
}

// Sixteen values of one prepacked IQ2_XS tile row. A thirty-two value group of
// this type is four sixteen-bit words - nine grid-index bits and a seven-bit
// sign code each - plus one scale byte that covers sixteen values per nibble, so
// the prepack keeps the two apart: eight bytes of words per row, and a strip of
// one scale byte per row behind them.
//
// The tile's row width is therefore not what the decode indexes: `tile` is the
// tile's base, the words live at `8 * row_in_tile` and the scales at
// `MMB_IQ2_XS_QS_BYTES + row_in_tile`.
static constexpr int MMB_IQ2_XS_QS_BYTES = MMB_TILE_ROWS * 8;
static constexpr int MMB_IQ2_XS_TILE_BYTES = MMB_IQ2_XS_QS_BYTES + MMB_TILE_ROWS;

static __device__ __forceinline__ void mmb_decode_iq2_xs_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    uint32_t words;
    __builtin_memcpy(&words, tile + row_in_tile * 8 + 4 * half, sizeof(words));
    const float d = __half2float(__ushort_as_half(d_bits));
    const int scale = static_cast<int>(
        static_cast<uint8_t>(tile[MMB_IQ2_XS_QS_BYTES + row_in_tile]) >>
            (4 * half) & 0x0f);
    const float db = d * (0.5f + static_cast<float>(scale)) * 0.25f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const uint32_t word = (words >> (16 * part)) & 0xffffu;
        const uint64_t grid = iq2xs_grid[static_cast<int>(word & 511u)];
        // Seven sign bits plus their parity, which is the canonical expansion
        // (`ksigns_iq2xs`) without a table.
        const uint32_t code = word >> 9;
        const uint32_t signs = code ^ ((__popc(code) & 1u) << 7);
        // Split so an extraction from the upper half is a 32-bit shift.
        const uint32_t grid_low = static_cast<uint32_t>(grid);
        const uint32_t grid_high = static_cast<uint32_t>(grid >> 32);
        mmb_store_grid_group(
            grid_low, grid_high, signs, db, values + 8 * part);
    }
}

// Sixteen values of one prepacked IQ3_XXS tile row. A thirty-two value group of
// this type is eight grid-index bytes - four sub-groups of eight values, two
// four-value entries each - followed by one word of four seven-bit sign codes
// and the scale nibble, and that word covers the whole thirty-two values. Twelve
// bytes a row, which is a multiple of four, so unlike IQ2_XS the row needs no
// split: every read the decode makes stays naturally aligned.
static __device__ __forceinline__ void mmb_decode_iq3_xxs_row_half(
        const char * __restrict__ tile,
        int row_in_tile,
        uint16_t d_bits,
        int half,
        __hip_bfloat16 * values) {
    const char * row = tile + row_in_tile * 12;
    uint32_t indices;
    uint32_t sign_word;
    __builtin_memcpy(&indices, row + 4 * half, sizeof(indices));
    __builtin_memcpy(&sign_word, row + 8, sizeof(sign_word));
    const float d = __half2float(__ushort_as_half(d_bits));
    // One scale nibble covers all thirty-two values of the group.
    const float db = d * (0.5f + static_cast<float>(sign_word >> 28)) * 0.5f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        // A sub-group is eight values: two four-value grid entries and one
        // seven-bit sign code, which expands to eight sign bits by its parity.
        const int group = 2 * half + part;
        const uint32_t code = (sign_word >> (7 * group)) & 0x7fu;
        const uint32_t signs = code ^ ((__popc(code) & 1u) << 7);
        const int first = static_cast<int>((indices >> (8 * 2 * part)) & 0xffu);
        const int second =
            static_cast<int>((indices >> (8 * (2 * part + 1))) & 0xffu);
        mmb_store_grid_group(
            iq3xxs_grid[first], iq3xxs_grid[second], signs, db,
            values + 8 * part);
    }
}

// The format the body decodes. A tile row is one thirty-two value group.
template <int QUANT> struct mmb_format;

template <> struct mmb_format<MMB_IQ2_S> {
    static constexpr int TILE_BYTES = MMB_TILE_ROWS * 10;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq2_s_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <> struct mmb_format<MMB_IQ2_XXS> {
    static constexpr int TILE_BYTES = MMB_TILE_ROWS * 8;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq2_xxs_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <> struct mmb_format<MMB_IQ3_XXS> {
    static constexpr int TILE_BYTES = MMB_TILE_ROWS * 12;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq3_xxs_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

template <> struct mmb_format<MMB_IQ2_XS> {
    static constexpr int TILE_BYTES = MMB_IQ2_XS_TILE_BYTES;

    static __device__ __forceinline__ void decode_row_half(
            const char * __restrict__ tile, int row_in_tile, uint16_t d_bits,
            int half, __hip_bfloat16 * values) {
        mmb_decode_iq2_xs_row_half(tile, row_in_tile, d_bits, half, values);
    }
};

// The tile's parameters are `(ROWS, COLUMNS)`, so these arguments hand the
// body's written extent to the tile's row count and its stage depth to the tile
// row. Swapping them still compiles and still reads back for the forward, and
// scrambles the backward.
template <int COLUMNS, int K_STAGE, int PADDING, int SWIZZLE, int GRAIN>
using mmb_tile = torch_ggml_ops::ck::backward_shared_b_tile<
    COLUMNS, K_STAGE, PADDING, SWIZZLE, GRAIN>;

template <int QUANT> struct mmb_geometry {
    static constexpr int TILE_BYTES = mmb_format<QUANT>::TILE_BYTES;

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
        return expert + d_plane_bytes() + index * TILE_BYTES;
    }
};

// The MMB body. `FORWARD` selects the direction and `QUANT` the prepacked
// format. Everything else is the geometry, and every parameter is named by the
// wrapper that instantiates the body - none of them is defaulted, because a
// body built with the wrong geometry or format is a different kernel and not a
// quieter one.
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
    bool SEQUENTIAL,
    int QUANT>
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
    const mmb_geometry<QUANT> geometry{OUT_FEATURES, IN_FEATURES};

    // A pair either serves one projection per workgroup, with the bank in the
    // fastest grid axis so the two banks are co-scheduled tile by tile, or
    // accumulates both projections into one output tile. The first form needs
    // one shared tile per stage, the second needs one per bank.
    static_assert(BANKS == 1 || BANKS == 2, "a pair carries one or two banks");
    // A fused pair stages both banks at once and multiplies them per stage. A
    // sequential pair stages one bank at a time and runs the whole contraction
    // once per bank into the same accumulators. The second form needs half the
    // shared memory and reaches the same value.
    constexpr bool FUSED = BANKS == 2 && !BANK_IN_GRID && !SEQUENTIAL;
    constexpr int TILE_BANKS = FUSED ? 2 : 1;
    constexpr int PASSES = SEQUENTIAL ? BANKS : 1;
    const int bank = BANK_IN_GRID ? (blockIdx.x & 1) : 0;
    const int panel = BANK_IN_GRID ? (blockIdx.x >> 1) : blockIdx.x;
    const int64_t expert_offset = static_cast<int64_t>(expert) * bytes_per_expert;
    const char * bank_weight[2] = {
        prepacked_first + expert_offset, prepacked_second + expert_offset};
    const __hip_bfloat16 * bank_activations[2] = {
        activations_first, activations_second};
    // Only the forward pair, whose banks are independent products, writes two
    // outputs. A fused backward accumulates into the first.
    __hip_bfloat16 * bank_outputs[2] = {output_first, output_second};
    const int written_start = panel * COLUMNS;

    const int wave = threadIdx.x / torch_ggml_ops::ck::BACKWARD_WAVE_SIZE;
    const int lane = threadIdx.x % torch_ggml_ops::ck::BACKWARD_WAVE_SIZE;
    const int m_per_wave = M_TILES * torch_ggml_ops::ck::BACKWARD_M_PER_TILE;
    const int wave_row_start = row_start + wave * m_per_wave;
    const bool wave_has_rows = wave_row_start < row_end;
    const int a_row_base =
        wave_row_start + torch_ggml_ops::ck::c_row(lane);

    __shared__ tile_type tiles[TILE_BANKS][STAGES];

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

    // One slot is one weight row's thirty-two consecutive columns. Where it sits
    // in the stage depends on the direction only.
    auto slot_place = [&](int slot, int iteration, int & weight_row,
                          int & weight_column) {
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
    };

    // Which bank a decode reads: the launch decides it in the grid form, the
    // tile index in the fused form, and the pass in the sequential one.
    auto bank_of = [&](int slot, int base_bank) {
        return BANK_IN_GRID ? bank : (FUSED ? slot : base_bank);
    };

    auto decode_unit = [&](int unit, int iteration, int tile_bank,
                           tile_type & tile) {
        // In the grid form one workgroup serves one bank and the tile index is
        // always zero. In the fused form the tile index is the bank.
        const int decode_bank = BANK_IN_GRID ? bank : tile_bank;
        const int slot = unit / HALVES_PER_SLOT;
        const int half = unit % HALVES_PER_SLOT;
        int weight_row;
        int weight_column;
        if constexpr (FORWARD) {
            weight_row = written_start + slot / STAGE_RUNS;
            weight_column = iteration * K + (slot % STAGE_RUNS) * MMB_TILE_VALUES;
        } else {
            weight_row = iteration * K + slot / WRITTEN_RUNS;
            weight_column = written_start + (slot % WRITTEN_RUNS) * MMB_TILE_VALUES;
        }
        const char * expert = bank_weight[decode_bank];
        __hip_bfloat16 values[16];
        mmb_format<QUANT>::decode_row_half(
            geometry.tile(expert, weight_row, weight_column),
            weight_row % MMB_TILE_ROWS,
            geometry.d_bits(expert, weight_row, weight_column), half, values);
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

    // A fused pair whose slots divide the workgroup between its banks has one
    // unit per thread if a unit is a whole slot: sixty-four slots of each of two
    // banks over a hundred and twenty-eight threads. The row's place, its tile
    // offset and its scale index are then computed once per thirty-two values
    // instead of once per sixteen, and a thread decodes one bank only, so the two
    // decodes stay independent.
    constexpr bool WIDE_DECODE = FUSED && DECODE_SLOTS * TILE_BANKS == THREADS;
    auto decode_wide_stage = [&](int iteration, int stage) {
        const int decode_bank =
            bank_of(threadIdx.x / DECODE_SLOTS, 0);
        const int slot = threadIdx.x % DECODE_SLOTS;
        int weight_row;
        int weight_column;
        slot_place(slot, iteration, weight_row, weight_column);
        const char * expert = bank_weight[decode_bank];
        const char * source =
            geometry.tile(expert, weight_row, weight_column);
        const uint16_t d_bits =
            geometry.d_bits(expert, weight_row, weight_column);
        const int row_in_tile = weight_row % MMB_TILE_ROWS;
        __hip_bfloat16 values[16];
#pragma unroll
        for (int half = 0; half < HALVES_PER_SLOT; ++half) {
            mmb_format<QUANT>::decode_row_half(
                source, row_in_tile, d_bits, half, values);
            store_values(
                slot * HALVES_PER_SLOT + half, values,
                tiles[decode_bank][stage]);
        }
    };

    // `A_ALL_K` holds every k-tile of the stage, which covers their global
    // latency across the barrier. One k-tile at a time costs less register space
    // and exposes that latency.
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
                const int row = min(a_row_base + m_tile * 16, row_end - 1);
                __hip_bfloat16 * fragment = fragment_data(a[index][m_tile]);
                const int offset = row * CONTRACTED + iteration * K + k_tile;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    fragment[k] =
                        bank_activations[BANK_IN_GRID ? bank : tile_bank][offset + k];
                }
            }
        }
    };

    f32_accumulator accumulators[M_TILES][N_TILES];

    auto multiply = [&](tile_type & tile, int iteration, int tile_bank) {
        if (SKIP_INACTIVE_M && !wave_has_rows) {
            return;
        }
        auto one_fragment = [&](int k_tile, int k_index, int n_tile) {
            // The reader fills all four chunks, so this needs no initializer.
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
                    load_a(iteration, tile_bank, k_tile);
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
    //
    // A sequential pair folds its passes into this loop rather than wrapping a
    // second one around it: the bank is then a function of the step, the loop
    // body exists once, and the accumulators survive the bank switch.
    constexpr int STEPS = ITERATIONS * PASSES;
    // The prologue fills stage zero of every bank the workgroup owns.
    if constexpr (WIDE_DECODE) {
        decode_wide_stage(0, 0);
    } else {
        for (int slot = 0; slot < TILE_BANKS; ++slot) {
            decode_stage(0, FUSED ? slot : 0, tiles[slot][0]);
        }
    }
    for (int step = 0; step < STEPS; ++step) {
        const int iteration = SEQUENTIAL ? step % ITERATIONS : step;
        const int base_bank = SEQUENTIAL ? step / ITERATIONS : 0;
        const int next = step + 1;
        const int next_iteration = SEQUENTIAL ? next % ITERATIONS : next;
        const int next_bank = SEQUENTIAL ? next / ITERATIONS : 0;
        if constexpr (STAGES == 2) {
            // Two stages rotate between "being decoded" and "being multiplied",
            // so the decode of the next stage would overwrite the tile the
            // previous multiply is still reading and needs a barrier of its own.
            // A fused pair loads each bank's fragments beside its own multiply:
            // there is one A array, and the second bank's load would otherwise
            // overwrite the first bank's before it is used.
            if constexpr (!FUSED) {
                for (int slot = 0; slot < TILE_BANKS; ++slot) {
                    load_a(iteration, FUSED ? slot : base_bank, 0);
                }
            }
            __syncthreads();
            if (next < STEPS) {
                if constexpr (WIDE_DECODE) {
                    decode_wide_stage(next_iteration, next % STAGES);
                } else {
                    for (int slot = 0; slot < TILE_BANKS; ++slot) {
                        decode_stage(
                            next_iteration, FUSED ? slot : next_bank,
                            tiles[slot][next % STAGES]);
                    }
                }
            }
            for (int slot = 0; slot < TILE_BANKS; ++slot) {
                const int tile_bank = FUSED ? slot : base_bank;
                if constexpr (FUSED) {
                    load_a(iteration, tile_bank, 0);
                }
                multiply(tiles[slot][step % STAGES], iteration, tile_bank);
            }
            if (next < STEPS) {
                __syncthreads();
            }
        } else {
            if constexpr (!FUSED) {
                for (int slot = 0; slot < TILE_BANKS; ++slot) {
                    load_a(iteration, FUSED ? slot : base_bank, 0);
                }
            }
            if (next < STEPS) {
                if constexpr (WIDE_DECODE) {
                    decode_wide_stage(next_iteration, next % STAGES);
                } else {
                    for (int slot = 0; slot < TILE_BANKS; ++slot) {
                        decode_stage(
                            next_iteration, FUSED ? slot : next_bank,
                            tiles[slot][next % STAGES]);
                    }
                }
            }
            __syncthreads();
            for (int slot = 0; slot < TILE_BANKS; ++slot) {
                const int tile_bank = FUSED ? slot : base_bank;
                if constexpr (FUSED) {
                    load_a(iteration, tile_bank, 0);
                }
                multiply(tiles[slot][step % STAGES], iteration, tile_bank);
            }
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
                    bank_outputs[BANK_IN_GRID ? bank : 0]
                        [output_row * WRITTEN + output_column] =
                            mmb_bf16(
                                accumulators[m_tile][n_tile].values[element]);
                }
            }
        }
    }
}

// The direction wrappers, parameterised: a catalog row pins every knob the body
// exposes, so a tuning candidate is one table row and one code object. The
// shaped parameters come from the row too, so one wrapper serves the
// single-projection keys and the paired ones.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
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
        true, OUT_FEATURES, IN_FEATURES, STAGES, true, K_STAGE, N_TILES,
        THREADS, PADDING, M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K, 1, false,
        false, MMB_IQ2_S>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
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
        false, OUT_FEATURES, IN_FEATURES, STAGES, true, K_STAGE, N_TILES,
        THREADS, PADDING, M_TILES_PER_WAVE, SWIZZLE, GRAIN, A_ALL_K, 1, false,
        false, MMB_IQ2_S>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

// The paired forward: two banks, two outputs, and the bank in the fastest grid
// axis so both are co-scheduled tile by tile and read the same activation rows
// within moments of each other. Argument order mirrors the MMQ pair body.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_forward_iq2_s_body(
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
        false, MMB_IQ2_S>(
            activations, activations, prepacked_first, prepacked_second,
            output_first, output_second, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

// The paired backward accumulates both projections into one output tile: the
// two gradients contract into the same accumulators, so the output is written
// once instead of twice plus an add pass.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_backward_iq2_s_body(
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
        false, MMB_IQ2_S>(
            first_grad_output, second_grad_output, prepacked_first,
            prepacked_second, output, output, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

// The paired backward with the banks taken in turn: one bank's tile is resident
// at a time, the contraction runs once per bank into the same accumulators, and
// the output is still written once. Half the shared memory of the fused form,
// and the same value.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void
    grouped_mmb_pair_backward_sequential_iq2_s_body(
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
        true>(
            first_grad_output, second_grad_output, prepacked_first,
            prepacked_second, output, output, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

// The IQ2_XXS instantiations. The format is a template argument of the body and
// the catalog row names the body, so the rendered kernel and the prepack the
// row declares cannot disagree about the byte layout.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_forward_iq2_xxs_body(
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
        false, MMB_IQ2_XXS>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_backward_iq2_xxs_body(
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
        false, MMB_IQ2_XXS>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_forward_iq2_xxs_body(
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
        false, MMB_IQ2_XXS>(
            activations, activations, prepacked_first, prepacked_second,
            output_first, output_second, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_backward_iq2_xxs_body(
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
        false, MMB_IQ2_XXS>(
            first_grad_output, second_grad_output, prepacked_first,
            prepacked_second, output, output, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

// The IQ2_XS instantiations. This type's tile is a byte shorter per row than
// IQ2_XXS's and its scale bytes live in a strip behind the words rather than in
// the row, so the format trait carries the tile byte count as well as the decode.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_forward_iq2_xs_body(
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
        false, MMB_IQ2_XS>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_backward_iq2_xs_body(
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
        false, MMB_IQ2_XS>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_forward_iq2_xs_body(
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
        false, MMB_IQ2_XS>(
            activations, activations, prepacked_first, prepacked_second,
            output_first, output_second, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_pair_backward_iq2_xs_body(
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
        false, MMB_IQ2_XS>(
            first_grad_output, second_grad_output, prepacked_first,
            prepacked_second, output, output, task_count, task_experts,
            task_row_starts, task_row_ends, bytes_per_expert);
}

// The IQ3_XXS instantiations. This type's group is twelve bytes - eight grid
// indices and one word of sign codes and the scale - so a row needs no split.
template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_forward_iq3_xxs_body(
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
        false, MMB_IQ3_XXS>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

template <
    int OUT_FEATURES, int IN_FEATURES, int STAGES, int K_STAGE, int N_TILES,
    int THREADS, int PADDING, int M_TILES_PER_WAVE, int SWIZZLE, int GRAIN,
    bool A_ALL_K>
static __device__ __forceinline__ void grouped_mmb_backward_iq3_xxs_body(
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
        false, MMB_IQ3_XXS>(
            activations, activations, prepacked, prepacked, output, output,
            task_count, task_experts, task_row_starts, task_row_ends,
            bytes_per_expert);
}

} // namespace torch_ggml_ops::mmb
