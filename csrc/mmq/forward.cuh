#pragma once

#include "load_tiles.cuh"
#include "mma_i8.cuh"
#include "quantize.cuh"
#include "vec_dot.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::mmq {

template <int J, bool FULL_I, bool FULL_J>
static __device__ __forceinline__ void write_back_bf16(
        const float * sum,
        __hip_bfloat16 * dst,
        int stride,
        int i_max,
        int j_max) {
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    constexpr int ntx = MMQ_ROWS_PER_WARP / tile_C::I;
    const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
                const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                if ((FULL_J || j <= j_max) && (FULL_I || i <= i_max)) {
                    dst[static_cast<int64_t>(j) * stride + i] =
                        __float2bfloat16(sum[(j0 / tile_C::J + n) * tile_C::ne + l]);
                }
            }
        }
    }
}

// Staged write-back through LDS so each lane writes one aligned 16-byte BF16
// vector with packed `__float22bfloat162_rn` rounding. Exact-tile only.
template <int J, bool FULL_I, bool FULL_J>
static __device__ __forceinline__ void write_back_bf16_staged(
        const float * sum,
        __hip_bfloat16 * dst,
        int stride,
        float * stage) {
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    constexpr int ne = tile_C::ne;
    constexpr int lanes_per_row = MMQ_I / 8;
    constexpr int rows_per_pass = MMQ_NTHREADS / lanes_per_row;
    constexpr int chunk = J < 64 ? J : 64;
    constexpr int row_words = MMQ_I + 2;
    static_assert(FULL_I && FULL_J, "the staged write-back is exact-tile only");
    static_assert(J % 16 == 0, "the staged write-back walks 16-row C fragments");
    static_assert(MMQ_I % 8 == 0, "eight columns per lane per store");
    static_assert(chunk % 16 == 0 && rows_per_pass % 16 == 0);
    static_assert(chunk % rows_per_pass == 0, "a pass covers whole rows");

    const int lane = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int fragment_row = threadIdx.x % 16;
    const int fragment_column = threadIdx.x / 16;
    const int i0 = threadIdx.y * tile_C::I;

    for (int base = 0; base < J; base += chunk) {
#pragma unroll
        for (int j0 = 0; j0 < chunk; j0 += 16) {
#pragma unroll
            for (int l = 0; l < ne; ++l) {
                stage[(j0 + fragment_row) * row_words + i0 + 2 * l + fragment_column] =
                    sum[(base / 16 + j0 / 16) * ne + l];
            }
        }
        lds_barrier();
#pragma unroll
        for (int pass = 0; pass < chunk / rows_per_pass; ++pass) {
            const int row = pass * rows_per_pass + lane / lanes_per_row;
            const int column = (lane % lanes_per_row) * 8;
            const float * source = stage + row * row_words + column;
            union {
                __hip_bfloat162 pairs[4];
                uint4 vector;
            } packed;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                packed.pairs[pair] = __float22bfloat162_rn(
                    make_float2(source[2 * pair], source[2 * pair + 1]));
            }
            *reinterpret_cast<uint4 *>(
                dst + static_cast<int64_t>(base + row) * stride + column) =
                packed.vector;
        }
        if (base + chunk < J) {
            lds_barrier();
        }
    }
}

template <int J, bool FULL_J, typename Policy>
static __device__ __forceinline__ void load_activation_plane(
        const int * __restrict__ activation_k,
        int * __restrict__ tile_y,
        int j_max) {
    constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
    const int lane = threadIdx.y * WARP_SIZE + threadIdx.x;
    if constexpr (Policy::fragment_act) {
        if (lane < J) {
            const int src_row = FULL_J ? lane : min(lane, j_max);
            __builtin_memcpy(
                tile_y + lane * Policy::meta_stride,
                activation_k + static_cast<int64_t>(src_row) * q8_block_ints,
                16);
        }
    } else {
        constexpr int tile_ints = J * MMQ_TILE_Y_K;
        constexpr int padded_ints = pad_up(tile_ints, MMQ_NTHREADS);
        const int valid_ints = min(j_max + 1, J) * q8_block_ints;
#pragma unroll
        for (int l0 = 0; l0 < padded_ints; l0 += MMQ_NTHREADS) {
            const int l = l0 + lane;
            if constexpr (FULL_J && tile_ints % MMQ_NTHREADS == 0) {
                tile_y[l] = activation_k[l];
            } else if constexpr (FULL_J) {
                tile_y[l] = activation_k[min(l, tile_ints - 1)];
            } else {
                tile_y[l] = activation_k[min(l, valid_ints - 1)];
            }
        }
    }
}

template <ggml_type TYPE, bool TABLE_DECODE, typename Policy>
static __device__ __forceinline__ void init_decode_table(int * tile_x) {
    if constexpr (TABLE_DECODE) {
        static_assert(
            TYPE == GGML_TYPE_Q2_0 || TYPE == GGML_TYPE_Q5_0,
            "the level table serves Q2_0 and Q5_0 only");
        constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
        int * levels = tile_x + MMQ_I * sram_stride;
        const int lane = threadIdx.y * WARP_SIZE + threadIdx.x;
        if constexpr (TYPE == GGML_TYPE_Q2_0) {
            for (int entry = lane; entry < 256; entry += MMQ_NTHREADS) {
                levels[entry] = q2_0_spread_levels(entry);
            }
        } else {
            for (int entry = lane; entry < 16; entry += MMQ_NTHREADS) {
                levels[entry] = q5_0_spread_bits(entry);
            }
        }
        lds_barrier();
    }
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    bool FULL_I,
    bool FULL_J,
    int TAIL_VALUES,
    bool TABLE_DECODE,
    typename Policy>
static __device__ __forceinline__ void dense_mmq_bf16_body(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int nrows_weight,
        int nrows_activation,
        int nrows_activation_padded,
        int blocks_per_weight_row) {
    static_assert(
        TAIL_VALUES == 0 || TAIL_VALUES == 128,
        "a tail stage holds one 128-value vector dot call");
    static_assert(
        TAIL_VALUES == 0 || TYPE == GGML_TYPE_Q4_0 || TYPE == GGML_TYPE_Q5_0 ||
            TYPE == GGML_TYPE_Q8_0 || TYPE == GGML_TYPE_Q2_0 ||
            TYPE == GGML_TYPE_IQ4_NL,
        "a tail stage needs a loader that can address a half stage");
    static_assert(
        TAIL_VALUES == 0 || FIXED_BLOCKS_PER_WEIGHT_ROW > 0,
        "a tail stage requires the exact contraction length");
    static_assert(
        !Policy::fragment_act || TAIL_VALUES == 0,
        "the fragment activation path owns whole stages only");

    const int tile_i = blockIdx.x;
    const int tile_j = blockIdx.y;
    const int i_max = nrows_weight - tile_i * MMQ_I - 1;
    const int j_max = nrows_activation - tile_j * J - 1;
    if (j_max < 0 || i_max < 0) {
        return;
    }

    constexpr int tail_window_offset = TAIL_VALUES == 0
        ? 0
        : (FIXED_BLOCKS_PER_WEIGHT_ROW - 2) * MMQ_ITER_K + TAIL_VALUES;
    constexpr int row_values = TAIL_VALUES == 0
        ? 0
        : (FIXED_BLOCKS_PER_WEIGHT_ROW - 1) * MMQ_ITER_K + TAIL_VALUES;
    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    constexpr int activation_ints = Policy::fragment_act
        ? J * Policy::meta_stride
        : pad_up(J * MMQ_TILE_Y_K, MMQ_NTHREADS);
    constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
    static_assert(MMQ_TILE_Y_K == q8_block_ints, "unexpected Q8_1 block size");

    extern __shared__ int shared[];
    int * tile_y = shared;
    int * tile_x = tile_y + activation_ints;

    float sum[J * MMQ_I / MMQ_NTHREADS] = {0.0f};
    init_decode_table<TYPE, TABLE_DECODE, Policy>(tile_x);

    const int kernel_blocks_per_weight_row = FIXED_BLOCKS_PER_WEIGHT_ROW > 0
        ? FIXED_BLOCKS_PER_WEIGHT_ROW
        : blocks_per_weight_row;
    const int64_t activation_plane_stride =
        static_cast<int64_t>(nrows_activation_padded) * q8_block_ints;

    for (int kb = 0; kb < kernel_blocks_per_weight_row; ++kb) {
        const bool tail =
            TAIL_VALUES > 0 && kb + 1 == kernel_blocks_per_weight_row;
        if constexpr (TAIL_VALUES > 0) {
            mmq_load_window<TYPE, !FULL_I, TABLE_DECODE, Policy>(
                weights,
                tile_x,
                static_cast<int64_t>(tile_i) * MMQ_I * row_values +
                    (tail ? tail_window_offset : kb * MMQ_ITER_K),
                row_values,
                i_max);
        } else {
            const int64_t weight_block_offset =
                static_cast<int64_t>(tile_i) * MMQ_I * kernel_blocks_per_weight_row + kb;
            mmq_load_target<TYPE, !FULL_I, TABLE_DECODE, Policy>(
                weights,
                tile_x,
                weight_block_offset,
                i_max,
                kernel_blocks_per_weight_row);
        }

        const int * activation_k0 = activations +
            static_cast<int64_t>(2 * kb) * activation_plane_stride +
            static_cast<int64_t>(tile_j) * J * q8_block_ints;
        load_activation_plane<J, FULL_J, Policy>(activation_k0, tile_y, j_max);
        const int * stage_y0 = Policy::fragment_act ? activation_k0 : tile_y;
        lds_barrier();

        if constexpr (TAIL_VALUES > 0) {
            if (!tail) {
                mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
                    tile_x, stage_y0, sum, 0, tile_y, j_max);
            }
        } else {
            mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
                tile_x, stage_y0, sum, 0, tile_y, j_max);
        }
        lds_barrier();

        const int * stage_y1 = stage_y0;
        if constexpr (TAIL_VALUES > 0) {
            if (!tail) {
                const int * activation_k1 = activation_k0 + activation_plane_stride;
                load_activation_plane<J, FULL_J, Policy>(
                    activation_k1, tile_y, j_max);
                lds_barrier();
            }
        } else {
            const int * activation_k1 = activation_k0 + activation_plane_stride;
            load_activation_plane<J, FULL_J, Policy>(
                activation_k1, tile_y, j_max);
            stage_y1 = Policy::fragment_act ? activation_k1 : tile_y;
            lds_barrier();
        }
        mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
            tile_x, stage_y1, sum, MMQ_TILE_NE_K, tile_y, j_max);
        if (kb + 1 < kernel_blocks_per_weight_row || Policy::staged_epilogue) {
            lds_barrier();
        }
    }

    __hip_bfloat16 * tile_dst =
        dst + static_cast<int64_t>(tile_j) * J * nrows_weight + tile_i * MMQ_I;
    if constexpr (Policy::staged_epilogue) {
        constexpr int stage_chunk = J < 64 ? J : 64;
        static_assert(
            activation_ints + MMQ_I * sram_stride >= stage_chunk * (MMQ_I + 2),
            "dynamic LDS must cover the staged write-back buffer");
        write_back_bf16_staged<J, FULL_I, FULL_J>(
            sum, tile_dst, nrows_weight, reinterpret_cast<float *>(shared));
    } else {
        write_back_bf16<J, FULL_I, FULL_J>(
            sum, tile_dst, nrows_weight, i_max, j_max);
    }
}

template <int J, int GROUPS, int BLOCKS_PER_WEIGHT_ROW>
static __device__ __forceinline__ void batched_mmq_q8_0_bf16_body(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int tokens,
        int nrows_weight,
        int64_t bytes_per_group) {
    constexpr ggml_type TYPE = GGML_TYPE_Q8_0;
    using Policy = MmqForwardPolicy<>;
    constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
    static_assert(MMQ_TILE_Y_K == q8_block_ints, "unexpected batched Q8 tile layout");

    const int tile_i = blockIdx.x;
    const int token_start = blockIdx.y * J;
    const int group = blockIdx.z;
    const int i_max = min(MMQ_I, nrows_weight - tile_i * MMQ_I) - 1;
    const int j_max = min(J, tokens - token_start) - 1;
    if (j_max < 0 || i_max < 0) {
        return;
    }

    const int64_t total_activation_rows = static_cast<int64_t>(tokens) * GROUPS;
    const char * group_weights = weights + static_cast<int64_t>(group) * bytes_per_group;
    extern __shared__ int shared[];
    int * tile_y = shared;
    int * tile_x = tile_y + pad_up(J * MMQ_TILE_Y_K, MMQ_NTHREADS);
    float sum[J * MMQ_I / MMQ_NTHREADS] = {0.0f};
    const int lane = threadIdx.y * WARP_SIZE + threadIdx.x;

#pragma unroll 1
    for (int kb = 0; kb < BLOCKS_PER_WEIGHT_ROW; ++kb) {
        const int64_t weight_block_offset =
            static_cast<int64_t>(tile_i) * MMQ_I * BLOCKS_PER_WEIGHT_ROW + kb;
        mmq_load_target<TYPE, false, false, Policy>(
            group_weights, tile_x, weight_block_offset, i_max, BLOCKS_PER_WEIGHT_ROW);

#pragma unroll
        for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += MMQ_NTHREADS) {
            const int l = l0 + lane;
            const int local_token = l / q8_block_ints;
            const int q8_int = l % q8_block_ints;
            if (local_token <= j_max) {
                const int64_t activation_row =
                    static_cast<int64_t>(token_start + local_token) * GROUPS + group;
                tile_y[l] = activations[
                    (static_cast<int64_t>(2 * kb) * total_activation_rows +
                     activation_row) * q8_block_ints + q8_int];
            } else {
                tile_y[l] = 0;
            }
        }
        lds_barrier();
        mmq_vec_dot_target<TYPE, J, Policy, false>(
            tile_x, tile_y, sum, 0, tile_y, j_max);
        lds_barrier();

#pragma unroll
        for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += MMQ_NTHREADS) {
            const int l = l0 + lane;
            const int local_token = l / q8_block_ints;
            const int q8_int = l % q8_block_ints;
            if (local_token <= j_max) {
                const int64_t activation_row =
                    static_cast<int64_t>(token_start + local_token) * GROUPS + group;
                tile_y[l] = activations[
                    (static_cast<int64_t>(2 * kb + 1) * total_activation_rows +
                     activation_row) * q8_block_ints + q8_int];
            } else {
                tile_y[l] = 0;
            }
        }
        lds_barrier();
        mmq_vec_dot_target<TYPE, J, Policy, false>(
            tile_x, tile_y, sum, MMQ_TILE_NE_K, tile_y, j_max);
        if (kb + 1 < BLOCKS_PER_WEIGHT_ROW) {
            lds_barrier();
        }
    }

    write_back_bf16<J, true, false>(
        sum,
        dst + (static_cast<int64_t>(token_start) * GROUPS + group) * nrows_weight +
            tile_i * MMQ_I,
        GROUPS * nrows_weight,
        i_max,
        j_max);
}

template <int J, int N>
static __device__ __forceinline__ void load_grouped_activation_plane_regs(
        const int * __restrict__ activation,
        int (&regs)[N],
        const int lane,
        const int valid_ints) {
    constexpr int tile_ints = J * MMQ_TILE_Y_K;
#pragma unroll
    for (int index = 0; index < N; ++index) {
        const int l = lane + index * MMQ_NTHREADS;
        regs[index] = l < tile_ints && l < valid_ints ? activation[l] : 0;
    }
}

template <int J, int N>
static __device__ __forceinline__ void store_grouped_activation_plane_regs(
        int * __restrict__ tile_y,
        const int (&regs)[N],
        const int lane) {
    constexpr int tile_ints = J * MMQ_TILE_Y_K;
#pragma unroll
    for (int index = 0; index < N; ++index) {
        const int l = lane + index * MMQ_NTHREADS;
        if (l < tile_ints) {
            tile_y[l] = regs[index];
        }
    }
}

template <ggml_type TYPE, int J, bool FIXED_SHAPE, bool FULL_J, typename Policy>
static __device__ __forceinline__ void grouped_mmq_k_block(
        const char * __restrict__ expert_weights,
        const int * __restrict__ activations,
        int * __restrict__ tile_x,
        int * __restrict__ tile_y,
        float * __restrict__ sum,
        int tile_i,
        int row_start,
        int j_max,
        int nrows_activation,
        int kernel_blocks_per_weight_row,
        int i_max,
        int kb) {
    constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
    const int64_t activation_plane_stride =
        static_cast<int64_t>(nrows_activation) * q8_block_ints;
    const int valid_activation_ints = (j_max + 1) * q8_block_ints;
    const int * activation_k = activations +
        (static_cast<int64_t>(2 * kb) * nrows_activation + row_start) * q8_block_ints;
    const int64_t weight_block_offset =
        static_cast<int64_t>(tile_i) * MMQ_I * kernel_blocks_per_weight_row + kb;

    if constexpr (!Policy::compact_tile) {
        mmq_load_target<TYPE, !FIXED_SHAPE, false, Policy>(
            expert_weights, tile_x, weight_block_offset, i_max,
            kernel_blocks_per_weight_row);
    }

    constexpr bool use_prefetch_regs =
        Policy::prefetch_act && !Policy::fragment_act;
    constexpr int plane_regs =
        use_prefetch_regs ? (J * MMQ_TILE_Y_K + MMQ_NTHREADS - 1) / MMQ_NTHREADS : 1;
    int plane_buffer[plane_regs];
    if constexpr (use_prefetch_regs) {
        const int lane = threadIdx.y * WARP_SIZE + threadIdx.x;
        load_grouped_activation_plane_regs<J>(
            activation_k + activation_plane_stride,
            plane_buffer,
            lane,
            valid_activation_ints);
    }

    load_activation_plane<J, FULL_J, Policy>(activation_k, tile_y, j_max);
    if constexpr (Policy::compact_tile) {
        mmq_load_target<TYPE, !FIXED_SHAPE, false, Policy>(
            expert_weights, tile_x, weight_block_offset, i_max,
            kernel_blocks_per_weight_row, 0);
    }
    lds_barrier();

    const int * stage_y0 = Policy::fragment_act ? activation_k : tile_y;
    mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
        tile_x, stage_y0, sum, 0, tile_y, j_max);
    lds_barrier();

    if constexpr (use_prefetch_regs) {
        const int lane = threadIdx.y * WARP_SIZE + threadIdx.x;
        store_grouped_activation_plane_regs<J>(tile_y, plane_buffer, lane);
    } else {
        load_activation_plane<J, FULL_J, Policy>(
            activation_k + activation_plane_stride, tile_y, j_max);
    }
    if constexpr (Policy::compact_tile) {
        mmq_load_target<TYPE, !FIXED_SHAPE, false, Policy>(
            expert_weights, tile_x, weight_block_offset, i_max,
            kernel_blocks_per_weight_row, 1);
    }
    lds_barrier();

    const int * stage_y1 = Policy::fragment_act
        ? (activation_k + activation_plane_stride)
        : tile_y;
    mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
        tile_x, stage_y1, sum, Policy::compact_tile ? 0 : MMQ_TILE_NE_K,
        tile_y, j_max);
    lds_barrier();
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_NROWS_WEIGHT,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    bool FULL_J,
    int K_TAIL_VALUES,
    bool TABLE_DECODE,
    typename Policy>
static __device__ __forceinline__ void grouped_mmq_row_tile(
        const char * __restrict__ expert_weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int * __restrict__ tile_x,
        int * __restrict__ tile_y,
        int tile_i,
        int row_start,
        int row_end,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row) {
    constexpr bool fixed_shape =
        FIXED_NROWS_WEIGHT > 0 && FIXED_BLOCKS_PER_WEIGHT_ROW > 0;
    const int kernel_nrows_weight = fixed_shape ? FIXED_NROWS_WEIGHT : nrows_weight;
    const int kernel_blocks_per_weight_row =
        fixed_shape ? FIXED_BLOCKS_PER_WEIGHT_ROW : blocks_per_weight_row;
    const int i_max =
        fixed_shape ? MMQ_I - 1 : kernel_nrows_weight - tile_i * MMQ_I - 1;
    const int j_max = FULL_J ? J - 1 : row_end - row_start - 1;
    constexpr int k_row_values = K_TAIL_VALUES == 0
        ? 0
        : (FIXED_BLOCKS_PER_WEIGHT_ROW - 1) * MMQ_ITER_K + K_TAIL_VALUES;
    constexpr int k_tail_window = K_TAIL_VALUES == 0
        ? 0
        : (FIXED_BLOCKS_PER_WEIGHT_ROW - 2) * MMQ_ITER_K + K_TAIL_VALUES;
    static_assert(
        K_TAIL_VALUES == 0 || fixed_shape,
        "a contraction tail needs the exact weights geometry");

    float sum[J * MMQ_I / MMQ_NTHREADS] = {0.0f};

    if constexpr (FIXED_BLOCKS_PER_WEIGHT_ROW == 2 && K_TAIL_VALUES == 0) {
        grouped_mmq_k_block<TYPE, J, fixed_shape, FULL_J, Policy>(
            expert_weights, activations, tile_x, tile_y, sum, tile_i, row_start,
            j_max, nrows_activation, kernel_blocks_per_weight_row, i_max, 0);
        grouped_mmq_k_block<TYPE, J, fixed_shape, FULL_J, Policy>(
            expert_weights, activations, tile_x, tile_y, sum, tile_i, row_start,
            j_max, nrows_activation, kernel_blocks_per_weight_row, i_max, 1);
    } else {
        constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
        const int64_t activation_half_stride =
            static_cast<int64_t>(nrows_activation) * q8_block_ints;
        const int * activation_k =
            activations + static_cast<int64_t>(row_start) * q8_block_ints;
        int64_t weight_block_offset =
            static_cast<int64_t>(tile_i) * MMQ_I * kernel_blocks_per_weight_row;
#pragma unroll 1
        for (int kb = 0; kb < kernel_blocks_per_weight_row; ++kb) {
            const bool tail =
                K_TAIL_VALUES > 0 && kb + 1 == kernel_blocks_per_weight_row;
            if constexpr (K_TAIL_VALUES > 0) {
                mmq_load_window<TYPE, !fixed_shape, TABLE_DECODE, Policy>(
                    expert_weights,
                    tile_x,
                    static_cast<int64_t>(tile_i) * MMQ_I * k_row_values +
                        (tail ? k_tail_window : kb * MMQ_ITER_K),
                    k_row_values,
                    i_max);
            } else {
                mmq_load_target<TYPE, !fixed_shape, TABLE_DECODE, Policy>(
                    expert_weights,
                    tile_x,
                    weight_block_offset,
                    i_max,
                    kernel_blocks_per_weight_row,
                    0);
            }

            load_activation_plane<J, FULL_J, Policy>(activation_k, tile_y, j_max);
            lds_barrier();
            const int * stage_y0 = Policy::fragment_act ? activation_k : tile_y;
            if constexpr (K_TAIL_VALUES > 0) {
                if (!tail) {
                    mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
                        tile_x, stage_y0, sum, 0, tile_y, j_max);
                    lds_barrier();
                }
            } else {
                mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
                    tile_x, stage_y0, sum, 0, tile_y, j_max);
                lds_barrier();
            }

            const int * stage_y1 = stage_y0;
            if constexpr (K_TAIL_VALUES > 0) {
                if (!tail) {
                    load_activation_plane<J, FULL_J, Policy>(
                        activation_k + activation_half_stride, tile_y, j_max);
                    lds_barrier();
                    stage_y1 = Policy::fragment_act
                        ? (activation_k + activation_half_stride)
                        : tile_y;
                }
            } else {
                load_activation_plane<J, FULL_J, Policy>(
                    activation_k + activation_half_stride, tile_y, j_max);
                if constexpr (Policy::compact_tile) {
                    mmq_load_target<TYPE, !fixed_shape, TABLE_DECODE, Policy>(
                        expert_weights,
                        tile_x,
                        weight_block_offset,
                        i_max,
                        kernel_blocks_per_weight_row,
                        1);
                }
                lds_barrier();
                stage_y1 = Policy::fragment_act
                    ? (activation_k + activation_half_stride)
                    : tile_y;
            }
            mmq_vec_dot_target<TYPE, J, Policy, FULL_J>(
                tile_x, stage_y1, sum,
                Policy::compact_tile ? 0 : MMQ_TILE_NE_K, tile_y, j_max);
            lds_barrier();

            ++weight_block_offset;
            activation_k += 2 * activation_half_stride;
        }
    }

    write_back_bf16<J, fixed_shape, FULL_J>(
        sum,
        dst + static_cast<int64_t>(row_start) * kernel_nrows_weight + tile_i * MMQ_I,
        kernel_nrows_weight,
        i_max,
        j_max);
    lds_barrier();
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_NROWS_WEIGHT,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    bool MIXED_J32_TAILS,
    bool MIXED_Q2_K_TAILS,
    int MIXED_J32_ROWS_A,
    int MIXED_J32_ROWS_B,
    int K_TAIL_VALUES,
    bool MIXED_J16_TAILS,
    bool TABLE_DECODE,
    typename Policy>
static __device__ __forceinline__ void grouped_mmq_tail_tile(
        const char * __restrict__ expert_weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int * __restrict__ tile_x,
        int * __restrict__ tile_y,
        int tile_i,
        int row_start,
        int row_end,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row) {
    if constexpr (
        MIXED_J32_TAILS &&
        (TYPE == GGML_TYPE_IQ2_S || TYPE == GGML_TYPE_Q4_K ||
         TYPE == GGML_TYPE_Q5_K || TYPE == GGML_TYPE_Q2_0) &&
        J == MMQ_J_SMALL
    ) {
        constexpr bool qualified_rows_are_bounded =
            MIXED_J32_ROWS_A > 0 || MIXED_J32_ROWS_B > 0;
        const bool qualified_rows =
            !qualified_rows_are_bounded ||
            nrows_activation == MIXED_J32_ROWS_A ||
            nrows_activation == MIXED_J32_ROWS_B;
        const int tail_rows = row_end - row_start;
        if (qualified_rows && tail_rows <= MMQ_J_TINY) {
            if constexpr (MIXED_J16_TAILS) {
                if (tail_rows <= MMQ_J_MIN) {
                    grouped_mmq_row_tile<
                        TYPE, MMQ_J_MIN, FIXED_NROWS_WEIGHT,
                        FIXED_BLOCKS_PER_WEIGHT_ROW, false, K_TAIL_VALUES,
                        TABLE_DECODE, Policy>(
                        expert_weights, activations, dst, tile_x, tile_y,
                        tile_i, row_start, row_end, nrows_weight,
                        nrows_activation, blocks_per_weight_row);
                    return;
                }
            }
            grouped_mmq_row_tile<
                TYPE, MMQ_J_TINY, FIXED_NROWS_WEIGHT,
                FIXED_BLOCKS_PER_WEIGHT_ROW, false, K_TAIL_VALUES,
                TABLE_DECODE, Policy>(
                expert_weights, activations, dst, tile_x, tile_y, tile_i,
                row_start, row_end, nrows_weight, nrows_activation,
                blocks_per_weight_row);
        } else {
            grouped_mmq_row_tile<
                TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
                false, K_TAIL_VALUES, TABLE_DECODE, Policy>(
                expert_weights, activations, dst, tile_x, tile_y, tile_i,
                row_start, row_end, nrows_weight, nrows_activation,
                blocks_per_weight_row);
        }
    } else if constexpr (
        MIXED_Q2_K_TAILS && TYPE == GGML_TYPE_Q2_K && J == MMQ_J_TINY
    ) {
        const int tail_rows = row_end - row_start;
        if (tail_rows <= MMQ_J_MIN) {
            grouped_mmq_row_tile<
                TYPE, MMQ_J_MIN, FIXED_NROWS_WEIGHT,
                FIXED_BLOCKS_PER_WEIGHT_ROW, false, K_TAIL_VALUES,
                TABLE_DECODE, Policy>(
                expert_weights, activations, dst, tile_x, tile_y, tile_i,
                row_start, row_end, nrows_weight, nrows_activation,
                blocks_per_weight_row);
        } else {
            grouped_mmq_row_tile<
                TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
                false, K_TAIL_VALUES, TABLE_DECODE, Policy>(
                expert_weights, activations, dst, tile_x, tile_y, tile_i,
                row_start, row_end, nrows_weight, nrows_activation,
                blocks_per_weight_row);
        }
    } else {
        grouped_mmq_row_tile<
            TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
            false, K_TAIL_VALUES, TABLE_DECODE, Policy>(
            expert_weights, activations, dst, tile_x, tile_y, tile_i,
            row_start, row_end, nrows_weight, nrows_activation,
            blocks_per_weight_row);
    }
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_NROWS_WEIGHT,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    bool MIXED_J32_TAILS,
    bool MIXED_Q2_K_TAILS,
    int MIXED_J32_ROWS_A,
    int MIXED_J32_ROWS_B,
    int K_TAIL_VALUES,
    bool MIXED_J16_TAILS,
    bool TABLE_DECODE,
    bool PAIR_BANK,
    typename Policy>
static __device__ __forceinline__ void grouped_mmq_bf16_body(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {
    constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
    static_assert(MMQ_TILE_Y_K == q8_block_ints, "unexpected grouped Q8 tile layout");

    const int tile_i = PAIR_BANK ? blockIdx.x >> 1 : blockIdx.x;
    const int group = blockIdx.y;
    const int row_begin = group == 0 ? 0 : expert_offsets[group - 1];
    const int row_end = expert_offsets[group];
    const int64_t expert = expert_indices[group];
    if (expert < 0 || expert >= num_experts || row_begin < 0 ||
        row_end <= row_begin || row_end > nrows_activation) {
        return;
    }

    const char * expert_weights = weights + expert * bytes_per_expert;
    extern __shared__ int shared[];
    constexpr int activation_ints = Policy::fragment_act
        ? J * Policy::meta_stride
        : pad_up(J * MMQ_TILE_Y_K, MMQ_NTHREADS);
    int * tile_y = shared;
    int * tile_x = tile_y + activation_ints;

    init_decode_table<TYPE, TABLE_DECODE, Policy>(tile_x);

    int row_start = row_begin;
    for (; row_start + J <= row_end; row_start += J) {
        grouped_mmq_row_tile<
            TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
            true, K_TAIL_VALUES, TABLE_DECODE, Policy>(
            expert_weights, activations, dst, tile_x, tile_y, tile_i,
            row_start, row_end, nrows_weight, nrows_activation,
            blocks_per_weight_row);
    }
    if (row_start < row_end) {
        grouped_mmq_tail_tile<
            TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
            MIXED_J32_TAILS, MIXED_Q2_K_TAILS, MIXED_J32_ROWS_A,
            MIXED_J32_ROWS_B, K_TAIL_VALUES, MIXED_J16_TAILS, TABLE_DECODE,
            Policy>(
            expert_weights, activations, dst, tile_x, tile_y, tile_i,
            row_start, row_end, nrows_weight, nrows_activation,
            blocks_per_weight_row);
    }
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_NROWS_WEIGHT,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    bool MIXED_J32_TAILS,
    bool MIXED_Q2_K_TAILS,
    int MIXED_J32_ROWS_A,
    int MIXED_J32_ROWS_B,
    int K_TAIL_VALUES,
    bool MIXED_J16_TAILS,
    bool TABLE_DECODE,
    typename Policy>
static __device__ __forceinline__ void grouped_mmq_pair_bank_bf16_body(
        const char * __restrict__ weights_first,
        const char * __restrict__ weights_second,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst_first,
        __hip_bfloat16 * __restrict__ dst_second,
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {
    const bool second_bank = (blockIdx.x & 1) != 0;
    grouped_mmq_bf16_body<
        TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
        MIXED_J32_TAILS, MIXED_Q2_K_TAILS, MIXED_J32_ROWS_A, MIXED_J32_ROWS_B,
        K_TAIL_VALUES, MIXED_J16_TAILS, TABLE_DECODE, true, Policy>(
        second_bank ? weights_second : weights_first,
        activations,
        second_bank ? dst_second : dst_first,
        expert_indices,
        expert_offsets,
        num_experts,
        nrows_weight,
        nrows_activation,
        blocks_per_weight_row,
        bytes_per_expert);
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_NROWS_WEIGHT,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    bool PAIR_BANK,
    typename Policy>
static __device__ __forceinline__ void grouped_mmq_row_task_body(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int nrows_activation,
        int64_t bytes_per_expert) {
    constexpr int q8_block_ints = sizeof(block_q8_1_mmq) / sizeof(int);
    static_assert(MMQ_TILE_Y_K == q8_block_ints, "unexpected grouped Q8 tile layout");
    static_assert(
        FIXED_NROWS_WEIGHT > 0 && FIXED_BLOCKS_PER_WEIGHT_ROW > 0,
        "row-task grouped MMQ requires a fixed shape");

    const int task = blockIdx.y;
    if (task >= task_count[0]) {
        return;
    }

    const int tile_i = PAIR_BANK ? blockIdx.x >> 1 : blockIdx.x;
    const int expert = task_experts[task];
    const int row_start = task_row_starts[task];
    const int row_end = task_row_ends[task];
    if (expert < 0 || row_start < 0 || row_end <= row_start ||
        row_end > nrows_activation) {
        return;
    }
    const char * expert_weights =
        weights + static_cast<int64_t>(expert) * bytes_per_expert;

    extern __shared__ int shared[];
    constexpr int activation_ints = Policy::fragment_act
        ? J * Policy::meta_stride
        : pad_up(J * MMQ_TILE_Y_K, MMQ_NTHREADS);
    int * tile_y = shared;
    int * tile_x = tile_y + activation_ints;

    if (row_end - row_start == J) {
        grouped_mmq_row_tile<
            TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
            true, 0, false, Policy>(
            expert_weights, activations, dst, tile_x, tile_y, tile_i,
            row_start, row_end, FIXED_NROWS_WEIGHT, nrows_activation,
            FIXED_BLOCKS_PER_WEIGHT_ROW);
    } else {
        grouped_mmq_row_tile<
            TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW,
            false, 0, false, Policy>(
            expert_weights, activations, dst, tile_x, tile_y, tile_i,
            row_start, row_end, FIXED_NROWS_WEIGHT, nrows_activation,
            FIXED_BLOCKS_PER_WEIGHT_ROW);
    }
}

template <
    ggml_type TYPE,
    int J,
    int FIXED_NROWS_WEIGHT,
    int FIXED_BLOCKS_PER_WEIGHT_ROW,
    typename Policy>
static __device__ __forceinline__ void grouped_mmq_pair_bank_row_task_body(
        const char * __restrict__ weights_first,
        const char * __restrict__ weights_second,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst_first,
        __hip_bfloat16 * __restrict__ dst_second,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int nrows_activation,
        int64_t bytes_per_expert) {
    const bool second_bank = (blockIdx.x & 1) != 0;
    grouped_mmq_row_task_body<
        TYPE, J, FIXED_NROWS_WEIGHT, FIXED_BLOCKS_PER_WEIGHT_ROW, true, Policy>(
        second_bank ? weights_second : weights_first,
        activations,
        second_bank ? dst_second : dst_first,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        nrows_activation,
        bytes_per_expert);
}

} // namespace torch_ggml_ops::mmq
