#pragma once

#include "load_tiles.cuh"
#include "mma_i8.cuh"
#include "quantize.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace torch_ggml_ops::mmq {

template <
    ggml_type TYPE,
    int J,
    typename Policy,
    mmq_q8_1_metadata_layout METADATA_LAYOUT,
    bool FULL_J>
static __device__ __forceinline__ void vec_dot_q8_0_q8_1_mma(
        const int * __restrict__ x,
        const int * __restrict__ y,
        float * __restrict__ sum,
        const int k00,
        const int * __restrict__ meta,
        const int j_max) {
    using tile_A = tile<16, 8, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_B = tile<16, 8, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    constexpr int ntx = MMQ_ROWS_PER_WARP / tile_C::I;

    const int * x_qs = x;
    const float * x_df = reinterpret_cast<const float *>(x_qs + MMQ_QUANT_INTS);
    const int * y_qs = y + 4;
    const float * y_df = reinterpret_cast<const float *>(meta);
    const half2 * y_ds = reinterpret_cast<const half2 *>(meta);
    const int i0 = (threadIdx.y / ntx) * MMQ_ROWS_PER_WARP;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(
                A[n], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

        float dA_hoisted[Policy::hoisted_epilogue ? ntx : 1][Policy::hoisted_epilogue ? tile_C::ne : 1];
        if constexpr (Policy::hoisted_epilogue) {
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n * tile_A::I + tile_C::get_i(l);
                    dA_hoisted[n][l] = x_df[i * sram_stride + k0 / QI8_0];
                }
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
            tile_B B;
            if constexpr (Policy::fragment_act) {
                load_fragment_global<FULL_J>(
                    B, y_qs + k01, j0, j_max, MMQ_TILE_Y_K);
            } else {
                load_ldmatrix(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
            }

            const int j = j0 + tile_C::get_j(0);
            float dB;
            if constexpr (METADATA_LAYOUT == MMQ_Q8_1_METADATA_F32_D4) {
                dB = y_df[j * Policy::meta_stride + k01 / QI8_1];
            } else {
                dB = __low2float(y_ds[j * Policy::meta_stride + k01 / QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    float dA;
                    if constexpr (Policy::hoisted_epilogue) {
                        dA = dA_hoisted[n][l];
                    } else {
                        const int i = i0 + n * tile_A::I + tile_C::get_i(l);
                        dA = x_df[i * sram_stride + k0 / QI8_0];
                    }
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += C.x[l] * dA * dB;
                }
            }
        }
    }
}

template <ggml_type TYPE, int J, typename Policy>
static __device__ __forceinline__ void vec_dot_q8_1_q8_1_mma(
        const int * __restrict__ x,
        const int * __restrict__ y,
        float * __restrict__ sum,
        const int k00) {
    using tile_A = tile<16, 8, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_B = tile<16, 8, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    constexpr int ntx = MMQ_ROWS_PER_WARP / tile_C::I;

    const int * x_qs = x;
    const half2 * x_dm = reinterpret_cast<const half2 *>(x_qs + MMQ_QUANT_INTS);
    const int * y_qs = y + 4;
    const half2 * y_dm = reinterpret_cast<const half2 *>(y);
    const int i0 = (threadIdx.y / ntx) * MMQ_ROWS_PER_WARP;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(
                A[n], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

        float2 dmA_hoisted[Policy::hoisted_epilogue ? ntx : 1][Policy::hoisted_epilogue ? tile_C::ne : 1];
        if constexpr (Policy::hoisted_epilogue) {
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n * tile_A::I + tile_C::get_i(l);
                    dmA_hoisted[n][l] =
                        __half22float2(x_dm[i * sram_stride + k0 / QI8_1]);
                }
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float2 dsB =
                __half22float2(y_dm[j * MMQ_TILE_Y_K + k01 / QI8_1]);

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    float2 dmA;
                    if constexpr (Policy::hoisted_epilogue) {
                        dmA = dmA_hoisted[n][l];
                    } else {
                        const int i = i0 + n * tile_A::I + tile_C::get_i(l);
                        dmA = __half22float2(x_dm[i * sram_stride + k0 / QI8_1]);
                    }
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
                        dmA.x * dsB.x * C.x[l];
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += dmA.y * dsB.y;
                }
            }
        }
    }
}

template <ggml_type TYPE, int J, typename Policy, bool FULL_J>
static __device__ __forceinline__ void vec_dot_q8_0_16_q8_1_mma(
        const int * __restrict__ x,
        const int * __restrict__ y,
        float * __restrict__ sum,
        const int k00,
        const int * __restrict__ meta,
        const int j_max) {
    using tile_A = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_B = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    constexpr int ntx = MMQ_ROWS_PER_WARP / tile_C::I;

    const int * x_qs = x;
    const float * x_df = reinterpret_cast<const float *>(x_qs + MMQ_QUANT_INTS);
    const int * y_qs = y + 4;
    const float * y_df = reinterpret_cast<const float *>(meta);
    const int i0 = (threadIdx.y / ntx) * MMQ_ROWS_PER_WARP;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(
                A[n], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

        float dA_hoisted[Policy::hoisted_epilogue ? ntx : 1][Policy::hoisted_epilogue ? tile_C::ne : 1];
        if constexpr (Policy::hoisted_epilogue) {
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n * tile_A::I + tile_C::get_i(l);
                    dA_hoisted[n][l] = x_df[i * sram_stride + k0 / 4];
                }
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
            tile_B B;
            if constexpr (Policy::fragment_act) {
                load_fragment_global<FULL_J>(
                    B, y_qs + k01, j0, j_max, MMQ_TILE_Y_K);
            } else {
                load_ldmatrix(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
            }

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j * Policy::meta_stride + k01 / QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    float dA;
                    if constexpr (Policy::hoisted_epilogue) {
                        dA = dA_hoisted[n][l];
                    } else {
                        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                        dA = x_df[i * sram_stride + k0 / 4];
                    }
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += C.x[l] * dA * dB;
                }
            }
        }
    }
}

template <ggml_type TYPE, int J, typename Policy>
static __device__ __forceinline__ void vec_dot_q2_K_q8_1_mma(
        const int * __restrict__ x,
        const int * __restrict__ y,
        float * __restrict__ sum,
        const int k00) {
    using tile_A = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_B = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    constexpr int ntx = MMQ_ROWS_PER_WARP / tile_C::I;

    const int * x_qs = x;
    const half2 * x_dm = reinterpret_cast<const half2 *>(
        x_qs + (Policy::compact_tile ? MMQ_COMPACT_QUANT_INTS : MMQ_QUANT_INTS));
    const int * y_qs = y + 4;
    const half2 * y_ds = reinterpret_cast<const half2 *>(y);
    const int i0 = (threadIdx.y / ntx) * MMQ_ROWS_PER_WARP;

#pragma unroll 4
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(
                A[n], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float2 dB_pair = __half22float2(y_ds[j * MMQ_TILE_Y_K]);
            const float dB = k01 < MMQ_TILE_NE_K / 2 ? dB_pair.x : dB_pair.y;
            float sB = 0.0f;
            if (k01 < MMQ_TILE_NE_K * 3 / 4) {
                const float2 sB_pair =
                    __half22float2(y_ds[j * MMQ_TILE_Y_K + (1 + k01 / QI8_1)]);
                sB = ((k01 / 4) % 2) ? sB_pair.y : sB_pair.x;
            }

            tile_C Cm;
            if (k01 >= MMQ_TILE_NE_K * 3 / 4) {
                tile_A A1;
#pragma unroll
                for (int l = 0; l < tile_A::ne; ++l) {
                    A1.x[l] = 0x01010101;
                }
                mma(Cm, A1, B);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C Cd;
                mma(Cd, A[n], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                    const float2 dm = __half22float2(x_dm[i * sram_stride + k0 / 4]);
                    float tmp = Cd.x[l] * dm.x;
                    if (k01 >= MMQ_TILE_NE_K * 3 / 4) {
                        tmp -= Cm.x[l] * dm.y;
                    }
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += tmp * dB;
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] -= dm.y * sB;
                }
            }
        }
    }
}

template <ggml_type TYPE, int J, typename Policy>
static __device__ __forceinline__ void vec_dot_q6_K_q8_1_mma(
        const int * __restrict__ x,
        const int * __restrict__ y,
        float * __restrict__ sum,
        const int k00) {
    using tile_A = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_B = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using tile_C = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

    constexpr int sram_stride = mmq_sram_stride<TYPE, Policy::compact_tile>();
    constexpr int ntx = MMQ_ROWS_PER_WARP / tile_C::I;

    const int * x_qs = x;
    const float * x_df = reinterpret_cast<const float *>(x_qs + MMQ_QUANT_INTS);
    const int * x_sc = reinterpret_cast<const int *>(x_df + MMQ_TILE_NE_K / QI6_K);
    const int * y_qs = y + 4;
    const float * y_df = reinterpret_cast<const float *>(y);
    const int i0 = (threadIdx.y / ntx) * MMQ_ROWS_PER_WARP;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(
                A[n], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }

        float dA_hoisted[Policy::hoisted_epilogue ? ntx : 1][Policy::hoisted_epilogue ? tile_C::ne : 1];
        if constexpr (Policy::hoisted_epilogue) {
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n * tile_A::I + tile_C::get_i(l);
                    const auto * sc = reinterpret_cast<const int8_t *>(
                        x_sc + i * sram_stride + k00 / 16);
                    dA_hoisted[n][l] = x_df[i * sram_stride] * sc[k01 / 4];
                }
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    if constexpr (Policy::hoisted_epilogue) {
                        sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
                            C.x[l] * dA_hoisted[n][l] * dB;
                    } else {
                        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                        const auto * sc = reinterpret_cast<const int8_t *>(
                            x_sc + i * sram_stride + k00 / 16);
                        sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
                            C.x[l] * sc[k01 / 4] * x_df[i * sram_stride] * dB;
                    }
                }
            }
        }
    }
}

template <ggml_type TYPE, int J, typename Policy, bool FULL_J>
static __device__ __forceinline__ void mmq_vec_dot_target(
        const int * x,
        const int * y,
        float * sum,
        int k00,
        const int * meta,
        int j_max) {
    if constexpr (
        TYPE == GGML_TYPE_Q8_0 || TYPE == GGML_TYPE_IQ2_XXS ||
        TYPE == GGML_TYPE_Q2_0 || TYPE == GGML_TYPE_Q4_0 ||
        TYPE == GGML_TYPE_Q5_0 || TYPE == GGML_TYPE_IQ4_NL ||
        TYPE == GGML_TYPE_IQ4_XS
    ) {
        vec_dot_q8_0_q8_1_mma<
            TYPE, J, Policy, MMQ_Q8_1_METADATA_F32_D4, FULL_J>(
            x, y, sum, k00, meta, j_max);
    } else if constexpr (TYPE == GGML_TYPE_Q2_K) {
        vec_dot_q2_K_q8_1_mma<TYPE, J, Policy>(x, y, sum, k00);
    } else if constexpr (TYPE == GGML_TYPE_Q3_K || TYPE == GGML_TYPE_IQ2_S) {
        vec_dot_q8_0_16_q8_1_mma<TYPE, J, Policy, FULL_J>(
            x, y, sum, k00, meta, j_max);
    } else if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        vec_dot_q8_1_q8_1_mma<TYPE, J, Policy>(x, y, sum, k00);
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        vec_dot_q6_K_q8_1_mma<TYPE, J, Policy>(x, y, sum, k00);
    } else {
        static_assert(
            unsupported_quant_type_v<TYPE>,
            "unsupported ggml_type for mmq_vec_dot_target");
    }
}

} // namespace torch_ggml_ops::mmq
