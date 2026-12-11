#pragma once

#include "bf16_wmma.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

namespace torch_ggml_ops::common {

// Shared-memory BF16 staging tile `[ROWS, COLUMNS]` consumed by gfx11 WMMA.
//
// `SWIZZLE_GRAIN = 0` uses plain `row & mask` XOR swizzling. A positive grain
// folds the high row bits onto the low ones (`(row ^ (row >> GRAIN)) & 31`),
// spreading bank phases across both the WMMA fragment reader and decoders that
// write rows in steps of 16.
template <
    int ROWS,
    int COLUMNS,
    int PADDING,
    int SWIZZLE_CHUNK,
    int SWIZZLE_GRAIN = 0>
struct shared_bf16_tile {
    static_assert(COLUMNS % 16 == 0, "shared_bf16_tile columns must be a multiple of 16");
    static_assert(
        PADDING >= 0 && PADDING % 8 == 0,
        "shared_bf16_tile padding must be a non-negative multiple of 8 bf16 (16 B)");
    static_assert(
        SWIZZLE_CHUNK == 0 || COLUMNS % SWIZZLE_CHUNK == 0,
        "shared_bf16_tile columns must be divisible by swizzle chunk");
    static_assert(
        SWIZZLE_CHUNK == 0 || SWIZZLE_CHUNK >= 4,
        "swizzle chunks below four values scramble the fragment reader");
    static_assert(
        SWIZZLE_CHUNK == 0 ||
            (SWIZZLE_CHUNK & (SWIZZLE_CHUNK - 1)) == 0,
        "shared_bf16_tile swizzle chunk must be 0 or a power of two");

    alignas(16) __hip_bfloat16 values[ROWS * (COLUMNS + PADDING)];

    static __device__ __forceinline__ int physical_index(int row, int column) {
        if constexpr (SWIZZLE_CHUNK > 0) {
            constexpr int chunks_per_row = COLUMNS / SWIZZLE_CHUNK;
            static_assert((chunks_per_row & (chunks_per_row - 1)) == 0);
            const unsigned int urow = static_cast<unsigned int>(row);
            const unsigned int ucol = static_cast<unsigned int>(column);
            const unsigned int swizzle_row = SWIZZLE_GRAIN == 0
                ? (urow & 31u)
                : ((urow ^ (urow >> SWIZZLE_GRAIN)) & 31u);
            const unsigned int swizzled_col = ucol ^
                ((swizzle_row & static_cast<unsigned int>(chunks_per_row - 1)) *
                 static_cast<unsigned int>(SWIZZLE_CHUNK));
            return static_cast<int>(
                urow * static_cast<unsigned int>(COLUMNS + PADDING) +
                swizzled_col);
        } else {
            return row * (COLUMNS + PADDING) + column;
        }
    }

    static __device__ __forceinline__ int physical_index(int index) {
        return physical_index(index / COLUMNS, index % COLUMNS);
    }

    __device__ __forceinline__ __hip_bfloat16 & at(int row, int column) {
        return values[physical_index(row, column)];
    }

    __device__ __forceinline__ const __hip_bfloat16 & at(
            int row, int column) const {
        return values[physical_index(row, column)];
    }

    __device__ __forceinline__ __hip_bfloat16 & operator[](int index) {
        return values[physical_index(index)];
    }

    __device__ __forceinline__ const __hip_bfloat16 & operator[](
            int index) const {
        return values[physical_index(index)];
    }

    __device__ __forceinline__ void store_row_8(
            int row,
            int column,
            uint4 packed) {
        if constexpr (SWIZZLE_CHUNK == 4) {
            *reinterpret_cast<uint2 *>(
                values + physical_index(row, column)) =
                make_uint2(packed.x, packed.y);
            *reinterpret_cast<uint2 *>(
                values + physical_index(row, column + 4)) =
                make_uint2(packed.z, packed.w);
        } else {
            *reinterpret_cast<uint4 *>(
                values + physical_index(row, column)) = packed;
        }
    }

    __device__ __forceinline__ void store_row_16(
            int row,
            int column,
            const __hip_bfloat16 (&src)[16]) {
        const auto * packed = reinterpret_cast<const uint4 *>(src);
        store_row_8(row, column, packed[0]);
        store_row_8(row, column + 8, packed[1]);
    }

    __device__ __forceinline__ void load_fragment_vector(
            bf16_fragment & fragment,
            int row,
            int column) const {
        if constexpr (SWIZZLE_CHUNK == 4) {
            auto * destination = reinterpret_cast<uint2 *>(&fragment);
#pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                const auto * source = reinterpret_cast<const uint2 *>(
                    values + physical_index(row, column + 4 * chunk));
                destination[chunk] = source[0];
            }
        } else {
            const auto * first = reinterpret_cast<const uint4 *>(
                values + physical_index(row, column));
            const auto * second = reinterpret_cast<const uint4 *>(
                values + physical_index(row, column + 8));
            auto * destination = reinterpret_cast<uint4 *>(&fragment);
            destination[0] = first[0];
            destination[1] = second[0];
        }
    }
};

} // namespace torch_ggml_ops::common
