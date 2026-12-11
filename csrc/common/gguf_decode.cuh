#pragma once

#include "gguf_types.cuh"
#include "iq2_s_grid.cuh"
#include "iq2_xxs_grid.cuh"

#include <cstdint>

namespace torch_ggml_ops::common {

static __device__ __forceinline__ float fp16_to_fp32(half value) {
    return __half2float(value);
}

// Look up eight 4-bit indices in a 16-byte table at once. The low three bits
// of each index select a byte of one half of the table with a byte permute and
// the fourth bit selects between the halves with a second permute, so no memory
// gather is needed.
static __device__ __forceinline__ int2 iq4_table_lookup_16(
        const int q4, const int8_t * table) {
    const uint32_t * values = reinterpret_cast<const uint32_t *>(table);

    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;

    const uint32_t even_low = __builtin_amdgcn_perm(values[1], values[0], q_even & 0x07070707u);
    const uint32_t odd_low = __builtin_amdgcn_perm(values[1], values[0], q_odd & 0x07070707u);
    const uint32_t even_high = __builtin_amdgcn_perm(values[3], values[2], q_even & 0x07070707u);
    const uint32_t odd_high = __builtin_amdgcn_perm(values[3], values[2], q_odd & 0x07070707u);

    const uint32_t even_mask = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const uint32_t odd_mask = 0x03020100u | ((q_odd & 0x08080808u) >> 1);

    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(even_high, even_low, even_mask)),
        static_cast<int>(__builtin_amdgcn_perm(odd_high, odd_low, odd_mask)));
}

// Decode (d * scale, dmin * min) for one 32-value group of a Q4_K or Q5_K block
// from its 16-byte header (`half2 dm` + 12 scale bytes loaded in one `uint4`).
static __device__ __forceinline__ void decode_q45_k_group_dm(
        const void * block_header,
        int group,
        float & d_scaled,
        float & min_scaled) {
    const uint4 header = load_uint4_unaligned(block_header);
    half2 dm;
    __builtin_memcpy(&dm, &header.x, sizeof(dm));
    const float2 dmf = __half22float2(dm);
    const int shift = 8 * (group & 3);
    int sc;
    int mn;
    if (group < 4) {
        sc = static_cast<int>((header.y >> shift) & 0x3fu);
        mn = static_cast<int>((header.z >> shift) & 0x3fu);
    } else {
        const uint32_t w2 = (header.w >> shift) & 0xffu;
        sc = static_cast<int>((w2 & 0x0fu) | (((header.y >> shift) >> 2) & 0x30u));
        mn = static_cast<int>((w2 >> 4) | (((header.z >> shift) >> 2) & 0x30u));
    }
    d_scaled = dmf.x * static_cast<float>(sc);
    min_scaled = dmf.y * static_cast<float>(mn);
}

// Six-bit signed sub-block scale of an IQ4_XS block: a nibble from the low
// plane and two bits from the high plane, biased by 32.
static __device__ __forceinline__ int iq4_xs_scale(
        const block_iq4_xs & block, int sub_block) {
    const int low =
        (block.scales_l[sub_block >> 1] >> (4 * (sub_block & 1))) & 0x0f;
    const int high = (block.scales_h >> (2 * sub_block)) & 0x03;
    return (low | (high << 4)) - 32;
}

// Canonical 16-value BF16 decoder shared by dense, grouped, and batched backward
// kernels. `value_index` must be a multiple of 16 within the quantization block.
template <
    ggml_type TYPE,
    bool PREFETCH_PACKED = true,
    bool PACK_Q5_QUANT_BYTES = true,
    bool PACK_Q6_QUANT_BYTES = false>
static __device__ __forceinline__ void decode_gguf_group16(
        const char * __restrict__ packed_row,
        int block_index,
        int value_index,
        __hip_bfloat16 * values) {
    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        const auto & block =
            reinterpret_cast<const block_q8_0 *>(packed_row)[block_index];
        const float d = fp16_to_fp32(block.d);
        if constexpr (PREFETCH_PACKED) {
            const uint4 payload = load_uint4_unaligned(block.qs + value_index);
            const auto * quants = reinterpret_cast<const int8_t *>(&payload);
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                values[index] =
                    __float2bfloat16(d * static_cast<float>(quants[index]));
            }
        } else {
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                values[index] = __float2bfloat16(
                    d * static_cast<float>(block.qs[value_index + index]));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        const auto & block =
            reinterpret_cast<const block_q4_0 *>(packed_row)[block_index];
        const float d = fp16_to_fp32(block.d);
        const int shift = 4 * ((value_index >> 4) & 1);
        if constexpr (PREFETCH_PACKED) {
            const uint4 payload = load_uint4_unaligned(block.qs);
            const auto * bytes = reinterpret_cast<const uint8_t *>(&payload);
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                const int quant = (bytes[index] >> shift) & 0x0f;
                values[index] =
                    __float2bfloat16(d * static_cast<float>(quant - 8));
            }
        } else {
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                const int quant = (block.qs[index] >> shift) & 0x0f;
                values[index] =
                    __float2bfloat16(d * static_cast<float>(quant - 8));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_Q5_0) {
        const auto & block =
            reinterpret_cast<const block_q5_0 *>(packed_row)[block_index];
        const float d = fp16_to_fp32(block.d);
        const uint32_t fifth = static_cast<uint32_t>(get_int_b2(block.qh, 0));
        const int shift = 4 * ((value_index >> 4) & 1);
        if constexpr (PREFETCH_PACKED) {
            const uint4 payload = load_uint4_unaligned(block.qs);
            const auto * bytes = reinterpret_cast<const uint8_t *>(&payload);
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                const int low = (bytes[index] >> shift) & 0x0f;
                const int high = (fifth >> (value_index + index)) & 0x01;
                values[index] = __float2bfloat16(
                    d * static_cast<float>((low | (high << 4)) - 16));
            }
        } else {
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                const int low = (block.qs[index] >> shift) & 0x0f;
                const int high = (fifth >> (value_index + index)) & 0x01;
                values[index] = __float2bfloat16(
                    d * static_cast<float>((low | (high << 4)) - 16));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        const auto & block =
            reinterpret_cast<const block_iq4_nl *>(packed_row)[block_index];
        const float d = fp16_to_fp32(block.d);
        const bool high_plane = ((value_index >> 4) & 1) != 0;
        const uint4 payload = load_uint4_unaligned(block.qs);
        const auto * words = reinterpret_cast<const uint32_t *>(&payload);
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const int2 levels =
                iq4_table_lookup_16(static_cast<int>(words[word]), kvalues_iq4nl);
            const int packed = high_plane ? levels.y : levels.x;
#pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const auto level = static_cast<int8_t>(packed >> (8 * slot));
                values[4 * word + slot] =
                    __float2bfloat16(d * static_cast<float>(level));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        const auto & block =
            reinterpret_cast<const block_iq4_xs *>(packed_row)[block_index];
        const int sub_block = value_index >> 5;
        const int plane = (value_index >> 4) & 1;
        const float scaled_d = fp16_to_fp32(block.d) *
            static_cast<float>(iq4_xs_scale(block, sub_block));
        const uint4 payload = load_uint4_unaligned(block.qs + 16 * sub_block);
        const auto * words = reinterpret_cast<const uint32_t *>(&payload);
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const int2 nibbles =
                iq4_table_lookup_16(static_cast<int>(words[word]), kvalues_iq4nl);
            const int packed = plane ? nibbles.y : nibbles.x;
#pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const auto level = static_cast<int8_t>(packed >> (8 * slot));
                values[4 * word + slot] =
                    __float2bfloat16(scaled_d * static_cast<float>(level));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        const auto & block =
            reinterpret_cast<const block_q2_0 *>(packed_row)[block_index];
        const float d = fp16_to_fp32(block.d);
        const uint32_t word =
            load_uint32_unaligned(block.qs + (value_index >> 2));
#pragma unroll
        for (int index = 0; index < 16; ++index) {
            const int quant = static_cast<int>((word >> (2 * index)) & 0x03u);
            values[index] = __float2bfloat16(d * static_cast<float>(quant - 1));
        }
    } else if constexpr (TYPE == GGML_TYPE_Q2_K) {
        const auto & block =
            reinterpret_cast<const block_q2_K *>(packed_row)[block_index];
        const int group = value_index >> 4;
        const int group_in_half = group & 7;
        const int half_idx = group >> 3;
        const int shift = (group_in_half >> 1) * 2;
        const int byte = half_idx * 32 + (group_in_half & 1) * 16;
        const uint8_t scale_min = block.scales[group];
        const float2 dmf = __half22float2(block.dm);
        const float scale = dmf.x * static_cast<float>(scale_min & 0x0f);
        const float minimum = dmf.y * static_cast<float>(scale_min >> 4);
        const uint4 quants = load_uint4_unaligned(block.qs + byte);
        const auto * quant_bytes = reinterpret_cast<const uint8_t *>(&quants);
#pragma unroll
        for (int index = 0; index < 16; ++index) {
            const int quant = (quant_bytes[index] >> shift) & 0x03;
            values[index] =
                __float2bfloat16(scale * static_cast<float>(quant) - minimum);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q3_K) {
        const auto & block =
            reinterpret_cast<const block_q3_K *>(packed_row)[block_index];
        const int scale_group = value_index >> 4;
        const int low_scale = scale_group < 8
            ? block.scales[scale_group]
            : block.scales[scale_group - 8] >> 4;
        const int high_scale =
            block.scales[8 + (scale_group & 3)] >> (2 * (scale_group >> 2));
        const int scale =
            ((low_scale & 0x0f) | ((high_scale & 0x03) << 4)) - 32;
        const float scaled_d = fp16_to_fp32(block.d) * static_cast<float>(scale);
        const int low_byte = (value_index >> 7) * 32 + (value_index & 31);
        const int low_shift = 2 * ((value_index & 127) >> 5);
        const int high_shift = value_index >> 5;
        const uint4 packed_low = load_uint4_unaligned(block.qs + low_byte);
        const uint4 packed_high =
            load_uint4_unaligned(block.hmask + (value_index & 31));
        const auto * low_words = reinterpret_cast<const uint32_t *>(&packed_low);
        const auto * high_words = reinterpret_cast<const uint32_t *>(&packed_high);
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const uint32_t quant_plus_four_bytes =
                ((low_words[word] >> low_shift) & 0x03030303u) |
                (((high_words[word] >> high_shift) & 0x01010101u) << 2);
#pragma unroll
            for (int byte = 0; byte < 4; ++byte) {
                const int quant =
                    static_cast<int>(
                        (quant_plus_four_bytes >> (8 * byte)) & 0x07u) - 4;
                values[4 * word + byte] =
                    __float2bfloat16(scaled_d * static_cast<float>(quant));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const auto & block =
            reinterpret_cast<const block_q4_K *>(packed_row)[block_index];
        const int group = value_index >> 5;
        float d;
        float minimum;
        decode_q45_k_group_dm(&block, group, d, minimum);
        const int byte = (group >> 1) * 32 + (value_index & 31);
        const int shift = 4 * (group & 1);
        const uint4 packed_quants = load_uint4_unaligned(block.qs + byte);
        const auto * quant_bytes =
            reinterpret_cast<const uint8_t *>(&packed_quants);
#pragma unroll
        for (int index = 0; index < 16; ++index) {
            const int quant = (quant_bytes[index] >> shift) & 0x0f;
            values[index] =
                __float2bfloat16(d * static_cast<float>(quant) - minimum);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q5_K) {
        const auto & block =
            reinterpret_cast<const block_q5_K *>(packed_row)[block_index];
        const int group = value_index >> 5;
        float d;
        float minimum;
        decode_q45_k_group_dm(&block, group, d, minimum);
        const int low_byte = (group >> 1) * 32 + (value_index & 31);
        const int shift = 4 * (group & 1);
        const uint4 packed_low = load_uint4_unaligned(block.qs + low_byte);
        const uint4 packed_high =
            load_uint4_unaligned(block.qh + (value_index & 31));
        if constexpr (PACK_Q5_QUANT_BYTES) {
            const auto * low_words =
                reinterpret_cast<const uint32_t *>(&packed_low);
            const auto * high_words =
                reinterpret_cast<const uint32_t *>(&packed_high);
#pragma unroll
            for (int word = 0; word < 4; ++word) {
                const uint32_t quant_bytes =
                    ((low_words[word] >> shift) & 0x0f0f0f0fu) |
                    (((high_words[word] >> group) & 0x01010101u) << 4);
#pragma unroll
                for (int byte = 0; byte < 4; ++byte) {
                    const int quant =
                        static_cast<int>((quant_bytes >> (8 * byte)) & 0x1fu);
                    values[4 * word + byte] = __float2bfloat16(
                        d * static_cast<float>(quant) - minimum);
                }
            }
        } else {
            const auto * low_bytes =
                reinterpret_cast<const uint8_t *>(&packed_low);
            const auto * high_bytes =
                reinterpret_cast<const uint8_t *>(&packed_high);
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                const int low = (low_bytes[index] >> shift) & 0x0f;
                const int high = (high_bytes[index] >> group) & 0x01;
                values[index] = __float2bfloat16(
                    d * static_cast<float>(low | (high << 4)) - minimum);
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        const auto & block =
            reinterpret_cast<const block_q6_K *>(packed_row)[block_index];
        const float scaled_d = fp16_to_fp32(block.d) *
            static_cast<float>(block.scales[value_index >> 4]);
        const int chunk = value_index >> 7;
        const int remainder = value_index & 127;
        const int low_byte = chunk * 64 + (remainder & 63);
        const int low_shift = 4 * (remainder >> 6);
        const int high_byte = chunk * 32 + (value_index & 31);
        const int high_shift = 2 * ((remainder >> 5) & 3);
        if constexpr (PACK_Q6_QUANT_BYTES) {
            const uint4 packed_low = load_uint4_unaligned(block.ql + low_byte);
            const uint4 packed_high = load_uint4_unaligned(block.qh + high_byte);
            const auto * low_words =
                reinterpret_cast<const uint32_t *>(&packed_low);
            const auto * high_words =
                reinterpret_cast<const uint32_t *>(&packed_high);
#pragma unroll
            for (int word = 0; word < 4; ++word) {
                const uint32_t quant_bytes =
                    ((low_words[word] >> low_shift) & 0x0f0f0f0fu) |
                    (((high_words[word] >> high_shift) & 0x03030303u) << 4);
#pragma unroll
                for (int byte = 0; byte < 4; ++byte) {
                    const int quant =
                        static_cast<int>(
                            (quant_bytes >> (8 * byte)) & 0x3fu) - 32;
                    values[4 * word + byte] = __float2bfloat16(
                        scaled_d * static_cast<float>(quant));
                }
            }
        } else {
            const uint4 packed_low = load_uint4_unaligned(block.ql + low_byte);
            const uint4 packed_high = load_uint4_unaligned(block.qh + high_byte);
            const auto * low_bytes =
                reinterpret_cast<const uint8_t *>(&packed_low);
            const auto * high_bytes =
                reinterpret_cast<const uint8_t *>(&packed_high);
#pragma unroll
            for (int index = 0; index < 16; ++index) {
                const int low = (low_bytes[index] >> low_shift) & 0x0f;
                const int high = (high_bytes[index] >> high_shift) & 0x03;
                values[index] = __float2bfloat16(
                    scaled_d * static_cast<float>((low | (high << 4)) - 32));
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        const auto & block =
            reinterpret_cast<const block_iq2_xxs *>(packed_row)[block_index];
        const int group = value_index >> 5;
        const int first_sub_group = (value_index & 31) >> 3;
        const int q_word = 2 * group;
        uint2 packed;
        __builtin_memcpy(&packed, block.qs + 2 * q_word, sizeof(packed));
        const uint32_t grid_data = packed.x;
        const uint32_t sign_data = packed.y;
        const int first_grid_index =
            static_cast<int>((grid_data >> (8 * first_sub_group)) & 0xffu);
        const int second_grid_index =
            static_cast<int>((grid_data >> (8 * (first_sub_group + 1))) & 0xffu);
        const uint64_t first_grid = iq2xxs_grid[first_grid_index];
        const uint64_t second_grid = iq2xxs_grid[second_grid_index];
        const uint32_t first_signs = unpack_ksigns(
            static_cast<uint8_t>(sign_data >> (7 * first_sub_group)));
        const uint32_t second_signs = unpack_ksigns(
            static_cast<uint8_t>(sign_data >> (7 * (first_sub_group + 1))));
        const float db = fp16_to_fp32(block.d) *
            (0.5f + static_cast<float>(sign_data >> 28)) * 0.25f;
#pragma unroll
        for (int index = 0; index < 16; ++index) {
            const int local = index & 7;
            const uint64_t grid = index < 8 ? first_grid : second_grid;
            const uint32_t signs = index < 8 ? first_signs : second_signs;
            const int magnitude =
                static_cast<int>((grid >> (8 * local)) & 0xffu);
            const int sign = ((signs >> local) & 1u) == 0u ? 1 : -1;
            values[index] =
                __float2bfloat16(db * static_cast<float>(magnitude * sign));
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        const auto & block =
            reinterpret_cast<const block_iq2_s *>(packed_row)[block_index];
        const int first_grid_group = value_index >> 3;
        const int second_grid_group = first_grid_group + 1;
        const int first_high =
            (block.qh[first_grid_group >> 2] >>
             (2 * (first_grid_group & 3))) & 0x03;
        const int second_high =
            (block.qh[second_grid_group >> 2] >>
             (2 * (second_grid_group & 3))) & 0x03;
        const uint64_t first_grid =
            iq2s_grid[block.qs[first_grid_group] | (first_high << 8)];
        const uint64_t second_grid =
            iq2s_grid[block.qs[second_grid_group] | (second_high << 8)];
        const uint8_t first_signs = block.qs[32 + first_grid_group];
        const uint8_t second_signs = block.qs[32 + second_grid_group];
        const int scale_group = value_index >> 4;
        const int scale =
            (block.scales[scale_group >> 1] >> (4 * (scale_group & 1))) & 0x0f;
        const float db = fp16_to_fp32(block.d) *
            (0.5f + static_cast<float>(scale)) * 0.25f;
#pragma unroll
        for (int index = 0; index < 8; ++index) {
            const int first_magnitude =
                static_cast<int>((first_grid >> (8 * index)) & 0xffu);
            const int second_magnitude =
                static_cast<int>((second_grid >> (8 * index)) & 0xffu);
            const int first_sign = ((first_signs >> index) & 1) == 0 ? 1 : -1;
            const int second_sign = ((second_signs >> index) & 1) == 0 ? 1 : -1;
            values[index] = __float2bfloat16(
                db * static_cast<float>(first_magnitude * first_sign));
            values[8 + index] = __float2bfloat16(
                db * static_cast<float>(second_magnitude * second_sign));
        }
    } else {
        static_assert(
            unsupported_quant_type_v<TYPE>,
            "unsupported ggml_type for decode_gguf_group16");
    }
}

} // namespace torch_ggml_ops::common
