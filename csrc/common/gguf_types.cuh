#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::common {

static constexpr int WARP_SIZE = 32;

// GGML quantization identifiers used across MMQ and MMB operators.
enum ggml_type : int32_t {
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_IQ2_S = 22,
    GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_Q2_0 = 42,
};

template <ggml_type>
inline constexpr bool unsupported_quant_type_v = false;

// Sixteen-level codebook of IQ4_NL and IQ4_XS, in the order its nibbles index it.
static const __device__ int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static constexpr int QK_K = 256;
static constexpr int K_SCALE_SIZE = 12;
static constexpr int QK4_0 = 32;
static constexpr int QK4_NL = 32;
static constexpr int QK5_0 = 32;
static constexpr int QK8_0 = 32;
static constexpr int QK8_1 = 32;
static constexpr int QK2_0 = 64;

static constexpr int QR4_0 = 2;
static constexpr int QI4_0 = QK4_0 / (4 * QR4_0);
static constexpr int QR4_NL = 2;
static constexpr int QI4_NL = QK4_NL / (4 * QR4_NL);
// IQ4_XS keeps its 4-bit payload in a 256-wide block with eight 32-value
// sub-blocks, so its scale step is per sub-block rather than per block.
static constexpr int QR4_XS = 2;
static constexpr int QI4_XS = QK_K / (4 * QR4_XS);
static constexpr int QR5_0 = 2;
static constexpr int QI5_0 = QK5_0 / (4 * QR5_0);
static constexpr int QR8_0 = 1;
static constexpr int QI8_0 = QK8_0 / (4 * QR8_0);
static constexpr int QR8_1 = 1;
static constexpr int QI8_1 = QK8_1 / (4 * QR8_1);
// Q2_0 keeps four consecutive codes per payload byte, so a 32-value group is
// addressed by two payload words rather than by four.
static constexpr int QI2_0 = QK2_0 / 32;
static constexpr int QR2_K = 4;
static constexpr int QR3_K = 4;
static constexpr int QI3_K = QK_K / (4 * QR3_K);
static constexpr int QR4_K = 2;
static constexpr int QR5_K = 2;
static constexpr int QI5_K = QK_K / (4 * QR5_K);
static constexpr int QR6_K = 2;
static constexpr int QI6_K = QK_K / (4 * QR6_K);
static constexpr int QR2_XXS = 4;
static constexpr int QR2_S = 4;

struct block_q4_0 {
    half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 18, "wrong q4_0 block size");

struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "wrong iq4_xs block size");

struct block_iq4_nl {
    half d;
    uint8_t qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "wrong iq4_nl block size");

struct block_q5_0 {
    half d;
    uint8_t qh[QK5_0 / 8];
    uint8_t qs[QK5_0 / 2];
};
static_assert(sizeof(block_q5_0) == 22, "wrong q5_0 block size");

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "wrong q8_0 block size");

struct block_q2_0 {
    half d;
    uint8_t qs[QK2_0 / 4];
};
static_assert(sizeof(block_q2_0) == 18, "wrong q2_0 block size");

struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "wrong q8_1 block size");

struct block_q2_K {
    uint8_t scales[QK_K / 16];
    uint8_t qs[QK_K / 4];
    union {
        struct {
            half d;
            half dmin;
        };
        half2 dm;
    };
};
static_assert(sizeof(block_q2_K) == 84, "wrong q2_K block size");

struct block_q3_K {
    uint8_t hmask[QK_K / 8];
    uint8_t qs[QK_K / 4];
    uint8_t scales[12];
    half d;
};
static_assert(sizeof(block_q3_K) == 110, "wrong q3_K block size");

struct block_q4_K {
    union {
        struct {
            half d;
            half dmin;
        };
        half2 dm;
    };
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "wrong q4_K block size");

struct block_q5_K {
    union {
        struct {
            half d;
            half dmin;
        };
        half2 dm;
    };
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "wrong q5_K block size");

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == 210, "wrong q6_K block size");

struct block_iq2_xxs {
    half d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "wrong iq2_xxs block size");

struct block_iq2_s {
    half d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "wrong iq2_s block size");

template <ggml_type TYPE>
static constexpr __host__ __device__ int gguf_block_bytes() {
    if constexpr (TYPE == GGML_TYPE_Q4_0) {
        return sizeof(block_q4_0);
    } else if constexpr (TYPE == GGML_TYPE_Q5_0) {
        return sizeof(block_q5_0);
    } else if constexpr (TYPE == GGML_TYPE_Q8_0) {
        return sizeof(block_q8_0);
    } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        return sizeof(block_q2_0);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        return sizeof(block_iq4_nl);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        return sizeof(block_iq4_xs);
    } else if constexpr (TYPE == GGML_TYPE_Q2_K) {
        return sizeof(block_q2_K);
    } else if constexpr (TYPE == GGML_TYPE_Q3_K) {
        return sizeof(block_q3_K);
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        return sizeof(block_q4_K);
    } else if constexpr (TYPE == GGML_TYPE_Q5_K) {
        return sizeof(block_q5_K);
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        return sizeof(block_q6_K);
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        return sizeof(block_iq2_xxs);
    } else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        return sizeof(block_iq2_s);
    } else {
        static_assert(unsupported_quant_type_v<TYPE>, "unsupported ggml_type for gguf_block_bytes");
        return 0;
    }
}

template <ggml_type TYPE>
static constexpr __host__ __device__ int gguf_block_values() {
    if constexpr (
        TYPE == GGML_TYPE_Q4_0 || TYPE == GGML_TYPE_Q5_0 ||
        TYPE == GGML_TYPE_Q8_0 || TYPE == GGML_TYPE_IQ4_NL
    ) {
        return 32;
    } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        return QK2_0;
    } else if constexpr (
        TYPE == GGML_TYPE_IQ4_XS || TYPE == GGML_TYPE_Q2_K ||
        TYPE == GGML_TYPE_Q3_K || TYPE == GGML_TYPE_Q4_K ||
        TYPE == GGML_TYPE_Q5_K || TYPE == GGML_TYPE_Q6_K ||
        TYPE == GGML_TYPE_IQ2_XXS || TYPE == GGML_TYPE_IQ2_XS ||
        TYPE == GGML_TYPE_IQ3_XXS || TYPE == GGML_TYPE_IQ2_S
    ) {
        return QK_K;
    } else {
        static_assert(unsupported_quant_type_v<TYPE>, "unsupported ggml_type for gguf_block_values");
        return 0;
    }
}

static constexpr __host__ __device__ int pad_up(int value, int alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

// Workgroup barrier for LDS-only handoffs on gfx11/RDNA3.5.
// Emits `s_waitcnt lgkmcnt(0)` + `s_barrier` without the `buffer_gl0_inv`
// L0 vector-cache invalidation that `__syncthreads()` emits.
static __device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

static __device__ __forceinline__ uint32_t load_uint32_unaligned(
        const void * source) {
    uint32_t value;
    __builtin_memcpy(&value, source, sizeof(value));
    return value;
}

static __device__ __forceinline__ uint64_t load_uint64_unaligned(
        const void * source) {
    uint64_t value;
    __builtin_memcpy(&value, source, sizeof(value));
    return value;
}

static __device__ __forceinline__ uint4 load_uint4_unaligned(
        const void * source) {
    uint4 value;
    __builtin_memcpy(&value, source, sizeof(value));
    return value;
}

static __device__ __forceinline__ int get_int_b2(const void * x, const int i32) {
    const uint16_t * x16 = static_cast<const uint16_t *>(x);
    int32_t tmp;
    __builtin_memcpy(&tmp, x16 + 2 * i32, sizeof(tmp));
    return tmp;
}

static __device__ __forceinline__ int get_int_b4(const void * x, const int i32) {
    int32_t tmp;
    __builtin_memcpy(&tmp, static_cast<const int32_t *>(x) + i32, sizeof(tmp));
    return tmp;
}

// SWAR 4x8-bit subtraction of a constant bias `b` where every byte of `a` and
// `b` is in [0, 127]. Setting bit 7 guarantees zero borrow across byte lanes,
// and XORing bit 7 back produces exact two's-complement int8 bytes in 3 VALU ops
// instead of a 13-op saturating vector subtraction sequence.
static __device__ __forceinline__ int sub_u8x4_bias(
        const uint32_t a, const uint32_t b) {
    return static_cast<int>(((a | 0x80808080u) - b) ^ 0x80808080u);
}

// SWAR 4x8-bit conditional negation for non-zero magnitudes in [1, 127]
// (IQ2 grid magnitudes are {8, 25, 43}) and per-byte sign masks in {0x00, 0xFF}.
// Because mag_i >= 1, (~mag_i & 0xFF) + 1 <= 255, so addition never carries
// across byte lanes.
static __device__ __forceinline__ int apply_sign_masks_i8x4(
        const uint32_t mag, const uint32_t signs) {
    return static_cast<int>((mag ^ signs) + (signs & 0x01010101u));
}

// Expand a 7-bit IQ2/IQ3 sign code into 8 sign bits by setting bit 7 to its
// parity, replicated across bytes in the returned word (low byte holds the mask).
static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t value) {
    const uint32_t code = static_cast<uint32_t>(value) & 0x7fu;
    const uint32_t parity = static_cast<uint32_t>(__popc(code)) & 1u;
    return code ^ (parity << 7);
}

} // namespace torch_ggml_ops::common
