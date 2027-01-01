#pragma once
#include <cstdint>
#include <cstddef>

// MSVC's UCRT <stddef.h> defines offsetof through reinterpret_cast, which is
// not a constant expression under clang-cl/amdclang++ (HIP build) and breaks
// the wire-format static_asserts below. __builtin_offsetof is the same
// primitive GCC already uses, so this only changes the clang path.
#if defined(__clang__)
#undef offsetof
#define offsetof(t, m) __builtin_offsetof(t, m)
#endif

namespace kata {

// Elements per block for the q4_0/q8_0 families.
inline constexpr int QK = 32;

// Byte layout is identical to ggml/gguf, so existing .gguf weights can be read
// without a conversion pass.
struct block_q4_0 {
    uint16_t d;            // f16 scale
    uint8_t  qs[QK / 2];   // 32 signed 4-bit values, value j in low nibble j, value j+16 in high nibble j
};
struct block_q8_0 {
    uint16_t d;            // f16 scale
    int8_t   qs[QK];
};

static_assert(sizeof(block_q4_0) == 18, "q4_0 block must stay 18 bytes");
static_assert(sizeof(block_q8_0) == 34, "q8_0 block must stay 34 bytes");

// K-quant family: 256 elements per super-block, 8 sub-blocks of 32 sharing
// 6-bit scales packed into 12 bytes. This is the format the shipped models
// actually use (77.6% of LFM2.5-24B-A2B-Q4_K_M is Q4_K).
inline constexpr int QK_K = 256;
inline constexpr int K_SCALE_SIZE = 12;

// weight = d * scale[i] * q - dmin * min[i], q in [0,15]
struct block_q4_K {
    uint16_t d;                    // f16 super-block scale
    uint16_t dmin;                 // f16 super-block min scale
    uint8_t  scales[K_SCALE_SIZE]; // 8 x 6-bit scales and 8 x 6-bit mins
    uint8_t  qs[QK_K / 2];         // value j in the low nibble, value j+32 in the high nibble
};

// Activation side of the K-quant dot: 256 signed bytes plus per-16 sums, which
// is what lets the per-sub-block min be applied with integer math only.
// 6-bit, 16 sub-blocks of 16 values, one signed 8-bit scale each.
struct block_q6_K {
    uint8_t ql[QK_K / 2];      // low 4 bits of each quant
    uint8_t qh[QK_K / 4];      // high 2 bits of each quant
    int8_t scales[QK_K / 16];  // signed per-16 scale
    uint16_t d;                // f16 super-block scale
};
static_assert(sizeof(block_q6_K) == 2 + QK_K / 16 + 3 * QK_K / 4, "block_q6_K must match gguf layout");
static_assert(offsetof(block_q6_K, ql) == 0 && offsetof(block_q6_K, d) == QK_K / 16 + 3 * QK_K / 4, "block_q6_K field order");

struct block_q8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(offsetof(block_q4_0, qs) == 2, "q4_0 qs offset");
static_assert(offsetof(block_q8_0, qs) == 2, "q8_0 qs offset");
static_assert(sizeof(block_q4_K) == 144, "q4_K block must stay 144 bytes");
static_assert(sizeof(block_q8_K) == 4 + 256 + 32, "q8_K block must stay 292 bytes");

struct block_q2_K {
    uint8_t  scales[QK_K / 16];
    uint8_t  qs[QK_K / 4];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(block_q2_K) == 84, "q2_K block must stay 84 bytes");

struct block_iq2_xxs {
    uint16_t d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "iq2_xxs block must stay 66 bytes");

struct block_iq2_xs {
    uint16_t d;
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 74, "iq2_xs block must stay 74 bytes");

struct block_iq2_s {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "iq2_s block must stay 82 bytes");

struct block_iq3_xxs {
    uint16_t d;
    uint8_t  qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 98, "iq3_xxs block must stay 98 bytes");

struct block_iq3_s {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  signs[QK_K / 8];
    uint8_t  scales[QK_K / 64];
};
static_assert(sizeof(block_iq3_s) == 110, "iq3_s block must stay 110 bytes");

struct block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "iq4_xs block must stay 136 bytes");

struct block_iq1_m {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq1_m) == 56, "iq1_m block must stay 56 bytes");

// q4_K plus one extra bit per value: the 32 high bits ride in qh, one bit per
// sub-block position. ggml type 13.
struct block_q5_K {
    uint16_t d;                    // f16 super-block scale
    uint16_t dmin;                 // f16 super-block min scale
    uint8_t  scales[K_SCALE_SIZE]; // 8 x 6-bit scales and 8 x 6-bit mins
    uint8_t  qh[QK_K / 8];         // bit `is` of qh[l] is the high bit of value l in sub-block is
    uint8_t  qs[QK_K / 2];         // value j in the low nibble, value j+32 in the high nibble
};
static_assert(sizeof(block_q5_K) == 176, "q5_K block must stay 176 bytes");
static_assert(offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48, "q5_K field order");

// IQ4_NL: 32 non-linear 4-bit values per block (ggml type 20), the low nibble
// of byte j is value j and the high nibble is value j+16, codes index
// kvalues_iq4nl.
struct block_iq4_nl {
    uint16_t d;            // f16 scale
    uint8_t  qs[QK / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "iq4_nl block must stay 18 bytes");

// GPU-native 16-byte aligned weight blocks (repacked once at alloc_gpu).
struct GpuQ4KBlock {
    uint16_t fs[8];    // pre-multiplied d * scale[0..7] in f16
    uint16_t fm[8];    // pre-multiplied dmin * min[0..7] in f16
    uint8_t  qs[128];  // 4-bit nibbles
};
static_assert(sizeof(GpuQ4KBlock) == 160, "GpuQ4KBlock must be 160 bytes");

struct GpuQ6KBlock {
    uint16_t fs[16];   // pre-multiplied d * scales[0..15] in f16
    int8_t   qs[256];  // pre-unpacked 6-bit values [-32, 31]
};
static_assert(sizeof(GpuQ6KBlock) == 288, "GpuQ6KBlock must be 288 bytes");

constexpr uint32_t GGML_TYPE_GPU_Q4_K = 1012;
constexpr uint32_t GGML_TYPE_GPU_Q6_K = 1014;
constexpr uint32_t GGML_TYPE_GPU_F16_DENSE = 60;

} // namespace kata
