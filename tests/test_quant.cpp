#include <gtest/gtest.h>
#include "kata/quant.h"
#include "kata/iq_tables.h"
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace kata;

TEST(F16, RoundTripRepresentative) {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, 6.1035156e-05f, 1e-8f, 123.456f, -0.001234f};
    for (float v : vals) {
        const float back = f16_to_f32(f32_to_f16(v));
        ASSERT_NEAR(back, v, std::fabs(v) * 1e-3f + 1e-7f) << "v=" << v;
    }
}

TEST(F16, SubnormalsAreNotHalved) {
    // Every f16 subnormal: value must be mantissa * 2^-24 exactly. This is the
    // regression that corrupted q4_K blocks with small super-block scales.
    for (uint32_t m = 1; m < 0x400; ++m) {
        const float expect = (float)m * 5.9604644775390625e-08f;  // 2^-24
        const float got = kata::f16_to_f32((uint16_t)m);
        ASSERT_EQ(got, expect) << "m=" << m;
        ASSERT_EQ(kata::f16_to_f32((uint16_t)(m | 0x8000u)), -expect);
    }
    ASSERT_EQ(kata::f16_to_f32(0x0001u), std::ldexp(1.0f, -24));
    ASSERT_EQ(kata::f16_to_f32(0x03ffu), 1023.0f * std::ldexp(1.0f, -24));
    // Round trip through the encoder must also survive.
    for (uint32_t m = 1; m < 0x400; ++m) {
        ASSERT_EQ(kata::f32_to_f16((float)m * 5.9604644775390625e-08f), (uint16_t)m) << "m=" << m;
    }
}

TEST(F16, SpecialValues) {
    EXPECT_TRUE(std::isinf(f16_to_f32(f32_to_f16(1e30f))));
    EXPECT_TRUE(std::isnan(f16_to_f32(f32_to_f16(NAN))));
    EXPECT_EQ(f16_to_f32(0x0000), 0.0f);
    EXPECT_TRUE(std::signbit(f16_to_f32(0x8000)));
    EXPECT_EQ(f16_to_f32(0x3c00), 1.0f);
}

TEST(Quant, Q8RoundTripErrorBounded) {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> src(QK * 8);
    for (auto & v : src) v = dist(rng);

    std::vector<block_q8_0> q(src.size() / QK);
    quantize_row_q8_0(src.data(), q.data(), src.size());

    for (size_t b = 0; b < q.size(); ++b) {
        const float d = f16_to_f32(q[b].d);
        for (int j = 0; j < QK; ++j) {
            const float back = d * (float)q[b].qs[j];
            // One quant step is d; allow 1.5 steps for the f16 scale rounding too.
            ASSERT_LE(std::fabs(back - src[b * QK + j]), 1.5f * d + 1e-6f);
        }
    }
}

TEST(Quant, Q8AllZeroBlock) {
    std::vector<float> src(QK, 0.0f);
    block_q8_0 q;
    quantize_row_q8_0(src.data(), &q, src.size());
    EXPECT_EQ(f16_to_f32(q.d), 0.0f);
    for (int j = 0; j < QK; ++j) EXPECT_EQ(q.qs[j], 0);
}

TEST(Quant, Q4DequantLayout) {
    // value j in low nibble of byte j, value j+16 in high nibble of byte j
    block_q4_0 b;
    b.d = f32_to_f16(0.5f);
    for (int j = 0; j < QK / 2; ++j) b.qs[j] = (uint8_t)(((j % 8) << 4) | ((15 - j) & 0x0f));

    float out[QK];
    dequantize_row_q4_0(&b, out, QK);

    for (int j = 0; j < QK / 2; ++j) {
        EXPECT_FLOAT_EQ(out[j], 0.5f * (float)((15 - j) - 8)) << "low j=" << j;
        EXPECT_FLOAT_EQ(out[j + QK / 2], 0.5f * (float)((j % 8) - 8)) << "high j=" << j;
    }
}

TEST(Quant, RefDotMatchesDequant) {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> q4(0, 255);
    std::uniform_int_distribution<int> q8(-127, 127);
    std::uniform_real_distribution<float> sc(0.001f, 0.05f);

    const size_t nb = 16;
    std::vector<block_q4_0> w(nb);
    std::vector<block_q8_0> x(nb);
    for (size_t b = 0; b < nb; ++b) {
        w[b].d = f32_to_f16(sc(rng));
        x[b].d = f32_to_f16(sc(rng));
        for (int j = 0; j < QK / 2; ++j) w[b].qs[j] = (uint8_t)q4(rng);
        for (int j = 0; j < QK; ++j) x[b].qs[j] = (int8_t)q8(rng);
    }

    double expect = 0.0;
    for (size_t b = 0; b < nb; ++b) {
        float wf[QK], xf[QK];
        dequantize_row_q4_0(&w[b], wf, QK);
        const float dx = f16_to_f32(x[b].d);
        for (int j = 0; j < QK; ++j) {
            xf[j] = dx * (float)x[b].qs[j];
            expect += (double)wf[j] * (double)xf[j];
        }
    }
    const float got = vec_dot_q4_0_q8_0_ref(QK * nb, w.data(), x.data());
    ASSERT_NEAR(got, (float)expect, std::fabs((float)expect) * 1e-5f + 1e-3f);
}

// ggml rounds to nearest-even when packing scales; a half-up rule changed 1.6% of
// blocks on blk.0.ffn_gate of LFM2.5.
static uint16_t f32_to_f16_rne(float f) {
    const uint32_t x = [&] { uint32_t t; std::memcpy(&t, &f, 4); return t; }();
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t sh = (uint32_t)(14 - e), r0 = mant >> sh, rem = mant & ((1u << sh) - 1);
        const uint32_t half = 1u << (sh - 1);
        return (uint16_t)(sign | (r0 + (rem > half || (rem == half && (r0 & 1)))));
    }
    uint32_t r = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1)))
        if (++r == 0x400u) { r = 0; if (++e >= 0x1f) return (uint16_t)(sign | 0x7c00u); }
    return (uint16_t)(sign | ((uint32_t)e << 10) | r);
}

TEST(F16, MatchesRoundToNearestEven) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-70000.0f, 70000.0f);
    for (int i = 0; i < 20000; ++i) {
        const float v = dist(rng) * std::pow(10.0f, -(float)(rng() % 12));
        ASSERT_EQ(f32_to_f16(v), f32_to_f16_rne(v)) << "v=" << v;
    }
    // Cases exactly on a tie: halfway between 1.0 and the next f16 value rounds to
    // 1.0 (even), halfway between the next two rounds up (even) instead of down.
    const float kU = 0.0009765625f;                       // f16 ulp in [1,2)
    EXPECT_EQ(f16_to_f32(f32_to_f16(1.0f + 0.5f * kU)), 1.0f);
    EXPECT_NEAR(f16_to_f32(f32_to_f16(1.0f + 1.5f * kU)), 1.0f + 2 * kU, 1e-7f);
}

// The signed scale must map the extreme weight onto a representable code, else
// the whole block is offset and every dot product drifts.
TEST(Quant, Q4ScaleAnchorsExtremeWeight) {
    std::vector<float> x(64);
    for (int i = 0; i < 64; ++i) x[i] = 0.001f * (float)i;
    x[37] = 0.75f;                                        // dominant positive in block 1
    std::vector<block_q4_0> q(2);
    quantize_row_q4_0(x.data(), q.data(), 64);
    float dq[64];
    dequantize_row_q4_0(q.data(), dq, 64);
    EXPECT_NEAR(f16_to_f32(q[1].d), -0.75f / 8.0f, 1e-6f);  // d = maxv / -8, signed
    EXPECT_NEAR(dq[37], 0.75f, 2e-2f);                    // round trip within one step
}

// ---- q5_K / q8_0 / iq4_nl dequant (Qwen4 Q4_K_M formats) -------------------

TEST(Quant, Q5_KDequantLayout) {
    // Hand-built block: sub-block 0 has scale 1/min 0, sub-block 1 scale 2/min 0
    // (scales[0]=1, scales[4]=0 gives sc=1,m=0 for is=0; scales[1]=2, scales[5]=0
    // for is=1). The qh bit position, not a qh pointer advance, selects the
    // high bit — this is the layout bit ggml got wrong in at least one port.
    block_q5_K b;
    std::memset(&b, 0, sizeof(b));
    b.d = f32_to_f16(0.5f);
    b.dmin = f32_to_f16(0.25f);
    b.scales[0] = 1; b.scales[1] = 2; b.scales[4] = 0; b.scales[5] = 0;
    b.qs[0] = 0x0F;   // value 0 = 15 (lo), value 32 = 0 (hi)
    b.qs[1] = 0x21;   // value 1 = 1 (lo), value 33 = 2 (hi)
    b.qh[0] = 0x01;   // bit is=0 set: value 0 gets +16; bit is=1 clear
    b.qh[1] = 0x02;   // bit is=1 set: value 33 gets +16

    float out[QK_K];
    dequantize_row_q5_K(&b, out, QK_K);
    EXPECT_FLOAT_EQ(out[0], 0.5f * 31.0f);        // (15 + 16) * d * sc0
    EXPECT_FLOAT_EQ(out[1], 0.5f * 1.0f);
    EXPECT_FLOAT_EQ(out[32], 0.0f);               // hi nibble 0, bit is=1 clear
    EXPECT_FLOAT_EQ(out[33], 1.0f * 18.0f);       // (2 + 16) * d * sc1
}

TEST(Quant, Q5_KDequantMatchesGgmlReferenceOnRandomBlocks) {
    // Random bytes must still dequant to a self-consistent set: spot-check a
    // handful of values against an independent inline unpack of the format.
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<block_q5_K> blocks(4);
    for (auto & b : blocks) {
        b.d = f32_to_f16(0.01f + (byte(rng) / 255.0f) * 0.01f);
        b.dmin = f32_to_f16(0.001f + (byte(rng) / 255.0f) * 0.005f);
        for (auto & v : b.scales) v = (uint8_t)byte(rng);
        for (auto & v : b.qh) v = (uint8_t)byte(rng);
        for (auto & v : b.qs) v = (uint8_t)byte(rng);
    }
    std::vector<float> out(QK_K * blocks.size());
    dequantize_row_q5_K(blocks.data(), out.data(), out.size());

    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const block_q5_K & b = blocks[bi];
        const double d = f16_to_f32(b.d), dmin = f16_to_f32(b.dmin);
        for (int is = 0; is < 8; ++is) {
            uint8_t sc, m;
            q4_K_scale_min(is, b.scales, &sc, &m);
            for (int l = 0; l < 32; ++l) {
                const int nib = (is % 2 == 0) ? (b.qs[(is / 2) * 32 + l] & 0x0F)
                                              : (b.qs[(is / 2) * 32 + l] >> 4);
                const int hi = (b.qh[l] >> is) & 1;
                const double want = d * (double)sc * (double)(nib + hi * 16) - dmin * (double)m;
                ASSERT_NEAR(out[bi * QK_K + is * 32 + l], (float)want, 1e-4)
                    << "block " << bi << " sub " << is << " l " << l;
            }
        }
    }
}

TEST(Quant, Q8_0DequantTrivial) {
    block_q8_0 b;
    b.d = f32_to_f16(0.25f);
    for (int j = 0; j < QK; ++j) b.qs[j] = (int8_t)(j - 16);
    float out[QK];
    dequantize_row_q8_0(&b, out, QK);
    for (int j = 0; j < QK; ++j) EXPECT_FLOAT_EQ(out[j], 0.25f * (float)(j - 16));
}

TEST(Quant, Iq4NlNibbleOrder) {
    // Low nibble -> index j, high nibble -> index j+16. Getting this backwards
    // silently halves-and-scrambles every iq4_nl dot product.
    block_iq4_nl b;
    b.d = f32_to_f16(1.0f);
    std::memset(b.qs, 0, sizeof(b.qs));
    b.qs[0] = 0x21;  // low = kvalues[1] -> out[0], high = kvalues[2] -> out[16]
    b.qs[15] = 0x0F; // low = kvalues[15] -> out[15], high = kvalues[0] -> out[31]
    float out[QK];
    dequantize_row_iq4_nl(&b, out, QK);
    EXPECT_FLOAT_EQ(out[0], (float)kvalues_iq4nl[1]);
    EXPECT_FLOAT_EQ(out[16], (float)kvalues_iq4nl[2]);
    EXPECT_FLOAT_EQ(out[15], (float)kvalues_iq4nl[15]);
    EXPECT_FLOAT_EQ(out[31], (float)kvalues_iq4nl[0]);
    EXPECT_FLOAT_EQ(out[1], (float)kvalues_iq4nl[0]);
}

TEST(Quant, DequantDispatchCoversNewTypes) {
    std::mt19937 rng(41);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<block_q5_K> q5k(2);
    for (auto & b : q5k) {
        b.d = f32_to_f16(0.02f); b.dmin = f32_to_f16(0.01f);
        for (auto & v : b.scales) v = (uint8_t)byte(rng);
        for (auto & v : b.qh) v = (uint8_t)byte(rng);
        for (auto & v : b.qs) v = (uint8_t)byte(rng);
    }
    std::vector<float> a(QK_K * 2), b(QK_K * 2);
    dequantize_row_q5_K(q5k.data(), a.data(), a.size());
    dequantize_row(13, q5k.data(), b.data(), b.size());
    ASSERT_EQ(a, b);

    std::vector<block_iq4_nl> nl(3);
    for (auto & blk : nl) {
        blk.d = f32_to_f16(0.03f);
        for (auto & v : blk.qs) v = (uint8_t)byte(rng);
    }
    a.assign(QK * 3, 0.0f); b.assign(QK * 3, 0.0f);
    dequantize_row_iq4_nl(nl.data(), a.data(), a.size());
    dequantize_row(20, nl.data(), b.data(), b.size());
    ASSERT_EQ(a, b);

    std::vector<block_q8_0> q8(3);
    for (auto & blk : q8) {
        blk.d = f32_to_f16(0.05f);
        for (auto & v : blk.qs) v = (int8_t)(byte(rng) % 256 - 128);
    }
    a.assign(QK * 3, 0.0f); b.assign(QK * 3, 0.0f);
    dequantize_row_q8_0(q8.data(), a.data(), a.size());
    dequantize_row(8, q8.data(), b.data(), b.size());
    ASSERT_EQ(a, b);
}
