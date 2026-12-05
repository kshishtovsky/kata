#include <gtest/gtest.h>
#include "kata/gemv.h"
#include "kata/quant.h"
#include "kata/cpu.h"
#include "kata/iq_tables.h"
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace kata;

namespace {

struct Data {
    size_t rows, cols;
    std::vector<block_q4_0> w;
    std::vector<block_q8_0> x;
    std::vector<float> ref;

    Data(size_t r, size_t c, unsigned seed) : rows(r), cols(c) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> q4(0, 255);
        std::uniform_real_distribution<float> sc(0.001f, 0.02f);
        std::normal_distribution<float> act(0.0f, 1.0f);

        const size_t nb = c / QK;
        w.resize(r * nb);
        x.resize(nb);
        for (auto & blk : w) {
            blk.d = f32_to_f16(sc(rng));
            for (int j = 0; j < QK / 2; ++j) blk.qs[j] = (uint8_t)q4(rng);
        }
        std::vector<float> xf(c);
        for (auto & v : xf) v = act(rng);
        quantize_row_q8_0(xf.data(), x.data(), c);

        ref.resize(r);
        gemv_q4_0_q8_0_ref(r, c, ref.data(), w.data(), x.data());
    }
};

void expect_same(const Data & d, const std::vector<float> & got, float rel) {
    ASSERT_EQ(got.size(), d.ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        const float tol = std::fabs(d.ref[i]) * rel + 1e-3f;
        ASSERT_NEAR(got[i], d.ref[i], tol) << "row " << i;
    }
}

} // namespace

TEST(Isa, DetectionIsDenseWithKernelSelection) {
    const Isa isa = cpu_isa();
    const GemvFn fn = gemv_q4_0_q8_0_best();
    ASSERT_NE(fn, nullptr);
    if (isa == Isa::Scalar) EXPECT_EQ(fn, gemv_q4_0_q8_0_ref);
    if (isa == Isa::Avx2)     EXPECT_EQ(fn, gemv_q4_0_q8_0_avx2);
    if (isa == Isa::Avx512Vnni) EXPECT_EQ(fn, gemv_q4_0_q8_0_avx512);
    EXPECT_STRNE(isa_name(isa), "");
    EXPECT_STRNE(gemv_best_name(), "");
}

TEST(Gemv, RefMatchesItself) {
    Data d(7, 128, 11);
    std::vector<float> got(d.rows);
    gemv_q4_0_q8_0_ref(d.rows, d.cols, got.data(), d.w.data(), d.x.data());
    expect_same(d, got, 1e-6f);
}

TEST(Gemv, Avx2MatchesRef) {
    Data d(9, 256, 12);   // odd row count exercises the tail
    std::vector<float> got(d.rows);
    gemv_q4_0_q8_0_avx2(d.rows, d.cols, got.data(), d.w.data(), d.x.data());
    expect_same(d, got, 2e-4f);
}

TEST(Gemv, Avx512MatchesRef) {
    Data d(11, 256, 13);  // tail of 3 after four-row groups
    std::vector<float> got(d.rows);
    gemv_q4_0_q8_0_avx512(d.rows, d.cols, got.data(), d.w.data(), d.x.data());
    expect_same(d, got, 2e-4f);
}

TEST(Gemv, SingleRowAllKernels) {
    Data d(1, 64, 14);
    for (GemvFn fn : {gemv_q4_0_q8_0_ref, gemv_q4_0_q8_0_avx2, gemv_q4_0_q8_0_avx512}) {
        std::vector<float> got(1);
        fn(d.rows, d.cols, got.data(), d.w.data(), d.x.data());
        expect_same(d, got, 2e-4f);
    }
}

TEST(Gemv, FourRowsExactGroup) {
    Data d(4, 96, 15);
    std::vector<float> got(4);
    gemv_q4_0_q8_0_avx512(4, 96, got.data(), d.w.data(), d.x.data());
    expect_same(d, got, 2e-4f);
}

TEST(Gemv, KnownDotValue) {
    // Hand-computed: all nibbles encode 0 except a single 1 at position 0 in
    // row 0, activations all 1 -> dot is d_w * d_x * 1.
    const size_t cols = QK;
    std::vector<block_q4_0> w(1);
    std::vector<block_q8_0> x(1);
    w[0].d = f32_to_f16(0.25f);
    x[0].d = f32_to_f16(0.5f);
    for (int j = 0; j < QK / 2; ++j) w[0].qs[j] = 0x88;  // all values are 8 -> decoded 0
    for (int j = 0; j < QK; ++j) x[0].qs[j] = 1;
    w[0].qs[0] = 0x98;                                   // low nibble 9 -> decoded +1

    float got = 0.0f;
    gemv_q4_0_q8_0_ref(1, cols, &got, w.data(), x.data());
    EXPECT_FLOAT_EQ(got, 0.25f * 0.5f * 1.0f * 1.0f);

    for (GemvFn fn : {gemv_q4_0_q8_0_avx2, gemv_q4_0_q8_0_avx512}) {
        float v = 0.0f;
        fn(1, cols, &v, w.data(), x.data());
        EXPECT_NEAR(v, got, 1e-6f);
    }
}

TEST(Gemv, MultithreadedMatchesReference) {
    Data d(37, 512, 21);   // prime-ish row count to hit uneven chunks
    for (unsigned nt : {1u, 2u, 3u, 8u}) {
        ThreadPool pool(nt);
        std::vector<float> got(d.rows, 0.0f);
        gemv_q4_0_q8_0_mt(d.rows, d.cols, got.data(), d.w.data(), d.x.data(), pool);
        expect_same(d, got, 2e-4f);
    }
}

TEST(Gemv, MultithreadedTinyMatrices) {
    for (size_t rows : {1u, 2u, 3u}) {
        Data d(rows, 64, 22 + (unsigned)rows);
        ThreadPool pool(8);
        std::vector<float> got(rows, 0.0f);
        gemv_q4_0_q8_0_mt(rows, 64, got.data(), d.w.data(), d.x.data(), pool);
        expect_same(d, got, 2e-4f);
    }
}

namespace {
std::vector<kata::block_q4_K> random_q4_K(size_t nblocks, std::mt19937 & g) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<kata::block_q4_K> out(nblocks);
    for (auto & b : out) {
        b.d = kata::f32_to_f16(0.001f + 0.01f * (byte(g) / 255.0f));
        b.dmin = kata::f32_to_f16(0.001f + 0.01f * (byte(g) / 255.0f));
        for (int i = 0; i < 12; ++i) b.scales[i] = (uint8_t)byte(g);
        for (int i = 0; i < 128; ++i) b.qs[i] = (uint8_t)byte(g);
    }
    return out;
}
std::vector<kata::block_q8_K> random_q8_K(size_t nblocks, size_t cols, std::mt19937 & g) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f(cols);
    for (auto & v : f) v = nd(g);
    std::vector<kata::block_q8_K> out(nblocks);
    kata::quantize_row_q8_K(f.data(), out.data(), cols);
    return out;
}
} // namespace

TEST(GemvK, RefMatchesDequantisedDot) {
    std::mt19937 g(7);
    const size_t cols = 3 * kata::QK_K;
    auto w = random_q4_K(4 * 3, g);
    auto x = random_q8_K(3, cols, g);
    std::vector<float> deq(cols), got(4);
    kata::gemv_q4_K_q8_K_ref(4, cols, got.data(), w.data(), x.data());
    for (size_t r = 0; r < 4; ++r) {
        kata::dequantize_row_q4_K(&w[r * 3], deq.data(), cols);
        double want = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            want += (double)deq[c] * (double)x[c / kata::QK_K].qs[c % kata::QK_K] * (double)x[c / kata::QK_K].d;
        }
        EXPECT_NEAR(got[r], want, 1e-3 * std::max(1.0, double(std::fabs(want)))) << "row " << r;
    }
}

TEST(GemvK, Avx2MatchesRef) {
    if (kata::cpu_isa() == kata::Isa::Scalar) GTEST_SKIP() << "no AVX2 on this host";
    std::mt19937 g(11);
    const size_t cols = 5 * kata::QK_K, rows = 9;
    auto w = random_q4_K(rows * 5, g);
    auto x = random_q8_K(5, cols, g);
    std::vector<float> want(rows), got(rows);
    kata::gemv_q4_K_q8_K_ref(rows, cols, want.data(), w.data(), x.data());
    kata::gemv_q4_K_q8_K_avx2(rows, cols, got.data(), w.data(), x.data());
    for (size_t r = 0; r < rows; ++r) EXPECT_NEAR(got[r], want[r], 1e-4 * std::max(1.0, double(std::fabs(want[r])))) << "row " << r;
}

TEST(GemvK, BatchDriverMatchesPerMatrixLoop) {
    if (kata::cpu_isa() == kata::Isa::Scalar) GTEST_SKIP() << "no AVX2 on this host";
    std::mt19937 g(29);
    const size_t cols = 4 * kata::QK_K, rows = 13, n = 4;
    auto w = random_q4_K(n * rows * 4, g);
    auto x = random_q8_K(4, cols, g);
    kata::ThreadPool pool(3);
    std::vector<float> want(n * rows), got(n * rows);
    for (size_t b = 0; b < n; ++b)
        kata::gemv_q4_K_q8_K_mt(rows, cols, want.data() + b * rows, w.data() + b * rows * 4, x.data(), pool);
    std::vector<const kata::block_q4_K *> wp(n);
    std::vector<const kata::block_q8_K *> xp(n, x.data());
    for (size_t b = 0; b < n; ++b) wp[b] = w.data() + b * rows * 4;
    kata::gemv_q4_K_q8_K_mt_batch(n, rows, cols, got.data(), wp.data(), xp.data(), pool);
    for (size_t i = 0; i < n * rows; ++i)
        EXPECT_NEAR(got[i], want[i], 1e-5 * std::max(1.0, double(std::fabs(want[i])))) << "i " << i;
}

TEST(GemvK, SubnormalSuperblockScales) {
    // Regression for the f16 exponent bug: rows whose super-block scales are
    // f16 subnormals used to come out at half magnitude.
    std::mt19937 g(3);
    auto w = random_q4_K(2, g);
    w[0].d = 0x0350;      // subnormal
    w[1].d = 0x0398;      // subnormal
    auto x = random_q8_K(1, kata::QK_K, g);
    std::vector<float> want(2), got(2);
    kata::gemv_q4_K_q8_K_ref(2, kata::QK_K, want.data(), w.data(), x.data());
    kata::gemv_q4_K_q8_K_avx2(2, kata::QK_K, got.data(), w.data(), x.data());
    EXPECT_GT(std::fabs(want[0]), 0.0f);
    EXPECT_NEAR(got[0], want[0], 1e-5 * std::max(1.0, double(std::fabs(want[0]))));
    EXPECT_NEAR(got[1], want[1], 1e-5 * std::max(1.0, double(std::fabs(want[1]))));
}

namespace {
std::vector<kata::block_q6_K> random_q6_K(size_t nblocks, std::mt19937 & g) {
    std::uniform_int_distribution<int> byte(0, 255), sc(-128, 127);
    std::vector<kata::block_q6_K> out(nblocks);
    for (auto & b : out) {
        b.d = kata::f32_to_f16(0.001f + 0.01f * (byte(g) / 255.0f));
        for (auto & v : b.ql) v = (uint8_t)byte(g);
        for (auto & v : b.qh) v = (uint8_t)byte(g);
        for (auto & v : b.scales) v = (int8_t)sc(g);
    }
    return out;
}
} // namespace

TEST(GemvK6, RefMatchesDequantisedDot) {
    std::mt19937 g(17);
    const size_t cols = 2 * kata::QK_K;
    auto w = random_q6_K(3 * 2, g);
    auto x = random_q8_K(2, cols, g);
    std::vector<float> deq(cols), got(3);
    kata::gemv_q6_K_q8_K_ref(3, cols, got.data(), w.data(), x.data());
    for (size_t r = 0; r < 3; ++r) {
        kata::dequantize_row_q6_K(&w[r * 2], deq.data(), cols);
        double want = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            want += (double)deq[c] * (double)x[c / kata::QK_K].qs[c % kata::QK_K] * (double)x[c / kata::QK_K].d;
        }
        EXPECT_NEAR(got[r], want, 1e-3 * std::max(1.0, double(std::fabs(want)))) << "row " << r;
    }
}

TEST(GemvK6, Avx2MatchesRef) {
    if (kata::cpu_isa() == kata::Isa::Scalar) GTEST_SKIP() << "no AVX2 on this host";
    std::mt19937 g(19);
    const size_t cols = 5 * kata::QK_K, rows = 7;
    auto w = random_q6_K(rows * 5, g);
    auto x = random_q8_K(5, cols, g);
    std::vector<float> want(rows), got(rows);
    kata::gemv_q6_K_q8_K_ref(rows, cols, want.data(), w.data(), x.data());
    kata::gemv_q6_K_q8_K_avx2(rows, cols, got.data(), w.data(), x.data());
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(got[r], want[r], 1e-4 * std::max(1.0, double(std::fabs(want[r])))) << "row " << r;
    }
}

TEST(GemvK6, PerSubBlockScalesAreNotDuplicated) {
    // Regression: one maddubs covers 32 values = two 16-value sub-blocks, so its
    // low and high halves need different scales. Using one duplicated scale made
    // half of every block wrong (error ~3.0 relative on a real model).
    std::mt19937 g(23);
    auto w = random_q6_K(1, g);
    for (int i = 0; i < 16; ++i) w[0].scales[i] = (int8_t)((i % 2) ? 1 : 100);  // alternate wildly
    auto x = random_q8_K(1, kata::QK_K, g);
    float want = 0.0f, got = 0.0f;
    kata::gemv_q6_K_q8_K_ref(1, kata::QK_K, &want, w.data(), x.data());
    kata::gemv_q6_K_q8_K_avx2(1, kata::QK_K, &got, w.data(), x.data());
    EXPECT_GT(std::fabs(want), 1e-6f);
    EXPECT_NEAR(got, want, 1e-4 * std::max(1.0, double(std::fabs(want))));
}

TEST(GemvF32, Avx2MatchesRef) {
    if (kata::cpu_isa() == kata::Isa::Scalar) GTEST_SKIP() << "no AVX2 on this host";
    std::mt19937 g(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t rows = 64, cols = 2048;
    std::vector<float> w(rows * cols), x(cols), want(rows), got(rows);
    for (auto & v : w) v = dist(g);
    for (auto & v : x) v = dist(g);
    kata::gemv_f32_ref(rows, cols, want.data(), w.data(), x.data());
    kata::gemv_f32_avx2(rows, cols, got.data(), w.data(), x.data());
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(got[r], want[r], 1e-4f * std::max(1.0f, std::fabs(want[r]))) << "row " << r;
    }
}

TEST(GemvF32, NonMultipleShapesAndDispatches) {
    std::mt19937 g(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t rows = 13, cols = 77;
    std::vector<float> w(rows * cols), x(cols), want(rows), got(rows);
    for (auto & v : w) v = dist(g);
    for (auto & v : x) v = dist(g);
    kata::gemv_f32_ref(rows, cols, want.data(), w.data(), x.data());
    kata::gemv_f32(rows, cols, got.data(), w.data(), x.data());
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(got[r], want[r], 1e-4f * std::max(1.0f, std::fabs(want[r]))) << "row " << r;
    }
}

TEST(GemvQKV, MatchesIndependentCalls) {
    std::mt19937 g(123);
    const size_t qw = 128, kw = 32, vw = 32, cols = 512;
    const size_t nb = cols / kata::QK_K;
    auto wq = random_q4_K(qw * nb, g);
    auto wk = random_q4_K(kw * nb, g);
    auto wv = random_q6_K(vw * nb, g);
    auto x = random_q8_K(nb, cols, g);

    std::vector<float> want_q(qw), want_k(kw), want_v(vw);
    std::vector<float> got_q(qw), got_k(kw), got_v(vw);

    kata::ThreadPool pool(4);
    kata::gemv_q4_K_q8_K_mt(qw, cols, want_q.data(), wq.data(), x.data(), pool);
    kata::gemv_q4_K_q8_K_mt(kw, cols, want_k.data(), wk.data(), x.data(), pool);
    kata::gemv_q6_K_q8_K_mt(vw, cols, want_v.data(), wv.data(), x.data(), pool);

    kata::gemv_qkv_mt(qw, kw, vw, cols,
                      got_q.data(), got_k.data(), got_v.data(),
                      wq.data(), wk.data(), wv.data(),
                      x.data(), pool);

    for (size_t r = 0; r < qw; ++r) EXPECT_FLOAT_EQ(got_q[r], want_q[r]) << "Q row " << r;
    for (size_t r = 0; r < kw; ++r) EXPECT_FLOAT_EQ(got_k[r], want_k[r]) << "K row " << r;
    for (size_t r = 0; r < vw; ++r) EXPECT_FLOAT_EQ(got_v[r], want_v[r]) << "V row " << r;
}

// ---- gemv_typed_mt: one parity harness for every ggml type -----------------

namespace {

struct TypedCase {
    uint32_t ggml_type;
    size_t rows, cols;
    std::vector<uint8_t> w_bytes;   // raw weight bytes, rows*row_stride
    size_t row_stride;
    std::vector<float> x_f32;
    std::vector<block_q8_K> x_q8k;  // empty when the type wants f32 activations
    std::vector<double> want;       // FP64 dot of dequantised weights vs activations

    explicit TypedCase(uint32_t t, size_t r, size_t c, unsigned seed)
        : ggml_type(t), rows(r), cols(c) {
        std::mt19937 g(seed);
        std::uniform_int_distribution<int> byte(0, 255);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        x_f32.resize(cols);
        for (auto & v : x_f32) v = nd(g);
        const size_t nbk = cols / QK_K, nb0 = cols / QK;

        auto fill = [&](size_t n) {
            w_bytes.assign(n, 0);
            for (auto & b : w_bytes) b = (uint8_t)byte(g);
        };
        auto set_f16 = [&](size_t off, uint16_t h) { std::memcpy(&w_bytes[off], &h, 2); };

        // Expected values are computed with an independent inline unpack of the
        // wire format, never by calling the code under test.
        auto expect_f32_row = [&](size_t r, const std::vector<float> & deq_row) {
            double s = 0.0;
            for (size_t c = 0; c < cols; ++c) s += (double)deq_row[c] * (double)x_f32[c];
            want[r] = s;
        };

        switch (ggml_type) {
            case 0: {  // F32
                row_stride = cols * 4;
                fill(rows * row_stride);
                want.assign(rows, 0.0);
                std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
                for (size_t r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (size_t c = 0; c < cols; ++c) {
                        const float f = uf(g);
                        std::memcpy(&w_bytes[r * row_stride + c * 4], &f, 4);
                        s += (double)f * (double)x_f32[c];
                    }
                    want[r] = s;
                }
                break;
            }
            case 1: case 30: {  // F16 / BF16
                row_stride = cols * 2;
                fill(rows * row_stride);
                want.assign(rows, 0.0);
                std::uniform_real_distribution<float> uf(-0.5f, 0.5f);
                for (size_t r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (size_t c = 0; c < cols; ++c) {
                        const float wf0 = uf(g);
                        const uint16_t h = (ggml_type == 30)
                            ? [&] { uint32_t b; std::memcpy(&b, &wf0, 4); return (uint16_t)(b >> 16); }()
                            : f32_to_f16(wf0);
                        std::memcpy(&w_bytes[r * row_stride + c * 2], &h, 2);
                        const float wf = (ggml_type == 30)
                            ? [&] { uint32_t b = (uint32_t)h << 16; float f; std::memcpy(&f, &b, 4); return f; }()
                            : f16_to_f32(h);
                        s += (double)wf * (double)x_f32[c];
                    }
                    want[r] = s;
                }
                break;
            }
            case 8: {  // Q8_0 weights, f32 activations
                row_stride = nb0 * 34;
                fill(rows * row_stride);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t b = 0; b < nb0; ++b) set_f16(r * row_stride + b * 34, f32_to_f16(0.25f));
                want.assign(rows, 0.0);
                for (size_t r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (size_t b = 0; b < nb0; ++b) {
                        const uint8_t * blk = &w_bytes[(r * nb0 + b) * 34];
                        uint16_t h;
                        std::memcpy(&h, blk, 2);
                        for (int j = 0; j < QK; ++j)
                            s += (double)f16_to_f32(h) * (double)(int8_t)blk[2 + j] * (double)x_f32[b * QK + j];
                    }
                    want[r] = s;
                }
                break;
            }
            case 13: {  // Q5_K weights, q8_K activations
                row_stride = nbk * 176;
                fill(rows * row_stride);
                for (size_t r = 0; r < rows; ++r) {
                    // Scales live in EVERY 176-byte block, not just the row's
                    // first block: leaving them random made half the blocks
                    // carry inf/NaN d/dmin and poisoned the FP64 oracle.
                    for (size_t b = 0; b < nbk; ++b) {
                        const size_t off = r * row_stride + b * 176;
                        set_f16(off + 0, f32_to_f16(0.01f + 0.01f * (byte(g) / 255.0f)));
                        set_f16(off + 2, f32_to_f16(0.001f + 0.005f * (byte(g) / 255.0f)));
                    }
                }
                x_q8k.resize(nbk);
                quantize_row_q8_K(x_f32.data(), x_q8k.data(), cols);
                want.assign(rows, 0.0);
                for (size_t r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (size_t b = 0; b < nbk; ++b) {
                        const uint8_t * blk = &w_bytes[r * row_stride + b * 176];
                        const double d = f16_to_f32(*(const uint16_t *)blk) * (double)x_q8k[b].d;
                        const double dmin = f16_to_f32(((const uint16_t *)blk)[1]) * (double)x_q8k[b].d;
                        int is = 0;
                        for (int j = 0; j < QK_K; j += 64) {
                            uint8_t sc, m;
                            q4_K_scale_min(is, blk + 4, &sc, &m);
                            double acc1 = 0, sy1 = 0;
                            for (int l = 0; l < 32; ++l) {
                                const int q = (blk[48 + (j / 64) * 32 + l] & 0x0F) + (((blk[16 + l] >> is) & 1) * 16);
                                acc1 += (double)q * x_q8k[b].qs[j + l];
                                sy1 += x_q8k[b].qs[j + l];
                            }
                            s += d * (double)sc * acc1 - dmin * (double)m * sy1;
                            q4_K_scale_min(is + 1, blk + 4, &sc, &m);
                            double acc2 = 0, sy2 = 0;
                            for (int l = 0; l < 32; ++l) {
                                const int q = (blk[48 + (j / 64) * 32 + l] >> 4) + (((blk[16 + l] >> (is + 1)) & 1) * 16);
                                acc2 += (double)q * x_q8k[b].qs[j + 32 + l];
                                sy2 += x_q8k[b].qs[j + 32 + l];
                            }
                            s += d * (double)sc * acc2 - dmin * (double)m * sy2;
                            is += 2;
                        }
                    }
                    want[r] = s;
                }
                break;
            }
            case 20: {  // IQ4_NL weights, f32 activations
                row_stride = nb0 * 18;
                fill(rows * row_stride);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t b = 0; b < nb0; ++b) set_f16(r * row_stride + b * 18, f32_to_f16(0.02f));
                want.assign(rows, 0.0);
                for (size_t r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (size_t b = 0; b < nb0; ++b) {
                        const uint8_t * blk = &w_bytes[r * row_stride + b * 18];
                        uint16_t h;
                        std::memcpy(&h, blk, 2);
                        const double d = f16_to_f32(h);
                        for (int j = 0; j < QK / 2; ++j) {
                            s += d * (double)kvalues_iq4nl[blk[2 + j] & 0x0F] * (double)x_f32[b * QK + j];
                            s += d * (double)kvalues_iq4nl[blk[2 + j] >> 4] * (double)x_f32[b * QK + j + QK / 2];
                        }
                    }
                    want[r] = s;
                }
                break;
            }
            case 23: {  // IQ4_XS weights, q8_K activations
                row_stride = nbk * 136;
                fill(rows * row_stride);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t b = 0; b < nbk; ++b) set_f16(r * row_stride + b * 136, f32_to_f16(0.02f));
                x_q8k.resize(nbk);
                quantize_row_q8_K(x_f32.data(), x_q8k.data(), cols);
                want.assign(rows, 0.0);
                for (size_t r = 0; r < rows; ++r) {
                    double s = 0.0;
                    for (size_t b = 0; b < nbk; ++b) {
                        const uint8_t * blk = &w_bytes[r * row_stride + b * 136];
                        uint16_t h;
                        std::memcpy(&h, blk, 2);
                        const double d = f16_to_f32(h) * (double)x_q8k[b].d;  // kernel scales by the q8_K block scale too
                        uint16_t scales_h;
                        std::memcpy(&scales_h, blk + 2, 2);  // uint16 field, not a byte
                        for (int ib = 0; ib < QK_K / 32; ++ib) {
                            const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                            for (int j = 0; j < 16; ++j) {
                                s += d * (double)(ls - 32) * (double)kvalues_iq4nl[blk[8 + ib * 16 + j] & 0x0F] * (double)x_q8k[b].qs[ib * 32 + j];
                                s += d * (double)(ls - 32) * (double)kvalues_iq4nl[blk[8 + ib * 16 + j] >> 4] * (double)x_q8k[b].qs[ib * 32 + j + 16];
                            }
                        }
                    }
                    want[r] = s;
                }
                break;
            }
            case 10: {  // Q2_K through the dequant fallback
                row_stride = nbk * 84;
                fill(rows * row_stride);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t b = 0; b < nbk; ++b) {
                        set_f16(r * row_stride + b * 84 + 80, f32_to_f16(0.02f));  // d: scales[16] + qs[64]
                        set_f16(r * row_stride + b * 84 + 82, f32_to_f16(0.01f));  // dmin
                    }
                want.assign(rows, 0.0);
                std::vector<float> deq(cols);
                for (size_t r = 0; r < rows; ++r) {
                    dequantize_row(10, &w_bytes[r * row_stride], deq.data(), cols);
                    expect_f32_row(r, deq);
                }
                break;
            }
            default:
                ADD_FAILURE() << "type " << ggml_type << " not covered by TypedCase";
                break;
        }
    }
};

} // namespace

TEST(GemvTyped, ParityAgainstFp64OracleSingleAndMultiThread) {
    const uint32_t types[] = {0, 1, 30, 8, 13, 20, 23, 10};
    const size_t cols = 2 * QK_K;  // 512: multiple of QK and QK_K
    for (uint32_t t : types) {
        for (size_t rows : {1u, 5u, 17u}) {
            TypedCase tc(t, rows, cols, 1000 + t * 13 + rows);
            for (unsigned nt : {1u, 4u}) {
                ThreadPool pool(nt);
                std::vector<float> got(rows, 0.0f);
                gemv_typed_mt(t, rows, cols, got.data(), tc.w_bytes.data(),
                              tc.x_f32.data(), tc.x_q8k.empty() ? nullptr : tc.x_q8k.data(), pool);
                for (size_t r = 0; r < rows; ++r) {
                    const double tol = 1e-5 * std::fabs(tc.want[r]) + 1e-4;
                    ASSERT_NEAR(got[r], tc.want[r], tol)
                        << "type " << t << " rows " << rows << " threads " << nt << " row " << r;
                }
            }
        }
    }
}

TEST(GemvTyped, QuantisedActivationPathsMatchDequantDot) {
    // Q4_K / Q6_K through the dispatcher: the integer-dot kernels are already
    // pinned by GemvK*/GemvK6* tests; this pins the typed routing (q8_K
    // quantisation from f32, chunking, null x_q8k) end to end.
    std::mt19937 g(555);
    const size_t cols = 3 * QK_K, rows = 9, nb = cols / QK_K;
    auto w4 = random_q4_K(rows * nb, g);
    auto w6 = random_q6_K(rows * nb, g);
    std::vector<float> xf(cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : xf) v = nd(g);

    for (uint32_t t : {12u, 14u}) {
        for (unsigned nt : {1u, 4u}) {
            ThreadPool pool(nt);
            std::vector<float> got(rows);
            gemv_typed_mt(t, rows, cols, got.data(), t == 12 ? (const void *)w4.data() : (const void *)w6.data(),
                          xf.data(), nullptr, pool);
            std::vector<block_q8_K> xq(nb);
            quantize_row_q8_K(xf.data(), xq.data(), cols);
            std::vector<float> deq(cols);
            for (size_t r = 0; r < rows; ++r) {
                if (t == 12) dequantize_row_q4_K(&w4[r * nb], deq.data(), cols);
                else         dequantize_row_q6_K(&w6[r * nb], deq.data(), cols);
                double want = 0.0;
                for (size_t c = 0; c < cols; ++c)
                    want += (double)deq[c] * (double)xq[c / QK_K].qs[c % QK_K] * (double)xq[c / QK_K].d;
                EXPECT_NEAR(got[r], want, 1e-5 * std::fabs(want) + 1e-4)
                    << "type " << t << " threads " << nt << " row " << r;
            }
        }
    }
}

// ---- gdn_step_ref ----------------------------------------------------------

TEST(GdnRef, ZeroDecayIsPlainDeltaRule) {
    // ssm_a = 0 -> g = exp(0 * softplus) = 1, so each v-row updates as
    // s_j += b * (v_j - s_j.k) * k. With zero initial state that is exactly
    // b * v_j * k, and out_j = (b * v_j) * (k.q).
    const size_t hd = 8;
    std::vector<float> qkv(3 * hd), state(hd * hd, 0.0f), out(hd, 0.0f);
    std::mt19937 g(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : qkv) v = nd(g);
    std::vector<float> alpha(1, 0.0f), beta(1, 0.7f), dt_bias(1, 0.0f), ssm_a(1, 0.0f);
    const float eps = 1e-6f;

    gdn_step_ref(qkv.data(), alpha.data(), beta.data(), dt_bias.data(), ssm_a.data(),
                 state.data(), out.data(), 1, 1, hd, eps);

    // Independent double-precision recomputation of q, k after L2 norm.
    double qn = 0.0, kn = 0.0;
    for (size_t i = 0; i < hd; ++i) { qn += (double)qkv[i] * qkv[i]; kn += (double)qkv[hd + i] * qkv[hd + i]; }
    const float b = 1.0f / (1.0f + std::exp(-0.7f));
    const float q_scale = 1.0f / std::sqrt((float)hd);
    for (size_t j = 0; j < hd; ++j) {
        const double kdotq = [&] {
            double s = 0.0;
            for (size_t i = 0; i < hd; ++i) s += ((double)qkv[hd + i] / std::sqrt(kn + eps)) * ((double)qkv[i] / std::sqrt(qn + eps) * q_scale);
            return s;
        }();
        EXPECT_NEAR(state[j * hd + 1], b * qkv[2 * hd + j] * (float)(qkv[hd + 1] / std::sqrt(kn + eps)), 1e-5);
        EXPECT_NEAR(out[j], (float)(b * qkv[2 * hd + j] * kdotq), 1e-5);
    }
}

TEST(GdnRef, ExactDeltaRuleWithUnitKey) {
    // beta -> +inf gives b = 1; k = e_2 makes the v-row update
    // s_j' = g * s_j + (v_j - g * s_j[2]) * e_2: position 2 lands exactly on
    // v_j and every other position just decays. This is the delta rule identity.
    const size_t hd = 4, kp = 2;
    std::vector<float> qkv(3 * hd, 0.0f);
    qkv[hd + kp] = 1.0f;                  // k = e_2 (q stays 0)
    qkv[2 * hd + 1] = 3.0f;               // v[1] = 3
    qkv[2 * hd + 0] = -1.5f;              // v[0] = -1.5
    const float init[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> state(init, init + 16);
    std::vector<float> out(hd, 0.0f);
    std::vector<float> alpha(1, 0.0f), beta(1, 1000.0f), dt_bias(1, 0.0f), ssm_a(1, -1.0f);
    const float eps = 1e-6f;
    const float g = std::exp(-1.0f * std::log1pf(std::exp(0.0f)));   // exp(-ln 2)
    const float kk = 1.0f / std::sqrt(1.0f + eps);                   // k = e_2 / sqrt(1+eps)

    gdn_step_ref(qkv.data(), alpha.data(), beta.data(), dt_bias.data(), ssm_a.data(),
                 state.data(), out.data(), 1, 1, hd, eps);

    for (size_t j = 0; j < hd; ++j) {
        const float pred = g * init[j * hd + kp] * kk;
        const float delta = qkv[2 * hd + j] - pred;
        for (size_t i = 0; i < hd; ++i) {
            const float want = (i == kp) ? g * init[j * hd + i] + kk * delta
                                         : g * init[j * hd + i];
            EXPECT_NEAR(state[j * hd + i], want, 1e-5f) << "j " << j << " i " << i;
        }
    }
    for (size_t j = 0; j < hd; ++j) EXPECT_NEAR(out[j], 0.0f, 1e-6f);  // q = 0
}

TEST(GdnRef, FullDecayErasesState) {
    // ssm_a very negative with alpha + dt_bias = 0: sp = ln 2, g = exp(-1000 ln 2) ~ 0,
    // so the state is replaced by b * v_j * k and nothing of the old state survives.
    const size_t hd = 4;
    std::vector<float> qkv(3 * hd, 0.0f);
    qkv[hd + 2] = 1.0f;            // k = e_2
    qkv[2 * hd + 3] = -2.0f;       // v[3] = -2
    std::vector<float> state(16, 12345.0f);
    std::vector<float> out(hd, 0.0f);
    std::vector<float> alpha(1, 0.0f), beta(1, 0.0f), dt_bias(1, 0.0f), ssm_a(1, -1000.0f);
    gdn_step_ref(qkv.data(), alpha.data(), beta.data(), dt_bias.data(), ssm_a.data(),
                 state.data(), out.data(), 1, 1, hd, 1e-6f);
    const float b = 0.5f, kinv = 1.0f / std::sqrt(1.0f + 1e-6f);
    for (size_t j = 0; j < hd; ++j) {
        for (size_t i = 0; i < hd; ++i) {
            const float want = (i == 2) ? b * qkv[2 * hd + j] * kinv : 0.0f;
            EXPECT_NEAR(state[j * hd + i], want, 1e-5f) << "j " << j << " i " << i;
        }
    }
}

// ---- hyper-connection oracle -----------------------------------------------

namespace {
// Fill hc stream / weight buffers with random values; keep streams O(1) in
// magnitude so the tanh logits stay in a meaningful range.
struct HcFixture {
    static constexpr size_t D = 16;
    std::vector<float> streams, expand, mix_w, mix_b, upd_w, upd_b;
    explicit HcFixture(unsigned seed) : streams(HC_STREAMS * D), expand(HC_STREAMS * D),
                                        mix_w((size_t)HC_STREAMS * HC_STREAMS * D),
                                        mix_b(HC_STREAMS), upd_w(mix_w.size()), upd_b(HC_STREAMS) {
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> small(-0.02f, 0.02f);
        for (auto & v : streams) v = nd(g);
        for (auto & v : expand) v = 0.5f + 0.5f * (nd(g) + 1.0f) * 0.5f;
        for (auto & v : mix_w) v = small(g);
        for (auto & v : upd_w) v = small(g);
        for (auto & v : mix_b) v = small(g) * 10.0f;
        for (auto & v : upd_b) v = small(g) * 10.0f;
    }
};
} // namespace

TEST(HcRef, MixInWithZeroWeightsIsExpandedStreamSum) {
    // Zero weights and biases -> all tanh logits are 0 -> coeffs are 0 and the
    // layer input is the plain expanded stream sum.
    HcFixture f(7);
    std::fill(f.mix_w.begin(), f.mix_w.end(), 0.0f);
    std::fill(f.mix_b.begin(), f.mix_b.end(), 0.0f);
    std::vector<float> layer_in(HcFixture::D), coeffs(HC_STREAMS, -99.0f);
    hc_mix_in_ref(f.streams.data(), HcFixture::D, f.expand.data(), f.mix_w.data(),
                  f.mix_b.data(), layer_in.data(), coeffs.data(), 1e-6f);
    for (int h = 0; h < HC_STREAMS; ++h) EXPECT_FLOAT_EQ(coeffs[h], 0.0f);
    for (size_t d = 0; d < HcFixture::D; ++d) {
        double s = 0.0;
        for (int h = 0; h < HC_STREAMS; ++h)
            s += (double)f.expand[h * HcFixture::D + d] * (double)f.streams[h * HcFixture::D + d];
        EXPECT_NEAR(layer_in[d], (float)s, 1e-5);
    }
}

TEST(HcRef, GatesMatchIndependentTanhComputation) {
    HcFixture f(11);
    std::vector<float> layer_in(HcFixture::D), coeffs(HC_STREAMS);
    hc_mix_in_ref(f.streams.data(), HcFixture::D, f.expand.data(), f.mix_w.data(),
                  f.mix_b.data(), layer_in.data(), coeffs.data(), 1e-6f);
    // Recompute the documented formula independently.
    for (int h = 0; h < HC_STREAMS; ++h) {
        double logit = f.mix_b[h];
        for (int j = 0; j < HC_STREAMS; ++j) {
            const float * s = &f.streams[(size_t)j * HcFixture::D];
            double ss = 0.0;
            for (size_t d = 0; d < HcFixture::D; ++d) ss += (double)s[d] * s[d];
            const double inv = 1.0 / std::sqrt(ss / HcFixture::D + 1e-6);
            const float * w = &f.mix_w[((size_t)h * HC_STREAMS + j) * HcFixture::D];
            double dot = 0.0;
            for (size_t d = 0; d < HcFixture::D; ++d) dot += (double)w[d] * s[d] * inv;
            logit += dot;
        }
        EXPECT_NEAR(coeffs[h], (float)std::tanh(logit), 1e-5) << "stream " << h;
        // And the layer input uses (1 + coeff) as the dynamic scale.
        double s = 0.0;
        for (int hh = 0; hh < HC_STREAMS; ++hh)
            s += (1.0 + (double)coeffs[hh]) * (double)f.expand[hh * HcFixture::D + (size_t)0] * (double)f.streams[hh * HcFixture::D + 0];
        EXPECT_NEAR(layer_in[0], (float)s, 1e-5);
    }
}

TEST(HcRef, FullNegativeGateReplacesStreamWithLayerOutput) {
    HcFixture f(23);
    std::fill(f.upd_w.begin(), f.upd_w.end(), 0.0f);
    std::fill(f.upd_b.begin(), f.upd_b.end(), -50.0f);  // tanh -> -1
    std::vector<float> pre = f.streams;
    std::vector<float> layer_out(HcFixture::D);
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : layer_out) v = nd(g);
    std::vector<float> gates(HC_STREAMS);
    hc_mix_out_ref(f.streams.data(), HcFixture::D, f.upd_w.data(), f.upd_b.data(),
                   layer_out.data(), gates.data(), 1e-6f);
    for (int h = 0; h < HC_STREAMS; ++h) EXPECT_NEAR(gates[h], -1.0f, 1e-5);
    for (size_t d = 0; d < HcFixture::D; ++d) {
        EXPECT_FLOAT_EQ(f.streams[0 * HcFixture::D + d], layer_out[d]);   // base takes layer output
        for (int h = 1; h < HC_STREAMS; ++h)
            EXPECT_NEAR(f.streams[(size_t)h * HcFixture::D + d],
                        -pre[(size_t)h * HcFixture::D + d] + 2.0f * layer_out[d], 1e-4);
    }
}

TEST(HcRef, UpdateGateZeroFreezesStreams) {
    HcFixture f(31);
    std::fill(f.upd_w.begin(), f.upd_w.end(), 0.0f);
    std::fill(f.upd_b.begin(), f.upd_b.end(), 50.0f);   // tanh -> +1
    std::vector<float> pre = f.streams;
    std::vector<float> layer_out(HcFixture::D, 0.0f), gates(HC_STREAMS);
    hc_mix_out_ref(f.streams.data(), HcFixture::D, f.upd_w.data(), f.upd_b.data(),
                   layer_out.data(), gates.data(), 1e-6f);
    for (int h = 1; h < HC_STREAMS; ++h)
        for (size_t d = 0; d < HcFixture::D; ++d)
            EXPECT_FLOAT_EQ(f.streams[(size_t)h * HcFixture::D + d], pre[(size_t)h * HcFixture::D + d]);
}

TEST(GemvTyped, TypedDirectKernelsMatchTheirDequantOracle) {
    // q8_0 / iq4_nl / bf16 standalone kernels vs dequant + FP64 dot.
    std::mt19937 g(88);
    std::uniform_int_distribution<int> byte(0, 255);
    const size_t cols = 4 * QK, rows = 6, nb = cols / QK;

    std::vector<block_q8_0> w8(rows * nb);
    for (auto & b : w8) { b.d = f32_to_f16(0.02f); for (auto & v : b.qs) v = (int8_t)(byte(g) % 256 - 128); }
    std::vector<float> xf(cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : xf) v = nd(g);
    {
        std::vector<float> got(rows), deq(cols);
        gemv_q8_0_f32_ref(rows, cols, got.data(), w8.data(), xf.data());
        for (size_t r = 0; r < rows; ++r) {
            dequantize_row_q8_0(&w8[r * nb], deq.data(), cols);
            double want = 0.0;
            for (size_t c = 0; c < cols; ++c) want += (double)deq[c] * (double)xf[c];
            EXPECT_NEAR(got[r], want, 1e-5 * std::fabs(want) + 1e-4) << "q8_0 row " << r;
        }
    }
    {
        std::vector<block_iq4_nl> wl(rows * nb);
        for (auto & b : wl) { b.d = f32_to_f16(0.03f); for (auto & v : b.qs) v = (uint8_t)byte(g); }
        std::vector<float> got(rows), deq(cols);
        gemv_iq4_nl_f32(rows, cols, got.data(), wl.data(), xf.data());
        for (size_t r = 0; r < rows; ++r) {
            dequantize_row_iq4_nl(&wl[r * nb], deq.data(), cols);
            double want = 0.0;
            for (size_t c = 0; c < cols; ++c) want += (double)deq[c] * (double)xf[c];
            EXPECT_NEAR(got[r], want, 1e-5 * std::fabs(want) + 1e-4) << "iq4_nl row " << r;
        }
    }
    {
        std::vector<uint16_t> wb(rows * cols);
        std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
        for (auto & v : wb) {
            const float f = uf(g);
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            v = (uint16_t)(bits >> 16);
        }
        std::vector<float> got(rows), deq(rows * cols);  // rows*cols: f16 oracle dequantises per row
        gemv_bf16_f32(rows, cols, got.data(), wb.data(), xf.data());
        for (size_t r = 0; r < rows; ++r) {
            dequantize_row_bf16(&wb[r * cols], deq.data(), cols);
            double want = 0.0;
            for (size_t c = 0; c < cols; ++c) want += (double)deq[c] * (double)xf[c];
            EXPECT_NEAR(got[r], want, 1e-5 * std::fabs(want) + 1e-4) << "bf16 row " << r;
        }
        std::vector<float> got16(rows);
        for (auto & v : wb) v = f32_to_f16(uf(g));
        gemv_f16_f32(rows, cols, got16.data(), wb.data(), xf.data());
        for (size_t r = 0; r < rows; ++r)
            dequantize_row(1, wb.data() + r * cols, deq.data() + r * cols, cols);
        for (size_t r = 0; r < rows; ++r) {
            double want = 0.0;
            for (size_t c = 0; c < cols; ++c) want += (double)deq[r * cols + c] * (double)xf[c];
            EXPECT_NEAR(got16[r], want, 1e-5 * std::fabs(want) + 1e-4) << "f16 row " << r;
        }
    }
}
