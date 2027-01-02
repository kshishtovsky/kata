#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "kata/backend.h"
#include "kata/gemv.h"
#include "kata/gguf.h"
#include "kata/quant.h"

namespace {

TEST(HipKernels, RmsNormAndRopeMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const size_t rows = 4, cols = 2048;
    std::vector<float> x(rows * cols), w(cols), want(rows * cols), got(rows * cols);
    for (float & v : x) v = dist(rng);
    for (float & v : w) v = dist(rng);

    cpu.rms_norm({x.data(), w.data(), want.data(), rows, cols, 1e-5f});

    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dw = gpu->alloc_buffer(w.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(got.size() * sizeof(float));
    dx.upload(x.data(), x.size() * sizeof(float));
    dw.upload(w.data(), w.size() * sizeof(float));
    gpu->rms_norm({static_cast<const float *>(dx.data()),
                   static_cast<const float *>(dw.data()),
                   static_cast<float *>(dout.data()), rows, cols, 1e-5f});
    gpu->synchronize();
    dout.download(got.data(), got.size() * sizeof(float));

    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], 1e-5f);
    }

    // RoPE (non-interleaved neox layout, LFM2.5)
    const size_t n_heads = 32, head_dim = 64, pos = 17;
    std::vector<float> rx(n_heads * head_dim);
    for (float & v : rx) v = dist(rng);
    std::vector<float> rwant = rx, rgot(rx.size());
    cpu.rope({rwant.data(), n_heads, head_dim, pos, 1e7f, false});

    auto drx = gpu->alloc_buffer(rx.size() * sizeof(float));
    drx.upload(rx.data(), rx.size() * sizeof(float));
    gpu->rope({static_cast<float *>(drx.data()), n_heads, head_dim, pos, 1e7f, false});
    gpu->synchronize();
    drx.download(rgot.data(), rgot.size() * sizeof(float));

    for (size_t i = 0; i < rgot.size(); ++i) {
        EXPECT_NEAR(rgot[i], rwant[i], 1e-5f);
    }
}

TEST(HipKernels, SiluMulAndVecAddMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t n = 1536;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> gate(n), up(n), want(n), got(n);
    for (size_t i = 0; i < n; ++i) {
        gate[i] = dist(rng);
        up[i] = dist(rng);
    }

    cpu.silu_mul({gate.data(), up.data(), want.data(), n});
    auto dgate = gpu->alloc_buffer(n * sizeof(float));
    auto dup = gpu->alloc_buffer(n * sizeof(float));
    auto dout = gpu->alloc_buffer(n * sizeof(float));
    dgate.upload(gate.data(), n * sizeof(float));
    dup.upload(up.data(), n * sizeof(float));
    gpu->silu_mul({static_cast<const float *>(dgate.data()),
                   static_cast<const float *>(dup.data()),
                   static_cast<float *>(dout.data()), n});
    gpu->synchronize();
    dout.download(got.data(), n * sizeof(float));
    for (size_t i = 0; i < n; ++i) EXPECT_NEAR(got[i], want[i], 1e-5f);

    cpu.vec_add({want.data(), up.data(), n});
    gpu->vec_add({static_cast<float *>(dout.data()),
                  static_cast<const float *>(dup.data()), n});
    gpu->synchronize();
    dout.download(got.data(), n * sizeof(float));
    for (size_t i = 0; i < n; ++i) EXPECT_NEAR(got[i], want[i], 1e-5f);
}

TEST(HipKernels, GemvQ4KAndQ6KPtrsMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t rows = 64, cols = 2048;
    const size_t nb = cols / kata::QK_K;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> xf(cols);
    for (float & v : xf) v = dist(rng);
    std::vector<kata::block_q8_K> xq(nb);
    kata::quantize_row_q8_K(xf.data(), xq.data(), cols);

    // Deterministic q4_K and q6_K weight blocks.
    std::vector<kata::block_q4_K> w4(rows * nb);
    std::vector<kata::block_q6_K> w6(rows * nb);
    for (size_t i = 0; i < rows * nb; ++i) {
        w4[i].d = 0x3800;     // 0.5
        w4[i].dmin = 0x3400;  // 0.25
        for (size_t k = 0; k < 12; ++k) w4[i].scales[k] = static_cast<uint8_t>((i + k) & 63);
        for (size_t k = 0; k < 128; ++k) w4[i].qs[k] = static_cast<uint8_t>((i * 7 + k) & 0xff);

        w6[i].d = 0x3800;
        for (size_t k = 0; k < 16; ++k) w6[i].scales[k] = static_cast<int8_t>((int(i + k) % 15) - 7);
        for (size_t k = 0; k < 128; ++k) w6[i].ql[k] = static_cast<uint8_t>((i * 5 + k) & 0xff);
        for (size_t k = 0; k < 64; ++k) w6[i].qh[k] = static_cast<uint8_t>((i * 3 + k) & 0xff);
    }

    std::vector<float> want4(rows), got4(rows), want6(rows), got6(rows);
    cpu.gemv_q4_K_q8_K({rows, cols, want4.data(), w4.data(), xq.data()});
    cpu.gemv_q6_K_q8_K({rows, cols, want6.data(), w6.data(), xq.data()});

    auto dx = gpu->alloc_buffer(xq.size() * sizeof(kata::block_q8_K));
    auto dw4 = gpu->alloc_buffer(w4.size() * sizeof(kata::block_q4_K));
    auto dw6 = gpu->alloc_buffer(w6.size() * sizeof(kata::block_q6_K));
    auto do4 = gpu->alloc_buffer(rows * sizeof(float));
    auto do6 = gpu->alloc_buffer(rows * sizeof(float));
    dx.upload(xq.data(), dx.bytes());
    dw4.upload(w4.data(), dw4.bytes());
    dw6.upload(w6.data(), dw6.bytes());

    gpu->gemv_q4_K_q8_K({rows, cols, static_cast<float *>(do4.data()), dw4.data(), dx.data()});
    gpu->gemv_q6_K_q8_K({rows, cols, static_cast<float *>(do6.data()), dw6.data(), dx.data()});
    do4.download(got4.data(), rows * sizeof(float));
    do6.download(got6.data(), rows * sizeof(float));

    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(got4[r], want4[r], 1e-3f * std::max(1.0f, std::fabs(want4[r])));
        EXPECT_NEAR(got6[r], want6[r], 1e-3f * std::max(1.0f, std::fabs(want6[r])));
    }

    // Also test nb > 32 (cols = 11776, dense_ffn down shape) for q6_K.
    {
        const size_t d_rows = 16, d_cols = 11776, d_nb = d_cols / kata::QK_K;
        std::vector<float> dxf(d_cols);
        for (float & v : dxf) v = dist(rng);
        std::vector<kata::block_q8_K> dxq(d_nb);
        kata::quantize_row_q8_K(dxf.data(), dxq.data(), d_cols);
        std::vector<kata::block_q6_K> dw6_big(d_rows * d_nb);
        for (size_t i = 0; i < d_rows * d_nb; ++i) {
            dw6_big[i].d = 0x3800;
            for (size_t k = 0; k < 16; ++k) dw6_big[i].scales[k] = static_cast<int8_t>((int(i + k) % 15) - 7);
            for (size_t k = 0; k < 128; ++k) dw6_big[i].ql[k] = static_cast<uint8_t>((i * 5 + k) & 0xff);
            for (size_t k = 0; k < 64; ++k) dw6_big[i].qh[k] = static_cast<uint8_t>((i * 3 + k) & 0xff);
        }
        std::vector<float> w_big(d_rows), g_big(d_rows);
        cpu.gemv_q6_K_q8_K({d_rows, d_cols, w_big.data(), dw6_big.data(), dxq.data()});
        auto b_x = gpu->alloc_buffer(dxq.size() * sizeof(kata::block_q8_K));
        auto b_w = gpu->alloc_buffer(dw6_big.size() * sizeof(kata::block_q6_K));
        auto b_o = gpu->alloc_buffer(d_rows * sizeof(float));
        b_x.upload(dxq.data(), b_x.bytes());
        b_w.upload(dw6_big.data(), b_w.bytes());
        gpu->gemv_q6_K_q8_K({d_rows, d_cols, static_cast<float *>(b_o.data()), b_w.data(), b_x.data()});
        b_o.download(g_big.data(), d_rows * sizeof(float));
        for (size_t r = 0; r < d_rows; ++r) {
            EXPECT_NEAR(g_big[r], w_big[r], 1e-3f * std::max(1.0f, std::fabs(w_big[r])));
        }
    }
}

TEST(HipKernels, QuantizeQ8KMatchesCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t cols = 2048;
    const size_t nb = cols / kata::QK_K;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> x(cols);
    for (float & v : x) v = dist(rng);

    std::vector<kata::block_q8_K> want(nb), got(nb);
    cpu.quantize_q8_K(x.data(), want.data(), cols);

    auto dx = gpu->alloc_buffer(cols * sizeof(float));
    auto dq = gpu->alloc_buffer(nb * sizeof(kata::block_q8_K));
    dx.upload(x.data(), dx.bytes());
    gpu->quantize_q8_K(static_cast<const float *>(dx.data()), dq.data(), cols);
    gpu->synchronize();
    dq.download(got.data(), dq.bytes());

    for (size_t b = 0; b < nb; ++b) {
        EXPECT_NEAR(got[b].d, want[b].d, 1e-6f);
        for (int j = 0; j < 16; ++j) EXPECT_EQ(got[b].bsums[j], want[b].bsums[j]);
        for (int j = 0; j < kata::QK_K; ++j) EXPECT_EQ(got[b].qs[j], want[b].qs[j]);
    }
}

TEST(HipKernels, ShortconvStepAndAttnDecodeMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    std::mt19937 rng(555);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Shortconv step
    const size_t nc = 512, d_conv = 2;
    std::vector<float> b(nc), c(nc), x(nc), kern(nc * (d_conv + 1));
    std::vector<float> hist_cpu(d_conv * nc), hist_gpu(d_conv * nc);
    for (float & v : b) v = dist(rng);
    for (float & v : c) v = dist(rng);
    for (float & v : x) v = dist(rng);
    for (float & v : kern) v = dist(rng);
    for (size_t i = 0; i < hist_cpu.size(); ++i) hist_cpu[i] = hist_gpu[i] = dist(rng);

    std::vector<float> sc_want(nc), sc_got(nc);
    cpu.shortconv_step({b.data(), c.data(), x.data(), hist_cpu.data(), kern.data(), d_conv, nc, sc_want.data()});

    auto db = gpu->alloc_buffer(nc * sizeof(float));
    auto dc = gpu->alloc_buffer(nc * sizeof(float));
    auto dx = gpu->alloc_buffer(nc * sizeof(float));
    auto dhist = gpu->alloc_buffer(hist_gpu.size() * sizeof(float));
    auto dkern = gpu->alloc_buffer(kern.size() * sizeof(float));
    auto dsc_out = gpu->alloc_buffer(nc * sizeof(float));
    db.upload(b.data(), db.bytes());
    dc.upload(c.data(), dc.bytes());
    dx.upload(x.data(), dx.bytes());
    dhist.upload(hist_gpu.data(), dhist.bytes());
    dkern.upload(kern.data(), dkern.bytes());

    gpu->shortconv_step({static_cast<const float *>(db.data()), static_cast<const float *>(dc.data()),
                         static_cast<const float *>(dx.data()), static_cast<float *>(dhist.data()),
                         static_cast<const float *>(dkern.data()), d_conv, nc,
                         static_cast<float *>(dsc_out.data())});
    gpu->synchronize();
    dsc_out.download(sc_got.data(), dsc_out.bytes());
    for (size_t i = 0; i < nc; ++i) EXPECT_NEAR(sc_got[i], sc_want[i], 1e-5f);

    // 2. Write KV + Attention decode (GQA: 32 q heads, 8 kv heads, head_dim=64)
    const size_t n_heads = 32, n_kv_heads = 8, head_dim = 64, n_ctx = 32, n_kv = 12;
    const size_t kv_size = n_kv_heads * n_ctx * head_dim;
    std::vector<float> k_cpu(kv_size, 0.0f), v_cpu(kv_size, 0.0f);
    std::vector<float> q(n_heads * head_dim), out_want(n_heads * head_dim), out_got(n_heads * head_dim);
    for (float & v : q) v = dist(rng);

    auto dk = gpu->alloc_buffer(kv_size * sizeof(float));
    auto dv = gpu->alloc_buffer(kv_size * sizeof(float));
    auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
    auto dsk = gpu->alloc_buffer(n_kv_heads * head_dim * sizeof(float));
    auto dsv = gpu->alloc_buffer(n_kv_heads * head_dim * sizeof(float));
    auto dout = gpu->alloc_buffer(out_got.size() * sizeof(float));
    dk.zero();
    dv.zero();
    dq.upload(q.data(), dq.bytes());

    for (size_t pos = 0; pos < n_kv; ++pos) {
        std::vector<float> sk(n_kv_heads * head_dim), sv(n_kv_heads * head_dim);
        for (float & v : sk) v = dist(rng);
        for (float & v : sv) v = dist(rng);
        cpu.write_kv({k_cpu.data(), v_cpu.data(), pos, n_ctx, n_kv_heads, head_dim, sk.data(), sv.data()});
        dsk.upload(sk.data(), dsk.bytes());
        dsv.upload(sv.data(), dsv.bytes());
        gpu->write_kv({static_cast<float *>(dk.data()), static_cast<float *>(dv.data()),
                       pos, n_ctx, n_kv_heads, head_dim,
                       static_cast<const float *>(dsk.data()),
                       static_cast<const float *>(dsv.data())});
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    cpu.attn_decode({q.data(), k_cpu.data(), v_cpu.data(), n_kv, n_ctx, n_heads, n_kv_heads, head_dim, scale, out_want.data()});
    gpu->attn_decode({static_cast<const float *>(dq.data()),
                      static_cast<const float *>(dk.data()),
                      static_cast<const float *>(dv.data()),
                      n_kv, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                      static_cast<float *>(dout.data())});
    gpu->synchronize();
    dout.download(out_got.data(), dout.bytes());

    for (size_t i = 0; i < out_want.size(); ++i) {
        EXPECT_NEAR(out_got[i], out_want[i], 1e-5f);
    }
}

TEST(HipKernels, KvInt4DecodeAndPrefillMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const size_t n_heads = 32, n_kv_heads = 8, head_dim = 64, n_ctx = 32, m = 12;
    const size_t kv_stride = n_kv_heads * head_dim;
    std::vector<float> k_cpu(n_kv_heads * n_ctx * head_dim, 0.0f), v_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
    std::vector<float> q(m * n_heads * head_dim), sk(m * kv_stride), sv(m * kv_stride);
    for (float & v : q) v = dist(rng);
    for (float & v : sk) v = dist(rng);
    for (float & v : sv) v = dist(rng);

    auto dk = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 2));
    auto dv = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 2));
    auto dks = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 32) * sizeof(uint16_t));
    auto dvs = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 32) * sizeof(uint16_t));
    auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
    auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
    auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(q.size() * sizeof(float));
    dk.zero(); dv.zero(); dks.zero(); dvs.zero();
    dq.upload(q.data(), dq.bytes());
    dsk.upload(sk.data(), dsk.bytes());
    dsv.upload(sv.data(), dsv.bytes());

    for (size_t pos = 0; pos < m; ++pos) {
        cpu.write_kv({k_cpu.data(), v_cpu.data(), pos, n_ctx, n_kv_heads, head_dim,
                      sk.data() + pos * kv_stride, sv.data() + pos * kv_stride});
    }
    gpu->write_kv_batch({dk.data(), dv.data(), 0, m, n_ctx, n_kv_heads, head_dim,
                         static_cast<const float *>(dsk.data()),
                         static_cast<const float *>(dsv.data()),
                         kata::KvDtype::Int4, dks.data(), dvs.data()});

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    // Prefill check
    std::vector<float> out_prefill_got(q.size()), out_want(n_heads * head_dim);
    gpu->attn_prefill({static_cast<const float *>(dq.data()), dk.data(), dv.data(),
                       0, m, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                       static_cast<float *>(dout.data()),
                       kata::KvDtype::Int4, dks.data(), dvs.data()});
    gpu->synchronize();
    dout.download(out_prefill_got.data(), dout.bytes());
    cpu.attn_decode({q.data() + (m - 1) * n_heads * head_dim, k_cpu.data(), v_cpu.data(),
                     m, n_ctx, n_heads, n_kv_heads, head_dim, scale, out_want.data()});
    for (size_t i = 0; i < out_want.size(); ++i) {
        EXPECT_NEAR(out_prefill_got[(m - 1) * n_heads * head_dim + i], out_want[i], 0.15f);
    }

    // Decode check at pos = m (write 1 more token)
    std::vector<float> sk1(kv_stride), sv1(kv_stride), q1(n_heads * head_dim), out_dec_got(n_heads * head_dim);
    for (float & v : sk1) v = dist(rng);
    for (float & v : sv1) v = dist(rng);
    for (float & v : q1) v = dist(rng);
    cpu.write_kv({k_cpu.data(), v_cpu.data(), m, n_ctx, n_kv_heads, head_dim, sk1.data(), sv1.data()});
    dsk.upload(sk1.data(), kv_stride * sizeof(float));
    dsv.upload(sv1.data(), kv_stride * sizeof(float));
    dq.upload(q1.data(), q1.size() * sizeof(float));
    gpu->write_kv({dk.data(), dv.data(), m, n_ctx, n_kv_heads, head_dim,
                   static_cast<const float *>(dsk.data()),
                   static_cast<const float *>(dsv.data()),
                   nullptr, kata::KvDtype::Int4, dks.data(), dvs.data()});
    cpu.attn_decode({q1.data(), k_cpu.data(), v_cpu.data(), m + 1, n_ctx, n_heads, n_kv_heads, head_dim, scale, out_want.data()});
    gpu->attn_decode({static_cast<const float *>(dq.data()), dk.data(), dv.data(),
                      m + 1, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                      static_cast<float *>(dout.data()), nullptr,
                      kata::KvDtype::Int4, dks.data(), dvs.data()});
    gpu->synchronize();
    dout.download(out_dec_got.data(), out_dec_got.size() * sizeof(float));
    for (size_t i = 0; i < out_want.size(); ++i) {
        EXPECT_NEAR(out_dec_got[i], out_want[i], 0.15f);
    }
}

// Parity pin for the Qwen4-35B-A3B decode shape on the adaptive split-k
// attn_decode: head_dim=256, n_heads=16, n_kv_heads=2 (group=8), n_kv swept
// 1..150 so every split-count boundary of the non-graph path is crossed in
// all four KV dtypes, each against the CPU fp32 reference.
TEST(HipKernels, AttnDecodeQwen4ShapeParityAllKvDtypes) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t n_heads = 16, n_kv_heads = 2, head_dim = 256;
    const size_t n_ctx = 160, m = 150;
    const size_t kv_stride = n_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const kata::KvDtype dtypes[] = {kata::KvDtype::Fp32, kata::KvDtype::Fp16,
                                    kata::KvDtype::Int8, kata::KvDtype::Int4};
    for (const kata::KvDtype dt : dtypes) {
        std::mt19937 rng(20260);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        std::vector<float> k_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
        std::vector<float> v_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
        std::vector<float> sk(m * kv_stride), sv(m * kv_stride);
        for (float & v : sk) v = dist(rng);
        for (float & v : sv) v = dist(rng);
        for (size_t pos = 0; pos < m; ++pos) {
            cpu.write_kv({k_cpu.data(), v_cpu.data(), pos, n_ctx, n_kv_heads, head_dim,
                          sk.data() + pos * kv_stride, sv.data() + pos * kv_stride});
        }

        const bool quant = (dt == kata::KvDtype::Int8 || dt == kata::KvDtype::Int4);
        const size_t kv_bytes = dt == kata::KvDtype::Fp32 ? 4
                              : dt == kata::KvDtype::Fp16 ? 2
                              : dt == kata::KvDtype::Int8 ? 1 : 1;
        const size_t k_cache_bytes = n_kv_heads * n_ctx *
            (dt == kata::KvDtype::Int4 ? head_dim / 2 : head_dim * kv_bytes);
        auto dk = gpu->alloc_buffer(k_cache_bytes);
        auto dv = gpu->alloc_buffer(k_cache_bytes);
        auto dks = gpu->alloc_buffer(quant ? n_kv_heads * n_ctx * (head_dim / 32) * sizeof(uint16_t) : 1);
        auto dvs = gpu->alloc_buffer(quant ? n_kv_heads * n_ctx * (head_dim / 32) * sizeof(uint16_t) : 1);
        auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
        auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
        auto dq = gpu->alloc_buffer(n_heads * head_dim * sizeof(float));
        auto dout = gpu->alloc_buffer(n_heads * head_dim * sizeof(float));
        dk.zero(); dv.zero(); dks.zero(); dvs.zero();
        dsk.upload(sk.data(), dsk.bytes());
        dsv.upload(sv.data(), dsv.bytes());
        gpu->write_kv_batch({dk.data(), dv.data(), 0, m, n_ctx, n_kv_heads, head_dim,
                             static_cast<const float *>(dsk.data()),
                             static_cast<const float *>(dsv.data()),
                             dt, quant ? dks.data() : nullptr, quant ? dvs.data() : nullptr});

        const double tol = dt == kata::KvDtype::Fp32 ? 1e-4
                         : dt == kata::KvDtype::Fp16 ? 5e-3 : 0.15;
        std::vector<float> q(n_heads * head_dim), want(n_heads * head_dim), got(n_heads * head_dim);
        for (size_t n_kv = 1; n_kv <= m; ++n_kv) {
            for (float & v : q) v = dist(rng);
            dq.upload(q.data(), dq.bytes());
            cpu.attn_decode({q.data(), k_cpu.data(), v_cpu.data(), n_kv, n_ctx,
                             n_heads, n_kv_heads, head_dim, scale, want.data()});
            gpu->attn_decode({static_cast<const float *>(dq.data()),
                              static_cast<const float *>(dk.data()),
                              static_cast<const float *>(dv.data()),
                              n_kv, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                              static_cast<float *>(dout.data()), nullptr,
                              dt, quant ? static_cast<const void *>(dks.data()) : nullptr,
                              quant ? static_cast<const void *>(dvs.data()) : nullptr});
            gpu->synchronize();
            dout.download(got.data(), dout.bytes());
            for (size_t i = 0; i < want.size(); ++i) {
                ASSERT_NEAR(got[i], want[i], tol)
                    << "dtype=" << static_cast<int>(dt) << " n_kv=" << n_kv << " i=" << i;
            }
        }
    }
}

TEST(HipKernels, GemvF32AndMoeWeightedSumMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    std::mt19937 rng(888);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const size_t rows = 64, cols = 2048;
    std::vector<float> w(rows * cols), x(cols), want(rows), got(rows);
    for (float & v : w) v = dist(rng);
    for (float & v : x) v = dist(rng);

    cpu.gemv_f32({rows, cols, want.data(), w.data(), x.data()});

    auto dw = gpu->alloc_buffer(w.size() * sizeof(float));
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(rows * sizeof(float));
    dw.upload(w.data(), dw.bytes());
    dx.upload(x.data(), dx.bytes());
    gpu->gemv_f32({rows, cols, static_cast<float *>(dout.data()),
                   static_cast<const float *>(dw.data()),
                   static_cast<const float *>(dx.data())});
    gpu->synchronize();
    dout.download(got.data(), dout.bytes());
    for (size_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(got[r], want[r], 1e-4f * std::max(1.0f, std::fabs(want[r])));
    }

    // moe_weighted_sum (4 experts)
    const size_t count = 4;
    std::vector<std::vector<float>> srcs(count, std::vector<float>(cols));
    std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.1f};
    std::vector<kata::DeviceBuffer> dsrcs;
    std::vector<const float *> cpu_ptrs(count), gpu_ptrs(count);
    for (size_t i = 0; i < count; ++i) {
        for (float & v : srcs[i]) v = dist(rng);
        cpu_ptrs[i] = srcs[i].data();
        auto b = gpu->alloc_buffer(cols * sizeof(float));
        b.upload(srcs[i].data(), b.bytes());
        gpu_ptrs[i] = static_cast<const float *>(b.data());
        dsrcs.push_back(std::move(b));
    }

    std::vector<float> wsum_want(cols), wsum_got(cols);
    cpu.moe_weighted_sum({count, cols, cpu_ptrs.data(), weights.data(), wsum_want.data(), false});
    auto ddst = gpu->alloc_buffer(cols * sizeof(float));
    gpu->moe_weighted_sum({count, cols, gpu_ptrs.data(), weights.data(),
                           static_cast<float *>(ddst.data()), false});
    gpu->synchronize();
    ddst.download(wsum_got.data(), ddst.bytes());
    for (size_t c = 0; c < cols; ++c) {
        EXPECT_NEAR(wsum_got[c], wsum_want[c], 1e-5f);
    }
}

TEST(HipKernels, GemvF32MultiMatchesPerToken) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t rows = 4, tokens = 5;
    for (size_t cols : {size_t(2048), size_t(2051), size_t(317)}) {
        std::vector<float> w(rows * cols), x(tokens * cols);
        for (float & v : w) v = dist(rng);
        for (float & v : x) v = dist(rng);
        auto dw = gpu->alloc_buffer(w.size() * sizeof(float));
        auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
        auto dgot = gpu->alloc_buffer(tokens * rows * sizeof(float));
        auto dref = gpu->alloc_buffer(tokens * rows * sizeof(float));
        dw.upload(w.data(), dw.bytes());
        dx.upload(x.data(), dx.bytes());
        ASSERT_TRUE(gpu->gemv_f32_multi(tokens, rows, cols,
                                        static_cast<float *>(dgot.data()), rows,
                                        static_cast<const float *>(dw.data()),
                                        static_cast<const float *>(dx.data())));
        for (size_t t = 0; t < tokens; ++t) {
            gpu->gemv_f32({rows, cols,
                           static_cast<float *>(dref.data()) + t * rows,
                           static_cast<const float *>(dw.data()),
                           static_cast<const float *>(dx.data()) + t * cols});
        }
        gpu->synchronize();
        std::vector<float> got(tokens * rows), ref(tokens * rows);
        dgot.download(got.data(), dgot.bytes());
        dref.download(ref.data(), dref.bytes());
        EXPECT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)), 0)
            << "cols=" << cols;
    }
}

TEST(HipKernels, GemmQ4KAndQ6KTiled32MatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t m = 37, rows = 48, cols = 512;
    const size_t nb = cols / kata::QK_K;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<kata::block_q4_K> w4(rows * nb);
    std::vector<kata::block_q6_K> w6(rows * nb);
    std::fill(reinterpret_cast<uint8_t *>(w4.data()), reinterpret_cast<uint8_t *>(w4.data() + w4.size()), 0);
    std::fill(reinterpret_cast<uint8_t *>(w6.data()), reinterpret_cast<uint8_t *>(w6.data() + w6.size()), 0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            auto & b4 = w4[r * nb + b];
            b4.d = 0x3400; // 0.25
            b4.dmin = 0x3000; // 0.125
            for (int i = 0; i < 12; ++i) b4.scales[i] = static_cast<uint8_t>((r + b + i) % 60);
            for (int i = 0; i < 128; ++i) b4.qs[i] = static_cast<uint8_t>((r * 7 + b * 13 + i) & 0xff);

            auto & b6 = w6[r * nb + b];
            b6.d = 0x3400;
            for (int i = 0; i < 16; ++i) b6.scales[i] = static_cast<int8_t>(((r + b + i) % 20) - 10);
            for (int i = 0; i < 128; ++i) b6.ql[i] = static_cast<uint8_t>((r * 5 + b * 11 + i) & 0xff);
            for (int i = 0; i < 64; ++i) b6.qh[i] = static_cast<uint8_t>((r * 3 + i) & 0xff);
        }
    }

    std::vector<float> xf(m * cols);
    for (float & v : xf) v = dist(rng);
    std::vector<kata::block_q8_K> xq(m * nb);
    for (size_t t = 0; t < m; ++t) cpu.quantize_q8_K(xf.data() + t * cols, xq.data() + t * nb, cols);

    auto dw4 = gpu->alloc_buffer(w4.size() * sizeof(kata::block_q4_K));
    auto dw6 = gpu->alloc_buffer(w6.size() * sizeof(kata::block_q6_K));
    auto dxq = gpu->alloc_buffer(xq.size() * sizeof(kata::block_q8_K));
    auto dout = gpu->alloc_buffer(m * rows * sizeof(float));
    dw4.upload(w4.data(), dw4.bytes());
    dw6.upload(w6.data(), dw6.bytes());
    dxq.upload(xq.data(), dxq.bytes());

    std::vector<float> want(rows), got(m * rows);

    // q4_K tiled32
    gpu->gemm_q4_K_q8_K({m, rows, cols, static_cast<float *>(dout.data()), dw4.data(), dxq.data()});
    gpu->synchronize();
    dout.download(got.data(), dout.bytes());
    for (size_t t = 0; t < m; ++t) {
        cpu.gemv_q4_K_q8_K({rows, cols, want.data(), w4.data(), xq.data() + t * nb});
        for (size_t r = 0; r < rows; ++r) {
            EXPECT_NEAR(got[t * rows + r], want[r], 1e-3f * std::max(1.0f, std::fabs(want[r])));
        }
    }

    // q6_K tiled32
    gpu->gemm_q6_K_q8_K({m, rows, cols, static_cast<float *>(dout.data()), dw6.data(), dxq.data()});
    gpu->synchronize();
    dout.download(got.data(), dout.bytes());
    for (size_t t = 0; t < m; ++t) {
        cpu.gemv_q6_K_q8_K({rows, cols, want.data(), w6.data(), xq.data() + t * nb});
        for (size_t r = 0; r < rows; ++r) {
            EXPECT_NEAR(got[t * rows + r], want[r], 1e-3f * std::max(1.0f, std::fabs(want[r])));
        }
    }

    // q4_K and q6_K WMMA f32 against exact dequantized fp32 dot product
    auto dxf = gpu->alloc_buffer(xf.size() * sizeof(float));
    dxf.upload(xf.data(), dxf.bytes());
    std::vector<float> w_deq(cols);

    gpu->gemm_q4_K_f32({m, rows, cols, static_cast<float *>(dout.data()), dw4.data(), dxf.data()});
    gpu->synchronize();
    dout.download(got.data(), dout.bytes());
    for (size_t r = 0; r < rows; ++r) {
        kata::dequantize_row_q4_K(w4.data() + r * nb, w_deq.data(), cols);
        for (size_t t = 0; t < m; ++t) {
            float ref = 0.0f;
            for (size_t c = 0; c < cols; ++c) ref += w_deq[c] * xf[t * cols + c];
            EXPECT_NEAR(got[t * rows + r], ref, 2e-2f * std::max(1.0f, std::fabs(ref)) + 0.5f);
        }
    }

    gpu->gemm_q6_K_f32({m, rows, cols, static_cast<float *>(dout.data()), dw6.data(), dxf.data()});
    gpu->synchronize();
    dout.download(got.data(), dout.bytes());
    for (size_t r = 0; r < rows; ++r) {
        kata::dequantize_row_q6_K(w6.data() + r * nb, w_deq.data(), cols);
        for (size_t t = 0; t < m; ++t) {
            float ref = 0.0f;
            for (size_t c = 0; c < cols; ++c) ref += w_deq[c] * xf[t * cols + c];
            EXPECT_NEAR(got[t * rows + r], ref, 2e-2f * std::max(1.0f, std::fabs(ref)) + 0.5f);
        }
    }
}

TEST(HipKernels, RepackedGpuQ4KAndQ6KGemvAndGemmMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    if (!gpu->supports_repack()) GTEST_SKIP() << "GPU backend does not support repack";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t m = 64, rows = 64, cols = 1024;
    const size_t nb = cols / kata::QK_K;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> xf(m * cols);
    for (float & v : xf) v = dist(rng);
    std::vector<kata::block_q8_K> xq(m * nb);
    for (size_t t = 0; t < m; ++t) {
        kata::quantize_row_q8_K(xf.data() + t * cols, xq.data() + t * nb, cols);
    }

    std::vector<kata::block_q4_K> w4(rows * nb);
    std::vector<kata::block_q6_K> w6(rows * nb);
    for (size_t i = 0; i < rows * nb; ++i) {
        w4[i].d = 0x3800;     // 0.5
        w4[i].dmin = 0x3400;  // 0.25
        for (size_t k = 0; k < 12; ++k) w4[i].scales[k] = static_cast<uint8_t>((i + k) & 63);
        for (size_t k = 0; k < 128; ++k) w4[i].qs[k] = static_cast<uint8_t>((i * 7 + k) & 0xff);

        w6[i].d = 0x3800;
        for (size_t k = 0; k < 16; ++k) w6[i].scales[k] = static_cast<int8_t>((int(i + k) % 15) - 7);
        for (size_t k = 0; k < 128; ++k) w6[i].ql[k] = static_cast<uint8_t>((i * 5 + k) & 0xff);
        for (size_t k = 0; k < 64; ++k) w6[i].qh[k] = static_cast<uint8_t>((i * 3 + k) & 0xff);
    }

    auto dw4_raw = gpu->alloc_buffer(w4.size() * sizeof(kata::block_q4_K));
    auto dw6_raw = gpu->alloc_buffer(w6.size() * sizeof(kata::block_q6_K));
    auto dw4_rep = gpu->alloc_buffer(w4.size() * sizeof(kata::GpuQ4KBlock));
    auto dw6_rep = gpu->alloc_buffer(w6.size() * sizeof(kata::GpuQ6KBlock));
    dw4_raw.upload(w4.data(), dw4_raw.bytes());
    dw6_raw.upload(w6.data(), dw6_raw.bytes());
    gpu->repack_q4_K(dw4_raw.data(), dw4_rep.data(), w4.size());
    gpu->repack_q6_K(dw6_raw.data(), dw6_rep.data(), w6.size());
    gpu->synchronize();

    auto dxq = gpu->alloc_buffer(nb * sizeof(kata::block_q8_K));
    dxq.upload(xq.data(), dxq.bytes());
    auto do4 = gpu->alloc_buffer(rows * sizeof(float));
    auto do6 = gpu->alloc_buffer(rows * sizeof(float));

    std::vector<float> want(rows), got(rows);
    {
        float * out_p = static_cast<float *>(do4.data());
        const void * w_p = dw4_rep.data();
        const void * x_p = dxq.data();
        gpu->gemv_gpu_q4_K_ptrs({1, rows, cols, &out_p, &w_p, &x_p});
        gpu->synchronize();
        do4.download(got.data(), rows * sizeof(float));
        cpu.gemv_q4_K_q8_K({rows, cols, want.data(), w4.data(), xq.data()});
        for (size_t r = 0; r < rows; ++r) {
            EXPECT_NEAR(got[r], want[r], 5e-3f * std::max(1.0f, std::fabs(want[r])) + 0.05f);
        }
    }
    {
        float * out_p = static_cast<float *>(do6.data());
        const void * w_p = dw6_rep.data();
        const void * x_p = dxq.data();
        gpu->gemv_gpu_q6_K_ptrs({1, rows, cols, &out_p, &w_p, &x_p});
        gpu->synchronize();
        do6.download(got.data(), rows * sizeof(float));
        cpu.gemv_q6_K_q8_K({rows, cols, want.data(), w6.data(), xq.data()});
        for (size_t r = 0; r < rows; ++r) {
            EXPECT_NEAR(got[r], want[r], 5e-3f * std::max(1.0f, std::fabs(want[r])) + 0.05f);
        }
    }

    auto dxf = gpu->alloc_buffer(xf.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(m * rows * sizeof(float));
    dxf.upload(xf.data(), dxf.bytes());
    std::vector<float> got_m(m * rows), w_deq(cols);

    for (size_t mm : {size_t(16), m}) {
        gpu->gemm_gpu_q4_K_f32({mm, rows, cols, static_cast<float *>(dout.data()), dw4_rep.data(), dxf.data()});
        gpu->synchronize();
        dout.download(got_m.data(), mm * rows * sizeof(float));
        for (size_t r = 0; r < rows; ++r) {
            kata::dequantize_row_q4_K(w4.data() + r * nb, w_deq.data(), cols);
            for (size_t t = 0; t < mm; ++t) {
                float ref = 0.0f;
                for (size_t c = 0; c < cols; ++c) ref += w_deq[c] * xf[t * cols + c];
                EXPECT_NEAR(got_m[t * rows + r], ref, 2e-2f * std::max(1.0f, std::fabs(ref)) + 1.0f);
            }
        }

        gpu->gemm_gpu_q6_K_f32({mm, rows, cols, static_cast<float *>(dout.data()), dw6_rep.data(), dxf.data()});
        gpu->synchronize();
        dout.download(got_m.data(), mm * rows * sizeof(float));
        for (size_t r = 0; r < rows; ++r) {
            kata::dequantize_row_q6_K(w6.data() + r * nb, w_deq.data(), cols);
            for (size_t t = 0; t < mm; ++t) {
                float ref = 0.0f;
                for (size_t c = 0; c < cols; ++c) ref += w_deq[c] * xf[t * cols + c];
                EXPECT_NEAR(got_m[t * rows + r], ref, 2e-2f * std::max(1.0f, std::fabs(ref)) + 1.0f);
            }
        }
    }
}

TEST(HipKernels, TypedQuantDequantAndGemvMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    const size_t m = 32, rows = 8, cols = 512;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);

    std::vector<float> xf(m * cols);
    for (float & v : xf) v = fdist(rng);
    auto dxf = gpu->alloc_buffer(xf.size() * sizeof(float));
    dxf.upload(xf.data(), dxf.bytes());
    auto dout_v = gpu->alloc_buffer(rows * sizeof(float));
    auto dout_m = gpu->alloc_buffer(m * rows * sizeof(float));
    auto dscratch = gpu->alloc_buffer((rows * cols + m * cols) * sizeof(uint16_t));

    const uint32_t types[] = {30, 10, 16, 17, 18, 21, 22, 23, 29};
    for (uint32_t tp : types) {
        const size_t bs = kata::ggml_type_block_size(tp);
        const size_t ts = kata::ggml_type_size(tp);
        const size_t row_bytes = (cols / bs) * ts;
        std::vector<uint8_t> raw(rows * row_bytes);
        for (uint8_t & b : raw) b = static_cast<uint8_t>(bdist(rng));
        // Keep f16 scale headers finite and well-behaved (~0.25)
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < cols / bs; ++b) {
                uint8_t * blk = raw.data() + r * row_bytes + b * ts;
                if (tp == 30) {
                    blk[1] = static_cast<uint8_t>(0x3E + (b & 1)); // ~0.5..1.0 bf16
                } else if (tp == 10) {
                    blk[80] = 0x00; blk[81] = 0x34; blk[82] = 0x00; blk[83] = 0x30;
                } else if (tp == 29) {
                    // Valid f16 exponent in high nibbles of sc[0..3] (e.g. 0x3400)
                    blk[49] = (blk[49] & 0x0F) | 0x00;
                    blk[51] = (blk[51] & 0x0F) | 0x00;
                    blk[53] = (blk[53] & 0x0F) | 0x40;
                    blk[55] = (blk[55] & 0x0F) | 0x30;
                } else {
                    blk[0] = 0x00; blk[1] = 0x34; // f16 0.25
                }
            }
        }

        auto dw = gpu->alloc_buffer(raw.size());
        dw.upload(raw.data(), dw.bytes());

        std::vector<float> w_deq(cols);
        std::vector<float> got_v(rows), got_m(m * rows);

        gpu->gemv_typed(tp, {rows, cols, static_cast<float *>(dout_v.data()), dw.data(), dxf.data()});
        gpu->gemm_typed_f32(tp, {m, rows, cols, static_cast<float *>(dout_m.data()), dw.data(), dxf.data(), dscratch.data()});
        gpu->synchronize();
        dout_v.download(got_v.data(), rows * sizeof(float));
        dout_m.download(got_m.data(), m * rows * sizeof(float));

        for (size_t r = 0; r < rows; ++r) {
            kata::dequantize_row(tp, raw.data() + r * row_bytes, w_deq.data(), cols);
            float ref_v = 0.0f;
            for (size_t c = 0; c < cols; ++c) ref_v += w_deq[c] * xf[c];
            EXPECT_NEAR(got_v[r], ref_v, 1e-2f * std::max(1.0f, std::fabs(ref_v))) << "tp=" << tp << " r=" << r;

            for (size_t t = 0; t < m; ++t) {
                float ref_m = 0.0f;
                for (size_t c = 0; c < cols; ++c) ref_m += w_deq[c] * xf[t * cols + c];
                EXPECT_NEAR(got_m[t * rows + r], ref_m, 2e-2f * std::max(1.0f, std::fabs(ref_m)) + 0.1f)
                    << "tp=" << tp << " t=" << t << " r=" << r;
            }
        }
        if (tp == 23 || tp == 16 || tp == 21) {
            const size_t nb = cols / kata::QK_K;
            std::vector<kata::block_q8_K> xq(nb);
            kata::quantize_row_q8_K(xf.data(), xq.data(), cols);
            auto dxq = gpu->alloc_buffer(nb * sizeof(kata::block_q8_K));
            dxq.upload(xq.data(), dxq.bytes());
            auto dout_q = gpu->alloc_buffer(rows * sizeof(float));
            float * out_p[1] = {static_cast<float *>(dout_q.data())};
            const void * w_p[1] = {dw.data()};
            const void * x_p[1] = {dxq.data()};
            if (tp == 23) gpu->gemv_iq4_xs_q8_K_ptrs({1, rows, cols, out_p, w_p, x_p});
            else ASSERT_TRUE(gpu->gemv_typed_q8_K_ptrs(tp, {1, rows, cols, out_p, w_p, x_p})) << "tp=" << tp;
            gpu->synchronize();
            std::vector<float> got_q(rows);
            dout_q.download(got_q.data(), got_q.size() * sizeof(float));
            std::vector<float> wrow(cols);
            for (size_t r = 0; r < rows; ++r) {
                kata::dequantize_row(tp, raw.data() + r * row_bytes, wrow.data(), cols);
                double ref = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    const size_t bi = c / kata::QK_K;
                    const size_t ci = c % kata::QK_K;
                    ref += static_cast<double>(wrow[c]) *
                           static_cast<double>(xq[bi].d * static_cast<float>(xq[bi].qs[ci]));
                }
                EXPECT_NEAR(got_q[r], static_cast<float>(ref),
                            1e-3f * std::max(1.0f, std::fabs(static_cast<float>(ref))))
                    << "typed q8 row=" << r << " tp=" << tp;
            }
        }
    }
}

TEST(HipKernels, ChunkedGdnPrefillMatchesSerialRef) {
    // T2.3 regression pin: the chunked (UT-transform) GDN prefill path must
    // reproduce the serial gdn_step_ref recurrence exactly in structure. A
    // wrong T^-1, decay prefix, or chunk-entry state shows up immediately as
    // drifting outputs/state, even though every chunk looks locally plausible.
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    constexpr size_t m = 97;          // not a multiple of CHUNK=16 on purpose
    constexpr size_t n_k_heads = 4, n_v_heads = 8, head_dim = 128;
    constexpr float eps = 1e-6f;
    const size_t key_dim = n_k_heads * head_dim;
    const size_t conv_dim = 2 * key_dim + n_v_heads * head_dim;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::vector<float> qkv(m * conv_dim), z(m * n_v_heads * head_dim);
    for (float & v : qkv) v = nd(rng);
    for (float & v : z) v = nd(rng);
    std::vector<float> alpha(m * n_v_heads), beta(m * n_v_heads);
    for (float & v : alpha) v = uf(rng);
    for (float & v : beta) v = uf(rng);
    std::vector<float> dt_bias(n_v_heads), ssm_a(n_v_heads), ssm_norm(head_dim);
    for (float & v : dt_bias) v = uf(rng);
    for (float & v : ssm_a) v = -std::fabs(uf(rng)) - 0.01f;  // decay < 1
    for (float & v : ssm_norm) v = std::fabs(nd(rng)) + 0.1f;

    // CPU oracle: one gdn_step_ref per token, then the same gated RMS norm.
    std::vector<float> qkv_ref = qkv;
    std::vector<float> ref_state(n_v_heads * head_dim * head_dim, 0.0f);
    std::vector<float> want(m * n_v_heads * head_dim);
    std::vector<float> step_qkv(qkv_ref.begin(), qkv_ref.begin() + conv_dim);
    for (size_t t = 0; t < m; ++t) {
        std::copy(qkv_ref.begin() + t * conv_dim, qkv_ref.begin() + (t + 1) * conv_dim, step_qkv.begin());
        kata::gdn_step_ref(step_qkv.data(), alpha.data() + t * n_v_heads,
                           beta.data() + t * n_v_heads, dt_bias.data(), ssm_a.data(),
                           ref_state.data(), want.data() + t * n_v_heads * head_dim,
                           n_k_heads, n_v_heads, head_dim, eps);
        for (size_t vh = 0; vh < n_v_heads; ++vh) {
            float * o = want.data() + (t * n_v_heads + vh) * head_dim;
            const float * zr = z.data() + (t * n_v_heads + vh) * head_dim;
            double ss = 0.0;
            for (size_t d = 0; d < head_dim; ++d) ss += (double)o[d] * o[d];
            const float inv = 1.0f / std::sqrt((float)(ss / head_dim) + eps);
            for (size_t d = 0; d < head_dim; ++d) {
                const float g = zr[d] / (1.0f + std::exp(-zr[d]));
                o[d] = o[d] * inv * ssm_norm[d] * g;
            }
        }
    }

    auto dqkv = gpu->alloc_buffer(qkv.size() * sizeof(float));
    auto dalpha = gpu->alloc_buffer(alpha.size() * sizeof(float));
    auto dbeta = gpu->alloc_buffer(beta.size() * sizeof(float));
    auto ddtb = gpu->alloc_buffer(dt_bias.size() * sizeof(float));
    auto dssa = gpu->alloc_buffer(ssm_a.size() * sizeof(float));
    auto dz = gpu->alloc_buffer(z.size() * sizeof(float));
    auto dnorm = gpu->alloc_buffer(ssm_norm.size() * sizeof(float));
    auto dstate = gpu->alloc_buffer(ref_state.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(want.size() * sizeof(float));
    dqkv.upload(qkv.data(), qkv.size() * sizeof(float));
    dalpha.upload(alpha.data(), alpha.size() * sizeof(float));
    dbeta.upload(beta.data(), beta.size() * sizeof(float));
    ddtb.upload(dt_bias.data(), dt_bias.size() * sizeof(float));
    dssa.upload(ssm_a.data(), ssm_a.size() * sizeof(float));
    dz.upload(z.data(), z.size() * sizeof(float));
    dnorm.upload(ssm_norm.data(), ssm_norm.size() * sizeof(float));
    std::vector<float> zeros(ref_state.size(), 0.0f);
    for (const size_t tile : {8u, 16u, 32u}) {
        dstate.upload(zeros.data(), zeros.size() * sizeof(float));
        gpu->gdn_delta(static_cast<const float *>(dqkv.data()),
                       static_cast<const float *>(dalpha.data()),
                       static_cast<const float *>(dbeta.data()),
                       static_cast<const float *>(ddtb.data()),
                       static_cast<const float *>(dssa.data()),
                       static_cast<const float *>(dz.data()),
                       static_cast<const float *>(dnorm.data()),
                       static_cast<float *>(dstate.data()),
                       static_cast<float *>(dout.data()),
                       m, n_k_heads, n_v_heads, head_dim, eps, false, tile);
        gpu->synchronize();

        std::vector<float> got(want.size()), got_state(ref_state.size());
        dout.download(got.data(), got.size() * sizeof(float));
        dstate.download(got_state.data(), got_state.size() * sizeof(float));

        double max_out = 0.0, max_state = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_out = std::max(max_out, (double)std::fabs(got[i] - want[i]));
            EXPECT_NEAR(got[i], want[i], 2e-3f * std::max(1.0f, std::fabs(want[i])))
                << "tile=" << tile << " out idx " << i;
        }
        for (size_t i = 0; i < got_state.size(); ++i) {
            max_state = std::max(max_state, (double)std::fabs(got_state[i] - ref_state[i]));
            EXPECT_NEAR(got_state[i], ref_state[i], 2e-3f * std::max(1.0f, std::fabs(ref_state[i])))
                << "tile=" << tile << " state idx " << i;
        }
        if (tile == 32u) {
            RecordProperty("max_abs_out_diff_32", max_out);
            RecordProperty("max_abs_state_diff_32", max_state);
        } else {
            RecordProperty("max_abs_out_diff_8", max_out);
            RecordProperty("max_abs_state_diff_8", max_state);
        }
        if (::testing::Test::HasFailure()) return;
    }

    // Reusing shared expf(G) must leave recurrence output and state bitwise
    // identical to recomputing expf(s_g[c]) per head_dim column.
    std::vector<float> out_no_eg, state_no_eg, out_eg, state_eg;
    for (bool reuse_eg : {false, true}) {
        dstate.upload(zeros.data(), zeros.size() * sizeof(float));
        gpu->gdn_delta(static_cast<const float *>(dqkv.data()),
                       static_cast<const float *>(dalpha.data()),
                       static_cast<const float *>(dbeta.data()),
                       static_cast<const float *>(ddtb.data()),
                       static_cast<const float *>(dssa.data()),
                       static_cast<const float *>(dz.data()),
                       static_cast<const float *>(dnorm.data()),
                       static_cast<float *>(dstate.data()),
                       static_cast<float *>(dout.data()),
                       m, n_k_heads, n_v_heads, head_dim, eps, false, 32, reuse_eg);
        gpu->synchronize();
        if (!reuse_eg) {
            out_no_eg.resize(want.size());
            state_no_eg.resize(ref_state.size());
            dout.download(out_no_eg.data(), out_no_eg.size() * sizeof(float));
            dstate.download(state_no_eg.data(), state_no_eg.size() * sizeof(float));
        } else {
            out_eg.resize(want.size());
            state_eg.resize(ref_state.size());
            dout.download(out_eg.data(), out_eg.size() * sizeof(float));
            dstate.download(state_eg.data(), state_eg.size() * sizeof(float));
        }
    }
    size_t eg_diffs = 0;
    for (size_t i = 0; i < out_no_eg.size(); ++i)
        if (std::memcmp(&out_no_eg[i], &out_eg[i], sizeof(float)) != 0) ++eg_diffs;
    for (size_t i = 0; i < state_no_eg.size(); ++i)
        if (std::memcmp(&state_no_eg[i], &state_eg[i], sizeof(float)) != 0) ++eg_diffs;
    EXPECT_EQ(eg_diffs, 0u);
}

TEST(HipKernels, ChunkedGdnPackedStridesMatchDenseInputs) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr size_t m = 257, n_k_heads = 4, n_v_heads = 8, head_dim = 128;
    constexpr float eps = 1e-6f;
    const size_t conv_dim = 2 * n_k_heads * head_dim + n_v_heads * head_dim;
    const size_t inner = n_v_heads * head_dim;
    const size_t packed = conv_dim + inner;
    std::mt19937 rng(27182);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> qkv_packed(m * packed), ba_packed(m * 2 * n_v_heads);
    for (float & v : qkv_packed) v = dist(rng);
    for (float & v : ba_packed) v = dist(rng);
    std::vector<float> qkv_dense(m * conv_dim), alpha(m * n_v_heads), beta(m * n_v_heads);
    for (size_t t = 0; t < m; ++t) {
        std::memcpy(qkv_dense.data() + t * conv_dim, qkv_packed.data() + t * packed,
                    conv_dim * sizeof(float));
        std::memcpy(beta.data() + t * n_v_heads, ba_packed.data() + t * 2 * n_v_heads,
                    n_v_heads * sizeof(float));
        std::memcpy(alpha.data() + t * n_v_heads,
                    ba_packed.data() + t * 2 * n_v_heads + n_v_heads,
                    n_v_heads * sizeof(float));
    }
    std::vector<float> conv_w(conv_dim * 4), dt_bias(n_v_heads), ssm_a(n_v_heads),
        ssm_norm(head_dim), state0(n_v_heads * head_dim * head_dim);
    for (float & v : conv_w) v = dist(rng);
    for (float & v : dt_bias) v = dist(rng);
    for (float & v : ssm_a) v = -std::fabs(dist(rng)) - 0.01f;
    for (float & v : ssm_norm) v = std::fabs(dist(rng)) + 0.1f;
    for (float & v : state0) v = dist(rng);
    auto dqkv_dense = gpu->alloc_buffer(qkv_dense.size() * sizeof(float));
    auto dqkv_packed = gpu->alloc_buffer(qkv_packed.size() * sizeof(float));
    auto dalpha = gpu->alloc_buffer(alpha.size() * sizeof(float));
    auto dbeta = gpu->alloc_buffer(beta.size() * sizeof(float));
    auto dba_packed = gpu->alloc_buffer(ba_packed.size() * sizeof(float));
    auto dcw = gpu->alloc_buffer(conv_w.size() * sizeof(float));
    auto ddt = gpu->alloc_buffer(dt_bias.size() * sizeof(float));
    auto dssa = gpu->alloc_buffer(ssm_a.size() * sizeof(float));
    auto dnorm = gpu->alloc_buffer(ssm_norm.size() * sizeof(float));
    auto dstate0 = gpu->alloc_buffer(state0.size() * sizeof(float));
    auto dstate1 = gpu->alloc_buffer(state0.size() * sizeof(float));
    auto dout0 = gpu->alloc_buffer(m * inner * sizeof(float));
    auto dout1 = gpu->alloc_buffer(m * inner * sizeof(float));
    auto dconv0 = gpu->alloc_buffer(m * conv_dim * sizeof(float));
    auto dconv1 = gpu->alloc_buffer(m * conv_dim * sizeof(float));
    auto dhist0 = gpu->alloc_buffer(3 * conv_dim * sizeof(float));
    auto dhist1 = gpu->alloc_buffer(3 * conv_dim * sizeof(float));
    dqkv_dense.upload(qkv_dense.data(), dqkv_dense.bytes());
    dqkv_packed.upload(qkv_packed.data(), dqkv_packed.bytes());
    dalpha.upload(alpha.data(), dalpha.bytes());
    dbeta.upload(beta.data(), dbeta.bytes());
    dba_packed.upload(ba_packed.data(), dba_packed.bytes());
    dcw.upload(conv_w.data(), dcw.bytes());
    ddt.upload(dt_bias.data(), ddt.bytes());
    dssa.upload(ssm_a.data(), dssa.bytes());
    dnorm.upload(ssm_norm.data(), dnorm.bytes());
    dstate0.upload(state0.data(), dstate0.bytes());
    dstate1.upload(state0.data(), dstate1.bytes());
    std::vector<float> hist_init(3 * conv_dim);
    for (float & v : hist_init) v = dist(rng);
    dhist0.upload(hist_init.data(), dhist0.bytes());
    dhist1.upload(hist_init.data(), dhist1.bytes());
    auto run_packed = [&]() {
        gpu->gdn_conv_silu(static_cast<const float *>(dqkv_packed.data()),
                           static_cast<float *>(dhist1.data()),
                           static_cast<const float *>(dcw.data()),
                           static_cast<float *>(dconv1.data()), m, conv_dim, 3, packed);
        gpu->gdn_delta(static_cast<const float *>(dconv1.data()),
                       static_cast<const float *>(dba_packed.data()) + n_v_heads,
                       static_cast<const float *>(dba_packed.data()),
                       static_cast<const float *>(ddt.data()),
                       static_cast<const float *>(dssa.data()),
                       static_cast<const float *>(dqkv_packed.data()) + conv_dim,
                       static_cast<const float *>(dnorm.data()),
                       static_cast<float *>(dstate1.data()),
                       static_cast<float *>(dout1.data()),
                       m, n_k_heads, n_v_heads, head_dim, eps, true, 16, true,
                       packed, 2 * n_v_heads);
    };
    run_packed();
    gpu->synchronize();
    // Dense arm needs z as its own contiguous [m][inner] buffer.
    std::vector<float> z(m * inner);
    for (size_t t = 0; t < m; ++t)
        std::memcpy(z.data() + t * inner, qkv_packed.data() + t * packed + conv_dim,
                    inner * sizeof(float));
    auto dz_dense = gpu->alloc_buffer(z.size() * sizeof(float));
    dz_dense.upload(z.data(), dz_dense.bytes());
    gpu->gdn_conv_silu(static_cast<const float *>(dqkv_dense.data()),
                       static_cast<float *>(dhist0.data()),
                       static_cast<const float *>(dcw.data()),
                       static_cast<float *>(dconv0.data()), m, conv_dim, 3);
    gpu->gdn_delta(static_cast<const float *>(dconv0.data()),
                   static_cast<const float *>(dalpha.data()),
                   static_cast<const float *>(dbeta.data()),
                   static_cast<const float *>(ddt.data()),
                   static_cast<const float *>(dssa.data()),
                   static_cast<const float *>(dz_dense.data()),
                   static_cast<const float *>(dnorm.data()),
                   static_cast<float *>(dstate0.data()),
                   static_cast<float *>(dout0.data()),
                   m, n_k_heads, n_v_heads, head_dim, eps, true, 16, true, 0, 0);
    gpu->synchronize();
    std::vector<float> out0(m * inner), out1(m * inner), st0(state0.size()), st1(state0.size());
    std::vector<float> cv0(m * conv_dim), cv1(m * conv_dim), h0(3 * conv_dim), h1(3 * conv_dim);
    dout0.download(out0.data(), out0.size() * sizeof(float));
    dout1.download(out1.data(), out1.size() * sizeof(float));
    dstate0.download(st0.data(), st0.size() * sizeof(float));
    dstate1.download(st1.data(), st1.size() * sizeof(float));
    dconv0.download(cv0.data(), cv0.size() * sizeof(float));
    dconv1.download(cv1.data(), cv1.size() * sizeof(float));
    dhist0.download(h0.data(), h0.size() * sizeof(float));
    dhist1.download(h1.data(), h1.size() * sizeof(float));
    for (size_t i = 0; i < out0.size(); ++i)
        EXPECT_NEAR(out0[i], out1[i], 1e-6f * std::max(1.0f, std::fabs(out0[i]))) << "out " << i;
    for (size_t i = 0; i < st0.size(); ++i)
        EXPECT_NEAR(st0[i], st1[i], 1e-6f * std::max(1.0f, std::fabs(st0[i]))) << "state " << i;
    for (size_t i = 0; i < cv0.size(); ++i)
        EXPECT_NEAR(cv0[i], cv1[i], 1e-6f * std::max(1.0f, std::fabs(cv0[i]))) << "conv " << i;
    for (size_t i = 0; i < h0.size(); ++i)
        EXPECT_NEAR(h0[i], h1[i], 1e-6f * std::max(1.0f, std::fabs(h0[i]))) << "hist " << i;
}

TEST(HipKernels, ShortGdnPackedStridesMatchDenseInputs) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr size_t n_k_heads = 4, n_v_heads = 8, head_dim = 128;
    constexpr size_t d_conv = 3;
    constexpr float eps = 1e-6f;
    const size_t conv_dim = 2 * n_k_heads * head_dim + n_v_heads * head_dim;
    const size_t inner = n_v_heads * head_dim;
    const size_t packed = conv_dim + inner;
    std::mt19937 rng(1618);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> conv_w(conv_dim * (d_conv + 1)), dt_bias(n_v_heads),
        ssm_a(n_v_heads), ssm_norm(head_dim), history(3 * conv_dim);
    for (float & v : conv_w) v = dist(rng);
    for (float & v : dt_bias) v = dist(rng);
    for (float & v : ssm_a) v = -std::fabs(dist(rng)) - 0.01f;
    for (float & v : ssm_norm) v = std::fabs(dist(rng)) + 0.1f;
    for (float & v : history) v = dist(rng);
    auto dcw = gpu->alloc_buffer(conv_w.size() * sizeof(float));
    auto ddt = gpu->alloc_buffer(dt_bias.size() * sizeof(float));
    auto dssa = gpu->alloc_buffer(ssm_a.size() * sizeof(float));
    auto dnorm = gpu->alloc_buffer(ssm_norm.size() * sizeof(float));
    dcw.upload(conv_w.data(), dcw.bytes());
    ddt.upload(dt_bias.data(), ddt.bytes());
    dssa.upload(ssm_a.data(), dssa.bytes());
    dnorm.upload(ssm_norm.data(), dnorm.bytes());
    for (size_t m : {size_t{1}, size_t{2}, size_t{3}}) {
        std::vector<float> qkv_packed(m * packed), ba_packed(m * 2 * n_v_heads);
        for (float & v : qkv_packed) v = dist(rng);
        for (float & v : ba_packed) v = dist(rng);
        std::vector<float> qkv_dense(m * conv_dim), alpha(m * n_v_heads), beta(m * n_v_heads),
            z(m * inner);
        for (size_t t = 0; t < m; ++t) {
            std::memcpy(qkv_dense.data() + t * conv_dim, qkv_packed.data() + t * packed,
                        conv_dim * sizeof(float));
            std::memcpy(z.data() + t * inner, qkv_packed.data() + t * packed + conv_dim,
                        inner * sizeof(float));
            std::memcpy(beta.data() + t * n_v_heads, ba_packed.data() + t * 2 * n_v_heads,
                        n_v_heads * sizeof(float));
            std::memcpy(alpha.data() + t * n_v_heads,
                        ba_packed.data() + t * 2 * n_v_heads + n_v_heads,
                        n_v_heads * sizeof(float));
        }
        std::vector<float> state0(n_v_heads * head_dim * head_dim);
        for (float & v : state0) v = dist(rng);
        auto dqkv_dense = gpu->alloc_buffer(qkv_dense.size() * sizeof(float));
        auto dqkv_packed = gpu->alloc_buffer(qkv_packed.size() * sizeof(float));
        auto dalpha = gpu->alloc_buffer(alpha.size() * sizeof(float));
        auto dbeta = gpu->alloc_buffer(beta.size() * sizeof(float));
        auto dba_packed = gpu->alloc_buffer(ba_packed.size() * sizeof(float));
        auto dz_dense = gpu->alloc_buffer(z.size() * sizeof(float));
        auto dstate0 = gpu->alloc_buffer(state0.size() * sizeof(float));
        auto dstate1 = gpu->alloc_buffer(state0.size() * sizeof(float));
        auto dout0 = gpu->alloc_buffer(m * inner * sizeof(float));
        auto dout1 = gpu->alloc_buffer(m * inner * sizeof(float));
        auto dconv0 = gpu->alloc_buffer(m * conv_dim * sizeof(float));
        auto dconv1 = gpu->alloc_buffer(m * conv_dim * sizeof(float));
        auto dhist0 = gpu->alloc_buffer(3 * conv_dim * sizeof(float));
        auto dhist1 = gpu->alloc_buffer(3 * conv_dim * sizeof(float));
        dqkv_dense.upload(qkv_dense.data(), dqkv_dense.bytes());
        dqkv_packed.upload(qkv_packed.data(), dqkv_packed.bytes());
        dalpha.upload(alpha.data(), dalpha.bytes());
        dbeta.upload(beta.data(), dbeta.bytes());
        dba_packed.upload(ba_packed.data(), dba_packed.bytes());
        dz_dense.upload(z.data(), dz_dense.bytes());
        dstate0.upload(state0.data(), dstate0.bytes());
        dstate1.upload(state0.data(), dstate1.bytes());
        dhist0.upload(history.data(), dhist0.bytes());
        dhist1.upload(history.data(), dhist1.bytes());
        gpu->gdn_conv_silu(static_cast<const float *>(dqkv_packed.data()),
                           static_cast<float *>(dhist1.data()),
                           static_cast<const float *>(dcw.data()),
                           static_cast<float *>(dconv1.data()), m, conv_dim, d_conv, packed);
        gpu->gdn_delta(static_cast<const float *>(dconv1.data()),
                       static_cast<const float *>(dba_packed.data()) + n_v_heads,
                       static_cast<const float *>(dba_packed.data()),
                       static_cast<const float *>(ddt.data()),
                       static_cast<const float *>(dssa.data()),
                       static_cast<const float *>(dqkv_packed.data()) + conv_dim,
                       static_cast<const float *>(dnorm.data()),
                       static_cast<float *>(dstate1.data()),
                       static_cast<float *>(dout1.data()),
                       m, n_k_heads, n_v_heads, head_dim, eps, true, 16, true,
                       packed, 2 * n_v_heads);
        gpu->gdn_conv_silu(static_cast<const float *>(dqkv_dense.data()),
                           static_cast<float *>(dhist0.data()),
                           static_cast<const float *>(dcw.data()),
                           static_cast<float *>(dconv0.data()), m, conv_dim, d_conv);
        gpu->gdn_delta(static_cast<const float *>(dconv0.data()),
                       static_cast<const float *>(dalpha.data()),
                       static_cast<const float *>(dbeta.data()),
                       static_cast<const float *>(ddt.data()),
                       static_cast<const float *>(dssa.data()),
                       static_cast<const float *>(dz_dense.data()),
                       static_cast<const float *>(dnorm.data()),
                       static_cast<float *>(dstate0.data()),
                       static_cast<float *>(dout0.data()),
                       m, n_k_heads, n_v_heads, head_dim, eps, true, 16, true);
        gpu->synchronize();
        std::vector<float> out0(m * inner), out1(m * inner), st0(state0.size()),
            st1(state0.size()), cv0(m * conv_dim), cv1(m * conv_dim), h0(3 * conv_dim),
            h1(3 * conv_dim);
        dout0.download(out0.data(), out0.size() * sizeof(float));
        dout1.download(out1.data(), out1.size() * sizeof(float));
        dstate0.download(st0.data(), st0.size() * sizeof(float));
        dstate1.download(st1.data(), st1.size() * sizeof(float));
        dconv0.download(cv0.data(), cv0.size() * sizeof(float));
        dconv1.download(cv1.data(), cv1.size() * sizeof(float));
        dhist0.download(h0.data(), h0.size() * sizeof(float));
        dhist1.download(h1.data(), h1.size() * sizeof(float));
        for (size_t i = 0; i < out0.size(); ++i)
            EXPECT_NEAR(out0[i], out1[i], 1e-6f * std::max(1.0f, std::fabs(out0[i])))
                << "m=" << m << " out " << i;
        for (size_t i = 0; i < st0.size(); ++i)
            EXPECT_NEAR(st0[i], st1[i], 1e-6f * std::max(1.0f, std::fabs(st0[i])))
                << "m=" << m << " state " << i;
        for (size_t i = 0; i < cv0.size(); ++i)
            EXPECT_NEAR(cv0[i], cv1[i], 1e-6f * std::max(1.0f, std::fabs(cv0[i])))
                << "m=" << m << " conv " << i;
        for (size_t i = 0; i < h0.size(); ++i)
            EXPECT_NEAR(h0[i], h1[i], 1e-6f * std::max(1.0f, std::fabs(h0[i])))
                << "m=" << m << " hist " << i;
        if (::testing::Test::HasFailure()) return;
    }
}

TEST(HipKernels, GdnConvTiledMatchesSequentialReference) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr size_t conv_dim = 300, d_conv = 3, kw = d_conv + 1;
    std::vector<float> qkv_base(conv_dim * 300), hist_base(3 * conv_dim), w(conv_dim * kw);
    for (size_t i = 0; i < qkv_base.size(); ++i)
        qkv_base[i] = 0.01f * static_cast<float>(static_cast<int>(i * 7 % 37) - 18);
    for (size_t i = 0; i < hist_base.size(); ++i)
        hist_base[i] = 0.02f * static_cast<float>(static_cast<int>(i * 5 % 23) - 11);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.03f * static_cast<float>(static_cast<int>(i * 11 % 19) - 9);
    for (const size_t m : {size_t{2}, size_t{130}, size_t{257}}) {
        std::vector<float> qkv(qkv_base.begin(), qkv_base.begin() + m * conv_dim);
        std::vector<float> want_out(m * conv_dim), want_hist = hist_base;
        std::vector<float> h = hist_base;
        for (size_t tok = 0; tok < m; ++tok) {
            for (size_t c = 0; c < conv_dim; ++c) {
                const float x = qkv[tok * conv_dim + c];
                const float * wc = w.data() + c * kw;
                float sum = wc[3] * x + wc[0] * h[c] + wc[1] * h[conv_dim + c] +
                            wc[2] * h[2 * conv_dim + c];
                h[c] = h[conv_dim + c];
                h[conv_dim + c] = h[2 * conv_dim + c];
                h[2 * conv_dim + c] = x;
                want_out[tok * conv_dim + c] = sum / (1.0f + std::exp(-sum));
            }
        }
        want_hist = h;
        auto dqkv = gpu->alloc_buffer(qkv.size() * sizeof(float));
        auto dhist = gpu->alloc_buffer(hist_base.size() * sizeof(float));
        auto dw = gpu->alloc_buffer(w.size() * sizeof(float));
        auto dout = gpu->alloc_buffer(qkv.size() * sizeof(float));
        dqkv.upload(qkv.data(), dqkv.bytes());
        dhist.upload(hist_base.data(), dhist.bytes());
        dw.upload(w.data(), dw.bytes());
        gpu->gdn_conv_silu(static_cast<const float *>(dqkv.data()),
                           static_cast<float *>(dhist.data()),
                           static_cast<const float *>(dw.data()),
                           static_cast<float *>(dout.data()), m, conv_dim, d_conv);
        gpu->synchronize();
        std::vector<float> got(dqkv.bytes() / sizeof(float));
        std::vector<float> got_hist(dhist.bytes() / sizeof(float));
        dout.download(got.data(), got.size() * sizeof(float));
        dhist.download(got_hist.data(), got_hist.size() * sizeof(float));
        for (size_t i = 0; i < want_out.size(); ++i)
            EXPECT_NEAR(got[i], want_out[i], 1e-5f * std::max(1.0f, std::fabs(want_out[i])))
                << "m=" << m << " out idx=" << i;
        for (size_t i = 0; i < want_hist.size(); ++i)
            EXPECT_NEAR(got_hist[i], want_hist[i], 1e-5f * std::max(1.0f, std::fabs(want_hist[i])))
                << "m=" << m << " hist idx=" << i;
    }
}

// Closes the small-rows occupancy bug in gemv_q8_0_f32: (rows+7)/8 blocks with
// 8 waves each left 33-64 blocks on 84 CUs for hc_down 260x8192 / shexp
// 512x2048, and the scalar qs loads were replaced by 4-byte memcpy loads +
// float4 x loads. Regression-pins both launch shapes (rows<=512&&nb>=64 ->
// rows1 kernel; rows>512 -> 2-rows-per-wave kernel) against the CPU oracle.
TEST(HipKernels, GemvQ8_0SmallAndLargeRowShapesMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const struct { size_t rows, cols; } shapes[] = {
        {260, 8192},   // hc_down: small rows, wide cols (rows1 kernel, nb=256)
        {64, 2048},    // ssm_beta: tiny rows (rows1 kernel)
        {1024, 2048},  // large rows (4-rows-per-block kernel)
    };
    for (const auto & sh : shapes) {
        const size_t nb = sh.cols / 32;
        std::vector<kata::block_q8_0> w(sh.rows * nb);
        std::vector<float> wf(sh.rows * sh.cols);
        for (size_t r = 0; r < sh.rows; ++r) {
            std::vector<float> row(sh.cols);
            for (float & v : row) v = fdist(rng);
            kata::quantize_row_q8_0(row.data(), w.data() + r * nb, sh.cols);
            kata::dequantize_row_q8_0(w.data() + r * nb, wf.data() + r * sh.cols, sh.cols);
        }
        std::vector<float> xf(sh.cols);
        for (float & v : xf) v = fdist(rng);

        std::vector<float> want(sh.rows), got(sh.rows);
        kata::gemv_q8_0_f32_ref(sh.rows, sh.cols, want.data(), w.data(), xf.data());

        auto dw = gpu->alloc_buffer(w.size() * sizeof(kata::block_q8_0));
        dw.upload(w.data(), dw.bytes());
        auto dx = gpu->alloc_buffer(xf.size() * sizeof(float));
        dx.upload(xf.data(), dx.bytes());
        auto dout = gpu->alloc_buffer(sh.rows * sizeof(float));
        gpu->gemv_typed(8, {sh.rows, sh.cols, static_cast<float *>(dout.data()), dw.data(), dx.data()});
        gpu->synchronize();
        dout.download(got.data(), sh.rows * sizeof(float));

        for (size_t r = 0; r < sh.rows; ++r) {
            EXPECT_NEAR(got[r], want[r], 1e-2f * std::max(1.0f, std::fabs(want[r])))
                << "rows=" << sh.rows << " cols=" << sh.cols << " r=" << r;
        }
    }
}

// RmsNormArgs::w_stride: one grouped launch over [streams, cols] x with a
// per-row gamma must match streams separate rms_norm calls (what gpu_hc_mix
// used to do with HC_STREAMS launches per token).
TEST(HipKernels, RmsNormGroupedWStrideMatchesPerRowCalls) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t streams = 4, cols = 512, rows = streams;
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> x(rows * cols), w(rows * cols);
    for (float & v : x) v = fdist(rng);
    for (float & v : w) v = fdist(rng);

    std::vector<float> want(rows * cols);
    for (size_t h = 0; h < streams; ++h) {
        cpu.rms_norm({x.data() + h * cols, w.data() + h * cols, want.data() + h * cols,
                      1, cols, 1e-5f});
    }

    std::vector<float> got(rows * cols);
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    dx.upload(x.data(), dx.bytes());
    auto dw = gpu->alloc_buffer(w.size() * sizeof(float));
    dw.upload(w.data(), dw.bytes());
    auto dout = gpu->alloc_buffer(got.size() * sizeof(float));
    gpu->rms_norm({static_cast<const float *>(dx.data()), static_cast<const float *>(dw.data()),
                   static_cast<float *>(dout.data()), rows, cols, 1e-5f, cols});
    gpu->synchronize();
    dout.download(got.data(), got.size() * sizeof(float));

    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], 1e-4f * std::max(1.0f, std::fabs(want[i]))) << "idx " << i;
    }
}

// One parity test for all five fused decode ops (Qwen4-35B-A3B shapes): each
// fused call must match its unfused GPU sequence, which is exactly what the
// lead wires into src/model.cpp — so the comparison arms run the same backend
// methods the old code path used, not CPU approximations.
TEST(HipKernels, FusedDecodeOpsMatchUnfusedSequences) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    std::mt19937 rng(4321);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    auto randv = [&](std::vector<float> & v) { for (float & x : v) x = fdist(rng); };
    auto dvec = [&](const std::vector<float> & v) {
        auto buf = gpu->alloc_buffer(v.size() * sizeof(float));
        buf.upload(v.data(), buf.bytes());
        return buf;
    };
    // q8_0 weights + their exact dequantisation (the floats the GEMV sees).
    auto dq8 = [&](size_t rows, size_t cols, std::vector<float> & wf) {
        const size_t nb = cols / 32;
        std::vector<kata::block_q8_0> w(rows * nb);
        wf.resize(rows * cols);
        for (size_t r = 0; r < rows; ++r) {
            std::vector<float> row(cols);
            randv(row);
            kata::quantize_row_q8_0(row.data(), w.data() + r * nb, cols);
            kata::dequantize_row_q8_0(w.data() + r * nb, wf.data() + r * cols, cols);
        }
        auto buf = gpu->alloc_buffer(w.size() * sizeof(kata::block_q8_0));
        buf.upload(w.data(), buf.bytes());
        return buf;
    };
    auto expect_near = [&](const std::vector<float> & got, const std::vector<float> & want,
                           float tol, const char * what) {
        ASSERT_EQ(got.size(), want.size()) << what;
        for (size_t i = 0; i < got.size(); ++i) {
            EXPECT_NEAR(got[i], want[i], tol * std::max(1.0f, std::fabs(want[i])))
                << what << " idx " << i;
        }
    };

    // 1. hc_down_silu_q8_0: [8192, 256] GEMV + silu*scale on first 2048 rows.
    {
        const size_t n_down = 8192, n_silu = 2048, cols = 256;
        std::vector<float> wf, xf(cols);
        auto dw = dq8(n_down, cols, wf);
        randv(xf);
        auto dx = dvec(xf);
        auto dref = gpu->alloc_buffer(n_down * sizeof(float));
        auto dfus = gpu->alloc_buffer(n_down * sizeof(float));

        gpu->gemv_typed(8, {n_down, cols, static_cast<float *>(dref.data()), dw.data(), dx.data()});
        gpu->hc_silu_scale(static_cast<float *>(dref.data()), n_silu, 0.7f);
        gpu->hc_down_silu_q8_0(n_down, n_silu, cols, static_cast<float *>(dfus.data()),
                               dw.data(), static_cast<const float *>(dx.data()), 0.7f);
        gpu->synchronize();

        std::vector<float> got(n_down), want(n_down);
        dref.download(want.data(), want.size() * sizeof(float));
        dfus.download(got.data(), got.size() * sizeof(float));
        expect_near(got, want, 1e-5f, "hc_down_silu");
    }

    // 2. hc_up_gate_mix_q8_0: w_up [8192, 256] (nb == 8, the register-reuse path)
    //    vs gemv + hc_gate_mix.
    {
        const size_t n_embd = 2048, n_streams = 4, cols = 256;
        std::vector<float> wf, lo(cols), xn(n_streams * n_embd);
        auto dw = dq8(n_streams * n_embd, cols, wf);
        randv(lo);
        randv(xn);
        auto dlo = dvec(lo);
        auto dxn = dvec(xn);
        auto dgate = gpu->alloc_buffer(n_streams * n_embd * sizeof(float));
        auto dref = gpu->alloc_buffer(n_embd * sizeof(float));
        auto dfus = gpu->alloc_buffer(n_embd * sizeof(float));

        gpu->gemv_typed(8, {n_streams * n_embd, cols,
                            static_cast<float *>(dgate.data()), dw.data(), dlo.data()});
        gpu->hc_gate_mix(static_cast<const float *>(dxn.data()),
                         static_cast<const float *>(dgate.data()),
                         static_cast<float *>(dref.data()), n_embd, n_streams, 1.3f);
        gpu->hc_up_gate_mix_q8_0(n_embd, n_streams, cols, dw.data(),
                                 static_cast<const float *>(dlo.data()),
                                 static_cast<const float *>(dxn.data()),
                                 static_cast<float *>(dfus.data()), 1.3f);
        gpu->synchronize();

        std::vector<float> got(n_embd), want(n_embd);
        dref.download(want.data(), want.size() * sizeof(float));
        dfus.download(got.data(), got.size() * sizeof(float));
        expect_near(got, want, 1e-5f, "hc_up_gate_mix");
    }

    // 3. gdn_decode_step: conv+silu+l2 (fused) + delta + gated norm vs the
    //    4-launch sequence. 16 k-heads / 32 v-heads / head_dim 128 / d_conv 3.
    {
        const size_t n_k_heads = 16, n_v_heads = 32, head_dim = 128, d_conv = 3;
        const size_t conv_dim = 2 * n_k_heads * head_dim + n_v_heads * head_dim;
        const float eps = 1e-6f;
        std::vector<float> qkv(conv_dim), hist(3 * conv_dim, 0.0f), conv_w(conv_dim * 4),
            alpha(n_v_heads), beta(n_v_heads), dt_bias(n_v_heads), ssm_a(n_v_heads),
            z(n_v_heads * head_dim), ssm_norm(head_dim);
        randv(qkv);
        randv(hist);
        randv(conv_w);
        randv(alpha);
        randv(beta);
        randv(dt_bias);
        randv(ssm_a);
        randv(z);
        randv(ssm_norm);
        const size_t state_n = n_v_heads * head_dim * head_dim;
        std::vector<float> state0(state_n);
        randv(state0);

        // Two identical device snapshots (both paths mutate hist/state).
        auto mk = [&]() {
            return std::make_tuple(dvec(qkv), dvec(hist), dvec(conv_w), dvec(alpha), dvec(beta),
                                   dvec(dt_bias), dvec(ssm_a), dvec(z), dvec(ssm_norm),
                                   dvec(state0));
        };
        auto [rqkv, rhist, rcw, ral, rbe, rdt, ra, rz, rn, rst] = mk();
        auto [fqkv, fhist, fcw, fal, fbe, fdt, fa, fz, fn, fst] = mk();
        auto rqconv = gpu->alloc_buffer(conv_dim * sizeof(float));
        auto rfqconv = gpu->alloc_buffer(conv_dim * sizeof(float));
        auto rout = gpu->alloc_buffer(n_v_heads * head_dim * sizeof(float));
        auto fout = gpu->alloc_buffer(n_v_heads * head_dim * sizeof(float));

        gpu->gdn_conv_silu(static_cast<const float *>(rqkv.data()),
                           static_cast<float *>(rhist.data()),
                           static_cast<const float *>(rcw.data()),
                           static_cast<float *>(rqconv.data()), 1, conv_dim, d_conv);
        gpu->gdn_delta(static_cast<const float *>(rqconv.data()),
                       static_cast<const float *>(ral.data()),
                       static_cast<const float *>(rbe.data()),
                       static_cast<const float *>(rdt.data()),
                       static_cast<const float *>(ra.data()),
                       static_cast<const float *>(rz.data()),
                       static_cast<const float *>(rn.data()),
                       static_cast<float *>(rst.data()), static_cast<float *>(rout.data()),
                       1, n_k_heads, n_v_heads, head_dim, eps, false);
        gpu->gdn_decode_step(static_cast<const float *>(fqkv.data()),
                             static_cast<float *>(fhist.data()),
                             static_cast<const float *>(fcw.data()),
                             static_cast<float *>(rfqconv.data()),
                             static_cast<const float *>(fal.data()),
                             static_cast<const float *>(fbe.data()),
                             static_cast<const float *>(fdt.data()),
                             static_cast<const float *>(fa.data()),
                             static_cast<const float *>(fz.data()),
                             static_cast<const float *>(fn.data()),
                             static_cast<float *>(fst.data()), static_cast<float *>(fout.data()),
                             n_k_heads, n_v_heads, head_dim, d_conv, eps, false);
        gpu->synchronize();

        std::vector<float> qc(rqconv.bytes() / sizeof(float)), fc(rqconv.bytes() / sizeof(float));
        rqconv.download(qc.data(), qc.size() * sizeof(float));
        rfqconv.download(fc.data(), fc.size() * sizeof(float));
        expect_near(fc, qc, 1e-5f, "gdn qkv_conv");
        std::vector<float> go(rout.bytes() / sizeof(float)), fo(rout.bytes() / sizeof(float));
        rout.download(go.data(), go.size() * sizeof(float));
        fout.download(fo.data(), fo.size() * sizeof(float));
        expect_near(fo, go, 1e-4f, "gdn out");
        std::vector<float> gs(rst.bytes() / sizeof(float)), fs(rst.bytes() / sizeof(float));
        rst.download(gs.data(), gs.size() * sizeof(float));
        fst.download(fs.data(), fs.size() * sizeof(float));
        expect_near(fs, gs, 1e-4f, "gdn state");
        std::vector<float> gh(rhist.bytes() / sizeof(float)), fh(rhist.bytes() / sizeof(float));
        rhist.download(gh.data(), gh.size() * sizeof(float));
        fhist.download(fh.data(), fh.size() * sizeof(float));
        expect_near(fh, gh, 1e-5f, "gdn conv_hist");
    }

    // 4. shexp_down_add_q8_0: [2048, 512] GEMV + sigmoid(d_logit) + residual add
    //    vs gemv into a scratch + add_sigmoid_scaled.
    {
        const size_t rows = 2048, cols = 512;
        std::vector<float> wf, xf(cols), dst0(rows);
        auto dw = dq8(rows, cols, wf);
        randv(xf);
        randv(dst0);
        auto dx = dvec(xf);
        std::vector<float> logit = {0.37f};
        auto dlogit = dvec(logit);
        auto dshexp = gpu->alloc_buffer(rows * sizeof(float));
        auto rdst = dvec(dst0);
        auto fdst = dvec(dst0);

        gpu->gemv_typed(8, {rows, cols, static_cast<float *>(dshexp.data()), dw.data(), dx.data()});
        gpu->add_sigmoid_scaled(static_cast<float *>(rdst.data()),
                                static_cast<const float *>(dshexp.data()),
                                static_cast<const float *>(dlogit.data()), rows);
        gpu->shexp_down_add_q8_0(rows, cols, static_cast<float *>(fdst.data()), dw.data(),
                                 static_cast<const float *>(dx.data()),
                                 static_cast<const float *>(dlogit.data()));
        gpu->synchronize();

        std::vector<float> got(rows), want(rows);
        rdst.download(want.data(), want.size() * sizeof(float));
        fdst.download(got.data(), got.size() * sizeof(float));
        expect_near(got, want, 1e-5f, "shexp_down_add");
    }

    // 5. attn_qkv_prep_decode: [2*16+2*2 heads | head_dim 256 | rotary 64 | pos 17]
    //    vs split + 2x rms_norm_heads + 2x rope_partial_neox.
    {
        const size_t n_head = 16, n_head_kv = 2, head_dim = 256, rotary_dim = 64, pos = 17;
        const float theta_base = 10000.0f, eps = 1e-5f;
        const size_t dqkv_n = (2 * n_head + 2 * n_head_kv) * head_dim;
        std::vector<float> dqkv(dqkv_n), q_norm(head_dim), k_norm(head_dim);
        randv(dqkv);
        randv(q_norm);
        randv(k_norm);

        // dk region aliases the dqkv buffer in the real decode path, so each
        // arm gets its own copy of the full packed row.
        auto [rdqkv, rdq, rdg, rqn, rkn] =
            std::make_tuple(dvec(dqkv), gpu->alloc_buffer(n_head * head_dim * sizeof(float)),
                            gpu->alloc_buffer(n_head * head_dim * sizeof(float)), dvec(q_norm),
                            dvec(k_norm));
        auto [fdqkv, fdq, fdg, fqn, fkn] =
            std::make_tuple(dvec(dqkv), gpu->alloc_buffer(n_head * head_dim * sizeof(float)),
                            gpu->alloc_buffer(n_head * head_dim * sizeof(float)), dvec(q_norm),
                            dvec(k_norm));
        float * rdk = static_cast<float *>(rdqkv.data()) + 2 * n_head * head_dim;
        float * fdk = static_cast<float *>(fdqkv.data()) + 2 * n_head * head_dim;

        gpu->split_q_gate_rows(static_cast<const float *>(rdqkv.data()),
                               static_cast<float *>(rdq.data()),
                               static_cast<float *>(rdg.data()), 1, n_head, head_dim);
        gpu->rms_norm_heads(static_cast<const float *>(rdq.data()),
                            static_cast<const float *>(rqn.data()),
                            static_cast<float *>(rdq.data()), n_head, head_dim, eps);
        gpu->rms_norm_heads(rdk, static_cast<const float *>(rkn.data()), rdk, n_head_kv,
                            head_dim, eps);
        gpu->rope_partial_neox(static_cast<float *>(rdq.data()), 1, n_head, head_dim,
                               rotary_dim, pos, theta_base, nullptr);
        gpu->rope_partial_neox(rdk, 1, n_head_kv, head_dim, rotary_dim, pos, theta_base, nullptr);
        gpu->attn_qkv_prep_decode(static_cast<const float *>(fdqkv.data()),
                                  static_cast<float *>(fdq.data()),
                                  static_cast<float *>(fdg.data()), fdk,
                                  static_cast<const float *>(fqn.data()),
                                  static_cast<const float *>(fkn.data()),
                                  n_head, n_head_kv, head_dim, rotary_dim, pos, theta_base, eps);
        gpu->synchronize();

        const size_t qn = n_head * head_dim, kn = n_head_kv * head_dim;
        std::vector<float> gq(qn), fq(qn), gg(qn), fg(qn), gk(kn), fk(kn);
        rdq.download(gq.data(), qn * sizeof(float));
        fdq.download(fq.data(), qn * sizeof(float));
        rdg.download(gg.data(), qn * sizeof(float));
        fdg.download(fg.data(), qn * sizeof(float));
        auto rbuf = gpu->alloc_buffer(kn * sizeof(float));
        auto fbuf = gpu->alloc_buffer(kn * sizeof(float));
        gpu->copy_d2d(rbuf.data(), rdk, kn * sizeof(float));
        gpu->copy_d2d(fbuf.data(), fdk, kn * sizeof(float));
        rbuf.download(gk.data(), kn * sizeof(float));
        fbuf.download(fk.data(), kn * sizeof(float));
        expect_near(fq, gq, 1e-5f, "attn q");
        expect_near(fg, gg, 1e-5f, "attn gate");
        expect_near(fk, gk, 1e-5f, "attn k");
    }
}

// The Qwen4 prefill graph reuses the decode epilogues through their batch
// forms, so a batch kernel that disagrees with the per-token call at m > 1
// produces subtly wrong prefill logits that no decode test can see. Each arm
// compares the batch call against the same decode call run once per token at
// identical shapes, which is the definition these kernels must preserve.
TEST(HipKernels, Qwen4BatchKernelsMatchPerTokenDecode) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    std::mt19937 rng(90210);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    auto randv = [&](std::vector<float> & v) { for (float & x : v) x = fdist(rng); };
    auto buf_of = [&](size_t n) { return gpu->alloc_buffer(n * sizeof(float)); };
    auto expect_near = [&](const std::vector<float> & got, const std::vector<float> & want,
                           float tol, const char * what) {
        ASSERT_EQ(got.size(), want.size()) << what;
        for (size_t i = 0; i < got.size(); ++i) {
            EXPECT_NEAR(got[i], want[i], tol * std::max(1.0f, std::fabs(want[i])))
                << what << " idx " << i;
        }
    };

    const size_t m = 4;

    // hc_gate_mix_batch / hc_combine_batch are elementwise epilogues; compare
    // them against a plain CPU recomputation of the decode arithmetic.
    {
        const size_t n_embd = 2048, n_streams = 4;
        const size_t hc_dim = n_streams * n_embd;
        std::vector<float> xn(m * hc_dim), gate(m * hc_dim), inject(m * n_streams);
        std::vector<float> blk(m * n_embd);
        randv(xn); randv(gate); randv(inject); randv(blk);
        auto dxn = buf_of(xn.size()), dgate = buf_of(gate.size()), dinj = buf_of(inject.size());
        auto dblk = buf_of(blk.size()), dout = buf_of(m * n_embd);
        dxn.upload(xn.data(), dxn.bytes());
        dgate.upload(gate.data(), dgate.bytes());
        dinj.upload(inject.data(), dinj.bytes());
        dblk.upload(blk.data(), dblk.bytes());
        const float scale = 0.25f;

        gpu->hc_gate_mix_batch(static_cast<const float *>(dxn.data()),
                               static_cast<const float *>(dgate.data()),
                               static_cast<float *>(dout.data()), m, n_embd, n_streams, scale);
        gpu->synchronize();
        std::vector<float> got(m * n_embd), want(m * n_embd);
        dout.download(got.data(), got.size() * sizeof(float));
        for (size_t t = 0; t < m; ++t)
            for (size_t d = 0; d < n_embd; ++d) {
                float s = 0.0f;
                for (size_t h = 0; h < n_streams; ++h) {
                    const size_t idx = t * hc_dim + h * n_embd + d;
                    s += xn[idx] * (1.0f / (1.0f + std::exp(-gate[idx])));
                }
                want[t * n_embd + d] = s * scale;
            }
        expect_near(got, want, 1e-5f, "hc_gate_mix_batch");

        std::vector<float> hcx(m * hc_dim);
        randv(hcx);
        auto dhcx = buf_of(hcx.size());
        dhcx.upload(hcx.data(), dhcx.bytes());
        gpu->hc_combine_batch(static_cast<const float *>(dblk.data()),
                              static_cast<const float *>(dinj.data()),
                              static_cast<float *>(dhcx.data()), m, n_embd, n_streams, scale);
        gpu->synchronize();
        std::vector<float> cgot(m * hc_dim), cwant(hcx);
        dhcx.download(cgot.data(), cgot.size() * sizeof(float));
        for (size_t t = 0; t < m; ++t)
            for (size_t h = 0; h < n_streams; ++h) {
                const float w = 2.0f / (1.0f + std::exp(-inject[t * n_streams + h] * scale));
                for (size_t d = 0; d < n_embd; ++d) cwant[t * hc_dim + h * n_embd + d] += w * blk[t * n_embd + d];
            }
        expect_near(cgot, cwant, 1e-5f, "hc_combine_batch");

        // Fused decode HC combine + RMSNorm must match combine followed by rms_norm.
        std::vector<float> normw(hc_dim);
        randv(normw);
        auto dnormw = buf_of(normw.size());
        dnormw.upload(normw.data(), dnormw.bytes());
        auto dhcx_old = buf_of(hc_dim), dhcx_new = buf_of(hc_dim);
        auto dxn_old = buf_of(hc_dim), dxn_new = buf_of(hc_dim);
        const std::vector<float> hc0(hcx.begin(), hcx.begin() + hc_dim);
        const std::vector<float> blk1(blk.begin(), blk.begin() + n_embd);
        const std::vector<float> inj1(inject.begin(), inject.begin() + n_streams);
        auto dblk1 = buf_of(n_embd), dinj1 = buf_of(n_streams);
        dhcx_old.upload(hc0.data(), hc0.size() * sizeof(float));
        dhcx_new.upload(hc0.data(), hc0.size() * sizeof(float));
        dblk1.upload(blk1.data(), blk1.size() * sizeof(float));
        dinj1.upload(inj1.data(), inj1.size() * sizeof(float));
        const float eps = 1e-5f;
        gpu->hc_combine(static_cast<float *>(dhcx_old.data()),
                        static_cast<const float *>(dblk1.data()),
                        static_cast<const float *>(dinj1.data()), n_embd, n_streams, scale);
        gpu->rms_norm({static_cast<const float *>(dhcx_old.data()),
                       static_cast<const float *>(dnormw.data()),
                       static_cast<float *>(dxn_old.data()), n_streams, n_embd, eps, n_embd});
        gpu->hc_combine_rms(static_cast<float *>(dhcx_new.data()),
                            static_cast<const float *>(dblk1.data()),
                            static_cast<const float *>(dinj1.data()),
                            static_cast<const float *>(dnormw.data()),
                            static_cast<float *>(dxn_new.data()), n_embd, n_streams, scale, eps);
        gpu->synchronize();
        std::vector<float> h_got(hc_dim), h_want(hc_dim), n_got(hc_dim), n_want(hc_dim);
        dhcx_old.download(h_want.data(), h_want.size() * sizeof(float));
        dhcx_new.download(h_got.data(), h_got.size() * sizeof(float));
        dxn_old.download(n_want.data(), n_want.size() * sizeof(float));
        dxn_new.download(n_got.data(), n_got.size() * sizeof(float));
        expect_near(h_got, h_want, 1e-5f, "hc_combine_rms hc_x");
        expect_near(n_got, n_want, 1e-5f, "hc_combine_rms xn");
    }

    // Direct hc_rms_norm_batch parity: stream layout, cols=2048 fast branch,
    // cols=2060 (>2048 fallback vec) and cols=19 (non-vector fallback).
    for (size_t cols : {size_t(2048), size_t(2060), size_t(19)}) {
        const size_t ns = 4;
        std::vector<float> x(m * ns * cols), w(ns * cols);
        randv(x);
        randv(w);
        auto dxh = buf_of(x.size()), dwh = buf_of(w.size()), dout = buf_of(x.size());
        dxh.upload(x.data(), dxh.bytes());
        dwh.upload(w.data(), dwh.bytes());
        const float eps = 1e-5f;
        gpu->hc_rms_norm_batch(static_cast<const float *>(dxh.data()),
                               static_cast<const float *>(dwh.data()),
                               static_cast<float *>(dout.data()),
                               m * ns, cols, ns, eps);
        gpu->synchronize();
        std::vector<float> got(x.size()), want(x.size());
        dout.download(got.data(), got.size() * sizeof(float));
        for (size_t row = 0; row < m * ns; ++row) {
            const size_t h = row % ns;
            const float * xr = x.data() + row * cols;
            const float * wr = w.data() + h * cols;
            float ss = 0.0f;
            for (size_t c = 0; c < cols; ++c) ss += xr[c] * xr[c];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(cols) + eps);
            for (size_t c = 0; c < cols; ++c) want[row * cols + c] = xr[c] * inv * wr[c];
        }
        expect_near(got, want, 1e-5f, "hc_rms_norm_batch");
    }

    // Q8_0 arms: batch vs the decode call repeated per token, same weights.
    auto q8_weights = [&](size_t rows, size_t cols) {
        const size_t nb = cols / 32;
        std::vector<kata::block_q8_0> w(rows * nb);
        for (size_t r = 0; r < rows; ++r) {
            std::vector<float> row(cols);
            randv(row);
            kata::quantize_row_q8_0(row.data(), w.data() + r * nb, cols);
        }
        auto d = gpu->alloc_buffer(w.size() * sizeof(kata::block_q8_0));
        d.upload(w.data(), d.bytes());
        return d;
    };

    // hc_down_silu_q8_0_batch: projection rows land at [t][n_silu], inject rows
    // in a packed [m][n_down-n_silu] block (see the backend.h comment).
    {
        const size_t n_down = 8192, n_silu = 2048, cols = 256;
        auto dw = q8_weights(n_down, cols);
        std::vector<float> x(m * cols);
        randv(x);
        auto dx = buf_of(x.size());
        dx.upload(x.data(), dx.bytes());
        const float scale = 0.25f;
        auto dbat = buf_of(m * n_down);

        gpu->hc_down_silu_q8_0_batch(dw.data(), static_cast<const float *>(dx.data()),
                                     static_cast<float *>(dbat.data()), m, n_down, n_silu, cols,
                                     scale);
        gpu->synchronize();
        std::vector<float> got(m * n_silu + m * (n_down - n_silu));
        dbat.download(got.data(), got.size() * sizeof(float));

        std::vector<float> want(got.size());
        auto dref = buf_of(n_down);
        for (size_t t = 0; t < m; ++t) {
            gpu->hc_down_silu_q8_0(n_down, n_silu, cols, static_cast<float *>(dref.data()),
                                   dw.data(), static_cast<const float *>(dx.data()) + t * cols,
                                   scale);
            gpu->synchronize();
            std::vector<float> one(n_down);
            dref.download(one.data(), one.size() * sizeof(float));
            for (size_t r = 0; r < n_silu; ++r) want[t * n_silu + r] = one[r];
            for (size_t r = n_silu; r < n_down; ++r)
                want[m * n_silu + t * (n_down - n_silu) + (r - n_silu)] = one[r];
        }
        expect_near(got, want, 1e-5f, "hc_down_silu_batch");
    }

    // hc_up_gate_mix_q8_0_batch: same weights, per-token lo rows.
    {
        const size_t n_embd = 2048, n_streams = 4, cols = 256;
        auto dw = q8_weights(n_streams * n_embd, cols);
        std::vector<float> lo(m * cols), xn(m * n_streams * n_embd);
        randv(lo); randv(xn);
        auto dlo = buf_of(lo.size()), dxn = buf_of(xn.size());
        dlo.upload(lo.data(), dlo.bytes());
        dxn.upload(xn.data(), dxn.bytes());
        const float scale = 0.25f;
        auto dbat = buf_of(m * n_embd);

        gpu->hc_up_gate_mix_q8_0_batch(dw.data(), static_cast<const float *>(dlo.data()),
                                       static_cast<const float *>(dxn.data()),
                                       static_cast<float *>(dbat.data()), m, n_embd, n_streams,
                                       cols, cols, scale);
        gpu->synchronize();
        std::vector<float> got(m * n_embd);
        dbat.download(got.data(), got.size() * sizeof(float));

        std::vector<float> want(m * n_embd);
        auto dref = buf_of(n_embd);
        for (size_t t = 0; t < m; ++t) {
            gpu->hc_up_gate_mix_q8_0(n_embd, n_streams, cols, dw.data(),
                                     static_cast<const float *>(dlo.data()) + t * cols,
                                     static_cast<const float *>(dxn.data()) + t * n_streams * n_embd,
                                     static_cast<float *>(dref.data()), scale);
            gpu->synchronize();
            dref.download(want.data() + t * n_embd, n_embd * sizeof(float));
        }
        expect_near(got, want, 1e-5f, "hc_up_gate_mix_batch");
    }

    // Tiled fused HC prefill path (m >= 64) must match generic WMMA up GEMM
    // followed by the separate gate-mix epilogue; m=65 covers the tail row.
    {
        const size_t mt = 65, n_embd = 2048, n_streams = 4, cols = 256;
        auto dw = q8_weights(n_streams * n_embd, cols);
        std::vector<float> lo(mt * cols), xn(mt * n_streams * n_embd);
        randv(lo); randv(xn);
        auto dlo = buf_of(lo.size()), dxn = buf_of(xn.size());
        auto dfus = buf_of(mt * n_embd), dgate = buf_of(mt * n_streams * n_embd);
        auto dref = buf_of(mt * n_embd);
        dlo.upload(lo.data(), dlo.bytes());
        dxn.upload(xn.data(), dxn.bytes());
        const float scale = 0.25f;
        gpu->hc_up_gate_mix_q8_0_batch(dw.data(), static_cast<const float *>(dlo.data()),
                                       static_cast<const float *>(dxn.data()),
                                       static_cast<float *>(dfus.data()), mt, n_embd, n_streams,
                                       cols, cols, scale);
        gpu->gemm_typed_f32(8, {mt, n_streams * n_embd, cols,
                                static_cast<float *>(dgate.data()), dw.data(),
                                static_cast<const void *>(dlo.data()), nullptr});
        gpu->hc_gate_mix_batch(static_cast<const float *>(dxn.data()),
                               static_cast<const float *>(dgate.data()),
                               static_cast<float *>(dref.data()), mt, n_embd, n_streams, scale);
        gpu->synchronize();
        std::vector<float> got(mt * n_embd), want(mt * n_embd);
        dfus.download(got.data(), got.size() * sizeof(float));
        dref.download(want.data(), want.size() * sizeof(float));
        expect_near(got, want, 2e-3f, "hc_up_gate_mix_tiled");
    }

    // shexp_gate_up_silu_q8_0: paired gate/up GEMV + SiLU epilogue must match
    // the generic Q8_0 GEMV over both row halves followed by silu_mul.
    {
        const size_t n_ff = 512, cols = 2048;
        auto dw = q8_weights(2 * n_ff, cols);
        std::vector<float> x(cols);
        randv(x);
        auto dx = buf_of(x.size()), dfus = buf_of(n_ff), dgu = buf_of(2 * n_ff);
        auto dref = buf_of(n_ff);
        dx.upload(x.data(), x.size() * sizeof(float));
        gpu->shexp_gate_up_silu_q8_0(n_ff, cols, static_cast<float *>(dfus.data()),
                                     dw.data(), static_cast<const float *>(dx.data()));
        gpu->gemv_typed(8, {2 * n_ff, cols, static_cast<float *>(dgu.data()), dw.data(),
                            static_cast<const float *>(dx.data())});
        gpu->silu_mul({static_cast<const float *>(dgu.data()),
                       static_cast<const float *>(dgu.data()) + n_ff,
                       static_cast<float *>(dref.data()), n_ff});
        gpu->synchronize();
        std::vector<float> got(n_ff), want(n_ff);
        dfus.download(got.data(), got.size() * sizeof(float));
        dref.download(want.data(), want.size() * sizeof(float));
        expect_near(got, want, 1e-5f, "shexp_gate_up_silu_q8_0");
    }

    // shexp_down_add_q8_0_batch: dst must gain sigmoid(d_logit[t]) * W x_t.
    {
        const size_t rows = 2048, cols = 2048;
        auto dw = q8_weights(rows, cols);
        std::vector<float> x(m * cols), dl(m), base(m * rows);
        randv(x); randv(dl); randv(base);
        auto dx = buf_of(x.size()), ddl = buf_of(dl.size()), dbat = buf_of(base.size());
        dx.upload(x.data(), dx.bytes());
        ddl.upload(dl.data(), ddl.bytes());
        dbat.upload(base.data(), dbat.bytes());

        gpu->shexp_down_add_q8_0_batch(dw.data(), static_cast<const float *>(dx.data()),
                                       static_cast<const float *>(ddl.data()),
                                       static_cast<float *>(dbat.data()), m, rows, cols);
        gpu->synchronize();
        std::vector<float> got(m * rows);
        dbat.download(got.data(), got.size() * sizeof(float));

        std::vector<float> want(base);
        auto dref = buf_of(rows);
        for (size_t t = 0; t < m; ++t) {
            std::vector<float> row(base.begin() + t * rows, base.begin() + (t + 1) * rows);
            auto drow = buf_of(rows);
            drow.upload(row.data(), drow.bytes());
            gpu->shexp_down_add_q8_0(rows, cols, static_cast<float *>(drow.data()), dw.data(),
                                     static_cast<const float *>(dx.data()) + t * cols,
                                     static_cast<const float *>(ddl.data()) + t);
            gpu->synchronize();
            drow.download(want.data() + t * rows, rows * sizeof(float));
        }
        expect_near(got, want, 1e-5f, "shexp_down_add_batch");
    }
}

// Prefill GQA at head_dim > 64 reads the KV cache through the same per-element
// decode as attn_decode_splitk. Until EXP-0106's follow-up this kernel switched
// on a single IsFp16 flag, so an Int8 cache (the default gpu_kv_dtype) fell
// through to the Fp32 branch: prefill read 4 bytes where write_kv_batch stored
// 1 and every prefill logit drifted from decode with no error raised.
TEST(HipKernels, AttnPrefillGqaQwen4ShapeParityAllKvDtypes) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    // Qwen4-35B-A3B attention shape: group = 16/2 = 8, head_dim 256 > 64.
    const size_t n_heads = 16, n_kv_heads = 2, head_dim = 256;
    const size_t n_ctx = 160, m = 12;
    const size_t kv_stride = n_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const kata::KvDtype dtypes[] = {kata::KvDtype::Fp32, kata::KvDtype::Fp16,
                                    kata::KvDtype::Int8, kata::KvDtype::Int4};
    for (const kata::KvDtype dt : dtypes) {
        std::mt19937 rng(40041);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        std::vector<float> k_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
        std::vector<float> v_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
        std::vector<float> q(m * n_heads * head_dim), sk(m * kv_stride), sv(m * kv_stride);
        for (float & v : q) v = dist(rng);
        for (float & v : sk) v = dist(rng);
        for (float & v : sv) v = dist(rng);

        const size_t elem_bytes = dt == kata::KvDtype::Int4 ? 1 : (dt == kata::KvDtype::Int8 ? 1 : (dt == kata::KvDtype::Fp16 ? 2 : 4));
        const size_t kv_elems = dt == kata::KvDtype::Int4
            ? n_kv_heads * n_ctx * (head_dim / 2)
            : n_kv_heads * n_ctx * head_dim;
        const size_t scale_elems = n_kv_heads * n_ctx * (head_dim / 32);
        auto dk = gpu->alloc_buffer(kv_elems * elem_bytes);
        auto dv = gpu->alloc_buffer(kv_elems * elem_bytes);
        auto dks = gpu->alloc_buffer(dt == kata::KvDtype::Int8 || dt == kata::KvDtype::Int4
                                     ? scale_elems * sizeof(uint16_t) : 4);
        auto dvs = gpu->alloc_buffer(dt == kata::KvDtype::Int8 || dt == kata::KvDtype::Int4
                                     ? scale_elems * sizeof(uint16_t) : 4);
        auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
        auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
        auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
        auto dout = gpu->alloc_buffer(q.size() * sizeof(float));
        dk.zero(); dv.zero(); dks.zero(); dvs.zero();
        dq.upload(q.data(), dq.bytes());
        dsk.upload(sk.data(), dsk.bytes());
        dsv.upload(sv.data(), dsv.bytes());

        for (size_t pos = 0; pos < m; ++pos) {
            cpu.write_kv({k_cpu.data(), v_cpu.data(), pos, n_ctx, n_kv_heads, head_dim,
                          sk.data() + pos * kv_stride, sv.data() + pos * kv_stride});
        }
        gpu->write_kv_batch({dk.data(), dv.data(), 0, m, n_ctx, n_kv_heads, head_dim,
                             static_cast<const float *>(dsk.data()),
                             static_cast<const float *>(dsv.data()),
                             dt, dks.data(), dvs.data()});
        gpu->attn_prefill({static_cast<const float *>(dq.data()), dk.data(), dv.data(),
                           0, m, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                           static_cast<float *>(dout.data()), dt, dks.data(), dvs.data()});
        gpu->synchronize();

        std::vector<float> got(q.size()), want(n_heads * head_dim);
        dout.download(got.data(), dout.bytes());
        cpu.attn_decode({q.data() + (m - 1) * n_heads * head_dim, k_cpu.data(), v_cpu.data(),
                         m, n_ctx, n_heads, n_kv_heads, head_dim, scale, want.data()});
        // Quantised dtypes carry the same slack as the existing Int4 prefill check.
        // Fp16 needs its own: the GPU stored K/V rounded to half, the CPU reference
        // kept the exact fp32 copy, so 6e-5 here is the cache, not the kernel.
        const float tol = (dt == kata::KvDtype::Int4 || dt == kata::KvDtype::Int8) ? 0.15f
                        : (dt == kata::KvDtype::Fp16) ? 5e-4f
                        : 1e-5f;
        for (size_t i = 0; i < want.size(); ++i) {
            EXPECT_NEAR(got[(m - 1) * n_heads * head_dim + i], want[i], tol)
                << "dtype " << static_cast<int>(dt) << " element " << i;
        }
        if (::testing::Test::HasFailure()) return;
    }
}

// qwen4exp routes with softmax over all 256 experts, then renormalises the top-8
// from those probabilities. The sigmoid_gate=false path predates that and pushes
// raw logits into the weights, so the batch router needed its own branch, not a flag.
TEST(HipKernels, MoePrefillRouteSoftmaxMatchesCpuRouter) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    const size_t m = 6, n_expert = 256, nu = 8;
    std::mt19937 rng(77003);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> logits(m * n_expert);
    for (float & v : logits) v = dist(rng);

    auto dl = gpu->alloc_buffer(logits.size() * sizeof(float));
    auto d_tok = gpu->alloc_buffer(m * nu * sizeof(uint32_t));
    auto d_idx = gpu->alloc_buffer(m * nu * sizeof(uint32_t));
    auto d_w = gpu->alloc_buffer(m * nu * sizeof(float));
    auto d_offs = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
    auto d_cnts = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
    auto d_head = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
    auto d_tok_in = gpu->alloc_buffer(m * nu * sizeof(uint32_t));
    dl.upload(logits.data(), dl.bytes());

    gpu->moe_prefill_route({m, n_expert, nu, false,
                            static_cast<const float *>(dl.data()), nullptr,
                            static_cast<uint32_t *>(d_tok.data()),
                            static_cast<uint32_t *>(d_idx.data()),
                            static_cast<float *>(d_w.data()),
                            static_cast<uint32_t *>(d_offs.data()),
                            static_cast<uint32_t *>(d_cnts.data()),
                            static_cast<uint32_t *>(d_head.data()), true});
    gpu->synchronize();

    std::vector<uint32_t> idx(m * nu), toks(m * nu), offs(n_expert), cnts(n_expert);
    std::vector<float> w(m * nu);
    d_idx.download(idx.data(), d_idx.bytes());
    d_tok.download(toks.data(), d_tok.bytes());
    d_offs.download(offs.data(), d_offs.bytes());
    d_cnts.download(cnts.data(), d_cnts.bytes());
    d_w.download(w.data(), d_w.bytes());

    // The scatter kernel overwrites d_pair_idx with the pair's slot position, so
    // expert ids come back by inverting offsets[] rather than from d_pair_idx.
    auto expert_of_slot = [&](uint32_t slot) {
        for (size_t e = 0; e < n_expert; ++e)
            if (slot >= offs[e] && slot < offs[e] + cnts[e]) return static_cast<int>(e);
        return -1;
    };

    for (size_t t = 0; t < m; ++t) {
        const float * row = logits.data() + t * n_expert;
        const float mx = *std::max_element(row, row + n_expert);
        float sum = 0.0f;
        std::vector<std::pair<float, size_t>> p(n_expert);
        for (size_t e = 0; e < n_expert; ++e) {
            p[e] = {std::exp(row[e] - mx), e};
            sum += p[e].first;
        }
        std::partial_sort(p.begin(), p.begin() + nu, p.end(),
                          [](const auto & a, const auto & b) {
                              return a.first > b.first || (a.first == b.first && a.second < b.second);
                          });
        float wsum = 0.0f;
        for (size_t k = 0; k < nu; ++k) wsum += p[k].first / sum;
        std::vector<int> got_e;
        for (size_t k = 0; k < nu; ++k) {
            EXPECT_EQ(toks[idx[t * nu + k]], t) << "token " << t << " slot " << k;
            got_e.push_back(expert_of_slot(idx[t * nu + k]));
            EXPECT_NEAR(w[t * nu + k], (p[k].first / sum) / wsum, 1e-6f)
                << "token " << t << " slot " << k;
        }
        std::sort(got_e.begin(), got_e.end());
        std::vector<int> want_e;
        for (size_t k = 0; k < nu; ++k) want_e.push_back(static_cast<int>(p[k].second));
        std::sort(want_e.begin(), want_e.end());
        EXPECT_EQ(got_e, want_e) << "token " << t << " top-k set";
        if (::testing::Test::HasFailure()) return;
    }
    (void)d_tok_in;
}

// qwen4exp's `gl.wqkv` row is [Q+gate | K | V], not the pure Q+gate pair
// `split_q_gate_rows` assumes, so its row stride is only derivable from
// n_heads+n_kv_heads and head_dim. The split is a pure permutation: if the K/V
// section base is off by one head the values still come out finite, so the only
// useful gate is exact equality against a naive CPU layout walk.
TEST(HipKernels, SplitQGateKvRowsMatchesCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    const size_t m = 5, n_heads = 16, n_kv_heads = 2, head_dim = 8;
    const size_t qw = n_heads * head_dim, kvw = n_kv_heads * head_dim;
    const size_t row_stride = 2 * qw + 2 * kvw;

    auto val = [](size_t i) { return std::sin(0.37f * static_cast<float>(i)) * 3.0f; };
    std::vector<float> qgkv(m * row_stride);
    for (size_t i = 0; i < qgkv.size(); ++i) qgkv[i] = val(i);

    std::vector<float> want_q(m * qw, 0.0f), want_gate(m * qw, 0.0f);
    std::vector<float> want_k(m * kvw, 0.0f), want_v(m * kvw, 0.0f);
    for (size_t tok = 0; tok < m; ++tok) {
        const float * row = qgkv.data() + tok * row_stride;
        for (size_t h = 0; h < n_heads; ++h) {
            for (size_t d = 0; d < head_dim; ++d) {
                want_q[(tok * n_heads + h) * head_dim + d] = row[h * 2 * head_dim + d];
                want_gate[(tok * n_heads + h) * head_dim + d] =
                    row[h * 2 * head_dim + head_dim + d];
            }
        }
        for (size_t kh = 0; kh < n_kv_heads; ++kh) {
            for (size_t d = 0; d < head_dim; ++d) {
                want_k[(tok * n_kv_heads + kh) * head_dim + d] =
                    row[2 * qw + kh * head_dim + d];
                want_v[(tok * n_kv_heads + kh) * head_dim + d] =
                    row[2 * qw + kvw + kh * head_dim + d];
            }
        }
    }

    auto dqgkv = gpu->alloc_buffer(qgkv.size() * sizeof(float));
    auto dq = gpu->alloc_buffer(want_q.size() * sizeof(float));
    auto dgate = gpu->alloc_buffer(want_gate.size() * sizeof(float));
    auto dk = gpu->alloc_buffer(want_k.size() * sizeof(float));
    auto dv = gpu->alloc_buffer(want_v.size() * sizeof(float));
    dqgkv.upload(qgkv.data(), qgkv.size() * sizeof(float));

    gpu->split_qgatekv_rows(static_cast<const float *>(dqgkv.data()),
                            static_cast<float *>(dq.data()),
                            static_cast<float *>(dgate.data()),
                            static_cast<float *>(dk.data()),
                            static_cast<float *>(dv.data()),
                            m, n_heads, n_kv_heads, head_dim);
    gpu->synchronize();

    std::vector<float> got_q(want_q.size()), got_gate(want_gate.size());
    std::vector<float> got_k(want_k.size()), got_v(want_v.size());
    dq.download(got_q.data(), got_q.size() * sizeof(float));
    dgate.download(got_gate.data(), got_gate.size() * sizeof(float));
    dk.download(got_k.data(), got_k.size() * sizeof(float));
    dv.download(got_v.data(), got_v.size() * sizeof(float));

    for (size_t i = 0; i < got_q.size(); ++i) EXPECT_EQ(got_q[i], want_q[i]) << "q idx " << i;
    for (size_t i = 0; i < got_gate.size(); ++i) EXPECT_EQ(got_gate[i], want_gate[i]) << "gate idx " << i;
    for (size_t i = 0; i < got_k.size(); ++i) EXPECT_EQ(got_k[i], want_k[i]) << "k idx " << i;
    for (size_t i = 0; i < got_v.size(); ++i) EXPECT_EQ(got_v[i], want_v[i]) << "v idx " << i;
}

static uint16_t bf16_bits_of(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return static_cast<uint16_t>(b >> 16);
}

// The dense WMMA path (m >= 64) must match a double reference on exact
// representable operands, covering split-K and the partial last row tile.
TEST(HipKernels, WmmaDenseGemmSplitKMatchesDoubleReference) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    const size_t rows = 520, cols = 512, nb = cols / 256;
    std::vector<float> wf(rows * cols);
    std::vector<uint16_t> wb(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            const float v = 0.25f * static_cast<float>(1 + ((r * 5 + c * 3) % 4));
            wf[r * cols + c] = v;
            wb[r * cols + c] = bf16_bits_of(v);
        }
    }
    ASSERT_EQ(wb.size() * 2, rows * nb * 512u);
    auto dw = gpu->alloc_buffer(wb.size() * 2);
    dw.upload(wb.data(), wb.size() * 2);

    for (const size_t m : {64u, 81u, 130u, 192u}) {
        std::vector<float> x(m * cols);
        for (size_t t = 0; t < m; ++t)
            for (size_t c = 0; c < cols; ++c)
                x[t * cols + c] = 0.25f * static_cast<float>(1 + ((t * 7 + c) % 4));
        auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
        dx.upload(x.data(), x.size() * sizeof(float));
        auto dout = gpu->alloc_buffer(m * rows * sizeof(float));
        gpu->gemm_typed_f32(30, {m, rows, cols, static_cast<float *>(dout.data()),
                                 dw.data(), static_cast<const void *>(dx.data()), nullptr});
        gpu->synchronize();
        std::vector<float> got(m * rows);
        dout.download(got.data(), got.size() * sizeof(float));
        for (size_t t = 0; t < m; ++t) {
            for (size_t r = 0; r < rows; ++r) {
                double ref = 0.0;
                for (size_t c = 0; c < cols; ++c)
                    ref += static_cast<double>(wf[r * cols + c]) * x[t * cols + c];
                const float rf = static_cast<float>(ref);
                EXPECT_NEAR(got[t * rows + r], rf,
                            2e-4f * std::max(1.0f, std::fabs(rf)))
                    << "m=" << m << " t=" << t << " r=" << r;
            }
        }
        if (::testing::Test::HasFailure()) return;
    }
}

TEST(HipKernels, WmmaDenseM128QuantTypesMatchDequantReference) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(2027);
    std::uniform_int_distribution<int> bdist(0, 255);
    const struct { size_t rows, cols, m; } shapes[] = {
        {520, 512, 130},   // partial row tile + partial token tile
        {512, 2048, 130},  // Qwen4 attention K/V shape (uneven split-K chunks)
    };
    for (const auto & sh : shapes) {
        std::vector<float> x(sh.m * sh.cols);
        for (size_t t = 0; t < sh.m; ++t)
            for (size_t c = 0; c < sh.cols; ++c)
                x[t * sh.cols + c] = 0.25f * static_cast<float>(1 + ((t * 7 + c) % 4));
        auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
        dx.upload(x.data(), dx.bytes());
        auto dout = gpu->alloc_buffer(sh.m * sh.rows * sizeof(float));
        for (const uint32_t tp : {30u, 23u, 18u, 14u, 13u, 12u, 8u}) {
            const size_t bs = kata::ggml_type_block_size(tp);
            const size_t ts = kata::ggml_type_size(tp);
            const size_t nb = sh.cols / bs;
            const size_t row_bytes = nb * ts;
            std::vector<uint8_t> raw(sh.rows * row_bytes);
            if (tp == 30) {
                auto * wb = reinterpret_cast<uint16_t *>(raw.data());
                for (size_t r = 0; r < sh.rows; ++r)
                    for (size_t c = 0; c < sh.cols; ++c)
                        wb[r * sh.cols + c] = bf16_bits_of(
                            0.25f * static_cast<float>(1 + ((r * 5 + c * 3) % 4)));
            } else {
                for (uint8_t & b : raw) b = static_cast<uint8_t>(bdist(rng));
                for (size_t r = 0; r < sh.rows; ++r) {
                    for (size_t b = 0; b < nb; ++b) {
                        uint8_t * blk = raw.data() + r * row_bytes + b * ts;
                        if (tp == 14) {
                            for (int i = 0; i < 16; ++i)
                                blk[192 + i] = static_cast<uint8_t>((i % 7) - 3);
                            blk[208] = 0x00;
                            blk[209] = 0x34;
                        } else {
                            blk[0] = 0x00;
                            blk[1] = 0x34;
                            if (tp == 12 || tp == 13) {
                                blk[2] = 0x00;
                                blk[3] = 0x30;
                            }
                        }
                    }
                }
            }
            auto dw = gpu->alloc_buffer(raw.size());
            dw.upload(raw.data(), dw.bytes());
            gpu->gemm_typed_f32(tp, {sh.m, sh.rows, sh.cols, static_cast<float *>(dout.data()),
                                     dw.data(), static_cast<const void *>(dx.data()), nullptr});
            gpu->synchronize();
            std::vector<float> got(sh.m * sh.rows);
            dout.download(got.data(), got.size() * sizeof(float));
            std::vector<float> w_deq(sh.cols);
            for (size_t r = 0; r < sh.rows; ++r) {
                kata::dequantize_row(tp, raw.data() + r * row_bytes, w_deq.data(), sh.cols);
                for (size_t t = 0; t < sh.m; ++t) {
                    double ref = 0.0, abs_ref = 0.0;
                    for (size_t c = 0; c < sh.cols; ++c) {
                        const double term = static_cast<double>(w_deq[c]) * x[t * sh.cols + c];
                        ref += term;
                        abs_ref += std::fabs(term);
                    }
                    const float rf = static_cast<float>(ref);
                    EXPECT_NEAR(got[t * sh.rows + r], rf,
                                5e-3f * static_cast<float>(abs_ref) + 0.05f)
                        << "tp=" << tp << " rows=" << sh.rows << " cols=" << sh.cols
                        << " t=" << t << " r=" << r;
                }
            }
            if (::testing::Test::HasFailure()) return;
        }
    }
}

TEST(HipKernels, DenseF16TypeMatchesQ8_0Bitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(2028);
    std::uniform_int_distribution<int> bdist(-128, 127);
    const size_t rows = 260, cols = 8192, m = 512;
    const size_t nb = cols / 32;
    std::vector<uint8_t> raw(rows * nb * sizeof(kata::block_q8_0));
    static const float kScales[7] = {6e-8f, 1e-6f, 1e-4f, 0.002f, 0.1f, 1.0f, 16.0f};
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            auto * blk = reinterpret_cast<kata::block_q8_0 *>(
                raw.data() + (r * nb + b) * sizeof(kata::block_q8_0));
            blk->d = kata::f32_to_f16(kScales[(r + b) % 7]);
            for (int k = 0; k < 32; ++k) blk->qs[k] = static_cast<int8_t>(bdist(rng));
        }
    }
    std::vector<float> x(m * cols);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.25f * static_cast<float>(1 + ((i * 7) % 5));
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dw8 = gpu->alloc_buffer(raw.size());
    const size_t n = rows * cols;
    auto dw16 = gpu->alloc_buffer(n * sizeof(uint16_t));
    auto d8 = gpu->alloc_buffer(m * rows * sizeof(float));
    auto d16 = gpu->alloc_buffer(m * rows * sizeof(float));
    dx.upload(x.data(), dx.bytes());
    dw8.upload(raw.data(), dw8.bytes());
    gpu->dequant_to_f16(8u, dw8.data(), dw16.data(), n);
    gpu->synchronize();
    const kata::GemmArgs a8{m, rows, cols, static_cast<float *>(d8.data()), dw8.data(),
                            static_cast<const void *>(dx.data()), nullptr};
    const kata::GemmArgs a16{m, rows, cols, static_cast<float *>(d16.data()), dw16.data(),
                             static_cast<const void *>(dx.data()), nullptr};
    gpu->gemm_typed_f32(8u, a8);
    gpu->gemm_typed_f32(kata::GGML_TYPE_GPU_F16_DENSE, a16);
    gpu->synchronize();
    std::vector<float> o8(m * rows), o16(m * rows);
    d8.download(o8.data(), o8.size() * sizeof(float));
    d16.download(o16.data(), o16.size() * sizeof(float));
    EXPECT_EQ(std::memcmp(o8.data(), o16.data(), o8.size() * sizeof(float)), 0);
}

TEST(HipKernels, HcUpF16BatchMatchesQ8Bitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(2029);
    std::uniform_int_distribution<int> bdist(-128, 127);
    const size_t n_embd = 2048, n_streams = 4, cols = 256;
    const size_t rows = n_streams * n_embd, nb = cols / 32;
    std::vector<uint8_t> raw(rows * nb * sizeof(kata::block_q8_0));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            auto * blk = reinterpret_cast<kata::block_q8_0 *>(
                raw.data() + (r * nb + b) * sizeof(kata::block_q8_0));
            blk->d = kata::f32_to_f16(0.002f * static_cast<float>(1 + ((r + b) % 7)));
            for (int k = 0; k < 32; ++k) blk->qs[k] = static_cast<int8_t>(bdist(rng));
        }
    }
    auto dw8 = gpu->alloc_buffer(raw.size());
    auto dw16 = gpu->alloc_buffer(rows * cols * sizeof(uint16_t));
    dw8.upload(raw.data(), dw8.bytes());
    gpu->dequant_to_f16(8u, dw8.data(), dw16.data(), rows * cols);
    gpu->synchronize();
    for (const size_t m : {size_t{512}, size_t{65}}) {
        std::vector<float> lo(m * cols), xn(m * rows);
        for (size_t i = 0; i < lo.size(); ++i)
            lo[i] = 0.1f * static_cast<float>(1 + ((i * 3) % 5));
        for (size_t i = 0; i < xn.size(); ++i)
            xn[i] = 0.25f * static_cast<float>(1 + ((i * 7) % 4));
        auto dlo = gpu->alloc_buffer(lo.size() * sizeof(float));
        auto dxn = gpu->alloc_buffer(xn.size() * sizeof(float));
        auto d8 = gpu->alloc_buffer(m * n_embd * sizeof(float));
        auto d16 = gpu->alloc_buffer(m * n_embd * sizeof(float));
        dlo.upload(lo.data(), dlo.bytes());
        dxn.upload(xn.data(), dxn.bytes());
        const float scale = 0.25f;
        gpu->hc_up_gate_mix_q8_0_batch(
            dw8.data(), static_cast<const float *>(dlo.data()),
            static_cast<const float *>(dxn.data()), static_cast<float *>(d8.data()),
            m, n_embd, n_streams, cols, cols, scale);
        gpu->hc_up_gate_mix_f16_batch(
            dw16.data(), static_cast<const float *>(dlo.data()),
            static_cast<const float *>(dxn.data()), static_cast<float *>(d16.data()),
            m, n_embd, n_streams, cols, cols, scale);
        gpu->synchronize();
        std::vector<float> o8(m * n_embd), o16(m * n_embd);
        d8.download(o8.data(), o8.size() * sizeof(float));
        d16.download(o16.data(), o16.size() * sizeof(float));
        EXPECT_EQ(std::memcmp(o8.data(), o16.data(), o8.size() * sizeof(float)), 0) << "m=" << m;
    }
}

TEST(HipKernels, SharedExpertF16DenseMatchesQ8Bitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(2030);
    std::uniform_int_distribution<int> bdist(-128, 127);
    struct Shape { size_t rows, cols; };
    const Shape shapes[] = {{1024, 2048}, {2048, 512}};
    for (const Shape & sh : shapes) {
        const size_t nb = sh.cols / 32;
        std::vector<uint8_t> raw(sh.rows * nb * sizeof(kata::block_q8_0));
        for (size_t r = 0; r < sh.rows; ++r) {
            for (size_t b = 0; b < nb; ++b) {
                auto * blk = reinterpret_cast<kata::block_q8_0 *>(
                    raw.data() + (r * nb + b) * sizeof(kata::block_q8_0));
                blk->d = kata::f32_to_f16(0.002f * static_cast<float>(1 + ((r + b) % 7)));
                for (int k = 0; k < 32; ++k) blk->qs[k] = static_cast<int8_t>(bdist(rng));
            }
        }
        auto dw8 = gpu->alloc_buffer(raw.size());
        auto dw16 = gpu->alloc_buffer(sh.rows * sh.cols * sizeof(uint16_t));
        dw8.upload(raw.data(), dw8.bytes());
        gpu->dequant_to_f16(8u, dw8.data(), dw16.data(), sh.rows * sh.cols);
        gpu->synchronize();
        for (const size_t m : {size_t{2048}, size_t{65}}) {
            std::vector<float> x(m * sh.cols);
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = 0.25f * static_cast<float>(1 + ((i * 7) % 5));
            auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
            auto d8 = gpu->alloc_buffer(m * sh.rows * sizeof(float));
            auto d16 = gpu->alloc_buffer(m * sh.rows * sizeof(float));
            dx.upload(x.data(), dx.bytes());
            const kata::GemmArgs a8{m, sh.rows, sh.cols, static_cast<float *>(d8.data()),
                                    dw8.data(), static_cast<const void *>(dx.data()), nullptr};
            const kata::GemmArgs a16{m, sh.rows, sh.cols, static_cast<float *>(d16.data()),
                                     dw16.data(), static_cast<const void *>(dx.data()), nullptr};
            gpu->gemm_typed_f32(8u, a8);
            gpu->gemm_typed_f32(kata::GGML_TYPE_GPU_F16_DENSE, a16);
            gpu->synchronize();
            std::vector<float> o8(m * sh.rows), o16(m * sh.rows);
            d8.download(o8.data(), o8.size() * sizeof(float));
            d16.download(o16.data(), o16.size() * sizeof(float));
            EXPECT_EQ(std::memcmp(o8.data(), o16.data(), o8.size() * sizeof(float)), 0)
                << "rows=" << sh.rows << " cols=" << sh.cols << " m=" << m;
        }
    }
}

TEST(HipKernels, MoeScatterAddFloat4MatchesScalarBitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(2031);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    const size_t m = 17, nu = 8, cols = 2048, npairs = m * nu;
    std::vector<float> src(npairs * cols);
    for (float & v : src) v = fdist(rng);
    std::vector<uint32_t> idx(m * nu);
    std::vector<float> w(m * nu);
    for (size_t i = 0; i < m * nu; ++i) {
        idx[i] = (i % 5 == 3) ? 0xffffffffu : static_cast<uint32_t>(i);
        w[i] = fdist(rng);
    }
    auto dsrc = gpu->alloc_buffer(src.size() * sizeof(float));
    auto dsrc_mis = gpu->alloc_buffer(src.size() * sizeof(float) + 16);
    auto didx = gpu->alloc_buffer(idx.size() * sizeof(uint32_t));
    auto dw = gpu->alloc_buffer(w.size() * sizeof(float));
    auto dvec = gpu->alloc_buffer(m * cols * sizeof(float));
    auto dsca = gpu->alloc_buffer(m * cols * sizeof(float) + 16);
    dsrc.upload(src.data(), dsrc.bytes());
    didx.upload(idx.data(), didx.bytes());
    dw.upload(w.data(), dw.bytes());
    float * src_mis = static_cast<float *>(dsrc_mis.data()) + 1;
    gpu->copy_d2d(src_mis, dsrc.data(), src.size() * sizeof(float));
    float * dst_vec = static_cast<float *>(dvec.data());
    float * dst_sca = static_cast<float *>(dsca.data()) + 1;
    gpu->moe_scatter_add(static_cast<const float *>(dsrc.data()), dst_vec,
                         static_cast<const uint32_t *>(didx.data()),
                         static_cast<const float *>(dw.data()), m, nu, cols);
    gpu->moe_scatter_add(src_mis, dst_sca,
                         static_cast<const uint32_t *>(didx.data()),
                         static_cast<const float *>(dw.data()), m, nu, cols);
    gpu->synchronize();
    std::vector<float> ov(m * cols), os(m * cols);
    dvec.download(ov.data(), ov.size() * sizeof(float));
    dsca.download(os.data(), os.size() * sizeof(float), sizeof(float));
    EXPECT_EQ(std::memcmp(ov.data(), os.data(), ov.size() * sizeof(float)), 0);
}

TEST(HipKernels, HcCombineBatchTailWidthMatchesCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const size_t m = 5, n_embd = 300;
    const float scale = 0.25f;
    for (const size_t n_streams : {size_t{4}, size_t{9}}) {
        std::vector<float> block(m * n_embd), inject(m * n_streams), x(m * n_streams * n_embd);
        for (size_t i = 0; i < block.size(); ++i) block[i] = 0.1f * static_cast<float>((i * 7) % 11) - 0.5f;
        for (size_t i = 0; i < inject.size(); ++i) inject[i] = 0.2f * static_cast<float>((i * 5) % 9) - 0.8f;
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.05f * static_cast<float>((i * 3) % 13) - 0.3f;
        const std::vector<float> x_ref = x;
        auto db = gpu->alloc_buffer(block.size() * sizeof(float));
        auto di = gpu->alloc_buffer(inject.size() * sizeof(float));
        auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
        db.upload(block.data(), db.bytes());
        di.upload(inject.data(), di.bytes());
        dx.upload(x.data(), dx.bytes());
        gpu->hc_combine_batch(static_cast<const float *>(db.data()),
                              static_cast<const float *>(di.data()),
                              static_cast<float *>(dx.data()), m, n_embd, n_streams, scale);
        gpu->synchronize();
        std::vector<float> got(x.size());
        dx.download(got.data(), got.size() * sizeof(float));
        for (size_t t = 0; t < m; ++t)
            for (size_t h = 0; h < n_streams; ++h) {
                const float w = 2.0f / (1.0f + std::exp(-inject[t * n_streams + h] * scale));
                for (size_t d = 0; d < n_embd; ++d) {
                    const size_t i = (t * n_streams + h) * n_embd + d;
                    EXPECT_NEAR(got[i], x_ref[i] + w * block[t * n_embd + d], 1e-5f)
                        << "n_streams=" << n_streams << " i=" << i;
                }
            }
    }
}

TEST(HipKernels, HcFusedCombineRmsMatchesSeparateBitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const size_t n_streams = 4;
    const float scale = 0.25f, eps = 1e-5f;
    struct Case { size_t m, n_embd; };
    for (const Case & cs : {Case{5, 300}, Case{3, 2048}}) {
        const size_t m = cs.m, n_embd = cs.n_embd;
        std::vector<float> block(m * n_embd), inject(m * n_streams);
        std::vector<float> x0(m * n_streams * n_embd), gamma(n_streams * n_embd);
        for (size_t i = 0; i < block.size(); ++i) block[i] = 0.1f * static_cast<float>((i * 7) % 11) - 0.5f;
        for (size_t i = 0; i < inject.size(); ++i) inject[i] = 0.2f * static_cast<float>((i * 5) % 9) - 0.8f;
        for (size_t i = 0; i < x0.size(); ++i) x0[i] = 0.05f * static_cast<float>((i * 3) % 13) - 0.3f;
        for (size_t i = 0; i < gamma.size(); ++i) gamma[i] = 0.5f + 0.01f * static_cast<float>(i % 17);
        auto db = gpu->alloc_buffer(block.size() * sizeof(float));
        auto di = gpu->alloc_buffer(inject.size() * sizeof(float));
        auto dw = gpu->alloc_buffer(gamma.size() * sizeof(float));
        auto dx1 = gpu->alloc_buffer(x0.size() * sizeof(float));
        auto dx2 = gpu->alloc_buffer(x0.size() * sizeof(float));
        auto dn1 = gpu->alloc_buffer(x0.size() * sizeof(float));
        auto dn2 = gpu->alloc_buffer(x0.size() * sizeof(float));
        db.upload(block.data(), db.bytes());
        di.upload(inject.data(), di.bytes());
        dw.upload(gamma.data(), dw.bytes());
        dx1.upload(x0.data(), dx1.bytes());
        dx2.upload(x0.data(), dx2.bytes());
        const size_t rows = m * n_streams;
        gpu->hc_combine_batch(static_cast<const float *>(db.data()),
                              static_cast<const float *>(di.data()),
                              static_cast<float *>(dx1.data()), m, n_embd, n_streams, scale);
        gpu->hc_rms_norm_batch(static_cast<const float *>(dx1.data()),
                               static_cast<const float *>(dw.data()),
                               static_cast<float *>(dn1.data()), rows, n_embd, n_streams, eps);
        gpu->hc_combine_rms_norm_batch(static_cast<const float *>(db.data()),
                                       static_cast<const float *>(di.data()),
                                       static_cast<float *>(dx2.data()),
                                       static_cast<const float *>(dw.data()),
                                       static_cast<float *>(dn2.data()), rows, n_embd,
                                       n_streams, scale, eps);
        gpu->synchronize();
        std::vector<float> x1(x0.size()), x2(x0.size()), n1(x0.size()), n2(x0.size());
        dx1.download(x1.data(), x1.size() * sizeof(float));
        dx2.download(x2.data(), x2.size() * sizeof(float));
        dn1.download(n1.data(), n1.size() * sizeof(float));
        dn2.download(n2.data(), n2.size() * sizeof(float));
        EXPECT_EQ(std::memcmp(x1.data(), x2.data(), x1.size() * sizeof(float)), 0)
            << "x n_embd=" << n_embd;
        EXPECT_EQ(std::memcmp(n1.data(), n2.data(), n1.size() * sizeof(float)), 0)
            << "xn n_embd=" << n_embd;
    }
}

// MoE prefill WMMA gate/up and down kernels: counts <= 16, 17..32 and > 32
// (multi-tile tok loop), a zero-count expert, partial row tiles, and routed-pair
// token mapping. Operands are exact f16/bf16 values, so the f32 accumulator
// produces exact sums against the reference.
TEST(HipKernels, MoePrefillWmmaGateUpDownMatchDoubleReference) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";

    const size_t n_exp = 4, m = 16;
    // Expert 3 has 70 routed tokens so the M=64 gate/up and down kernels
    // traverse tok0=0 and tok0=64 (the second 32-token half).
    const std::vector<uint32_t> counts = {5, 20, 0, 70};
    const std::vector<uint32_t> offsets = {0, 5, 25, 25};
    const size_t pairs = 95, max_cnt = 70;
    std::vector<uint32_t> tok(pairs);
    for (size_t i = 0; i < pairs; ++i) tok[i] = static_cast<uint32_t>((i * 5 + 3) % m);

    auto d_offs = gpu->alloc_buffer(n_exp * sizeof(uint32_t));
    auto d_cnts = gpu->alloc_buffer(n_exp * sizeof(uint32_t));
    auto d_tok = gpu->alloc_buffer(pairs * sizeof(uint32_t));
    d_offs.upload(offsets.data(), offsets.size() * sizeof(uint32_t));
    d_cnts.upload(counts.data(), counts.size() * sizeof(uint32_t));
    d_tok.upload(tok.data(), tok.size() * sizeof(uint32_t));

    struct Slab {
        kata::DeviceBuffer data;
        kata::DeviceBuffer ptrs;
    };
    auto make_slab = [&](const std::vector<float> & wf, size_t rows, size_t cols) {
        const size_t slab_bytes = rows * cols * 2;
        std::vector<uint8_t> all(n_exp * slab_bytes);
        for (size_t e = 0; e < n_exp; ++e)
            for (size_t r = 0; r < rows; ++r)
                for (size_t c = 0; c < cols; ++c) {
                    const float v = wf[(e * rows + r) * cols + c];
                    const uint16_t bits = bf16_bits_of(v);
                    const size_t off = e * slab_bytes + (r * cols + c) * 2;
                    all[off] = static_cast<uint8_t>(bits & 0xFFu);
                    all[off + 1] = static_cast<uint8_t>(bits >> 8);
                }
        Slab out{gpu->alloc_buffer(all.size()), gpu->alloc_buffer(n_exp * sizeof(void *))};
        out.data.upload(all.data(), all.size());
        std::vector<const void *> ptrs(n_exp);
        uint8_t * base = static_cast<uint8_t *>(out.data.data());
        for (size_t e = 0; e < n_exp; ++e) ptrs[e] = base + e * slab_bytes;
        out.ptrs.upload(ptrs.data(), ptrs.size() * sizeof(void *));
        return out;
    };

    const size_t rows_gu = 96, cols_gu = 512;
    std::vector<float> wg_f(n_exp * rows_gu * cols_gu), wu_f(n_exp * rows_gu * cols_gu);
    for (size_t e = 0; e < n_exp; ++e)
        for (size_t r = 0; r < rows_gu; ++r)
            for (size_t c = 0; c < cols_gu; ++c) {
                wg_f[(e * rows_gu + r) * cols_gu + c] =
                    0.25f * static_cast<float>(1 + ((e * 3 + r * 5 + c * 7) % 4));
                wu_f[(e * rows_gu + r) * cols_gu + c] =
                    0.25f * static_cast<float>(1 + ((e * 5 + r * 3 + c * 11 + 1) % 4));
            }
    Slab g_slab = make_slab(wg_f, rows_gu, cols_gu);
    Slab u_slab = make_slab(wu_f, rows_gu, cols_gu);

    std::vector<float> x(m * cols_gu);
    for (size_t t = 0; t < m; ++t)
        for (size_t c = 0; c < cols_gu; ++c)
            x[t * cols_gu + c] = 0.25f * static_cast<float>(1 + ((t * 7 + c) % 4));
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    dx.upload(x.data(), x.size() * sizeof(float));
    auto dout_gu = gpu->alloc_buffer(pairs * rows_gu * sizeof(float));
    gpu->moe_prefill_gate_up_silu(
        {30, n_exp, max_cnt, rows_gu, cols_gu,
         static_cast<void *>(dout_gu.data()),
         static_cast<const void * const *>(g_slab.ptrs.data()),
         static_cast<const void * const *>(u_slab.ptrs.data()),
         static_cast<const void *>(dx.data()),
         static_cast<const uint32_t *>(d_tok.data()),
         static_cast<const uint32_t *>(d_offs.data()),
         static_cast<const uint32_t *>(d_cnts.data()), false, false, true});
    gpu->synchronize();
    std::vector<float> got_gu(pairs * rows_gu);
    dout_gu.download(got_gu.data(), got_gu.size() * sizeof(float));
    for (size_t e = 0; e < n_exp; ++e) {
        for (size_t j = 0; j < counts[e]; ++j) {
            const size_t pair = offsets[e] + j;
            const size_t t = tok[pair];
            for (size_t r = 0; r < rows_gu; ++r) {
                double dg = 0.0, du = 0.0;
                for (size_t c = 0; c < cols_gu; ++c) {
                    const double xv = x[t * cols_gu + c];
                    dg += static_cast<double>(wg_f[(e * rows_gu + r) * cols_gu + c]) * xv;
                    du += static_cast<double>(wu_f[(e * rows_gu + r) * cols_gu + c]) * xv;
                }
                const float gf = static_cast<float>(dg);
                const float ref = (gf / (1.0f + std::exp(-gf))) * static_cast<float>(du);
                EXPECT_NEAR(got_gu[pair * rows_gu + r], ref,
                            5e-5f * std::max(1.0f, std::fabs(ref)))
                    << "gate_up e=" << e << " pair=" << pair << " row=" << r;
            }
        }
    }
    if (::testing::Test::HasFailure()) return;

    const size_t rows_d = 80, cols_d = 512;
    std::vector<float> wd_f(n_exp * rows_d * cols_d);
    for (size_t e = 0; e < n_exp; ++e)
        for (size_t r = 0; r < rows_d; ++r)
            for (size_t c = 0; c < cols_d; ++c)
                wd_f[(e * rows_d + r) * cols_d + c] =
                    0.25f * static_cast<float>(1 + ((e * 7 + r * 3 + c * 5 + 2) % 4));
    Slab d_slab = make_slab(wd_f, rows_d, cols_d);
    std::vector<float> xpair(pairs * cols_d);
    for (size_t i = 0; i < xpair.size(); ++i) {
        const size_t p = i / cols_d, c = i % cols_d;
        xpair[i] = 0.25f * static_cast<float>(1 + ((p * 3 + c * 2 + 1) % 4));
    }
    auto dxp = gpu->alloc_buffer(xpair.size() * sizeof(float));
    dxp.upload(xpair.data(), xpair.size() * sizeof(float));
    auto dout_d = gpu->alloc_buffer(pairs * rows_d * sizeof(float));
    gpu->moe_prefill_gemm(
        {30, n_exp, max_cnt, rows_d, cols_d,
         static_cast<float *>(dout_d.data()),
         static_cast<const void * const *>(d_slab.ptrs.data()),
         static_cast<const void *>(dxp.data()),
         static_cast<const uint32_t *>(d_offs.data()),
         static_cast<const uint32_t *>(d_cnts.data()), true, false, nullptr, true});
    gpu->synchronize();
    std::vector<float> got_d(pairs * rows_d);
    dout_d.download(got_d.data(), got_d.size() * sizeof(float));
    for (size_t e = 0; e < n_exp; ++e) {
        for (size_t j = 0; j < counts[e]; ++j) {
            const size_t pair = offsets[e] + j;
            for (size_t r = 0; r < rows_d; ++r) {
                double ref = 0.0;
                for (size_t c = 0; c < cols_d; ++c)
                    ref += static_cast<double>(wd_f[(e * rows_d + r) * cols_d + c]) *
                           xpair[pair * cols_d + c];
                const float rf = static_cast<float>(ref);
                EXPECT_NEAR(got_d[pair * rows_d + r], rf,
                            5e-5f * std::max(1.0f, std::fabs(rf)))
                    << "down e=" << e << " pair=" << pair << " row=" << r;
            }
        }
    }
    // FP16 activation/output gate/up path: input conversion happens once and
    // the output is rounded once, matching the f32 path's down-kernel input.
    {
        std::vector<_Float16> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) xh[i] = static_cast<_Float16>(x[i]);
        auto dxh = gpu->alloc_buffer(xh.size() * sizeof(_Float16));
        dxh.upload(xh.data(), xh.size() * sizeof(_Float16));
        auto dout_h = gpu->alloc_buffer(pairs * rows_gu * sizeof(_Float16));
        gpu->moe_prefill_gate_up_silu(
            {30, n_exp, max_cnt, rows_gu, cols_gu,
             static_cast<void *>(dout_h.data()),
             static_cast<const void * const *>(g_slab.ptrs.data()),
             static_cast<const void * const *>(u_slab.ptrs.data()),
             static_cast<const void *>(dxh.data()),
             static_cast<const uint32_t *>(d_tok.data()),
             static_cast<const uint32_t *>(d_offs.data()),
             static_cast<const uint32_t *>(d_cnts.data()), true, true, true});
        gpu->synchronize();
        std::vector<_Float16> got_h(pairs * rows_gu);
        dout_h.download(got_h.data(), got_h.size() * sizeof(_Float16));
        for (size_t i = 0; i < got_h.size(); ++i)
            EXPECT_EQ(got_h[i], static_cast<_Float16>(got_gu[i])) << "i=" << i;
    }
}

TEST(HipKernels, QsaBlockScoresWmmaMatchesLegacyWithinFp16Tol) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr int nq = 9, H = 4, D = 128;
    const int pos0 = 193, max_blocks = 70, stride = 80;
    std::mt19937 rng(9917);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> q(static_cast<size_t>(nq) * H * D);
    std::vector<float> pooled(static_cast<size_t>(max_blocks) * D);
    for (float & v : q) v = dist(rng);
    for (float & v : pooled) v = dist(rng);
    auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
    auto dp = gpu->alloc_buffer(pooled.size() * sizeof(float));
    dq.upload(q.data(), q.size() * sizeof(float));
    dp.upload(pooled.data(), pooled.size() * sizeof(float));
    const std::vector<float> sentinel(static_cast<size_t>(nq) * stride, 12345.0f);
    auto dl = gpu->alloc_buffer(sentinel.size() * sizeof(float));
    auto dw = gpu->alloc_buffer(sentinel.size() * sizeof(float));
    dl.upload(sentinel.data(), sentinel.size() * sizeof(float));
    dw.upload(sentinel.data(), sentinel.size() * sizeof(float));
    gpu->qsa_block_scores({static_cast<const float *>(dq.data()),
                           static_cast<const float *>(dp.data()),
                           static_cast<float *>(dl.data()), nq, pos0,
                           static_cast<size_t>(stride), static_cast<size_t>(max_blocks),
                           true, false});
    gpu->qsa_block_scores({static_cast<const float *>(dq.data()),
                           static_cast<const float *>(dp.data()),
                           static_cast<float *>(dw.data()), nq, pos0,
                           static_cast<size_t>(stride), static_cast<size_t>(max_blocks),
                           false, true});
    gpu->synchronize();
    std::vector<float> leg(sentinel.size()), wm(sentinel.size());
    dl.download(leg.data(), leg.size() * sizeof(float));
    dw.download(wm.data(), wm.size() * sizeof(float));
    for (int qq = 0; qq < nq; ++qq) {
        const int n_vis = (pos0 + qq + 1) / 4;
        for (int b = 0; b < stride; ++b) {
            const size_t i = static_cast<size_t>(qq) * stride + b;
            if (b < max_blocks && b < n_vis) {
                EXPECT_NEAR(wm[i], leg[i], 4e-2f * std::max(1.0f, std::fabs(leg[i])))
                    << "q=" << qq << " b=" << b;
            } else if (b < max_blocks) {
                EXPECT_EQ(wm[i], -1e30f) << "q=" << qq << " b=" << b;
            } else {
                EXPECT_EQ(wm[i], 12345.0f) << "stride tail q=" << qq << " b=" << b;
            }
        }
    }
}

TEST(HipKernels, QsaIndexerF16ProjectionMatchesBf16Kernel) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr int m = 64, rows = 32, cols = 256;
    std::mt19937 rng(3187);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(m * cols);
    for (float & v : x) v = dist(rng);
    std::vector<float> wf(rows * cols);
    std::vector<uint16_t> wb(rows * cols);
    for (size_t i = 0; i < wf.size(); ++i) {
        wf[i] = dist(rng);
        uint32_t bits;
        std::memcpy(&bits, &wf[i], 4);
        bits += 0x8000u + ((bits >> 16) & 1u);   // round-to-nearest-even to BF16
        wb[i] = static_cast<uint16_t>(bits >> 16);
    }
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dxr = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dwb = gpu->alloc_buffer(wb.size() * sizeof(uint16_t));
    auto dwf = gpu->alloc_buffer(wb.size() * sizeof(uint16_t));
    auto dob = gpu->alloc_buffer(rows * m * sizeof(float));
    auto dof = gpu->alloc_buffer(rows * m * sizeof(float));
    auto dscr = gpu->alloc_buffer((rows * cols + m * cols) * sizeof(uint16_t));
    dx.upload(x.data(), x.size() * sizeof(float));
    dwb.upload(wb.data(), wb.size() * sizeof(uint16_t));
    gpu->qsa_bf16_round({static_cast<const float *>(dx.data()),
                         static_cast<float *>(dxr.data()), x.size()});
    gpu->dequant_to_f16(30, dwb.data(), dwf.data(), wb.size());
    gpu->qsa_bf16_proj({static_cast<const float *>(dxr.data()), dwb.data(),
                        static_cast<float *>(dob.data()), m, rows, cols, true});
    gpu->gemm_typed_f32(60, {static_cast<size_t>(m), static_cast<size_t>(rows),
                             static_cast<size_t>(cols), static_cast<float *>(dof.data()),
                             dwf.data(), dxr.data(), dscr.data()});
    gpu->synchronize();
    std::vector<float> ob(m * rows), of(m * rows);
    dob.download(ob.data(), ob.size() * sizeof(float));
    dof.download(of.data(), of.size() * sizeof(float));
    double max_rel = 0.0;
    for (size_t i = 0; i < ob.size(); ++i) {
        const double d = std::fabs(double(of[i]) - double(ob[i]));
        max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(double(ob[i]))));
    }
    EXPECT_LT(max_rel, 2e-2);
}

TEST(HipKernels, DequantKQuantF16MatchesCpuReference) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(991);
    std::uniform_int_distribution<int> ud(0, 255);
    constexpr int nb = 4, n = nb * 256;
    _Float16 dh = static_cast<_Float16>(0.01f);
    uint16_t db;
    std::memcpy(&db, &dh, 2);
    auto check = [&](uint32_t ty, size_t block_size, auto fill_block, auto dequant_cpu) {
        std::vector<uint8_t> raw(nb * block_size);
        for (auto & v : raw) v = static_cast<uint8_t>(ud(rng));
        fill_block(raw);
        std::vector<float> ref(n);
        dequant_cpu(reinterpret_cast<const void *>(raw.data()), ref.data());
        auto dr = gpu->alloc_buffer(raw.size());
        auto do16 = gpu->alloc_buffer(n * sizeof(uint16_t));
        dr.upload(raw.data(), raw.size());
        gpu->dequant_to_f16(ty, dr.data(), do16.data(), n);
        gpu->synchronize();
        std::vector<uint16_t> got(n);
        do16.download(got.data(), got.size() * sizeof(uint16_t));
        for (int i = 0; i < n; ++i) {
            _Float16 hv;
            std::memcpy(&hv, &got[i], 2);
            const float want = static_cast<float>(static_cast<_Float16>(ref[i]));
            EXPECT_NEAR(static_cast<float>(hv), want, 1e-4f * std::max(1.0f, std::fabs(want)))
                << "type=" << ty << " i=" << i;
        }
    };
    check(12, sizeof(kata::block_q4_K), [&](std::vector<uint8_t> & raw) {
        auto * b = reinterpret_cast<kata::block_q4_K *>(raw.data());
        for (int i = 0; i < nb; ++i) { b[i].d = db; b[i].dmin = db; }
    }, [&](const void * p, float * y) {
        kata::dequantize_row_q4_K(static_cast<const kata::block_q4_K *>(p), y, n);
    });
    check(14, sizeof(kata::block_q6_K), [&](std::vector<uint8_t> & raw) {
        auto * b = reinterpret_cast<kata::block_q6_K *>(raw.data());
        for (int i = 0; i < nb; ++i) b[i].d = db;
    }, [&](const void * p, float * y) {
        kata::dequantize_row_q6_K(static_cast<const kata::block_q6_K *>(p), y, n);
    });
    check(13, sizeof(kata::block_q5_K), [&](std::vector<uint8_t> & raw) {
        auto * b = reinterpret_cast<kata::block_q5_K *>(raw.data());
        for (int i = 0; i < nb; ++i) { b[i].d = db; b[i].dmin = db; }
    }, [&](const void * p, float * y) {
        kata::dequantize_row_q5_K(static_cast<const kata::block_q5_K *>(p), y, n);
    });
    check(23, sizeof(kata::block_iq4_xs), [&](std::vector<uint8_t> & raw) {
        auto * b = reinterpret_cast<kata::block_iq4_xs *>(raw.data());
        for (int i = 0; i < nb; ++i) b[i].d = db;
    }, [&](const void * p, float * y) {
        kata::dequantize_row_iq4_xs(static_cast<const kata::block_iq4_xs *>(p), y, n);
    });
}

// The flash group-8 attention prefill kernel must handle partial 4-token tiles,
// pos0 > 0 and the causal limit for every token, not just the final row.
TEST(HipKernels, AttnPrefillFlashCoversPartialTilesAndPos0) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const kata::Backend & cpu = kata::cpu_backend();

    const size_t n_heads = 16, n_kv_heads = 2, head_dim = 256, n_ctx = 96;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t kv_stride = n_kv_heads * head_dim;
    const struct Case { size_t m, pos0; } cases[] = {
        {1, 0}, {1, 7}, {4, 3}, {5, 1}, {7, 2}, {17, 9}, {33, 20},
    };
    for (const Case & cs : cases) {
        const size_t m = cs.m, pos0 = cs.pos0, total = pos0 + m;
        std::mt19937 rng(91000 + pos0 * 31 + m);
        std::uniform_int_distribution<int> grid(-128, 128);
        auto rv = [&]() { return static_cast<float>(grid(rng)) / 256.0f; };
        std::vector<float> k_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
        std::vector<float> v_cpu(n_kv_heads * n_ctx * head_dim, 0.0f);
        std::vector<float> sk(total * kv_stride), sv(total * kv_stride);
        std::vector<float> q(m * n_heads * head_dim);
        for (float & v : sk) v = rv();
        for (float & v : sv) v = rv();
        for (float & v : q) v = rv();
        for (size_t p = 0; p < total; ++p)
            cpu.write_kv({k_cpu.data(), v_cpu.data(), p, n_ctx, n_kv_heads, head_dim,
                          sk.data() + p * kv_stride, sv.data() + p * kv_stride});
        const size_t kv_elems = n_kv_heads * n_ctx * head_dim;
        auto dk = gpu->alloc_buffer(kv_elems * 2);
        auto dv = gpu->alloc_buffer(kv_elems * 2);
        auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
        auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
        dk.zero();
        dv.zero();
        dsk.upload(sk.data(), sk.size() * sizeof(float));
        dsv.upload(sv.data(), sv.size() * sizeof(float));
        gpu->write_kv_batch({dk.data(), dv.data(), 0, total, n_ctx, n_kv_heads, head_dim,
                             static_cast<const float *>(dsk.data()),
                             static_cast<const float *>(dsv.data()),
                             kata::KvDtype::Fp16, nullptr, nullptr});
        auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
        auto dout = gpu->alloc_buffer(q.size() * sizeof(float));
        dq.upload(q.data(), q.size() * sizeof(float));
        gpu->attn_prefill({static_cast<const float *>(dq.data()), dk.data(), dv.data(),
                           pos0, m, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                           static_cast<float *>(dout.data()), kata::KvDtype::Fp16,
                           nullptr, nullptr});
        gpu->synchronize();
        std::vector<float> got(q.size());
        dout.download(got.data(), got.size() * sizeof(float));
        std::vector<float> want(n_heads * head_dim);
        for (size_t t = 0; t < m; ++t) {
            cpu.attn_decode({q.data() + t * n_heads * head_dim, k_cpu.data(), v_cpu.data(),
                             pos0 + t + 1, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                             want.data()});
            for (size_t i = 0; i < want.size(); ++i) {
                EXPECT_NEAR(got[t * n_heads * head_dim + i], want[i], 2e-4f)
                    << "m=" << m << " pos0=" << pos0 << " t=" << t << " i=" << i;
            }
        }
        if (::testing::Test::HasFailure()) return;
    }
}

TEST(HipKernels, AttnPrefillDenseWmmaInt4MatchesScalar) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr size_t n_heads = 16, n_kv_heads = 2, head_dim = 256;
    const size_t m = 1024, n_ctx = 1024, kv_stride = n_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::mt19937 rng(77123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> q(m * n_heads * head_dim);
    std::vector<float> sk(m * kv_stride), sv(m * kv_stride);
    for (float & v : q) v = dist(rng);
    for (float & v : sk) v = dist(rng);
    for (float & v : sv) v = dist(rng);
    auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
    auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
    auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
    dq.upload(q.data(), q.size() * sizeof(float));
    dsk.upload(sk.data(), sk.size() * sizeof(float));
    dsv.upload(sv.data(), sv.size() * sizeof(float));
    auto dk = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 2));
    auto dv = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 2));
    auto dks = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 32) * 2);
    auto dvs = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 32) * 2);
    gpu->write_kv_batch({dk.data(), dv.data(), 0, m, n_ctx, n_kv_heads, head_dim,
                         static_cast<const float *>(dsk.data()),
                         static_cast<const float *>(dsv.data()),
                         kata::KvDtype::Int4, dks.data(), dvs.data()});
    auto dout_s = gpu->alloc_buffer(q.size() * sizeof(float));
    auto dout_w = gpu->alloc_buffer(q.size() * sizeof(float));
    gpu->attn_prefill({static_cast<const float *>(dq.data()), dk.data(), dv.data(),
                       0, m, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                       static_cast<float *>(dout_s.data()), kata::KvDtype::Int4,
                       dks.data(), dvs.data(), false});
    gpu->attn_prefill({static_cast<const float *>(dq.data()), dk.data(), dv.data(),
                       0, m, n_ctx, n_heads, n_kv_heads, head_dim, scale,
                       static_cast<float *>(dout_w.data()), kata::KvDtype::Int4,
                       dks.data(), dvs.data(), true});
    gpu->synchronize();
    std::vector<float> got_s(q.size()), got_w(q.size());
    dout_s.download(got_s.data(), got_s.size() * sizeof(float));
    dout_w.download(got_w.data(), got_w.size() * sizeof(float));
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < got_s.size(); ++i) {
        const double d = std::fabs(double(got_w[i]) - double(got_s[i]));
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(double(got_s[i]))));
    }
    EXPECT_LT(max_rel, 2e-2) << "max_abs=" << max_abs;
}

namespace qsa_ref {

float round_f16_rn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = u & 0x80000000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t man = u & 0x7fffffu;
    if (exp == 0xffu) return x;
    int e = static_cast<int>(exp) - 127;
    if (e > 15) return sign ? -INFINITY : INFINITY;
    if (e < -14) {
        const double q = std::nearbyint(static_cast<double>(x) * 16777216.0);
        return static_cast<float>(q / 16777216.0);
    }
    uint32_t keep = (man | 0x800000u) >> 13;
    const uint32_t rem = (man | 0x800000u) & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (keep & 1u))) ++keep;
    if (keep == 0x800u) { keep = 0x400u; ++e; if (e > 15) return sign ? -INFINITY : INFINITY; }
    const uint32_t out = sign | (static_cast<uint32_t>(e + 127) << 23) | ((keep & 0x3ffu) << 13);
    float r;
    std::memcpy(&r, &out, 4);
    return r;
}

float bf16_round(float x) {
    uint32_t i;
    std::memcpy(&i, &x, 4);
    if ((i & 0x7fffffffu) > 0x7f800000u) {
        const uint32_t q = (i & 0xffff0000u) | 0x0040u;
        float r; std::memcpy(&r, &q, 4); return r;
    }
    i = (i + ((i >> 16) & 1u) + 0x7fffu) & 0xffff0000u;
    float r;
    std::memcpy(&r, &i, 4);
    return r;
}

float f32_from_bf16_bits(uint16_t h) {
    const uint32_t i = static_cast<uint32_t>(h) << 16;
    float r;
    std::memcpy(&r, &i, 4);
    return r;
}

void build_rope_table(size_t n_ctx, double base, size_t n_rot,
                      std::vector<float> & cos_tab, std::vector<float> & sin_tab) {
    const size_t half = n_rot / 2;
    cos_tab.assign(n_ctx * half, 0.0f);
    sin_tab.assign(n_ctx * half, 0.0f);
    std::vector<double> inv(half);
    for (size_t i = 0; i < half; ++i)
        inv[i] = std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
    for (size_t p = 0; p < n_ctx; ++p)
        for (size_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv[i];
            cos_tab[p * half + i] = static_cast<float>(std::cos(ang));
            sin_tab[p * half + i] = static_cast<float>(std::sin(ang));
        }
}

void norm_rope_q(const std::vector<float> & raw, const std::vector<float> & w,
                 const std::vector<float> & cos_tab, const std::vector<float> & sin_tab,
                 int m, int pos0, float eps, std::vector<float> & out) {
    constexpr int D = 128, H = 4, ROT = 64;
    out.assign(raw.size(), 0.0f);
    for (int t = 0; t < m; ++t) {
        for (int h = 0; h < H; ++h) {
            const size_t base_off = (static_cast<size_t>(t) * H + h) * D;
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const float v = raw[base_off + d];
                ss += static_cast<double>(v) * v;
            }
            const float scale = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
            float y[D];
            for (int d = 0; d < D; ++d) y[d] = scale * raw[base_off + d] * w[d];
            for (int d = 0; d < D; ++d) out[base_off + d] = y[d];
            for (int p = 0; p < ROT / 2; ++p) {
                const size_t tab = static_cast<size_t>(pos0 + t) * (ROT / 2) + p;
                const float c = cos_tab[tab], s = sin_tab[tab];
                const float a = y[p], b = y[p + ROT / 2];
                out[base_off + p] = a * c - b * s;
                out[base_off + p + ROT / 2] = a * s + b * c;
            }
        }
    }
}

void append_keys(const std::vector<float> & raw, const std::vector<float> & w, size_t m,
                 size_t old_n_kv, float eps, const std::vector<float> & cos_tab,
                 const std::vector<float> & sin_tab, std::vector<float> & pooled,
                 std::vector<float> & tail) {
    constexpr int D = 128, R = 4, ROT = 64;
    const size_t new_n_kv = old_n_kv + m;
    const size_t b0 = old_n_kv / R, b1 = new_n_kv / R;
    if (pooled.size() < (b1 + 1) * D) pooled.resize((b1 + 1) * D, 0.0f);
    for (size_t b = b0; b < b1; ++b) {
        float mean[D];
        for (int d = 0; d < D; ++d) {
            float sum = 0.0f;
            for (int j = 0; j < R; ++j) {
                const size_t p = b * R + j;
                const float v = (p < old_n_kv)
                    ? tail[(p & 3) * D + d]
                    : round_f16_rn(raw[(p - old_n_kv) * D + d]);
                sum = (j == 0) ? v : sum + v;
            }
            mean[d] = 0.25f * sum;
        }
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += static_cast<double>(mean[d]) * mean[d];
        const float scale = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
        float y[D];
        for (int d = 0; d < D; ++d) y[d] = scale * mean[d] * w[d];
        for (int d = 0; d < D; ++d) pooled[b * D + d] = y[d];
        for (int p = 0; p < ROT / 2; ++p) {
            const size_t tab = static_cast<size_t>(b * R) * (ROT / 2) + p;
            const float c = cos_tab[tab], s = sin_tab[tab];
            const float a = y[p], bb = y[p + ROT / 2];
            pooled[b * D + p] = a * c - bb * s;
            pooled[b * D + p + ROT / 2] = a * s + bb * c;
        }
    }
    const size_t tail_count = new_n_kv & 3;
    const size_t base_cell = new_n_kv - tail_count;
    for (size_t s = 0; s < tail_count; ++s) {
        const size_t p = base_cell + s;
        if (p < old_n_kv) continue;
        for (int d = 0; d < D; ++d)
            tail[s * D + d] = round_f16_rn(raw[(p - old_n_kv) * D + d]);
    }
}

void block_scores(const std::vector<float> & q_idx, const std::vector<float> & pooled,
                  int nq, int pos0, int stride, std::vector<float> & scores) {
    constexpr int D = 128, H = 4;
    scores.assign(static_cast<size_t>(nq) * stride, -1e30f);
    for (int q = 0; q < nq; ++q) {
        const int n_vis = (pos0 + q + 1) / 4;
        for (int b = 0; b < n_vis; ++b) {
            double sum = 0.0;
            for (int h = 0; h < H; ++h) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += static_cast<double>(pooled[b * D + d]) *
                           q_idx[(static_cast<size_t>(q) * H + h) * D + d];
                sum += std::max(0.0, dot);
            }
            scores[static_cast<size_t>(q) * stride + b] = static_cast<float>(sum);
        }
    }
}

void select_cells(const std::vector<float> & scores, int nq, int pos0, int stride,
                  std::vector<std::vector<int32_t>> & ids) {
    ids.resize(nq);
    for (int q = 0; q < nq; ++q) {
        const int n_kv = pos0 + q + 1;
        const int width = std::min(n_kv, 1027);
        const int n_vis = n_kv / 4;
        const int tail_count = n_kv & 3;
        std::vector<std::pair<float, int32_t>> cells;
        cells.reserve(n_kv);
        for (int b = 0; b < n_vis; ++b) {
            const float s = scores[static_cast<size_t>(q) * stride + b];
            for (int j = 0; j < 4; ++j) cells.push_back({s, b * 4 + j});
        }
        for (int j = 0; j < tail_count; ++j) cells.push_back({1e9f, n_vis * 4 + j});
        std::sort(cells.begin(), cells.end(), [](const auto & a, const auto & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        cells.resize(width);
        ids[q].resize(width);
        for (int i = 0; i < width; ++i) ids[q][i] = cells[i].second;
        std::sort(ids[q].begin(), ids[q].end());
    }
}

} // namespace qsa_ref

TEST(HipKernels, QsaBf16ProjectionRoundsActivationToBf16) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(31337);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    const size_t rows = 128, cols = 2048, m = 3;
    std::vector<uint16_t> w(rows * cols);
    for (size_t i = 0; i < w.size(); ++i) {
        const float v = dist(rng);
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        bits = (bits + ((bits >> 16) & 1u) + 0x7fffu) & 0xffff0000u;
        w[i] = static_cast<uint16_t>(bits >> 16);
    }
    std::vector<float> x(m * cols);
    for (float & v : x) v = dist(rng);
    std::vector<float> want_bf16(m * rows, 0.0f), want_f32(m * rows, 0.0f);
    for (size_t t = 0; t < m; ++t)
        for (size_t o = 0; o < rows; ++o) {
            double ab = 0.0, af = 0.0;
            for (size_t i = 0; i < cols; ++i) {
                const double wv = qsa_ref::f32_from_bf16_bits(w[o * cols + i]);
                ab += wv * static_cast<double>(qsa_ref::bf16_round(x[t * cols + i]));
                af += wv * static_cast<double>(x[t * cols + i]);
            }
            want_bf16[t * rows + o] = static_cast<float>(ab);
            want_f32[t * rows + o] = static_cast<float>(af);
        }
    auto dw = gpu->alloc_buffer(w.size() * sizeof(uint16_t));
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(want_bf16.size() * sizeof(float));
    dw.upload(w.data(), w.size() * sizeof(uint16_t));
    dx.upload(x.data(), x.size() * sizeof(float));
    gpu->qsa_bf16_proj({static_cast<const float *>(dx.data()), dw.data(),
                        static_cast<float *>(dout.data()), m, rows, cols});
    gpu->synchronize();
    std::vector<float> got(want_bf16.size());
    dout.download(got.data(), got.size() * sizeof(float));
    double max_bf16_err = 0.0, max_f32_diff = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_bf16_err = std::max(max_bf16_err, std::abs(static_cast<double>(got[i]) - want_bf16[i]));
        max_f32_diff = std::max(max_f32_diff, std::abs(static_cast<double>(got[i]) - want_f32[i]));
        EXPECT_NEAR(got[i], want_bf16[i], std::max(2e-3f, 2e-5f * std::abs(want_bf16[i])));
    }
    EXPECT_GT(max_f32_diff, 1e-2) << "test data must distinguish BF16-rounded from f32 activations";
    (void)max_bf16_err;

    // Pre-rounding the activation once must produce bitwise-identical outputs.
    auto dxr = gpu->alloc_buffer(x.size() * sizeof(float));
    auto dout2 = gpu->alloc_buffer(want_bf16.size() * sizeof(float));
    gpu->qsa_bf16_round({static_cast<const float *>(dx.data()),
                         static_cast<float *>(dxr.data()), x.size()});
    gpu->qsa_bf16_proj({static_cast<const float *>(dxr.data()), dw.data(),
                        static_cast<float *>(dout2.data()), m, rows, cols, true});
    gpu->synchronize();
    std::vector<float> xr(x.size()), got2(want_bf16.size());
    dxr.download(xr.data(), xr.size() * sizeof(float));
    dout2.download(got2.data(), got2.size() * sizeof(float));
    for (size_t i = 0; i < x.size(); ++i) {
        const float want = qsa_ref::bf16_round(x[i]);
        EXPECT_EQ(std::memcmp(&xr[i], &want, sizeof(float)), 0)
            << "bf16_round mismatch i=" << i;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_EQ(std::memcmp(&got[i], &got2[i], sizeof(float)), 0)
            << "pre-rounded proj mismatch i=" << i;
    }

    // Batched prefill path (m >= 64) uses the exact tiled kernel when
    // activations are pre-rounded.
    {
        const size_t mb = 64;
        std::vector<float> xb(mb * cols);
        for (float & v : xb) v = dist(rng);
        std::vector<float> want(mb * rows, 0.0f);
        for (size_t t = 0; t < mb; ++t)
            for (size_t o = 0; o < rows; ++o) {
                double acc = 0.0;
                for (size_t i = 0; i < cols; ++i)
                    acc += static_cast<double>(qsa_ref::f32_from_bf16_bits(w[o * cols + i])) *
                           static_cast<double>(qsa_ref::bf16_round(xb[t * cols + i]));
                want[t * rows + o] = static_cast<float>(acc);
            }
        auto dxb = gpu->alloc_buffer(xb.size() * sizeof(float));
        auto dxbr = gpu->alloc_buffer(xb.size() * sizeof(float));
        auto doutb = gpu->alloc_buffer(want.size() * sizeof(float));
        dxb.upload(xb.data(), xb.size() * sizeof(float));
        gpu->qsa_bf16_round({static_cast<const float *>(dxb.data()),
                             static_cast<float *>(dxbr.data()), xb.size()});
        gpu->qsa_bf16_proj({static_cast<const float *>(dxbr.data()), dw.data(),
                            static_cast<float *>(doutb.data()), mb, rows, cols, true});
        gpu->synchronize();
        std::vector<float> gotb(want.size());
        doutb.download(gotb.data(), gotb.size() * sizeof(float));
        for (size_t i = 0; i < gotb.size(); ++i)
            EXPECT_NEAR(gotb[i], want[i], std::max(2e-3f, 2e-5f * std::abs(want[i])))
                << "batched bf16 proj idx=" << i;
    }

    // Compare naive per-token projection against the exact tiled fast path on
    // the real prefill batch shape (m=2048) for rows=128 and rows=512.
    for (size_t rows : {size_t(128), size_t(512)}) {
        const size_t mb = 2048;
        std::vector<uint16_t> wb(rows * cols);
        for (size_t i = 0; i < wb.size(); ++i) {
            const float v = dist(rng);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            bits = (bits + ((bits >> 16) & 1u) + 0x7fffu) & 0xffff0000u;
            wb[i] = static_cast<uint16_t>(bits >> 16);
        }
        std::vector<float> xb(mb * cols);
        for (float & v : xb) v = dist(rng);
        auto dwb = gpu->alloc_buffer(wb.size() * sizeof(uint16_t));
        auto dxb = gpu->alloc_buffer(xb.size() * sizeof(float));
        auto dxbr = gpu->alloc_buffer(xb.size() * sizeof(float));
        auto dnaive = gpu->alloc_buffer(mb * rows * sizeof(float));
        auto dtiled = gpu->alloc_buffer(mb * rows * sizeof(float));
        dwb.upload(wb.data(), wb.size() * sizeof(uint16_t));
        dxb.upload(xb.data(), xb.size() * sizeof(float));
        gpu->qsa_bf16_round({static_cast<const float *>(dxb.data()),
                             static_cast<float *>(dxbr.data()), xb.size()});
        gpu->qsa_bf16_proj({static_cast<const float *>(dxbr.data()), dwb.data(),
                            static_cast<float *>(dnaive.data()), mb, rows, cols, false});
        gpu->qsa_bf16_proj({static_cast<const float *>(dxbr.data()), dwb.data(),
                            static_cast<float *>(dtiled.data()), mb, rows, cols, true});
        gpu->synchronize();
        std::vector<float> na(mb * rows), tiled(mb * rows);
        dnaive.download(na.data(), na.size() * sizeof(float));
        dtiled.download(tiled.data(), tiled.size() * sizeof(float));
        size_t diffs = 0;
        double max_abs = 0.0;
        for (size_t i = 0; i < na.size(); ++i) {
            if (std::memcmp(&tiled[i], &na[i], sizeof(float)) != 0) {
                ++diffs;
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(tiled[i]) - na[i]));
            }
        }
        EXPECT_EQ(diffs, 0u) << "rows=" << rows << " max_abs=" << max_abs;
        RecordProperty("tiled_naive_bit_diffs_rows" + std::to_string(rows), diffs);
    }
}

TEST(HipKernels, RopeTableHighPositionUsesExactRow) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const size_t n_ctx = 131072;
    const size_t pos = n_ctx - 1;
    const size_t half = 32;
    std::vector<float> cos_tab(n_ctx * half, 0.0f), sin_tab(n_ctx * half, 0.0f);
    const double base = 1e7, n_rot = 64.0;
    for (size_t p = 0; p < half; ++p) {
        const double inv = std::pow(base, -2.0 * static_cast<double>(p) / n_rot);
        const double ang = static_cast<double>(pos) * inv;
        cos_tab[pos * half + p] = static_cast<float>(std::cos(ang));
        sin_tab[pos * half + p] = static_cast<float>(std::sin(ang));
    }
    const size_t nh = 2, hd = 256, nx = 1;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x(nx * nh * hd), want(nx * nh * hd);
    for (float & v : x) v = dist(rng);
    want = x;
    for (size_t h = 0; h < nh; ++h) {
        float * r = want.data() + h * hd;
        for (size_t p = 0; p < half; ++p) {
            const size_t tab = pos * half + p;
            const float c = cos_tab[tab], s = sin_tab[tab];
            const float a = r[p], b = r[p + 32];
            r[p] = a * c - b * s;
            r[p + 32] = a * s + b * c;
        }
    }
    auto dcos = gpu->alloc_buffer(cos_tab.size() * sizeof(float));
    auto dsin = gpu->alloc_buffer(sin_tab.size() * sizeof(float));
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    dcos.upload(cos_tab.data(), cos_tab.size() * sizeof(float));
    dsin.upload(sin_tab.data(), sin_tab.size() * sizeof(float));
    dx.upload(x.data(), x.size() * sizeof(float));
    gpu->rope_partial_neox_table({static_cast<const float *>(dcos.data()),
                                  static_cast<const float *>(dsin.data()),
                                  static_cast<float *>(dx.data()), nx, nh, hd, 64, pos});
    gpu->synchronize();
    std::vector<float> got(x.size());
    dx.download(got.data(), got.size() * sizeof(float));
    for (size_t i = 0; i < got.size(); ++i)
        EXPECT_NEAR(got[i], want[i], 2e-6f) << "i=" << i;
}

TEST(HipKernels, QsaIndexerPoolingNormRopeAndBlockScoresMatchCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr size_t D = 128, H = 4;
    const float eps = 1e-6f, base = 1e7f;
    const size_t rope_ctx = 64;
    std::vector<float> cos_tab, sin_tab;
    qsa_ref::build_rope_table(rope_ctx, base, 64, cos_tab, sin_tab);
    auto dcos = gpu->alloc_buffer(cos_tab.size() * sizeof(float));
    auto dsin = gpu->alloc_buffer(sin_tab.size() * sizeof(float));
    dcos.upload(cos_tab.data(), cos_tab.size() * sizeof(float));
    dsin.upload(sin_tab.data(), sin_tab.size() * sizeof(float));
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> w_k(D), w_q(D);
    for (float & v : w_k) v = 0.5f + std::abs(dist(rng));
    for (float & v : w_q) v = 0.5f + std::abs(dist(rng));

    // Append in uneven chunks so block completions span chunk boundaries.
    const std::vector<size_t> chunks = {1, 3, 5, 7, 13, 8, 2, 9};
    const size_t total = 48;
    std::vector<float> raw_all(total * D);
    for (float & v : raw_all) v = dist(rng);
    auto dw_k = gpu->alloc_buffer(D * sizeof(float));
    dw_k.upload(w_k.data(), D * sizeof(float));
    const size_t max_blocks = total / 4 + 2;
    auto dpooled = gpu->alloc_buffer(max_blocks * D * sizeof(float));
    auto dtail = gpu->alloc_buffer(4 * D * sizeof(float));
    auto draw = gpu->alloc_buffer(total * D * sizeof(float));
    draw.upload(raw_all.data(), raw_all.size() * sizeof(float));

    std::vector<float> pooled_cpu(max_blocks * D, 0.0f);
    std::vector<float> tail_cpu(4 * D, 0.0f);
    std::vector<float> got(max_blocks * D);
    size_t pos = 0;
    for (size_t m : chunks) {
        qsa_ref::append_keys(std::vector<float>(raw_all.begin() + pos * D,
                                                raw_all.begin() + (pos + m) * D),
                             w_k, m, pos, eps, cos_tab, sin_tab, pooled_cpu, tail_cpu);
        gpu->qsa_append_keys({static_cast<const float *>(draw.data()) + pos * D,
                              static_cast<const float *>(dw_k.data()),
                              static_cast<const float *>(dcos.data()),
                              static_cast<const float *>(dsin.data()),
                              static_cast<float *>(dpooled.data()),
                              static_cast<float *>(dtail.data()), m, pos, eps});
        gpu->synchronize();
        const size_t done_blocks = (pos + m) / 4;
        if (done_blocks > 0) {
            dpooled.download(got.data(), done_blocks * D * sizeof(float));
            for (size_t i = 0; i < done_blocks * D; ++i) {
                EXPECT_NEAR(got[i], pooled_cpu[i], 2e-4f)
                    << "pos=" << pos << " m=" << m << " i=" << i;
            }
        }
        pos += m;
        if (::testing::Test::HasFailure()) return;
    }

    // q_idx norm+rope and block scores.
    constexpr int nq = 5;
    const int pos0 = 21;
    std::vector<float> qraw(nq * H * D);
    for (float & v : qraw) v = dist(rng);
    auto dqraw = gpu->alloc_buffer(qraw.size() * sizeof(float));
    auto dw_q = gpu->alloc_buffer(D * sizeof(float));
    auto dqidx = gpu->alloc_buffer(qraw.size() * sizeof(float));
    dqraw.upload(qraw.data(), qraw.size() * sizeof(float));
    dw_q.upload(w_q.data(), D * sizeof(float));
    gpu->qsa_norm_rope_q({static_cast<const float *>(dqraw.data()),
                          static_cast<const float *>(dw_q.data()),
                          static_cast<const float *>(dcos.data()),
                          static_cast<const float *>(dsin.data()),
                          static_cast<float *>(dqidx.data()), nq, pos0, eps});
    gpu->synchronize();
    std::vector<float> qwant;
    qsa_ref::norm_rope_q(qraw, w_q, cos_tab, sin_tab, nq, pos0, eps, qwant);
    std::vector<float> qgot(qraw.size());
    dqidx.download(qgot.data(), qgot.size() * sizeof(float));
    for (size_t i = 0; i < qgot.size(); ++i)
        EXPECT_NEAR(qgot[i], qwant[i], 2e-4f) << "q_idx i=" << i;
    if (::testing::Test::HasFailure()) return;

    // Attention Q/K table rotation (in place, partial 64 of 256 dims).
    {
        const size_t nx = 2, nh = 3, hd = 256, pos1 = 7;
        std::vector<float> x(nx * nh * hd);
        for (float & v : x) v = dist(rng);
        std::vector<float> want_rot = x;
        for (size_t t = 0; t < nx; ++t)
            for (size_t h = 0; h < nh; ++h) {
                float * r = want_rot.data() + (t * nh + h) * hd;
                for (size_t p = 0; p < 32; ++p) {
                    const size_t tab = (pos1 + t) * 32 + p;
                    const float c = cos_tab[tab], s = sin_tab[tab];
                    const float a = r[p], b = r[p + 32];
                    r[p] = a * c - b * s;
                    r[p + 32] = a * s + b * c;
                }
            }
        auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
        dx.upload(x.data(), x.size() * sizeof(float));
        gpu->rope_partial_neox_table({static_cast<const float *>(dcos.data()),
                                      static_cast<const float *>(dsin.data()),
                                      static_cast<float *>(dx.data()), nx, nh, hd, 64, pos1});
        gpu->synchronize();
        std::vector<float> got_rot(x.size());
        dx.download(got_rot.data(), got_rot.size() * sizeof(float));
        for (size_t i = 0; i < got_rot.size(); ++i)
            EXPECT_NEAR(got_rot[i], want_rot[i], 2e-6f) << "rope i=" << i;
        if (::testing::Test::HasFailure()) return;
    }

    const int max_blocks_vis = (pos0 + nq) / 4;
    auto dscores = gpu->alloc_buffer(static_cast<size_t>(nq) * max_blocks_vis * sizeof(float));
    gpu->qsa_block_scores({static_cast<const float *>(dqidx.data()),
                           static_cast<const float *>(dpooled.data()),
                           static_cast<float *>(dscores.data()), nq, pos0,
                           max_blocks_vis, max_blocks_vis});
    gpu->synchronize();
    std::vector<float> want_scores;
    qsa_ref::block_scores(qwant, pooled_cpu, nq, pos0, max_blocks_vis, want_scores);
    std::vector<float> got_scores(want_scores.size());
    dscores.download(got_scores.data(), got_scores.size() * sizeof(float));
    for (int q = 0; q < nq; ++q) {
        const int n_vis = (pos0 + q + 1) / 4;
        for (int b = 0; b < n_vis; ++b) {
            const size_t i = static_cast<size_t>(q) * max_blocks_vis + b;
            EXPECT_NEAR(got_scores[i], want_scores[i], 2e-3f)
                << "q=" << q << " b=" << b;
        }
    }

    // Exact legacy-vs-warp4 parity: top-k ties depend on every score bit.
    // max_blocks > 64 exercises multiple grid.y warps and the untouched stride
    // tail; b >= n_vis must emit the same -1e30 sentinel in both kernels.
    {
        const int mb = 150, stride = 160;
        std::vector<float> pooled_big(static_cast<size_t>(mb) * D);
        for (float & v : pooled_big) v = dist(rng);
        auto dpb = gpu->alloc_buffer(pooled_big.size() * sizeof(float));
        dpb.upload(pooled_big.data(), pooled_big.size() * sizeof(float));
        const std::vector<float> sentinel(static_cast<size_t>(nq) * stride, 12345.0f);
        auto dleg = gpu->alloc_buffer(sentinel.size() * sizeof(float));
        auto dw4 = gpu->alloc_buffer(sentinel.size() * sizeof(float));
        dleg.upload(sentinel.data(), sentinel.size() * sizeof(float));
        dw4.upload(sentinel.data(), sentinel.size() * sizeof(float));
        const size_t mbz = static_cast<size_t>(mb), stz = static_cast<size_t>(stride);
        gpu->qsa_block_scores({static_cast<const float *>(dqidx.data()),
                               static_cast<const float *>(dpb.data()),
                               static_cast<float *>(dleg.data()), nq, pos0, stz, mbz, true});
        gpu->qsa_block_scores({static_cast<const float *>(dqidx.data()),
                               static_cast<const float *>(dpb.data()),
                               static_cast<float *>(dw4.data()), nq, pos0, stz, mbz, false});
        gpu->synchronize();
        std::vector<float> leg(sentinel.size()), w4(sentinel.size());
        dleg.download(leg.data(), leg.size() * sizeof(float));
        dw4.download(w4.data(), w4.size() * sizeof(float));
        size_t bit_diffs = 0, tail_bad = 0, stride_bad = 0;
        for (int q = 0; q < nq; ++q) {
            const int n_vis = (pos0 + q + 1) / 4;
            for (int b = 0; b < stride; ++b) {
                const size_t i = static_cast<size_t>(q) * stride + b;
                if (std::memcmp(&leg[i], &w4[i], sizeof(float)) != 0) ++bit_diffs;
                if (b < mb) {
                    if (b >= n_vis) {
                        const float want = -1e30f;
                        if (std::memcmp(&leg[i], &want, sizeof(float)) != 0 ||
                            std::memcmp(&w4[i], &want, sizeof(float)) != 0)
                            ++tail_bad;
                    }
                } else if (leg[i] != sentinel[0] || w4[i] != sentinel[0]) {
                    ++stride_bad;
                }
            }
        }
        EXPECT_EQ(bit_diffs, 0u);
        EXPECT_EQ(tail_bad, 0u);
        EXPECT_EQ(stride_bad, 0u);
        EXPECT_NE(leg[0], 12345.0f) << "visible score was not written";
        EXPECT_GT(mb, 64);
    }
}

TEST(HipKernels, QsaSelectTopkMatchesReferenceWithTiesAndBoundaryBlock) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> small(0.0f, 5.0f);

    auto run_case = [&](int nq, int pos0, int stride,
                        const std::vector<float> & scores) {
        auto dsc = gpu->alloc_buffer(scores.size() * sizeof(float));
        const int ids_stride = 1027;
        auto dids = gpu->alloc_buffer(static_cast<size_t>(nq) * ids_stride * sizeof(int32_t));
        dsc.upload(scores.data(), scores.size() * sizeof(float));
        gpu->qsa_select_topk({static_cast<const float *>(dsc.data()),
                              static_cast<int32_t *>(dids.data()), static_cast<size_t>(nq),
                              static_cast<size_t>(pos0), static_cast<size_t>(stride),
                              static_cast<size_t>(ids_stride)});
        gpu->synchronize();
        std::vector<int32_t> got(static_cast<size_t>(nq) * ids_stride, -1);
        dids.download(got.data(), got.size() * sizeof(int32_t));
        std::vector<std::vector<int32_t>> want;
        qsa_ref::select_cells(scores, nq, pos0, stride, want);
        for (int q = 0; q < nq; ++q) {
            for (size_t i = 0; i < want[q].size(); ++i) {
                EXPECT_EQ(got[static_cast<size_t>(q) * ids_stride + i], want[q][i])
                    << "nq=" << nq << " pos0=" << pos0 << " q=" << q << " i=" << i;
            }
            if (::testing::Test::HasFailure()) return;
        }
    };

    // Identity below the bound.
    {
        const int nq = 2, pos0 = 20, stride = 8;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, 0.0f);
        run_case(nq, pos0, stride, scores);
    }
    {
        const int nq = 1, pos0 = 1018, stride = 400;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, 0.0f);
        run_case(nq, pos0, stride, scores);
    }
    {
        const int nq = 1, pos0 = 1026, stride = 386;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, 0.0f);
        run_case(nq, pos0, stride, scores);
    }
    // Boundary above width: n_kv = 1028, zero tail, top 256 + boundary cells.
    {
        const int pos0 = 1027, nq = 1, stride = 258;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, -1.0f);
        for (int b = 0; b < 257; ++b) scores[b] = small(rng);
        scores[5] = 1000.0f;
        scores[17] = 900.0f;
        scores[257 - 1] = 800.0f;
        run_case(nq, pos0, stride, scores);
    }
    // Random scores with frequent ties over several tail lengths.
    {
        const int pos0 = 2198, nq = 4;
        const int stride = (pos0 + nq) / 4 + 1;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, -1e30f);
        std::uniform_int_distribution<int> bucket(0, 12);
        for (int q = 0; q < nq; ++q) {
            const int n_vis = (pos0 + q + 1) / 4;
            for (int b = 0; b < n_vis; ++b)
                scores[static_cast<size_t>(q) * stride + b] = static_cast<float>(bucket(rng));
        }
        run_case(nq, pos0, stride, scores);
    }
    // Adversarial: top 384 blocks have high IDs, the score-rank-384 boundary
    // block has a low ID, and ties at the boundary are broken by ascending ID.
    for (int tie_variant = 0; tie_variant < 2; ++tie_variant) {
        const int pos0 = 2399, nq = 1, stride = 600;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, 10.0f);
        for (int b = 0; b < 600; ++b) {
            // Exactly 384 high-score blocks (b >= 216), all above the low tie
            // blocks at b == 3 / b == 7 that sit on the rank-384 boundary.
            if (b >= 216) scores[b] = 1000.0f + static_cast<float>(b);
            else if (b == 3 || (tie_variant && b == 7)) scores[b] = 50.0f;
        }
        // Also randomize unrelated low blocks so it is not a degenerate field.
        for (int b = 0; b < 216; ++b)
            if (b != 3 && b != 7) scores[b] = small(rng);
        run_case(nq, pos0, stride, scores);
    }
    // Boundary with a nonzero tail (rem = 2): n_kv = 2101 -> n_vis 525, tail 1.
    {
        const int pos0 = 2100, nq = 1, stride = 526;
        std::vector<float> scores(static_cast<size_t>(nq) * stride, 1.0f);
        for (int b = 0; b < 525; ++b) scores[b] = small(rng);
        scores[2] = 1000.0f;
        scores[1] = -5.0f;
        run_case(nq, pos0, stride, scores);
    }
}

TEST(HipKernels, QsaSparseAttnMatchesCpuOverSelectedCells) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(5150);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t n_heads = 16, n_kv_heads = 2, head_dim = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const kata::KvDtype dtypes[] = {kata::KvDtype::Fp32, kata::KvDtype::Fp16,
                                    kata::KvDtype::Int8, kata::KvDtype::Int4};
    for (int mode = 0; mode < 4; ++mode) {
        const kata::KvDtype dtype = dtypes[mode];
        const size_t n_ctx = 2300;
        const size_t pos0 = 2196, nq = 3;
        const size_t total = pos0 + nq;
        const size_t kv_elems = n_kv_heads * n_ctx * head_dim;
        std::vector<float> k_cpu(kv_elems, 0.0f), v_cpu(kv_elems, 0.0f);
        // Head-major layout [kvh][pos][head_dim].
        for (size_t kvh = 0; kvh < n_kv_heads; ++kvh)
            for (size_t p = 0; p < total; ++p)
                for (size_t d = 0; d < head_dim; ++d) {
                    k_cpu[(kvh * n_ctx + p) * head_dim + d] = dist(rng);
                    v_cpu[(kvh * n_ctx + p) * head_dim + d] = dist(rng);
                }
        // Fill caches through write_kv_batch (Fp32 direct or Fp16 rounding).
        // write_kv_batch takes separate src_k/src_v interleaved by position.
        std::vector<float> sk(total * n_kv_heads * head_dim), sv(total * n_kv_heads * head_dim);
        for (size_t p = 0; p < total; ++p)
            for (size_t kvh = 0; kvh < n_kv_heads; ++kvh)
                for (size_t d = 0; d < head_dim; ++d) {
                    sk[(p * n_kv_heads + kvh) * head_dim + d] =
                        k_cpu[(kvh * n_ctx + p) * head_dim + d];
                    sv[(p * n_kv_heads + kvh) * head_dim + d] =
                        v_cpu[(kvh * n_ctx + p) * head_dim + d];
                }
        const size_t cache_bytes = dtype == kata::KvDtype::Int4 ? (kv_elems / 2)
                                  : dtype == kata::KvDtype::Int8 ? kv_elems
                                  : dtype == kata::KvDtype::Fp16 ? (kv_elems * 2)
                                  : (kv_elems * 4);
        const size_t scale_elems = n_kv_heads * n_ctx * (head_dim / 32);
        auto dk = gpu->alloc_buffer(cache_bytes);
        auto dv = gpu->alloc_buffer(cache_bytes);
        auto dks = gpu->alloc_buffer(scale_elems * 2);
        auto dvs = gpu->alloc_buffer(scale_elems * 2);
        auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
        auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
        dsk.upload(sk.data(), sk.size() * sizeof(float));
        dsv.upload(sv.data(), sv.size() * sizeof(float));
        const bool quantized = dtype == kata::KvDtype::Int8 || dtype == kata::KvDtype::Int4;
        gpu->write_kv_batch({dk.data(), dv.data(), 0, total, n_ctx, n_kv_heads, head_dim,
                             static_cast<const float *>(dsk.data()),
                             static_cast<const float *>(dsv.data()), dtype,
                             quantized ? dks.data() : nullptr,
                             quantized ? dvs.data() : nullptr});
        // CPU reference uses the cache values after dtype storage.
        std::vector<float> k_ref(kv_elems), v_ref(kv_elems);
        if (dtype == kata::KvDtype::Fp16) {
            for (size_t i = 0; i < kv_elems; ++i) {
                k_ref[i] = qsa_ref::round_f16_rn(k_cpu[i]);
                v_ref[i] = qsa_ref::round_f16_rn(v_cpu[i]);
            }
        } else if (quantized) {
            const int levels = dtype == kata::KvDtype::Int4 ? 7 : 127;
            for (size_t kvh = 0; kvh < n_kv_heads; ++kvh)
                for (size_t p = 0; p < total; ++p)
                    for (size_t b = 0; b < head_dim / 32; ++b) {
                        float kamax = 0.0f, vamax = 0.0f;
                        for (size_t d = 0; d < 32; ++d) {
                            const size_t i = (kvh * n_ctx + p) * head_dim + b * 32 + d;
                            kamax = std::max(kamax, std::abs(k_cpu[i]));
                            vamax = std::max(vamax, std::abs(v_cpu[i]));
                        }
                        const float ksc = kamax > 0.0f ? kamax / levels : 0.0f;
                        const float vsc = vamax > 0.0f ? vamax / levels : 0.0f;
                        const float kinv = kamax > 0.0f ? levels / kamax : 0.0f;
                        const float vinv = vamax > 0.0f ? levels / vamax : 0.0f;
                        const float kscale = qsa_ref::round_f16_rn(ksc);
                        const float vscale = qsa_ref::round_f16_rn(vsc);
                        for (size_t d = 0; d < 32; ++d) {
                            const size_t i = (kvh * n_ctx + p) * head_dim + b * 32 + d;
                            int kq = static_cast<int>(std::nearbyint(k_cpu[i] * kinv));
                            int vq = static_cast<int>(std::nearbyint(v_cpu[i] * vinv));
                            kq = std::max(-levels, std::min(levels, kq));
                            vq = std::max(-levels, std::min(levels, vq));
                            k_ref[i] = kq * kscale;
                            v_ref[i] = vq * vscale;
                        }
                    }
        } else {
            k_ref = k_cpu;
            v_ref = v_cpu;
        }
        const int ids_stride = 1027;
        std::vector<int32_t> ids(nq * ids_stride);
        for (size_t t = 0; t < nq; ++t) {
            const size_t n_kv = pos0 + t + 1;
            const size_t width = std::min<size_t>(n_kv, 1027);
            // Random subset of cells (includes sparse old positions and the tail).
            std::vector<int32_t> all(n_kv);
            for (size_t i = 0; i < n_kv; ++i) all[i] = static_cast<int32_t>(i);
            std::shuffle(all.begin(), all.end(), rng);
            all.resize(width);
            std::sort(all.begin(), all.end());
            for (size_t i = 0; i < width; ++i) ids[t * ids_stride + i] = all[i];
        }
        std::vector<float> q(nq * n_heads * head_dim);
        std::uniform_real_distribution<float> qdist(-2.0f, 2.0f);
        for (float & v : q) v = qdist(rng);
        auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
        auto dids = gpu->alloc_buffer(ids.size() * sizeof(int32_t));
        auto dout = gpu->alloc_buffer(q.size() * sizeof(float));
        dq.upload(q.data(), q.size() * sizeof(float));
        dids.upload(ids.data(), ids.size() * sizeof(int32_t));
        gpu->qsa_sparse_attn({static_cast<const float *>(dq.data()),
                              static_cast<const int32_t *>(dids.data()),
                              dk.data(), dv.data(), static_cast<float *>(dout.data()),
                              nq, pos0, static_cast<size_t>(ids_stride), n_ctx,
                              n_heads, n_kv_heads, head_dim, scale, dtype,
                              quantized ? dks.data() : nullptr,
                              quantized ? dvs.data() : nullptr});
        gpu->synchronize();
        std::vector<float> got(q.size());
        dout.download(got.data(), got.size() * sizeof(float));
        auto dilp = gpu->alloc_buffer(q.size() * sizeof(float));
        gpu->qsa_sparse_attn({static_cast<const float *>(dq.data()),
                              static_cast<const int32_t *>(dids.data()),
                              dk.data(), dv.data(), static_cast<float *>(dilp.data()),
                              nq, pos0, static_cast<size_t>(ids_stride), n_ctx,
                              n_heads, n_kv_heads, head_dim, scale, dtype,
                              quantized ? dks.data() : nullptr,
                              quantized ? dvs.data() : nullptr,
                              nullptr, false, false, false, true});
        gpu->synchronize();
        std::vector<float> got_ilp(q.size());
        dilp.download(got_ilp.data(), got_ilp.size() * sizeof(float));
        double max_ilp_diff = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(got[i]) - got_ilp[i]);
            max_ilp_diff = std::max(max_ilp_diff, diff);
            EXPECT_LE(diff, 1e-6 * std::max(1.0, std::fabs(static_cast<double>(got_ilp[i]))))
                << "mode=" << mode << " two-head vs one-head ILP differs at " << i;
        }
        RecordProperty("max_two_head_ilp_diff_mode" + std::to_string(mode), max_ilp_diff);
        if (::testing::Test::HasFailure()) return;
        // The 4-cell batched softmax changes float summation order relative to
        // the legacy per-cell online loop; require close numerical agreement.
        auto dlegacy = gpu->alloc_buffer(q.size() * sizeof(float));
        gpu->qsa_sparse_attn({static_cast<const float *>(dq.data()),
                              static_cast<const int32_t *>(dids.data()),
                              dk.data(), dv.data(), static_cast<float *>(dlegacy.data()),
                              nq, pos0, static_cast<size_t>(ids_stride), n_ctx,
                              n_heads, n_kv_heads, head_dim, scale, dtype,
                              quantized ? dks.data() : nullptr,
                              quantized ? dvs.data() : nullptr, nullptr, true});
        gpu->synchronize();
        std::vector<float> got_legacy(q.size());
        dlegacy.download(got_legacy.data(), got_legacy.size() * sizeof(float));
        for (size_t i = 0; i < got.size(); ++i) {
            EXPECT_NEAR(got[i], got_legacy[i], 1e-4f * std::max(1.0f, std::fabs(got_legacy[i])))
                << "mode=" << mode << " ILP vs legacy differs";
        }
        if (::testing::Test::HasFailure()) return;
        std::vector<float> got_wmma;
        if (dtype == kata::KvDtype::Int4) {
            auto dwmma = gpu->alloc_buffer(q.size() * sizeof(float));
            gpu->qsa_sparse_attn({static_cast<const float *>(dq.data()),
                                  static_cast<const int32_t *>(dids.data()),
                                  dk.data(), dv.data(), static_cast<float *>(dwmma.data()),
                                  nq, pos0, static_cast<size_t>(ids_stride), n_ctx,
                                  n_heads, n_kv_heads, head_dim, scale, dtype,
                                  quantized ? dks.data() : nullptr,
                                  quantized ? dvs.data() : nullptr, nullptr, false, false, true});
            gpu->synchronize();
            got_wmma.resize(q.size());
            dwmma.download(got_wmma.data(), got_wmma.size() * sizeof(float));
            for (size_t i = 0; i < got_wmma.size(); ++i) {
                EXPECT_NEAR(got_wmma[i], got_legacy[i],
                            1e-4f * std::max(1.0f, std::fabs(got_legacy[i])))
                    << "mode=" << mode << " WMMA vs legacy differs";
            }
            if (::testing::Test::HasFailure()) return;
        }
        for (size_t t = 0; t < nq; ++t) {
            const size_t n_kv = pos0 + t + 1;
            const size_t width = std::min<size_t>(n_kv, 1027);
            for (size_t h = 0; h < n_heads; ++h) {
                const size_t kvh = h / (n_heads / n_kv_heads);
                std::vector<float> sc(width);
                float mx = -1e30f;
                for (size_t j = 0; j < width; ++j) {
                    const int32_t cell = ids[t * ids_stride + j];
                    double dot = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d)
                        dot += static_cast<double>(q[(t * n_heads + h) * head_dim + d]) *
                               k_ref[(kvh * n_ctx + static_cast<size_t>(cell)) * head_dim + d];
                    sc[j] = static_cast<float>(dot) * scale;
                    mx = std::max(mx, sc[j]);
                }
                double denom = 0.0;
                for (size_t j = 0; j < width; ++j) denom += std::exp(static_cast<double>(sc[j] - mx));
                for (size_t d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t j = 0; j < width; ++j) {
                        const int32_t cell = ids[t * ids_stride + j];
                        const double w = std::exp(static_cast<double>(sc[j] - mx)) / denom;
                        acc += w * v_ref[(kvh * n_ctx + static_cast<size_t>(cell)) * head_dim + d];
                    }
                    const float ref = static_cast<float>(acc);
                    EXPECT_NEAR(got[(t * n_heads + h) * head_dim + d],
                                ref, mode == 0 ? 5e-4f : 6e-3f)
                        << "mode=" << mode << " t=" << t << " h=" << h << " d=" << d;
                    if (mode == 3) {
                        EXPECT_NEAR(got_wmma[(t * n_heads + h) * head_dim + d], ref,
                                    1e-5f * std::max(1.0f, std::fabs(ref)))
                            << "Int4 WMMA double-ref t=" << t << " h=" << h << " d=" << d;
                    }
                    if (::testing::Test::HasFailure()) return;
                }
            }
        }
    }
}

TEST(HipKernels, QsaSparseAttnWmmaInt4TailWidthsMatchLegacy) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(7788);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    constexpr size_t n_heads = 16, n_kv_heads = 2, head_dim = 256;
    constexpr size_t n_ctx = 2300, total = 2100;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t kv_elems = n_kv_heads * n_ctx * head_dim;
    std::vector<float> sk(total * n_kv_heads * head_dim), sv(total * n_kv_heads * head_dim);
    for (float & v : sk) v = dist(rng);
    for (float & v : sv) v = dist(rng);
    auto dk = gpu->alloc_buffer(kv_elems / 2);
    auto dv = gpu->alloc_buffer(kv_elems / 2);
    auto dks = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 32) * 2);
    auto dvs = gpu->alloc_buffer(n_kv_heads * n_ctx * (head_dim / 32) * 2);
    auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
    auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
    dsk.upload(sk.data(), dsk.bytes());
    dsv.upload(sv.data(), dsv.bytes());
    gpu->write_kv_batch({dk.data(), dv.data(), 0, total, n_ctx, n_kv_heads, head_dim,
                         static_cast<const float *>(dsk.data()),
                         static_cast<const float *>(dsv.data()), kata::KvDtype::Int4,
                         dks.data(), dvs.data()});
    const struct { size_t pos0, nq; } cases[] = {{0, 33}, {2032, 19}};
    for (const auto & cs : cases) {
        const size_t ids_stride = 1027;
        std::vector<int32_t> ids(cs.nq * ids_stride, 0);
        for (size_t t = 0; t < cs.nq; ++t) {
            const size_t width = std::min<size_t>(cs.pos0 + t + 1, 1027);
            for (size_t j = 0; j < width; ++j) ids[t * ids_stride + j] = static_cast<int32_t>(j);
        }
        std::vector<float> q(cs.nq * n_heads * head_dim);
        for (float & v : q) v = dist(rng) * 2.0f;
        auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
        auto dids = gpu->alloc_buffer(ids.size() * sizeof(int32_t));
        auto dout = gpu->alloc_buffer(q.size() * sizeof(float));
        auto dleg = gpu->alloc_buffer(q.size() * sizeof(float));
        auto dscalar = gpu->alloc_buffer(q.size() * sizeof(float));
        dq.upload(q.data(), dq.bytes());
        dids.upload(ids.data(), dids.bytes());
        const kata::QsaAttnArgs base{static_cast<const float *>(dq.data()),
                                     static_cast<const int32_t *>(dids.data()),
                                     dk.data(), dv.data(), nullptr,
                                     cs.nq, cs.pos0, ids_stride, n_ctx,
                                     n_heads, n_kv_heads, head_dim, scale,
                                     kata::KvDtype::Int4, dks.data(), dvs.data()};
        auto a = base;
        a.out = static_cast<float *>(dout.data());
        a.wmma_int4_sparse = true;
        gpu->qsa_sparse_attn(a);
        a.out = static_cast<float *>(dleg.data());
        a.wmma_int4_sparse = false;
        a.legacy_prefill = true;
        gpu->qsa_sparse_attn(a);
        a.out = static_cast<float *>(dscalar.data());
        a.legacy_prefill = false;
        gpu->qsa_sparse_attn(a);
        gpu->synchronize();
        std::vector<float> got(q.size()), want(q.size()), got_scalar(q.size());
        dout.download(got.data(), got.size() * sizeof(float));
        dleg.download(want.data(), want.size() * sizeof(float));
        dscalar.download(got_scalar.data(), got_scalar.size() * sizeof(float));
        for (size_t i = 0; i < got.size(); ++i) {
            EXPECT_NEAR(got[i], want[i], 1e-4f * std::max(1.0f, std::fabs(want[i])))
                << "pos0=" << cs.pos0 << " nq=" << cs.nq << " idx=" << i;
            EXPECT_NEAR(got_scalar[i], want[i], 1e-4f * std::max(1.0f, std::fabs(want[i])))
                << "scalar pos0=" << cs.pos0 << " nq=" << cs.nq << " idx=" << i;
        }
        if (::testing::Test::HasFailure()) return;
    }
}

TEST(HipKernels, MoePrefillRouteThresholdCompactsDroppedPairs) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu || !gpu->supports_device_moe()) GTEST_SKIP() << "no GPU device-MoE backend";
    const size_t m = 4, n_expert = 256, nu = 8;
    std::vector<float> logits(m * n_expert, -10.0f);
    const float top[8] = {5, 4, 3, 2, 1, 0, -1, -2};
    for (size_t t = 0; t < m; ++t)
        for (size_t e = 0; e < nu; ++e) logits[t * n_expert + e] = top[e];
    auto dlog = gpu->alloc_buffer(logits.size() * sizeof(float));
    dlog.upload(logits.data(), logits.size() * sizeof(float));
    auto dtok = gpu->alloc_buffer(m * nu * sizeof(uint32_t));
    auto didx = gpu->alloc_buffer(m * nu * sizeof(uint32_t));
    auto dw = gpu->alloc_buffer(m * nu * sizeof(float));
    auto doff = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
    auto dcnt = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
    auto dhead = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
    auto dact = gpu->alloc_buffer(sizeof(uint32_t));
    struct Result { std::vector<uint32_t> idx, cnt; std::vector<float> w; uint32_t active; };
    auto run = [&](float eps) {
        dact.zero();
        gpu->moe_prefill_route({m, n_expert, nu, false,
                                static_cast<const float *>(dlog.data()), nullptr,
                                static_cast<uint32_t *>(dtok.data()),
                                static_cast<uint32_t *>(didx.data()),
                                static_cast<float *>(dw.data()),
                                static_cast<uint32_t *>(doff.data()),
                                static_cast<uint32_t *>(dcnt.data()),
                                static_cast<uint32_t *>(dhead.data()),
                                true, eps, static_cast<uint32_t *>(dact.data())});
        gpu->synchronize();
        Result r;
        r.idx.resize(m * nu);
        r.w.resize(m * nu);
        r.cnt.resize(n_expert);
        didx.download(r.idx.data(), r.idx.size() * sizeof(uint32_t));
        dw.download(r.w.data(), r.w.size() * sizeof(float));
        dcnt.download(r.cnt.data(), r.cnt.size() * sizeof(uint32_t));
        dact.download(&r.active, sizeof(uint32_t));
        return r;
    };
    const Result base = run(0.0f);
    EXPECT_EQ(base.active, 0u);
    uint32_t base_cnt = 0;
    for (uint32_t c : base.cnt) base_cnt += c;
    EXPECT_EQ(base_cnt, m * nu);
    for (size_t t = 0; t < m; ++t) {
        float s = 0.0f;
        for (size_t k = 0; k < nu; ++k) {
            EXPECT_NE(base.idx[t * nu + k], 0xffffffffu);
            s += base.w[t * nu + k];
        }
        EXPECT_NEAR(s, 1.0f, 1e-5f);
    }
    const Result one = run(0.999f);
    EXPECT_EQ(one.active, m);
    uint32_t one_cnt = 0;
    for (uint32_t c : one.cnt) one_cnt += c;
    EXPECT_EQ(one_cnt, m);
    for (size_t t = 0; t < m; ++t) {
        EXPECT_NEAR(one.w[t * nu + 0], 1.0f, 1e-5f);
        EXPECT_LT(one.idx[t * nu + 0], 0xffffffffu);
        for (size_t k = 1; k < nu; ++k) {
            EXPECT_EQ(one.idx[t * nu + k], 0xffffffffu);
            EXPECT_EQ(one.w[t * nu + k], 0.0f);
        }
    }
}

TEST(HipKernels, QsaSparseDecodeSplitKMatchesCpu) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    std::mt19937 rng(8080);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> qdist(-2.0f, 2.0f);
    const size_t n_heads = 16, n_kv_heads = 2, head_dim = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const kata::KvDtype dtypes[] = {kata::KvDtype::Fp16, kata::KvDtype::Int4};
    const size_t pos_cases[] = {100, 2196};
    for (int mode = 0; mode < 2; ++mode) {
        const kata::KvDtype dtype = dtypes[mode];
        for (size_t ci = 0; ci < 2; ++ci) {
            const size_t pos = pos_cases[ci];
            const size_t total = pos + 1, n_ctx = total;
            const size_t width = std::min<size_t>(total, 1027);
            const size_t kv_elems = n_kv_heads * n_ctx * head_dim;
            std::vector<float> k_cpu(kv_elems), v_cpu(kv_elems);
            for (float & v : k_cpu) v = dist(rng);
            for (float & v : v_cpu) v = dist(rng);
            std::vector<float> sk(total * n_kv_heads * head_dim), sv(total * n_kv_heads * head_dim);
            for (size_t p = 0; p < total; ++p)
                for (size_t kvh = 0; kvh < n_kv_heads; ++kvh)
                    for (size_t d = 0; d < head_dim; ++d) {
                        sk[(p * n_kv_heads + kvh) * head_dim + d] =
                            k_cpu[(kvh * n_ctx + p) * head_dim + d];
                        sv[(p * n_kv_heads + kvh) * head_dim + d] =
                            v_cpu[(kvh * n_ctx + p) * head_dim + d];
                    }
            const size_t cache_bytes = dtype == kata::KvDtype::Int4 ? (kv_elems / 2) : (kv_elems * 2);
            const size_t scale_elems = n_kv_heads * n_ctx * (head_dim / 32);
            auto dk = gpu->alloc_buffer(cache_bytes);
            auto dv = gpu->alloc_buffer(cache_bytes);
            auto dks = gpu->alloc_buffer(scale_elems * 2);
            auto dvs = gpu->alloc_buffer(scale_elems * 2);
            auto dsk = gpu->alloc_buffer(sk.size() * sizeof(float));
            auto dsv = gpu->alloc_buffer(sv.size() * sizeof(float));
            dsk.upload(sk.data(), sk.size() * sizeof(float));
            dsv.upload(sv.data(), sv.size() * sizeof(float));
            const bool quantized = dtype == kata::KvDtype::Int4;
            gpu->write_kv_batch({dk.data(), dv.data(), 0, total, n_ctx, n_kv_heads, head_dim,
                                 static_cast<const float *>(dsk.data()),
                                 static_cast<const float *>(dsv.data()), dtype,
                                 quantized ? dks.data() : nullptr,
                                 quantized ? dvs.data() : nullptr});
            std::vector<float> k_ref(kv_elems), v_ref(kv_elems);
            if (!quantized) {
                for (size_t i = 0; i < kv_elems; ++i) {
                    k_ref[i] = qsa_ref::round_f16_rn(k_cpu[i]);
                    v_ref[i] = qsa_ref::round_f16_rn(v_cpu[i]);
                }
            } else {
                for (size_t kvh = 0; kvh < n_kv_heads; ++kvh)
                    for (size_t p = 0; p < total; ++p)
                        for (size_t b = 0; b < head_dim / 32; ++b) {
                            float ka = 0.0f, va = 0.0f;
                            for (size_t d = 0; d < 32; ++d) {
                                const size_t i = (kvh * n_ctx + p) * head_dim + b * 32 + d;
                                ka = std::max(ka, std::abs(k_cpu[i]));
                                va = std::max(va, std::abs(v_cpu[i]));
                            }
                            const float ksc = qsa_ref::round_f16_rn(ka > 0 ? ka / 7.0f : 0.0f);
                            const float vsc = qsa_ref::round_f16_rn(va > 0 ? va / 7.0f : 0.0f);
                            const float ki = ka > 0 ? 7.0f / ka : 0.0f;
                            const float vi = va > 0 ? 7.0f / va : 0.0f;
                            for (size_t d = 0; d < 32; ++d) {
                                const size_t i = (kvh * n_ctx + p) * head_dim + b * 32 + d;
                                int kq = static_cast<int>(std::nearbyint(k_cpu[i] * ki));
                                int vq = static_cast<int>(std::nearbyint(v_cpu[i] * vi));
                                kq = std::max(-7, std::min(7, kq));
                                vq = std::max(-7, std::min(7, vq));
                                k_ref[i] = kq * ksc;
                                v_ref[i] = vq * vsc;
                            }
                        }
            }
            const int ids_stride = 1027;
            std::vector<int32_t> ids(ids_stride);
            if (width == total) {
                for (size_t i = 0; i < width; ++i) ids[i] = static_cast<int32_t>(i);
            } else {
                std::vector<int32_t> all(total);
                for (size_t i = 0; i < total; ++i) all[i] = static_cast<int32_t>(i);
                std::shuffle(all.begin(), all.end(), rng);
                all.resize(width);
                std::sort(all.begin(), all.end());
                for (size_t i = 0; i < width; ++i) ids[i] = all[i];
            }
            std::vector<float> q(n_heads * head_dim);
            for (float & v : q) v = qdist(rng);
            auto dq = gpu->alloc_buffer(q.size() * sizeof(float));
            auto dids = gpu->alloc_buffer(ids.size() * sizeof(int32_t));
            auto dout = gpu->alloc_buffer(q.size() * sizeof(float));
            const size_t scratch_elems = n_heads * 128 * (head_dim + 2);
            auto dscratch = gpu->alloc_buffer(scratch_elems * sizeof(float));
            dq.upload(q.data(), q.size() * sizeof(float));
            dids.upload(ids.data(), ids.size() * sizeof(int32_t));
            gpu->qsa_sparse_attn({static_cast<const float *>(dq.data()),
                                  static_cast<const int32_t *>(dids.data()),
                                  dk.data(), dv.data(), static_cast<float *>(dout.data()),
                                  1, pos, static_cast<size_t>(ids_stride), n_ctx,
                                  n_heads, n_kv_heads, head_dim, scale, dtype,
                                  quantized ? dks.data() : nullptr,
                                  quantized ? dvs.data() : nullptr,
                                  static_cast<float *>(dscratch.data())});
            gpu->synchronize();
            std::vector<float> got(q.size());
            dout.download(got.data(), got.size() * sizeof(float));
            for (size_t h = 0; h < n_heads; ++h) {
                const size_t kvh = h / (n_heads / n_kv_heads);
                std::vector<float> sc(width);
                float mx = -1e30f;
                for (size_t j = 0; j < width; ++j) {
                    const size_t cell = static_cast<size_t>(ids[j]);
                    double dot = 0.0;
                    for (size_t d = 0; d < head_dim; ++d)
                        dot += static_cast<double>(q[h * head_dim + d]) *
                               k_ref[(kvh * n_ctx + cell) * head_dim + d];
                    sc[j] = static_cast<float>(dot) * scale;
                    mx = std::max(mx, sc[j]);
                }
                double denom = 0.0;
                for (size_t j = 0; j < width; ++j) denom += std::exp(static_cast<double>(sc[j] - mx));
                for (size_t d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t j = 0; j < width; ++j) {
                        const size_t cell = static_cast<size_t>(ids[j]);
                        const double w = std::exp(static_cast<double>(sc[j] - mx)) / denom;
                        acc += w * v_ref[(kvh * n_ctx + cell) * head_dim + d];
                    }
                    EXPECT_NEAR(got[h * head_dim + d], static_cast<float>(acc), 6e-3f)
                        << "mode=" << mode << " pos=" << pos << " h=" << h << " d=" << d;
                    if (::testing::Test::HasFailure()) return;
                }
            }
        }
    }
}

TEST(HipKernels, MoeDecodeWarpRowsMatchesLegacy) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu || !gpu->supports_device_moe()) GTEST_SKIP() << "no GPU device-MoE backend";
    const size_t n_exp = 2, n_embd = 512, n_ff = 512;
    std::mt19937 rng(1618);
    struct Slab { kata::DeviceBuffer data, ptrs; };
    auto slab_iq2 = [&]() {
        const size_t rows = n_ff, nb = n_embd / 256;
        const size_t slab_bytes = rows * nb * sizeof(kata::block_iq2_xxs);
        std::vector<uint8_t> bytes(n_exp * slab_bytes);
        for (size_t i = 0; i < n_exp * rows * nb; ++i) {
            kata::block_iq2_xxs b;
            b.d = 0x3c00;
            for (uint16_t & q : b.qs) q = static_cast<uint16_t>(rng());
            std::memcpy(bytes.data() + i * sizeof(b), &b, sizeof(b));
        }
        auto data = gpu->alloc_buffer(bytes.size());
        data.upload(bytes.data(), bytes.size());
        auto ptrs = gpu->alloc_buffer(n_exp * sizeof(void *));
        uint8_t * base = static_cast<uint8_t *>(data.data());
        std::vector<const void *> pv(n_exp);
        for (size_t e = 0; e < n_exp; ++e) pv[e] = base + e * slab_bytes;
        ptrs.upload(pv.data(), pv.size() * sizeof(void *));
        return Slab{std::move(data), std::move(ptrs)};
    };
    auto slab_iq3 = [&]() {
        const size_t rows = n_embd, nb = n_ff / 256;
        const size_t slab_bytes = rows * nb * sizeof(kata::block_iq3_s);
        std::vector<uint8_t> bytes(n_exp * slab_bytes);
        for (size_t i = 0; i < n_exp * rows * nb; ++i) {
            kata::block_iq3_s b;
            std::memset(&b, 0, sizeof(b));
            b.d = 0x3c00;
            for (uint8_t & q : b.qs) q = static_cast<uint8_t>(rng());
            for (uint8_t & q : b.qh) q = static_cast<uint8_t>(rng());
            for (uint8_t & q : b.signs) q = static_cast<uint8_t>(rng());
            std::memcpy(bytes.data() + i * sizeof(b), &b, sizeof(b));
        }
        auto data = gpu->alloc_buffer(bytes.size());
        data.upload(bytes.data(), bytes.size());
        auto ptrs = gpu->alloc_buffer(n_exp * sizeof(void *));
        uint8_t * base = static_cast<uint8_t *>(data.data());
        std::vector<const void *> pv(n_exp);
        for (size_t e = 0; e < n_exp; ++e) pv[e] = base + e * slab_bytes;
        ptrs.upload(pv.data(), pv.size() * sizeof(void *));
        return Slab{std::move(data), std::move(ptrs)};
    };
    auto g_slab = slab_iq2(), u_slab = slab_iq2(), d_slab = slab_iq3();
    std::vector<float> gate_inp(n_exp * n_embd), x(n_embd);
    for (float & v : gate_inp) v = 0.1f * static_cast<float>((rng() % 21) - 10);
    for (float & v : x) v = 0.25f * static_cast<float>((rng() % 9) - 4);
    for (size_t d = 0; d < n_embd; ++d) {
        gate_inp[d] = 1.0f;                    // expert 0 strongly wins
        gate_inp[n_embd + d] = -1.0f;
    }
    auto d_gate = gpu->alloc_buffer(gate_inp.size() * sizeof(float));
    auto d_in = gpu->alloc_buffer(x.size() * sizeof(float));
    auto d_out0 = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_out1 = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_aq = gpu->alloc_buffer((n_embd / 256) * sizeof(kata::block_q8_K));
    auto d_aq_down = gpu->alloc_buffer((n_ff / 256) * sizeof(kata::block_q8_K));
    auto d_gu = gpu->alloc_buffer(2 * n_ff * sizeof(float));
    auto d_down = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_scratch = gpu->alloc_buffer(4096);
    d_gate.upload(gate_inp.data(), gate_inp.size() * sizeof(float));
    d_in.upload(x.data(), x.size() * sizeof(float));
    for (int arm = 0; arm < 2; ++arm) {
        gpu->moe_gpu_layer({
            n_exp, 1, n_embd, n_ff, 16, 16, 21, false, true,
            static_cast<const float *>(d_gate.data()), nullptr,
            static_cast<const void * const *>(g_slab.ptrs.data()),
            static_cast<const void * const *>(u_slab.ptrs.data()),
            static_cast<const void * const *>(d_slab.ptrs.data()),
            static_cast<const float *>(d_in.data()),
            static_cast<float *>(arm ? d_out1.data() : d_out0.data()),
            d_aq.data(),
            static_cast<float *>(d_gu.data()),
            static_cast<float *>(d_down.data()),
            d_aq_down.data(), d_scratch.data(), 0.0f, arm != 0
        });
        gpu->synchronize();
    }
    std::vector<float> o0(n_embd), o1(n_embd);
    d_out0.download(o0.data(), o0.size() * sizeof(float));
    d_out1.download(o1.data(), o1.size() * sizeof(float));
    for (size_t i = 0; i < o0.size(); ++i) {
        ASSERT_TRUE(std::isfinite(o0[i]));
        ASSERT_TRUE(std::isfinite(o1[i]));
        EXPECT_NEAR(o1[i], o0[i], 5e-4f * std::max(1.0f, std::fabs(o0[i]))) << "i=" << i;
    }

    // Fused shexp down + routed weighted sum must match the two-pass sequence
    // for the production top-2 shape with unequal expert weights.
    {
        const size_t n_used = 2;
        const size_t shexp_rows = n_embd, shexp_cols = n_ff, snb = shexp_cols / 32;
        const size_t srows = shexp_rows * snb;
        std::vector<kata::block_q8_0> sw(srows);
        for (size_t r = 0; r < shexp_rows; ++r) {
            std::vector<float> row(shexp_cols);
            for (float & v : row) v = static_cast<float>((rng() % 2001) - 1000) / 1000.0f;
            kata::quantize_row_q8_0(row.data(), sw.data() + r * snb, shexp_cols);
        }
        const size_t dsw_bytes = sw.size() * sizeof(kata::block_q8_0);
        auto dsw = gpu->alloc_buffer(dsw_bytes);
        dsw.upload(sw.data(), dsw_bytes);
        std::vector<float> sx(shexp_cols), sdlog(1);
        for (float & v : sx) v = static_cast<float>((rng() % 2001) - 1000) / 1000.0f;
        sdlog[0] = 0.37f;
        auto dsx = gpu->alloc_buffer(sx.size() * sizeof(float));
        auto ddl = gpu->alloc_buffer(sizeof(float));
        dsx.upload(sx.data(), sx.size() * sizeof(float));
        ddl.upload(sdlog.data(), sizeof(float));
        auto d_gu2 = gpu->alloc_buffer(2 * n_used * n_ff * sizeof(float));
        auto d_down2 = gpu->alloc_buffer(n_used * n_embd * sizeof(float));
        auto d_aq_down2 = gpu->alloc_buffer(n_used * (n_ff / 256) * sizeof(kata::block_q8_K));
        auto d_old = gpu->alloc_buffer(n_embd * sizeof(float));
        auto d_fused = gpu->alloc_buffer(n_embd * sizeof(float));
        auto d_skip_out = gpu->alloc_buffer(n_embd * sizeof(float));
        auto d_scratch_old = gpu->alloc_buffer(4096);
        auto d_scratch2 = gpu->alloc_buffer(4096);
        gpu->moe_gpu_layer({
            n_exp, n_used, n_embd, n_ff, 16, 16, 21, false, true,
            static_cast<const float *>(d_gate.data()), nullptr,
            static_cast<const void * const *>(g_slab.ptrs.data()),
            static_cast<const void * const *>(u_slab.ptrs.data()),
            static_cast<const void * const *>(d_slab.ptrs.data()),
            static_cast<const float *>(d_in.data()),
            static_cast<float *>(d_old.data()),
            d_aq.data(), static_cast<float *>(d_gu2.data()),
            static_cast<float *>(d_down2.data()), d_aq_down2.data(),
            d_scratch_old.data(), 0.0f, false, false
        });
        gpu->shexp_down_add_q8_0(n_embd, n_ff, static_cast<float *>(d_old.data()),
                                 dsw.data(), static_cast<const float *>(dsx.data()),
                                 static_cast<const float *>(ddl.data()));
        gpu->moe_gpu_layer({
            n_exp, n_used, n_embd, n_ff, 16, 16, 21, false, true,
            static_cast<const float *>(d_gate.data()), nullptr,
            static_cast<const void * const *>(g_slab.ptrs.data()),
            static_cast<const void * const *>(u_slab.ptrs.data()),
            static_cast<const void * const *>(d_slab.ptrs.data()),
            static_cast<const float *>(d_in.data()),
            static_cast<float *>(d_skip_out.data()),
            d_aq.data(), static_cast<float *>(d_gu2.data()),
            static_cast<float *>(d_down2.data()), d_aq_down2.data(),
            d_scratch2.data(), 0.0f, false, true
        });
        gpu->shexp_down_add_moe_q8_0(n_embd, n_ff, static_cast<float *>(d_fused.data()),
                                     dsw.data(), static_cast<const float *>(dsx.data()),
                                     static_cast<const float *>(ddl.data()),
                                     d_scratch2.data(), n_used);
        gpu->synchronize();
        std::vector<float> oldv(n_embd), newv(n_embd);
        d_old.download(oldv.data(), oldv.size() * sizeof(float));
        d_fused.download(newv.data(), newv.size() * sizeof(float));
        for (size_t i = 0; i < newv.size(); ++i) {
            ASSERT_TRUE(std::isfinite(newv[i]));
            EXPECT_NEAR(newv[i], oldv[i], 5e-4f * std::max(1.0f, std::fabs(oldv[i]))) << "i=" << i;
        }
    }
}

TEST(HipKernels, MoeMultiSharedExpertGateUpDownMatchesSerial) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu || !gpu->supports_device_moe()) GTEST_SKIP() << "no GPU device-MoE backend";
    const size_t n_exp = 2, n_used = 1, n_embd = 1024, n_ff = 512, T = 2;
    std::mt19937 rng(4242);
    struct Slab { kata::DeviceBuffer data, ptrs; };
    auto slab_iq2 = [&](size_t rows, size_t cols) {
        const size_t nb = cols / 256;
        const size_t slab_bytes = rows * nb * sizeof(kata::block_iq2_xxs);
        std::vector<uint8_t> bytes(n_exp * slab_bytes);
        for (size_t i = 0; i < n_exp * rows * nb; ++i) {
            kata::block_iq2_xxs b;
            b.d = 0x3c00;
            for (uint16_t & q : b.qs) q = static_cast<uint16_t>(rng());
            std::memcpy(bytes.data() + i * sizeof(b), &b, sizeof(b));
        }
        auto data = gpu->alloc_buffer(bytes.size());
        data.upload(bytes.data(), bytes.size());
        auto ptrs = gpu->alloc_buffer(n_exp * sizeof(void *));
        uint8_t * base = static_cast<uint8_t *>(data.data());
        std::vector<const void *> pv(n_exp);
        for (size_t e = 0; e < n_exp; ++e) pv[e] = base + e * slab_bytes;
        ptrs.upload(pv.data(), pv.size() * sizeof(void *));
        return Slab{std::move(data), std::move(ptrs)};
    };
    auto g_slab = slab_iq2(n_ff, n_embd);
    auto u_slab = slab_iq2(n_ff, n_embd);
    auto d_slab = slab_iq2(n_embd, n_ff);
    std::vector<float> gate_inp(n_exp * n_embd);
    for (size_t d = 0; d < n_embd; ++d) {
        gate_inp[d] = 1.0f;
        gate_inp[n_embd + d] = -1.0f;
    }
    std::vector<float> x(T * n_embd);
    for (float & v : x) v = 0.25f * static_cast<float>((rng() % 9) - 4);
    auto d_gate = gpu->alloc_buffer(gate_inp.size() * sizeof(float));
    auto d_in = gpu->alloc_buffer(x.size() * sizeof(float));
    auto d_out_m = gpu->alloc_buffer(T * n_embd * sizeof(float));
    d_gate.upload(gate_inp.data(), gate_inp.size() * sizeof(float));
    d_in.upload(x.data(), x.size() * sizeof(float));

    auto d_aq = gpu->alloc_buffer((n_embd / 256) * sizeof(kata::block_q8_K));
    auto d_aq_down = gpu->alloc_buffer((n_ff / 256) * sizeof(kata::block_q8_K));
    auto d_gu = gpu->alloc_buffer(2 * n_ff * sizeof(float));
    auto d_down = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_scratch = gpu->alloc_buffer(65536);
    std::vector<float> serial(T * n_embd);
    for (size_t t = 0; t < T; ++t) {
        auto d_out_s = gpu->alloc_buffer(n_embd * sizeof(float));
        kata::MoeGpuLayerArgs a{};
        a.n_expert = n_exp;
        a.n_expert_used = n_used;
        a.n_embd = n_embd;
        a.n_ff_exp = n_ff;
        a.t_ge = a.t_ue = a.t_de = 16;
        a.sigmoid_gate = false;
        a.quantize_in = true;
        a.gate_inp = static_cast<const float *>(d_gate.data());
        a.exp_probs_b = nullptr;
        a.exp_gate_ptrs = static_cast<const void * const *>(g_slab.ptrs.data());
        a.exp_up_ptrs = static_cast<const void * const *>(u_slab.ptrs.data());
        a.exp_down_ptrs = static_cast<const void * const *>(d_slab.ptrs.data());
        a.d_in = static_cast<const float *>(d_in.data()) + t * n_embd;
        a.d_out = static_cast<float *>(d_out_s.data());
        a.d_aq = d_aq.data();
        a.d_gu = static_cast<float *>(d_gu.data());
        a.d_down = static_cast<float *>(d_down.data());
        a.d_aq_down = d_aq_down.data();
        a.d_scratch = d_scratch.data();
        a.min_weight = 0.0f;
        gpu->moe_gpu_layer(a);
        gpu->synchronize();
        d_out_s.download(serial.data() + t * n_embd, n_embd * sizeof(float));
    }

    auto d_aq_rows = gpu->alloc_buffer(T * (n_embd / 256) * sizeof(kata::block_q8_K));
    auto d_ws = gpu->alloc_buffer(4 * 1024 * 1024);
    kata::MoeGpuMultiArgs ma{};
    ma.tokens = T;
    ma.n_expert = n_exp;
    ma.n_expert_used = n_used;
    ma.n_embd = n_embd;
    ma.n_ff_exp = n_ff;
    ma.t_ge = ma.t_ue = ma.t_de = 16;
    ma.sigmoid_gate = false;
    ma.gate_inp = static_cast<const float *>(d_gate.data());
    ma.exp_probs_b = nullptr;
    ma.exp_gate_ptrs = static_cast<const void * const *>(g_slab.ptrs.data());
    ma.exp_up_ptrs = static_cast<const void * const *>(u_slab.ptrs.data());
    ma.exp_down_ptrs = static_cast<const void * const *>(d_slab.ptrs.data());
    ma.d_in = static_cast<const float *>(d_in.data());
    ma.d_out = static_cast<float *>(d_out_m.data());
    ma.d_aq = d_aq_rows.data();
    ma.workspace = d_ws.data();
    ma.workspace_bytes = 4 * 1024 * 1024;
    ma.min_weight = 0.0f;
    ASSERT_TRUE(gpu->moe_gpu_layer_multi(ma));
    gpu->synchronize();
    std::vector<float> multi(T * n_embd);
    d_out_m.download(multi.data(), multi.size() * sizeof(float));
    for (size_t i = 0; i < multi.size(); ++i) {
        ASSERT_TRUE(std::isfinite(multi[i]));
        EXPECT_NEAR(multi[i], serial[i], 5e-4f * std::max(1.0f, std::fabs(serial[i]))) << "i=" << i;
    }
}

TEST(HipKernels, MoeGateUpIqPairDequantMatchesLegacy) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const size_t n_exp = 2, m = 8, rows = 64, cols = 512;
    const size_t nb = cols / 256;
    std::vector<uint32_t> counts = {5, 11}, offsets = {0, 5};
    const size_t pairs = 16, max_cnt = 8;
    std::vector<uint32_t> tok(pairs);
    for (size_t i = 0; i < pairs; ++i) tok[i] = static_cast<uint32_t>(i % m);
    auto d_offs = gpu->alloc_buffer(n_exp * sizeof(uint32_t));
    auto d_cnts = gpu->alloc_buffer(n_exp * sizeof(uint32_t));
    auto d_tok = gpu->alloc_buffer(pairs * sizeof(uint32_t));
    d_offs.upload(offsets.data(), offsets.size() * sizeof(uint32_t));
    d_cnts.upload(counts.data(), counts.size() * sizeof(uint32_t));
    d_tok.upload(tok.data(), tok.size() * sizeof(uint32_t));
    std::mt19937 rng(2718);
    std::vector<float> x(m * cols);
    for (float & v : x) v = static_cast<float>((rng() % 2001) - 1000) / 1000.0f;
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    dx.upload(x.data(), x.size() * sizeof(float));
    auto dout0 = gpu->alloc_buffer(pairs * rows * sizeof(float));
    auto dout1 = gpu->alloc_buffer(pairs * rows * sizeof(float));
    auto check = [&](auto tag, uint32_t wtype) {
        using Block = decltype(tag);
        const size_t slab_bytes = rows * nb * sizeof(Block);
        auto make_slab = [&]() {
            std::vector<uint8_t> bytes(n_exp * slab_bytes);
            for (size_t i = 0; i < n_exp * rows * nb; ++i) {
                Block b;
                b.d = 0x3c00;  // 1.0 in f16
                uint8_t * raw = reinterpret_cast<uint8_t *>(&b) + 2;
                for (size_t j = 0; j < sizeof(Block) - 2; ++j)
                    raw[j] = static_cast<uint8_t>(rng());
                std::memcpy(bytes.data() + i * sizeof(b), &b, sizeof(b));
            }
            auto data = gpu->alloc_buffer(bytes.size());
            data.upload(bytes.data(), bytes.size());
            auto ptrs = gpu->alloc_buffer(n_exp * sizeof(void *));
            uint8_t * base = static_cast<uint8_t *>(data.data());
            std::vector<const void *> pv(n_exp);
            for (size_t e = 0; e < n_exp; ++e) pv[e] = base + e * slab_bytes;
            ptrs.upload(pv.data(), pv.size() * sizeof(void *));
            struct Slab { kata::DeviceBuffer data, ptrs; };
            return Slab{std::move(data), std::move(ptrs)};
        };
        auto g_slab = make_slab(), u_slab = make_slab();
        for (int pair = 0; pair < 2; ++pair) {
            gpu->moe_prefill_gate_up_silu(
                {wtype, n_exp, max_cnt, rows, cols,
                 static_cast<void *>(pair ? dout1.data() : dout0.data()),
                 static_cast<const void * const *>(g_slab.ptrs.data()),
                 static_cast<const void * const *>(u_slab.ptrs.data()),
                 static_cast<const void *>(dx.data()),
                 static_cast<const uint32_t *>(d_tok.data()),
                 static_cast<const uint32_t *>(d_offs.data()),
                 static_cast<const uint32_t *>(d_cnts.data()),
                 false, false, true, pair != 0});
            gpu->synchronize();
        }
        std::vector<float> o0(pairs * rows), o1(pairs * rows);
        dout0.download(o0.data(), o0.size() * sizeof(float));
        dout1.download(o1.data(), o1.size() * sizeof(float));
        size_t diffs = 0;
        for (size_t i = 0; i < o0.size(); ++i)
            if (std::memcmp(&o0[i], &o1[i], sizeof(float)) != 0) ++diffs;
        return diffs;
    };
    EXPECT_EQ(check(kata::block_iq2_xxs{}, 16), 0u);
    EXPECT_EQ(check(kata::block_iq2_xs{}, 17), 0u);
    EXPECT_EQ(check(kata::block_iq3_xxs{}, 18), 0u);
    EXPECT_EQ(check(kata::block_iq3_s{}, 21), 0u);
    EXPECT_EQ(check(kata::block_iq2_s{}, 22), 0u);
}

TEST(HipKernels, MoeDownIqDequantMatchesCpuReference) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const size_t n_exp = 1, rows = 64, cols = 512, nb = cols / 256, pairs = 8;
    std::vector<uint32_t> counts = {pairs}, offsets = {0};
    auto d_offs = gpu->alloc_buffer(sizeof(uint32_t));
    auto d_cnts = gpu->alloc_buffer(sizeof(uint32_t));
    d_offs.upload(offsets.data(), sizeof(uint32_t));
    d_cnts.upload(counts.data(), sizeof(uint32_t));
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(pairs * cols);
    for (float & v : x) v = dist(rng);
    auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
    dx.upload(x.data(), x.size() * sizeof(float));
    auto dout = gpu->alloc_buffer(pairs * rows * sizeof(float));
    auto check = [&](auto tag, uint32_t wtype) {
        using Block = decltype(tag);
        const size_t block_bytes = sizeof(Block);
        const size_t slab_bytes = rows * nb * block_bytes;
        std::vector<uint8_t> bytes(slab_bytes);
        for (size_t i = 0; i < rows * nb; ++i) {
            Block b;
            b.d = 0x3400;  // 0.25 in f16
            uint8_t * raw = reinterpret_cast<uint8_t *>(&b) + 2;
            for (size_t j = 0; j < block_bytes - 2; ++j)
                raw[j] = static_cast<uint8_t>(rng());
            std::memcpy(bytes.data() + i * block_bytes, &b, block_bytes);
        }
        auto data = gpu->alloc_buffer(bytes.size());
        data.upload(bytes.data(), bytes.size());
        auto ptrs = gpu->alloc_buffer(sizeof(void *));
        const void * ptr = data.data();
        ptrs.upload(&ptr, sizeof(void *));
        std::vector<float> wf(rows * cols);
        for (size_t r = 0; r < rows; ++r)
            kata::dequantize_row(wtype, bytes.data() + r * nb * block_bytes,
                                 wf.data() + r * cols, cols);
        gpu->moe_prefill_gemm(
            {wtype, n_exp, pairs, rows, cols,
             static_cast<float *>(dout.data()),
             static_cast<const void * const *>(ptrs.data()),
             static_cast<const void *>(dx.data()),
             static_cast<const uint32_t *>(d_offs.data()),
             static_cast<const uint32_t *>(d_cnts.data()), true, false, nullptr, true});
        gpu->synchronize();
        std::vector<float> got(pairs * rows);
        dout.download(got.data(), got.size() * sizeof(float));
        double worst = 0.0;
        for (size_t p = 0; p < pairs; ++p) {
            for (size_t r = 0; r < rows; ++r) {
                double ref = 0.0, l1 = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    const double prod =
                        static_cast<double>(wf[r * cols + c]) * x[p * cols + c];
                    ref += prod;
                    l1 += std::fabs(prod);
                }
                const float rf = static_cast<float>(ref);
                const float tol = 3e-3f * std::max(1.0f, static_cast<float>(l1));
                worst = std::max(worst, static_cast<double>(std::fabs(got[p * rows + r] - rf) / tol));
                EXPECT_NEAR(got[p * rows + r], rf, tol)
                    << "type=" << wtype << " pair=" << p << " row=" << r;
            }
        }
        return worst;
    };
    EXPECT_LE(check(kata::block_iq2_xxs{}, 16), 1.0);
    EXPECT_LE(check(kata::block_iq2_xs{}, 17), 1.0);
    EXPECT_LE(check(kata::block_iq3_xxs{}, 18), 1.0);
    EXPECT_LE(check(kata::block_iq3_s{}, 21), 1.0);
    EXPECT_LE(check(kata::block_iq2_s{}, 22), 1.0);
}

} // namespace

TEST(HipKernels, MoeRouterQuantFuseMatchesSeparate) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu || !gpu->supports_device_moe()) GTEST_SKIP() << "no GPU device-MoE backend";
    const size_t n_exp = 66, n_embd = 256, n_ff = 256;
    std::mt19937 rng(9090);
    struct Slab { kata::DeviceBuffer data, ptrs; };
    auto slab_iq2 = [&]() {
        const size_t nb = n_embd / 256;
        const size_t slab_bytes = n_ff * nb * sizeof(kata::block_iq2_xxs);
        std::vector<uint8_t> bytes(n_exp * slab_bytes);
        for (size_t i = 0; i < n_exp * n_ff * nb; ++i) {
            kata::block_iq2_xxs b{};
            b.d = 0x3c00;
            for (uint16_t & q : b.qs) q = static_cast<uint16_t>(rng());
            std::memcpy(bytes.data() + i * sizeof(b), &b, sizeof(b));
        }
        auto data = gpu->alloc_buffer(bytes.size());
        data.upload(bytes.data(), bytes.size());
        auto ptrs = gpu->alloc_buffer(n_exp * sizeof(void *));
        uint8_t * base = static_cast<uint8_t *>(data.data());
        std::vector<const void *> pv(n_exp);
        for (size_t e = 0; e < n_exp; ++e) pv[e] = base + e * slab_bytes;
        ptrs.upload(pv.data(), pv.size() * sizeof(void *));
        return Slab{std::move(data), std::move(ptrs)};
    };
    auto slab_iq3 = [&]() {
        const size_t nb = n_ff / 256;
        const size_t slab_bytes = n_embd * nb * sizeof(kata::block_iq3_s);
        std::vector<uint8_t> bytes(n_exp * slab_bytes);
        for (size_t i = 0; i < n_exp * n_embd * nb; ++i) {
            kata::block_iq3_s b{};
            b.d = 0x3c00;
            for (uint8_t & q : b.qs) q = static_cast<uint8_t>(rng());
            for (uint8_t & q : b.qh) q = static_cast<uint8_t>(rng());
            for (uint8_t & q : b.signs) q = static_cast<uint8_t>(rng());
            std::memcpy(bytes.data() + i * sizeof(b), &b, sizeof(b));
        }
        auto data = gpu->alloc_buffer(bytes.size());
        data.upload(bytes.data(), bytes.size());
        auto ptrs = gpu->alloc_buffer(n_exp * sizeof(void *));
        uint8_t * base = static_cast<uint8_t *>(data.data());
        std::vector<const void *> pv(n_exp);
        for (size_t e = 0; e < n_exp; ++e) pv[e] = base + e * slab_bytes;
        ptrs.upload(pv.data(), pv.size() * sizeof(void *));
        return Slab{std::move(data), std::move(ptrs)};
    };
    auto g_slab = slab_iq2(), u_slab = slab_iq2(), d_slab = slab_iq3();
    std::vector<float> gate_inp(n_exp * n_embd), x(n_embd);
    for (float & v : gate_inp) v = 0.1f * static_cast<float>((rng() % 21) - 10);
    for (float & v : x) v = 0.25f * static_cast<float>((rng() % 9) - 4);
    auto d_gate = gpu->alloc_buffer(gate_inp.size() * sizeof(float));
    auto d_in = gpu->alloc_buffer(x.size() * sizeof(float));
    d_gate.upload(gate_inp.data(), gate_inp.size() * sizeof(float));
    d_in.upload(x.data(), x.size() * sizeof(float));
    auto d_out0 = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_out1 = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_aq = gpu->alloc_buffer((n_embd / 256) * sizeof(kata::block_q8_K));
    auto d_aq_down = gpu->alloc_buffer((n_ff / 256) * sizeof(kata::block_q8_K));
    auto d_gu = gpu->alloc_buffer(2 * n_ff * sizeof(float));
    auto d_down = gpu->alloc_buffer(n_embd * sizeof(float));
    auto d_scratch = gpu->alloc_buffer(4096);
    for (int arm = 0; arm < 2; ++arm) {
        gpu->moe_gpu_layer({
            n_exp, 1, n_embd, n_ff, 16, 16, 21, false, true,
            static_cast<const float *>(d_gate.data()), nullptr,
            static_cast<const void * const *>(g_slab.ptrs.data()),
            static_cast<const void * const *>(u_slab.ptrs.data()),
            static_cast<const void * const *>(d_slab.ptrs.data()),
            static_cast<const float *>(d_in.data()),
            static_cast<float *>(arm ? d_out1.data() : d_out0.data()),
            d_aq.data(), static_cast<float *>(d_gu.data()),
            static_cast<float *>(d_down.data()), d_aq_down.data(),
            d_scratch.data(), 0.0f, true, false, arm != 0
        });
        gpu->synchronize();
    }
    std::vector<float> o0(n_embd), o1(n_embd);
    d_out0.download(o0.data(), o0.size() * sizeof(float));
    d_out1.download(o1.data(), o1.size() * sizeof(float));
    for (size_t i = 0; i < o0.size(); ++i) {
        ASSERT_TRUE(std::isfinite(o0[i]));
        EXPECT_EQ(std::memcmp(&o1[i], &o0[i], sizeof(float)), 0) << "i=" << i;
    }
}


TEST(HipKernels, GdnWmmaTailAndStateContinuationMatchesScalar) {
    // Qwen4 geometry: WMMA prep/scan runs for m>=64 (tail 97 = 6*16+1), then
    // a short continuation (37) falls back to the scalar path on the carried
    // state, checking tail handling and the value-major state boundary.
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    constexpr size_t HK = 16, HV = 32, HD = 128;
    constexpr size_t m1 = 97, m2 = 37, T = m1 + m2;
    constexpr size_t conv_dim = 2 * HK * HD + HV * HD;
    constexpr size_t zs = HV * HD + 32;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::vector<float> qkv(T * conv_dim), alpha(T * HV), beta(T * HV);
    for (float & v : qkv) v = nd(rng);
    for (float & v : alpha) v = uf(rng);
    for (float & v : beta) v = uf(rng);
    std::vector<float> dt_bias(HV), ssm_a(HV), norm(HD), z(T * zs, 0.0f);
    for (float & v : dt_bias) v = uf(rng);
    for (float & v : ssm_a) v = -std::fabs(uf(rng)) - 0.01f;
    for (float & v : norm) v = std::fabs(nd(rng)) + 0.1f;
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < HV * HD; ++i) z[t * zs + i] = nd(rng);
    const size_t state_n = HV * HD * HD;
    auto dqkv = gpu->alloc_buffer(m1 * conv_dim * sizeof(float));
    auto dalpha = gpu->alloc_buffer(alpha.size() * sizeof(float));
    auto dbeta = gpu->alloc_buffer(beta.size() * sizeof(float));
    auto ddt = gpu->alloc_buffer(dt_bias.size() * sizeof(float));
    auto dssa = gpu->alloc_buffer(ssm_a.size() * sizeof(float));
    auto dz = gpu->alloc_buffer(z.size() * sizeof(float));
    auto dnorm = gpu->alloc_buffer(norm.size() * sizeof(float));
    auto dstate = gpu->alloc_buffer(state_n * sizeof(float));
    auto dout = gpu->alloc_buffer(m1 * HV * HD * sizeof(float));
    dalpha.upload(alpha.data(), alpha.size() * sizeof(float));
    dbeta.upload(beta.data(), beta.size() * sizeof(float));
    ddt.upload(dt_bias.data(), dt_bias.size() * sizeof(float));
    dssa.upload(ssm_a.data(), ssm_a.size() * sizeof(float));
    dz.upload(z.data(), z.size() * sizeof(float));
    dnorm.upload(norm.data(), norm.size() * sizeof(float));
    std::vector<float> zeros(state_n, 0.0f);
    auto run = [&](bool use_wmma, std::vector<float> & out_all,
                   std::vector<float> & state_final) {
        dstate.upload(zeros.data(), zeros.size() * sizeof(float));
        dqkv.upload(qkv.data(), m1 * conv_dim * sizeof(float));
        gpu->gdn_delta(static_cast<const float *>(dqkv.data()),
                       static_cast<const float *>(dalpha.data()),
                       static_cast<const float *>(dbeta.data()),
                       static_cast<const float *>(ddt.data()), static_cast<const float *>(dssa.data()),
                       static_cast<const float *>(dz.data()), static_cast<const float *>(dnorm.data()),
                       static_cast<float *>(dstate.data()), static_cast<float *>(dout.data()),
                       m1, HK, HV, HD, eps, true, 16, true, zs, 0, use_wmma);
        gpu->synchronize();
        out_all.resize(T * HV * HD);
        dout.download(out_all.data(), m1 * HV * HD * sizeof(float));
        dqkv.upload(qkv.data() + m1 * conv_dim, m2 * conv_dim * sizeof(float));
        gpu->gdn_delta(static_cast<const float *>(dqkv.data()),
                       static_cast<const float *>(dalpha.data()) + m1 * HV,
                       static_cast<const float *>(dbeta.data()) + m1 * HV,
                       static_cast<const float *>(ddt.data()),
                       static_cast<const float *>(dssa.data()), static_cast<const float *>(dz.data()) + m1 * zs,
                       static_cast<const float *>(dnorm.data()), static_cast<float *>(dstate.data()),
                       static_cast<float *>(dout.data()), m2, HK, HV, HD, eps, true, 16, true, zs, 0,
                       use_wmma);
        gpu->synchronize();
        dout.download(out_all.data() + m1 * HV * HD, m2 * HV * HD * sizeof(float));
        state_final.resize(state_n);
        dstate.download(state_final.data(), state_n * sizeof(float));
    };
    std::vector<float> out_ref, state_ref, out_wmma, state_wmma;
    run(false, out_ref, state_ref);
    run(true, out_wmma, state_wmma);
    for (size_t i = 0; i < out_ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(out_wmma[i]));
        EXPECT_NEAR(out_wmma[i], out_ref[i], 5e-3f * std::max(1.0f, std::fabs(out_ref[i]))) << "out i=" << i;
    }
    for (size_t i = 0; i < state_ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(state_wmma[i]));
        EXPECT_NEAR(state_wmma[i], state_ref[i], 5e-3f * std::max(1.0f, std::fabs(state_ref[i]))) << "state i=" << i;
    }
}

TEST(HipKernels, GemvMultiTokensMatchSingleBitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    const size_t rows = 17, cols = 2048, nb = cols / kata::QK_K;
    std::mt19937 rng(31337);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xf(12 * cols);
    for (float & v : xf) v = dist(rng);
    std::vector<kata::block_q8_K> xq(12 * nb);
    for (size_t t = 0; t < 12; ++t)
        kata::quantize_row_q8_K(xf.data() + t * cols, xq.data() + t * nb, cols);

    std::vector<kata::block_q4_K> w4(rows * nb);
    std::vector<kata::block_q5_K> w5(rows * nb);
    std::vector<kata::block_q6_K> w6(rows * nb);
    std::vector<kata::block_iq4_xs> wi(rows * nb);
    for (size_t i = 0; i < rows * nb; ++i) {
        w4[i].d = 0x3800; w4[i].dmin = 0x3400;
        w5[i].d = 0x3800; w5[i].dmin = 0x3400;
        w6[i].d = 0x3800;
        wi[i].d = 0x3800; wi[i].scales_h = static_cast<uint16_t>((i * 13) & 0xffffu);
        for (int k = 0; k < 12; ++k) {
            w4[i].scales[k] = static_cast<uint8_t>((i + k) & 63);
            w5[i].scales[k] = static_cast<uint8_t>((i * 3 + k) & 63);
        }
        for (int k = 0; k < 128; ++k) {
            w4[i].qs[k] = static_cast<uint8_t>((i * 7 + k) & 0xff);
            w5[i].qs[k] = static_cast<uint8_t>((i * 5 + k) & 0xff);
            wi[i].qs[k] = static_cast<uint8_t>((i * 11 + k) & 0xff);
        }
        for (int k = 0; k < 32; ++k) w5[i].qh[k] = static_cast<uint8_t>((i + k * 3) & 0xff);
        for (int k = 0; k < 16; ++k) w6[i].scales[k] = static_cast<int8_t>((int(i + k) % 15) - 7);
        for (int k = 0; k < 128; ++k) w6[i].ql[k] = static_cast<uint8_t>((i * 5 + k) & 0xff);
        for (int k = 0; k < 64; ++k) w6[i].qh[k] = static_cast<uint8_t>((i * 3 + k) & 0xff);
        for (int k = 0; k < 4; ++k) wi[i].scales_l[k] = static_cast<uint8_t>((i + k * 17) & 0xff);
    }
    auto dxq = gpu->alloc_buffer(xq.size() * sizeof(kata::block_q8_K));
    auto dw4 = gpu->alloc_buffer(w4.size() * sizeof(kata::block_q4_K));
    auto dw5 = gpu->alloc_buffer(w5.size() * sizeof(kata::block_q5_K));
    auto dw6 = gpu->alloc_buffer(w6.size() * sizeof(kata::block_q6_K));
    auto dwi = gpu->alloc_buffer(wi.size() * sizeof(kata::block_iq4_xs));
    dxq.upload(xq.data(), dxq.bytes());
    dw4.upload(w4.data(), dw4.bytes());
    dw5.upload(w5.data(), dw5.bytes());
    dw6.upload(w6.data(), dw6.bytes());
    dwi.upload(wi.data(), dwi.bytes());

    for (size_t T : {size_t(3), size_t(12)}) {
        auto dm = gpu->alloc_buffer(T * rows * sizeof(float));
        std::vector<float> got(T * rows), want(T * rows);
        const uint32_t types[4] = {12, 13, 14, 23};
        const void * dweights[4] = {dw4.data(), dw5.data(), dw6.data(), dwi.data()};
        for (size_t ti = 0; ti < 4; ++ti) {
            const uint32_t ty = types[ti];
            for (size_t t = 0; t < T; ++t) {
                float * op = static_cast<float *>(dm.data()) + t * rows;
                const void * xp = static_cast<const kata::block_q8_K *>(dxq.data()) + t * nb;
                if (ty == 12) gpu->gemv_q4_K_q8_K({rows, cols, op, dweights[ti], xp});
                else if (ty == 13) gpu->gemv_q5_K_q8_K_ptrs({1, rows, cols, &op, &dweights[ti], &xp});
                else if (ty == 14) gpu->gemv_q6_K_q8_K({rows, cols, op, dweights[ti], xp});
                else gpu->gemv_iq4_xs_q8_K_ptrs({1, rows, cols, &op, &dweights[ti], &xp});
            }
            gpu->synchronize();
            dm.download(want.data(), got.size() * sizeof(float));
            ASSERT_TRUE(gpu->gemv_q8_K_multi(ty, T, rows, cols, static_cast<float *>(dm.data()),
                                             dweights[ti], dxq.data())) << "type " << ty << " T " << T;
            gpu->synchronize();
            dm.download(got.data(), got.size() * sizeof(float));
            size_t diffs = 0;
            for (size_t i = 0; i < got.size(); ++i) if (got[i] != want[i]) ++diffs;
            EXPECT_EQ(diffs, 0u) << "type " << ty << " T " << T;
        }
    }
}

TEST(HipKernels, MultiTokenEpiloguesMatchSingleBitwise) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend available";
    {
        const size_t rows = 7, cols = 64, T = 3;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint16_t> w(rows * cols);
        for (auto & v : w) {
            const float fv = dist(rng) * 100.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &fv, sizeof(bits));
            v = static_cast<uint16_t>(bits >> 16);
        }
        std::vector<float> x(T * cols);
        for (float & v : x) v = dist(rng);
        auto dw = gpu->alloc_buffer(w.size() * sizeof(uint16_t));
        auto dx = gpu->alloc_buffer(x.size() * sizeof(float));
        const size_t stride = rows + 3;
        auto dout = gpu->alloc_buffer(T * stride * sizeof(float));
        dw.upload(w.data(), dw.bytes());
        dx.upload(x.data(), dx.bytes());
        std::vector<float> want(T * rows), got(T * stride);
        auto dtmp = gpu->alloc_buffer(rows * sizeof(float));
        std::vector<float> single(rows);
        for (size_t t = 0; t < T; ++t) {
            gpu->gemv_typed(30, {rows, cols, static_cast<float *>(dtmp.data()), dw.data(),
                                 static_cast<const float *>(dx.data()) + t * cols});
            gpu->synchronize();
            dtmp.download(single.data(), rows * sizeof(float));
            std::memcpy(want.data() + t * rows, single.data(), rows * sizeof(float));
        }
        ASSERT_TRUE(gpu->gemv_bf16_f32_multi(T, rows, cols, static_cast<float *>(dout.data()),
                                             stride, dw.data(), static_cast<const float *>(dx.data())));
        gpu->synchronize();
        dout.download(got.data(), got.size() * sizeof(float));
        size_t diffs = 0;
        for (size_t t = 0; t < T; ++t)
            for (size_t r = 0; r < rows; ++r)
                if (got[t * stride + r] != want[t * rows + r]) ++diffs;
        EXPECT_EQ(diffs, 0u);
    }
    {
        const size_t T = 3, n_embd = 512, n_streams = 4;
        const size_t hc_dim = T * n_streams * n_embd;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> hcx(hc_dim), blk(T * n_embd), inj(T * 8), nw(n_streams * n_embd);
        for (float & v : hcx) v = dist(rng);
        for (float & v : blk) v = dist(rng);
        for (float & v : inj) v = dist(rng);
        for (float & v : nw) v = dist(rng);
        auto dh = gpu->alloc_buffer(hc_dim * sizeof(float));
        auto db = gpu->alloc_buffer(blk.size() * sizeof(float));
        auto di = gpu->alloc_buffer(inj.size() * sizeof(float));
        auto dw = gpu->alloc_buffer(nw.size() * sizeof(float));
        auto dxn = gpu->alloc_buffer(hc_dim * sizeof(float));
        dh.upload(hcx.data(), dh.bytes());
        db.upload(blk.data(), db.bytes());
        di.upload(inj.data(), di.bytes());
        dw.upload(nw.data(), dw.bytes());
        std::vector<float> want_x(hc_dim), want_xn(hc_dim);
        for (size_t t = 0; t < T; ++t)
            gpu->hc_combine_rms(static_cast<float *>(dh.data()) + t * n_streams * n_embd,
                                static_cast<const float *>(db.data()) + t * n_embd,
                                static_cast<const float *>(di.data()) + t * 8 + 2,
                                static_cast<const float *>(dw.data()),
                                static_cast<float *>(dxn.data()) + t * n_streams * n_embd,
                                n_embd, n_streams, 0.25f, 1e-5f);
        gpu->synchronize();
        dh.download(want_x.data(), want_x.size() * sizeof(float));
        dxn.download(want_xn.data(), want_xn.size() * sizeof(float));
        dh.upload(hcx.data(), dh.bytes());
        dxn.zero();
        gpu->synchronize();
        gpu->hc_combine_rms_multi(static_cast<const float *>(db.data()),
                                  static_cast<const float *>(di.data()),
                                  static_cast<float *>(dh.data()),
                                  static_cast<const float *>(dw.data()),
                                  static_cast<float *>(dxn.data()), T, n_embd, n_streams,
                                  0.25f, 1e-5f, 8, 2);
        gpu->synchronize();
        std::vector<float> got_x(hc_dim), got_xn(hc_dim);
        dh.download(got_x.data(), got_x.size() * sizeof(float));
        dxn.download(got_xn.data(), got_xn.size() * sizeof(float));
        size_t diffs_x = 0, diffs_xn = 0;
        for (size_t i = 0; i < hc_dim; ++i) {
            if (got_x[i] != want_x[i]) ++diffs_x;
            if (got_xn[i] != want_xn[i]) ++diffs_xn;
        }
        EXPECT_EQ(diffs_x, 0u);
        EXPECT_EQ(diffs_xn, 0u);
    }
}

TEST(HipKernels, AddBroadcastRowsAddsPerTokenSourceToAllStreams) {
    const kata::Backend * gpu = kata::gpu_backend();
    if (!gpu) GTEST_SKIP() << "no GPU backend";
    const size_t m = 3, cols = 512, streams = 4;
    std::vector<float> src(m * cols), dst(m * streams * cols), want;
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i % 17) * 0.25f - 1.0f;
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = static_cast<float>(i % 7) * 0.5f;
    want = dst;
    for (size_t t = 0; t < m; ++t)
        for (size_t s = 0; s < streams; ++s)
            for (size_t c = 0; c < cols; ++c)
                want[(t * streams + s) * cols + c] += src[t * cols + c];
    auto dsrc = gpu->alloc_buffer(src.size() * sizeof(float));
    auto ddst = gpu->alloc_buffer(dst.size() * sizeof(float));
    dsrc.upload(src.data(), dsrc.bytes());
    ddst.upload(dst.data(), ddst.bytes());
    gpu->add_broadcast_rows(static_cast<const float *>(dsrc.data()),
                            static_cast<float *>(ddst.data()), m, cols, streams);
    gpu->synchronize();
    std::vector<float> got(dst.size());
    ddst.download(got.data(), got.size() * sizeof(float));
    for (size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], want[i]) << i;
}
