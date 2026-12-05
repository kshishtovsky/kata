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
                   m, n_k_heads, n_v_heads, head_dim, eps);
    gpu->synchronize();

    std::vector<float> got(want.size()), got_state(ref_state.size());
    dout.download(got.data(), got.size() * sizeof(float));
    dstate.download(got_state.data(), got_state.size() * sizeof(float));

    double max_out = 0.0, max_state = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_out = std::max(max_out, (double)std::fabs(got[i] - want[i]));
        EXPECT_NEAR(got[i], want[i], 2e-3f * std::max(1.0f, std::fabs(want[i]))) << "out idx " << i;
    }
    for (size_t i = 0; i < got_state.size(); ++i) {
        max_state = std::max(max_state, (double)std::fabs(got_state[i] - ref_state[i]));
        EXPECT_NEAR(got_state[i], ref_state[i], 2e-3f * std::max(1.0f, std::fabs(ref_state[i]))) << "state idx " << i;
    }
    RecordProperty("max_abs_out_diff", max_out);
    RecordProperty("max_abs_state_diff", max_state);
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

} // namespace
