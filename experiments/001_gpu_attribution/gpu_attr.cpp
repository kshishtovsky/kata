// Phase B3/B4: Exact HIP-Event GPU Kernel Attribution (Zero Host-Sync Distortion)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/backend.h"
#include "kata/types.h"
#include "src/hip/hip_kernels.h"

namespace {

using Clock = std::chrono::steady_clock;

struct GpuBuf {
    void * ptr = nullptr;
    explicit GpuBuf(size_t bytes) {
        if (bytes > 0) (void)hipMalloc(&ptr, bytes);
        if (bytes > 0) (void)hipMemset(ptr, 0, bytes);
    }
    ~GpuBuf() { if (ptr) (void)hipFree(ptr); }
    template <class T> T * as() const { return static_cast<T *>(ptr); }
};

double measure_stream_ms(hipStream_t st, int warmup, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < warmup; ++i) fn();
    (void)hipStreamSynchronize(st);
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    (void)hipEventRecord(e0, st);
    for (int i = 0; i < reps; ++i) fn();
    (void)hipEventRecord(e1, st);
    (void)hipEventSynchronize(e1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, e0, e1);
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    return static_cast<double>(ms) / reps;
}

} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    // LFM2.5-24B-A2B dimensions
    const size_t n_embd = 2048;
    const size_t n_head = 32, n_head_kv = 8, head_dim = 64;
    const size_t qw = n_head * head_dim;       // 2048
    const size_t kw = n_head_kv * head_dim;    // 512
    const size_t n_ff = 11776;
    const size_t n_expert = 64, top_k = 4, n_ff_exp = 1536;
    const size_t n_vocab = 128000;
    const size_t n_ctx = 8192;

    const size_t nb_embd = n_embd / kata::QK_K;      // 8
    const size_t nb_ff_exp = n_ff_exp / kata::QK_K;  // 6
    const size_t nb_ff = n_ff / kata::QK_K;          // 46

    // Allocate representative buffers
    GpuBuf d_x(n_embd * 4), d_add(n_embd * 4), d_w_norm(n_embd * 4), d_f32(n_embd * 4);
    GpuBuf d_aq(nb_embd * sizeof(kata::block_q8_K));
    GpuBuf d_q(qw * 4), d_k(kw * 4), d_v(kw * 4), d_attn(qw * 4);
    GpuBuf d_qn(head_dim * 4), d_kn(head_dim * 4);
    GpuBuf d_k_cache(n_head_kv * n_ctx * head_dim * 4);
    GpuBuf d_v_cache(n_head_kv * n_ctx * head_dim * 4);
    GpuBuf d_k_cache16(n_head_kv * n_ctx * head_dim * 2);
    GpuBuf d_v_cache16(n_head_kv * n_ctx * head_dim * 2);
    GpuBuf d_split(n_head_kv * 32 * 4 * (head_dim + 2) * 4);

    // Weights (use distinct slabs to avoid L2/ICache illusion where possible; 64 MB pool)
    GpuBuf d_w_q(qw * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_k(kw * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_v(kw * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_qkv((qw + 2 * kw) * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_in(3 * n_embd * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_out(n_embd * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_bcx(3 * n_embd * 4), d_hist(2 * n_embd * 4), d_ckern(3 * n_embd * 4), d_spr(n_embd * 4);

    GpuBuf d_w_dense_g(n_ff * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_dense_u(n_ff * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_w_dense_d(n_embd * nb_ff * sizeof(kata::block_q6_K));
    GpuBuf d_fg(n_ff * 4), d_fu(n_ff * 4), d_aq_ff(nb_ff * sizeof(kata::block_q8_K));

    // MoE buffers
    GpuBuf d_gate_inp(n_expert * n_embd * 4), d_exp_b(n_expert * 4);
    GpuBuf d_exp_g_slab(n_expert * n_ff_exp * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_exp_u_slab(n_expert * n_ff_exp * nb_embd * sizeof(kata::block_q4_K));
    GpuBuf d_exp_d_slab(n_expert * n_embd * nb_ff_exp * sizeof(kata::block_q6_K));
    std::vector<const void *> h_gp(n_expert), h_up(n_expert), h_dp(n_expert);
    for (size_t e = 0; e < n_expert; ++e) {
        h_gp[e] = static_cast<const uint8_t *>(d_exp_g_slab.ptr) + e * n_ff_exp * nb_embd * sizeof(kata::block_q4_K);
        h_up[e] = static_cast<const uint8_t *>(d_exp_u_slab.ptr) + e * n_ff_exp * nb_embd * sizeof(kata::block_q4_K);
        h_dp[e] = static_cast<const uint8_t *>(d_exp_d_slab.ptr) + e * n_embd * nb_ff_exp * sizeof(kata::block_q6_K);
    }
    GpuBuf d_gp(n_expert * sizeof(void *)), d_up(n_expert * sizeof(void *)), d_dp(n_expert * sizeof(void *));
    (void)hipMemcpy(d_gp.ptr, h_gp.data(), n_expert * sizeof(void *), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_up.ptr, h_up.data(), n_expert * sizeof(void *), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_dp.ptr, h_dp.data(), n_expert * sizeof(void *), hipMemcpyHostToDevice);
    GpuBuf d_moe_gu(2 * top_k * n_ff_exp * 4), d_moe_down(top_k * n_embd * 4);
    GpuBuf d_moe_aq_d(top_k * nb_ff_exp * sizeof(kata::block_q8_K)), d_moe_sc(65536);

    // LM head
    GpuBuf d_lm(n_vocab * nb_embd * sizeof(kata::block_q6_K));
    GpuBuf d_logits(n_vocab * 4);

    auto * out_f = d_f32.as<float>();
    kata::GemvArgs g_qkv_sep_q{qw, n_embd, d_q.as<float>(), d_w_q.ptr, d_aq.ptr};
    kata::GemvArgs g_qkv_sep_k{kw, n_embd, d_k.as<float>(), d_w_k.ptr, d_aq.ptr};
    kata::GemvArgs g_qkv_sep_v{kw, n_embd, d_v.as<float>(), d_w_v.ptr, d_aq.ptr};
    kata::GemvArgs g_qkv_fus{qw + 2 * kw, n_embd, d_q.as<float>(), d_w_qkv.ptr, d_aq.ptr};

    (void)g_qkv_sep_q; (void)g_qkv_sep_k; (void)g_qkv_sep_v; (void)g_qkv_fus;

    // 1. Norms (80 calls/tok)
    double ms_norm = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 80; ++i)
            kata::hip_kernels::add_rms_norm_q8_K(st, d_x.as<float>(), d_add.as<float>(),
                                                 d_w_norm.as<float>(), out_f, d_aq.ptr, n_embd, 1e-5f);
    });

    // 2. Shortconv x30 (split in_proj, step, out_proj)
    double ms_conv_in = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 30; ++i) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = d_bcx.as<float>(); b.w[0] = d_w_in.ptr; b.x[0] = d_aq.ptr;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, 3 * n_embd, n_embd, b);
        }
    });
    double ms_conv_step = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 30; ++i)
            kata::hip_kernels::shortconv_step(st, d_bcx.as<float>(), d_bcx.as<float>() + n_embd,
                                              d_bcx.as<float>() + 2 * n_embd, d_hist.as<float>(),
                                              d_ckern.as<float>(), 2, n_embd, d_spr.as<float>());
    });
    double ms_conv_out = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 30; ++i) {
            kata::hip_kernels::quantize_q8_K(st, d_spr.as<float>(), d_aq.ptr, n_embd);
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = d_attn.as<float>(); b.w[0] = d_w_out.ptr; b.x[0] = d_aq.ptr;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_embd, n_embd, b);
        }
    });

    // 3. Attention x10 (QKV sep vs fused, norm+rope, attn_decode @ 128/2048/8192, o_proj)
    double ms_attn_qkv_sep = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 10; ++i) {
            kata::hip_kernels::GemvPtrBatch16 bq{}, bk{}, bv{};
            bq.out[0] = d_q.as<float>(); bq.w[0] = d_w_q.ptr; bq.x[0] = d_aq.ptr;
            bk.out[0] = d_k.as<float>(); bk.w[0] = d_w_k.ptr; bk.x[0] = d_aq.ptr;
            bv.out[0] = d_v.as<float>(); bv.w[0] = d_w_v.ptr; bv.x[0] = d_aq.ptr;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, qw, n_embd, bq);
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, kw, n_embd, bk);
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, kw, n_embd, bv);
        }
    });
    double ms_attn_qkv_fused = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 10; ++i) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = d_q.as<float>(); b.w[0] = d_w_qkv.ptr; b.x[0] = d_aq.ptr;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, qw + 2 * kw, n_embd, b);
        }
    });
    double ms_attn_prep = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 10; ++i) {
            kata::hip_kernels::rms_norm(st, d_q.as<float>(), d_qn.as<float>(), d_q.as<float>(), n_head, head_dim, 1e-5f);
            kata::hip_kernels::rms_norm(st, d_k.as<float>(), d_kn.as<float>(), d_k.as<float>(), n_head_kv, head_dim, 1e-5f);
            kata::hip_kernels::rope(st, d_q.as<float>(), n_head, head_dim, 100, 10000.0f, false, nullptr);
            kata::hip_kernels::rope(st, d_k.as<float>(), n_head_kv, head_dim, 100, 10000.0f, false, nullptr);
            kata::hip_kernels::write_kv(st, d_k_cache.ptr, d_v_cache.ptr, 100, n_ctx, n_head_kv, head_dim,
                                        d_k.as<float>(), d_v.as<float>(), nullptr, kata::KvDtype::Fp32, nullptr, nullptr);
        }
    });
    auto bench_attn_core = [&](size_t kv_len, kata::KvDtype dt, void * kc, void * vc) {
        return measure_stream_ms(st, 5, 20, [&]() {
            for (int i = 0; i < 10; ++i)
                kata::hip_kernels::attn_decode(st, d_q.as<float>(), kc, vc, kv_len, n_ctx, n_head, n_head_kv,
                                               head_dim, 0.125f, d_attn.as<float>(), nullptr,
                                               d_split.as<float>(), dt, nullptr, nullptr);
        });
    };
    double ms_attn_128 = bench_attn_core(128, kata::KvDtype::Fp32, d_k_cache.ptr, d_v_cache.ptr);
    double ms_attn_2048 = bench_attn_core(2048, kata::KvDtype::Fp32, d_k_cache.ptr, d_v_cache.ptr);
    double ms_attn_8192 = bench_attn_core(8192, kata::KvDtype::Fp32, d_k_cache.ptr, d_v_cache.ptr);
    double ms_attn_8192_f16 = bench_attn_core(8192, kata::KvDtype::Fp16, d_k_cache16.ptr, d_v_cache16.ptr);
    double ms_attn_o = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 10; ++i) {
            kata::hip_kernels::quantize_q8_K(st, d_attn.as<float>(), d_aq.ptr, qw);
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = d_f32.as<float>(); b.w[0] = d_w_out.ptr; b.x[0] = d_aq.ptr;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_embd, qw, b);
        }
    });

    // 4. Dense x2 + MoE x38 + LM head
    double ms_dense = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 2; ++i) {
            kata::hip_kernels::GemvPtrBatch16 bg{}, bu{}, bd{};
            bg.out[0] = d_fg.as<float>(); bg.w[0] = d_w_dense_g.ptr; bg.x[0] = d_aq.ptr;
            bu.out[0] = d_fu.as<float>(); bu.w[0] = d_w_dense_u.ptr; bu.x[0] = d_aq.ptr;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_ff, n_embd, bg);
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_ff, n_embd, bu);
            kata::hip_kernels::silu_mul(st, d_fg.as<float>(), d_fu.as<float>(), d_fg.as<float>(), n_ff);
            kata::hip_kernels::quantize_q8_K(st, d_fg.as<float>(), d_aq_ff.ptr, n_ff);
            bd.out[0] = d_f32.as<float>(); bd.w[0] = d_w_dense_d.ptr; bd.x[0] = d_aq_ff.ptr;
            kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, n_embd, n_ff, bd);
        }
    });

    kata::MoeGpuLayerArgs ma{};
    ma.n_expert = n_expert; ma.n_expert_used = top_k; ma.n_embd = n_embd; ma.n_ff_exp = n_ff_exp;
    ma.t_ge = 12; ma.t_ue = 12; ma.t_de = 14; ma.sigmoid_gate = true; ma.quantize_in = false;
    ma.gate_inp = d_gate_inp.as<float>(); ma.exp_probs_b = d_exp_b.as<float>();
    ma.exp_gate_ptrs = d_gp.as<const void *>(); ma.exp_up_ptrs = d_up.as<const void *>(); ma.exp_down_ptrs = d_dp.as<const void *>();
    ma.d_in = out_f; ma.d_out = d_f32.as<float>(); ma.d_aq = d_aq.ptr;
    ma.d_gu = d_moe_gu.as<float>(); ma.d_down = d_moe_down.as<float>();
    ma.d_aq_down = d_moe_aq_d.ptr; ma.d_scratch = d_moe_sc.ptr;

    double ms_moe = measure_stream_ms(st, 5, 20, [&]() {
        for (int i = 0; i < 38; ++i) kata::hip_kernels::moe_gpu_layer(st, ma);
    });

    double ms_lm = measure_stream_ms(st, 5, 20, [&]() {
        kata::hip_kernels::GemvPtrBatch16 b{};
        b.out[0] = d_logits.as<float>(); b.w[0] = d_lm.ptr; b.x[0] = d_aq.ptr;
        kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, n_vocab, n_embd, b);
    });

    const double sum_128 = ms_norm + ms_conv_in + ms_conv_step + ms_conv_out +
                           ms_attn_qkv_sep + ms_attn_prep + ms_attn_128 + ms_attn_o +
                           ms_dense + ms_moe + ms_lm;
    const double sum_8192 = sum_128 - ms_attn_128 + ms_attn_8192;

    std::printf("=== GPU Decode Kernel Attribution (HIP Events, Zero Sync) ===\n");
    std::printf("add_rms_norm_q8_K (x80) : %6.3f ms (%4.1f%%)\n", ms_norm, 100.0 * ms_norm / sum_128);
    std::printf("conv_in_proj      (x30) : %6.3f ms (%4.1f%%)\n", ms_conv_in, 100.0 * ms_conv_in / sum_128);
    std::printf("conv_step         (x30) : %6.3f ms (%4.1f%%)\n", ms_conv_step, 100.0 * ms_conv_step / sum_128);
    std::printf("conv_out_proj     (x30) : %6.3f ms (%4.1f%%)\n", ms_conv_out, 100.0 * ms_conv_out / sum_128);
    std::printf("attn_qkv_sep      (x10) : %6.3f ms (%4.1f%%)  [fused wqkv: %.3f ms]\n",
                ms_attn_qkv_sep, 100.0 * ms_attn_qkv_sep / sum_128, ms_attn_qkv_fused);
    std::printf("attn_prep+kvwrite (x10) : %6.3f ms (%4.1f%%)\n", ms_attn_prep, 100.0 * ms_attn_prep / sum_128);
    std::printf("attn_core @128    (x10) : %6.3f ms (%4.1f%%)\n", ms_attn_128, 100.0 * ms_attn_128 / sum_128);
    std::printf("attn_core @2048   (x10) : %6.3f ms\n", ms_attn_2048);
    std::printf("attn_core @8192   (x10) : %6.3f ms (fp16: %.3f ms)\n", ms_attn_8192, ms_attn_8192_f16);
    std::printf("attn_o_proj       (x10) : %6.3f ms (%4.1f%%)\n", ms_attn_o, 100.0 * ms_attn_o / sum_128);
    std::printf("dense_ffn         (x2)  : %6.3f ms (%4.1f%%)\n", ms_dense, 100.0 * ms_dense / sum_128);
    std::printf("moe_gpu_layer     (x38) : %6.3f ms (%4.1f%%)\n", ms_moe, 100.0 * ms_moe / sum_128);
    std::printf("lm_head (128k)    (x1)  : %6.3f ms (%4.1f%%)\n", ms_lm, 100.0 * ms_lm / sum_128);
    std::printf("SUM @128                : %6.3f ms (e2e baseline=6.32 ms, unattributed=%.3f ms)\n",
                sum_128, 6.32 - sum_128);
    std::printf("SUM @8192               : %6.3f ms (e2e baseline=8.35 ms, unattributed=%.3f ms)\n",
                sum_8192, 8.35 - sum_8192);

    (void)hipStreamDestroy(st);
    return 0;
}
