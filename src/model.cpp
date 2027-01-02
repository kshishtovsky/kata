#include "kata/model.h"
#include "kata/prof.h"
#include "kata/shortconv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "kata/attn.h"
#include "kata/backend.h"
#include "kata/cpu.h"
#include "kata/gguf.h"
#include "kata/gemm.h"
#include "kata/gemv.h"
#include "kata/norm.h"
#include "kata/placement.h"
#include "kata/pool.h"
#include "kata/prefill.h"
#include "kata/quant.h"
#include "kata/rope.h"
#include "kata/simd.h"
#include "kata/types.h"
#if defined(KATA_HAS_HIP)
#include "hip/hip_kernels.h"
#endif

namespace kata {

namespace {

// LFM2 attention layers all share one kv-head count; shortconv layers have none.
struct Layer {
    bool attn = false;
    bool moe = false;
    bool is_gdn = false;
    const void * attn_norm = nullptr;
    const void * ffn_norm = nullptr;
    // attention
    const void * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    const void * q_norm = nullptr, * k_norm = nullptr;
    uint32_t tq = 0, tk = 0, tv = 0, to = 0;
    // shortconv
    const void * conv = nullptr, * in_proj = nullptr, * out_proj = nullptr;
    std::vector<float> conv_soa;
    uint32_t t_in = 0, t_out = 0;
    // qwen35 gated delta net
    const void * gdn_qkv = nullptr, * gdn_gate = nullptr;
    const void * ssm_conv1d = nullptr, * ssm_dt_bias = nullptr, * ssm_a = nullptr, * ssm_norm = nullptr;
    const void * ssm_alpha = nullptr, * ssm_beta = nullptr, * ssm_out = nullptr;
    uint32_t t_gdn_qkv = 0, t_gdn_gate = 0, t_ssm_alpha = 0, t_ssm_beta = 0, t_ssm_out = 0;
    // dense ffn
    const void * gate = nullptr, * up = nullptr, * down = nullptr;
    uint32_t tg = 0, tu = 0, td = 0;
    // moe
    const void * gate_inp = nullptr, * exp_probs_b = nullptr;
    const void * gate_exps = nullptr, * up_exps = nullptr, * down_exps = nullptr;
    uint32_t t_ge = 0, t_ue = 0, t_de = 0;
    // qwen4exp hyper-connections (replace attn_norm/ffn_norm entirely)
    const void * hc_attn_norm = nullptr, * hc_attn_down = nullptr, * hc_attn_up = nullptr;
    const void * hc_ffn_norm = nullptr, * hc_ffn_down = nullptr, * hc_ffn_up = nullptr;
    uint32_t t_hc_attn_down = 0, t_hc_attn_up = 0, t_hc_ffn_down = 0, t_hc_ffn_up = 0;
    // qwen4exp GDN merged beta/alpha ([beta dt_rank | alpha dt_rank])
    const void * ssm_beta_alpha = nullptr;
    uint32_t t_ssm_beta_alpha = 0;
    uint32_t gdn_idx = 0;              // index among GDN layers, for CPU state slices
    // qwen4exp shared expert
    const void * gate_inp_shexp = nullptr, * gate_shexp = nullptr;
    const void * up_shexp = nullptr, * down_shexp = nullptr;
    uint32_t t_shexp_g = 0, t_shexp_u = 0, t_shexp_d = 0;
    // qwen4exp PLE (blk.1 only)
    const void * ple_key = nullptr, * ple_value = nullptr;
    const void * ple_norm_key = nullptr, * ple_norm_query = nullptr, * ple_norm_conv = nullptr;
    const void * ple_conv1d = nullptr;
    uint32_t t_ple_key = 0, t_ple_value = 0, t_ple_conv1d = 0;
    // qwen4exp QSA indexer (full-attention layers only)
    const void * idx_q_proj = nullptr, * idx_k_proj = nullptr;
    const void * idx_q_norm = nullptr, * idx_k_norm = nullptr;
    uint32_t t_idx_q_proj = 0, t_idx_k_proj = 0;
    bool has_idx = false;
};

// Dispatches on the gguf type, so the forward pass never assumes a format.
void gemv_quant(uint32_t type, size_t rows, size_t cols, float * out,
                const void * w, const block_q8_K * aq, ThreadPool & pool) {
    switch (type) {
        case 12: gemv_q4_K_q8_K_mt(rows, cols, out, static_cast<const block_q4_K *>(w), aq, pool); break;
        case 14: gemv_q6_K_q8_K_mt(rows, cols, out, static_cast<const block_q6_K *>(w), aq, pool); break;
        // qwen4exp routes its Q5_K / IQ4_XS experts through the generic typed
        // kernel; the batched expert paths below stay q4_K/q6_K-only. F32/F16/
        // BF16 are norms and small projections in every other family, so they
        // go through the typed GEMV instead of throwing (Qwen3.8's head
        // projection is F32 and used to kill the forward pass here). The typed
        // kernel's float paths want an f32 activation, and all we carry is the
        // q8_K row, so dequantise it — d * qs is the quantiser's exact inverse.
        case 13: case 23:
            gemv_typed_mt(type, rows, cols, out, w, nullptr, aq, pool); break;
        case 0: case 1: case 30: {
            std::vector<float> xf(cols);
            for (size_t j = 0; j < cols; ++j)
                xf[j] = aq[j / QK_K].d * (float)aq[j / QK_K].qs[j % QK_K];
            gemv_typed_mt(type, rows, cols, out, w, xf.data(), nullptr, pool);
            break;
        }
        default: throw std::runtime_error("kata: unsupported weight type in forward pass: " + std::to_string(type));
    }
}

const void * require(const GgufFile & f, const std::string & name) {
    const GgufTensor * t = f.find(name);
    if (!t) throw std::runtime_error("kata: missing tensor " + name);
    return f.data(*t);
}

uint32_t type_of(const GgufFile & f, const std::string & name) {
    const GgufTensor * t = f.find(name);
    if (!t) throw std::runtime_error("kata: missing tensor " + name);
    return t->type;
}

inline void silu_inplace(float * x, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] = x[i] / (1.0f + std::exp(-x[i]));
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx512f,avx512vl,avx512dq,fma")))
static inline void silu_mul_avx512(float * g, const float * u, size_t n) {
    size_t i = 0;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 gv = _mm512_loadu_ps(g + i);
        __m512 uv = _mm512_loadu_ps(u + i);
        __m512 neg_gv = _mm512_sub_ps(zero, gv);
        __m512 exp_val = exp512_ps(neg_gv);
        __m512 denom = _mm512_add_ps(one, exp_val);
        __m512 sig = _mm512_div_ps(gv, denom);
        _mm512_storeu_ps(g + i, _mm512_mul_ps(sig, uv));
    }
    for (; i < n; ++i) {
        const float x = g[i];
        g[i] = (x / (1.0f + std::exp(-x))) * u[i];
    }
}

__attribute__((target("avx2,fma")))
static inline void silu_mul_avx2(float * g, const float * u, size_t n) {
    size_t i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_loadu_ps(g + i);
        __m256 uv = _mm256_loadu_ps(u + i);
        __m256 neg_gv = _mm256_sub_ps(zero, gv);
        __m256 exp_val = exp256_ps(neg_gv);
        __m256 denom = _mm256_add_ps(one, exp_val);
        __m256 sig = _mm256_div_ps(gv, denom);
        _mm256_storeu_ps(g + i, _mm256_mul_ps(sig, uv));
    }
    for (; i < n; ++i) {
        const float x = g[i];
        g[i] = (x / (1.0f + std::exp(-x))) * u[i];
    }
}
#endif

// SwiGLU product: g = silu(g) * u. Vectorised with AVX-512 / AVX2.
inline void silu_mul(float * g, const float * u, size_t n) {
#if defined(__x86_64__) || defined(__i386__)
    const Isa isa = cpu_isa();
    if (isa == Isa::Avx512 || isa == Isa::Avx512Vnni) {
        silu_mul_avx512(g, u, n);
        return;
    }
    if (isa == Isa::Avx2) {
        silu_mul_avx2(g, u, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        const float x = g[i];
        g[i] = (x / (1.0f + std::exp(-x))) * u[i];
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma")))
static inline void vec_add_inplace(float * dst, const float * src, size_t n) {
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j)));
    }
    for (; j < n; ++j) dst[j] += src[j];
}

__attribute__((target("avx2,fma")))
static inline void moe_accumulate(float * out, const float * down, size_t nu, size_t n_embd, const float * w, float wsum) {
    for (size_t i = 0; i < nu; ++i) {
        const float wj = w[i] / wsum;
        const float * d = down + i * n_embd;
        const __m256 wv = _mm256_set1_ps(wj);
        if (i == 0) {
            size_t j = 0;
            for (; j + 8 <= n_embd; j += 8) {
                _mm256_storeu_ps(out + j, _mm256_mul_ps(wv, _mm256_loadu_ps(d + j)));
            }
            for (; j < n_embd; ++j) out[j] = wj * d[j];
        } else {
            size_t j = 0;
            for (; j + 8 <= n_embd; j += 8) {
                _mm256_storeu_ps(out + j, _mm256_fmadd_ps(wv, _mm256_loadu_ps(d + j), _mm256_loadu_ps(out + j)));
            }
            for (; j < n_embd; ++j) out[j] += wj * d[j];
        }
    }
}
#endif

} // namespace

struct Model::Impl {
    explicit Impl(const Config & c);   // defined after the members exist


    GgufFile file;
    GgufFile ple_file;   // external per_layer_token_embd source when --ple-gguf is given
    size_t n_ctx = 0;
    size_t n_embd = 0, n_vocab = 0, n_layer = 0;
    size_t n_head = 0, n_head_kv = 0, head_dim = 0, rotary_dim = 0;
    bool is_qwen35 = false;
    size_t ssm_d_conv = 4, ssm_d_state = 128, ssm_n_group = 16, ssm_dt_rank = 48, ssm_d_inner = 6144;
    size_t full_attn_interval = 4;
    size_t n_ff = 0, n_ff_exp = 0;
    size_t n_expert = 0, n_expert_used = 0;
    size_t n_moe_layer = 0;   // MoE layers actually present (38 for LFM2.5)
    float eps = 1e-5f, rope_base = 1e4f;
    size_t l_cache = 3;  // kernel width of the shortconv
    bool sigmoid_gate = true;
    bool is_qwen4exp = false;

    // qwen4exp: hyper-connection head + shared expert weights (host pointers).
    const void * hc_out_norm = nullptr, * hc_out_down = nullptr, * hc_out_up = nullptr;
    uint32_t t_hc_out_down = 0, t_hc_out_up = 0;
    // PLE: metadata + gather table. Active only when both the qwen4exp.ple.*
    // metadata and the per_layer_token_embd tensor are present.
    bool ple_active = false;
    const void * ple_tok_embd = nullptr;
    uint32_t t_ple_tok_embd = 0;
    size_t ple_head_dim = 0, ple_n_heads = 0, ple_ngram = 0, ple_per_gram = 0;
    int32_t ple_eos = 0;
    std::vector<int64_t> ple_layers, ple_mult, ple_off, ple_vocab;
    std::vector<float> ple_emb, ple_key_out, ple_val_out, ple_gated, ple_norm_buf, ple_conv_out;
    std::vector<float> ple_hist;                 // [n_ple_layers][(kern-1)*dil][hc_dim]
    std::vector<uint32_t> ple_ring;              // last ngram-1 tokens, oldest first
    size_t n_ple_layers = 0;
    size_t n_gdn = 0;                            // count of GDN layers (CPU state)
    size_t gdn_state_dim = 0, gdn_conv_dim = 0;  // 32*128*128 / 8192
    size_t hc_rank = 256;                        // low-rank width of hc_*_down_inject (real: 260 = 256+4)
    // qwen4exp CPU scratch: HC streams + per-step GDN/MoE buffers.
    std::vector<float> hc_x, hc_xn, hc_lo, hc_gate, hc_mixed, hc_inj_a, hc_inj_f;
    std::vector<float> hc_qfull, hc_qgate, hc_qkv, hc_ba, hc_gdn_out, hc_sh_g, hc_sh_u, hc_sh_d;
    std::vector<float> gdn_state, gdn_hist;

    std::vector<Layer> layers;
    const void * tok_embd = nullptr;
    uint32_t t_tok_embd = 0;
    const void * out_w = nullptr;
    uint32_t t_out_w = 0;
    const void * out_norm = nullptr;

    // Per-layer attention slabs, then everything else, all float32.
    std::vector<float> k_cache, v_cache;   // [n_layer][n_ctx][n_head_kv*head_dim]
    // int8 copy of v_cache, same head-major layout, one f16 scale per VQ_BLK
    // values. Only v is quantised: k feeds the softmax, where an 8-bit rounding
    // changes which token wins, while v is a weighted sum (EXP-0047).
    std::vector<int8_t> v_q;
    std::vector<uint16_t> v_scale;
    // OFF by default: EXP-0047 measured int8 V at 0.72-0.74x in the shipped
    // kernel and a 1.5% whole-token regression at 4-8k context. The code stays
    // because int4 V removes twice the bytes for the same dequant ALU, but it
    // must not be reachable by accident. KATA_KVQ=<n> turns it on from n cached
    // positions, 0 disables.
    size_t v_int8_min_kv = 0;
    std::vector<float> conv_state;         // [n_layer][l_cache-1][n_embd]
    // bx of the last prefill chunk, [n_layer][l_cache-1 + ubatch][n_embd], so
    // truncate() can restore the shortconv history at any position inside it.
    std::vector<float> conv_seq;
    size_t conv_seq_pos0 = 0;              // absolute position of conv_seq row 0
    size_t conv_seq_rows = 0;              // rows of the chunk in conv_seq
    bool conv_seq_valid = false;
    std::vector<float> x, norm_out, q, k, v, attn_out, bcx;
    std::vector<float> ffn_gate, ffn_up, ffn_down;
    std::vector<float> logits;
    std::vector<block_q8_K> paq_final;   // activation rows for a multi-row lm_head
    std::vector<float> attn_scratch;   // decode attention scratch, sized once
    std::vector<float> d_logits, d_probs, d_w, d_gu, d_down;
    std::vector<std::pair<float, uint32_t>> d_sel;
    std::vector<block_q8_K> d_aq_down;
    std::vector<const block_q8_K *> d_xd, d_xgu;
    std::vector<const void *> d_wd, d_wgu;
    std::vector<block_q8_K> aq;
    // Decode-path scratch that used to be allocated per call. Steady-state
    // decode was paying a malloc/free for every one of the 30 shortconv layers.
    std::vector<block_q8_K> spr_3, spr_ao;
    std::vector<float> spr_out;
    float * logits_ptr = nullptr;

    // Prefill works on a chunk of tokens at a time; every buffer below is
    // [ubatch][width] and reused across chunks.
    size_t ubatch = 1;
    std::vector<float> px, pprev, pnorm, pffn, pffn2, pffn_out, phc_x;
    std::vector<float> pq, pk, pv, pattn, pbcx, pexpacc;
    // RoPE tables for one prefill chunk; depend on position only, so they are
    // shared by all 10 attention layers instead of rebuilt per row per layer.
    std::vector<float> rope_cos, rope_sin;
    std::vector<float> pconv_out, pbx;
    std::vector<block_q8_K> paq;
    // MoE scratch, sized once. Sized per single-expert bucket (ubatch) rather
    // than ubatch * n_expert_used to eliminate hundreds of MB of allocation churn.
    struct ExpertPair { uint32_t expert, token; float weight; };
    struct TokenChoice { uint32_t expert; float weight; };
    std::vector<float> mprobs;
    std::vector<ExpertPair> mpairs;
    std::vector<TokenChoice> mchoices;
    std::vector<uint32_t> m_counts, m_offsets, m_head;
    std::vector<std::pair<float, uint32_t>> msel;
    std::vector<block_q8_K> maq_g, maq_d;
    std::vector<float> mgout, muout, mdout;
    std::vector<uint32_t> mptok;
    std::vector<float> mpw;
    // Everything below comes from the resolved Config (ADR 0002). No getenv in
    // this file: the environment is read exactly once, in resolve_config.
    Config cfg;
    PlacementPlan placement;
    struct GpuLayer {
        DeviceBuffer attn_norm, ffn_norm;
        DeviceBuffer wq, wk, wv, wqkv, wo, q_norm, k_norm;
        DeviceBuffer conv, in_proj, out_proj;
        DeviceBuffer gdn_qkv, gdn_gate, ssm_conv1d, ssm_dt_bias, ssm_a, ssm_norm, ssm_alpha, ssm_beta, ssm_out;
        DeviceBuffer gdn_qkv_f16, ssm_out_f16;
        DeviceBuffer hc_attn_norm, hc_attn_down, hc_attn_up;
        DeviceBuffer hc_ffn_norm, hc_ffn_down, hc_ffn_up;
        DeviceBuffer hc_attn_down_f16, hc_ffn_down_f16;
        DeviceBuffer hc_attn_up_f16, hc_ffn_up_f16;
        DeviceBuffer shexp_gate_inp, shexp_gate, shexp_up, shexp_gu, shexp_down;
        DeviceBuffer shexp_gu_f16, shexp_down_f16;
        DeviceBuffer gate, up, w_gu, down;
        DeviceBuffer gate_inp, exp_probs_b;
        DeviceBuffer exp_gate_ptrs, exp_up_ptrs, exp_down_ptrs;
        DeviceBuffer exp_gate_slab, exp_up_slab, exp_down_slab;
        std::vector<const void *> exp_gate_dev, exp_up_dev, exp_down_dev;
        std::vector<uint8_t> exp_on_gpu;
        bool all_exp_on_gpu = false;
        uint32_t tq = 0, tk = 0, tv = 0, to = 0;
        uint32_t t_in = 0, t_out = 0;
        uint32_t t_gdn_qkv = 0, t_gdn_gate = 0, t_ssm_alpha = 0, t_ssm_beta = 0, t_ssm_out = 0;
        uint32_t t_hc_attn_down = 0, t_hc_attn_up = 0, t_hc_ffn_down = 0, t_hc_ffn_up = 0;
        uint32_t t_shexp_g = 0, t_shexp_u = 0, t_shexp_d = 0;
        uint32_t tg = 0, tu = 0, td = 0;
        uint32_t t_ge = 0, t_ue = 0, t_de = 0;
        // QSA indexer + per-layer key state
        DeviceBuffer idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm, idx_pooled, idx_tail;
        DeviceBuffer idx_q_proj_f16, idx_k_proj_f16;
        DeviceBuffer idx_pooled_snap, idx_tail_snap;
        bool has_idx = false;
    };
    uint32_t gpu_t_tok_embd = 0;
    uint32_t gpu_t_hc_out_down = 0, gpu_t_hc_out_up = 0;
    std::vector<GpuLayer> gpu_layers;
    DeviceBuffer gpu_tok_embd, gpu_out_norm;
    DeviceBuffer gpu_hc_out_norm, gpu_hc_out_down, gpu_hc_out_up, gpu_hc_out_down_f16,
        gpu_hc_out_up_f16;
    DeviceBuffer gpu_hc_x, gpu_hc_xn, gpu_hc_lo, gpu_hc_gate, gpu_hc_inj, gpu_shexp_logit, gpu_shexp_out;
    DeviceBuffer gpu_gdn_conv_hist, gpu_gdn_state, gpu_gdn_z, gpu_gdn_alpha, gpu_gdn_beta, gpu_q_gate;
    DeviceBuffer gpu_pgdn_z, gpu_pgdn_alpha, gpu_pgdn_beta, gpu_pq_gate;
    DeviceBuffer gpu_k_cache, gpu_v_cache, gpu_k_scales, gpu_v_scales, gpu_conv_state;
    DeviceBuffer gpu_rope_cos, gpu_rope_sin;
    DeviceBuffer gpu_x, gpu_norm_out, gpu_q, gpu_k, gpu_v, gpu_attn_out, gpu_bcx, gpu_spr_out;
    DeviceBuffer gpu_ffn_gate, gpu_ffn_up, gpu_ffn_down, gpu_logits, gpu_aq;
    DeviceBuffer gpu_moe_logits, gpu_moe_gu, gpu_moe_down, gpu_moe_aq_down, gpu_moe_scratch;
    DeviceBuffer gpu_pos;
    DeviceBuffer gpu_argmax_bv, gpu_argmax_bi, gpu_argmax_tok;
    bool mtp_ready = false;
    uint32_t mtp_t_attn = 12, mtp_t_exp = 12, mtp_t_shexp = 12, mtp_t_head = 14;
    DeviceBuffer mtp_fc_emb, mtp_fc_hidden, mtp_hnorm, mtp_enorm;
    DeviceBuffer mtp_hc_attn_norm, mtp_hc_attn_down, mtp_hc_attn_up;
    DeviceBuffer mtp_hc_ffn_norm, mtp_hc_ffn_down, mtp_hc_ffn_up;
    DeviceBuffer mtp_head_norm, mtp_head_down, mtp_head_up;
    DeviceBuffer mtp_q_norm, mtp_k_norm, mtp_attn_q, mtp_attn_k, mtp_attn_v, mtp_attn_o;
    DeviceBuffer mtp_gate_inp, mtp_gate_inp_shexp, mtp_gate_shexp, mtp_up_shexp, mtp_down_shexp;
    DeviceBuffer mtp_exp_gate, mtp_exp_up, mtp_exp_down;
    DeviceBuffer mtp_exp_gate_ptrs, mtp_exp_up_ptrs, mtp_exp_down_ptrs;
    DeviceBuffer mtp_emb, mtp_hn, mtp_e2, mtp_tmp, mtp_R, mtp_win_R, mtp_logits, mtp_head_w;
    DeviceBuffer mtp_b_emb, mtp_b_hn, mtp_b_dhc, mtp_b_mixed, mtp_b_lo, mtp_b_pack,
        mtp_b_gate, mtp_b_k, mtp_b_v;
    size_t mtp_b_cap = 0;
    std::vector<float> mtp_b_host;
    std::vector<uint32_t> mtp_dvocab;
    size_t mtp_head_n = 0;
    bool mtp_debug = false;
    bool mtp_spec_active = false;
    size_t mtp_verify_pos = SIZE_MAX, mtp_verify_n = 0;
    DeviceBuffer mtp_k_cache, mtp_v_cache;
    bool mtp_pred_valid = false;
    uint32_t mtp_pred = 0;
    DeviceGraph gpu_graph, gpu_graph_draft;
    DeviceBuffer gpu_conv_snap, gpu_conv_ring;
    size_t gpu_conv_ring_cap = 0;
    bool all_moe_on_gpu = false;
    DeviceBuffer gpu_phc_x, gpu_phc_xn, gpu_phc_lo, gpu_phc_gate, gpu_phc_pack;
    std::vector<DeviceBuffer> gpu_ple_key, gpu_ple_value;
    std::vector<DeviceBuffer> gpu_ple_norm_key, gpu_ple_norm_query, gpu_ple_norm_conv,
                              gpu_ple_conv1d;
    std::vector<uint32_t> ple_t_key, ple_t_value;
    DeviceBuffer gpu_ple_emb, gpu_ple_key_out, gpu_ple_val_out;
    DeviceBuffer gpu_ple_hist, gpu_ple_x1, gpu_ple_gate1;
    DeviceBuffer gpu_pple_emb, gpu_pple_key, gpu_pple_val, gpu_pple_x, gpu_pple_gate;
    std::vector<float> pple_emb, pple_key, pple_val;
    DeviceBuffer gpu_pgdn_conv, gpu_pwqkv, gpu_pshexp_logit, gpu_pshexp_out;
    size_t gpu_prefill_cap = 0;
    DeviceBuffer gpu_px, gpu_pnorm, gpu_pq, gpu_pk, gpu_pv, gpu_pattn;
    DeviceBuffer gpu_pbcx, gpu_pspr, gpu_pffn_g, gpu_pffn_u, gpu_pffn_out, gpu_paq;
    DeviceBuffer gpu_pmoe_logits, gpu_pmoe_tok, gpu_pmoe_pair_idx, gpu_pmoe_pair_w;
    DeviceBuffer gpu_pmoe_offsets, gpu_pmoe_counts, gpu_pmoe_head, gpu_pw_f16;
    DeviceBuffer gpu_pmoe_x_f16;
    DeviceBuffer gpu_pmoe_active;
    DeviceBuffer gpu_pmoe_aq_in, gpu_pmoe_g, gpu_pmoe_u, gpu_pmoe_aq_d, gpu_pmoe_down;
        DeviceBuffer gpu_idx_k, gpu_idx_q_raw, gpu_idx_q, gpu_idx_scores, gpu_idx_ids;
        DeviceBuffer gpu_idx_x_bf16;
    DeviceBuffer gpu_qsa_attn_scratch;
    DeviceBuffer gpu_verify_logits, gpu_verify_targets;
    DeviceBuffer gpu_verify_moe;
    size_t gpu_verify_moe_bytes = 0;
    DeviceBuffer verify_gdn_snap, verify_hist_snap, verify_ple_snap;
    size_t verify_qsa_pool_bytes = 0;
    std::vector<uint32_t> verify_ple_ring_snap;
    DeviceBuffer gpu_rope_tab_cos, gpu_rope_tab_sin;
    size_t n_qsa_layers = 0;
    bool qsa_state_ok = false;
    const ModelState * qsa_owner = nullptr;
    size_t qsa_next_pos = 0;
    ThreadPool pool;
    std::string dump_dir;
    // Per-phase wall clock, printed only when profile is set.
    bool prof = false;
    size_t dump_pos = 0;
    bool router_log = false;   // dump_pos: which decode position the per-layer dumps capture
    double t_emb = 0, t_mix = 0, t_ffn = 0, t_lm = 0, t_norm = 0, t_mm = 0, t_q = 0;
    double t_tot = 0;
    // MoE sub-phase split (EXP-0051). Instrumented, never re-implemented:
    // these are the real call sites, so the numbers cannot drift.
    double moe_router = 0, moe_pack = 0, moe_q8 = 0, moe_gemm = 0, moe_silu = 0, moe_scat = 0,
           moe_down = 0;
    size_t moe_buckets = 0, moe_pairs = 0, moe_dispatch = 0;
    // Prefill attention decomposition: the 32k profile puts 45% of a 136 s run here,
    // and "attention is slow" is not actionable until QKV, prep, core and O-proj are
    // separated -- the core is the only part a tiled kernel can fix.
    double a_qkv = 0, a_prep = 0, a_core_t = 0, a_out = 0;
    // shortconv split: 30 of 40 layers are shortconv, so a single "conv" number
    // hid whether the cost is the in_proj GEMM, the 3-tap kernel, or out_proj.
    double t_in_proj = 0, t_conv_core = 0, t_out_proj = 0;
    double t_attn = 0, t_conv = 0, t_core = 0;
    // Expert routing heat: how many (token, expert) selections land on each
    // expert, per MoE layer. This is the input to any residency decision, and
    // it costs one increment where the pair is already counted (m_counts).
    std::vector<uint64_t> heat;
    // Per-decode-step routing record (EXP-0078). Empty unless armed.
    std::vector<uint32_t> rec;      // [step][moe_layer][n_expert_used]
    size_t rec_moe_index = 0;       // MoE layer counter within the current step
    // Armed flag, because `rec` is empty right after routing_record_start():
    // gating the resize on !rec.empty() meant the record never grew at all.
    bool rec_armed = false;
    size_t n_mm = 0;
    struct Tick { double * acc; bool on; std::chrono::steady_clock::time_point t0;
        Tick(double * a, bool o) : acc(a), on(o), t0(std::chrono::steady_clock::now()) {}
        ~Tick() { if (on) *acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } };
    void dump(const char * name, const float * v, size_t n) const {
        if (dump_dir.empty()) return;
        const std::string path = dump_dir + "/k_" + name + ".bin";
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) return;
        std::fwrite(v, sizeof(float), n, f);
        std::fclose(f);
    }


    void alloc() {
        const size_t kv = n_head_kv * head_dim;
        // Value from the resolved config, not from the environment: the cache
        // must be quantised from the first token or the first few positions
        // would be read from stale zeros.
        v_int8_min_kv = cfg.kv_int8_min_kv;
        if (placement.resolved.kv == Device::Cpu) {
            k_cache.assign(n_layer * n_ctx * kv, 0.0f);
            // shortcut: with int8 v the float32 cache is only needed by prefill, so
            // it is allocated but never written in decode. Drop it once prefill has
            // its own int8 path.
            v_cache.assign(n_layer * n_ctx * kv, 0.0f);
            if (v_int8_min_kv > 0) {
                v_q.assign(n_layer * n_ctx * kv, 0);
                v_scale.assign(n_layer * n_ctx * kv / VQ_BLK, 0);
            }
        }
        conv_state.assign(n_layer * (l_cache - 1) * n_embd, 0.0f);
        x.assign(n_embd, 0.0f);
        norm_out.assign(n_embd, 0.0f);
        q.assign(n_head * head_dim, 0.0f);
        k.assign(n_head_kv * head_dim, 0.0f);
        v.assign(n_head_kv * head_dim, 0.0f);
        attn_out.assign(n_head * head_dim, 0.0f);
        bcx.assign(3 * n_embd, 0.0f);
        ffn_gate.assign(std::max(n_ff, n_ff_exp), 0.0f);
        ffn_up.assign(std::max(n_ff, n_ff_exp), 0.0f);
        ffn_down.assign(n_embd, 0.0f);
        logits.assign(n_vocab, 0.0f);
        logits_ptr = logits.data();
        aq.assign(std::max({n_embd, n_ff, n_ff_exp}) / QK_K + 1, {});
        // Decode-path scratch. moe_ffn used to allocate eight vectors per layer,
        // 38 layers per token; the same reuse that EXP-0031 brought to prefill.
        const size_t nu = n_expert_used;
        d_logits.assign(n_expert, 0.0f);
        d_probs.assign(n_expert, 0.0f);
        d_sel.resize(n_expert);
        d_w.assign(nu, 0.0f);
        d_gu.assign(2 * nu * n_ff_exp, 0.0f);
        d_aq_down.assign(nu * (n_ff_exp / QK_K), {});
        d_down.assign(nu * n_embd, 0.0f);
        d_xd.resize(nu);
        d_wd.resize(nu);
        d_wgu.resize(2 * nu);
        d_xgu.resize(2 * nu);
        // grouped decode attention wants n_heads/n_kv_heads floats per cached
        // position plus 8 for the tail.
        rope_cos.assign(ubatch * (head_dim / 2), 0.0f);
        rope_sin.assign(ubatch * (head_dim / 2), 0.0f);
        attn_scratch.assign(attention_scratch_floats_grouped_mt(
                                AttnArgs{nullptr, nullptr, nullptr, n_ctx, n_head, n_head_kv, head_dim,
                                         0.0f, nullptr}, pool.size()),
                            0.0f);
        spr_3.assign(3 * n_embd / QK_K, {});
        spr_ao.assign(n_embd / QK_K, {});
        spr_out.assign(n_embd, 0.0f);

        // 1024 measured 253.6 tok/s vs 231.8 at 512 on a 544-token prompt: the
        // per-layer expert buckets get twice as many rows, so the small-m GEMM
        // penalty is paid on half as many calls. Qwen4 prefill trades moe for
        // attn/gdn at 4096 and gates the large-chunk GDN WMMA path on it.
        ubatch = std::min<size_t>(n_ctx, is_qwen4exp ? 4096 : 1024);
        dump_pos = cfg.dump_pos;
        if (cfg.ubatch != 0) {
            ubatch = std::max<size_t>(1, cfg.ubatch);
            ubatch = std::min<size_t>(ubatch, n_ctx);
        }
        const size_t pkv = n_head_kv * head_dim;
        const size_t wide = std::max(n_ff, n_ff_exp);
        // Sized here, not with conv_state above: ubatch is only final at this
        // point, and allocating before the assignment sized the buffer for one
        // row while shortconv_rows writes the whole chunk.
        conv_seq.assign(n_layer * (ubatch + (l_cache - 1)) * n_embd, 0.0f);
        paq_final.assign(ubatch * (n_embd / QK_K), {});
        px.assign(ubatch * n_embd, 0.0f);
        pprev.assign(ubatch * n_embd, 0.0f);
        pnorm.assign(ubatch * n_embd, 0.0f);
        pffn.assign(ubatch * wide, 0.0f);
        pffn2.assign(ubatch * wide, 0.0f);
        pffn_out.assign(ubatch * n_embd, 0.0f);
        pq.assign(ubatch * n_head * head_dim, 0.0f);
        pk.assign(ubatch * pkv, 0.0f);
        pv.assign(ubatch * pkv, 0.0f);
        pattn.assign(ubatch * n_head * head_dim, 0.0f);
        pbcx.assign(ubatch * 3 * n_embd, 0.0f);
        pexpacc.assign(ubatch * n_embd, 0.0f);
        pconv_out.assign(ubatch * n_embd, 0.0f);
        pbx.assign((ubatch + l_cache) * n_embd, 0.0f);
        paq.assign(ubatch * std::max({n_embd, n_ff, n_ff_exp}) / QK_K, {});

        const size_t np_max = ubatch * n_expert_used;
        mprobs.assign(ubatch * n_expert, 0.0f);
        mpairs.resize(np_max);
        mchoices.resize(np_max);
        m_counts.assign(n_expert, 0);
        m_offsets.assign(n_expert, 0);
        m_head.assign(n_expert, 0);
        msel.resize(n_expert);
        // Sized per expert bucket (max ubatch) instead of np_max (ubatch * n_expert_used),
        // saving ~160 MB of RAM while maintaining identical functionality.
        maq_g.assign(ubatch * (n_embd / QK_K), {});
        maq_d.assign(ubatch * (n_ff_exp / QK_K), {});
        mgout.assign(ubatch * n_ff_exp, 0.0f);
        muout.assign(ubatch * n_ff_exp, 0.0f);
        mdout.assign(ubatch * n_embd, 0.0f);
        mptok.resize(ubatch);
        mpw.resize(ubatch);

        if (is_qwen4exp) {
            const size_t hc_dim = kata::HC_STREAMS * n_embd;
            hc_x.assign(hc_dim, 0.0f);
            phc_x.assign(ubatch * hc_dim, 0.0f);
            hc_xn.assign(hc_dim, 0.0f);
            hc_lo.assign(hc_rank + kata::HC_STREAMS, 0.0f);   // lo-rank rows + inject
            hc_gate.assign(hc_dim, 0.0f);                     // per-element gate [HC * n_embd]
            hc_mixed.assign(n_embd, 0.0f);
            hc_inj_a.assign(kata::HC_STREAMS, 0.0f);
            hc_inj_f.assign(kata::HC_STREAMS, 0.0f);
            hc_qfull.assign(2 * n_head * head_dim, 0.0f);   // fused [q|gate] 8192
            hc_qgate.assign(n_head * head_dim, 0.0f);
            gdn_conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;   // 8192
            hc_qkv.assign(gdn_conv_dim + ssm_d_inner, 0.0f);              // qkv | z
            hc_ba.assign(2 * ssm_dt_rank, 0.0f);
            hc_gdn_out.assign(ssm_d_inner, 0.0f);
            hc_sh_g.assign(n_ff_exp, 0.0f);
            hc_sh_u.assign(n_ff_exp, 0.0f);
            hc_sh_d.assign(n_embd, 0.0f);
            gdn_state_dim = (ssm_d_inner / ssm_d_state) * ssm_d_state * ssm_d_state;
            gdn_state.assign(n_gdn * gdn_state_dim, 0.0f);
            gdn_hist.assign(n_gdn * 3 * gdn_conv_dim, 0.0f);
            if (n_ple_layers > 0) {
                const size_t embw = ple_head_dim * ple_n_heads;
                const size_t kern = 4;                          // depthwise conv kernel width
                const size_t dil = ple_ngram;
                ple_hist.assign(n_ple_layers * (kern - 1) * dil * hc_dim, 0.0f);
                ple_emb.assign(embw, 0.0f);
                ple_key_out.assign(hc_dim, 0.0f);
                ple_val_out.assign(n_embd, 0.0f);
                ple_gated.assign(hc_dim, 0.0f);
                ple_norm_buf.assign(hc_dim, 0.0f);
                ple_conv_out.assign(hc_dim, 0.0f);
                ple_ring.assign(std::max<size_t>(1, ple_ngram - 1), ple_eos >= 0 ? (uint32_t)ple_eos : 0);
            }
        }
    }

    static DeviceBuffer upload_buf(const Backend & gpu, const void * src, size_t bytes) {
        DeviceBuffer b = gpu.alloc_buffer(bytes);
        if (bytes > 0) b.upload(src, bytes);
        return b;
    }

    static size_t repacked_type_bytes(const Backend & gpu, uint32_t type, size_t n_bytes) {
        if (gpu.supports_repack()) {
            if (type == 12) return (n_bytes / sizeof(block_q4_K)) * sizeof(GpuQ4KBlock);
            if (type == 14) return (n_bytes / sizeof(block_q6_K)) * sizeof(GpuQ6KBlock);
        }
        return n_bytes;
    }

    static uint32_t repacked_type_id(const Backend & gpu, uint32_t type) {
        if (gpu.supports_repack()) {
            if (type == 12) return GGML_TYPE_GPU_Q4_K;
            if (type == 14) return GGML_TYPE_GPU_Q6_K;
        }
        return type;
    }

    static DeviceBuffer upload_tensor(const Backend & gpu, const GgufFile & f, const std::string & name) {
        const GgufTensor * t = f.find(name);
        if (!t) throw std::runtime_error("kata: missing tensor " + name);
        return upload_buf(gpu, f.data(*t), t->n_bytes);
    }

    // Pre-dequantize Q8_0 HC-down rows once at load to FP16 so the dense
    // GEMM reuses them (hipBLASLt path or WMMA fallback) without per-tile unpack.
    // Use the GPU dequant kernel so fp16 rounding matches the generic path bitwise.
    static DeviceBuffer dequant_q8_device_f16(const Backend & gpu, const DeviceBuffer & src,
                                              size_t q8_bytes) {
        if (!src.valid() || q8_bytes < sizeof(kata::block_q8_0)) return DeviceBuffer{};
        const size_t n = (q8_bytes / sizeof(kata::block_q8_0)) * 32;
        DeviceBuffer dst = gpu.alloc_buffer(n * sizeof(uint16_t));
        if (!dst.valid()) return dst;
        gpu.dequant_to_f16(8, src.data(), dst.data(), n);
        gpu.synchronize();
        return dst;
    }

    // Large prefill-only copies must leave WDDM headroom; crossing the
    // ~1.5 GB free-VRAM floor turns the MoE prefill stage ~4x slower
    // (EXP-0111 Addendum 127/180). Skip the copy when it would breach it.
    static bool vram_prefill_copy_ok(const Backend & gpu, size_t bytes) {
        const DeviceCaps caps = gpu.device_caps();
        if (!caps.available || caps.free_vram_bytes == 0) return true;
        // ubatch=4096 prefill buffers alone take ~2.4 GB; keep at least
        // 4 GiB free after the copies so ensure_gpu_prefill_buffers cannot
        // push the device into WDDM thrash.
        constexpr size_t kReserve = size_t(4096) << 20;
        return caps.free_vram_bytes > bytes + kReserve;
    }

    static DeviceBuffer upload_q8_0_as_f16(const Backend & gpu, const GgufFile & f,
                                            const std::string & name, const DeviceBuffer & src) {
        const GgufTensor * t = f.find(name);
        if (!t || t->type != 8) return DeviceBuffer{};
        return dequant_q8_device_f16(gpu, src, t->n_bytes);
    }

    static DeviceBuffer upload_tensor_repack(const Backend & gpu, const GgufFile & f,
                                             const std::string & name, uint32_t & out_type) {
        const GgufTensor * t = f.find(name);
        if (!t) throw std::runtime_error("kata: missing tensor " + name);
        out_type = repacked_type_id(gpu, t->type);
        if (gpu.supports_repack() && t->type == 12) {
            const size_t n_blk = t->n_bytes / sizeof(block_q4_K);
            DeviceBuffer src = upload_buf(gpu, f.data(*t), t->n_bytes);
            DeviceBuffer dst = gpu.alloc_buffer(n_blk * sizeof(GpuQ4KBlock));
            gpu.repack_q4_K(src.data(), dst.data(), n_blk);
            gpu.synchronize();
            return dst;
        }
        if (gpu.supports_repack() && t->type == 14) {
            const size_t n_blk = t->n_bytes / sizeof(block_q6_K);
            DeviceBuffer src = upload_buf(gpu, f.data(*t), t->n_bytes);
            DeviceBuffer dst = gpu.alloc_buffer(n_blk * sizeof(GpuQ6KBlock));
            gpu.repack_q6_K(src.data(), dst.data(), n_blk);
            gpu.synchronize();
            return dst;
        }
        return upload_buf(gpu, f.data(*t), t->n_bytes);
    }

    static void upload_repacked_into(const Backend & gpu, const GgufFile & f, const GgufTensor & t,
                                     DeviceBuffer & dst, size_t dst_byte_off) {
        if (gpu.supports_repack() && t.type == 12) {
            const size_t n_blk = t.n_bytes / sizeof(block_q4_K);
            DeviceBuffer src = upload_buf(gpu, f.data(t), t.n_bytes);
            gpu.repack_q4_K(src.data(), static_cast<uint8_t *>(dst.data()) + dst_byte_off, n_blk);
            gpu.synchronize();
        } else if (gpu.supports_repack() && t.type == 14) {
            const size_t n_blk = t.n_bytes / sizeof(block_q6_K);
            DeviceBuffer src = upload_buf(gpu, f.data(t), t.n_bytes);
            gpu.repack_q6_K(src.data(), static_cast<uint8_t *>(dst.data()) + dst_byte_off, n_blk);
            gpu.synchronize();
        } else {
            dst.upload(f.data(t), t.n_bytes, dst_byte_off);
        }
    }

    // The per-layer indexer pools are global GPU state: only a contiguous GPU
    // prefill+decode sequence on the same ModelState may append/select from them.
    bool qsa_active_at(ModelState & st) {
        if (n_qsa_layers == 0) return false;
        if (st.pos == 0) {
            qsa_owner = &st;
            qsa_next_pos = 0;
            qsa_state_ok = true;
            return true;
        }
        return qsa_state_ok && qsa_owner == &st && qsa_next_pos == st.pos;
    }
    void qsa_invalidate() {
        qsa_state_ok = false;
        qsa_owner = nullptr;
        qsa_next_pos = 0;
    }

    void alloc_gpu() {
        gpu_layers.clear();
        n_qsa_layers = 0;
        if (!placement.uses_gpu()) return;
        const Backend * gpu = gpu_backend();
        if (!gpu) throw std::runtime_error("kata: GPU placement resolved without GPU backend");

        const size_t kv = n_head_kv * head_dim;
        size_t n_attn_layers = 0;
        for (const Layer & L : layers) if (L.attn) ++n_attn_layers;

        if (placement.resolved.kv == Device::Gpu) {
            const size_t kv_bytes = (cfg.gpu_kv_dtype == KvDtype::Int4)
                ? (n_attn_layers * n_ctx * (kv >> 1))
                : (n_attn_layers * n_ctx * kv * (cfg.gpu_kv_dtype == KvDtype::Int8 ? 1 : (cfg.gpu_kv_dtype == KvDtype::Fp16 ? 2 : 4)));
            gpu_k_cache = gpu->alloc_buffer(kv_bytes);
            gpu_v_cache = gpu->alloc_buffer(kv_bytes);
            gpu_k_cache.zero();
            gpu_v_cache.zero();
            if (cfg.gpu_kv_dtype == KvDtype::Int8 || cfg.gpu_kv_dtype == KvDtype::Int4) {
                const size_t sb = n_attn_layers * n_ctx * (kv / 32) * sizeof(uint16_t);
                gpu_k_scales = gpu->alloc_buffer(sb);
                gpu_v_scales = gpu->alloc_buffer(sb);
                gpu_k_scales.zero();
                gpu_v_scales.zero();
            }
        }

        if (placement.resolved.fixed == Device::Gpu) {
            const char * lm_name = file.find("output.weight") ? "output.weight" : "token_embd.weight";
            gpu_tok_embd = upload_tensor_repack(*gpu, file, lm_name, gpu_t_tok_embd);
            if (is_qwen4exp) {
                gpu_hc_out_norm = upload_tensor(*gpu, file, "output_hc_norm.weight");
                gpu_hc_out_down = upload_tensor(*gpu, file, "output_hc_down.weight");
                gpu_hc_out_down_f16 = upload_q8_0_as_f16(*gpu, file, "output_hc_down.weight", gpu_hc_out_down);
                gpu_t_hc_out_down = t_hc_out_down;
                gpu_hc_out_up = upload_tensor(*gpu, file, "output_hc_up.weight");
                gpu_hc_out_up_f16 = upload_q8_0_as_f16(*gpu, file, "output_hc_up.weight", gpu_hc_out_up);
                gpu_t_hc_out_up = t_hc_out_up;
            } else {
                gpu_out_norm = upload_tensor(*gpu, file, file.find("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight");
            }
            if (is_qwen35 || is_qwen4exp) {
                size_t n_gdn_cnt = 0;
                for (const Layer & L : layers) if (L.is_gdn) ++n_gdn_cnt;
                const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
                gpu_gdn_conv_hist = gpu->alloc_buffer(n_gdn_cnt * (ssm_d_conv - 1) * conv_dim * sizeof(float));
                gpu_gdn_state = gpu->alloc_buffer(n_gdn_cnt * ssm_dt_rank * ssm_d_state * ssm_d_state * sizeof(float));
                gpu_gdn_conv_hist.zero();
                gpu_gdn_state.zero();
            } else {
                gpu_conv_state = gpu->alloc_buffer(n_layer * (l_cache - 1) * n_embd * sizeof(float));
                gpu_conv_state.zero();
                gpu_conv_snap = gpu->alloc_buffer(n_layer * (l_cache - 1) * n_embd * sizeof(float));
                {
                    const size_t rope_bytes = n_ctx * (head_dim >> 1) * sizeof(float);
                    gpu_rope_cos = gpu->alloc_buffer(rope_bytes);
                    gpu_rope_sin = gpu->alloc_buffer(rope_bytes);
                    gpu->precompute_rope_table(static_cast<float *>(gpu_rope_cos.data()),
                                               static_cast<float *>(gpu_rope_sin.data()),
                                               n_ctx, head_dim, rope_base);
                }
            }

            if (is_qwen4exp) {
                const size_t half = rotary_dim / 2;
                std::vector<float> rc(n_ctx * half), rs(n_ctx * half);
                std::vector<double> inv(half);
                for (size_t i = 0; i < half; ++i)
                    inv[i] = std::pow(static_cast<double>(rope_base),
                                      -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
                for (size_t p = 0; p < n_ctx; ++p)
                    for (size_t i = 0; i < half; ++i) {
                        const double ang = static_cast<double>(p) * inv[i];
                        rc[p * half + i] = static_cast<float>(std::cos(ang));
                        rs[p * half + i] = static_cast<float>(std::sin(ang));
                    }
                gpu_rope_tab_cos = gpu->alloc_buffer(rc.size() * sizeof(float));
                gpu_rope_tab_sin = gpu->alloc_buffer(rs.size() * sizeof(float));
                gpu_rope_tab_cos.upload(rc.data(), rc.size() * sizeof(float));
                gpu_rope_tab_sin.upload(rs.data(), rs.size() * sizeof(float));
            }
            gpu_layers.resize(n_layer);
            for (size_t il = 0; il < n_layer; ++il) {
                const Layer & L = layers[il];
                GpuLayer & gl = gpu_layers[il];
                const std::string p = "blk." + std::to_string(il) + ".";
                if (is_qwen4exp) {
                    gl.hc_attn_norm = upload_tensor(*gpu, file, p + "hc_attn_norm.weight");
                    gl.hc_attn_down = upload_tensor(*gpu, file, p + "hc_attn_down_inject.weight");
                    gl.hc_attn_down_f16 = upload_q8_0_as_f16(*gpu, file, p + "hc_attn_down_inject.weight", gl.hc_attn_down);
                    gl.t_hc_attn_down = L.t_hc_attn_down;
                    gl.hc_attn_up = upload_tensor(*gpu, file, p + "hc_attn_up.weight");
                    gl.hc_attn_up_f16 = upload_q8_0_as_f16(*gpu, file, p + "hc_attn_up.weight", gl.hc_attn_up);
                    gl.t_hc_attn_up = L.t_hc_attn_up;
                    gl.hc_ffn_norm = upload_tensor(*gpu, file, p + "hc_ffn_norm.weight");
                    gl.hc_ffn_down = upload_tensor(*gpu, file, p + "hc_ffn_down_inject.weight");
                    gl.hc_ffn_down_f16 = upload_q8_0_as_f16(*gpu, file, p + "hc_ffn_down_inject.weight", gl.hc_ffn_down);
                    gl.t_hc_ffn_down = L.t_hc_ffn_down;
                    gl.hc_ffn_up = upload_tensor(*gpu, file, p + "hc_ffn_up.weight");
                    gl.hc_ffn_up_f16 = upload_q8_0_as_f16(*gpu, file, p + "hc_ffn_up.weight", gl.hc_ffn_up);
                    gl.t_hc_ffn_up = L.t_hc_ffn_up;
                } else {
                    gl.attn_norm = upload_tensor(*gpu, file, p + "attn_norm.weight");
                    gl.ffn_norm = upload_tensor(*gpu, file, p + (is_qwen35 ? "post_attention_norm.weight" : "ffn_norm.weight"));
                }
                if (L.attn) {
                    if (is_qwen4exp && L.has_idx) {
                        gl.has_idx = true;
                        gl.idx_q_proj = upload_tensor(*gpu, file, p + "indexer.q_proj.weight");
                        gl.idx_k_proj = upload_tensor(*gpu, file, p + "indexer.k_proj.weight");
                        if (const GgufTensor * tq = file.find(p + "indexer.q_proj.weight");
                            tq && tq->type == 30) {
                            const size_t n = tq->n_bytes / 2;
                            gl.idx_q_proj_f16 = gpu->alloc_buffer(n * sizeof(uint16_t));
                            if (gl.idx_q_proj_f16.valid())
                                gpu->dequant_to_f16(30, gl.idx_q_proj.data(),
                                                    gl.idx_q_proj_f16.data(), n);
                        }
                        if (const GgufTensor * tk = file.find(p + "indexer.k_proj.weight");
                            tk && tk->type == 30) {
                            const size_t n = tk->n_bytes / 2;
                            gl.idx_k_proj_f16 = gpu->alloc_buffer(n * sizeof(uint16_t));
                            if (gl.idx_k_proj_f16.valid())
                                gpu->dequant_to_f16(30, gl.idx_k_proj.data(),
                                                    gl.idx_k_proj_f16.data(), n);
                        }
                        gl.idx_q_norm = upload_tensor(*gpu, file, p + "indexer.q_norm.weight");
                        gl.idx_k_norm = upload_tensor(*gpu, file, p + "indexer.k_norm.weight");
                        const size_t max_blocks = (n_ctx + 3) / 4 + 2;
                        gl.idx_pooled = gpu->alloc_buffer(max_blocks * 128 * sizeof(float));
                        gl.idx_tail = gpu->alloc_buffer(4 * 128 * sizeof(float));
                        ++n_qsa_layers;
                    }
                    if (is_qwen4exp) {
                        const GgufTensor * tq = file.find(p + "attn_q.weight");
                        const GgufTensor * tk = file.find(p + "attn_k.weight");
                        const GgufTensor * tv = file.find(p + "attn_v.weight");
                        gl.tq = tq->type; gl.tk = tk->type; gl.tv = tv->type;
                        if (gl.tq == gl.tk && gl.tk == gl.tv) {
                            gl.wqkv = gpu->alloc_buffer(tq->n_bytes + tk->n_bytes + tv->n_bytes);
                            gl.wqkv.upload(file.data(*tq), tq->n_bytes, 0);
                            gl.wqkv.upload(file.data(*tk), tk->n_bytes, tq->n_bytes);
                            gl.wqkv.upload(file.data(*tv), tv->n_bytes, tq->n_bytes + tk->n_bytes);
                        } else {
                            gl.wq = upload_tensor(*gpu, file, p + "attn_q.weight");
                            gl.wk = upload_tensor(*gpu, file, p + "attn_k.weight");
                            gl.wv = upload_tensor(*gpu, file, p + "attn_v.weight");
                        }
                    } else {
                        gl.wq = upload_tensor_repack(*gpu, file, p + "attn_q.weight", gl.tq);
                        gl.wk = upload_tensor_repack(*gpu, file, p + "attn_k.weight", gl.tk);
                        gl.wv = upload_tensor_repack(*gpu, file, p + "attn_v.weight", gl.tv);
                        if (!is_qwen35 && gl.tq == gl.tk && gl.tk == gl.tv) {
                            const GgufTensor * tq = file.find(p + "attn_q.weight");
                            const GgufTensor * tk = file.find(p + "attn_k.weight");
                            const GgufTensor * tv = file.find(p + "attn_v.weight");
                            const size_t nq = repacked_type_bytes(*gpu, tq->type, tq->n_bytes);
                            const size_t nk = repacked_type_bytes(*gpu, tk->type, tk->n_bytes);
                            const size_t nv = repacked_type_bytes(*gpu, tv->type, tv->n_bytes);
                            gl.wqkv = gpu->alloc_buffer(nq + nk + nv);
                            upload_repacked_into(*gpu, file, *tq, gl.wqkv, 0);
                            upload_repacked_into(*gpu, file, *tk, gl.wqkv, nq);
                            upload_repacked_into(*gpu, file, *tv, gl.wqkv, nq + nk);
                        }
                    }
                    gl.wo = upload_tensor_repack(*gpu, file, p + "attn_output.weight", gl.to);
                    gl.q_norm = upload_tensor(*gpu, file, p + "attn_q_norm.weight");
                    gl.k_norm = upload_tensor(*gpu, file, p + "attn_k_norm.weight");
                } else if (L.is_gdn) {
                    if (is_qwen4exp) {
                        gl.gdn_qkv = upload_tensor(*gpu, file, p + "attn_qkv_gate.weight"); gl.t_gdn_qkv = L.t_gdn_qkv;
                        // Explicit ~1.5 GB budget (20 QKV + 30 ssm_out layers): a 2 GB
                        // cache left 1.1 GB free and coincided with 4x slower MoE on
                        // Windows, before placement accounts for any of it.
                        // GDN predequant buffers are allocated after all weights and MTP are
                        // resident (alloc_gdn_predequant), when the VRAM budget is final.
                        gl.ssm_beta = upload_tensor(*gpu, file, p + "ssm_beta_alpha.weight"); gl.t_ssm_beta = L.t_ssm_beta_alpha;
                    } else {
                        gl.gdn_qkv = upload_tensor(*gpu, file, p + "attn_qkv.weight"); gl.t_gdn_qkv = L.t_gdn_qkv;
                        gl.gdn_gate = upload_tensor(*gpu, file, p + "attn_gate.weight"); gl.t_gdn_gate = L.t_gdn_gate;
                        gl.ssm_alpha = upload_tensor(*gpu, file, p + "ssm_alpha.weight"); gl.t_ssm_alpha = L.t_ssm_alpha;
                        gl.ssm_beta = upload_tensor(*gpu, file, p + "ssm_beta.weight"); gl.t_ssm_beta = L.t_ssm_beta;
                    }
                    gl.ssm_conv1d = upload_tensor(*gpu, file, p + "ssm_conv1d.weight");
                    gl.ssm_dt_bias = upload_tensor(*gpu, file, p + "ssm_dt.bias");
                    gl.ssm_a = upload_tensor(*gpu, file, p + "ssm_a");
                    gl.ssm_norm = upload_tensor(*gpu, file, p + "ssm_norm.weight");
                    gl.ssm_out = upload_tensor(*gpu, file, p + "ssm_out.weight"); gl.t_ssm_out = L.t_ssm_out;
                } else {
                    gl.conv = upload_tensor(*gpu, file, p + "shortconv.conv.weight");
                    gl.in_proj = upload_tensor_repack(*gpu, file, p + "shortconv.in_proj.weight", gl.t_in);
                    gl.out_proj = upload_tensor_repack(*gpu, file, p + "shortconv.out_proj.weight", gl.t_out);
                }
                if (L.gate_shexp) {
                    gl.shexp_gate_inp = upload_tensor(*gpu, file, p + "ffn_gate_inp_shexp.weight");
                    gl.t_shexp_g = L.t_shexp_g;
                    gl.t_shexp_u = L.t_shexp_u;
                    if (L.t_shexp_g == L.t_shexp_u) {
                        // Concatenate gate+up into one slab so decode issues a single
                        // 2*n_ff_exp GEMV launch instead of two half-width launches.
                        const GgufTensor * tg = file.find(p + "ffn_gate_shexp.weight");
                        const GgufTensor * tu = file.find(p + "ffn_up_shexp.weight");
                        gl.shexp_gu = gpu->alloc_buffer(tg->n_bytes + tu->n_bytes);
                        gl.shexp_gu.upload(file.data(*tg), tg->n_bytes, 0);
                        gl.shexp_gu.upload(file.data(*tu), tu->n_bytes, tg->n_bytes);
                        if (L.t_shexp_g == 8 && L.t_shexp_u == 8)
                            gl.shexp_gu_f16 = dequant_q8_device_f16(
                                *gpu, gl.shexp_gu, tg->n_bytes + tu->n_bytes);
                    } else {
                        gl.shexp_gate = upload_tensor(*gpu, file, p + "ffn_gate_shexp.weight");
                        gl.shexp_up = upload_tensor(*gpu, file, p + "ffn_up_shexp.weight");
                    }
                    gl.shexp_down = upload_tensor(*gpu, file, p + "ffn_down_shexp.weight"); gl.t_shexp_d = L.t_shexp_d;
                    if (L.t_shexp_d == 8)
                        gl.shexp_down_f16 = upload_q8_0_as_f16(
                            *gpu, file, p + "ffn_down_shexp.weight", gl.shexp_down);
                }
                if (!L.moe) {
                    gl.gate = upload_tensor_repack(*gpu, file, p + "ffn_gate.weight", gl.tg);
                    gl.up = upload_tensor_repack(*gpu, file, p + "ffn_up.weight", gl.tu);
                    if (!is_qwen35 && gl.tg == gl.tu) {
                        const GgufTensor * tg = file.find(p + "ffn_gate.weight");
                        const GgufTensor * tu = file.find(p + "ffn_up.weight");
                        const size_t ng = repacked_type_bytes(*gpu, tg->type, tg->n_bytes);
                        const size_t nu = repacked_type_bytes(*gpu, tu->type, tu->n_bytes);
                        gl.w_gu = gpu->alloc_buffer(ng + nu);
                        upload_repacked_into(*gpu, file, *tg, gl.w_gu, 0);
                        upload_repacked_into(*gpu, file, *tu, gl.w_gu, ng);
                    }
                    gl.down = upload_tensor_repack(*gpu, file, p + "ffn_down.weight", gl.td);
                }
            }
            if (is_qwen4exp && n_ple_layers > 0) {
                gpu_ple_key.resize(n_ple_layers);
                gpu_ple_value.resize(n_ple_layers);
                gpu_ple_norm_key.resize(n_ple_layers);
                gpu_ple_norm_query.resize(n_ple_layers);
                gpu_ple_norm_conv.resize(n_ple_layers);
                gpu_ple_conv1d.resize(n_ple_layers);
                ple_t_key.resize(n_ple_layers);
                ple_t_value.resize(n_ple_layers);
                bool tail_all_ok = (n_embd == 2048);
                for (size_t li = 0; li < n_ple_layers; ++li) {
                    const size_t il = (size_t)ple_layers[li];
                    const Layer & PL = layers[il];
                    const std::string pp = "blk." + std::to_string(il) + ".";
                    if (PL.t_ple_key != 30 || PL.t_ple_value != 30) {
                        tail_all_ok = false;
                        continue;
                    }
                    gpu_ple_key[li] = upload_tensor(*gpu, file, pp + "ple_key.weight");
                    ple_t_key[li] = PL.t_ple_key;
                    gpu_ple_value[li] = upload_tensor(*gpu, file, pp + "ple_value.weight");
                    ple_t_value[li] = PL.t_ple_value;
                    const GgufTensor * nk = file.find(pp + "ple_norm_key.weight");
                    const GgufTensor * nq = file.find(pp + "ple_norm_query.weight");
                    const GgufTensor * nc = file.find(pp + "ple_norm_conv.weight");
                    const GgufTensor * cv = file.find(pp + "ple_conv1d.weight");
                    if (!nk || !nq || !nc || !cv || nk->type != 0 || nq->type != 0 ||
                        nc->type != 0 || cv->type != 30) {
                        tail_all_ok = false;
                        continue;
                    }
                    gpu_ple_norm_key[li] = upload_buf(*gpu, file.data(*nk), nk->n_bytes);
                    gpu_ple_norm_query[li] = upload_buf(*gpu, file.data(*nq), nq->n_bytes);
                    gpu_ple_norm_conv[li] = upload_buf(*gpu, file.data(*nc), nc->n_bytes);
                    gpu_ple_conv1d[li] = upload_buf(*gpu, file.data(*cv), cv->n_bytes);
                }
                if (gpu_ple_key[0].valid()) {
                    const size_t embw = ple_head_dim * ple_n_heads;
                    gpu_ple_emb = gpu->alloc_buffer(embw * sizeof(float));
                    gpu_ple_key_out = gpu->alloc_buffer((size_t)kata::HC_STREAMS * n_embd * sizeof(float));
                    gpu_ple_val_out = gpu->alloc_buffer(n_embd * sizeof(float));
                }
                if (tail_all_ok && gpu_ple_conv1d[0].valid()) {
                    const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
                    const size_t hist_len = 3 * ple_ngram;
                    gpu_ple_hist = gpu->alloc_buffer(n_ple_layers * hist_len * hc_dim * sizeof(float));
                    gpu_ple_hist.zero();
                    gpu_ple_x1 = gpu->alloc_buffer(hc_dim * sizeof(float));
                    gpu_ple_gate1 = gpu->alloc_buffer(kata::HC_STREAMS * sizeof(float));
                }
            }
        }

        if (placement.resolved.router == Device::Gpu) {
            if (gpu_layers.size() != n_layer) gpu_layers.resize(n_layer);
            for (size_t il = 0; il < n_layer; ++il) {
                if (layers[il].moe) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    gpu_layers[il].gate_inp = upload_tensor(*gpu, file, p + "ffn_gate_inp.weight");
                }
            }
            gpu_moe_logits = gpu->alloc_buffer(n_expert * sizeof(float));
        }

        if (placement.resolved.experts == Device::Gpu) {
            if (gpu_layers.size() != n_layer) gpu_layers.resize(n_layer);
            size_t moe_idx = 0;
            for (size_t il = 0; il < n_layer; ++il) {
                const Layer & L = layers[il];
                if (!L.moe) continue;
                GpuLayer & gl = gpu_layers[il];
                gl.exp_on_gpu.assign(n_expert, 0);
                gl.exp_gate_dev.assign(n_expert, nullptr);
                gl.exp_up_dev.assign(n_expert, nullptr);
                gl.exp_down_dev.assign(n_expert, nullptr);

                const size_t sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ge);
                const size_t sb_u = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ue);
                const size_t sb_d = n_embd * n_ff_exp / QK_K * ggml_type_size(L.t_de);
                const auto * bg = static_cast<const uint8_t *>(L.gate_exps);
                const auto * bu = static_cast<const uint8_t *>(L.up_exps);
                const auto * bd = static_cast<const uint8_t *>(L.down_exps);

                size_t layer_gpu_count = 0;
                for (size_t e = 0; e < n_expert; ++e) {
                    const bool on_gpu = !placement.resolved.expert_bitmap.empty()
                        ? (placement.resolved.expert_bitmap[moe_idx * n_expert + e] != 0)
                        : ((moe_idx * n_expert + e) < placement.experts_on_gpu_count);
                    if (on_gpu) {
                        gl.exp_on_gpu[e] = 1;
                        ++layer_gpu_count;
                    }
                }
                gl.t_ge = repacked_type_id(*gpu, L.t_ge);
                gl.t_ue = repacked_type_id(*gpu, L.t_ue);
                gl.t_de = repacked_type_id(*gpu, L.t_de);
                const size_t gsb_g = repacked_type_bytes(*gpu, L.t_ge, sb_g);
                const size_t gsb_u = repacked_type_bytes(*gpu, L.t_ue, sb_u);
                const size_t gsb_d = repacked_type_bytes(*gpu, L.t_de, sb_d);
                auto repack_slab = [&](uint32_t raw_type, const uint8_t * host_src, size_t raw_sb,
                                       size_t gpu_sb, size_t count, DeviceBuffer & dst_slab,
                                       std::vector<const void *> & devs) {
                    if (count == 0) return;
                    if (gpu->supports_repack() && (raw_type == 12 || raw_type == 14)) {
                        DeviceBuffer raw_slab = gpu->alloc_buffer(count * raw_sb);
                        if (count == n_expert) {
                            raw_slab.upload(host_src, n_expert * raw_sb);
                        } else {
                            size_t sl = 0;
                            for (size_t e = 0; e < n_expert; ++e) {
                                if (!gl.exp_on_gpu[e]) continue;
                                raw_slab.upload(host_src + e * raw_sb, raw_sb, sl * raw_sb);
                                ++sl;
                            }
                        }
                        dst_slab = gpu->alloc_buffer(count * gpu_sb);
                        const size_t n_blk = (count * raw_sb) / ggml_type_size(raw_type);
                        if (raw_type == 12) gpu->repack_q4_K(raw_slab.data(), dst_slab.data(), n_blk);
                        else gpu->repack_q6_K(raw_slab.data(), dst_slab.data(), n_blk);
                        gpu->synchronize();
                    } else {
                        dst_slab = gpu->alloc_buffer(count * gpu_sb);
                        if (count == n_expert) {
                            dst_slab.upload(host_src, n_expert * raw_sb);
                        } else {
                            size_t sl = 0;
                            for (size_t e = 0; e < n_expert; ++e) {
                                if (!gl.exp_on_gpu[e]) continue;
                                dst_slab.upload(host_src + e * raw_sb, raw_sb, sl * gpu_sb);
                                ++sl;
                            }
                        }
                    }
                    size_t sl = 0;
                    for (size_t e = 0; e < n_expert; ++e) {
                        if (!gl.exp_on_gpu[e]) continue;
                        devs[e] = static_cast<const uint8_t *>(dst_slab.data()) + sl * gpu_sb;
                        ++sl;
                    }
                };
                if (layer_gpu_count > 0) {
                    repack_slab(L.t_ge, bg, sb_g, gsb_g, layer_gpu_count, gl.exp_gate_slab, gl.exp_gate_dev);
                    repack_slab(L.t_ue, bu, sb_u, gsb_u, layer_gpu_count, gl.exp_up_slab, gl.exp_up_dev);
                    repack_slab(L.t_de, bd, sb_d, gsb_d, layer_gpu_count, gl.exp_down_slab, gl.exp_down_dev);
                }
                gl.all_exp_on_gpu = (layer_gpu_count == n_expert);
                // Batched hybrid MoE also needs the pointer table for partial residency.
                if (layer_gpu_count > 0) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    if (file.find(p + "exp_probs_b.bias")) {
                        gl.exp_probs_b = upload_tensor(*gpu, file, p + "exp_probs_b.bias");
                    }
                    gl.exp_gate_ptrs = upload_buf(*gpu, gl.exp_gate_dev.data(), n_expert * sizeof(void *));
                    gl.exp_up_ptrs = upload_buf(*gpu, gl.exp_up_dev.data(), n_expert * sizeof(void *));
                    gl.exp_down_ptrs = upload_buf(*gpu, gl.exp_down_dev.data(), n_expert * sizeof(void *));
                }
                ++moe_idx;
            }
            gpu_moe_gu = gpu->alloc_buffer(2 * n_expert_used * n_ff_exp * sizeof(float));
            gpu_moe_down = gpu->alloc_buffer(n_expert_used * n_embd * sizeof(float));
            gpu_moe_aq_down = gpu->alloc_buffer(n_expert_used * (n_ff_exp / QK_K) * sizeof(block_q8_K));
            gpu_moe_scratch = gpu->alloc_buffer(4096);
        }

        const size_t conv_dim = is_qwen35 ? (2 * ssm_n_group * ssm_d_state + ssm_d_inner) : (3 * n_embd);
        const size_t qw_max = (is_qwen35 ? 2 : 1) * n_head * head_dim;
        const size_t hc_dim = is_qwen4exp ? (size_t)kata::HC_STREAMS * n_embd : 0;
        const size_t max_q_cols = std::max({n_embd, qw_max, n_ff, is_qwen35 ? ssm_d_inner : 0, hc_dim});
        gpu_x = gpu->alloc_buffer(n_embd * sizeof(float));
        gpu_norm_out = gpu->alloc_buffer(n_embd * sizeof(float));
        gpu_q = gpu->alloc_buffer(n_head * head_dim * sizeof(float));
        gpu_k = gpu->alloc_buffer(kv * sizeof(float));
        gpu_v = gpu->alloc_buffer(kv * sizeof(float));
        gpu_attn_out = gpu->alloc_buffer(std::max({n_embd, n_head * head_dim, is_qwen35 ? ssm_d_inner : 0}) * sizeof(float));
        gpu_bcx = gpu->alloc_buffer((is_qwen4exp ? (conv_dim + ssm_d_inner) : conv_dim) * sizeof(float));
        gpu_spr_out = gpu->alloc_buffer(std::max({n_embd, conv_dim + (is_qwen4exp ? (2 * ssm_dt_rank) : 0)}) * sizeof(float));
        if (is_qwen35) {
            gpu_q_gate = gpu->alloc_buffer((2 * n_head * head_dim + 2 * kv) * sizeof(float));
            gpu_gdn_z = gpu->alloc_buffer(ssm_d_inner * sizeof(float));
            gpu_gdn_alpha = gpu->alloc_buffer(ssm_dt_rank * sizeof(float));
            gpu_gdn_beta = gpu->alloc_buffer(ssm_dt_rank * sizeof(float));
        }
        if (is_qwen4exp) {
            gpu_hc_x = gpu->alloc_buffer(hc_dim * sizeof(float));
            gpu_hc_xn = gpu->alloc_buffer(hc_dim * sizeof(float));
            gpu_hc_lo = gpu->alloc_buffer((hc_rank + kata::HC_STREAMS) * sizeof(float));
            gpu_hc_gate = gpu->alloc_buffer(hc_dim * sizeof(float));
            gpu_hc_inj = gpu->alloc_buffer(kata::HC_STREAMS * sizeof(float));
            gpu_shexp_logit = gpu->alloc_buffer(sizeof(float));
            gpu_shexp_out = gpu->alloc_buffer(n_embd * sizeof(float));
        }
        gpu_ffn_gate = gpu->alloc_buffer(std::max({n_ff, n_ff_exp, n_head * head_dim}) * sizeof(float));
        gpu_ffn_up = gpu->alloc_buffer(std::max(n_ff, n_ff_exp) * sizeof(float));
        gpu_ffn_down = gpu->alloc_buffer(n_embd * sizeof(float));
        gpu_logits = gpu->alloc_buffer(n_vocab * sizeof(float));
        gpu_aq = gpu->alloc_buffer((max_q_cols / QK_K) * sizeof(block_q8_K));
        gpu_pos = gpu->alloc_buffer(sizeof(size_t));
        gpu_argmax_bv = gpu->alloc_buffer(128 * sizeof(float));
        gpu_argmax_bi = gpu->alloc_buffer(128 * sizeof(uint32_t));
        gpu_argmax_tok = gpu->alloc_buffer(sizeof(uint32_t));
        gpu_graph = DeviceGraph();
        all_moe_on_gpu = (n_moe_layer == 0 || placement.resolved.experts == Device::Gpu);
        if (all_moe_on_gpu) {
            for (size_t il = 0; il < n_layer; ++il) {
                if (layers[il].moe && !gpu_layers[il].all_exp_on_gpu) {
                    all_moe_on_gpu = false;
                    break;
                }
            }
        }
    }

    // Prefill-only FP16 copies of GDN projections. They buy ~5% prefill
    // speedup, but on Windows/WDDM a large extra allocation that leaves less
    // than ~2 GB free turns the MoE prefill stage ~4x slower (EXP-0111
    // Addendum 127/180). Allocate all-or-nothing once the final resident set
    // (weights + KV + MTP) is known.
    void alloc_gdn_predequant() {
        const Backend * gpu = gpu_backend();
        if (!gpu || !is_qwen4exp || !cfg.gdn_predequant_value()) return;
        size_t total = 0;
        for (size_t il = 0; il < n_layer; ++il) {
            if (!layers[il].is_gdn) continue;
            const std::string p = "blk." + std::to_string(il) + ".";
            if (const GgufTensor * tq = file.find(p + "attn_qkv_gate.weight");
                tq && (tq->type == 12 || tq->type == 13))
                total += tq->n_elements * sizeof(uint16_t);
            if (const GgufTensor * to = file.find(p + "ssm_out.weight");
                to && (to->type == 12 || to->type == 13 || to->type == 14 || to->type == 23))
                total += to->n_elements * sizeof(uint16_t);
        }
        if (total == 0 || !vram_prefill_copy_ok(*gpu, total)) return;
        for (size_t il = 0; il < n_layer; ++il) {
            if (!layers[il].is_gdn) continue;
            GpuLayer & gl = gpu_layers[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            if (const GgufTensor * tq = file.find(p + "attn_qkv_gate.weight");
                tq && (tq->type == 12 || tq->type == 13)) {
                try {
                    gl.gdn_qkv_f16 = gpu->alloc_buffer(tq->n_elements * sizeof(uint16_t));
                } catch (const std::exception &) {}
                if (gl.gdn_qkv_f16.valid())
                    gpu->dequant_to_f16(tq->type, gl.gdn_qkv.data(),
                                        gl.gdn_qkv_f16.data(), tq->n_elements);
            }
            if (const GgufTensor * to = file.find(p + "ssm_out.weight");
                to && (to->type == 12 || to->type == 13 || to->type == 14 || to->type == 23)) {
                try {
                    gl.ssm_out_f16 = gpu->alloc_buffer(to->n_elements * sizeof(uint16_t));
                } catch (const std::exception &) {}
                if (gl.ssm_out_f16.valid())
                    gpu->dequant_to_f16(to->type, gl.ssm_out.data(),
                                        gl.ssm_out_f16.data(), to->n_elements);
            }
        }
    }

    void load_mtp() {
        const Backend * gpu = gpu_backend();
        if (cfg.mtp_dir.empty() || !is_qwen4exp || !gpu) return;
        const std::string p = "blk." + std::to_string(n_layer) + ".";
        if (!file.find(p + "attn_q.weight")) return;
        const size_t hc_dim = kata::HC_STREAMS * n_embd;
        auto ty = [&](const std::string & nm) {
            const GgufTensor * t = file.find(nm);
            if (!t) throw std::runtime_error("kata: missing MTP tensor " + nm);
            return t->type;
        };
        mtp_hc_attn_norm = upload_tensor(*gpu, file, p + "hc_attn_norm.weight");
        mtp_hc_attn_down = upload_tensor(*gpu, file, p + "hc_attn_down_inject.weight");
        mtp_hc_attn_up = upload_tensor(*gpu, file, p + "hc_attn_up.weight");
        mtp_hc_ffn_norm = upload_tensor(*gpu, file, p + "hc_ffn_norm.weight");
        mtp_hc_ffn_down = upload_tensor(*gpu, file, p + "hc_ffn_down_inject.weight");
        mtp_hc_ffn_up = upload_tensor(*gpu, file, p + "hc_ffn_up.weight");
        mtp_head_norm = upload_tensor(*gpu, file, p + "nextn.hc_head_norm.weight");
        mtp_head_down = upload_tensor(*gpu, file, p + "nextn.hc_head_down.weight");
        mtp_head_up = upload_tensor(*gpu, file, p + "nextn.hc_head_up.weight");
        mtp_hnorm = upload_tensor(*gpu, file, p + "nextn.hnorm.weight");
        mtp_enorm = upload_tensor(*gpu, file, p + "nextn.enorm.weight");
        mtp_q_norm = upload_tensor(*gpu, file, p + "attn_q_norm.weight");
        mtp_k_norm = upload_tensor(*gpu, file, p + "attn_k_norm.weight");
        mtp_attn_q = upload_tensor(*gpu, file, p + "attn_q.weight");
        mtp_attn_k = upload_tensor(*gpu, file, p + "attn_k.weight");
        mtp_attn_v = upload_tensor(*gpu, file, p + "attn_v.weight");
        mtp_attn_o = upload_tensor(*gpu, file, p + "attn_output.weight");
        mtp_gate_inp = upload_tensor(*gpu, file, p + "ffn_gate_inp.weight");
        mtp_gate_inp_shexp = upload_tensor(*gpu, file, p + "ffn_gate_inp_shexp.weight");
        mtp_gate_shexp = upload_tensor(*gpu, file, p + "ffn_gate_shexp.weight");
        mtp_up_shexp = upload_tensor(*gpu, file, p + "ffn_up_shexp.weight");
        mtp_down_shexp = upload_tensor(*gpu, file, p + "ffn_down_shexp.weight");
        mtp_exp_gate = upload_tensor(*gpu, file, p + "ffn_gate_exps.weight");
        mtp_exp_up = upload_tensor(*gpu, file, p + "ffn_up_exps.weight");
        mtp_exp_down = upload_tensor(*gpu, file, p + "ffn_down_exps.weight");
        mtp_t_attn = ty(p + "attn_q.weight");
        {
            const GgufTensor * t = file.find(p + "nextn.eh_proj.weight");
            const size_t rows = n_embd, cols = 2 * n_embd;
            if (t->type != 12 || cols != 4096)
                throw std::runtime_error("kata: unexpected MTP eh_proj type/dims");
            const size_t rb = (cols / QK_K) * ggml_type_size(12);
            const size_t half = rb / 2;
            std::vector<uint8_t> emb(rows * half), hid(rows * half);
            const uint8_t * w = static_cast<const uint8_t *>(file.data(*t));
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(emb.data() + r * half, w + r * rb, half);
                std::memcpy(hid.data() + r * half, w + r * rb + half, half);
            }
            mtp_fc_emb = upload_buf(*gpu, emb.data(), emb.size());
            mtp_fc_hidden = upload_buf(*gpu, hid.data(), hid.size());
        }
        auto exp_ptrs = [&](const DeviceBuffer & buf, size_t total) {
            const size_t eb = total / n_expert;
            const uint8_t * base = static_cast<const uint8_t *>(buf.data());
            std::vector<const void *> v(n_expert);
            for (size_t e = 0; e < n_expert; ++e) v[e] = base + e * eb;
            return upload_buf(*gpu, v.data(), v.size() * sizeof(void *));
        };
        mtp_exp_gate_ptrs = exp_ptrs(mtp_exp_gate,
            file.find(p + "ffn_gate_exps.weight")->n_bytes);
        mtp_exp_up_ptrs = exp_ptrs(mtp_exp_up,
            file.find(p + "ffn_up_exps.weight")->n_bytes);
        mtp_exp_down_ptrs = exp_ptrs(mtp_exp_down,
            file.find(p + "ffn_down_exps.weight")->n_bytes);
        mtp_t_exp = ty(p + "ffn_gate_exps.weight");
        mtp_t_shexp = ty(p + "ffn_gate_shexp.weight");
        mtp_emb = gpu->alloc_buffer(n_embd * sizeof(float));
        mtp_hn = gpu->alloc_buffer(hc_dim * sizeof(float));
        mtp_e2 = gpu->alloc_buffer(n_embd * sizeof(float));
        mtp_tmp = gpu->alloc_buffer(n_embd * sizeof(float));
        mtp_R = gpu->alloc_buffer(hc_dim * sizeof(float));
        mtp_win_R = gpu->alloc_buffer(12 * hc_dim * sizeof(float));
        mtp_logits = gpu->alloc_buffer(n_vocab * sizeof(float));
        mtp_debug = std::getenv("KATA_MTP_LOG") != nullptr;
        {
            FILE * vf = nullptr;
            if (cfg.mtp_vocab.has_value() && !cfg.mtp_vocab->empty()) {
                const std::string path = cfg.mtp_dir + "/" + *cfg.mtp_vocab;
                vf = std::fopen(path.c_str(), "rb");
            }
            if (!vf) vf = std::fopen((cfg.mtp_dir + "/draft_vocab_en.bin").c_str(), "rb");
            if (!vf) vf = std::fopen((cfg.mtp_dir + "/draft_vocab.bin").c_str(), "rb");
            const GgufTensor * ot = file.find("output.weight");
            if (vf && ot) {
                std::fseek(vf, 0, SEEK_END);
                const long sz = std::ftell(vf);
                std::fseek(vf, 0, SEEK_SET);
                if (sz > 0 && (sz % 4) == 0) {
                    mtp_dvocab.resize(static_cast<size_t>(sz) / 4);
                    if (std::fread(mtp_dvocab.data(), 4, mtp_dvocab.size(), vf) != mtp_dvocab.size())
                        mtp_dvocab.clear();
                }
                std::fclose(vf);
                bool ok = !mtp_dvocab.empty();
                for (uint32_t id : mtp_dvocab) if (id >= n_vocab) { ok = false; break; }
                if (ok) {
                    const size_t rb = (n_embd / QK_K) * ggml_type_size(ot->type);
                    const uint8_t * ow = static_cast<const uint8_t *>(file.data(*ot));
                    std::vector<uint8_t> rows(mtp_dvocab.size() * rb);
                    for (size_t i = 0; i < mtp_dvocab.size(); ++i)
                        std::memcpy(rows.data() + i * rb, ow + (size_t)mtp_dvocab[i] * rb, rb);
                    mtp_head_w = upload_buf(*gpu, rows.data(), rows.size());
                    mtp_head_n = mtp_dvocab.size();
                    mtp_t_head = ot->type;
                } else {
                    mtp_dvocab.clear();
                }
            } else if (vf) {
                std::fclose(vf);
            }
        }
        const size_t kvb = n_ctx * n_head_kv * head_dim * sizeof(float);
        mtp_k_cache = gpu->alloc_buffer(kvb);
        mtp_v_cache = gpu->alloc_buffer(kvb);
        mtp_k_cache.zero();
        mtp_v_cache.zero();
        mtp_ready = true;
        std::fprintf(stderr, "[mtp] draft layer loaded from blk.%zu, head=%zu\n",
                     n_layer, mtp_head_n ? mtp_head_n : n_vocab);
    }

    void mtp_build_input(const float * R, uint32_t token) {
        const Backend * gpu = gpu_backend();
        embed(token);
        mtp_emb.upload(x.data(), n_embd * sizeof(float));
        gpu->rms_norm({R, static_cast<const float *>(mtp_hnorm.data()),
                       static_cast<float *>(mtp_hn.data()), kata::HC_STREAMS, n_embd, eps,
                       n_embd});
        float * dhc = static_cast<float *>(gpu_hc_x.data());
        const float * hn = static_cast<const float *>(mtp_hn.data());
        for (size_t s = 0; s < kata::HC_STREAMS; ++s)
            gpu_mm(*gpu, 12, n_embd, n_embd, dhc + s * n_embd,
                   mtp_fc_hidden.data(), hn + s * n_embd, gpu_aq.data());
        gpu->rms_norm({static_cast<const float *>(mtp_emb.data()),
                       static_cast<const float *>(mtp_enorm.data()),
                       static_cast<float *>(mtp_tmp.data()), 1, n_embd, eps});
        gpu_mm(*gpu, 12, n_embd, n_embd, static_cast<float *>(mtp_e2.data()),
               mtp_fc_emb.data(), static_cast<const float *>(mtp_tmp.data()), gpu_aq.data());
        const float * e2 = static_cast<const float *>(mtp_e2.data());
        for (size_t s = 0; s < kata::HC_STREAMS; ++s)
            gpu->vec_add({dhc + s * n_embd, e2, n_embd});
    }

    void mtp_hc_mix(const DeviceBuffer & wnorm, const DeviceBuffer & wdown, uint32_t tdown,
                    const DeviceBuffer & wup, uint32_t tup, float * out, bool inject,
                    bool pre_normed) {
        const Backend * gpu = gpu_backend();
        const float hc_scale = 1.0f / static_cast<float>(kata::HC_STREAMS);
        float * dhc = static_cast<float *>(gpu_hc_x.data());
        float * xn = static_cast<float *>(gpu_hc_xn.data());
        float * lo = static_cast<float *>(gpu_hc_lo.data());
        float * gate = static_cast<float *>(gpu_hc_gate.data());
        if (!pre_normed)
            gpu->rms_norm({dhc, static_cast<const float *>(wnorm.data()), xn,
                           kata::HC_STREAMS, n_embd, eps, n_embd});
        gpu_mm(*gpu, tdown, hc_rank + (inject ? kata::HC_STREAMS : 0),
               kata::HC_STREAMS * n_embd, lo, wdown.data(), xn, gpu_aq.data());
        gpu->hc_silu_scale(lo, hc_rank, hc_scale);
        gpu_mm(*gpu, tup, kata::HC_STREAMS * n_embd, hc_rank, gate, wup.data(), lo,
               gpu_aq.data());
        gpu->hc_gate_mix(xn, gate, out, n_embd, kata::HC_STREAMS, hc_scale);
    }

    void ensure_mtp_bridge(size_t cap) {
        if (cap <= mtp_b_cap) return;
        const Backend * gpu = gpu_backend();
        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        mtp_b_emb = gpu->alloc_buffer(cap * n_embd * sizeof(float));
        mtp_b_hn = gpu->alloc_buffer(4 * cap * n_embd * sizeof(float));
        mtp_b_dhc = gpu->alloc_buffer(4 * cap * n_embd * sizeof(float));
        mtp_b_mixed = gpu->alloc_buffer(cap * n_embd * sizeof(float));
        mtp_b_lo = gpu->alloc_buffer(cap * (hc_rank + kata::HC_STREAMS) * sizeof(float));
        mtp_b_pack = gpu->alloc_buffer(cap * (hc_rank + kata::HC_STREAMS) * sizeof(float));
        mtp_b_gate = gpu->alloc_buffer(cap * hc_dim * sizeof(float));
        mtp_b_k = gpu->alloc_buffer(cap * n_head_kv * head_dim * sizeof(float));
        mtp_b_v = gpu->alloc_buffer(cap * n_head_kv * head_dim * sizeof(float));
        mtp_b_cap = cap;
    }

    // Prompt bridge for the MTP draft KV cache: computes inputs for N tokens
    // at once with tiled GEMMs instead of re-reading the MTP fc weights per
    // token (per-token bridge capped 4K prefill at ~2.7K tok/s).
    void mtp_front_batch(const float * R, const uint32_t * toks, size_t N, size_t cell0) {
        if (!mtp_ready || N == 0) return;
        if (N == 1) {
            mtp_front_one(R, toks[0], cell0);
            return;
        }
        const Backend * gpu = gpu_backend();
        ensure_mtp_bridge(N);
        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        const float hc_scale = 1.0f / static_cast<float>(kata::HC_STREAMS);
        const size_t kv = n_head_kv * head_dim;
        const size_t n4 = 4 * N;
        mtp_b_host.resize(N * n_embd);
        for (size_t i = 0; i < N; ++i) {
            embed(toks[i]);
            std::memcpy(mtp_b_host.data() + i * n_embd, x.data(), n_embd * sizeof(float));
        }
        mtp_b_emb.upload(mtp_b_host.data(), N * n_embd * sizeof(float));
        float * emb_buf = static_cast<float *>(mtp_b_emb.data());
        float * hn = static_cast<float *>(mtp_b_hn.data());
        float * dhc = static_cast<float *>(mtp_b_dhc.data());
        float * mixed = static_cast<float *>(mtp_b_mixed.data());
        float * lo = static_cast<float *>(mtp_b_lo.data());
        float * pack = static_cast<float *>(mtp_b_pack.data());
        float * gate = static_cast<float *>(mtp_b_gate.data());
        float * dk = static_cast<float *>(mtp_b_k.data());
        float * dv = static_cast<float *>(mtp_b_v.data());
        void * scratch = gpu_pw_f16.valid() ? gpu_pw_f16.data() : nullptr;
        // hidden projection over all 4 streams of all N tokens, and embedding
        // projection replicated over streams (fc_emb is shared across streams).
        gpu->hc_rms_norm_batch(R, static_cast<const float *>(mtp_hnorm.data()), hn,
                               n4, n_embd, kata::HC_STREAMS, eps);
        gpu_gemm_f32(*gpu, 12, n4, n_embd, n_embd, dhc, mtp_fc_hidden.data(), hn, scratch);
        gpu->rms_norm({emb_buf, static_cast<const float *>(mtp_enorm.data()), hn,
                       N, n_embd, eps, 0});
        gpu_gemm_f32(*gpu, 12, N, n_embd, n_embd, mixed, mtp_fc_emb.data(), hn, scratch);
        gpu->add_broadcast_rows(mixed, dhc, N, n_embd, kata::HC_STREAMS);

        // MTP attn HC mix for N tokens: weights use mtp_t_attn through the tiled GEMM.
        gpu->hc_rms_norm_batch(dhc, static_cast<const float *>(mtp_hc_attn_norm.data()), hn,
                               n4, n_embd, kata::HC_STREAMS, eps);
        gpu_gemm_f32(*gpu, mtp_t_attn, N, hc_rank + kata::HC_STREAMS, hc_dim, lo,
                     mtp_hc_attn_down.data(), hn, scratch);
        gpu->hc_pack_silu_inject(lo, pack, N, hc_rank + kata::HC_STREAMS, hc_rank, hc_scale);
        gpu_gemm_f32(*gpu, mtp_t_attn, N, hc_dim, hc_rank, gate, mtp_hc_attn_up.data(), pack,
                     scratch);
        gpu->hc_gate_mix_batch(hn, gate, mixed, N, n_embd, kata::HC_STREAMS, hc_scale);

        gpu_gemm_f32(*gpu, mtp_t_attn, N, kv, n_embd, dk, mtp_attn_k.data(), mixed, scratch);
        gpu_gemm_f32(*gpu, mtp_t_attn, N, kv, n_embd, dv, mtp_attn_v.data(), mixed, scratch);
        gpu->rms_norm_heads(dk, static_cast<const float *>(mtp_k_norm.data()), dk,
                            N * n_head_kv, head_dim, eps);
        gpu->rope_partial_neox_table({static_cast<const float *>(gpu_rope_tab_cos.data()),
                                      static_cast<const float *>(gpu_rope_tab_sin.data()),
                                      dk, N, n_head_kv, head_dim, rotary_dim, cell0});
        gpu->write_kv_batch({mtp_k_cache.data(), mtp_v_cache.data(), cell0, N, n_ctx,
                             n_head_kv, head_dim, dk, dv, KvDtype::Fp32, nullptr, nullptr});
    }

    void mtp_front_one(const float * R, uint32_t token, size_t cell) {
        const Backend * gpu = gpu_backend();
        mtp_build_input(R, token);
        float * mixed = static_cast<float *>(gpu_norm_out.data());
        mtp_hc_mix(mtp_hc_attn_norm, mtp_hc_attn_down, mtp_t_attn, mtp_hc_attn_up,
                   mtp_t_attn, mixed, true, false);
        float * dk = static_cast<float *>(gpu_k.data());
        float * dv = static_cast<float *>(gpu_v.data());
        const size_t kv = n_head_kv * head_dim;
        gpu_mm(*gpu, mtp_t_attn, kv, n_embd, dk, mtp_attn_k.data(), mixed, gpu_aq.data());
        gpu_mm(*gpu, mtp_t_attn, kv, n_embd, dv, mtp_attn_v.data(), mixed, gpu_aq.data());
        gpu->rms_norm_heads(dk, static_cast<const float *>(mtp_k_norm.data()), dk,
                            n_head_kv, head_dim, eps);
        gpu->rope_partial_neox_table({static_cast<const float *>(gpu_rope_tab_cos.data()),
                                      static_cast<const float *>(gpu_rope_tab_sin.data()),
                                      dk, 1, n_head_kv, head_dim, rotary_dim, cell});
        gpu->write_kv({mtp_k_cache.data(), mtp_v_cache.data(), cell, n_ctx, n_head_kv,
                       head_dim, dk, dv, nullptr, KvDtype::Fp32, nullptr, nullptr});
    }

    uint32_t mtp_step(const float * R, uint32_t token, size_t cell) {
        const Backend * gpu = gpu_backend();
        const size_t hc_dim = kata::HC_STREAMS * n_embd;
        mtp_build_input(R, token);
        float * mixed = static_cast<float *>(gpu_norm_out.data());
        mtp_hc_mix(mtp_hc_attn_norm, mtp_hc_attn_down, mtp_t_attn, mtp_hc_attn_up,
                   mtp_t_attn, mixed, true, false);
        const size_t qw = n_head * head_dim;
        const size_t kv = n_head_kv * head_dim;
        float * dqkv = static_cast<float *>(gpu_q_gate.data());
        float * dq = static_cast<float *>(gpu_q.data());
        float * dgate = static_cast<float *>(gpu_ffn_gate.data());
        float * dk = static_cast<float *>(gpu_k.data());
        float * dv = static_cast<float *>(gpu_v.data());
        float * dattn = static_cast<float *>(gpu_attn_out.data());
        gpu_mm(*gpu, mtp_t_attn, 2 * qw, n_embd, dqkv, mtp_attn_q.data(), mixed, gpu_aq.data());
        gpu_mm(*gpu, mtp_t_attn, kv, n_embd, dk, mtp_attn_k.data(), mixed, gpu_aq.data());
        gpu_mm(*gpu, mtp_t_attn, kv, n_embd, dv, mtp_attn_v.data(), mixed, gpu_aq.data());
        gpu->attn_qkv_prep_decode(dqkv, dq, dgate, dk,
                                  static_cast<const float *>(mtp_q_norm.data()),
                                  static_cast<const float *>(mtp_k_norm.data()),
                                  n_head, n_head_kv, head_dim, rotary_dim, cell, rope_base, eps,
                                  static_cast<const float *>(gpu_rope_tab_cos.data()),
                                  static_cast<const float *>(gpu_rope_tab_sin.data()));
        gpu->write_kv({mtp_k_cache.data(), mtp_v_cache.data(), cell, n_ctx, n_head_kv,
                       head_dim, dk, dv, nullptr, KvDtype::Fp32, nullptr, nullptr});
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        gpu->attn_decode({dq, mtp_k_cache.data(), mtp_v_cache.data(), cell + 1, n_ctx,
                          n_head, n_head_kv, head_dim, scale, dattn, nullptr,
                          KvDtype::Fp32, nullptr, nullptr});
        gpu->sigmoid_mul(dattn, dgate, qw);
        float * dspr = static_cast<float *>(gpu_spr_out.data());
        gpu_mm(*gpu, mtp_t_attn, n_embd, qw, dspr, mtp_attn_o.data(), dattn, gpu_aq.data());
        float * lo = static_cast<float *>(gpu_hc_lo.data());
        float * xn = static_cast<float *>(gpu_hc_xn.data());
        const float hc_scale = 1.0f / static_cast<float>(kata::HC_STREAMS);
        gpu->hc_combine_rms(static_cast<float *>(gpu_hc_x.data()), dspr,
                            lo + hc_rank, static_cast<const float *>(mtp_hc_ffn_norm.data()),
                            xn, n_embd, kata::HC_STREAMS, hc_scale, eps);
        mtp_hc_mix(mtp_hc_ffn_norm, mtp_hc_ffn_down, mtp_t_attn, mtp_hc_ffn_up,
                   mtp_t_attn, mixed, true, true);
        float * ddown = static_cast<float *>(gpu_ffn_down.data());
        MoeGpuLayerArgs ma{};
        ma.n_expert = n_expert;
        ma.n_expert_used = n_expert_used;
        ma.n_embd = n_embd;
        ma.n_ff_exp = n_ff_exp;
        ma.t_ge = mtp_t_exp; ma.t_ue = mtp_t_exp; ma.t_de = mtp_t_exp;
        ma.sigmoid_gate = false;   // Qwen4 MoE router is softmax
        ma.quantize_in = true;
        ma.gate_inp = static_cast<const float *>(mtp_gate_inp.data());
        ma.exp_probs_b = nullptr;
        ma.exp_gate_ptrs = static_cast<const void * const *>(mtp_exp_gate_ptrs.data());
        ma.exp_up_ptrs = static_cast<const void * const *>(mtp_exp_up_ptrs.data());
        ma.exp_down_ptrs = static_cast<const void * const *>(mtp_exp_down_ptrs.data());
        ma.d_in = mixed;
        ma.d_out = ddown;
        ma.d_aq = gpu_aq.data();
        ma.d_gu = static_cast<float *>(gpu_moe_gu.data());
        ma.d_down = static_cast<float *>(gpu_moe_down.data());
        ma.d_aq_down = gpu_moe_aq_down.data();
        ma.d_scratch = gpu_moe_scratch.data();
        ma.min_weight = 0.0f;
        ma.warp_rows = false;
        gpu->moe_gpu_layer(ma);
        float * sgl = static_cast<float *>(gpu_shexp_logit.data());
        gpu->gemv_f32({1, n_embd, sgl, static_cast<const float *>(mtp_gate_inp_shexp.data()),
                       mixed});
        float * fg = static_cast<float *>(gpu_ffn_gate.data());
        float * fu = static_cast<float *>(gpu_ffn_up.data());
        gpu_mm(*gpu, mtp_t_shexp, n_ff_exp, n_embd, fg, mtp_gate_shexp.data(), mixed,
               gpu_aq.data());
        gpu_mm(*gpu, mtp_t_shexp, n_ff_exp, n_embd, fu, mtp_up_shexp.data(), mixed,
               gpu_aq.data());
        gpu->silu_mul({fg, fu, fg, n_ff_exp});
        float * sout = static_cast<float *>(gpu_shexp_out.data());
        gpu_mm(*gpu, mtp_t_shexp, n_embd, n_ff_exp, sout, mtp_down_shexp.data(), fg,
               gpu_aq.data());
        gpu->add_sigmoid_scaled(ddown, sout, sgl, n_embd);
        gpu->hc_combine_rms(static_cast<float *>(gpu_hc_x.data()), ddown,
                            lo + hc_rank, static_cast<const float *>(mtp_head_norm.data()),
                            xn, n_embd, kata::HC_STREAMS, hc_scale, eps);
        gpu->copy_d2d(mtp_R.data(), gpu_hc_x.data(), hc_dim * sizeof(float));
        float * sample = static_cast<float *>(gpu_norm_out.data());
        mtp_hc_mix(mtp_head_norm, mtp_head_down, mtp_t_attn, mtp_head_up,
                   mtp_t_attn, sample, false, true);
        const size_t hv = mtp_head_n ? mtp_head_n : n_vocab;
        const void * hw = mtp_head_n ? mtp_head_w.data() : gpu_tok_embd.data();
        gpu_mm(*gpu, mtp_head_n ? mtp_t_head : gpu_t_tok_embd, hv, n_embd,
               static_cast<float *>(mtp_logits.data()), hw, sample, gpu_aq.data());
#if defined(KATA_HAS_HIP)
        auto * hs = static_cast<hipStream_t>(gpu->native_stream());
        kata::hip_kernels::argmax_stage1(hs, static_cast<const float *>(mtp_logits.data()),
                                         hv,
                                         static_cast<float *>(gpu_argmax_bv.data()),
                                         static_cast<uint32_t *>(gpu_argmax_bi.data()));
        kata::hip_kernels::argmax_stage2(hs,
                                         static_cast<const float *>(gpu_argmax_bv.data()),
                                         static_cast<const uint32_t *>(gpu_argmax_bi.data()),
                                         128, static_cast<uint32_t *>(gpu_argmax_tok.data()));
        uint32_t tok = 0;
        gpu_argmax_tok.download(&tok, sizeof(uint32_t));
        gpu->synchronize();
        if (mtp_head_n) tok = mtp_dvocab[tok];
        return tok;
#else
        return 0;
#endif
    }

    bool mtp_catchup_after_verify(size_t pos0, const std::vector<uint32_t> & accepted) {
        if (!mtp_ready || accepted.empty()) return false;
        const size_t acc = accepted.size() - 1;
        if (mtp_verify_pos != pos0 || mtp_verify_n < acc + 1) {
            mtp_pred_valid = false;
            return false;
        }
        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        const float * win = static_cast<const float *>(mtp_win_R.data());
        for (size_t j = 0; j < acc; ++j)
            mtp_front_one(win + j * hc_dim, accepted[j], pos0 + j);
        mtp_pred = mtp_step(win + acc * hc_dim, accepted.back(), pos0 + acc);
        mtp_pred_valid = true;
        return true;
    }

    static void gpu_mm_ptrs(const Backend & gpu, uint32_t type, size_t count, size_t rows, size_t cols,
                            float * const * d_out_ptrs, const void * const * d_w_ptrs,
                            const void * const * d_x_ptrs) {
        if (count == 0) return;
        const GemvPtrsArgs args{count, rows, cols, d_out_ptrs, d_w_ptrs, d_x_ptrs};
        if (type == 12) gpu.gemv_q4_K_q8_K_ptrs(args);
        else if (type == 13) gpu.gemv_q5_K_q8_K_ptrs(args);
        else if (type == 14) gpu.gemv_q6_K_q8_K_ptrs(args);
        else if (type == 23) gpu.gemv_iq4_xs_q8_K_ptrs(args);
        else if (type == GGML_TYPE_GPU_Q4_K) gpu.gemv_gpu_q4_K_ptrs(args);
        else if (type == GGML_TYPE_GPU_Q6_K) gpu.gemv_gpu_q6_K_ptrs(args);
        else if (!gpu.gemv_typed_q8_K_ptrs(type, args))
            throw std::runtime_error("kata: unsupported weight type on GPU ptrs: " + std::to_string(type));
    }

    void ensure_gpu_prefill_buffers(size_t cap) {
        if (gpu_prefill_cap >= cap) return;
        const Backend * gpu = gpu_backend();
        if (!gpu) throw std::runtime_error("kata: GPU prefill requested without GPU backend");
        const size_t kv = n_head_kv * head_dim;
        const bool hybrid_gdn = is_qwen35 || is_qwen4exp;
        const size_t conv_dim = hybrid_gdn ? (2 * ssm_n_group * ssm_d_state + ssm_d_inner) : (3 * n_embd);
        const size_t ffn_width = is_qwen4exp ? std::max(n_ff, n_ff_exp) : n_ff;
        const size_t hc_dim = is_qwen4exp ? (size_t)kata::HC_STREAMS * n_embd : 0;
        const size_t max_q_cols = std::max({n_embd, n_head * head_dim, ffn_width,
                                            hybrid_gdn ? ssm_d_inner : 0, hc_dim});
        gpu_px = gpu->alloc_buffer(cap * n_embd * sizeof(float));
        gpu_pnorm = gpu->alloc_buffer(cap * n_embd * sizeof(float));
        gpu_pq = gpu->alloc_buffer(cap * n_head * head_dim * sizeof(float));
        gpu_pk = gpu->alloc_buffer(cap * kv * sizeof(float));
        gpu_pv = gpu->alloc_buffer(cap * kv * sizeof(float));
        gpu_pattn = gpu->alloc_buffer(cap * std::max({n_embd, n_head * head_dim, hybrid_gdn ? ssm_d_inner : 0}) * sizeof(float));
        gpu_pbcx = gpu->alloc_buffer(cap * (is_qwen4exp ? conv_dim + ssm_d_inner : conv_dim) * sizeof(float));
        // GDN packs [beta | alpha | conv] into one row, so the scratch needs
        // conv_dim + 2*dt_rank floats per token, not conv_dim.
        gpu_pspr = gpu->alloc_buffer(cap * (is_qwen4exp ? conv_dim + 2 * ssm_dt_rank
                                                       : std::max(n_embd, conv_dim)) * sizeof(float));
        gpu_pffn_g = gpu->alloc_buffer(cap * 2 * ffn_width * sizeof(float));
        gpu_pffn_u = gpu->alloc_buffer(cap * ffn_width * sizeof(float));
        gpu_pffn_out = gpu->alloc_buffer(cap * n_embd * sizeof(float));
        gpu_paq = gpu->alloc_buffer(cap * (max_q_cols / QK_K) * sizeof(block_q8_K));
        if (hybrid_gdn) {
            gpu_pq_gate = gpu->alloc_buffer(cap * 2 * n_head * head_dim * sizeof(float));
        }
        if (is_qwen35) {
            gpu_pgdn_z = gpu->alloc_buffer(cap * ssm_d_inner * sizeof(float));
            gpu_pgdn_alpha = gpu->alloc_buffer(cap * ssm_dt_rank * sizeof(float));
            gpu_pgdn_beta = gpu->alloc_buffer(cap * ssm_dt_rank * sizeof(float));
        }
        if (is_qwen4exp) {
            gpu_pgdn_conv = gpu->alloc_buffer(cap * conv_dim * sizeof(float));
            // Dense [m][dt_rank] alpha/beta and [m][ssm_d_inner] z: the delta kernel
            // walks dense rows and cannot read the packed [beta|alpha] / [qkv|z] ones.
            gpu_pgdn_alpha = gpu->alloc_buffer(cap * ssm_dt_rank * sizeof(float));
            gpu_pgdn_beta = gpu->alloc_buffer(cap * ssm_dt_rank * sizeof(float));
            gpu_pgdn_z = gpu->alloc_buffer(cap * ssm_d_inner * sizeof(float));
            gpu_phc_x = gpu->alloc_buffer(cap * hc_dim * sizeof(float));
            gpu_phc_xn = gpu->alloc_buffer(cap * hc_dim * sizeof(float));
            gpu_phc_lo = gpu->alloc_buffer(cap * (hc_rank + HC_STREAMS) * sizeof(float));
            gpu_phc_gate = gpu->alloc_buffer(cap * hc_dim * sizeof(float));
            gpu_phc_pack = gpu->alloc_buffer(cap * (hc_rank + HC_STREAMS) * sizeof(float));
            // Split staging for the fused [q | gate | K | V] projection.
            gpu_pwqkv = gpu->alloc_buffer(cap * (2 * n_head * head_dim + 2 * kv) * sizeof(float));
            gpu_pshexp_logit = gpu->alloc_buffer(cap * sizeof(float));
            gpu_pshexp_out = gpu->alloc_buffer(cap * n_embd * sizeof(float));
            if (n_ple_layers > 0 && !gpu_ple_key.empty() && gpu_ple_key[0].valid()) {
                const size_t embw = ple_head_dim * ple_n_heads;
                gpu_pple_emb = gpu->alloc_buffer(cap * embw * sizeof(float));
                gpu_pple_key = gpu->alloc_buffer(cap * hc_dim * sizeof(float));
                gpu_pple_val = gpu->alloc_buffer(cap * n_embd * sizeof(float));
                pple_emb.assign(cap * embw, 0.0f);
                pple_key.assign(cap * hc_dim, 0.0f);
                pple_val.assign(cap * n_embd, 0.0f);
            }
            if (gpu_ple_hist.valid()) {
                gpu_pple_x = gpu->alloc_buffer(cap * hc_dim * sizeof(float));
                gpu_pple_gate = gpu->alloc_buffer(cap * kata::HC_STREAMS * sizeof(float));
            }
        }
        if (is_qwen4exp && n_qsa_layers > 0) {
            const size_t max_blocks = (n_ctx + 3) / 4 + 2;
            gpu_idx_k = gpu->alloc_buffer(cap * 128 * sizeof(float));
            gpu_idx_q_raw = gpu->alloc_buffer(cap * 512 * sizeof(float));
            gpu_idx_q = gpu->alloc_buffer(cap * 512 * sizeof(float));
            gpu_idx_scores = gpu->alloc_buffer(cap * max_blocks * sizeof(float));
            gpu_idx_ids = gpu->alloc_buffer(cap * 2051 * sizeof(int32_t));
            gpu_idx_x_bf16 = gpu->alloc_buffer(cap * n_embd * sizeof(float));
            if (!gpu_qsa_attn_scratch.valid())
                gpu_qsa_attn_scratch = gpu->alloc_buffer(n_head * 128 * (head_dim + 2) * sizeof(float));
        }
        const size_t max_w_elems = std::max({3 * n_embd * n_embd, 2 * ffn_width * n_embd,
                                             (hybrid_gdn ? 2 : 1) * n_head * head_dim * n_embd,
                                             hybrid_gdn ? (conv_dim * n_embd) : 0,
                                             is_qwen4exp ? (conv_dim + ssm_d_inner) * n_embd : 0});
        gpu_pw_f16 = gpu->alloc_buffer((max_w_elems + cap * max_q_cols) * sizeof(uint16_t));
        if (n_moe_layer > 0) {
            const size_t max_pairs = cap * n_expert_used;
            gpu_pmoe_logits = gpu->alloc_buffer(cap * n_expert * sizeof(float));
            gpu_pmoe_tok = gpu->alloc_buffer(max_pairs * sizeof(uint32_t));
            gpu_pmoe_pair_idx = gpu->alloc_buffer(max_pairs * sizeof(uint32_t));
            gpu_pmoe_pair_w = gpu->alloc_buffer(max_pairs * sizeof(float));
            gpu_pmoe_offsets = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
            gpu_pmoe_counts = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
            gpu_pmoe_head = gpu->alloc_buffer(n_expert * sizeof(uint32_t));
            gpu_pmoe_active = gpu->alloc_buffer(sizeof(uint32_t));
            gpu_pmoe_g = gpu->alloc_buffer(max_pairs * n_ff_exp * sizeof(float));
            gpu_pmoe_down = gpu->alloc_buffer(max_pairs * n_embd * sizeof(float));
            if (is_qwen4exp) {
                gpu_pmoe_x_f16 = gpu->alloc_buffer(cap * n_embd * sizeof(uint16_t));
            }
            if (!is_qwen4exp) {
                gpu_pmoe_aq_in = gpu->alloc_buffer(max_pairs * (n_embd / QK_K) * sizeof(block_q8_K));
                gpu_pmoe_u = gpu->alloc_buffer(max_pairs * n_ff_exp * sizeof(float));
                gpu_pmoe_aq_d = gpu->alloc_buffer(max_pairs * (n_ff_exp / QK_K) * sizeof(block_q8_K));
            }
        }
        gpu_prefill_cap = cap;
    }

    static void gpu_gemm(const Backend & gpu, uint32_t type, size_t m, size_t rows, size_t cols,
                         float * d_out, const void * d_w, const void * d_aq) {
        const GemmArgs args{m, rows, cols, d_out, d_w, d_aq};
        if (type == 12) gpu.gemm_q4_K_q8_K(args);
        else if (type == 14) gpu.gemm_q6_K_q8_K(args);
        else throw std::runtime_error("kata: unsupported weight type in GPU gemm: " + std::to_string(type));
    }

    static void gpu_gemm_f32(const Backend & gpu, uint32_t type, size_t m, size_t rows, size_t cols,
                             float * d_out, const void * d_w, const float * d_x, void * f16_scratch = nullptr) {
        const GemmArgs args{m, rows, cols, d_out, d_w, d_x, f16_scratch};
        if (type == 12) gpu.gemm_q4_K_f32(args);
        else if (type == 14) gpu.gemm_q6_K_f32(args);
        else if (type == GGML_TYPE_GPU_Q4_K) gpu.gemm_gpu_q4_K_f32(args);
        else if (type == GGML_TYPE_GPU_Q6_K) gpu.gemm_gpu_q6_K_f32(args);
        else gpu.gemm_typed_f32(type, args);
    }

    static void gpu_gemv(const Backend & gpu, uint32_t type, size_t rows, size_t cols,
                         float * d_out, const void * d_w, const void * d_aq) {
        if (type == 12) gpu.gemv_q4_K_q8_K({rows, cols, d_out, d_w, d_aq});
        else if (type == 14) gpu.gemv_q6_K_q8_K({rows, cols, d_out, d_w, d_aq});
        else if (type == GGML_TYPE_GPU_Q4_K) gpu.gemv_gpu_q4_K_ptrs({1, rows, cols, &d_out, &d_w, &d_aq});
        else if (type == GGML_TYPE_GPU_Q6_K) gpu.gemv_gpu_q6_K_ptrs({1, rows, cols, &d_out, &d_w, &d_aq});
        else throw std::runtime_error("kata: unsupported weight type on GPU: " + std::to_string(type));
    }

    static void gpu_mm(const Backend & gpu, uint32_t type, size_t rows, size_t cols,
                       float * d_out, const void * d_w, const float * d_in, void * d_aq) {
        if (type == 12 || type == 14 || type == GGML_TYPE_GPU_Q4_K || type == GGML_TYPE_GPU_Q6_K) {
            gpu.quantize_q8_K(d_in, d_aq, cols);
            gpu_gemv(gpu, type, rows, cols, d_out, d_w, d_aq);
        } else if (type == 13 || type == 23) {
            gpu.quantize_q8_K(d_in, d_aq, cols);
            float * out_p[1] = {d_out};
            const void * w_p[1] = {d_w};
            const void * x_p[1] = {d_aq};
            if (type == 13) gpu.gemv_q5_K_q8_K_ptrs({1, rows, cols, out_p, w_p, x_p});
            else gpu.gemv_iq4_xs_q8_K_ptrs({1, rows, cols, out_p, w_p, x_p});
        } else {
            gpu.gemv_typed(type, {rows, cols, d_out, d_w, d_in});
        }
    }

    // Quantises the activation block and runs one quantised matvec.
    void mm(uint32_t type, size_t rows, size_t cols, float * out, const void * w, const float * in) {
        const auto q0 = std::chrono::steady_clock::now();
        quantize_row_q8_K(in, aq.data(), cols);
        const auto q1 = std::chrono::steady_clock::now();
        gemv_quant(type, rows, cols, out, w, aq.data(), pool);
        const auto q2 = std::chrono::steady_clock::now();
        if (prof) {
            t_q += std::chrono::duration<double, std::milli>(q1 - q0).count();
            t_mm += std::chrono::duration<double, std::milli>(q2 - q1).count();
            ++n_mm;
        }
    }

    // `n` matvecs sharing one already-quantised activation, issued as a single
    // pool wake-up. This is the fix for EXP-0020: 1536-row calls are too small
    // to amortise a fan-out.
    void mm_batch(uint32_t type, size_t n, size_t rows, size_t cols, float * out,
                  const void * const * w, const block_q8_K * const * x) {
        if (n == 0) return;
        if (n > 32) throw std::runtime_error("kata: mm_batch batch size exceeds maximum of 32");
        const auto q0 = std::chrono::steady_clock::now();
        if (type == 12) {
            const block_q4_K * wp[32];
            for (size_t i = 0; i < n; ++i) wp[i] = static_cast<const block_q4_K *>(w[i]);
            gemv_q4_K_q8_K_mt_batch(n, rows, cols, out, wp, x, pool);
        } else if (type == 14) {
            const block_q6_K * wp[32];
            for (size_t i = 0; i < n; ++i) wp[i] = static_cast<const block_q6_K *>(w[i]);
            gemv_q6_K_q8_K_mt_batch(n, rows, cols, out, wp, x, pool);
        } else if (type == 13) {
            const block_q5_K * wp[32];
            for (size_t i = 0; i < n; ++i) wp[i] = static_cast<const block_q5_K *>(w[i]);
            gemv_q5_K_q8_K_mt_batch(n, rows, cols, out, wp, x, pool);
        } else if (type == 23) {
            const block_iq4_xs * wp[32];
            for (size_t i = 0; i < n; ++i) wp[i] = static_cast<const block_iq4_xs *>(w[i]);
            gemv_iq4_xs_q8_K_mt_batch(n, rows, cols, out, wp, x, pool);
        } else {
            // Dequant-fallback types (IQ2/IQ3/IQ1, Q2_K, ...): expand the q8_K
            // activation once per slab, then reuse the typed f32 matvec.
            const size_t nb = cols / QK_K;
            std::vector<float> xf(cols);
            for (size_t i = 0; i < n; ++i) {
                const block_q8_K * xb = x[i];
                if (!xb) throw std::runtime_error("kata: mm_batch fallback needs a q8_K activation");
                for (size_t b = 0; b < nb; ++b) {
                    const float d = xb[b].d;
                    for (size_t k = 0; k < QK_K; ++k)
                        xf[b * QK_K + k] = d * static_cast<float>(xb[b].qs[k]);
                }
                gemv_typed_mt(type, rows, cols, out + i * rows, w[i], xf.data(), nullptr, pool);
            }
        }
        const auto q1 = std::chrono::steady_clock::now();
        if (prof) {
            t_mm += std::chrono::duration<double, std::milli>(q1 - q0).count();
            n_mm += n;
        }
    }

    void embed(uint32_t token) {
        if (token >= n_vocab)
            throw std::runtime_error("kata: token id out of vocabulary range: " + std::to_string(token));
        const size_t row_bytes = (n_embd / ggml_type_block_size(t_tok_embd)) * ggml_type_size(t_tok_embd);
        const uint8_t * base = static_cast<const uint8_t *>(tok_embd) + token * row_bytes;
        dequantize_row(t_tok_embd, base, x.data(), n_embd);
    }

    void shortconv(size_t il, const Layer & L, const std::vector<float> & in, std::vector<float> & out) {
        // in_proj emits b, c, x as three contiguous chunks of n_embd.
        quantize_row_q8_K(in.data(), spr_3.data(), n_embd);
        gemv_quant(L.t_in, 3 * n_embd, n_embd, bcx.data(), L.in_proj, spr_3.data(), pool);

        const size_t d_conv = l_cache - 1;
        float * hist = conv_state.data() + il * d_conv * n_embd;
        const float * b = bcx.data();
        const float * c = bcx.data() + n_embd;
        const float * xx = bcx.data() + 2 * n_embd;
        if (!L.conv_soa.empty()) {
            shortconv_step_soa(b, c, xx, hist, L.conv_soa.data(), d_conv, n_embd, spr_out.data());
        } else {
            shortconv_step(b, c, xx, hist, static_cast<const float *>(L.conv), d_conv, n_embd, spr_out.data());
        }
        quantize_row_q8_K(spr_out.data(), spr_ao.data(), n_embd);
        gemv_quant(L.t_out, n_embd, n_embd, out.data(), L.out_proj, spr_ao.data(), pool);
    }

    void attention(size_t il, const Layer & L, const std::vector<float> & in, size_t pos) {
        const size_t qw = n_head * head_dim;
        const size_t kw = n_head_kv * head_dim;
        const size_t vw = n_head_kv * head_dim;
        if (L.tq == 12 && L.tk == 12 && L.tv == 14) {
            const auto q0 = std::chrono::steady_clock::now();
            quantize_row_q8_K(in.data(), aq.data(), n_embd);
            const auto q1 = std::chrono::steady_clock::now();
            gemv_qkv_mt(qw, kw, vw, n_embd, q.data(), k.data(), v.data(),
                        static_cast<const block_q4_K *>(L.wq),
                        static_cast<const block_q4_K *>(L.wk),
                        static_cast<const block_q6_K *>(L.wv),
                        aq.data(), pool);
            const auto q2 = std::chrono::steady_clock::now();
            if (prof) {
                t_q += std::chrono::duration<double, std::milli>(q1 - q0).count();
                t_mm += std::chrono::duration<double, std::milli>(q2 - q1).count();
                n_mm += 3;
            }
        } else {
            mm(L.tq, qw, n_embd, q.data(), L.wq, in.data());
            mm(L.tk, kw, n_embd, k.data(), L.wk, in.data());
            mm(L.tv, vw, n_embd, v.data(), L.wv, in.data());
        }

        rms_norm(n_head, head_dim, q.data(), q.data(), static_cast<const float *>(L.q_norm), eps);
        rms_norm(n_head_kv, head_dim, k.data(), k.data(), static_cast<const float *>(L.k_norm), eps);

        // LFM2 is a NeoX-rope model: pairs are (i, i + head_dim/2).
        rope(n_head, head_dim, q.data(), pos, rope_base, false);
        rope(n_head_kv, head_dim, k.data(), pos, rope_base, false);

        const size_t kv = n_head_kv * head_dim;
        // Head-major cache: [layer][kv_head][position][head_dim]. A decode
        // worker owns one kv head, so it then streams one contiguous history
        // instead of touching one 256-byte slice per 2048-byte position row
        // (EXP-0045: 45 -> 75 GB/s on the same walk).
        float * kbase = k_cache.data() + il * n_ctx * kv;
        float * vbase = v_cache.data() + il * n_ctx * kv;
        const size_t base_off = il * n_ctx * kv;
        for (size_t h = 0; h < n_head_kv; ++h) {
            std::memcpy(kbase + (h * n_ctx + pos) * head_dim, k.data() + h * head_dim,
                        head_dim * sizeof(float));
            std::memcpy(vbase + (h * n_ctx + pos) * head_dim, v.data() + h * head_dim,
                        head_dim * sizeof(float));
            // v_q/(v_scale) index the whole [layer][kv_head][position] slab, so
            // the quantiser sees a contiguous 64-value row per position.
            if (v_int8_min_kv > 0) {
                const size_t voff = (h * n_ctx + pos) * head_dim;
                quantize_row_i8(v.data() + h * head_dim, v_q.data() + base_off + voff,
                                v_scale.data() + (base_off + voff) / VQ_BLK, head_dim);
            }
        }

        AttnArgs a{};
        a.q = q.data();
        a.k_cache = kbase;
        a.v_cache = vbase;
        // int8 v is OFF by default (v_int8_min_kv = 0): the kernel alone is
        // 0.72-0.74x (EXP-0047) but the whole token is not (EXP-0050b: 16k
        // 31.5 -> 28.8 ms/token), so the switch is left to the caller.
        kvq_gate(a, pos, v_int8_min_kv, v_q.data(), v_scale.data(), base_off);
        a.stride_pos = head_dim;
        a.stride_head = n_ctx * head_dim;
        a.n_heads = n_head;
        a.n_kv_heads = n_head_kv;
        a.head_dim = head_dim;
        a.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        a.out = attn_out.data();
        {
            // Narrow timer: the score/softmax/v kernel only. The QKV and wo
            // projections around it are matmul and already counted in t_mm.
            const auto c0 = std::chrono::steady_clock::now();
            attention_decode_grouped_mt(a, attn_scratch.data(), pool);
            if (prof) t_core += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - c0).count();
        }

        mm(L.to, n_embd, n_head * head_dim, attn_out.data(), L.wo, attn_out.data());
    }

    void dense_ffn(size_t il, const Layer & L, const std::vector<float> & in, std::vector<float> & out) {
        mm(L.tg, n_ff, n_embd, ffn_gate.data(), L.gate, in.data());
        if (!dump_dir.empty()) dump(("dgate" + std::to_string(il)).c_str(), ffn_gate.data(), n_ff);
        mm(L.tu, n_ff, n_embd, ffn_up.data(), L.up, in.data());
        if (!dump_dir.empty()) dump(("dup" + std::to_string(il)).c_str(), ffn_up.data(), n_ff);
        silu_mul(ffn_gate.data(), ffn_up.data(), n_ff);
        mm(L.td, n_embd, n_ff, out.data(), L.down, ffn_gate.data());
    }

    void moe_ffn(size_t il, const Layer & L, const std::vector<float> & in, std::vector<float> & out) {
        float * logits_e = d_logits.data();
        gemv_f32(n_expert, n_embd, logits_e, static_cast<const float *>(L.gate_inp), in.data());

        float * probs = d_probs.data();
        for (size_t e = 0; e < n_expert; ++e)
            probs[e] = sigmoid_gate ? 1.0f / (1.0f + std::exp(-logits_e[e])) : logits_e[e];

        // Selection uses probs + bias; the weight comes from the unbiased prob.
        // qwen4exp ships no router bias, so the key is the raw prob there.
        const float * bias = static_cast<const float *>(L.exp_probs_b);
        using mclk = std::chrono::steady_clock;
        const auto m0 = mclk::now();
        auto * sel = d_sel.data();
        for (size_t e = 0; e < n_expert; ++e)
            sel[e] = { probs[e] + (bias ? bias[e] : 0.0f), static_cast<uint32_t>(e) };
        std::partial_sort(sel, sel + n_expert_used, sel + n_expert,
                          [](const auto & a, const auto & b) { return a.first > b.first; });

        const size_t nu = n_expert_used;
        if (!heat.empty()) {
            uint64_t * hrow = heat.data() + il * n_expert;
            for (size_t i = 0; i < nu; ++i) ++hrow[sel[i].second];
        }
        if (rec_armed && rec_moe_index < n_moe_layer) {
            uint32_t * slot = rec.data() + rec.size() - n_moe_layer * nu + rec_moe_index * nu;
            for (size_t i = 0; i < nu; ++i) slot[i] = sel[i].second;
            ++rec_moe_index;
        }
        float * w = d_w.data();
        float wsum = 0.0f;
        for (size_t i = 0; i < nu; ++i) { w[i] = probs[sel[i].second]; wsum += w[i]; }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        if (!dump_dir.empty()) {
            dump(("moelogits" + std::to_string(il)).c_str(), logits_e, n_expert);
            dump(("moeprobs" + std::to_string(il)).c_str(), probs, n_expert);
            std::vector<float> biased(n_expert), wsel(n_expert_used), wn(n_expert_used);
            for (size_t e = 0; e < n_expert; ++e) biased[e] = probs[e] + bias[e];
            for (size_t i = 0; i < n_expert_used; ++i) { wsel[i] = w[i]; wn[i] = w[i] / wsum; }
            dump(("moebiased" + std::to_string(il)).c_str(), biased.data(), n_expert);
            dump(("moeweights" + std::to_string(il)).c_str(), wsel.data(), n_expert_used);
            dump(("moewnorm" + std::to_string(il)).c_str(), wn.data(), n_expert_used);
        }

        if (prof) moe_router += std::chrono::duration<double, std::milli>(mclk::now() - m0).count();
        const auto m4 = mclk::now();
        // One expert's matrix is a slice of the stacked tensor. The four experts
        // share one activation row, so gate and up go out as one batched call of
        // 8 matvecs instead of 8 separate pool wake-ups (EXP-0021).
        const size_t sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ge);
        const size_t sb_u = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ue);
        const size_t sb_d = n_embd * n_ff_exp / QK_K * ggml_type_size(L.t_de);
        const uint8_t * bg = static_cast<const uint8_t *>(L.gate_exps);
        const uint8_t * bu = static_cast<const uint8_t *>(L.up_exps);
        const uint8_t * bd = static_cast<const uint8_t *>(L.down_exps);

        // The batched path bypasses mm(), so the shared activation row has to be
        // quantised here.
        const auto q0 = std::chrono::steady_clock::now();
        quantize_row_q8_K(in.data(), aq.data(), n_embd);
        if (prof) t_q += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        const void ** wgu = d_wgu.data();
        const block_q8_K ** xgu = d_xgu.data();
        for (size_t i = 0; i < nu; ++i) {
            const uint32_t e = sel[i].second;
            wgu[2 * i]     = bg + e * sb_g;
            wgu[2 * i + 1] = bu + e * sb_u;
            xgu[2 * i] = xgu[2 * i + 1] = aq.data();
        }
        // ffn_gate holds the gate results of all experts packed [i*n_ff_exp + j].
        float * gu = d_gu.data();
        const auto m5 = mclk::now();
        if (prof) moe_pack += std::chrono::duration<double, std::milli>(m5 - m4).count();
        if (L.t_ge == L.t_ue) {
            mm_batch(L.t_ge, 2 * nu, n_ff_exp, n_embd, gu, wgu, xgu);
        } else {
            for (size_t i = 0; i < nu; ++i) {
                mm_batch(L.t_ge, 1, n_ff_exp, n_embd, gu + (2 * i) * n_ff_exp, wgu + 2 * i, xgu + 2 * i);
                mm_batch(L.t_ue, 1, n_ff_exp, n_embd, gu + (2 * i + 1) * n_ff_exp, wgu + 2 * i + 1, xgu + 2 * i + 1);
            }
        }

        // Down projection: each expert now has a different activation, so those
        // four still share one call, with per-slot quantised copies.
        const auto m6 = mclk::now();
        if (prof) moe_gemm += std::chrono::duration<double, std::milli>(m6 - m5).count();
        block_q8_K * aq_down = d_aq_down.data();
        const block_q8_K ** xd = d_xd.data();
        const void ** wd = d_wd.data();
        for (size_t i = 0; i < nu; ++i) {
            float * g = gu + (2 * i) * n_ff_exp;
            float * u = gu + (2 * i + 1) * n_ff_exp;
            silu_mul(g, u, n_ff_exp);
            block_q8_K * dst = aq_down + i * (n_ff_exp / QK_K);
            quantize_row_q8_K(g, dst, n_ff_exp);
            xd[i] = dst;
            wd[i] = bd + sel[i].second * sb_d;
            if (!dump_dir.empty() && il == 2) {
                dump(("xgate" + std::to_string(i)).c_str(), g, n_ff_exp);
            }
        }
        if (prof) moe_silu += std::chrono::duration<double, std::milli>(mclk::now() - m6).count();
        const auto m7 = mclk::now();
        float * down = d_down.data();
        mm_batch(L.t_de, nu, n_embd, n_ff_exp, down, wd, xd);
        if (prof) moe_gemm += std::chrono::duration<double, std::milli>(mclk::now() - m7).count();
        ++moe_buckets; moe_pairs += nu;

        if (!dump_dir.empty() && il == 2) {
            for (size_t i = 0; i < nu; ++i) {
                dump(("xdown" + std::to_string(i)).c_str(), down + i * n_embd, n_embd);
            }
        }
#if defined(__x86_64__) || defined(__i386__)
        moe_accumulate(out.data(), down, nu, n_embd, w, wsum);
#else
        std::fill(out.begin(), out.end(), 0.0f);
        for (size_t i = 0; i < nu; ++i) {
            const float wj = w[i] / wsum;
            const float * d = down + i * n_embd;
            for (size_t j = 0; j < n_embd; ++j) out[j] += wj * d[j];
        }
#endif
    }


    // ---- qwen4exp CPU path (hyper-connections, GDN, dense-fallback attn) ----

    // F32-input matvec through the generic typed kernel. qwen4exp weights are
    // Q8_0/BF16/Q4-family, none of which consume the q8_K activation row.
    void mmx(uint32_t type, size_t rows, size_t cols, float * out, const void * w, const float * x) {
        const auto t0 = std::chrono::steady_clock::now();
        // gemv_typed_mt workers write out[r] while others are still streaming x:
        // an aliased in-place call (wo applied over attn_out in attn4exp) is a
        // data race. mm() avoided it only by snapshotting x into q8_K; the f32
        // path needs its own copy. [x, x+cols) vs [out, out+rows).
        if (x + cols > out && out + rows > x) {
            mmx_copy.assign(x, x + cols);
            gemv_typed_mt(type, rows, cols, out, w, mmx_copy.data(), nullptr, pool);
        } else {
            gemv_typed_mt(type, rows, cols, out, w, x, nullptr, pool);
        }
        if (prof) {
            t_mm += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
            ++n_mm;
        }
    }
    std::vector<float> mmx_copy;
    // EXP-0107 §7: host staging for KATA_DUMP of a device buffer.
    std::vector<float> dumptmp;

    // build_hc_mix (decode): mixed layer input + the inject scatter weights.
    void hc_mix(const float * streams, const float * gamma,
                const void * down, uint32_t t_down, const void * up, uint32_t t_up,
                float * out, float * inject_out) {
        const size_t hc_dim = kata::HC_STREAMS * n_embd;
        // Grouped RMSNorm per stream with the stream-major gamma.
        for (int h = 0; h < kata::HC_STREAMS; ++h)
            rms_norm(1, n_embd, hc_xn.data() + (size_t)h * n_embd,
                     streams + (size_t)h * n_embd, gamma + (size_t)h * n_embd, eps);
        // One matmul for lo + inject (or lo-only for output_hc_down when inject_out == nullptr);
        // both are scaled by 1/HC before the split.
        const size_t n_down = inject_out ? (hc_rank + kata::HC_STREAMS) : hc_rank;
        mmx(t_down, n_down, hc_dim, hc_lo.data(), down, hc_xn.data());
        for (size_t i = 0; i < n_down; ++i) hc_lo[i] *= 0.25f;
        for (size_t i = 0; i < hc_rank; ++i) {
            const float v = hc_lo[i];
            hc_lo[i] = v / (1.0f + std::exp(-v));
        }
        // up is [hc_rank, HC * n_embd]: one sigmoid gate per element of xn.
        mmx(t_up, hc_dim, hc_rank, hc_gate.data(), up, hc_lo.data());
        for (size_t d = 0; d < n_embd; ++d) out[d] = 0.0f;
        for (int h = 0; h < kata::HC_STREAMS; ++h) {
            const size_t off = (size_t)h * n_embd;
            for (size_t d = 0; d < n_embd; ++d) {
                const float g = 1.0f / (1.0f + std::exp(-hc_gate[off + d]));
                out[d] += hc_xn[off + d] * g;
            }
            if (inject_out) inject_out[h] = hc_lo[hc_rank + h];
        }
        for (size_t d = 0; d < n_embd; ++d) out[d] *= 0.25f;
    }

    // build_hc_combine (decode): every stream gets the same block output,
    // scaled by its own 2*sigmoid(inject) weight.
    void hc_combine(float * streams, const float * inject, const float * block_out) {
        for (int h = 0; h < kata::HC_STREAMS; ++h) {
            const float w = 2.0f / (1.0f + std::exp(-inject[h]));
            float * s = streams + (size_t)h * n_embd;
            for (size_t d = 0; d < n_embd; ++d) s[d] += w * block_out[d];
        }
    }

    // qwen4exp rope: NeoX pairs on the first rotary_dim (64) of each 256-dim
    // head only; dims beyond rotary_dim pass through untouched.
    void rope_q4(size_t n_heads, float * x, size_t pos) {
        std::vector<float> cos_t(rotary_dim / 2), sin_t(rotary_dim / 2);
        rope_tables(rotary_dim, pos, rope_base, cos_t.data(), sin_t.data());
        const size_t half = rotary_dim / 2;
        for (size_t h = 0; h < n_heads; ++h) {
            float * head = x + h * head_dim;
            for (size_t i = 0; i < half; ++i) {
                const float a = head[i], b = head[i + half];
                head[i] = a * cos_t[i] - b * sin_t[i];
                head[i + half] = a * sin_t[i] + b * cos_t[i];
            }
        }
    }

    // Full attention with the fused per-head [q 256 | gate 256] projection.
    // Dense attention over the whole cache: the QSA indexer cache and
    // attention.compress.ratios metadata are absent here, and the llama.cpp
    // reference itself falls back to dense in that case (build_attn_qsa is
    // only reached through the indexer cache path).
    void attn4exp(size_t il, const Layer & L, const std::vector<float> & in, size_t pos) {
        const size_t qw = n_head * head_dim;
        const size_t kv = n_head_kv * head_dim;
        mmx(L.tq, 2 * qw, n_embd, hc_qfull.data(), L.wq, in.data());
        // Deinterleave [q | gate] per head: q head h is rows [h*2*hd, h*2*hd+hd),
        // its gate is the next hd rows.
        for (size_t h = 0; h < n_head; ++h) {
            std::memcpy(q.data() + h * head_dim, hc_qfull.data() + h * 2 * head_dim,
                        head_dim * sizeof(float));
            std::memcpy(hc_qgate.data() + h * head_dim, hc_qfull.data() + (h * 2 + 1) * head_dim,
                        head_dim * sizeof(float));
        }
        mmx(L.tk, kv, n_embd, k.data(), L.wk, in.data());
        mmx(L.tv, kv, n_embd, v.data(), L.wv, in.data());
        rms_norm(n_head, head_dim, q.data(), q.data(), static_cast<const float *>(L.q_norm), eps);
        rms_norm(n_head_kv, head_dim, k.data(), k.data(), static_cast<const float *>(L.k_norm), eps);
        rope_q4(n_head, q.data(), pos);
        rope_q4(n_head_kv, k.data(), pos);

        float * kbase = k_cache.data() + il * n_ctx * kv;
        float * vbase = v_cache.data() + il * n_ctx * kv;
        for (size_t h = 0; h < n_head_kv; ++h) {
            std::memcpy(kbase + (h * n_ctx + pos) * head_dim, k.data() + h * head_dim,
                        head_dim * sizeof(float));
            std::memcpy(vbase + (h * n_ctx + pos) * head_dim, v.data() + h * head_dim,
                        head_dim * sizeof(float));
        }
        AttnArgs a{};
        a.q = q.data();
        a.k_cache = kbase;
        a.v_cache = vbase;
        kvq_gate(a, pos, 0, nullptr, nullptr, 0);
        a.stride_pos = head_dim;
        a.stride_head = n_ctx * head_dim;
        a.n_heads = n_head;
        a.n_kv_heads = n_head_kv;
        a.head_dim = head_dim;
        a.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        a.out = attn_out.data();
        attention_decode_grouped_mt(a, attn_scratch.data(), pool);
        // Sigmoid gate after the attention core, before the output projection
        // (the one structural difference from a plain attention layer).
        for (size_t i = 0; i < qw; ++i)
            attn_out[i] *= 1.0f / (1.0f + std::exp(-hc_qgate[i]));
        mmx(L.to, n_embd, qw, attn_out.data(), L.wo, attn_out.data());
    }

    // Gated DeltaNet, decode: causal conv + gdn_step_ref + sigmoid-gated norm.
    void gdn4exp(size_t il, const Layer & L, const std::vector<float> & in) {
        const size_t hd = ssm_d_state;                     // 128
        const size_t n_kh = ssm_n_group;                   // 16
        const size_t n_vh = ssm_d_inner / ssm_d_state;     // 32
        mmx(L.t_gdn_qkv, gdn_conv_dim + ssm_d_inner, n_embd, hc_qkv.data(), L.gdn_qkv, in.data());
        float * qkv = hc_qkv.data();
        const float * z = hc_qkv.data() + gdn_conv_dim;

        // Depthwise causal conv over the qkv channels, kernel 4, then SiLU.
        float * hist = gdn_hist.data() + L.gdn_idx * 3 * gdn_conv_dim;
        const float * w = static_cast<const float *>(L.ssm_conv1d);
        for (size_t c = 0; c < gdn_conv_dim; ++c) {
            const float s = w[c * 4 + 0] * hist[c]
                          + w[c * 4 + 1] * hist[gdn_conv_dim + c]
                          + w[c * 4 + 2] * hist[2 * gdn_conv_dim + c]
                          + w[c * 4 + 3] * qkv[c];
            hist[c] = hist[gdn_conv_dim + c];
            hist[gdn_conv_dim + c] = hist[2 * gdn_conv_dim + c];
            hist[2 * gdn_conv_dim + c] = qkv[c];
            qkv[c] = s / (1.0f + std::exp(-s));
        }

        // ssm_beta_alpha = [beta | alpha] merged; alpha gets softplus(+dt_bias)
        // and ssm_a inside gdn_step_ref, beta is sigmoided there too.
        mmx(L.t_ssm_beta_alpha, 2 * ssm_dt_rank, n_embd, hc_ba.data(), L.ssm_beta_alpha, in.data());
        float * state = gdn_state.data() + L.gdn_idx * gdn_state_dim;
        gdn_step_ref(qkv, hc_ba.data() + ssm_dt_rank, hc_ba.data(),
                     static_cast<const float *>(L.ssm_dt_bias),
                     static_cast<const float *>(L.ssm_a),
                     state, hc_gdn_out.data(), n_kh, n_vh, hd, eps);

        // Output norm per v-head with the [head_dim] gamma, gated by
        // SIGMOID(z) ? the one numerical difference from qwen35's SiLU gate.
        for (size_t vh = 0; vh < n_vh; ++vh) {
            float * o = hc_gdn_out.data() + vh * hd;
            rms_norm(1, hd, o, o, static_cast<const float *>(L.ssm_norm), eps);
            for (size_t i = 0; i < hd; ++i)
                o[i] *= 1.0f / (1.0f + std::exp(-z[vh * hd + i]));
        }
        mmx(L.t_ssm_out, n_embd, ssm_d_inner, attn_out.data(), L.ssm_out, hc_gdn_out.data());
        (void)il;
    }

    // MoE FFN with the shared expert: router is standard top-k, the shared
    // expert output is scaled by sigmoid(gemv(ffn_gate_inp_shexp, x)) and ADDED
    // to the routed sum.
    void moe_ffn_q4(size_t il, const Layer & L, const std::vector<float> & in, std::vector<float> & out) {
        float * logits_e = d_logits.data();
        gemv_f32(n_expert, n_embd, logits_e, static_cast<const float *>(L.gate_inp), in.data());
        float * probs = d_probs.data();
        if (sigmoid_gate) {
            for (size_t e = 0; e < n_expert; ++e)
                probs[e] = 1.0f / (1.0f + std::exp(-logits_e[e]));
        } else {
            // qwen4exp uses SOFTMAX router gating (llama.cpp qwen4exp.cpp:1252).
            float mx = logits_e[0];
            for (size_t e = 1; e < n_expert; ++e) if (logits_e[e] > mx) mx = logits_e[e];
            float sum = 0.0f;
            for (size_t e = 0; e < n_expert; ++e) { probs[e] = std::exp(logits_e[e] - mx); sum += probs[e]; }
            const float inv = 1.0f / sum;
            for (size_t e = 0; e < n_expert; ++e) probs[e] *= inv;
        }
        auto * sel = d_sel.data();
        for (size_t e = 0; e < n_expert; ++e)
            sel[e] = { probs[e], static_cast<uint32_t>(e) };   // no exp_probs_b in this arch
        std::partial_sort(sel, sel + n_expert_used, sel + n_expert,
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        if (!heat.empty()) {
            uint64_t * hrow = heat.data() + il * n_expert;
            for (size_t i = 0; i < n_expert_used; ++i) ++hrow[sel[i].second];
        }
        if (rec_armed && rec_moe_index < n_moe_layer) {
            const size_t nu_r = n_expert_used;
            uint32_t * slot = rec.data() + rec.size() - n_moe_layer * nu_r + rec_moe_index * nu_r;
            for (size_t i = 0; i < nu_r; ++i) slot[i] = sel[i].second;
            ++rec_moe_index;
        }
        float * w = d_w.data();
        float wsum = 0.0f;
        for (size_t i = 0; i < n_expert_used; ++i) { w[i] = probs[sel[i].second]; wsum += w[i]; }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;

        const size_t nu = n_expert_used;
        float * down = d_down.data();
        float * gu = d_gu.data();
        if (L.t_ge == 0 && L.t_ue == 0 && L.t_de == 0) {
            // F32 experts (synthetic test models): gemv on float rows directly,
            // the q8_K batch path below cannot express them.
            const size_t ef = n_ff_exp * n_embd, df = n_embd * n_ff_exp;
            const float * bgf = static_cast<const float *>(L.gate_exps);
            const float * buf = static_cast<const float *>(L.up_exps);
            const float * bdf = static_cast<const float *>(L.down_exps);
            for (size_t i = 0; i < nu; ++i) {
                const uint32_t e = sel[i].second;
                mmx(0, n_ff_exp, n_embd, gu + (2 * i) * n_ff_exp, bgf + e * ef, in.data());
                mmx(0, n_ff_exp, n_embd, gu + (2 * i + 1) * n_ff_exp, buf + e * ef, in.data());
                silu_mul(gu + (2 * i) * n_ff_exp, gu + (2 * i + 1) * n_ff_exp, n_ff_exp);
                mmx(0, n_embd, n_ff_exp, down + i * n_embd, bdf + e * df, gu + (2 * i) * n_ff_exp);
            }
        } else {
        quantize_row_q8_K(in.data(), aq.data(), n_embd);
        const size_t sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ge);
        const size_t sb_u = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ue);
        const size_t sb_d = n_embd * n_ff_exp / QK_K * ggml_type_size(L.t_de);
        const uint8_t * bg = static_cast<const uint8_t *>(L.gate_exps);
        const uint8_t * bu = static_cast<const uint8_t *>(L.up_exps);
        const uint8_t * bd = static_cast<const uint8_t *>(L.down_exps);
        const void ** wgu = d_wgu.data();
        const block_q8_K ** xgu = d_xgu.data();
        for (size_t i = 0; i < nu; ++i) {
            const uint32_t e = sel[i].second;
            wgu[2 * i]     = bg + e * sb_g;
            wgu[2 * i + 1] = bu + e * sb_u;
            xgu[2 * i] = xgu[2 * i + 1] = aq.data();
        }
        float * gu = d_gu.data();
        if (L.t_ge == L.t_ue) {
            mm_batch(L.t_ge, 2 * nu, n_ff_exp, n_embd, gu, wgu, xgu);
        } else {
            for (size_t i = 0; i < nu; ++i) {
                mm_batch(L.t_ge, 1, n_ff_exp, n_embd, gu + (2 * i) * n_ff_exp, wgu + 2 * i, xgu + 2 * i);
                mm_batch(L.t_ue, 1, n_ff_exp, n_embd, gu + (2 * i + 1) * n_ff_exp, wgu + 2 * i + 1, xgu + 2 * i + 1);
            }
        }
        block_q8_K * aq_down = d_aq_down.data();
        const block_q8_K ** xd = d_xd.data();
        const void ** wd = d_wd.data();
        for (size_t i = 0; i < nu; ++i) {
            silu_mul(gu + (2 * i) * n_ff_exp, gu + (2 * i + 1) * n_ff_exp, n_ff_exp);
            block_q8_K * dst = aq_down + i * (n_ff_exp / QK_K);
            quantize_row_q8_K(gu + (2 * i) * n_ff_exp, dst, n_ff_exp);
            xd[i] = dst;
            wd[i] = bd + sel[i].second * sb_d;
        }
        mm_batch(L.t_de, nu, n_embd, n_ff_exp, down, wd, xd);
        }
        ++moe_buckets; moe_pairs += nu;
        std::fill(out.begin(), out.end(), 0.0f);
        for (size_t i = 0; i < nu; ++i) {
            const float wj = w[i] / wsum;
            const float * d = down + i * n_embd;
            for (size_t j = 0; j < n_embd; ++j) out[j] += wj * d[j];
        }
        // Shared expert, gated by a per-token sigmoid scalar.
        float sg = 0.0f;
        gemv_f32(1, n_embd, &sg, static_cast<const float *>(L.gate_inp_shexp), in.data());
        sg = 1.0f / (1.0f + std::exp(-sg));
        mmx(L.t_shexp_g, n_ff_exp, n_embd, hc_sh_g.data(), L.gate_shexp, in.data());
        mmx(L.t_shexp_u, n_ff_exp, n_embd, hc_sh_u.data(), L.up_shexp, in.data());
        silu_mul(hc_sh_g.data(), hc_sh_u.data(), n_ff_exp);
        mmx(L.t_shexp_d, n_embd, n_ff_exp, hc_sh_d.data(), L.down_shexp, hc_sh_g.data());
        for (size_t j = 0; j < n_embd; ++j) out[j] += sg * hc_sh_d[j];
    }

    // PLE step (qwen4exp_ref.cpp :1311-1514): n-gram XOR hash into the
    // per_layer_token_embd gather table, key/value match against the HC
    // streams, signed-sqrt sigmoid gate, dilated causal conv, add everything
    // into the streams.
    // n-gram hash gather into ple_emb and rolling-window update.
    void ple_gather(uint32_t token) {
        const size_t ng = ple_ngram, per_gram = ple_per_gram;
        const size_t n_prev = ng - 1;
        // ctx[0] = current token; predecessors come from the rolling ring,
        // newest last. EOS or a missing predecessor resets everything older.
        std::vector<int32_t> ctx(ng);
        ctx[0] = (int32_t)token;
        bool cut = false;
        for (size_t s = 1; s < ng; ++s) {
            const int64_t t = cut ? -1 : (int64_t)ple_ring[n_prev - s];
            cut = cut || t < 0 || t == ple_eos;
            ctx[s] = cut ? ple_eos : (int32_t)t;
        }
        std::vector<int32_t> idx(ple_n_heads);
        for (size_t n = 2; n <= ng; ++n) {
            uint64_t mixed = (uint64_t)(uint32_t)ctx[0] * (uint64_t)ple_mult[0];
            for (size_t j = 1; j < n; ++j)
                mixed ^= (uint64_t)(uint32_t)ctx[j] * (uint64_t)ple_mult[j];
            const size_t base = (n - 2) * per_gram;
            for (size_t g = 0; g < per_gram; ++g) {
                const size_t h = base + g;
                idx[h] = (int32_t)((uint64_t)mixed % (uint64_t)ple_vocab[h] + (uint64_t)ple_off[h]);
            }
        }
        // Gather one row per head out of the quantized table.
        const size_t row_bytes = (ple_head_dim / ggml_type_block_size(t_ple_tok_embd)) * ggml_type_size(t_ple_tok_embd);
        const uint8_t * base_p = static_cast<const uint8_t *>(ple_tok_embd);
        for (size_t h = 0; h < ple_n_heads; ++h)
            dequantize_row(t_ple_tok_embd, base_p + (size_t)idx[h] * row_bytes,
                           ple_emb.data() + h * ple_head_dim, ple_head_dim);
        // Roll the n-gram window: shift, append the current token. The EOS
        // handling happens on the read side (a stale EOS poisons the window,
        // matching the reference's window reset).
        for (size_t i = 0; i + 1 < ple_ring.size(); ++i) ple_ring[i] = ple_ring[i + 1];
        ple_ring.back() = token;
    }

    // Batched prefill variant of ple_gather: computes all n-gram indices in
    // token order (the rolling window is stateful) then dequantizes the table
    // rows in parallel. The old per-token gather bottlenecked the PLE stage
    // (~66 ms at 2600 tokens); batch gather cuts that stage to ~44 ms.
    void ple_gather_batch(const uint32_t * toks, size_t n, std::vector<float> & out) {
        const size_t ng = ple_ngram, per_gram = ple_per_gram;
        const size_t n_prev = ng - 1;
        const size_t nh = ple_n_heads, embw = ple_head_dim * nh;
        std::vector<int32_t> all_idx(n * nh);
        std::vector<int32_t> ctx(ng);
        for (size_t t = 0; t < n; ++t) {
            const uint32_t token = toks[t];
            ctx[0] = static_cast<int32_t>(token);
            bool cut = false;
            for (size_t s = 1; s < ng; ++s) {
                const int64_t prev = cut ? -1 : static_cast<int64_t>(ple_ring[n_prev - s]);
                cut = cut || prev < 0 || prev == ple_eos;
                ctx[s] = cut ? ple_eos : static_cast<int32_t>(prev);
            }
            int32_t * idx = all_idx.data() + t * nh;
            for (size_t len = 2; len <= ng; ++len) {
                uint64_t mixed = static_cast<uint64_t>(static_cast<uint32_t>(ctx[0])) *
                                 static_cast<uint64_t>(ple_mult[0]);
                for (size_t j = 1; j < len; ++j)
                    mixed ^= static_cast<uint64_t>(static_cast<uint32_t>(ctx[j])) *
                             static_cast<uint64_t>(ple_mult[j]);
                const size_t base = (len - 2) * per_gram;
                for (size_t g = 0; g < per_gram; ++g) {
                    const size_t h = base + g;
                    idx[h] = static_cast<int32_t>(
                        static_cast<uint64_t>(mixed) % static_cast<uint64_t>(ple_vocab[h]) +
                        static_cast<uint64_t>(ple_off[h]));
                }
            }
            for (size_t i = 0; i + 1 < ple_ring.size(); ++i) ple_ring[i] = ple_ring[i + 1];
            ple_ring.back() = token;
        }
        const size_t row_bytes =
            (ple_head_dim / ggml_type_block_size(t_ple_tok_embd)) *
            ggml_type_size(t_ple_tok_embd);
        const uint8_t * base_p = static_cast<const uint8_t *>(ple_tok_embd);
        const unsigned nw = std::max(1u, pool.size());
        // Random row touches in the 21.8 GB read-only mmap were slow without
        // prefetch (parallel dequant alone gave only 1.15x). Measured effect of
        // this sequence: prefetch ranges, parallel dequant, then suppress pool
        // spin so hipMemcpy is not starved on a core-pinned process. The page
        // fault mechanism itself was not profiled.
#ifdef _WIN32
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve(n * nh);
        for (size_t t = 0; t < n; ++t) {
            const int32_t * idx = all_idx.data() + t * nh;
            for (size_t h = 0; h < nh; ++h) {
                ranges.push_back({const_cast<uint8_t *>(base_p + static_cast<size_t>(idx[h]) * row_bytes),
                                  static_cast<SIZE_T>(row_bytes)});
            }
        }
        if (!ranges.empty()) {
            if (!PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0)) {
                // Prefetch is best-effort; demand paging still produces the same rows.
            }
        }
#endif
        pool.set_spin_us(1);
        pool.run([&](unsigned wid) {
            const size_t start = n * wid / nw;
            const size_t end = n * (wid + 1) / nw;
            for (size_t t = start; t < end; ++t) {
                const int32_t * idx = all_idx.data() + t * nh;
                float * dst = out.data() + t * embw;
                for (size_t h = 0; h < nh; ++h) {
                    dequantize_row(t_ple_tok_embd,
                                   base_p + static_cast<size_t>(idx[h]) * row_bytes,
                                   dst + h * ple_head_dim, ple_head_dim);
                }
            }
        });
        pool.set_spin_us(cfg.spin_us);
    }

    // Elementwise PLE tail: key/value match against the HC streams, sigmoid
    // gate, dilated causal conv, add into hc_x. key_out is normalised in place.
    void ple_apply(size_t li, const Layer & L, float * key_out, const float * val_out) {
        const size_t hc_dim = kata::HC_STREAMS * n_embd;
        for (int h = 0; h < kata::HC_STREAMS; ++h) {
            rms_norm(1, n_embd, key_out + (size_t)h * n_embd,
                     key_out + (size_t)h * n_embd,
                     static_cast<const float *>(L.ple_norm_key) + (size_t)h * n_embd, eps);
            rms_norm(1, n_embd, ple_norm_buf.data() + (size_t)h * n_embd,
                     hc_x.data() + (size_t)h * n_embd,
                     static_cast<const float *>(L.ple_norm_query) + (size_t)h * n_embd, eps);
        }
        float sdot[kata::HC_STREAMS];
        for (int h = 0; h < kata::HC_STREAMS; ++h) {
            float s = 0.0f;
            for (size_t d = 0; d < n_embd; ++d)
                s += key_out[(size_t)h * n_embd + d] * ple_norm_buf[(size_t)h * n_embd + d];
            s /= std::sqrt((float)n_embd);
            const float mag = std::sqrt(std::max(std::abs(s), 1e-6f));
            sdot[h] = 1.0f / (1.0f + std::exp(-(s > 0 ? mag : -mag)));
            for (size_t d = 0; d < n_embd; ++d)
                ple_gated[(size_t)h * n_embd + d] = val_out[d] * sdot[h];
        }
        for (int h = 0; h < kata::HC_STREAMS; ++h)
            rms_norm(1, n_embd, ple_norm_buf.data() + (size_t)h * n_embd,
                     ple_gated.data() + (size_t)h * n_embd,
                     static_cast<const float *>(L.ple_norm_conv) + (size_t)h * n_embd, eps);

        // Dilated causal conv, kernel 4, dilation = ngram_size, per channel.
        // out[c] = sum_k w[c*4+k] * x[c, t-(3-k)*dil]; offsets >= 1 read the
        // per-layer history, offset 0 is the fresh row.
        // ple_conv1d.weight is BF16 in the shipped Qwen4-35B-A3B GGUFs, F16 in
        // older exports and F32 in unit tests.
        float * hist = ple_hist.data() + li * (3 * ple_ngram * hc_dim);
        const size_t hist_len = 3 * ple_ngram;
        const float * cw_f32 = (L.t_ple_conv1d == 0) ? static_cast<const float *>(L.ple_conv1d) : nullptr;
        const uint16_t * cw_f16 = (L.t_ple_conv1d == 1) ? static_cast<const uint16_t *>(L.ple_conv1d) : nullptr;
        const uint16_t * cw_bf16 = (L.t_ple_conv1d == 30) ? static_cast<const uint16_t *>(L.ple_conv1d) : nullptr;
        if (!cw_f32 && !cw_f16 && !cw_bf16)
            throw std::runtime_error("kata: unsupported ple_conv1d weight type " +
                                     std::to_string(L.t_ple_conv1d));
        for (size_t c = 0; c < hc_dim; ++c) {
            float acc = 0.0f;
            for (size_t k = 0; k < 4; ++k) {
                const long back = (long)(3 - k) * ple_ngram;
                const float xv = (back == 0) ? ple_norm_buf[c] : hist[c * hist_len + (hist_len - back)];
                float wv;
                if (cw_f32) wv = cw_f32[c * 4 + k];
                else if (cw_f16) wv = f16_to_f32(cw_f16[c * 4 + k]);
                else {
                    const uint32_t bits = static_cast<uint32_t>(cw_bf16[c * 4 + k]) << 16;
                    std::memcpy(&wv, &bits, sizeof(wv));
                }
                acc += wv * xv;
            }
            ple_conv_out[c] = acc / (1.0f + std::exp(-acc));
            std::memmove(hist + c * hist_len, hist + c * hist_len + 1, (hist_len - 1) * sizeof(float));
            hist[c * hist_len + hist_len - 1] = ple_norm_buf[c];
        }
        for (int h = 0; h < kata::HC_STREAMS; ++h)
            for (size_t d = 0; d < n_embd; ++d)
                hc_x[(size_t)h * n_embd + d] += ple_gated[(size_t)h * n_embd + d] + ple_conv_out[(size_t)h * n_embd + d];
    }

    // Batched key/value projections for a prefill chunk (pple_emb rows already gathered).
    void ple_chunk_mm(size_t li, const Layer & L, size_t m) {
        const size_t hc_dim = kata::HC_STREAMS * n_embd;
        const size_t embw = ple_head_dim * ple_n_heads;
        const Backend * gpu = gpu_backend();
        if (m > 1 && gpu && gpu_pple_emb.valid() && gpu_ple_key[li].valid()) {
            gpu->gemm_typed_f32(ple_t_key[li], {m, hc_dim, embw,
                static_cast<float *>(gpu_pple_key.data()), gpu_ple_key[li].data(),
                gpu_pple_emb.data(), nullptr});
            gpu->gemm_typed_f32(ple_t_value[li], {m, n_embd, embw,
                static_cast<float *>(gpu_pple_val.data()), gpu_ple_value[li].data(),
                gpu_pple_emb.data(), nullptr});
            gpu->synchronize();
            gpu_pple_key.download(pple_key.data(), m * hc_dim * sizeof(float));
            gpu_pple_val.download(pple_val.data(), m * n_embd * sizeof(float));
            gpu->synchronize();
        } else {
            for (size_t t = 0; t < m; ++t) {
                mmx(L.t_ple_key, hc_dim, embw, pple_key.data() + t * hc_dim, L.ple_key,
                    pple_emb.data() + t * embw);
                mmx(L.t_ple_value, n_embd, embw, pple_val.data() + t * n_embd, L.ple_value,
                    pple_emb.data() + t * embw);
            }
        }
    }

    bool ple_tail_ready(size_t li) const {
        return li < gpu_ple_conv1d.size() && gpu_ple_conv1d[li].valid() &&
               gpu_ple_key[li].valid() && gpu_ple_hist.valid() && gpu_ple_x1.valid();
    }

    kata::PleTailArgs ple_tail_args(size_t li, float * hc_x_g, const float * key_g,
                                    const float * val_g, float * xout_g, float * gate_g,
                                    size_t m) const {
        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        kata::PleTailArgs a{};
        a.hc_x = hc_x_g;
        a.key = key_g;
        a.val = val_g;
        a.xout = xout_g;
        a.gate = gate_g;
        a.hist = static_cast<float *>(gpu_ple_hist.data()) +
                 li * (3 * ple_ngram) * hc_dim;
        a.norm_key = static_cast<const float *>(gpu_ple_norm_key[li].data());
        a.norm_query = static_cast<const float *>(gpu_ple_norm_query[li].data());
        a.norm_conv = static_cast<const float *>(gpu_ple_norm_conv[li].data());
        a.conv1d_bf16 = static_cast<const uint16_t *>(gpu_ple_conv1d[li].data());
        a.m = m;
        a.n_embd = n_embd;
        a.n_streams = kata::HC_STREAMS;
        a.ngram = ple_ngram;
        a.eps = eps;
        return a;
    }

    void ple_step(size_t li, const Layer & L, size_t pos, uint32_t token, bool use_gpu = false) {
        (void)pos;
        ple_gather(token);
        const size_t hc_dim = kata::HC_STREAMS * n_embd;
        const size_t embw = ple_head_dim * ple_n_heads;
        const Backend * gpu = gpu_backend();
        if (use_gpu && gpu && !gpu_ple_key.empty() && gpu_ple_key[li].valid()) {
            gpu_ple_emb.upload(ple_emb.data(), embw * sizeof(float));
            gpu->gemv_typed(ple_t_key[li], {hc_dim, embw, static_cast<float *>(gpu_ple_key_out.data()),
                                            gpu_ple_key[li].data(), gpu_ple_emb.data()});
            gpu->gemv_typed(ple_t_value[li], {n_embd, embw, static_cast<float *>(gpu_ple_val_out.data()),
                                              gpu_ple_value[li].data(), gpu_ple_emb.data()});
            gpu->synchronize();
            gpu_ple_key_out.download(ple_key_out.data(), hc_dim * sizeof(float));
            gpu_ple_val_out.download(ple_val_out.data(), n_embd * sizeof(float));
            gpu->synchronize();
        } else {
            mmx(L.t_ple_key, hc_dim, embw, ple_key_out.data(), L.ple_key, ple_emb.data());
            mmx(L.t_ple_value, n_embd, embw, ple_val_out.data(), L.ple_value, ple_emb.data());
        }
        ple_apply(li, L, ple_key_out.data(), ple_val_out.data());
    }

    // One decode token through the qwen4exp CPU graph.
    const float * forward_q4(uint32_t token, ModelState & st) {
        qsa_invalidate();
        if (st.pos >= n_ctx) throw std::runtime_error("kata: context full");
        const size_t pos = st.pos;
        // One record slot per MoE layer, appended as a zero row per step so a
        // partially-built step can still be identified and dropped (as in the
        // generic forward). The qwen4exp router used to skip this, so
        // RoutingRecordHasOneSlotPerMoEExpertSelection saw an empty record.
        if (rec_armed) {
            rec_moe_index = 0;
            rec.resize(rec.size() + n_moe_layer * n_expert_used, 0xffffffffu);
        }
        embed(token);
        for (int h = 0; h < kata::HC_STREAMS; ++h)
            std::memcpy(hc_x.data() + (size_t)h * n_embd, x.data(), n_embd * sizeof(float));
        // EXP-0107 §7: the same stage names as forward_q4_gpu, so the two
        // graphs can be diffed file-for-file with scripts/diff_dump.py.
        const bool q4dbg = !dump_dir.empty() && pos == dump_pos;
        const size_t hc_dim_d = (size_t)kata::HC_STREAMS * n_embd;
        auto qdump = [&](const std::string & tag, const float * v, size_t n) {
            if (q4dbg) dump(tag.c_str(), v, n);
        };
        qdump("q4emb", x.data(), n_embd);
        qdump("q4hcx0", hc_x.data(), hc_dim_d);
        for (size_t il = 0; il < n_layer; ++il) {
            const Layer & L = layers[il];
            // PLE injects right before its designated layer (blk.1 in Qwen4-35B-A3B).
            for (size_t li = 0; li < n_ple_layers; ++li) {
                if ((size_t)ple_layers[li] == il) ple_step(li, L, pos, token);
            }
            hc_mix(hc_x.data(), static_cast<const float *>(L.hc_attn_norm),
                   L.hc_attn_down, L.t_hc_attn_down, L.hc_attn_up, L.t_hc_attn_up,
                   hc_mixed.data(), hc_inj_a.data());
            qdump("q4mixa" + std::to_string(il), hc_mixed.data(), n_embd);
            if (L.attn) attn4exp(il, L, hc_mixed, pos);
            else gdn4exp(il, L, hc_mixed);
            qdump("q4blka" + std::to_string(il), attn_out.data(), n_embd);
            hc_combine(hc_x.data(), hc_inj_a.data(), attn_out.data());
            qdump("q4hca" + std::to_string(il), hc_x.data(), hc_dim_d);
            hc_mix(hc_x.data(), static_cast<const float *>(L.hc_ffn_norm),
                   L.hc_ffn_down, L.t_hc_ffn_down, L.hc_ffn_up, L.t_hc_ffn_up,
                   hc_mixed.data(), hc_inj_f.data());
            qdump("q4mixf" + std::to_string(il), hc_mixed.data(), n_embd);
            if (L.moe) moe_ffn_q4(il, L, hc_mixed, ffn_down);
            else throw std::runtime_error("kata: qwen4exp dense ffn layer not supported");
            qdump("q4blkf" + std::to_string(il), ffn_down.data(), n_embd);
            hc_combine(hc_x.data(), hc_inj_f.data(), ffn_down.data());
            qdump("q4hcf" + std::to_string(il), hc_x.data(), hc_dim_d);
        }
        hc_mix(hc_x.data(), static_cast<const float *>(hc_out_norm),
               hc_out_down, t_hc_out_down, hc_out_up, t_hc_out_up,
               hc_mixed.data(), nullptr);
        qdump("q4final", hc_mixed.data(), n_embd);
        mmx(t_out_w, n_vocab, n_embd, logits.data(), out_w, hc_mixed.data());
        qdump("q4logits", logits.data(), n_vocab);
        st.pos = pos + 1;
        return logits.data();
    }

    // ---- prefill helpers -------------------------------------------------

    // One quantised matmul over m token rows. mi is the block index of a row.
    size_t nmac = 0;
    void mmn(uint32_t type, size_t rows, size_t cols, float * out, size_t ldc,
             const void * w, const block_q8_K * a, size_t m) {
        switch (type) {
            case 12: gemm_q4_K_q8_K_mt(m, rows, cols, out, ldc,
                                       static_cast<const block_q4_K *>(w), a, pool); break;
            case 14: gemm_q6_K_q8_K_mt(m, rows, cols, out, ldc,
                                       static_cast<const block_q6_K *>(w), a, pool); break;
            // Every other ggml type goes through the generic typed GEMV, one
            // row at a time. IQ2_S in a dense Qwen3.8 file and Q8_0/Q5_K on
            // qwen4exp's shared expert used to throw here, which made prefill
            // die on models whose decode path already worked.
            //
            // The activation arrives as q8_K (that is what the GEMMs above
            // consume), so each row is dequantised back to float for the typed
            // path. q8_K -> float is d * qs, the exact inverse of the
            // quantiser, and the rounding it bakes in is the same rounding the
            // q4_K/q6_K GEMMs already do. ponytail: one GEMV per row, so the
            // non-K-quant types cost maybe 2-3x the per-token GEMM time; a
            // batched path per type is the upgrade once prefill on a model
            // like Qwen3.8 is the bottleneck.
            default: {
                std::vector<float> xf(cols);
                for (size_t i = 0; i < m; ++i) {
                    const block_q8_K * row = a + i * (cols / QK_K);
                    for (size_t j = 0; j < cols; ++j)
                        xf[j] = row[j / QK_K].d * (float)row[j / QK_K].qs[j % QK_K];
                    gemv_typed_mt(type, rows, cols, out + i * ldc, w,
                                  xf.data(), nullptr, pool);
                }
                break;
            }
        }
    }

    // Quantises m contiguous activation rows of `cols` floats each.
    void q8_rows(const float * a, size_t m, size_t cols, block_q8_K * dst) {
        const size_t nb = cols / QK_K;
        for (size_t i = 0; i < m; ++i) quantize_row_q8_K(a + i * cols, dst + i * nb, cols);
    }

    // Same, but the source rows are gathered from a separate token buffer. Fusing
    // the gather into the quantiser removes one full copy of every expert input:
    // at 544 tokens x 38 layers x 4 experts that was 660 MB of memcpy.
    void q8_rows_gather(const float * a, const uint32_t * rows, size_t m, size_t cols,
                        block_q8_K * dst) {
        const size_t nb = cols / QK_K;
        for (size_t i = 0; i < m; ++i) quantize_row_q8_K(a + rows[i] * cols, dst + i * nb, cols);
    }

    // The expert bucket's glue (gather, SiLU, re-quantise) was single-threaded
    // and cost 1.03 s of a 3.18 s prefill: 64 buckets per layer, 38 layers, and
    // ~425 us of serial work each against ~0 GEMM time saved by shrinking the
    // batch. These three walk whole rows, so the split is by row and exact.
    unsigned band(size_t n, size_t per) const { return (unsigned)((n + per - 1) / per); }

    void q8_rows_gather_mt(const float * a, const uint32_t * rows, size_t m, size_t cols,
                           block_q8_K * dst) {
        const size_t nb = cols / QK_K;
        const unsigned nw = std::min<unsigned>(pool.size(), band(m, 4));
        if (nw <= 1) { q8_rows_gather(a, rows, m, cols, dst); return; }
        const size_t per = (m + nw - 1) / nw;
        pool.run([&](unsigned w) {
            const size_t lo = std::min(m, w * per), hi = std::min(m, lo + per);
            for (size_t i = lo; i < hi; ++i)
                quantize_row_q8_K(a + rows[i] * cols, dst + i * nb, cols);
        });
    }

    void q8_rows_mt(const float * a, size_t m, size_t cols, block_q8_K * dst) {
        const size_t nb = cols / QK_K;
        const unsigned nw = std::min<unsigned>(pool.size(), band(m, 4));
        if (nw <= 1) { q8_rows(a, m, cols, dst); return; }
        const size_t per = (m + nw - 1) / nw;
        pool.run([&](unsigned w) {
            const size_t lo = std::min(m, w * per), hi = std::min(m, lo + per);
            for (size_t i = lo; i < hi; ++i)
                quantize_row_q8_K(a + i * cols, dst + i * nb, cols);
        });
    }

    void silu_mul_mt(float * g, const float * u, size_t n) {
        const unsigned nw = std::min<unsigned>(pool.size(), band(n, 2048));
        if (nw <= 1) { silu_mul(g, u, n); return; }
        const size_t per = (n + nw - 1) / nw;
        pool.run([&](unsigned w) {
            const size_t lo = std::min(n, w * per), hi = std::min(n, lo + per);
            silu_mul(g + lo, u + lo, hi - lo);
        });
    }

    // dst[rows[i]] += w[i] * src[i]. Scalar before: 2048 float ops per expert
    // pair, 82k pairs on a 544-token prompt, entirely single-threaded.
#if defined(__x86_64__) || defined(__i386__)
    __attribute__((target("avx2,fma")))
#endif
    void scatter_add(const float * src, const uint32_t * rows, const float * w, size_t m,
                     size_t cols, float * dst) {
        for (size_t i = 0; i < m; ++i) {
            const float * s = src + i * cols;
            float * d = dst + rows[i] * cols;
#if defined(__x86_64__) || defined(__i386__)
            const __m256 wv = _mm256_set1_ps(w[i]);
            size_t j = 0;
            for (; j + 8 <= cols; j += 8)
                _mm256_storeu_ps(d + j, _mm256_fmadd_ps(wv, _mm256_loadu_ps(s + j),
                                                        _mm256_loadu_ps(d + j)));
#else
            size_t j = 0;
#endif
            for (; j < cols; ++j) d[j] += w[i] * s[j];
        }
    }

    void embed_rows(const uint32_t * tokens, size_t m) {
        for (size_t i = 0; i < m; ++i) {
            if (tokens[i] >= n_vocab)
                throw std::runtime_error("kata: token id out of vocabulary range: " + std::to_string(tokens[i]));
        }
        const uint8_t * base = static_cast<const uint8_t *>(tok_embd);
        const size_t row_bytes = (n_embd / ggml_type_block_size(t_tok_embd)) * ggml_type_size(t_tok_embd);
        if (m <= 4 || pool.size() <= 1) {
            for (size_t i = 0; i < m; ++i)
                dequantize_row(t_tok_embd, base + tokens[i] * row_bytes, px.data() + i * n_embd, n_embd);
        } else {
            const unsigned nw = std::min<unsigned>(pool.size(), m);
            const size_t per = (m + nw - 1) / nw;
            pool.run([&](unsigned w) {
                const size_t lo = std::min(m, w * per), hi = std::min(m, lo + per);
                for (size_t i = lo; i < hi; ++i)
                    dequantize_row(t_tok_embd, base + tokens[i] * row_bytes,
                                   px.data() + i * n_embd, n_embd);
            });
        }
    }

    // shortconv over a whole chunk. One row was the encode path; here every row
    // has its own 2-token history, and the recurrence within the chunk is the
    // bx lives in one buffer in front of the history: [d_conv history rows][m chunk rows].
    // Row i of the chunk is then row d_conv+i, its two inputs are the rows before it,
    // and the carry-over is a memcpy of the tail. The old form shifted the history
    // by hand inside the row loop, which serialised the layer and read out of
    // bounds whenever a chunk was shorter than d_conv.

    void shortconv_rows(size_t il, const Layer & L, size_t m) {
        const size_t nc3 = 3 * n_embd;
        const size_t nc = n_embd;
        const size_t d_conv = l_cache - 1;

        q8_rows_mt(pnorm.data(), m, n_embd, paq.data());
        const auto c1 = std::chrono::steady_clock::now();
        mmn(L.t_in, nc3, n_embd, pbcx.data(), nc3, L.in_proj, paq.data(), m);
        const auto c2 = std::chrono::steady_clock::now();
        if (prof) { t_in_proj += std::chrono::duration<double, std::milli>(c2 - c1).count(); }

        float * seq = pbx.data();
        float * hist = conv_state.data() + il * d_conv * nc;
        std::memcpy(seq, hist, d_conv * nc * sizeof(float));
        float * bx = seq + d_conv * nc;
        shortconv_bx(pbcx.data(), bx, m, nc);
        // Keep the whole bx sequence of this chunk: the shortconv state at row i
        // of the chunk is seq[i+1 .. i+d_conv], so a truncate to any position
        // inside the chunk is a memcpy instead of a replay. Without it a
        // speculative rollback would have to re-run L tokens at 22 ms each.
        //
        // After the history copy, not before: seq's first d_conv rows held the
        // previous layer's leftovers, so snapshotting earlier saved garbage as
        // "history before pos0" and a rollback to the chunk start restored it
        // (measured max|diff| 12.4 on the replayed token). seq now holds
        // [history][chunk bx], which is exactly what conv_seq claims to be.
        std::memcpy(conv_seq.data() + il * (ubatch + d_conv) * nc, seq,
                    (m + d_conv) * nc * sizeof(float));
        shortconv_conv(bx, pbcx.data(), m, nc, l_cache,
                       static_cast<const float *>(L.conv), pconv_out.data());
        const auto c3 = std::chrono::steady_clock::now();
        if (prof) { t_conv_core += std::chrono::duration<double, std::milli>(c3 - c2).count(); }
        // Tail of this chunk becomes the history for the next one.
        std::memcpy(hist, seq + m * nc, d_conv * nc * sizeof(float));

        q8_rows_mt(pconv_out.data(), m, n_embd, paq.data());
        const auto c4 = std::chrono::steady_clock::now();
        mmn(L.t_out, n_embd, n_embd, pattn.data(), n_embd, L.out_proj, paq.data(), m);
        if (prof) { t_out_proj += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c4).count(); }
    }

    void attention_rows(size_t il, const Layer & L, size_t m, size_t pos0) {
        const size_t qw = n_head * head_dim;
        const size_t kvw = n_head_kv * head_dim;
        const auto at0 = std::chrono::steady_clock::now();
        q8_rows_mt(pnorm.data(), m, n_embd, paq.data());
        mmn(L.tq, qw, n_embd, pq.data(), qw, L.wq, paq.data(), m);
        mmn(L.tk, kvw, n_embd, pk.data(), kvw, L.wk, paq.data(), m);
        mmn(L.tv, kvw, n_embd, pv.data(), kvw, L.wv, paq.data(), m);

        if (prof) {
            a_qkv += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - at0).count();
        }
        const auto at1 = std::chrono::steady_clock::now();
        // Per-head norm happens before RoPE, at row granularity, so it is one
        // call over m*n_head rows.
        rms_norm(m * n_head, head_dim, pq.data(), pq.data(), static_cast<const float *>(L.q_norm), eps);
        rms_norm(m * n_head_kv, head_dim, pk.data(), pk.data(), static_cast<const float *>(L.k_norm), eps);
        float * kbase = k_cache.data() + il * n_ctx * kvw;
        float * vbase = v_cache.data() + il * n_ctx * kvw;
        // cos/sin depend only on (pos, head_dim, rope_base), so build them once
        // for all m positions instead of recomputing 64 std::sin/std::cos per
        // row per layer, and rotate rows in parallel. This stage was 614 ms of
        // a 16k prefill almost entirely because it was serial and re-derived
        // the same tables in every one of the 10 attention layers.
        const size_t half = head_dim / 2;
        rope_cos.resize(m * half);
        rope_sin.resize(m * half);
        rope_table_range(head_dim, pos0, m, rope_base, rope_cos.data(), rope_sin.data());
        const unsigned nw = std::min<unsigned>(pool.size(), band(m, 64));
        auto prep_rows = [&](size_t lo, size_t hi) {
            for (size_t i = lo; i < hi; ++i) {
                rope_tab(n_head, head_dim, pq.data() + i * qw, rope_cos.data() + i * half,
                         rope_sin.data() + i * half, false);
                rope_tab(n_head_kv, head_dim, pk.data() + i * kvw, rope_cos.data() + i * half,
                         rope_sin.data() + i * half, false);
                write_kv_head_major(kbase, vbase, pos0 + i, n_ctx, n_head_kv, head_dim,
                                    pk.data() + i * kvw, pv.data() + i * kvw);
            }
        };
        if (nw <= 1) {
            prep_rows(0, m);
        } else {
            pool.run([&](unsigned w) {
                if (w >= nw) return;
                prep_rows(m * w / nw, m * (w + 1) / nw);
            });
        }
        if (prof) {
            a_prep += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - at1).count();
        }
        const auto at2 = std::chrono::steady_clock::now();
        attention_prefill_mt(pq.data(), m, kbase, vbase, pos0, n_head, n_head_kv,
                          head_dim, 1.0f / std::sqrt(static_cast<float>(head_dim)),
                          pattn.data(), pool, head_dim, n_ctx * head_dim);
        if (prof) {
            a_core_t += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - at2).count();
        }
        const auto at3 = std::chrono::steady_clock::now();
        q8_rows_mt(pattn.data(), m, qw, paq.data());
        mmn(L.to, n_embd, qw, pattn.data(), n_embd, L.wo, paq.data(), m);
        if (prof) {
            a_out += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - at3).count();
        }
    }

    void dense_ffn_rows(size_t /*il*/, const Layer & L, size_t m) {
        q8_rows_mt(pnorm.data(), m, n_embd, paq.data());
        mmn(L.tg, n_ff, n_embd, pffn.data(), n_ff, L.gate, paq.data(), m);
        mmn(L.tu, n_ff, n_embd, pffn2.data(), n_ff, L.up, paq.data(), m);
        silu_mul(pffn.data(), pffn2.data(), m * n_ff);
        q8_rows_mt(pffn.data(), m, n_ff, paq.data());
        mmn(L.td, n_embd, n_ff, pffn_out.data(), n_embd, L.down, paq.data(), m);
    }

    // MoE over m rows. Every (token, expert) pair becomes one row of a gathered
    // matrix, pairs are grouped by expert so each expert's three matrices are
    // touched once per chunk, and the results scatter back with the router
    // weight. This is the shape that makes prefill worth doing: at m=1 the same
    // expert is loaded 4 times per token, here it is loaded once for all the
    // tokens that picked it.
    void moe_ffn_rows(size_t il, const Layer & L, size_t m,
                      const GpuLayer * hybrid = nullptr, bool logits_ready = false) {
        const float * bias = static_cast<const float *>(L.exp_probs_b);
        float * probs = mprobs.data();
        using mclk = std::chrono::steady_clock;
        const auto m0 = mclk::now();
        if (!logits_ready) {
            gemm_f32_mt(m, n_expert, n_embd, probs, n_expert,
                        static_cast<const float *>(L.gate_inp), pnorm.data(), pool);
        }
        if (sigmoid_gate) {
            for (size_t i = 0; i < m * n_expert; ++i) probs[i] = 1.0f / (1.0f + std::exp(-probs[i]));
        } else if (is_qwen4exp) {
            for (size_t t = 0; t < m; ++t) {
                float * p = probs + t * n_expert;
                const float mx = *std::max_element(p, p + n_expert);
                float sum = 0.0f;
                for (size_t e = 0; e < n_expert; ++e) { p[e] = std::exp(p[e] - mx); sum += p[e]; }
                for (size_t e = 0; e < n_expert; ++e) p[e] /= sum;
            }
        }

        std::fill(m_counts.begin(), m_counts.end(), 0);
        TokenChoice * choices = mchoices.data();
        for (size_t t = 0; t < m; ++t) {
            const float * p = probs + t * n_expert;
            auto * sel = msel.data();
            for (size_t e = 0; e < n_expert; ++e) sel[e] = { p[e] + (bias ? bias[e] : 0.0f), static_cast<uint32_t>(e) };
            std::partial_sort(sel, sel + n_expert_used, sel + n_expert,
                              [](const auto & a, const auto & b) { return a.first > b.first; });
            float wsum = 0.0f;
            for (size_t i = 0; i < n_expert_used; ++i) wsum += p[sel[i].second];
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
            for (size_t i = 0; i < n_expert_used; ++i) {
                const uint32_t e = sel[i].second;
                choices[t * n_expert_used + i] = { e, p[e] / wsum };
                if (!hybrid || !hybrid->exp_on_gpu[e]) m_counts[e]++;
            }
            if (router_log) {
                std::fprintf(stderr, "router serial il=%zu [", il);
                for (size_t i = 0; i < n_expert_used; ++i) std::fprintf(stderr, " %u", sel[i].second);
                std::fprintf(stderr, " ]\n");
            }
        }

        if (!heat.empty()) {
            uint64_t * hrow = heat.data() + il * n_expert;
            for (size_t e = 0; e < n_expert; ++e) hrow[e] += m_counts[e];
        }
        const auto m1 = mclk::now();
        // Prefix sums for linear counting sort (zero comparison overhead)
        uint32_t total = 0;
        for (size_t e = 0; e < n_expert; ++e) {
            m_offsets[e] = total;
            total += m_counts[e];
        }
        std::memcpy(m_head.data(), m_offsets.data(), n_expert * sizeof(uint32_t));

        ExpertPair * pairs = mpairs.data();
        for (size_t t = 0; t < m; ++t) {
            for (size_t i = 0; i < n_expert_used; ++i) {
                const auto & choice = choices[t * n_expert_used + i];
                if (hybrid && hybrid->exp_on_gpu[choice.expert]) continue;
                pairs[m_head[choice.expert]++] = { choice.expert, static_cast<uint32_t>(t), choice.weight };
            }
        }

        const auto m2 = mclk::now();
        block_q8_K * aq_g = maq_g.data();
        block_q8_K * aq_d = maq_d.data();
        float * gout = mgout.data();
        float * uout = muout.data();
        float * dout = mdout.data();
        uint32_t * ptok = mptok.data();
        float * pw = mpw.data();
        std::fill(pexpacc.begin(), pexpacc.begin() + m * n_embd, 0.0f);

        const size_t sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ge);
        const size_t sb_u = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ue);
        const size_t sb_d = n_embd * n_ff_exp / QK_K * ggml_type_size(L.t_de);
        const uint8_t * bg = static_cast<const uint8_t *>(L.gate_exps);
        const uint8_t * bu = static_cast<const uint8_t *>(L.up_exps);
        const uint8_t * bd = static_cast<const uint8_t *>(L.down_exps);

        for (size_t e = 0; e < n_expert; ++e) {
            const size_t c = m_counts[e];
            if (c == 0) continue;
            const size_t first = m_offsets[e];

            const auto e0 = mclk::now();
            for (size_t i = 0; i < c; ++i) ptok[i] = pairs[first + i].token;
            q8_rows_gather_mt(pnorm.data(), ptok, c, n_embd, aq_g);
            const auto e1 = mclk::now();
            moe_q8 += std::chrono::duration<double, std::milli>(e1 - e0).count();
            if (L.t_ge == 12 && L.t_ue == 12) {
                // gate and up share aq_g: one pack, one fan-out.
                gemm_q4_K_q8_K_mt2(c, n_ff_exp, n_ff_exp, n_embd, gout, n_ff_exp,
                                   reinterpret_cast<const block_q4_K *>(bg + e * sb_g),
                                   uout, n_ff_exp,
                                   reinterpret_cast<const block_q4_K *>(bu + e * sb_u),
                                   aq_g, pool);
            } else {
                mmn(L.t_ge, n_ff_exp, n_embd, gout, n_ff_exp, bg + e * sb_g, aq_g, c);
                mmn(L.t_ue, n_ff_exp, n_embd, uout, n_ff_exp, bu + e * sb_u, aq_g, c);
            }
            const auto e2 = mclk::now();
            moe_gemm += std::chrono::duration<double, std::milli>(e2 - e1).count();
            silu_mul_mt(gout, uout, c * n_ff_exp);
            q8_rows_mt(gout, c, n_ff_exp, aq_d);
            const auto e3 = mclk::now();
            moe_silu += std::chrono::duration<double, std::milli>(e3 - e2).count();
            mmn(L.t_de, n_embd, n_ff_exp, dout, n_embd, bd + e * sb_d, aq_d, c);
            const auto e4 = mclk::now();
            moe_down += std::chrono::duration<double, std::milli>(e4 - e3).count();
            for (size_t i = 0; i < c; ++i) pw[i] = pairs[first + i].weight;
            scatter_add(dout, ptok, pw, c, n_embd, pexpacc.data());
            moe_scat += std::chrono::duration<double, std::milli>(mclk::now() - e4).count();
            ++moe_buckets;
            moe_pairs += c;
        }
        if (prof) {
            moe_router += std::chrono::duration<double, std::milli>(m1 - m0).count();
            moe_pack += std::chrono::duration<double, std::milli>(m2 - m1).count();
        }
        // pexpacc is the accumulator, so the copy into pffn_out is the only
        // hand-off the caller needs; it is 4.5 MB per layer at ubatch 544.
        std::memcpy(pffn_out.data(), pexpacc.data(), m * n_embd * sizeof(float));
    }

    // Non-null only while prefill_logits runs: the same chunk loop then projects
    // every row instead of just the last one.
    float * all_logits_out = nullptr;
    uint32_t * all_argmax_out = nullptr;

    const float * prefill_gpu(const uint32_t * tokens, size_t n, ModelState & st) {
        if (n == 0) throw std::runtime_error("kata: prefill requires at least 1 token");
        if (st.pos + n > n_ctx) throw std::runtime_error("kata: context full");
        const Backend * gpu = gpu_backend();
        if (!gpu) throw std::runtime_error("kata: GPU prefill requested without GPU backend");

        const size_t max_chunk = std::min<size_t>(std::max<size_t>(ubatch, 1), 512);
        ensure_gpu_prefill_buffers(max_chunk);

        auto * d_px = static_cast<float *>(gpu_px.data());
        auto * d_pnorm = static_cast<float *>(gpu_pnorm.data());
        auto * d_pq = static_cast<float *>(gpu_pq.data());
        auto * d_pk = static_cast<float *>(gpu_pk.data());
        auto * d_pv = static_cast<float *>(gpu_pv.data());
        auto * d_pattn = static_cast<float *>(gpu_pattn.data());
        auto * d_pbcx = static_cast<float *>(gpu_pbcx.data());
        auto * d_pspr = static_cast<float *>(gpu_pspr.data());
        auto * d_pg = static_cast<float *>(gpu_pffn_g.data());
        auto * d_pu = static_cast<float *>(gpu_pffn_u.data());
        auto * d_pout = static_cast<float *>(gpu_pffn_out.data());
        void * d_paq = gpu_paq.data();

        const size_t kv_stride = n_head_kv * head_dim;
        const size_t d_conv = l_cache - 1;
        size_t last_m = 0;
        double pt_attn = 0, pt_conv = 0, pt_route = 0, pt_moe_g = 0, pt_dense = 0, pt_lm = 0;
        auto pmark = [&](double & acc, std::chrono::steady_clock::time_point t0) {
            if (!prof) return;
            gpu->synchronize();
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        auto pnow = [&]() { return prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}; };

        for (size_t off = 0; off < n; off += max_chunk) {
            const size_t m = std::min(max_chunk, n - off);
            const size_t pos0 = st.pos;
            last_m = m;

            embed_rows(tokens + off, m);
            gpu_px.upload(px.data(), m * n_embd * sizeof(float));

            size_t attn_idx = 0;
            size_t gdn_idx = 0;
            const size_t hist_tok_stride = n_layer * d_conv * n_embd;
            float * d_hist_ring = ((all_logits_out || all_argmax_out) && gpu_conv_ring.valid())
                ? static_cast<float *>(gpu_conv_ring.data()) + off * hist_tok_stride
                : nullptr;
            auto is_q4k_q6k = [](uint32_t t) {
                return t == 12 || t == 14 || t == GGML_TYPE_GPU_Q4_K || t == GGML_TYPE_GPU_Q6_K;
            };
            auto gemm_auto = [&](uint32_t type, size_t rows, size_t cols,
                                 float * d_out, const void * d_w, const float * d_in) {
                if (m >= 16 || !is_q4k_q6k(type) || type == GGML_TYPE_GPU_Q4_K || type == GGML_TYPE_GPU_Q6_K) {
                    gpu_gemm_f32(*gpu, type, m, rows, cols, d_out, d_w, d_in, gpu_pw_f16.data());
                } else {
                    gpu->quantize_q8_K_rows(d_in, d_paq, m, cols);
                    gpu_gemm(*gpu, type, m, rows, cols, d_out, d_w, d_paq);
                }
            };
            for (size_t il = 0; il < n_layer; ++il) {
                const Layer & L = layers[il];
                const GpuLayer & gl = gpu_layers[il];

                gpu->rms_norm({d_px, static_cast<const float *>(gl.attn_norm.data()), d_pnorm, m, n_embd, eps});

                if (L.attn) {
                    const auto t0 = pnow();
                    const size_t qw = n_head * head_dim;
                    const size_t kw = kv_stride;
                    if (is_qwen35) {
                        gemm_auto(gl.tq, 2 * qw, n_embd, static_cast<float *>(gpu_pq_gate.data()), gl.wq.data(), d_pnorm);
                        gpu->split_q_gate_rows(static_cast<const float *>(gpu_pq_gate.data()), d_pq, d_pg, m, n_head, head_dim);
                        gemm_auto(gl.tk, kw, n_embd, d_pk, gl.wk.data(), d_pnorm);
                        gemm_auto(gl.tv, kw, n_embd, d_pv, gl.wv.data(), d_pnorm);
                        gpu->rms_norm_heads(d_pq, static_cast<const float *>(gl.q_norm.data()), d_pq, m * n_head, head_dim, eps);
                        gpu->rms_norm_heads(d_pk, static_cast<const float *>(gl.k_norm.data()), d_pk, m * n_head_kv, head_dim, eps);
                        gpu->rope_partial_neox(d_pq, m, n_head, head_dim, rotary_dim, pos0, rope_base);
                        gpu->rope_partial_neox(d_pk, m, n_head_kv, head_dim, rotary_dim, pos0, rope_base);
                    } else {
                        if (gl.wqkv.valid() && (m >= 16 || gl.tq == GGML_TYPE_GPU_Q4_K || gl.tq == GGML_TYPE_GPU_Q6_K)) {
                            gpu_gemm_f32(*gpu, gl.tq, m, qw + 2 * kw, n_embd, d_pg, gl.wqkv.data(), d_pnorm, gpu_pw_f16.data());
                            gpu->split_qkv_rows(d_pg, d_pq, d_pk, d_pv, m, qw, kw);
                        } else if (m >= 16 || (gl.tq != 12 && gl.tq != 14) || (gl.tk != 12 && gl.tk != 14) ||
                                   (gl.tv != 12 && gl.tv != 14)) {
                            gpu_gemm_f32(*gpu, gl.tq, m, qw, n_embd, d_pq, gl.wq.data(), d_pnorm, gpu_pw_f16.data());
                            gpu_gemm_f32(*gpu, gl.tk, m, kw, n_embd, d_pk, gl.wk.data(), d_pnorm, gpu_pw_f16.data());
                            gpu_gemm_f32(*gpu, gl.tv, m, kw, n_embd, d_pv, gl.wv.data(), d_pnorm, gpu_pw_f16.data());
                        } else {
                            gpu->quantize_q8_K_rows(d_pnorm, d_paq, m, n_embd);
                            gpu_gemm(*gpu, gl.tq, m, qw, n_embd, d_pq, gl.wq.data(), d_paq);
                            gpu_gemm(*gpu, gl.tk, m, kw, n_embd, d_pk, gl.wk.data(), d_paq);
                            gpu_gemm(*gpu, gl.tv, m, kw, n_embd, d_pv, gl.wv.data(), d_paq);
                        }
                        gpu->rms_norm({d_pq, static_cast<const float *>(gl.q_norm.data()), d_pq, m * n_head, head_dim, eps});
                        gpu->rms_norm({d_pk, static_cast<const float *>(gl.k_norm.data()), d_pk, m * n_head_kv, head_dim, eps});
                        gpu->rope_batch({d_pq, m, n_head, head_dim, pos0, rope_base, false,
                                         static_cast<const float *>(gpu_rope_cos.data()),
                                         static_cast<const float *>(gpu_rope_sin.data())});
                        gpu->rope_batch({d_pk, m, n_head_kv, head_dim, pos0, rope_base, false,
                                         static_cast<const float *>(gpu_rope_cos.data()),
                                         static_cast<const float *>(gpu_rope_sin.data())});
                    }

                    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                    if (placement.resolved.kv == Device::Gpu) {
                        const size_t kv_off = (cfg.gpu_kv_dtype == KvDtype::Int4)
                            ? (attn_idx * n_ctx * (kv_stride >> 1))
                            : (attn_idx * n_ctx * kv_stride * (cfg.gpu_kv_dtype == KvDtype::Int8 ? 1 : (cfg.gpu_kv_dtype == KvDtype::Fp16 ? 2 : 4)));
                        void * dk_cache = static_cast<uint8_t *>(gpu_k_cache.data()) + kv_off;
                        void * dv_cache = static_cast<uint8_t *>(gpu_v_cache.data()) + kv_off;
                        const bool has_scales = (cfg.gpu_kv_dtype == KvDtype::Int8 || cfg.gpu_kv_dtype == KvDtype::Int4);
                        void * dks = has_scales
                            ? static_cast<uint16_t *>(gpu_k_scales.data()) + attn_idx * n_ctx * (kv_stride / 32)
                            : nullptr;
                        void * dvs = has_scales
                            ? static_cast<uint16_t *>(gpu_v_scales.data()) + attn_idx * n_ctx * (kv_stride / 32)
                            : nullptr;
                        gpu->write_kv_batch({dk_cache, dv_cache, pos0, m, n_ctx, n_head_kv, head_dim,
                                             d_pk, d_pv, cfg.gpu_kv_dtype, dks, dvs});
                        gpu->attn_prefill({d_pq, dk_cache, dv_cache, pos0, m, n_ctx, n_head, n_head_kv,
                                           head_dim, scale, d_pattn, cfg.gpu_kv_dtype, dks, dvs});
                    } else {
                        gpu_pq.download(pq.data(), m * qw * sizeof(float));
                        gpu_pk.download(pk.data(), m * kw * sizeof(float));
                        gpu_pv.download(pv.data(), m * kw * sizeof(float));
                        float * kbase = k_cache.data() + il * n_ctx * kv_stride;
                        float * vbase = v_cache.data() + il * n_ctx * kv_stride;
                        for (size_t r = 0; r < m; ++r) {
                            write_kv_head_major(kbase, vbase, pos0 + r, n_ctx, n_head_kv, head_dim,
                                                pk.data() + r * kw, pv.data() + r * kw);
                            AttnArgs a{};
                            a.q = pq.data() + r * qw;
                            a.k_cache = kbase;
                            a.v_cache = vbase;
                            a.n_kv = pos0 + r + 1;
                            a.stride_pos = head_dim;
                            a.stride_head = n_ctx * head_dim;
                            a.n_heads = n_head;
                            a.n_kv_heads = n_head_kv;
                            a.head_dim = head_dim;
                            a.scale = scale;
                            a.out = pattn.data() + r * qw;
                            attention_decode_grouped_mt(a, attn_scratch.data(), pool);
                        }
                        gpu_pattn.upload(pattn.data(), m * qw * sizeof(float));
                    }
                    if (is_qwen35) gpu->sigmoid_mul(d_pattn, d_pg, m * qw);
                    gemm_auto(gl.to, n_embd, qw, d_pout, gl.wo.data(), d_pattn);
                    ++attn_idx;
                    pmark(pt_attn, t0);
                } else if (L.is_gdn) {
                    const auto t0 = pnow();
                    const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
                    gemm_auto(gl.t_gdn_qkv, conv_dim, n_embd, d_pbcx, gl.gdn_qkv.data(), d_pnorm);
                    gemm_auto(gl.t_gdn_gate, ssm_d_inner, n_embd, static_cast<float *>(gpu_pgdn_z.data()), gl.gdn_gate.data(), d_pnorm);
                    gemm_auto(gl.t_ssm_alpha, ssm_dt_rank, n_embd, static_cast<float *>(gpu_pgdn_alpha.data()), gl.ssm_alpha.data(), d_pnorm);
                    gemm_auto(gl.t_ssm_beta, ssm_dt_rank, n_embd, static_cast<float *>(gpu_pgdn_beta.data()), gl.ssm_beta.data(), d_pnorm);
                    float * dhist = static_cast<float *>(gpu_gdn_conv_hist.data()) + gdn_idx * (ssm_d_conv - 1) * conv_dim;
                    float * dstate = static_cast<float *>(gpu_gdn_state.data()) + gdn_idx * ssm_dt_rank * ssm_d_state * ssm_d_state;
                    gpu->gdn_conv_silu(d_pbcx, dhist, static_cast<const float *>(gl.ssm_conv1d.data()), d_pspr, m, conv_dim, ssm_d_conv - 1);
                    gpu->gdn_delta(d_pspr,
                                   static_cast<const float *>(gpu_pgdn_alpha.data()),
                                   static_cast<const float *>(gpu_pgdn_beta.data()),
                                   static_cast<const float *>(gl.ssm_dt_bias.data()),
                                   static_cast<const float *>(gl.ssm_a.data()),
                                   static_cast<const float *>(gpu_pgdn_z.data()),
                                   static_cast<const float *>(gl.ssm_norm.data()),
                                   dstate, d_pattn, m, ssm_n_group, ssm_dt_rank, ssm_d_state, eps,
                                   false, cfg.gdn_row_tile_value(), cfg.gdn_eg_value(),
                                   0, 0, cfg.gdn_wmma_value());
                    gemm_auto(gl.t_ssm_out, n_embd, ssm_d_inner, d_pout, gl.ssm_out.data(), d_pattn);
                    ++gdn_idx;
                    pmark(pt_conv, t0);
                } else {
                    const auto t0 = pnow();
                    gemm_auto(gl.t_in, 3 * n_embd, n_embd, d_pbcx, gl.in_proj.data(), d_pnorm);
                    auto * dhist = static_cast<float *>(gpu_conv_state.data()) + il * d_conv * n_embd;
                    gpu->shortconv_prefill({d_pbcx, dhist, static_cast<const float *>(gl.conv.data()),
                                            m, d_conv, n_embd, d_pspr, d_hist_ring, hist_tok_stride, il});
                    gemm_auto(gl.t_out, n_embd, n_embd, d_pout, gl.out_proj.data(), d_pspr);
                    pmark(pt_conv, t0);
                }

                gpu->vec_add({d_px, d_pout, m * n_embd});
                gpu->rms_norm({d_px, static_cast<const float *>(gl.ffn_norm.data()), d_pnorm, m, n_embd, eps});

                if (!L.moe) {
                    const auto t0 = pnow();
                    if (gl.w_gu.valid() && (m >= 16 || gl.tg == GGML_TYPE_GPU_Q4_K || gl.tg == GGML_TYPE_GPU_Q6_K)) {
                        gpu_gemm_f32(*gpu, gl.tg, m, 2 * n_ff, n_embd, d_pg, gl.w_gu.data(), d_pnorm, gpu_pw_f16.data());
                        gpu->silu_mul_strided(d_pg, d_pu, m, n_ff);
                        gemm_auto(gl.td, n_embd, n_ff, d_pout, gl.down.data(), d_pu);
                    } else if (m >= 16 || (gl.tg != 12 && gl.tg != 14) || (gl.tu != 12 && gl.tu != 14)) {
                        gpu_gemm_f32(*gpu, gl.tg, m, n_ff, n_embd, d_pg, gl.gate.data(), d_pnorm, gpu_pw_f16.data());
                        gpu_gemm_f32(*gpu, gl.tu, m, n_ff, n_embd, d_pu, gl.up.data(), d_pnorm, gpu_pw_f16.data());
                        gpu->silu_mul({d_pg, d_pu, d_pg, m * n_ff});
                        gemm_auto(gl.td, n_embd, n_ff, d_pout, gl.down.data(), d_pg);
                    } else {
                        gpu->quantize_q8_K_rows(d_pnorm, d_paq, m, n_embd);
                        gpu_gemm(*gpu, gl.tg, m, n_ff, n_embd, d_pg, gl.gate.data(), d_paq);
                        gpu_gemm(*gpu, gl.tu, m, n_ff, n_embd, d_pu, gl.up.data(), d_paq);
                        gpu->silu_mul({d_pg, d_pu, d_pg, m * n_ff});
                        gemm_auto(gl.td, n_embd, n_ff, d_pout, gl.down.data(), d_pg);
                    }
                    pmark(pt_dense, t0);
                } else if (gl.all_exp_on_gpu && placement.resolved.router == Device::Gpu &&
                           gpu->supports_device_moe()) {
                    const auto t0 = pnow();
                    const size_t nu = n_expert_used;
                    const size_t total_pairs = m * nu;
                    gpu->gemm_f32({m, n_expert, n_embd,
                                   static_cast<float *>(gpu_pmoe_logits.data()),
                                   gl.gate_inp.data(), d_pnorm});

                    auto * d_offs = static_cast<uint32_t *>(gpu_pmoe_offsets.data());
                    auto * d_cnts = static_cast<uint32_t *>(gpu_pmoe_counts.data());
                    auto * d_head = static_cast<uint32_t *>(gpu_pmoe_head.data());
                    gpu->moe_prefill_route({m, n_expert, nu, sigmoid_gate,
                                            static_cast<const float *>(gpu_pmoe_logits.data()),
                                            static_cast<const float *>(gl.exp_probs_b.data()),
                                            static_cast<uint32_t *>(gpu_pmoe_tok.data()),
                                            static_cast<uint32_t *>(gpu_pmoe_pair_idx.data()),
                                            static_cast<float *>(gpu_pmoe_pair_w.data()),
                                            d_offs, d_cnts, d_head, false, cfg.moe_min_weight_value(), nullptr});

                    pmark(pt_route, t0);
                    const auto t1 = pnow();

                    auto * d_mg = static_cast<float *>(gpu_pmoe_g.data());
                    auto * d_mu = static_cast<float *>(gpu_pmoe_u.data());
                    auto * d_mdown = static_cast<float *>(gpu_pmoe_down.data());
                    const auto * d_tok = static_cast<const uint32_t *>(gpu_pmoe_tok.data());

                    const size_t max_cnt = m;
                    if (m >= 16 || gl.t_ge == GGML_TYPE_GPU_Q4_K || gl.t_ge == GGML_TYPE_GPU_Q6_K) {
                        if (m >= 16 && gl.t_ge == 12 && gl.t_ue == 12 && gl.t_de == 14) {
                            void * d_mx_f16 = gpu_pw_f16.data();
                            gpu->moe_gather_f16(d_pnorm, d_mx_f16, d_tok, total_pairs, n_embd);
                            gpu->moe_prefill_gate_up_silu({gl.t_ge, n_expert, max_cnt, n_ff_exp, n_embd,
                                                           d_mg,
                                                           static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                                                           static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                                                           d_mx_f16, d_tok, d_offs, d_cnts, true, true});
                            gpu->moe_prefill_gemm({gl.t_de, n_expert, max_cnt, n_embd, n_ff_exp,
                                                   d_mdown, static_cast<const void * const *>(gl.exp_down_ptrs.data()),
                                                   d_mg, d_offs, d_cnts, false, true, nullptr});
                        } else {
                            if ((gl.t_ge == 12 && gl.t_ue == 12) ||
                                (gl.t_ge == GGML_TYPE_GPU_Q4_K && gl.t_ue == GGML_TYPE_GPU_Q4_K)) {
                                gpu->moe_prefill_gate_up_silu({gl.t_ge, n_expert, max_cnt, n_ff_exp, n_embd,
                                                               d_mg,
                                                               static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                                                               static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                                                               d_pnorm, d_tok, d_offs, d_cnts});
                            } else {
                                gpu->moe_prefill_gemm({gl.t_ge, n_expert, max_cnt, n_ff_exp, n_embd,
                                                       d_mg, static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                                                       d_pnorm, d_offs, d_cnts, true, false, d_tok});
                                gpu->moe_prefill_gemm({gl.t_ue, n_expert, max_cnt, n_ff_exp, n_embd,
                                                       d_mu, static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                                                       d_pnorm, d_offs, d_cnts, true, false, d_tok});
                                gpu->silu_mul({d_mg, d_mu, d_mg, total_pairs * n_ff_exp});
                            }
                            gpu->moe_prefill_gemm({gl.t_de, n_expert, max_cnt, n_embd, n_ff_exp,
                                                   d_mdown, static_cast<const void * const *>(gl.exp_down_ptrs.data()),
                                                   d_mg, d_offs, d_cnts, true, false, nullptr});
                        }
                    } else {
                        auto * d_maq_in = static_cast<block_q8_K *>(gpu_pmoe_aq_in.data());
                        auto * d_maq_d = static_cast<block_q8_K *>(gpu_pmoe_aq_d.data());
                        gpu->quantize_q8_K_rows(d_pnorm, d_paq, m, n_embd);
                        gpu->moe_gather_q8_K(d_paq, d_maq_in, d_tok, total_pairs, n_embd);
                        gpu->moe_prefill_gemm({gl.t_ge, n_expert, max_cnt, n_ff_exp, n_embd,
                                               d_mg, static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                                               d_maq_in, d_offs, d_cnts});
                        gpu->moe_prefill_gemm({gl.t_ue, n_expert, max_cnt, n_ff_exp, n_embd,
                                               d_mu, static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                                               d_maq_in, d_offs, d_cnts});
                        gpu->silu_mul({d_mg, d_mu, d_mg, total_pairs * n_ff_exp});
                        gpu->quantize_q8_K_rows(d_mg, d_maq_d, total_pairs, n_ff_exp);
                        gpu->moe_prefill_gemm({gl.t_de, n_expert, max_cnt, n_embd, n_ff_exp,
                                               d_mdown, static_cast<const void * const *>(gl.exp_down_ptrs.data()),
                                               d_maq_d, d_offs, d_cnts});
                    }
                    gpu->moe_scatter_add(d_mdown, d_pout,
                                         static_cast<const uint32_t *>(gpu_pmoe_pair_idx.data()),
                                         static_cast<const float *>(gpu_pmoe_pair_w.data()),
                                         m, nu, n_embd);
                    pmark(pt_moe_g, t1);
                } else {
                    gpu_pnorm.download(pnorm.data(), m * n_embd * sizeof(float));
                    moe_ffn_rows(il, L, m);
                    gpu_pffn_out.upload(pffn_out.data(), m * n_embd * sizeof(float));
                }

                gpu->vec_add({d_px, d_pout, m * n_embd});
            }
            st.pos += m;
            if (all_logits_out || all_argmax_out) {
                for (size_t r = 0; r < m; ++r) {
                    gpu->rms_norm_q8_K(d_px + r * n_embd, static_cast<const float *>(gpu_out_norm.data()),
                                       nullptr, gpu_aq.data(), n_embd, eps);
                    gpu_gemv(*gpu, gpu_t_tok_embd, n_vocab, n_embd,
                             static_cast<float *>(gpu_logits.data()), gpu_tok_embd.data(), gpu_aq.data());
#if defined(KATA_HAS_HIP)
                    if (all_argmax_out) {
                        auto * hs = static_cast<hipStream_t>(gpu->native_stream());
                        kata::hip_kernels::argmax_stage1(hs, static_cast<const float *>(gpu_logits.data()), n_vocab,
                                                         static_cast<float *>(gpu_argmax_bv.data()),
                                                         static_cast<uint32_t *>(gpu_argmax_bi.data()));
                        kata::hip_kernels::argmax_stage2(hs, static_cast<const float *>(gpu_argmax_bv.data()),
                                                         static_cast<const uint32_t *>(gpu_argmax_bi.data()),
                                                         128, static_cast<uint32_t *>(gpu_argmax_tok.data()));
                        gpu_argmax_tok.download(all_argmax_out + off + r, sizeof(uint32_t));
                    }
#endif
                    if (all_logits_out) {
                        gpu_logits.download(all_logits_out + (off + r) * n_vocab, n_vocab * sizeof(float));
                    }
                }
            }
        }

        if (all_logits_out || all_argmax_out) {
            gpu->synchronize();
            return all_logits_out;
        }
        const auto t_lm0 = pnow();
        const float * d_last = d_px + (last_m - 1) * n_embd;
        gpu->rms_norm_q8_K(d_last, static_cast<const float *>(gpu_out_norm.data()),
                           nullptr, gpu_aq.data(), n_embd, eps);
        gpu_gemv(*gpu, gpu_t_tok_embd, n_vocab, n_embd,
                 static_cast<float *>(gpu_logits.data()), gpu_tok_embd.data(), gpu_aq.data());
        gpu_logits.download(logits.data(), n_vocab * sizeof(float));
        gpu->synchronize();
        if (prof) {
            pt_lm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
            const double sum = pt_attn + pt_conv + pt_route + pt_moe_g + pt_dense + pt_lm;
            std::fprintf(stderr,
                         "[prefill-prof] sum %.2f ms | moe_gemm %.2f (%.1f%%) | moe_route %.2f | conv %.2f | attn %.2f | dense %.2f | lm %.2f\n",
                         sum, pt_moe_g, 100.0 * pt_moe_g / sum, pt_route, pt_conv, pt_attn, pt_dense, pt_lm);
        }
        return logits.data();
    }

    // qwen4exp prefill, one token at a time. Kept as the A arm of the batched
    // graph's A/B (KATA_PREFILL_Q4_SEQ): the repo rule is one binary, both arms,
    // alternating, median-of-N (EXP-0106).
    // ponytail: runs at decode speed (~57 tok/s at ubatch 64); prefill_q4_gpu is
    // the batched graph that replaces it.
    const float * prefill_q4_seq(const uint32_t * tokens, size_t n, ModelState & st) {
        qsa_invalidate();
        if (n == 0) throw std::runtime_error("kata: empty prefill");
        if (st.pos + n > n_ctx) throw std::runtime_error("kata: context full");
        for (size_t i = 0; i < n; ++i) {
            const float * lg = this->forward(tokens[i], st);
            if (i + 1 == n) std::memcpy(logits.data(), lg, n_vocab * sizeof(float));
            // prefill_logits and verify_drafts ask for every row; a plain prefill
            // only needs the last one.
            if (all_logits_out) std::memcpy(all_logits_out + i * n_vocab, lg, n_vocab * sizeof(float));
            if (all_argmax_out) {
                uint32_t best = 0;
                for (size_t v = 1; v < n_vocab; ++v)
                    if (lg[v] > lg[best]) best = static_cast<uint32_t>(v);
                all_argmax_out[i] = best;
            }
        }
        return logits.data();
    }

    // qwen4exp prefill, batched. The chunked loop in prefill_gpu() is the LFM2
    // layout: it splits each layer into "attention" or "shortconv + in_proj".
    // A Gated DeltaNet layer is neither and carries no in_proj, so qwen4exp hits
    // a null dereference on its first recurrent layer, and its graph
    // (hyper-connections, PLE, merged [qkv|z] and [beta|alpha] tensors) has no
    // batched form there.
    // Batched form of forward_q4_gpu(). Every epilogue keeps the decode kernel's
    // arithmetic and reduction order; only the residual addresses gain a token
    // stride, so the two graphs agree to float rounding.
    const float * prefill_q4_gpu(const uint32_t * tokens, size_t n, ModelState & st) {
        const Backend * gpu = (placement.resolved.fixed == Device::Gpu &&
                               placement.resolved.kv == Device::Gpu) ? gpu_backend() : nullptr;
        if (!gpu) { qsa_invalidate(); return prefill_q4_seq(tokens, n, st); }
        // Per-layer hyper-connections are Q8_0 (fused batched kernels); the
        // output HC and the shared-expert epilogue have generic fallbacks or
        // keep the token loop when their type is not Q8_0.
        bool types_ok = true;
        for (const GpuLayer & gl : gpu_layers) {
            if (gl.t_hc_attn_down != 8 || gl.t_hc_attn_up != 8 ||
                gl.t_hc_ffn_down != 8 || gl.t_hc_ffn_up != 8) types_ok = false;
            if (gl.shexp_down.valid() && gl.t_shexp_d != 8) types_ok = false;
        }
        if (!types_ok) { qsa_invalidate(); return prefill_q4_seq(tokens, n, st); }
        if (n == 0) throw std::runtime_error("kata: empty prefill");
        if (st.pos + n > n_ctx) throw std::runtime_error("kata: context full");

        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        const size_t kv_stride = n_head_kv * head_dim;
        const size_t qw = n_head * head_dim;
        const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
        const float hc_scale = 1.0f / static_cast<float>(kata::HC_STREAMS);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const size_t max_chunk = std::min<size_t>(std::max<size_t>(ubatch, 1), 4096);
        ensure_gpu_prefill_buffers(std::min(max_chunk, std::max<size_t>(n, 1)));
        if (cfg.moe_min_weight_value() > 0.0f && gpu_pmoe_active.valid()) gpu_pmoe_active.zero();

        auto * d_hc_x = static_cast<float *>(gpu_phc_x.data());
        auto * d_hc_xn = static_cast<float *>(gpu_phc_xn.data());
        auto * d_hc_lo = static_cast<float *>(gpu_phc_lo.data());
        auto * d_hc_pack = static_cast<float *>(gpu_phc_pack.data());
        auto * d_norm = static_cast<float *>(gpu_pnorm.data());
        auto * d_q = static_cast<float *>(gpu_pq.data());
        auto * d_gate = static_cast<float *>(gpu_phc_gate.data());
        auto * d_k = static_cast<float *>(gpu_pk.data());
        auto * d_v = static_cast<float *>(gpu_pv.data());
        auto * d_attn = static_cast<float *>(gpu_pattn.data());
        auto * d_spr = static_cast<float *>(gpu_pspr.data());
        auto * d_bcx = static_cast<float *>(gpu_pbcx.data());
        auto * d_wqkv = static_cast<float *>(gpu_pwqkv.data());
        auto * d_conv = static_cast<float *>(gpu_pgdn_conv.data());
        auto * d_alpha = static_cast<float *>(gpu_pgdn_alpha.data());
        auto * d_beta = static_cast<float *>(gpu_pgdn_beta.data());
        auto * d_gdn_z = static_cast<float *>(gpu_pgdn_z.data());
        auto * d_ffn_g = static_cast<float *>(gpu_pffn_g.data());
        auto * d_ffn_u = static_cast<float *>(gpu_pffn_u.data());
        auto * d_shexp_logit = static_cast<float *>(gpu_pshexp_logit.data());
        void * daq = gpu_paq.data();
        void * dw_f16 = gpu_pw_f16.data();
        const float * rope_cos = static_cast<const float *>(gpu_rope_tab_cos.data());
        const float * rope_sin = static_cast<const float *>(gpu_rope_tab_sin.data());
        const auto p_t0 = std::chrono::steady_clock::now();
        double pt_ple = 0, pt_hc = 0, pt_gdn = 0, pt_attn = 0, pt_moe = 0, pt_shexp = 0, pt_lm = 0;
        auto ptick = [&]() {
            if (prof) gpu->synchronize();
            return prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        };
        auto padd = [&](double & dst, std::chrono::steady_clock::time_point t0) {
            if (prof) {
                gpu->synchronize();
                dst += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0).count();
            } else if (cfg.prefill_sync_value()) {
                gpu->synchronize();
            }
        };

        size_t last_m = 0;
        for (size_t off = 0; off < n; off += max_chunk) {
            const size_t m = std::min(max_chunk, n - off);
            const size_t pos0 = st.pos;
            const bool qsa_active = qsa_active_at(st);
            last_m = m;
            // EXP-0107 bisect: same per-layer tags as forward_q4_gpu, for the
            // single token at dump_pos, so prefill and decode dumps diff stage by stage.
            const bool q4dbg = !dump_dir.empty() && dump_pos >= pos0 && dump_pos < pos0 + m;
            const size_t drow = q4dbg ? (dump_pos - pos0) : 0;
            auto pdump = [&](const std::string & tag, const DeviceBuffer & buf, size_t cols) {
                if (!q4dbg) return;
                dumptmp.resize(cols);
                buf.download(dumptmp.data(), cols * sizeof(float), drow * cols * sizeof(float));
                gpu->synchronize();
                dump(tag.c_str(), dumptmp.data(), cols);
            };

            embed_rows(tokens + off, m);
            // Hyper-connection streams start as HC copies of the embedding.
            if (q4dbg) {
                for (size_t t = 0; t < m; ++t)
                    for (int h = 0; h < kata::HC_STREAMS; ++h)
                        std::memcpy(phc_x.data() + t * hc_dim + (size_t)h * n_embd,
                                    px.data() + t * n_embd, n_embd * sizeof(float));
                gpu_phc_x.upload(phc_x.data(), m * hc_dim * sizeof(float));
                dump("q4emb", px.data() + drow * n_embd, n_embd);
                dump("q4hcx0", phc_x.data() + drow * hc_dim, hc_dim);
            } else {
                gpu_px.upload(px.data(), m * n_embd * sizeof(float));
                gpu->hc_init_streams(static_cast<const float *>(gpu_px.data()), d_hc_x, m,
                                     n_embd, kata::HC_STREAMS);
            }

            const float * hc_pending_block = nullptr;
            const float * hc_pending_inject = nullptr;
            // Hyper-connection mix for the whole chunk: one grouped per-stream
            // RMSNorm, one fused down+silu, one fused up+gate. The inject rows of
            // the down projection land packed after the block, HC_STREAMS per
            // token, which is what hc_combine_batch expects.
            auto hc_mix_batch = [&](const DeviceBuffer & w_norm, const DeviceBuffer & w_down,
                                    const DeviceBuffer & w_down_f16, uint32_t t_down,
                                    const DeviceBuffer & w_up, const DeviceBuffer & w_up_f16,
                                    uint32_t t_up, float * d_out, bool want_inject) {
                const auto thh = ptick();
                const float * wnorm_ptr = static_cast<const float *>(w_norm.data());
                if (hc_pending_block) {
                    gpu->hc_combine_rms_norm_batch(
                        hc_pending_block, hc_pending_inject, d_hc_x, wnorm_ptr, d_hc_xn,
                        m * (size_t)kata::HC_STREAMS, n_embd, kata::HC_STREAMS, hc_scale, eps);
                    hc_pending_block = nullptr;
                    hc_pending_inject = nullptr;
                } else {
                    gpu->hc_rms_norm_batch(d_hc_x, wnorm_ptr, d_hc_xn,
                                           m * (size_t)kata::HC_STREAMS, n_embd,
                                           kata::HC_STREAMS, eps);
                }
                const size_t n_down = want_inject ? (hc_rank + kata::HC_STREAMS) : hc_rank;
                // Tiled f32 GEMMs: weight read once per chunk instead of once per
                // token (the per-token batch kernels made HC 58 ms of a 81-token
                // prefill). Output HC is BF16, per-layer HC is Q8_0; both go
                // through the generic typed tiled kernel.
                if (m >= 64 && w_down_f16.valid()) {
                    gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, m, n_down, hc_dim, d_hc_lo,
                                 w_down_f16.data(), d_hc_xn, dw_f16);
                } else {
                    gpu_gemm_f32(*gpu, t_down, m, n_down, hc_dim, d_hc_lo, w_down.data(), d_hc_xn, dw_f16);
                }
                const float * up_in;
                if (want_inject) {
                    gpu->hc_pack_silu_inject(d_hc_lo, d_hc_pack, m, n_down, hc_rank, hc_scale);
                    up_in = d_hc_pack;
                } else {
                    gpu->hc_silu_scale(d_hc_lo, m * hc_rank, hc_scale);
                    up_in = d_hc_lo;
                }
                if (t_up == 8 && hc_rank == 256 && m >= 64 && (n_embd % 64) == 0) {
                    if (w_up_f16.valid())
                        gpu->hc_up_gate_mix_f16_batch(w_up_f16.data(), up_in, d_hc_xn, d_out, m,
                                                      n_embd, kata::HC_STREAMS, hc_rank,
                                                      hc_rank, hc_scale);
                    else
                        gpu->hc_up_gate_mix_q8_0_batch(w_up.data(), up_in, d_hc_xn, d_out, m,
                                                       n_embd, kata::HC_STREAMS, hc_rank,
                                                       hc_rank, hc_scale);
                } else {
                    gpu_gemm_f32(*gpu, t_up, m, hc_dim, hc_rank, d_gate, w_up.data(), up_in, dw_f16);
                    gpu->hc_gate_mix_batch(d_hc_xn, d_gate, d_out, m, n_embd,
                                           kata::HC_STREAMS, hc_scale);
                }
                padd(pt_hc, thh);
            };
            auto hc_inject = [&](bool want_inject) -> const float * {
                return want_inject ? d_hc_pack + m * hc_rank : nullptr;
            };

            size_t attn_idx = 0, gdn_idx = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                const Layer & L = layers[il];
                const GpuLayer & gl = gpu_layers[il];

                // PLE touches one layer. Gather stays on the CPU (16 rows of a
                // 24.9 GB table in RAM); key/value projections run as one batched
                // GPU GEMM per chunk, then the elementwise tail runs per token.
                for (size_t pl = 0; pl < n_ple_layers; ++pl) {
                    if ((size_t)ple_layers[pl] != il) continue;
                    if (hc_pending_block) {
                        gpu->hc_combine_batch(hc_pending_block, hc_pending_inject, d_hc_x,
                                              m, n_embd, kata::HC_STREAMS, hc_scale);
                        hc_pending_block = nullptr;
                        hc_pending_inject = nullptr;
                    }
                    const auto tpp = ptick();
                    const size_t embw = ple_head_dim * ple_n_heads;
                    if (cfg.ple_seq) {
                        for (size_t t = 0; t < m; ++t) {
                            ple_gather(tokens[off + t]);
                            std::memcpy(pple_emb.data() + t * embw, ple_emb.data(),
                                        embw * sizeof(float));
                        }
                    } else {
                        ple_gather_batch(tokens + off, m, pple_emb);
                    }
                    if (gpu_pple_emb.valid()) {
                        gpu_pple_emb.upload(pple_emb.data(), m * embw * sizeof(float));
                    }
                    if (ple_tail_ready(pl) && gpu_pple_x.valid()) {
                        gpu->gemm_typed_f32(ple_t_key[pl], {m, hc_dim, embw,
                            static_cast<float *>(gpu_pple_key.data()), gpu_ple_key[pl].data(),
                            gpu_pple_emb.data(), nullptr});
                        gpu->gemm_typed_f32(ple_t_value[pl], {m, n_embd, embw,
                            static_cast<float *>(gpu_pple_val.data()), gpu_ple_value[pl].data(),
                            gpu_pple_emb.data(), nullptr});
                        auto a = ple_tail_args(
                            pl, d_hc_x, static_cast<const float *>(gpu_pple_key.data()),
                            static_cast<const float *>(gpu_pple_val.data()),
                            static_cast<float *>(gpu_pple_x.data()),
                            static_cast<float *>(gpu_pple_gate.data()), m);
                        gpu->ple_tail_batch(a);
                    } else {
                        ple_chunk_mm(pl, L, m);
                        gpu_phc_x.download(phc_x.data(), m * hc_dim * sizeof(float));
                        gpu->synchronize();
                        for (size_t t = 0; t < m; ++t) {
                            std::memcpy(hc_x.data(), phc_x.data() + t * hc_dim, hc_dim * sizeof(float));
                            ple_apply(pl, L, pple_key.data() + t * hc_dim,
                                      pple_val.data() + t * n_embd);
                            std::memcpy(phc_x.data() + t * hc_dim, hc_x.data(), hc_dim * sizeof(float));
                        }
                        gpu_phc_x.upload(phc_x.data(), m * hc_dim * sizeof(float));
                    }
                    padd(pt_ple, tpp);
                }

                hc_mix_batch(gl.hc_attn_norm, gl.hc_attn_down, gl.hc_attn_down_f16,
                             gl.t_hc_attn_down, gl.hc_attn_up, gl.hc_attn_up_f16,
                             gl.t_hc_attn_up, d_norm, true);
                pdump("q4mixa" + std::to_string(il), gpu_pnorm, n_embd);

                // (attn block follows)
                const auto tmm = ptick();
                if (gl.gdn_qkv.valid()) {
                    // Merged [qkv(conv_dim) | z(ssm_d_inner)] and [beta | alpha].
                    // Conv and delta walk the packed rows directly via strides,
                    // avoiding four full-row gathers per GDN layer.
                    const size_t gdn_packed = conv_dim + ssm_d_inner;
                    float * d_ba = d_gate;
                    if (cfg.gdn_predequant_value() && m >= 4096 && gl.gdn_qkv_f16.valid())
                        gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, m, conv_dim + ssm_d_inner,
                                     n_embd, d_bcx, gl.gdn_qkv_f16.data(), d_norm, dw_f16);
                    else
                        gpu_gemm_f32(*gpu, gl.t_gdn_qkv, m, conv_dim + ssm_d_inner, n_embd, d_bcx,
                                     gl.gdn_qkv.data(), d_norm, dw_f16);
                    gpu_gemm_f32(*gpu, gl.t_ssm_beta, m, 2 * ssm_dt_rank, n_embd, d_ba,
                                 gl.ssm_beta.data(), d_norm, dw_f16);
                    float * d_hist = static_cast<float *>(gpu_gdn_conv_hist.data())
                        + gdn_idx * (ssm_d_conv - 1) * conv_dim;
                    float * d_state = static_cast<float *>(gpu_gdn_state.data())
                        + gdn_idx * ssm_dt_rank * ssm_d_state * ssm_d_state;
                    gpu->gdn_conv_silu(d_bcx, d_hist,
                                       static_cast<const float *>(gl.ssm_conv1d.data()),
                                       d_conv, m, conv_dim, ssm_d_conv - 1, gdn_packed);
                   // Large 4K prefill chunks amortize the WMMA scan; decode and small
                   // chunks keep the scalar path (golden 512/2200 stay scalar).
                   const bool gdn_wmma_large = cfg.gdn_wmma_for_prefill(m);
                   gpu->gdn_delta(d_conv, d_ba + ssm_dt_rank, d_ba,
                                   static_cast<const float *>(gl.ssm_dt_bias.data()),
                                   static_cast<const float *>(gl.ssm_a.data()),
                                   d_bcx + conv_dim,
                                   static_cast<const float *>(gl.ssm_norm.data()),
                                   d_state, d_attn, m, ssm_n_group, ssm_dt_rank, ssm_d_state,
                                   eps, true, cfg.gdn_row_tile_value(), cfg.gdn_eg_value(),
                                   gdn_packed, 2 * ssm_dt_rank, gdn_wmma_large);
                    if (cfg.gdn_predequant_value() && m >= 4096 && gl.ssm_out_f16.valid())
                        gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, m, n_embd, ssm_d_inner, d_spr,
                                     gl.ssm_out_f16.data(), d_attn, dw_f16);
                    else
                        gpu_gemm_f32(*gpu, gl.t_ssm_out, m, n_embd, ssm_d_inner, d_spr,
                                     gl.ssm_out.data(), d_attn, dw_f16);
                    ++gdn_idx;
                    padd(pt_gdn, tmm);
                } else {
                    if (gl.wqkv.valid()) {
                        // Fused [q | gate | K | V] projection, split row-wise by head.
                        gpu_gemm_f32(*gpu, gl.tq, m, 2 * qw + 2 * kv_stride, n_embd, d_wqkv,
                                     gl.wqkv.data(), d_norm, dw_f16);
                        gpu->split_qgatekv_rows(d_wqkv, d_q, d_gate, d_k, d_v, m, n_head, n_head_kv,
                                                head_dim);
                    } else {
                        // Mixed Q/K/V quant types (real Qwen4: IQ4_XS/Q5_K Q, BF16 K/V):
                        // separate projections, then only Q+gate needs the head split.
                        gpu_gemm_f32(*gpu, gl.tq, m, 2 * qw, n_embd, d_wqkv,
                                     gl.wq.data(), d_norm, dw_f16);
                        gpu_gemm_f32(*gpu, gl.tk, m, kv_stride, n_embd, d_k,
                                     gl.wk.data(), d_norm, dw_f16);
                        gpu_gemm_f32(*gpu, gl.tv, m, kv_stride, n_embd, d_v,
                                     gl.wv.data(), d_norm, dw_f16);
                        gpu->split_q_gate_rows(d_wqkv, d_q, d_gate, m, n_head, head_dim);
                    }
                    gpu->rms_norm_heads(d_q, static_cast<const float *>(gl.q_norm.data()), d_q,
                                        m * n_head, head_dim, eps);
                    gpu->rms_norm_heads(d_k, static_cast<const float *>(gl.k_norm.data()), d_k,
                                        m * n_head_kv, head_dim, eps);
                    gpu->rope_partial_neox_table({rope_cos, rope_sin, d_q, m, n_head, head_dim,
                                                  rotary_dim, pos0});
                    gpu->rope_partial_neox_table({rope_cos, rope_sin, d_k, m, n_head_kv, head_dim,
                                                  rotary_dim, pos0});

                    const size_t kv_off = (cfg.gpu_kv_dtype == KvDtype::Int4)
                        ? (attn_idx * n_ctx * (kv_stride >> 1))
                        : (attn_idx * n_ctx * kv_stride *
                           (cfg.gpu_kv_dtype == KvDtype::Int8 ? 1 : (cfg.gpu_kv_dtype == KvDtype::Fp16 ? 2 : 4)));
                    void * dk_cache = static_cast<uint8_t *>(gpu_k_cache.data()) + kv_off;
                    void * dv_cache = static_cast<uint8_t *>(gpu_v_cache.data()) + kv_off;
                    const bool has_scales =
                        (cfg.gpu_kv_dtype == KvDtype::Int8 || cfg.gpu_kv_dtype == KvDtype::Int4);
                    void * dks = has_scales ? static_cast<uint16_t *>(gpu_k_scales.data())
                                                  + attn_idx * n_ctx * (kv_stride / 32)
                                            : nullptr;
                    void * dvs = has_scales ? static_cast<uint16_t *>(gpu_v_scales.data())
                                                  + attn_idx * n_ctx * (kv_stride / 32)
                                            : nullptr;
                    float * d_idx_k = static_cast<float *>(gpu_idx_k.data());
                    float * d_idx_x_bf16 = static_cast<float *>(gpu_idx_x_bf16.data());
                    const bool qsa_preround = cfg.qsa_pre_round_value();
                    const float * d_idx_x = qsa_preround ? d_idx_x_bf16 : d_norm;
                    const bool idx_proj_wmma = cfg.qsa_proj_wmma_value() && m >= 4096 &&
                                               qsa_preround && gl.idx_q_proj_f16.valid() &&
                                               gl.idx_k_proj_f16.valid();
                    if (gl.has_idx && qsa_active) {
                        if (qsa_preround)
                            gpu->qsa_bf16_round({d_norm, d_idx_x_bf16, m * n_embd});
                        if (idx_proj_wmma)
                            gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, m, 128, n_embd, d_idx_k,
                                         gl.idx_k_proj_f16.data(), d_idx_x, dw_f16);
                        else
                            gpu->qsa_bf16_proj({d_idx_x, gl.idx_k_proj.data(), d_idx_k, m, 128, n_embd, qsa_preround});
                        gpu->qsa_append_keys({d_idx_k, static_cast<const float *>(gl.idx_k_norm.data()),
                                              rope_cos, rope_sin,
                                              static_cast<float *>(gl.idx_pooled.data()),
                                              static_cast<float *>(gl.idx_tail.data()),
                                              m, pos0, eps});
                    }
                    gpu->write_kv_batch({dk_cache, dv_cache, pos0, m, n_ctx, n_head_kv, head_dim,
                                         d_k, d_v, cfg.gpu_kv_dtype, dks, dvs});
                    // Preserve the historical ubatch=2048 dense/QSA boundary when
                    // a larger chunk crosses it; QSA activates only past pos 2048.
                    const bool use_qsa = gl.has_idx && qsa_active;
                    const size_t n_dense = use_qsa
                        ? ((pos0 < 2048) ? std::min(m, size_t(2048) - pos0) : 0)
                        : m;
                    if (n_dense > 0) {
                        // Dense WMMA changes short-prompt PPL (doc2048 +0.68%),
                        // so keep it on the same 4K large-chunk rule as GDN WMMA.
                        const bool dense_wmma = cfg.dense_attn_wmma_value() && m >= 4096;
                        gpu->attn_prefill({d_q, dk_cache, dv_cache, pos0, n_dense, n_ctx, n_head,
                                           n_head_kv, head_dim, scale, d_attn, cfg.gpu_kv_dtype,
                                           dks, dvs, dense_wmma});
                    }
                    const size_t n_qsa = m - n_dense;
                    if (n_qsa > 0) {
                        const size_t q_off = n_dense;
                        const size_t q_pos0 = pos0 + q_off;
                        float * d_idx_q_raw = static_cast<float *>(gpu_idx_q_raw.data());
                        float * d_idx_q = static_cast<float *>(gpu_idx_q.data());
                        float * d_scores = static_cast<float *>(gpu_idx_scores.data());
                        int32_t * d_ids = static_cast<int32_t *>(gpu_idx_ids.data());
                        const size_t max_blocks = (pos0 + m) / 4;
                        const float * q_idx_x = d_idx_x + q_off * n_embd;
                        float * q_idx_q_raw = d_idx_q_raw + q_off * 512;
                        float * q_idx_q = d_idx_q + q_off * 512;
                        float * q_scores = d_scores + q_off * max_blocks;
                        int32_t * q_ids = d_ids + q_off * 2051;
                        if (idx_proj_wmma)
                            gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, n_qsa, 512, n_embd,
                                         q_idx_q_raw, gl.idx_q_proj_f16.data(), q_idx_x, dw_f16);
                        else
                            gpu->qsa_bf16_proj({q_idx_x, gl.idx_q_proj.data(), q_idx_q_raw,
                                                n_qsa, 512, n_embd, qsa_preround});
                        gpu->qsa_norm_rope_q({q_idx_q_raw, static_cast<const float *>(gl.idx_q_norm.data()),
                                              rope_cos, rope_sin, q_idx_q, n_qsa, q_pos0, eps});
                        gpu->qsa_block_scores({q_idx_q, static_cast<const float *>(gl.idx_pooled.data()),
                                               q_scores, n_qsa, q_pos0, max_blocks, max_blocks,
                                               cfg.qsa_scores_legacy_value(),
                                               cfg.qsa_scores_wmma_value()});
                        gpu->qsa_select_topk({q_scores, q_ids, n_qsa, q_pos0, max_blocks, 2051});
                        gpu->qsa_sparse_attn({d_q + q_off * qw, q_ids, dk_cache, dv_cache,
                                              d_attn + q_off * qw, n_qsa, q_pos0, 2051,
                                              n_ctx, n_head, n_head_kv, head_dim, scale,
                                              cfg.gpu_kv_dtype, dks, dvs, nullptr,
                                              cfg.qsa_sparse_legacy_value(),
                                              cfg.qsa_sparse_fp16_value(),
                                              cfg.qsa_sparse_wmma_int4_value()});
                    }
                    gpu->sigmoid_mul(d_attn, d_gate, m * qw);
                    gpu_gemm_f32(*gpu, gl.to, m, n_embd, qw, d_spr, gl.wo.data(), d_attn, dw_f16);
                    ++attn_idx;
                    padd(pt_attn, tmm);
                }
                pdump("q4blka" + std::to_string(il), gpu_pspr, n_embd);
                if (q4dbg) {
                    gpu->hc_combine_batch(d_spr, hc_inject(true), d_hc_x, m, n_embd,
                                          kata::HC_STREAMS, hc_scale);
                } else {
                    hc_pending_block = d_spr;
                    hc_pending_inject = hc_inject(true);
                }
                pdump("q4hca" + std::to_string(il), gpu_phc_x, hc_dim);
                hc_mix_batch(gl.hc_ffn_norm, gl.hc_ffn_down, gl.hc_ffn_down_f16,
                             gl.t_hc_ffn_down, gl.hc_ffn_up, gl.hc_ffn_up_f16,
                             gl.t_hc_ffn_up, d_norm, true);
                pdump("q4mixf" + std::to_string(il), gpu_pnorm, n_embd);

                // Routed experts. Layers whose whole expert set is resident go
                // through the batched GPU route/GEMM; the rest run on the CPU.
                // ponytail: the two are disjoint in the shipped placement (whole
                // layers are resident or not), so a partially resident layer pays
                // the full CPU MoE instead of a split; upgrade to a per-expert cut
                // only if a placement produces such a layer.
                const auto tmo = ptick();
                if (gl.all_exp_on_gpu && placement.resolved.router == Device::Gpu &&
                    gpu->supports_device_moe()) {
                    gpu->gemm_f32({m, n_expert, n_embd, static_cast<float *>(gpu_pmoe_logits.data()),
                                   static_cast<const float *>(gl.gate_inp.data()), d_norm});
                    gpu->moe_prefill_route(
                        {m, n_expert, n_expert_used, sigmoid_gate,
                         static_cast<const float *>(gpu_pmoe_logits.data()),
                         gl.exp_probs_b.valid() ? static_cast<const float *>(gl.exp_probs_b.data()) : nullptr,
                         static_cast<uint32_t *>(gpu_pmoe_tok.data()),
                         static_cast<uint32_t *>(gpu_pmoe_pair_idx.data()),
                         static_cast<float *>(gpu_pmoe_pair_w.data()),
                         static_cast<uint32_t *>(gpu_pmoe_offsets.data()),
                         static_cast<uint32_t *>(gpu_pmoe_counts.data()),
                         static_cast<uint32_t *>(gpu_pmoe_head.data()),
                         !sigmoid_gate, cfg.moe_min_weight_value(),
                         static_cast<uint32_t *>(gpu_pmoe_active.data())});
                    gpu->dequant_to_f16(0, d_norm, gpu_pmoe_x_f16.data(), m * n_embd);
                    gpu->moe_prefill_gate_up_silu(
                        {gl.t_ge, n_expert, m, n_ff_exp, n_embd,
                         static_cast<void *>(gpu_pmoe_g.data()),
                         static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                         static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                         gpu_pmoe_x_f16.data(),
                         static_cast<const uint32_t *>(gpu_pmoe_tok.data()),
                         static_cast<const uint32_t *>(gpu_pmoe_offsets.data()),
                         static_cast<const uint32_t *>(gpu_pmoe_counts.data()), true, true,
                         cfg.moe_skip_empty_wmma_value(), cfg.moe_pair_dequant_value()});
                    gpu->moe_prefill_gemm(
                        {gl.t_de, n_expert, m, n_embd, n_ff_exp,
                         static_cast<float *>(gpu_pmoe_down.data()),
                         static_cast<const void * const *>(gl.exp_down_ptrs.data()),
                         gpu_pmoe_g.data(),
                         static_cast<const uint32_t *>(gpu_pmoe_offsets.data()),
                         static_cast<const uint32_t *>(gpu_pmoe_counts.data()), false, true,
                         nullptr, cfg.moe_skip_empty_wmma_value()});
                    gpu->moe_scatter_add(
                        static_cast<const float *>(gpu_pmoe_down.data()), d_spr,
                         static_cast<const uint32_t *>(gpu_pmoe_pair_idx.data()),
                         static_cast<const float *>(gpu_pmoe_pair_w.data()), m, n_expert_used, n_embd);
                } else {
                    gpu_pnorm.download(pnorm.data(), m * n_embd * sizeof(float));
                    gpu->synchronize();
                    moe_ffn_rows(il, L, m);
                    gpu_pffn_out.upload(pffn_out.data(), m * n_embd * sizeof(float));
                    gpu->copy_d2d(d_spr, gpu_pffn_out.data(), m * n_embd * sizeof(float));
                }
                padd(pt_moe, tmo);

                // Shared expert adds into the routed sum, which is why the batch
                // epilogue takes a separate dst (EXP-0106 §4 dgate race).
                const auto tsh = ptick();
                if (gl.shexp_gu.valid()) {
                    gpu->gemm_f32({m, 1, n_embd, d_shexp_logit,
                                   static_cast<const float *>(gl.shexp_gate_inp.data()), d_norm});
                    if (m >= 64 && gl.shexp_gu_f16.valid())
                        gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, m, 2 * n_ff_exp, n_embd,
                                     d_ffn_g, gl.shexp_gu_f16.data(), d_norm, dw_f16);
                    else
                        gpu_gemm_f32(*gpu, gl.t_shexp_g, m, 2 * n_ff_exp, n_embd, d_ffn_g,
                                     gl.shexp_gu.data(), d_norm, dw_f16);
                    gpu->silu_mul_strided(d_ffn_g, d_ffn_u, m, n_ff_exp);
                    auto * d_pnout = static_cast<float *>(gpu_pffn_out.data());
                    if (m >= 64 && gl.shexp_down_f16.valid())
                        gpu_gemm_f32(*gpu, GGML_TYPE_GPU_F16_DENSE, m, n_embd, n_ff_exp,
                                     d_pnout, gl.shexp_down_f16.data(), d_ffn_u, dw_f16);
                    else
                        gpu_gemm_f32(*gpu, gl.t_shexp_d, m, n_embd, n_ff_exp, d_pnout,
                                     gl.shexp_down.data(), d_ffn_u, dw_f16);
                    gpu->shexp_add_sigmoid_rows(d_spr, d_pnout, d_shexp_logit, m, n_embd);
                }
                padd(pt_shexp, tsh);

                pdump("q4blkf" + std::to_string(il), gpu_pspr, n_embd);
                if (q4dbg) {
                    gpu->hc_combine_batch(d_spr, hc_inject(true), d_hc_x, m, n_embd,
                                          kata::HC_STREAMS, hc_scale);
                } else {
                    hc_pending_block = d_spr;
                    hc_pending_inject = hc_inject(true);
                }
                pdump("q4hcf" + std::to_string(il), gpu_phc_x, hc_dim);
            }

            // Output hyper-connection mix, then the vocabulary projection.
            hc_mix_batch(gpu_hc_out_norm, gpu_hc_out_down, gpu_hc_out_down_f16,
                         gpu_t_hc_out_down, gpu_hc_out_up, gpu_hc_out_up_f16,
                         gpu_t_hc_out_up, d_spr, false);
            if (mtp_ready) {
                if (off > 0)
                    mtp_front_one(static_cast<const float *>(mtp_R.data()), tokens[off], off - 1);
                if (m > 1)
                    mtp_front_batch(d_hc_x, tokens + off + 1, m - 1, pos0);
                gpu->copy_d2d(mtp_R.data(), d_hc_x + (m - 1) * hc_dim,
                              hc_dim * sizeof(float));
            }
            pdump("q4final", gpu_pspr, n_embd);
            st.pos += m;
            if (qsa_active) qsa_next_pos = st.pos;

            if (all_logits_out || all_argmax_out) {
                for (size_t r = 0; r < m; ++r) {
                    // qwen4exp's hc_mix_batch already applied the output hyper-connection
                    // (mix + hyper norm in one pass), so the mixed row feeds the LM head
                    // directly; every other architecture needs its own output norm first.
                    const float * lm_in = d_spr + r * n_embd;
                    if (!is_qwen4exp) {
                        gpu->rms_norm({lm_in, static_cast<const float *>(gpu_out_norm.data()), d_gate,
                                       1, n_embd, eps});
                        lm_in = d_gate;
                    }
                    gpu_mm(*gpu, gpu_t_tok_embd, n_vocab, n_embd,
                           static_cast<float *>(gpu_logits.data()), gpu_tok_embd.data(), lm_in, daq);
#if defined(KATA_HAS_HIP)
                    if (all_argmax_out) {
                        auto * hs = static_cast<hipStream_t>(gpu->native_stream());
                        kata::hip_kernels::argmax_stage1(hs, static_cast<const float *>(gpu_logits.data()),
                                                         n_vocab,
                                                         static_cast<float *>(gpu_argmax_bv.data()),
                                                         static_cast<uint32_t *>(gpu_argmax_bi.data()));
                        kata::hip_kernels::argmax_stage2(hs, static_cast<const float *>(gpu_argmax_bv.data()),
                                                         static_cast<const uint32_t *>(gpu_argmax_bi.data()),
                                                         128,
                                                         static_cast<uint32_t *>(gpu_argmax_tok.data()));
                        gpu_argmax_tok.download(all_argmax_out + off + r, sizeof(uint32_t));
                    }
#endif
                    if (all_logits_out)
                        gpu_logits.download(all_logits_out + (off + r) * n_vocab,
                                            n_vocab * sizeof(float));
                }
            }
        }

        if (all_logits_out || all_argmax_out) {
            gpu->synchronize();
            return all_logits_out;
        }
        // Final-token output keeps the model's original quantized embedding path.
        // qwen4exp must not re-normalise: hc_mix_batch at the top of the chunk is its
        // hyper norm, so a second unweighted rms_norm there only rescales the row.
        const auto tlm0 = ptick();
        if (is_qwen4exp) {
            gpu_mm(*gpu, gpu_t_tok_embd, n_vocab, n_embd, static_cast<float *>(gpu_logits.data()),
                   gpu_tok_embd.data(), d_spr + (last_m - 1) * n_embd, daq);
            if (!dump_dir.empty()) {
                dumptmp.resize(n_vocab);
                gpu->synchronize();
                gpu_logits.download(dumptmp.data(), n_vocab * sizeof(float));
                dump("q4logits", dumptmp.data(), n_vocab);
            }
        } else {
            gpu->rms_norm({d_spr + (last_m - 1) * n_embd,
                           static_cast<const float *>(gpu_out_norm.data()), d_gate, 1, n_embd, eps});
            gpu->gemv_typed(t_tok_embd, {n_vocab, n_embd, static_cast<float *>(gpu_logits.data()),
                                         gpu_tok_embd.data(), d_gate});
        }
        // Both branches leave the vocabulary row in gpu_logits; the caller
        // samples from the host logits vector, so copy it back (EXP-0107 §7
        // read this stale vector and blamed the batched graph).
        gpu_logits.download(logits.data(), n_vocab * sizeof(float));
        gpu->synchronize();
        padd(pt_lm, tlm0);
        if (mtp_ready) {
            uint32_t best = 0;
            for (size_t i = 1; i < n_vocab; ++i)
                if (logits[i] > logits[best]) best = static_cast<uint32_t>(i);
            mtp_pred = mtp_step(static_cast<const float *>(mtp_R.data()), best, st.pos - 1);
            mtp_pred_valid = true;
        }
        if (prof) {
            const double tot = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - p_t0).count();
            const double sum = pt_ple + pt_hc + pt_gdn + pt_attn + pt_moe + pt_shexp + pt_lm;
            std::fprintf(stderr,
                         "[q4-prefill-prof] tot=%.2f sum=%.2f | ple=%.2f hc=%.2f gdn=%.2f "
                         "attn=%.2f moe=%.2f shexp=%.2f lm=%.2f\n",
                         tot, sum, pt_ple, pt_hc, pt_gdn, pt_attn, pt_moe, pt_shexp, pt_lm);
            if (cfg.moe_min_weight_value() > 0.0f && gpu_pmoe_active.valid()) {
                uint32_t active = 0;
                gpu_pmoe_active.download(&active, sizeof(uint32_t));
                gpu->synchronize();
                const unsigned long long total_pairs =
                    static_cast<unsigned long long>(n) * static_cast<unsigned long long>(n_moe_layer) *
                    static_cast<unsigned long long>(n_expert_used);
                std::fprintf(stderr, "[q4-moe-prof] min_w=%.6g active_pairs=%u / %llu (%.2f%%)\n",
                             cfg.moe_min_weight_value(), active, total_pairs,
                             total_pairs ? 100.0 * active / total_pairs : 0.0);
            }
        }
        return logits.data();
    }

    const float * prefill(const uint32_t * tokens, size_t n, ModelState & st) {
        if (is_qwen4exp) return cfg.prefill_q4_seq ? prefill_q4_seq(tokens, n, st)
                                                   : prefill_q4_gpu(tokens, n, st);
        if (n_gdn > 0) {
            if (n == 0) throw std::runtime_error("kata: empty prefill");
            if (st.pos + n > n_ctx) throw std::runtime_error("kata: context full");
            for (size_t i = 0; i < n; ++i) {
                const float * lg = this->forward(tokens[i], st);
                if (i + 1 == n) std::memcpy(logits.data(), lg, n_vocab * sizeof(float));
            }
            return logits.data();
        }
        if (placement.resolved.fixed == Device::Gpu) {
            return prefill_gpu(tokens, n, st);
        }
        if (n == 0) throw std::runtime_error("kata: empty prefill");
        if (st.pos + n > n_ctx) throw std::runtime_error("kata: context full");
        for (size_t done = 0; done < n; done += ubatch) {
            const size_t m = std::min(ubatch, n - done);
            const size_t pos0 = st.pos + done;
            conv_seq_pos0 = pos0;
            conv_seq_valid = true;
            conv_seq_rows = m;
            const auto t_start = std::chrono::steady_clock::now();
            double t_emb_s=0,t_norm_s=0,t_mix_s=0,t_res_s=0,t_ffn_s=0,t_attn_s=0,t_conv_s=0;
            auto NS=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();};
            double a=NS();
            embed_rows(tokens + done, m); t_emb_s+=NS()-a;
            for (size_t il = 0; il < n_layer; ++il) {
                const Layer & L = layers[il];
                a=NS(); std::memcpy(pprev.data(), px.data(), m * n_embd * sizeof(float));
                rms_norm(m, n_embd, pnorm.data(), px.data(), static_cast<const float *>(L.attn_norm), eps); t_norm_s+=NS()-a;
                // One measurement window, then split by kind. Taking a second
                // clock read for t_mix_s made mix > attn + conv by two NS()
                // calls per layer (the "sum of stages exceeds the total" case
                // the reconciler exists to catch).
                a=NS();
                if (L.attn) { attention_rows(il, L, m, pos0); t_attn_s+=NS()-a; }
                else { shortconv_rows(il, L, m); t_conv_s+=NS()-a; }
                t_mix_s+=NS()-a;
                a=NS(); for (size_t i = 0; i < m * n_embd; ++i) px[i] = pprev[i] + pattn[i]; t_res_s+=NS()-a;

                a=NS(); rms_norm(m, n_embd, pnorm.data(), px.data(), static_cast<const float *>(L.ffn_norm), eps); t_norm_s+=NS()-a;
                a=NS(); if (L.moe) moe_ffn_rows(il, L, m);
                else dense_ffn_rows(il, L, m);
                t_ffn_s+=NS()-a;
                a=NS(); for (size_t i = 0; i < m * n_embd; ++i) px[i] += pffn_out[i]; t_res_s+=NS()-a;
                if (!dump_dir.empty() && done + m == n)
                    dump(("pout" + std::to_string(il)).c_str(), px.data() + (m - 1) * n_embd, n_embd);
            }
            // A plain prefill only needs the last row's logits; a verifier needs
            // one row per candidate, and paying for that with n separate forward
            // passes throws away the whole point of the batch. `all_logits` is
            // set only by prefill_logits.
            if (done + m == n || all_logits_out) {
                rms_norm(m, n_embd, pnorm.data(), px.data(),
                         static_cast<const float *>(out_norm), eps);
                if (all_logits_out) {
                    q8_rows_mt(pnorm.data(), m, n_embd, paq_final.data());
                    mmn(t_tok_embd, n_vocab, n_embd, all_logits_out + done * n_vocab,
                        n_vocab, tok_embd, paq_final.data(), m);
                } else {
                    mm(t_tok_embd, n_vocab, n_embd, logits.data(), tok_embd,
                       pnorm.data() + (m - 1) * n_embd);
                }
            }
            if (prof) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::fprintf(stderr, "[prefill] chunk %zu tok in %.2f ms = %.1f tok/s\n", m, ms, 1000.0 * m / ms);
                std::fprintf(stderr, "[phase] emb %.1f norm %.1f mix %.1f (attn %.1f conv %.1f) res %.1f ffn %.1f\n", t_emb_s,t_norm_s,t_mix_s,t_attn_s,t_conv_s,t_res_s,t_ffn_s);
                // The moe_* counters are filled by moe_ffn_rows; printing them per
                // chunk is what tells "the GEMM is slow" apart from "the glue around
                // it is slow", which is the same accounting mistake that hid the
                // dispatch cost on the decode path for three iterations.
                std::fprintf(stderr, "[moe] router %.1f | pack %.1f | q8gather %.1f | gemm %.1f | silu+q8 %.1f | down %.1f | scatter %.1f ms (buckets %zu, pairs %zu)\n",
                             moe_router, moe_pack, moe_q8, moe_gemm, moe_silu, moe_down, moe_scat, moe_buckets, moe_pairs);
                moe_buckets = moe_pairs = 0;
                std::fprintf(stderr, "[attn] qkv %.1f | prep(norm+rope+kv) %.1f | core %.1f | o_proj %.1f ms\n",
                             a_qkv, a_prep, a_core_t, a_out);
                std::fprintf(stderr, "[conv] in_proj %.1f | core %.1f | out_proj %.1f ms\n",
                             t_in_proj, t_conv_core, t_out_proj);
                t_in_proj = t_conv_core = t_out_proj = 0;
                // The stage split must add up to the chunk. The loose ends are
                // real: the lm_head of the last chunk and the per-layer glue are
                // charged to neither, so the sum is allowed to be a couple of
                // percent short of the wall clock, never over it.
                const double stages = t_emb_s + t_norm_s + t_mix_s + t_res_s + t_ffn_s;
                const StageCheck sc = check_stages(stages, ms, 0.05);
                print_stage_check("prefill-chunk", sc);
                // The MoE sub-phases must add up to the FFN they sit in. This is
                // the check that would have caught moe_scat containing the
                // down-projection for three iterations.
                const double moe_parts = moe_router + moe_pack + moe_q8 + moe_gemm +
                                         moe_silu + moe_down + moe_scat;
                if (t_ffn_s > 1.0) {
                    const StageCheck mc = check_stages(moe_parts, t_ffn_s, 0.15);
                    print_stage_check("moe-subphases", mc);
                }
                // And the attention split must add up to the attention time it
                // was measured inside, or "core is 42%" is read off a broken pie.
                if (t_attn_s > 1.0) {
                    const StageCheck ac = check_stages(a_qkv + a_prep + a_core_t + a_out, t_attn_s, 0.15);
                    print_stage_check("attn-subphases", ac);
                }
                a_qkv = a_prep = a_core_t = a_out = 0;
                moe_router = moe_pack = moe_q8 = moe_gemm = moe_silu = moe_down = moe_scat = 0;
            }
        }
        st.pos += n;
        return logits.data();
    }

    void run_gpu_layers(size_t pos, const size_t * d_pos, size_t expert_used_override = 0) {
        const Backend * gpu = gpu_backend();
        const bool gprof = prof && (d_pos == nullptr);
        double gt_norm = 0, gt_attn = 0, gt_conv = 0, gt_dense = 0, gt_moe = 0, gt_lm = 0;
        auto mark = [&](double & acc, std::chrono::steady_clock::time_point t0) {
            if (gprof) {
                gpu->synchronize();
                acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        };
        auto now_if = [&]() {
            return gprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        };
        auto * dx = static_cast<float *>(gpu_x.data());
        auto * dnorm = static_cast<float *>(gpu_norm_out.data());
        auto * dq = static_cast<float *>(gpu_q.data());
        auto * dk = static_cast<float *>(gpu_k.data());
        auto * dv = static_cast<float *>(gpu_v.data());
        auto * dattn = static_cast<float *>(gpu_attn_out.data());
        auto * dbcx = static_cast<float *>(gpu_bcx.data());
        auto * dspr = static_cast<float *>(gpu_spr_out.data());
        auto * dgate = static_cast<float *>(gpu_ffn_gate.data());
        auto * dup = static_cast<float *>(gpu_ffn_up.data());
        auto * ddown = static_cast<float *>(gpu_ffn_down.data());
        auto * dlogits = static_cast<float *>(gpu_logits.data());
        void * daq = gpu_aq.data();

        const size_t kv_stride = n_head_kv * head_dim;
        const size_t d_conv = l_cache - 1;
        size_t attn_idx = 0;
        size_t gdn_idx = 0;

        if (n_layer > 0) {
            const auto t0 = now_if();
            const bool need_norm0 = !dump_dir.empty() || is_qwen35;
            gpu->rms_norm_q8_K(dx, static_cast<const float *>(gpu_layers[0].attn_norm.data()),
                               need_norm0 ? dnorm : nullptr, daq, n_embd, eps);
            mark(gt_norm, t0);
        }

        for (size_t il = 0; il < n_layer; ++il) {
            const Layer & L = layers[il];
            const GpuLayer & gl = gpu_layers[il];

            if (pos == dump_pos && !dump_dir.empty()) {
                gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                dump(("norm" + std::to_string(il)).c_str(), norm_out.data(), n_embd);
            }

            if (L.attn) {
                const auto t0 = now_if();
                const size_t qw = n_head * head_dim;
                const size_t kw = kv_stride;
                if (is_qwen35) {
                    gpu_mm(*gpu, gl.tq, 2 * qw, n_embd, static_cast<float *>(gpu_q_gate.data()), gl.wq.data(), dnorm, daq);
                    gpu->split_q_gate_rows(static_cast<const float *>(gpu_q_gate.data()), dq, dgate, 1, n_head, head_dim);
                    gpu_mm(*gpu, gl.tk, kw, n_embd, dk, gl.wk.data(), dnorm, daq);
                    gpu_mm(*gpu, gl.tv, kw, n_embd, dv, gl.wv.data(), dnorm, daq);
                    gpu->rms_norm_heads(dq, static_cast<const float *>(gl.q_norm.data()), dq, n_head, head_dim, eps);
                    gpu->rms_norm_heads(dk, static_cast<const float *>(gl.k_norm.data()), dk, n_head_kv, head_dim, eps);
                    gpu->rope_partial_neox(dq, 1, n_head, head_dim, rotary_dim, pos, rope_base, d_pos);
                    gpu->rope_partial_neox(dk, 1, n_head_kv, head_dim, rotary_dim, pos, rope_base, d_pos);
                } else {
                    gpu_gemv(*gpu, gl.tq, qw, n_embd, dq, gl.wq.data(), daq);
                    gpu_gemv(*gpu, gl.tk, kw, n_embd, dk, gl.wk.data(), daq);
                    gpu_gemv(*gpu, gl.tv, kw, n_embd, dv, gl.wv.data(), daq);
                    gpu->rms_norm({dq, static_cast<const float *>(gl.q_norm.data()), dq, n_head, head_dim, eps});
                    gpu->rms_norm({dk, static_cast<const float *>(gl.k_norm.data()), dk, n_head_kv, head_dim, eps});
                    gpu->rope({dq, n_head, head_dim, pos, rope_base, false, d_pos,
                               static_cast<const float *>(gpu_rope_cos.data()),
                               static_cast<const float *>(gpu_rope_sin.data())});
                    gpu->rope({dk, n_head_kv, head_dim, pos, rope_base, false, d_pos,
                               static_cast<const float *>(gpu_rope_cos.data()),
                               static_cast<const float *>(gpu_rope_sin.data())});
                }

                const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                if (placement.resolved.kv == Device::Gpu) {
                    const size_t kv_off = (cfg.gpu_kv_dtype == KvDtype::Int4)
                        ? (attn_idx * n_ctx * (kv_stride >> 1))
                        : (attn_idx * n_ctx * kv_stride * (cfg.gpu_kv_dtype == KvDtype::Int8 ? 1 : (cfg.gpu_kv_dtype == KvDtype::Fp16 ? 2 : 4)));
                    void * dk_cache = static_cast<uint8_t *>(gpu_k_cache.data()) + kv_off;
                    void * dv_cache = static_cast<uint8_t *>(gpu_v_cache.data()) + kv_off;
                    const bool has_scales = (cfg.gpu_kv_dtype == KvDtype::Int8 || cfg.gpu_kv_dtype == KvDtype::Int4);
                    void * dks = has_scales
                        ? static_cast<uint16_t *>(gpu_k_scales.data()) + attn_idx * n_ctx * (kv_stride / 32)
                        : nullptr;
                    void * dvs = has_scales
                        ? static_cast<uint16_t *>(gpu_v_scales.data()) + attn_idx * n_ctx * (kv_stride / 32)
                        : nullptr;
                    gpu->write_kv({dk_cache, dv_cache, pos, n_ctx, n_head_kv, head_dim,
                                   dk, dv, d_pos, cfg.gpu_kv_dtype, dks, dvs});
                    gpu->attn_decode({dq, dk_cache, dv_cache, pos + 1, n_ctx, n_head, n_head_kv,
                                      head_dim, scale, dattn, d_pos, cfg.gpu_kv_dtype, dks, dvs});
                } else {
                    gpu_q.download(q.data(), qw * sizeof(float));
                    gpu_k.download(k.data(), kw * sizeof(float));
                    gpu_v.download(v.data(), kw * sizeof(float));
                    float * kbase = k_cache.data() + il * n_ctx * kv_stride;
                    float * vbase = v_cache.data() + il * n_ctx * kv_stride;
                    write_kv_head_major(kbase, vbase, pos, n_ctx, n_head_kv, head_dim, k.data(), v.data());
                    AttnArgs a{};
                    a.q = q.data();
                    a.k_cache = kbase;
                    a.v_cache = vbase;
                    a.n_kv = pos + 1;
                    a.stride_pos = head_dim;
                    a.stride_head = n_ctx * head_dim;
                    a.n_heads = n_head;
                    a.n_kv_heads = n_head_kv;
                    a.head_dim = head_dim;
                    a.scale = scale;
                    a.out = attn_out.data();
                    attention_decode_grouped_mt(a, attn_scratch.data(), pool);
                    gpu_attn_out.upload(attn_out.data(), qw * sizeof(float));
                }
                if (is_qwen35) gpu->sigmoid_mul(dattn, dgate, qw);
                gpu_mm(*gpu, gl.to, n_embd, qw, ddown, gl.wo.data(), dattn, daq);
                ++attn_idx;
                mark(gt_attn, t0);
            } else if (L.is_gdn) {
                const auto t0 = now_if();
                const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
                gpu_mm(*gpu, gl.t_gdn_qkv, conv_dim, n_embd, dbcx, gl.gdn_qkv.data(), dnorm, daq);
                gpu_mm(*gpu, gl.t_gdn_gate, ssm_d_inner, n_embd, static_cast<float *>(gpu_gdn_z.data()), gl.gdn_gate.data(), dnorm, daq);
                gpu_mm(*gpu, gl.t_ssm_alpha, ssm_dt_rank, n_embd, static_cast<float *>(gpu_gdn_alpha.data()), gl.ssm_alpha.data(), dnorm, daq);
                gpu_mm(*gpu, gl.t_ssm_beta, ssm_dt_rank, n_embd, static_cast<float *>(gpu_gdn_beta.data()), gl.ssm_beta.data(), dnorm, daq);
                float * dhist = static_cast<float *>(gpu_gdn_conv_hist.data()) + gdn_idx * (ssm_d_conv - 1) * conv_dim;
                float * dstate = static_cast<float *>(gpu_gdn_state.data()) + gdn_idx * ssm_dt_rank * ssm_d_state * ssm_d_state;
                gpu->gdn_conv_silu(dbcx, dhist, static_cast<const float *>(gl.ssm_conv1d.data()), dspr, 1, conv_dim, ssm_d_conv - 1);
                gpu->gdn_delta(dspr,
                               static_cast<const float *>(gpu_gdn_alpha.data()),
                               static_cast<const float *>(gpu_gdn_beta.data()),
                               static_cast<const float *>(gl.ssm_dt_bias.data()),
                               static_cast<const float *>(gl.ssm_a.data()),
                               static_cast<const float *>(gpu_gdn_z.data()),
                               static_cast<const float *>(gl.ssm_norm.data()),
                               dstate, dattn, 1, ssm_n_group, ssm_dt_rank, ssm_d_state, eps,
                               false, cfg.gdn_row_tile_value(), cfg.gdn_eg_value(),
                               0, 0, cfg.gdn_wmma_value());
                gpu_mm(*gpu, gl.t_ssm_out, n_embd, ssm_d_inner, ddown, gl.ssm_out.data(), dattn, daq);
                ++gdn_idx;
                mark(gt_conv, t0);
            } else {
                const auto t0 = now_if();
                gpu_gemv(*gpu, gl.t_in, 3 * n_embd, n_embd, dbcx, gl.in_proj.data(), daq);
                auto * dhist = static_cast<float *>(gpu_conv_state.data()) + il * d_conv * n_embd;
                gpu->shortconv_step({dbcx, dbcx + n_embd, dbcx + 2 * n_embd, dhist,
                                     static_cast<const float *>(gl.conv.data()), d_conv, n_embd, dspr});
                gpu_mm(*gpu, gl.t_out, n_embd, n_embd, ddown, gl.out_proj.data(), dspr, daq);
                mark(gt_conv, t0);
            }

            if (pos == dump_pos && !dump_dir.empty()) {
                gpu_ffn_down.download(attn_out.data(), n_embd * sizeof(float));
                dump(("mixer" + std::to_string(il)).c_str(), attn_out.data(), n_embd);
            }
            const bool need_ffn_f32 = !dump_dir.empty() || L.moe || is_qwen35;
            {
                const auto t0 = now_if();
                gpu->add_rms_norm_q8_K(dx, ddown, static_cast<const float *>(gl.ffn_norm.data()),
                                       need_ffn_f32 ? dnorm : nullptr, daq, n_embd, eps);
                mark(gt_norm, t0);
            }

            if (L.moe) {
                const auto t0 = now_if();
                if (gl.all_exp_on_gpu && placement.resolved.router == Device::Gpu &&
                    gpu->supports_device_moe()) {
                    const size_t nu_eff = expert_used_override ? expert_used_override : n_expert_used;
                    gpu->moe_gpu_layer({
                        n_expert, nu_eff, n_embd, n_ff_exp,
                        gl.t_ge, gl.t_ue, gl.t_de, sigmoid_gate, false,
                        static_cast<const float *>(gl.gate_inp.data()),
                        static_cast<const float *>(gl.exp_probs_b.data()),
                        static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                        static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                        static_cast<const void * const *>(gl.exp_down_ptrs.data()),
                        dnorm, ddown, daq,
                        static_cast<float *>(gpu_moe_gu.data()),
                        static_cast<float *>(gpu_moe_down.data()),
                        gpu_moe_aq_down.data(),
                        gpu_moe_scratch.data(),
                        cfg.moe_min_weight_value(),
                        cfg.moe_warp_rows_value()
                    });
                } else if (placement.resolved.experts != Device::Gpu) {
                    gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                    moe_ffn(il, L, norm_out, ffn_down);
                    gpu_ffn_down.upload(ffn_down.data(), n_embd * sizeof(float));
                } else {
                    float * logits_e = d_logits.data();
                    bool downloaded_norm = false;
                    if (placement.resolved.router == Device::Gpu) {
                        auto * d_moe_l = static_cast<float *>(gpu_moe_logits.data());
                        gpu->gemv_f32({n_expert, n_embd, d_moe_l,
                                       static_cast<const float *>(gl.gate_inp.data()), dnorm});
                        // Download norm_out before queuing GPU expert kernels (014) so CPU
                        // experts execute concurrently with GPU experts instead of stalling.
                        gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                        downloaded_norm = true;
                        gpu_moe_logits.download(logits_e, n_expert * sizeof(float));
                    } else {
                        gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                        downloaded_norm = true;
                        gemv_f32(n_expert, n_embd, logits_e,
                                 static_cast<const float *>(L.gate_inp), norm_out.data());
                    }

                    float * probs = d_probs.data();
                    for (size_t e = 0; e < n_expert; ++e) {
                        probs[e] = sigmoid_gate ? 1.0f / (1.0f + std::exp(-logits_e[e])) : logits_e[e];
                    }
                    const float * bias = static_cast<const float *>(L.exp_probs_b);
                    auto * sel = d_sel.data();
                    for (size_t e = 0; e < n_expert; ++e) {
                        sel[e] = {probs[e] + (bias ? bias[e] : 0.0f), static_cast<uint32_t>(e)};
                    }
                    const size_t nu = n_expert_used;
                    std::partial_sort(sel, sel + nu, sel + n_expert,
                                      [](const auto & a, const auto & b) { return a.first > b.first; });

                    float w_all[16];
                    float wsum = 0.0f;
                    for (size_t i = 0; i < nu; ++i) {
                        w_all[i] = probs[sel[i].second];
                        wsum += w_all[i];
                    }
                    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;

                    uint32_t gpu_idx[16], cpu_idx[16];
                    float gpu_w[16], cpu_w[16];
                    size_t n_gpu = 0, n_cpu = 0;
                    for (size_t i = 0; i < nu; ++i) {
                        const uint32_t e = sel[i].second;
                        if (gl.exp_on_gpu[e]) {
                            gpu_idx[n_gpu] = e;
                            gpu_w[n_gpu] = w_all[i] / wsum;
                            ++n_gpu;
                        } else {
                            cpu_idx[n_cpu] = e;
                            cpu_w[n_cpu] = w_all[i];
                            ++n_cpu;
                        }
                    }

                    if (n_gpu > 0) {
                        gpu->quantize_q8_K(dnorm, daq, n_embd);
                        auto * dgu_base = static_cast<float *>(gpu_moe_gu.data());
                        auto * ddown_base = static_cast<float *>(gpu_moe_down.data());
                        auto * daq_d_base = static_cast<block_q8_K *>(gpu_moe_aq_down.data());

                        float * out_g[16], * out_u[16], * out_d[16];
                        const void * w_g[16], * w_u[16], * w_d[16];
                        const void * x_in[16], * x_d[16];
                        for (size_t i = 0; i < n_gpu; ++i) {
                            const uint32_t e = gpu_idx[i];
                            out_g[i] = dgu_base + (2 * i) * n_ff_exp;
                            out_u[i] = dgu_base + (2 * i + 1) * n_ff_exp;
                            w_g[i] = gl.exp_gate_dev[e];
                            w_u[i] = gl.exp_up_dev[e];
                            x_in[i] = daq;
                            out_d[i] = ddown_base + i * n_embd;
                            w_d[i] = gl.exp_down_dev[e];
                            x_d[i] = daq_d_base + i * (n_ff_exp / QK_K);
                        }
                        gpu_mm_ptrs(*gpu, gl.t_ge, n_gpu, n_ff_exp, n_embd, out_g, w_g, x_in);
                        gpu_mm_ptrs(*gpu, gl.t_ue, n_gpu, n_ff_exp, n_embd, out_u, w_u, x_in);
                        for (size_t i = 0; i < n_gpu; ++i) {
                            gpu->silu_mul({out_g[i], out_u[i], out_g[i], n_ff_exp});
                            gpu->quantize_q8_K(out_g[i], const_cast<void *>(x_d[i]), n_ff_exp);
                        }
                        gpu_mm_ptrs(*gpu, gl.t_de, n_gpu, n_embd, n_ff_exp, out_d, w_d, x_d);
                        gpu->moe_weighted_sum({n_gpu, n_embd, out_d, gpu_w, ddown, false});
                    }

                    if (n_cpu > 0) {
                        if (!downloaded_norm) {
                            gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                        }
                        const size_t sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ge);
                        const size_t sb_u = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ue);
                        const size_t sb_d = n_embd * n_ff_exp / QK_K * ggml_type_size(L.t_de);
                        const auto * bg = static_cast<const uint8_t *>(L.gate_exps);
                        const auto * bu = static_cast<const uint8_t *>(L.up_exps);
                        const auto * bd = static_cast<const uint8_t *>(L.down_exps);

                        quantize_row_q8_K(norm_out.data(), aq.data(), n_embd);
                        for (size_t i = 0; i < n_cpu; ++i) {
                            const uint32_t e = cpu_idx[i];
                            d_wgu[2 * i] = bg + e * sb_g;
                            d_wgu[2 * i + 1] = bu + e * sb_u;
                            d_xgu[2 * i] = d_xgu[2 * i + 1] = aq.data();
                        }
                        if (L.t_ge == L.t_ue) {
                            mm_batch(L.t_ge, 2 * n_cpu, n_ff_exp, n_embd, d_gu.data(), d_wgu.data(), d_xgu.data());
                        } else {
                            for (size_t i = 0; i < n_cpu; ++i) {
                                mm(L.t_ge, n_ff_exp, n_embd, d_gu.data() + 2 * i * n_ff_exp, d_wgu[2 * i], norm_out.data());
                                mm(L.t_ue, n_ff_exp, n_embd, d_gu.data() + (2 * i + 1) * n_ff_exp, d_wgu[2 * i + 1], norm_out.data());
                            }
                        }
                        const size_t aq_d_blk = n_ff_exp / QK_K;
                        for (size_t i = 0; i < n_cpu; ++i) {
                            float * g_out = d_gu.data() + 2 * i * n_ff_exp;
                            const float * u_out = d_gu.data() + (2 * i + 1) * n_ff_exp;
                            silu_mul(g_out, u_out, n_ff_exp);
                            block_q8_K * aqd = d_aq_down.data() + i * aq_d_blk;
                            quantize_row_q8_K(g_out, aqd, n_ff_exp);
                            d_wd[i] = bd + cpu_idx[i] * sb_d;
                            d_xd[i] = aqd;
                        }
                        mm_batch(L.t_de, n_cpu, n_embd, n_ff_exp, d_down.data(), d_wd.data(), d_xd.data());
                        moe_accumulate(ffn_down.data(), d_down.data(), n_cpu, n_embd, cpu_w, wsum);
                        if (n_gpu > 0) {
                            gpu_spr_out.upload(ffn_down.data(), n_embd * sizeof(float));
                            gpu->vec_add({ddown, dspr, n_embd});
                        } else {
                            gpu_ffn_down.upload(ffn_down.data(), n_embd * sizeof(float));
                        }
                    }
                }
                mark(gt_moe, t0);
            } else {
                const auto t0 = now_if();
                if (is_qwen35) {
                    gpu_mm(*gpu, gl.tg, n_ff, n_embd, dgate, gl.gate.data(), dnorm, daq);
                    gpu_mm(*gpu, gl.tu, n_ff, n_embd, dup, gl.up.data(), dnorm, daq);
                } else {
                    gpu_gemv(*gpu, gl.tg, n_ff, n_embd, dgate, gl.gate.data(), daq);
                    gpu_gemv(*gpu, gl.tu, n_ff, n_embd, dup, gl.up.data(), daq);
                }
                gpu->silu_mul({dgate, dup, dgate, n_ff});
                gpu_mm(*gpu, gl.td, n_embd, n_ff, ddown, gl.down.data(), dgate, daq);
                mark(gt_dense, t0);
            }

            const float * next_w = (il + 1 < n_layer)
                ? static_cast<const float *>(gpu_layers[il + 1].attn_norm.data())
                : static_cast<const float *>(gpu_out_norm.data());
            const bool need_next_f32 = ((il + 1 < n_layer) && !dump_dir.empty()) || is_qwen35;
            {
                const auto t0 = now_if();
                gpu->add_rms_norm_q8_K(dx, ddown, next_w,
                                       need_next_f32 ? dnorm : nullptr, daq, n_embd, eps);
                mark(gt_norm, t0);
            }
            if (pos == dump_pos && !dump_dir.empty()) {
                gpu_ffn_down.download(ffn_down.data(), n_embd * sizeof(float));
                dump(("ffn" + std::to_string(il)).c_str(), ffn_down.data(), n_embd);
                gpu_x.download(x.data(), n_embd * sizeof(float));
                dump(("out" + std::to_string(il)).c_str(), x.data(), n_embd);
            }
        }

        {
            const auto t0 = now_if();
            if (is_qwen35) {
                gpu_mm(*gpu, gpu_t_tok_embd, n_vocab, n_embd, dlogits, gpu_tok_embd.data(), dnorm, daq);
            } else {
                gpu_gemv(*gpu, gpu_t_tok_embd, n_vocab, n_embd, dlogits, gpu_tok_embd.data(), daq);
            }
            mark(gt_lm, t0);
        }
        if (gprof) {
            const double sum = gt_norm + gt_attn + gt_conv + gt_dense + gt_moe + gt_lm;
            std::fprintf(stderr,
                         "[gpu-prof] total %6.2f ms | moe %6.2f (%4.1f%%) | conv %6.2f (%4.1f%%) | "
                         "attn %5.2f (%4.1f%%) | norm %5.2f (%4.1f%%) | lm %5.2f (%4.1f%%) | dense %4.2f\n",
                         sum, gt_moe, 100.0 * gt_moe / sum, gt_conv, 100.0 * gt_conv / sum,
                         gt_attn, 100.0 * gt_attn / sum, gt_norm, 100.0 * gt_norm / sum,
                         gt_lm, 100.0 * gt_lm / sum, gt_dense);
        }
    }

    const float * forward_gpu(uint32_t token, ModelState & st, bool draft_top1 = false) {
        if (st.pos >= n_ctx) throw std::runtime_error("kata: context full");
        const Backend * gpu = gpu_backend();
        if (!gpu) throw std::runtime_error("kata: GPU forward requested without GPU backend");

        const size_t pos = st.pos;
        embed(token);
        gpu_x.upload(x.data(), n_embd * sizeof(float));

        const bool use_graph = (placement.resolved.fixed == Device::Gpu &&
                                placement.resolved.kv == Device::Gpu &&
                                placement.resolved.router == Device::Gpu &&
                                all_moe_on_gpu && dump_dir.empty() && !prof &&
                                gpu->supports_graph());
        if (use_graph) {
            gpu_pos.upload(&pos, sizeof(size_t));
            DeviceGraph & g = draft_top1 ? gpu_graph_draft : gpu_graph;
            const size_t nu_ov = draft_top1 ? cfg.spec_topk : 0;
            if (!g.valid()) {
                g = gpu->capture_graph([&]() {
                    run_gpu_layers(pos, static_cast<const size_t *>(gpu_pos.data()), nu_ov);
                });
            }
            gpu->launch_graph(g);
        } else {
            run_gpu_layers(pos, nullptr, draft_top1 ? 1 : 0);
        }

#if defined(KATA_HAS_HIP)
        if (cfg.gpu_argmax) {
            auto * hs = static_cast<hipStream_t>(gpu->native_stream());
            kata::hip_kernels::argmax_stage1(hs, static_cast<const float *>(gpu_logits.data()), n_vocab,
                                             static_cast<float *>(gpu_argmax_bv.data()),
                                             static_cast<uint32_t *>(gpu_argmax_bi.data()));
            kata::hip_kernels::argmax_stage2(hs, static_cast<const float *>(gpu_argmax_bv.data()),
                                             static_cast<const uint32_t *>(gpu_argmax_bi.data()),
                                             128, static_cast<uint32_t *>(gpu_argmax_tok.data()));
            gpu_argmax_tok.download(&st.gpu_argmax_token, sizeof(uint32_t));
        } else
#endif
        {
            gpu_logits.download(logits.data(), n_vocab * sizeof(float));
        }
        gpu->synchronize();
        st.pos = pos + 1;
        return logits.data();
    }

    // One decode token through the qwen4exp GPU/hybrid graph.
    const float * forward_q4_gpu(uint32_t token, ModelState & st) {
        if (st.pos >= n_ctx) throw std::runtime_error("kata: context full");
        const Backend * gpu = gpu_backend();
        if (!gpu) throw std::runtime_error("kata: GPU forward requested without GPU backend");
        if (is_qwen4exp && n_qsa_layers > 0 && !gpu_idx_k.valid())
            ensure_gpu_prefill_buffers(1);

        // Same routing-record contract as the generic forward: one zero-filled
        // row per MoE layer per step; the GPU router fills it below.
        if (rec_armed) {
            rec_moe_index = 0;
            rec.resize(rec.size() + n_moe_layer * n_expert_used, 0xffffffffu);
        }
        const size_t pos = st.pos;
        const bool qsa_active = qsa_active_at(st);
        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        const size_t kv_stride = n_head_kv * head_dim;
        const size_t qw = n_head * head_dim;
        const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
        const float hc_scale = 1.0f / static_cast<float>(kata::HC_STREAMS);

        embed(token);
        for (int h = 0; h < kata::HC_STREAMS; ++h)
            std::memcpy(hc_x.data() + (size_t)h * n_embd, x.data(), n_embd * sizeof(float));
        gpu_hc_x.upload(hc_x.data(), hc_dim * sizeof(float));

        auto * dhc_x = static_cast<float *>(gpu_hc_x.data());
        auto * dhc_xn = static_cast<float *>(gpu_hc_xn.data());
        auto * dhc_lo = static_cast<float *>(gpu_hc_lo.data());
        auto * dhc_gate = static_cast<float *>(gpu_hc_gate.data());
        auto * dnorm = static_cast<float *>(gpu_norm_out.data());
        auto * dq = static_cast<float *>(gpu_q.data());
        auto * dk = static_cast<float *>(gpu_k.data());
        auto * dv = static_cast<float *>(gpu_v.data());
        auto * dattn = static_cast<float *>(gpu_attn_out.data());
        auto * dbcx = static_cast<float *>(gpu_bcx.data());
        auto * dspr = static_cast<float *>(gpu_spr_out.data());
        auto * dgate = static_cast<float *>(gpu_ffn_gate.data());
        auto * dup = static_cast<float *>(gpu_ffn_up.data());
        auto * ddown = static_cast<float *>(gpu_ffn_down.data());
        auto * dlogits = static_cast<float *>(gpu_logits.data());
        void * daq = gpu_aq.data();
        const float * rope_cos = static_cast<const float *>(gpu_rope_tab_cos.data());
        const float * rope_sin = static_cast<const float *>(gpu_rope_tab_sin.data());

        const bool gprof = prof;
        double t_ple = 0, t_hc = 0, t_attn = 0, t_gdn = 0, t_moe_gpu = 0, t_moe_cpu = 0, t_shexp = 0, t_lm = 0;
        auto gtick = [&]() {
            if (gprof) gpu->synchronize();
            return gprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        };
        auto gadd = [&](double & dst, std::chrono::steady_clock::time_point t0) {
            if (gprof) {
                gpu->synchronize();
                dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        };
        const auto t_tok0 = gtick();
        auto gpu_hc_mix = [&](const DeviceBuffer & w_norm, const DeviceBuffer & w_down, uint32_t t_down,
                              const DeviceBuffer & w_up, uint32_t t_up, float * d_out, bool want_inject,
                              bool pre_normed) {
            if (!pre_normed) {
                // Grouped per-stream RMSNorm in one launch via w_stride = n_embd.
                const auto * gw = static_cast<const float *>(w_norm.data());
                gpu->rms_norm({dhc_x, gw, dhc_xn, static_cast<size_t>(kata::HC_STREAMS), n_embd, eps, n_embd});
            }
            const size_t n_down = want_inject ? (hc_rank + kata::HC_STREAMS) : hc_rank;
            if (t_down == 8) {
                gpu->hc_down_silu_q8_0(n_down, hc_rank, hc_dim, dhc_lo, w_down.data(), dhc_xn, hc_scale);
            } else {
                gpu_mm(*gpu, t_down, n_down, hc_dim, dhc_lo, w_down.data(), dhc_xn, daq);
                gpu->hc_silu_scale(dhc_lo, hc_rank, hc_scale);
            }
            if (t_up == 8) {
                gpu->hc_up_gate_mix_q8_0(n_embd, kata::HC_STREAMS, hc_rank, w_up.data(), dhc_lo, dhc_xn, d_out, hc_scale);
            } else {
                gpu_mm(*gpu, t_up, hc_dim, hc_rank, dhc_gate, w_up.data(), dhc_lo, daq);
                gpu->hc_gate_mix(dhc_xn, dhc_gate, d_out, n_embd, kata::HC_STREAMS, hc_scale);
            }
        };

        // EXP-0107 §7: mirrors the forward_q4 stage names of the CPU graph.
        const bool q4dbg = !dump_dir.empty() && pos == dump_pos;
        auto gqdump = [&](const std::string & tag, const DeviceBuffer & buf, size_t n) {
            if (!q4dbg) return;
            dumptmp.resize(n);
            buf.download(dumptmp.data(), n * sizeof(float));
            gpu->synchronize();
            dump(tag.c_str(), dumptmp.data(), n);
        };
        if (q4dbg) {
            dump("q4emb", x.data(), n_embd);
            dump("q4hcx0", hc_x.data(), hc_dim);
        }

        size_t attn_idx = 0;
        size_t gdn_idx = 0;
        bool hc_norm_ready = false;
        for (size_t il = 0; il < n_layer; ++il) {
            const Layer & L = layers[il];
            const GpuLayer & gl = gpu_layers[il];

            // PLE injects right before its designated layer (blk.1 in Qwen4-35B-A3B).
            // Runs on CPU since per_layer_token_embd is 10.7 GiB in host RAM; round-trips
            // only 32 KB (hc_x) once per token.
            for (size_t li = 0; li < n_ple_layers; ++li) {
                if ((size_t)ple_layers[li] == il) {
                    hc_norm_ready = false;
                    const auto tp = gtick();
                    if (ple_tail_ready(li)) {
                        const size_t embw = ple_head_dim * ple_n_heads;
                        ple_gather(token);
                        gpu_ple_emb.upload(ple_emb.data(), embw * sizeof(float));
                        gpu->gemv_typed(ple_t_key[li], {hc_dim, embw,
                            static_cast<float *>(gpu_ple_key_out.data()), gpu_ple_key[li].data(),
                            gpu_ple_emb.data()});
                        gpu->gemv_typed(ple_t_value[li], {n_embd, embw,
                            static_cast<float *>(gpu_ple_val_out.data()), gpu_ple_value[li].data(),
                            gpu_ple_emb.data()});
                        auto a = ple_tail_args(
                            li, dhc_x, static_cast<const float *>(gpu_ple_key_out.data()),
                            static_cast<const float *>(gpu_ple_val_out.data()),
                            static_cast<float *>(gpu_ple_x1.data()),
                            static_cast<float *>(gpu_ple_gate1.data()), 1);
                        gpu->ple_tail_batch(a);
                    } else {
                        gpu_hc_x.download(hc_x.data(), hc_dim * sizeof(float));
                        gpu->synchronize();
                        ple_step(li, L, pos, token);
                        gpu_hc_x.upload(hc_x.data(), hc_dim * sizeof(float));
                    }
                    gadd(t_ple, tp);
                }
            }

            {
                const auto th = gtick();
                gpu_hc_mix(gl.hc_attn_norm, gl.hc_attn_down, gl.t_hc_attn_down,
                           gl.hc_attn_up, gl.t_hc_attn_up, dnorm, true, hc_norm_ready);
                hc_norm_ready = false;
                gadd(t_hc, th);
            }
            gqdump("q4mixa" + std::to_string(il), gpu_norm_out, n_embd);

            const auto tm = gtick();
            if (L.attn) {
                float * dqkv = static_cast<float *>(gpu_q_gate.data());
                float * dk_use = dk;
                float * dv_use = dv;
                if (gl.wqkv.valid()) {
                    // Concatenated [Q+gate (2*qw) | K (kv_stride) | V (kv_stride)]:
                    // 1 GEMV launch reads dnorm once instead of 3 launches.
                    gpu_mm(*gpu, gl.tq, 2 * qw + 2 * kv_stride, n_embd, dqkv, gl.wqkv.data(), dnorm, daq);
                    dk_use = dqkv + 2 * qw;
                    dv_use = dk_use + kv_stride;
                } else {
                    // The fused prep kernel reads Q+gate and K from dqkv even on
                    // the fallback layout, so gather the separate GEMVs there.
                    gpu_mm(*gpu, gl.tq, 2 * qw, n_embd, dqkv, gl.wq.data(), dnorm, daq);
                    gpu_mm(*gpu, gl.tk, kv_stride, n_embd, dqkv + 2 * qw, gl.wk.data(), dnorm, daq);
                    gpu_mm(*gpu, gl.tv, kv_stride, n_embd, dv_use, gl.wv.data(), dnorm, daq);
                    dk_use = dqkv + 2 * qw;
                }
                gpu->attn_qkv_prep_decode(dqkv, dq, dgate, dk_use,
                                          static_cast<const float *>(gl.q_norm.data()),
                                          static_cast<const float *>(gl.k_norm.data()),
                                          n_head, n_head_kv, head_dim, rotary_dim, pos, rope_base, eps,
                                          rope_cos, rope_sin);

                const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                if (placement.resolved.kv == Device::Gpu) {
                    const size_t kv_off = (cfg.gpu_kv_dtype == KvDtype::Int4)
                        ? (attn_idx * n_ctx * (kv_stride >> 1))
                        : (attn_idx * n_ctx * kv_stride * (cfg.gpu_kv_dtype == KvDtype::Int8 ? 1 : (cfg.gpu_kv_dtype == KvDtype::Fp16 ? 2 : 4)));
                    void * dk_cache = static_cast<uint8_t *>(gpu_k_cache.data()) + kv_off;
                    void * dv_cache = static_cast<uint8_t *>(gpu_v_cache.data()) + kv_off;
                    const bool has_scales = (cfg.gpu_kv_dtype == KvDtype::Int8 || cfg.gpu_kv_dtype == KvDtype::Int4);
                    void * dks = has_scales
                        ? static_cast<uint16_t *>(gpu_k_scales.data()) + attn_idx * n_ctx * (kv_stride / 32)
                        : nullptr;
                    void * dvs = has_scales
                        ? static_cast<uint16_t *>(gpu_v_scales.data()) + attn_idx * n_ctx * (kv_stride / 32)
                        : nullptr;
                    if (gl.has_idx && qsa_active) {
                        float * d_idx_k = static_cast<float *>(gpu_idx_k.data());
                        gpu->qsa_bf16_proj({dnorm, gl.idx_k_proj.data(), d_idx_k, 1, 128, n_embd});
                        gpu->qsa_append_keys({d_idx_k, static_cast<const float *>(gl.idx_k_norm.data()),
                                              rope_cos, rope_sin,
                                              static_cast<float *>(gl.idx_pooled.data()),
                                              static_cast<float *>(gl.idx_tail.data()),
                                              1, pos, eps});
                    }
                    gpu->write_kv({dk_cache, dv_cache, pos, n_ctx, n_head_kv, head_dim,
                                   dk_use, dv_use, nullptr, cfg.gpu_kv_dtype, dks, dvs});
                    if (gl.has_idx && qsa_active && pos + 1 > 2051) {
                        float * d_idx_q_raw = static_cast<float *>(gpu_idx_q_raw.data());
                        float * d_idx_q = static_cast<float *>(gpu_idx_q.data());
                        float * d_scores = static_cast<float *>(gpu_idx_scores.data());
                        int32_t * d_ids = static_cast<int32_t *>(gpu_idx_ids.data());
                        const size_t max_blocks = (pos + 1) / 4;
                        gpu->qsa_bf16_proj({dnorm, gl.idx_q_proj.data(), d_idx_q_raw, 1, 512, n_embd});
                        gpu->qsa_norm_rope_q({d_idx_q_raw, static_cast<const float *>(gl.idx_q_norm.data()),
                                              rope_cos, rope_sin, d_idx_q, 1, pos, eps});
                        gpu->qsa_block_scores({d_idx_q, static_cast<const float *>(gl.idx_pooled.data()),
                                               d_scores, 1, pos, max_blocks, max_blocks});
                        gpu->qsa_select_topk({d_scores, d_ids, 1, pos, max_blocks, 2051});
                        gpu->qsa_sparse_attn({dq, d_ids, dk_cache, dv_cache, dattn, 1, pos, 2051,
                                              n_ctx, n_head, n_head_kv, head_dim, scale,
                                              cfg.gpu_kv_dtype, dks, dvs,
                                              static_cast<float *>(gpu_qsa_attn_scratch.data())});
                    } else {
                        gpu->attn_decode({dq, dk_cache, dv_cache, pos + 1, n_ctx, n_head, n_head_kv,
                                          head_dim, scale, dattn, nullptr, cfg.gpu_kv_dtype, dks, dvs});
                    }
                } else {
                    gpu_q.download(q.data(), qw * sizeof(float));
                    if (gl.wqkv.valid()) {
                        gpu_q_gate.download(k.data(), kv_stride * sizeof(float), 2 * qw * sizeof(float));
                        gpu_q_gate.download(v.data(), kv_stride * sizeof(float), (2 * qw + kv_stride) * sizeof(float));
                    } else {
                        gpu_k.download(k.data(), kv_stride * sizeof(float));
                        gpu_v.download(v.data(), kv_stride * sizeof(float));
                    }
                    gpu->synchronize();
                    float * kbase = k_cache.data() + il * n_ctx * kv_stride;
                    float * vbase = v_cache.data() + il * n_ctx * kv_stride;
                    write_kv_head_major(kbase, vbase, pos, n_ctx, n_head_kv, head_dim, k.data(), v.data());
                    AttnArgs a{};
                    a.q = q.data();
                    a.k_cache = kbase;
                    a.v_cache = vbase;
                    a.n_kv = pos + 1;
                    a.stride_pos = head_dim;
                    a.stride_head = n_ctx * head_dim;
                    a.n_heads = n_head;
                    a.n_kv_heads = n_head_kv;
                    a.head_dim = head_dim;
                    a.scale = scale;
                    a.out = attn_out.data();
                    attention_decode_grouped_mt(a, attn_scratch.data(), pool);
                    gpu_attn_out.upload(attn_out.data(), qw * sizeof(float));
                }
                gpu->sigmoid_mul(dattn, dgate, qw);
                gpu_mm(*gpu, gl.to, n_embd, qw, dspr, gl.wo.data(), dattn, daq);
                gqdump("q4blka" + std::to_string(il), gpu_spr_out, n_embd);
                gpu->hc_combine_rms(dhc_x, dspr, dhc_lo + hc_rank,
                                    static_cast<const float *>(gl.hc_ffn_norm.data()),
                                    dhc_xn, n_embd, kata::HC_STREAMS, hc_scale, eps);
                hc_norm_ready = true;
                gqdump("q4hca" + std::to_string(il), gpu_hc_x, hc_dim);
                ++attn_idx;
                gadd(t_attn, tm);
            } else {
                // Merged [qkv(conv_dim) | z(ssm_d_inner)] in dbcx, merged [beta | alpha] in dspr[0..2*dt_rank),
                // and conv output in dspr[2*dt_rank..2*dt_rank+conv_dim).
                gpu_mm(*gpu, gl.t_gdn_qkv, conv_dim + ssm_d_inner, n_embd, dbcx, gl.gdn_qkv.data(), dnorm, daq);
                gpu_mm(*gpu, gl.t_ssm_beta, 2 * ssm_dt_rank, n_embd, dspr, gl.ssm_beta.data(), dnorm, daq);
                float * d_hist = static_cast<float *>(gpu_gdn_conv_hist.data()) + gdn_idx * (ssm_d_conv - 1) * conv_dim;
                float * d_state = static_cast<float *>(gpu_gdn_state.data()) + gdn_idx * ssm_dt_rank * ssm_d_state * ssm_d_state;
                gpu->gdn_decode_step(dbcx, d_hist, static_cast<const float *>(gl.ssm_conv1d.data()),
                                     dspr + 2 * ssm_dt_rank,
                                     dspr + ssm_dt_rank, dspr,
                                     static_cast<const float *>(gl.ssm_dt_bias.data()),
                                     static_cast<const float *>(gl.ssm_a.data()),
                                     dbcx + conv_dim,
                                     static_cast<const float *>(gl.ssm_norm.data()),
                                     d_state, dattn,
                                     ssm_n_group, ssm_dt_rank, ssm_d_state, ssm_d_conv - 1, eps, true);
                gpu_mm(*gpu, gl.t_ssm_out, n_embd, ssm_d_inner, dspr, gl.ssm_out.data(), dattn, daq);
                gqdump("q4blka" + std::to_string(il), gpu_spr_out, n_embd);
                gpu->hc_combine_rms(dhc_x, dspr, dhc_lo + hc_rank,
                                    static_cast<const float *>(gl.hc_ffn_norm.data()),
                                    dhc_xn, n_embd, kata::HC_STREAMS, hc_scale, eps);
                hc_norm_ready = true;
                gqdump("q4hca" + std::to_string(il), gpu_hc_x, hc_dim);
                ++gdn_idx;
                gadd(t_gdn, tm);
            }

            {
                const auto th = gtick();
                gpu_hc_mix(gl.hc_ffn_norm, gl.hc_ffn_down, gl.t_hc_ffn_down,
                           gl.hc_ffn_up, gl.t_hc_ffn_up, dnorm, true, hc_norm_ready);
                hc_norm_ready = false;
                gadd(t_hc, th);
            }
            gqdump("q4mixf" + std::to_string(il), gpu_norm_out, n_embd);

            // Routed CPU experts batched into single gate/up and down pool wake-ups
            // with one q8_K quantisation of norm_out (not 3*n separate calls).
            auto run_cpu_experts = [&](const uint32_t * idxs, const float * ws, size_t n_run) {
                const size_t sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ge);
                const size_t sb_u = n_ff_exp * n_embd / QK_K * ggml_type_size(L.t_ue);
                const size_t sb_d = n_embd * n_ff_exp / QK_K * ggml_type_size(L.t_de);
                const auto * bg = static_cast<const uint8_t *>(L.gate_exps);
                const auto * bu = static_cast<const uint8_t *>(L.up_exps);
                const auto * bd = static_cast<const uint8_t *>(L.down_exps);
                quantize_row_q8_K(norm_out.data(), aq.data(), n_embd);
                const void ** wgu = d_wgu.data();
                const block_q8_K ** xgu = d_xgu.data();
                for (size_t i = 0; i < n_run; ++i) {
                    const uint32_t e = idxs[i];
                    wgu[2 * i]     = bg + (size_t)e * sb_g;
                    wgu[2 * i + 1] = bu + (size_t)e * sb_u;
                    xgu[2 * i] = xgu[2 * i + 1] = aq.data();
                }
                float * gu = d_gu.data();
                if (L.t_ge == L.t_ue) {
                    mm_batch(L.t_ge, 2 * n_run, n_ff_exp, n_embd, gu, wgu, xgu);
                } else {
                    for (size_t i = 0; i < n_run; ++i) {
                        mm_batch(L.t_ge, 1, n_ff_exp, n_embd, gu + (2 * i) * n_ff_exp, wgu + 2 * i, xgu + 2 * i);
                        mm_batch(L.t_ue, 1, n_ff_exp, n_embd, gu + (2 * i + 1) * n_ff_exp, wgu + 2 * i + 1, xgu + 2 * i + 1);
                    }
                }
                block_q8_K * aq_down = d_aq_down.data();
                const block_q8_K ** xd = d_xd.data();
                const void ** wd = d_wd.data();
                for (size_t i = 0; i < n_run; ++i) {
                    silu_mul(gu + (2 * i) * n_ff_exp, gu + (2 * i + 1) * n_ff_exp, n_ff_exp);
                    block_q8_K * dst = aq_down + i * (n_ff_exp / QK_K);
                    quantize_row_q8_K(gu + (2 * i) * n_ff_exp, dst, n_ff_exp);
                    xd[i] = dst;
                    wd[i] = bd + (size_t)idxs[i] * sb_d;
                }
                float * down = d_down.data();
                mm_batch(L.t_de, n_run, n_embd, n_ff_exp, down, wd, xd);
                std::fill(ffn_down.begin(), ffn_down.end(), 0.0f);
                for (size_t i = 0; i < n_run; ++i) {
                    const float wj = ws[i];
                    const float * d = down + i * n_embd;
                    for (size_t j = 0; j < n_embd; ++j) ffn_down[j] += wj * d[j];
                }
            };

            // Shared expert computes into gpu_shexp_out/gpu_shexp_logit using dnorm + dgate/dup
            // (disjoint from ddown and gpu_moe_gu), so on CPU/hybrid MoE layers we queue it
            // BEFORE run_cpu_experts() to overlap GPU shared-expert work with CPU MoE GEMVs.
            auto launch_shexp_compute = [&](bool fused_down = false, bool skip_sum = false) {
                if (!gl.shexp_gu.valid() && !gl.shexp_gate.valid()) return;
                gpu->gemv_f32({1, n_embd, static_cast<float *>(gpu_shexp_logit.data()),
                               static_cast<const float *>(gl.shexp_gate_inp.data()), dnorm});
                if (gl.shexp_gu.valid()) {
                    // Use dgate/dup as staging only when gpu_moe_gu is busy; gpu_ffn_gate has
                    // size >= max(n_ff_exp, n_head*head_dim) = 4096 >= 2*n_ff_exp = 1024.
                    auto * dgu_s = dgate;
                    if (gl.t_shexp_g == 8) {
                        gpu->shexp_gate_up_silu_q8_0(n_ff_exp, n_embd, dgu_s,
                                                     gl.shexp_gu.data(), dnorm);
                    } else {
                        gpu_mm(*gpu, gl.t_shexp_g, 2 * n_ff_exp, n_embd, dgu_s, gl.shexp_gu.data(), dnorm, daq);
                        gpu->silu_mul({dgu_s, dgu_s + n_ff_exp, dgu_s, n_ff_exp});
                    }
                } else {
                    gpu_mm(*gpu, gl.t_shexp_g, n_ff_exp, n_embd, dgate, gl.shexp_gate.data(), dnorm, daq);
                    gpu_mm(*gpu, gl.t_shexp_u, n_ff_exp, n_embd, dup, gl.shexp_up.data(), dnorm, daq);
                    gpu->silu_mul({dgate, dup, dgate, n_ff_exp});
                }
                if (fused_down && gl.t_shexp_d == 8) {
                    if (skip_sum) {
                        gpu->shexp_down_add_moe_q8_0(n_embd, n_ff_exp, ddown,
                                                     gl.shexp_down.data(), dgate,
                                                     static_cast<const float *>(gpu_shexp_logit.data()),
                                                     gpu_moe_scratch.data(), n_expert_used);
                    } else {
                        // ddown already contains the full routed sum on this path.
                        gpu->shexp_down_add_q8_0(n_embd, n_ff_exp, ddown, gl.shexp_down.data(), dgate,
                                                 static_cast<const float *>(gpu_shexp_logit.data()));
                    }
                } else {
                    gpu_mm(*gpu, gl.t_shexp_d, n_embd, n_ff_exp,
                           static_cast<float *>(gpu_shexp_out.data()), gl.shexp_down.data(), dgate, daq);
                }
            };
            bool shexp_launched = false;
            bool moe_skipped_weighted_sum = false;

            const auto te = gtick();
            if (gl.all_exp_on_gpu && placement.resolved.router == Device::Gpu &&
                gpu->supports_device_moe()) {
                const bool fuse_shexp_down =
                    (gl.shexp_gu.valid() || gl.shexp_gate.valid()) && gl.t_shexp_d == 8;
                gpu->moe_gpu_layer({
                    n_expert, n_expert_used, n_embd, n_ff_exp,
                    gl.t_ge, gl.t_ue, gl.t_de, sigmoid_gate, true,
                    static_cast<const float *>(gl.gate_inp.data()),
                    gl.exp_probs_b.valid() ? static_cast<const float *>(gl.exp_probs_b.data()) : nullptr,
                    static_cast<const void * const *>(gl.exp_gate_ptrs.data()),
                    static_cast<const void * const *>(gl.exp_up_ptrs.data()),
                    static_cast<const void * const *>(gl.exp_down_ptrs.data()),
                    dnorm, ddown, daq,
                    static_cast<float *>(gpu_moe_gu.data()),
                    static_cast<float *>(gpu_moe_down.data()),
                    gpu_moe_aq_down.data(),
                    gpu_moe_scratch.data(),
                    cfg.moe_min_weight_value(),
                    cfg.moe_warp_rows_value(),
                    fuse_shexp_down,
                    cfg.moe_router_fuse_value()
                });
                moe_skipped_weighted_sum = fuse_shexp_down;
                gadd(t_moe_gpu, te);
            } else if (placement.resolved.experts != Device::Gpu) {
                gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                gpu->synchronize();
                // Overlap GPU shared expert with CPU router + routed experts.
                launch_shexp_compute();
                shexp_launched = true;
                float * logits_e = d_logits.data();
                gemv_f32(n_expert, n_embd, logits_e,
                         static_cast<const float *>(L.gate_inp), norm_out.data());
                float * probs = d_probs.data();
                if (sigmoid_gate) {
                    for (size_t e = 0; e < n_expert; ++e)
                        probs[e] = 1.0f / (1.0f + std::exp(-logits_e[e]));
                } else {
                    float mx = logits_e[0];
                    for (size_t e = 1; e < n_expert; ++e) mx = std::max(mx, logits_e[e]);
                    float sm = 0.0f;
                    for (size_t e = 0; e < n_expert; ++e) {
                        probs[e] = std::exp(logits_e[e] - mx);
                        sm += probs[e];
                    }
                    const float inv = 1.0f / sm;
                    for (size_t e = 0; e < n_expert; ++e) probs[e] *= inv;
                }
                const float * bias = static_cast<const float *>(L.exp_probs_b);
                auto * sel = d_sel.data();
                for (size_t e = 0; e < n_expert; ++e)
                    sel[e] = {probs[e] + (bias ? bias[e] : 0.0f), static_cast<uint32_t>(e)};
                const size_t nu = n_expert_used;
                std::partial_sort(sel, sel + nu, sel + n_expert,
                                  [](const auto & a, const auto & b) { return a.first > b.first; });
                float wsum = 0.0f;
                uint32_t all_idx[16];
                float w_all[16];
                for (size_t i = 0; i < nu; ++i) { all_idx[i] = sel[i].second; w_all[i] = probs[all_idx[i]]; wsum += w_all[i]; }
                if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
                for (size_t i = 0; i < nu; ++i) w_all[i] /= wsum;
                if (rec_armed && rec_moe_index < n_moe_layer) {
                    uint32_t * slot = rec.data() + rec.size() - n_moe_layer * nu + rec_moe_index * nu;
                    for (size_t i = 0; i < nu; ++i) slot[i] = all_idx[i];
                    ++rec_moe_index;
                }
                run_cpu_experts(all_idx, w_all, nu);
                gpu_ffn_down.upload(ffn_down.data(), n_embd * sizeof(float));
                gadd(t_moe_cpu, te);
            } else {
                // Partial-GPU hybrid MoE: route on GPU/CPU, queue GPU experts + shared expert
                // before CPU experts so GPU and CPU execute concurrently, then sum.
                float * logits_e = d_logits.data();
                if (placement.resolved.router == Device::Gpu) {
                    auto * d_moe_l = static_cast<float *>(gpu_moe_logits.data());
                    gpu->gemv_f32({n_expert, n_embd, d_moe_l,
                                   static_cast<const float *>(gl.gate_inp.data()), dnorm});
                    gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                    gpu_moe_logits.download(logits_e, n_expert * sizeof(float));
                    gpu->synchronize();
                } else {
                    gpu_norm_out.download(norm_out.data(), n_embd * sizeof(float));
                    gpu->synchronize();
                    gemv_f32(n_expert, n_embd, logits_e,
                             static_cast<const float *>(L.gate_inp), norm_out.data());
                }
                float * probs = d_probs.data();
                if (sigmoid_gate) {
                    for (size_t e = 0; e < n_expert; ++e)
                        probs[e] = 1.0f / (1.0f + std::exp(-logits_e[e]));
                } else {
                    float mx = logits_e[0];
                    for (size_t e = 1; e < n_expert; ++e) mx = std::max(mx, logits_e[e]);
                    float sm = 0.0f;
                    for (size_t e = 0; e < n_expert; ++e) {
                        probs[e] = std::exp(logits_e[e] - mx);
                        sm += probs[e];
                    }
                    const float inv = 1.0f / sm;
                    for (size_t e = 0; e < n_expert; ++e) probs[e] *= inv;
                }
                const float * bias = static_cast<const float *>(L.exp_probs_b);
                auto * sel = d_sel.data();
                for (size_t e = 0; e < n_expert; ++e)
                    sel[e] = {probs[e] + (bias ? bias[e] : 0.0f), static_cast<uint32_t>(e)};
                const size_t nu = n_expert_used;
                std::partial_sort(sel, sel + nu, sel + n_expert,
                                  [](const auto & a, const auto & b) { return a.first > b.first; });
                float w_all[16];
                float wsum = 0.0f;
                for (size_t i = 0; i < nu; ++i) { w_all[i] = probs[sel[i].second]; wsum += w_all[i]; }
                if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;

                uint32_t gpu_idx[16], cpu_idx[16];
                float gpu_w[16], cpu_w[16];
                size_t n_gpu = 0, n_cpu = 0;
                for (size_t i = 0; i < nu; ++i) {
                    const uint32_t e = sel[i].second;
                    if (gl.exp_on_gpu[e]) {
                        gpu_idx[n_gpu] = e;
                        gpu_w[n_gpu] = w_all[i] / wsum;
                        ++n_gpu;
                    } else {
                        cpu_idx[n_cpu] = e;
                        cpu_w[n_cpu] = w_all[i] / wsum;
                        ++n_cpu;
                    }
                }
                if (rec_armed && rec_moe_index < n_moe_layer) {
                    uint32_t * slot = rec.data() + rec.size() - n_moe_layer * nu + rec_moe_index * nu;
                    for (size_t i = 0; i < nu; ++i) slot[i] = sel[i].second;
                    ++rec_moe_index;
                }
                if (n_gpu > 0) {
                    gpu->quantize_q8_K(dnorm, daq, n_embd);
                    auto * dgu_base = static_cast<float *>(gpu_moe_gu.data());
                    auto * ddown_base = static_cast<float *>(gpu_moe_down.data());
                    auto * daq_d_base = static_cast<block_q8_K *>(gpu_moe_aq_down.data());
                    float * out_g[16], * out_u[16], * out_d[16];
                    const void * w_g[16], * w_u[16], * w_d[16];
                    const void * x_in[16], * x_d[16];
                    for (size_t i = 0; i < n_gpu; ++i) {
                        const uint32_t e = gpu_idx[i];
                        out_g[i] = dgu_base + (2 * i) * n_ff_exp;
                        out_u[i] = dgu_base + (2 * i + 1) * n_ff_exp;
                        w_g[i] = gl.exp_gate_dev[e];
                        w_u[i] = gl.exp_up_dev[e];
                        x_in[i] = daq;
                        out_d[i] = ddown_base + i * n_embd;
                        w_d[i] = gl.exp_down_dev[e];
                        x_d[i] = daq_d_base + i * (n_ff_exp / QK_K);
                    }
                    gpu_mm_ptrs(*gpu, gl.t_ge, n_gpu, n_ff_exp, n_embd, out_g, w_g, x_in);
                    gpu_mm_ptrs(*gpu, gl.t_ue, n_gpu, n_ff_exp, n_embd, out_u, w_u, x_in);
                    for (size_t i = 0; i < n_gpu; ++i) {
                        gpu->silu_mul({out_g[i], out_u[i], out_g[i], n_ff_exp});
                        gpu->quantize_q8_K(out_g[i], const_cast<void *>(x_d[i]), n_ff_exp);
                    }
                    gpu_mm_ptrs(*gpu, gl.t_de, n_gpu, n_embd, n_ff_exp, out_d, w_d, x_d);
                    gpu->moe_weighted_sum({n_gpu, n_embd, out_d, gpu_w, ddown, false});
                }
                // Queue shared expert on GPU BEFORE running CPU experts so GPU stays busy
                // during the CPU MoE GEMV window (hides ~0.1–0.2 ms/layer).
                launch_shexp_compute();
                shexp_launched = true;
                if (n_cpu > 0) {
                    run_cpu_experts(cpu_idx, cpu_w, n_cpu);
                    if (n_gpu > 0) {
                        gpu_spr_out.upload(ffn_down.data(), n_embd * sizeof(float));
                        gpu->vec_add({ddown, dspr, n_embd});
                    } else {
                        gpu_ffn_down.upload(ffn_down.data(), n_embd * sizeof(float));
                    }
                }
                gadd(t_moe_cpu, te);
            }

            {
                const auto ts = gtick();
                if (gl.shexp_gu.valid() || gl.shexp_gate.valid()) {
                    if (!shexp_launched) {
                        launch_shexp_compute(true, moe_skipped_weighted_sum);
                    } else {
                        // The deferred hybrid/CPU path must consume gpu_shexp_out;
                        // reusing dgate here races the queued gate GEMV with CPU work.
                        gpu->add_sigmoid_scaled(ddown, static_cast<const float *>(gpu_shexp_out.data()),
                                                static_cast<const float *>(gpu_shexp_logit.data()), n_embd);
                    }
                }
                gqdump("q4blkf" + std::to_string(il), gpu_ffn_down, n_embd);
                const float * next_hc_norm = (il + 1 < n_layer)
                    ? static_cast<const float *>(gpu_layers[il + 1].hc_attn_norm.data())
                    : static_cast<const float *>(gpu_hc_out_norm.data());
                gpu->hc_combine_rms(dhc_x, ddown, dhc_lo + hc_rank, next_hc_norm,
                                    dhc_xn, n_embd, kata::HC_STREAMS, hc_scale, eps);
                hc_norm_ready = true;
                gqdump("q4hcf" + std::to_string(il), gpu_hc_x, hc_dim);
                gadd(t_shexp, ts);
            }
        }

        if (mtp_ready)
            gpu->copy_d2d(mtp_R.data(), dhc_x, hc_dim * sizeof(float));
        {
            const auto th = gtick();
            gpu_hc_mix(gpu_hc_out_norm, gpu_hc_out_down, gpu_t_hc_out_down,
                       gpu_hc_out_up, gpu_t_hc_out_up, dnorm, false, hc_norm_ready);
            gadd(t_hc, th);
            gqdump("q4final", gpu_norm_out, n_embd);
        }
        {
            const auto tl = gtick();
            gpu_mm(*gpu, gpu_t_tok_embd, n_vocab, n_embd, dlogits, gpu_tok_embd.data(), dnorm, daq);
#if defined(KATA_HAS_HIP)
            if (cfg.gpu_argmax) {
                auto * hs = static_cast<hipStream_t>(gpu->native_stream());
                kata::hip_kernels::argmax_stage1(hs, static_cast<const float *>(gpu_logits.data()), n_vocab,
                                                 static_cast<float *>(gpu_argmax_bv.data()),
                                                 static_cast<uint32_t *>(gpu_argmax_bi.data()));
                kata::hip_kernels::argmax_stage2(hs,
                                                 static_cast<const float *>(gpu_argmax_bv.data()),
                                                 static_cast<const uint32_t *>(gpu_argmax_bi.data()),
                                                 128, static_cast<uint32_t *>(gpu_argmax_tok.data()));
                gpu_argmax_tok.download(&st.gpu_argmax_token, sizeof(uint32_t));
                gpu->synchronize();
            } else
#endif
            {
                gpu_logits.download(logits.data(), n_vocab * sizeof(float));
                gpu->synchronize();
            }
            gqdump("q4logits", gpu_logits, n_vocab);
            gadd(t_lm, tl);
        }
        if (gprof) {
            const double tot = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_tok0).count();
            const double sum = t_ple + t_hc + t_attn + t_gdn + t_moe_gpu + t_moe_cpu + t_shexp + t_lm;
            std::fprintf(stderr,
                         "[q4-gpu-prof] tot=%6.2f sum=%6.2f | ple=%5.2f hc=%5.2f attn=%5.2f gdn=%5.2f "
                         "moe_gpu=%5.2f moe_cpu=%5.2f shexp=%5.2f lm=%5.2f\n",
                         tot, sum, t_ple, t_hc, t_attn, t_gdn, t_moe_gpu, t_moe_cpu, t_shexp, t_lm);
            StageCheck sc = check_stages(tot, sum);
            print_stage_check("q4-gpu-decode", sc);
        }
        st.pos = pos + 1;
        if (qsa_active) qsa_next_pos = st.pos;
        if (mtp_ready && !mtp_spec_active) {
            uint32_t actual = st.gpu_argmax_token;
            if (!cfg.gpu_argmax) {
                actual = 0;
                for (size_t v = 1; v < n_vocab; ++v)
                    if (logits[v] > logits[actual]) actual = static_cast<uint32_t>(v);
            }
            mtp_pred = mtp_step(static_cast<const float *>(mtp_R.data()), actual, pos);
            mtp_pred_valid = true;
        }
        return logits.data();
    }

    // Decode-exact batched forward for lookup/MTP verification: T tokens in one
    // weight-reading pass. Returns false (without touching state) when the shape
    // is outside the decode-exact subset, so the caller falls back to serial.
    bool verify_q4_gpu_batch(const uint32_t * toks, size_t T, ModelState & st,
                             uint32_t * targets) {
        const Backend * gpu = gpu_backend();
        if (!gpu || !is_qwen4exp || T < 2 || T > 12) return false;
        if (placement.resolved.fixed != Device::Gpu || placement.resolved.kv != Device::Gpu ||
            placement.resolved.experts != Device::Gpu || placement.resolved.router != Device::Gpu ||
            !all_moe_on_gpu) return false;
        const size_t pos0 = st.pos;
        if (pos0 + T > n_ctx) return false;
        if (n_ple_layers > 1) return false;
        if (px.size() < T * n_embd) return false;
        bool qsa_active = qsa_active_at(st);
        ensure_gpu_prefill_buffers(T);
        if (!gpu_phc_x.valid() || !gpu_phc_xn.valid() || !gpu_phc_lo.valid() ||
            !gpu_pnorm.valid() || !gpu_pbcx.valid() || !gpu_pspr.valid() ||
            !gpu_pq.valid() || !gpu_pk.valid() || !gpu_pv.valid() || !gpu_pattn.valid() ||
            !gpu_pwqkv.valid() || !gpu_pffn_g.valid() || !gpu_pshexp_logit.valid() ||
            !gpu_pgdn_conv.valid())
            return false;
        if (n_ple_layers == 1 && (!ple_tail_ready(0) || !gpu_pple_emb.valid() ||
                                  !gpu_pple_key.valid() || !gpu_pple_val.valid() ||
                                  !gpu_pple_x.valid()))
            return false;
        for (size_t il = 0; il < n_layer; ++il) {
            const Layer & L = layers[il];
            const GpuLayer & gl = gpu_layers[il];
            if (!L.attn && !gl.gdn_qkv.valid()) return false;
            if (gl.t_hc_attn_down != 8 || gl.t_hc_attn_up != 8 ||
                gl.t_hc_ffn_down != 8 || gl.t_hc_ffn_up != 8) return false;
            if (L.moe && (!gl.shexp_gu.valid() || gl.t_shexp_g != 8 || gl.t_shexp_d != 8))
                return false;
            if (L.moe) {
                auto exp_ok = [](uint32_t t) {
                    return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29;
                };
                if (!cfg.moe_warp_rows_value() || n_embd % 256 != 0 || n_ff_exp % 256 != 0 ||
                    n_embd / 256 < 4 || n_embd / 256 > 8 || gl.t_ge != gl.t_ue ||
                    !exp_ok(gl.t_ge) || !exp_ok(gl.t_de))
                    return false;
            }
            if (L.attn && gl.has_idx && !qsa_active) return false;
            if (gl.gdn_qkv.valid() && gl.t_ssm_beta != 30) return false;
            if (L.attn && (!gl.wqkv.valid() && (gl.tk != 30 || gl.tv != 30))) return false;
            if (n_ple_layers == 1 && (ple_t_key[0] != 30 || ple_t_value[0] != 30)) return false;
        }
        const size_t hc_dim = (size_t)kata::HC_STREAMS * n_embd;
        const size_t kv_stride = n_head_kv * head_dim;
        const size_t qw = n_head * head_dim;
        const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
        const float hc_scale = 1.0f / static_cast<float>(kata::HC_STREAMS);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const size_t qkv_stride = conv_dim + ssm_d_inner;
        const size_t spr_stride = conv_dim + 2 * ssm_dt_rank;
        if (qw > hc_dim) return false;
        if (!gpu_verify_logits.valid()) {
            gpu_verify_logits = gpu->alloc_buffer(12 * n_vocab * sizeof(float));
            gpu_verify_targets = gpu->alloc_buffer(12 * sizeof(uint32_t));
        }
        {
            const size_t npairs = 12 * n_expert_used;
            const size_t max_unique = std::min(n_expert, npairs);
            auto al = [](size_t n) { return (n + 255) & ~size_t(255); };
            size_t need = 0;
            auto add = [&](size_t bytes) { need = al(need + bytes); };
            add(12 * n_expert * sizeof(float));
            add(npairs * sizeof(uint32_t));
            add(npairs * sizeof(float));
            add(max_unique * sizeof(uint32_t));
            add(max_unique * sizeof(uint32_t));
            add(max_unique * 16 * sizeof(uint32_t));
            add(sizeof(uint32_t));
            add(npairs * 2 * n_ff_exp * sizeof(float));
            add(npairs * (n_ff_exp / QK_K) * sizeof(block_q8_K));
            add(npairs * n_embd * sizeof(float));
            if (gpu_verify_moe_bytes < need) {
                gpu_verify_moe = gpu->alloc_buffer(need);
                gpu_verify_moe_bytes = need;
            }
        }
        {
            const size_t state_bytes = n_gdn * ssm_dt_rank * ssm_d_state * ssm_d_state * sizeof(float);
            const size_t hist_bytes = n_gdn * (ssm_d_conv - 1) * conv_dim * sizeof(float);
            const size_t ple_bytes = (n_ple_layers == 1 && gpu_ple_hist.valid())
                ? (size_t)3 * ple_ngram * hc_dim * sizeof(float) : 0;
            if (!verify_gdn_snap.valid()) {
                if (state_bytes) verify_gdn_snap = gpu->alloc_buffer(state_bytes);
                if (hist_bytes) verify_hist_snap = gpu->alloc_buffer(hist_bytes);
                if (ple_bytes) verify_ple_snap = gpu->alloc_buffer(ple_bytes);
            }
            if (state_bytes) gpu->copy_d2d(verify_gdn_snap.data(), gpu_gdn_state.data(), state_bytes);
            if (hist_bytes) gpu->copy_d2d(verify_hist_snap.data(), gpu_gdn_conv_hist.data(), hist_bytes);
            if (ple_bytes) gpu->copy_d2d(verify_ple_snap.data(), gpu_ple_hist.data(), ple_bytes);
            verify_ple_ring_snap = ple_ring;
            if (qsa_active) {
                const size_t max_blocks = (n_ctx + 3) / 4 + 2;
                const size_t used_blocks = std::min(max_blocks, (pos0 + T + 3) / 4 + 2);
                const size_t alloc_blocks = max_blocks;
                verify_qsa_pool_bytes = used_blocks * 128 * sizeof(float);
                const size_t tail_bytes = 4 * 128 * sizeof(float);
                for (size_t il = 0; il < n_layer; ++il) {
                    GpuLayer & gl = gpu_layers[il];
                    if (!gl.has_idx) continue;
                    if (!gl.idx_pooled_snap.valid()) {
                        gl.idx_pooled_snap = gpu->alloc_buffer(alloc_blocks * 128 * sizeof(float));
                        gl.idx_tail_snap = gpu->alloc_buffer(tail_bytes);
                    }
                    gpu->copy_d2d(gl.idx_pooled_snap.data(), gl.idx_pooled.data(),
                                  verify_qsa_pool_bytes);
                    gpu->copy_d2d(gl.idx_tail_snap.data(), gl.idx_tail.data(), tail_bytes);
                }
            }
        }

        auto * phc_x = static_cast<float *>(gpu_phc_x.data());
        auto * phc_xn = static_cast<float *>(gpu_phc_xn.data());
        auto * phc_lo = static_cast<float *>(gpu_phc_lo.data());
        auto * phc_gate = static_cast<float *>(gpu_phc_gate.data());
        auto * norm = static_cast<float *>(gpu_pnorm.data());
        auto * bcx = static_cast<float *>(gpu_pbcx.data());
        auto * spr = static_cast<float *>(gpu_pspr.data());
        auto * qbuf = static_cast<float *>(gpu_pq.data());
        auto * pk = static_cast<float *>(gpu_pk.data());
        auto * pv = static_cast<float *>(gpu_pv.data());
        auto * pattn = static_cast<float *>(gpu_pattn.data());
        auto * wqkv_buf = static_cast<float *>(gpu_pwqkv.data());
        auto * ffn_g = static_cast<float *>(gpu_pffn_g.data());
        auto * shexp_logit = static_cast<float *>(gpu_pshexp_logit.data());
        auto * logits_multi = static_cast<float *>(gpu_verify_logits.data());
        void * daq = gpu_paq.data();
        const float * rope_cos = static_cast<const float *>(gpu_rope_tab_cos.data());
        const float * rope_sin = static_cast<const float *>(gpu_rope_tab_sin.data());
        const bool vprof = prof;
        double vt_ple = 0, vt_hc = 0, vt_attn = 0, vt_gdn = 0, vt_moe = 0,
               vt_shexp = 0, vt_comb = 0, vt_final = 0, vt_lm = 0;
        const auto v_all0 = std::chrono::steady_clock::now();
        auto vtick = [&]() {
            if (vprof) gpu->synchronize();
            return vprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        };
        auto vadd = [&](double & dst, std::chrono::steady_clock::time_point t0) {
            if (vprof) {
                gpu->synchronize();
                dst += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }
        };

        auto gemm_rows = [&](uint32_t ty, size_t rows, size_t cols, float * out,
                             const void * w, const float * x) {
            if (T >= 2 && T <= 12 && (ty == 12 || ty == 13 || ty == 14 || ty == 23)) {
                gpu->quantize_q8_K_rows(x, daq, T, cols);
                if (gpu->gemv_q8_K_multi(ty, T, rows, cols, out, w, daq)) return;
            }
            for (size_t t = 0; t < T; ++t)
                gpu_mm(*gpu, ty, rows, cols, out + t * rows, w, x + t * cols, daq);
        };

        embed_rows(toks, T);
        gpu_px.upload(px.data(), T * n_embd * sizeof(float));
        gpu->hc_init_streams(static_cast<const float *>(gpu_px.data()), phc_x, T, n_embd,
                             kata::HC_STREAMS);

        if (n_ple_layers == 1) {
            const size_t embw = ple_head_dim * ple_n_heads;
            ple_gather_batch(toks, T, pple_emb);
            gpu_pple_emb.upload(pple_emb.data(), T * embw * sizeof(float));
        }

        auto hc_mix_multi = [&](const DeviceBuffer & w_norm, const DeviceBuffer & w_down,
                                uint32_t t_down, const DeviceBuffer & w_up, uint32_t t_up,
                                float * d_out, bool want_inject, bool pre_normed) {
            if (!pre_normed) {
                gpu->hc_rms_norm_batch(
                    phc_x, static_cast<const float *>(w_norm.data()), phc_xn,
                    T * kata::HC_STREAMS, n_embd, kata::HC_STREAMS, eps);
            }
            const size_t n_down = want_inject ? (hc_rank + kata::HC_STREAMS) : hc_rank;
            (void)t_down; (void)t_up;
            gpu->hc_down_silu_q8_0_multi(T, n_down, hc_rank, hc_dim, phc_lo, w_down.data(),
                                         phc_xn, hc_scale);
            gpu->hc_up_gate_mix_q8_0_multi(T, n_embd, kata::HC_STREAMS, hc_rank, n_down,
                                           d_out, w_up.data(), phc_lo, phc_xn, hc_scale);
        };
        auto combine_rms = [&](const float * block_out, const float * inject_stride_base,
                               size_t inject_off, const float * norm_w) {
            gpu->hc_combine_rms_multi(block_out, inject_stride_base, phc_x, norm_w, phc_xn,
                                      T, n_embd, kata::HC_STREAMS, hc_scale, eps,
                                      hc_rank + kata::HC_STREAMS, inject_off);
        };

        size_t attn_idx = 0, gdn_idx = 0;
        bool hc_norm_ready = false;
        for (size_t il = 0; il < n_layer; ++il) {
            const Layer & L = layers[il];
            const GpuLayer & gl = gpu_layers[il];
            if (n_ple_layers == 1 && (size_t)ple_layers[0] == il) {
                const auto vtp = vtick();
                hc_norm_ready = false;
                const size_t embw = ple_head_dim * ple_n_heads;
                gpu->gemv_bf16_f32_multi(T, hc_dim, embw, static_cast<float *>(gpu_pple_key.data()),
                                         hc_dim, gpu_ple_key[0].data(),
                                         static_cast<const float *>(gpu_pple_emb.data()));
                gpu->gemv_bf16_f32_multi(T, n_embd, embw, static_cast<float *>(gpu_pple_val.data()),
                                         n_embd, gpu_ple_value[0].data(),
                                         static_cast<const float *>(gpu_pple_emb.data()));
                auto a = ple_tail_args(0, phc_x, static_cast<const float *>(gpu_pple_key.data()),
                                       static_cast<const float *>(gpu_pple_val.data()),
                                       static_cast<float *>(gpu_pple_x.data()),
                                       static_cast<float *>(gpu_pple_gate.data()), T);
                gpu->ple_tail_batch(a);
                vadd(vt_ple, vtp);
            }

            const auto vth0 = vtick();
            hc_mix_multi(gl.hc_attn_norm, gl.hc_attn_down, gl.t_hc_attn_down,
                         gl.hc_attn_up, gl.t_hc_attn_up, norm, true, hc_norm_ready);
            hc_norm_ready = false;
            vadd(vt_hc, vth0);
            float * block_out = phc_gate;

            const auto vtb0 = vtick();
            if (L.attn) {
                const size_t kv_off = (cfg.gpu_kv_dtype == KvDtype::Int4)
                    ? (attn_idx * n_ctx * (kv_stride >> 1))
                    : (attn_idx * n_ctx * kv_stride *
                       (cfg.gpu_kv_dtype == KvDtype::Int8 ? 1 : (cfg.gpu_kv_dtype == KvDtype::Fp16 ? 2 : 4)));
                void * dk_cache = static_cast<uint8_t *>(gpu_k_cache.data()) + kv_off;
                void * dv_cache = static_cast<uint8_t *>(gpu_v_cache.data()) + kv_off;
                const bool has_scales = (cfg.gpu_kv_dtype == KvDtype::Int8 || cfg.gpu_kv_dtype == KvDtype::Int4);
                void * dks = has_scales ? static_cast<uint16_t *>(gpu_k_scales.data()) + attn_idx * n_ctx * (kv_stride / 32) : nullptr;
                void * dvs = has_scales ? static_cast<uint16_t *>(gpu_v_scales.data()) + attn_idx * n_ctx * (kv_stride / 32) : nullptr;
                if (gl.wqkv.valid()) {
                    const size_t row_stride = 2 * qw + 2 * kv_stride;
                    gemm_rows(gl.tq, row_stride, n_embd, wqkv_buf, gl.wqkv.data(), norm);
                    for (size_t t = 0; t < T; ++t) {
                        const size_t pos = pos0 + t;
                        const float * row = wqkv_buf + t * row_stride;
                        float * dq_t = qbuf + t * qw;
                        float * dg_t = phc_gate + t * qw;
                        float * dk_t = const_cast<float *>(row) + 2 * qw;
                        const float * dv_t = row + 2 * qw + kv_stride;
                        gpu->attn_qkv_prep_decode(row, dq_t, dg_t, dk_t,
                            static_cast<const float *>(gl.q_norm.data()),
                            static_cast<const float *>(gl.k_norm.data()),
                            n_head, n_head_kv, head_dim, rotary_dim, pos, rope_base, eps,
                            rope_cos, rope_sin);
                        gpu->write_kv({dk_cache, dv_cache, pos, n_ctx, n_head_kv, head_dim,
                                       dk_t, dv_t, nullptr, cfg.gpu_kv_dtype, dks, dvs});
                    }
                } else {
                    gemm_rows(gl.tq, 2 * qw, n_embd, wqkv_buf, gl.wq.data(), norm);
                    gpu->gemv_bf16_f32_multi(T, kv_stride, n_embd, pk, kv_stride,
                                             gl.wk.data(), norm);
                    gpu->gemv_bf16_f32_multi(T, kv_stride, n_embd, pv, kv_stride,
                                             gl.wv.data(), norm);
                    for (size_t t = 0; t < T; ++t) {
                        const size_t pos = pos0 + t;
                        float * dq_t = qbuf + t * qw;
                        float * dg_t = phc_gate + t * qw;
                        float * dk_t = pk + t * kv_stride;
                        const float * dv_t = pv + t * kv_stride;
                        gpu->attn_qkv_prep_decode(wqkv_buf + t * (2 * qw), dq_t, dg_t, dk_t,
                            static_cast<const float *>(gl.q_norm.data()),
                            static_cast<const float *>(gl.k_norm.data()),
                            n_head, n_head_kv, head_dim, rotary_dim, pos, rope_base, eps,
                            rope_cos, rope_sin);
                        gpu->write_kv({dk_cache, dv_cache, pos, n_ctx, n_head_kv, head_dim,
                                       dk_t, dv_t, nullptr, cfg.gpu_kv_dtype, dks, dvs});
                    }
                }
                const bool qsa_verify = gl.has_idx && qsa_active;
                if (qsa_verify) {
                    float * d_idx_k = static_cast<float *>(gpu_idx_k.data());
                    gpu->qsa_bf16_proj({norm, gl.idx_k_proj.data(), d_idx_k, T, 128, n_embd});
                    gpu->qsa_append_keys({d_idx_k, static_cast<const float *>(gl.idx_k_norm.data()),
                                          rope_cos, rope_sin,
                                          static_cast<float *>(gl.idx_pooled.data()),
                                          static_cast<float *>(gl.idx_tail.data()),
                                          T, pos0, eps});
                }
                const size_t n_dense = qsa_verify
                    ? (pos0 >= 2051 ? 0 : std::min(T, size_t(2051) - pos0)) : T;
                for (size_t t = 0; t < n_dense; ++t) {
                    gpu->attn_decode({qbuf + t * qw, dk_cache, dv_cache, pos0 + t + 1, n_ctx,
                                      n_head, n_head_kv, head_dim, scale, pattn + t * qw,
                                      nullptr, cfg.gpu_kv_dtype, dks, dvs});
                }
                if (n_dense < T) {
                    const size_t q_pos0 = pos0 + n_dense;
                    const size_t n_sparse = T - n_dense;
                    const size_t max_blocks = (pos0 + T) / 4;
                    float * q_raw = static_cast<float *>(gpu_idx_q_raw.data());
                    float * q_idx = static_cast<float *>(gpu_idx_q.data());
                    float * scores = static_cast<float *>(gpu_idx_scores.data());
                    int32_t * ids = static_cast<int32_t *>(gpu_idx_ids.data());
                    gpu->qsa_bf16_proj({norm + n_dense * n_embd, gl.idx_q_proj.data(), q_raw,
                                        n_sparse, 512, n_embd});
                    gpu->qsa_norm_rope_q({q_raw, static_cast<const float *>(gl.idx_q_norm.data()),
                                          rope_cos, rope_sin, q_idx, n_sparse, q_pos0, eps});
                    gpu->qsa_block_scores({q_idx, static_cast<const float *>(gl.idx_pooled.data()),
                                           scores, n_sparse, q_pos0, max_blocks, max_blocks});
                    gpu->qsa_select_topk({scores, ids, n_sparse, q_pos0, max_blocks, 2051});
                    for (size_t i = 0; i < n_sparse; ++i) {
                        const size_t t = n_dense + i;
                        gpu->qsa_sparse_attn({qbuf + t * qw, ids + i * 2051, dk_cache, dv_cache,
                                              pattn + t * qw, 1, q_pos0 + i, 2051, n_ctx,
                                              n_head, n_head_kv, head_dim, scale, cfg.gpu_kv_dtype,
                                              dks, dvs,
                                              static_cast<float *>(gpu_qsa_attn_scratch.data())});
                    }
                }
                gpu->sigmoid_mul(pattn, phc_gate, T * qw);
                gemm_rows(gl.to, n_embd, qw, block_out, gl.wo.data(), pattn);
                combine_rms(block_out, phc_lo, hc_rank,
                            static_cast<const float *>(gl.hc_ffn_norm.data()));
                hc_norm_ready = true;
                ++attn_idx;
                vadd(vt_attn, vtb0);
            } else {
                gemm_rows(gl.t_gdn_qkv, conv_dim + ssm_d_inner, n_embd, bcx,
                          gl.gdn_qkv.data(), norm);
                float * d_hist = static_cast<float *>(gpu_gdn_conv_hist.data()) +
                                 gdn_idx * (ssm_d_conv - 1) * conv_dim;
                float * d_state = static_cast<float *>(gpu_gdn_state.data()) +
                                  gdn_idx * ssm_dt_rank * ssm_d_state * ssm_d_state;
                gpu->gemv_bf16_f32_multi(T, 2 * ssm_dt_rank, n_embd, spr, spr_stride,
                                         gl.ssm_beta.data(), norm);
                gpu->gdn_decode_multi(
                    T, bcx, qkv_stride, d_hist,
                    static_cast<const float *>(gl.ssm_conv1d.data()),
                    static_cast<float *>(gpu_pgdn_conv.data()),
                    spr + ssm_dt_rank, spr,
                    static_cast<const float *>(gl.ssm_dt_bias.data()),
                    static_cast<const float *>(gl.ssm_a.data()),
                    bcx + conv_dim,
                    static_cast<const float *>(gl.ssm_norm.data()),
                    d_state, pattn, ssm_n_group, ssm_dt_rank, ssm_d_state,
                    ssm_d_conv - 1, eps, spr_stride, qkv_stride);
                gemm_rows(gl.t_ssm_out, n_embd, ssm_d_inner, block_out, gl.ssm_out.data(), pattn);
                combine_rms(block_out, phc_lo, hc_rank,
                            static_cast<const float *>(gl.hc_ffn_norm.data()));
                hc_norm_ready = true;
                ++gdn_idx;
                vadd(vt_gdn, vtb0);
            }

            const auto vth1 = vtick();
            hc_mix_multi(gl.hc_ffn_norm, gl.hc_ffn_down, gl.t_hc_ffn_down,
                         gl.hc_ffn_up, gl.t_hc_ffn_up, norm, true, hc_norm_ready);
            hc_norm_ready = false;
            vadd(vt_hc, vth1);

            float * ddown = block_out;
            const auto vtm0 = vtick();
            if (L.moe) {
                MoeGpuMultiArgs ma{};
                ma.tokens = T;
                ma.n_expert = n_expert; ma.n_expert_used = n_expert_used;
                ma.n_embd = n_embd; ma.n_ff_exp = n_ff_exp;
                ma.t_ge = gl.t_ge; ma.t_ue = gl.t_ue; ma.t_de = gl.t_de;
                ma.sigmoid_gate = sigmoid_gate;
                ma.gate_inp = static_cast<const float *>(gl.gate_inp.data());
                ma.exp_probs_b = gl.exp_probs_b.valid() ? static_cast<const float *>(gl.exp_probs_b.data()) : nullptr;
                ma.exp_gate_ptrs = static_cast<const void * const *>(gl.exp_gate_ptrs.data());
                ma.exp_up_ptrs = static_cast<const void * const *>(gl.exp_up_ptrs.data());
                ma.exp_down_ptrs = static_cast<const void * const *>(gl.exp_down_ptrs.data());
                ma.d_in = norm;
                ma.d_out = ddown;
                ma.d_aq = daq;
                ma.workspace = gpu_verify_moe.data();
                ma.workspace_bytes = gpu_verify_moe_bytes;
                ma.min_weight = cfg.moe_min_weight_value();
                gpu->moe_gpu_layer_multi(ma);
                if (!gpu->gemv_f32_multi(T, 1, n_embd, shexp_logit, 1,
                                         static_cast<const float *>(gl.shexp_gate_inp.data()),
                                         norm)) {
                    for (size_t t = 0; t < T; ++t)
                        gpu->gemv_f32({1, n_embd, shexp_logit + t,
                                       static_cast<const float *>(gl.shexp_gate_inp.data()),
                                       norm + t * n_embd});
                }
                vadd(vt_moe, vtm0);
                const auto vts0 = vtick();
                gpu->shexp_gate_up_silu_q8_0_multi(T, n_ff_exp, n_embd, ffn_g,
                                                   gl.shexp_gu.data(), norm);
                gpu->shexp_down_add_q8_0_multi(T, n_embd, n_ff_exp, ddown,
                                               gl.shexp_down.data(), ffn_g, shexp_logit);
                vadd(vt_shexp, vts0);
            } else {
                for (size_t t = 0; t < T; ++t)
                    gpu_mm(*gpu, gl.t_shexp_d, n_embd, n_ff_exp, ddown + t * n_embd,
                           gl.shexp_down.data(), norm + t * n_embd, daq);
            }
            const float * next_hc_norm = (il + 1 < n_layer)
                ? static_cast<const float *>(gpu_layers[il + 1].hc_attn_norm.data())
                : static_cast<const float *>(gpu_hc_out_norm.data());
            const auto vtc0 = vtick();
            combine_rms(ddown, phc_lo, hc_rank, next_hc_norm);
            hc_norm_ready = true;
            vadd(vt_comb, vtc0);
        }

        const auto vtf0 = vtick();
        float * final_out = spr;
        if (gpu_t_hc_out_down == 8 && gpu_t_hc_out_up == 8) {
            hc_mix_multi(gpu_hc_out_norm, gpu_hc_out_down, gpu_t_hc_out_down,
                         gpu_hc_out_up, gpu_t_hc_out_up, final_out, false, hc_norm_ready);
        } else {
            if (!hc_norm_ready) {
                gpu->hc_rms_norm_batch(
                    phc_x, static_cast<const float *>(gpu_hc_out_norm.data()), phc_xn,
                    T * kata::HC_STREAMS, n_embd, kata::HC_STREAMS, eps);
            }
            if (gpu_t_hc_out_down == 30 && gpu_t_hc_out_up == 30) {
                gpu->gemv_bf16_f32_multi(T, hc_rank, hc_dim, phc_lo, hc_rank,
                                         gpu_hc_out_down.data(), phc_xn);
                gpu->hc_silu_scale(phc_lo, T * hc_rank, hc_scale);
                gpu->gemv_bf16_f32_multi(T, hc_dim, hc_rank, phc_gate, hc_dim,
                                         gpu_hc_out_up.data(), phc_lo);
                for (size_t t = 0; t < T; ++t)
                    gpu->hc_gate_mix(phc_xn + t * hc_dim, phc_gate + t * hc_dim,
                                     final_out + t * n_embd, n_embd, kata::HC_STREAMS, hc_scale);
            } else {
                for (size_t t = 0; t < T; ++t) {
                    float * lo_t = phc_lo + t * hc_rank;
                    float * gate_t = phc_gate + t * hc_dim;
                    gpu_mm(*gpu, gpu_t_hc_out_down, hc_rank, hc_dim, lo_t,
                           gpu_hc_out_down.data(), phc_xn + t * hc_dim, daq);
                    gpu->hc_silu_scale(lo_t, hc_rank, hc_scale);
                    gpu_mm(*gpu, gpu_t_hc_out_up, hc_dim, hc_rank, gate_t,
                           gpu_hc_out_up.data(), lo_t, daq);
                    gpu->hc_gate_mix(phc_xn + t * hc_dim, gate_t, final_out + t * n_embd,
                                     n_embd, kata::HC_STREAMS, hc_scale);
                }
            }
        }

        vadd(vt_final, vtf0);
        const auto vtl0 = vtick();
        if (gpu_t_tok_embd == 12 || gpu_t_tok_embd == 13 || gpu_t_tok_embd == 14 ||
            gpu_t_tok_embd == 23) {
            gpu->quantize_q8_K_rows(final_out, daq, T, n_embd);
            gpu->gemv_q8_K_multi(gpu_t_tok_embd, T, n_vocab, n_embd, logits_multi,
                                 gpu_tok_embd.data(), daq);
        } else {
            for (size_t t = 0; t < T; ++t)
                gpu_mm(*gpu, gpu_t_tok_embd, n_vocab, n_embd, logits_multi + t * n_vocab,
                       gpu_tok_embd.data(), final_out + t * n_embd, daq);
        }
#if defined(KATA_HAS_HIP)
        {
            auto * hs = static_cast<hipStream_t>(gpu->native_stream());
            auto * d_targets = static_cast<uint32_t *>(gpu_verify_targets.data());
            for (size_t t = 0; t < T; ++t) {
                kata::hip_kernels::argmax_stage1(hs, logits_multi + t * n_vocab, n_vocab,
                                                 static_cast<float *>(gpu_argmax_bv.data()),
                                                 static_cast<uint32_t *>(gpu_argmax_bi.data()));
                kata::hip_kernels::argmax_stage2(hs,
                                                 static_cast<const float *>(gpu_argmax_bv.data()),
                                                 static_cast<const uint32_t *>(gpu_argmax_bi.data()),
                                                 128, d_targets + t);
            }
            gpu_verify_targets.download(targets, T * sizeof(uint32_t));
            gpu->synchronize();
        }
#else
        return false;
#endif
        vadd(vt_lm, vtl0);
        if (vprof) {
            const double tot = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - v_all0).count();
            std::fprintf(stderr,
                         "[verify-prof] T=%zu tot=%.2f | ple=%.2f hc=%.2f attn=%.2f gdn=%.2f "
                         "moe=%.2f shexp=%.2f comb=%.2f final=%.2f lm=%.2f\n",
                         T, tot, vt_ple, vt_hc, vt_attn, vt_gdn, vt_moe, vt_shexp, vt_comb,
                         vt_final, vt_lm);
        }
        if (mtp_ready) {
            gpu->copy_d2d(mtp_win_R.data(), phc_x, T * hc_dim * sizeof(float));
            mtp_verify_pos = pos0;
            mtp_verify_n = T;
        }
        st.pos = pos0 + T;
        if (qsa_active) qsa_next_pos = st.pos;
        return true;
    }

    void restore_verify_snapshots(ModelState & st, size_t pos0) {
        const Backend * gpu = gpu_backend();
        if (!gpu) return;
        const size_t conv_dim = 2 * ssm_n_group * ssm_d_state + ssm_d_inner;
        const size_t state_bytes = n_gdn * ssm_dt_rank * ssm_d_state * ssm_d_state * sizeof(float);
        const size_t hist_bytes = n_gdn * (ssm_d_conv - 1) * conv_dim * sizeof(float);
        const size_t ple_bytes = (n_ple_layers == 1 && gpu_ple_hist.valid())
            ? (size_t)3 * ple_ngram * (size_t)kata::HC_STREAMS * n_embd * sizeof(float) : 0;
        if (state_bytes && verify_gdn_snap.valid())
            gpu->copy_d2d(gpu_gdn_state.data(), verify_gdn_snap.data(), state_bytes);
        if (hist_bytes && verify_hist_snap.valid())
            gpu->copy_d2d(gpu_gdn_conv_hist.data(), verify_hist_snap.data(), hist_bytes);
        if (ple_bytes && verify_ple_snap.valid())
            gpu->copy_d2d(gpu_ple_hist.data(), verify_ple_snap.data(), ple_bytes);
        ple_ring = verify_ple_ring_snap;
        if (verify_qsa_pool_bytes) {
            const size_t tail_bytes = 4 * 128 * sizeof(float);
            for (size_t il = 0; il < n_layer; ++il) {
                GpuLayer & gl = gpu_layers[il];
                if (!gl.has_idx || !gl.idx_pooled_snap.valid()) continue;
                gpu->copy_d2d(gl.idx_pooled.data(), gl.idx_pooled_snap.data(),
                              verify_qsa_pool_bytes);
                gpu->copy_d2d(gl.idx_tail.data(), gl.idx_tail_snap.data(), tail_bytes);
            }
        }
        qsa_owner = &st;
        qsa_state_ok = true;
        qsa_next_pos = pos0;
    }

    const float * forward(uint32_t token, ModelState & st) {
        if (is_qwen4exp) {
            if (placement.resolved.fixed == Device::Gpu) {
                return forward_q4_gpu(token, st);
            }
            return forward_q4(token, st);
        }
        if (placement.resolved.fixed == Device::Gpu) {
            return forward_gpu(token, st);
        }
        if (st.pos >= n_ctx) throw std::runtime_error("kata: context full");
        // One record slot per MoE layer, appended as a zero row per step so a
        // partially-built step can still be identified and dropped.
        if (rec_armed) {
            rec_moe_index = 0;
            rec.resize(rec.size() + n_moe_layer * n_expert_used, 0xffffffffu);
        }
        const auto t_token0 = std::chrono::steady_clock::now();
        const size_t pos = st.pos;
        { Tick tk(&t_emb, prof); embed(token); }
        for (size_t il = 0; il < n_layer; ++il) {
            const Layer & L = layers[il];
            if (pos == dump_pos && il == 0) dump(("emb"), x.data(), n_embd);
            { Tick tk(&t_norm, prof); rms_norm(1, n_embd, norm_out.data(), x.data(), static_cast<const float *>(L.attn_norm), eps); }
            if (pos == dump_pos) dump(("norm" + std::to_string(il)).c_str(), norm_out.data(), n_embd);
            {
                Tick tk(&t_mix, prof);
                if (L.attn) {
                    Tick ta(&t_attn, prof);
                    attention(il, L, norm_out, pos);
                } else if (L.is_gdn) {
                    // Nothing CPU-side implements qwen35's Gated DeltaNet; the
                    // LFM2 branch below is shortconv and dereferences a null
                    // in_proj on these layers (it crashed in gemv_f32_avx2 with
                    // w=null before this guard).
                    throw std::runtime_error("kata: CPU decode of qwen35 GDN layers is not implemented; use the HIP backend");
                } else {
                    Tick tc(&t_conv, prof);
                    shortconv(il, L, norm_out, attn_out);
                }
            }
            if (pos == dump_pos) dump(("mixer" + std::to_string(il)).c_str(), attn_out.data(), n_embd);
#if defined(__x86_64__) || defined(__i386__)
            vec_add_inplace(x.data(), attn_out.data(), n_embd);
#else
            for (size_t j = 0; j < n_embd; ++j) x[j] += attn_out[j];
#endif

            rms_norm(1, n_embd, norm_out.data(), x.data(), static_cast<const float *>(L.ffn_norm), eps);
            if (pos == dump_pos) dump(("ffnn" + std::to_string(il)).c_str(), norm_out.data(), n_embd);
            { Tick tk(&t_ffn, prof);
              if (L.moe) moe_ffn(il, L, norm_out, ffn_down);
              else dense_ffn(il, L, norm_out, ffn_down); }
            if (pos == dump_pos) dump(("ffn" + std::to_string(il)).c_str(), ffn_down.data(), n_embd);
#if defined(__x86_64__) || defined(__i386__)
            vec_add_inplace(x.data(), ffn_down.data(), n_embd);
#else
            for (size_t j = 0; j < n_embd; ++j) x[j] += ffn_down[j];
#endif
            if (pos == dump_pos) dump(("out" + std::to_string(il)).c_str(), x.data(), n_embd);
        }
        rms_norm(1, n_embd, norm_out.data(), x.data(), static_cast<const float *>(out_norm), eps);
        { Tick tk(&t_lm, prof); mm(t_tok_embd, n_vocab, n_embd, logits.data(), tok_embd, norm_out.data()); }
        st.pos = pos + 1;
        t_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_token0).count();
        if (prof) {
            const double tot = t_emb + t_mix + t_ffn + t_lm + t_norm;
            std::fprintf(stderr, "[prof] attn_core %7.2f ms | attn_total %7.2f | conv %7.2f ms\n", t_core, t_attn, t_conv);
            std::fprintf(stderr, "[prof] mm %7.2f ms in %zu calls (%.1f us/call), quantize %5.2f ms\n", t_mm, n_mm, n_mm ? 1000.0*t_mm/n_mm : 0.0, t_q);
            std::fprintf(stderr, "[moe] router %.2f | pack %.2f | q8gather %.2f | gemm %.2f | silu+q8 %.2f | down %.2f | scatter %.2f ms"
                                 "  (buckets %zu, pairs %zu, ffn %.2f ms)\n",
                         moe_router, moe_pack, moe_q8, moe_gemm, moe_silu, moe_down, moe_scat,
                         moe_buckets, moe_pairs, t_ffn);
            std::fprintf(stderr, "[prof] total %7.2f ms | mix %7.2f (%4.1f%%) | ffn %7.2f (%4.1f%%) | lm %6.2f (%4.1f%%) | norm %5.2f (%4.1f%%) | emb %5.2f\n",
                         tot, t_mix, 100*t_mix/tot, t_ffn, 100*t_ffn/tot, t_lm, 100*t_lm/tot, t_norm, 100*t_norm/tot, t_emb);
            // Decode is whole-token: every nanosecond belongs to exactly one of
            // these five stages, so the tolerance is tight on purpose. If a new
            // per-token cost is added outside them, this fails instead of
            // silently inflating "mix".
            const StageCheck dc = check_stages(tot, t_tot, 0.02);
            print_stage_check("decode-token", dc);
            t_emb = t_mix = t_ffn = t_lm = t_norm = t_mm = t_q = 0;
            moe_buckets = moe_pairs = moe_dispatch = 0;
            t_attn = t_conv = t_core = 0; n_mm = 0;
        }
        return logits.data();
    }
};

Model::Impl::Impl(const Config & c) : cfg(c), pool(ThreadPool::default_threads(c.threads)) {
    pool.set_spin_us(c.spin_us);
}

// cfg_ is declared before p_, so the init list is safe: the config is resolved
// once and the impl is built with it.
Model::Model(Config cfg) : cfg_(resolve_config(cfg)), p_(new Impl(cfg_)) {}
Model::~Model() = default;

void Model::load(const std::string & path, size_t n_ctx, const std::string & ple_path) {
    Impl & m = *p_;
    m.file.open(path);
    m.n_ctx = n_ctx;
    const GgufFile & f = m.file;
    // general.architecture names the metadata prefix only; it is not itself a
    // model parameter, so it lives in the generic str table like any other
    // key. Reading it through architecture() fell through to the LFM2 path
    // whenever a file's first metadata key was not general.architecture.
    const std::string arch = f.str("general.architecture");
    // qwen35-family aliases: qwen4/qwen4moe/qwen35moe are the same Gated
    // DeltaNet architecture; the MoE variants add expert tensors per layer.
    const bool is_qwen_family = (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4" || arch == "qwen4moe" || arch == "qwen4exp");
    if (is_qwen_family) {
        m.is_qwen35 = true;
        m.is_qwen4exp = (arch == "qwen4exp");
        // Metadata keys carry the file's own arch string; "qwen35." keeps
        // working for existing dense models since arch == "qwen35" there.
        const std::string k = arch + ".";
        m.n_embd = f.u32(k + "embedding_length");
        const uint32_t total_blks = f.u32(k + "block_count");
        const uint32_t mtp = f.has_key(k + "nextn_predict_layers") ? f.u32(k + "nextn_predict_layers") : 0;
        m.n_layer = total_blks > mtp ? (total_blks - mtp) : total_blks;
        m.n_head = f.u32(k + "attention.head_count");
        m.n_head_kv = f.u32(k + "attention.head_count_kv");
        m.n_ff = f.has_key(k + "feed_forward_length") ? f.u32(k + "feed_forward_length") : 0;
        m.head_dim = f.u32(k + "attention.key_length");
        m.rotary_dim = f.has_key(k + "rope.dimension_count") ? f.u32(k + "rope.dimension_count") : 64;
        m.eps = f.f32(k + "attention.layer_norm_rms_epsilon");
        m.rope_base = f.f32(k + "rope.freq_base");
        m.ssm_d_conv = f.u32(k + "ssm.conv_kernel");
        m.ssm_d_state = f.u32(k + "ssm.state_size");
        m.ssm_n_group = f.u32(k + "ssm.group_count");
        m.ssm_dt_rank = f.u32(k + "ssm.time_step_rank");
        m.ssm_d_inner = f.u32(k + "ssm.inner_size");
        m.full_attn_interval = f.has_key(k + "full_attention_interval") ? f.u32(k + "full_attention_interval") : 4;
        m.l_cache = m.ssm_d_conv;
        // MoE metadata: present in qwen4moe-style files, absent in dense
        // qwen35 (stays n_expert=0, dense FFN, unchanged behaviour).
        if (f.has_key(k + "expert_count")) {
            m.n_expert = f.u32(k + "expert_count");
            m.n_expert_used = f.has_key(k + "expert_used_count") ? f.u32(k + "expert_used_count") : 0;
            m.n_ff_exp = f.has_key(k + "expert_feed_forward_length") ? f.u32(k + "expert_feed_forward_length") : 0;
            // qwen4exp defaults to SOFTMAX gating (llama.cpp qwen4exp.cpp:1252) when
            // expert_gating_func metadata is omitted; other families default to sigmoid.
            if (m.is_qwen4exp) m.sigmoid_gate = false;
            if (f.has_key(k + "expert_gating_func")) m.sigmoid_gate = f.u32(k + "expert_gating_func") == 2;
            if (m.n_expert_used == 0 || m.n_expert_used > m.n_expert)
                throw std::runtime_error("kata: invalid n_expert_used: " + std::to_string(m.n_expert_used));
        } else {
            m.n_expert = 0; m.n_expert_used = 0; m.n_ff_exp = 0;
        }
        // Split-K decode now covers head_dim up to 256 for every KV dtype
        // (T2.1), so Int8/Int4 stay enabled for qwen35 head_dim 128/256.
        if (m.head_dim > 256 && (m.cfg.gpu_kv_dtype == KvDtype::Int4 || m.cfg.gpu_kv_dtype == KvDtype::Int8)) {
            m.cfg.gpu_kv_dtype = KvDtype::Fp16;
        }
    } else {
        m.n_embd = f.u32("lfm2moe.embedding_length");
        m.n_layer = f.u32("lfm2moe.block_count");
        m.n_head = f.u32("lfm2moe.attention.head_count");
        m.n_ff = f.u32("lfm2moe.feed_forward_length");
        m.n_expert = f.u32("lfm2moe.expert_count");
        m.n_expert_used = f.u32("lfm2moe.expert_used_count");
        m.n_ff_exp = f.u32("lfm2moe.expert_feed_forward_length");
        m.eps = f.f32("lfm2moe.attention.layer_norm_rms_epsilon");
        m.rope_base = f.f32("lfm2moe.rope.freq_base");
        if (f.has_key("lfm2moe.shortconv.l_cache")) m.l_cache = f.u32("lfm2moe.shortconv.l_cache");
        if (f.has_key("lfm2moe.expert_gating_func")) m.sigmoid_gate = f.u32("lfm2moe.expert_gating_func") == 2;

        if (m.l_cache == 0) throw std::runtime_error("kata: l_cache must be positive");
        if (m.n_expert_used == 0 || m.n_expert_used > m.n_expert)
            throw std::runtime_error("kata: invalid n_expert_used: " + std::to_string(m.n_expert_used));
        if (m.n_head == 0 || m.n_embd % m.n_head != 0)
            throw std::runtime_error("kata: n_embd must be divisible by n_head");
        m.head_dim = m.n_embd / m.n_head;
        m.rotary_dim = m.head_dim;
    }

    const GgufTensor * te = f.find("token_embd.weight");
    if (!te) throw std::runtime_error("kata: missing token_embd.weight");
    m.tok_embd = f.data(*te);
    m.t_tok_embd = te->type;
    m.n_vocab = te->dims[1];
    if (m.is_qwen4exp) {
        // Hyper-connections replace the output norm: the head mixes the 4
        // residual streams with its own low-rank HC block (ref :576-583).
        m.hc_out_norm = require(f, "output_hc_norm.weight");
        m.hc_out_down = require(f, "output_hc_down.weight"); m.t_hc_out_down = type_of(f, "output_hc_down.weight");
        m.hc_out_up = require(f, "output_hc_up.weight"); m.t_hc_out_up = type_of(f, "output_hc_up.weight");
        // output_hc_down.weight is [HC*D, hc_rank] (no inject rows); blk.0.hc_attn_down_inject is [HC*D, hc_rank+HC].
        m.hc_rank = f.has_key("qwen4exp.hyper_connection.low_rank")
            ? (size_t)f.u32("qwen4exp.hyper_connection.low_rank")
            : (size_t)f.find("output_hc_down.weight")->dims[1];
        m.out_w = require(f, "output.weight"); m.t_out_w = type_of(f, "output.weight");
    } else {
        m.out_norm = f.find("output_norm.weight") ? require(f, "output_norm.weight") : require(f, "token_embd_norm.weight");
    }
    if (!m.is_qwen35) {
        // k/v projections are the only place the kv-head count shows up as a shape.
        for (size_t il = 0; il < m.n_layer; ++il) {
            if (const GgufTensor * t = f.find("blk." + std::to_string(il) + ".attn_k.weight")) {
                if (t->dims[1] % m.head_dim != 0)
                    throw std::runtime_error("kata: attn_k dim not divisible by head_dim");
                m.n_head_kv = t->dims[1] / m.head_dim;
                break;
            }
        }
        if (m.n_head_kv == 0) throw std::runtime_error("kata: no attention layer found");
    }

    m.layers.resize(m.n_layer);
    for (size_t il = 0; il < m.n_layer; ++il) {
        Layer & L = m.layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (m.is_qwen4exp) {
            // Hyper-connections replace attn_norm/ffn_norm with per-side HC
            // mix blocks (ref :360-428); there is nothing else to load here.
            L.hc_attn_norm = require(f, p + "hc_attn_norm.weight");
            L.hc_attn_down = require(f, p + "hc_attn_down_inject.weight"); L.t_hc_attn_down = type_of(f, p + "hc_attn_down_inject.weight");
            L.hc_attn_up = require(f, p + "hc_attn_up.weight"); L.t_hc_attn_up = type_of(f, p + "hc_attn_up.weight");
            L.hc_ffn_norm = require(f, p + "hc_ffn_norm.weight");
            L.hc_ffn_down = require(f, p + "hc_ffn_down_inject.weight"); L.t_hc_ffn_down = type_of(f, p + "hc_ffn_down_inject.weight");
            L.hc_ffn_up = require(f, p + "hc_ffn_up.weight"); L.t_hc_ffn_up = type_of(f, p + "hc_ffn_up.weight");
        } else {
            L.attn_norm = require(f, p + "attn_norm.weight");
            L.ffn_norm = require(f, p + (m.is_qwen35 ? "post_attention_norm.weight" : "ffn_norm.weight"));
        }
        L.attn = m.is_qwen35 ? (((il + 1) % m.full_attn_interval) == 0) : (f.find(p + "attn_q.weight") != nullptr);
        L.is_gdn = m.is_qwen35 && !L.attn;
        // Tensor presence decides, not arch: qwen35-family layers can be MoE
        // (GDN + MoE are orthogonal ? a GDN layer still has an expert MLP).
        L.moe = (f.find(p + "ffn_gate_inp.weight") != nullptr);
        if (L.attn) {
            if (m.is_qwen4exp && f.find(p + "indexer.q_proj.weight") != nullptr &&
                m.n_embd == 2048 && m.n_head == 16 && m.n_head_kv == 2 &&
                m.head_dim == 256 && m.rotary_dim == 64) {
                L.idx_q_proj = require(f, p + "indexer.q_proj.weight"); L.t_idx_q_proj = type_of(f, p + "indexer.q_proj.weight");
                L.idx_k_proj = require(f, p + "indexer.k_proj.weight"); L.t_idx_k_proj = type_of(f, p + "indexer.k_proj.weight");
                L.idx_q_norm = require(f, p + "indexer.q_norm.weight");
                L.idx_k_norm = require(f, p + "indexer.k_norm.weight");
                if (L.t_idx_q_proj != 30 || L.t_idx_k_proj != 30)
                    throw std::runtime_error("kata: qwen4exp indexer projections must be BF16");
                L.has_idx = true;
            }
            L.wq = require(f, p + "attn_q.weight"); L.tq = type_of(f, p + "attn_q.weight");
            L.wk = require(f, p + "attn_k.weight"); L.tk = type_of(f, p + "attn_k.weight");
            L.wv = require(f, p + "attn_v.weight"); L.tv = type_of(f, p + "attn_v.weight");
            L.wo = require(f, p + "attn_output.weight"); L.to = type_of(f, p + "attn_output.weight");
            L.q_norm = require(f, p + "attn_q_norm.weight");
            L.k_norm = require(f, p + "attn_k_norm.weight");
        } else if (L.is_gdn) {
            if (m.is_qwen4exp) {
                // qwen4exp merges qkv+gate into one projection and beta+alpha
                // into another; the gate z is the tail of the merged output.
                L.gdn_qkv = require(f, p + "attn_qkv_gate.weight"); L.t_gdn_qkv = type_of(f, p + "attn_qkv_gate.weight");
                L.ssm_beta_alpha = require(f, p + "ssm_beta_alpha.weight"); L.t_ssm_beta_alpha = type_of(f, p + "ssm_beta_alpha.weight");
            } else {
                L.gdn_qkv = require(f, p + "attn_qkv.weight"); L.t_gdn_qkv = type_of(f, p + "attn_qkv.weight");
                L.gdn_gate = require(f, p + "attn_gate.weight"); L.t_gdn_gate = type_of(f, p + "attn_gate.weight");
                L.ssm_alpha = require(f, p + "ssm_alpha.weight"); L.t_ssm_alpha = type_of(f, p + "ssm_alpha.weight");
                L.ssm_beta = require(f, p + "ssm_beta.weight"); L.t_ssm_beta = type_of(f, p + "ssm_beta.weight");
            }
            // Outside the branch on purpose: this counter sizes gdn_state and
            // gdn_hist, and a qwen35-only run left it at 0, so every GDN layer
            // indexed slice 0 of empty vectors (the dense Qwen3.8 prefill
            // crashed in the shortconv path because n_gdn was 0 as well).
            L.gdn_idx = m.n_gdn++;
            L.ssm_conv1d = require(f, p + "ssm_conv1d.weight");
            L.ssm_dt_bias = require(f, p + "ssm_dt.bias");
            L.ssm_a = require(f, p + "ssm_a");
            L.ssm_norm = require(f, p + "ssm_norm.weight");
            L.ssm_out = require(f, p + "ssm_out.weight"); L.t_ssm_out = type_of(f, p + "ssm_out.weight");
        } else {
            L.conv = require(f, p + "shortconv.conv.weight");
            {
                const float * ck = static_cast<const float *>(L.conv);
                L.conv_soa.resize(m.l_cache * m.n_embd);
                for (size_t e = 0; e < m.n_embd; ++e) {
                    for (size_t t = 0; t < m.l_cache; ++t) {
                        L.conv_soa[t * m.n_embd + e] = ck[e * m.l_cache + t];
                    }
                }
            }
            L.in_proj = require(f, p + "shortconv.in_proj.weight"); L.t_in = type_of(f, p + "shortconv.in_proj.weight");
            L.out_proj = require(f, p + "shortconv.out_proj.weight"); L.t_out = type_of(f, p + "shortconv.out_proj.weight");
        }
        if (L.moe) {
            L.gate_inp = require(f, p + "ffn_gate_inp.weight");
            // exp_probs_b is optional: qwen4exp ships no router bias.
            L.exp_probs_b = f.find(p + "exp_probs_b.bias") ? require(f, p + "exp_probs_b.bias") : nullptr;
            L.gate_exps = require(f, p + "ffn_gate_exps.weight"); L.t_ge = type_of(f, p + "ffn_gate_exps.weight");
            L.up_exps = require(f, p + "ffn_up_exps.weight"); L.t_ue = type_of(f, p + "ffn_up_exps.weight");
            L.down_exps = require(f, p + "ffn_down_exps.weight"); L.t_de = type_of(f, p + "ffn_down_exps.weight");
            if (m.is_qwen4exp) {
                // Shared expert, added on top of the routed sum with a
                // per-token sigmoid gate (ref :1265-1274).
                L.gate_inp_shexp = require(f, p + "ffn_gate_inp_shexp.weight");
                L.gate_shexp = require(f, p + "ffn_gate_shexp.weight"); L.t_shexp_g = type_of(f, p + "ffn_gate_shexp.weight");
                L.up_shexp = require(f, p + "ffn_up_shexp.weight"); L.t_shexp_u = type_of(f, p + "ffn_up_shexp.weight");
                L.down_shexp = require(f, p + "ffn_down_shexp.weight"); L.t_shexp_d = type_of(f, p + "ffn_down_shexp.weight");
            }
        } else {
            L.gate = require(f, p + "ffn_gate.weight"); L.tg = type_of(f, p + "ffn_gate.weight");
            L.up = require(f, p + "ffn_up.weight"); L.tu = type_of(f, p + "ffn_up.weight");
            L.down = require(f, p + "ffn_down.weight"); L.td = type_of(f, p + "ffn_down.weight");
        }
    }
    // Counted AFTER L.moe is assigned: doing it next to the metadata reads (or
    // right after resize) saw all-false layers, so n_moe_layer stayed 0 and the
    // routing record silently produced nothing (EXP-0078).
    m.n_moe_layer = 0;
    for (const Layer & L : m.layers) if (L.moe) ++m.n_moe_layer;
    n_moe_layer_ = m.n_moe_layer;

    if (m.is_qwen4exp) {
        // PLE (per-layer embeddings, blk.1 only, ref :1311-1514). Wired only
        // when both the qwen4exp.ple.* metadata and the 10.7 GiB
        // per_layer_token_embd gather table are present; the dense n-gram
        // hash + dilated conv math runs on CPU behind this switch.
        const std::string pk = "qwen4exp.ple.";
        const GgufFile * ple_src = &f;
        const GgufTensor * ple_t = f.find("per_layer_token_embd.weight");
        if (!ple_t && !ple_path.empty()) {
            m.ple_file.open(ple_path);
            ple_src = &m.ple_file;
            ple_t = m.ple_file.find("per_layer_token_embd.weight");
        }
        const bool meta = f.has_key(pk + "layers") && f.has_key(pk + "ngram_size") &&
                          f.has_key(pk + "heads_per_ngram") && f.has_key(pk + "layer_multipliers") &&
                          f.has_key(pk + "head_offsets") && f.has_key(pk + "head_vocab_sizes");
        if (meta && !ple_t)
            throw std::runtime_error("kata: qwen4exp PLE table missing; pass --ple-gguf <file with per_layer_token_embd.weight>");
        if (ple_t && meta) {
            m.ple_tok_embd = ple_src->data(*ple_t);
            m.t_ple_tok_embd = ple_t->type;
            m.ple_head_dim = (uint32_t)ple_t->dims[0];
            m.ple_layers = f.get_i64_array(pk + "layers");
            m.ple_ngram = f.u32(pk + "ngram_size");
            const uint32_t per_gram = f.u32(pk + "heads_per_ngram");
            m.ple_per_gram = per_gram;
            m.ple_n_heads = per_gram * std::max<size_t>(1, m.ple_ngram - 1);
            m.ple_mult = f.get_i64_array(pk + "layer_multipliers");
            m.ple_off = f.get_i64_array(pk + "head_offsets");
            m.ple_vocab = f.get_i64_array(pk + "head_vocab_sizes");
            m.ple_eos = f.has_key(pk + "eos_token_id") ? (int32_t)f.u32(pk + "eos_token_id") : -1;
            if (m.ple_mult.size() < m.ple_ngram || m.ple_off.size() < m.ple_n_heads ||
                m.ple_vocab.size() < m.ple_n_heads)
                throw std::runtime_error("kata: qwen4exp.ple.* metadata size mismatch");
            for (int64_t li : m.ple_layers)
                if (li >= 0 && (size_t)li < m.n_layer) {
                    Layer & PL = m.layers[li];
                    const std::string pp = "blk." + std::to_string(li) + ".";
                    PL.ple_key = require(f, pp + "ple_key.weight"); PL.t_ple_key = type_of(f, pp + "ple_key.weight");
                    PL.ple_value = require(f, pp + "ple_value.weight"); PL.t_ple_value = type_of(f, pp + "ple_value.weight");
                    PL.ple_norm_key = require(f, pp + "ple_norm_key.weight");
                    PL.ple_norm_query = require(f, pp + "ple_norm_query.weight");
                    PL.ple_norm_conv = require(f, pp + "ple_norm_conv.weight");
                    PL.ple_conv1d = require(f, pp + "ple_conv1d.weight"); PL.t_ple_conv1d = type_of(f, pp + "ple_conv1d.weight");
                    ++m.n_ple_layers;
                }
            m.ple_active = m.n_ple_layers > 0;
        }
    }

    m.dump_dir = m.cfg.dump_dir;
    m.prof = m.cfg.profile;
    m.router_log = m.cfg.router_log;

    // Compute exact byte footprint from GGUF tensor sizes and resolve placement
    // loudly (ADR 0002 rule 2) before allocating caches.
    ModelMemoryProfile mem_prof;
    mem_prof.n_ctx = m.n_ctx;
    mem_prof.n_moe_layers = m.n_moe_layer;
    mem_prof.n_experts_per_layer = m.n_expert;
    size_t n_attn_layers = 0;
    for (const Layer & L : m.layers) {
        if (L.attn) ++n_attn_layers;
    }
    const Backend * gpu_kv = gpu_backend();
    const size_t kv_per_head_dim_bytes = (gpu_kv && m.cfg.gpu_kv_dtype == KvDtype::Int4)
        ? ((m.n_head_kv * m.head_dim) / 2)
        : (m.n_head_kv * m.head_dim * ((gpu_kv && m.cfg.gpu_kv_dtype == KvDtype::Int8) ? 1
            : ((gpu_kv && m.cfg.gpu_kv_dtype == KvDtype::Fp16) ? 2 : sizeof(float))));
    const size_t kv_scale_per_tok = (gpu_kv && (m.cfg.gpu_kv_dtype == KvDtype::Int8 || m.cfg.gpu_kv_dtype == KvDtype::Int4))
        ? (m.n_head_kv * m.head_dim / 32) * sizeof(uint16_t) : 0;
    mem_prof.kv_bytes_per_token = n_attn_layers * 2 * (kv_per_head_dim_bytes + kv_scale_per_tok);
    {
        const size_t prefill_cap = std::min<size_t>(std::max<size_t>(m.ubatch ? m.ubatch : 512, 1), 2048);
        const size_t conv_bytes = m.n_layer * (m.l_cache > 1 ? m.l_cache - 1 : 0) * m.n_embd * sizeof(float);
        const size_t decode_scratch = 16ULL * 1024 * 1024;
        const size_t ffn_width = std::max(m.n_ff, m.n_ff_exp);
        const size_t prefill_fixed = prefill_cap * (m.n_embd * 8 + m.n_head * m.head_dim * 2 +
                                                    2 * m.n_head_kv * m.head_dim + 2 * ffn_width) * sizeof(float);
        const size_t prefill_moe = (m.n_moe_layer > 0)
            ? prefill_cap * m.n_expert_used * (m.n_ff_exp * 2 + m.n_embd * 2) * sizeof(float)
            : 0;
        const size_t rope_bytes = 2 * m.n_ctx * (m.head_dim >> 1) * sizeof(float);
        mem_prof.scratch_bytes = conv_bytes + decode_scratch + prefill_fixed + prefill_moe + rope_bytes;
    }
    const Backend * gpu = gpu_backend();
    if (m.is_qwen4exp) {
        // GDN history/state are model-owned device buffers, not GGUF tensors.
        // Account for their real 32 MB footprint before choosing expert residency.
        const size_t conv_dim = 2 * m.ssm_n_group * m.ssm_d_state + m.ssm_d_inner;
        const size_t gdn_layers = m.n_layer - (m.n_layer + 3) / 4;
        mem_prof.scratch_bytes += gdn_layers * (
            (m.ssm_d_conv - 1) * conv_dim * sizeof(float) +
            m.ssm_dt_rank * m.ssm_d_state * m.ssm_d_state * sizeof(float));
        // QSA persistent pooled keys and shared prefill scratch live on the GPU
        // but were absent from this profile; include them so auto placement at
        // 128K/512K cannot admit a plan that alloc later rejects.
        size_t n_qsa = 0;
        for (const Layer & L : m.layers) {
            if (L.attn && L.has_idx) ++n_qsa;
        }
        if (n_qsa > 0) {
            const size_t prefill_cap = std::min<size_t>(std::max<size_t>(m.ubatch ? m.ubatch : 512, 1), 2048);
            const size_t max_blocks = (m.n_ctx + 3) / 4 + 2;
            mem_prof.scratch_bytes += n_qsa * (max_blocks * 128 + 4 * 128) * sizeof(float);
            mem_prof.scratch_bytes += prefill_cap * (128 + 512 + 512 + max_blocks + 2051 + m.n_embd) * sizeof(float);
            mem_prof.scratch_bytes += m.n_head * 128 * (m.head_dim + 2) * sizeof(float);
        }
    }
    // Mixed Qwen4 quants make expert slabs layer-dependent. Sum gate+up+down
    // exactly once per (layer, expert), rather than averaging over all tensors.
    std::vector<size_t> qwen4_layer_exp_bytes(m.n_layer, 0);
    for (const GgufTensor & t : f.tensors()) {
        // qwen4exp keeps token_embd, per_layer_token_embd (10.7 GiB), PLE
        // projections, indexer, and blk.>=n_layer (MTP draft layer) on CPU,
        // so exclude them from GPU VRAM accounting.
        if (m.is_qwen4exp) {
            if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") continue;
            if (t.name.find(".ple_") != std::string::npos || t.name.find(".indexer.") != std::string::npos) continue;
            if (t.name.rfind("blk.", 0) == 0) {
                const size_t dot = t.name.find('.', 4);
                if (dot != std::string::npos) {
                    const size_t il = std::stoull(t.name.substr(4, dot - 4));
                    if (il >= m.n_layer) continue;
                }
            }
        }
        const size_t t_bytes = gpu ? m.repacked_type_bytes(*gpu, t.type, t.n_bytes) : t.n_bytes;
        const bool is_exp = t.name.find("ffn_gate_exps.weight") != std::string::npos ||
                            t.name.find("ffn_up_exps.weight") != std::string::npos ||
                            t.name.find("ffn_down_exps.weight") != std::string::npos;
        if (is_exp) {
            if (m.n_expert > 0) {
                mem_prof.expert_bytes += t_bytes / m.n_expert;
                if (m.is_qwen4exp && t.name.rfind("blk.", 0) == 0) {
                    const size_t il = std::stoull(t.name.substr(4, t.name.find('.', 4) - 4));
                    if (il < qwen4_layer_exp_bytes.size())
                        qwen4_layer_exp_bytes[il] += t_bytes / m.n_expert;
                }
            }
        } else {
            mem_prof.fixed_bytes += t_bytes;
        }
    }
    if (m.n_moe_layer > 0) mem_prof.expert_bytes /= m.n_moe_layer;
    if (m.is_qwen4exp && m.n_expert > 0) {
        mem_prof.expert_bytes_by_index.resize(mem_prof.total_experts());
        for (size_t il = 0; il < m.n_moe_layer; ++il)
            std::fill(mem_prof.expert_bytes_by_index.begin() + il * m.n_expert,
                      mem_prof.expert_bytes_by_index.begin() + (il + 1) * m.n_expert,
                      qwen4_layer_exp_bytes[il]);
    }
    const DeviceCaps caps = gpu ? gpu->device_caps() : DeviceCaps{};
    m.placement = resolve_placement(m.cfg.placement, mem_prof, caps);

    m.alloc();
    m.alloc_gpu();
    m.load_mtp();
    m.alloc_gdn_predequant();
    n_vocab_ = m.n_vocab;
    n_embd_ = m.n_embd;
    n_layer_ = m.n_layer;
    n_expert_ = m.n_expert;
}

void Model::reset() {
    Impl & m = *p_;
    std::fill(m.k_cache.begin(), m.k_cache.end(), 0.0f);
    std::fill(m.v_cache.begin(), m.v_cache.end(), 0.0f);
    std::fill(m.v_q.begin(), m.v_q.end(), 0);
    std::fill(m.v_scale.begin(), m.v_scale.end(), 0);
    std::fill(m.conv_state.begin(), m.conv_state.end(), 0.0f);
    if (m.gpu_k_cache.valid()) m.gpu_k_cache.zero();
    if (m.gpu_v_cache.valid()) m.gpu_v_cache.zero();
    if (m.gpu_conv_state.valid()) m.gpu_conv_state.zero();
    if (m.gpu_gdn_conv_hist.valid()) m.gpu_gdn_conv_hist.zero();
    if (m.gpu_gdn_state.valid()) m.gpu_gdn_state.zero();
    if (m.gpu_ple_hist.valid()) m.gpu_ple_hist.zero();
    if (m.mtp_ready) {
        m.mtp_pred_valid = false;
        m.mtp_verify_pos = SIZE_MAX;
        m.mtp_verify_n = 0;
        m.mtp_k_cache.zero();
        m.mtp_v_cache.zero();
    }
    if (m.is_qwen4exp) {
        // CPU GDN conv history, SSM state and the PLE n-gram window all reset
        // together; the PLE ring re-initialises to EOS-filled like alloc().
        std::fill(m.gdn_hist.begin(), m.gdn_hist.end(), 0.0f);
        std::fill(m.gdn_state.begin(), m.gdn_state.end(), 0.0f);
        std::fill(m.ple_hist.begin(), m.ple_hist.end(), 0.0f);
        std::fill(m.ple_ring.begin(), m.ple_ring.end(),
                  m.ple_eos >= 0 ? (uint32_t)m.ple_eos : 0);
    }
}

std::vector<float> Model::save_conv_state() const {
    const Impl & m = *p_;
    const size_t n_floats = m.n_layer * (m.l_cache > 1 ? m.l_cache - 1 : 0) * m.n_embd;
    std::vector<float> snap(n_floats, 0.0f);
    if (n_floats == 0) return snap;
    if (m.gpu_conv_state.valid()) {
        m.gpu_conv_state.download(snap.data(), n_floats * sizeof(float));
    } else if (m.conv_state.size() >= n_floats) {
        std::memcpy(snap.data(), m.conv_state.data(), n_floats * sizeof(float));
    }
    return snap;
}

void Model::restore_conv_state(const std::vector<float> & snap) {
    Impl & m = *p_;
    const size_t n_floats = m.n_layer * (m.l_cache > 1 ? m.l_cache - 1 : 0) * m.n_embd;
    if (n_floats == 0 || snap.size() < n_floats) return;
    if (m.gpu_conv_state.valid()) {
        m.gpu_conv_state.upload(snap.data(), n_floats * sizeof(float));
    } else if (m.conv_state.size() >= n_floats) {
        std::memcpy(m.conv_state.data(), snap.data(), n_floats * sizeof(float));
    }
}

const float * Model::forward(uint32_t token, ModelState & st) { return p_->forward(token, st); }
std::string Model::placement_summary() const { return p_->placement.describe(); }

void Model::heatmap_start() {
    Impl & m = *p_;
    m.heat.assign(m.n_layer * m.n_expert, 0);
}

void Model::routing_record_start() {
    Impl & m = *p_;
    m.rec.clear();
    m.rec_moe_index = 0;
    m.rec_armed = true;
}

std::vector<Model::TokenRouting> Model::routing_record_take() {
    Impl & m = *p_;
    const size_t per_step = m.n_moe_layer * m.n_expert_used;
    std::vector<TokenRouting> out;
    if (per_step == 0) { m.rec.clear(); return out; }
    out.reserve(m.rec.size() / per_step);
    for (size_t off = 0; off + per_step <= m.rec.size(); off += per_step) {
        TokenRouting r;
        r.expert.assign(m.rec.begin() + off, m.rec.begin() + off + per_step);
        r.n_moe_layer = m.n_moe_layer;
        r.n_expert_used = m.n_expert_used;
        // A step that did not fill every slot is incomplete; drop it rather
        // than report a token that chose no expert in some layer.
        if (std::find(r.expert.begin(), r.expert.end(), 0xffffffffu) != r.expert.end()) continue;
        out.push_back(std::move(r));
    }
    m.rec.clear();
    m.rec_armed = false;
    return out;
}

std::vector<uint64_t> Model::heatmap_take() {
    Impl & m = *p_;
    std::vector<uint64_t> out = m.heat;
    m.heat.clear();
    return out;
}



double Model::perplexity(const uint32_t * tokens, size_t n, size_t n_ctx_chunk, size_t * counted) {
    if (n < 2) return 0.0;
    if (n_ctx_chunk < 2) throw std::runtime_error("kata: perplexity chunk too small");
    n_ctx_chunk = std::min(n_ctx_chunk, p_->n_ctx);
    ModelState st;
    double sum_nll = 0.0;
    size_t cnt = 0;
    // While the text fits one window the context is never cut, which is the
    // only way the number is comparable between two builds. Longer inputs are
    // scored in independent windows and the cuts cost real probability, so keep
    // the benchmark text inside the window.
    for (size_t start = 0; start < n; start += n_ctx_chunk) {
        const size_t end = std::min(n, start + n_ctx_chunk);
        Model::reset();
        st.pos = 0;
        for (size_t i = start; i < end; ++i) {
            const float * lg = p_->forward(tokens[i], st);
            if (i + 1 >= end) continue;         // no target inside this chunk
            // log-softmax NLL of the next token, in double to keep the sum honest
            float mx = lg[0];
            for (size_t v = 1; v < n_vocab_; ++v) mx = std::max(mx, lg[v]);
            double se = 0.0;
            for (size_t v = 0; v < n_vocab_; ++v) se += std::exp(double(lg[v]) - double(mx));
            const double lse = double(mx) + std::log(se);
            sum_nll += lse - double(lg[tokens[i + 1]]);
            ++cnt;
        }
    }
    if (counted) *counted = cnt;
    if (cnt == 0) return 0.0;
    return std::exp(sum_nll / double(cnt));
}

const float * Model::prefill(const uint32_t * tokens, size_t n, ModelState & st) {
    return p_->prefill(tokens, n, st);
}

void Model::prefill_logits(const uint32_t * tokens, size_t n, ModelState & st, float * out) {
    Impl & m = *p_;
    // A verifier only ever asks for a handful of rows, so this walks the block
    // row by row through the batch path: the m rows still share every GEMM
    // (that is where the win is), and only the lm_head is repeated, which is
    // 2.8 ms per row and would otherwise force n * n_vocab floats of extra
    // bandwidth through a cache-hostile layout anyway.
    if (n == 0) throw std::runtime_error("kata: empty prefill_logits");
    if (m.all_logits_out) throw std::runtime_error("kata: prefill_logits is not reentrant");
    m.all_logits_out = out;
    try {
        m.prefill(tokens, n, st);
    } catch (...) {
        m.all_logits_out = nullptr;
        throw;
    }
    m.all_logits_out = nullptr;
}

void Model::truncate(ModelState & st, size_t pos) {
    Impl & m = *p_;
    if (pos > st.pos) throw std::runtime_error("kata: cannot truncate forward");
    if (pos == st.pos) return;
    if (m.is_qwen4exp) {
        // GDN SSM state and the PLE n-gram window cannot be rewound cheaply
        // (the SSM state is a function of every token, and the conv_seq
        // snapshot only covers the shortconv). Fail loudly instead of
        // continuing on silently corrupted recurrent state; callers replay
        // with a fresh ModelState.
        throw std::runtime_error("kata: qwen4exp truncate requires a fresh ModelState (recurrent state is not rewindable)");
    }
    const size_t d_conv = m.l_cache - 1;
    // KV slots past `pos` are never read again before being overwritten:
    // attention only looks at n_kv = pos + 1, so nothing to do there.
    // The shortconv history is the only state that needs putting back.
    if (m.conv_seq_valid && pos >= m.conv_seq_pos0 && pos <= m.conv_seq_pos0 + m.conv_seq_rows) {
        const size_t nc = m.n_embd;
        // bx row j of conv_seq is absolute position conv_seq_pos0 - d_conv + j.
        // The state before position `pos` is bx[pos-d_conv .. pos-1].
        const size_t first = pos - m.conv_seq_pos0;   // index in conv_seq, already offset by d_conv
        for (size_t il = 0; il < m.n_layer; ++il) {
            std::memcpy(m.conv_state.data() + il * d_conv * nc,
                        m.conv_seq.data() + il * (m.ubatch + d_conv) * nc + first * nc,
                        d_conv * nc * sizeof(float));
        }
    } else {
        // Outside the snapshot window the history cannot be restored cheaply.
        // A caller that truncates further back than one chunk has to replay, so
        // fail loudly instead of continuing on a corrupted state.
        throw std::runtime_error("kata: truncate outside the last chunk is unsupported");
    }
    st.pos = pos;
}

const float * Model::verify_drafts(uint32_t last_token, ModelState & st,
                                    const std::vector<uint32_t> & drafts,
                                    std::vector<uint32_t> & accepted_out,
                                    size_t * accepted_drafts) {
    Impl & m = *p_;
    const size_t k_draft = drafts.size();
    const Backend * gpu = gpu_backend();
    const bool can_gpu = (m.placement.resolved.fixed == Device::Gpu &&
                          m.placement.resolved.kv == Device::Gpu &&
                          m.placement.resolved.router == Device::Gpu &&
                          m.all_moe_on_gpu && gpu && k_draft > 0 &&
                          st.pos + k_draft + 1 <= m.n_ctx);
    if (!can_gpu) {
        const float * lp = forward(last_token, st);
        uint32_t tok = st.gpu_argmax_token;
        if (!m.cfg.gpu_argmax || !gpu) {
            size_t best = 0;
            for (size_t v = 1; v < m.n_vocab; ++v) if (lp[v] > lp[best]) best = v;
            tok = static_cast<uint32_t>(best);
        }
        accepted_out.push_back(tok);
        return lp;
    }

    const size_t pos0 = st.pos;
    const size_t b = k_draft + 1;

    std::vector<uint32_t> verify_toks(b);
    verify_toks[0] = last_token;
    for (size_t d = 0; d < k_draft; ++d) verify_toks[1 + d] = drafts[d];

    if (m.is_qwen4exp) {
        std::vector<uint32_t> targets(b);
        if (m.verify_q4_gpu_batch(verify_toks.data(), b, st, targets.data())) {
            accepted_out.clear();
            size_t acc = 0;
            for (size_t i = 0; i <= k_draft; ++i) {
                const uint32_t target = targets[i];
                accepted_out.push_back(target);
                if (i == k_draft || target != drafts[i]) {
                    acc = i;
                    break;
                }
                acc = i + 1;
            }
            if (accepted_drafts) *accepted_drafts += acc;
            if (acc < k_draft) {
                m.restore_verify_snapshots(st, pos0);
                st.pos = pos0;
                // Re-verify the accepted prefix as one batch; T'=1 keeps the
                // serial forward (batch T=1 costs more than one decode token).
                if (acc >= 1) {
                    const size_t pt = acc + 1;
                    std::vector<uint32_t> targets2(pt);
                    if (m.verify_q4_gpu_batch(verify_toks.data(), pt, st, targets2.data())) {
                        m.gpu_verify_logits.download(m.logits.data(), m.n_vocab * sizeof(float),
                                                     acc * m.n_vocab * sizeof(float));
                        gpu->synchronize();
                        const uint32_t tok = targets2[acc];
                        accepted_out.back() = tok;
                        st.gpu_argmax_token = tok;
                        if (!m.mtp_spec_active) m.mtp_catchup_after_verify(pos0, accepted_out);
                        return m.logits.data();
                    }
                    m.restore_verify_snapshots(st, pos0);
                    st.pos = pos0;
                }
                const float * lp = nullptr;
                for (size_t i = 0; i <= acc; ++i) lp = forward(verify_toks[i], st);
                uint32_t tok = st.gpu_argmax_token;
                if (!m.cfg.gpu_argmax) {
                    size_t best = 0;
                    for (size_t v = 1; v < m.n_vocab; ++v) if (lp[v] > lp[best]) best = v;
                    tok = static_cast<uint32_t>(best);
                }
                accepted_out.back() = tok;
                st.gpu_argmax_token = tok;
                return lp;
            }
            m.gpu_verify_logits.download(m.logits.data(), m.n_vocab * sizeof(float),
                                         (b - 1) * m.n_vocab * sizeof(float));
            gpu->synchronize();
            st.gpu_argmax_token = targets[acc];
            if (!m.mtp_spec_active) m.mtp_catchup_after_verify(pos0, accepted_out);
            return m.logits.data();
        }
        // Unsupported verify window: consume only last_token as the safe serial arm.
        const float * lp = forward(last_token, st);
        uint32_t tok = st.gpu_argmax_token;
        if (!m.cfg.gpu_argmax) {
            size_t best = 0;
            for (size_t v = 1; v < m.n_vocab; ++v) if (lp[v] > lp[best]) best = v;
            tok = static_cast<uint32_t>(best);
        }
        accepted_out.push_back(tok);
        return lp;
    }

    const size_t conv_bytes = m.n_layer * (m.l_cache - 1) * m.n_embd * sizeof(float);
    if (m.gpu_conv_ring_cap < b) {
        m.gpu_conv_ring = gpu->alloc_buffer(b * conv_bytes);
        m.gpu_conv_ring_cap = b;
    }

    std::vector<uint32_t> targets(b);
    if (m.all_argmax_out) throw std::runtime_error("kata: verify_drafts is not reentrant");
    m.all_argmax_out = targets.data();
    try {
        m.prefill_gpu(verify_toks.data(), b, st);
    } catch (...) {
        m.all_argmax_out = nullptr;
        throw;
    }
    m.all_argmax_out = nullptr;

    size_t acc = 0;
    for (size_t i = 0; i <= k_draft; ++i) {
        const uint32_t target = targets[i];
        accepted_out.push_back(target);
        if (i == k_draft || target != drafts[i]) {
            acc = i;
            break;
        }
        acc = i + 1;
    }
    if (accepted_drafts) *accepted_drafts += acc;

    if (acc < k_draft) {
        gpu->copy_d2d(m.gpu_conv_state.data(),
                      static_cast<const char *>(m.gpu_conv_ring.data()) + acc * conv_bytes,
                      conv_bytes);
        gpu->synchronize();
        st.pos = pos0 + acc + 1;
    }
    st.gpu_argmax_token = targets[acc];
    return m.logits.data();
}

bool Model::mtp_active() const { return p_->mtp_ready; }

const float * Model::mtp_speculative_step(uint32_t last_token, ModelState & st, size_t k_draft,
                                          std::vector<uint32_t> & accepted_out,
                                          size_t * drafted_total,
                                          size_t * accepted_drafts) {
    Impl & m = *p_;
    const size_t pos0 = st.pos;
    if (!m.mtp_ready || !m.mtp_pred_valid || k_draft == 0) {
        std::vector<uint32_t> none;
        return verify_drafts(last_token, st, none, accepted_out, accepted_drafts);
    }
    std::vector<uint32_t> drafts;
    drafts.reserve(k_draft);
    drafts.push_back(m.mtp_pred);
    for (size_t j = 1; j < k_draft; ++j) {
        const uint32_t np = m.mtp_step(static_cast<const float *>(m.mtp_R.data()),
                                       drafts[j - 1], pos0 - 1 + j);
        drafts.push_back(np);
    }
    if (drafted_total) *drafted_total += drafts.size();
    if (m.mtp_debug) {
        std::fprintf(stderr, "[mtp-spec] pos=%zu last=%u drafts:", pos0, last_token);
        for (uint32_t d : drafts) std::fprintf(stderr, " %u", d);
        std::fprintf(stderr, "\n");
    }
    m.mtp_verify_pos = SIZE_MAX;
    m.mtp_verify_n = 0;
    m.mtp_spec_active = true;
    const float * lp = verify_drafts(last_token, st, drafts, accepted_out, accepted_drafts);
    m.mtp_spec_active = false;
    m.mtp_catchup_after_verify(pos0, accepted_out);
    return lp;
}

const float * Model::speculative_step(uint32_t last_token, ModelState & st, size_t k_draft,
                                      std::vector<uint32_t> & accepted_out,
                                      size_t * drafted_total,
                                      size_t * accepted_drafts) {
    Impl & m = *p_;
    auto argmax_fn = [&](const float * lp) -> uint32_t {
        size_t best = 0;
        for (size_t v = 1; v < m.n_vocab; ++v) {
            if (lp[v] > lp[best]) best = v;
        }
        return static_cast<uint32_t>(best);
    };

    const Backend * gpu = gpu_backend();
    const bool can_gpu_spec = (m.placement.resolved.fixed == Device::Gpu &&
                               m.placement.resolved.kv == Device::Gpu &&
                               m.placement.resolved.router == Device::Gpu &&
                               m.all_moe_on_gpu && gpu && k_draft > 0 &&
                               st.pos + k_draft + 1 <= m.n_ctx);
    if (!can_gpu_spec) {
        const float * lp = forward(last_token, st);
        accepted_out.push_back(m.cfg.gpu_argmax ? st.gpu_argmax_token : argmax_fn(lp));
        return lp;
    }

    const size_t pos0 = st.pos;
    const size_t conv_bytes = m.n_layer * (m.l_cache - 1) * m.n_embd * sizeof(float);
    gpu->copy_d2d(m.gpu_conv_snap.data(), m.gpu_conv_state.data(), conv_bytes);

    std::vector<uint32_t> drafts(k_draft);
    uint32_t cur = last_token;
    for (size_t d = 0; d < k_draft; ++d) {
        const float * dl = m.forward_gpu(cur, st, true);
        cur = m.cfg.gpu_argmax ? st.gpu_argmax_token : argmax_fn(dl);
        drafts[d] = cur;
    }
    if (drafted_total) *drafted_total += k_draft;

    gpu->copy_d2d(m.gpu_conv_state.data(), m.gpu_conv_snap.data(), conv_bytes);
    st.pos = pos0;

    return verify_drafts(last_token, st, drafts, accepted_out, accepted_drafts);
}

} // namespace kata
