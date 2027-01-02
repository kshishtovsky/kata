// Compute backend boundary.
//
// Every kernel family and device memory operation lives behind this interface so
// HIP (and later Vulkan) can plug in without duplicating Model::forward/prefill.
#pragma once

#include <cstddef>
#include <cstring>
#include <functional>

#include "kata/device.h"
#include "kata/placement.h"
#include "kata/types.h"

namespace kata {

// Normalisation along a contiguous row.
struct RmsNormArgs {
    const float * x;    // [rows * cols]
    const float * w;    // [cols], optional (nullptr = no weight)
    float * out;        // [rows * cols]
    size_t rows;
    size_t cols;
    float eps;
    // 0 (default) = one shared gamma w[0..cols) for every row, as before.
    // Non-zero = grouped norm: row r uses w + r * w_stride (e.g. w_stride == cols
    // turns one call over [HC_STREAMS, n_embd] x into what used to be HC_STREAMS
    // separate rms_norm launches in gpu_hc_mix).
    size_t w_stride = 0;
};

// Rotary position embedding applied in place to one token's head vectors.
struct RopeArgs {
    float * x;          // [n_heads * head_dim]
    size_t n_heads;
    size_t head_dim;
    size_t pos;
    float theta_base;
    // Interleaved (pairs 2i,2i+1) vs half-split (pairs i,i+head_dim/2).
    // Not interchangeable: the wrong choice keeps norms valid and quality broken.
    bool interleaved;
    const size_t * d_pos = nullptr;   // optional device-resident pos for graph replay
    const float * cos_t = nullptr;    // optional precomputed [n_ctx, head_dim/2]
    const float * sin_t = nullptr;
};

// Quantised matrix-vector products. `out[r] = dot(W[r], x)`.
struct GemvArgs {
    size_t rows;
    size_t cols;
    float * out;
    const void * w;
    const void * x;
};

// Float32 matrix-vector product: `out[r] = dot(W[r], x)`.
struct GemvF32Args {
    size_t rows;
    size_t cols;
    float * out;
    const float * w;
    const float * x;
};

// qwen4exp per-layer embedding tail for m tokens: match key/val against the
// HC streams (key and val come from cached GPU GEMM/GEMV outputs), dilated
// causal conv over the per-layer history, and add into hc_x in place.
struct PleTailArgs {
    float * hc_x;                 // [m][n_streams * n_embd], updated in place
    const float * key;            // [m][n_streams * n_embd]
    const float * val;            // [m][n_embd]
    float * xout;                 // [m][n_streams * n_embd] scratch
    float * gate;                 // [m][n_streams] scratch
    float * hist;                 // [3 * ngram][n_streams * n_embd], updated in place
    const float * norm_key;       // [n_streams * n_embd]
    const float * norm_query;     // [n_streams * n_embd]
    const float * norm_conv;      // [n_streams * n_embd]
    const uint16_t * conv1d_bf16; // [n_streams * n_embd][4]
    size_t m;
    size_t n_embd;
    size_t n_streams;
    size_t ngram;
    float eps;
};

// Weighted sum of `count` expert output vectors (EXP-0087):
// `dst[c] = (add_to_dst ? dst[c] : 0) + sum_i weights[i] * src_ptrs[i][c]`.
struct MoeWeightedSumArgs {
    size_t count;
    size_t cols;
    const float * const * src_ptrs;
    const float * weights;
    float * dst;
    bool add_to_dst = false;
};

// Quantised matrix-matrix products for prefill. `out[m * rows + r] = dot(W[r], x[m])`.
struct GemmArgs {
    size_t m;
    size_t rows;
    size_t cols;
    float * out;
    const void * w;
    const void * x;   // [m * (cols / QK_K)] block_q8_K
    void * scratch = nullptr;
};

// Batched RoPE over `m` consecutive positions starting at `pos0`.
struct RopeBatchArgs {
    float * x;        // [m * n_heads * head_dim]
    size_t m;
    size_t n_heads;
    size_t head_dim;
    size_t pos0;
    float theta_base;
    bool interleaved;
    const float * cos_t = nullptr;
    const float * sin_t = nullptr;
};

// Write `m` consecutive tokens' K and V into head-major cache [kv_head][n_ctx][head_dim].
struct WriteKvBatchArgs {
    void * k_cache;
    void * v_cache;
    size_t pos0;
    size_t m;
    size_t n_ctx;
    size_t n_kv_heads;
    size_t head_dim;
    const float * src_k;   // [m * n_kv_heads * head_dim]
    const float * src_v;   // [m * n_kv_heads * head_dim]
    KvDtype kv_dtype = KvDtype::Fp32;
    void * k_scales = nullptr;
    void * v_scales = nullptr;
};

// Causal prefill attention for `m` query rows starting at `pos0`.
struct AttnPrefillArgs {
    const float * q;        // [m * n_heads * head_dim]
    const void * k_cache;  // [n_kv_heads * n_ctx * head_dim]
    const void * v_cache;  // [n_kv_heads * n_ctx * head_dim]
    size_t pos0;
    size_t m;
    size_t n_ctx;
    size_t n_heads;
    size_t n_kv_heads;
    size_t head_dim;
    float scale;
    float * out;            // [m * n_heads * head_dim]
    KvDtype kv_dtype = KvDtype::Fp32;
    const void * k_scales = nullptr;
    const void * v_scales = nullptr;
    bool wmma = false;
};

// ---- Qwen4 QSA (full-attention indexer + sparse attention, block 4, top-k 2048) ----
// Geometry is fixed to the shipped model: idx_n_head 4, idx_dim 128, idx_block 4,
// idx_top_k 1536 (selection width min(n_kv, 1539)), rope partial NeoX 64 dims, base 1e7.
// Indexer projections are BF16 weights with BF16-rounded activations: Strata's
// project_bf16 / bf16_gemv order (lane-strided FMA + warp reduction), not the
// f32-activation dense GEMM path.
struct QsaBf16ProjArgs {
    const float * x;   // [m][cols] f32, rounded to BF16 inside
    const void * w;    // [rows][cols] BF16 bits
    float * out;       // [m][rows]
    size_t m;
    size_t rows;
    size_t cols;
    bool x_pre_rounded = false;  // x was already passed through qsa_bf16_round
};

struct QsaBf16RoundArgs {
    const float * x;
    float * out;
    size_t n;
};

struct QsaNormRopeArgs {
    const float * raw_q;   // [m][4][128] projection output
    const float * w_norm;  // [128] indexer q_norm
    const float * cos_tab; // [n_ctx][32] f32, float64-built table
    const float * sin_tab;
    float * q_idx;         // [m][4][128] normed + rotated
    size_t m;
    size_t pos0;
    float eps;
};

// Append raw indexer keys for a token range starting at old_n_kv. Completes
// every block of 4 cells: pooled[b] = rope(rms_norm(mean(raw[4b..4b+3]), w), 4b).
// tail is [4][128] keyed by position mod 4 for the currently incomplete block.
struct QsaAppendKeysArgs {
    const float * raw_k;    // [m][128]
    const float * w_k_norm; // [128]
    const float * cos_tab;  // [n_ctx][32] f32, float64-built table
    const float * sin_tab;
    float * pooled;         // [max_blocks][128]
    float * tail;           // [4][128]
    size_t m;
    size_t old_n_kv;
    float eps;
};

struct QsaScoreArgs {
    const float * q_idx;    // [nq][4][128]
    const float * pooled;   // [max_blocks][128]
    float * scores;         // [nq][score_stride]
    size_t nq;
    size_t pos0;
    size_t score_stride;
    size_t max_blocks;
    bool legacy = false;
    bool wmma = false;
};

struct QsaSelectArgs {
    const float * scores;   // [nq][score_stride]
    int32_t * ids;          // [nq][ids_stride] ascending selected cells
    size_t nq;
    size_t pos0;
    size_t score_stride;
    size_t ids_stride;      // >= 2051
};

struct RopePartialNeoxTableArgs {
    const float * cos_tab;  // [n_ctx][rotary_dim/2]
    const float * sin_tab;
    float * x;              // [m][n_heads][head_dim], rotated in place
    size_t m;
    size_t n_heads;
    size_t head_dim;
    size_t rotary_dim;
    size_t pos0;
};

struct QsaAttnArgs {
    const float * q;        // [nq][n_head][head_dim], normed + rotated
    const int32_t * ids;    // [nq][ids_stride]
    const void * k_cache;   // head-major [n_kv_heads][n_ctx][head_dim]
    const void * v_cache;
    float * out;            // [nq][n_head][head_dim], before sigmoid gate
    size_t nq;
    size_t pos0;
    size_t ids_stride;
    size_t n_ctx;
    size_t n_head;
    size_t n_kv_heads;
    size_t head_dim;
    float scale;
    KvDtype kv_dtype = KvDtype::Fp16;
    const void * k_scales = nullptr;
    const void * v_scales = nullptr;
    // nq == 1 decode may use this [n_head * 128 * (head_dim + 2)] f32 scratch
    // for split-K attention; prefill (nq > 1) leaves it null.
    float * split_scratch = nullptr;
    bool legacy_prefill = false;
    bool fp16_qk = false;
    bool wmma_int4_sparse = false;
    // Reference one-head scalar ILP kernel for parity tests of the default
    // two-head-per-warp sparse kernel.
    bool ilp_prefill = false;
};

// Batched shortconv over `m` tokens, updating `hist` [d_conv * nc] in place.
struct ShortconvPrefillArgs {
    const float * bcx;   // [m * 3 * nc]
    float * hist;        // [d_conv * nc]
    const float * kern;  // [nc * (d_conv + 1)]
    size_t m;
    size_t d_conv;
    size_t nc;
    float * out;         // [m * nc]
    float * hist_ring = nullptr;
    size_t hist_tok_stride = 0;
    size_t layer_idx = 0;
};

// Full device-side MoE layer (router + top-k + gate/up + silu/q8 + down + combine)
// with zero host synchronization (EXP-0088). All pointers are device pointers.
struct MoeGpuLayerArgs {
    size_t n_expert;
    size_t n_expert_used;
    size_t n_embd;
    size_t n_ff_exp;
    uint32_t t_ge;
    uint32_t t_ue;
    uint32_t t_de;
    bool sigmoid_gate;
    bool quantize_in = true;
    const float * gate_inp;
    const float * exp_probs_b;
    const void * const * exp_gate_ptrs;
    const void * const * exp_up_ptrs;
    const void * const * exp_down_ptrs;
    const float * d_in;
    float * d_out;
    void * d_aq;
    float * d_gu;
    float * d_down;
    void * d_aq_down;
    void * d_scratch;   // at least 2048 bytes of device scratch
    float min_weight = 0.0f;
    bool warp_rows = false;
    bool skip_weighted_sum = false;
    bool fuse_router_quant = false;
};

struct MoeGpuMultiArgs {
    size_t tokens;
    size_t n_expert;
    size_t n_expert_used;
    size_t n_embd;
    size_t n_ff_exp;
    uint32_t t_ge, t_ue, t_de;
    bool sigmoid_gate;
    const float * gate_inp;
    const float * exp_probs_b;
    const void * const * exp_gate_ptrs;
    const void * const * exp_up_ptrs;
    const void * const * exp_down_ptrs;
    const float * d_in;
    float * d_out;
    void * d_aq;
    void * workspace;
    size_t workspace_bytes;
    float min_weight = 0.0f;
};

struct MoePrefillRouteArgs {
    size_t m;
    size_t n_expert;
    size_t n_expert_used;
    bool sigmoid_gate;
    const float * logits;       // [m * n_expert]
    const float * exp_probs_b;  // [n_expert]
    uint32_t * d_tok;           // [m * nu]
    uint32_t * d_pair_idx;      // [m * nu]
    float * d_pair_w;           // [m * nu]
    uint32_t * d_offsets;       // [n_expert]
    uint32_t * d_counts;        // [n_expert]
    uint32_t * d_head;          // [n_expert]
    // qwen4exp normalises the router with a softmax across all experts before
    // top-k; sigmoid_gate=false alone would push raw logits through the weights.
    bool softmax_gate = false;
    float min_weight = 0.0f;
    uint32_t * d_active_pairs = nullptr;
};

// Batched MoE prefill GEMM across all experts in 1 kernel launch.
struct MoePrefillGemmArgs {
    uint32_t w_type;
    size_t n_expert;
    size_t max_cnt;
    size_t rows;
    size_t cols;
    float * out_all;
    const void * const * w_ptrs;
    const void * x_all;
    const uint32_t * d_offsets;
    const uint32_t * d_counts;
    bool x_is_f32 = false;
    bool x_is_f16 = false;
    const uint32_t * d_tok = nullptr;
    bool skip_empty_tokens = false;
};

struct MoePrefillGateUpArgs {
    uint32_t w_type = 12;
    size_t n_expert;
    size_t max_cnt;
    size_t rows;
    size_t cols;
    void * out_all;              // [total_pairs * rows] (silu(gate) * up)
    const void * const * gate_ptrs;
    const void * const * up_ptrs;
    const void * x_all;          // [m * cols] (f32 if d_tok != nullptr, f16 if x_is_f16)
    const uint32_t * d_tok;      // [total_pairs]
    const uint32_t * d_offsets;
    const uint32_t * d_counts;
    bool x_is_f16 = false;
    bool out_is_f16 = false;
    bool skip_empty_tokens = false;
    bool pair_dequant = false;
};

// Pointer-array batched GEMV (EXP-0087): `count` matrices sharing `rows` x `cols`
// geometry, each with its own weight pointer, activation pointer, and output pointer.
struct GemvPtrsArgs {
    size_t count;
    size_t rows;
    size_t cols;
    float * const * out_ptrs;
    const void * const * w_ptrs;
    const void * const * x_ptrs;
};

// Elementwise SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
struct SiluMulArgs {
    const float * gate;
    const float * up;
    float * out;
    size_t n;
};

// Elementwise residual addition: `dst[i] += src[i]`.
struct VecAddArgs {
    float * dst;
    const float * src;
    size_t n;
};

// Decode step for shortconv (1 token row, updates `hist` in place).
struct ShortconvStepArgs {
    const float * b;
    const float * c;
    const float * x;
    float * hist;
    const float * kern;
    size_t d_conv;
    size_t nc;
    float * out;
};

// Write one token's K and V into head-major cache [kv_head][n_ctx][head_dim].
struct WriteKvArgs {
    void * k_cache;
    void * v_cache;
    size_t pos;
    size_t n_ctx;
    size_t n_kv_heads;
    size_t head_dim;
    const float * src_k;
    const float * src_v;
    const size_t * d_pos = nullptr;
    KvDtype kv_dtype = KvDtype::Fp32;
    void * k_scales = nullptr;
    void * v_scales = nullptr;
};

// Decode attention over head-major cache [kv_head][n_ctx][head_dim].
struct AttnDecodeArgs {
    const float * q;        // [n_heads * head_dim]
    const void * k_cache;  // [n_kv_heads * n_ctx * head_dim]
    const void * v_cache;  // [n_kv_heads * n_ctx * head_dim]
    size_t n_kv;
    size_t n_ctx;
    size_t n_heads;
    size_t n_kv_heads;
    size_t head_dim;
    float scale;
    float * out;            // [n_heads * head_dim]
    const size_t * d_pos = nullptr;   // when set, n_kv = *d_pos + 1
    KvDtype kv_dtype = KvDtype::Fp32;
    const void * k_scales = nullptr;
    const void * v_scales = nullptr;
};

// One backend = one complete set of memory + kernel primitives. A backend must
// never silently return garbage: `available()` gates selection and unimplemented
// kernels throw loudly.
class Backend {
public:
    virtual ~Backend() = default;
    [[nodiscard]] virtual const char * name() const = 0;
    [[nodiscard]] virtual Device device_kind() const = 0;
    [[nodiscard]] virtual bool available() const = 0;
    [[nodiscard]] virtual DeviceCaps device_caps() const = 0;

    [[nodiscard]] virtual DeviceBuffer alloc_buffer(size_t bytes) const = 0;
    virtual void synchronize() const = 0;
    // Opaque device stream, for direct kernel calls from the engine (nullptr
    // on backends without a stream concept).
    [[nodiscard]] virtual void * native_stream() const { return nullptr; }

    virtual void rms_norm(const RmsNormArgs &) const = 0;
    virtual void rope(const RopeArgs &) const = 0;
    virtual void precompute_rope_table(float * cos_t, float * sin_t, size_t n_ctx,
                                       size_t head_dim, float theta_base) const {}
    virtual void silu_mul(const SiluMulArgs &) const = 0;
    virtual void split_qkv_rows(const float * qkv, float * q, float * k, float * v,
                                size_t m, size_t qw, size_t kw) const {}
    virtual void split_q_gate_rows(const float * qg, float * q, float * gate,
                                   size_t m, size_t n_heads, size_t head_dim) const {}
    virtual void split_qgatekv_rows(const float * qgkv, float * q, float * gate,
                                    float * k, float * v, size_t m, size_t n_heads,
                                    size_t n_kv_heads, size_t head_dim) const {}
    virtual void rms_norm_heads(const float * x, const float * w, float * out,
                                size_t n_vecs, size_t head_dim, float eps) const {}
    // Grouped per-stream RMSNorm over `rows = m * n_streams` rows: gamma row is
    // row % n_streams, which rms_norm(w_stride) cannot express for m > 1.
    virtual void hc_combine_rms_norm_batch(const float * block_out, const float * inject,
                                           float * hc_x_inout, const float * w, float * out,
                                           size_t rows, size_t cols, size_t n_streams,
                                           float scale, float eps) const {}
    virtual void hc_init_streams(const float * px, float * hc_x, size_t m, size_t cols,
                                 size_t n_streams) const {}
    virtual void hc_rms_norm_batch(const float * x, const float * w, float * out, size_t rows,
                                   size_t cols, size_t n_streams, float eps) const {}
    // Copy [m][cols] out of rows wider than cols (src stride in floats). The Qwen4
    // merged projection keeps [qkv(conv_dim) | z] in one buffer while the conv and
    // delta kernels walk dense [m][conv_dim] rows.
    virtual void gather_rows(const float * src, float * dst, size_t m, size_t cols,
                             size_t src_stride) const {}
    virtual void rope_partial_neox(float * x, size_t m, size_t n_heads, size_t head_dim,
                                   size_t rotary_dim, size_t pos0, float theta_base,
                                   const size_t * d_pos = nullptr) const {}
    virtual void sigmoid_mul(float * out, const float * gate, size_t n) const {}
    virtual void gdn_conv_silu(const float * qkv, float * conv_hist, const float * conv_w,
                               float * qkv_out, size_t m, size_t conv_dim, size_t d_conv,
                               size_t qkv_stride = 0) const {}
    virtual void gdn_delta(const float * qkv_conv, const float * alpha, const float * beta,
                           const float * dt_bias, const float * ssm_a, const float * z,
                           const float * ssm_norm, float * state, float * out,
                           size_t m, size_t n_k_heads, size_t n_v_heads, size_t head_dim,
                           float eps, bool sigmoid_z = false, size_t tile_rows = 8,
                           bool reuse_eg = true, size_t z_stride = 0,
                           size_t ab_stride = 0, bool use_wmma = true) const {}
    virtual void hc_silu_scale(float * lo, size_t n_lo, float scale) const {}
    // Prefill HC down epilogue: silu(src*scale) for the first n_silu columns of
    // each [m][n_down] row into packed [m][n_silu], inject columns packed after.
    virtual void hc_pack_silu_inject(const float * src, float * dst, size_t m,
                                     size_t n_down, size_t n_silu, float scale) const {}
    // dst[t, :] += sigmoid(d_logit[t]) * src[t, :]
    virtual void shexp_add_sigmoid_rows(float * dst, const float * src, const float * d_logit,
                                        size_t m, size_t cols) const {}
    virtual void ple_tail_batch(const PleTailArgs &) const {}
    virtual void hc_gate_mix(const float * xn, const float * gate, float * out,
                             size_t n_embd, size_t n_streams, float scale) const {}
    virtual void hc_combine(float * hc_x, const float * block_out, const float * inject,
                            size_t n_embd, size_t n_streams, float scale) const {}
    // Fused decode HC combine + RMSNorm for the next HC mix: updates hc_x,
    // writes xn = rms_norm(hc_x) * norm_w. Kills one rms_norm launch per mix.
    virtual void hc_combine_rms(float * hc_x, const float * block_out, const float * inject,
                                const float * norm_w, float * xn, size_t n_embd,
                                size_t n_streams, float scale, float eps) const {}
    virtual void add_sigmoid_scaled(float * dst, const float * src,
                                    const float * d_logit, size_t n) const {}
    // Fused decode epilogues (Qwen4 hybrid-conv / GDN / shared-expert / attn prep).
    // All default to empty bodies like the other GPU-only methods: parity tests
    // in tests/test_hip_kernels.cpp catch a backend that silently does nothing.
    // Q8_0 GEMV + silu(out*scale) on rows [0, n_silu): kills the separate
    // hc_silu_scale launch; inject rows [n_silu, n_down) are NOT scaled.
    virtual void hc_down_silu_q8_0(size_t n_down, size_t n_silu, size_t cols, float * out,
                                   const void * w_q8_0, const float * x, float scale) const {}
    // Q8_0 GEMV of w_up [n_streams * n_embd, cols] against lo, gate-mixed with
    // xn per stream: out[d] = sum_h xn[h*n_embd+d] * sigmoid(dot(w_up[h*n_embd+d], lo)) * scale.
    // Kills the hc_gate_mix launch and the dhc_gate round trip.
    virtual void hc_up_gate_mix_q8_0(size_t n_embd, size_t n_streams, size_t cols,
                                     const void * w_q8_0, const float * lo, const float * xn,
                                     float * out, float scale) const {}
    // One decode GDN step (m == 1): fused conv+SiLU+QK-L2 launch, delta, fast norm.
    virtual void gdn_decode_step(const float * qkv, float * conv_hist, const float * conv_w,
                                 float * qkv_conv, const float * alpha, const float * beta,
                                 const float * dt_bias, const float * ssm_a, const float * z,
                                 const float * ssm_norm, float * state, float * out,
                                 size_t n_k_heads, size_t n_v_heads, size_t head_dim,
                                 size_t d_conv, float eps, bool sigmoid_z) const {}
    // Q8_0 GEMV + sigmoid(*d_logit) scaling + residual add in one launch: no
    // gpu_shexp_out round trip, no add_sigmoid_scaled launch.
    virtual void shexp_down_add_q8_0(size_t rows, size_t cols, float * dst,
                                     const void * w_q8_0, const float * x,
                                     const float * d_logit) const {}
    // Q8_0 QMoE-style paired gate/up GEMV + SiLU(gate)*up in one launch.
    virtual void shexp_gate_up_silu_q8_0(size_t n_ff, size_t cols, float * out,
                                         const void * w_q8_0, const float * x) const {}
    // Shared-expert down GEMV + routed-expert weighted sum in one launch
    // (used when moe_gpu_layer skipped its weighted-sum launch).
    virtual void shexp_down_add_moe_q8_0(size_t rows, size_t cols, float * dst,
                                         const void * w_q8_0, const float * x,
                                         const float * d_logit, const void * moe_scratch,
                                         size_t count) const {}
    // Qwen4 prefill forms. GPU-only and non-pure like the decode epilogues:
    // parity tests in tests/test_hip_kernels.cpp catch a backend that silently does nothing.
    virtual void hc_combine_batch(const float * block_out, const float * inject,
                                  float * hc_x_inout, size_t m, size_t n_embd,
                                  size_t n_streams, float scale) const {}
    virtual void hc_gate_mix_batch(const float * xn, const float * gate, float * out,
                                   size_t m, size_t n_embd, size_t n_streams,
                                   float scale) const {}
    // dst[m][n_streams][cols] += src[m][cols] broadcast over streams.
    virtual void add_broadcast_rows(const float * src, float * dst, size_t m, size_t cols,
                                    size_t n_streams) const {}
    // Down output is [m][n_silu] followed by packed [m][n_down-n_silu] inject rows.
    virtual void hc_down_silu_q8_0_batch(const void * w_q8_0, const float * x, float * out,
                                         size_t m, size_t n_down, size_t n_silu, size_t cols,
                                         float scale) const {}
    virtual void hc_up_gate_mix_f16_batch(const void * w_f16, const float * lo,
                                           const float * xn, float * out, size_t m,
                                           size_t n_embd, size_t n_streams, size_t cols,
                                           size_t lo_stride, float scale) const {}
    virtual void hc_up_gate_mix_q8_0_batch(const void * w_q8_0, const float * lo,
                                           const float * xn, float * out, size_t m,
                                           size_t n_embd, size_t n_streams, size_t cols,
                                           size_t lo_stride, float scale) const {}
    // Separate dst lets prefill avoid the queued-gate/dgate race in EXP-0106 §4.
    virtual void shexp_down_add_q8_0_batch(const void * w_q8_0, const float * x,
                                           const float * d_logit, float * dst, size_t m,
                                           size_t rows, size_t cols) const {}
    // Decode QKV prep in one launch: split q/gate + per-head RMSNorm (q, k) +
    // partial NeoX RoPE (was 5 launches per attention layer).
    virtual void attn_qkv_prep_decode(const float * dqkv, float * dq, float * dgate,
                                      float * dk_inout, const float * q_norm,
                                      const float * k_norm, size_t n_head, size_t n_head_kv,
                                      size_t head_dim, size_t rotary_dim, size_t pos,
                                      float theta_base, float eps,
                                      const float * cos_tab = nullptr,
                                      const float * sin_tab = nullptr) const {}
    virtual void silu_mul_strided(const float * gu, float * out, size_t m, size_t n_ff) const {}
    virtual void vec_add(const VecAddArgs &) const = 0;
    virtual void quantize_q8_K(const float * src, void * dst_q8_K, size_t cols) const = 0;
    virtual void rms_norm_q8_K(const float * x, const float * w, float * out_f32,
                               void * out_q8_K, size_t cols, float eps) const = 0;
    virtual void add_rms_norm_q8_K(float * x_inout, const float * add_src, const float * w,
                                   float * out_f32, void * out_q8_K, size_t cols, float eps) const = 0;
    virtual void shortconv_step(const ShortconvStepArgs &) const = 0;
    virtual void write_kv(const WriteKvArgs &) const = 0;
    virtual void attn_decode(const AttnDecodeArgs &) const = 0;

    virtual void gemv_q4_K_q8_K(const GemvArgs &) const = 0;
    virtual void gemv_q6_K_q8_K(const GemvArgs &) const = 0;
    virtual void gemv_q4_K_q8_K_ptrs(const GemvPtrsArgs &) const = 0;
    virtual void gemv_q5_K_q8_K_ptrs(const GemvPtrsArgs &) const {}
    virtual void gemv_iq4_xs_q8_K_ptrs(const GemvPtrsArgs &) const {}
    virtual void gemv_q6_K_q8_K_ptrs(const GemvPtrsArgs &) const = 0;
    virtual void gemv_gpu_q4_K_ptrs(const GemvPtrsArgs &) const {}
    virtual void gemv_gpu_q6_K_ptrs(const GemvPtrsArgs &) const {}
    virtual void gemm_q4_K_q8_K(const GemmArgs &) const = 0;
    virtual void gemm_q6_K_q8_K(const GemmArgs &) const = 0;
    virtual void gemm_q4_K_f32(const GemmArgs &) const {}
    virtual void gemm_q6_K_f32(const GemmArgs &) const {}
    virtual void gemm_gpu_q4_K_f32(const GemmArgs &) const {}
    virtual void gemm_gpu_q6_K_f32(const GemmArgs &) const {}
    virtual void gemv_typed(uint32_t ggml_type, const GemvArgs &) const {}
    // Batched pointer-array GEMV for the dequant-fallback IQ types (Q8_K activations).
    // Returns false when the backend cannot run that weight type.
    virtual bool gemv_typed_q8_K_ptrs(uint32_t ggml_type, const GemvPtrsArgs &) const { (void)ggml_type; return false; }
    // Multi-token (T=2..12) weight-reuse GEMV over one matrix and row-major q8_K activations.
    virtual bool gemv_q8_K_multi(uint32_t ggml_type, size_t tokens, size_t rows, size_t cols,
                                 float * out, const void * w, const void * x_q8) const {
        (void)ggml_type; (void)tokens; (void)rows; (void)cols;
        (void)out; (void)w; (void)x_q8;
        return false;
    }
    virtual bool hc_down_silu_q8_0_multi(size_t tokens, size_t n_down, size_t n_silu, size_t cols,
                                         float * out, const void * w_q8_0, const float * x,
                                         float scale) const {
        (void)tokens; (void)n_down; (void)n_silu; (void)cols;
        (void)out; (void)w_q8_0; (void)x; (void)scale;
        return false;
    }
    virtual bool hc_up_gate_mix_q8_0_multi(size_t tokens, size_t n_embd, size_t n_streams,
                                           size_t cols, size_t lo_stride, float * out,
                                           const void * w_q8_0, const float * lo, const float * xn,
                                           float scale) const {
        (void)tokens; (void)n_embd; (void)n_streams; (void)cols; (void)lo_stride;
        (void)out; (void)w_q8_0; (void)lo; (void)xn; (void)scale;
        return false;
    }
    virtual bool shexp_gate_up_silu_q8_0_multi(size_t tokens, size_t n_ff, size_t cols,
                                               float * out, const void * w_q8_0,
                                               const float * x) const {
        (void)tokens; (void)n_ff; (void)cols; (void)out; (void)w_q8_0; (void)x;
        return false;
    }
    virtual bool shexp_down_add_q8_0_multi(size_t tokens, size_t rows, size_t cols, float * dst,
                                           const void * w_q8_0, const float * x,
                                           const float * d_logit) const {
        (void)tokens; (void)rows; (void)cols; (void)dst; (void)w_q8_0; (void)x; (void)d_logit;
        return false;
    }
    virtual void gemm_typed_f32(uint32_t ggml_type, const GemmArgs &) const {}
    virtual void dequant_to_f32(uint32_t ggml_type, const void * src, float * dst, size_t n) const {}
    virtual void dequant_to_f16(uint32_t ggml_type, const void * src, void * dst, size_t n) const {}
    virtual void gemm_f32(const GemmArgs &) const = 0;
    virtual void moe_gather_q8_K(const void * src_q8_K, void * dst_q8_K,
                                 const uint32_t * tok_idx, size_t n_pairs, size_t cols) const = 0;
    virtual void moe_scatter_add(const float * src_down, float * dst,
                                 const uint32_t * tok_pair_idx, const float * tok_pair_w,
                                 size_t m, size_t nu, size_t cols) const = 0;
    virtual void quantize_q8_K_rows(const float * src, void * dst_q8_K, size_t m, size_t cols) const = 0;
    virtual void rope_batch(const RopeBatchArgs &) const = 0;
    virtual void write_kv_batch(const WriteKvBatchArgs &) const = 0;
    virtual void attn_prefill(const AttnPrefillArgs &) const = 0;
    virtual void qsa_bf16_proj(const QsaBf16ProjArgs &) const {}
    virtual void qsa_bf16_round(const QsaBf16RoundArgs &) const {}
    virtual void rope_partial_neox_table(const RopePartialNeoxTableArgs &) const {}
    virtual void qsa_norm_rope_q(const QsaNormRopeArgs &) const {}
    virtual void qsa_append_keys(const QsaAppendKeysArgs &) const {}
    virtual void qsa_block_scores(const QsaScoreArgs &) const {}
    virtual void qsa_select_topk(const QsaSelectArgs &) const {}
    virtual void qsa_sparse_attn(const QsaAttnArgs &) const {}
    virtual void shortconv_prefill(const ShortconvPrefillArgs &) const = 0;
    virtual void gemv_f32(const GemvF32Args &) const = 0;
    virtual bool gemv_f32_multi(size_t tokens, size_t rows, size_t cols, float * out,
                                size_t out_stride, const float * w, const float * x) const {
        (void)tokens; (void)rows; (void)cols; (void)out; (void)out_stride; (void)w; (void)x;
        return false;
    }
    virtual void moe_weighted_sum(const MoeWeightedSumArgs &) const = 0;
    [[nodiscard]]     virtual bool supports_device_moe() const { return false; }
    virtual void moe_gpu_layer(const MoeGpuLayerArgs &) const = 0;
    virtual bool moe_gpu_layer_multi(const MoeGpuMultiArgs &) const { return false; }
    virtual void hc_combine_rms_multi(const float * block_out, const float * inject_base,
                                      float * hc_x, const float * norm_w, float * xn,
                                      size_t tokens, size_t n_embd, size_t n_streams,
                                      float scale, float eps, size_t inject_stride,
                                      size_t inject_off) const {
        (void)block_out; (void)inject_base; (void)hc_x; (void)norm_w; (void)xn;
        (void)tokens; (void)n_embd; (void)n_streams; (void)scale; (void)eps;
        (void)inject_stride; (void)inject_off;
    }
    virtual bool gemv_bf16_f32_multi(size_t tokens, size_t rows, size_t cols, float * out,
                                     size_t out_stride, const void * w, const float * x) const {
        (void)tokens; (void)rows; (void)cols; (void)out; (void)out_stride; (void)w; (void)x;
        return false;
    }
    virtual void gdn_decode_multi(size_t tokens, const float * qkv, size_t qkv_stride,
                                  float * conv_hist, const float * conv_w, float * qkv_conv,
                                  const float * alpha, const float * beta,
                                  const float * dt_bias, const float * ssm_a, const float * z,
                                  const float * ssm_norm, float * state, float * out,
                                  size_t n_k_heads, size_t n_v_heads, size_t head_dim,
                                  size_t d_conv, float eps, size_t ab_stride,
                                  size_t z_stride) const {
        (void)tokens; (void)qkv; (void)qkv_stride; (void)conv_hist; (void)conv_w;
        (void)qkv_conv; (void)alpha; (void)beta; (void)dt_bias; (void)ssm_a; (void)z;
        (void)ssm_norm; (void)state; (void)out; (void)n_k_heads; (void)n_v_heads;
        (void)head_dim; (void)d_conv; (void)eps; (void)ab_stride; (void)z_stride;
    }
    virtual void moe_prefill_route(const MoePrefillRouteArgs &) const {}
    virtual void moe_prefill_gemm(const MoePrefillGemmArgs &) const {}
    virtual void moe_prefill_gate_up_silu(const MoePrefillGateUpArgs &) const {}
    virtual void moe_gather_f16(const float * src, void * dst_f16,
                                const uint32_t * tok_idx, size_t n_pairs, size_t cols) const {}
    virtual void copy_d2d(void * dst, const void * src, size_t n_bytes) const {
        if (n_bytes > 0) std::memcpy(dst, src, n_bytes);
    }
    [[nodiscard]] virtual bool supports_repack() const { return false; }
    virtual void repack_q4_K(const void * src, void * dst, size_t n_blocks) const {}
    virtual void repack_q6_K(const void * src, void * dst, size_t n_blocks) const {}

    [[nodiscard]] virtual bool supports_graph() const { return false; }
    [[nodiscard]] virtual DeviceGraph capture_graph(const std::function<void()> & fn) const = 0;
    virtual void launch_graph(const DeviceGraph & graph) const = 0;
};

// CPU reference backend (always available).
[[nodiscard]] const Backend & cpu_backend();

// GPU backend if compiled (KATA_HIP) and a compatible device is present; nullptr otherwise.
[[nodiscard]] const Backend * gpu_backend();

// Process-wide default backend selection. Picks the fastest available on first call.
[[nodiscard]] const Backend & backend();

} // namespace kata
