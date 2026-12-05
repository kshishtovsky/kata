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
    virtual void rms_norm_heads(const float * x, const float * w, float * out,
                                size_t n_vecs, size_t head_dim, float eps) const {}
    virtual void rope_partial_neox(float * x, size_t m, size_t n_heads, size_t head_dim,
                                   size_t rotary_dim, size_t pos0, float theta_base,
                                   const size_t * d_pos = nullptr) const {}
    virtual void sigmoid_mul(float * out, const float * gate, size_t n) const {}
    virtual void gdn_conv_silu(const float * qkv, float * conv_hist, const float * conv_w,
                               float * qkv_out, size_t m, size_t conv_dim, size_t d_conv) const {}
    virtual void gdn_delta(const float * qkv_conv, const float * alpha, const float * beta,
                           const float * dt_bias, const float * ssm_a, const float * z,
                           const float * ssm_norm, float * state, float * out,
                           size_t m, size_t n_k_heads, size_t n_v_heads, size_t head_dim,
                           float eps, bool sigmoid_z = false) const {}
    virtual void hc_silu_scale(float * lo, size_t n_lo, float scale) const {}
    virtual void hc_gate_mix(const float * xn, const float * gate, float * out,
                             size_t n_embd, size_t n_streams, float scale) const {}
    virtual void hc_combine(float * hc_x, const float * block_out, const float * inject,
                            size_t n_embd, size_t n_streams, float scale) const {}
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
    // Decode QKV prep in one launch: split q/gate + per-head RMSNorm (q, k) +
    // partial NeoX RoPE (was 5 launches per attention layer).
    virtual void attn_qkv_prep_decode(const float * dqkv, float * dq, float * dgate,
                                      float * dk_inout, const float * q_norm,
                                      const float * k_norm, size_t n_head, size_t n_head_kv,
                                      size_t head_dim, size_t rotary_dim, size_t pos,
                                      float theta_base, float eps) const {}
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
    virtual void gemm_typed_f32(uint32_t ggml_type, const GemmArgs &) const {}
    virtual void dequant_to_f32(uint32_t ggml_type, const void * src, float * dst, size_t n) const {}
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
    virtual void shortconv_prefill(const ShortconvPrefillArgs &) const = 0;
    virtual void gemv_f32(const GemvF32Args &) const = 0;
    virtual void moe_weighted_sum(const MoeWeightedSumArgs &) const = 0;
    [[nodiscard]] virtual bool supports_device_moe() const { return false; }
    virtual void moe_gpu_layer(const MoeGpuLayerArgs &) const = 0;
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
