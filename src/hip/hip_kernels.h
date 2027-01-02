#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>

#include "kata/backend.h"

namespace kata::hip_kernels {

void rms_norm(hipStream_t stream, const float * x, const float * w, float * out,
              size_t rows, size_t cols, float eps, size_t w_stride = 0);

void precompute_rope_table(hipStream_t stream, float * cos_t, float * sin_t,
                           size_t n_ctx, size_t head_dim, float theta_base);

void rope(hipStream_t stream, float * x, size_t n_heads, size_t head_dim,
          size_t pos, float theta_base, bool interleaved, const size_t * d_pos = nullptr,
          const float * cos_t = nullptr, const float * sin_t = nullptr);

// P8: fused per-head QK RMSNorm + RoPE (one launch instead of four).
void qk_rms_norm_rope_fused(hipStream_t stream, float * q, float * k,
                            const float * q_nw, const float * k_nw,
                            size_t n_q, size_t n_k, size_t head_dim,
                            size_t pos, const size_t * d_pos, float theta_base, float eps);

void silu_mul(hipStream_t stream, const float * gate, const float * up,
              float * out, size_t n);

void vec_add(hipStream_t stream, float * dst, const float * src, size_t n);
void add_broadcast_rows(hipStream_t stream, const float * src, float * dst, size_t m,
                        size_t cols, size_t n_streams);

void quantize_q8_K(hipStream_t stream, const float * src, void * dst_q8_K, size_t cols);

void rms_norm_q8_K(hipStream_t stream, const float * x, const float * w,
                   float * out_f32, void * out_q8_K, size_t cols, float eps);
void add_rms_norm_q8_K(hipStream_t stream, float * x_inout, const float * add_src, const float * w,
                       float * out_f32, void * out_q8_K, size_t cols, float eps);

void shortconv_step(hipStream_t stream, const float * b, const float * c, const float * x,
                    float * hist, const float * kern, size_t d_conv, size_t nc, float * out);

void write_kv(hipStream_t stream, void * k_cache, void * v_cache, size_t pos, size_t n_ctx,
              size_t n_kv_heads, size_t head_dim, const float * src_k, const float * src_v,
              const size_t * d_pos = nullptr, kata::KvDtype kv_dtype = kata::KvDtype::Fp32,
              void * k_scales = nullptr, void * v_scales = nullptr);

void attn_decode(hipStream_t stream, const float * q, const void * k_cache,
                 const void * v_cache, size_t n_kv, size_t n_ctx, size_t n_heads,
                 size_t n_kv_heads, size_t head_dim, float scale, float * out,
                 const size_t * d_pos = nullptr, float * split_scratch = nullptr,
                 kata::KvDtype kv_dtype = kata::KvDtype::Fp32,
                 const void * k_scales = nullptr, const void * v_scales = nullptr);

// P7: two-stage greedy argmax; d_bv/d_bi need 128 floats + 128 uint32_t of
// scratch, d_token receives the lowest-index argmax (4-byte D2H).
void argmax_stage1(hipStream_t stream, const float * logits, size_t n,
                   float * d_bv, uint32_t * d_bi);
void argmax_stage2(hipStream_t stream, const float * d_bv, const uint32_t * d_bi,
                   size_t n_blocks, uint32_t * d_token);

bool gemv_f32_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols, float * out,
                    size_t out_stride, const float * w, const float * x);
void gemv_f32(hipStream_t stream, size_t rows, size_t cols, float * out,
              const float * w, const float * x);

void moe_weighted_sum(hipStream_t stream, size_t count, size_t cols,
                      const float * const * src_ptrs, const float * weights,
                      float * dst, bool add_to_dst);

void moe_gpu_layer(hipStream_t stream, const kata::MoeGpuLayerArgs & a);

void quantize_q8_K_rows(hipStream_t stream, const float * src, void * dst_q8_K,
                        size_t m, size_t cols);

void gemm_q4_K_q8_K(hipStream_t stream, const kata::GemmArgs & a);
void gemm_q6_K_q8_K(hipStream_t stream, const kata::GemmArgs & a);
void gemm_q4_K_f32(hipStream_t stream, const kata::GemmArgs & a);
void gemm_q6_K_f32(hipStream_t stream, const kata::GemmArgs & a);
void gemm_gpu_q4_K_f32(hipStream_t stream, const kata::GemmArgs & a);
void gemm_gpu_q6_K_f32(hipStream_t stream, const kata::GemmArgs & a);
void dequant_q4_K_f16(hipStream_t stream, const void * w, void * out_f16, size_t rows, size_t cols);
void dequant_q6_K_f16(hipStream_t stream, const void * w, void * out_f16, size_t rows, size_t cols);
void gemv_typed_f32(hipStream_t stream, uint32_t ggml_type, size_t rows, size_t cols,
                    float * out, const void * w, const float * x);
bool gemm_tiled_f32_pub(hipStream_t stream, uint32_t type, size_t m, size_t rows, size_t cols,
                        float * out, const void * w, const float * x);
bool gemm_wmma_f32_pub(hipStream_t stream, uint32_t type, size_t m, size_t rows, size_t cols,
                       float * out, const void * w, const float * x);
// Dequant-fallback IQ types against q8_K activations, pointer-array forms.
// `dev_ptrs` reads the pointer arrays from device memory (MoeDeviceScratch);
// `batch` takes up to 16 host-resident pointer triples by value.
struct GemvPtrBatch16;
bool gemv_typed_q8_K_ptrs(hipStream_t stream, uint32_t ggml_type,
                          const void * const * w_ptrs, const void * const * x_ptrs,
                          float * const * out_ptrs, int rows, int nb, int nslab,
                          bool warp_rows = false);
bool gemv_typed_q8_K_batch16(hipStream_t stream, uint32_t ggml_type, int rows, int nb,
                             int nslab, const GemvPtrBatch16 & batch);
void dequant_typed_f16(hipStream_t stream, uint32_t ggml_type, const void * w,
                       void * out_f16, size_t rows, size_t cols);
void dequant_typed_f32(hipStream_t stream, uint32_t ggml_type, const void * w,
                       float * out_f32, size_t n);
void gemm_typed_f32(hipStream_t stream, uint32_t ggml_type, const kata::GemmArgs & a);
void float_to_f16(hipStream_t stream, const float * src, void * dst_f16, size_t n);
void split_qkv_rows(hipStream_t stream, const float * qkv, float * q, float * k, float * v,
                    size_t m, size_t qw, size_t kw);
void split_q_gate_rows(hipStream_t stream, const float * qg, float * q, float * gate,
                       size_t m, size_t n_heads, size_t head_dim);
void hc_init_streams(hipStream_t stream, const float * px, float * hc_x, size_t m,
                     size_t cols, size_t n_streams);
void hc_rms_norm_batch(hipStream_t stream, const float * x, const float * w, float * out,
                       size_t rows, size_t cols, size_t n_streams, float eps);
void hc_pack_silu_inject(hipStream_t stream, const float * src, float * dst, size_t m,
                         size_t n_down, size_t n_silu, float scale);
void shexp_add_sigmoid_rows(hipStream_t stream, float * dst, const float * src,
                            const float * d_logit, size_t m, size_t cols);
void ple_tail_batch(hipStream_t stream, const kata::PleTailArgs & a);
void gather_conv_rows(hipStream_t stream, const float * src, float * dst, size_t m,
                      size_t conv_dim, size_t src_stride);
void split_qgatekv_rows(hipStream_t stream, const float * qgkv, float * q, float * gate,
                        float * k, float * v, size_t m, size_t n_heads, size_t n_kv_heads,
                        size_t head_dim);
void rms_norm_heads(hipStream_t stream, const float * x, const float * w, float * out,
                    size_t n_vecs, size_t head_dim, float eps);
void rope_partial_neox(hipStream_t stream, float * x, size_t m, size_t n_heads, size_t head_dim,
                       size_t rotary_dim, size_t pos0, float theta_base, const size_t * d_pos);
void sigmoid_mul(hipStream_t stream, float * out, const float * gate, size_t n);
void gdn_conv_silu(hipStream_t stream, const float * qkv, float * conv_hist, const float * conv_w,
                   float * qkv_out, size_t m, size_t conv_dim, size_t d_conv,
                   size_t qkv_stride = 0);
void gdn_delta(hipStream_t stream, const float * qkv_conv, const float * alpha, const float * beta,
               const float * dt_bias, const float * ssm_a, const float * z,
               const float * ssm_norm, float * state, float * out,
               size_t m, size_t n_k_heads, size_t n_v_heads, size_t head_dim, float eps,
               bool sigmoid_z = false, size_t tile_rows = 8, bool reuse_eg = true,
               size_t z_stride = 0, size_t ab_stride = 0, bool use_wmma = true);
void hc_silu_scale(hipStream_t stream, float * lo, size_t n_lo, float scale);
void hc_gate_mix(hipStream_t stream, const float * xn, const float * gate,
                 float * out, size_t n_embd, size_t n_streams, float scale);
void hc_combine(hipStream_t stream, float * hc_x, const float * block_out,
                const float * inject, size_t n_embd, size_t n_streams, float scale);
void hc_combine_rms(hipStream_t stream, float * hc_x, const float * block_out,
                    const float * inject, const float * norm_w, float * xn,
                    size_t n_embd, size_t n_streams, float scale, float eps);
void add_sigmoid_scaled(hipStream_t stream, float * dst, const float * src,
                        const float * d_logit, size_t n);
void hc_down_silu_q8_0(hipStream_t stream, size_t n_down, size_t n_silu, size_t cols,
                       float * out, const void * w_q8_0, const float * x, float scale);
void hc_up_gate_mix_q8_0(hipStream_t stream, size_t n_embd, size_t n_streams, size_t cols,
                         const void * w_q8_0, const float * lo, const float * xn,
                         float * out, float scale);
void gdn_decode_step(hipStream_t stream, const float * qkv, float * conv_hist,
                     const float * conv_w, float * qkv_conv, const float * alpha,
                     const float * beta, const float * dt_bias, const float * ssm_a,
                     const float * z, const float * ssm_norm, float * state, float * out,
                     size_t n_k_heads, size_t n_v_heads, size_t head_dim, size_t d_conv,
                     float eps, bool sigmoid_z);
void shexp_down_add_q8_0(hipStream_t stream, size_t rows, size_t cols, float * dst,
                         const void * w_q8_0, const float * x, const float * d_logit);
void shexp_gate_up_silu_q8_0(hipStream_t stream, size_t n_ff, size_t cols, float * out,
                             const void * w_q8_0, const float * x);
void shexp_down_add_moe_q8_0(hipStream_t stream, size_t rows, size_t cols, float * dst,
                             const void * w_q8_0, const float * x, const float * d_logit,
                             const void * moe_scratch, size_t count);
void hc_gate_mix_batch(hipStream_t stream, const float * xn, const float * gate,
                       float * out, size_t m, size_t n_embd, size_t n_streams, float scale);
void hc_combine_rms_norm_batch(hipStream_t stream, const float * block_out, const float * inject,
                               float * hc_x_inout, const float * w, float * out, size_t rows,
                               size_t cols, size_t n_streams, float scale, float eps);
void hc_combine_batch(hipStream_t stream, const float * block_out, const float * inject, float * hc_x_inout, size_t m, size_t n_embd, size_t n_streams, float scale);
void hc_down_silu_q8_0_batch(hipStream_t stream, const void * w_q8_0, const float * x,
                             float * out, size_t m, size_t n_down, size_t n_silu,
                             size_t cols, float scale);
void hc_up_gate_mix_f16_batch(hipStream_t stream, const void * w_f16, const float * lo,
                              const float * xn, float * out, size_t m, size_t n_embd,
                              size_t n_streams, size_t cols, size_t lo_stride, float scale);
void hc_up_gate_mix_q8_0_batch(hipStream_t stream, const void * w_q8_0, const float * lo,
                               const float * xn, float * out, size_t m, size_t n_embd,
                               size_t n_streams, size_t cols, size_t lo_stride, float scale);
void shexp_down_add_q8_0_batch(hipStream_t stream, const void * w_q8_0, const float * x,
                               const float * d_logit, float * dst, size_t m,
                               size_t rows, size_t cols);
void attn_qkv_prep_decode(hipStream_t stream, const float * dqkv, float * dq, float * dgate,
                          float * dk_inout, const float * q_norm, const float * k_norm,
                          size_t n_head, size_t n_head_kv, size_t head_dim, size_t rotary_dim,
                          size_t pos, float theta_base, float eps,
                          const float * cos_tab = nullptr, const float * sin_tab = nullptr);
void silu_mul_strided(hipStream_t stream, const float * gu, float * out, size_t m, size_t n_ff);
void moe_prefill_route(hipStream_t stream, const kata::MoePrefillRouteArgs & a);
void moe_prefill_gemm(hipStream_t stream, const kata::MoePrefillGemmArgs & a);
void moe_prefill_gate_up_silu(hipStream_t stream, const kata::MoePrefillGateUpArgs & a);
void gemm_f32(hipStream_t stream, const kata::GemmArgs & a);
void moe_gather_q8_K(hipStream_t stream, const void * src_q8_K, void * dst_q8_K,
                     const uint32_t * d_tok_idx, size_t n_pairs, size_t cols);
void moe_gather_f16(hipStream_t stream, const float * src, void * dst_f16,
                    const uint32_t * d_tok_idx, size_t n_pairs, size_t cols);
void moe_scatter_add(hipStream_t stream, const float * src_down, float * dst,
                     const uint32_t * d_tok_pair_idx, const float * d_tok_pair_w,
                     size_t m, size_t nu, size_t cols);
void rope_batch(hipStream_t stream, const kata::RopeBatchArgs & a);
void write_kv_batch(hipStream_t stream, const kata::WriteKvBatchArgs & a);
void attn_prefill(hipStream_t stream, const kata::AttnPrefillArgs & a);
void qsa_bf16_proj(hipStream_t stream, const kata::QsaBf16ProjArgs & a);
void qsa_bf16_round(hipStream_t stream, const kata::QsaBf16RoundArgs & a);
void rope_partial_neox_table(hipStream_t stream, const kata::RopePartialNeoxTableArgs & a);
void qsa_norm_rope_q(hipStream_t stream, const kata::QsaNormRopeArgs & a);
void qsa_append_keys(hipStream_t stream, const kata::QsaAppendKeysArgs & a);
void qsa_block_scores(hipStream_t stream, const kata::QsaScoreArgs & a);
bool moe_gpu_layer_multi(hipStream_t stream, const kata::MoeGpuMultiArgs & a);
void hc_combine_rms_multi(hipStream_t stream, const float * block_out,
                          const float * inject_base, float * hc_x, const float * norm_w,
                          float * xn, size_t tokens, size_t n_embd, size_t n_streams,
                          float scale, float eps, size_t inject_stride, size_t inject_off);
bool gemv_bf16_f32_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                         float * out, size_t out_stride, const void * w, const float * x);
void gdn_decode_multi(hipStream_t stream, size_t tokens,
                      const float * qkv, size_t qkv_stride, float * conv_hist,
                      const float * conv_w, float * qkv_conv,
                      const float * alpha, const float * beta, const float * dt_bias,
                      const float * ssm_a, const float * z, const float * ssm_norm,
                      float * state, float * out, size_t n_k_heads, size_t n_v_heads,
                      size_t head_dim, size_t d_conv, float eps, size_t ab_stride,
                      size_t z_stride);
void qsa_select_topk(hipStream_t stream, const kata::QsaSelectArgs & a);
void qsa_sparse_attn(hipStream_t stream, const kata::QsaAttnArgs & a);
void shortconv_prefill(hipStream_t stream, const kata::ShortconvPrefillArgs & a);

struct GemvPtrBatch16 {
    float * out[16];
    const void * w[16];
    const void * x[16];
};

void gemv_q4_K_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                         const GemvPtrBatch16 & batch);

void gemv_q5_K_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                         const GemvPtrBatch16 & batch);

void gemv_iq4_xs_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                           const GemvPtrBatch16 & batch);

void gemv_q6_K_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                         const GemvPtrBatch16 & batch);

bool gemv_q4_K_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                          float * out, const void * w, const void * x_q8);
bool gemv_q5_K_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                          float * out, const void * w, const void * x_q8);
bool gemv_iq4_xs_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                            float * out, const void * w, const void * x_q8);
bool gemv_q6_K_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                          float * out, const void * w, const void * x_q8);
bool hc_down_silu_q8_0_multi(hipStream_t stream, size_t tokens, size_t n_down, size_t n_silu,
                             size_t cols, float * out, const void * w_q8_0, const float * x,
                             float scale);
bool hc_up_gate_mix_q8_0_multi(hipStream_t stream, size_t tokens, size_t n_embd, size_t n_streams,
                               size_t cols, size_t lo_stride, float * out, const void * w_q8_0,
                               const float * lo, const float * xn, float scale);
bool shexp_gate_up_silu_q8_0_multi(hipStream_t stream, size_t tokens, size_t n_ff, size_t cols,
                                   float * out, const void * w_q8_0, const float * x);
bool shexp_down_add_q8_0_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                               float * dst, const void * w_q8_0, const float * x,
                               const float * d_logit);

void repack_q4_K(hipStream_t stream, const void * src, void * dst, size_t n_blocks);
void repack_q6_K(hipStream_t stream, const void * src, void * dst, size_t n_blocks);
void gemv_gpu_q4_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                        const GemvPtrBatch16 & batch);
void gemv_gpu_q6_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                        const GemvPtrBatch16 & batch);

} // namespace kata::hip_kernels
