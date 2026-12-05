#pragma once
#include <cstddef>
#include "kata/types.h"
#include "kata/pool.h"

namespace kata {

// out[i] = dot(w + i*cols, x) for i in [0, rows), cols must be a multiple of QK.
using GemvFn = void (*)(size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x);

void gemv_q4_0_q8_0_ref   (size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x);
void gemv_q4_0_q8_0_avx2  (size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x);
void gemv_q4_0_q8_0_avx512(size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x);

// Best kernel the current CPU supports.
GemvFn gemv_q4_0_q8_0_best();
// Same math, one row per pass: used to test whether interleaving four weight
// streams hurts once the weights no longer fit in cache.
void gemv_q4_0_q8_0_avx512_r1(size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x);
const char * gemv_best_name();

// ---- q4_K x q8_K -------------------------------------------------------
// The format the shipped models actually use. 144 bytes per 256 values: same
// density as q4_0 but scales are amortised over 8 sub-blocks, and the min term
// rides on bsums instead of a per-block bias correction in the hot loop.
using GemvKNfn = void (*)(size_t rows, size_t cols, float * out, const block_q4_K * w, const block_q8_K * x);

void gemv_q4_K_q8_K_ref   (size_t rows, size_t cols, float * out, const block_q4_K * w, const block_q8_K * x);
void gemv_q4_K_q8_K_avx2  (size_t rows, size_t cols, float * out, const block_q4_K * w, const block_q8_K * x);
GemvKNfn gemv_q4_K_q8_K_best();
const char * gemv_K_best_name();
void gemv_q4_K_q8_K_mt(size_t rows, size_t cols, float * out, const block_q4_K * w, const block_q8_K * x, ThreadPool & pool);

// ---- q6_K x q8_K -------------------------------------------------------
// 22.3% of LFM2.5-24B-A2B by bytes and every attn_v / output tensor in both
// shipped models, so no forward pass is possible without it.
using GemvK6fn = void (*)(size_t rows, size_t cols, float * out, const block_q6_K * w, const block_q8_K * x);

void gemv_q6_K_q8_K_ref   (size_t rows, size_t cols, float * out, const block_q6_K * w, const block_q8_K * x);
void gemv_q6_K_q8_K_avx2  (size_t rows, size_t cols, float * out, const block_q6_K * w, const block_q8_K * x);
GemvK6fn gemv_q6_K_q8_K_best();
void gemv_q6_K_q8_K_mt(size_t rows, size_t cols, float * out, const block_q6_K * w, const block_q8_K * x, ThreadPool & pool);

// Batched driver: `n_batch` independent matrices of `rows` each, each with its
// own weight base and its own activation row. The whole batch is split across
// workers by global row index, so one pool wake-up covers `n_batch` matvecs.
// Workers are the scarce resource here: a 1536-row call moves ~1.5 MB and a
// worker is still starting up when the slice ends.
void gemv_q4_K_q8_K_mt_batch(size_t n_batch, size_t rows, size_t cols, float * out,
                             const block_q4_K * const * w, const block_q8_K * const * x,
                             ThreadPool & pool);
void gemv_q6_K_q8_K_mt_batch(size_t n_batch, size_t rows, size_t cols, float * out,
                             const block_q6_K * const * w, const block_q8_K * const * x,
                             ThreadPool & pool);

// Fused multi-threaded driver for Attention Q, K, V projections sharing one
// activation vector. Issues a single pool dispatch covering qw (Q4_K),
// kw (Q4_K), and vw (Q6_K) rows.
void gemv_qkv_mt(size_t qw, size_t kw, size_t vw, size_t cols,
                 float * q, float * k, float * v,
                 const block_q4_K * wq, const block_q4_K * wk, const block_q6_K * wv,
                 const block_q8_K * x, ThreadPool & pool);

// ---- f32 x f32 ---------------------------------------------------------
// Dense F32 GEMV, used for the router gate projection (e.g. 64x2048 in MoE).
void gemv_f32_ref (size_t rows, size_t cols, float * out, const float * w, const float * x);
void gemv_f32_avx2(size_t rows, size_t cols, float * out, const float * w, const float * x);
void gemv_f32     (size_t rows, size_t cols, float * out, const float * w, const float * x);

// Multi-threaded driver. Rows are split into one contiguous block per worker so
// each worker streams a single region of the weight matrix (TLB friendly).
void gemv_q4_0_q8_0_mt(size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x, ThreadPool & pool);

// Convenience: lazily creates one pool of default_threads().
void gemv_q4_0_q8_0_auto(size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x);
void gemv_q4_0_q8_0_auto(size_t rows, size_t cols, float * out, const block_q4_0 * w, const block_q8_0 * x, unsigned n_threads);

// ---- additional ggml formats (Qwen4 CPU fallback / miss-expert paths) ------
// Scalar reference oracles; the typed dispatcher below routes to the AVX2
// q4_K/q6_K/f32 paths where those exist.
float vec_dot_q5_K_q8_K_ref(size_t n, const block_q5_K * x, const block_q8_K * y);
void gemv_q5_K_q8_K    (size_t rows, size_t cols, float * out, const block_q5_K * w, const block_q8_K * x);
void gemv_q8_0_f32_ref (size_t rows, size_t cols, float * out, const block_q8_0 * w, const float * x);
void gemv_iq4_xs_q8_K  (size_t rows, size_t cols, float * out, const block_iq4_xs * w, const block_q8_K * x);
void gemv_iq4_nl_f32   (size_t rows, size_t cols, float * out, const block_iq4_nl * w, const float * x);
void gemv_bf16_f32     (size_t rows, size_t cols, float * out, const uint16_t * w, const float * x);
void gemv_f16_f32      (size_t rows, size_t cols, float * out, const uint16_t * w, const float * x);

// Generic typed GEMV: y[r] = dot(w_row_r, x_f32), multi-threaded over rows.
// Fast integer-dot path for Q4_K, Q6_K, Q5_K, Q8_0, IQ4_XS, IQ4_NL; AVX2/F32 path
// for BF16/F16/F32; fallback dequantize_row + dot for remaining IQ types.
// `x_q8k` may be null: if the chosen path needs a q8_K row it is quantised once
// from `x_f32`. Supported ggml_type ids: 0, 1, 8, 10, 12, 13, 14, 16, 17, 18,
// 20, 21, 22, 23, 29, 30.
void gemv_typed_mt(uint32_t ggml_type, size_t rows, size_t cols,
                   float * out, const void * w,
                   const float * x_f32, const block_q8_K * x_q8k,
                   ThreadPool & pool);

// ---- Gated DeltaNet / hyper-connection CPU reference primitives -----------
// Single-token Gated DeltaNet recurrence, scalar oracle for the gdn_delta
// kernel (src/hip/hip_kernels.hip:6112). `qkv` holds one token of the
// conv+SiLU output laid out [q heads | k heads | v heads] with per-head
// head_dim; q and k are L2-normalised per key head here (eps inside the sqrt,
// like gdn_l2_norm_qk_kernel) and q is scaled by 1/sqrt(head_dim). `state` is
// [n_v_heads][head_dim][head_dim] with element state[vh*head_dim*head_dim +
// v*head_dim + k], matching the kernel's s_head[(j0+r)*head_dim + tid]. alpha
// -> softplus(+dt_bias) -> decay g = exp(ssm_a * sp); beta -> sigmoid gate b.
void gdn_step_ref(const float * qkv, const float * alpha, const float * beta,
                  const float * dt_bias, const float * ssm_a,
                  float * state, float * out,
                  size_t n_k_heads, size_t n_v_heads, size_t head_dim, float eps);

inline constexpr int HC_STREAMS = 4;

// Hyper-connection step, phase 1 (before the layer): mix the HC_STREAMS
// residual streams (streams[h*D + d], stream 0 is the base) into the layer
// input. Dynamic mix weights come from the RMS-normalised streams through a
// per-stream linear projection:
//   a[h]    = tanh(mix_b[h] + sum_j dot(mix_w[(h*HC + j)*D ..], rmsnorm(s_j)))
//   layer_in[d] = sum_h (1 + a[h]) * expand[h*D + d] * streams[h*D + d]
// coeffs receives the HC_STREAMS mix weights for testing / phase 2.
void hc_mix_in_ref(const float * streams, size_t D,
                   const float * expand, const float * mix_w, const float * mix_b,
                   float * layer_in, float * coeffs, float eps);

// Phase 2 (after the layer ran on layer_in): update the streams in place.
//   w[h]    = tanh(upd_b[h] + sum_j dot(upd_w[(h*HC + j)*D ..], rmsnorm(s_j)))
//   streams[0] = layer_out; streams[h] = w[h]*streams[h] + (1-w[h])*layer_out
// Gates are read from the pre-update streams.
void hc_mix_out_ref(float * streams, size_t D,
                    const float * upd_w, const float * upd_b,
                    const float * layer_out, float * gates, float eps);

} // namespace kata
