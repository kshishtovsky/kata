// EXP-009: Full 40-Layer Stacked GPU Decode Benchmark (Baseline Graph vs Optimized Stack Graph)
// Cold 1.54 GB weights + KV cache @ ctx=128 and ctx=8192
// Stack:
//  1) gemv_q4_K_ilp4 (8t/row, zero-barrier wave32)
//  2) add_rms_norm_q8_K_wave32 (1 barrier, zero-LDS quantize)
//  3) qk_rms_norm_rope_fused (4 launches -> 1 launch/attn)
//  4) fused wqkv (3 launches -> 1 launch/attn)
//  5) shortconv_step_q8_K (eliminates 30 quantize_q8_K launches)
//  6) moe_topk_prepare_wave (64 threads, no local-mem spill)
//  7) attn_decode_opt_splitk (SPLIT_K=32, exp2f)
//  8) gpu_argmax + 4B D2H (eliminates 512KB D2H + CPU argmax)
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
constexpr int OPT_SPLIT_K = 32;
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float f16_dev(uint16_t h) {
    _Float16 f; __builtin_memcpy(&f, &h, 2); return static_cast<float>(f);
}
__device__ __forceinline__ int sdot4_dev(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
__device__ __forceinline__ void scale_min_dev(int j, const uint8_t * q, unsigned char * sc, unsigned char * m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

__global__ void gemv_q4_K_ilp4(kata::hip_kernels::GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7, slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
        const int j = 64 * lane;
        const uint4 y0a_v = *reinterpret_cast<const uint4 *>(ab.qs + j);
        const uint4 y0b_v = *reinterpret_cast<const uint4 *>(ab.qs + j + 16);
        const uint4 y1a_v = *reinterpret_cast<const uint4 *>(ab.qs + j + 32);
        const uint4 y1b_v = *reinterpret_cast<const uint4 *>(ab.qs + j + 48);
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        const int * py0a = reinterpret_cast<const int *>(&y0a_v);
        const int * py0b = reinterpret_cast<const int *>(&y0b_v);
        const int * py1a = reinterpret_cast<const int *>(&y1a_v);
        const int * py1b = reinterpret_cast<const int *>(&y1b_v);
        int acc0 = 0, acc1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const unsigned int w0 = qw[wi], w1 = qw2[wi];
            acc0 = sdot4_dev(static_cast<int>(w0 & 0x0F0F0F0Fu), py0a[wi], acc0);
            acc1 = sdot4_dev(static_cast<int>((w0 >> 4) & 0x0F0F0F0Fu), py1a[wi], acc1);
            acc0 = sdot4_dev(static_cast<int>(w1 & 0x0F0F0F0Fu), py0b[wi], acc0);
            acc1 = sdot4_dev(static_cast<int>((w1 >> 4) & 0x0F0F0F0Fu), py1b[wi], acc1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(acc0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(acc1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) batch.out[slab][row] = acc;
}

__global__ void add_rms_norm_q8_K_wave32(float * __restrict__ x_inout, const float * __restrict__ add_src,
                                         const float * __restrict__ w, float * __restrict__ out_f32,
                                         kata::block_q8_K * __restrict__ out_q8_K, size_t cols, float eps) {
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    float sum_sq = 0.0f;
    for (size_t c = static_cast<size_t>(tid); c < cols; c += 256) {
        float v = x_inout[c];
        if (add_src) { v += add_src[c]; x_inout[c] = v; }
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[wave] = sum_sq;
    __syncthreads();
    float tot = s_warp[lane & 7];
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffull, tot, off);
    const float inv_rms = rsqrtf(tot / static_cast<float>(cols) + eps);
    const size_t nb = cols / kata::QK_K;
    for (size_t bi = static_cast<size_t>(wave); bi < nb; bi += 8) {
        const size_t base = bi * kata::QK_K + static_cast<size_t>(lane) * 8;
        float vals[8], amax = 0.0f, maxv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = (x_inout[base + k] * inv_rms) * (w ? w[base + k] : 1.0f);
            vals[k] = v;
            if (out_f32) out_f32[base + k] = v;
            const float av = fabsf(v);
            if (av > amax) { amax = av; maxv = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o_amax = __shfl_xor_sync(0xffffffffull, amax, off);
            const float o_maxv = __shfl_xor_sync(0xffffffffull, maxv, off);
            if (o_amax > amax) { amax = o_amax; maxv = o_maxv; }
        }
        if (amax == 0.0f) {
            if (lane == 0) out_q8_K[bi].d = 0.0f;
            *reinterpret_cast<int2 *>(out_q8_K[bi].qs + lane * 8) = make_int2(0, 0);
            if (lane < 16) out_q8_K[bi].bsums[lane] = 0;
            continue;
        }
        const float iscale = -127.0f / maxv;
        int8_t q8[8]; int sum8 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = __float2int_rn(iscale * vals[k]);
            if (q > 127) q = 127; if (q < -128) q = -128;
            q8[k] = static_cast<int8_t>(q); sum8 += q;
        }
        uint64_t packed = 0; __builtin_memcpy(&packed, q8, 8);
        *reinterpret_cast<uint64_t *>(out_q8_K[bi].qs + lane * 8) = packed;
        const int pair_sum = sum8 + __shfl_xor_sync(0xffffffffull, sum8, 1);
        if ((lane & 1) == 0) out_q8_K[bi].bsums[lane >> 1] = static_cast<int16_t>(pair_sum);
        if (lane == 0) out_q8_K[bi].d = 1.0f / iscale;
    }
}

__global__ void qk_rms_norm_rope_fused(float * __restrict__ q, float * __restrict__ k,
                                       const float * __restrict__ q_norm_w, const float * __restrict__ k_norm_w,
                                       size_t n_q_heads, size_t n_k_heads, size_t head_dim,
                                       size_t pos, float theta_base, float eps) {
    const size_t h = blockIdx.x, half = head_dim >> 1, lane = threadIdx.x & 31;
    const bool is_q = (h < n_q_heads);
    float * vec = is_q ? (q + h * head_dim) : (k + (h - n_q_heads) * head_dim);
    const float * nw = is_q ? q_norm_w : k_norm_w;
    float v0 = vec[lane], v1 = vec[lane + half], ssq = v0 * v0 + v1 * v1;
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xffffffffull, ssq, off);
    const float inv_rms = rsqrtf(ssq / static_cast<float>(head_dim) + eps);
    v0 *= inv_rms * nw[lane]; v1 *= inv_rms * nw[lane + half];
    const float freq = powf(theta_base, -2.0f * static_cast<float>(lane) / static_cast<float>(head_dim));
    float s, c; sincosf(static_cast<float>(pos) * freq, &s, &c);
    vec[lane] = v0 * c - v1 * s; vec[lane + half] = v0 * s + v1 * c;
}

__global__ void shortconv_step_q8_K(const float * __restrict__ b, const float * __restrict__ c,
                                    const float * __restrict__ x, float * __restrict__ hist,
                                    const float * __restrict__ kern, size_t d_conv, size_t nc,
                                    kata::block_q8_K * __restrict__ out_q8_K) {
    const size_t bi = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t col = bi * kata::QK_K + static_cast<size_t>(tid);
    float out_v = 0.0f;
    if (col < nc) {
        const float bx = b[col] * x[col];
        const float * kw = kern + col * (d_conv + 1);
        const float h0 = hist[col], h1 = hist[nc + col];
        const float acc = bx * kw[2] + h0 * kw[0] + h1 * kw[1];
        hist[col] = h1; hist[nc + col] = bx;
        out_v = c[col] * acc;
    }
    __shared__ float s_abs[256], s_val[256]; __shared__ int s_qs[256];
    s_abs[tid] = fabsf(out_v); s_val[tid] = out_v; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_abs[tid + s] > s_abs[tid]) { s_abs[tid] = s_abs[tid + s]; s_val[tid] = s_val[tid + s]; }
        __syncthreads();
    }
    if (s_abs[0] == 0.0f) {
        if (tid == 0) out_q8_K[bi].d = 0.0f;
        out_q8_K[bi].qs[tid] = 0; if (tid < 16) out_q8_K[bi].bsums[tid] = 0; return;
    }
    const float iscale = -127.0f / s_val[0];
    int q = __float2int_rn(iscale * out_v); if (q > 127) q = 127; if (q < -128) q = -128;
    out_q8_K[bi].qs[tid] = static_cast<int8_t>(q); s_qs[tid] = q; __syncthreads();
    if (tid < 16) {
        int bsum = 0; for (int k = 0; k < 16; ++k) bsum += s_qs[tid * 16 + k];
        out_q8_K[bi].bsums[tid] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) out_q8_K[bi].d = 1.0f / iscale;
}

__global__ void attn_decode_opt_splitk(const float * __restrict__ q, const float * __restrict__ k_cache,
                                       const float * __restrict__ v_cache, size_t kv_len, size_t n_ctx,
                                       size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale,
                                       float * __restrict__ split_scratch) {
    const size_t kvh = blockIdx.x, split = blockIdx.y;
    const size_t group = n_heads / n_kv_heads, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const size_t qh0 = kvh * group, d0 = lane, d1 = lane + 32, head_off = kvh * n_ctx * head_dim;
    float q0[8] = {}, q1[8] = {}, acc0[8] = {}, acc1[8] = {}, m_max[8], l_sum[8];
    const float scale_log2 = scale * LOG2E;
    for (size_t g = 0; g < group; ++g) {
        q0[g] = q[(qh0 + g) * head_dim + d0] * scale_log2;
        q1[g] = q[(qh0 + g) * head_dim + d1] * scale_log2;
        m_max[g] = -1e30f; l_sum[g] = 0.0f;
    }
    for (size_t t = split * 4 + wave; t < kv_len; t += OPT_SPLIT_K * 4) {
        const float * kh = k_cache + head_off + t * head_dim, * vh = v_cache + head_off + t * head_dim;
        const float k0 = kh[d0], k1 = kh[d1], v0 = vh[d0], v1 = vh[d1];
        #pragma unroll
        for (size_t g = 0; g < group; ++g) {
            float dot = q0[g] * k0 + q1[g] * k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffull, dot, off, 32);
            const float m_new = fmaxf(m_max[g], dot);
            const float alpha = (l_sum[g] > 0.0f) ? exp2f(m_max[g] - m_new) : 0.0f;
            const float p = exp2f(dot - m_new);
            l_sum[g] = l_sum[g] * alpha + p; m_max[g] = m_new;
            acc0[g] = acc0[g] * alpha + p * v0; acc1[g] = acc1[g] * alpha + p * v1;
        }
    }
    __shared__ float sm[4][8], sl[4][8], sa[4][8][64];
    for (size_t g = 0; g < group; ++g) {
        if (lane == 0) { sm[wave][g] = m_max[g]; sl[wave][g] = l_sum[g]; }
        sa[wave][g][d0] = acc0[g]; sa[wave][g][d1] = acc1[g];
    }
    __syncthreads();
    if (wave == 0) {
        const size_t stride = head_dim + 2;
        for (size_t g = 0; g < group; ++g) {
            float mt = -1e30f; for (int w = 0; w < 4; ++w) if (sl[w][g] > 0.0f && sm[w][g] > mt) mt = sm[w][g];
            float lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
            for (int w = 0; w < 4; ++w) if (sl[w][g] > 0.0f) {
                const float aw = exp2f(sm[w][g] - mt); lt += sl[w][g] * aw;
                a0 += sa[w][g][d0] * aw; a1 += sa[w][g][d1] * aw;
            }
            float * dst = split_scratch + ((kvh * OPT_SPLIT_K + split) * group + g) * stride;
            if (lane == 0) { dst[0] = mt; dst[1] = lt; } dst[2 + d0] = a0; dst[2 + d1] = a1;
        }
    }
}

__global__ void attn_decode_opt_reduce(const float * __restrict__ split_scratch, size_t n_heads,
                                       size_t n_kv_heads, size_t head_dim, float * __restrict__ out) {
    const size_t kvh = blockIdx.x, group = n_heads / n_kv_heads, d = threadIdx.x, stride = head_dim + 2;
    for (size_t g = 0; g < group; ++g) {
        float mt = -1e30f;
        for (int s = 0; s < OPT_SPLIT_K; ++s) {
            const float * src = split_scratch + ((kvh * OPT_SPLIT_K + s) * group + g) * stride;
            if (src[1] > 0.0f && src[0] > mt) mt = src[0];
        }
        float lt = 0.0f, acc = 0.0f;
        for (int s = 0; s < OPT_SPLIT_K; ++s) {
            const float * src = split_scratch + ((kvh * OPT_SPLIT_K + s) * group + g) * stride;
            if (src[1] > 0.0f) { const float aw = exp2f(src[0] - mt); lt += src[1] * aw; acc += src[2 + d] * aw; }
        }
        out[(kvh * group + g) * head_dim + d] = (lt > 0.0f) ? (acc / lt) : 0.0f;
    }
}

__global__ void argmax_stage1(const float * __restrict__ logits, size_t n, float * __restrict__ bv, uint32_t * __restrict__ bi) {
    float best_v = -1e38f; uint32_t best_i = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (logits[i] > best_v) { best_v = logits[i]; best_i = static_cast<uint32_t>(i); }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffull, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffull, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8]; __shared__ uint32_t si[8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[wave] = best_v; si[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? sv[lane] : -1e38f; uint32_t ix = (lane < 8) ? si[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffull, v, off); uint32_t oi = __shfl_xor_sync(0xffffffffull, ix, off);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) { bv[blockIdx.x] = v; bi[blockIdx.x] = ix; }
    }
}

__global__ void argmax_stage2(const float * __restrict__ bv, const uint32_t * __restrict__ bi, size_t nb, uint32_t * __restrict__ out) {
    const int lane = threadIdx.x & 31; float v = -1e38f; uint32_t ix = 0;
    for (size_t i = lane; i < nb; i += 32) if (bv[i] > v) { v = bv[i]; ix = bi[i]; }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffull, v, off); uint32_t oi = __shfl_xor_sync(0xffffffffull, ix, off);
        if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
    }
    if (lane == 0) *out = ix;
}

} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    const size_t n_embd = 2048, n_head = 32, n_head_kv = 8, head_dim = 64, qw = 2048, kw = 512;
    const size_t n_ff = 11776, n_expert = 64, top_k = 4, n_ff_exp = 1536, n_vocab = 128000, n_ctx = 8192;
    const size_t nb_embd = 8, nb_ff = 46, nb_exp = 6;

    // Allocate cold 1.54 GB weight pool (distinct weights per layer!)
    const size_t pool_bytes = 1600ULL * 1024 * 1024;
    uint8_t * d_pool = nullptr;
    (void)hipMalloc(&d_pool, pool_bytes);
    (void)hipMemset(d_pool, 1, pool_bytes);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void * {
        bytes = (bytes + 255) & ~size_t(255);
        void * p = d_pool + off;
        off += bytes;
        if (off > pool_bytes) off = 0;
        return p;
    };

    // Per-layer weight pointers
    void * w_q[10], * w_k[10], * w_v[10], * w_qkv[10], * w_o[10];
    void * w_in[30], * w_out[30];
    void * w_dg[2], * w_du[2], * w_dd[2];
    void * d_gp[38], * d_up[38], * d_dp[38];
    void * w_gate_inp[38], * w_exp_b[38];
    for (int i = 0; i < 10; ++i) {
        w_qkv[i] = take((qw + 2 * kw) * nb_embd * sizeof(kata::block_q4_K));
        w_q[i] = w_qkv[i];
        w_k[i] = static_cast<uint8_t *>(w_qkv[i]) + qw * nb_embd * sizeof(kata::block_q4_K);
        w_v[i] = static_cast<uint8_t *>(w_k[i]) + kw * nb_embd * sizeof(kata::block_q4_K);
        w_o[i] = take(n_embd * nb_embd * sizeof(kata::block_q4_K));
    }
    for (int i = 0; i < 30; ++i) {
        w_in[i] = take(3 * n_embd * nb_embd * sizeof(kata::block_q4_K));
        w_out[i] = take(n_embd * nb_embd * sizeof(kata::block_q4_K));
    }
    for (int i = 0; i < 2; ++i) {
        w_dg[i] = take(n_ff * nb_embd * sizeof(kata::block_q4_K));
        w_du[i] = take(n_ff * nb_embd * sizeof(kata::block_q4_K));
        w_dd[i] = take(n_embd * nb_ff * sizeof(kata::block_q6_K));
    }
    for (int i = 0; i < 38; ++i) {
        void * eg = take(top_k * n_ff_exp * nb_embd * sizeof(kata::block_q4_K));
        void * eu = take(top_k * n_ff_exp * nb_embd * sizeof(kata::block_q4_K));
        void * ed = take(top_k * n_embd * nb_exp * sizeof(kata::block_q6_K));
        std::vector<const void *> hg(n_expert), hu(n_expert), hd(n_expert);
        for (size_t e = 0; e < n_expert; ++e) {
            size_t slot = e % top_k;
            hg[e] = static_cast<uint8_t *>(eg) + slot * n_ff_exp * nb_embd * sizeof(kata::block_q4_K);
            hu[e] = static_cast<uint8_t *>(eu) + slot * n_ff_exp * nb_embd * sizeof(kata::block_q4_K);
            hd[e] = static_cast<uint8_t *>(ed) + slot * n_embd * nb_exp * sizeof(kata::block_q6_K);
        }
        (void)hipMalloc(&d_gp[i], n_expert * sizeof(void *));
        (void)hipMalloc(&d_up[i], n_expert * sizeof(void *));
        (void)hipMalloc(&d_dp[i], n_expert * sizeof(void *));
        (void)hipMemcpy(d_gp[i], hg.data(), n_expert * sizeof(void *), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_up[i], hu.data(), n_expert * sizeof(void *), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_dp[i], hd.data(), n_expert * sizeof(void *), hipMemcpyHostToDevice);
        (void)hipMalloc(&w_gate_inp[i], n_expert * n_embd * 4);
        (void)hipMalloc(&w_exp_b[i], n_expert * 4);
    }
    void * w_lm = take(n_vocab * nb_embd * sizeof(kata::block_q6_K));

    // Scratch & KV
    float * d_x, * d_add, * d_w, * d_f32, * d_q, * d_k, * d_v, * d_attn, * d_qn, * d_kn;
    float * d_bcx, * d_hist, * d_ckern, * d_spr, * d_fg, * d_fu, * d_logits;
    float * d_kc, * d_vc, * d_split16, * d_split32, * d_moe_gu, * d_moe_down, * d_bv;
    uint32_t * d_bi, * d_tok;
    void * d_aq, * d_aq_ff, * d_moe_aq_d, * d_moe_sc;
    size_t * d_pos;
    (void)hipMalloc(&d_x, n_embd * 4); (void)hipMalloc(&d_add, n_embd * 4); (void)hipMalloc(&d_w, n_embd * 4);
    (void)hipMalloc(&d_f32, n_embd * 4); (void)hipMalloc(&d_q, qw * 4); (void)hipMalloc(&d_k, kw * 4);
    (void)hipMalloc(&d_v, kw * 4); (void)hipMalloc(&d_attn, qw * 4);
    (void)hipMalloc(&d_qn, head_dim * 4); (void)hipMalloc(&d_kn, head_dim * 4);
    (void)hipMalloc(&d_bcx, 3 * n_embd * 4); (void)hipMalloc(&d_hist, 30 * 2 * n_embd * 4);
    (void)hipMalloc(&d_ckern, 3 * n_embd * 4); (void)hipMalloc(&d_spr, n_embd * 4);
    (void)hipMalloc(&d_fg, n_ff * 4); (void)hipMalloc(&d_fu, n_ff * 4);
    (void)hipMalloc(&d_logits, n_vocab * 4);
    (void)hipMalloc(&d_kc, 10 * n_head_kv * n_ctx * head_dim * 4);
    (void)hipMalloc(&d_vc, 10 * n_head_kv * n_ctx * head_dim * 4);
    (void)hipMalloc(&d_split16, n_head_kv * 16 * 4 * (head_dim + 2) * 4);
    (void)hipMalloc(&d_split32, n_head_kv * OPT_SPLIT_K * 4 * (head_dim + 2) * 4);
    (void)hipMalloc(&d_moe_gu, 2 * top_k * n_ff_exp * 4);
    (void)hipMalloc(&d_moe_down, top_k * n_embd * 4);
    (void)hipMalloc(&d_aq, nb_embd * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_aq_ff, nb_ff * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_moe_aq_d, top_k * nb_exp * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_moe_sc, 65536);
    (void)hipMalloc(&d_bv, 128 * 4); (void)hipMalloc(&d_bi, 128 * 4); (void)hipMalloc(&d_tok, 4);
    (void)hipMalloc(&d_pos, 8);
    (void)hipMemset(d_x, 0, n_embd * 4); (void)hipMemset(d_kc, 0, 10 * n_head_kv * n_ctx * head_dim * 4);
    (void)hipMemset(d_vc, 0, 10 * n_head_kv * n_ctx * head_dim * 4);

    std::vector<float> h_x(n_embd, 0.1f), h_logits(n_vocab, 0.0f);

    auto run_bench = [&](bool opt_stack, size_t kv_len) {
        hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
        (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
        if (!opt_stack) {
            kata::hip_kernels::rms_norm_q8_K(st, d_x, d_w, nullptr, d_aq, n_embd, 1e-5f);
        } else {
            hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x, nullptr, d_w, nullptr,
                               static_cast<kata::block_q8_K *>(d_aq), n_embd, 1e-5f);
        }
        int a_i = 0, c_i = 0, m_i = 0, d_i = 0;
        for (int il = 0; il < 40; ++il) {
            const bool is_attn = (il == 2 || il == 5 || il == 9 || il == 13 || il == 17 ||
                                  il == 21 || il == 25 || il == 29 || il == 33 || il == 37);
            if (is_attn) {
                if (!opt_stack) {
                    kata::hip_kernels::GemvPtrBatch16 bq{}, bk{}, bv{}, bo{};
                    bq.out[0] = d_q; bq.w[0] = w_q[a_i]; bq.x[0] = d_aq;
                    bk.out[0] = d_k; bk.w[0] = w_k[a_i]; bk.x[0] = d_aq;
                    bv.out[0] = d_v; bv.w[0] = w_v[a_i]; bv.x[0] = d_aq;
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, qw, n_embd, bq);
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, kw, n_embd, bk);
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, kw, n_embd, bv);
                    kata::hip_kernels::rms_norm(st, d_q, d_qn, d_q, n_head, head_dim, 1e-5f);
                    kata::hip_kernels::rms_norm(st, d_k, d_kn, d_k, n_head_kv, head_dim, 1e-5f);
                    kata::hip_kernels::rope(st, d_q, n_head, head_dim, kv_len - 1, 10000.0f, false, d_pos);
                    kata::hip_kernels::rope(st, d_k, n_head_kv, head_dim, kv_len - 1, 10000.0f, false, d_pos);
                    float * kc = d_kc + a_i * n_head_kv * n_ctx * head_dim;
                    float * vc = d_vc + a_i * n_head_kv * n_ctx * head_dim;
                    kata::hip_kernels::write_kv(st, kc, vc, kv_len - 1, n_ctx, n_head_kv, head_dim, d_k, d_v, d_pos);
                    kata::hip_kernels::attn_decode(st, d_q, kc, vc, kv_len, n_ctx, n_head, n_head_kv, head_dim,
                                                   0.125f, d_attn, d_pos, d_split16);
                    kata::hip_kernels::quantize_q8_K(st, d_attn, d_aq, qw);
                    bo.out[0] = d_add; bo.w[0] = w_o[a_i]; bo.x[0] = d_aq;
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_embd, qw, bo);
                } else {
                    kata::hip_kernels::GemvPtrBatch16 bqkv{}, bo{};
                    bqkv.out[0] = d_q; bqkv.w[0] = w_qkv[a_i]; bqkv.x[0] = d_aq;
                    hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((qw + 2 * kw + 31) / 32, 1), dim3(256), 0, st, bqkv, qw + 2 * kw, nb_embd, 1);
                    hipLaunchKernelGGL(qk_rms_norm_rope_fused, dim3(n_head + n_head_kv), dim3(32), 0, st,
                                       d_q, d_k, d_qn, d_kn, n_head, n_head_kv, head_dim, kv_len - 1, 10000.0f, 1e-5f);
                    float * kc = d_kc + a_i * n_head_kv * n_ctx * head_dim;
                    float * vc = d_vc + a_i * n_head_kv * n_ctx * head_dim;
                    kata::hip_kernels::write_kv(st, kc, vc, kv_len - 1, n_ctx, n_head_kv, head_dim, d_k, d_v, d_pos);
                    hipLaunchKernelGGL(attn_decode_opt_splitk, dim3(n_head_kv, OPT_SPLIT_K), dim3(128), 0, st,
                                       d_q, kc, vc, kv_len, n_ctx, n_head, n_head_kv, head_dim, 0.125f, d_split32);
                    hipLaunchKernelGGL(attn_decode_opt_reduce, dim3(n_head_kv), dim3(head_dim), 0, st,
                                       d_split32, n_head, n_head_kv, head_dim, d_attn);
                    kata::hip_kernels::quantize_q8_K(st, d_attn, d_aq, qw);
                    bo.out[0] = d_add; bo.w[0] = w_o[a_i]; bo.x[0] = d_aq;
                    hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((n_embd + 31) / 32, 1), dim3(256), 0, st, bo, n_embd, nb_embd, 1);
                }
                ++a_i;
            } else {
                if (!opt_stack) {
                    kata::hip_kernels::GemvPtrBatch16 bi{}, bo{};
                    bi.out[0] = d_bcx; bi.w[0] = w_in[c_i]; bi.x[0] = d_aq;
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, 3 * n_embd, n_embd, bi);
                    kata::hip_kernels::shortconv_step(st, d_bcx, d_bcx + n_embd, d_bcx + 2 * n_embd,
                                                      d_hist + c_i * 2 * n_embd, d_ckern, 2, n_embd, d_spr);
                    kata::hip_kernels::quantize_q8_K(st, d_spr, d_aq, n_embd);
                    bo.out[0] = d_add; bo.w[0] = w_out[c_i]; bo.x[0] = d_aq;
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_embd, n_embd, bo);
                } else {
                    kata::hip_kernels::GemvPtrBatch16 bi{}, bo{};
                    bi.out[0] = d_bcx; bi.w[0] = w_in[c_i]; bi.x[0] = d_aq;
                    hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((3 * n_embd + 31) / 32, 1), dim3(256), 0, st, bi, 3 * n_embd, nb_embd, 1);
                    hipLaunchKernelGGL(shortconv_step_q8_K, dim3(nb_embd), dim3(256), 0, st,
                                       d_bcx, d_bcx + n_embd, d_bcx + 2 * n_embd,
                                       d_hist + c_i * 2 * n_embd, d_ckern, 2, n_embd,
                                       static_cast<kata::block_q8_K *>(d_aq));
                    bo.out[0] = d_add; bo.w[0] = w_out[c_i]; bo.x[0] = d_aq;
                    hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((n_embd + 31) / 32, 1), dim3(256), 0, st, bo, n_embd, nb_embd, 1);
                }
                ++c_i;
            }
            if (!opt_stack) {
                kata::hip_kernels::add_rms_norm_q8_K(st, d_x, d_add, d_w, d_f32, d_aq, n_embd, 1e-5f);
            } else {
                hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x, d_add, d_w, d_f32,
                                   static_cast<kata::block_q8_K *>(d_aq), n_embd, 1e-5f);
            }
            if (il < 2) {
                kata::hip_kernels::GemvPtrBatch16 bg{}, bu{}, bd{};
                bg.out[0] = d_fg; bg.w[0] = w_dg[d_i]; bg.x[0] = d_aq;
                bu.out[0] = d_fu; bu.w[0] = w_du[d_i]; bu.x[0] = d_aq;
                if (!opt_stack) {
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_ff, n_embd, bg);
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, n_ff, n_embd, bu);
                } else {
                    hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((n_ff + 31) / 32, 1), dim3(256), 0, st, bg, n_ff, nb_embd, 1);
                    hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((n_ff + 31) / 32, 1), dim3(256), 0, st, bu, n_ff, nb_embd, 1);
                }
                kata::hip_kernels::silu_mul(st, d_fg, d_fu, d_fg, n_ff);
                kata::hip_kernels::quantize_q8_K(st, d_fg, d_aq_ff, n_ff);
                bd.out[0] = d_add; bd.w[0] = w_dd[d_i]; bd.x[0] = d_aq_ff;
                kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, n_embd, n_ff, bd);
                ++d_i;
            } else {
                kata::MoeGpuLayerArgs ma{};
                ma.n_expert = n_expert; ma.n_expert_used = top_k; ma.n_embd = n_embd; ma.n_ff_exp = n_ff_exp;
                ma.t_ge = 12; ma.t_ue = 12; ma.t_de = 14; ma.sigmoid_gate = true; ma.quantize_in = false;
                ma.gate_inp = static_cast<const float *>(w_gate_inp[m_i]);
                ma.exp_probs_b = static_cast<const float *>(w_exp_b[m_i]);
                ma.exp_gate_ptrs = static_cast<const void * const *>(d_gp[m_i]);
                ma.exp_up_ptrs = static_cast<const void * const *>(d_up[m_i]);
                ma.exp_down_ptrs = static_cast<const void * const *>(d_dp[m_i]);
                ma.d_in = d_f32; ma.d_out = d_add; ma.d_aq = d_aq;
                ma.d_gu = d_moe_gu; ma.d_down = d_moe_down; ma.d_aq_down = d_moe_aq_d; ma.d_scratch = d_moe_sc;
                kata::hip_kernels::moe_gpu_layer(st, ma);
                ++m_i;
            }
            if (!opt_stack) {
                kata::hip_kernels::add_rms_norm_q8_K(st, d_x, d_add, d_w, nullptr, d_aq, n_embd, 1e-5f);
            } else {
                hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x, d_add, d_w, nullptr,
                                   static_cast<kata::block_q8_K *>(d_aq), n_embd, 1e-5f);
            }
        }
        kata::hip_kernels::GemvPtrBatch16 blm{};
        blm.out[0] = d_logits; blm.w[0] = w_lm; blm.x[0] = d_aq;
        kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, n_vocab, n_embd, blm);
        if (opt_stack) {
            hipLaunchKernelGGL(argmax_stage1, dim3(128), dim3(256), 0, st, d_logits, n_vocab, d_bv, d_bi);
            hipLaunchKernelGGL(argmax_stage2, dim3(1), dim3(32), 0, st, d_bv, d_bi, 128, d_tok);
        }
        hipError_t err = hipStreamEndCapture(st, &g);
        if (err != hipSuccess) std::fprintf(stderr, "EndCapture err=%d\n", (int)err);
        err = hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        if (err != hipSuccess) std::fprintf(stderr, "GraphInst err=%d\n", (int)err);

        for (int w = 0; w < 5; ++w) {
            (void)hipMemcpyAsync(d_x, h_x.data(), n_embd * 4, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(d_pos, &kv_len, 8, hipMemcpyHostToDevice, st);
            (void)hipGraphLaunch(ge, st);
            if (!opt_stack) {
                (void)hipMemcpyAsync(h_logits.data(), d_logits, n_vocab * 4, hipMemcpyDeviceToHost, st);
                (void)hipStreamSynchronize(st);
            } else {
                uint32_t tok = 0;
                (void)hipMemcpyAsync(&tok, d_tok, 4, hipMemcpyDeviceToHost, st);
                (void)hipStreamSynchronize(st);
            }
        }
        std::vector<double> times;
        for (int r = 0; r < 20; ++r) {
            const auto t0 = Clock::now();
            (void)hipMemcpyAsync(d_x, h_x.data(), n_embd * 4, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(d_pos, &kv_len, 8, hipMemcpyHostToDevice, st);
            (void)hipGraphLaunch(ge, st);
            if (!opt_stack) {
                (void)hipMemcpyAsync(h_logits.data(), d_logits, n_vocab * 4, hipMemcpyDeviceToHost, st);
                (void)hipStreamSynchronize(st);
                volatile size_t best = 0;
                for (size_t i = 1; i < n_vocab; ++i) if (h_logits[i] > h_logits[best]) best = i;
            } else {
                uint32_t tok = 0;
                (void)hipMemcpyAsync(&tok, d_tok, 4, hipMemcpyDeviceToHost, st);
                (void)hipStreamSynchronize(st);
            }
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        (void)hipGraphExecDestroy(ge); (void)hipGraphDestroy(g);
        std::sort(times.begin(), times.end());
        return std::make_pair(times[10], times[18]);
    };

    auto [b128, b128_p95] = run_bench(false, 128);
    auto [o128, o128_p95] = run_bench(true, 128);
    auto [b8k, b8k_p95] = run_bench(false, 8191);
    auto [o8k, o8k_p95] = run_bench(true, 8191);

    std::printf("=== EXP-009 Stacked 40-Layer GPU Decode ===\n");
    std::printf("ctx=128 : base=%.3f ms (%.1f tok/s, p95=%.3f) -> stacked=%.3f ms (%.1f tok/s, p95=%.3f) | +%.1f%%\n",
                b128, 1000.0/b128, b128_p95, o128, 1000.0/o128, o128_p95, 100.0*(b128/o128 - 1.0));
    std::printf("ctx=8192: base=%.3f ms (%.1f tok/s, p95=%.3f) -> stacked=%.3f ms (%.1f tok/s, p95=%.3f) | +%.1f%%\n",
                b8k, 1000.0/b8k, b8k_p95, o8k, 1000.0/o8k, o8k_p95, 100.0*(b8k/o8k - 1.0));

    FILE * jf = std::fopen("E:/pet/kata/experiments/009_stacked_gpu_e2e/results.json", "w");
    std::fprintf(jf, "{\n"
                     "  \"ctx128_base_ms\": %.3f, \"ctx128_stacked_ms\": %.3f, \"ctx128_gain_pct\": %.1f,\n"
                     "  \"ctx8192_base_ms\": %.3f, \"ctx8192_stacked_ms\": %.3f, \"ctx8192_gain_pct\": %.1f\n"
                     "}\n",
                 b128, o128, 100.0*(b128/o128 - 1.0), b8k, o8k, 100.0*(b8k/o8k - 1.0));
    std::fclose(jf);
    return 0;
}
