// EXP-031: Wave 2 Stacked 40-Layer GPU Decode Benchmark (Wave 1 + Wave 2: Split-K=2 2048x2048 + moe_topk_wave64 + ilp4 inside MoE)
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
#include "experiments/010_harness/harness.h"

namespace {
constexpr int OPT_SPLIT_K = 32;
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float f16_dev(uint16_t h) { _Float16 f; __builtin_memcpy(&f, &h, 2); return static_cast<float>(f); }
__device__ __forceinline__ int sdot4_dev(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
__device__ __forceinline__ void scale_min_dev(int j, const uint8_t * q, unsigned char * sc, unsigned char * m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

struct MoeDevScratch {
    float logits[256];
    const void * w_gu[32];
    const void * x_gu[32];
    float * out_gu[32];
    const void * w_d[16];
    const void * x_d[16];
    float * out_d[16];
    float weights[16];
};

__global__ void gemv_q4_K_ilp4_ptrs(const void * const * w_ptrs, const void * const * x_ptrs,
                                    float * const * out_ptrs, int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7, slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(w_ptrs[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2*lane+0, blk.scales, &sc0, &m0); scale_min_dev(2*lane+1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32*lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32*lane + 16);
        const int j = 64 * lane;
        const uint4 y0a = *reinterpret_cast<const uint4 *>(ab.qs + j), y0b = *reinterpret_cast<const uint4 *>(ab.qs + j + 16);
        const uint4 y1a = *reinterpret_cast<const uint4 *>(ab.qs + j + 32), y1b = *reinterpret_cast<const uint4 *>(ab.qs + j + 48);
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0), * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        const int * p0a = reinterpret_cast<const int *>(&y0a), * p0b = reinterpret_cast<const int *>(&y0b);
        const int * p1a = reinterpret_cast<const int *>(&y1a), * p1b = reinterpret_cast<const int *>(&y1b);
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            a0 = sdot4_dev(static_cast<int>(qw[wi] & 0x0F0F0F0Fu), p0a[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw[wi] >> 4) & 0x0F0F0F0Fu), p1a[wi], a1);
            a0 = sdot4_dev(static_cast<int>(qw2[wi] & 0x0F0F0F0Fu), p0b[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw2[wi] >> 4) & 0x0F0F0F0Fu), p1b[wi], a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4*lane]) + static_cast<int>(ab.bsums[4*lane+1]);
        const int sy1 = static_cast<int>(ab.bsums[4*lane+2]) + static_cast<int>(ab.bsums[4*lane+3]);
        acc += d * static_cast<float>(sc0) * a0 - dmin * static_cast<float>(m0) * sy0;
        acc += d * static_cast<float>(sc1) * a1 - dmin * static_cast<float>(m1) * sy1;
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) out_ptrs[slab][row] = acc;
}

__global__ void gemv_q4_K_sk2(const kata::block_q4_K * __restrict__ base,
                              const kata::block_q8_K * __restrict__ x,
                              float * __restrict__ out, int rows, int nb) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7, sk = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (row >= rows) return;
    const int lane = qlane & 3, b_half = qlane >> 2;
    const int nb_half = nb >> 1;
    const int b_start = sk * nb_half;
    float acc = 0.0f;
    for (int bb = b_start + b_half; bb < b_start + nb_half; bb += 2) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2*lane+0, blk.scales, &sc0, &m0); scale_min_dev(2*lane+1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32*lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32*lane + 16);
        const int j = 64 * lane;
        const uint4 y0a = *reinterpret_cast<const uint4 *>(ab.qs + j), y0b = *reinterpret_cast<const uint4 *>(ab.qs + j + 16);
        const uint4 y1a = *reinterpret_cast<const uint4 *>(ab.qs + j + 32), y1b = *reinterpret_cast<const uint4 *>(ab.qs + j + 48);
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0), * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        const int * p0a = reinterpret_cast<const int *>(&y0a), * p0b = reinterpret_cast<const int *>(&y0b);
        const int * p1a = reinterpret_cast<const int *>(&y1a), * p1b = reinterpret_cast<const int *>(&y1b);
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            a0 = sdot4_dev(static_cast<int>(qw[wi] & 0x0F0F0F0Fu), p0a[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw[wi] >> 4) & 0x0F0F0F0Fu), p1a[wi], a1);
            a0 = sdot4_dev(static_cast<int>(qw2[wi] & 0x0F0F0F0Fu), p0b[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw2[wi] >> 4) & 0x0F0F0F0Fu), p1b[wi], a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4*lane]) + static_cast<int>(ab.bsums[4*lane+1]);
        const int sy1 = static_cast<int>(ab.bsums[4*lane+2]) + static_cast<int>(ab.bsums[4*lane+3]);
        acc += d * static_cast<float>(sc0) * a0 - dmin * static_cast<float>(m0) * sy0;
        acc += d * static_cast<float>(sc1) * a1 - dmin * static_cast<float>(m1) * sy1;
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) atomicAdd(&out[row], acc);
}

__global__ void moe_router_gemv_64(size_t n_expert, size_t n_embd, const float * __restrict__ gate_inp,
                                   const float * __restrict__ d_in, MoeDevScratch * sc) {
    const size_t e = blockIdx.x; if (e >= n_expert) return;
    const float4 * r4 = reinterpret_cast<const float4 *>(gate_inp + e * n_embd);
    const float4 * i4 = reinterpret_cast<const float4 *>(d_in);
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < (n_embd >> 2); c += blockDim.x) {
        const float4 a = r4[c], b = i4[c];
        sum += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffull, sum, off);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float t = sw[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffull, t, off);
        if (threadIdx.x == 0) sc->logits[e] = t;
    }
}

__global__ void moe_topk_wave64(size_t n_expert, size_t nu, size_t n_embd, size_t n_ff_exp,
                                const float * __restrict__ exp_b, const void * const * g_ptrs,
                                const void * const * u_ptrs, const void * const * d_ptrs,
                                const void * d_aq, float * d_gu, float * d_down, void * d_aq_d, MoeDevScratch * sc) {
    const int tid = static_cast<int>(threadIdx.x);
    float p = 0.0f, b = -1e38f;
    if (tid < static_cast<int>(n_expert)) { p = 1.0f / (1.0f + expf(-sc->logits[tid])); b = p + exp_b[tid]; }
    __shared__ float sp[64], sb[64]; sp[tid] = p; sb[tid] = b; __syncthreads();
    if (tid < 32) {
        float wsum = 0.0f; const size_t st = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
        for (size_t i = 0; i < nu; ++i) {
            float v0 = sb[tid], v1 = sb[tid + 32];
            int idx = (v1 > v0) ? (tid + 32) : tid; float val = (v1 > v0) ? v1 : v0;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffull, val, off); int oi = __shfl_xor_sync(0xffffffffull, idx, off);
                if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
            }
            if (tid == 0) {
                sb[idx] = -1e38f; sc->weights[i] = sp[idx]; wsum += sp[idx];
                sc->w_gu[2*i] = g_ptrs[idx]; sc->w_gu[2*i+1] = u_ptrs[idx];
                sc->out_gu[2*i] = d_gu + 2*i*n_ff_exp; sc->out_gu[2*i+1] = d_gu + (2*i+1)*n_ff_exp;
                sc->x_gu[2*i] = d_aq; sc->x_gu[2*i+1] = d_aq;
                sc->w_d[i] = d_ptrs[idx]; sc->out_d[i] = d_down + i*n_embd;
                sc->x_d[i] = static_cast<const char *>(d_aq_d) + i*st;
            }
        }
        if (tid == 0) { float inv = 1.0f / fmaxf(wsum, 6.1e-5f); for (size_t i = 0; i < nu; ++i) sc->weights[i] *= inv; }
    }
}

__global__ void moe_silu_q8_opt(float * __restrict__ d_gu, kata::block_q8_K * __restrict__ d_aq_d, size_t n_ff_exp) {
    const size_t slot = blockIdx.y, bi = blockIdx.x, nb = n_ff_exp / kata::QK_K;
    const int tid = static_cast<int>(threadIdx.x);
    const float g = d_gu[(2*slot)*n_ff_exp + bi*256 + tid], u = d_gu[(2*slot+1)*n_ff_exp + bi*256 + tid];
    const float v = (g / (1.0f + expf(-g))) * u;
    __shared__ float sa[256], sv[256]; __shared__ int sq[256];
    sa[tid] = fabsf(v); sv[tid] = v; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sa[tid+s] > sa[tid]) { sa[tid] = sa[tid+s]; sv[tid] = sv[tid+s]; }
        __syncthreads();
    }
    auto & out = d_aq_d[slot * nb + bi];
    if (sa[0] == 0.0f) { if (tid == 0) out.d = 0.0f; out.qs[tid] = 0; if (tid < 16) out.bsums[tid] = 0; return; }
    const float isc = -127.0f / sv[0];
    int q = __float2int_rn(isc * v); if (q > 127) q = 127; if (q < -128) q = -128;
    out.qs[tid] = static_cast<int8_t>(q); sq[tid] = q; __syncthreads();
    if (tid < 16) { int bs = 0; for (int k = 0; k < 16; ++k) bs += sq[tid*16+k]; out.bsums[tid] = static_cast<int16_t>(bs); }
    if (tid == 0) out.d = 1.0f / isc;
}

__global__ void moe_combine_opt(const MoeDevScratch * sc, size_t nu, size_t cols, float * __restrict__ dst) {
    const size_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (size_t i = 0; i < nu; ++i) s += sc->weights[i] * sc->out_d[i][c];
    dst[c] = s;
}

__global__ void add_rms_norm_q8_K_wave32(float * __restrict__ x_inout, const float * __restrict__ add_src,
                                         const float * __restrict__ w, float * __restrict__ out_f32,
                                         kata::block_q8_K * __restrict__ out_q8_K, size_t cols, float eps) {
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    float sum_sq = 0.0f;
    for (size_t c = static_cast<size_t>(tid); c < cols; c += 256) {
        float v = x_inout[c]; if (add_src) { v += add_src[c]; x_inout[c] = v; } sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off);
    __shared__ float s_warp[8]; if (lane == 0) s_warp[wave] = sum_sq; __syncthreads();
    float tot = s_warp[lane & 7]; for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffull, tot, off);
    const float inv_rms = rsqrtf(tot / static_cast<float>(cols) + eps);
    const size_t nb = cols / kata::QK_K;
    for (size_t bi = static_cast<size_t>(wave); bi < nb; bi += 8) {
        const size_t base = bi * kata::QK_K + static_cast<size_t>(lane) * 8;
        float vals[8], amax = 0.0f, maxv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = (x_inout[base+k]*inv_rms)*(w ? w[base+k] : 1.0f); vals[k] = v;
            if (out_f32) out_f32[base+k] = v;
            const float av = fabsf(v); if (av > amax) { amax = av; maxv = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float oa = __shfl_xor_sync(0xffffffffull, amax, off), om = __shfl_xor_sync(0xffffffffull, maxv, off);
            if (oa > amax) { amax = oa; maxv = om; }
        }
        if (amax == 0.0f) {
            if (lane == 0) out_q8_K[bi].d = 0.0f;
            *reinterpret_cast<int2 *>(out_q8_K[bi].qs + lane * 8) = make_int2(0, 0);
            if (lane < 16) out_q8_K[bi].bsums[lane] = 0; continue;
        }
        const float isc = -127.0f / maxv; int8_t q8[8]; int sum8 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { int q = __float2int_rn(isc*vals[k]); q = max(-128, min(127, q)); q8[k] = static_cast<int8_t>(q); sum8 += q; }
        uint64_t pk = 0; __builtin_memcpy(&pk, q8, 8); *reinterpret_cast<uint64_t *>(out_q8_K[bi].qs + lane * 8) = pk;
        int ps = sum8 + __shfl_xor_sync(0xffffffffull, sum8, 1);
        if ((lane & 1) == 0) out_q8_K[bi].bsums[lane >> 1] = static_cast<int16_t>(ps);
        if (lane == 0) out_q8_K[bi].d = 1.0f / isc;
    }
}

__global__ void qk_rms_norm_rope_fused(float * __restrict__ q, float * __restrict__ k,
                                       const float * __restrict__ q_nw, const float * __restrict__ k_nw,
                                       size_t n_q, size_t n_k, size_t hd, size_t pos, float base, float eps) {
    const size_t h = blockIdx.x, half = hd >> 1, lane = threadIdx.x & 31;
    const bool is_q = (h < n_q);
    float * vec = is_q ? (q + h * hd) : (k + (h - n_q) * hd);
    const float * nw = is_q ? q_nw : k_nw;
    float v0 = vec[lane], v1 = vec[lane + half], ssq = v0*v0 + v1*v1;
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xffffffffull, ssq, off);
    const float inv = rsqrtf(ssq / static_cast<float>(hd) + eps);
    v0 *= inv * nw[lane]; v1 *= inv * nw[lane + half];
    float s, c; sincosf(static_cast<float>(pos) * powf(base, -2.0f * static_cast<float>(lane) / static_cast<float>(hd)), &s, &c);
    vec[lane] = v0*c - v1*s; vec[lane + half] = v0*s + v1*c;
}

__global__ void shortconv_step_q8_K(const float * __restrict__ b, const float * __restrict__ c,
                                    const float * __restrict__ x, float * __restrict__ hist,
                                    const float * __restrict__ kern, size_t nc, kata::block_q8_K * __restrict__ out_q8_K) {
    const size_t bi = blockIdx.x, col = bi * 256 + threadIdx.x; const int tid = static_cast<int>(threadIdx.x);
    float ov = 0.0f;
    if (col < nc) {
        const float bx = b[col]*x[col], *kw = kern + col*3, h0 = hist[col], h1 = hist[nc+col];
        hist[col] = h1; hist[nc+col] = bx; ov = c[col] * (bx*kw[2] + h0*kw[0] + h1*kw[1]);
    }
    __shared__ float sa[256], sv[256]; __shared__ int sq[256];
    sa[tid] = fabsf(ov); sv[tid] = ov; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s && sa[tid+s] > sa[tid]) { sa[tid]=sa[tid+s]; sv[tid]=sv[tid+s]; } __syncthreads(); }
    if (sa[0] == 0.0f) { if (tid==0) out_q8_K[bi].d=0; out_q8_K[bi].qs[tid]=0; if (tid<16) out_q8_K[bi].bsums[tid]=0; return; }
    const float isc = -127.0f / sv[0]; int q = __float2int_rn(isc*ov); q = max(-128, min(127, q));
    out_q8_K[bi].qs[tid] = static_cast<int8_t>(q); sq[tid] = q; __syncthreads();
    if (tid < 16) { int bs=0; for (int k=0;k<16;++k) bs+=sq[tid*16+k]; out_q8_K[bi].bsums[tid]=static_cast<int16_t>(bs); }
    if (tid == 0) out_q8_K[bi].d = 1.0f / isc;
}

__global__ void attn_decode_opt_splitk(const float * __restrict__ q, const float * __restrict__ kc,
                                       const float * __restrict__ vc, size_t kv_len, size_t n_ctx,
                                       size_t n_heads, size_t n_kv, size_t hd, float scale, float * __restrict__ spl) {
    const size_t kvh = blockIdx.x, split = blockIdx.y, group = n_heads/n_kv, lane = threadIdx.x&31, wave = threadIdx.x>>5;
    const size_t qh0 = kvh*group, d0 = lane, d1 = lane+32, hoff = kvh*n_ctx*hd;
    float q0[8]={}, q1[8]={}, acc0[8]={}, acc1[8]={}, m_max[8], l_sum[8]; const float sl2 = scale*LOG2E;
    for (size_t g=0;g<group;++g) { q0[g]=q[(qh0+g)*hd+d0]*sl2; q1[g]=q[(qh0+g)*hd+d1]*sl2; m_max[g]=-1e30f; l_sum[g]=0; }
    for (size_t t = split*4+wave; t < kv_len; t += OPT_SPLIT_K*4) {
        const float * kh = kc+hoff+t*hd, * vh = vc+hoff+t*hd;
        const float k0=kh[d0], k1=kh[d1], v0=vh[d0], v1=vh[d1];
        #pragma unroll
        for (size_t g=0;g<group;++g) {
            float dot = q0[g]*k0 + q1[g]*k1;
            #pragma unroll
            for (int off=16;off>0;off>>=1) dot += __shfl_xor_sync(0xffffffffull, dot, off, 32);
            const float mn = fmaxf(m_max[g], dot), al = (l_sum[g]>0)?exp2f(m_max[g]-mn):0.0f, p = exp2f(dot-mn);
            l_sum[g]=l_sum[g]*al+p; m_max[g]=mn; acc0[g]=acc0[g]*al+p*v0; acc1[g]=acc1[g]*al+p*v1;
        }
    }
    __shared__ float sm[4][8], sl[4][8], sa[4][8][64];
    for (size_t g=0;g<group;++g) { if (lane==0) { sm[wave][g]=m_max[g]; sl[wave][g]=l_sum[g]; } sa[wave][g][d0]=acc0[g]; sa[wave][g][d1]=acc1[g]; }
    __syncthreads();
    if (wave==0) {
        const size_t st = hd+2;
        for (size_t g=0;g<group;++g) {
            float mt=-1e30f; for(int w=0;w<4;++w) if(sl[w][g]>0 && sm[w][g]>mt) mt=sm[w][g];
            float lt=0,a0=0,a1=0; for(int w=0;w<4;++w) if(sl[w][g]>0){ float aw=exp2f(sm[w][g]-mt); lt+=sl[w][g]*aw; a0+=sa[w][g][d0]*aw; a1+=sa[w][g][d1]*aw; }
            float * dst = spl + ((kvh*OPT_SPLIT_K+split)*group+g)*st;
            if(lane==0){dst[0]=mt; dst[1]=lt;} dst[2+d0]=a0; dst[2+d1]=a1;
        }
    }
}

__global__ void attn_decode_opt_reduce(const float * __restrict__ spl, size_t nh, size_t nkv, size_t hd, float * __restrict__ out) {
    const size_t kvh=blockIdx.x, group=nh/nkv, d=threadIdx.x, st=hd+2;
    for(size_t g=0;g<group;++g){
        float mt=-1e30f; for(int s=0;s<OPT_SPLIT_K;++s){ const float*src=spl+((kvh*OPT_SPLIT_K+s)*group+g)*st; if(src[1]>0&&src[0]>mt) mt=src[0]; }
        float lt=0,acc=0; for(int s=0;s<OPT_SPLIT_K;++s){ const float*src=spl+((kvh*OPT_SPLIT_K+s)*group+g)*st; if(src[1]>0){ float aw=exp2f(src[0]-mt); lt+=src[1]*aw; acc+=src[2+d]*aw; } }
        out[(kvh*group+g)*hd+d]=(lt>0)?(acc/lt):0;
    }
}

__global__ void argmax_s1(const float * __restrict__ l, size_t n, float * bv, uint32_t * bi) {
    float b_v=-1e38f; uint32_t b_i=0;
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) if(l[i]>b_v){b_v=l[i];b_i=i;}
    for(int o=16;o>0;o>>=1){ float ov=__shfl_xor_sync(0xffffffffull,b_v,o); uint32_t oi=__shfl_xor_sync(0xffffffffull,b_i,o); if(ov>b_v||(ov==b_v&&oi<b_i)){b_v=ov;b_i=oi;} }
    __shared__ float sv[8]; __shared__ uint32_t si[8]; int w=threadIdx.x>>5, ln=threadIdx.x&31;
    if(ln==0){sv[w]=b_v;si[w]=b_i;} __syncthreads();
    if(w==0){ float v=(ln<8)?sv[ln]:-1e38f; uint32_t ix=(ln<8)?si[ln]:0; for(int o=4;o>0;o>>=1){ float ov=__shfl_xor_sync(0xffffffffull,v,o); uint32_t oi=__shfl_xor_sync(0xffffffffull,ix,o); if(ov>v||(ov==v&&oi<ix)){v=ov;ix=oi;} } if(ln==0){bv[blockIdx.x]=v;bi[blockIdx.x]=ix;} }
}
__global__ void argmax_s2(const float * bv, const uint32_t * bi, size_t nb, uint32_t * out) {
    int ln=threadIdx.x&31; float v=-1e38f; uint32_t ix=0;
    for(size_t i=ln;i<nb;i+=32) if(bv[i]>v){v=bv[i];ix=bi[i];}
    for(int o=16;o>0;o>>=1){ float ov=__shfl_xor_sync(0xffffffffull,v,o); uint32_t oi=__shfl_xor_sync(0xffffffffull,ix,o); if(ov>v||(ov==v&&oi<ix)){v=ov;ix=oi;} }
    if(ln==0) *out=ix;
}

} // namespace

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const size_t n_embd=2048, n_head=32, n_head_kv=8, head_dim=64, qw=2048, kw=512;
    const size_t n_ff=11776, n_expert=64, top_k=4, n_ff_exp=1536, n_vocab=128000, n_ctx=8192;
    const size_t nb_embd=8, nb_ff=46, nb_exp=6;

    const size_t pool_bytes = 1600ULL * 1024 * 1024;
    uint8_t * d_pool = nullptr; (void)hipMalloc(&d_pool, pool_bytes); (void)hipMemset(d_pool, 1, pool_bytes);
    size_t off = 0;
    auto take = [&](size_t b) -> void * { b=(b+255)&~size_t(255); void*p=d_pool+off; off+=b; if(off>pool_bytes)off=0; return p; };

    void * w_qkv[10], * w_o[10], * w_in[30], * w_out[30], * w_dg[2], * w_du[2], * w_dd[2];
    void * d_gp[38], * d_up[38], * d_dp[38], * w_gi[38], * w_eb[38];
    for(int i=0;i<10;++i){ w_qkv[i]=take((qw+2*kw)*nb_embd*sizeof(kata::block_q4_K)); w_o[i]=take(n_embd*nb_embd*sizeof(kata::block_q4_K)); }
    for(int i=0;i<30;++i){ w_in[i]=take(3*n_embd*nb_embd*sizeof(kata::block_q4_K)); w_out[i]=take(n_embd*nb_embd*sizeof(kata::block_q4_K)); }
    for(int i=0;i<2;++i){ w_dg[i]=take(n_ff*nb_embd*sizeof(kata::block_q4_K)); w_du[i]=take(n_ff*nb_embd*sizeof(kata::block_q4_K)); w_dd[i]=take(n_embd*nb_ff*sizeof(kata::block_q6_K)); }
    for(int i=0;i<38;++i){
        void * eg=take(top_k*n_ff_exp*nb_embd*sizeof(kata::block_q4_K)), * eu=take(top_k*n_ff_exp*nb_embd*sizeof(kata::block_q4_K)), * ed=take(top_k*n_embd*nb_exp*sizeof(kata::block_q6_K));
        std::vector<const void *> hg(n_expert), hu(n_expert), hd(n_expert);
        for(size_t e=0;e<n_expert;++e){ size_t sl=e%top_k; hg[e]=(uint8_t*)eg+sl*n_ff_exp*nb_embd*144; hu[e]=(uint8_t*)eu+sl*n_ff_exp*nb_embd*144; hd[e]=(uint8_t*)ed+sl*n_embd*nb_exp*210; }
        (void)hipMalloc(&d_gp[i],n_expert*8); (void)hipMalloc(&d_up[i],n_expert*8); (void)hipMalloc(&d_dp[i],n_expert*8);
        (void)hipMemcpy(d_gp[i],hg.data(),n_expert*8,hipMemcpyHostToDevice); (void)hipMemcpy(d_up[i],hu.data(),n_expert*8,hipMemcpyHostToDevice); (void)hipMemcpy(d_dp[i],hd.data(),n_expert*8,hipMemcpyHostToDevice);
        (void)hipMalloc(&w_gi[i],n_expert*n_embd*4); (void)hipMalloc(&w_eb[i],n_expert*4);
    }
    void * w_lm = take(n_vocab*nb_embd*sizeof(kata::block_q6_K));

    float * d_x, * d_add, * d_w, * d_f32, * d_q, * d_k, * d_v, * d_attn, * d_qn, * d_kn;
    float * d_bcx, * d_hist, * d_ckern, * d_fg, * d_fu, * d_logits, * d_kc, * d_vc, * d_spl, * d_moe_gu, * d_moe_down, * d_bv;
    uint32_t * d_bi, * d_tok; void * d_aq, * d_aq_ff, * d_moe_aq_d; MoeDevScratch * d_sc; size_t * d_pos;
    (void)hipMalloc(&d_x,n_embd*4); (void)hipMalloc(&d_add,n_embd*4); (void)hipMalloc(&d_w,n_embd*4); (void)hipMalloc(&d_f32,n_embd*4);
    (void)hipMalloc(&d_q,qw*4); (void)hipMalloc(&d_k,kw*4); (void)hipMalloc(&d_v,kw*4); (void)hipMalloc(&d_attn,qw*4);
    (void)hipMalloc(&d_qn,head_dim*4); (void)hipMalloc(&d_kn,head_dim*4); (void)hipMalloc(&d_bcx,3*n_embd*4);
    (void)hipMalloc(&d_hist,30*2*n_embd*4); (void)hipMalloc(&d_ckern,3*n_embd*4); (void)hipMalloc(&d_fg,n_ff*4); (void)hipMalloc(&d_fu,n_ff*4);
    (void)hipMalloc(&d_logits,n_vocab*4); (void)hipMalloc(&d_kc,10*n_head_kv*n_ctx*head_dim*4); (void)hipMalloc(&d_vc,10*n_head_kv*n_ctx*head_dim*4);
    (void)hipMalloc(&d_spl,n_head_kv*OPT_SPLIT_K*4*(head_dim+2)*4); (void)hipMalloc(&d_moe_gu,2*top_k*n_ff_exp*4); (void)hipMalloc(&d_moe_down,top_k*n_embd*4);
    (void)hipMalloc(&d_aq,nb_embd*sizeof(kata::block_q8_K)); (void)hipMalloc(&d_aq_ff,nb_ff*sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_moe_aq_d,top_k*nb_exp*sizeof(kata::block_q8_K)); (void)hipMalloc(&d_sc,sizeof(MoeDevScratch));
    (void)hipMalloc(&d_bv,128*4); (void)hipMalloc(&d_bi,128*4); (void)hipMalloc(&d_tok,4); (void)hipMalloc(&d_pos,8);
    (void)hipMemset(d_x,0,n_embd*4); (void)hipMemset(d_kc,0,10*n_head_kv*n_ctx*head_dim*4); (void)hipMemset(d_vc,0,10*n_head_kv*n_ctx*head_dim*4);
    std::vector<float> h_x(n_embd, 0.1f);

    auto run_w2 = [&](size_t kv_len) {
        hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
        (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
        hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x, nullptr, d_w, nullptr, static_cast<kata::block_q8_K *>(d_aq), n_embd, 1e-5f);
        int a_i=0, c_i=0, m_i=0, d_i=0;
        for (int il=0; il<40; ++il) {
            const bool is_attn = (il==2||il==5||il==9||il==13||il==17||il==21||il==25||il==29||il==33||il==37);
            if (is_attn) {
                kata::hip_kernels::GemvPtrBatch16 bqkv{}; bqkv.out[0]=d_q; bqkv.w[0]=w_qkv[a_i]; bqkv.x[0]=d_aq;
                hipLaunchKernelGGL(gemv_q4_K_sk2, dim3((qw+2*kw+31)/32, 2), dim3(256), 0, st, static_cast<const kata::block_q4_K*>(w_qkv[a_i]), static_cast<const kata::block_q8_K*>(d_aq), d_q, qw+2*kw, nb_embd);
                hipLaunchKernelGGL(qk_rms_norm_rope_fused, dim3(n_head+n_head_kv), dim3(32), 0, st, d_q, d_k, d_qn, d_kn, n_head, n_head_kv, head_dim, kv_len-1, 10000.0f, 1e-5f);
                float * kc = d_kc + a_i*n_head_kv*n_ctx*head_dim, * vc = d_vc + a_i*n_head_kv*n_ctx*head_dim;
                kata::hip_kernels::write_kv(st, kc, vc, kv_len-1, n_ctx, n_head_kv, head_dim, d_k, d_v, d_pos);
                hipLaunchKernelGGL(attn_decode_opt_splitk, dim3(n_head_kv, OPT_SPLIT_K), dim3(128), 0, st, d_q, kc, vc, kv_len, n_ctx, n_head, n_head_kv, head_dim, 0.125f, d_spl);
                hipLaunchKernelGGL(attn_decode_opt_reduce, dim3(n_head_kv), dim3(head_dim), 0, st, d_spl, n_head, n_head_kv, head_dim, d_attn);
                kata::hip_kernels::quantize_q8_K(st, d_attn, d_aq, qw);
                (void)hipMemsetAsync(d_add, 0, n_embd*4, st);
                hipLaunchKernelGGL(gemv_q4_K_sk2, dim3(n_embd/32, 2), dim3(256), 0, st, static_cast<const kata::block_q4_K*>(w_o[a_i]), static_cast<const kata::block_q8_K*>(d_aq), d_add, n_embd, nb_embd);
                ++a_i;
            } else {
                hipLaunchKernelGGL(gemv_q4_K_sk2, dim3((3*n_embd+31)/32, 2), dim3(256), 0, st, static_cast<const kata::block_q4_K*>(w_in[c_i]), static_cast<const kata::block_q8_K*>(d_aq), d_bcx, 3*n_embd, nb_embd);
                hipLaunchKernelGGL(shortconv_step_q8_K, dim3(nb_embd), dim3(256), 0, st, d_bcx, d_bcx+n_embd, d_bcx+2*n_embd, d_hist+c_i*2*n_embd, d_ckern, n_embd, static_cast<kata::block_q8_K*>(d_aq));
                (void)hipMemsetAsync(d_add, 0, n_embd*4, st);
                hipLaunchKernelGGL(gemv_q4_K_sk2, dim3(n_embd/32, 2), dim3(256), 0, st, static_cast<const kata::block_q4_K*>(w_out[c_i]), static_cast<const kata::block_q8_K*>(d_aq), d_add, n_embd, nb_embd);
                ++c_i;
            }
            hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x, d_add, d_w, d_f32, static_cast<kata::block_q8_K *>(d_aq), n_embd, 1e-5f);
            if (il < 2) {
                hipLaunchKernelGGL(gemv_q4_K_sk2, dim3(n_ff/32, 2), dim3(256), 0, st, static_cast<const kata::block_q4_K*>(w_dg[d_i]), static_cast<const kata::block_q8_K*>(d_aq), d_fg, n_ff, nb_embd);
                hipLaunchKernelGGL(gemv_q4_K_sk2, dim3(n_ff/32, 2), dim3(256), 0, st, static_cast<const kata::block_q4_K*>(w_du[d_i]), static_cast<const kata::block_q8_K*>(d_aq), d_fu, n_ff, nb_embd);
                kata::hip_kernels::silu_mul(st, d_fg, d_fu, d_fg, n_ff);
                kata::hip_kernels::quantize_q8_K(st, d_fg, d_aq_ff, n_ff);
                kata::hip_kernels::GemvPtrBatch16 bd{}; bd.out[0]=d_add; bd.w[0]=w_dd[d_i]; bd.x[0]=d_aq_ff;
                kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, n_embd, n_ff, bd);
                ++d_i;
            } else {
                // Full Wave 2 MoE: router64 + topk_wave64 + ilp4 gate/up + silu_q8 + q6_K down + combine
                hipLaunchKernelGGL(moe_router_gemv_64, dim3(n_expert), dim3(256), 0, st, n_expert, n_embd, static_cast<const float*>(w_gi[m_i]), d_f32, d_sc);
                hipLaunchKernelGGL(moe_topk_wave64, dim3(1), dim3(64), 0, st, n_expert, top_k, n_embd, n_ff_exp, static_cast<const float*>(w_eb[m_i]),
                                   static_cast<const void*const*>(d_gp[m_i]), static_cast<const void*const*>(d_up[m_i]), static_cast<const void*const*>(d_dp[m_i]),
                                   d_aq, d_moe_gu, d_moe_down, d_moe_aq_d, d_sc);
                hipLaunchKernelGGL(gemv_q4_K_ilp4_ptrs, dim3((n_ff_exp+31)/32, 2*top_k), dim3(256), 0, st, d_sc->w_gu, d_sc->x_gu, d_sc->out_gu, n_ff_exp, nb_embd, 2*top_k);
                hipLaunchKernelGGL(moe_silu_q8_opt, dim3(nb_exp, top_k), dim3(256), 0, st, d_moe_gu, static_cast<kata::block_q8_K*>(d_moe_aq_d), n_ff_exp);
                kata::hip_kernels::GemvPtrBatch16 bd{};
                for(size_t k=0;k<top_k;++k){ bd.w[k]=d_pool + (m_i*top_k+k)*n_embd*nb_exp*210; bd.x[k]=static_cast<const uint8_t*>(d_moe_aq_d)+k*nb_exp*sizeof(kata::block_q8_K); bd.out[k]=d_moe_down+k*n_embd; }
                kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, top_k, n_embd, n_ff_exp, bd);
                hipLaunchKernelGGL(moe_combine_opt, dim3(n_embd/256), dim3(256), 0, st, d_sc, top_k, n_embd, d_add);
                ++m_i;
            }
            hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x, d_add, d_w, nullptr, static_cast<kata::block_q8_K *>(d_aq), n_embd, 1e-5f);
        }
        kata::hip_kernels::GemvPtrBatch16 blm{}; blm.out[0]=d_logits; blm.w[0]=w_lm; blm.x[0]=d_aq;
        kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, n_vocab, n_embd, blm);
        hipLaunchKernelGGL(argmax_s1, dim3(128), dim3(256), 0, st, d_logits, n_vocab, d_bv, d_bi);
        hipLaunchKernelGGL(argmax_s2, dim3(1), dim3(32), 0, st, d_bv, d_bi, 128, d_tok);
        (void)hipStreamEndCapture(st, &g);
        (void)hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);

        auto st_res = exp_harness::bench_cpu_ms(5, 20, [&]() {
            (void)hipMemcpyAsync(d_x, h_x.data(), n_embd * 4, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(d_pos, &kv_len, 8, hipMemcpyHostToDevice, st);
            (void)hipGraphLaunch(ge, st);
            uint32_t tok = 0;
            (void)hipMemcpyAsync(&tok, d_tok, 4, hipMemcpyDeviceToHost, st);
            (void)hipStreamSynchronize(st);
        });
        (void)hipGraphExecDestroy(ge); (void)hipGraphDestroy(g);
        return st_res;
    };

    auto w2_128 = run_w2(128);
    auto w2_8k  = run_w2(8191);
    std::printf("=== EXP-031 Wave 2 Stacked 40-Layer GPU Decode ===\n");
    std::printf("ctx=128 : %.3f ms (%.1f tok/s, p95=%.3f) [vs Wave0 6.109 ms -> +%.1f%%, vs Wave1 5.238 ms]\n",
                w2_128.median, 1000.0/w2_128.median, w2_128.p95, 100.0*(6.109/w2_128.median - 1.0));
    std::printf("ctx=8191: %.3f ms (%.1f tok/s, p95=%.3f) [vs Wave0 7.481 ms -> +%.1f%%, vs Wave1 5.951 ms]\n",
                w2_8k.median, 1000.0/w2_8k.median, w2_8k.p95, 100.0*(7.481/w2_8k.median - 1.0));

    FILE * jf = std::fopen("E:/pet/kata/experiments/031_wave2_stacked/results.json", "w");
    std::fprintf(jf, "{\n  \"w2_ctx128_ms\": %.3f, \"w2_ctx128_tps\": %.1f,\n  \"w2_ctx8191_ms\": %.3f, \"w2_ctx8191_tps\": %.1f\n}\n",
                 w2_128.median, 1000.0/w2_128.median, w2_8k.median, 1000.0/w2_8k.median);
    std::fclose(jf);
    return 0;
}
