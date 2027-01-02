#include "hip_kernels.h"
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include "kata/quant.h"
#include "kata/types.h"
#include "kata/iq_tables.h"

namespace kata::hip_kernels {
namespace {

__device__ inline float f16_dev(unsigned short h) {
#if defined(__HIPCC__)
    _Float16 hf;
    __builtin_memcpy(&hf, &h, sizeof(h));
    return static_cast<float>(hf);
#else
    const unsigned int s = (h & 0x8000u) << 16;
    const unsigned int e = (h >> 10) & 0x1fu;
    unsigned int m = h & 0x03ffu;
    unsigned int bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            int sh = 0;
            while ((m & 0x0400u) == 0) { m <<= 1; ++sh; }
            m &= 0x03ffu;
            bits = s | (static_cast<unsigned int>(113 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
#endif
}

__device__ inline void scale_min_dev(int j, const unsigned char * q,
                                     unsigned char * d, unsigned char * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<unsigned char>((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<unsigned char>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

__device__ __forceinline__ int sdot4_dev(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Signed-signed variant for q6_K values stored biased by -32 in 6 bits.
// sdot4 is the gfx9 (dot1-insts) mnemonic; gfx110x exposes the same 4-way
// signed byte dot as __builtin_amdgcn_sudot4 with both sign flags set.
__device__ __forceinline__ int sdot4_ss_dev(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// EXP-0095 sdot4 rewrite: unpack two 6-bit values into one signed byte each and
// feed the hardware 4-way signed dot instead of 4 scalar imads. This cuts the
// q6_K dequant dot from 16 imads + 16 sign-extends to 8 v_dot4_i32_i8 per lane.
__device__ __forceinline__ unsigned int q6_pack4_dev(unsigned int lo, unsigned int hi, int shift) {
    // lo/hi carry 4 bytes each; take 4 low bits of lo and 2 high bits of hi and
    // sign-bias by -32, producing 4 signed bytes in one dword.
    unsigned int r = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q = static_cast<int>(((lo >> (8 * k)) & 0x0Fu) | (((hi >> (8 * k + shift)) & 3u) << 4)) - 32;
        r |= (static_cast<unsigned int>(q) & 0xFFu) << (8 * k);
    }
    return r;
}

__device__ inline float q6_K_block_dot(const kata::block_q6_K & blk,
                                       const kata::block_q8_K & ab,
                                       int lane) {
    const int is = lane >> 2;
    const int l0 = lane * 4;
    float blk_sum = 0.0f;

    for (int half = 0; half < 2; ++half) {
        const unsigned char * ql = blk.ql + half * 64;
        const unsigned char * qh = blk.qh + half * 32;
        const signed char * q8 = ab.qs + half * 128;

        unsigned int ql0, ql1, qh0;
        unsigned int q8_0, q8_1, q8_2, q8_3;
        __builtin_memcpy(&ql0, ql + l0, 4);
        __builtin_memcpy(&ql1, ql + l0 + 32, 4);
        __builtin_memcpy(&qh0, qh + l0, 4);
        __builtin_memcpy(&q8_0, q8 + l0 + 0, 4);
        __builtin_memcpy(&q8_1, q8 + l0 + 32, 4);
        __builtin_memcpy(&q8_2, q8 + l0 + 64, 4);
        __builtin_memcpy(&q8_3, q8 + l0 + 96, 4);

        const unsigned int w0 = q6_pack4_dev(ql0, qh0, 0);
        const unsigned int w1 = q6_pack4_dev(ql1, qh0, 2);
        const unsigned int w2 = q6_pack4_dev(ql0 >> 4, qh0, 4);
        const unsigned int w3 = q6_pack4_dev(ql1 >> 4, qh0, 6);

        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        a0 = sdot4_ss_dev(static_cast<int>(w0), static_cast<int>(q8_0), a0);
        a1 = sdot4_ss_dev(static_cast<int>(w1), static_cast<int>(q8_1), a1);
        a2 = sdot4_ss_dev(static_cast<int>(w2), static_cast<int>(q8_2), a2);
        a3 = sdot4_ss_dev(static_cast<int>(w3), static_cast<int>(q8_3), a3);

        const signed char * sc = blk.scales + half * 8;
        blk_sum += static_cast<float>(sc[is + 0]) * static_cast<float>(a0)
                 + static_cast<float>(sc[is + 2]) * static_cast<float>(a1)
                 + static_cast<float>(sc[is + 4]) * static_cast<float>(a2)
                 + static_cast<float>(sc[is + 6]) * static_cast<float>(a3);
    }
    return blk_sum;
}

__global__ void rms_norm_kernel(const float * __restrict__ x,
                                const float * __restrict__ w,
                                float * __restrict__ out,
                                size_t cols, float eps, size_t w_stride) {
    const size_t row = blockIdx.x;
    const float * xr = x + row * cols;
    float * orow = out + row * cols;
    const float * wr = w ? (w + row * w_stride) : nullptr;
    const size_t tid = threadIdx.x;

    // Vectorized path when rows are 16-byte aligned (cols % 4 == 0): float4
    // loads plus a wave shuffle reduction cut the shared-memory tree from 8
    // __syncthreads() to 1 (81 hc calls/token -> ~570 fewer barriers/token).
    const bool vec = (cols & 3u) == 0u;
    const size_t n4 = cols >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    float4 * o4 = reinterpret_cast<float4 *>(orow);

    float sum_sq = 0.0f;
    if (vec) {
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 v = x4[c];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (size_t c = tid; c < cols; c += blockDim.x) {
            const float v = xr[c];
            sum_sq += v * v;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
    }
    __shared__ float sdata[8];
    const size_t wave = tid >> 5;
    if ((tid & 31) == 0) sdata[wave] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += sdata[i];

    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    if (vec) {
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 v = x4[c];
            float4 r;
            r.x = v.x * inv_rms;
            r.y = v.y * inv_rms;
            r.z = v.z * inv_rms;
            r.w = v.w * inv_rms;
            if (wr) {
                const size_t c0 = c * 4;
                r.x *= wr[c0];
                r.y *= wr[c0 + 1];
                r.z *= wr[c0 + 2];
                r.w *= wr[c0 + 3];
            }
            o4[c] = r;
        }
    } else {
        for (size_t c = tid; c < cols; c += blockDim.x) {
            const float v = xr[c] * inv_rms;
            orow[c] = wr ? (v * wr[c]) : v;
        }
    }
}

__global__ void precompute_rope_table_kernel(float * __restrict__ cos_t,
                                             float * __restrict__ sin_t,
                                             size_t n_ctx, size_t head_dim,
                                             float theta_base) {
    const size_t half = head_dim >> 1;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t p = blockIdx.y;
    if (i >= half || p >= n_ctx) return;
    const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
    const double angle = static_cast<double>(p) * pow(static_cast<double>(theta_base), exponent);
    cos_t[p * half + i] = static_cast<float>(cos(angle));
    sin_t[p * half + i] = static_cast<float>(sin(angle));
}

__global__ void rope_kernel(float * __restrict__ x, size_t n_heads, size_t head_dim,
                            size_t pos, const size_t * __restrict__ d_pos,
                            float theta_base, bool interleaved,
                            const float * __restrict__ cos_t,
                            const float * __restrict__ sin_t) {
    const size_t half = head_dim >> 1;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_heads * half) return;

    const size_t p = d_pos ? *d_pos : pos;
    const size_t h = idx / half;
    const size_t i = idx % half;
    float c, s;
    if (cos_t && sin_t) {
        c = cos_t[p * half + i];
        s = sin_t[p * half + i];
    } else {
        const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
        const double angle = static_cast<double>(p) * pow(static_cast<double>(theta_base), exponent);
        c = static_cast<float>(cos(angle));
        s = static_cast<float>(sin(angle));
    }

    float * xh = x + h * head_dim;
    const size_t i0 = interleaved ? (2 * i) : i;
    const size_t i1 = interleaved ? (2 * i + 1) : (i + half);
    const float x0 = xh[i0];
    const float x1 = xh[i1];
    xh[i0] = x0 * c - x1 * s;
    xh[i1] = x0 * s + x1 * c;
}

// P8: QK RMSNorm + RoPE in one launch. Uses double-precision angles exactly
// like rope_kernel, so greedy tokens stay identical to the 4-launch path.
__global__ void qk_rms_norm_rope_fused_kernel(float * __restrict__ q, float * __restrict__ k,
                                              const float * __restrict__ q_nw,
                                              const float * __restrict__ k_nw,
                                              size_t n_q, size_t n_k, size_t hd,
                                              size_t pos, const size_t * __restrict__ d_pos,
                                              float base, float eps) {
    const size_t h = blockIdx.x, half = hd >> 1, lane = threadIdx.x & 31;
    if (lane >= half) return;
    const bool is_q = (h < n_q);
    float * vec = is_q ? (q + h * hd) : (k + (h - n_q) * hd);
    const float * nw = is_q ? q_nw : k_nw;
    const float v0 = vec[lane], v1 = vec[lane + half];
    float ssq = v0*v0 + v1*v1;
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xffffffffull, ssq, off);
    const float inv = 1.0f / sqrtf(ssq / static_cast<float>(hd) + eps);
    float a0 = (v0 * inv) * nw[lane];
    float a1 = (v1 * inv) * nw[lane + half];
    const size_t p = d_pos ? *d_pos : pos;
    const double exponent = -2.0 * static_cast<double>(lane) / static_cast<double>(hd);
    const double angle = static_cast<double>(p) * pow(static_cast<double>(base), exponent);
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));
    vec[lane] = a0 * c - a1 * s;
    vec[lane + half] = a0 * s + a1 * c;
}

__global__ void silu_mul_kernel(const float * __restrict__ gate,
                                const float * __restrict__ up,
                                float * __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void vec_add_kernel(float * __restrict__ dst,
                               const float * __restrict__ src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += src[i];
}

__global__ void add_broadcast_rows_kernel(float * __restrict__ dst,
                                          const float * __restrict__ src,
                                          size_t total, size_t cols, size_t n_streams) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t row_span = cols * n_streams;
    const size_t tok = i / row_span;
    const size_t c = i - (i / cols) * cols;
    dst[i] += src[tok * cols + c];
}

__global__ void quantize_q8_K_kernel(const float * __restrict__ src,
                                     kata::block_q8_K * __restrict__ dst,
                                     size_t nb) {
    const size_t bi = blockIdx.x;
    if (bi >= nb) return;
    const int tid = static_cast<int>(threadIdx.x);   // 0..255
    const float v = src[bi * kata::QK_K + tid];
    const float av = fabsf(v);

    __shared__ float s_abs[256];
    __shared__ float s_val[256];
    __shared__ int s_qs[256];
    s_abs[tid] = av;
    s_val[tid] = v;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_abs[tid + s] > s_abs[tid]) {
            s_abs[tid] = s_abs[tid + s];
            s_val[tid] = s_val[tid + s];
        }
        __syncthreads();
    }

    const float amax = s_abs[0];
    const float maxv = s_val[0];
    if (amax == 0.0f) {
        if (tid == 0) dst[bi].d = 0.0f;
        dst[bi].qs[tid] = 0;
        if (tid < 16) dst[bi].bsums[tid] = 0;
        return;
    }

    const float iscale = -127.0f / maxv;
    int q = __float2int_rn(iscale * v);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    dst[bi].qs[tid] = static_cast<int8_t>(q);
    s_qs[tid] = q;
    __syncthreads();

    if (tid < 16) {
        int bsum = 0;
        const int base = tid * 16;
        for (int k = 0; k < 16; ++k) bsum += s_qs[base + k];
        dst[bi].bsums[tid] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) {
        dst[bi].d = 1.0f / iscale;
    }
}

// Fused RMSNorm + q8_K quantisation (EXP-0092), Wave-1 wave32 rewrite (P2):
// 8 wave32 groups process 8 q8_K blocks in parallel with shuffle-only
// reductions and 64-bit (split into two aligned dwords) qs stores — one
// barrier per call instead of 24. Requires cols % QK_K == 0 (fallback below).
__global__ void rms_norm_q8_K_wave32_kernel(float * __restrict__ x_inout,
                                            const float * __restrict__ add_src,
                                            const float * __restrict__ w,
                                            float * __restrict__ out_f32,
                                            kata::block_q8_K * __restrict__ out_q8_K,
                                            size_t cols, float eps) {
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
    const float tot = s_warp[lane & 7];
    float all = tot;
    for (int off = 4; off > 0; off >>= 1) all += __shfl_xor_sync(0xffffffffull, all, off);
    const float inv_rms = rsqrtf(all / static_cast<float>(cols) + eps);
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
            const float oa = __shfl_xor_sync(0xffffffffull, amax, off);
            const float om = __shfl_xor_sync(0xffffffffull, maxv, off);
            if (oa > amax) { amax = oa; maxv = om; }
        }
        // qs starts at byte 4 of block_q8_K: use aligned dword stores.
        if (amax == 0.0f) {
            if (lane == 0) out_q8_K[bi].d = 0.0f;
            *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8) = 0;
            *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8 + 4) = 0;
            if (lane < 16) out_q8_K[bi].bsums[lane] = 0;
            continue;
        }
        const float isc = -127.0f / maxv;
        int8_t q8[8]; int sum8 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = __float2int_rn(isc * vals[k]);
            q = max(-128, min(127, q));
            q8[k] = static_cast<int8_t>(q); sum8 += q;
        }
        uint64_t pk = 0; __builtin_memcpy(&pk, q8, 8);
        *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8) = static_cast<uint32_t>(pk);
        *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8 + 4) = static_cast<uint32_t>(pk >> 32);
        int ps = sum8 + __shfl_xor_sync(0xffffffffull, sum8, 1);
        if ((lane & 1) == 0) out_q8_K[bi].bsums[lane >> 1] = static_cast<int16_t>(ps);
        if (lane == 0) out_q8_K[bi].d = 1.0f / isc;
    }
}

__global__ void shortconv_step_kernel(const float * __restrict__ b,
                                      const float * __restrict__ c,
                                      const float * __restrict__ x,
                                      float * __restrict__ hist,
                                      const float * __restrict__ kern,
                                      size_t d_conv, size_t nc,
                                      float * __restrict__ out) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= nc) return;
    const float bxe = b[e] * x[e];
    float sum = kern[e * (d_conv + 1) + d_conv] * bxe;
    for (size_t j = 0; j < d_conv; ++j) {
        sum += kern[e * (d_conv + 1) + j] * hist[j * nc + e];
    }
    out[e] = c[e] * sum;
    for (size_t j = 0; j + 1 < d_conv; ++j) {
        hist[j * nc + e] = hist[(j + 1) * nc + e];
    }
    hist[(d_conv - 1) * nc + e] = bxe;
}

template <kata::KvDtype DType>
__global__ void write_kv_kernel(void * __restrict__ k_cache,
                                void * __restrict__ v_cache,
                                size_t pos, const size_t * __restrict__ d_pos,
                                size_t n_ctx, size_t n_kv_heads, size_t head_dim,
                                const float * __restrict__ src_k,
                                const float * __restrict__ src_v,
                                void * __restrict__ k_scales,
                                void * __restrict__ v_scales) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_kv_heads * head_dim) return;
    const size_t p = d_pos ? *d_pos : pos;
    const size_t h = idx / head_dim;
    const size_t d = idx % head_dim;
    const size_t dst_idx = (h * n_ctx + p) * head_dim + d;
    if constexpr (DType == kata::KvDtype::Fp32) {
        static_cast<float *>(k_cache)[dst_idx] = src_k[idx];
        static_cast<float *>(v_cache)[dst_idx] = src_v[idx];
    } else if constexpr (DType == kata::KvDtype::Fp16) {
        static_cast<_Float16 *>(k_cache)[dst_idx] = static_cast<_Float16>(src_k[idx]);
        static_cast<_Float16 *>(v_cache)[dst_idx] = static_cast<_Float16>(src_v[idx]);
    } else if constexpr (DType == kata::KvDtype::Int8) {
        const size_t lane = threadIdx.x & 31;
        float kv = src_k[idx];
        float vv = src_v[idx];
        float ka = fabsf(kv);
        float va = fabsf(vv);
        for (int off = 16; off > 0; off >>= 1) {
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffull, ka, off, 32));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffull, va, off, 32));
        }
        const float ksc = (ka > 0.0f) ? (ka / 127.0f) : 0.0f;
        const float vsc = (va > 0.0f) ? (va / 127.0f) : 0.0f;
        const float kinv = (ka > 0.0f) ? (127.0f / ka) : 0.0f;
        const float vinv = (va > 0.0f) ? (127.0f / va) : 0.0f;
        int kq = __float2int_rn(kv * kinv);
        int vq = __float2int_rn(vv * vinv);
        if (kq > 127) kq = 127; else if (kq < -127) kq = -127;
        if (vq > 127) vq = 127; else if (vq < -127) vq = -127;
        static_cast<int8_t *>(k_cache)[dst_idx] = static_cast<int8_t>(kq);
        static_cast<int8_t *>(v_cache)[dst_idx] = static_cast<int8_t>(vq);
        if (lane == 0) {
            const size_t n_blk = head_dim >> 5;
            const size_t s_idx = (h * n_ctx + p) * n_blk + (d >> 5);
            static_cast<_Float16 *>(k_scales)[s_idx] = static_cast<_Float16>(ksc);
            static_cast<_Float16 *>(v_scales)[s_idx] = static_cast<_Float16>(vsc);
        }
    } else if constexpr (DType == kata::KvDtype::Int4) {
        const size_t lane = threadIdx.x & 31;
        float kv = src_k[idx];
        float vv = src_v[idx];
        float ka = fabsf(kv);
        float va = fabsf(vv);
        for (int off = 16; off > 0; off >>= 1) {
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffull, ka, off, 32));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffull, va, off, 32));
        }
        const float ksc = (ka > 0.0f) ? (ka / 7.0f) : 0.0f;
        const float vsc = (va > 0.0f) ? (va / 7.0f) : 0.0f;
        const float kinv = (ka > 0.0f) ? (7.0f / ka) : 0.0f;
        const float vinv = (va > 0.0f) ? (7.0f / va) : 0.0f;
        int kq = __float2int_rn(kv * kinv);
        int vq = __float2int_rn(vv * vinv);
        if (kq > 7) kq = 7; else if (kq < -7) kq = -7;
        if (vq > 7) vq = 7; else if (vq < -7) vq = -7;
        const int k_partner = __shfl_xor_sync(0xffffffffull, kq, 1, 32);
        const int v_partner = __shfl_xor_sync(0xffffffffull, vq, 1, 32);
        if ((d & 1) == 0) {
            const size_t byte_idx = (h * n_ctx + p) * (head_dim >> 1) + (d >> 1);
            static_cast<uint8_t *>(k_cache)[byte_idx] = static_cast<uint8_t>(((kq + 8) & 0x0F) | (((k_partner + 8) & 0x0F) << 4));
            static_cast<uint8_t *>(v_cache)[byte_idx] = static_cast<uint8_t>(((vq + 8) & 0x0F) | (((v_partner + 8) & 0x0F) << 4));
        }
        if (lane == 0) {
            const size_t n_blk = head_dim >> 5;
            const size_t s_idx = (h * n_ctx + p) * n_blk + (d >> 5);
            static_cast<_Float16 *>(k_scales)[s_idx] = static_cast<_Float16>(ksc);
            static_cast<_Float16 *>(v_scales)[s_idx] = static_cast<_Float16>(vsc);
        }
    }
}

// GQA-grouped decode attention (EXP-0075 / EXP-0090): all `group` query heads
// sharing a KV head read K[t] and V[t] once together, cutting KV traffic 4x.
template <bool IsFp16 = false>
__global__ void attn_decode_gqa_kernel(const float * __restrict__ q,
                                       const void * __restrict__ k_cache,
                                       const void * __restrict__ v_cache,
                                       size_t n_kv, const size_t * __restrict__ d_pos,
                                       size_t n_ctx, size_t n_heads, size_t n_kv_heads,
                                       size_t head_dim, float scale,
                                       float * __restrict__ out) {
    const size_t kvh = blockIdx.x;
    if (kvh >= n_kv_heads) return;
    const size_t kv_len = d_pos ? (*d_pos + 1) : n_kv;
    const size_t group = n_heads / n_kv_heads;
    const size_t tid = threadIdx.x;
    const size_t qh0 = kvh * group;

    const size_t head_off = kvh * n_ctx * head_dim;

    float q_reg[8] = {};
    float acc[8] = {};
    float m_max[8];
    float l_sum[8];
    for (size_t g = 0; g < group && g < 8; ++g) {
        q_reg[g] = (tid < head_dim) ? q[(qh0 + g) * head_dim + tid] : 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    __shared__ float s_red[8][256];
    for (size_t t = 0; t < kv_len; ++t) {
        float k_val = 0.0f, v_val = 0.0f;
        if (tid < head_dim) {
            if constexpr (IsFp16) {
                k_val = static_cast<float>(static_cast<const _Float16 *>(k_cache)[head_off + t * head_dim + tid]);
                v_val = static_cast<float>(static_cast<const _Float16 *>(v_cache)[head_off + t * head_dim + tid]);
            } else {
                k_val = static_cast<const float *>(k_cache)[head_off + t * head_dim + tid];
                v_val = static_cast<const float *>(v_cache)[head_off + t * head_dim + tid];
            }
        }
        for (size_t g = 0; g < group && g < 8; ++g) {
            s_red[g][tid] = q_reg[g] * k_val;
        }
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                for (size_t g = 0; g < group && g < 8; ++g) {
                    s_red[g][tid] += s_red[g][tid + s];
                }
            }
            __syncthreads();
        }
        for (size_t g = 0; g < group && g < 8; ++g) {
            const float score = s_red[g][0] * scale;
            const float m_new = fmaxf(m_max[g], score);
            const float alpha = expf(m_max[g] - m_new);
            const float p = expf(score - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = m_new;
            if (tid < head_dim) {
                acc[g] = acc[g] * alpha + p * v_val;
            }
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        for (size_t g = 0; g < group && g < 8; ++g) {
            out[(qh0 + g) * head_dim + tid] = (l_sum[g] > 0.0f) ? (acc[g] / l_sum[g]) : 0.0f;
        }
    }
}

constexpr int ATTN_SPLIT_K = 128;  // saturates 84 CUs on RDNA3 at 32k..256k
constexpr float ATTN_LOG2E = 1.4426950408889634f;

// EXP-0090 (Qwen4-35B-A3B decode): one block per Q head instead of per KV
// head. group=8 loop multiplied q_reg/acc VGPRs by 8 (spills on RDNA3) and
// made sa LDS 4*8*256 = 32 KB (1 block/CU). Per-Q-head: 8+8 VGPRs, 4 KB LDS,
// grid.x = n_heads so all blocks sharing a KV head hit the same K/V lines.
// n_splits adapts to kv_len when d_pos == nullptr (non-graph decode) so short
// contexts do not launch 128 mostly-idle splits; the scratch layout keeps the
// ATTN_SPLIT_K stride so the reduce kernel index math is shape-independent.
template <kata::KvDtype DType>
__global__ void attn_decode_splitk_kernel(const float * __restrict__ q,
                                          const void * __restrict__ k_cache,
                                          const void * __restrict__ v_cache,
                                          size_t n_kv, const size_t * __restrict__ d_pos,
                                          size_t n_ctx, size_t n_heads, size_t n_kv_heads,
                                          size_t head_dim, float scale,
                                          float * __restrict__ split_scratch,
                                          const void * __restrict__ k_scales,
                                          const void * __restrict__ v_scales,
                                          int n_splits) {
    const size_t qh = blockIdx.x;
    const size_t split = blockIdx.y;
    if (qh >= n_heads) return;
    const size_t kv_len = d_pos ? (*d_pos + 1) : n_kv;
    const size_t group = n_heads / n_kv_heads;
    const size_t kvh = qh / group;
    const size_t lane = threadIdx.x & 31;
    const size_t wave = threadIdx.x >> 5; // 0..3
    constexpr size_t MAX_D_PER_LANE = 8;
    const size_t d_per_lane = (head_dim + 31) / 32;
    const size_t d_base = lane * d_per_lane;

    const size_t head_off = kvh * n_ctx * head_dim;
    const size_t n_blk = head_dim >> 5;
    const size_t s_head_off = kvh * n_ctx * n_blk;
    const size_t stride = head_dim + 2;
    float * dst = split_scratch + (qh * ATTN_SPLIT_K + split) * stride;

    const size_t chunk = (kv_len + static_cast<size_t>(n_splits) - 1) / static_cast<size_t>(n_splits);
    const size_t t_start = split * chunk;
    if (t_start >= kv_len) {
        // Empty split: write the identity (m=-inf, l=0) and exit before
        // touching q_reg/LDS/scratch acc.
        if (threadIdx.x == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }
    const size_t t_end = (t_start + chunk < kv_len) ? (t_start + chunk) : kv_len;

    float q_reg[MAX_D_PER_LANE] = {};
    float acc[MAX_D_PER_LANE] = {};
    float m_max = -1e30f, l_sum = 0.0f;
    const float sl2 = scale * ATTN_LOG2E;
    for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
        const size_t d = d_base + j;
        q_reg[j] = (j < d_per_lane && d < head_dim) ? q[qh * head_dim + d] * sl2 : 0.0f;
    }

    for (size_t t = t_start + wave; t < t_end; t += 4) {
        float k_reg[MAX_D_PER_LANE] = {};
        float v_reg[MAX_D_PER_LANE] = {};
        if constexpr (DType == kata::KvDtype::Int4) {
            const size_t byte_stride = head_dim >> 1;
            const size_t b_head_off = kvh * n_ctx * byte_stride;
            const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
            const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
            if (head_dim == 256) {
                const uint32_t kb = *reinterpret_cast<const uint32_t *>(
                    static_cast<const uint8_t *>(k_cache) + b_head_off + t * byte_stride + lane * 4);
                const uint32_t vb = *reinterpret_cast<const uint32_t *>(
                    static_cast<const uint8_t *>(v_cache) + b_head_off + t * byte_stride + lane * 4);
                const size_t sb = t * n_blk + static_cast<size_t>(d_base >> 5);
                const float ks = static_cast<float>(ksh[sb]);
                const float vs = static_cast<float>(vsh[sb]);
                #pragma unroll
                for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
                    const int kq = static_cast<int>((kb >> (4 * j)) & 0x0Fu) - 8;
                    const int vq = static_cast<int>((vb >> (4 * j)) & 0x0Fu) - 8;
                    k_reg[j] = static_cast<float>(kq) * ks;
                    v_reg[j] = static_cast<float>(vq) * vs;
                }
            } else {
                for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
                    const size_t d = d_base + j;
                    if (!(j < d_per_lane && d < head_dim)) continue;
                    const uint8_t kb = static_cast<const uint8_t *>(k_cache)[b_head_off + t * byte_stride + (d >> 1)];
                    const uint8_t vb = static_cast<const uint8_t *>(v_cache)[b_head_off + t * byte_stride + (d >> 1)];
                    const float ks = static_cast<float>(ksh[t * n_blk + (d >> 5)]);
                    const float vs = static_cast<float>(vsh[t * n_blk + (d >> 5)]);
                    const int kq = static_cast<int>((d & 1) ? (kb >> 4) : (kb & 0x0F)) - 8;
                    const int vq = static_cast<int>((d & 1) ? (vb >> 4) : (vb & 0x0F)) - 8;
                    k_reg[j] = static_cast<float>(kq) * ks;
                    v_reg[j] = static_cast<float>(vq) * vs;
                }
            }
        } else {
            for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
                const size_t d = d_base + j;
                if (!(j < d_per_lane && d < head_dim)) continue;
                if constexpr (DType == kata::KvDtype::Fp32) {
                    const float * kh = static_cast<const float *>(k_cache) + head_off;
                    const float * vh = static_cast<const float *>(v_cache) + head_off;
                    k_reg[j] = kh[t * head_dim + d];
                    v_reg[j] = vh[t * head_dim + d];
                } else if constexpr (DType == kata::KvDtype::Fp16) {
                    const _Float16 * kh = static_cast<const _Float16 *>(k_cache) + head_off;
                    const _Float16 * vh = static_cast<const _Float16 *>(v_cache) + head_off;
                    k_reg[j] = static_cast<float>(kh[t * head_dim + d]);
                    v_reg[j] = static_cast<float>(vh[t * head_dim + d]);
                } else if constexpr (DType == kata::KvDtype::Int8) {
                    const int8_t * kh = static_cast<const int8_t *>(k_cache) + head_off;
                    const int8_t * vh = static_cast<const int8_t *>(v_cache) + head_off;
                    const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
                    const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
                    const float ks = static_cast<float>(ksh[t * n_blk + (d >> 5)]);
                    const float vs = static_cast<float>(vsh[t * n_blk + (d >> 5)]);
                    k_reg[j] = static_cast<float>(kh[t * head_dim + d]) * ks;
                    v_reg[j] = static_cast<float>(vh[t * head_dim + d]) * vs;
                }
            }
        }
        float dot = 0.0f;
        #pragma unroll
        for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
            dot += q_reg[j] * k_reg[j];
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffull, dot, off, 32);
        }
        const float score = dot;   // scale already folded into q as scale*log2(e)
        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - m_new) : 0.0f;
        const float p = exp2f(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        #pragma unroll
        for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
            acc[j] = acc[j] * alpha + p * v_reg[j];
        }
    }

    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float sa[4][256];
    if (lane == 0) {
        sm[wave] = m_max;
        sl[wave] = l_sum;
    }
    #pragma unroll
    for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
        const size_t d = d_base + j;
        if (j < d_per_lane && d < head_dim) sa[wave][d] = acc[j];
    }
    __syncthreads();

    if (wave == 0) {
        float mt = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (sl[w] > 0.0f && sm[w] > mt) mt = sm[w];
        }
        float lt = 0.0f;
        float a_out[MAX_D_PER_LANE] = {};
        for (int w = 0; w < 4; ++w) {
            const float lw = sl[w];
            if (lw > 0.0f) {
                const float aw = exp2f(sm[w] - mt);
                lt += lw * aw;
                #pragma unroll
                for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
                    const size_t d = d_base + j;
                    if (j < d_per_lane && d < head_dim) a_out[j] += sa[w][d] * aw;
                }
            }
        }
        if (lane == 0) {
            dst[0] = mt;
            dst[1] = lt;
        }
        #pragma unroll
        for (size_t j = 0; j < MAX_D_PER_LANE; ++j) {
            const size_t d = d_base + j;
            if (j < d_per_lane && d < head_dim) dst[2 + d] = a_out[j];
        }
    }
}

__global__ void attn_decode_reduce_kernel(const float * __restrict__ split_scratch,
                                          size_t n_heads, size_t n_kv_heads,
                                          size_t head_dim, float * __restrict__ out,
                                          int n_splits) {
    const size_t qh = blockIdx.x;
    if (qh >= n_heads) return;
    const size_t d = threadIdx.x;
    if (d >= head_dim) return;
    const size_t stride = head_dim + 2;

    float mt = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float * src = split_scratch + (qh * ATTN_SPLIT_K + s) * stride;
        if (src[1] > 0.0f && src[0] > mt) mt = src[0];
    }
    float lt = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float * src = split_scratch + (qh * ATTN_SPLIT_K + s) * stride;
        const float ls = src[1];
        if (ls > 0.0f) {
            const float aw = exp2f(src[0] - mt);
            lt += ls * aw;
            acc += src[2 + d] * aw;
        }
    }
    out[qh * head_dim + d] = (lt > 0.0f) ? (acc / lt) : 0.0f;
}

// P7: 128-block stage 1 + one-wave stage 2 (4-byte D2H instead of 512 KB).
__global__ void argmax_stage1_kernel(const float * __restrict__ l, size_t n,
                                     float * __restrict__ bv, uint32_t * __restrict__ bi) {
    float b_v = -1e38f; uint32_t b_i = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (l[i] > b_v) { b_v = l[i]; b_i = static_cast<uint32_t>(i); }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffull, b_v, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffull, b_i, o);
        if (ov > b_v || (ov == b_v && oi < b_i)) { b_v = ov; b_i = oi; }
    }
    __shared__ float sv[8]; __shared__ uint32_t si[8];
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31;
    if (ln == 0) { sv[w] = b_v; si[w] = b_i; }
    __syncthreads();
    if (w == 0) {
        float v = (ln < 8) ? sv[ln] : -1e38f;
        uint32_t ix = (ln < 8) ? si[ln] : 0u;
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffull, v, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffull, ix, o);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (ln == 0) { bv[blockIdx.x] = v; bi[blockIdx.x] = ix; }
    }
}

__global__ void argmax_stage2_kernel(const float * __restrict__ bv,
                                     const uint32_t * __restrict__ bi,
                                     size_t nb, uint32_t * __restrict__ out) {
    const int ln = threadIdx.x & 31;
    float v = -1e38f; uint32_t ix = 0;
    for (size_t i = static_cast<size_t>(ln); i < nb; i += 32) {
        if (bv[i] > v) { v = bv[i]; ix = bi[i]; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffull, v, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffull, ix, o);
        if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
    }
    if (ln == 0) *out = ix;
}

__global__ void gemv_f32_kernel(size_t rows, size_t cols, float * __restrict__ out,
                                const float * __restrict__ w,
                                const float * __restrict__ x) {
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float * wr = w + r * cols;
    float sum = 0.0f;
    // float4 main loop: router GEMVs are 2048-wide, so 4 scalar loads per lane
    // collapse into one vector load; tail handles any cols not divisible by 4.
    if ((cols & 3u) == 0u) {
        const float4 * wr4 = reinterpret_cast<const float4 *>(wr);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        const size_t n4 = cols >> 2;
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 a = wr4[c];
            const float4 b = x4[c];
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
            sum = fmaf(a.z, b.z, sum);
            sum = fmaf(a.w, b.w, sum);
        }
    } else {
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += wr[c] * x[c];
        }
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[r] = sdata[0];
}

struct MoeCombineParam {
    const float * ptrs[16];
    float weights[16];
};

__global__ void moe_weighted_sum_kernel(MoeCombineParam param, size_t count,
                                        size_t cols, float * __restrict__ dst,
                                        bool add_to_dst) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = add_to_dst ? dst[c] : 0.0f;
    for (size_t i = 0; i < count; ++i) {
        acc += param.weights[i] * param.ptrs[i][c];
    }
    dst[c] = acc;
}

struct MoeDeviceScratch {
    const void * w_gu[32];
    float * out_gu[32];
    const void * x_gu[32];
    const void * w_d[16];
    float * out_d[16];
    const void * x_d[16];
    float weights[16];
    float logits[256];
};

__device__ __forceinline__ void moe_filter_scratch(MoeDeviceScratch * sc, size_t nu,
                                                  float min_weight) {
    if (!(min_weight > 0.0f) || nu == 0 || nu > 16) return;
    float w[16];
    unsigned char keep[16];
    float sum = 0.0f;
    size_t nk = 0;
    for (size_t i = 0; i < nu; ++i) {
        w[i] = sc->weights[i];
        keep[i] = (w[i] >= min_weight) ? 1 : 0;
        if (keep[i]) { sum += w[i]; ++nk; }
    }
    if (nk == 0) {
        size_t best = 0;
        for (size_t i = 1; i < nu; ++i) if (w[i] > w[best]) best = i;
        keep[best] = 1;
        sum = w[best];
        nk = 1;
    }
    const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
    size_t d = 0;
    for (size_t i = 0; i < nu; ++i) {
        if (!keep[i]) continue;
        const float nw = w[i] * inv;
        if (d != i) {
            sc->weights[d] = nw;
            sc->w_gu[2 * d] = sc->w_gu[2 * i];
            sc->w_gu[2 * d + 1] = sc->w_gu[2 * i + 1];
            sc->out_gu[2 * d] = sc->out_gu[2 * i];
            sc->out_gu[2 * d + 1] = sc->out_gu[2 * i + 1];
            sc->x_gu[2 * d] = sc->x_gu[2 * i];
            sc->x_gu[2 * d + 1] = sc->x_gu[2 * i + 1];
            sc->w_d[d] = sc->w_d[i];
            sc->out_d[d] = sc->out_d[i];
            sc->x_d[d] = sc->x_d[i];
        } else {
            sc->weights[i] = nw;
        }
        ++d;
    }
    for (size_t i = d; i < nu; ++i) {
        sc->weights[i] = 0.0f;
        sc->w_gu[2 * i] = nullptr;
        sc->w_gu[2 * i + 1] = nullptr;
        sc->out_gu[2 * i] = nullptr;
        sc->out_gu[2 * i + 1] = nullptr;
        sc->x_gu[2 * i] = nullptr;
        sc->x_gu[2 * i + 1] = nullptr;
        sc->w_d[i] = nullptr;
        sc->out_d[i] = nullptr;
        sc->x_d[i] = nullptr;
    }
    (void)nk;
}

__global__ void repack_q4_K_kernel(const kata::block_q4_K * __restrict__ src,
                                     kata::GpuQ4KBlock * __restrict__ dst,
                                     size_t n_blocks) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const kata::block_q4_K & s = src[i];
    kata::GpuQ4KBlock & d = dst[i];
    const float df = f16_dev(s.d);
    const float dminf = f16_dev(s.dmin);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned char sc = 0, mn = 0;
        scale_min_dev(j, s.scales, &sc, &mn);
        const _Float16 hs = static_cast<_Float16>(df * static_cast<float>(sc));
        const _Float16 hm = static_cast<_Float16>(dminf * static_cast<float>(mn));
        __builtin_memcpy(&d.fs[j], &hs, 2);
        __builtin_memcpy(&d.fm[j], &hm, 2);
    }
    const auto * s4 = reinterpret_cast<const uint4 *>(s.qs);
    auto * d4 = reinterpret_cast<uint4 *>(d.qs);
    #pragma unroll
    for (int k = 0; k < 8; ++k) d4[k] = s4[k];
}

__global__ void repack_q6_K_kernel(const kata::block_q6_K * __restrict__ src,
                                     kata::GpuQ6KBlock * __restrict__ dst,
                                     size_t n_blocks) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const kata::block_q6_K & s = src[i];
    kata::GpuQ6KBlock & d = dst[i];
    const float df = f16_dev(s.d);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const _Float16 hs = static_cast<_Float16>(df * static_cast<float>(s.scales[j]));
        __builtin_memcpy(&d.fs[j], &hs, 2);
    }
    for (int half = 0; half < 2; ++half) {
        const unsigned char * ql = s.ql + half * 64;
        const unsigned char * qh = s.qh + half * 32;
        int8_t * out = d.qs + half * 128;
        for (int l = 0; l < 32; ++l) {
            const unsigned char ql0 = ql[l];
            const unsigned char ql1 = ql[l + 32];
            const unsigned char qhb = qh[l];
            out[l + 0]  = static_cast<int8_t>(static_cast<int>((ql0 & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32);
            out[l + 32] = static_cast<int8_t>(static_cast<int>((ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
            out[l + 64] = static_cast<int8_t>(static_cast<int>((ql0 >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32);
            out[l + 96] = static_cast<int8_t>(static_cast<int>((ql1 >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32);
        }
    }
}

// Fused 1-launch MoE router GEMV + top-k pointer preparation (8 waves x 32 lanes).
__global__ void moe_router_topk_prepare_kernel(size_t n_expert, size_t n_expert_used,
                                               size_t n_embd, size_t n_ff_exp,
                                               bool sigmoid_gate,
                                               const float * __restrict__ gate_inp,
                                               const float * __restrict__ d_in,
                                               const float * __restrict__ exp_probs_b,
                                               const void * const * __restrict__ exp_gate_ptrs,
                                               const void * const * __restrict__ exp_up_ptrs,
                                               const void * const * __restrict__ exp_down_ptrs,
                                               const void * d_aq,
                                               float * d_gu, float * d_down, void * d_aq_down,
                                               MoeDeviceScratch * sc) {
    __shared__ float s_logits[256];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const size_t n4 = n_embd >> 2;
    const auto * in4 = reinterpret_cast<const float4 *>(d_in);

    for (size_t e = static_cast<size_t>(wave); e < n_expert; e += 8) {
        const auto * row4 = reinterpret_cast<const float4 *>(gate_inp + e * n_embd);
        float sum = 0.0f;
        for (size_t c = static_cast<size_t>(lane); c < n4; c += 32) {
            const float4 a = row4[c];
            const float4 b = in4[c];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        sum += __shfl_down_sync(0xffffffffull, sum, 16);
        sum += __shfl_down_sync(0xffffffffull, sum, 8);
        sum += __shfl_down_sync(0xffffffffull, sum, 4);
        sum += __shfl_down_sync(0xffffffffull, sum, 2);
        sum += __shfl_down_sync(0xffffffffull, sum, 1);
        if (lane == 0) s_logits[e] = sum;
    }
    __syncthreads();

    if (threadIdx.x != 0) return;
    float s_probs[256];
    float s_biased[256];
    for (size_t e = 0; e < n_expert; ++e) {
        const float l = s_logits[e];
        sc->logits[e] = l;
        const float p = sigmoid_gate ? (1.0f / (1.0f + expf(-l))) : l;
        s_probs[e] = p;
        s_biased[e] = p + exp_probs_b[e];
    }

    float wsum = 0.0f;
    const size_t aq_d_stride = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
    for (size_t i = 0; i < n_expert_used; ++i) {
        size_t best_e = 0;
        float best_v = -1e30f;
        for (size_t e = 0; e < n_expert; ++e) {
            if (s_biased[e] > best_v) {
                best_v = s_biased[e];
                best_e = e;
            }
        }
        s_biased[best_e] = -1e38f;
        const float wi = s_probs[best_e];
        sc->weights[i] = wi;
        wsum += wi;

        sc->w_gu[2 * i] = exp_gate_ptrs[best_e];
        sc->w_gu[2 * i + 1] = exp_up_ptrs[best_e];
        sc->out_gu[2 * i] = d_gu + (2 * i) * n_ff_exp;
        sc->out_gu[2 * i + 1] = d_gu + (2 * i + 1) * n_ff_exp;
        sc->x_gu[2 * i] = d_aq;
        sc->x_gu[2 * i + 1] = d_aq;

        sc->w_d[i] = exp_down_ptrs[best_e];
        sc->out_d[i] = d_down + i * n_embd;
        sc->x_d[i] = static_cast<const char *>(d_aq_down) + i * aq_d_stride;
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    const float inv_wsum = 1.0f / wsum;
    for (size_t i = 0; i < n_expert_used; ++i) {
        sc->weights[i] *= inv_wsum;
    }
}

// Multi-CU coalesced router GEMV + top-k preparation (EXP-0089).
__global__ void moe_router_gemv_kernel(size_t n_expert, size_t n_embd,
                                       const float * __restrict__ gate_inp,
                                       const float * __restrict__ d_in,
                                       MoeDeviceScratch * sc) {
    const size_t e = blockIdx.x;
    if (e >= n_expert) return;
    const float * row = gate_inp + e * n_embd;
    float sum = 0.0f;
    const size_t n4 = n_embd >> 2;
    const auto * row4 = reinterpret_cast<const float4 *>(row);
    const auto * in4 = reinterpret_cast<const float4 *>(d_in);
    for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
        const float4 a = row4[c];
        const float4 b = in4[c];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) sc->logits[e] = sdata[0];
}

// Fused E=256 MoE router GEMV + q8_K activation quantisation: router blocks
// [0,n_expert) do the GEMV, quant blocks append the n_embd/256 block kernel.
// Both branches keep the exact arithmetic/shared reductions of the two
// replaced kernels, removing one launch per decode MoE layer.
__global__ void moe_router_quant_e256_kernel(size_t n_expert, size_t n_embd,
                                             const float * __restrict__ gate_inp,
                                             const float * __restrict__ d_in,
                                             MoeDeviceScratch * sc,
                                             kata::block_q8_K * __restrict__ d_aq) {
    const size_t bid = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    if (bid < n_expert) {
        const float * row = gate_inp + bid * n_embd;
        float sum = 0.0f;
        const size_t n4 = n_embd >> 2;
        const auto * row4 = reinterpret_cast<const float4 *>(row);
        const auto * in4 = reinterpret_cast<const float4 *>(d_in);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 a = row4[c];
            const float4 b = in4[c];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        __shared__ float sdata[256];
        sdata[tid] = sum;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < static_cast<int>(s)) sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
        if (tid == 0) sc->logits[bid] = sdata[0];
        return;
    }
    const size_t nb = n_embd / kata::QK_K;
    const size_t bi = bid - n_expert;
    if (bi >= nb) return;
    const float v = d_in[bi * kata::QK_K + tid];
    const float av = fabsf(v);
    __shared__ float s_abs[256];
    __shared__ float s_val[256];
    __shared__ int s_qs[256];
    s_abs[tid] = av;
    s_val[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_abs[tid + s] > s_abs[tid]) {
            s_abs[tid] = s_abs[tid + s];
            s_val[tid] = s_val[tid + s];
        }
        __syncthreads();
    }
    const float amax = s_abs[0];
    const float maxv = s_val[0];
    if (amax == 0.0f) {
        if (tid == 0) d_aq[bi].d = 0.0f;
        d_aq[bi].qs[tid] = 0;
        if (tid < 16) d_aq[bi].bsums[tid] = 0;
        return;
    }
    const float iscale = -127.0f / maxv;
    int q = __float2int_rn(iscale * v);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    d_aq[bi].qs[tid] = static_cast<int8_t>(q);
    s_qs[tid] = q;
    __syncthreads();
    if (tid < 16) {
        int bsum = 0;
        const int base = tid * 16;
        for (int k = 0; k < 16; ++k) bsum += s_qs[base + k];
        d_aq[bi].bsums[tid] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) d_aq[bi].d = 1.0f / iscale;
}

__global__ void moe_topk_prepare_kernel(size_t n_expert, size_t n_expert_used,
                                        size_t n_embd, size_t n_ff_exp,
                                        bool sigmoid_gate,
                                        const float * __restrict__ exp_probs_b,
                                        const void * const * __restrict__ exp_gate_ptrs,
                                        const void * const * __restrict__ exp_up_ptrs,
                                        const void * const * __restrict__ exp_down_ptrs,
                                        const void * d_aq,
                                        float * d_gu, float * d_down, void * d_aq_down,
                                        MoeDeviceScratch * sc, float min_weight) {
    if (threadIdx.x != 0) return;
    float s_probs[256];
    float s_biased[256];
    if (sigmoid_gate) {
        for (size_t e = 0; e < n_expert; ++e) {
            const float l = sc->logits[e];
            const float p = 1.0f / (1.0f + expf(-l));
            s_probs[e] = p;
            s_biased[e] = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    } else {
        float mx = sc->logits[0];
        for (size_t e = 1; e < n_expert; ++e) if (sc->logits[e] > mx) mx = sc->logits[e];
        float sum = 0.0f;
        for (size_t e = 0; e < n_expert; ++e) {
            const float ex = expf(sc->logits[e] - mx);
            s_probs[e] = ex;
            sum += ex;
        }
        const float inv = 1.0f / sum;
        for (size_t e = 0; e < n_expert; ++e) {
            s_probs[e] *= inv;
            s_biased[e] = s_probs[e] + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    }

    float wsum = 0.0f;
    const size_t aq_d_stride = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
    for (size_t i = 0; i < n_expert_used; ++i) {
        size_t best_e = 0;
        float best_v = -1e30f;
        for (size_t e = 0; e < n_expert; ++e) {
            if (s_biased[e] > best_v) {
                best_v = s_biased[e];
                best_e = e;
            }
        }
        s_biased[best_e] = -1e38f;
        const float wi = s_probs[best_e];
        sc->weights[i] = wi;
        wsum += wi;

        sc->w_gu[2 * i] = exp_gate_ptrs[best_e];
        sc->w_gu[2 * i + 1] = exp_up_ptrs[best_e];
        sc->out_gu[2 * i] = d_gu + (2 * i) * n_ff_exp;
        sc->out_gu[2 * i + 1] = d_gu + (2 * i + 1) * n_ff_exp;
        sc->x_gu[2 * i] = d_aq;
        sc->x_gu[2 * i + 1] = d_aq;

        sc->w_d[i] = exp_down_ptrs[best_e];
        sc->out_d[i] = d_down + i * n_embd;
        sc->x_d[i] = static_cast<const char *>(d_aq_down) + i * aq_d_stride;
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    const float inv_wsum = 1.0f / wsum;
    for (size_t i = 0; i < n_expert_used; ++i) {
        sc->weights[i] *= inv_wsum;
    }
}

__global__ void moe_silu_quantize_kernel(float * __restrict__ d_gu,
                                         kata::block_q8_K * __restrict__ d_aq_down,
                                         size_t n_ff_exp) {
    const size_t expert_slot = blockIdx.y;
    const size_t bi = blockIdx.x;
    const size_t nb = n_ff_exp / kata::QK_K;
    const int tid = static_cast<int>(threadIdx.x);

    float * g_ptr = d_gu + (2 * expert_slot) * n_ff_exp + bi * kata::QK_K;
    const float * u_ptr = d_gu + (2 * expert_slot + 1) * n_ff_exp + bi * kata::QK_K;
    const float g = g_ptr[tid];
    const float v = (g / (1.0f + expf(-g))) * u_ptr[tid];
    const float av = fabsf(v);

    __shared__ float s_abs[256];
    __shared__ float s_val[256];
    __shared__ int s_qs[256];
    s_abs[tid] = av;
    s_val[tid] = v;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_abs[tid + s] > s_abs[tid]) {
            s_abs[tid] = s_abs[tid + s];
            s_val[tid] = s_val[tid + s];
        }
        __syncthreads();
    }

    kata::block_q8_K & dst = d_aq_down[expert_slot * nb + bi];
    const float amax = s_abs[0];
    const float maxv = s_val[0];
    if (amax == 0.0f) {
        if (tid == 0) dst.d = 0.0f;
        dst.qs[tid] = 0;
        if (tid < 16) dst.bsums[tid] = 0;
        return;
    }

    const float iscale = -127.0f / maxv;
    int q = __float2int_rn(iscale * v);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    dst.qs[tid] = static_cast<int8_t>(q);
    s_qs[tid] = q;
    __syncthreads();

    if (tid < 16) {
        int bsum = 0;
        const int base = tid * 16;
        for (int k = 0; k < 16; ++k) bsum += s_qs[base + k];
        dst.bsums[tid] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) dst.d = 1.0f / iscale;
}

// P2/012: 64-CU router GEMV and wave64 top-k (3.66x over the 1-thread top-k).
__global__ void moe_router_gemv_64_kernel(size_t n_expert, size_t n_embd,
                                          const float * __restrict__ gate_inp,
                                          const float * __restrict__ d_in,
                                          MoeDeviceScratch * sc) {
    const size_t e = blockIdx.x;
    if (e >= n_expert) return;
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
    // All 32 lanes must enter the shuffle (mask is a full warp).
    const float init = (threadIdx.x < 8) ? sw[threadIdx.x] : 0.0f;
    float t = init;
    for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffull, t, off);
    if (threadIdx.x == 0) sc->logits[e] = t;
}

__global__ void moe_topk_wave64_kernel(size_t n_expert, size_t n_expert_used,
                                       size_t n_embd, size_t n_ff_exp,
                                       bool sigmoid_gate,
                                       const float * __restrict__ exp_probs_b,
                                       const void * const * __restrict__ exp_gate_ptrs,
                                       const void * const * __restrict__ exp_up_ptrs,
                                       const void * const * __restrict__ exp_down_ptrs,
                                       const void * d_aq, float * d_gu, float * d_down,
                                       void * d_aq_down, MoeDeviceScratch * sc, float min_weight) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float sp[64], sb[64];
    const bool valid = tid < static_cast<int>(n_expert);
    const float l = valid ? sc->logits[tid] : -1e38f;
    sp[tid] = l;
    __syncthreads();
    float p = 0.0f, b = -1e38f;
    if (valid) {
        if (sigmoid_gate) {
            p = 1.0f / (1.0f + expf(-l));
        } else {
            float mx = sp[0];
            for (size_t e = 1; e < n_expert; ++e) if (sp[e] > mx) mx = sp[e];
            float sum = 0.0f;
            for (size_t e = 0; e < n_expert; ++e) sum += expf(sp[e] - mx);
            p = expf(l - mx) / sum;
        }
        b = p + (exp_probs_b ? exp_probs_b[tid] : 0.0f);
    }
    __syncthreads();
    sp[tid] = p; sb[tid] = b; __syncthreads();
    if (tid < 32) {
        float wsum = 0.0f;
        const size_t st = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
        // Keep the two candidates in registers; the original experiment wrote
        // -1e38 into shared sb[] between iterations, which races across warps.
        float v0 = sb[tid], v1 = sb[tid + 32];
        const int i0 = tid, i1 = tid + 32;
        for (size_t i = 0; i < n_expert_used; ++i) {
            int idx = (v1 > v0) ? i1 : i0;
            float val = (v1 > v0) ? v1 : v0;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffull, val, off);
                const int oi = __shfl_xor_sync(0xffffffffull, idx, off);
                if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
            }
            if (tid == 0) {
                sc->weights[i] = sp[idx]; wsum += sp[idx];
                sc->w_gu[2*i] = exp_gate_ptrs[idx]; sc->w_gu[2*i+1] = exp_up_ptrs[idx];
                sc->out_gu[2*i] = d_gu + 2*i*n_ff_exp; sc->out_gu[2*i+1] = d_gu + (2*i+1)*n_ff_exp;
                sc->x_gu[2*i] = d_aq; sc->x_gu[2*i+1] = d_aq;
                sc->w_d[i] = exp_down_ptrs[idx]; sc->out_d[i] = d_down + i*n_embd;
                sc->x_d[i] = static_cast<const char *>(d_aq_down) + i*st;
            }
            if (idx == i0) v0 = -1e38f;
            if (idx == i1) v1 = -1e38f;
        }
        if (tid == 0) {
            const float inv = 1.0f / fmaxf(wsum, 6.103515625e-5f);
            for (size_t i = 0; i < n_expert_used; ++i) sc->weights[i] *= inv;
            moe_filter_scratch(sc, n_expert_used, min_weight);
        }
    }
}

// T2.2: wave32 256-expert top-k router for Qwen4-35B-A3B (E=256, top-8).
// One wave32 (32 threads) covers 256 experts: each lane holds 8 candidates in
// registers, and each of the 8 selection rounds is a full-warp argmax reduction.
// Replaces the 1-thread `moe_topk_prepare_kernel` for n_expert > 64.
__global__ void moe_topk_wave32_e256_kernel(size_t n_expert, size_t n_expert_used,
                                            size_t n_embd, size_t n_ff_exp,
                                            bool sigmoid_gate,
                                            const float * __restrict__ exp_probs_b,
                                            const void * const * __restrict__ exp_gate_ptrs,
                                            const void * const * __restrict__ exp_up_ptrs,
                                            const void * const * __restrict__ exp_down_ptrs,
                                            const void * d_aq, float * d_gu, float * d_down,
                                            void * d_aq_down, MoeDeviceScratch * sc, float min_weight) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_cand = static_cast<int>((n_expert + 31) / 32); // 8 for E=256
    float v[8], pr[8];
    int idx[8];
    float local_mx = -1e38f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) { v[c] = -1e38f; pr[c] = 0.0f; idx[c] = -1; }
    for (int c = 0; c < n_cand && c < 8; ++c) {
        const int e = c * 32 + lane;
        if (e < static_cast<int>(n_expert)) {
            const float l = sc->logits[e];
            pr[c] = l;
            if (l > local_mx) local_mx = l;
            idx[c] = e;
        }
    }
    float mx = local_mx;
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffull, mx, off);
        if (om > mx) mx = om;
    }
    float local_sum = 0.0f;
    if (!sigmoid_gate) {
        for (int c = 0; c < n_cand && c < 8; ++c) {
            if (idx[c] >= 0) {
                pr[c] = expf(pr[c] - mx);
                local_sum += pr[c];
            }
        }
        for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffffull, local_sum, off);
    }
    const float inv_sum = (!sigmoid_gate && local_sum > 0.0f) ? (1.0f / local_sum) : 1.0f;
    __shared__ float s_probs[256];
    for (int c = 0; c < n_cand && c < 8; ++c) {
        const int e = idx[c];
        if (e >= 0) {
            const float p = sigmoid_gate ? (1.0f / (1.0f + expf(-pr[c]))) : (pr[c] * inv_sum);
            s_probs[e] = p;
            v[c] = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    }
    __syncthreads();
    float wsum = 0.0f;
    const size_t st = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
    for (size_t i = 0; i < n_expert_used; ++i) {
        int best_idx = idx[0];
        float best_val = v[0];
        #pragma unroll
        for (int c = 1; c < 8; ++c) {
            if (v[c] > best_val || (v[c] == best_val && idx[c] >= 0 && (best_idx < 0 || idx[c] < best_idx))) {
                best_val = v[c];
                best_idx = idx[c];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffull, best_val, off);
            const int oi = __shfl_xor_sync(0xffffffffull, best_idx, off);
            if (ov > best_val || (ov == best_val && oi >= 0 && (best_idx < 0 || oi < best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0 && best_idx >= 0) {
            const float p = s_probs[best_idx];
            sc->weights[i] = p;
            wsum += p;
            sc->w_gu[2*i] = exp_gate_ptrs[best_idx]; sc->w_gu[2*i+1] = exp_up_ptrs[best_idx];
            sc->out_gu[2*i] = d_gu + 2*i*n_ff_exp; sc->out_gu[2*i+1] = d_gu + (2*i+1)*n_ff_exp;
            sc->x_gu[2*i] = d_aq; sc->x_gu[2*i+1] = d_aq;
            sc->w_d[i] = exp_down_ptrs[best_idx]; sc->out_d[i] = d_down + i*n_embd;
            sc->x_d[i] = static_cast<const char *>(d_aq_down) + i*st;
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (idx[c] == best_idx) v[c] = -1e38f;
        }
    }
    if (lane == 0) {
        const float inv = 1.0f / fmaxf(wsum, 6.103515625e-5f);
        for (size_t i = 0; i < n_expert_used; ++i) sc->weights[i] *= inv;
        moe_filter_scratch(sc, n_expert_used, min_weight);
    }
}

__global__ void moe_silu_q8_opt_kernel(float * __restrict__ d_gu,
                                       kata::block_q8_K * __restrict__ d_aq_down,
                                       size_t n_ff_exp,
                                       const float * __restrict__ weights) {
    const size_t slot = blockIdx.y, bi = blockIdx.x, nb = n_ff_exp / kata::QK_K;
    const int tid = static_cast<int>(threadIdx.x);
    if (weights != nullptr && weights[slot] == 0.0f) return;
    const float g = d_gu[(2*slot)*n_ff_exp + bi*256 + tid];
    const float u = d_gu[(2*slot+1)*n_ff_exp + bi*256 + tid];
    const float v = (g / (1.0f + expf(-g))) * u;
    __shared__ float sa[256], sv[256]; __shared__ int sq[256];
    sa[tid] = fabsf(v); sv[tid] = v; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sa[tid+s] > sa[tid]) { sa[tid] = sa[tid+s]; sv[tid] = sv[tid+s]; }
        __syncthreads();
    }
    kata::block_q8_K & out = d_aq_down[slot*nb + bi];
    if (sa[0] == 0.0f) { if (tid == 0) out.d = 0.0f; out.qs[tid] = 0; if (tid < 16) out.bsums[tid] = 0; return; }
    const float isc = -127.0f / sv[0];
    int q = __float2int_rn(isc * v); q = max(-128, min(127, q));
    out.qs[tid] = static_cast<int8_t>(q); sq[tid] = q; __syncthreads();
    if (tid < 16) { int bs = 0; for (int k = 0; k < 16; ++k) bs += sq[tid*16+k]; out.bsums[tid] = static_cast<int16_t>(bs); }
    if (tid == 0) out.d = 1.0f / isc;
}

__global__ void gemv_q5_K_dev_ptrs_kernel(const void * const * w_ptrs,
                                          const void * const * x_ptrs,
                                          float * const * out_ptrs,
                                          int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    if (!w_ptrs[slab]) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q5_K *>(w_ptrs[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q5_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
        const unsigned int * qw0 = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw1 = reinterpret_cast<const unsigned int *>(&v1);
        const unsigned int * qhw = reinterpret_cast<const unsigned int *>(blk.qh);
        const int j = 64 * lane;
        const int sh1 = 2 * lane, sh2 = sh1 + 1;
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const unsigned int qw = wi < 4 ? qw0[wi] : qw1[wi - 4];
            const unsigned int qh = qhw[wi];
            const unsigned int h0 = ((qh >> sh1) & 0x01010101u) << 4;
            const unsigned int h1 = ((qh >> sh2) & 0x01010101u) << 4;
            const unsigned int w0 = (qw & 0x0F0F0F0Fu) | h0;
            const unsigned int w1 = ((qw >> 4) & 0x0F0F0F0Fu) | h1;
            const int l = wi * 4;
            const int y0 = *reinterpret_cast<const int *>(ab.qs + j + l);
            const int y1 = *reinterpret_cast<const int *>(ab.qs + j + 32 + l);
            a0 = sdot4_dev(static_cast<int>(w0), y0, a0);
            a1 = sdot4_dev(static_cast<int>(w1), y1, a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) out_ptrs[slab][row] = acc;
}

__global__ void gemv_q5_K_wave32_kernel(GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 8 + warp;
    if (slab >= nslab || row >= rows) return;
    const int lane = wlane & 3;
    const int grp = wlane >> 2;
    const auto * base = static_cast<const kata::block_q5_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;
    for (int bb = grp; bb < nb; bb += 8) {
        const kata::block_q5_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
        const unsigned int * qw0 = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw1 = reinterpret_cast<const unsigned int *>(&v1);
        const unsigned int * qhw = reinterpret_cast<const unsigned int *>(blk.qh);
        const int j = 64 * lane;
        const int sh1 = 2 * lane, sh2 = sh1 + 1;
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const unsigned int qw = wi < 4 ? qw0[wi] : qw1[wi - 4];
            const unsigned int qh = qhw[wi];
            const unsigned int h0 = ((qh >> sh1) & 0x01010101u) << 4;
            const unsigned int h1 = ((qh >> sh2) & 0x01010101u) << 4;
            const unsigned int w0 = (qw & 0x0F0F0F0Fu) | h0;
            const unsigned int w1 = ((qw >> 4) & 0x0F0F0F0Fu) | h1;
            const int l = wi * 4;
            const int y0 = *reinterpret_cast<const int *>(ab.qs + j + l);
            const int y1 = *reinterpret_cast<const int *>(ab.qs + j + 32 + l);
            a0 = sdot4_dev(static_cast<int>(w0), y0, a0);
            a1 = sdot4_dev(static_cast<int>(w1), y1, a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) batch.out[slab][row] = acc;
}

__global__ void gemv_q5_K_ptrs_kernel(GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q5_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q5_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
        const unsigned int * qw0 = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw1 = reinterpret_cast<const unsigned int *>(&v1);
        const unsigned int * qhw = reinterpret_cast<const unsigned int *>(blk.qh);
        const int j = 64 * lane;
        const int sh1 = 2 * lane, sh2 = sh1 + 1;
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const unsigned int qw = wi < 4 ? qw0[wi] : qw1[wi - 4];
            const unsigned int qh = qhw[wi];
            const unsigned int h0 = ((qh >> sh1) & 0x01010101u) << 4;
            const unsigned int h1 = ((qh >> sh2) & 0x01010101u) << 4;
            const unsigned int w0 = (qw & 0x0F0F0F0Fu) | h0;
            const unsigned int w1 = ((qw >> 4) & 0x0F0F0F0Fu) | h1;
            const int l = wi * 4;
            const int y0 = *reinterpret_cast<const int *>(ab.qs + j + l);
            const int y1 = *reinterpret_cast<const int *>(ab.qs + j + 32 + l);
            a0 = sdot4_dev(static_cast<int>(w0), y0, a0);
            a1 = sdot4_dev(static_cast<int>(w1), y1, a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) batch.out[slab][row] = acc;
}

__device__ __forceinline__ float iq4_xs_block_dot_q8(const kata::block_iq4_xs & blk,
                                                     const kata::block_q8_K & ab,
                                                     int lane) {
    const float d = f16_dev(blk.d) * ab.d;
    float acc = 0.0f;
    constexpr const int8_t * kv = kata::kvalues_iq4nl;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int ib32 = lane * 2 + s;
        const int ls = ((blk.scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F) |
                       (((blk.scales_h >> (2 * ib32)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t * qp = blk.qs + 16 * ib32;
        const int8_t * q8 = ab.qs + 32 * ib32;
        uint64_t qlo, qhi;
        __builtin_memcpy(&qlo, qp, 8);
        __builtin_memcpy(&qhi, qp + 8, 8);
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint64_t word = (wi < 2) ? (qlo >> (8 * (wi * 4)))
                                           : (qhi >> (8 * ((wi - 2) * 4)));
            const uint8_t b0 = static_cast<uint8_t>(word);
            const uint8_t b1 = static_cast<uint8_t>(word >> 8);
            const uint8_t b2 = static_cast<uint8_t>(word >> 16);
            const uint8_t b3 = static_cast<uint8_t>(word >> 24);
            const unsigned int w0 =
                static_cast<uint8_t>(kv[b0 & 0x0F]) |
                (static_cast<unsigned int>(static_cast<uint8_t>(kv[b1 & 0x0F])) << 8) |
                (static_cast<unsigned int>(static_cast<uint8_t>(kv[b2 & 0x0F])) << 16) |
                (static_cast<unsigned int>(static_cast<uint8_t>(kv[b3 & 0x0F])) << 24);
            const unsigned int w1 =
                static_cast<uint8_t>(kv[b0 >> 4]) |
                (static_cast<unsigned int>(static_cast<uint8_t>(kv[b1 >> 4])) << 8) |
                (static_cast<unsigned int>(static_cast<uint8_t>(kv[b2 >> 4])) << 16) |
                (static_cast<unsigned int>(static_cast<uint8_t>(kv[b3 >> 4])) << 24);
            const int l = wi * 4;
            const int y0 = *reinterpret_cast<const int *>(q8 + l);
            const int y1 = *reinterpret_cast<const int *>(q8 + 16 + l);
            a0 = sdot4_ss_dev(static_cast<int>(w0), y0, a0);
            a1 = sdot4_ss_dev(static_cast<int>(w1), y1, a1);
        }
        acc += dl * static_cast<float>(a0 + a1);
    }
    return acc;
}

__global__ void gemv_iq4_xs_dev_ptrs_kernel(const void * const * w_ptrs,
                                            const void * const * x_ptrs,
                                            float * const * out_ptrs,
                                            int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    if (!w_ptrs[slab]) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_iq4_xs *>(w_ptrs[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        acc += iq4_xs_block_dot_q8(base[static_cast<size_t>(row) * nb + bb], x[bb], lane);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) out_ptrs[slab][row] = acc;
}

__global__ void gemv_iq4_xs_wave32_kernel(GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 8 + warp;
    if (slab >= nslab || row >= rows) return;
    const int lane = wlane & 3;
    const int grp = wlane >> 2;
    const auto * base = static_cast<const kata::block_iq4_xs *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;
    for (int bb = grp; bb < nb; bb += 8)
        acc += iq4_xs_block_dot_q8(base[static_cast<size_t>(row) * nb + bb], x[bb], lane);
    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) batch.out[slab][row] = acc;
}

__global__ void gemv_iq4_xs_ptrs_kernel(GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_iq4_xs *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        acc += iq4_xs_block_dot_q8(base[static_cast<size_t>(row) * nb + bb], x[bb], lane);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) batch.out[slab][row] = acc;
}

__global__ void gemv_q4_K_dev_ptrs_kernel(const void * const * w_ptrs,
                                          const void * const * x_ptrs,
                                          float * const * out_ptrs,
                                          int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;
    if (!w_ptrs[slab]) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(w_ptrs[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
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
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        const int * p0a = reinterpret_cast<const int *>(ab.qs + j);
        const int * p0b = reinterpret_cast<const int *>(ab.qs + j + 16);
        const int * p1a = reinterpret_cast<const int *>(ab.qs + j + 32);
        const int * p1b = reinterpret_cast<const int *>(ab.qs + j + 48);
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            a0 = sdot4_dev(static_cast<int>(qw[wi] & 0x0F0F0F0Fu), p0a[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw[wi] >> 4) & 0x0F0F0F0Fu), p1a[wi], a1);
            a0 = sdot4_dev(static_cast<int>(qw2[wi] & 0x0F0F0F0Fu), p0b[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw2[wi] >> 4) & 0x0F0F0F0Fu), p1b[wi], a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) out_ptrs[slab][row] = acc;
}

__global__ void gemv_q6_K_dev_ptrs_kernel(const void * const * w_ptrs,
                                          const void * const * x_ptrs,
                                          float * const * out_ptrs,
                                          int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int lane = wlane & 7;
    const int sb_grp = wlane >> 3;

    const int blocks_per_slab = (rows + 7) >> 3;
    const int slab = blockIdx.x / blocks_per_slab;
    const int row = ((blockIdx.x % blocks_per_slab) << 3) + warp;
    if (slab >= nslab || row >= rows) return;
    if (!w_ptrs[slab]) return;

    const auto * __restrict__ base = static_cast<const kata::block_q6_K *>(w_ptrs[slab]);
    const auto * __restrict__ x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    float * __restrict__ out = out_ptrs[slab];

    float acc = 0.0f;
    const kata::block_q6_K * w_row = base + static_cast<size_t>(row) * nb;
    for (int bb = sb_grp; bb < nb; bb += 4) {
        const kata::block_q6_K & blk = w_row[bb];
        const kata::block_q8_K & ab = x[bb];
        acc += (f16_dev(blk.d) * ab.d) * q6_K_block_dot(blk, ab, lane);
    }

    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) out[row] = acc;
}

__global__ void gemv_gpu_q4_K_dev_ptrs_kernel(const void * const * w_ptrs,
                                              const void * const * x_ptrs,
                                              float * const * out_ptrs,
                                              int rows, int nb, int nslab) {
    const int rpb = nb <= 64 ? (64 / nb) : 1;
    const int nb_row_blocks = (rows + rpb - 1) / rpb;
    const int slab = blockIdx.x / nb_row_blocks;
    const int grid_row = (blockIdx.x % nb_row_blocks) * rpb;
    if (slab >= nslab || grid_row >= rows) return;
    if (!w_ptrs[slab]) return;

    const int lane = threadIdx.x & 3;
    const int group = threadIdx.x >> 2;
    const int r = group / nb;
    const int b = group % nb;
    float acc = 0.0f;

    if (r < rpb && grid_row + r < rows) {
        const int row = grid_row + r;
        const auto * base = static_cast<const kata::GpuQ4KBlock *>(w_ptrs[slab]);
        const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
        for (int bb = b; bb < nb; bb += (nb <= 64 ? nb : 64)) {
            const kata::GpuQ4KBlock & blk = base[static_cast<size_t>(row) * nb + bb];
            const kata::block_q8_K & ab = x[bb];
            const float fs0 = f16_dev(blk.fs[2 * lane + 0]) * ab.d;
            const float fs1 = f16_dev(blk.fs[2 * lane + 1]) * ab.d;
            const float fm0 = f16_dev(blk.fm[2 * lane + 0]) * ab.d;
            const float fm1 = f16_dev(blk.fm[2 * lane + 1]) * ab.d;
            const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
            const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
            const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
            const int j = 64 * lane;
            int acc0 = 0, acc1 = 0;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const unsigned int w0 = qw[wi], w1 = qw2[wi];
                const int y0a = *reinterpret_cast<const int *>(ab.qs + j + 4 * wi);
                const int y1a = *reinterpret_cast<const int *>(ab.qs + j + 32 + 4 * wi);
                const int y0b = *reinterpret_cast<const int *>(ab.qs + j + 16 + 4 * wi);
                const int y1b = *reinterpret_cast<const int *>(ab.qs + j + 48 + 4 * wi);
                acc0 = sdot4_dev(static_cast<int>(w0 & 0x0F0F0F0Fu), y0a, acc0);
                acc1 = sdot4_dev(static_cast<int>((w0 >> 4) & 0x0F0F0F0Fu), y1a, acc1);
                acc0 = sdot4_dev(static_cast<int>(w1 & 0x0F0F0F0Fu), y0b, acc0);
                acc1 = sdot4_dev(static_cast<int>((w1 >> 4) & 0x0F0F0F0Fu), y1b, acc1);
            }
            const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
            const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
            acc += fs0 * static_cast<float>(acc0) - fm0 * static_cast<float>(sy0);
            acc += fs1 * static_cast<float>(acc1) - fm1 * static_cast<float>(sy1);
        }
    }

    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    __shared__ float gsum[64];
    if (lane == 0) gsum[group] = acc;
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(rpb) && grid_row + static_cast<int>(threadIdx.x) < rows) {
        float s = 0.0f;
        const int limit = nb < 64 ? nb : 64;
        for (int i = 0; i < limit; ++i) s += gsum[threadIdx.x * nb + i];
        out_ptrs[slab][grid_row + threadIdx.x] = s;
    }
}

__global__ void gemv_gpu_q6_K_dev_ptrs_kernel(const void * const * w_ptrs,
                                              const void * const * x_ptrs,
                                              float * const * out_ptrs,
                                              int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int lane = wlane & 7;
    const int sb_grp = wlane >> 3;

    const int blocks_per_slab = (rows + 7) >> 3;
    const int slab = blockIdx.x / blocks_per_slab;
    const int row = ((blockIdx.x % blocks_per_slab) << 3) + warp;
    if (slab >= nslab || row >= rows) return;
    if (!w_ptrs[slab]) return;

    const auto * __restrict__ base = static_cast<const kata::GpuQ6KBlock *>(w_ptrs[slab]);
    const auto * __restrict__ x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    float * __restrict__ out = out_ptrs[slab];

    float acc = 0.0f;
    const kata::GpuQ6KBlock * w_row = base + static_cast<size_t>(row) * nb;
    for (int bb = sb_grp; bb < nb; bb += 4) {
        const kata::GpuQ6KBlock & blk = w_row[bb];
        const kata::block_q8_K & ab = x[bb];
        const int sb0 = 2 * lane;
        const int sb1 = 2 * lane + 1;
        const uint4 wv0 = *reinterpret_cast<const uint4 *>(blk.qs + 16 * sb0);
        const uint4 wv1 = *reinterpret_cast<const uint4 *>(blk.qs + 16 * sb1);
        const uint4 xv0 = *reinterpret_cast<const uint4 *>(ab.qs + 16 * sb0);
        const uint4 xv1 = *reinterpret_cast<const uint4 *>(ab.qs + 16 * sb1);
        const int * wi0 = reinterpret_cast<const int *>(&wv0);
        const int * wi1 = reinterpret_cast<const int *>(&wv1);
        const int * xi0 = reinterpret_cast<const int *>(&xv0);
        const int * xi1 = reinterpret_cast<const int *>(&xv1);
        int dot0 = 0, dot1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot0 = sdot4_dev(wi0[k], xi0[k], dot0);
            dot1 = sdot4_dev(wi1[k], xi1[k], dot1);
        }
        acc += (f16_dev(blk.fs[sb0]) * ab.d) * static_cast<float>(dot0)
             + (f16_dev(blk.fs[sb1]) * ab.d) * static_cast<float>(dot1);
    }

    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) out[row] = acc;
}

__global__ void gemv_gpu_q4_K_ptrs_kernel(GemvPtrBatch16 batch,
                                          int rows, int nb, int nslab) {
    const int rpb = nb <= 64 ? (64 / nb) : 1;
    const int nb_row_blocks = (rows + rpb - 1) / rpb;
    const int slab = blockIdx.x / nb_row_blocks;
    const int grid_row = (blockIdx.x % nb_row_blocks) * rpb;
    if (slab >= nslab || grid_row >= rows) return;
    if (!batch.w[slab]) return;

    const int lane = threadIdx.x & 3;
    const int group = threadIdx.x >> 2;
    const int r = group / nb;
    const int b = group % nb;
    float acc = 0.0f;

    if (r < rpb && grid_row + r < rows) {
        const int row = grid_row + r;
        const auto * base = static_cast<const kata::GpuQ4KBlock *>(batch.w[slab]);
        const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
        for (int bb = b; bb < nb; bb += (nb <= 64 ? nb : 64)) {
            const kata::GpuQ4KBlock & blk = base[static_cast<size_t>(row) * nb + bb];
            const kata::block_q8_K & ab = x[bb];
            const float fs0 = f16_dev(blk.fs[2 * lane + 0]) * ab.d;
            const float fs1 = f16_dev(blk.fs[2 * lane + 1]) * ab.d;
            const float fm0 = f16_dev(blk.fm[2 * lane + 0]) * ab.d;
            const float fm1 = f16_dev(blk.fm[2 * lane + 1]) * ab.d;
            const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
            const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
            const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
            const int j = 64 * lane;
            int acc0 = 0, acc1 = 0;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const unsigned int w0 = qw[wi], w1 = qw2[wi];
                const int y0a = *reinterpret_cast<const int *>(ab.qs + j + 4 * wi);
                const int y1a = *reinterpret_cast<const int *>(ab.qs + j + 32 + 4 * wi);
                const int y0b = *reinterpret_cast<const int *>(ab.qs + j + 16 + 4 * wi);
                const int y1b = *reinterpret_cast<const int *>(ab.qs + j + 48 + 4 * wi);
                acc0 = sdot4_dev(static_cast<int>(w0 & 0x0F0F0F0Fu), y0a, acc0);
                acc1 = sdot4_dev(static_cast<int>((w0 >> 4) & 0x0F0F0F0Fu), y1a, acc1);
                acc0 = sdot4_dev(static_cast<int>(w1 & 0x0F0F0F0Fu), y0b, acc0);
                acc1 = sdot4_dev(static_cast<int>((w1 >> 4) & 0x0F0F0F0Fu), y1b, acc1);
            }
            const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
            const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
            acc += fs0 * static_cast<float>(acc0) - fm0 * static_cast<float>(sy0);
            acc += fs1 * static_cast<float>(acc1) - fm1 * static_cast<float>(sy1);
        }
    }

    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    __shared__ float gsum[64];
    if (lane == 0) gsum[group] = acc;
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(rpb) && grid_row + static_cast<int>(threadIdx.x) < rows) {
        float s = 0.0f;
        const int limit = nb < 64 ? nb : 64;
        for (int i = 0; i < limit; ++i) s += gsum[threadIdx.x * nb + i];
        batch.out[slab][grid_row + threadIdx.x] = s;
    }
}

__global__ void gemv_gpu_q6_K_ptrs_kernel(GemvPtrBatch16 batch,
                                          int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int lane = wlane & 7;
    const int sb_grp = wlane >> 3;

    const int blocks_per_slab = (rows + 7) >> 3;
    const int slab = blockIdx.x / blocks_per_slab;
    const int row = ((blockIdx.x % blocks_per_slab) << 3) + warp;
    if (slab >= nslab || row >= rows) return;

    const auto * __restrict__ base = static_cast<const kata::GpuQ6KBlock *>(batch.w[slab]);
    const auto * __restrict__ x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float * __restrict__ out = batch.out[slab];

    float acc = 0.0f;
    const kata::GpuQ6KBlock * w_row = base + static_cast<size_t>(row) * nb;
    for (int bb = sb_grp; bb < nb; bb += 4) {
        const kata::GpuQ6KBlock & blk = w_row[bb];
        const kata::block_q8_K & ab = x[bb];
        const int sb0 = 2 * lane;
        const int sb1 = 2 * lane + 1;
        const uint4 wv0 = *reinterpret_cast<const uint4 *>(blk.qs + 16 * sb0);
        const uint4 wv1 = *reinterpret_cast<const uint4 *>(blk.qs + 16 * sb1);
        const uint4 xv0 = *reinterpret_cast<const uint4 *>(ab.qs + 16 * sb0);
        const uint4 xv1 = *reinterpret_cast<const uint4 *>(ab.qs + 16 * sb1);
        const int * wi0 = reinterpret_cast<const int *>(&wv0);
        const int * wi1 = reinterpret_cast<const int *>(&wv1);
        const int * xi0 = reinterpret_cast<const int *>(&xv0);
        const int * xi1 = reinterpret_cast<const int *>(&xv1);
        int dot0 = 0, dot1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot0 = sdot4_dev(wi0[k], xi0[k], dot0);
            dot1 = sdot4_dev(wi1[k], xi1[k], dot1);
        }
        acc += (f16_dev(blk.fs[sb0]) * ab.d) * static_cast<float>(dot0)
             + (f16_dev(blk.fs[sb1]) * ab.d) * static_cast<float>(dot1);
    }

    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) out[row] = acc;
}

__global__ void moe_weighted_sum_dev_kernel(const MoeDeviceScratch * sc,
                                            size_t count, size_t cols,
                                            float * __restrict__ dst) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        if (sc->weights[i] != 0.0f)
            acc += sc->weights[i] * sc->out_d[i][c];
    }
    dst[c] = acc;
}

// P1: zero-barrier 8-thread/row ilp4 q4_K x q8_K GEMV (EXP-002/031).
// 32 rows per 256-thread block, uint4 weight loads, aligned dword activation
// loads and a 3-step shuffle reduction — no LDS and no __syncthreads().
__global__ void gemv_q4_K_wave32_kernel(GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 8 + warp;
    if (slab >= nslab || row >= rows) return;
    const int lane = wlane & 3;
    const int grp = wlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;
    for (int bb = grp; bb < nb; bb += 8) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d, dmin = f16_dev(blk.dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
        const int j = 64 * lane;
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        const int * p0a = reinterpret_cast<const int *>(ab.qs + j);
        const int * p0b = reinterpret_cast<const int *>(ab.qs + j + 16);
        const int * p1a = reinterpret_cast<const int *>(ab.qs + j + 32);
        const int * p1b = reinterpret_cast<const int *>(ab.qs + j + 48);
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            a0 = sdot4_dev(static_cast<int>(qw[wi] & 0x0F0F0F0Fu), p0a[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw[wi] >> 4) & 0x0F0F0F0Fu), p1a[wi], a1);
            a0 = sdot4_dev(static_cast<int>(qw2[wi] & 0x0F0F0F0Fu), p0b[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw2[wi] >> 4) & 0x0F0F0F0Fu), p1b[wi], a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) batch.out[slab][row] = acc;
}

__global__ void gemv_q4_K_ptrs_kernel(GemvPtrBatch16 batch,
                                      int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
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
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        const int * p0a = reinterpret_cast<const int *>(ab.qs + j);
        const int * p0b = reinterpret_cast<const int *>(ab.qs + j + 16);
        const int * p1a = reinterpret_cast<const int *>(ab.qs + j + 32);
        const int * p1b = reinterpret_cast<const int *>(ab.qs + j + 48);
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            a0 = sdot4_dev(static_cast<int>(qw[wi] & 0x0F0F0F0Fu), p0a[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw[wi] >> 4) & 0x0F0F0F0Fu), p1a[wi], a1);
            a0 = sdot4_dev(static_cast<int>(qw2[wi] & 0x0F0F0F0Fu), p0b[wi], a0);
            a1 = sdot4_dev(static_cast<int>((qw2[wi] >> 4) & 0x0F0F0F0Fu), p1b[wi], a1);
        }
        const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
        const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
        acc += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
        acc += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
    }
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (qlane == 0) batch.out[slab][row] = acc;
}

// Zero-barrier wave32 q6_K GEMV kernel (EXP-0097): 1 wave32 (32 threads) per row,
// 8 rows per 256-thread block, pure shuffle reduction without __syncthreads().
__global__ void gemv_q6_K_ptrs_kernel(GemvPtrBatch16 batch,
                                      int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;     // 0..7
    const int wlane = threadIdx.x & 31;    // 0..31
    const int lane = wlane & 7;            // 0..7
    const int sb_grp = wlane >> 3;         // 0..3

    const int blocks_per_slab = (rows + 7) >> 3;
    const int slab = blockIdx.x / blocks_per_slab;
    const int row = ((blockIdx.x % blocks_per_slab) << 3) + warp;
    if (slab >= nslab || row >= rows) return;

    const auto * __restrict__ base = static_cast<const kata::block_q6_K *>(batch.w[slab]);
    const auto * __restrict__ x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float * __restrict__ out = batch.out[slab];

    float acc = 0.0f;
    const kata::block_q6_K * w_row = base + static_cast<size_t>(row) * nb;
    for (int bb = sb_grp; bb < nb; bb += 4) {
        const kata::block_q6_K & blk = w_row[bb];
        const kata::block_q8_K & ab = x[bb];
        acc += (f16_dev(blk.d) * ab.d) * q6_K_block_dot(blk, ab, lane);
    }

    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) out[row] = acc;
}

template <int T>
__global__ void gemv_q4_K_wave32_multi_kernel(const void * w_void, const void * x_void,
                                              float * __restrict__ out, int rows, int nb) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int lane = wlane & 3;
    const int grp = wlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(w_void);
    const auto * x = static_cast<const kata::block_q8_K *>(x_void);
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int bb = grp; bb < nb; bb += 8) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const float dbase = f16_dev(blk.d), dminbase = f16_dev(blk.dmin);
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
        const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
        unsigned int w00[4], w01[4], w10[4], w11[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            w00[wi] = qw[wi] & 0x0F0F0F0Fu;
            w01[wi] = (qw[wi] >> 4) & 0x0F0F0F0Fu;
            w10[wi] = qw2[wi] & 0x0F0F0F0Fu;
            w11[wi] = (qw2[wi] >> 4) & 0x0F0F0F0Fu;
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const kata::block_q8_K & ab = x[static_cast<size_t>(t) * nb + bb];
            const float d = dbase * ab.d, dmin = dminbase * ab.d;
            const int j = 64 * lane;
            const int * p0a = reinterpret_cast<const int *>(ab.qs + j);
            const int * p0b = reinterpret_cast<const int *>(ab.qs + j + 16);
            const int * p1a = reinterpret_cast<const int *>(ab.qs + j + 32);
            const int * p1b = reinterpret_cast<const int *>(ab.qs + j + 48);
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                a0 = sdot4_dev(static_cast<int>(w00[wi]), p0a[wi], a0);
                a1 = sdot4_dev(static_cast<int>(w01[wi]), p1a[wi], a1);
                a0 = sdot4_dev(static_cast<int>(w10[wi]), p0b[wi], a0);
                a1 = sdot4_dev(static_cast<int>(w11[wi]), p1b[wi], a1);
            }
            const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
            const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
            acc[t] += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
            acc[t] += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 16);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 8);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 4);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 2);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 1);
        if (wlane == 0) out[static_cast<size_t>(t) * rows + row] = acc[t];
    }
}

template <int T>
__global__ void gemv_q5_K_wave32_multi_kernel(const void * w_void, const void * x_void,
                                              float * __restrict__ out, int rows, int nb) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int lane = wlane & 3;
    const int grp = wlane >> 2;
    const auto * base = static_cast<const kata::block_q5_K *>(w_void);
    const auto * x = static_cast<const kata::block_q8_K *>(x_void);
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int bb = grp; bb < nb; bb += 8) {
        const kata::block_q5_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const float dbase = f16_dev(blk.d), dminbase = f16_dev(blk.dmin);
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
        scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
        const uint8_t * qs = blk.qs + 32 * lane;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * lane));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * lane + 1));
        unsigned int w0[8], w1[8];
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const int l = wi * 4;
            unsigned int lo_w = 0, hi_w = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t qb = qs[l + k];
                const uint8_t hb = blk.qh[l + k];
                const unsigned int lo = (qb & 0x0Fu) | ((hb & u1) ? 16u : 0u);
                const unsigned int hi = (qb >> 4) | ((hb & u2) ? 16u : 0u);
                lo_w |= lo << (8 * k);
                hi_w |= hi << (8 * k);
            }
            w0[wi] = lo_w;
            w1[wi] = hi_w;
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const kata::block_q8_K & ab = x[static_cast<size_t>(t) * nb + bb];
            const float d = dbase * ab.d, dmin = dminbase * ab.d;
            const int j = 64 * lane;
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const int l = wi * 4;
                const int y0 = *reinterpret_cast<const int *>(ab.qs + j + l);
                const int y1 = *reinterpret_cast<const int *>(ab.qs + j + 32 + l);
                a0 = sdot4_dev(static_cast<int>(w0[wi]), y0, a0);
                a1 = sdot4_dev(static_cast<int>(w1[wi]), y1, a1);
            }
            const int sy0 = static_cast<int>(ab.bsums[4 * lane + 0]) + static_cast<int>(ab.bsums[4 * lane + 1]);
            const int sy1 = static_cast<int>(ab.bsums[4 * lane + 2]) + static_cast<int>(ab.bsums[4 * lane + 3]);
            acc[t] += d * static_cast<float>(sc0) * static_cast<float>(a0) - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
            acc[t] += d * static_cast<float>(sc1) * static_cast<float>(a1) - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 16);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 8);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 4);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 2);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 1);
        if (wlane == 0) out[static_cast<size_t>(t) * rows + row] = acc[t];
    }
}

template <int T>
__global__ void gemv_iq4_xs_wave32_multi_kernel(const void * w_void, const void * x_void,
                                                float * __restrict__ out, int rows, int nb) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int lane = wlane & 3;
    const int grp = wlane >> 2;
    const auto * base = static_cast<const kata::block_iq4_xs *>(w_void);
    const auto * x = static_cast<const kata::block_q8_K *>(x_void);
    constexpr const int8_t * kv = kata::kvalues_iq4nl;
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int bb = grp; bb < nb; bb += 8) {
        const kata::block_iq4_xs & blk = base[static_cast<size_t>(row) * nb + bb];
        const float dbase = f16_dev(blk.d);
        int ls_arr[2];
        unsigned int ww0[2][4], ww1[2][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int ib32 = lane * 2 + s;
            ls_arr[s] = ((blk.scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F) |
                        (((blk.scales_h >> (2 * ib32)) & 3) << 4);
            const uint8_t * qp = blk.qs + 16 * ib32;
            uint64_t qlo, qhi;
            __builtin_memcpy(&qlo, qp, 8);
            __builtin_memcpy(&qhi, qp + 8, 8);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint64_t word = (wi < 2) ? (qlo >> (8 * (wi * 4)))
                                               : (qhi >> (8 * ((wi - 2) * 4)));
                const uint8_t b0 = static_cast<uint8_t>(word);
                const uint8_t b1 = static_cast<uint8_t>(word >> 8);
                const uint8_t b2 = static_cast<uint8_t>(word >> 16);
                const uint8_t b3 = static_cast<uint8_t>(word >> 24);
                ww0[s][wi] =
                    static_cast<uint8_t>(kv[b0 & 0x0F]) |
                    (static_cast<unsigned int>(static_cast<uint8_t>(kv[b1 & 0x0F])) << 8) |
                    (static_cast<unsigned int>(static_cast<uint8_t>(kv[b2 & 0x0F])) << 16) |
                    (static_cast<unsigned int>(static_cast<uint8_t>(kv[b3 & 0x0F])) << 24);
                ww1[s][wi] =
                    static_cast<uint8_t>(kv[b0 >> 4]) |
                    (static_cast<unsigned int>(static_cast<uint8_t>(kv[b1 >> 4])) << 8) |
                    (static_cast<unsigned int>(static_cast<uint8_t>(kv[b2 >> 4])) << 16) |
                    (static_cast<unsigned int>(static_cast<uint8_t>(kv[b3 >> 4])) << 24);
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const kata::block_q8_K & ab = x[static_cast<size_t>(t) * nb + bb];
            const float d = dbase * ab.d;
            float blk_sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int ib32 = lane * 2 + s;
                const float dl = d * static_cast<float>(ls_arr[s] - 32);
                const int8_t * q8 = ab.qs + 32 * ib32;
                int a0 = 0, a1 = 0;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int l = wi * 4;
                    const int y0 = *reinterpret_cast<const int *>(q8 + l);
                    const int y1 = *reinterpret_cast<const int *>(q8 + 16 + l);
                    a0 = sdot4_ss_dev(static_cast<int>(ww0[s][wi]), y0, a0);
                    a1 = sdot4_ss_dev(static_cast<int>(ww1[s][wi]), y1, a1);
                }
                blk_sum += dl * static_cast<float>(a0 + a1);
            }
            acc[t] += blk_sum;
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 16);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 8);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 4);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 2);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 1);
        if (wlane == 0) out[static_cast<size_t>(t) * rows + row] = acc[t];
    }
}

template <int T>
__global__ void gemv_q6_K_wave32_multi_kernel(const void * w_void, const void * x_void,
                                              float * __restrict__ out, int rows, int nb) {
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int lane = wlane & 7;
    const int sb_grp = wlane >> 3;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const auto * base = static_cast<const kata::block_q6_K *>(w_void);
    const auto * x = static_cast<const kata::block_q8_K *>(x_void);
    const int is = lane >> 2;
    const int l0 = lane * 4;
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int bb = sb_grp; bb < nb; bb += 4) {
        const kata::block_q6_K & blk = base[static_cast<size_t>(row) * nb + bb];
        float bsum[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) bsum[t] = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned char * ql = blk.ql + half * 64;
            const unsigned char * qh = blk.qh + half * 32;
            unsigned int ql0, ql1, qh0;
            __builtin_memcpy(&ql0, ql + l0, 4);
            __builtin_memcpy(&ql1, ql + l0 + 32, 4);
            __builtin_memcpy(&qh0, qh + l0, 4);
            const unsigned int w0 = q6_pack4_dev(ql0, qh0, 0);
            const unsigned int w1 = q6_pack4_dev(ql1, qh0, 2);
            const unsigned int w2 = q6_pack4_dev(ql0 >> 4, qh0, 4);
            const unsigned int w3 = q6_pack4_dev(ql1 >> 4, qh0, 6);
            const signed char * sc = blk.scales + half * 8;
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const kata::block_q8_K & ab = x[static_cast<size_t>(t) * nb + bb];
                const signed char * q8 = ab.qs + half * 128;
                unsigned int q8_0, q8_1, q8_2, q8_3;
                __builtin_memcpy(&q8_0, q8 + l0 + 0, 4);
                __builtin_memcpy(&q8_1, q8 + l0 + 32, 4);
                __builtin_memcpy(&q8_2, q8 + l0 + 64, 4);
                __builtin_memcpy(&q8_3, q8 + l0 + 96, 4);
                int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                a0 = sdot4_ss_dev(static_cast<int>(w0), static_cast<int>(q8_0), a0);
                a1 = sdot4_ss_dev(static_cast<int>(w1), static_cast<int>(q8_1), a1);
                a2 = sdot4_ss_dev(static_cast<int>(w2), static_cast<int>(q8_2), a2);
                a3 = sdot4_ss_dev(static_cast<int>(w3), static_cast<int>(q8_3), a3);
                bsum[t] += static_cast<float>(sc[is + 0]) * static_cast<float>(a0)
                         + static_cast<float>(sc[is + 2]) * static_cast<float>(a1)
                         + static_cast<float>(sc[is + 4]) * static_cast<float>(a2)
                         + static_cast<float>(sc[is + 6]) * static_cast<float>(a3);
            }
        }
        const float dbase = f16_dev(blk.d);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const kata::block_q8_K & ab = x[static_cast<size_t>(t) * nb + bb];
            acc[t] += (dbase * ab.d) * bsum[t];
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 16);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 8);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 4);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 2);
        acc[t] += __shfl_down_sync(0xffffffffull, acc[t], 1);
        if (wlane == 0) out[static_cast<size_t>(t) * rows + row] = acc[t];
    }
}

__device__ inline float q8_dot8_x(uint32_t q0, uint32_t q1, const float4 x0, const float4 x1);

template <int T>
__global__ void hc_down_silu_q8_0_multi_kernel(size_t n_silu, size_t nb,
                                               float * __restrict__ out,
                                               const kata::block_q8_0 * __restrict__ w,
                                               const float * __restrict__ x, float scale,
                                               size_t cols, size_t n_down) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_waves = static_cast<int>(blockDim.x >> 5);
    const size_t row = blockIdx.x;
    const kata::block_q8_0 * wr = w + row * nb;
    const int blk_off = wave * 8 + (lane >> 2);
    const int sub = (lane & 3) * 8;
    const size_t stride = static_cast<size_t>(n_waves) * 8;
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (size_t b = blk_off; b < nb; b += stride) {
        const kata::block_q8_0 & blk = wr[b];
        const float d = f16_dev(blk.d);
        uint32_t q0, q1;
        __builtin_memcpy(&q0, blk.qs + sub, 4);
        __builtin_memcpy(&q1, blk.qs + sub + 4, 4);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xp = x + static_cast<size_t>(t) * cols + b * 32 + sub;
            const float4 x0 = *reinterpret_cast<const float4 *>(xp);
            const float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
            acc[t] += d * q8_dot8_x(q0, q1, x0, x1);
        }
    }
    __shared__ float ws[8 * 12];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xffffffffull, acc[t], off, 32);
        if (lane == 0) ws[wave * 12 + t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float tot = 0.0f;
            for (int i = 0; i < n_waves; ++i) tot += ws[i * 12 + t];
            if (row < n_silu) {
                const float v = tot * scale;
                tot = v / (1.0f + expf(-v));
            }
            out[static_cast<size_t>(t) * n_down + row] = tot;
        }
    }
}

template <int T>
__global__ void hc_up_gate_mix_q8_0_multi_kernel(size_t n_embd, size_t n_streams, size_t nb,
                                                 float * __restrict__ out,
                                                 const kata::block_q8_0 * __restrict__ w,
                                                 const float * __restrict__ lo,
                                                 const float * __restrict__ xn,
                                                 float scale, size_t lo_stride) {
    const int lane = threadIdx.x & 31;
    const size_t d = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (d >= n_embd) return;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    const bool nb8 = (nb == 8);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    for (size_t h = 0; h < n_streams; ++h) {
        const kata::block_q8_0 * wr = w + (h * n_embd + d) * nb;
        float acc[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        if (nb8) {
            uint32_t q0, q1;
            __builtin_memcpy(&q0, wr[blk_off].qs + sub, 4);
            __builtin_memcpy(&q1, wr[blk_off].qs + sub + 4, 4);
            const float d0 = f16_dev(wr[blk_off].d);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float * xp = lo + static_cast<size_t>(t) * lo_stride + lane * 8;
                const float4 x0 = *reinterpret_cast<const float4 *>(xp);
                const float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
                acc[t] = d0 * q8_dot8_x(q0, q1, x0, x1);
            }
        } else {
            for (size_t b = blk_off; b < nb; b += 8) {
                const kata::block_q8_0 & blk = wr[b];
                const float d = f16_dev(blk.d);
                uint32_t q0, q1;
                __builtin_memcpy(&q0, blk.qs + sub, 4);
                __builtin_memcpy(&q1, blk.qs + sub + 4, 4);
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float * xp = lo + static_cast<size_t>(t) * lo_stride + b * 32 + sub;
                    const float4 x0 = *reinterpret_cast<const float4 *>(xp);
                    const float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
                    acc[t] += d * q8_dot8_x(q0, q1, x0, x1);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc[t] += __shfl_xor_sync(0xffffffffull, acc[t], off, 32);
            if (lane == 0) {
                const float g = xn[(static_cast<size_t>(t) * n_streams + h) * n_embd + d];
                sum[t] += g * (1.0f / (1.0f + expf(-acc[t])));
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t)
            out[static_cast<size_t>(t) * n_embd + d] = sum[t] * scale;
    }
}

template <int T>
__global__ void shexp_gate_up_silu_q8_0_multi_kernel(size_t n_ff, size_t nb,
                                                     float * __restrict__ out,
                                                     const kata::block_q8_0 * __restrict__ w,
                                                     const float * __restrict__ x, size_t cols) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t j = static_cast<size_t>(blockIdx.x) * 4 + wave;
    if (j >= n_ff) return;
    const kata::block_q8_0 * wg = w + j * nb;
    const kata::block_q8_0 * wu = w + (n_ff + j) * nb;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float g[T], u[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { g[t] = 0.0f; u[t] = 0.0f; }
    for (size_t b = blk_off; b < nb; b += 8) {
        uint32_t qg0, qg1, qu0, qu1;
        __builtin_memcpy(&qg0, wg[b].qs + sub, 4);
        __builtin_memcpy(&qg1, wg[b].qs + sub + 4, 4);
        __builtin_memcpy(&qu0, wu[b].qs + sub, 4);
        __builtin_memcpy(&qu1, wu[b].qs + sub + 4, 4);
        const float dg = f16_dev(wg[b].d), du = f16_dev(wu[b].d);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xp = x + static_cast<size_t>(t) * cols + b * 32 + sub;
            const float4 x0 = *reinterpret_cast<const float4 *>(xp);
            const float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
            g[t] += dg * q8_dot8_x(qg0, qg1, x0, x1);
            u[t] += du * q8_dot8_x(qu0, qu1, x0, x1);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g[t] += __shfl_xor_sync(0xffffffffull, g[t], off, 32);
            u[t] += __shfl_xor_sync(0xffffffffull, u[t], off, 32);
        }
        if (lane == 0)
            out[static_cast<size_t>(t) * n_ff + j] = (g[t] / (1.0f + expf(-g[t]))) * u[t];
    }
}

template <int T>
__global__ void shexp_down_add_q8_0_multi_kernel(size_t rows, size_t nb,
                                                 float * __restrict__ dst,
                                                 const kata::block_q8_0 * __restrict__ w,
                                                 const float * __restrict__ x,
                                                 const float * __restrict__ d_logit,
                                                 size_t cols) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * 8 + wave * 2;
    if (row0 >= rows) return;
    const bool two = row0 + 1 < rows;
    const kata::block_q8_0 * wr0 = w + row0 * nb;
    const kata::block_q8_0 * wr1 = wr0 + nb;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float acc0[T], acc1[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (size_t b = blk_off; b < nb; b += 8) {
        uint32_t q00, q01, q10, q11;
        __builtin_memcpy(&q00, wr0[b].qs + sub, 4);
        __builtin_memcpy(&q01, wr0[b].qs + sub + 4, 4);
        if (two) {
            __builtin_memcpy(&q10, wr1[b].qs + sub, 4);
            __builtin_memcpy(&q11, wr1[b].qs + sub + 4, 4);
        }
        const float d0 = f16_dev(wr0[b].d);
        const float d1 = two ? f16_dev(wr1[b].d) : 0.0f;
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * xp = x + static_cast<size_t>(t) * cols + b * 32 + sub;
            const float4 x0 = *reinterpret_cast<const float4 *>(xp);
            const float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
            acc0[t] += d0 * q8_dot8_x(q00, q01, x0, x1);
            if (two) acc1[t] += d1 * q8_dot8_x(q10, q11, x0, x1);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0[t] += __shfl_xor_sync(0xffffffffull, acc0[t], off, 32);
            if (two) acc1[t] += __shfl_xor_sync(0xffffffffull, acc1[t], off, 32);
        }
        if (lane == 0) {
            const float g = 1.0f / (1.0f + expf(-d_logit[t]));
            dst[static_cast<size_t>(t) * rows + row0] += g * acc0[t];
            if (two) dst[static_cast<size_t>(t) * rows + row0 + 1] += g * acc1[t];
        }
    }
}

} // namespace

void argmax_stage1(hipStream_t stream, const float * logits, size_t n,
                   float * d_bv, uint32_t * d_bi) {
    hipLaunchKernelGGL(argmax_stage1_kernel, dim3(128), dim3(256), 0, stream, logits, n, d_bv, d_bi);
}

void argmax_stage2(hipStream_t stream, const float * d_bv, const uint32_t * d_bi,
                   size_t n_blocks, uint32_t * d_token) {
    hipLaunchKernelGGL(argmax_stage2_kernel, dim3(1), dim3(32), 0, stream, d_bv, d_bi, n_blocks, d_token);
}

void rms_norm(hipStream_t stream, const float * x, const float * w, float * out,
              size_t rows, size_t cols, float eps, size_t w_stride) {
    if (rows == 0 || cols == 0) return;
    hipLaunchKernelGGL(rms_norm_kernel, dim3(static_cast<unsigned int>(rows)), dim3(256),
                       0, stream, x, w, out, cols, eps, w_stride);
}

void precompute_rope_table(hipStream_t stream, float * cos_t, float * sin_t,
                           size_t n_ctx, size_t head_dim, float theta_base) {
    const size_t half = head_dim >> 1;
    if (n_ctx == 0 || half == 0) return;
    const unsigned int threads = 256;
    const unsigned int bx = static_cast<unsigned int>((half + threads - 1) / threads);
    hipLaunchKernelGGL(precompute_rope_table_kernel,
                       dim3(bx, static_cast<unsigned int>(n_ctx)), dim3(threads),
                       0, stream, cos_t, sin_t, n_ctx, head_dim, theta_base);
}

void rope(hipStream_t stream, float * x, size_t n_heads, size_t head_dim,
          size_t pos, float theta_base, bool interleaved, const size_t * d_pos,
          const float * cos_t, const float * sin_t) {
    const size_t total = n_heads * (head_dim >> 1);
    if (total == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(rope_kernel, dim3(blocks), dim3(threads),
                       0, stream, x, n_heads, head_dim, pos, d_pos, theta_base, interleaved,
                       cos_t, sin_t);
}

void qk_rms_norm_rope_fused(hipStream_t stream, float * q, float * k,
                            const float * q_nw, const float * k_nw,
                            size_t n_q, size_t n_k, size_t head_dim,
                            size_t pos, const size_t * d_pos, float theta_base, float eps) {
    if (head_dim < 2 || (head_dim & 1u)) return;
    hipLaunchKernelGGL(qk_rms_norm_rope_fused_kernel, dim3(n_q + n_k), dim3(32),
                       0, stream, q, k, q_nw, k_nw, n_q, n_k, head_dim,
                       pos, d_pos, theta_base, eps);
}

void silu_mul(hipStream_t stream, const float * gate, const float * up,
              float * out, size_t n) {
    if (n == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    hipLaunchKernelGGL(silu_mul_kernel, dim3(blocks), dim3(threads),
                       0, stream, gate, up, out, n);
}

void vec_add(hipStream_t stream, float * dst, const float * src, size_t n) {
    if (n == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    hipLaunchKernelGGL(vec_add_kernel, dim3(blocks), dim3(threads),
                       0, stream, dst, src, n);
}

void add_broadcast_rows(hipStream_t stream, const float * src, float * dst, size_t m,
                        size_t cols, size_t n_streams) {
    if (m == 0 || cols == 0 || n_streams == 0) return;
    const size_t total = m * cols * n_streams;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(add_broadcast_rows_kernel, dim3(blocks), dim3(threads), 0, stream,
                       dst, src, total, cols, n_streams);
}

void quantize_q8_K(hipStream_t stream, const float * src, void * dst_q8_K, size_t cols) {
    const size_t nb = cols / kata::QK_K;
    if (nb == 0) return;
    hipLaunchKernelGGL(quantize_q8_K_kernel, dim3(static_cast<unsigned int>(nb)),
                       dim3(kata::QK_K), 0, stream,
                       src, static_cast<kata::block_q8_K *>(dst_q8_K), nb);
}

void rms_norm_q8_K(hipStream_t stream, const float * x, const float * w,
                   float * out_f32, void * out_q8_K, size_t cols, float eps) {
    if (cols == 0) return;
    hipLaunchKernelGGL(rms_norm_q8_K_wave32_kernel, dim3(1), dim3(kata::QK_K), 0, stream,
                       const_cast<float *>(x), nullptr, w, out_f32,
                       static_cast<kata::block_q8_K *>(out_q8_K), cols, eps);
}

void add_rms_norm_q8_K(hipStream_t stream, float * x_inout, const float * add_src, const float * w,
                       float * out_f32, void * out_q8_K, size_t cols, float eps) {
    if (cols == 0) return;
    hipLaunchKernelGGL(rms_norm_q8_K_wave32_kernel, dim3(1), dim3(kata::QK_K), 0, stream,
                       x_inout, add_src, w, out_f32,
                       static_cast<kata::block_q8_K *>(out_q8_K), cols, eps);
}

void shortconv_step(hipStream_t stream, const float * b, const float * c, const float * x,
                    float * hist, const float * kern, size_t d_conv, size_t nc, float * out) {
    if (nc == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((nc + threads - 1) / threads);
    hipLaunchKernelGGL(shortconv_step_kernel, dim3(blocks), dim3(threads),
                       0, stream, b, c, x, hist, kern, d_conv, nc, out);
}

void write_kv(hipStream_t stream, void * k_cache, void * v_cache, size_t pos, size_t n_ctx,
              size_t n_kv_heads, size_t head_dim, const float * src_k, const float * src_v,
              const size_t * d_pos, kata::KvDtype kv_dtype, void * k_scales, void * v_scales) {
    const size_t total = n_kv_heads * head_dim;
    if (total == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    if (kv_dtype == kata::KvDtype::Int8) {
        hipLaunchKernelGGL(write_kv_kernel<kata::KvDtype::Int8>, dim3(blocks), dim3(threads),
                           0, stream, k_cache, v_cache, pos, d_pos, n_ctx, n_kv_heads, head_dim,
                           src_k, src_v, k_scales, v_scales);
    } else if (kv_dtype == kata::KvDtype::Int4) {
        hipLaunchKernelGGL(write_kv_kernel<kata::KvDtype::Int4>, dim3(blocks), dim3(threads),
                           0, stream, k_cache, v_cache, pos, d_pos, n_ctx, n_kv_heads, head_dim,
                           src_k, src_v, k_scales, v_scales);
    } else if (kv_dtype == kata::KvDtype::Fp16) {
        hipLaunchKernelGGL(write_kv_kernel<kata::KvDtype::Fp16>, dim3(blocks), dim3(threads),
                           0, stream, k_cache, v_cache, pos, d_pos, n_ctx, n_kv_heads, head_dim,
                           src_k, src_v, k_scales, v_scales);
    } else {
        hipLaunchKernelGGL(write_kv_kernel<kata::KvDtype::Fp32>, dim3(blocks), dim3(threads),
                           0, stream, k_cache, v_cache, pos, d_pos, n_ctx, n_kv_heads, head_dim,
                           src_k, src_v, k_scales, v_scales);
    }
}

void attn_decode(hipStream_t stream, const float * q, const void * k_cache,
                 const void * v_cache, size_t n_kv, size_t n_ctx, size_t n_heads,
                 size_t n_kv_heads, size_t head_dim, float scale, float * out,
                 const size_t * d_pos, float * split_scratch,
                 kata::KvDtype kv_dtype, const void * k_scales, const void * v_scales) {
    if (n_heads == 0 || (n_kv == 0 && !d_pos) || head_dim == 0) return;
    if (split_scratch && head_dim <= 256) {
        // Adaptive split-k: 32 kv rows per split floor keeps the reduce short
        // on short contexts (n_kv=128 -> 4 splits, not 128). Graph capture
        // (d_pos set) cannot size the grid on device data, keep the max.
        const int n_splits = d_pos ? ATTN_SPLIT_K
            : std::min<int>(ATTN_SPLIT_K,
                            std::max<int>(1, static_cast<int>((n_kv + 31) / 32)));
        const auto launch = [&](auto dtype_tag) {
            (void)dtype_tag;
            hipLaunchKernelGGL(attn_decode_splitk_kernel<decltype(dtype_tag)::value>,
                               dim3(static_cast<unsigned int>(n_heads),
                                    static_cast<unsigned int>(n_splits)),
                               dim3(128), 0, stream, q, k_cache, v_cache, n_kv, d_pos, n_ctx,
                               n_heads, n_kv_heads, head_dim, scale, split_scratch,
                               k_scales, v_scales, n_splits);
        };
        if (kv_dtype == kata::KvDtype::Int8) {
            launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int8>{});
        } else if (kv_dtype == kata::KvDtype::Int4) {
            launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int4>{});
        } else if (kv_dtype == kata::KvDtype::Fp16) {
            launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp16>{});
        } else {
            launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp32>{});
        }
        hipLaunchKernelGGL(attn_decode_reduce_kernel,
                           dim3(static_cast<unsigned int>(n_heads)),
                           dim3(static_cast<unsigned int>(head_dim)), 0, stream,
                           split_scratch, n_heads, n_kv_heads, head_dim, out, n_splits);
        return;
    }
    unsigned int threads = 64;
    while (threads < head_dim && threads < 256) threads <<= 1;
    if (kv_dtype == kata::KvDtype::Fp16) {
        hipLaunchKernelGGL((attn_decode_gqa_kernel<true>), dim3(static_cast<unsigned int>(n_kv_heads)),
                           dim3(threads), 0, stream, q, k_cache, v_cache, n_kv, d_pos, n_ctx,
                           n_heads, n_kv_heads, head_dim, scale, out);
    } else {
        hipLaunchKernelGGL((attn_decode_gqa_kernel<false>), dim3(static_cast<unsigned int>(n_kv_heads)),
                           dim3(threads), 0, stream, q, k_cache, v_cache, n_kv, d_pos, n_ctx,
                           n_heads, n_kv_heads, head_dim, scale, out);
    }
}

void gemv_f32(hipStream_t stream, size_t rows, size_t cols, float * out,
              const float * w, const float * x) {
    if (rows == 0 || cols == 0) return;
    hipLaunchKernelGGL(gemv_f32_kernel, dim3(static_cast<unsigned int>(rows)),
                       dim3(256), 0, stream, rows, cols, out, w, x);
}

__global__ void gemv_f32_multi_kernel(size_t rows, size_t cols, size_t tokens,
                                      float * __restrict__ out, size_t out_stride,
                                      const float * __restrict__ w,
                                      const float * __restrict__ x) {
    const size_t r = blockIdx.x;
    const size_t t = blockIdx.y;
    if (r >= rows || t >= tokens) return;
    const float * wr = w + r * cols;
    const float * xr = x + t * cols;
    float sum = 0.0f;
    if ((cols & 3u) == 0u) {
        const float4 * wr4 = reinterpret_cast<const float4 *>(wr);
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        const size_t n4 = cols >> 2;
        for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 a = wr4[c];
            const float4 b = x4[c];
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
            sum = fmaf(a.z, b.z, sum);
            sum = fmaf(a.w, b.w, sum);
        }
    } else {
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += wr[c] * xr[c];
        }
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[t * out_stride + r] = sdata[0];
}

bool gemv_f32_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols, float * out,
                    size_t out_stride, const float * w, const float * x) {
    if (tokens == 0 || rows == 0 || cols == 0) return true;
    hipLaunchKernelGGL(gemv_f32_multi_kernel,
                       dim3(static_cast<unsigned int>(rows), static_cast<unsigned int>(tokens)),
                       dim3(256), 0, stream, rows, cols, tokens, out, out_stride, w, x);
    return true;
}

void moe_weighted_sum(hipStream_t stream, size_t count, size_t cols,
                      const float * const * src_ptrs, const float * weights,
                      float * dst, bool add_to_dst) {
    if (count == 0 || cols == 0) return;
    MoeCombineParam param {};
    const size_t n = count < 16 ? count : 16;
    for (size_t i = 0; i < n; ++i) {
        param.ptrs[i] = src_ptrs[i];
        param.weights[i] = weights[i];
    }
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((cols + threads - 1) / threads);
    hipLaunchKernelGGL(moe_weighted_sum_kernel, dim3(blocks), dim3(threads), 0, stream,
                       param, n, cols, dst, add_to_dst);
}

void moe_gpu_layer(hipStream_t stream, const kata::MoeGpuLayerArgs & a) {
    auto * sc = static_cast<MoeDeviceScratch *>(a.d_scratch);
    const bool fused_router = a.fuse_router_quant && a.quantize_in &&
                              a.n_expert > 64 && (a.n_embd % kata::QK_K) == 0 &&
                              a.n_embd <= 256 * kata::QK_K;
    if (!fused_router && a.quantize_in) {
        quantize_q8_K(stream, a.d_in, a.d_aq, a.n_embd);
    }

    // P2/012: wave64 router + top-k. n_expert <= 64 for all supported models;
    // keep the old 1-thread path for larger expert counts.
    if (a.n_expert <= 64) {
        hipLaunchKernelGGL(moe_router_gemv_kernel, dim3(static_cast<unsigned int>(a.n_expert)),
                           dim3(256), 0, stream,
                           a.n_expert, a.n_embd, a.gate_inp, a.d_in, sc);
        hipLaunchKernelGGL(moe_topk_wave64_kernel, dim3(1), dim3(64), 0, stream,
                           a.n_expert, a.n_expert_used, a.n_embd, a.n_ff_exp,
                           a.sigmoid_gate, a.exp_probs_b,
                           a.exp_gate_ptrs, a.exp_up_ptrs, a.exp_down_ptrs,
                           a.d_aq, a.d_gu, a.d_down, a.d_aq_down, sc, a.min_weight);
    } else {
        if (fused_router) {
            hipLaunchKernelGGL(moe_router_quant_e256_kernel,
                               dim3(static_cast<unsigned int>(a.n_expert + a.n_embd / kata::QK_K)),
                               dim3(256), 0, stream,
                               a.n_expert, a.n_embd, a.gate_inp, a.d_in, sc,
                               static_cast<kata::block_q8_K *>(a.d_aq));
        } else {
            hipLaunchKernelGGL(moe_router_gemv_kernel, dim3(static_cast<unsigned int>(a.n_expert)),
                               dim3(256), 0, stream,
                               a.n_expert, a.n_embd, a.gate_inp, a.d_in, sc);
        }
        // T2.2: 32-lane register top-k replaces the 1-thread fallback (E=256).
        hipLaunchKernelGGL(moe_topk_wave32_e256_kernel, dim3(1), dim3(32), 0, stream,
                           a.n_expert, a.n_expert_used, a.n_embd, a.n_ff_exp,
                           a.sigmoid_gate, a.exp_probs_b,
                           a.exp_gate_ptrs, a.exp_up_ptrs, a.exp_down_ptrs,
                           a.d_aq, a.d_gu, a.d_down, a.d_aq_down, sc, a.min_weight);
    }

    const int nb_in = static_cast<int>(a.n_embd / kata::QK_K);
    const int rpb4 = nb_in <= 64 ? (64 / nb_in) : 1;
    const int gu_blocks = (static_cast<int>(a.n_ff_exp) + rpb4 - 1) / rpb4;
    if (a.t_ge == kata::GGML_TYPE_GPU_Q4_K && a.t_ue == kata::GGML_TYPE_GPU_Q4_K) {
        hipLaunchKernelGGL(gemv_gpu_q4_K_dev_ptrs_kernel,
                           dim3(static_cast<unsigned int>(2 * a.n_expert_used * gu_blocks)),
                           dim3(256), 0, stream,
                           sc->w_gu, sc->x_gu, sc->out_gu,
                           static_cast<int>(a.n_ff_exp), nb_in,
                           static_cast<int>(2 * a.n_expert_used));
    } else if (a.t_ge == 12 && a.t_ue == 12) {
        hipLaunchKernelGGL(gemv_q4_K_dev_ptrs_kernel,
                           dim3((static_cast<unsigned int>(a.n_ff_exp) + 31) / 32,
                                static_cast<unsigned int>(2 * a.n_expert_used)),
                           dim3(256), 0, stream,
                           sc->w_gu, sc->x_gu, sc->out_gu,
                           static_cast<int>(a.n_ff_exp), nb_in,
                           static_cast<int>(2 * a.n_expert_used));
    } else if (a.t_ge == 13 && a.t_ue == 13) {
        hipLaunchKernelGGL(gemv_q5_K_dev_ptrs_kernel,
                           dim3((static_cast<unsigned int>(a.n_ff_exp) + 31) / 32,
                                static_cast<unsigned int>(2 * a.n_expert_used)),
                           dim3(256), 0, stream,
                           sc->w_gu, sc->x_gu, sc->out_gu,
                           static_cast<int>(a.n_ff_exp), nb_in,
                           static_cast<int>(2 * a.n_expert_used));
    } else if (a.t_ge == 23 && a.t_ue == 23) {
        hipLaunchKernelGGL(gemv_iq4_xs_dev_ptrs_kernel,
                           dim3((static_cast<unsigned int>(a.n_ff_exp) + 31) / 32,
                                static_cast<unsigned int>(2 * a.n_expert_used)),
                           dim3(256), 0, stream,
                           sc->w_gu, sc->x_gu, sc->out_gu,
                           static_cast<int>(a.n_ff_exp), nb_in,
                           static_cast<int>(2 * a.n_expert_used));
    } else if (a.t_ge == a.t_ue &&
               gemv_typed_q8_K_ptrs(stream, a.t_ge, sc->w_gu, sc->x_gu, sc->out_gu,
                                    static_cast<int>(a.n_ff_exp), nb_in,
                                    static_cast<int>(2 * a.n_expert_used), a.warp_rows)) {
        // IQ1/IQ2/IQ3 experts: one launch covers all 2*top_k gate/up slabs.
    } else {
        for (size_t i = 0; i < 2 * a.n_expert_used; ++i) {
            const uint32_t t = (i & 1) ? a.t_ue : a.t_ge;
            if (t == kata::GGML_TYPE_GPU_Q4_K) {
                hipLaunchKernelGGL(gemv_gpu_q4_K_dev_ptrs_kernel, dim3(gu_blocks), dim3(256), 0, stream,
                                   sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                   static_cast<int>(a.n_ff_exp), nb_in, 1);
            } else if (t == 12) {
                hipLaunchKernelGGL(gemv_q4_K_dev_ptrs_kernel,
                                   dim3((static_cast<unsigned int>(a.n_ff_exp) + 31) / 32, 1), dim3(256), 0, stream,
                                   sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                   static_cast<int>(a.n_ff_exp), nb_in, 1);
            } else if (t == 13) {
                hipLaunchKernelGGL(gemv_q5_K_dev_ptrs_kernel,
                                   dim3((static_cast<unsigned int>(a.n_ff_exp) + 31) / 32, 1), dim3(256), 0, stream,
                                   sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                   static_cast<int>(a.n_ff_exp), nb_in, 1);
            } else if (t == 23) {
                hipLaunchKernelGGL(gemv_iq4_xs_dev_ptrs_kernel,
                                   dim3((static_cast<unsigned int>(a.n_ff_exp) + 31) / 32, 1), dim3(256), 0, stream,
                                   sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                   static_cast<int>(a.n_ff_exp), nb_in, 1);
            } else if (t == kata::GGML_TYPE_GPU_Q6_K) {
                const int gu_b6 = (static_cast<int>(a.n_ff_exp) + 7) >> 3;
                hipLaunchKernelGGL(gemv_gpu_q6_K_dev_ptrs_kernel, dim3(gu_b6), dim3(256), 0, stream,
                                   sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                   static_cast<int>(a.n_ff_exp), nb_in, 1);
            } else if (t == 14) {
                const int gu_b6 = (static_cast<int>(a.n_ff_exp) + 7) >> 3;
                hipLaunchKernelGGL(gemv_q6_K_dev_ptrs_kernel, dim3(gu_b6), dim3(256), 0, stream,
                                   sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                   static_cast<int>(a.n_ff_exp), nb_in, 1);
            } else if (gemv_typed_q8_K_ptrs(stream, t, sc->w_gu + i, sc->x_gu + i, sc->out_gu + i,
                                            static_cast<int>(a.n_ff_exp), nb_in, 1, a.warp_rows)) {
                // IQ1/IQ2/IQ3 mixed experts: typed dequant path.
            } else {
                throw std::runtime_error("kata hip: unsupported expert gate/up type " +
                                         std::to_string(t));
            }
        }
    }

    const unsigned int nb_exp = static_cast<unsigned int>(a.n_ff_exp / kata::QK_K);
    hipLaunchKernelGGL(moe_silu_q8_opt_kernel,
                       dim3(nb_exp, static_cast<unsigned int>(a.n_expert_used)),
                       dim3(kata::QK_K), 0, stream,
                       a.d_gu, static_cast<kata::block_q8_K *>(a.d_aq_down), a.n_ff_exp,
                       sc->weights);

    const int nb_down = static_cast<int>(a.n_ff_exp / kata::QK_K);
    if (a.t_de == kata::GGML_TYPE_GPU_Q6_K) {
        const int d_blocks = (static_cast<int>(a.n_embd) + 7) >> 3;
        hipLaunchKernelGGL(gemv_gpu_q6_K_dev_ptrs_kernel,
                           dim3(static_cast<unsigned int>(a.n_expert_used * d_blocks)),
                           dim3(256), 0, stream,
                           sc->w_d, sc->x_d, sc->out_d,
                           static_cast<int>(a.n_embd), nb_down,
                           static_cast<int>(a.n_expert_used));
    } else if (a.t_de == 14) {
        const int d_blocks = (static_cast<int>(a.n_embd) + 7) >> 3;
        hipLaunchKernelGGL(gemv_q6_K_dev_ptrs_kernel,
                           dim3(static_cast<unsigned int>(a.n_expert_used * d_blocks)),
                           dim3(256), 0, stream,
                           sc->w_d, sc->x_d, sc->out_d,
                           static_cast<int>(a.n_embd), nb_down,
                           static_cast<int>(a.n_expert_used));
    } else if (a.t_de == 13) {
        hipLaunchKernelGGL(gemv_q5_K_dev_ptrs_kernel,
                           dim3((static_cast<unsigned int>(a.n_embd) + 31) / 32,
                                static_cast<unsigned int>(a.n_expert_used)),
                           dim3(256), 0, stream,
                           sc->w_d, sc->x_d, sc->out_d,
                           static_cast<int>(a.n_embd), nb_down,
                           static_cast<int>(a.n_expert_used));
    } else if (a.t_de == 23) {
        hipLaunchKernelGGL(gemv_iq4_xs_dev_ptrs_kernel,
                           dim3((static_cast<unsigned int>(a.n_embd) + 31) / 32,
                                static_cast<unsigned int>(a.n_expert_used)),
                           dim3(256), 0, stream,
                           sc->w_d, sc->x_d, sc->out_d,
                           static_cast<int>(a.n_embd), nb_down,
                           static_cast<int>(a.n_expert_used));
    } else if (a.t_de == kata::GGML_TYPE_GPU_Q4_K) {
        const int rpb4_d = nb_down <= 64 ? (64 / nb_down) : 1;
        const int d_blocks = (static_cast<int>(a.n_embd) + rpb4_d - 1) / rpb4_d;
        hipLaunchKernelGGL(gemv_gpu_q4_K_dev_ptrs_kernel,
                           dim3(static_cast<unsigned int>(a.n_expert_used * d_blocks)),
                           dim3(256), 0, stream,
                           sc->w_d, sc->x_d, sc->out_d,
                           static_cast<int>(a.n_embd), nb_down,
                           static_cast<int>(a.n_expert_used));
    } else if (a.t_de == 12) {
        hipLaunchKernelGGL(gemv_q4_K_dev_ptrs_kernel,
                           dim3((static_cast<unsigned int>(a.n_embd) + 31) / 32,
                                static_cast<unsigned int>(a.n_expert_used)),
                           dim3(256), 0, stream,
                           sc->w_d, sc->x_d, sc->out_d,
                           static_cast<int>(a.n_embd), nb_down,
                           static_cast<int>(a.n_expert_used));
    } else if (!gemv_typed_q8_K_ptrs(stream, a.t_de, sc->w_d, sc->x_d, sc->out_d,
                                     static_cast<int>(a.n_embd), nb_down,
                                     static_cast<int>(a.n_expert_used), a.warp_rows)) {
        throw std::runtime_error("kata hip: unsupported expert down type " +
                                 std::to_string(a.t_de));
    }

    if (!a.skip_weighted_sum) {
        const unsigned int sum_blocks = static_cast<unsigned int>((a.n_embd + 255) / 256);
        hipLaunchKernelGGL(moe_weighted_sum_dev_kernel, dim3(sum_blocks), dim3(256), 0, stream,
                           sc, a.n_expert_used, a.n_embd, a.d_out);
    }
}

__global__ void quantize_q8_K_rows_kernel(const float * __restrict__ src,
                                          kata::block_q8_K * __restrict__ dst,
                                          size_t nb, size_t cols) {
    const size_t row = blockIdx.y;
    const size_t bi = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const float v = src[row * cols + bi * kata::QK_K + tid];
    const float av = fabsf(v);

    __shared__ float s_abs[256];
    __shared__ float s_val[256];
    __shared__ int s_qs[256];
    s_abs[tid] = av;
    s_val[tid] = v;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_abs[tid + s] > s_abs[tid]) {
            s_abs[tid] = s_abs[tid + s];
            s_val[tid] = s_val[tid + s];
        }
        __syncthreads();
    }

    kata::block_q8_K & out = dst[row * nb + bi];
    if (s_abs[0] == 0.0f) {
        if (tid == 0) out.d = 0.0f;
        out.qs[tid] = 0;
        if (tid < 16) out.bsums[tid] = 0;
        return;
    }

    const float iscale = -127.0f / s_val[0];
    int q = __float2int_rn(iscale * v);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    out.qs[tid] = static_cast<int8_t>(q);
    s_qs[tid] = q;
    __syncthreads();

    if (tid < 16) {
        int bsum = 0;
        const int base = tid * 16;
        for (int k = 0; k < 16; ++k) bsum += s_qs[base + k];
        out.bsums[tid] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) out.d = 1.0f / iscale;
}

__device__ __forceinline__ void gemm_q4_K_tiled32_device(
        const kata::block_q4_K * __restrict__ w,
        const kata::block_q8_K * __restrict__ x,
        float * __restrict__ out,
        int rows, int nb, int m, int row0, int tok0) {
    struct TileW4 {
        int qs[32];
        unsigned char scales[12];
        float d;
        float dmin;
    };
    struct TileX8 {
        int qs[64];
        short bsums[16];
        float d;
    };
    __shared__ TileW4 sw[16];
    __shared__ TileX8 sx[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bb = 0; bb < nb; ++bb) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 128;
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + r < rows) {
                const int * wqs = reinterpret_cast<const int *>(w[static_cast<size_t>(row0 + r) * nb + bb].qs);
                sw[r].qs[c] = wqs[c];
            }
        }
        if (tid < 16 && row0 + tid < rows) {
            const kata::block_q4_K & blk = w[static_cast<size_t>(row0 + tid) * nb + bb];
            const int * sc_src = reinterpret_cast<const int *>(blk.scales);
            int * sc_dst = reinterpret_cast<int *>(sw[tid].scales);
            sc_dst[0] = sc_src[0];
            sc_dst[1] = sc_src[1];
            sc_dst[2] = sc_src[2];
            sw[tid].d = f16_dev(blk.d);
            sw[tid].dmin = f16_dev(blk.dmin);
        }

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int idx = tid + k * 128;
            const int t = idx >> 6;
            const int c = idx & 63;
            if (tok0 + t < m) {
                const int * xqs = reinterpret_cast<const int *>(x[static_cast<size_t>(tok0 + t) * nb + bb].qs);
                sx[t].qs[c] = xqs[c];
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 128;
            const int t = idx >> 4;
            const int c = idx & 15;
            if (tok0 + t < m) {
                sx[t].bsums[c] = x[static_cast<size_t>(tok0 + t) * nb + bb].bsums[c];
            }
        }
        if (tid < 32 && tok0 + tid < m) {
            sx[tid].d = x[static_cast<size_t>(tok0 + tid) * nb + bb].d;
        }
        __syncthreads();

        if (row0 + tx < rows) {
            const TileW4 & tw = sw[tx];
            for (int s = 0; s < 4; ++s) {
                unsigned char sc0, m0, sc1, m1;
                scale_min_dev(2 * s + 0, tw.scales, &sc0, &m0);
                scale_min_dev(2 * s + 1, tw.scales, &sc1, &m1);
                const float fsc0 = tw.d * static_cast<float>(sc0);
                const float fsc1 = tw.d * static_cast<float>(sc1);
                const float fm0 = tw.dmin * static_cast<float>(m0);
                const float fm1 = tw.dmin * static_cast<float>(m1);
                int lo[8], hi[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int w4 = tw.qs[8 * s + i];
                    lo[i] = w4 & 0x0F0F0F0F;
                    hi[i] = (w4 >> 4) & 0x0F0F0F0F;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int t = ty * 4 + k;
                    if (tok0 + t < m) {
                        const TileX8 & tx8 = sx[t];
                        int acc0 = 0, acc1 = 0;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc0 = sdot4_dev(lo[i], tx8.qs[16 * s + i], acc0);
                            acc1 = sdot4_dev(hi[i], tx8.qs[16 * s + 8 + i], acc1);
                        }
                        const int sy0 = static_cast<int>(tx8.bsums[4 * s + 0]) + static_cast<int>(tx8.bsums[4 * s + 1]);
                        const int sy1 = static_cast<int>(tx8.bsums[4 * s + 2]) + static_cast<int>(tx8.bsums[4 * s + 3]);
                        acc[k] += tx8.d * (fsc0 * static_cast<float>(acc0) + fsc1 * static_cast<float>(acc1)
                                           - fm0 * static_cast<float>(sy0) - fm1 * static_cast<float>(sy1));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 + tx < rows) {
        for (int k = 0; k < 4; ++k) {
            const int t = ty * 4 + k;
            if (tok0 + t < m) {
                out[static_cast<size_t>(tok0 + t) * rows + row0 + tx] = acc[k];
            }
        }
    }
}

__device__ __forceinline__ void gemm_q6_K_tiled32_device(
        const kata::block_q6_K * __restrict__ w,
        const kata::block_q8_K * __restrict__ x,
        float * __restrict__ out,
        int rows, int nb, int m, int row0, int tok0) {
    struct TileW6 {
        int qs[64];
        signed char scales[16];
        float d;
    };
    struct TileX8_6 {
        int qs[64];
        float d;
    };
    __shared__ TileW6 sw[16];
    __shared__ TileX8_6 sx[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bb = 0; bb < nb; ++bb) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int idx = tid + k * 128;
            const int r = idx >> 4;
            const int half = (idx >> 3) & 1;
            const int lane = idx & 7;
            if (row0 + r < rows) {
                const kata::block_q6_K & blk = w[static_cast<size_t>(row0 + r) * nb + bb];
                const int l0 = lane * 4;
                const unsigned char * ql = blk.ql + half * 64 + l0;
                const unsigned char * qh = blk.qh + half * 32 + l0;
                unsigned int ql0, ql1, qh0;
                __builtin_memcpy(&ql0, ql, 4);
                __builtin_memcpy(&ql1, ql + 32, 4);
                __builtin_memcpy(&qh0, qh, 4);
                unsigned int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int sh = b * 8;
                    const unsigned int qlb = (ql0 >> sh) & 0xffu;
                    const unsigned int qlb2 = (ql1 >> sh) & 0xffu;
                    const unsigned int qhb = (qh0 >> sh) & 0xffu;
                    const unsigned int v1 = static_cast<unsigned int>(static_cast<signed char>(static_cast<int>((qlb & 0x0fu) | (((qhb >> 0) & 3u) << 4)) - 32)) & 0xffu;
                    const unsigned int v2 = static_cast<unsigned int>(static_cast<signed char>(static_cast<int>((qlb2 & 0x0fu) | (((qhb >> 2) & 3u) << 4)) - 32)) & 0xffu;
                    const unsigned int v3 = static_cast<unsigned int>(static_cast<signed char>(static_cast<int>((qlb >> 4) | (((qhb >> 4) & 3u) << 4)) - 32)) & 0xffu;
                    const unsigned int v4 = static_cast<unsigned int>(static_cast<signed char>(static_cast<int>((qlb2 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32)) & 0xffu;
                    p0 |= v1 << sh;
                    p1 |= v2 << sh;
                    p2 |= v3 << sh;
                    p3 |= v4 << sh;
                }
                const int base = half * 32 + lane;
                sw[r].qs[base + 0] = static_cast<int>(p0);
                sw[r].qs[base + 8] = static_cast<int>(p1);
                sw[r].qs[base + 16] = static_cast<int>(p2);
                sw[r].qs[base + 24] = static_cast<int>(p3);
            }
        }
        if (tid < 16 && row0 + tid < rows) {
            const kata::block_q6_K & blk = w[static_cast<size_t>(row0 + tid) * nb + bb];
            #pragma unroll
            for (int s = 0; s < 16; ++s) sw[tid].scales[s] = blk.scales[s];
            sw[tid].d = f16_dev(blk.d);
        }

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int idx = tid + k * 128;
            const int t = idx >> 6;
            const int c = idx & 63;
            if (tok0 + t < m) {
                const int * xqs = reinterpret_cast<const int *>(x[static_cast<size_t>(tok0 + t) * nb + bb].qs);
                sx[t].qs[c] = xqs[c];
            }
        }
        if (tid < 32 && tok0 + tid < m) {
            sx[tid].d = x[static_cast<size_t>(tok0 + tid) * nb + bb].d;
        }
        __syncthreads();

        if (row0 + tx < rows) {
            const TileW6 & tw = sw[tx];
            for (int s = 0; s < 16; ++s) {
                const float fsc = tw.d * static_cast<float>(tw.scales[s]);
                const int w0 = tw.qs[4 * s + 0];
                const int w1 = tw.qs[4 * s + 1];
                const int w2 = tw.qs[4 * s + 2];
                const int w3 = tw.qs[4 * s + 3];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int t = ty * 4 + k;
                    if (tok0 + t < m) {
                        const TileX8_6 & tx8 = sx[t];
                        int a = 0;
                        a = sdot4_dev(w0, tx8.qs[4 * s + 0], a);
                        a = sdot4_dev(w1, tx8.qs[4 * s + 1], a);
                        a = sdot4_dev(w2, tx8.qs[4 * s + 2], a);
                        a = sdot4_dev(w3, tx8.qs[4 * s + 3], a);
                        acc[k] += tx8.d * fsc * static_cast<float>(a);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 + tx < rows) {
        for (int k = 0; k < 4; ++k) {
            const int t = ty * 4 + k;
            if (tok0 + t < m) {
                out[static_cast<size_t>(tok0 + t) * rows + row0 + tx] = acc[k];
            }
        }
    }
}

__global__ void gemm_q6_K_tiled32_kernel(const kata::block_q6_K * __restrict__ w,
                                         const kata::block_q8_K * __restrict__ x,
                                         float * __restrict__ out,
                                         int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int tok0 = static_cast<int>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;
    gemm_q6_K_tiled32_device(w, x, out, rows, nb, m, row0, tok0);
}

__global__ void moe_gemm_q6_K_tiled32_kernel(const void * const * __restrict__ w_ptrs,
                                             const kata::block_q8_K * __restrict__ x_all,
                                             float * __restrict__ out_all,
                                             const uint32_t * __restrict__ d_offsets,
                                             const uint32_t * __restrict__ d_counts,
                                             int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q6_K *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;
    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        gemm_q6_K_tiled32_device(w, x_all + off * nb, out_all + off * rows, rows, nb, m, row0, tok0);
    }
}

__global__ void moe_prefill_route_topk_kernel(size_t n_expert, size_t nu, bool sigmoid_gate,
                                              bool softmax_gate,
                                              const float * __restrict__ logits,
                                              const float * __restrict__ exp_probs_b,
                                              uint32_t * __restrict__ d_pair_idx,
                                              float * __restrict__ d_pair_w,
                                              uint32_t * __restrict__ d_counts,
                                              float min_weight,
                                              uint32_t * __restrict__ d_active_pairs) {
    const size_t tok = blockIdx.x;
    const size_t e = threadIdx.x;
    __shared__ float sp[256];
    __shared__ float ss[256];
    __shared__ uint8_t used[256];
    __shared__ float red[256];

    // qwen4exp routes with a full softmax over every expert (see moe_ffn_rows):
    // the denominator spans all n_expert logits, so the top-k weights cannot be
    // renormalised from the raw logits the sigmoid_gate=false path passes through.
    if (softmax_gate) {
        red[e] = (e < n_expert) ? logits[tok * n_expert + e] : -1e30f;
        __syncthreads();
        for (size_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (e < s && red[e + s] > red[e]) red[e] = red[e + s];
            __syncthreads();
        }
        const float mx = red[0];
        float ex = (e < n_expert) ? expf(logits[tok * n_expert + e] - mx) : 0.0f;
        red[e] = ex;
        __syncthreads();
        for (size_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (e < s) red[e] += red[e + s];
            __syncthreads();
        }
        const float sum = red[0];
        if (e < n_expert) {
            const float p = ex / (sum > 6.103515625e-5f ? sum : 6.103515625e-5f);
            sp[e] = p;
            ss[e] = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
            used[e] = 0;
        }
    } else if (e < n_expert) {
        const float lv = logits[tok * n_expert + e];
        const float p = sigmoid_gate ? (1.0f / (1.0f + expf(-lv))) : lv;
        sp[e] = p;
        ss[e] = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        used[e] = 0;
    }
    __syncthreads();

    float wsum = 0.0f;
    uint32_t ce[16];
    float cw[16];
    for (size_t k = 0; k < nu; ++k) {
        if (e < 32) {
            float best_s = -1e30f;
            uint32_t best_e = 0;
            for (size_t i = e; i < n_expert; i += 32) {
                if (!used[i] && ss[i] > best_s) {
                    best_s = ss[i];
                    best_e = static_cast<uint32_t>(i);
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffull, best_s, off, 32);
                const uint32_t oe = __shfl_xor_sync(0xffffffffull, best_e, off, 32);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            if (e == 0) {
                used[best_e] = 1;
                ce[k] = best_e;
                cw[k] = sp[best_e];
                wsum += cw[k];
            }
        }
        // The selection mask lives in shared memory; all warps must pass the
        // barrier before lane 0's used[best_e]=1 is read by the next round.
        __syncthreads();
    }
    if (e == 0) {
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        const float inv = 1.0f / wsum;
        if (min_weight <= 0.0f) {
            for (size_t k = 0; k < nu; ++k) {
                d_pair_idx[tok * nu + k] = ce[k];
                d_pair_w[tok * nu + k] = cw[k] * inv;
                atomicAdd(&d_counts[ce[k]], 1u);
            }
        } else {
            float nw[16];
            unsigned char keep[16];
            float keep_sum = 0.0f;
            uint32_t nkeep = 0;
            for (size_t k = 0; k < nu; ++k) {
                nw[k] = cw[k] * inv;
                keep[k] = (nw[k] >= min_weight) ? 1 : 0;
                if (keep[k]) { keep_sum += nw[k]; ++nkeep; }
            }
            if (nkeep == 0) {
                keep[0] = 1;
                keep_sum = nw[0];
                nkeep = 1;
            }
            const float inv_keep = 1.0f / fmaxf(keep_sum, 6.103515625e-5f);
            for (size_t k = 0; k < nu; ++k) {
                d_pair_idx[tok * nu + k] = 0xffffffffu;
                d_pair_w[tok * nu + k] = 0.0f;
            }
            uint32_t dst = 0;
            for (size_t k = 0; k < nu; ++k) {
                if (!keep[k]) continue;
                d_pair_idx[tok * nu + dst] = ce[k];
                d_pair_w[tok * nu + dst] = nw[k] * inv_keep;
                atomicAdd(&d_counts[ce[k]], 1u);
                ++dst;
            }
            if (d_active_pairs) atomicAdd(d_active_pairs, nkeep);
        }
    }
}

__global__ void moe_prefill_route_scan_kernel(size_t n_expert,
                                              const uint32_t * __restrict__ d_counts,
                                              uint32_t * __restrict__ d_offsets,
                                              uint32_t * __restrict__ d_head) {
    if (threadIdx.x == 0) {
        uint32_t run = 0;
        for (size_t e = 0; e < n_expert; ++e) {
            d_offsets[e] = run;
            d_head[e] = run;
            run += d_counts[e];
        }
    }
}

__global__ void moe_prefill_route_scatter_kernel(size_t m, size_t nu,
                                                 uint32_t * __restrict__ d_tok,
                                                 uint32_t * __restrict__ d_pair_idx,
                                                 uint32_t * __restrict__ d_head) {
    const size_t tok = blockIdx.x;
    const size_t k = threadIdx.x;
    if (tok >= m || k >= nu) return;
    const uint32_t e = d_pair_idx[tok * nu + k];
    if (e == 0xffffffffu) return;
    const uint32_t p = atomicAdd(&d_head[e], 1u);
    d_tok[p] = static_cast<uint32_t>(tok);
    d_pair_idx[tok * nu + k] = p;
}

__global__ void gemm_q4_K_tiled32_kernel(const kata::block_q4_K * __restrict__ w,
                                         const kata::block_q8_K * __restrict__ x,
                                         float * __restrict__ out,
                                         int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int tok0 = static_cast<int>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;
    gemm_q4_K_tiled32_device(w, x, out, rows, nb, m, row0, tok0);
}

__global__ void moe_gemm_q4_K_tiled32_kernel(const void * const * __restrict__ w_ptrs,
                                             const kata::block_q8_K * __restrict__ x_all,
                                             float * __restrict__ out_all,
                                             const uint32_t * __restrict__ d_offsets,
                                             const uint32_t * __restrict__ d_counts,
                                             int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q4_K *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;
    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        gemm_q4_K_tiled32_device(w, x_all + off * nb, out_all + off * rows, rows, nb, m, row0, tok0);
    }
}

// BM=4 weight-reusing GEMM tile (EXP-0084 / EXP-0094b): loads each q4_K block
// once and multiplies it by up to 4 activation rows in registers.
__global__ void gemm_q4_K_kernel(const kata::block_q4_K * __restrict__ w,
                                 const kata::block_q8_K * __restrict__ x,
                                 float * __restrict__ out,
                                 int rows, int nb, int m) {
    const int rpb = nb <= 64 ? (64 / nb) : 1;
    const int grid_row = static_cast<int>(blockIdx.x) * rpb;
    const int tok0 = static_cast<int>(blockIdx.y) * 4;
    if (grid_row >= rows || tok0 >= m) return;

    const int lane = threadIdx.x & 3;
    const int group = threadIdx.x >> 2;
    const int r = group / nb;
    const int b = group % nb;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nt = (m - tok0) < 4 ? (m - tok0) : 4;

    if (r < rpb && grid_row + r < rows) {
        const int row = grid_row + r;
        for (int bb = b; bb < nb; bb += (nb <= 64 ? nb : 64)) {
            const kata::block_q4_K & blk = w[static_cast<size_t>(row) * nb + bb];
            const float bd = f16_dev(blk.d);
            const float bdmin = f16_dev(blk.dmin);
            unsigned char sc0, m0, sc1, m1;
            scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
            scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
            const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
            const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
            const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
            const int j = 64 * lane;

            for (int t = 0; t < nt; ++t) {
                const kata::block_q8_K & ab = x[static_cast<size_t>(tok0 + t) * nb + bb];
                const float d = bd * ab.d;
                const float dmin = bdmin * ab.d;
                int acc0 = 0, acc1 = 0, sy0 = 0, sy1 = 0;
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qw[wi];
                    for (int byte = 0; byte < 4; ++byte) {
                        const int shift = 8 * byte;
                        const int lo = (word >> shift) & 0x0f;
                        const int hi = (word >> (shift + 4)) & 0x0f;
                        const int l = 4 * wi + byte;
                        const int y0 = ab.qs[j + l], y1 = ab.qs[j + 32 + l];
                        acc0 += lo * y0; acc1 += hi * y1; sy0 += y0; sy1 += y1;
                    }
                }
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qw2[wi];
                    for (int byte = 0; byte < 4; ++byte) {
                        const int shift = 8 * byte;
                        const int lo = (word >> shift) & 0x0f;
                        const int hi = (word >> (shift + 4)) & 0x0f;
                        const int l = 16 + 4 * wi + byte;
                        const int y0 = ab.qs[j + l], y1 = ab.qs[j + 32 + l];
                        acc0 += lo * y0; acc1 += hi * y1; sy0 += y0; sy1 += y1;
                    }
                }
                acc[t] += d * static_cast<float>(sc0) * static_cast<float>(acc0)
                        - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
                acc[t] += d * static_cast<float>(sc1) * static_cast<float>(acc1)
                        - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
            }
        }
    }

    __shared__ float gsum[4][64];
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        v += __shfl_down_sync(0xffffffffull, v, 2);
        v += __shfl_down_sync(0xffffffffull, v, 1);
        if (lane == 0) gsum[t][group] = v;
    }
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(rpb) && grid_row + static_cast<int>(threadIdx.x) < rows) {
        const int limit = nb < 64 ? nb : 64;
        for (int t = 0; t < nt; ++t) {
            float s = 0.0f;
            for (int i = 0; i < limit; ++i) s += gsum[t][threadIdx.x * nb + i];
            out[static_cast<size_t>(tok0 + t) * rows + grid_row + threadIdx.x] = s;
        }
    }
}

__global__ void moe_gemm_q4_K_bm4_kernel(const void * const * __restrict__ w_ptrs,
                                         const kata::block_q8_K * __restrict__ x_all,
                                         float * __restrict__ out_all,
                                         const uint32_t * __restrict__ d_offsets,
                                         const uint32_t * __restrict__ d_counts,
                                         int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int tok0 = static_cast<int>(blockIdx.y) * 4;
    if (tok0 >= m) return;
    const int rpb = nb <= 64 ? (64 / nb) : 1;
    const int grid_row = static_cast<int>(blockIdx.x) * rpb;
    if (grid_row >= rows) return;

    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q4_K *>(w_ptrs[e]);
    const auto * x = x_all + off * nb;
    float * out = out_all + off * rows;

    const int lane = threadIdx.x & 3;
    const int group = threadIdx.x >> 2;
    const int r = group / nb;
    const int b = group % nb;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nt = (m - tok0) < 4 ? (m - tok0) : 4;

    if (r < rpb && grid_row + r < rows) {
        const int row = grid_row + r;
        for (int bb = b; bb < nb; bb += (nb <= 64 ? nb : 64)) {
            const kata::block_q4_K & blk = w[static_cast<size_t>(row) * nb + bb];
            const float bd = f16_dev(blk.d);
            const float bdmin = f16_dev(blk.dmin);
            unsigned char sc0, m0, sc1, m1;
            scale_min_dev(2 * lane + 0, blk.scales, &sc0, &m0);
            scale_min_dev(2 * lane + 1, blk.scales, &sc1, &m1);
            const uint4 v0 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(blk.qs + 32 * lane + 16);
            const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0);
            const unsigned int * qw2 = reinterpret_cast<const unsigned int *>(&v1);
            const int j = 64 * lane;

            for (int t = 0; t < nt; ++t) {
                const kata::block_q8_K & ab = x[static_cast<size_t>(tok0 + t) * nb + bb];
                const float d = bd * ab.d;
                const float dmin = bdmin * ab.d;
                int acc0 = 0, acc1 = 0, sy0 = 0, sy1 = 0;
                for (int wi = 0; wi < 4; ++wi) {
                    const int lo4 = static_cast<int>(qw[wi] & 0x0F0F0F0Fu);
                    const int hi4 = static_cast<int>((qw[wi] >> 4) & 0x0F0F0F0Fu);
                    const int y0 = *reinterpret_cast<const int *>(ab.qs + j + 4 * wi);
                    const int y1 = *reinterpret_cast<const int *>(ab.qs + j + 32 + 4 * wi);
                    acc0 = sdot4_dev(lo4, y0, acc0);
                    acc1 = sdot4_dev(hi4, y1, acc1);
                    sy0 = sdot4_dev(0x01010101, y0, sy0);
                    sy1 = sdot4_dev(0x01010101, y1, sy1);
                }
                for (int wi = 0; wi < 4; ++wi) {
                    const int lo4 = static_cast<int>(qw2[wi] & 0x0F0F0F0Fu);
                    const int hi4 = static_cast<int>((qw2[wi] >> 4) & 0x0F0F0F0Fu);
                    const int y0 = *reinterpret_cast<const int *>(ab.qs + j + 16 + 4 * wi);
                    const int y1 = *reinterpret_cast<const int *>(ab.qs + j + 48 + 4 * wi);
                    acc0 = sdot4_dev(lo4, y0, acc0);
                    acc1 = sdot4_dev(hi4, y1, acc1);
                    sy0 = sdot4_dev(0x01010101, y0, sy0);
                    sy1 = sdot4_dev(0x01010101, y1, sy1);
                }
                acc[t] += d * static_cast<float>(sc0) * static_cast<float>(acc0)
                        - dmin * static_cast<float>(m0) * static_cast<float>(sy0);
                acc[t] += d * static_cast<float>(sc1) * static_cast<float>(acc1)
                        - dmin * static_cast<float>(m1) * static_cast<float>(sy1);
            }
        }
    }

    __shared__ float gsum[4][64];
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        v += __shfl_down_sync(0xffffffffull, v, 2);
        v += __shfl_down_sync(0xffffffffull, v, 1);
        if (lane == 0) gsum[t][group] = v;
    }
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(rpb) && grid_row + static_cast<int>(threadIdx.x) < rows) {
        const int limit = nb < 64 ? nb : 64;
        for (int t = 0; t < nt; ++t) {
            float s = 0.0f;
            for (int i = 0; i < limit; ++i) s += gsum[t][threadIdx.x * nb + i];
            out[static_cast<size_t>(tok0 + t) * rows + grid_row + threadIdx.x] = s;
        }
    }
}

__global__ void moe_gemm_q6_K_kernel(const void * const * __restrict__ w_ptrs,
                                     const kata::block_q8_K * __restrict__ x_all,
                                     float * __restrict__ out_all,
                                     const uint32_t * __restrict__ d_offsets,
                                     const uint32_t * __restrict__ d_counts,
                                     int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int tok0 = static_cast<int>(blockIdx.y) * 4;
    if (tok0 >= m) return;

    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q6_K *>(w_ptrs[e]);
    const auto * x = x_all + off * nb;
    float * out = out_all + off * rows;

    const int rpb = nb <= 32 ? (32 / nb) : 1;
    const int lane = threadIdx.x & 7;
    const int group = threadIdx.x >> 3;
    const int row0 = static_cast<int>(blockIdx.x) * rpb;

    int row = 0, b = 0;
    if (nb <= 32) { row = row0 + group / nb; b = group % nb; }
    else { row = row0; b = group; }
    const bool active = nb <= 32 ? (group < rpb * nb && row < rows) : (b < nb);
    const int nt = (m - tok0) < 4 ? (m - tok0) : 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        for (int bb = b; bb < nb; bb += (nb <= 32 ? nb : 32)) {
            const kata::block_q6_K & blk = w[static_cast<size_t>(row) * nb + bb];
            const float bd = f16_dev(blk.d);
            for (int t = 0; t < nt; ++t) {
                const kata::block_q8_K & ab = x[static_cast<size_t>(tok0 + t) * nb + bb];
                acc[t] += (bd * ab.d) * q6_K_block_dot(blk, ab, lane);
            }
            if (nb <= 32) break;
        }
    }

    __shared__ float gsum6[4][32];
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        for (int off_s = 4; off_s > 0; off_s >>= 1) v += __shfl_down_sync(0xffffffffull, v, off_s);
        if (lane == 0) gsum6[t][group] = v;
    }
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(nb <= 32 ? rpb : 1)) {
        const int r = static_cast<int>(threadIdx.x);
        if (nb <= 32) {
            const int gr = row0 + r;
            if (gr >= rows) return;
            for (int t = 0; t < nt; ++t) {
                float s = 0.0f;
                for (int i = 0; i < nb; ++i) s += gsum6[t][r * nb + i];
                out[static_cast<size_t>(tok0 + t) * rows + gr] = s;
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += gsum6[t][i];
                out[static_cast<size_t>(tok0 + t) * rows + row0] = s;
            }
        }
    }
}

__global__ void gemm_q6_K_kernel(const kata::block_q6_K * __restrict__ w,
                                 const kata::block_q8_K * __restrict__ x,
                                 float * __restrict__ out,
                                 int rows, int nb, int m) {
    const int rpb = nb <= 32 ? (32 / nb) : 1;
    const int lane = threadIdx.x & 7;
    const int group = threadIdx.x >> 3;
    const int row0 = static_cast<int>(blockIdx.x) * rpb;
    const int tok0 = static_cast<int>(blockIdx.y) * 4;
    if (tok0 >= m) return;

    int row = 0, b = 0;
    if (nb <= 32) { row = row0 + group / nb; b = group % nb; }
    else { row = row0; b = group; }
    const bool active = nb <= 32 ? (group < rpb * nb && row < rows) : (b < nb);
    const int nt = (m - tok0) < 4 ? (m - tok0) : 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        for (int bb = b; bb < nb; bb += (nb <= 32 ? nb : 32)) {
            const kata::block_q6_K & blk = w[static_cast<size_t>(row) * nb + bb];
            const float bd = f16_dev(blk.d);
            for (int t = 0; t < nt; ++t) {
                const kata::block_q8_K & ab = x[static_cast<size_t>(tok0 + t) * nb + bb];
                acc[t] += (bd * ab.d) * q6_K_block_dot(blk, ab, lane);
            }
            if (nb <= 32) break;
        }
    }

    __shared__ float gsum6[4][32];
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffull, v, off);
        if (lane == 0) gsum6[t][group] = v;
    }
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(nb <= 32 ? rpb : 1)) {
        const int r = static_cast<int>(threadIdx.x);
        if (nb <= 32) {
            const int gr = row0 + r;
            if (gr >= rows) return;
            for (int t = 0; t < nt; ++t) {
                float s = 0.0f;
                for (int i = 0; i < nb; ++i) s += gsum6[t][r * nb + i];
                out[static_cast<size_t>(tok0 + t) * rows + gr] = s;
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += gsum6[t][i];
                out[static_cast<size_t>(tok0 + t) * rows + row0] = s;
            }
        }
    }
}

__global__ void gemm_f32_kernel(size_t m, size_t rows, size_t cols,
                                float * __restrict__ out,
                                const float * __restrict__ w,
                                const float * __restrict__ x) {
    const size_t r = blockIdx.x;
    const size_t tok = blockIdx.y;
    if (r >= rows || tok >= m) return;
    const float * wr = w + r * cols;
    const float * xt = x + tok * cols;
    float sum = 0.0f;
    const size_t n4 = cols >> 2;
    const auto * w4 = reinterpret_cast<const float4 *>(wr);
    const auto * x4 = reinterpret_cast<const float4 *>(xt);
    for (size_t c = threadIdx.x; c < n4; c += blockDim.x) {
        const float4 a = w4[c];
        const float4 b = x4[c];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[tok * rows + r] = sdata[0];
}

__global__ void moe_gather_q8_K_kernel(const char * __restrict__ src,
                                       char * __restrict__ dst,
                                       const uint32_t * __restrict__ tok_idx,
                                       size_t n_pairs, size_t row_bytes) {
    const size_t p = blockIdx.y;
    if (p >= n_pairs) return;
    const size_t n4 = row_bytes >> 2;
    const size_t off = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (off >= n4) return;
    const auto * s = reinterpret_cast<const uint32_t *>(src + static_cast<size_t>(tok_idx[p]) * row_bytes);
    auto * d = reinterpret_cast<uint32_t *>(dst + p * row_bytes);
    d[off] = s[off];
}

__global__ void moe_scatter_add_vec4_kernel(const float * __restrict__ src_down,
                                            float * __restrict__ dst,
                                            const uint32_t * __restrict__ tok_pair_idx,
                                            const float * __restrict__ tok_pair_w,
                                            size_t m, size_t nu, size_t cols4) {
    const size_t c4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tok = blockIdx.y;
    if (tok >= m || c4 >= cols4) return;
    float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (size_t k = 0; k < nu; ++k) {
        const uint32_t p = tok_pair_idx[tok * nu + k];
        if (p != 0xffffffffull) {
            const float w = tok_pair_w[tok * nu + k];
            const float4 v = reinterpret_cast<const float4 *>(src_down + static_cast<size_t>(p) * cols4 * 4)[c4];
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
    }
    reinterpret_cast<float4 *>(dst + tok * cols4 * 4)[c4] = acc;
}

__global__ void moe_scatter_add_kernel(const float * __restrict__ src_down,
                                       float * __restrict__ dst,
                                       const uint32_t * __restrict__ tok_pair_idx,
                                       const float * __restrict__ tok_pair_w,
                                       size_t m, size_t nu, size_t cols) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tok = blockIdx.y;
    if (tok >= m || c >= cols) return;
    float acc = 0.0f;
    for (size_t k = 0; k < nu; ++k) {
        const uint32_t p = tok_pair_idx[tok * nu + k];
        if (p != 0xffffffffull) {
            acc += tok_pair_w[tok * nu + k] * src_down[static_cast<size_t>(p) * cols + c];
        }
    }
    dst[tok * cols + c] = acc;
}

__global__ void rope_batch_kernel(float * __restrict__ x, size_t n_heads, size_t head_dim,
                                  size_t pos0, float theta_base, bool interleaved,
                                  const float * __restrict__ cos_t,
                                  const float * __restrict__ sin_t) {
    const size_t half = head_dim >> 1;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_heads * half) return;
    const size_t tok = blockIdx.y;
    const size_t p = pos0 + tok;
    const size_t h = idx / half;
    const size_t i = idx % half;
    float c, s;
    if (cos_t && sin_t) {
        c = cos_t[p * half + i];
        s = sin_t[p * half + i];
    } else {
        const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
        const double angle = static_cast<double>(p) * pow(static_cast<double>(theta_base), exponent);
        c = static_cast<float>(cos(angle));
        s = static_cast<float>(sin(angle));
    }

    float * xh = x + (tok * n_heads + h) * head_dim;
    const size_t i0 = interleaved ? (2 * i) : i;
    const size_t i1 = interleaved ? (2 * i + 1) : (i + half);
    const float x0 = xh[i0], x1 = xh[i1];
    xh[i0] = x0 * c - x1 * s;
    xh[i1] = x0 * s + x1 * c;
}

template <kata::KvDtype DType>
__global__ void write_kv_batch_kernel(void * __restrict__ k_cache,
                                      void * __restrict__ v_cache,
                                      size_t pos0, size_t n_ctx,
                                      size_t n_kv_heads, size_t head_dim,
                                      const float * __restrict__ src_k,
                                      const float * __restrict__ src_v,
                                      void * __restrict__ k_scales,
                                      void * __restrict__ v_scales) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t kv = n_kv_heads * head_dim;
    if (idx >= kv) return;
    const size_t tok = blockIdx.y;
    const size_t h = idx / head_dim;
    const size_t d = idx % head_dim;
    const size_t dst_idx = (h * n_ctx + pos0 + tok) * head_dim + d;
    if constexpr (DType == kata::KvDtype::Fp32) {
        static_cast<float *>(k_cache)[dst_idx] = src_k[tok * kv + idx];
        static_cast<float *>(v_cache)[dst_idx] = src_v[tok * kv + idx];
    } else if constexpr (DType == kata::KvDtype::Fp16) {
        static_cast<_Float16 *>(k_cache)[dst_idx] = static_cast<_Float16>(src_k[tok * kv + idx]);
        static_cast<_Float16 *>(v_cache)[dst_idx] = static_cast<_Float16>(src_v[tok * kv + idx]);
    } else {
        const size_t lane = threadIdx.x & 31;
        float kv_val = src_k[tok * kv + idx];
        float vv_val = src_v[tok * kv + idx];
        float ka = fabsf(kv_val);
        float va = fabsf(vv_val);
        for (int off = 16; off > 0; off >>= 1) {
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffull, ka, off, 32));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffull, va, off, 32));
        }
        if constexpr (DType == kata::KvDtype::Int4) {
            const float ksc = (ka > 0.0f) ? (ka / 7.0f) : 0.0f;
            const float vsc = (va > 0.0f) ? (va / 7.0f) : 0.0f;
            const float kinv = (ka > 0.0f) ? (7.0f / ka) : 0.0f;
            const float vinv = (va > 0.0f) ? (7.0f / va) : 0.0f;
            int kq = __float2int_rn(kv_val * kinv);
            int vq = __float2int_rn(vv_val * vinv);
            if (kq > 7) kq = 7; else if (kq < -7) kq = -7;
            if (vq > 7) vq = 7; else if (vq < -7) vq = -7;
            const int k_partner = __shfl_xor_sync(0xffffffffull, kq, 1, 32);
            const int v_partner = __shfl_xor_sync(0xffffffffull, vq, 1, 32);
            if ((d & 1) == 0) {
                const size_t byte_idx = (h * n_ctx + pos0 + tok) * (head_dim >> 1) + (d >> 1);
                static_cast<uint8_t *>(k_cache)[byte_idx] = static_cast<uint8_t>(((kq + 8) & 0x0F) | (((k_partner + 8) & 0x0F) << 4));
                static_cast<uint8_t *>(v_cache)[byte_idx] = static_cast<uint8_t>(((vq + 8) & 0x0F) | (((v_partner + 8) & 0x0F) << 4));
            }
            if (lane == 0) {
                const size_t n_blk = head_dim >> 5;
                const size_t s_idx = (h * n_ctx + pos0 + tok) * n_blk + (d >> 5);
                static_cast<_Float16 *>(k_scales)[s_idx] = static_cast<_Float16>(ksc);
                static_cast<_Float16 *>(v_scales)[s_idx] = static_cast<_Float16>(vsc);
            }
        } else {
            const float ksc = (ka > 0.0f) ? (ka / 127.0f) : 0.0f;
            const float vsc = (va > 0.0f) ? (va / 127.0f) : 0.0f;
            const float kinv = (ka > 0.0f) ? (127.0f / ka) : 0.0f;
            const float vinv = (va > 0.0f) ? (127.0f / va) : 0.0f;
            int kq = __float2int_rn(kv_val * kinv);
            int vq = __float2int_rn(vv_val * vinv);
            if (kq > 127) kq = 127; else if (kq < -127) kq = -127;
            if (vq > 127) vq = 127; else if (vq < -127) vq = -127;
            static_cast<int8_t *>(k_cache)[dst_idx] = static_cast<int8_t>(kq);
            static_cast<int8_t *>(v_cache)[dst_idx] = static_cast<int8_t>(vq);
            if (lane == 0) {
                const size_t n_blk = head_dim >> 5;
                const size_t s_idx = (h * n_ctx + pos0 + tok) * n_blk + (d >> 5);
                static_cast<_Float16 *>(k_scales)[s_idx] = static_cast<_Float16>(ksc);
                static_cast<_Float16 *>(v_scales)[s_idx] = static_cast<_Float16>(vsc);
            }
        }
    }
}

template <kata::KvDtype DType = kata::KvDtype::Fp32>
__global__ void attn_prefill_gqa_kernel(const float * __restrict__ q,
                                        const void * __restrict__ k_cache,
                                        const void * __restrict__ v_cache,
                                        size_t pos0, size_t n_ctx,
                                        size_t n_heads, size_t n_kv_heads,
                                        size_t head_dim, float scale,
                                        float * __restrict__ out,
                                        const void * __restrict__ k_scales,
                                        const void * __restrict__ v_scales) {
    const size_t kvh = blockIdx.x;
    const size_t tok = blockIdx.y;
    if (kvh >= n_kv_heads) return;
    const size_t kv_len = pos0 + tok + 1;
    const size_t group = n_heads / n_kv_heads;
    const size_t tid = threadIdx.x;
    const size_t qh0 = kvh * group;
    const float * q_row = q + tok * n_heads * head_dim;
    float * out_row = out + tok * n_heads * head_dim;

    // head_dim > 64 is exactly where Int8/Int4 KV matters most (Qwen4-35B-A3B is
    // head_dim 256, n_kv_heads 2), so this kernel reads all four dtypes with the
    // same per-element decode as attn_decode_splitk. It used to switch on a
    // single IsFp16 flag, which sent an Int8 cache down the Fp32 branch: the
    // reader took 4 bytes where the writer stored 1 and prefill logits drifted
    // from decode without any error.
    const size_t n_blk = head_dim >> 5;
    const size_t head_off = (DType == kata::KvDtype::Int4)
        ? kvh * n_ctx * (head_dim >> 1)
        : kvh * n_ctx * head_dim;
    const size_t s_head_off = kvh * n_ctx * n_blk;

    float q_reg[8] = {};
    float acc[8] = {};
    float m_max[8];
    float l_sum[8];
    for (size_t g = 0; g < group && g < 8; ++g) {
        q_reg[g] = (tid < head_dim) ? q_row[(qh0 + g) * head_dim + tid] : 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    __shared__ float s_red[8][256];
    for (size_t t = 0; t < kv_len; ++t) {
        float k_val = 0.0f, v_val = 0.0f;
        if (tid < head_dim) {
            if constexpr (DType == kata::KvDtype::Fp32) {
                k_val = static_cast<const float *>(k_cache)[head_off + t * head_dim + tid];
                v_val = static_cast<const float *>(v_cache)[head_off + t * head_dim + tid];
            } else if constexpr (DType == kata::KvDtype::Fp16) {
                k_val = static_cast<float>(static_cast<const _Float16 *>(k_cache)[head_off + t * head_dim + tid]);
                v_val = static_cast<float>(static_cast<const _Float16 *>(v_cache)[head_off + t * head_dim + tid]);
            } else if constexpr (DType == kata::KvDtype::Int8) {
                const int8_t * kh = static_cast<const int8_t *>(k_cache) + head_off;
                const int8_t * vh = static_cast<const int8_t *>(v_cache) + head_off;
                const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
                const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
                k_val = static_cast<float>(kh[t * head_dim + tid])
                      * static_cast<float>(ksh[t * n_blk + (tid >> 5)]);
                v_val = static_cast<float>(vh[t * head_dim + tid])
                      * static_cast<float>(vsh[t * n_blk + (tid >> 5)]);
            } else {
                const size_t byte_stride = head_dim >> 1;
                const uint8_t * kh = static_cast<const uint8_t *>(k_cache) + head_off;
                const uint8_t * vh = static_cast<const uint8_t *>(v_cache) + head_off;
                const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
                const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
                const uint8_t kb = kh[t * byte_stride + (tid >> 1)];
                const uint8_t vb = vh[t * byte_stride + (tid >> 1)];
                const int kq = static_cast<int>((tid & 1) ? (kb >> 4) : (kb & 0x0F)) - 8;
                const int vq = static_cast<int>((tid & 1) ? (vb >> 4) : (vb & 0x0F)) - 8;
                k_val = static_cast<float>(kq) * static_cast<float>(ksh[t * n_blk + (tid >> 5)]);
                v_val = static_cast<float>(vq) * static_cast<float>(vsh[t * n_blk + (tid >> 5)]);
            }
        }
        for (size_t g = 0; g < group && g < 8; ++g) s_red[g][tid] = q_reg[g] * k_val;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                for (size_t g = 0; g < group && g < 8; ++g) s_red[g][tid] += s_red[g][tid + s];
            }
            __syncthreads();
        }
        for (size_t g = 0; g < group && g < 8; ++g) {
            const float score = s_red[g][0] * scale;
            const float m_new = fmaxf(m_max[g], score);
            const float alpha = expf(m_max[g] - m_new);
            const float p = expf(score - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = m_new;
            if (tid < head_dim) acc[g] = acc[g] * alpha + p * v_val;
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        for (size_t g = 0; g < group && g < 8; ++g) {
            out_row[(qh0 + g) * head_dim + tid] = (l_sum[g] > 0.0f) ? (acc[g] / l_sum[g]) : 0.0f;
        }
    }
}

// Fast prefill attention for the Qwen4 shape (head_dim 256, 8 q-heads per kv
// head, fp16 KV). Each block covers 4 tokens x all 8 heads of one kv head:
// 8 warps, warp = (token, head-pair of 4). K/V tiles of 32 keys are staged in
// shared once and every warp streams them against its 4 query heads with
// warp-shuffle dots and online softmax, replacing the old per-(kvh,tok) kernel
// whose 8-reduction tree cost ~10 barriers per key (3.7 ms/layer at m=481).
template <kata::KvDtype DType>
__global__ void attn_prefill_flash_group8_kernel(
        const float * __restrict__ q, const void * __restrict__ k_cache,
        const void * __restrict__ v_cache, const void * __restrict__ k_scales,
        const void * __restrict__ v_scales, size_t pos0, size_t m, size_t n_ctx,
        size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale,
        float * __restrict__ out) {
    constexpr size_t HD = 256;
    // Int4/Int8 caches are decoded to float and must stay float through the
    // attention accumulation (rounding them to FP16 would add a second lossy
    // quantisation); 16-key tiles keep the two float tiles at 32 KB.
    constexpr size_t BK = (DType == kata::KvDtype::Fp16) ? 32 : 16;
    constexpr size_t GROUP = 8;
    const size_t kvh = blockIdx.x;
    const size_t tok0 = static_cast<size_t>(blockIdx.y) * 4;
    const size_t tid = threadIdx.x;   // 256 = 8 warps
    const size_t warp = tid >> 5;
    const size_t lane = tid & 31;
    const size_t tloc = warp >> 1;
    const size_t pair = warp & 1;
    const bool active = (tok0 + tloc) < m;
    float qr[4][8], acc[4][8];
    float mmax[4], lsum[4];
    if (active) {
        const size_t qbase = ((tok0 + tloc) * n_heads + kvh * GROUP + pair * 4) * HD + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float * qs = q + qbase + static_cast<size_t>(j) * HD;
            const float4 a = *reinterpret_cast<const float4 *>(qs);
            const float4 b = *reinterpret_cast<const float4 *>(qs + 4);
            qr[j][0] = a.x; qr[j][1] = a.y; qr[j][2] = a.z; qr[j][3] = a.w;
            qr[j][4] = b.x; qr[j][5] = b.y; qr[j][6] = b.z; qr[j][7] = b.w;
            mmax[j] = -1e30f;
            lsum[j] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
        }
    }
    using SharedKvT = typename std::conditional<DType == kata::KvDtype::Fp16,
                                                _Float16, float>::type;
    __shared__ __align__(16) SharedKvT shK[BK][HD];
    __shared__ __align__(16) SharedKvT shV[BK][HD];
    const size_t max_tok = (tok0 + 4 < m ? tok0 + 4 : m) - 1;
    const size_t kv_len_max = pos0 + max_tok + 1;
    const size_t head_off = kvh * n_ctx * HD;
    const _Float16 * kc = static_cast<const _Float16 *>(k_cache) + head_off;
    const _Float16 * vc = static_cast<const _Float16 *>(v_cache) + head_off;
    constexpr size_t CHUNKS = HD / 8;   // chunks of 8 elements per key row
    constexpr size_t N_BLK = HD >> 5;
    const _Float16 * ksh = nullptr;
    const _Float16 * vsh = nullptr;
    if constexpr (DType != kata::KvDtype::Fp16) {
        ksh = static_cast<const _Float16 *>(k_scales) + kvh * n_ctx * N_BLK;
        vsh = static_cast<const _Float16 *>(v_scales) + kvh * n_ctx * N_BLK;
    }
    for (size_t t0 = 0; t0 < kv_len_max; t0 += BK) {
        const size_t n_keys = (kv_len_max - t0 < BK) ? (kv_len_max - t0) : BK;
        for (size_t ch = tid; ch < n_keys * CHUNKS; ch += 256) {
            const size_t row = ch / CHUNKS;
            const size_t col = (ch - row * CHUNKS) * 8;
            if constexpr (DType == kata::KvDtype::Fp16) {
                const uint4 kp = *reinterpret_cast<const uint4 *>(kc + (t0 + row) * HD + col);
                const uint4 vp = *reinterpret_cast<const uint4 *>(vc + (t0 + row) * HD + col);
                *reinterpret_cast<uint4 *>(&shK[row][col]) = kp;
                *reinterpret_cast<uint4 *>(&shV[row][col]) = vp;
            } else if constexpr (DType == kata::KvDtype::Int4) {
                const size_t byte_stride = HD >> 1;
                const uint8_t * kb = static_cast<const uint8_t *>(k_cache) +
                    kvh * n_ctx * byte_stride + (t0 + row) * byte_stride + (col >> 1);
                const uint8_t * vb = static_cast<const uint8_t *>(v_cache) +
                    kvh * n_ctx * byte_stride + (t0 + row) * byte_stride + (col >> 1);
                uint32_t kp, vp;
                __builtin_memcpy(&kp, kb, 4);
                __builtin_memcpy(&vp, vb, 4);
                const _Float16 ks = ksh[(t0 + row) * N_BLK + (col >> 5)];
                const _Float16 vs = vsh[(t0 + row) * N_BLK + (col >> 5)];
                float tk[8], tv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tk[i] = (static_cast<int>((kp >> (4 * i)) & 0x0Fu) - 8) *
                            static_cast<float>(ks);
                    tv[i] = (static_cast<int>((vp >> (4 * i)) & 0x0Fu) - 8) *
                            static_cast<float>(vs);
                }
                *reinterpret_cast<float4 *>(&shK[row][col]) = *reinterpret_cast<const float4 *>(tk);
                *reinterpret_cast<float4 *>(&shK[row][col + 4]) = *reinterpret_cast<const float4 *>(tk + 4);
                *reinterpret_cast<float4 *>(&shV[row][col]) = *reinterpret_cast<const float4 *>(tv);
                *reinterpret_cast<float4 *>(&shV[row][col + 4]) = *reinterpret_cast<const float4 *>(tv + 4);
            } else {
                const uint8_t * kb = static_cast<const uint8_t *>(k_cache) +
                    kvh * n_ctx * HD + (t0 + row) * HD + col;
                const uint8_t * vb = static_cast<const uint8_t *>(v_cache) +
                    kvh * n_ctx * HD + (t0 + row) * HD + col;
                uint64_t kp, vp;
                __builtin_memcpy(&kp, kb, 8);
                __builtin_memcpy(&vp, vb, 8);
                const _Float16 ks = ksh[(t0 + row) * N_BLK + (col >> 5)];
                const _Float16 vs = vsh[(t0 + row) * N_BLK + (col >> 5)];
                float tk[8], tv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int kq = static_cast<int8_t>((kp >> (8 * i)) & 0xFFu);
                    const int vq = static_cast<int8_t>((vp >> (8 * i)) & 0xFFu);
                    tk[i] = kq * static_cast<float>(ks);
                    tv[i] = vq * static_cast<float>(vs);
                }
                *reinterpret_cast<float4 *>(&shK[row][col]) = *reinterpret_cast<const float4 *>(tk);
                *reinterpret_cast<float4 *>(&shK[row][col + 4]) = *reinterpret_cast<const float4 *>(tk + 4);
                *reinterpret_cast<float4 *>(&shV[row][col]) = *reinterpret_cast<const float4 *>(tv);
                *reinterpret_cast<float4 *>(&shV[row][col + 4]) = *reinterpret_cast<const float4 *>(tv + 4);
            }
        }
        __syncthreads();
        if (active) {
            const size_t kv_len_w = pos0 + tok0 + tloc + 1;
            const size_t lim = (kv_len_w > t0)
                ? ((kv_len_w - t0 < n_keys) ? (kv_len_w - t0) : n_keys) : 0;
            for (size_t t = 0; t < lim; ++t) {
                float kv_[8], vv[8];
                if constexpr (DType == kata::KvDtype::Fp16) {
                    const uint4 kp = *reinterpret_cast<const uint4 *>(&shK[t][lane * 8]);
                    const uint4 vp = *reinterpret_cast<const uint4 *>(&shV[t][lane * 8]);
                    const _Float16 * kf = reinterpret_cast<const _Float16 *>(&kp);
                    const _Float16 * vf = reinterpret_cast<const _Float16 *>(&vp);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kv_[i] = static_cast<float>(kf[i]);
                        vv[i] = static_cast<float>(vf[i]);
                    }
                } else {
                    const float4 k0 = *reinterpret_cast<const float4 *>(&shK[t][lane * 8]);
                    const float4 k1 = *reinterpret_cast<const float4 *>(&shK[t][lane * 8 + 4]);
                    const float4 v0 = *reinterpret_cast<const float4 *>(&shV[t][lane * 8]);
                    const float4 v1 = *reinterpret_cast<const float4 *>(&shV[t][lane * 8 + 4]);
                    kv_[0] = k0.x; kv_[1] = k0.y; kv_[2] = k0.z; kv_[3] = k0.w;
                    kv_[4] = k1.x; kv_[5] = k1.y; kv_[6] = k1.z; kv_[7] = k1.w;
                    vv[0] = v0.x; vv[1] = v0.y; vv[2] = v0.z; vv[3] = v0.w;
                    vv[4] = v1.x; vv[5] = v1.y; vv[6] = v1.z; vv[7] = v1.w;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(qr[j][i], kv_[i], dot);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        dot += __shfl_xor_sync(0xffffffffull, dot, o, 32);
                    const float sc = dot * scale;
                    const float mn = fmaxf(mmax[j], sc);
                    const float alpha = expf(mmax[j] - mn);
                    const float p = expf(sc - mn);
                    lsum[j] = lsum[j] * alpha + p;
                    mmax[j] = mn;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = acc[j][i] * alpha + p * vv[i];
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        const float inv0 = lsum[0] > 0.0f ? 1.0f / lsum[0] : 0.0f;
        (void)inv0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float * o = out + ((tok0 + tloc) * n_heads + kvh * GROUP + pair * 4 + j) * HD + lane * 8;
            const float inv = lsum[j] > 0.0f ? 1.0f / lsum[j] : 0.0f;
            float4 a, b;
            a.x = acc[j][0] * inv; a.y = acc[j][1] * inv;
            a.z = acc[j][2] * inv; a.w = acc[j][3] * inv;
            b.x = acc[j][4] * inv; b.y = acc[j][5] * inv;
            b.z = acc[j][6] * inv; b.w = acc[j][7] * inv;
            *reinterpret_cast<float4 *>(o) = a;
            *reinterpret_cast<float4 *>(o + 4) = b;
        }
    }
}

template <kata::KvDtype DType, bool Sparse = false>
__global__ void attn_prefill_wave32_kernel(const float * __restrict__ q,
                                           const void * __restrict__ k_cache,
                                           const void * __restrict__ v_cache,
                                           size_t pos0, size_t m, size_t n_ctx,
                                           size_t n_heads, size_t n_kv_heads,
                                           size_t head_dim, float scale,
                                           float * __restrict__ out,
                                           const void * __restrict__ k_scales,
                                           const void * __restrict__ v_scales) {
    const size_t kvh = blockIdx.x;
    const size_t wave = threadIdx.x >> 5;
    const size_t lane = threadIdx.x & 31;
    const size_t tok0 = static_cast<size_t>(blockIdx.y) * 16;   // 16 tokens/block (2 per wave32)
    const size_t tok_a = tok0 + wave;
    const size_t tok_b = tok0 + 8 + wave;
    if (kvh >= n_kv_heads) return;

    const size_t group = n_heads / n_kv_heads;
    const size_t qh0 = kvh * group;
    const size_t d0 = lane;
    const size_t d1 = lane + 32;
    const bool has0 = d0 < head_dim;
    const bool has1 = d1 < head_dim;
    const bool active_a = (tok_a < m);
    const bool active_b = (tok_b < m);
    const size_t kv_len_a = active_a ? (pos0 + tok_a + 1) : 0;
    const size_t kv_len_b = active_b ? (pos0 + tok_b + 1) : 0;
    const size_t max_kv_len = pos0 + ((tok0 + 16 < m) ? (tok0 + 16) : m);

    const float * q_row_a = active_a ? (q + tok_a * n_heads * head_dim) : nullptr;
    const float * q_row_b = active_b ? (q + tok_b * n_heads * head_dim) : nullptr;
    float * out_row_a = active_a ? (out + tok_a * n_heads * head_dim) : nullptr;
    float * out_row_b = active_b ? (out + tok_b * n_heads * head_dim) : nullptr;
    const size_t head_off = kvh * n_ctx * head_dim;
    const size_t n_blk = head_dim >> 5;
    const size_t s_head_off = kvh * n_ctx * n_blk;

    float q0_a[8] = {}, q1_a[8] = {}, q0_b[8] = {}, q1_b[8] = {};
    float acc0_a[8] = {}, acc1_a[8] = {}, acc0_b[8] = {}, acc1_b[8] = {};
    float m_max_a[8], l_sum_a[8], m_max_b[8], l_sum_b[8];
    const float sl2 = scale * 1.4426950408889634f;   // scale * log2(e)
    for (size_t g = 0; g < group && g < 8; ++g) {
        q0_a[g] = (active_a && has0) ? q_row_a[(qh0 + g) * head_dim + d0] * sl2 : 0.0f;
        q1_a[g] = (active_a && has1) ? q_row_a[(qh0 + g) * head_dim + d1] * sl2 : 0.0f;
        q0_b[g] = (active_b && has0) ? q_row_b[(qh0 + g) * head_dim + d0] * sl2 : 0.0f;
        q1_b[g] = (active_b && has1) ? q_row_b[(qh0 + g) * head_dim + d1] * sl2 : 0.0f;
        m_max_a[g] = -1e30f; l_sum_a[g] = 0.0f;
        m_max_b[g] = -1e30f; l_sum_b[g] = 0.0f;
    }

    // EXP-0104 TileMix: FP16 LDS tiles (8.7 KB total -> 2x occupancy vs FP32 LDS).
    __shared__ _Float16 sk[32][68];
    __shared__ _Float16 sv[32][68];
    __shared__ float sk_mean[64];
    __shared__ float sv_mean[64];
    const size_t tid = threadIdx.x; // 0..255

    for (size_t t0 = 0; t0 < max_kv_len; t0 += 32) {
        if constexpr (DType == kata::KvDtype::Int4) {
            if (head_dim == 64) {
                const size_t r = tid >> 3;      // 0..31
                const size_t w = tid & 7;       // 0..7 (8 elements = 1 uint32_t)
                const size_t d = w << 3;        // 0, 8, ..., 56
                if (t0 + r < max_kv_len) {
                    const size_t b_head_off = kvh * n_ctx * 32;
                    const auto * kh32 = reinterpret_cast<const uint32_t *>(
                        static_cast<const uint8_t *>(k_cache) + b_head_off + (t0 + r) * 32);
                    const auto * vh32 = reinterpret_cast<const uint32_t *>(
                        static_cast<const uint8_t *>(v_cache) + b_head_off + (t0 + r) * 32);
                    const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
                    const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
                    const size_t s_idx = (t0 + r) * n_blk + (w >> 2);
                    const float ks = static_cast<float>(ksh[s_idx]);
                    const float vs = static_cast<float>(vsh[s_idx]);
                    const uint32_t kw = kh32[w];
                    const uint32_t vw = vh32[w];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t kb = (kw >> (b * 8)) & 0xFFu;
                        const uint32_t vb = (vw >> (b * 8)) & 0xFFu;
                        sk[r][d + b * 2 + 0] = static_cast<_Float16>(static_cast<float>(static_cast<int>(kb & 0x0Fu) - 8) * ks);
                        sk[r][d + b * 2 + 1] = static_cast<_Float16>(static_cast<float>(static_cast<int>(kb >> 4) - 8) * ks);
                        sv[r][d + b * 2 + 0] = static_cast<_Float16>(static_cast<float>(static_cast<int>(vb & 0x0Fu) - 8) * vs);
                        sv[r][d + b * 2 + 1] = static_cast<_Float16>(static_cast<float>(static_cast<int>(vb >> 4) - 8) * vs);
                    }
                }
                goto lds_loaded;
            }
        }
        for (size_t idx = tid; idx < 32 * head_dim; idx += 256) {
            const size_t r = (head_dim == 64) ? (idx >> 6) : (idx / head_dim);
            const size_t d = (head_dim == 64) ? (idx & 63) : (idx % head_dim);
            if (t0 + r < max_kv_len) {
                if constexpr (DType == kata::KvDtype::Fp32) {
                    const float * kh = static_cast<const float *>(k_cache) + head_off;
                    const float * vh = static_cast<const float *>(v_cache) + head_off;
                    sk[r][d] = static_cast<_Float16>(kh[(t0 + r) * head_dim + d]);
                    sv[r][d] = static_cast<_Float16>(vh[(t0 + r) * head_dim + d]);
                } else if constexpr (DType == kata::KvDtype::Fp16) {
                    const _Float16 * kh = static_cast<const _Float16 *>(k_cache) + head_off;
                    const _Float16 * vh = static_cast<const _Float16 *>(v_cache) + head_off;
                    sk[r][d] = kh[(t0 + r) * head_dim + d];
                    sv[r][d] = vh[(t0 + r) * head_dim + d];
                } else if constexpr (DType == kata::KvDtype::Int8) {
                    const int8_t * kh = static_cast<const int8_t *>(k_cache) + head_off;
                    const int8_t * vh = static_cast<const int8_t *>(v_cache) + head_off;
                    const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
                    const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
                    const size_t s_idx = (t0 + r) * n_blk + (d >> 5);
                    sk[r][d] = static_cast<_Float16>(static_cast<float>(kh[(t0 + r) * head_dim + d]) * static_cast<float>(ksh[s_idx]));
                    sv[r][d] = static_cast<_Float16>(static_cast<float>(vh[(t0 + r) * head_dim + d]) * static_cast<float>(vsh[s_idx]));
                } else if constexpr (DType == kata::KvDtype::Int4) {
                    const size_t byte_stride = head_dim >> 1;
                    const size_t b_head_off = kvh * n_ctx * byte_stride;
                    const uint8_t * kh = static_cast<const uint8_t *>(k_cache) + b_head_off;
                    const uint8_t * vh = static_cast<const uint8_t *>(v_cache) + b_head_off;
                    const _Float16 * ksh = static_cast<const _Float16 *>(k_scales) + s_head_off;
                    const _Float16 * vsh = static_cast<const _Float16 *>(v_scales) + s_head_off;
                    const size_t s_idx = (t0 + r) * n_blk + (d >> 5);
                    const uint8_t kb = kh[(t0 + r) * byte_stride + (d >> 1)];
                    const uint8_t vb = vh[(t0 + r) * byte_stride + (d >> 1)];
                    const int kq = static_cast<int>((d & 1) ? (kb >> 4) : (kb & 0x0F)) - 8;
                    const int vq = static_cast<int>((d & 1) ? (vb >> 4) : (vb & 0x0F)) - 8;
                    sk[r][d] = static_cast<_Float16>(static_cast<float>(kq) * static_cast<float>(ksh[s_idx]));
                    sv[r][d] = static_cast<_Float16>(static_cast<float>(vq) * static_cast<float>(vsh[s_idx]));
                }
            }
        }
        lds_loaded:
        __syncthreads();

        if constexpr (Sparse) {
            if (tid < head_dim) {
                float km = 0.0f, vm = 0.0f;
                for (int r = 0; r < 32; ++r) {
                    km += static_cast<float>(sk[r][tid]);
                    vm += static_cast<float>(sv[r][tid]);
                }
                sk_mean[tid] = km * (1.0f / 32.0f);
                sv_mean[tid] = vm * (1.0f / 32.0f);
            }
            __syncthreads();
        }

        const size_t limit_a = (t0 + 32 <= kv_len_a) ? 32 : ((kv_len_a > t0) ? (kv_len_a - t0) : 0);
        const size_t limit_b = (t0 + 32 <= kv_len_b) ? 32 : ((kv_len_b > t0) ? (kv_len_b - t0) : 0);
        const size_t limit = (limit_a > limit_b) ? limit_a : limit_b;
        if constexpr (Sparse) {
            if (limit_a == 32 && limit_b == 32 && kv_len_a >= 512) {
                const float km0 = has0 ? sk_mean[d0] : 0.0f;
                const float km1 = has1 ? sk_mean[d1] : 0.0f;
                const float vm0 = has0 ? sv_mean[d0] : 0.0f;
                const float vm1 = has1 ? sv_mean[d1] : 0.0f;
                for (size_t g = 0; g < group && g < 8; ++g) {
                    float mdot_a = q0_a[g] * km0 + q1_a[g] * km1;
                    float mdot_b = q0_b[g] * km0 + q1_b[g] * km1;
                    for (int off = 16; off > 0; off >>= 1) {
                        mdot_a += __shfl_xor_sync(0xffffffffull, mdot_a, off, 32);
                        mdot_b += __shfl_xor_sync(0xffffffffull, mdot_b, off, 32);
                    }
                    const bool skip_a = (l_sum_a[g] > 0.0f && mdot_a < m_max_a[g] - 12.0f);
                    const bool skip_b = (l_sum_b[g] > 0.0f && mdot_b < m_max_b[g] - 12.0f);
                    if (skip_a && skip_b) {
                        const float ma = fmaxf(m_max_a[g], mdot_a);
                        const float aa = exp2f(m_max_a[g] - ma);
                        const float pa = 32.0f * exp2f(mdot_a - ma);
                        l_sum_a[g] = l_sum_a[g] * aa + pa;
                        m_max_a[g] = ma;
                        acc0_a[g] = acc0_a[g] * aa + pa * vm0;
                        acc1_a[g] = acc1_a[g] * aa + pa * vm1;

                        const float mb = fmaxf(m_max_b[g], mdot_b);
                        const float ab = exp2f(m_max_b[g] - mb);
                        const float pb = 32.0f * exp2f(mdot_b - mb);
                        l_sum_b[g] = l_sum_b[g] * ab + pb;
                        m_max_b[g] = mb;
                        acc0_b[g] = acc0_b[g] * ab + pb * vm0;
                        acc1_b[g] = acc1_b[g] * ab + pb * vm1;
                    } else {
                        for (size_t j = 0; j < 32; ++j) {
                            const float k0 = has0 ? static_cast<float>(sk[j][d0]) : 0.0f;
                            const float k1 = has1 ? static_cast<float>(sk[j][d1]) : 0.0f;
                            const float v0 = has0 ? static_cast<float>(sv[j][d0]) : 0.0f;
                            const float v1 = has1 ? static_cast<float>(sv[j][d1]) : 0.0f;
                            float da = q0_a[g] * k0 + q1_a[g] * k1;
                            float db = q0_b[g] * k0 + q1_b[g] * k1;
                            for (int off = 16; off > 0; off >>= 1) {
                                da += __shfl_xor_sync(0xffffffffull, da, off, 32);
                                db += __shfl_xor_sync(0xffffffffull, db, off, 32);
                            }
                            const float ma = fmaxf(m_max_a[g], da);
                            const float aa = (l_sum_a[g] > 0.0f) ? exp2f(m_max_a[g] - ma) : 0.0f;
                            const float pa = exp2f(da - ma);
                            l_sum_a[g] = l_sum_a[g] * aa + pa;
                            m_max_a[g] = ma;
                            acc0_a[g] = acc0_a[g] * aa + pa * v0;
                            acc1_a[g] = acc1_a[g] * aa + pa * v1;

                            const float mb = fmaxf(m_max_b[g], db);
                            const float ab = (l_sum_b[g] > 0.0f) ? exp2f(m_max_b[g] - mb) : 0.0f;
                            const float pb = exp2f(db - mb);
                            l_sum_b[g] = l_sum_b[g] * ab + pb;
                            m_max_b[g] = mb;
                            acc0_b[g] = acc0_b[g] * ab + pb * v0;
                            acc1_b[g] = acc1_b[g] * ab + pb * v1;
                        }
                    }
                }
                __syncthreads();
                continue;
            }
        }
        for (size_t j = 0; j < limit; ++j) {
            const float k0 = has0 ? static_cast<float>(sk[j][d0]) : 0.0f;
            const float k1 = has1 ? static_cast<float>(sk[j][d1]) : 0.0f;
            const float v0 = has0 ? static_cast<float>(sv[j][d0]) : 0.0f;
            const float v1 = has1 ? static_cast<float>(sv[j][d1]) : 0.0f;
            for (size_t g = 0; g < group && g < 8; ++g) {
                float da = q0_a[g] * k0 + q1_a[g] * k1;
                float db = q0_b[g] * k0 + q1_b[g] * k1;
                for (int off = 16; off > 0; off >>= 1) {
                    da += __shfl_xor_sync(0xffffffffull, da, off, 32);
                    db += __shfl_xor_sync(0xffffffffull, db, off, 32);
                }
                if (j < limit_a) {
                    const float ma = fmaxf(m_max_a[g], da);
                    const float aa = (l_sum_a[g] > 0.0f) ? exp2f(m_max_a[g] - ma) : 0.0f;
                    const float pa = exp2f(da - ma);
                    l_sum_a[g] = l_sum_a[g] * aa + pa;
                    m_max_a[g] = ma;
                    acc0_a[g] = acc0_a[g] * aa + pa * v0;
                    acc1_a[g] = acc1_a[g] * aa + pa * v1;
                }
                if (j < limit_b) {
                    const float mb = fmaxf(m_max_b[g], db);
                    const float ab = (l_sum_b[g] > 0.0f) ? exp2f(m_max_b[g] - mb) : 0.0f;
                    const float pb = exp2f(db - mb);
                    l_sum_b[g] = l_sum_b[g] * ab + pb;
                    m_max_b[g] = mb;
                    acc0_b[g] = acc0_b[g] * ab + pb * v0;
                    acc1_b[g] = acc1_b[g] * ab + pb * v1;
                }
            }
        }
        __syncthreads();
    }

    if (active_a) {
        for (size_t g = 0; g < group && g < 8; ++g) {
            const float inv_l = (l_sum_a[g] > 0.0f) ? (1.0f / l_sum_a[g]) : 0.0f;
            if (has0) out_row_a[(qh0 + g) * head_dim + d0] = acc0_a[g] * inv_l;
            if (has1) out_row_a[(qh0 + g) * head_dim + d1] = acc1_a[g] * inv_l;
        }
    }
    if (active_b) {
        for (size_t g = 0; g < group && g < 8; ++g) {
            const float inv_l = (l_sum_b[g] > 0.0f) ? (1.0f / l_sum_b[g]) : 0.0f;
            if (has0) out_row_b[(qh0 + g) * head_dim + d0] = acc0_b[g] * inv_l;
            if (has1) out_row_b[(qh0 + g) * head_dim + d1] = acc1_b[g] * inv_l;
        }
    }
}

__global__ void shortconv_prefill_kernel(const float * __restrict__ bcx,
                                         float * __restrict__ hist,
                                         const float * __restrict__ kern,
                                         size_t m, size_t d_conv, size_t nc,
                                         float * __restrict__ out,
                                         float * __restrict__ hist_ring,
                                         size_t hist_tok_stride,
                                         size_t layer_idx) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= nc) return;

    float h0 = hist[0 * nc + e];
    float h1 = (d_conv > 1) ? hist[1 * nc + e] : 0.0f;
    const float k0 = kern[e * (d_conv + 1) + 0];
    const float k1 = (d_conv > 1) ? kern[e * (d_conv + 1) + 1] : 0.0f;
    const float k2 = kern[e * (d_conv + 1) + d_conv];

    for (size_t tok = 0; tok < m; ++tok) {
        const float * row = bcx + tok * 3 * nc;
        const float bxe = row[e] * row[2 * nc + e];
        const float sum = (d_conv == 2)
            ? (k0 * h0 + k1 * h1 + k2 * bxe)
            : (k0 * h0 + k2 * bxe);
        out[tok * nc + e] = row[nc + e] * sum;
        if (d_conv == 2) { h0 = h1; h1 = bxe; }
        else { h0 = bxe; }
        if (hist_ring) {
            float * dst = hist_ring + tok * hist_tok_stride + layer_idx * d_conv * nc;
            dst[0 * nc + e] = h0;
            if (d_conv > 1) dst[1 * nc + e] = h1;
        }
    }
    hist[0 * nc + e] = h0;
    if (d_conv > 1) hist[1 * nc + e] = h1;
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define KATA_HAS_WMMA 1
#else
#define KATA_HAS_WMMA 0
#endif

using wmma_fp16x16 = _Float16 __attribute__((ext_vector_type(16)));
using wmma_fp32x8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_fp32x8 wmma_f16_16x16x16(wmma_fp16x16 a, wmma_fp16x16 b, wmma_fp32x8 c) {
#if KATA_HAS_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ void wmma_load_a_f32(
        _Float16 sa[32][40], const float * __restrict__ x,
        const uint32_t * __restrict__ d_tok, size_t off,
        int tok0, int m, int cols, int k_off, int tid) {
    const int t = tid >> 2;
    const int c0 = (tid & 3) * 8;
    if (tok0 + t < m) {
        const size_t src_tok = d_tok ? static_cast<size_t>(d_tok[off + tok0 + t]) : static_cast<size_t>(tok0 + t);
        const float4 v0 = *reinterpret_cast<const float4 *>(x + src_tok * cols + k_off + c0);
        const float4 v1 = *reinterpret_cast<const float4 *>(x + src_tok * cols + k_off + c0 + 4);
        sa[t][c0 + 0] = static_cast<_Float16>(v0.x);
        sa[t][c0 + 1] = static_cast<_Float16>(v0.y);
        sa[t][c0 + 2] = static_cast<_Float16>(v0.z);
        sa[t][c0 + 3] = static_cast<_Float16>(v0.w);
        sa[t][c0 + 4] = static_cast<_Float16>(v1.x);
        sa[t][c0 + 5] = static_cast<_Float16>(v1.y);
        sa[t][c0 + 6] = static_cast<_Float16>(v1.z);
        sa[t][c0 + 7] = static_cast<_Float16>(v1.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sa[t][c0 + i] = static_cast<_Float16>(0.0f);
    }
}

__device__ __forceinline__ void wmma_step_32x64x32(
        _Float16 sa[32][40], _Float16 sb[64][40],
        wmma_fp32x8 & c0, wmma_fp32x8 & c1,
        int wave, int lane) {
    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int a_row = m_tile + (lane & 15);
    const int b_row0 = n_tile + (lane & 15);
    const int b_row1 = b_row0 + 16;
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
        wmma_fp16x16 af, b0f, b1f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            af[i]  = sa[a_row][kk + i];
            b0f[i] = sb[b_row0][kk + i];
            b1f[i] = sb[b_row1][kk + i];
        }
        c0 = wmma_f16_16x16x16(af, b0f, c0);
        c1 = wmma_f16_16x16x16(af, b1f, c1);
    }
}

__device__ __forceinline__ void gemm_q4_K_wmma_f32_device(
        const kata::block_q4_K * __restrict__ w,
        const float * __restrict__ x,
        const uint32_t * __restrict__ d_tok, size_t off,
        float * __restrict__ out,
        int rows, int nb, int m, int row0, int tok0) {
    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r = tid >> 1;
    const int half = tid & 1;
    const bool valid_r = (row0 + r < rows);

    for (int bb = 0; bb < nb; ++bb) {
        const float wd = valid_r ? f16_dev(w[static_cast<size_t>(row0 + r) * nb + bb].d) : 0.0f;
        const float wdmin = valid_r ? f16_dev(w[static_cast<size_t>(row0 + r) * nb + bb].dmin) : 0.0f;
        const unsigned char * sc_ptr = valid_r ? w[static_cast<size_t>(row0 + r) * nb + bb].scales : nullptr;
        const unsigned char * qs_ptr = valid_r ? w[static_cast<size_t>(row0 + r) * nb + bb].qs : nullptr;

        for (int p = 0; p < 4; ++p) {
            unsigned char sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            uint4 qv = {0, 0, 0, 0};
            if (valid_r) {
                scale_min_dev(2 * p + 0, sc_ptr, &sc0, &mn0);
                scale_min_dev(2 * p + 1, sc_ptr, &sc1, &mn1);
                qv = *reinterpret_cast<const uint4 *>(qs_ptr + 32 * p + 16 * half);
            }
            const unsigned int * qp = reinterpret_cast<const unsigned int *>(&qv);

            // sub = 0 (lo nibbles -> 32 elements)
            wmma_load_a_f32(sa, x, d_tok, off, tok0, m, cols, bb * 256 + p * 64, tid);
            if (valid_r) {
                const float fs = wd * static_cast<float>(sc0);
                const float fm = wdmin * static_cast<float>(mn0);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b)) & 0x0fu);
                        sb[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q) - fm);
                    }
                }
            }
            __syncthreads();
            wmma_step_32x64x32(sa, sb, c0, c1, wave, lane);
            __syncthreads();

            // sub = 1 (hi nibbles -> 32 elements)
            wmma_load_a_f32(sa, x, d_tok, off, tok0, m, cols, bb * 256 + p * 64 + 32, tid);
            if (valid_r) {
                const float fs = wd * static_cast<float>(sc1);
                const float fm = wdmin * static_cast<float>(mn1);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b + 4)) & 0x0fu);
                        sb[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q) - fm);
                    }
                }
            }
            __syncthreads();
            wmma_step_32x64x32(sa, sb, c0, c1, wave, lane);
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__device__ __forceinline__ void gemm_q6_K_wmma_f32_device(
        const kata::block_q6_K * __restrict__ w,
        const float * __restrict__ x,
        const uint32_t * __restrict__ d_tok, size_t off,
        float * __restrict__ out,
        int rows, int nb, int m, int row0, int tok0) {
    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r = tid >> 1;
    const int h2 = tid & 1; // 0: 0..15, 1: 16..31
    const bool valid_r = (row0 + r < rows);

    for (int bb = 0; bb < nb; ++bb) {
        const kata::block_q6_K * blk = valid_r ? &w[static_cast<size_t>(row0 + r) * nb + bb] : nullptr;
        const float wd = valid_r ? f16_dev(blk->d) : 0.0f;

        for (int step = 0; step < 8; ++step) {
            const int half = step >> 2;
            const int qc = step & 3;
            wmma_load_a_f32(sa, x, d_tok, off, tok0, m, cols, bb * 256 + step * 32, tid);
            if (valid_r) {
                const int ql_off = half * 64 + ((qc & 1) ? 32 : 0) + h2 * 16;
                const int qh_off = half * 32 + h2 * 16;
                const int sc_idx = half * 8 + qc * 2 + h2;
                const float fs = wd * static_cast<float>(blk->scales[sc_idx]);
                const int q_hi_shift = (qc >= 2) ? 4 : 0;
                const int qh_shift = qc * 2;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const unsigned int qlb = blk->ql[ql_off + i];
                    const unsigned int qhb = blk->qh[qh_off + i];
                    const int q = static_cast<int>(((qlb >> q_hi_shift) & 0x0fu) | (((qhb >> qh_shift) & 3u) << 4)) - 32;
                    sb[r][h2 * 16 + i] = static_cast<_Float16>(fs * static_cast<float>(q));
                }
            }
            __syncthreads();
            wmma_step_32x64x32(sa, sb, c0, c1, wave, lane);
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__global__ void gemm_q4_K_wmma_f32_kernel(const kata::block_q4_K * __restrict__ w,
                                          const float * __restrict__ x,
                                          float * __restrict__ out,
                                          int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;
    gemm_q4_K_wmma_f32_device(w, x, nullptr, 0, out, rows, nb, m, row0, tok0);
}

__global__ void gemm_q6_K_wmma_f32_kernel(const kata::block_q6_K * __restrict__ w,
                                          const float * __restrict__ x,
                                          float * __restrict__ out,
                                          int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;
    gemm_q6_K_wmma_f32_device(w, x, nullptr, 0, out, rows, nb, m, row0, tok0);
}

__global__ void moe_gemm_q4_K_wmma_f32_kernel(const void * const * __restrict__ w_ptrs,
                                              const float * __restrict__ x_all,
                                              const uint32_t * __restrict__ d_tok,
                                              float * __restrict__ out_all,
                                              const uint32_t * __restrict__ d_offsets,
                                              const uint32_t * __restrict__ d_counts,
                                              int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q4_K *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;
    const float * x_base = d_tok ? x_all : (x_all + off * nb * kata::QK_K);
    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        gemm_q4_K_wmma_f32_device(w, x_base, d_tok, off, out_all + off * rows, rows, nb, m, row0, tok0);
    }
}

__global__ void moe_gemm_q6_K_wmma_f32_kernel(const void * const * __restrict__ w_ptrs,
                                              const float * __restrict__ x_all,
                                              const uint32_t * __restrict__ d_tok,
                                              float * __restrict__ out_all,
                                              const uint32_t * __restrict__ d_offsets,
                                              const uint32_t * __restrict__ d_counts,
                                              int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q6_K *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;
    const float * x_base = d_tok ? x_all : (x_all + off * nb * kata::QK_K);
    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        gemm_q6_K_wmma_f32_device(w, x_base, d_tok, off, out_all + off * rows, rows, nb, m, row0, tok0);
    }
}

__device__ inline void gemm_gpu_q4_K_wmma_f32_device(const kata::GpuQ4KBlock * __restrict__ w,
                                                     const float * __restrict__ x,
                                                     const uint32_t * __restrict__ d_tok,
                                                     size_t tok_off,
                                                     float * __restrict__ out,
                                                     int rows, int nb, int m,
                                                     int row0, int tok0) {
    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;
    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = tid >> 1;
    const int half = tid & 1;
    const bool valid_r = (row0 + r < rows);

    for (int bb = 0; bb < nb; ++bb) {
        const kata::GpuQ4KBlock * blk_p = valid_r ? (w + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
        for (int p = 0; p < 4; ++p) {
            float fs0 = 0.0f, fm0 = 0.0f, fs1 = 0.0f, fm1 = 0.0f;
            uint4 qv = {0, 0, 0, 0};
            if (valid_r) {
                fs0 = f16_dev(blk_p->fs[2 * p + 0]);
                fm0 = f16_dev(blk_p->fm[2 * p + 0]);
                fs1 = f16_dev(blk_p->fs[2 * p + 1]);
                fm1 = f16_dev(blk_p->fm[2 * p + 1]);
                qv = *reinterpret_cast<const uint4 *>(blk_p->qs + 32 * p + 16 * half);
            }
            const unsigned int * qp = reinterpret_cast<const unsigned int *>(&qv);

            wmma_load_a_f32(sa, x, d_tok, tok_off, tok0, m, cols, bb * 256 + p * 64, tid);
            if (valid_r) {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b)) & 0x0fu);
                        sb[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(fs0 * static_cast<float>(q) - fm0);
                    }
                }
            }
            __syncthreads();
            wmma_step_32x64x32(sa, sb, c0, c1, wave, lane);
            __syncthreads();

            wmma_load_a_f32(sa, x, d_tok, tok_off, tok0, m, cols, bb * 256 + p * 64 + 32, tid);
            if (valid_r) {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b + 4)) & 0x0fu);
                        sb[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(fs1 * static_cast<float>(q) - fm1);
                    }
                }
            }
            __syncthreads();
            wmma_step_32x64x32(sa, sb, c0, c1, wave, lane);
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__device__ inline void gemm_gpu_q6_K_wmma_f32_device(const kata::GpuQ6KBlock * __restrict__ w,
                                                     const float * __restrict__ x,
                                                     const uint32_t * __restrict__ d_tok,
                                                     size_t tok_off,
                                                     float * __restrict__ out,
                                                     int rows, int nb, int m,
                                                     int row0, int tok0) {
    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;
    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r = tid >> 1;
    const int half = tid & 1;
    const bool valid_r = (row0 + r < rows);

    for (int bb = 0; bb < nb; ++bb) {
        const kata::GpuQ6KBlock * blk_p = valid_r ? (w + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
        for (int p = 0; p < 8; ++p) {
            wmma_load_a_f32(sa, x, d_tok, tok_off, tok0, m, cols, bb * 256 + p * 32, tid);
            if (valid_r) {
                const float fs = f16_dev(blk_p->fs[2 * p + half]);
                const uint4 qv = *reinterpret_cast<const uint4 *>(blk_p->qs + 32 * p + 16 * half);
                const unsigned int * qp = reinterpret_cast<const unsigned int *>(&qv);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>(static_cast<signed char>((word >> (8 * b)) & 0xffu));
                        sb[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q));
                    }
                }
            }
            __syncthreads();
            wmma_step_32x64x32(sa, sb, c0, c1, wave, lane);
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__global__ void gemm_gpu_q4_K_wmma_f32_kernel(const kata::GpuQ4KBlock * __restrict__ w,
                                              const float * __restrict__ x,
                                              float * __restrict__ out,
                                              int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;
    gemm_gpu_q4_K_wmma_f32_device(w, x, nullptr, 0, out, rows, nb, m, row0, tok0);
}

__global__ void gemm_gpu_q6_K_wmma_f32_kernel(const kata::GpuQ6KBlock * __restrict__ w,
                                              const float * __restrict__ x,
                                              float * __restrict__ out,
                                              int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;
    gemm_gpu_q6_K_wmma_f32_device(w, x, nullptr, 0, out, rows, nb, m, row0, tok0);
}

__global__ void moe_gemm_gpu_q4_K_wmma_f32_kernel(const void * const * __restrict__ w_ptrs,
                                                  const float * __restrict__ x_all,
                                                  const uint32_t * __restrict__ d_tok,
                                                  float * __restrict__ out_all,
                                                  const uint32_t * __restrict__ d_offsets,
                                                  const uint32_t * __restrict__ d_counts,
                                                  int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::GpuQ4KBlock *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;
    const float * x_base = d_tok ? x_all : (x_all + off * nb * kata::QK_K);
    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        gemm_gpu_q4_K_wmma_f32_device(w, x_base, d_tok, off, out_all + off * rows, rows, nb, m, row0, tok0);
    }
}

__global__ void moe_gemm_gpu_q6_K_wmma_f32_kernel(const void * const * __restrict__ w_ptrs,
                                                  const float * __restrict__ x_all,
                                                  const uint32_t * __restrict__ d_tok,
                                                  float * __restrict__ out_all,
                                                  const uint32_t * __restrict__ d_offsets,
                                                  const uint32_t * __restrict__ d_counts,
                                                  int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::GpuQ6KBlock *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;
    const float * x_base = d_tok ? x_all : (x_all + off * nb * kata::QK_K);
    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        gemm_gpu_q6_K_wmma_f32_device(w, x_base, d_tok, off, out_all + off * rows, rows, nb, m, row0, tok0);
    }
}

// BM=64, BN=64, BK=32 (256 threads = 8 waves, each wave computes 16x32)
__global__ void gemm_q4_K_wmma64_f32_kernel(const kata::block_q4_K * __restrict__ w,
                                            const float * __restrict__ x,
                                            float * __restrict__ out,
                                            int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    // 256 threads load 64 rows x 32 elems -> 4 threads per row, 8 elems (4 bytes) per thread
    const int r = tid >> 2;
    const int q4_seg = tid & 3; // 0..3 -> 8 elements each
    const bool valid_r = (row0 + r < rows);

    const int ta = tid >> 2;        // 0..63
    const int ca0 = (tid & 3) * 8;  // 0, 8, 16, 24
    const bool valid_ta = (tok0 + ta < m);

    for (int bb = 0; bb < nb; ++bb) {
        const float wd = valid_r ? f16_dev(w[static_cast<size_t>(row0 + r) * nb + bb].d) : 0.0f;
        const float wdmin = valid_r ? f16_dev(w[static_cast<size_t>(row0 + r) * nb + bb].dmin) : 0.0f;
        const unsigned char * sc_ptr = valid_r ? w[static_cast<size_t>(row0 + r) * nb + bb].scales : nullptr;
        const unsigned char * qs_ptr = valid_r ? w[static_cast<size_t>(row0 + r) * nb + bb].qs : nullptr;

        for (int p = 0; p < 4; ++p) {
            unsigned char sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            uint2 qv = {0, 0};
            if (valid_r) {
                scale_min_dev(2 * p + 0, sc_ptr, &sc0, &mn0);
                scale_min_dev(2 * p + 1, sc_ptr, &sc1, &mn1);
                qv = *reinterpret_cast<const uint2 *>(qs_ptr + 32 * p + 8 * q4_seg);
            }
            const unsigned int * qp = reinterpret_cast<const unsigned int *>(&qv);

            // sub = 0
            if (valid_ta) {
                const int k_off = bb * 256 + p * 64 + ca0;
                const float4 v0 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off);
                const float4 v1 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off + 4);
                sa[ta][ca0 + 0] = static_cast<_Float16>(v0.x); sa[ta][ca0 + 1] = static_cast<_Float16>(v0.y);
                sa[ta][ca0 + 2] = static_cast<_Float16>(v0.z); sa[ta][ca0 + 3] = static_cast<_Float16>(v0.w);
                sa[ta][ca0 + 4] = static_cast<_Float16>(v1.x); sa[ta][ca0 + 5] = static_cast<_Float16>(v1.y);
                sa[ta][ca0 + 6] = static_cast<_Float16>(v1.z); sa[ta][ca0 + 7] = static_cast<_Float16>(v1.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sa[ta][ca0 + i] = static_cast<_Float16>(0.0f);
            }
            if (valid_r) {
                const float fs = wd * static_cast<float>(sc0);
                const float fm = wdmin * static_cast<float>(mn0);
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b)) & 0x0fu);
                        sb[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q) - fm);
                    }
                }
            }
            __syncthreads();
            {
                const int m_tile = (wave >> 1) * 16;
                const int n_tile = (wave & 1) * 32;
                const int a_row = m_tile + (lane & 15);
                const int b_row0 = n_tile + (lane & 15);
                const int b_row1 = b_row0 + 16;
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma_fp16x16 af, b0f, b1f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                    }
                    c0 = wmma_f16_16x16x16(af, b0f, c0);
                    c1 = wmma_f16_16x16x16(af, b1f, c1);
                }
            }
            __syncthreads();

            // sub = 1
            if (valid_ta) {
                const int k_off = bb * 256 + p * 64 + 32 + ca0;
                const float4 v0 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off);
                const float4 v1 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off + 4);
                sa[ta][ca0 + 0] = static_cast<_Float16>(v0.x); sa[ta][ca0 + 1] = static_cast<_Float16>(v0.y);
                sa[ta][ca0 + 2] = static_cast<_Float16>(v0.z); sa[ta][ca0 + 3] = static_cast<_Float16>(v0.w);
                sa[ta][ca0 + 4] = static_cast<_Float16>(v1.x); sa[ta][ca0 + 5] = static_cast<_Float16>(v1.y);
                sa[ta][ca0 + 6] = static_cast<_Float16>(v1.z); sa[ta][ca0 + 7] = static_cast<_Float16>(v1.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sa[ta][ca0 + i] = static_cast<_Float16>(0.0f);
            }
            if (valid_r) {
                const float fs = wd * static_cast<float>(sc1);
                const float fm = wdmin * static_cast<float>(mn1);
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b + 4)) & 0x0fu);
                        sb[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q) - fm);
                    }
                }
            }
            __syncthreads();
            {
                const int m_tile = (wave >> 1) * 16;
                const int n_tile = (wave & 1) * 32;
                const int a_row = m_tile + (lane & 15);
                const int b_row0 = n_tile + (lane & 15);
                const int b_row1 = b_row0 + 16;
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma_fp16x16 af, b0f, b1f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                    }
                    c0 = wmma_f16_16x16x16(af, b0f, c0);
                    c1 = wmma_f16_16x16x16(af, b1f, c1);
                }
            }
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__global__ void gemm_gpu_q4_K_wmma64_f32_kernel(const kata::GpuQ4KBlock * __restrict__ w,
                                                const float * __restrict__ x,
                                                float * __restrict__ out,
                                                int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r = tid >> 2;
    const int q4_seg = tid & 3;
    const bool valid_r = (row0 + r < rows);

    const int ta = tid >> 2;
    const int ca0 = (tid & 3) * 8;
    const bool valid_ta = (tok0 + ta < m);

    for (int bb = 0; bb < nb; ++bb) {
        const kata::GpuQ4KBlock * blk_p = valid_r ? (w + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
        for (int p = 0; p < 4; ++p) {
            float fs0 = 0.0f, fm0 = 0.0f, fs1 = 0.0f, fm1 = 0.0f;
            uint2 qv = {0, 0};
            if (valid_r) {
                fs0 = f16_dev(blk_p->fs[2 * p + 0]);
                fm0 = f16_dev(blk_p->fm[2 * p + 0]);
                fs1 = f16_dev(blk_p->fs[2 * p + 1]);
                fm1 = f16_dev(blk_p->fm[2 * p + 1]);
                qv = *reinterpret_cast<const uint2 *>(blk_p->qs + 32 * p + 8 * q4_seg);
            }
            const unsigned int * qp = reinterpret_cast<const unsigned int *>(&qv);

            // sub = 0
            if (valid_ta) {
                const int k_off = bb * 256 + p * 64 + ca0;
                const float4 v0 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off);
                const float4 v1 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off + 4);
                sa[ta][ca0 + 0] = static_cast<_Float16>(v0.x); sa[ta][ca0 + 1] = static_cast<_Float16>(v0.y);
                sa[ta][ca0 + 2] = static_cast<_Float16>(v0.z); sa[ta][ca0 + 3] = static_cast<_Float16>(v0.w);
                sa[ta][ca0 + 4] = static_cast<_Float16>(v1.x); sa[ta][ca0 + 5] = static_cast<_Float16>(v1.y);
                sa[ta][ca0 + 6] = static_cast<_Float16>(v1.z); sa[ta][ca0 + 7] = static_cast<_Float16>(v1.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sa[ta][ca0 + i] = static_cast<_Float16>(0.0f);
            }
            if (valid_r) {
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b)) & 0x0fu);
                        sb[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs0 * static_cast<float>(q) - fm0);
                    }
                }
            }
            __syncthreads();
            {
                const int m_tile = (wave >> 1) * 16;
                const int n_tile = (wave & 1) * 32;
                const int a_row = m_tile + (lane & 15);
                const int b_row0 = n_tile + (lane & 15);
                const int b_row1 = b_row0 + 16;
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma_fp16x16 af, b0f, b1f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                    }
                    c0 = wmma_f16_16x16x16(af, b0f, c0);
                    c1 = wmma_f16_16x16x16(af, b1f, c1);
                }
            }
            __syncthreads();

            // sub = 1
            if (valid_ta) {
                const int k_off = bb * 256 + p * 64 + 32 + ca0;
                const float4 v0 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off);
                const float4 v1 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off + 4);
                sa[ta][ca0 + 0] = static_cast<_Float16>(v0.x); sa[ta][ca0 + 1] = static_cast<_Float16>(v0.y);
                sa[ta][ca0 + 2] = static_cast<_Float16>(v0.z); sa[ta][ca0 + 3] = static_cast<_Float16>(v0.w);
                sa[ta][ca0 + 4] = static_cast<_Float16>(v1.x); sa[ta][ca0 + 5] = static_cast<_Float16>(v1.y);
                sa[ta][ca0 + 6] = static_cast<_Float16>(v1.z); sa[ta][ca0 + 7] = static_cast<_Float16>(v1.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sa[ta][ca0 + i] = static_cast<_Float16>(0.0f);
            }
            if (valid_r) {
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>((word >> (8 * b + 4)) & 0x0fu);
                        sb[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs1 * static_cast<float>(q) - fm1);
                    }
                }
            }
            __syncthreads();
            {
                const int m_tile = (wave >> 1) * 16;
                const int n_tile = (wave & 1) * 32;
                const int a_row = m_tile + (lane & 15);
                const int b_row0 = n_tile + (lane & 15);
                const int b_row1 = b_row0 + 16;
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma_fp16x16 af, b0f, b1f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                    }
                    c0 = wmma_f16_16x16x16(af, b0f, c0);
                    c1 = wmma_f16_16x16x16(af, b1f, c1);
                }
            }
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__global__ void gemm_gpu_q6_K_wmma64_f32_kernel(const kata::GpuQ6KBlock * __restrict__ w,
                                                const float * __restrict__ x,
                                                float * __restrict__ out,
                                                int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r = tid >> 2;
    const int q_seg = tid & 3;
    const bool valid_r = (row0 + r < rows);

    const int ta = tid >> 2;
    const int ca0 = (tid & 3) * 8;
    const bool valid_ta = (tok0 + ta < m);

    for (int bb = 0; bb < nb; ++bb) {
        const kata::GpuQ6KBlock * blk_p = valid_r ? (w + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
        for (int p = 0; p < 8; ++p) {
            if (valid_ta) {
                const int k_off = bb * 256 + p * 32 + ca0;
                const float4 v0 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off);
                const float4 v1 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off + 4);
                sa[ta][ca0 + 0] = static_cast<_Float16>(v0.x); sa[ta][ca0 + 1] = static_cast<_Float16>(v0.y);
                sa[ta][ca0 + 2] = static_cast<_Float16>(v0.z); sa[ta][ca0 + 3] = static_cast<_Float16>(v0.w);
                sa[ta][ca0 + 4] = static_cast<_Float16>(v1.x); sa[ta][ca0 + 5] = static_cast<_Float16>(v1.y);
                sa[ta][ca0 + 6] = static_cast<_Float16>(v1.z); sa[ta][ca0 + 7] = static_cast<_Float16>(v1.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sa[ta][ca0 + i] = static_cast<_Float16>(0.0f);
            }
            if (valid_r) {
                const float fs = f16_dev(blk_p->fs[2 * p + (q_seg >> 1)]);
                const uint2 qv = *reinterpret_cast<const uint2 *>(blk_p->qs + 32 * p + 8 * q_seg);
                const unsigned int * qp = reinterpret_cast<const unsigned int *>(&qv);
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const unsigned int word = qp[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q = static_cast<int>(static_cast<signed char>((word >> (8 * b)) & 0xffu));
                        sb[r][q_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q));
                    }
                }
            }
            __syncthreads();
            {
                const int m_tile = (wave >> 1) * 16;
                const int n_tile = (wave & 1) * 32;
                const int a_row = m_tile + (lane & 15);
                const int b_row0 = n_tile + (lane & 15);
                const int b_row1 = b_row0 + 16;
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma_fp16x16 af, b0f, b1f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                    }
                    c0 = wmma_f16_16x16x16(af, b0f, c0);
                    c1 = wmma_f16_16x16x16(af, b1f, c1);
                }
            }
            __syncthreads();
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

__global__ void moe_gemm_q4_K_gate_up_wmma_kernel(
        const void * const * __restrict__ gate_ptrs,
        const void * const * __restrict__ up_ptrs,
        const float * __restrict__ x_all,
        const uint32_t * __restrict__ d_tok,
        float * __restrict__ out_all,
        const uint32_t * __restrict__ d_offsets,
        const uint32_t * __restrict__ d_counts,
        int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * wg = static_cast<const kata::block_q4_K *>(gate_ptrs[e]);
    const auto * wu = static_cast<const kata::block_q4_K *>(up_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;

    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sbg[64][40];
    __shared__ _Float16 sbu[64][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;
    const int r = tid >> 1;
    const int half = tid & 1;
    const bool valid_r = (row0 + r < rows);

    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        wmma_fp32x8 cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cu1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int bb = 0; bb < nb; ++bb) {
            const float gd = valid_r ? f16_dev(wg[static_cast<size_t>(row0 + r) * nb + bb].d) : 0.0f;
            const float gdmin = valid_r ? f16_dev(wg[static_cast<size_t>(row0 + r) * nb + bb].dmin) : 0.0f;
            const unsigned char * gsc_p = valid_r ? wg[static_cast<size_t>(row0 + r) * nb + bb].scales : nullptr;
            const unsigned char * gqs_p = valid_r ? wg[static_cast<size_t>(row0 + r) * nb + bb].qs : nullptr;

            const float ud = valid_r ? f16_dev(wu[static_cast<size_t>(row0 + r) * nb + bb].d) : 0.0f;
            const float udmin = valid_r ? f16_dev(wu[static_cast<size_t>(row0 + r) * nb + bb].dmin) : 0.0f;
            const unsigned char * usc_p = valid_r ? wu[static_cast<size_t>(row0 + r) * nb + bb].scales : nullptr;
            const unsigned char * uqs_p = valid_r ? wu[static_cast<size_t>(row0 + r) * nb + bb].qs : nullptr;

            for (int p = 0; p < 4; ++p) {
                unsigned char gsc0 = 0, gmn0 = 0, gsc1 = 0, gmn1 = 0;
                unsigned char usc0 = 0, umn0 = 0, usc1 = 0, umn1 = 0;
                uint4 gqv = {0, 0, 0, 0}, uqv = {0, 0, 0, 0};
                if (valid_r) {
                    scale_min_dev(2 * p + 0, gsc_p, &gsc0, &gmn0);
                    scale_min_dev(2 * p + 1, gsc_p, &gsc1, &gmn1);
                    scale_min_dev(2 * p + 0, usc_p, &usc0, &umn0);
                    scale_min_dev(2 * p + 1, usc_p, &usc1, &umn1);
                    gqv = *reinterpret_cast<const uint4 *>(gqs_p + 32 * p + 16 * half);
                    uqv = *reinterpret_cast<const uint4 *>(uqs_p + 32 * p + 16 * half);
                }
                const unsigned int * gqp = reinterpret_cast<const unsigned int *>(&gqv);
                const unsigned int * uqp = reinterpret_cast<const unsigned int *>(&uqv);

                // sub = 0
                wmma_load_a_f32(sa, x_all, d_tok, off, tok0, m, cols, bb * 256 + p * 64, tid);
                if (valid_r) {
                    const float gfs = gd * static_cast<float>(gsc0), gfm = gdmin * static_cast<float>(gmn0);
                    const float ufs = ud * static_cast<float>(usc0), ufm = udmin * static_cast<float>(umn0);
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const unsigned int gw = gqp[wi], uw = uqp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int gq = static_cast<int>((gw >> (8 * b)) & 0x0fu);
                            const int uq = static_cast<int>((uw >> (8 * b)) & 0x0fu);
                            sbg[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(gfs * static_cast<float>(gq) - gfm);
                            sbu[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(ufs * static_cast<float>(uq) - ufm);
                        }
                    }
                }
                __syncthreads();
                wmma_step_32x64x32(sa, sbg, cg0, cg1, wave, lane);
                wmma_step_32x64x32(sa, sbu, cu0, cu1, wave, lane);
                __syncthreads();

                // sub = 1
                wmma_load_a_f32(sa, x_all, d_tok, off, tok0, m, cols, bb * 256 + p * 64 + 32, tid);
                if (valid_r) {
                    const float gfs = gd * static_cast<float>(gsc1), gfm = gdmin * static_cast<float>(gmn1);
                    const float ufs = ud * static_cast<float>(usc1), ufm = udmin * static_cast<float>(umn1);
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const unsigned int gw = gqp[wi], uw = uqp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int gq = static_cast<int>((gw >> (8 * b + 4)) & 0x0fu);
                            const int uq = static_cast<int>((uw >> (8 * b + 4)) & 0x0fu);
                            sbg[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(gfs * static_cast<float>(gq) - gfm);
                            sbu[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(ufs * static_cast<float>(uq) - ufm);
                        }
                    }
                }
                __syncthreads();
                wmma_step_32x64x32(sa, sbg, cg0, cg1, wave, lane);
                wmma_step_32x64x32(sa, sbu, cu0, cu1, wave, lane);
                __syncthreads();
            }
        }

        const int m_tile = (wave >> 1) * 16;
        const int n_tile = (wave & 1) * 32;
        const int n_out0 = row0 + n_tile + (lane & 15);
        const int n_out1 = n_out0 + 16;
        float * out = out_all + off * rows;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
            if (m_out < m) {
                if (n_out0 < rows) {
                    const float g = cg0[i];
                    out[static_cast<size_t>(m_out) * rows + n_out0] = (g / (1.0f + expf(-g))) * cu0[i];
                }
                if (n_out1 < rows) {
                    const float g = cg1[i];
                    out[static_cast<size_t>(m_out) * rows + n_out1] = (g / (1.0f + expf(-g))) * cu1[i];
                }
            }
        }
    }
}

__global__ void moe_gemm_gpu_q4_K_gate_up_wmma_kernel(
        const void * const * __restrict__ gate_ptrs,
        const void * const * __restrict__ up_ptrs,
        const float * __restrict__ x_all,
        const uint32_t * __restrict__ d_tok,
        float * __restrict__ out_all,
        const uint32_t * __restrict__ d_offsets,
        const uint32_t * __restrict__ d_counts,
        int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * wg = static_cast<const kata::GpuQ4KBlock *>(gate_ptrs[e]);
    const auto * wu = static_cast<const kata::GpuQ4KBlock *>(up_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 32;

    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sbg[64][40];
    __shared__ _Float16 sbu[64][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;
    const int r = tid >> 1;
    const int half = tid & 1;
    const bool valid_r = (row0 + r < rows);

    for (int tok0 = static_cast<int>(blockIdx.y) * 32; tok0 < m; tok0 += step) {
        wmma_fp32x8 cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cu1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int bb = 0; bb < nb; ++bb) {
            const kata::GpuQ4KBlock * gblk = valid_r ? (wg + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
            const kata::GpuQ4KBlock * ublk = valid_r ? (wu + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;

            for (int p = 0; p < 4; ++p) {
                float gfs0 = 0.0f, gfm0 = 0.0f, gfs1 = 0.0f, gfm1 = 0.0f;
                float ufs0 = 0.0f, ufm0 = 0.0f, ufs1 = 0.0f, ufm1 = 0.0f;
                uint4 gqv = {0, 0, 0, 0}, uqv = {0, 0, 0, 0};
                if (valid_r) {
                    gfs0 = f16_dev(gblk->fs[2 * p + 0]); gfm0 = f16_dev(gblk->fm[2 * p + 0]);
                    gfs1 = f16_dev(gblk->fs[2 * p + 1]); gfm1 = f16_dev(gblk->fm[2 * p + 1]);
                    ufs0 = f16_dev(ublk->fs[2 * p + 0]); ufm0 = f16_dev(ublk->fm[2 * p + 0]);
                    ufs1 = f16_dev(ublk->fs[2 * p + 1]); ufm1 = f16_dev(ublk->fm[2 * p + 1]);
                    gqv = *reinterpret_cast<const uint4 *>(gblk->qs + 32 * p + 16 * half);
                    uqv = *reinterpret_cast<const uint4 *>(ublk->qs + 32 * p + 16 * half);
                }
                const unsigned int * gqp = reinterpret_cast<const unsigned int *>(&gqv);
                const unsigned int * uqp = reinterpret_cast<const unsigned int *>(&uqv);

                wmma_load_a_f32(sa, x_all, d_tok, off, tok0, m, cols, bb * 256 + p * 64, tid);
                if (valid_r) {
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const unsigned int gw = gqp[wi], uw = uqp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int gq = static_cast<int>((gw >> (8 * b)) & 0x0fu);
                            const int uq = static_cast<int>((uw >> (8 * b)) & 0x0fu);
                            sbg[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(gfs0 * static_cast<float>(gq) - gfm0);
                            sbu[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(ufs0 * static_cast<float>(uq) - ufm0);
                        }
                    }
                }
                __syncthreads();
                wmma_step_32x64x32(sa, sbg, cg0, cg1, wave, lane);
                wmma_step_32x64x32(sa, sbu, cu0, cu1, wave, lane);
                __syncthreads();

                wmma_load_a_f32(sa, x_all, d_tok, off, tok0, m, cols, bb * 256 + p * 64 + 32, tid);
                if (valid_r) {
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const unsigned int gw = gqp[wi], uw = uqp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int gq = static_cast<int>((gw >> (8 * b + 4)) & 0x0fu);
                            const int uq = static_cast<int>((uw >> (8 * b + 4)) & 0x0fu);
                            sbg[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(gfs1 * static_cast<float>(gq) - gfm1);
                            sbu[r][half * 16 + wi * 4 + b] = static_cast<_Float16>(ufs1 * static_cast<float>(uq) - ufm1);
                        }
                    }
                }
                __syncthreads();
                wmma_step_32x64x32(sa, sbg, cg0, cg1, wave, lane);
                wmma_step_32x64x32(sa, sbu, cu0, cu1, wave, lane);
                __syncthreads();
            }
        }

        const int m_tile = (wave >> 1) * 16;
        const int n_tile = (wave & 1) * 32;
        const int n_out0 = row0 + n_tile + (lane & 15);
        const int n_out1 = n_out0 + 16;
        float * out = out_all + off * rows;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
            if (m_out < m) {
                if (n_out0 < rows) {
                    const float g = cg0[i];
                    out[static_cast<size_t>(m_out) * rows + n_out0] = (g / (1.0f + expf(-g))) * cu0[i];
                }
                if (n_out1 < rows) {
                    const float g = cg1[i];
                    out[static_cast<size_t>(m_out) * rows + n_out1] = (g / (1.0f + expf(-g))) * cu1[i];
                }
            }
        }
    }
}
void quantize_q8_K_rows(hipStream_t stream, const float * src, void * dst_q8_K,
                        size_t m, size_t cols) {
    const size_t nb = cols / kata::QK_K;
    if (m == 0 || nb == 0) return;
    hipLaunchKernelGGL(quantize_q8_K_rows_kernel,
                       dim3(static_cast<unsigned int>(nb), static_cast<unsigned int>(m)),
                       dim3(kata::QK_K), 0, stream,
                       src, static_cast<kata::block_q8_K *>(dst_q8_K), nb, cols);
}

void gemm_q4_K_q8_K(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    if (a.m >= 8) {
        const unsigned int gx = static_cast<unsigned int>((a.rows + 15) / 16);
        const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
        hipLaunchKernelGGL(gemm_q4_K_tiled32_kernel,
                           dim3(gx, gy), dim3(128), 0, stream,
                           static_cast<const kata::block_q4_K *>(a.w),
                           static_cast<const kata::block_q8_K *>(a.x),
                           a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
        return;
    }
    const int rpb = nb <= 64 ? (64 / nb) : 1;
    const int nb_row_blocks = (static_cast<int>(a.rows) + rpb - 1) / rpb;
    const unsigned int gy = static_cast<unsigned int>((a.m + 3) / 4);
    hipLaunchKernelGGL(gemm_q4_K_kernel,
                       dim3(static_cast<unsigned int>(nb_row_blocks), gy),
                       dim3(256), 0, stream,
                       static_cast<const kata::block_q4_K *>(a.w),
                       static_cast<const kata::block_q8_K *>(a.x),
                       a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
}

__global__ void moe_gather_f16_kernel(const float * __restrict__ src,
                                      _Float16 * __restrict__ dst_f16,
                                      const uint32_t * __restrict__ d_tok_idx,
                                      size_t n_pairs, size_t cols) {
    const size_t pair = blockIdx.x;
    if (pair >= n_pairs) return;
    const uint32_t tok = d_tok_idx[pair];
    const float * s = src + static_cast<size_t>(tok) * cols;
    _Float16 * d = dst_f16 + pair * cols;
    for (size_t c = static_cast<size_t>(threadIdx.x) * 4; c < cols; c += static_cast<size_t>(blockDim.x) * 4) {
        const float4 v = *reinterpret_cast<const float4 *>(s + c);
        _Float16 h[4] = {
            static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
            static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)
        };
        uint2 packed;
        __builtin_memcpy(&packed, h, 8);
        *reinterpret_cast<uint2 *>(d + c) = packed;
    }
}

__global__ void moe_gemm_q4_K_gate_up_wmma64_f16_kernel(
        const void * const * __restrict__ gate_ptrs,
        const void * const * __restrict__ up_ptrs,
        const _Float16 * __restrict__ x_f16,
        _Float16 * __restrict__ out_f16,
        const uint32_t * __restrict__ d_offsets,
        const uint32_t * __restrict__ d_counts,
        int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * wg = static_cast<const kata::block_q4_K *>(gate_ptrs[e]);
    const auto * wu = static_cast<const kata::block_q4_K *>(up_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 64;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sbg[64][40];
    __shared__ _Float16 sbu[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;
    const int r = tid >> 2;
    const int q4_seg = tid & 3;
    const bool valid_r = (row0 + r < rows);
    const int ta = tid >> 2;
    const int ca0 = (tid & 3) * 8;

    for (int tok0 = static_cast<int>(blockIdx.y) * 64; tok0 < m; tok0 += step) {
        wmma_fp32x8 cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cu1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool valid_ta = (tok0 + ta < m);

        for (int bb = 0; bb < nb; ++bb) {
            const float gd = valid_r ? f16_dev(wg[static_cast<size_t>(row0 + r) * nb + bb].d) : 0.0f;
            const float gdmin = valid_r ? f16_dev(wg[static_cast<size_t>(row0 + r) * nb + bb].dmin) : 0.0f;
            const unsigned char * gsc_p = valid_r ? wg[static_cast<size_t>(row0 + r) * nb + bb].scales : nullptr;
            const unsigned char * gqs_p = valid_r ? wg[static_cast<size_t>(row0 + r) * nb + bb].qs : nullptr;

            const float ud = valid_r ? f16_dev(wu[static_cast<size_t>(row0 + r) * nb + bb].d) : 0.0f;
            const float udmin = valid_r ? f16_dev(wu[static_cast<size_t>(row0 + r) * nb + bb].dmin) : 0.0f;
            const unsigned char * usc_p = valid_r ? wu[static_cast<size_t>(row0 + r) * nb + bb].scales : nullptr;
            const unsigned char * uqs_p = valid_r ? wu[static_cast<size_t>(row0 + r) * nb + bb].qs : nullptr;

            for (int p = 0; p < 4; ++p) {
                unsigned char gsc0 = 0, gmn0 = 0, gsc1 = 0, gmn1 = 0;
                unsigned char usc0 = 0, umn0 = 0, usc1 = 0, umn1 = 0;
                uint2 gqv = {0, 0}, uqv = {0, 0};
                if (valid_r) {
                    scale_min_dev(2 * p + 0, gsc_p, &gsc0, &gmn0);
                    scale_min_dev(2 * p + 1, gsc_p, &gsc1, &gmn1);
                    scale_min_dev(2 * p + 0, usc_p, &usc0, &umn0);
                    scale_min_dev(2 * p + 1, usc_p, &usc1, &umn1);
                    gqv = *reinterpret_cast<const uint2 *>(gqs_p + 32 * p + 8 * q4_seg);
                    uqv = *reinterpret_cast<const uint2 *>(uqs_p + 32 * p + 8 * q4_seg);
                }
                const unsigned int * gqp = reinterpret_cast<const unsigned int *>(&gqv);
                const unsigned int * uqp = reinterpret_cast<const unsigned int *>(&uqv);

                // sub = 0
                if (valid_ta) {
                    const uint4 xv = *reinterpret_cast<const uint4 *>(
                        x_f16 + (off + tok0 + ta) * cols + bb * 256 + p * 64 + ca0);
                    *reinterpret_cast<uint4 *>(&sa[ta][ca0]) = xv;
                } else {
                    *reinterpret_cast<uint4 *>(&sa[ta][ca0]) = uint4{0, 0, 0, 0};
                }
                if (valid_r) {
                    const float gfs = gd * static_cast<float>(gsc0), gfm = gdmin * static_cast<float>(gmn0);
                    const float ufs = ud * static_cast<float>(usc0), ufm = udmin * static_cast<float>(umn0);
                    #pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
                        const unsigned int gw = gqp[wi], uw = uqp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int gq = static_cast<int>((gw >> (8 * b)) & 0x0fu);
                            const int uq = static_cast<int>((uw >> (8 * b)) & 0x0fu);
                            sbg[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(gfs * static_cast<float>(gq) - gfm);
                            sbu[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(ufs * static_cast<float>(uq) - ufm);
                        }
                    }
                }
                __syncthreads();
                {
                    const int m_tile = (wave >> 1) * 16;
                    const int n_tile = (wave & 1) * 32;
                    const int a_row = m_tile + (lane & 15);
                    const int b_row0 = n_tile + (lane & 15);
                    const int b_row1 = b_row0 + 16;
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        wmma_fp16x16 af, bg0, bg1, bu0, bu1;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            af[i] = sa[a_row][kk + i];
                            bg0[i] = sbg[b_row0][kk + i]; bg1[i] = sbg[b_row1][kk + i];
                            bu0[i] = sbu[b_row0][kk + i]; bu1[i] = sbu[b_row1][kk + i];
                        }
                        cg0 = wmma_f16_16x16x16(af, bg0, cg0);
                        cg1 = wmma_f16_16x16x16(af, bg1, cg1);
                        cu0 = wmma_f16_16x16x16(af, bu0, cu0);
                        cu1 = wmma_f16_16x16x16(af, bu1, cu1);
                    }
                }
                __syncthreads();

                // sub = 1
                if (valid_ta) {
                    const uint4 xv = *reinterpret_cast<const uint4 *>(
                        x_f16 + (off + tok0 + ta) * cols + bb * 256 + p * 64 + 32 + ca0);
                    *reinterpret_cast<uint4 *>(&sa[ta][ca0]) = xv;
                } else {
                    *reinterpret_cast<uint4 *>(&sa[ta][ca0]) = uint4{0, 0, 0, 0};
                }
                if (valid_r) {
                    const float gfs = gd * static_cast<float>(gsc1), gfm = gdmin * static_cast<float>(gmn1);
                    const float ufs = ud * static_cast<float>(usc1), ufm = udmin * static_cast<float>(umn1);
                    #pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
                        const unsigned int gw = gqp[wi], uw = uqp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int gq = static_cast<int>((gw >> (8 * b + 4)) & 0x0fu);
                            const int uq = static_cast<int>((uw >> (8 * b + 4)) & 0x0fu);
                            sbg[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(gfs * static_cast<float>(gq) - gfm);
                            sbu[r][q4_seg * 8 + wi * 4 + b] = static_cast<_Float16>(ufs * static_cast<float>(uq) - ufm);
                        }
                    }
                }
                __syncthreads();
                {
                    const int m_tile = (wave >> 1) * 16;
                    const int n_tile = (wave & 1) * 32;
                    const int a_row = m_tile + (lane & 15);
                    const int b_row0 = n_tile + (lane & 15);
                    const int b_row1 = b_row0 + 16;
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        wmma_fp16x16 af, bg0, bg1, bu0, bu1;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            af[i] = sa[a_row][kk + i];
                            bg0[i] = sbg[b_row0][kk + i]; bg1[i] = sbg[b_row1][kk + i];
                            bu0[i] = sbu[b_row0][kk + i]; bu1[i] = sbu[b_row1][kk + i];
                        }
                        cg0 = wmma_f16_16x16x16(af, bg0, cg0);
                        cg1 = wmma_f16_16x16x16(af, bg1, cg1);
                        cu0 = wmma_f16_16x16x16(af, bu0, cu0);
                        cu1 = wmma_f16_16x16x16(af, bu1, cu1);
                    }
                }
                __syncthreads();
            }
        }

        const int m_tile = (wave >> 1) * 16;
        const int n_tile = (wave & 1) * 32;
        const int n_out0 = row0 + n_tile + (lane & 15);
        const int n_out1 = n_out0 + 16;
        _Float16 * out = out_f16 + off * rows;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
            if (m_out < m) {
                if (n_out0 < rows) {
                    const float g = cg0[i];
                    out[static_cast<size_t>(m_out) * rows + n_out0] = static_cast<_Float16>((g / (1.0f + expf(-g))) * cu0[i]);
                }
                if (n_out1 < rows) {
                    const float g = cg1[i];
                    out[static_cast<size_t>(m_out) * rows + n_out1] = static_cast<_Float16>((g / (1.0f + expf(-g))) * cu1[i]);
                }
            }
        }
    }
}

__global__ void moe_gemm_q6_K_wmma64_f16_kernel(
        const void * const * __restrict__ w_ptrs,
        const _Float16 * __restrict__ x_f16,
        float * __restrict__ out_all,
        const uint32_t * __restrict__ d_offsets,
        const uint32_t * __restrict__ d_counts,
        int rows, int nb) {
    const uint32_t e = blockIdx.z;
    const int m = static_cast<int>(d_counts[e]);
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const size_t off = d_offsets[e];
    const auto * w = static_cast<const kata::block_q6_K *>(w_ptrs[e]);
    const int step = static_cast<int>(gridDim.y) * 64;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;
    const int r = tid >> 2;
    const int q_seg = tid & 3;
    const bool valid_r = (row0 + r < rows);
    const int ta = tid >> 2;
    const int ca0 = (tid & 3) * 8;

    for (int tok0 = static_cast<int>(blockIdx.y) * 64; tok0 < m; tok0 += step) {
        wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool valid_ta = (tok0 + ta < m);

        for (int bb = 0; bb < nb; ++bb) {
            const kata::block_q6_K * blk_p = valid_r ? (w + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
            const float wd = valid_r ? f16_dev(blk_p->d) : 0.0f;

            for (int half = 0; half < 2; ++half) {
                const unsigned char * ql = valid_r ? (blk_p->ql + half * 64) : nullptr;
                const unsigned char * qh = valid_r ? (blk_p->qh + half * 32) : nullptr;
                const signed char * sc = valid_r ? (blk_p->scales + half * 8) : nullptr;

                for (int sub = 0; sub < 4; ++sub) {
                    if (valid_ta) {
                        const uint4 xv = *reinterpret_cast<const uint4 *>(
                            x_f16 + (off + tok0 + ta) * cols + bb * 256 + half * 128 + sub * 32 + ca0);
                        *reinterpret_cast<uint4 *>(&sa[ta][ca0]) = xv;
                    } else {
                        *reinterpret_cast<uint4 *>(&sa[ta][ca0]) = uint4{0, 0, 0, 0};
                    }
                    if (valid_r) {
                        const int ql_off = ((sub & 1) ? 32 : 0) + q_seg * 8;
                        const int qh_off = q_seg * 8;
                        const int hi_nib = (sub >> 1) * 4;
                        const int qh_sh = sub * 2;
                        const float fs = wd * static_cast<float>(sc[sub * 2 + (q_seg >> 1)]);
                        uint2 qlv, qhv;
                        __builtin_memcpy(&qlv, ql + ql_off, 8);
                        __builtin_memcpy(&qhv, qh + qh_off, 8);
                        const unsigned int * qlp = reinterpret_cast<const unsigned int *>(&qlv);
                        const unsigned int * qhp = reinterpret_cast<const unsigned int *>(&qhv);
                        #pragma unroll
                        for (int wi = 0; wi < 2; ++wi) {
                            const unsigned int qlw = qlp[wi], qhw = qhp[wi];
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int sh = b * 8;
                                const int q = static_cast<int>((((qlw >> sh) >> hi_nib) & 0x0Fu) |
                                                               ((((qhw >> sh) >> qh_sh) & 3u) << 4)) - 32;
                                sb[r][q_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q));
                            }
                        }
                    }
                    __syncthreads();
                    {
                        const int m_tile = (wave >> 1) * 16;
                        const int n_tile = (wave & 1) * 32;
                        const int a_row = m_tile + (lane & 15);
                        const int b_row0 = n_tile + (lane & 15);
                        const int b_row1 = b_row0 + 16;
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            wmma_fp16x16 af, b0f, b1f;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) {
                                af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                            }
                            c0 = wmma_f16_16x16x16(af, b0f, c0);
                            c1 = wmma_f16_16x16x16(af, b1f, c1);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const int m_tile = (wave >> 1) * 16;
        const int n_tile = (wave & 1) * 32;
        const int n_out0 = row0 + n_tile + (lane & 15);
        const int n_out1 = n_out0 + 16;
        float * out = out_all + off * rows;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
            if (m_out < m) {
                if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
                if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
            }
        }
    }
}

void moe_prefill_route(hipStream_t stream, const kata::MoePrefillRouteArgs & a) {
    if (a.m == 0 || a.n_expert == 0 || a.n_expert_used == 0) return;
    (void)hipMemsetAsync(a.d_counts, 0, a.n_expert * sizeof(uint32_t), stream);
    unsigned int threads = 64;
    while (threads < a.n_expert && threads < 256) threads <<= 1;
    hipLaunchKernelGGL(moe_prefill_route_topk_kernel,
                       dim3(static_cast<unsigned int>(a.m)), dim3(threads), 0, stream,
                       a.n_expert, a.n_expert_used, a.sigmoid_gate, a.softmax_gate,
                       a.logits, a.exp_probs_b, a.d_pair_idx, a.d_pair_w, a.d_counts,
                       a.min_weight, a.d_active_pairs);
    hipLaunchKernelGGL(moe_prefill_route_scan_kernel,
                       dim3(1), dim3(1), 0, stream,
                       a.n_expert, a.d_counts, a.d_offsets, a.d_head);
    hipLaunchKernelGGL(moe_prefill_route_scatter_kernel,
                       dim3(static_cast<unsigned int>(a.m)),
                       dim3(static_cast<unsigned int>(a.n_expert_used)), 0, stream,
                       a.m, a.n_expert_used, a.d_tok, a.d_pair_idx, a.d_head);
}

// Typed gate/up + GEMM fallbacks for formats outside the WMMA set (Qwen4
// experts ship IQ4_XS and Q5_K), defined below with the typed kernels because
// they need dequant_8_elems. Without them a format missing from the WMMA set
// made the whole expert term silently zero.
void moe_prefill_gemm_typed(hipStream_t stream, const kata::MoePrefillGemmArgs & a,
                            uint32_t w_type);
void moe_prefill_gate_up_silu_typed(hipStream_t stream, const kata::MoePrefillGateUpArgs & a,
                                    uint32_t w_type);
bool moe_prefill_gemm_tiled_f32(hipStream_t stream, const kata::MoePrefillGemmArgs & a);
bool moe_prefill_gate_up_tiled_f32(hipStream_t stream, const kata::MoePrefillGateUpArgs & a);
bool gemm_tiled_f32_pub(hipStream_t stream, uint32_t type, size_t m, size_t rows, size_t cols,
                        float * out, const void * w, const float * x);

void moe_prefill_gemm(hipStream_t stream, const kata::MoePrefillGemmArgs & a) {
    if (a.n_expert == 0 || a.max_cnt == 0 || a.rows == 0 || a.cols == 0) return;
    if (moe_prefill_gemm_tiled_f32(stream, a)) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    if (a.x_is_f16) {
        const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
        const unsigned int gy = std::min<unsigned int>(2, static_cast<unsigned int>((a.max_cnt + 63) / 64));
        if (a.w_type == 14) {
            hipLaunchKernelGGL(moe_gemm_q6_K_wmma64_f16_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(256), 0, stream,
                               a.w_ptrs, static_cast<const _Float16 *>(a.x_all),
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
            return;
        }
    }
    if (a.x_is_f32) {
        const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
        const unsigned int gy = std::min<unsigned int>(2, static_cast<unsigned int>((a.max_cnt + 31) / 32));
        if (a.w_type == kata::GGML_TYPE_GPU_Q4_K) {
            hipLaunchKernelGGL(moe_gemm_gpu_q4_K_wmma_f32_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(128), 0, stream,
                               a.w_ptrs, static_cast<const float *>(a.x_all), a.d_tok,
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        } else if (a.w_type == kata::GGML_TYPE_GPU_Q6_K) {
            hipLaunchKernelGGL(moe_gemm_gpu_q6_K_wmma_f32_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(128), 0, stream,
                               a.w_ptrs, static_cast<const float *>(a.x_all), a.d_tok,
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        } else if (a.w_type == 12) {
            hipLaunchKernelGGL(moe_gemm_q4_K_wmma_f32_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(128), 0, stream,
                               a.w_ptrs, static_cast<const float *>(a.x_all), a.d_tok,
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        } else if (a.w_type == 14) {
            hipLaunchKernelGGL(moe_gemm_q6_K_wmma_f32_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(128), 0, stream,
                               a.w_ptrs, static_cast<const float *>(a.x_all), a.d_tok,
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        } else {
            moe_prefill_gemm_typed(stream, a, a.w_type);
        }
        return;
    }
    if (a.w_type == 12) {
        if (a.max_cnt >= 8) {
            const unsigned int gx = static_cast<unsigned int>((a.rows + 15) / 16);
            const unsigned int gy = std::min<unsigned int>(2, static_cast<unsigned int>((a.max_cnt + 31) / 32));
            hipLaunchKernelGGL(moe_gemm_q4_K_tiled32_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(128), 0, stream,
                               a.w_ptrs, static_cast<const kata::block_q8_K *>(a.x_all),
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        } else {
            const int rpb = nb <= 64 ? (64 / nb) : 1;
            const unsigned int gx = static_cast<unsigned int>((static_cast<int>(a.rows) + rpb - 1) / rpb);
            const unsigned int gy = static_cast<unsigned int>((a.max_cnt + 3) / 4);
            hipLaunchKernelGGL(moe_gemm_q4_K_bm4_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(256), 0, stream,
                               a.w_ptrs, static_cast<const kata::block_q8_K *>(a.x_all),
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        }
    } else if (a.w_type == 14) {
        if (a.max_cnt >= 8) {
            const unsigned int gx = static_cast<unsigned int>((a.rows + 15) / 16);
            const unsigned int gy = std::min<unsigned int>(2, static_cast<unsigned int>((a.max_cnt + 31) / 32));
            hipLaunchKernelGGL(moe_gemm_q6_K_tiled32_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(128), 0, stream,
                               a.w_ptrs, static_cast<const kata::block_q8_K *>(a.x_all),
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        } else {
            const int rpb = nb <= 32 ? (32 / nb) : 1;
            const unsigned int gx = static_cast<unsigned int>((static_cast<int>(a.rows) + rpb - 1) / rpb);
            const unsigned int gy = static_cast<unsigned int>((a.max_cnt + 3) / 4);
            hipLaunchKernelGGL(moe_gemm_q6_K_kernel,
                               dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                               dim3(256), 0, stream,
                               a.w_ptrs, static_cast<const kata::block_q8_K *>(a.x_all),
                               a.out_all, a.d_offsets, a.d_counts,
                               static_cast<int>(a.rows), nb);
        }
    }
}

void gemm_q6_K_q8_K(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    if (a.m >= 8) {
        const unsigned int gx = static_cast<unsigned int>((a.rows + 15) / 16);
        const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
        hipLaunchKernelGGL(gemm_q6_K_tiled32_kernel,
                           dim3(gx, gy), dim3(128), 0, stream,
                           static_cast<const kata::block_q6_K *>(a.w),
                           static_cast<const kata::block_q8_K *>(a.x),
                           a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
        return;
    }
    const int rpb = nb <= 32 ? (32 / nb) : 1;
    const int nb_row_blocks = (static_cast<int>(a.rows) + rpb - 1) / rpb;
    const unsigned int gy = static_cast<unsigned int>((a.m + 3) / 4);
    hipLaunchKernelGGL(gemm_q6_K_kernel,
                       dim3(static_cast<unsigned int>(nb_row_blocks), gy),
                       dim3(256), 0, stream,
                       static_cast<const kata::block_q6_K *>(a.w),
                       static_cast<const kata::block_q8_K *>(a.x),
                       a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
}

__global__ void gemm_f32_router_wmma_kernel(size_t m, size_t rows, size_t cols,
                                                float * __restrict__ out,
                                                const float * __restrict__ w,
                                                const float * __restrict__ x) {
    const size_t row0 = static_cast<size_t>(blockIdx.x) * 32;
    const size_t tok0 = static_cast<size_t>(blockIdx.y) * 32;
    if (row0 >= rows || tok0 >= m) return;

    __shared__ _Float16 sa[32][40];
    __shared__ _Float16 sb[32][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wave = tid >> 5;                     // 0..3
    const int lane = tid & 31;
    const int r = tid >> 2;                        // 0..31
    const int c0 = (tid & 3) * 8;                  // 0, 8, 16, 24
    const bool valid_t = (tok0 + static_cast<size_t>(r) < m);
    const bool valid_r = (row0 + static_cast<size_t>(r) < rows);

    wmma_fp32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t k = 0; k < cols; k += 32) {
        if (valid_t) {
            const float4 v0 = *reinterpret_cast<const float4 *>(x + (tok0 + r) * cols + k + c0);
            const float4 v1 = *reinterpret_cast<const float4 *>(x + (tok0 + r) * cols + k + c0 + 4);
            sa[r][c0 + 0] = static_cast<_Float16>(v0.x); sa[r][c0 + 1] = static_cast<_Float16>(v0.y);
            sa[r][c0 + 2] = static_cast<_Float16>(v0.z); sa[r][c0 + 3] = static_cast<_Float16>(v0.w);
            sa[r][c0 + 4] = static_cast<_Float16>(v1.x); sa[r][c0 + 5] = static_cast<_Float16>(v1.y);
            sa[r][c0 + 6] = static_cast<_Float16>(v1.z); sa[r][c0 + 7] = static_cast<_Float16>(v1.w);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sa[r][c0 + i] = static_cast<_Float16>(0.0f);
        }
        if (valid_r) {
            const float4 v0 = *reinterpret_cast<const float4 *>(w + (row0 + r) * cols + k + c0);
            const float4 v1 = *reinterpret_cast<const float4 *>(w + (row0 + r) * cols + k + c0 + 4);
            sb[r][c0 + 0] = static_cast<_Float16>(v0.x); sb[r][c0 + 1] = static_cast<_Float16>(v0.y);
            sb[r][c0 + 2] = static_cast<_Float16>(v0.z); sb[r][c0 + 3] = static_cast<_Float16>(v0.w);
            sb[r][c0 + 4] = static_cast<_Float16>(v1.x); sb[r][c0 + 5] = static_cast<_Float16>(v1.y);
            sb[r][c0 + 6] = static_cast<_Float16>(v1.z); sb[r][c0 + 7] = static_cast<_Float16>(v1.w);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sb[r][c0 + i] = static_cast<_Float16>(0.0f);
        }
        __syncthreads();
        {
            const int m_tile = (wave >> 1) * 16;
            const int n_tile = (wave & 1) * 16;
            const int a_row = m_tile + (lane & 15);
            const int b_row = n_tile + (lane & 15);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma_fp16x16 af, bf;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    af[i] = sa[a_row][kk + i];
                    bf[i] = sb[b_row][kk + i];
                }
                c = wmma_f16_16x16x16(af, bf, c);
            }
        }
        __syncthreads();
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 16;
    const size_t n_out = row0 + static_cast<size_t>(n_tile + (lane & 15));
    if (n_out < rows) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t m_out = tok0 + static_cast<size_t>(m_tile + 2 * i + (lane >> 4));
            if (m_out < m) out[m_out * rows + n_out] = c[i];
        }
    }
}

__global__ void gemm_f32_router_kernel(size_t m, size_t rows, size_t cols,
                                           float * __restrict__ out,
                                           const float * __restrict__ w,
                                           const float * __restrict__ x) {
    // 1 block handles 16 tokens x up to 64 rows, 256 threads = 64 rows x 4 K-lanes
    const size_t tok0 = static_cast<size_t>(blockIdx.y) * 16;
    const size_t r = threadIdx.x & 63;
    const size_t klane = threadIdx.x >> 6; // 0..3
    const bool valid_r = (r < rows);
    float acc[16] = {};
    const float * wr = valid_r ? (w + r * cols) : nullptr;
    for (size_t c = klane * 4; c < cols; c += 16) {
        const float4 wv = valid_r ? *reinterpret_cast<const float4 *>(wr + c) : float4{0, 0, 0, 0};
        #pragma unroll
        for (size_t t = 0; t < 16; ++t) {
            if (tok0 + t < m) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + (tok0 + t) * cols + c);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    __shared__ float sm[4][16][64];
    for (size_t t = 0; t < 16; ++t) sm[klane][t][r] = acc[t];
    __syncthreads();
    if (klane == 0 && valid_r) {
        for (size_t t = 0; t < 16; ++t) {
            if (tok0 + t < m) {
                out[(tok0 + t) * rows + r] = sm[0][t][r] + sm[1][t][r] + sm[2][t][r] + sm[3][t][r];
            }
        }
    }
}

__global__ void dequant_q4_K_f16_kernel(const kata::block_q4_K * __restrict__ w,
                                        _Float16 * __restrict__ out,
                                        int rows, int nb) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    // 256 threads = 8 threads per block_q4_K (each handles 16 elements = 8 bytes of qs? No, 32 threads per block -> 8 blocks per 256 threads)
    // Simpler: 1 block per row, loop over nb blocks with 32 threads per block (8 blocks in parallel = 256 threads)
    const int blk_in_group = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;         // 0..31 -> 8 elements each
    const int p = lane >> 3;                                     // 0..3
    const int half = (lane >> 2) & 1;                            // 0..1
    const int sub_lane = lane & 3;                               // 0..3 (4 bytes = 8 nibbles -> lo & hi)
    const int cols = nb * kata::QK_K;
    _Float16 * dst_row = out + static_cast<size_t>(row) * cols;

    for (int bb = blk_in_group; bb < nb; bb += 8) {
        const kata::block_q4_K & blk = w[static_cast<size_t>(row) * nb + bb];
        const float d = f16_dev(blk.d);
        const float dmin = f16_dev(blk.dmin);
        unsigned char sc0, mn0, sc1, mn1;
        scale_min_dev(2 * p + 0, blk.scales, &sc0, &mn0);
        scale_min_dev(2 * p + 1, blk.scales, &sc1, &mn1);
        const float fs0 = d * static_cast<float>(sc0), fm0 = dmin * static_cast<float>(mn0);
        const float fs1 = d * static_cast<float>(sc1), fm1 = dmin * static_cast<float>(mn1);
        const unsigned int word = *reinterpret_cast<const unsigned int *>(blk.qs + 32 * p + half * 16 + sub_lane * 4);
        _Float16 * dst = dst_row + bb * 256 + p * 64 + half * 16 + sub_lane * 4;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int q0 = static_cast<int>((word >> (8 * b)) & 0x0fu);
            const int q1 = static_cast<int>((word >> (8 * b + 4)) & 0x0fu);
            dst[b]      = static_cast<_Float16>(fs0 * static_cast<float>(q0) - fm0);
            dst[32 + b] = static_cast<_Float16>(fs1 * static_cast<float>(q1) - fm1);
        }
    }
}

__global__ void dequant_q6_K_f16_kernel(const kata::block_q6_K * __restrict__ w,
                                        _Float16 * __restrict__ out,
                                        int rows, int nb) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int blk_in_group = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;         // 0..31
    const int half = lane >> 4;                                  // 0..1
    const int qc = (lane >> 2) & 3;                              // 0..3
    const int sub = lane & 3;                                    // 0..3 (8 elements each)
    const int cols = nb * kata::QK_K;
    _Float16 * dst_row = out + static_cast<size_t>(row) * cols;

    for (int bb = blk_in_group; bb < nb; bb += 8) {
        const kata::block_q6_K & blk = w[static_cast<size_t>(row) * nb + bb];
        const float d = f16_dev(blk.d);
        const int ql_off = half * 64 + ((qc & 1) ? 32 : 0) + sub * 8;
        const int qh_off = half * 32 + sub * 8;
        const int q_hi_shift = (qc >= 2) ? 4 : 0;
        const int qh_shift = qc * 2;
        _Float16 * dst = dst_row + bb * 256 + half * 128 + qc * 32 + sub * 8;
        const float fs0 = d * static_cast<float>(blk.scales[half * 8 + qc * 2 + (sub >> 1)]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned int qlb = blk.ql[ql_off + i];
            const unsigned int qhb = blk.qh[qh_off + i];
            const int q = static_cast<int>(((qlb >> q_hi_shift) & 0x0fu) | (((qhb >> qh_shift) & 3u) << 4)) - 32;
            dst[i] = static_cast<_Float16>(fs0 * static_cast<float>(q));
        }
    }
}

__global__ void gemm_f16_wmma64_kernel(const _Float16 * __restrict__ w_f16,
                                       const float * __restrict__ x_f32,
                                       float * __restrict__ out,
                                       int rows, int cols, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int t = tid >> 2;        // 0..63
    const int c0_off = (tid & 3) * 8; // 0, 8, 16, 24
    const bool valid_t = (tok0 + t < m);
    const bool valid_r = (row0 + t < rows);

    for (int k = 0; k < cols; k += 32) {
        if (valid_t) {
            const float4 v0 = *reinterpret_cast<const float4 *>(x_f32 + static_cast<size_t>(tok0 + t) * cols + k + c0_off);
            const float4 v1 = *reinterpret_cast<const float4 *>(x_f32 + static_cast<size_t>(tok0 + t) * cols + k + c0_off + 4);
            sa[t][c0_off + 0] = static_cast<_Float16>(v0.x); sa[t][c0_off + 1] = static_cast<_Float16>(v0.y);
            sa[t][c0_off + 2] = static_cast<_Float16>(v0.z); sa[t][c0_off + 3] = static_cast<_Float16>(v0.w);
            sa[t][c0_off + 4] = static_cast<_Float16>(v1.x); sa[t][c0_off + 5] = static_cast<_Float16>(v1.y);
            sa[t][c0_off + 6] = static_cast<_Float16>(v1.z); sa[t][c0_off + 7] = static_cast<_Float16>(v1.w);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sa[t][c0_off + i] = static_cast<_Float16>(0.0f);
        }
        if (valid_r) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(w_f16 + static_cast<size_t>(row0 + t) * cols + k + c0_off);
            *reinterpret_cast<uint4 *>(&sb[t][c0_off]) = wv;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sb[t][c0_off + i] = static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        const int m_tile = (wave >> 1) * 16;
        const int n_tile = (wave & 1) * 32;
        const int a_row = m_tile + (lane & 15);
        const int b_row0 = n_tile + (lane & 15);
        const int b_row1 = b_row0 + 16;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma_fp16x16 af, b0f, b1f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                af[i] = sa[a_row][kk + i];
                b0f[i] = sb[b_row0][kk + i];
                b1f[i] = sb[b_row1][kk + i];
            }
            c0 = wmma_f16_16x16x16(af, b0f, c0);
            c1 = wmma_f16_16x16x16(af, b1f, c1);
        }
        __syncthreads();
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

void gemm_q4_K_f32(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    if (gemm_tiled_f32_pub(stream, 12, a.m, a.rows, a.cols, a.out, a.w,
                           static_cast<const float *>(a.x))) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
    if (a.scratch && a.m >= 64) {
        hipLaunchKernelGGL(dequant_q4_K_f16_kernel,
                           dim3(static_cast<unsigned int>(a.rows)), dim3(256), 0, stream,
                           static_cast<const kata::block_q4_K *>(a.w),
                           static_cast<_Float16 *>(a.scratch),
                           static_cast<int>(a.rows), nb);
        const unsigned int gy = static_cast<unsigned int>((a.m + 63) / 64);
        hipLaunchKernelGGL(gemm_f16_wmma64_kernel,
                           dim3(gx, gy), dim3(256), 0, stream,
                           static_cast<const _Float16 *>(a.scratch),
                           static_cast<const float *>(a.x),
                           a.out, static_cast<int>(a.rows), static_cast<int>(a.cols), static_cast<int>(a.m));
        return;
    }
    if (a.m >= 48) {
        const unsigned int gy = static_cast<unsigned int>((a.m + 63) / 64);
        hipLaunchKernelGGL(gemm_q4_K_wmma64_f32_kernel,
                           dim3(gx, gy), dim3(256), 0, stream,
                           static_cast<const kata::block_q4_K *>(a.w),
                           static_cast<const float *>(a.x),
                           a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
        return;
    }
    const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
    hipLaunchKernelGGL(gemm_q4_K_wmma_f32_kernel,
                       dim3(gx, gy), dim3(128), 0, stream,
                       static_cast<const kata::block_q4_K *>(a.w),
                       static_cast<const float *>(a.x),
                       a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
}

__global__ void float_to_f16_kernel(const float * __restrict__ src,
                                      _Float16 * __restrict__ dst,
                                      size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<_Float16>(src[i]);
}

__global__ void split_qkv_rows_kernel(const float * __restrict__ qkv,
                                      float * __restrict__ q,
                                      float * __restrict__ k,
                                      float * __restrict__ v,
                                      size_t m, size_t qw, size_t kw) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tok = blockIdx.y;
    const size_t tot = qw + 2 * kw;
    if (tok >= m || c >= tot) return;
    const float val = qkv[tok * tot + c];
    if (c < qw) q[tok * qw + c] = val;
    else if (c < qw + kw) k[tok * kw + (c - qw)] = val;
    else v[tok * kw + (c - qw - kw)] = val;
}

__global__ void silu_mul_strided_kernel(const float * __restrict__ gu,
                                        float * __restrict__ out,
                                        size_t m, size_t n_ff) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tok = blockIdx.y;
    if (tok >= m || c >= n_ff) return;
    const float g = gu[tok * 2 * n_ff + c];
    const float u = gu[tok * 2 * n_ff + n_ff + c];
    out[tok * n_ff + c] = (g / (1.0f + expf(-g))) * u;
}

void dequant_q4_K_f16(hipStream_t stream, const void * w, void * out_f16, size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    hipLaunchKernelGGL(dequant_q4_K_f16_kernel,
                       dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream,
                       static_cast<const kata::block_q4_K *>(w),
                       static_cast<_Float16 *>(out_f16),
                       static_cast<int>(rows), nb);
}

void dequant_q6_K_f16(hipStream_t stream, const void * w, void * out_f16, size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    hipLaunchKernelGGL(dequant_q6_K_f16_kernel,
                       dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream,
                       static_cast<const kata::block_q6_K *>(w),
                       static_cast<_Float16 *>(out_f16),
                       static_cast<int>(rows), nb);
}

void float_to_f16(hipStream_t stream, const float * src, void * dst_f16, size_t n) {
    if (n == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    hipLaunchKernelGGL(float_to_f16_kernel, dim3(blocks), dim3(threads), 0, stream,
                       src, static_cast<_Float16 *>(dst_f16), n);
}

void split_qkv_rows(hipStream_t stream, const float * qkv, float * q, float * k, float * v,
                    size_t m, size_t qw, size_t kw) {
    const size_t tot = qw + 2 * kw;
    if (m == 0 || tot == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((tot + threads - 1) / threads);
    hipLaunchKernelGGL(split_qkv_rows_kernel, dim3(blocks, static_cast<unsigned int>(m)),
                       dim3(threads), 0, stream, qkv, q, k, v, m, qw, kw);
}

void silu_mul_strided(hipStream_t stream, const float * gu, float * out, size_t m, size_t n_ff) {
    if (m == 0 || n_ff == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n_ff + threads - 1) / threads);
    hipLaunchKernelGGL(silu_mul_strided_kernel, dim3(blocks, static_cast<unsigned int>(m)),
                       dim3(threads), 0, stream, gu, out, m, n_ff);
}

void moe_prefill_gate_up_silu(hipStream_t stream, const kata::MoePrefillGateUpArgs & a) {
    if (a.n_expert == 0 || a.max_cnt == 0 || a.rows == 0 || a.cols == 0) return;
    if (moe_prefill_gate_up_tiled_f32(stream, a)) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
    if (a.x_is_f16 && a.out_is_f16 && a.w_type == 12) {
        const unsigned int gy = std::min<unsigned int>(2, static_cast<unsigned int>((a.max_cnt + 63) / 64));
        hipLaunchKernelGGL(moe_gemm_q4_K_gate_up_wmma64_f16_kernel,
                           dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                           dim3(256), 0, stream,
                           a.gate_ptrs, a.up_ptrs,
                           static_cast<const _Float16 *>(a.x_all),
                           static_cast<_Float16 *>(a.out_all),
                           a.d_offsets, a.d_counts,
                           static_cast<int>(a.rows), nb);
        return;
    }
    const unsigned int gy = std::min<unsigned int>(2, static_cast<unsigned int>((a.max_cnt + 31) / 32));
    if (a.w_type == kata::GGML_TYPE_GPU_Q4_K) {
        hipLaunchKernelGGL(moe_gemm_gpu_q4_K_gate_up_wmma_kernel,
                           dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                           dim3(128), 0, stream,
                           a.gate_ptrs, a.up_ptrs, static_cast<const float *>(a.x_all), a.d_tok,
                           static_cast<float *>(a.out_all), a.d_offsets, a.d_counts,
                           static_cast<int>(a.rows), nb);
        return;
    }
    if (a.w_type == 12) {
        hipLaunchKernelGGL(moe_gemm_q4_K_gate_up_wmma_kernel,
                           dim3(gx, gy, static_cast<unsigned int>(a.n_expert)),
                           dim3(128), 0, stream,
                           a.gate_ptrs, a.up_ptrs, static_cast<const float *>(a.x_all), a.d_tok,
                           static_cast<float *>(a.out_all), a.d_offsets, a.d_counts,
                           static_cast<int>(a.rows), nb);
        return;
    }
    moe_prefill_gate_up_silu_typed(stream, a, a.w_type);
}

void gemm_gpu_q4_K_f32(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
    if (a.m >= 48) {
        const unsigned int gy = static_cast<unsigned int>((a.m + 63) / 64);
        hipLaunchKernelGGL(gemm_gpu_q4_K_wmma64_f32_kernel,
                           dim3(gx, gy), dim3(256), 0, stream,
                           static_cast<const kata::GpuQ4KBlock *>(a.w),
                           static_cast<const float *>(a.x),
                           a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
        return;
    }
    const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
    hipLaunchKernelGGL(gemm_gpu_q4_K_wmma_f32_kernel,
                       dim3(gx, gy), dim3(128), 0, stream,
                       static_cast<const kata::GpuQ4KBlock *>(a.w),
                       static_cast<const float *>(a.x),
                       a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
}

void gemm_gpu_q6_K_f32(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
    if (a.m >= 48) {
        const unsigned int gy = static_cast<unsigned int>((a.m + 63) / 64);
        hipLaunchKernelGGL(gemm_gpu_q6_K_wmma64_f32_kernel,
                           dim3(gx, gy), dim3(256), 0, stream,
                           static_cast<const kata::GpuQ6KBlock *>(a.w),
                           static_cast<const float *>(a.x),
                           a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
        return;
    }
    const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
    hipLaunchKernelGGL(gemm_gpu_q6_K_wmma_f32_kernel,
                       dim3(gx, gy), dim3(128), 0, stream,
                       static_cast<const kata::GpuQ6KBlock *>(a.w),
                       static_cast<const float *>(a.x),
                       a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
}

__global__ void gemm_q6_K_wmma64_f32_kernel(const kata::block_q6_K * __restrict__ w,
                                            const float * __restrict__ x,
                                            float * __restrict__ out,
                                            int rows, int nb, int m) {
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;

    __shared__ _Float16 sa[64][40];
    __shared__ _Float16 sb[64][40];
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int cols = nb * kata::QK_K;

    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r = tid >> 2;
    const int q_seg = tid & 3;
    const bool valid_r = (row0 + r < rows);
    const int ta = tid >> 2;
    const int ca0 = (tid & 3) * 8;
    const bool valid_ta = (tok0 + ta < m);

    for (int bb = 0; bb < nb; ++bb) {
        const kata::block_q6_K * blk_p = valid_r ? (w + static_cast<size_t>(row0 + r) * nb + bb) : nullptr;
        const float wd = valid_r ? f16_dev(blk_p->d) : 0.0f;

        for (int half = 0; half < 2; ++half) {
            const unsigned char * ql = valid_r ? (blk_p->ql + half * 64) : nullptr;
            const unsigned char * qh = valid_r ? (blk_p->qh + half * 32) : nullptr;
            const signed char * sc = valid_r ? (blk_p->scales + half * 8) : nullptr;

            for (int sub = 0; sub < 4; ++sub) {
                if (valid_ta) {
                    const int k_off = bb * 256 + half * 128 + sub * 32 + ca0;
                    const float4 v0 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off);
                    const float4 v1 = *reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok0 + ta) * cols + k_off + 4);
                    sa[ta][ca0 + 0] = static_cast<_Float16>(v0.x); sa[ta][ca0 + 1] = static_cast<_Float16>(v0.y);
                    sa[ta][ca0 + 2] = static_cast<_Float16>(v0.z); sa[ta][ca0 + 3] = static_cast<_Float16>(v0.w);
                    sa[ta][ca0 + 4] = static_cast<_Float16>(v1.x); sa[ta][ca0 + 5] = static_cast<_Float16>(v1.y);
                    sa[ta][ca0 + 6] = static_cast<_Float16>(v1.z); sa[ta][ca0 + 7] = static_cast<_Float16>(v1.w);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sa[ta][ca0 + i] = static_cast<_Float16>(0.0f);
                }
                if (valid_r) {
                    const int ql_off = ((sub & 1) ? 32 : 0) + q_seg * 8;
                    const int qh_off = q_seg * 8;
                    const int hi_nib = (sub >> 1) * 4;
                    const int qh_sh = sub * 2;
                    const float fs = wd * static_cast<float>(sc[sub * 2 + (q_seg >> 1)]);
                    uint2 qlv, qhv;
                    __builtin_memcpy(&qlv, ql + ql_off, 8);
                    __builtin_memcpy(&qhv, qh + qh_off, 8);
                    const unsigned int * qlp = reinterpret_cast<const unsigned int *>(&qlv);
                    const unsigned int * qhp = reinterpret_cast<const unsigned int *>(&qhv);
                    #pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
                        const unsigned int qlw = qlp[wi], qhw = qhp[wi];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int sh = b * 8;
                            const int q = static_cast<int>((((qlw >> sh) >> hi_nib) & 0x0Fu) |
                                                           ((((qhw >> sh) >> qh_sh) & 3u) << 4)) - 32;
                            sb[r][q_seg * 8 + wi * 4 + b] = static_cast<_Float16>(fs * static_cast<float>(q));
                        }
                    }
                }
                __syncthreads();
                {
                    const int m_tile = (wave >> 1) * 16;
                    const int n_tile = (wave & 1) * 32;
                    const int a_row = m_tile + (lane & 15);
                    const int b_row0 = n_tile + (lane & 15);
                    const int b_row1 = b_row0 + 16;
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        wmma_fp16x16 af, b0f, b1f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            af[i] = sa[a_row][kk + i]; b0f[i] = sb[b_row0][kk + i]; b1f[i] = sb[b_row1][kk + i];
                        }
                        c0 = wmma_f16_16x16x16(af, b0f, c0);
                        c1 = wmma_f16_16x16x16(af, b1f, c1);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

void gemm_q6_K_f32(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    if (gemm_tiled_f32_pub(stream, 14, a.m, a.rows, a.cols, a.out, a.w,
                           static_cast<const float *>(a.x))) return;
    const int nb = static_cast<int>(a.cols / kata::QK_K);
    const unsigned int gx = static_cast<unsigned int>((a.rows + 63) / 64);
    if (a.scratch && a.m >= 64) {
        hipLaunchKernelGGL(dequant_q6_K_f16_kernel,
                           dim3(static_cast<unsigned int>(a.rows)), dim3(256), 0, stream,
                           static_cast<const kata::block_q6_K *>(a.w),
                           static_cast<_Float16 *>(a.scratch),
                           static_cast<int>(a.rows), nb);
        const unsigned int gy = static_cast<unsigned int>((a.m + 63) / 64);
        hipLaunchKernelGGL(gemm_f16_wmma64_kernel,
                           dim3(gx, gy), dim3(256), 0, stream,
                           static_cast<const _Float16 *>(a.scratch),
                           static_cast<const float *>(a.x),
                           a.out, static_cast<int>(a.rows), static_cast<int>(a.cols), static_cast<int>(a.m));
        return;
    }
    if (a.m >= 48) {
        const unsigned int gy = static_cast<unsigned int>((a.m + 63) / 64);
        hipLaunchKernelGGL(gemm_q6_K_wmma64_f32_kernel,
                           dim3(gx, gy), dim3(256), 0, stream,
                           static_cast<const kata::block_q6_K *>(a.w),
                           static_cast<const float *>(a.x),
                           a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
        return;
    }
    const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
    hipLaunchKernelGGL(gemm_q6_K_wmma_f32_kernel,
                       dim3(gx, gy), dim3(128), 0, stream,
                       static_cast<const kata::block_q6_K *>(a.w),
                       static_cast<const float *>(a.x),
                       a.out, static_cast<int>(a.rows), nb, static_cast<int>(a.m));
}

void gemm_f32(hipStream_t stream, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    if (a.rows >= 16 && a.m >= 2 &&
        gemm_tiled_f32_pub(stream, 0, a.m, a.rows, a.cols, a.out, a.w,
                           static_cast<const float *>(a.x))) return;
    // Temporary bisect hook (EXP-0107 §7): KATA_GEMM_F32_SCALAR forces the
    // per-row oracle so a batched-only divergence can be localised to a tile path.
    static const bool scalar_only = std::getenv("KATA_GEMM_F32_SCALAR") != nullptr;
    if (!scalar_only && a.rows <= 64 && (a.cols % 32) == 0 && a.m >= 16) {
        const unsigned int gx = static_cast<unsigned int>((a.rows + 31) / 32);
        const unsigned int gy = static_cast<unsigned int>((a.m + 31) / 32);
        hipLaunchKernelGGL(gemm_f32_router_wmma_kernel,
                           dim3(gx, gy), dim3(128), 0, stream,
                           a.m, a.rows, a.cols, a.out,
                           static_cast<const float *>(a.w),
                           static_cast<const float *>(a.x));
        return;
    }
    if (!scalar_only && a.rows <= 64 && (a.cols % 16) == 0 && a.m >= 4) {
        const unsigned int gy = static_cast<unsigned int>((a.m + 15) / 16);
        hipLaunchKernelGGL(gemm_f32_router_kernel,
                           dim3(1, gy), dim3(256), 0, stream,
                           a.m, a.rows, a.cols, a.out,
                           static_cast<const float *>(a.w),
                           static_cast<const float *>(a.x));
        return;
    }
    hipLaunchKernelGGL(gemm_f32_kernel,
                       dim3(static_cast<unsigned int>(a.rows), static_cast<unsigned int>(a.m)),
                       dim3(256), 0, stream,
                       a.m, a.rows, a.cols, a.out,
                       static_cast<const float *>(a.w),
                       static_cast<const float *>(a.x));
}

void moe_gather_q8_K(hipStream_t stream, const void * src_q8_K, void * dst_q8_K,
                     const uint32_t * d_tok_idx, size_t n_pairs, size_t cols) {
    const size_t row_bytes = (cols / kata::QK_K) * sizeof(kata::block_q8_K);
    const size_t n4 = row_bytes >> 2;
    if (n_pairs == 0 || n4 == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n4 + threads - 1) / threads);
    hipLaunchKernelGGL(moe_gather_q8_K_kernel,
                       dim3(blocks, static_cast<unsigned int>(n_pairs)),
                       dim3(threads), 0, stream,
                       static_cast<const char *>(src_q8_K),
                       static_cast<char *>(dst_q8_K),
                       d_tok_idx, n_pairs, row_bytes);
}

void moe_gather_f16(hipStream_t stream, const float * src, void * dst_f16,
                    const uint32_t * d_tok_idx, size_t n_pairs, size_t cols) {
    if (n_pairs == 0 || cols == 0) return;
    hipLaunchKernelGGL(moe_gather_f16_kernel,
                       dim3(static_cast<unsigned int>(n_pairs)),
                       dim3(256), 0, stream,
                       src, static_cast<_Float16 *>(dst_f16), d_tok_idx, n_pairs, cols);
}

void moe_scatter_add(hipStream_t stream, const float * src_down, float * dst,
                     const uint32_t * d_tok_pair_idx, const float * d_tok_pair_w,
                     size_t m, size_t nu, size_t cols) {
    if (m == 0 || cols == 0) return;
    const unsigned int threads = 256;
    if ((cols & 3) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_down) & 15) == 0) {
        const size_t cols4 = cols / 4;
        const unsigned int blocks = static_cast<unsigned int>((cols4 + threads - 1) / threads);
        hipLaunchKernelGGL(moe_scatter_add_vec4_kernel,
                           dim3(blocks, static_cast<unsigned int>(m)),
                           dim3(threads), 0, stream,
                           src_down, dst, d_tok_pair_idx, d_tok_pair_w, m, nu, cols4);
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cols + threads - 1) / threads);
    hipLaunchKernelGGL(moe_scatter_add_kernel,
                       dim3(blocks, static_cast<unsigned int>(m)),
                       dim3(threads), 0, stream,
                       src_down, dst, d_tok_pair_idx, d_tok_pair_w, m, nu, cols);
}

void rope_batch(hipStream_t stream, const kata::RopeBatchArgs & a) {
    const size_t total = a.n_heads * (a.head_dim >> 1);
    if (a.m == 0 || total == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(rope_batch_kernel,
                       dim3(blocks, static_cast<unsigned int>(a.m)),
                       dim3(threads), 0, stream,
                       a.x, a.n_heads, a.head_dim, a.pos0, a.theta_base, a.interleaved,
                       a.cos_t, a.sin_t);
}

void write_kv_batch(hipStream_t stream, const kata::WriteKvBatchArgs & a) {
    const size_t total = a.n_kv_heads * a.head_dim;
    if (a.m == 0 || total == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    if (a.kv_dtype == kata::KvDtype::Int8) {
        hipLaunchKernelGGL(write_kv_batch_kernel<kata::KvDtype::Int8>,
                           dim3(blocks, static_cast<unsigned int>(a.m)),
                           dim3(threads), 0, stream,
                           a.k_cache, a.v_cache, a.pos0, a.n_ctx,
                           a.n_kv_heads, a.head_dim, a.src_k, a.src_v, a.k_scales, a.v_scales);
    } else if (a.kv_dtype == kata::KvDtype::Int4) {
        hipLaunchKernelGGL(write_kv_batch_kernel<kata::KvDtype::Int4>,
                           dim3(blocks, static_cast<unsigned int>(a.m)),
                           dim3(threads), 0, stream,
                           a.k_cache, a.v_cache, a.pos0, a.n_ctx,
                           a.n_kv_heads, a.head_dim, a.src_k, a.src_v, a.k_scales, a.v_scales);
    } else if (a.kv_dtype == kata::KvDtype::Fp16) {
        hipLaunchKernelGGL(write_kv_batch_kernel<kata::KvDtype::Fp16>,
                           dim3(blocks, static_cast<unsigned int>(a.m)),
                           dim3(threads), 0, stream,
                           a.k_cache, a.v_cache, a.pos0, a.n_ctx,
                           a.n_kv_heads, a.head_dim, a.src_k, a.src_v, a.k_scales, a.v_scales);
    } else {
        hipLaunchKernelGGL(write_kv_batch_kernel<kata::KvDtype::Fp32>,
                           dim3(blocks, static_cast<unsigned int>(a.m)),
                           dim3(threads), 0, stream,
                           a.k_cache, a.v_cache, a.pos0, a.n_ctx,
                           a.n_kv_heads, a.head_dim, a.src_k, a.src_v, a.k_scales, a.v_scales);
    }
}

// ---------------------------------------------------------------------------
// Qwen4 QSA: indexer keys/scores, top-k cell selection and sparse attention.
// Geometry fixed to the shipped model: idx_n_head 4, idx_dim 128, block 4,
// top-k 1536 cells (width min(n_kv, 1539)), partial NeoX rope 64 dims, base 1e7.
// ---------------------------------------------------------------------------
namespace qsa {
constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kBlock = 4;
constexpr int kTopK = 1024;
constexpr int kWidth = kTopK + kBlock - 1;  // 1027
constexpr int kRot = 64;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffull, v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum128(float v, float * red) {
    const int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if ((tid >> 5) == 0) {
        float t = (tid & 31) < 4 ? red[tid & 31] : 0.0f;
        t = warp_sum(t);
        if ((tid & 31) == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float rn_f16(float x) {
    return static_cast<float>(static_cast<_Float16>(x));
}

// Partial NeoX rotation from the float64-built cos/sin table (row = position).
__global__ void rope_partial_neox_table_kernel(const float * __restrict__ cos_tab,
                                               const float * __restrict__ sin_tab,
                                               float * __restrict__ x, int m, int n_heads,
                                               int head_dim, int rotary_dim, int pos0) {
    const size_t row = blockIdx.x;
    const int pair = threadIdx.x;
    const int half = rotary_dim >> 1;
    if (row >= static_cast<size_t>(m) * n_heads || pair >= half) return;
    const int t = static_cast<int>(row) / n_heads;
    const size_t tab = static_cast<size_t>(pos0 + t) * half + pair;
    const float c = cos_tab[tab];
    const float s = sin_tab[tab];
    float * r = x + row * head_dim;
    const float x0 = r[pair];
    const float x1 = r[pair + half];
    r[pair] = x0 * c - x1 * s;
    r[pair + half] = x0 * s + x1 * c;
}

__device__ __forceinline__ float bf16_round(float f) {
    uint32_t i = __float_as_uint(f);
    if ((i & 0x7fffffffu) > 0x7f800000u)
        return __uint_as_float((i & 0xffff0000u) | 0x0040u);
    i = (i + ((i >> 16) & 1u) + 0x7fffu) & 0xffff0000u;
    return __uint_as_float(i);
}

// BF16 weights + BF16-rounded activation, lane-strided FMA and warp
// reduction in the same order as Strata's project_bf16 / bf16_gemv.
template <bool PreRounded>
__global__ void bf16_proj_kernel(const float * __restrict__ x,
                                 const uint16_t * __restrict__ w,
                                 float * __restrict__ out, int m, int rows, int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (o >= rows || t >= m) return;
    const float * xr = x + static_cast<size_t>(t) * cols;
    const uint16_t * wr = w + static_cast<size_t>(o) * cols;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        const float xv = PreRounded ? xr[i] : bf16_round(xr[i]);
        const float wv = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
        acc += xv * wv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffull, acc, off, 32);
    if (lane == 0) out[static_cast<size_t>(t) * rows + o] = acc;
}

// Tiled exact-order BF16 projection: each block computes 8 output rows for
// up to T tokens, loading x once into shared memory and reusing each BF16
// weight across T tokens. Per-output accumulation and warp reduction order
// are identical to bf16_proj_kernel, so outputs are bitwise identical.
template <bool PreRounded, int T, int R>
__global__ void bf16_proj_tiled_kernel(const float * __restrict__ x,
                                       const uint16_t * __restrict__ w,
                                       float * __restrict__ out, int m, int rows, int cols) {
    extern __shared__ uint16_t sx[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    const int t0 = blockIdx.y * T;
    const int tid = threadIdx.x;
    for (int t = 0; t < T; ++t) {
        const int tok = t0 + t;
        uint16_t * dst = sx + t * cols;
        if (tok < m) {
            const float * src = x + static_cast<size_t>(tok) * cols;
            for (int i = tid; i < cols; i += blockDim.x) {
                const float xv = PreRounded ? src[i] : bf16_round(src[i]);
                uint32_t bits;
                __builtin_memcpy(&bits, &xv, 4);
                dst[i] = static_cast<uint16_t>(bits >> 16);
            }
        } else {
            for (int i = tid; i < cols; i += blockDim.x) dst[i] = 0;
        }
    }
    __syncthreads();
    if (row0 >= rows) return;
    float acc[R][T];
    const uint16_t * wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = w + static_cast<size_t>((row0 + r < rows) ? (row0 + r) : (rows - 1)) * cols;
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    }
    for (int i = lane; i < cols; i += 32) {
        float xv[T];
        #pragma unroll
        for (int t = 0; t < T; ++t)
            xv[t] = __uint_as_float(static_cast<uint32_t>(sx[t * cols + i]) << 16);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float wv = __uint_as_float(static_cast<uint32_t>(wr[r][i]) << 16);
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] += xv[t] * wv;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < T; ++t)
                acc[r][t] += __shfl_down_sync(0xffffffffull, acc[r][t], off, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) continue;
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int tok = t0 + t;
                if (tok < m)
                    out[static_cast<size_t>(tok) * rows + row0 + r] = acc[r][t];
            }
        }
    }
}

// Per-head RMSNorm + partial NeoX rope for the indexer query projection.
__global__ void norm_rope_q_kernel(const float * __restrict__ raw_q,
                                   const float * __restrict__ w_norm,
                                   const float * __restrict__ cos_tab,
                                   const float * __restrict__ sin_tab,
                                   float * __restrict__ q_idx, int m, int pos0,
                                   float eps) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    if (t >= m) return;
    __shared__ float s_y[kIdxDim];
    __shared__ float red[4];
    const size_t base = (static_cast<size_t>(t) * kIdxHeads + h) * kIdxDim;
    const float x = raw_q[base + tid];
    const float ss = block_sum128(x * x, red);
    const float inv = rsqrtf(ss / static_cast<float>(kIdxDim) + eps);
    s_y[tid] = inv * x * w_norm[tid];
    __syncthreads();
    if (tid < kRot / 2) {
        const size_t tab = static_cast<size_t>(pos0 + t) * (kRot / 2) + tid;
        const float c = cos_tab[tab];
        const float s = sin_tab[tab];
        const float x0 = s_y[tid];
        const float x1 = s_y[tid + kRot / 2];
        q_idx[base + tid] = x0 * c - x1 * s;
        q_idx[base + tid + kRot / 2] = x0 * s + x1 * c;
    } else if (tid >= kRot) {
        q_idx[base + tid] = s_y[tid];
    }
}

// Completes one pooled indexer key per finished 4-cell block.
__global__ void pool_blocks_kernel(const float * __restrict__ raw_k,
                                   const float * __restrict__ w_k_norm,
                                   const float * __restrict__ cos_tab,
                                   const float * __restrict__ sin_tab,
                                   float * __restrict__ pooled, float * __restrict__ tail,
                                   int m, int old_n_kv, float eps,
                                   int block_start, int n_new) {
    const int bi = blockIdx.x;
    if (bi >= n_new) return;
    const int b = block_start + bi;
    const int tid = threadIdx.x;
    __shared__ float s_y[kIdxDim];
    __shared__ float red[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        const int p = b * kBlock + i;
        const float v = (p < old_n_kv)
            ? tail[(p & 3) * kIdxDim + tid]
            : rn_f16(raw_k[static_cast<size_t>(p - old_n_kv) * kIdxDim + tid]);
        sum = (i == 0) ? v : sum + v;
    }
    const float mean = 0.25f * sum;
    const float ss = block_sum128(mean * mean, red);
    const float inv = rsqrtf(ss / static_cast<float>(kIdxDim) + eps);
    s_y[tid] = inv * mean * w_k_norm[tid];
    __syncthreads();
    float * dst = pooled + static_cast<size_t>(b) * kIdxDim;
    if (tid < kRot / 2) {
        const size_t tab = static_cast<size_t>(b * kBlock) * (kRot / 2) + tid;
        const float c = cos_tab[tab];
        const float s = sin_tab[tab];
        const float x0 = s_y[tid];
        const float x1 = s_y[tid + kRot / 2];
        dst[tid] = x0 * c - x1 * s;
        dst[tid + kRot / 2] = x0 * s + x1 * c;
    } else if (tid >= kRot) {
        dst[tid] = s_y[tid];
    }
}

// Saves the raw keys of the currently incomplete block into tail[pos % 4].
__global__ void update_tail_kernel(const float * __restrict__ raw_k,
                                   float * __restrict__ tail, int m, int old_n_kv) {
    const int new_n_kv = old_n_kv + m;
    const int tail_count = new_n_kv & 3;
    const int base = new_n_kv - tail_count;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    if (s >= tail_count) return;
    const int p = base + s;
    if (p < old_n_kv) return;
    tail[s * kIdxDim + tid] = rn_f16(raw_k[static_cast<size_t>(p - old_n_kv) * kIdxDim + tid]);
}

// score[q][b] = sum_h relu(dot(pooled[b], q_idx[q][h])), one warp per block
// (legacy A arm for the multi-block warp kernel below).
__global__ void block_scores_kernel(const float * __restrict__ q_idx,
                                    const float * __restrict__ pooled,
                                    float * __restrict__ scores, int nq, int pos0,
                                    int score_stride, int max_blocks) {
    const int q = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.y * 8 + warp;
    if (q >= nq || b >= max_blocks) return;
    const int pos = pos0 + q;
    const int n_vis = (pos + 1) >> 2;
    float out = -1e30f;
    if (b < n_vis) {
        const float4 pv = *reinterpret_cast<const float4 *>(
            pooled + static_cast<size_t>(b) * kIdxDim + lane * 4);
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            const float4 qv = *reinterpret_cast<const float4 *>(
                q_idx + (static_cast<size_t>(q) * kIdxHeads + h) * kIdxDim + lane * 4);
            float dot = pv.x * qv.x + pv.y * qv.y + pv.z * qv.z + pv.w * qv.w;
            dot = warp_sum(dot);
            sum += fmaxf(dot, 0.0f);
        }
        out = sum;
    }
    if (lane == 0) scores[static_cast<size_t>(q) * score_stride + b] = out;
}

// Four blocks per warp: q_idx stays in registers across the four pooled
// blocks and the 16 independent dot reductions are interleaved, hiding the
// shuffle latency that dominated the one-block kernel at long context.
__global__ void block_scores_warp4_kernel(const float * __restrict__ q_idx,
                                          const float * __restrict__ pooled,
                                          float * __restrict__ scores, int nq, int pos0,
                                          int score_stride, int max_blocks) {
    const int q = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = (blockIdx.y * 8 + warp) * 4;
    if (q >= nq || b0 >= max_blocks) return;
    const int pos = pos0 + q;
    const int n_vis = (pos + 1) >> 2;
    float4 qv[4];
    #pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        qv[h] = *reinterpret_cast<const float4 *>(
            q_idx + (static_cast<size_t>(q) * kIdxHeads + h) * kIdxDim + lane * 4);
    }
    float4 pv[4];
    bool vis[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = b0 + i;
        vis[i] = (b < max_blocks) && (b < n_vis);
        pv[i] = vis[i]
            ? *reinterpret_cast<const float4 *>(
                  pooled + static_cast<size_t>(b) * kIdxDim + lane * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
    }
    float d[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h)
            d[i][h] = pv[i].x * qv[h].x + pv[i].y * qv[h].y +
                      pv[i].z * qv[h].z + pv[i].w * qv[h].w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int h = 0; h < kIdxHeads; ++h)
                d[i][h] += __shfl_xor_sync(0xffffffffull, d[i][h], off, 32);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = b0 + i;
            if (b < max_blocks) {
                float out = -1e30f;
                if (b < n_vis) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h)
                        sum += fmaxf(d[i][h], 0.0f);
                    out = sum;
                }
                scores[static_cast<size_t>(q) * score_stride + b] = out;
            }
        }
    }
}

#if KATA_WMMA_ARCH
// Matrix-core block scorer: 4 queries (4 heads each = 16 WMMA rows) x 64
// blocks per CTA, K=128. FP16 inputs, FP32 accumulation; scores rounded once
// to FP16 operands (opt-out KATA_QSA_SCORES_WMMA=0).
__global__ void block_scores_wmma_kernel(const float * __restrict__ q_idx,
                                         const float * __restrict__ pooled,
                                         float * __restrict__ scores, int nq, int pos0,
                                         int score_stride, int max_blocks) {
    constexpr int QPER = 4;
    constexpr int BPER = 64;
    constexpr int SPAD = 136;
    __shared__ __align__(16) _Float16 sA[16][SPAD];
    __shared__ __align__(16) _Float16 sB[BPER][SPAD];
    const int tid = threadIdx.x;   // 128 = 4 warps
    const int q0 = static_cast<int>(blockIdx.x) * QPER;
    const int b0 = static_cast<int>(blockIdx.y) * BPER;
    if (q0 >= nq || b0 >= max_blocks) return;
    const int qlast = (q0 + QPER - 1 < nq) ? (q0 + QPER - 1) : (nq - 1);
    const int n_vis_max = (pos0 + qlast + 1) >> 2;
    // A: 16 rows (query-local*4 + head) x 128.
    for (int i = tid; i < 16 * 32; i += 128) {
        const int row = i >> 5;
        const int c4 = (i & 31) * 4;
        const int q = q0 + (row >> 2);
        const int h = row & 3;
        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        if (q < nq) {
            v = *reinterpret_cast<const float4 *>(
                q_idx + (static_cast<size_t>(q) * 4 + h) * 128 + c4);
        }
        const _Float16 hv[4] = {static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                                static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        __builtin_memcpy(&sA[row][c4], hv, sizeof(hv));
    }
    // B: 64 blocks x 128; invisible blocks stay zero.
    for (int i = tid; i < BPER * 32; i += 128) {
        const int row = i >> 5;
        const int c4 = (i & 31) * 4;
        const int b = b0 + row;
        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        if (b < max_blocks && b < n_vis_max) {
            v = *reinterpret_cast<const float4 *>(
                pooled + static_cast<size_t>(b) * 128 + c4);
        }
        const _Float16 hv[4] = {static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                                static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        __builtin_memcpy(&sB[row][c4], hv, sizeof(hv));
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int brow = warp * 16 + (lane & 15);
    wmma_fp32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        wmma_fp16x16 af, bf;
        __builtin_memcpy(&af, &sA[lane & 15][k], sizeof(af));
        __builtin_memcpy(&bf, &sB[brow][k], sizeof(bf));
        acc = wmma_f16_16x16x16(af, bf, acc);
    }
    float part[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        part[i] = __shfl_xor_sync(0xffffffffull, acc[i], 16);
    if (lane < 16) {
        const int b = b0 + warp * 16 + lane;
        if (b < max_blocks) {
            #pragma unroll
            for (int ql = 0; ql < QPER; ++ql) {
                const int q = q0 + ql;
                if (q >= nq) continue;
                const int n_vis = (pos0 + q + 1) >> 2;
                float s = -1e30f;
                if (b < n_vis) {
                    s = fmaxf(acc[2 * ql], 0.0f) + fmaxf(acc[2 * ql + 1], 0.0f) +
                        fmaxf(part[2 * ql], 0.0f) + fmaxf(part[2 * ql + 1], 0.0f);
                }
                scores[static_cast<size_t>(q) * score_stride + b] = s;
            }
        }
    }
}
#endif

__device__ __forceinline__ uint32_t sort_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Top-k cell selection per query. Below width 1539 the selection is identity.
// Above it, the 3-cell tail is forced selected and the top 384 blocks (+) the
// boundary block's first rem cells are emitted in ascending cell order.
__global__ void select_topk_kernel(const float * __restrict__ scores,
                                   int32_t * __restrict__ ids, int nq, int pos0,
                                   int score_stride, int ids_stride) {
    const int q = blockIdx.x;
    if (q >= nq) return;
    const int tid = threadIdx.x;  // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos = pos0 + q;
    const int n_kv = pos + 1;
    int32_t * row = ids + static_cast<size_t>(q) * ids_stride;
    if (n_kv <= kWidth) {
        for (int i = tid; i < n_kv; i += 256) row[i] = i;
        return;
    }
    const int n_vis = n_kv >> 2;
    const int tail_count = n_kv & 3;
    const int rem = 3 - tail_count;
    const int ksel = kTopK / kBlock + (rem > 0 ? 1 : 0);
    __shared__ int hist[256];
    __shared__ int sh_eq_cnt[8], sh_eq_off[8];
    __shared__ int sh_sel_cnt[8], sh_sel_off[8];
    __shared__ int sh_cell_tot[8], sh_cell_off[8];
    __shared__ uint32_t s_chosen;
    __shared__ int s_rank;
    __shared__ uint32_t s_tie_needed, s_tie_seen, s_out_pos, s_blocks_emitted;
    const float * srow = scores + static_cast<size_t>(q) * score_stride;
    uint32_t mask = 0, prefix = 0;
    int rank = ksel - 1;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n_vis; i += 256) {
            const uint32_t k = sort_key(srow[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int r = rank;
            int chosen = 0;
            for (int d = 255; d >= 0; --d) {
                if (r < hist[d]) { chosen = d; break; }
                r -= hist[d];
            }
            s_chosen = static_cast<uint32_t>(chosen);
            s_rank = r;
        }
        __syncthreads();
        prefix |= s_chosen << shift;
        mask |= 0xFFu << shift;
        rank = s_rank;
        __syncthreads();
    }
    if (tid == 0) {
        s_tie_needed = static_cast<uint32_t>(rank + 1);
        s_tie_seen = 0;
        s_out_pos = 0;
        s_blocks_emitted = 0;
    }
    __syncthreads();
    const uint32_t thr = prefix;
    const uint32_t tie_needed = s_tie_needed;
    for (int base = 0; base < n_vis; base += 256) {
        const uint32_t tie_seen = s_tie_seen;
        const uint32_t out_base = s_out_pos;
        const uint32_t blocks_emitted = s_blocks_emitted;
        const int b = base + tid;
        const bool valid = (b < n_vis);
        uint32_t key = 0;
        if (valid) key = sort_key(srow[b]);
        const bool is_gt = valid && key > thr;
        const bool is_eq = valid && key == thr;
        const unsigned eq_mask = __ballot_sync(0xffffffffull, is_eq);
        const int eq_local = __popc(eq_mask & ((1u << lane) - 1u));
        if (lane == 0) sh_eq_cnt[warp] = __popc(eq_mask);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) { sh_eq_off[w] = acc; acc += sh_eq_cnt[w]; }
            sh_eq_cnt[0] = acc;
        }
        __syncthreads();
        const int chunk_ties = sh_eq_cnt[0];
        const int eq_before = sh_eq_off[warp] + eq_local;
        const bool sel = valid && (is_gt || (is_eq && (tie_seen + static_cast<uint32_t>(eq_before)) < tie_needed));
        const unsigned sel_mask = __ballot_sync(0xffffffffull, sel);
        const int sel_local = __popc(sel_mask & ((1u << lane) - 1u));
        if (lane == 0) sh_sel_cnt[warp] = __popc(sel_mask);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) { sh_sel_off[w] = acc; acc += sh_sel_cnt[w]; }
            sh_sel_cnt[0] = acc;
        }
        __syncthreads();
        const int chunk_sel = sh_sel_cnt[0];
        int cells = 0;
        if (sel) {
            const bool boundary = is_eq &&
                (tie_seen + static_cast<uint32_t>(eq_before) == tie_needed - 1u);
            cells = (rem > 0 && boundary) ? rem : 4;
        }
        int up = cells;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffull, up, o);
            if (lane >= o) up += v;
        }
        const int warp_cells = __shfl_sync(0xffffffffull, up, 31);
        if (lane == 0) sh_cell_tot[warp] = warp_cells;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) { sh_cell_off[w] = acc; acc += sh_cell_tot[w]; }
            sh_cell_tot[0] = acc;
        }
        __syncthreads();
        const int chunk_cells = sh_cell_tot[0];
        if (sel) {
            const int cell_off = sh_cell_off[warp] + (up - cells);
            int32_t * dst = row + out_base + cell_off;
            for (int i = 0; i < cells; ++i) dst[i] = b * kBlock + i;
        }
        if (tid == 0) {
            s_tie_seen = tie_seen + static_cast<uint32_t>(chunk_ties);
            s_out_pos = out_base + static_cast<uint32_t>(chunk_cells);
            s_blocks_emitted = blocks_emitted + static_cast<uint32_t>(chunk_sel);
        }
        __syncthreads();
    }
    if (tid < tail_count) row[s_out_pos + tid] = n_vis * kBlock + tid;
}

template <kata::KvDtype DType, bool IlpReductions, bool HalfQK>
__global__ void sparse_attn_kernel(const float * __restrict__ q,
                                   const int32_t * __restrict__ ids,
                                   const void * __restrict__ k_cache,
                                   const void * __restrict__ v_cache,
                                   const void * __restrict__ k_scales,
                                   const void * __restrict__ v_scales,
                                   float * __restrict__ out, int nq, int pos0,
                                   int ids_stride, int n_ctx, int n_heads,
                                   int n_kv_heads, int head_dim, float scale) {
    constexpr int HD = 256;
    constexpr int TILE = 4;
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= nq || kvh >= n_kv_heads) return;
    const int tid = threadIdx.x;  // 256 = 8 warps, one per query head
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr bool UseHalfK = IlpReductions && HalfQK;
    __shared__ float sK[UseHalfK ? 1 : TILE][UseHalfK ? 1 : HD + (HD >> 5)];
    __shared__ __align__(16) __half2 sK2[UseHalfK ? TILE : 1][UseHalfK ? 132 : 1];
    __shared__ float sV[TILE][HD + (HD >> 5)];
    const int head = kvh * 8 + warp;
    const int pos = pos0 + t;
    const int width = (pos + 1 < kWidth) ? (pos + 1) : kWidth;
    const int32_t * idrow = ids + static_cast<size_t>(t) * ids_stride;
    const float * qrow = q + (static_cast<size_t>(t) * n_heads + head) * HD;
    float qr[8];
    float q32[32];
    __half2 qh2[16];
    if constexpr (UseHalfK) {
        const int r = lane & 7;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d = r * 32 + 2 * j;
            qh2[j] = __floats2half2_rn(qrow[d], qrow[d + 1]);
        }
    } else if constexpr (IlpReductions) {
        const int r = lane & 7;
        #pragma unroll
        for (int i = 0; i < 32; ++i) q32[i] = qrow[r * 32 + i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) qr[i] = qrow[lane + 32 * i];
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mmax = -1e30f, lsum = 0.0f;
    const size_t head_off = static_cast<size_t>(kvh) * n_ctx * HD;
    const int n_blk = HD >> 5;
    const size_t s_head_off = static_cast<size_t>(kvh) * n_ctx * n_blk;
    const int k_local = tid >> 5;
    const int d0 = lane * 8;
    for (int j0 = 0; j0 < width; j0 += TILE) {
        const int nt = (width - j0 < TILE) ? (width - j0) : TILE;
        if (k_local < nt) {
            const int cell = idrow[j0 + k_local];
            const size_t off = head_off + static_cast<size_t>(cell) * HD + d0;
            float kf[8], vf[8];
            if constexpr (DType == kata::KvDtype::Fp16) {
                const uint4 kp = *reinterpret_cast<const uint4 *>(
                    static_cast<const _Float16 *>(k_cache) + off);
                const uint4 vp = *reinterpret_cast<const uint4 *>(
                    static_cast<const _Float16 *>(v_cache) + off);
                const _Float16 * kh = reinterpret_cast<const _Float16 *>(&kp);
                const _Float16 * vh = reinterpret_cast<const _Float16 *>(&vp);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kf[i] = static_cast<float>(kh[i]);
                    vf[i] = static_cast<float>(vh[i]);
                }
            } else if constexpr (DType == kata::KvDtype::Fp32) {
                const float * kp = static_cast<const float *>(k_cache) + off;
                const float * vp = static_cast<const float *>(v_cache) + off;
                const float4 a = *reinterpret_cast<const float4 *>(kp);
                const float4 b = *reinterpret_cast<const float4 *>(kp + 4);
                const float4 c = *reinterpret_cast<const float4 *>(vp);
                const float4 d = *reinterpret_cast<const float4 *>(vp + 4);
                kf[0] = a.x; kf[1] = a.y; kf[2] = a.z; kf[3] = a.w;
                kf[4] = b.x; kf[5] = b.y; kf[6] = b.z; kf[7] = b.w;
                vf[0] = c.x; vf[1] = c.y; vf[2] = c.z; vf[3] = c.w;
                vf[4] = d.x; vf[5] = d.y; vf[6] = d.z; vf[7] = d.w;
            } else if constexpr (DType == kata::KvDtype::Int8) {
                const int8_t * kh = static_cast<const int8_t *>(k_cache) + off;
                const int8_t * vh = static_cast<const int8_t *>(v_cache) + off;
                const size_t sidx = s_head_off + static_cast<size_t>(cell) * n_blk + (d0 >> 5);
                const float ks = static_cast<float>(static_cast<const _Float16 *>(k_scales)[sidx]);
                const float vs = static_cast<float>(static_cast<const _Float16 *>(v_scales)[sidx]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kf[i] = static_cast<float>(kh[i]) * ks;
                    vf[i] = static_cast<float>(vh[i]) * vs;
                }
            } else {
                const size_t bstride = static_cast<size_t>(HD >> 1);
                const size_t b_off = static_cast<size_t>(kvh) * n_ctx * bstride +
                                     static_cast<size_t>(cell) * bstride + static_cast<size_t>(d0 >> 1);
                const uint32_t kb = *reinterpret_cast<const uint32_t *>(
                    static_cast<const uint8_t *>(k_cache) + b_off);
                const uint32_t vb = *reinterpret_cast<const uint32_t *>(
                    static_cast<const uint8_t *>(v_cache) + b_off);
                const size_t sidx = s_head_off + static_cast<size_t>(cell) * n_blk + (d0 >> 5);
                const float ks = static_cast<float>(static_cast<const _Float16 *>(k_scales)[sidx]);
                const float vs = static_cast<float>(static_cast<const _Float16 *>(v_scales)[sidx]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int kq = static_cast<int>((kb >> (4 * i)) & 0x0Fu) - 8;
                    const int vq = static_cast<int>((vb >> (4 * i)) & 0x0Fu) - 8;
                    kf[i] = static_cast<float>(kq) * ks;
                    vf[i] = static_cast<float>(vq) * vs;
                }
            }
            if constexpr (UseHalfK) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = lane * 4 + j;
                    sK2[k_local][p ^ (p >> 5)] = __floats2half2_rn(kf[2 * j], kf[2 * j + 1]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sK[k_local][d0 + i + (d0 >> 5)] = kf[i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[k_local][d0 + i + (d0 >> 5)] = vf[i];
        }
        __syncthreads();
        if constexpr (IlpReductions) {
            // Four cells run in parallel (8 lanes per cell, 32 dims per lane);
            // a batched online-softmax step updates all four at once.
            const int grp = lane >> 3;
            const int r = lane & 7;
            for (int sub = 0; sub < nt; sub += 4) {
                const int cl = sub + grp;
                float dot = 0.0f;
                if (cl < nt) {
                    if constexpr (HalfQK) {
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int p = r * 16 + j;
                            dot = amd_mixed_dot(qh2[j], sK2[cl][p ^ (p >> 5)], dot, false);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 32; ++i)
                            dot = fmaf(q32[i], sK[cl][33 * r + i], dot);
                    }
                }
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                    dot += __shfl_xor_sync(0xffffffffull, dot, off, 8);
                constexpr float kLog2e = 1.4426950408889634f;
                float s4[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sj = __shfl_sync(0xffffffffull, dot, j * 8);
                    s4[j] = (sub + j < nt) ? sj * (scale * kLog2e) : -1e30f;
                }
                float mn = mmax;
                #pragma unroll
                for (int j = 0; j < 4; ++j) mn = fmaxf(mn, s4[j]);
                const float alpha = exp2f(mmax - mn);
                float p4[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    p4[j] = (sub + j < nt) ? exp2f(s4[j] - mn) : 0.0f;
                lsum = lsum * alpha + p4[0] + p4[1] + p4[2] + p4[3];
                mmax = mn;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (sub + j < nt) {
                        const int cell = sub + j;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[i] = fmaf(p4[j], sV[cell][lane + 33 * i], acc[i]);
                    }
                }
            }
        } else {
            for (int r = 0; r < nt; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    dot = fmaf(qr[i], sK[r][lane + 33 * i], dot);
                dot = warp_sum(dot);
                const float sc = dot * scale;
                const float mn = fmaxf(mmax, sc);
                const float alpha = expf(mmax - mn);
                const float p = expf(sc - mn);
                lsum = lsum * alpha + p;
                mmax = mn;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[i] = fmaf(p, sV[r][lane + 33 * i], acc[i] * alpha);
            }
        }
        __syncthreads();
    }
    const float inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    float * orow = out + (static_cast<size_t>(t) * n_heads + head) * HD;
    #pragma unroll
    for (int i = 0; i < 8; ++i) orow[lane + 32 * i] = acc[i] * inv;
}

// Two query heads per warp: 4 warps (128 threads) cover all 8 heads of a KV
// head, sharing each K/V shared-memory load across both heads. Arithmetic per
// head is identical to the one-head kernel (same FMA and softmax order).
template <kata::KvDtype DType>
__global__ void sparse_attn_2h_kernel(const float * __restrict__ q,
                                      const int32_t * __restrict__ ids,
                                      const void * __restrict__ k_cache,
                                      const void * __restrict__ v_cache,
                                      const void * __restrict__ k_scales,
                                      const void * __restrict__ v_scales,
                                      float * __restrict__ out, int nq, int pos0,
                                      int ids_stride, int n_ctx, int n_heads,
                                      int n_kv_heads, int head_dim, float scale) {
    constexpr int HD = 256;
    constexpr int TILE = 4;
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= nq || kvh >= n_kv_heads) return;
    const int tid = threadIdx.x;   // 128 = 4 warps, 2 query heads per warp
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sK[TILE][HD + (HD >> 5)];
    __shared__ float sV[TILE][HD + (HD >> 5)];
    const int head0 = kvh * 8 + warp * 2;
    const int head1 = head0 + 1;
    const int pos = pos0 + t;
    const int width = (pos + 1 < kWidth) ? (pos + 1) : kWidth;
    const int32_t * idrow = ids + static_cast<size_t>(t) * ids_stride;
    const float * qrow0 = q + (static_cast<size_t>(t) * n_heads + head0) * HD;
    const float * qrow1 = q + (static_cast<size_t>(t) * n_heads + head1) * HD;
    const int r = lane & 7;
    float q0[32], q1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        q0[i] = qrow0[r * 32 + i];
        q1[i] = qrow1[r * 32 + i];
    }
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mmax0 = -1e30f, lsum0 = 0.0f, mmax1 = -1e30f, lsum1 = 0.0f;
    const size_t head_off = static_cast<size_t>(kvh) * n_ctx * HD;
    const int n_blk = HD >> 5;
    const size_t s_head_off = static_cast<size_t>(kvh) * n_ctx * n_blk;
    const int k_local = warp;
    const int d0 = lane * 8;
    constexpr float kLog2e = 1.4426950408889634f;
    for (int j0 = 0; j0 < width; j0 += TILE) {
        const int nt = (width - j0 < TILE) ? (width - j0) : TILE;
        if (k_local < nt) {
            const int cell = idrow[j0 + k_local];
            const size_t off = head_off + static_cast<size_t>(cell) * HD + d0;
            float kf[8], vf[8];
            if constexpr (DType == kata::KvDtype::Fp16) {
                const uint4 kp = *reinterpret_cast<const uint4 *>(
                    static_cast<const _Float16 *>(k_cache) + off);
                const uint4 vp = *reinterpret_cast<const uint4 *>(
                    static_cast<const _Float16 *>(v_cache) + off);
                const _Float16 * kh = reinterpret_cast<const _Float16 *>(&kp);
                const _Float16 * vh = reinterpret_cast<const _Float16 *>(&vp);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kf[i] = static_cast<float>(kh[i]);
                    vf[i] = static_cast<float>(vh[i]);
                }
            } else if constexpr (DType == kata::KvDtype::Fp32) {
                const float * kp = static_cast<const float *>(k_cache) + off;
                const float * vp = static_cast<const float *>(v_cache) + off;
                const float4 a = *reinterpret_cast<const float4 *>(kp);
                const float4 b = *reinterpret_cast<const float4 *>(kp + 4);
                const float4 c = *reinterpret_cast<const float4 *>(vp);
                const float4 d = *reinterpret_cast<const float4 *>(vp + 4);
                kf[0] = a.x; kf[1] = a.y; kf[2] = a.z; kf[3] = a.w;
                kf[4] = b.x; kf[5] = b.y; kf[6] = b.z; kf[7] = b.w;
                vf[0] = c.x; vf[1] = c.y; vf[2] = c.z; vf[3] = c.w;
                vf[4] = d.x; vf[5] = d.y; vf[6] = d.z; vf[7] = d.w;
            } else if constexpr (DType == kata::KvDtype::Int8) {
                const int8_t * kh = static_cast<const int8_t *>(k_cache) + off;
                const int8_t * vh = static_cast<const int8_t *>(v_cache) + off;
                const size_t sidx = s_head_off + static_cast<size_t>(cell) * n_blk + (d0 >> 5);
                const float ks = static_cast<float>(static_cast<const _Float16 *>(k_scales)[sidx]);
                const float vs = static_cast<float>(static_cast<const _Float16 *>(v_scales)[sidx]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kf[i] = static_cast<float>(kh[i]) * ks;
                    vf[i] = static_cast<float>(vh[i]) * vs;
                }
            } else {
                const size_t bstride = static_cast<size_t>(HD >> 1);
                const size_t b_off = static_cast<size_t>(kvh) * n_ctx * bstride +
                                     static_cast<size_t>(cell) * bstride + static_cast<size_t>(d0 >> 1);
                const uint32_t kb = *reinterpret_cast<const uint32_t *>(
                    static_cast<const uint8_t *>(k_cache) + b_off);
                const uint32_t vb = *reinterpret_cast<const uint32_t *>(
                    static_cast<const uint8_t *>(v_cache) + b_off);
                const size_t sidx = s_head_off + static_cast<size_t>(cell) * n_blk + (d0 >> 5);
                const float ks = static_cast<float>(static_cast<const _Float16 *>(k_scales)[sidx]);
                const float vs = static_cast<float>(static_cast<const _Float16 *>(v_scales)[sidx]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int kq = static_cast<int>((kb >> (4 * i)) & 0x0Fu) - 8;
                    const int vq = static_cast<int>((vb >> (4 * i)) & 0x0Fu) - 8;
                    kf[i] = static_cast<float>(kq) * ks;
                    vf[i] = static_cast<float>(vq) * vs;
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) sK[k_local][d0 + i + (d0 >> 5)] = kf[i];
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[k_local][d0 + i + (d0 >> 5)] = vf[i];
        }
        __syncthreads();
        const int grp = lane >> 3;
        float dot0 = 0.0f, dot1 = 0.0f;
        if (grp < nt) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float kv = sK[grp][33 * r + i];
                dot0 = fmaf(q0[i], kv, dot0);
                dot1 = fmaf(q1[i], kv, dot1);
            }
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            dot0 += __shfl_xor_sync(0xffffffffull, dot0, off, 8);
            dot1 += __shfl_xor_sync(0xffffffffull, dot1, off, 8);
        }
        float s40[4], s41[4], p40[4], p41[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sj0 = __shfl_sync(0xffffffffull, dot0, j * 8);
            const float sj1 = __shfl_sync(0xffffffffull, dot1, j * 8);
            s40[j] = (j < nt) ? sj0 * (scale * kLog2e) : -1e30f;
            s41[j] = (j < nt) ? sj1 * (scale * kLog2e) : -1e30f;
        }
        float mn0 = mmax0, mn1 = mmax1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mn0 = fmaxf(mn0, s40[j]);
            mn1 = fmaxf(mn1, s41[j]);
        }
        const float alpha0 = exp2f(mmax0 - mn0);
        const float alpha1 = exp2f(mmax1 - mn1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p40[j] = (j < nt) ? exp2f(s40[j] - mn0) : 0.0f;
            p41[j] = (j < nt) ? exp2f(s41[j] - mn1) : 0.0f;
        }
        lsum0 = lsum0 * alpha0 + p40[0] + p40[1] + p40[2] + p40[3];
        lsum1 = lsum1 * alpha1 + p41[0] + p41[1] + p41[2] + p41[3];
        mmax0 = mn0;
        mmax1 = mn1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] *= alpha0;
            acc1[i] *= alpha1;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float vv = sV[j][lane + 33 * i];
                    acc0[i] = fmaf(p40[j], vv, acc0[i]);
                    acc1[i] = fmaf(p41[j], vv, acc1[i]);
                }
            }
        }
        __syncthreads();
    }
    const float inv0 = lsum0 > 0.0f ? 1.0f / lsum0 : 0.0f;
    const float inv1 = lsum1 > 0.0f ? 1.0f / lsum1 : 0.0f;
    float * orow0 = out + (static_cast<size_t>(t) * n_heads + head0) * HD;
    float * orow1 = out + (static_cast<size_t>(t) * n_heads + head1) * HD;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        orow0[lane + 32 * i] = acc0[i] * inv0;
        orow1[lane + 32 * i] = acc1[i] * inv1;
    }
}

__device__ __forceinline__ _Float16 f16_from_q4_nibble(int nib) {
    return static_cast<_Float16>(nib - 8);
}

// Exact-int4 16-cell prefill tile on the matrix cores. K/V nibbles are exact
// small integers in FP16; only Q and P need hi+lo splitting. The per-32-dim
// block scale is folded after each warp's QK partial (softmax reduction) and
// into the P fragment before PV, so each product is two WMMA ops instead of
// three and K/V need no lo component or per-value scale multiply.
template <bool Dense>
__global__ void sparse_attn_wmma_int4_kernel(const float * __restrict__ q,
                                             const int32_t * __restrict__ ids,
                                             const void * __restrict__ k_cache,
                                             const void * __restrict__ v_cache,
                                             const void * __restrict__ k_scales,
                                             const void * __restrict__ v_scales,
                                             float * __restrict__ out, int nq, int pos0,
                                             int ids_stride, int n_ctx, int n_heads,
                                             int n_kv_heads, int head_dim, float scale) {
    constexpr int HD = 256;
    constexpr int TILE = 16;
    constexpr int PFSTRIDE = 17;
    constexpr float kLog2e = 1.4426950408889634f;
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= nq || kvh >= n_kv_heads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos0 + t;
    const int width = Dense ? (pos + 1)
                            : ((pos + 1 < kWidth) ? (pos + 1) : kWidth);
    const int32_t * idrow = Dense ? nullptr : ids + static_cast<size_t>(t) * ids_stride;

    // 33-word rows spread the 16 cell rows across banks on the per-lane
    // K fragment load; stride 32 made all 16 lanes hit one bank.
    __shared__ uint32_t sKraw[TILE][33];
    __shared__ uint32_t sVraw[TILE][33];
    __shared__ _Float16 sKsc[TILE][10];
    __shared__ _Float16 sVsc[TILE][8];
    __shared__ float sPf[16][PFSTRIDE];
    __shared__ float sPart[8][16][16];
    __shared__ float sAlpha[16];
    __shared__ float sLsum[16];

    const int qrow = lane & 15;
    const bool q_lo = (qrow >= 8);
    const float * qbase = q + (static_cast<size_t>(t) * n_heads + kvh * 8 + (qrow & 7)) * HD;
    // Rows 0..7 hold the FP16 high part of the 8 query heads, rows 8..15
    // their low part: one packed WMMA yields both halves, summed after QK.
    wmma_fp16x16 qp0, qp1;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d0 = warp * 32 + i;
        const int d1 = d0 + 16;
        const float x0 = qbase[d0];
        const float x1 = qbase[d1];
        const _Float16 h0 = static_cast<_Float16>(x0);
        const _Float16 h1 = static_cast<_Float16>(x1);
        qp0[i] = q_lo ? static_cast<_Float16>(x0 - static_cast<float>(h0)) : h0;
        qp1[i] = q_lo ? static_cast<_Float16>(x1 - static_cast<float>(h1)) : h1;
    }
    for (int idx = tid; idx < 16 * PFSTRIDE; idx += 256) {
        const int r = idx / PFSTRIDE;
        const int c = idx - r * PFSTRIDE;
        if (r >= 8) sPf[r][c] = 0.0f;
    }
    if (tid >= 8 && tid < 16) sAlpha[tid] = 0.0f;
    __syncthreads();

    wmma_fp32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 acc1 = acc0;
    float mmax = -1e30f, lsum = 0.0f;
    const int fused_row = lane & 15;
    const int fused_col = lane & 15;
    const size_t raw_head = static_cast<size_t>(kvh) * n_ctx * (HD >> 1);
    const size_t sc_head = static_cast<size_t>(kvh) * n_ctx * (HD >> 5);
    for (int j0 = 0; j0 < width; j0 += TILE) {
        const int nt = (width - j0 < TILE) ? (width - j0) : TILE;
        if (tid < TILE * 8) {
            const int cl = tid >> 3;
            const int w4 = (tid & 7) * 4;
            uint4 kv = {0, 0, 0, 0}, vv = {0, 0, 0, 0};
            if (cl < nt) {
                const int cell = Dense ? (j0 + cl) : idrow[j0 + cl];
                const size_t b_off = raw_head + static_cast<size_t>(cell) * (HD >> 1) + w4 * 4;
                kv = *reinterpret_cast<const uint4 *>(
                    static_cast<const uint8_t *>(k_cache) + b_off);
                vv = *reinterpret_cast<const uint4 *>(
                    static_cast<const uint8_t *>(v_cache) + b_off);
            }
            sKraw[cl][w4 + 0] = kv.x;
            sKraw[cl][w4 + 1] = kv.y;
            sKraw[cl][w4 + 2] = kv.z;
            sKraw[cl][w4 + 3] = kv.w;
            sVraw[cl][w4 + 0] = vv.x;
            sVraw[cl][w4 + 1] = vv.y;
            sVraw[cl][w4 + 2] = vv.z;
            sVraw[cl][w4 + 3] = vv.w;
        } else {
            const int s = tid - TILE * 8;
            const int cl = s >> 3;
            const int blk = s & 7;
            _Float16 ks = static_cast<_Float16>(0.0f), vs = static_cast<_Float16>(0.0f);
            if (cl < nt) {
                const int cell = Dense ? (j0 + cl) : idrow[j0 + cl];
                const size_t sidx = sc_head + static_cast<size_t>(cell) * 8 + blk;
                ks = static_cast<const _Float16 *>(k_scales)[sidx];
                vs = static_cast<const _Float16 *>(v_scales)[sidx];
            }
            sKsc[cl][blk] = ks;
            sVsc[cl][blk] = vs;
        }
        __syncthreads();

        wmma_fp32x8 cq = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool kcell_valid = (fused_row < nt);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_fp16x16 kh;
            const uint32_t kw0 = kcell_valid ? sKraw[fused_row][warp * 4 + ks * 2] : 0u;
            const uint32_t kw1 = kcell_valid ? sKraw[fused_row][warp * 4 + ks * 2 + 1] : 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = f16_from_q4_nibble(static_cast<int>((kw0 >> (4 * i)) & 0x0Fu));
                kh[8 + i] = f16_from_q4_nibble(static_cast<int>((kw1 >> (4 * i)) & 0x0Fu));
            }
            cq = wmma_f16_16x16x16(ks == 0 ? qp0 : qp1, kh, cq);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sPart[warp][2 * i + (lane >> 4)][lane & 15] = cq[i] + cq[i + 4];
        __syncthreads();

        {
            const int col = lane & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                dot += sPart[k][warp][col] * static_cast<float>(sKsc[col][k]);
            const bool valid_col = (j0 + col < width);
            const float sc = valid_col ? dot * (scale * kLog2e) : -1e30f;
            float mx = sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffull, mx, off, 16));
            const float mn = fmaxf(mmax, mx);
            const float alpha = exp2f(mmax - mn);
            const float p = valid_col ? exp2f(sc - mn) : 0.0f;
            float sum = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffull, sum, off, 16);
            lsum = lsum * alpha + sum;
            mmax = mn;
            if (lane < 16) sPf[warp][col] = p;
            if (lane == 0) sAlpha[warp] = alpha;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = sAlpha[2 * i + (lane >> 4)];
            acc0[i] *= a;
            acc1[i] *= a;
        }
        wmma_fp16x16 ppf;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float ps = sPf[fused_row & 7][i] * static_cast<float>(sVsc[i][warp]);
            const _Float16 h = static_cast<_Float16>(ps);
            ppf[i] = fused_row < 8 ? h : static_cast<_Float16>(ps - static_cast<float>(h));
        }
        #pragma unroll
        for (int td = 0; td < 2; ++td) {
            const int dimlocal = td * 16 + (lane & 15);
            const int vword = warp * 4 + (dimlocal >> 3);
            const int vnib = dimlocal & 7;
            wmma_fp16x16 vh;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                vh[i] = f16_from_q4_nibble(
                    static_cast<int>((sVraw[i][vword] >> (4 * vnib)) & 0x0Fu));
            }
            wmma_fp32x8 ci = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_fp32x8 & acc = (td == 0) ? acc0 : acc1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ci[i] = acc[i];
            const wmma_fp32x8 pr = wmma_f16_16x16x16(ppf, vh, ci);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = pr[i] + pr[i + 4];
        }
        __syncthreads();
    }
    if (lane == 0) sLsum[warp] = lsum;
    __syncthreads();
    #pragma unroll
    for (int td = 0; td < 2; ++td) {
        const wmma_fp32x8 & acc = (td == 0) ? acc0 : acc1;
        const int dim = warp * 32 + td * 16 + fused_col;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = 2 * i + (lane >> 4);
            const float inv = 1.0f / sLsum[h];
            out[(static_cast<size_t>(t) * n_heads + kvh * 8 + h) * HD + dim] = acc[i] * inv;
        }
    }
}

// Decode-only split-K over selected cells: one block per (query head, split),
// 4 waves per block, same partial layout as attn_decode_reduce_kernel.
template <kata::KvDtype DType>
__global__ void sparse_decode_splitk_kernel(
        const float * __restrict__ q, const int32_t * __restrict__ ids,
        const void * __restrict__ k_cache, const void * __restrict__ v_cache,
        const void * __restrict__ k_scales, const void * __restrict__ v_scales,
        float * __restrict__ split_scratch, int pos0, int n_ctx, int n_heads,
        int n_kv_heads, int head_dim, float scale, int n_splits) {
    const int qh = blockIdx.x;
    const int split = blockIdx.y;
    if (qh >= n_heads) return;
    const int kvh = qh / (n_heads / n_kv_heads);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const size_t stride = static_cast<size_t>(head_dim + 2);
    float * dst = split_scratch + (static_cast<size_t>(qh) * 128 + split) * stride;
    const int n_kv = pos0 + 1;
    const int width = (n_kv < kWidth) ? n_kv : kWidth;
    const int chunk = (width + n_splits - 1) / n_splits;
    const int t_start = split * chunk;
    if (t_start >= width) {
        if (tid == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }
    const int t_end = (t_start + chunk < width) ? (t_start + chunk) : width;
    const float sl2 = scale * 1.4426950408889634f;
    float qr[8];
    {
        const float * qrow = q + static_cast<size_t>(qh) * head_dim + lane * 8;
        const float4 a = *reinterpret_cast<const float4 *>(qrow);
        const float4 b = *reinterpret_cast<const float4 *>(qrow + 4);
        qr[0] = a.x * sl2; qr[1] = a.y * sl2; qr[2] = a.z * sl2; qr[3] = a.w * sl2;
        qr[4] = b.x * sl2; qr[5] = b.y * sl2; qr[6] = b.z * sl2; qr[7] = b.w * sl2;
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mmax = -1e30f, lsum = 0.0f;
    const size_t head_off = static_cast<size_t>(kvh) * n_ctx * head_dim;
    const int n_blk = head_dim >> 5;
    const size_t s_head_off = static_cast<size_t>(kvh) * n_ctx * n_blk;
    for (int j = t_start + wave; j < t_end; j += 4) {
        const int cell = ids[j];
        const size_t off = head_off + static_cast<size_t>(cell) * head_dim + lane * 8;
        float kf[8], vf[8];
        if constexpr (DType == kata::KvDtype::Fp16) {
            const uint4 kp = *reinterpret_cast<const uint4 *>(
                static_cast<const _Float16 *>(k_cache) + off);
            const uint4 vp = *reinterpret_cast<const uint4 *>(
                static_cast<const _Float16 *>(v_cache) + off);
            const _Float16 * kh = reinterpret_cast<const _Float16 *>(&kp);
            const _Float16 * vh = reinterpret_cast<const _Float16 *>(&vp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kf[i] = static_cast<float>(kh[i]);
                vf[i] = static_cast<float>(vh[i]);
            }
        } else if constexpr (DType == kata::KvDtype::Fp32) {
            const float * kp = static_cast<const float *>(k_cache) + off;
            const float * vp = static_cast<const float *>(v_cache) + off;
            const float4 a = *reinterpret_cast<const float4 *>(kp);
            const float4 b = *reinterpret_cast<const float4 *>(kp + 4);
            const float4 c = *reinterpret_cast<const float4 *>(vp);
            const float4 d = *reinterpret_cast<const float4 *>(vp + 4);
            kf[0] = a.x; kf[1] = a.y; kf[2] = a.z; kf[3] = a.w;
            kf[4] = b.x; kf[5] = b.y; kf[6] = b.z; kf[7] = b.w;
            vf[0] = c.x; vf[1] = c.y; vf[2] = c.z; vf[3] = c.w;
            vf[4] = d.x; vf[5] = d.y; vf[6] = d.z; vf[7] = d.w;
        } else if constexpr (DType == kata::KvDtype::Int8) {
            const int8_t * kh = static_cast<const int8_t *>(k_cache) + off;
            const int8_t * vh = static_cast<const int8_t *>(v_cache) + off;
            const size_t sidx = s_head_off + static_cast<size_t>(cell) * n_blk + (lane >> 2);
            const float ks = static_cast<float>(static_cast<const _Float16 *>(k_scales)[sidx]);
            const float vs = static_cast<float>(static_cast<const _Float16 *>(v_scales)[sidx]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kf[i] = static_cast<float>(kh[i]) * ks;
                vf[i] = static_cast<float>(vh[i]) * vs;
            }
        } else {
            const size_t bstride = static_cast<size_t>(head_dim >> 1);
            const size_t b_off = static_cast<size_t>(kvh) * n_ctx * bstride +
                                 static_cast<size_t>(cell) * bstride + static_cast<size_t>(lane) * 4;
            const uint32_t kb = *reinterpret_cast<const uint32_t *>(
                static_cast<const uint8_t *>(k_cache) + b_off);
            const uint32_t vb = *reinterpret_cast<const uint32_t *>(
                static_cast<const uint8_t *>(v_cache) + b_off);
            const size_t sidx = s_head_off + static_cast<size_t>(cell) * n_blk + (lane >> 2);
            const float ks = static_cast<float>(static_cast<const _Float16 *>(k_scales)[sidx]);
            const float vs = static_cast<float>(static_cast<const _Float16 *>(v_scales)[sidx]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kq = static_cast<int>((kb >> (4 * i)) & 0x0Fu) - 8;
                const int vq = static_cast<int>((vb >> (4 * i)) & 0x0Fu) - 8;
                kf[i] = static_cast<float>(kq) * ks;
                vf[i] = static_cast<float>(vq) * vs;
            }
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], kf[i], dot);
        dot = warp_sum(dot);
        const float mn = fmaxf(mmax, dot);
        const float alpha = (lsum > 0.0f) ? exp2f(mmax - mn) : 0.0f;
        const float p = exp2f(dot - mn);
        lsum = lsum * alpha + p;
        mmax = mn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vf[i], acc[i] * alpha);
    }
    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float sa[4][256];
    if (lane == 0) { sm[wave] = mmax; sl[wave] = lsum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sa[wave][lane * 8 + i] = acc[i];
    __syncthreads();
    if (wave == 0) {
        float mt = -1e30f;
        for (int w = 0; w < 4; ++w)
            if (sl[w] > 0.0f && sm[w] > mt) mt = sm[w];
        float lt = 0.0f;
        float a_out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int w = 0; w < 4; ++w) {
            const float lw = sl[w];
            if (lw > 0.0f) {
                const float aw = exp2f(sm[w] - mt);
                lt += lw * aw;
                #pragma unroll
                for (int i = 0; i < 8; ++i) a_out[i] += sa[w][lane * 8 + i] * aw;
            }
        }
        if (lane == 0) { dst[0] = mt; dst[1] = lt; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[2 + lane * 8 + i] = a_out[i];
    }
}
}  // namespace qsa

__global__ void bf16_round_f32_kernel(const float * __restrict__ x,
                                      float * __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = qsa::bf16_round(x[i]);
}

void qsa_bf16_round(hipStream_t stream, const kata::QsaBf16RoundArgs & a) {
    if (a.n == 0) return;
    const unsigned int threads = 256;
    hipLaunchKernelGGL(bf16_round_f32_kernel,
                       dim3(static_cast<unsigned int>((a.n + threads - 1) / threads)),
                       dim3(threads), 0, stream, a.x, a.out, a.n);
}

void qsa_bf16_proj(hipStream_t stream, const kata::QsaBf16ProjArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    // Prefill batches reuse each BF16 weight row across 8 tokens in shared
    // memory; per-output arithmetic stays bitwise identical to the naive
    // per-token kernel.
    constexpr int kTileTokens = 8;
    constexpr int kRowsPerWarp = 4;
    const size_t smem = static_cast<size_t>(kTileTokens) * a.cols * sizeof(uint16_t);
    if (a.m >= 64 && smem <= 48 * 1024) {
        const dim3 grid(static_cast<unsigned int>((a.rows + 8 * kRowsPerWarp - 1) /
                                                  (8 * kRowsPerWarp)),
                        static_cast<unsigned int>((a.m + kTileTokens - 1) / kTileTokens));
        if (a.x_pre_rounded) {
            hipLaunchKernelGGL((qsa::bf16_proj_tiled_kernel<true, kTileTokens, kRowsPerWarp>), grid,
                               dim3(256), smem, stream, a.x,
                               static_cast<const uint16_t *>(a.w), a.out,
                               static_cast<int>(a.m), static_cast<int>(a.rows),
                               static_cast<int>(a.cols));
        } else {
            hipLaunchKernelGGL((qsa::bf16_proj_tiled_kernel<false, kTileTokens, kRowsPerWarp>), grid,
                               dim3(256), smem, stream, a.x,
                               static_cast<const uint16_t *>(a.w), a.out,
                               static_cast<int>(a.m), static_cast<int>(a.rows),
                               static_cast<int>(a.cols));
        }
        return;
    }
    if (a.x_pre_rounded) {
        hipLaunchKernelGGL((qsa::bf16_proj_kernel<true>),
                           dim3(static_cast<unsigned int>((a.rows + 7) / 8),
                                static_cast<unsigned int>(a.m)),
                           dim3(256), 0, stream, a.x,
                           static_cast<const uint16_t *>(a.w), a.out,
                           static_cast<int>(a.m), static_cast<int>(a.rows),
                           static_cast<int>(a.cols));
    } else {
        hipLaunchKernelGGL((qsa::bf16_proj_kernel<false>),
                           dim3(static_cast<unsigned int>((a.rows + 7) / 8),
                                static_cast<unsigned int>(a.m)),
                           dim3(256), 0, stream, a.x,
                           static_cast<const uint16_t *>(a.w), a.out,
                           static_cast<int>(a.m), static_cast<int>(a.rows),
                           static_cast<int>(a.cols));
    }
}

void rope_partial_neox_table(hipStream_t stream, const kata::RopePartialNeoxTableArgs & a) {
    if (a.m == 0 || a.n_heads == 0 || a.rotary_dim == 0) return;
    hipLaunchKernelGGL(qsa::rope_partial_neox_table_kernel,
                       dim3(static_cast<unsigned int>(a.m * a.n_heads)),
                       dim3(static_cast<unsigned int>(a.rotary_dim / 2)), 0, stream,
                       a.cos_tab, a.sin_tab, a.x, static_cast<int>(a.m),
                       static_cast<int>(a.n_heads), static_cast<int>(a.head_dim),
                       static_cast<int>(a.rotary_dim), static_cast<int>(a.pos0));
}

void qsa_norm_rope_q(hipStream_t stream, const kata::QsaNormRopeArgs & a) {
    if (a.m == 0) return;
    if (!a.cos_tab || !a.sin_tab) throw std::invalid_argument("qsa_norm_rope_q: RoPE table required");
    hipLaunchKernelGGL(qsa::norm_rope_q_kernel,
                       dim3(static_cast<unsigned int>(a.m), qsa::kIdxHeads),
                       dim3(qsa::kIdxDim), 0, stream,
                       a.raw_q, a.w_norm, a.cos_tab, a.sin_tab, a.q_idx,
                       static_cast<int>(a.m), static_cast<int>(a.pos0), a.eps);
}

void qsa_append_keys(hipStream_t stream, const kata::QsaAppendKeysArgs & a) {
    if (a.m == 0) return;
    if (!a.cos_tab || !a.sin_tab) throw std::invalid_argument("qsa_append_keys: RoPE table required");
    const int old_n_kv = static_cast<int>(a.old_n_kv);
    const int new_n_kv = old_n_kv + static_cast<int>(a.m);
    const int b0 = old_n_kv / qsa::kBlock;
    const int b1 = new_n_kv / qsa::kBlock;
    const int n_new = b1 - b0;
    if (n_new > 0) {
        hipLaunchKernelGGL(qsa::pool_blocks_kernel, dim3(n_new), dim3(qsa::kIdxDim),
                           0, stream, a.raw_k, a.w_k_norm, a.cos_tab, a.sin_tab,
                           a.pooled, a.tail, static_cast<int>(a.m), old_n_kv, a.eps, b0, n_new);
    }
    const int tail_count = new_n_kv & 3;
    if (tail_count > 0) {
        hipLaunchKernelGGL(qsa::update_tail_kernel, dim3(tail_count), dim3(qsa::kIdxDim),
                           0, stream, a.raw_k, a.tail, static_cast<int>(a.m), old_n_kv);
    }
}

void qsa_block_scores(hipStream_t stream, const kata::QsaScoreArgs & a) {
    if (a.nq == 0 || a.max_blocks == 0) return;
#if KATA_WMMA_ARCH
    if (a.wmma && !a.legacy) {
        hipLaunchKernelGGL(qsa::block_scores_wmma_kernel,
                           dim3(static_cast<unsigned int>((a.nq + 3) / 4),
                                static_cast<unsigned int>((a.max_blocks + 63) / 64)),
                           dim3(128), 0, stream, a.q_idx, a.pooled, a.scores,
                           static_cast<int>(a.nq), static_cast<int>(a.pos0),
                           static_cast<int>(a.score_stride), static_cast<int>(a.max_blocks));
        return;
    }
#endif
    if (a.legacy) {
        hipLaunchKernelGGL(qsa::block_scores_kernel,
                           dim3(static_cast<unsigned int>(a.nq),
                                static_cast<unsigned int>((a.max_blocks + 7) / 8)),
                           dim3(256), 0, stream, a.q_idx, a.pooled, a.scores,
                           static_cast<int>(a.nq), static_cast<int>(a.pos0),
                           static_cast<int>(a.score_stride), static_cast<int>(a.max_blocks));
        return;
    }
    hipLaunchKernelGGL(qsa::block_scores_warp4_kernel,
                       dim3(static_cast<unsigned int>(a.nq),
                            static_cast<unsigned int>((a.max_blocks + 31) / 32)),
                       dim3(256), 0, stream, a.q_idx, a.pooled, a.scores,
                       static_cast<int>(a.nq), static_cast<int>(a.pos0),
                       static_cast<int>(a.score_stride), static_cast<int>(a.max_blocks));
}

void qsa_select_topk(hipStream_t stream, const kata::QsaSelectArgs & a) {
    if (a.nq == 0) return;
    hipLaunchKernelGGL(qsa::select_topk_kernel,
                       dim3(static_cast<unsigned int>(a.nq)), dim3(256), 0, stream,
                       a.scores, a.ids, static_cast<int>(a.nq),
                       static_cast<int>(a.pos0), static_cast<int>(a.score_stride),
                       static_cast<int>(a.ids_stride));
}

void qsa_sparse_attn(hipStream_t stream, const kata::QsaAttnArgs & a) {
    if (a.nq == 0 || a.head_dim != 256 || a.n_head != a.n_kv_heads * 8) return;
    if (a.nq == 1 && a.split_scratch != nullptr && a.n_head == 16 && a.n_kv_heads == 2) {
        int width = static_cast<int>(a.pos0) + 1;
        if (width > qsa::kWidth) width = qsa::kWidth;
        int n_splits = (width + 63) / 64;
        if (n_splits > 32) n_splits = 32;
        if (n_splits < 1) n_splits = 1;
        auto launch_split = [&](auto tag) {
            constexpr kata::KvDtype DT = decltype(tag)::value;
            hipLaunchKernelGGL((qsa::sparse_decode_splitk_kernel<DT>),
                               dim3(static_cast<unsigned int>(a.n_head),
                                    static_cast<unsigned int>(n_splits)),
                               dim3(128), 0, stream, a.q, a.ids, a.k_cache, a.v_cache,
                               a.k_scales, a.v_scales, a.split_scratch,
                               static_cast<int>(a.pos0), static_cast<int>(a.n_ctx),
                               static_cast<int>(a.n_head), static_cast<int>(a.n_kv_heads),
                               static_cast<int>(a.head_dim), a.scale, n_splits);
        };
        switch (a.kv_dtype) {
            case kata::KvDtype::Fp16: launch_split(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp16>{}); break;
            case kata::KvDtype::Fp32: launch_split(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp32>{}); break;
            case kata::KvDtype::Int8: launch_split(std::integral_constant<kata::KvDtype, kata::KvDtype::Int8>{}); break;
            case kata::KvDtype::Int4: launch_split(std::integral_constant<kata::KvDtype, kata::KvDtype::Int4>{}); break;
        }
        hipLaunchKernelGGL(attn_decode_reduce_kernel,
                           dim3(static_cast<unsigned int>(a.n_head)),
                           dim3(static_cast<unsigned int>(a.head_dim)), 0, stream,
                           a.split_scratch, a.n_head, a.n_kv_heads, a.head_dim, a.out, n_splits);
        return;
    }
    const dim3 grid(static_cast<unsigned int>(a.n_kv_heads), static_cast<unsigned int>(a.nq));
    auto launch = [&](auto tag) {
        constexpr kata::KvDtype DT = decltype(tag)::value;
        if (a.legacy_prefill) {
            hipLaunchKernelGGL((qsa::sparse_attn_kernel<DT, false, false>), grid, dim3(256), 0, stream,
                               a.q, a.ids, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                               a.out, static_cast<int>(a.nq), static_cast<int>(a.pos0),
                               static_cast<int>(a.ids_stride), static_cast<int>(a.n_ctx),
                               static_cast<int>(a.n_head), static_cast<int>(a.n_kv_heads),
                               static_cast<int>(a.head_dim), a.scale);
        } else if (a.fp16_qk && DT != kata::KvDtype::Fp32) {
            hipLaunchKernelGGL((qsa::sparse_attn_kernel<DT, true, true>), grid, dim3(256), 0, stream,
                               a.q, a.ids, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                               a.out, static_cast<int>(a.nq), static_cast<int>(a.pos0),
                               static_cast<int>(a.ids_stride), static_cast<int>(a.n_ctx),
                               static_cast<int>(a.n_head), static_cast<int>(a.n_kv_heads),
                               static_cast<int>(a.head_dim), a.scale);
        } else if (a.ilp_prefill) {
            hipLaunchKernelGGL((qsa::sparse_attn_kernel<DT, true, false>), grid, dim3(256),
                               0, stream, a.q, a.ids, a.k_cache, a.v_cache, a.k_scales,
                               a.v_scales, a.out, static_cast<int>(a.nq),
                               static_cast<int>(a.pos0), static_cast<int>(a.ids_stride),
                               static_cast<int>(a.n_ctx), static_cast<int>(a.n_head),
                               static_cast<int>(a.n_kv_heads), static_cast<int>(a.head_dim),
                               a.scale);
        } else if constexpr (DT == kata::KvDtype::Int4) {
            if (a.wmma_int4_sparse) {
                hipLaunchKernelGGL(qsa::sparse_attn_wmma_int4_kernel<false>, grid, dim3(256), 0, stream,
                                   a.q, a.ids, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                                   a.out, static_cast<int>(a.nq), static_cast<int>(a.pos0),
                                   static_cast<int>(a.ids_stride), static_cast<int>(a.n_ctx),
                                   static_cast<int>(a.n_head), static_cast<int>(a.n_kv_heads),
                                   static_cast<int>(a.head_dim), a.scale);
            } else {
                hipLaunchKernelGGL((qsa::sparse_attn_2h_kernel<DT>), grid, dim3(128),
                                   0, stream, a.q, a.ids, a.k_cache, a.v_cache, a.k_scales,
                                   a.v_scales, a.out, static_cast<int>(a.nq),
                                   static_cast<int>(a.pos0), static_cast<int>(a.ids_stride),
                                   static_cast<int>(a.n_ctx), static_cast<int>(a.n_head),
                                   static_cast<int>(a.n_kv_heads), static_cast<int>(a.head_dim),
                                   a.scale);
            }
        } else {
            hipLaunchKernelGGL((qsa::sparse_attn_2h_kernel<DT>), grid, dim3(128), 0, stream,
                               a.q, a.ids, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                               a.out, static_cast<int>(a.nq), static_cast<int>(a.pos0),
                               static_cast<int>(a.ids_stride), static_cast<int>(a.n_ctx),
                               static_cast<int>(a.n_head), static_cast<int>(a.n_kv_heads),
                               static_cast<int>(a.head_dim), a.scale);
        }
    };
    switch (a.kv_dtype) {
        case kata::KvDtype::Fp16: launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp16>{}); break;
        case kata::KvDtype::Fp32: launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp32>{}); break;
        case kata::KvDtype::Int8: launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int8>{}); break;
        case kata::KvDtype::Int4: launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int4>{}); break;
    }
    (void)grid;
}

void attn_prefill(hipStream_t stream, const kata::AttnPrefillArgs & a) {
    if (a.m == 0 || a.n_heads == 0 || a.head_dim == 0) return;
    const bool qwen4_shape = a.head_dim == 256 && a.n_heads == a.n_kv_heads * 8;
    if (qwen4_shape && (a.kv_dtype == kata::KvDtype::Fp16 ||
                        a.kv_dtype == kata::KvDtype::Int8 ||
                        a.kv_dtype == kata::KvDtype::Int4)) {
        const dim3 grid(static_cast<unsigned int>(a.n_kv_heads),
                        static_cast<unsigned int>((a.m + 3) / 4));
        if (a.kv_dtype == kata::KvDtype::Fp16) {
            hipLaunchKernelGGL((attn_prefill_flash_group8_kernel<kata::KvDtype::Fp16>),
                               grid, dim3(256), 0, stream,
                               a.q, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                               a.pos0, a.m, a.n_ctx, a.n_heads, a.n_kv_heads,
                               a.head_dim, a.scale, a.out);
        } else if (a.kv_dtype == kata::KvDtype::Int8) {
            hipLaunchKernelGGL((attn_prefill_flash_group8_kernel<kata::KvDtype::Int8>),
                               grid, dim3(256), 0, stream,
                               a.q, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                               a.pos0, a.m, a.n_ctx, a.n_heads, a.n_kv_heads,
                               a.head_dim, a.scale, a.out);
        } else {
#if KATA_WMMA_ARCH
            if (a.wmma && a.m >= 1024) {
                hipLaunchKernelGGL((qsa::sparse_attn_wmma_int4_kernel<true>),
                                   dim3(static_cast<unsigned int>(a.n_kv_heads),
                                        static_cast<unsigned int>(a.m)),
                                   dim3(256), 0, stream,
                                   a.q, nullptr, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                                   a.out, static_cast<int>(a.m), static_cast<int>(a.pos0),
                                   0, static_cast<int>(a.n_ctx), static_cast<int>(a.n_heads),
                                   static_cast<int>(a.n_kv_heads), static_cast<int>(a.head_dim),
                                   a.scale);
                return;
            }
#endif
            hipLaunchKernelGGL((attn_prefill_flash_group8_kernel<kata::KvDtype::Int4>),
                               grid, dim3(256), 0, stream,
                               a.q, a.k_cache, a.v_cache, a.k_scales, a.v_scales,
                               a.pos0, a.m, a.n_ctx, a.n_heads, a.n_kv_heads,
                               a.head_dim, a.scale, a.out);
        }
        return;
    }
    if (a.head_dim <= 64) {
        static const bool sparse = (std::getenv("KATA_ATTN_SPARSE") != nullptr);
        const unsigned int gy = static_cast<unsigned int>((a.m + 15) / 16);
        auto launch = [&](auto dtype_tag) {
            constexpr kata::KvDtype DT = decltype(dtype_tag)::value;
            if (sparse) {
                hipLaunchKernelGGL((attn_prefill_wave32_kernel<DT, true>),
                                   dim3(static_cast<unsigned int>(a.n_kv_heads), gy),
                                   dim3(256), 0, stream,
                                   a.q, a.k_cache, a.v_cache, a.pos0, a.m, a.n_ctx,
                                   a.n_heads, a.n_kv_heads, a.head_dim, a.scale, a.out,
                                   a.k_scales, a.v_scales);
            } else {
                hipLaunchKernelGGL((attn_prefill_wave32_kernel<DT, false>),
                                   dim3(static_cast<unsigned int>(a.n_kv_heads), gy),
                                   dim3(256), 0, stream,
                                   a.q, a.k_cache, a.v_cache, a.pos0, a.m, a.n_ctx,
                                   a.n_heads, a.n_kv_heads, a.head_dim, a.scale, a.out,
                                   a.k_scales, a.v_scales);
            }
        };
        if (a.kv_dtype == kata::KvDtype::Int8) launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int8>{});
        else if (a.kv_dtype == kata::KvDtype::Int4) launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int4>{});
        else if (a.kv_dtype == kata::KvDtype::Fp16) launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp16>{});
        else launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp32>{});
        return;
    }
    unsigned int threads = 64;
    while (threads < a.head_dim && threads < 256) threads <<= 1;
    auto launch = [&](auto dtype_tag) {
        constexpr kata::KvDtype DT = decltype(dtype_tag)::value;
        hipLaunchKernelGGL((attn_prefill_gqa_kernel<DT>),
                           dim3(static_cast<unsigned int>(a.n_kv_heads), static_cast<unsigned int>(a.m)),
                           dim3(threads), 0, stream,
                           a.q, a.k_cache, a.v_cache,
                           a.pos0, a.n_ctx, a.n_heads, a.n_kv_heads, a.head_dim, a.scale, a.out,
                           a.k_scales, a.v_scales);
    };
    if (a.kv_dtype == kata::KvDtype::Int8) launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int8>{});
    else if (a.kv_dtype == kata::KvDtype::Int4) launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Int4>{});
    else if (a.kv_dtype == kata::KvDtype::Fp16) launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp16>{});
    else launch(std::integral_constant<kata::KvDtype, kata::KvDtype::Fp32>{});
}

void shortconv_prefill(hipStream_t stream, const kata::ShortconvPrefillArgs & a) {
    if (a.m == 0 || a.nc == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((a.nc + threads - 1) / threads);
    hipLaunchKernelGGL(shortconv_prefill_kernel, dim3(blocks), dim3(threads), 0, stream,
                       a.bcx, a.hist, a.kern, a.m, a.d_conv, a.nc, a.out,
                       a.hist_ring, a.hist_tok_stride, a.layer_idx);
}

void gemv_q4_K_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                         const GemvPtrBatch16 & batch) {
    if (count == 0 || rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    // P1: 32 rows/block, one slab per grid.y (zero-barrier ilp4 kernel).
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), static_cast<unsigned int>(count));
    hipLaunchKernelGGL(gemv_q4_K_wave32_kernel, grid, dim3(256), 0, stream,
                       batch, static_cast<int>(rows), nb, static_cast<int>(count));
}

void gemv_q5_K_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                         const GemvPtrBatch16 & batch) {
    if (count == 0 || rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), static_cast<unsigned int>(count));
    hipLaunchKernelGGL(gemv_q5_K_wave32_kernel, grid, dim3(256), 0, stream,
                       batch, static_cast<int>(rows), nb, static_cast<int>(count));
}

void gemv_iq4_xs_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                           const GemvPtrBatch16 & batch) {
    if (count == 0 || rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), static_cast<unsigned int>(count));
    hipLaunchKernelGGL(gemv_iq4_xs_wave32_kernel, grid, dim3(256), 0, stream,
                       batch, static_cast<int>(rows), nb, static_cast<int>(count));
}

void gemv_q6_K_q8_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                         const GemvPtrBatch16 & batch) {
    if (count == 0 || rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const int blocks_per_slab = (static_cast<int>(rows) + 7) >> 3;
    const int grid = static_cast<int>(count) * blocks_per_slab;
    hipLaunchKernelGGL(gemv_q6_K_ptrs_kernel, dim3(grid), dim3(256), 0, stream,
                       batch, static_cast<int>(rows), nb, static_cast<int>(count));
}

#define KATA_GEMV_MULTI_CASES(K) \
    case 2: K(2); break; \
    case 3: K(3); break; \
    case 4: K(4); break; \
    case 5: K(5); break; \
    case 6: K(6); break; \
    case 7: K(7); break; \
    case 8: K(8); break; \
    case 9: K(9); break; \
    case 10: K(10); break; \
    case 11: K(11); break; \
    case 12: K(12); break;

bool gemv_q4_K_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                          float * out, const void * w, const void * x_q8) {
    if (tokens < 2 || tokens > 12 || rows == 0 || cols == 0 || (cols % kata::QK_K) != 0)
        return false;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8));
#define L(T) hipLaunchKernelGGL((gemv_q4_K_wave32_multi_kernel<T>), grid, dim3(256), 0, stream, \
                                w, x_q8, out, static_cast<int>(rows), nb)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool gemv_q5_K_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                          float * out, const void * w, const void * x_q8) {
    if (tokens < 2 || tokens > 12 || rows == 0 || cols == 0 || (cols % kata::QK_K) != 0)
        return false;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8));
#define L(T) hipLaunchKernelGGL((gemv_q5_K_wave32_multi_kernel<T>), grid, dim3(256), 0, stream, \
                                w, x_q8, out, static_cast<int>(rows), nb)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool gemv_iq4_xs_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                            float * out, const void * w, const void * x_q8) {
    if (tokens < 2 || tokens > 12 || rows == 0 || cols == 0 || (cols % kata::QK_K) != 0)
        return false;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8));
#define L(T) hipLaunchKernelGGL((gemv_iq4_xs_wave32_multi_kernel<T>), grid, dim3(256), 0, stream, \
                                w, x_q8, out, static_cast<int>(rows), nb)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool gemv_q6_K_q8_K_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                          float * out, const void * w, const void * x_q8) {
    if (tokens < 2 || tokens > 12 || rows == 0 || cols == 0 || (cols % kata::QK_K) != 0)
        return false;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8));
#define L(T) hipLaunchKernelGGL((gemv_q6_K_wave32_multi_kernel<T>), grid, dim3(256), 0, stream, \
                                w, x_q8, out, static_cast<int>(rows), nb)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool hc_down_silu_q8_0_multi(hipStream_t stream, size_t tokens, size_t n_down, size_t n_silu,
                             size_t cols, float * out, const void * w_q8_0, const float * x,
                             float scale) {
    if (tokens < 2 || tokens > 12 || n_down == 0 || cols == 0 || (cols % 32) != 0) return false;
    const size_t nb = cols / 32;
    const unsigned threads = nb <= 64 ? 128u : 256u;
    const dim3 grid(static_cast<unsigned int>(n_down));
#define L(T) hipLaunchKernelGGL((hc_down_silu_q8_0_multi_kernel<T>), grid, dim3(threads), 0, stream, \
                                n_silu, nb, out, static_cast<const kata::block_q8_0 *>(w_q8_0), \
                                x, scale, cols, n_down)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool hc_up_gate_mix_q8_0_multi(hipStream_t stream, size_t tokens, size_t n_embd, size_t n_streams,
                               size_t cols, size_t lo_stride, float * out, const void * w_q8_0,
                               const float * lo, const float * xn, float scale) {
    if (tokens < 2 || tokens > 12 || n_embd == 0 || n_streams == 0 || cols == 0 ||
        (cols % 32) != 0) return false;
    const size_t nb = cols / 32;
    const dim3 grid(static_cast<unsigned int>((n_embd + 3) / 4));
#define L(T) hipLaunchKernelGGL((hc_up_gate_mix_q8_0_multi_kernel<T>), grid, dim3(128), 0, stream, \
                                n_embd, n_streams, nb, out, static_cast<const kata::block_q8_0 *>(w_q8_0), \
                                lo, xn, scale, lo_stride)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool shexp_gate_up_silu_q8_0_multi(hipStream_t stream, size_t tokens, size_t n_ff, size_t cols,
                                   float * out, const void * w_q8_0, const float * x) {
    if (tokens < 2 || tokens > 12 || n_ff == 0 || cols == 0 || (cols % 32) != 0) return false;
    const size_t nb = cols / 32;
    const dim3 grid(static_cast<unsigned int>((n_ff + 3) / 4));
#define L(T) hipLaunchKernelGGL((shexp_gate_up_silu_q8_0_multi_kernel<T>), grid, dim3(128), 0, stream, \
                                n_ff, nb, out, static_cast<const kata::block_q8_0 *>(w_q8_0), x, cols)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

bool shexp_down_add_q8_0_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                               float * dst, const void * w_q8_0, const float * x,
                               const float * d_logit) {
    if (tokens < 2 || tokens > 12 || rows == 0 || cols == 0 || (cols % 32) != 0) return false;
    const size_t nb = cols / 32;
    const dim3 grid(static_cast<unsigned int>((rows + 7) / 8));
#define L(T) hipLaunchKernelGGL((shexp_down_add_q8_0_multi_kernel<T>), grid, dim3(128), 0, stream, \
                                rows, nb, dst, static_cast<const kata::block_q8_0 *>(w_q8_0), \
                                x, d_logit, cols)
    switch (tokens) { KATA_GEMV_MULTI_CASES(L) default: return false; }
#undef L
    return true;
}

#undef KATA_GEMV_MULTI_CASES

void repack_q4_K(hipStream_t stream, const void * src, void * dst, size_t n_blocks) {
    if (n_blocks == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n_blocks + threads - 1) / threads);
    hipLaunchKernelGGL(repack_q4_K_kernel, dim3(blocks), dim3(threads), 0, stream,
                       static_cast<const kata::block_q4_K *>(src),
                       static_cast<kata::GpuQ4KBlock *>(dst), n_blocks);
}

void repack_q6_K(hipStream_t stream, const void * src, void * dst, size_t n_blocks) {
    if (n_blocks == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n_blocks + threads - 1) / threads);
    hipLaunchKernelGGL(repack_q6_K_kernel, dim3(blocks), dim3(threads), 0, stream,
                       static_cast<const kata::block_q6_K *>(src),
                       static_cast<kata::GpuQ6KBlock *>(dst), n_blocks);
}

void gemv_gpu_q4_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                        const GemvPtrBatch16 & batch) {
    if (count == 0 || rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const int rpb = nb <= 64 ? (64 / nb) : 1;
    const int nb_row_blocks = (static_cast<int>(rows) + rpb - 1) / rpb;
    const int grid = static_cast<int>(count) * nb_row_blocks;
    hipLaunchKernelGGL(gemv_gpu_q4_K_ptrs_kernel, dim3(grid), dim3(256), 0, stream,
                       batch, static_cast<int>(rows), nb, static_cast<int>(count));
}

void gemv_gpu_q6_K_ptrs(hipStream_t stream, size_t count, size_t rows, size_t cols,
                        const GemvPtrBatch16 & batch) {
    if (count == 0 || rows == 0 || cols == 0) return;
    const int nb = static_cast<int>(cols / kata::QK_K);
    const int blocks_per_slab = (static_cast<int>(rows) + 7) >> 3;
    const int grid = static_cast<int>(count) * blocks_per_slab;
    hipLaunchKernelGGL(gemv_gpu_q6_K_ptrs_kernel, dim3(grid), dim3(256), 0, stream,
                       batch, static_cast<int>(rows), nb, static_cast<int>(count));
}

// ---------------------------------------------------------------------------
// Unified typed dequant + GEMV + GEMM for BF16, Q2_K, IQ1_M, IQ2_*, IQ3_*, IQ4_XS
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ uint64_t iq_sign_mask64(uint32_t s) {
    uint64_t x = s & 0xFFu;
    x = (x | (x << 28)) & 0x0000000F0000000FULL;
    x = (x | (x << 14)) & 0x0003000300030003ULL;
    x = (x | (x << 7)) & 0x0101010101010101ULL;
    return x * 0xFFULL;
}

#if defined(__HIPCC__)
// Exact byte negation for IQ grid words: every grid byte is in [0x01..0x3e],
// so two's-complement (b ^ 0xff) + 1 never carries across bytes. v_perm_b32
// builds the 4-byte mask in two instructions vs the 64-bit SWAR expansion.
__device__ __forceinline__ uint32_t iq_sign_negate4(uint32_t g, uint32_t s4) {
    const uint32_t t = __umul24(s4 & 0xFu, 0x00204081u) & 0x01010101u;
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, t);
    return (g ^ m) + t;
}
__device__ __forceinline__ uint32_t iq_ksigns8(uint32_t v) {
    v &= 0x7Fu;
    return v | ((__builtin_popcount(v) & 1u) << 7);
}
#else
__device__ __forceinline__ uint32_t iq_ksigns8(uint32_t v) {
    v &= 0x7Fu;
    uint32_t p = 0;
    for (int i = 0; i < 7; ++i) p ^= (v >> i) & 1u;
    return v | (p << 7);
}
#endif

__device__ __forceinline__ uint64_t iq_signed_grid(uint64_t grid, uint32_t signs) {
#if defined(__HIPCC__)
    const uint32_t lo = iq_sign_negate4(static_cast<uint32_t>(grid), signs);
    const uint32_t hi = iq_sign_negate4(static_cast<uint32_t>(grid >> 32), signs >> 4);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
#else
    const uint64_t mask = iq_sign_mask64(signs);
    return (grid ^ mask) + (mask & 0x0101010101010101ULL);
#endif
}

template <int Type>
__device__ __forceinline__ void dequant_8_elems(const void * blk_ptr, int group32, float out[8]) {
    const int ib32 = group32 >> 2;
    const int l = group32 & 3;
    if constexpr (Type == 0) { // F32
        const float * w = static_cast<const float *>(blk_ptr);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = w[group32 * 8 + k];
    } else if constexpr (Type == 60) { // predequantized FP16 dense
        const _Float16 * w = static_cast<const _Float16 *>(blk_ptr);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = static_cast<float>(w[group32 * 8 + k]);
    } else if constexpr (Type == 8) { // Q8_0
        const auto * blk = static_cast<const kata::block_q8_0 *>(blk_ptr) + (group32 >> 2);
        const float d = f16_dev(blk->d);
        const int sub = (group32 & 3) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = d * static_cast<float>(blk->qs[sub + k]);
    } else if constexpr (Type == 12) { // Q4_K
        const auto & blk = *static_cast<const kata::block_q4_K *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const float mn = f16_dev(blk.dmin);
        unsigned char sc, m;
        scale_min_dev(ib32, blk.scales, &sc, &m);
        const float dl = d * static_cast<float>(sc);
        const float ml = mn * static_cast<float>(m);
        const int pair = ib32 >> 1;
        const bool hi = (ib32 & 1) != 0;
        const uint8_t * qp = blk.qs + pair * 32 + l * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q4 = hi ? (qp[k] >> 4) : (qp[k] & 0x0F);
            out[k] = dl * static_cast<float>(q4) - ml;
        }
    } else if constexpr (Type == 14) { // Q6_K
        const auto & blk = *static_cast<const kata::block_q6_K *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const int half = group32 >> 4;
        const int seg = (group32 >> 2) & 3;
        const int l0 = (group32 & 3) * 8;
        const uint8_t * ql = blk.ql + half * 64;
        const uint8_t * qh = blk.qh + half * 32;
        const int8_t * sc = blk.scales + half * 8;
        // Branchless: the four seg cases select a ql byte offset (0/32), a
        // nibble (low/high) and a qh bit shift (seg*2). The if-chain diverged
        // across the half=0/1 lanes and made Q6_K 6x slower in the K=64 tile.
        const int ql_off = (seg & 1) * 32;
        const int ql_shift = (seg & 2) ? 4 : 0;
        const int qh_shift = seg * 2;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int ll = l0 + k;
            const int is = ll >> 4;
            const unsigned qb = (static_cast<unsigned>(ql[ll + ql_off]) >> ql_shift) & 0x0Fu;
            const int q = static_cast<int>(qb) |
                          (((static_cast<int>(qh[ll]) >> qh_shift) & 3) << 4);
            out[k] = d * static_cast<float>(sc[is + seg * 2]) * static_cast<float>(q - 32);
        }
    } else if constexpr (Type == 30) { // BF16
        const auto * w = static_cast<const uint16_t *>(blk_ptr);
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            out[k] = __uint_as_float(static_cast<unsigned int>(w[group32 * 8 + k]) << 16);
    } else if constexpr (Type == 10) { // Q2_K
        const auto & blk = *static_cast<const kata::block_q2_K *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const float mn = f16_dev(blk.dmin);
        const int half = ib32 >> 2;
        const int j = ib32 & 3;
        const int shift = j * 2;
        const uint8_t sc = blk.scales[half * 8 + j * 2 + (l >> 1)];
        const float dl = d * static_cast<float>(sc & 0x0F);
        const float ml = mn * static_cast<float>(sc >> 4);
        const uint8_t * q = blk.qs + half * 32 + l * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = dl * static_cast<float>((q[k] >> shift) & 3) - ml;
        }
    } else if constexpr (Type == 13) { // Q5_K
        const auto & blk = *static_cast<const kata::block_q5_K *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const float mn = f16_dev(blk.dmin);
        unsigned char sc, m;
        scale_min_dev(ib32, blk.scales, &sc, &m);
        const float dl = d * static_cast<float>(sc);
        const float ml = mn * static_cast<float>(m);
        const int pair = ib32 >> 1;
        const bool hi = (ib32 & 1) != 0;
        const uint8_t u = static_cast<uint8_t>(1u << ib32);
        const uint8_t * qp = blk.qs + pair * 32 + l * 8;
        const uint8_t * hp = blk.qh + l * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t q4 = hi ? (qp[k] >> 4) : (qp[k] & 0x0Fu);
            const uint8_t q5 = q4 | ((hp[k] & u) ? 16u : 0u);
            out[k] = dl * static_cast<float>(q5) - ml;
        }
    } else if constexpr (Type == 16) { // IQ2_XXS
        const auto & blk = *static_cast<const kata::block_iq2_xxs *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const uint16_t * qp = blk.qs + 4 * ib32;
        const uint32_t aux0 = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 16);
        const uint32_t aux1 = static_cast<uint32_t>(qp[2]) | (static_cast<uint32_t>(qp[3]) << 16);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        const uint64_t grid = kata::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
        const uint8_t signs = iq_ksigns8((aux1 >> (7 * l)) & 127u);
        const uint64_t sg = iq_signed_grid(grid, signs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 17) { // IQ2_XS
        const auto & blk = *static_cast<const kata::block_iq2_xs *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const uint8_t sc = blk.scales[ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        const uint16_t q = blk.qs[4 * ib32 + l];
        const uint64_t grid = kata::iq2xs_grid[q & 511u];
        const uint8_t signs = iq_ksigns8(q >> 9);
        const uint64_t sg = iq_signed_grid(grid, signs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 22) { // IQ2_S
        const auto & blk = *static_cast<const kata::block_iq2_s *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const uint8_t sc = blk.scales[ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        const uint32_t gidx = static_cast<uint32_t>(blk.qs[4 * ib32 + l]) |
                              ((static_cast<uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) & 0x300u);
        const uint64_t grid = kata::iq2s_grid[gidx];
        const uint8_t signs = blk.qs[32 + 4 * ib32 + l];
        const uint64_t sg = iq_signed_grid(grid, signs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 18) { // IQ3_XXS
        const auto & blk = *static_cast<const kata::block_iq3_xxs *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const uint8_t * sp = blk.qs + 64 + 4 * ib32;
        const uint32_t aux = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                             (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t signs = iq_ksigns8((aux >> (7 * l)) & 127u);
        const uint32_t g1 = kata::iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 0]];
        const uint32_t g2 = kata::iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 1]];
        const uint64_t sg = iq_signed_grid(static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32), signs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 21) { // IQ3_S
        const auto & blk = *static_cast<const kata::block_iq3_s *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const uint8_t sc_b = blk.scales[ib32 >> 1];
        const int sc_v = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0F);
        const float db = d * static_cast<float>(1 + 2 * sc_v);
        const uint8_t qhb = blk.qh[ib32];
        const uint8_t signs = blk.signs[4 * ib32 + l];
        const uint8_t * qp = blk.qs + 8 * ib32;
        const uint32_t g1 = kata::iq3s_grid[qp[2 * l + 0] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = kata::iq3s_grid[qp[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u)];
        const uint64_t sg = iq_signed_grid(static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32), signs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out[k] = db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 23) { // IQ4_XS
        const auto & blk = *static_cast<const kata::block_iq4_xs *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const int ls = ((blk.scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F) |
                       (((blk.scales_h >> (2 * ib32)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t * qp = blk.qs + 16 * ib32 + (l & 1) * 8;
        const bool hi = (l >= 2);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t nib = hi ? (qp[k] >> 4) : (qp[k] & 0x0F);
            out[k] = dl * static_cast<float>(kata::kvalues_iq4nl[nib]);
        }
    } else if constexpr (Type == 29) { // IQ1_M
        const auto & blk = *static_cast<const kata::block_iq1_m *>(blk_ptr);
        const uint16_t sc0 = static_cast<uint16_t>(blk.scales[0]) | (static_cast<uint16_t>(blk.scales[1]) << 8);
        const uint16_t sc1 = static_cast<uint16_t>(blk.scales[2]) | (static_cast<uint16_t>(blk.scales[3]) << 8);
        const uint16_t sc2 = static_cast<uint16_t>(blk.scales[4]) | (static_cast<uint16_t>(blk.scales[5]) << 8);
        const uint16_t sc3 = static_cast<uint16_t>(blk.scales[6]) | (static_cast<uint16_t>(blk.scales[7]) << 8);
        const uint16_t sf16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                    ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = f16_dev(sf16);
        const uint16_t sc_ib = (ib32 < 2) ? sc0 : ((ib32 < 4) ? sc1 : ((ib32 < 6) ? sc2 : sc3));
        const int shift = 6 * (ib32 & 1) + ((l < 2) ? 0 : 3);
        const float dl = d * static_cast<float>(2 * ((sc_ib >> shift) & 0x7) + 1);
        const uint8_t qhb = blk.qh[2 * ib32 + (l >> 1)];
        const uint32_t idx = static_cast<uint32_t>(blk.qs[4 * ib32 + l]) |
                             ((static_cast<uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u);
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -kata::IQ1S_DELTA : kata::IQ1S_DELTA;
        const uint64_t grid = kata::iq1s_grid[idx];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int8_t gv = static_cast<int8_t>((grid >> (8 * k)) & 0xFFu);
            out[k] = dl * (static_cast<float>(gv) + delta);
        }
    }
}

template <int Type>
__device__ __forceinline__ void dequant_16_elems(const void * blk_ptr, int group32, float out[16]) {
    const int ib32 = group32 >> 2;
    const int l0 = group32 & 3;
    if constexpr (Type == 16) {
        const auto & blk = *static_cast<const kata::block_iq2_xxs *>(blk_ptr);
        const float d = f16_dev(blk.d);
        const uint16_t * qp = blk.qs + 4 * ib32;
        const uint32_t aux0 = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 16);
        const uint32_t aux1 = static_cast<uint32_t>(qp[2]) | (static_cast<uint32_t>(qp[3]) << 16);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint64_t grid = kata::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = iq_ksigns8((aux1 >> (7 * l)) & 127u);
            const uint64_t sg = iq_signed_grid(grid, signs);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                out[j * 8 + k] =
                    db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 17) { // IQ2_XS
        const auto & blk = *static_cast<const kata::block_iq2_xs *>(blk_ptr);
        const uint8_t sc = blk.scales[ib32];
        const float db = f16_dev(blk.d) *
                         (0.5f + static_cast<float>((l0 < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint16_t q = blk.qs[4 * ib32 + l];
            const uint64_t grid = kata::iq2xs_grid[q & 511u];
            const uint64_t sg = iq_signed_grid(grid, iq_ksigns8(q >> 9));
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                out[j * 8 + k] =
                    db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 22) { // IQ2_S
        const auto & blk = *static_cast<const kata::block_iq2_s *>(blk_ptr);
        const uint8_t sc = blk.scales[ib32];
        const float db = f16_dev(blk.d) *
                         (0.5f + static_cast<float>((l0 < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        const uint32_t qh = blk.qh[ib32];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t gidx = static_cast<uint32_t>(blk.qs[4 * ib32 + l]) |
                                  ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t grid = kata::iq2s_grid[gidx];
            const uint64_t sg = iq_signed_grid(grid, blk.qs[32 + 4 * ib32 + l]);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                out[j * 8 + k] =
                    db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 18) { // IQ3_XXS
        const auto & blk = *static_cast<const kata::block_iq3_xxs *>(blk_ptr);
        const uint8_t * sp = blk.qs + 64 + 4 * ib32;
        const uint32_t aux = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                             (static_cast<uint32_t>(sp[2]) << 16) |
                             (static_cast<uint32_t>(sp[3]) << 24);
        const float db = f16_dev(blk.d) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t g1 = kata::iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 0]];
            const uint32_t g2 = kata::iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 1]];
            const uint64_t sg = iq_signed_grid(
                static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32),
                iq_ksigns8((aux >> (7 * l)) & 127u));
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                out[j * 8 + k] =
                    db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (Type == 21) { // IQ3_S
        const auto & blk = *static_cast<const kata::block_iq3_s *>(blk_ptr);
        const uint8_t sc_b = blk.scales[ib32 >> 1];
        const int sc_v = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0F);
        const float db = f16_dev(blk.d) * static_cast<float>(1 + 2 * sc_v);
        const uint32_t qhb = blk.qh[ib32];
        const uint8_t * qp = blk.qs + 8 * ib32;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t g1 = kata::iq3s_grid[qp[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = kata::iq3s_grid[qp[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u)];
            const uint64_t sg = iq_signed_grid(
                static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32),
                blk.signs[4 * ib32 + l]);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                out[j * 8 + k] =
                    db * static_cast<float>(static_cast<int8_t>((sg >> (8 * k)) & 0xFFu));
        }
    } else {
        dequant_8_elems<Type>(blk_ptr, group32, out);
        dequant_8_elems<Type>(blk_ptr, group32 + 1, out + 8);
    }
}

// Non-temporal packed weight loads for IQ2_XXS/IQ3_S decode, adapted from
// Strata-rdna3 via Carnelian (MIT): 2-byte aligned may_alias types.
#if defined(__HIPCC__)
using kata_nt_u8 = uint8_t __attribute__((aligned(1), may_alias));
using kata_nt_u16 = uint16_t __attribute__((aligned(2), may_alias));
using kata_nt_u32 = uint32_t __attribute__((aligned(2), may_alias));
using kata_nt_u64 = uint64_t __attribute__((aligned(2), may_alias));
#endif

template <int Type>
struct IqDecoded8 {
    uint64_t sg = 0;
    float db = 0.0f;
    float dl = 0.0f;
    float delta = 0.0f;
};

template <int Type>
__device__ __forceinline__ bool iq_load8(const void * blk_ptr, int group32,
                                         IqDecoded8<Type> & out) {
    if constexpr (Type == 16 || Type == 17 || Type == 22 || Type == 18 || Type == 21) {
        uint64_t grid;
        uint32_t signs;
        float db;
        if constexpr (Type == 16) {
            const auto & blk = *static_cast<const kata::block_iq2_xxs *>(blk_ptr);
            const int ib32 = group32 >> 2;
            const int l = group32 & 3;
#if defined(__HIPCC__)
            const uint64_t q64 = __builtin_nontemporal_load(
                reinterpret_cast<const kata_nt_u64 *>(blk.qs + 4 * ib32));
            const uint16_t dh = __builtin_nontemporal_load(reinterpret_cast<const kata_nt_u16 *>(&blk.d));
#else
            const uint64_t q64 = static_cast<uint64_t>(blk.qs[4 * ib32]) |
                (static_cast<uint64_t>(blk.qs[4 * ib32 + 1]) << 16) |
                (static_cast<uint64_t>(blk.qs[4 * ib32 + 2]) << 32) |
                (static_cast<uint64_t>(blk.qs[4 * ib32 + 3]) << 48);
            const uint16_t dh = blk.d;
#endif
            const uint32_t aux0 = static_cast<uint32_t>(q64);
            const uint32_t aux1 = static_cast<uint32_t>(q64 >> 32);
            db = f16_dev(dh) * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            grid = kata::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            signs = iq_ksigns8((aux1 >> (7 * l)) & 127u);
        } else if constexpr (Type == 17) {
            const auto & blk = *static_cast<const kata::block_iq2_xs *>(blk_ptr);
            const int ib32 = group32 >> 2;
            const int l = group32 & 3;
            const uint8_t sc = blk.scales[ib32];
            db = f16_dev(blk.d) * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
            const uint16_t q = blk.qs[4 * ib32 + l];
            grid = kata::iq2xs_grid[q & 511u];
            signs = iq_ksigns8(q >> 9);
        } else if constexpr (Type == 22) {
            const auto & blk = *static_cast<const kata::block_iq2_s *>(blk_ptr);
            const int ib32 = group32 >> 2;
            const int l = group32 & 3;
            const uint8_t sc = blk.scales[ib32];
            db = f16_dev(blk.d) * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
            const uint32_t gidx = static_cast<uint32_t>(blk.qs[4 * ib32 + l]) |
                                  ((static_cast<uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) & 0x300u);
            grid = kata::iq2s_grid[gidx];
            signs = blk.qs[32 + 4 * ib32 + l];
        } else if constexpr (Type == 18) {
            const auto & blk = *static_cast<const kata::block_iq3_xxs *>(blk_ptr);
            const int ib32 = group32 >> 2;
            const int l = group32 & 3;
            const uint8_t * sp = blk.qs + 64 + 4 * ib32;
            const uint32_t aux = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                                 (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            db = f16_dev(blk.d) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            signs = iq_ksigns8((aux >> (7 * l)) & 127u);
            const uint32_t g1 = kata::iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 0]];
            const uint32_t g2 = kata::iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 1]];
            grid = static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32);
        } else {
            const auto & blk = *static_cast<const kata::block_iq3_s *>(blk_ptr);
            const int ib32 = group32 >> 2;
            const int l = group32 & 3;
#if defined(__HIPCC__)
            const uint8_t sc_b = __builtin_nontemporal_load(
                reinterpret_cast<const kata_nt_u8 *>(blk.scales + (ib32 >> 1)));
            const uint16_t dh = __builtin_nontemporal_load(reinterpret_cast<const kata_nt_u16 *>(&blk.d));
            const uint8_t qhb = __builtin_nontemporal_load(
                reinterpret_cast<const kata_nt_u8 *>(blk.qh + ib32));
            signs = __builtin_nontemporal_load(
                reinterpret_cast<const kata_nt_u8 *>(blk.signs + 4 * ib32 + l));
            const uint16_t qpair = __builtin_nontemporal_load(
                reinterpret_cast<const kata_nt_u16 *>(blk.qs + 8 * ib32 + 2 * l));
#else
            const uint8_t sc_b = blk.scales[ib32 >> 1];
            const uint16_t dh = blk.d;
            const uint8_t qhb = blk.qh[ib32];
            signs = blk.signs[4 * ib32 + l];
            const uint16_t qpair = static_cast<uint16_t>(blk.qs[8 * ib32 + 2 * l]) |
                (static_cast<uint16_t>(blk.qs[8 * ib32 + 2 * l + 1]) << 8);
#endif
            const int sc_v = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0x0F);
            db = f16_dev(dh) * static_cast<float>(1 + 2 * sc_v);
            const uint32_t qp0 = qpair & 0xFFu;
            const uint32_t qp1 = qpair >> 8;
            const uint32_t g1 = kata::iq3s_grid[qp0 | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = kata::iq3s_grid[qp1 | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u)];
            grid = static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32);
        }
        out.sg = iq_signed_grid(grid, signs);
        out.db = db;
        return true;
    } else if constexpr (Type == 29) {
        const auto & blk = *static_cast<const kata::block_iq1_m *>(blk_ptr);
        const uint16_t sc0 = static_cast<uint16_t>(blk.scales[0]) | (static_cast<uint16_t>(blk.scales[1]) << 8);
        const uint16_t sc1 = static_cast<uint16_t>(blk.scales[2]) | (static_cast<uint16_t>(blk.scales[3]) << 8);
        const uint16_t sc2 = static_cast<uint16_t>(blk.scales[4]) | (static_cast<uint16_t>(blk.scales[5]) << 8);
        const uint16_t sc3 = static_cast<uint16_t>(blk.scales[6]) | (static_cast<uint16_t>(blk.scales[7]) << 8);
        const uint16_t sf16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                    ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const int ib32 = group32 >> 2;
        const int l = group32 & 3;
        const uint16_t sc_ib = (ib32 < 2) ? sc0 : ((ib32 < 4) ? sc1 : ((ib32 < 6) ? sc2 : sc3));
        const int shift = 6 * (ib32 & 1) + ((l < 2) ? 0 : 3);
        const float dl = f16_dev(sf16) * static_cast<float>(2 * ((sc_ib >> shift) & 0x7) + 1);
        const uint8_t qhb = blk.qh[2 * ib32 + (l >> 1)];
        const uint32_t idx = static_cast<uint32_t>(blk.qs[4 * ib32 + l]) |
                             ((static_cast<uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u);
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -kata::IQ1S_DELTA : kata::IQ1S_DELTA;
        out.sg = kata::iq1s_grid[idx];
        out.dl = dl;
        out.delta = delta;
        return true;
    } else {
        (void)blk_ptr; (void)group32;
        return false;
    }
}

template <int Type>
__device__ __forceinline__ float iq_apply8(const IqDecoded8<Type> & w, const int8_t * xq) {
    if constexpr (Type == 16 || Type == 17 || Type == 22 || Type == 18 || Type == 21) {
        int x0, x1;
        __builtin_memcpy(&x0, xq, 4);
        __builtin_memcpy(&x1, xq + 4, 4);
        int dot = sdot4_dev(static_cast<int>(static_cast<uint32_t>(w.sg)), x0, 0);
        dot = sdot4_dev(static_cast<int>(static_cast<uint32_t>(w.sg >> 32)), x1, dot);
        return w.db * static_cast<float>(dot);
    } else if constexpr (Type == 29) {
        int x0, x1;
        __builtin_memcpy(&x0, xq, 4);
        __builtin_memcpy(&x1, xq + 4, 4);
        int dot = sdot4_dev(static_cast<int>(static_cast<uint32_t>(w.sg)), x0, 0);
        dot = sdot4_dev(static_cast<int>(static_cast<uint32_t>(w.sg >> 32)), x1, dot);
        int s = sdot4_dev(0x01010101, x0, 0);
        s = sdot4_dev(0x01010101, x1, s);
        return w.dl * (static_cast<float>(dot) + w.delta * static_cast<float>(s));
    } else {
        (void)w; (void)xq;
        return 0.0f;
    }
}

template <int Type>
__device__ __forceinline__ bool iq_dot8_q8(const void * blk_ptr, int group32,
                                           const int8_t * xq, float & out) {
    IqDecoded8<Type> w;
    if (!iq_load8<Type>(blk_ptr, group32, w)) return false;
    out = iq_apply8<Type>(w, xq);
    return true;
}

template <int Type>
struct BlockTypeOf;
template <> struct BlockTypeOf<10> { using T = kata::block_q2_K; };
template <> struct BlockTypeOf<12> { using T = kata::block_q4_K; };
template <> struct BlockTypeOf<13> { using T = kata::block_q5_K; };
template <> struct BlockTypeOf<14> { using T = kata::block_q6_K; };
template <> struct BlockTypeOf<16> { using T = kata::block_iq2_xxs; };
template <> struct BlockTypeOf<17> { using T = kata::block_iq2_xs; };
template <> struct BlockTypeOf<18> { using T = kata::block_iq3_xxs; };
template <> struct BlockTypeOf<21> { using T = kata::block_iq3_s; };
template <> struct BlockTypeOf<22> { using T = kata::block_iq2_s; };
template <> struct BlockTypeOf<23> { using T = kata::block_iq4_xs; };
template <> struct BlockTypeOf<29> { using T = kata::block_iq1_m; };

template <int Type>
__global__ void gemv_typed_q8_dev_ptrs_kernel(const void * const * w_ptrs,
                                              const void * const * x_ptrs,
                                              float * const * out_ptrs,
                                              int rows, int nb, int nslab) {
    const int slab = blockIdx.y;
    const int row = blockIdx.x;
    if (slab >= nslab || row >= rows) return;
    if (!w_ptrs[slab]) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = static_cast<const BlkT *>(w_ptrs[slab]) + static_cast<size_t>(row) * nb;
    const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float sum = 0.0f;
    for (int b = wave; b < nb; b += 8) {
        const kata::block_q8_K & xb = x[b];
        const int8_t * xq = xb.qs + lane * 8;
        float part;
        if (!iq_dot8_q8<Type>(w + b, lane, xq, part)) {
            float w8[8];
            dequant_8_elems<Type>(w + b, lane, w8);
            part = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) part += w8[k] * static_cast<float>(xq[k]);
        }
        sum += part * xb.d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffull, sum, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        out_ptrs[slab][row] = tot;
    }
}

template <int Type>
__global__ void gemv_typed_q8_grouped_kernel(const void * const * w_ptrs,
                                             const void * const * x_ptrs,
                                             float * const * out_ptrs,
                                             int rows, int nb, int nslab) {
    const int slab = blockIdx.y;
    if (slab >= nslab) return;
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int grp = wlane >> 3;
    const int l8 = wlane & 7;
    const int row = blockIdx.x * 8 + warp;
    const void * wp = w_ptrs[slab];
    if (row >= rows || wp == nullptr) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = static_cast<const BlkT *>(wp) + static_cast<size_t>(row) * nb;
    const auto * x = static_cast<const kata::block_q8_K *>(x_ptrs[slab]);
    float acc = 0.0f;
    for (int bb = grp; bb < nb; bb += 4) {
        const kata::block_q8_K & xb = x[bb];
        float part = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int g = l8 + 8 * k;
            const int8_t * xq = xb.qs + g * 8;
            float d;
            if (!iq_dot8_q8<Type>(w + bb, g, xq, d)) {
                float w8[8];
                dequant_8_elems<Type>(w + bb, g, w8);
                d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) d += w8[j] * static_cast<float>(xq[j]);
            }
            part += d;
        }
        acc += part * xb.d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
    if (wlane == 0) out_ptrs[slab][row] = acc;
}

template <int Type>
__global__ void gemv_typed_q8_rows_kernel(const void * const * w_ptrs,
                                          const void * const * x_ptrs,
                                          float * const * out_ptrs,
                                          int rows, int nb, int nslab) {
    const int slab = blockIdx.y;
    if (slab >= nslab) return;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const void * wp = w_ptrs[slab];
    const bool valid = (row < rows) && (wp != nullptr);
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = valid
        ? static_cast<const BlkT *>(wp) + static_cast<size_t>(row) * nb
        : nullptr;
    const auto * x = valid
        ? static_cast<const kata::block_q8_K *>(x_ptrs[slab])
        : nullptr;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float lane_sum = 0.0f;
        if (valid) {
            const kata::block_q8_K & xb = x[b];
            const int8_t * xq = xb.qs + lane * 8;
            float part;
            if (!iq_dot8_q8<Type>(w + b, lane, xq, part)) {
                float w8[8];
                dequant_8_elems<Type>(w + b, lane, w8);
                part = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) part += w8[k] * static_cast<float>(xq[k]);
            }
            lane_sum += part * xb.d;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            lane_sum += __shfl_xor_sync(0xffffffffull, lane_sum, off, 32);
        total += lane_sum;
    }
    if (lane == 0 && valid) out_ptrs[slab][row] = total;
}

template <int Type>
__global__ void gemv_typed_q8_batch16_kernel(GemvPtrBatch16 batch, int rows, int nb, int nslab) {
    const int slab = blockIdx.y;
    const int row = blockIdx.x;
    if (slab >= nslab || row >= rows) return;
    if (!batch.w[slab]) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = static_cast<const BlkT *>(batch.w[slab]) + static_cast<size_t>(row) * nb;
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float sum = 0.0f;
    for (int b = wave; b < nb; b += 8) {
        const kata::block_q8_K & xb = x[b];
        const int8_t * xq = xb.qs + lane * 8;
        float part;
        if (!iq_dot8_q8<Type>(w + b, lane, xq, part)) {
            float w8[8];
            dequant_8_elems<Type>(w + b, lane, w8);
            part = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) part += w8[k] * static_cast<float>(xq[k]);
        }
        sum += part * xb.d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffull, sum, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        batch.out[slab][row] = tot;
    }
}

template <int Type>
__global__ void gemv_typed_f32_kernel(size_t rows, size_t nb,
                                      float * __restrict__ out,
                                      const void * __restrict__ w_void,
                                      const float * __restrict__ x) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = static_cast<const BlkT *>(w_void) + row * nb;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sum = 0.0f;
    for (size_t b = wave; b < nb; b += 8) {
        float w8[8];
        dequant_8_elems<Type>(w + b, lane, w8);
        const float * xp = x + b * 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += w8[k] * xp[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffull, sum, off, 32);
    }
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        out[row] = tot;
    }
}

// 8 int8 x 8 f32 products for one Q8_0 block slice, vectorized: one 4-byte load
// of qs (block_q8_0 is 34 bytes with 2-byte alignment, so qs+sub is only
// guaranteed 2-byte aligned on odd blocks — memcpy, never reinterpret_cast<int*>)
// and two 16-byte-aligned float4 loads of xp (sub is a multiple of 8 floats).
__device__ inline float q8_dot8(const int8_t * qs, const float * xp) {
    uint32_t q0, q1;
    __builtin_memcpy(&q0, qs, 4);
    __builtin_memcpy(&q1, qs + 4, 4);
    const float4 x0 = *reinterpret_cast<const float4 *>(xp);
    const float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
    float s = static_cast<float>(static_cast<int8_t>(q0 & 0xffu)) * x0.x;
    s = fmaf(static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xffu)), x0.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xffu)), x0.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xffu)), x0.w, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(q1 & 0xffu)), x1.x, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xffu)), x1.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xffu)), x1.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xffu)), x1.w, s);
    return s;
}

// Same 8 fmaf products against already-loaded x, so one float4 pair of x reads
// feeds two weight rows: the x traffic per row halves and the two unpack+fma
// chains interleave for ILP. Exact FP32-x maths — q8_0 parity stays 1e-5.
__device__ inline float q8_dot8_x(uint32_t q0, uint32_t q1, const float4 x0, const float4 x1) {
    float s = static_cast<float>(static_cast<int8_t>(q0 & 0xffu)) * x0.x;
    s = fmaf(static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xffu)), x0.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xffu)), x0.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xffu)), x0.w, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(q1 & 0xffu)), x1.x, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xffu)), x1.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xffu)), x1.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xffu)), x1.w, s);
    return s;
}

// Large-row Q8_0 GEMV: 8 rows per block (4 wave32, 128 threads, two rows per
// wave sharing one float4 pair of x loads). The shared x is the point: at
// nb >= 64 every weight byte read dragged two x bytes behind it before; now the
// x bytes are read once per wave iteration for both rows. (rows+7)/8 blocks
// still saturate 84 CUs on hc_up 8192x256 / attn 12288x2048 / lm_head
// 248320x2048.
__global__ void gemv_q8_0_f32_kernel(size_t rows, size_t nb,
                                     float * __restrict__ out,
                                     const kata::block_q8_0 * __restrict__ w,
                                     const float * __restrict__ x) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * 8 + wave * 2;
    if (row0 >= rows) return;
    const bool two = row0 + 1 < rows;
    const kata::block_q8_0 * wr0 = w + row0 * nb;
    const kata::block_q8_0 * wr1 = wr0 + nb;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (size_t b = blk_off; b < nb; b += 8) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + b * 32 + sub);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + b * 32 + sub + 4);
        uint32_t q00, q01, q10, q11;
        __builtin_memcpy(&q00, wr0[b].qs + sub, 4);
        __builtin_memcpy(&q01, wr0[b].qs + sub + 4, 4);
        acc0 += f16_dev(wr0[b].d) * q8_dot8_x(q00, q01, x0, x1);
        if (two) {
            __builtin_memcpy(&q10, wr1[b].qs + sub, 4);
            __builtin_memcpy(&q11, wr1[b].qs + sub + 4, 4);
            acc1 += f16_dev(wr1[b].d) * q8_dot8_x(q10, q11, x0, x1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffull, acc0, off, 32);
        acc1 += __shfl_xor_sync(0xffffffffull, acc1, off, 32);
    }
    if (lane == 0) out[row0] = acc0;
    if (two && lane == 0) out[row0 + 1] = acc1;
}

// Small-row Q8_0 GEMV decode shapes (hc_down 260x8192, shexp 512x2048, ssm_beta
// 64x2048): one row per block, wave count picked by the launcher from nb —
// nb <= 64 gets 4 waves (stride 32, 2 iterations, half the wave-reduction
// traffic of 8 waves), nb > 64 keeps 8 waves. (rows+7)/8 with 8 waves/block
// left only 33-64 blocks on 84 CUs; 1 row per block launches rows blocks and
// keeps them busy.
__global__ void gemv_q8_0_f32_rows1_kernel(size_t nb,
                                           float * __restrict__ out,
                                           const kata::block_q8_0 * __restrict__ w,
                                           const float * __restrict__ x) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_waves = static_cast<int>(blockDim.x >> 5);
    const size_t row = blockIdx.x;
    const kata::block_q8_0 * wr = w + row * nb;
    const int blk_off = wave * 8 + (lane >> 2);
    const int sub = (lane & 3) * 8;
    const size_t stride = static_cast<size_t>(n_waves) * 8;
    float acc = 0.0f;
    for (size_t b = blk_off; b < nb; b += stride) {
        const kata::block_q8_0 & blk = wr[b];
        acc += f16_dev(blk.d) * q8_dot8(blk.qs + sub, x + b * 32 + sub);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < n_waves; ++i) tot += ws[i];
        out[row] = tot;
    }
}

template <typename OutT>
__global__ void dequant_q8_0_kernel(const kata::block_q8_0 * __restrict__ w,
                                    OutT * __restrict__ out,
                                    size_t n_blocks) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = idx >> 5;
    if (b >= n_blocks) return;
    const kata::block_q8_0 & blk = w[b];
    const float v = f16_dev(blk.d) * static_cast<float>(blk.qs[idx & 31]);
    out[idx] = static_cast<OutT>(v);
}

__global__ void gemm_q8_0_f32_kernel(size_t m, size_t rows, size_t nb,
                                     float * __restrict__ out,
                                     const kata::block_q8_0 * __restrict__ w,
                                     const float * __restrict__ x) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row = static_cast<size_t>(blockIdx.x) * 8 + wave;
    const size_t tok = blockIdx.y;
    if (row >= rows || tok >= m) return;
    const kata::block_q8_0 * wr = w + row * nb;
    const float * xt = x + tok * nb * 32;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float acc = 0.0f;
    for (size_t b = blk_off; b < nb; b += 8) {
        const kata::block_q8_0 & blk = wr[b];
        const float d = f16_dev(blk.d);
        const int8_t * qs = blk.qs + sub;
        const float * xp = xt + b * 32 + sub;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += static_cast<float>(qs[k]) * xp[k];
        acc += d * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
    if (lane == 0) out[tok * rows + row] = acc;
}

__global__ void gemv_bf16_f32_kernel(size_t rows, size_t cols,
                                     float * __restrict__ out,
                                     const uint16_t * __restrict__ w,
                                     const float * __restrict__ x) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t * wr = w + row * cols;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float sum = 0.0f;
    for (size_t c = tid; c < cols; c += 256) {
        const float wf = __uint_as_float(static_cast<unsigned int>(wr[c]) << 16);
        sum += wf * x[c];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffull, sum, off, 32);
    }
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        out[row] = tot;
    }
}

template <int Type, typename OutT>
__global__ void dequant_typed_kernel(const void * __restrict__ w_void,
                                     OutT * __restrict__ out,
                                     size_t n_blocks) {
    const size_t b = blockIdx.x;
    if (b >= n_blocks) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * blk = static_cast<const BlkT *>(w_void) + b;
    const int lane = threadIdx.x & 31;
    float w8[8];
    dequant_8_elems<Type>(blk, lane, w8);
    OutT * dst = out + b * 256 + lane * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = static_cast<OutT>(w8[k]);
}

template <typename OutT>
__global__ void dequant_bf16_kernel(const uint16_t * __restrict__ w,
                                    OutT * __restrict__ out,
                                    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float wf = __uint_as_float(static_cast<unsigned int>(w[idx]) << 16);
        out[idx] = static_cast<OutT>(wf);
    }
}

template <int Type>
__global__ void gemm_typed_f32_kernel(size_t m, size_t rows, size_t nb,
                                      float * __restrict__ out,
                                      const void * __restrict__ w_void,
                                      const float * __restrict__ x) {
    // Block-per-(row,token), 256 threads. Every block sums the same nb blocks
    // of a weight row with the same tok vector. Serial per-block order is
    // fixed (wave 0..7), so every call is bit-reproducible: EXP-0107 found
    // atomics/uncovered-tile sums made lm_head logits drift between runs.
    const size_t row = blockIdx.x;
    const size_t tok = blockIdx.y;
    if (row >= rows || tok >= m) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = static_cast<const BlkT *>(w_void) + row * nb;
    const float * xt = x + tok * nb * 256;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sum = 0.0f;
    for (size_t b = wave; b < nb; b += 8) {
        float w8[8];
        dequant_8_elems<Type>(w + b, lane, w8);
        const float * xp = xt + b * 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += w8[k] * xp[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffull, sum, off, 32);
    }
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        out[tok * rows + row] = tot;
    }
}


__global__ void gemm_bf16_f32_kernel(size_t m, size_t rows, size_t cols,
                                     float * __restrict__ out,
                                     const uint16_t * __restrict__ w,
                                     const float * __restrict__ x) {
    const size_t row = blockIdx.x;
    const size_t tok = blockIdx.y;
    if (row >= rows || tok >= m) return;
    const uint16_t * wr = w + row * cols;
    const float * xt = x + tok * cols;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float sum = 0.0f;
    for (size_t c = tid; c < cols; c += 256) {
        const float wf = __uint_as_float(static_cast<unsigned int>(wr[c]) << 16);
        sum += wf * xt[c];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffull, sum, off, 32);
    }
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        out[tok * rows + row] = tot;
    }
}

// Batched-MoE variant of gemm_typed_f32_kernel: the expert matrix is picked
// through its per-expert pointer (route output), the activation rows are the
// routed tokens' shared buffer, and the output rows land at the expert's
// routed offset. Covers every dequant_8_elems format, so the Qwen4 expert mix
// (IQ4_XS/Q5_K and friends) no longer silently zeros the expert term.
template <int Type>
__global__ void moe_gemm_typed_impl(int m, size_t n_expert, size_t rows, size_t nb,
                                    float * out_all,
                                    const void * const * w_ptrs,
                                    const float * x_all,
                                    const uint32_t * d_tok,
                                    const uint32_t * d_offsets,
                                    const uint32_t * d_counts) {
    const uint32_t e = blockIdx.z;
    if (e >= n_expert) return;
    const int cnt = static_cast<int>(d_counts[e]);
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= cnt) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * w = static_cast<const BlkT *>(w_ptrs[e]) + row * nb;
    const size_t off = d_offsets[e];
    const size_t src_tok = d_tok ? static_cast<size_t>(d_tok[off + tok]) : (off + tok);
    const float * xt = x_all + src_tok * nb * 256;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sum = 0.0f;
    for (size_t b = wave; b < nb; b += 8) {
        float w8[8];
        dequant_8_elems<Type>(w + b, lane, w8);
        const float * xp = xt + b * 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += w8[k] * xp[k];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffull, sum, o, 32);
    }
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        out_all[(off + tok) * rows + row] = tot;
    }
}

// Typed gate/up fused kernel for formats outside the WMMA set (Qwen4 experts
// ship IQ4_XS and Q5_K): dequant both matrices and fuse silu(gate)*up. Same
// routed-pair layout as moe_gemm_typed_impl, so the launcher below reuses it
// for any dequant_8_elems format; this closes the "expert term silently zero"
// failure for formats the WMMA kernels do not cover.
template <int Type>
__global__ void moe_gate_up_typed_impl(int m, size_t n_expert, size_t rows, size_t nb,
                                       float * out_all,
                                       const void * const * gate_ptrs,
                                       const void * const * up_ptrs,
                                       const float * x_all,
                                       const uint32_t * d_tok,
                                       const uint32_t * d_offsets,
                                       const uint32_t * d_counts) {
    const uint32_t e = blockIdx.z;
    if (e >= n_expert) return;
    const int cnt = static_cast<int>(d_counts[e]);
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= cnt) return;
    using BlkT = typename BlockTypeOf<Type>::T;
    const BlkT * wg = static_cast<const BlkT *>(gate_ptrs[e]) + row * nb;
    const BlkT * wu = static_cast<const BlkT *>(up_ptrs[e]) + row * nb;
    const size_t off = d_offsets[e];
    const size_t src_tok = d_tok ? static_cast<size_t>(d_tok[off + tok]) : (off + tok);
    const float * xt = x_all + src_tok * nb * 256;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sg = 0.0f, su = 0.0f;
    for (size_t b = wave; b < nb; b += 8) {
        float g8[8], u8[8];
        dequant_8_elems<Type>(wg + b, lane, g8);
        dequant_8_elems<Type>(wu + b, lane, u8);
        const float * xp = xt + b * 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { sg += g8[k] * xp[k]; su += u8[k] * xp[k]; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sg += __shfl_xor_sync(0xffffffffull, sg, o, 32);
        su += __shfl_xor_sync(0xffffffffull, su, o, 32);
    }
    __shared__ float wsg[8], wsu[8];
    if (lane == 0) { wsg[wave] = sg; wsu[wave] = su; }
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        for (int i = 0; i < 8; ++i) { tg += wsg[i]; tu += wsu[i]; }
        out_all[(off + tok) * rows + row] = (tg / (1.0f + expf(-tg))) * tu;
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffull, v, off, 32);
    return v;
}

// Dense prefill GEMM for all dense weight types (f32 activations, exact f32
// math — the fp16 WMMA tiles stay on MoE only). Block tile: 64 tokens x 32 rows,
// K stepped 32 elements at a time through shared tiles; each of the 128 threads
// accumulates a 4x4 sub-tile (16 FMA per k for 8 shared loads). The earlier
// warp-per-token version re-read the activation row for every row block, which
// made wide matrices (qkv: 12288 rows) L2-bandwidth bound at 0.9 TMAC/s.
// Split-K (gridDim.z > 1) fills a partial buffer when rows*ceil(m/64) is too
// small to fill the 84 CUs (HC down is 260 rows x 8192 cols).
template <int Type>
__global__ void gemm_typed_tiled_f32_kernel(const uint8_t * __restrict__ w, int mb_bytes,
                                            const float * __restrict__ x,
                                            float * __restrict__ out,
                                            float * __restrict__ partial, size_t partial_stride,
                                            int m, int rows, int nb) {
    __shared__ float sw[32][33];
    __shared__ float sx[64][33];
    const int tid = threadIdx.x;   // 128
    const int cols = nb * 256;
    const int row0 = static_cast<int>(blockIdx.y) * 32;
    const int tok0 = static_cast<int>(blockIdx.x) * 64;
    const int R = min(32, rows - row0);
    const int T = min(64, m - tok0);
    const int ksteps = nb * 8;
    const int z = static_cast<int>(blockIdx.z);
    const int ks0 = (z * ksteps) / static_cast<int>(gridDim.z);
    const int ks1 = ((z + 1) * ksteps) / static_cast<int>(gridDim.z);
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    const int lr = tid >> 2;
    const int lg = tid & 3;
    const int at0 = tid >> 2;
    const int ag = tid & 3;
    for (int ks = ks0; ks < ks1; ++ks) {
        const int bb = ks >> 3;
        const int s = ks & 7;
        if (lr < R) {
            float w8[8];
            dequant_8_elems<Type>(w + (static_cast<size_t>(row0 + lr) * nb + bb) * mb_bytes,
                                  s * 4 + lg, w8);
            float * d = &sw[lr][lg * 8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) d[i] = w8[i];
        }
        const int kbase = ks * 32 + ag * 8;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int t = pass * 32 + at0;
            if (t < T) {
                const float * src = x + static_cast<size_t>(tok0 + t) * cols + kbase;
                const float4 a = *reinterpret_cast<const float4 *>(src);
                const float4 b4 = *reinterpret_cast<const float4 *>(src + 4);
                float * d = &sx[t][ag * 8];
                d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w;
                d[4] = b4.x; d[5] = b4.y; d[6] = b4.z; d[7] = b4.w;
            }
        }
        __syncthreads();
        const int tx = tid & 15;
        const int ty = tid >> 4;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float xv[4], wv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = sx[tx * 4 + i][k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wv[j] = sw[ty * 4 + j][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
    const int tx = tid & 15;
    const int ty = tid >> 4;
    float * dst = partial ? partial + static_cast<size_t>(z) * partial_stride : out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tok = tok0 + tx * 4 + i;
        if (tok >= m) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row0 + ty * 4 + j;
            if (row < rows) dst[static_cast<size_t>(tok) * rows + row] = acc[i][j];
        }
    }
}

// Dense GEMM on the matrix cores: same 32x64xK tile helpers as the MoE prefill
// kernels (f16 tiles, f32 accumulate). Kept separate from the f32 tiled path
// so decode-parity tests can call the exact one and prefill picks by shape.
__device__ __forceinline__ void wmma_step_32x64x32_strided(
        const _Float16 * sa, int sa_stride, const _Float16 * sb, int sb_stride, int kbase,
        wmma_fp32x8 & c0, wmma_fp32x8 & c1, int wave, int lane) {
    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int a_row = m_tile + (lane & 15);
    const int b_row0 = n_tile + (lane & 15);
    const int b_row1 = b_row0 + 16;
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
        wmma_fp16x16 af, b0f, b1f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            af[i] = sa[a_row * sa_stride + kbase + kk + i];
            b0f[i] = sb[b_row0 * sb_stride + kbase + kk + i];
            b1f[i] = sb[b_row1 * sb_stride + kbase + kk + i];
        }
        c0 = wmma_f16_16x16x16(af, b0f, c0);
        c1 = wmma_f16_16x16x16(af, b1f, c1);
    }
}

// Type-60 (predequantized FP16) dense GEMM with register prefetch: the next
// K64 weight/x slab is loaded while the current slab runs WMMA, hiding the
// global latency that otherwise stalls the 64x64 tile on HC-down shapes.
__global__ void gemm_f16_dense_wmma_prefetch_kernel(const uint8_t * __restrict__ w,
                                                    const float * __restrict__ x,
                                                    float * __restrict__ out,
                                                    int m, int rows, int nb) {
    __shared__ __align__(16) _Float16 sa[64][72];
    __shared__ __align__(16) _Float16 sb[64][72];
    const int tid = threadIdx.x;   // 256 = 8 warps: 4 token tiles x 2 row tiles
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;
    const int r = tid >> 2;
    const int q = tid & 3;
    const int xt = tid >> 2;
    const int xg = tid & 3;
    const bool valid_r = (row0 + r < rows);
    const bool valid_x = (tok0 + xt < m);
    const int cols = nb * 256;
    const auto * wf = reinterpret_cast<const _Float16 *>(w);
    const _Float16 * wrow = wf + static_cast<size_t>(row0 + (valid_r ? r : 0)) * cols;
    const float * xrow = x + static_cast<size_t>(tok0 + (valid_x ? xt : 0)) * cols;
    uint4 rw0, rw1;
    float4 xa0, xb0, xa1, xb1;
    auto load_kc = [&](int kc) {
        const int kbase = kc * 64;
        if (valid_r) {
            const _Float16 * p = wrow + kbase + q * 16;
            rw0 = *reinterpret_cast<const uint4 *>(p);
            rw1 = *reinterpret_cast<const uint4 *>(p + 8);
        }
        if (valid_x) {
            const float * p0 = xrow + kbase + xg * 8;
            const float * p1 = xrow + kbase + 32 + xg * 8;
            xa0 = *reinterpret_cast<const float4 *>(p0);
            xb0 = *reinterpret_cast<const float4 *>(p0 + 4);
            xa1 = *reinterpret_cast<const float4 *>(p1);
            xb1 = *reinterpret_cast<const float4 *>(p1 + 4);
        }
    };
    auto store_kc = [&]() {
        if (valid_r) {
            _Float16 * d = &sb[r][q * 16];
            *reinterpret_cast<uint4 *>(d) = rw0;
            *reinterpret_cast<uint4 *>(d + 8) = rw1;
        }
        _Float16 * ax = &sa[xt][xg * 8];
        _Float16 * ay = &sa[xt][32 + xg * 8];
        if (valid_x) {
            ax[0] = static_cast<_Float16>(xa0.x); ax[1] = static_cast<_Float16>(xa0.y);
            ax[2] = static_cast<_Float16>(xa0.z); ax[3] = static_cast<_Float16>(xa0.w);
            ax[4] = static_cast<_Float16>(xb0.x); ax[5] = static_cast<_Float16>(xb0.y);
            ax[6] = static_cast<_Float16>(xb0.z); ax[7] = static_cast<_Float16>(xb0.w);
            ay[0] = static_cast<_Float16>(xa1.x); ay[1] = static_cast<_Float16>(xa1.y);
            ay[2] = static_cast<_Float16>(xa1.z); ay[3] = static_cast<_Float16>(xa1.w);
            ay[4] = static_cast<_Float16>(xb1.x); ay[5] = static_cast<_Float16>(xb1.y);
            ay[6] = static_cast<_Float16>(xb1.z); ay[7] = static_cast<_Float16>(xb1.w);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { ax[i] = _Float16(0.0f); ay[i] = _Float16(0.0f); }
        }
    };
    const int kchunks = nb * 4;
    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = c0;
    load_kc(0);
    store_kc();
    __syncthreads();
    for (int kc = 0; kc < kchunks; ++kc) {
        if (kc + 1 < kchunks) load_kc(kc + 1);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub)
            wmma_step_32x64x32_strided(&sa[0][0], 72, &sb[0][0], 72, sub * 32, c0, c1, wave, lane);
        __syncthreads();
        if (kc + 1 < kchunks) {
            store_kc();
            __syncthreads();
        }
    }
    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) out[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) out[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

// K_CHUNK = 64: one barrier pair per two wmma steps instead of per step, so
// the global weight/x latency is amortised while shared memory stays small
// enough for several resident blocks per CU.
template <int Type>
__global__ void gemm_typed_wmma_f32_kernel(const uint8_t * __restrict__ w, int mb_bytes,
                                           const float * __restrict__ x,
                                           float * __restrict__ out,
                                           float * __restrict__ partial, size_t partial_stride,
                                           int m, int rows, int nb) {
    __shared__ __align__(16) _Float16 sa[64][72];
    __shared__ __align__(16) _Float16 sb[64][72];
    const int tid = threadIdx.x;   // 256 = 8 warps: 4 token tiles x 2 row tiles
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    if (row0 >= rows || tok0 >= m) return;
    const int r = tid >> 2;
    const int q = tid & 3;
    const bool valid_r = (row0 + r < rows);
    const size_t roff = static_cast<size_t>(row0 + (valid_r ? r : 0));
    const uint8_t * wrow = w + roff * nb * mb_bytes;
    const int kchunks = nb * 4;
    const int z = static_cast<int>(blockIdx.z);
    const int kc0 = (z * kchunks) / static_cast<int>(gridDim.z);
    const int kc1 = ((z + 1) * kchunks) / static_cast<int>(gridDim.z);
    const int xt = tid >> 2;
    const int xg = tid & 3;
    wmma_fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = c0;
    for (int kc = kc0; kc < kc1; ++kc) {
        const int bb = kc >> 2;
        const int hc = kc & 3;
        if (valid_r) {
            const uint8_t * wb = wrow + static_cast<size_t>(bb) * mb_bytes;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int gin = q * 2 + j;
                float w8[8];
                dequant_8_elems<Type>(wb, hc * 8 + gin, w8);
                _Float16 * d = &sb[r][gin * 8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) d[i] = static_cast<_Float16>(w8[i]);
            }
        }
        const int kstart = bb * 256 + hc * 64;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g = pass * 4 + xg;
            _Float16 * d = &sa[xt][g * 8];
            if (tok0 + xt < m) {
                const float * src = x + static_cast<size_t>(tok0 + xt) * (nb * 256) + kstart + g * 8;
                const float4 a = *reinterpret_cast<const float4 *>(src);
                const float4 b4 = *reinterpret_cast<const float4 *>(src + 4);
                d[0] = static_cast<_Float16>(a.x); d[1] = static_cast<_Float16>(a.y);
                d[2] = static_cast<_Float16>(a.z); d[3] = static_cast<_Float16>(a.w);
                d[4] = static_cast<_Float16>(b4.x); d[5] = static_cast<_Float16>(b4.y);
                d[6] = static_cast<_Float16>(b4.z); d[7] = static_cast<_Float16>(b4.w);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) d[i] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub)
            wmma_step_32x64x32_strided(&sa[0][0], 72, &sb[0][0], 72, sub * 32, c0, c1, wave, lane);
        __syncthreads();
    }
    const int m_tile = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 32;
    const int n_out0 = row0 + n_tile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    float * dst = partial ? partial + static_cast<size_t>(z) * partial_stride : out;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
        if (m_out < m) {
            if (n_out0 < rows) dst[static_cast<size_t>(m_out) * rows + n_out0] = c0[i];
            if (n_out1 < rows) dst[static_cast<size_t>(m_out) * rows + n_out1] = c1[i];
        }
    }
}

template <int Type>
__global__ void gemm_typed_wmma_f32_m128_kernel(const uint8_t * __restrict__ w, int mb_bytes,
                                                const float * __restrict__ x,
                                                float * __restrict__ out,
                                                float * __restrict__ partial,
                                                size_t partial_stride,
                                                int m, int rows, int nb) {
    __shared__ __align__(16) _Float16 sa[128][72];
    __shared__ __align__(16) _Float16 sb[64][72];
    const int tid = static_cast<int>(threadIdx.x);   // 256 = 8 warps
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int tok0 = static_cast<int>(blockIdx.y) * 128;
    if (row0 >= rows || tok0 >= m) return;
    const int r = tid >> 2;
    const int q = tid & 3;
    const bool valid_r = (row0 + r < rows);
    const uint8_t * wrow = w + static_cast<size_t>(row0 + (valid_r ? r : 0)) * nb * mb_bytes;
    const int kchunks = nb * 4;
    const int z = static_cast<int>(blockIdx.z);
    const int kc0 = (z * kchunks) / static_cast<int>(gridDim.z);
    const int kc1 = ((z + 1) * kchunks) / static_cast<int>(gridDim.z);
    const int xt = tid >> 2;
    const int xg = tid & 3;
    wmma_fp32x8 c00 = {0, 0, 0, 0, 0, 0, 0, 0}, c01 = c00;
    wmma_fp32x8 c10 = c00, c11 = c00;
    for (int kc = kc0; kc < kc1; ++kc) {
        const int bb = kc >> 2;
        const int hc = kc & 3;
        if (valid_r) {
            const uint8_t * wb = wrow + static_cast<size_t>(bb) * mb_bytes;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int gin = q * 2 + j;
                float w8[8];
                dequant_8_elems<Type>(wb, hc * 8 + gin, w8);
                _Float16 * d = &sb[r][gin * 8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) d[i] = static_cast<_Float16>(w8[i]);
            }
        }
        const int kstart = bb * 256 + hc * 64;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g = pass * 4 + xg;
            #pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                const int tr = xt + mr * 64;
                _Float16 * d = &sa[tr][g * 8];
                if (tok0 + tr < m) {
                    const float * src = x + static_cast<size_t>(tok0 + tr) * (nb * 256) + kstart + g * 8;
                    const float4 a = *reinterpret_cast<const float4 *>(src);
                    const float4 b4 = *reinterpret_cast<const float4 *>(src + 4);
                    d[0] = static_cast<_Float16>(a.x); d[1] = static_cast<_Float16>(a.y);
                    d[2] = static_cast<_Float16>(a.z); d[3] = static_cast<_Float16>(a.w);
                    d[4] = static_cast<_Float16>(b4.x); d[5] = static_cast<_Float16>(b4.y);
                    d[6] = static_cast<_Float16>(b4.z); d[7] = static_cast<_Float16>(b4.w);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d[i] = static_cast<_Float16>(0.0f);
                }
            }
        }
        __syncthreads();
        const int mbase = (wave >> 1) * 32;
        const int ntile = (wave & 1) * 32;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kbase = sub * 16;
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                wmma_fp16x16 af, b0f, b1f;
                const int a_row = mbase + mh * 16 + (lane & 15);
                const int b_row0 = ntile + (lane & 15);
                const int b_row1 = b_row0 + 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    af[i] = sa[a_row][kbase + i];
                    b0f[i] = sb[b_row0][kbase + i];
                    b1f[i] = sb[b_row1][kbase + i];
                }
                if (mh == 0) {
                    c00 = wmma_f16_16x16x16(af, b0f, c00);
                    c01 = wmma_f16_16x16x16(af, b1f, c01);
                } else {
                    c10 = wmma_f16_16x16x16(af, b0f, c10);
                    c11 = wmma_f16_16x16x16(af, b1f, c11);
                }
            }
        }
        __syncthreads();
    }
    const int mbase = (wave >> 1) * 32;
    const int ntile = (wave & 1) * 32;
    const int n_out0 = row0 + ntile + (lane & 15);
    const int n_out1 = n_out0 + 16;
    float * dst = partial ? partial + static_cast<size_t>(z) * partial_stride : out;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_out0 = tok0 + mbase + 2 * i + (lane >> 4);
        const int m_out1 = m_out0 + 16;
        if (m_out0 < m) {
            if (n_out0 < rows) dst[static_cast<size_t>(m_out0) * rows + n_out0] = c00[i];
            if (n_out1 < rows) dst[static_cast<size_t>(m_out0) * rows + n_out1] = c01[i];
        }
        if (m_out1 < m) {
            if (n_out0 < rows) dst[static_cast<size_t>(m_out1) * rows + n_out0] = c10[i];
            if (n_out1 < rows) dst[static_cast<size_t>(m_out1) * rows + n_out1] = c11[i];
        }
    }
}

__global__ void gemm_splitk_reduce_kernel(const float * __restrict__ partial,
                                          float * __restrict__ out, size_t n, int split) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int z = 0; z < split; ++z) s += partial[static_cast<size_t>(z) * n + i];
    out[i] = s;
}

// Grouped MoE prefill on the matrix cores: 64 rows x 32 routed tokens per
// block, weights dequantized into f16 shared tiles once per token tile (one
// tile for every expert whose routed count is <= 32, the common case). The
// scalar version launched one block per (row, expert) — 7.8M blocks per chunk
// on Qwen4 — and ran 10x slower than the GPU's fp32 FMA rate.
// Grouped MoE prefill on the matrix cores: 64 rows x 32 routed tokens per
// block, weights dequantized into f16 shared tiles once per token tile (one
// tile for every expert whose routed count is <= 32, the common case). The
// scalar version launched one block per (row, expert) — 7.8M blocks per chunk
// on Qwen4 — and ran 10x slower than the GPU's fp32 FMA rate.
template <int Type>
__global__ void moe_prefill_gate_up_typed_kernel(
        int rows, int nb, int cols, int mb_bytes,
        const void * const * gate_ptrs, const void * const * up_ptrs,
        const void * __restrict__ x_all, void * __restrict__ out_all,
        const uint32_t * __restrict__ d_tok,
        const uint32_t * __restrict__ d_offsets,
        const uint32_t * __restrict__ d_counts, int skip_empty_tokens,
        int pair_dequant, int x_is_f16, int out_is_f16) {
    // 256 threads, 64-row x 128-token tile, K=64 per barrier: halves B
    // dequant work and barriers per token vs the 64-token tile.
    __shared__ __align__(16) _Float16 sa[128][72];
    __shared__ _Float16 sbg[64][72];
    __shared__ _Float16 sbu[64][72];
    const int tid = threadIdx.x;   // 0..255, 8 warps
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t e = blockIdx.z;
    const int cnt = static_cast<int>(d_counts[e]);
    if (cnt <= 0) return;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    if (row0 >= rows) return;
    const int r = tid >> 2;
    const int q = tid & 3;
    const int at_t = tid >> 1;
    const int at_q = tid & 1;
    const bool valid_r = (row0 + r < rows);
    const size_t roff = static_cast<size_t>(row0 + (valid_r ? r : 0));
    const uint8_t * wg = static_cast<const uint8_t *>(gate_ptrs[e]) + roff * nb * mb_bytes;
    const uint8_t * wu = static_cast<const uint8_t *>(up_ptrs[e]) + roff * nb * mb_bytes;
    const size_t off = d_offsets[e];
    for (int tok0 = static_cast<int>(blockIdx.y) * 128; tok0 < cnt;
         tok0 += static_cast<int>(gridDim.y) * 128) {
        wmma_fp32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_fp32x8 cg[4] = {zero, zero, zero, zero};
        wmma_fp32x8 cu[4] = {zero, zero, zero, zero};
        const bool small = (cnt - tok0) <= 32;
        const int total_steps = nb * 4;
        for (int step = 0; step < total_steps; ++step) {
            const int bb = step >> 2;
            const int kc = step & 3;
            const int kbase = bb * 256 + kc * 64;
            // A: 128 tokens x 64 K, 256 threads x 32 floats
            const int at = tok0 + at_t;
            {
                _Float16 * d = &sa[at_t][at_q * 32];
                if (at < cnt) {
                    const size_t src = static_cast<size_t>(d_tok[off + at]);
                    const size_t xoff = src * cols + kbase + at_q * 32;
                    if (x_is_f16) {
                        const uint4 * sp = reinterpret_cast<const uint4 *>(
                            static_cast<const _Float16 *>(x_all) + xoff);
                        uint4 * dp = reinterpret_cast<uint4 *>(d);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) dp[u] = sp[u];
                    } else {
                        const float * xp = static_cast<const float *>(x_all) + xoff;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const float4 v = *reinterpret_cast<const float4 *>(xp + u * 4);
                            d[u * 4 + 0] = static_cast<_Float16>(v.x);
                            d[u * 4 + 1] = static_cast<_Float16>(v.y);
                            d[u * 4 + 2] = static_cast<_Float16>(v.z);
                            d[u * 4 + 3] = static_cast<_Float16>(v.w);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) d[i] = static_cast<_Float16>(0.0f);
                }
            }
            if (valid_r) {
                const uint8_t * wgb = wg + static_cast<size_t>(bb) * mb_bytes;
                const uint8_t * wub = wu + static_cast<size_t>(bb) * mb_bytes;
                if (pair_dequant) {
                    float wg16[16], wu16[16];
                    dequant_16_elems<Type>(wgb, kc * 8 + q * 2, wg16);
                    dequant_16_elems<Type>(wub, kc * 8 + q * 2, wu16);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        sbg[r][q * 16 + i] = static_cast<_Float16>(wg16[i]);
                        sbu[r][q * 16 + i] = static_cast<_Float16>(wu16[i]);
                    }
                } else {
                    float wg0[8], wg1[8], wu0[8], wu1[8];
                    dequant_8_elems<Type>(wgb, kc * 8 + q * 2, wg0);
                    dequant_8_elems<Type>(wgb, kc * 8 + q * 2 + 1, wg1);
                    dequant_8_elems<Type>(wub, kc * 8 + q * 2, wu0);
                    dequant_8_elems<Type>(wub, kc * 8 + q * 2 + 1, wu1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sbg[r][q * 16 + i] = static_cast<_Float16>(wg0[i]);
                        sbg[r][q * 16 + 8 + i] = static_cast<_Float16>(wg1[i]);
                        sbu[r][q * 16 + i] = static_cast<_Float16>(wu0[i]);
                        sbu[r][q * 16 + 8 + i] = static_cast<_Float16>(wu1[i]);
                    }
                }
            }
            __syncthreads();
            const int m_tile = wave * 16;
            if (small) {
                const int tg = wave >> 2;
                const int jj = wave & 3;
                const int smt = tg * 16;
                if (!skip_empty_tokens || tok0 + smt < cnt) {
                    const int a_row = smt + (lane & 15);
                    const int b_row = jj * 16 + (lane & 15);
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma_fp16x16 af, bf, bu;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            af[i] = sa[a_row][kk + i];
                            bf[i] = sbg[b_row][kk + i];
                            bu[i] = sbu[b_row][kk + i];
                        }
                        cg[0] = wmma_f16_16x16x16(af, bf, cg[0]);
                        cu[0] = wmma_f16_16x16x16(af, bu, cu[0]);
                    }
                }
            } else if (!skip_empty_tokens || tok0 + m_tile < cnt) {
                const int a_row = m_tile + (lane & 15);
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma_fp16x16 af;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) af[i] = sa[a_row][kk + i];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int b_row = j * 16 + (lane & 15);
                        wmma_fp16x16 bf, bu;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            bf[i] = sbg[b_row][kk + i];
                            bu[i] = sbu[b_row][kk + i];
                        }
                        cg[j] = wmma_f16_16x16x16(af, bf, cg[j]);
                        cu[j] = wmma_f16_16x16x16(af, bu, cu[j]);
                    }
                }
            }
            __syncthreads();
        }
        const int m_tile = wave * 16;
        if (small) {
            const int tg = wave >> 2;
            const int jj = wave & 3;
            const int smt = tg * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_out = tok0 + smt + 2 * i + (lane >> 4);
                if (m_out < cnt) {
                    const int col = row0 + jj * 16 + (lane & 15);
                    if (col < rows) {
                        const float g = cg[0][i];
                        const float v = (g / (1.0f + expf(-g))) * cu[0][i];
                        if (out_is_f16)
                            static_cast<_Float16 *>(out_all)[(off + m_out) * rows + col] =
                                static_cast<_Float16>(v);
                        else
                            static_cast<float *>(out_all)[(off + m_out) * rows + col] = v;
                    }
                }
            }
        } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
            if (m_out < cnt) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = row0 + j * 16 + (lane & 15);
                    if (col < rows) {
                        const float g = cg[j][i];
                        const float v = (g / (1.0f + expf(-g))) * cu[j][i];
                        if (out_is_f16)
                            static_cast<_Float16 *>(out_all)[(off + m_out) * rows + col] =
                                static_cast<_Float16>(v);
                        else
                            static_cast<float *>(out_all)[(off + m_out) * rows + col] = v;
                    }
                }
            }
        }
        }
        __syncthreads();
    }
}

template <int Type>
__global__ void moe_prefill_down_typed_kernel(
        int rows, int nb, int cols, int mb_bytes,
        const void * const * w_ptrs,
        const void * __restrict__ x_all, float * __restrict__ out_all,
        const uint32_t * __restrict__ d_offsets,
        const uint32_t * __restrict__ d_counts, int skip_empty_tokens, int x_is_f16) {
    // 128-token x 128-row tile: matches the gate/up token pairing so each
    // expert's down weights are dequantized once per 128 routed tokens.
    __shared__ __align__(16) _Float16 sa[128][72];
    __shared__ __align__(16) _Float16 sb[128][72];
    const int tid = threadIdx.x;   // 0..255, 8 warps
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t e = blockIdx.z;
    const int cnt = static_cast<int>(d_counts[e]);
    if (cnt <= 0) return;
    const int row0 = static_cast<int>(blockIdx.x) * 128;
    if (row0 >= rows) return;
    const int r = tid >> 1;
    const int half = tid & 1;
    const bool valid_r = (row0 + r < rows);
    const size_t roff = static_cast<size_t>(row0 + (valid_r ? r : 0));
    const uint8_t * wbase = static_cast<const uint8_t *>(w_ptrs[e]) + roff * nb * mb_bytes;
    const size_t off = d_offsets[e];
    const float * xe = static_cast<const float *>(x_all) + off * cols;
    const _Float16 * xe16 = static_cast<const _Float16 *>(x_all) + off * cols;
    for (int tok0 = static_cast<int>(blockIdx.y) * 128; tok0 < cnt;
         tok0 += static_cast<int>(gridDim.y) * 128) {
        wmma_fp32x8 acc[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) acc[nt] = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool small = (cnt - tok0) <= 32;
        const int at_t = tid >> 1;
        const int at_q = tid & 1;
        const int total_steps = nb * 4;
        for (int step = 0; step < total_steps; ++step) {
            const int bb = step >> 2;
            const int kc = step & 3;
            const int kbase = bb * 256 + kc * 64;
            {
                _Float16 * d = &sa[at_t][at_q * 32];
                if (tok0 + at_t < cnt) {
                    const size_t xoff = static_cast<size_t>(tok0 + at_t) * cols +
                                        kbase + at_q * 32;
                    if (x_is_f16) {
                        const uint4 * sp = reinterpret_cast<const uint4 *>(xe16 + xoff);
                        uint4 * dp = reinterpret_cast<uint4 *>(d);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) dp[u] = sp[u];
                    } else {
                        const float * xp = xe + xoff;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const float4 v = *reinterpret_cast<const float4 *>(xp + u * 4);
                            d[u * 4 + 0] = static_cast<_Float16>(v.x);
                            d[u * 4 + 1] = static_cast<_Float16>(v.y);
                            d[u * 4 + 2] = static_cast<_Float16>(v.z);
                            d[u * 4 + 3] = static_cast<_Float16>(v.w);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) d[i] = static_cast<_Float16>(0.0f);
                }
            }
            if (valid_r) {
                const uint8_t * wb = wbase + static_cast<size_t>(bb) * mb_bytes;
                float w0[16], w1[16];
                dequant_16_elems<Type>(wb, kc * 8 + half * 4, w0);
                dequant_16_elems<Type>(wb, kc * 8 + half * 4 + 2, w1);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sb[r][half * 32 + i] = static_cast<_Float16>(w0[i]);
                    sb[r][half * 32 + 16 + i] = static_cast<_Float16>(w1[i]);
                }
            }
            __syncthreads();
            const int m_tile = wave * 16;
            if (small) {
                const int b_row = wave * 16 + (lane & 15);
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma_fp16x16 bf;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) bf[i] = sb[b_row][kk + i];
                    #pragma unroll
                    for (int tg = 0; tg < 2; ++tg) {
                        const int a_row = tg * 16 + (lane & 15);
                        wmma_fp16x16 af;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) af[i] = sa[a_row][kk + i];
                        acc[tg] = wmma_f16_16x16x16(af, bf, acc[tg]);
                    }
                }
            } else if (!skip_empty_tokens || tok0 + m_tile < cnt) {
                const int a_row = m_tile + (lane & 15);
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma_fp16x16 af;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) af[i] = sa[a_row][kk + i];
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int b_row = nt * 16 + (lane & 15);
                        wmma_fp16x16 bf;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) bf[i] = sb[b_row][kk + i];
                        acc[nt] = wmma_f16_16x16x16(af, bf, acc[nt]);
                    }
                }
            }
            __syncthreads();
        }
        const int m_tile = wave * 16;
        if (small) {
            const int col = row0 + wave * 16 + (lane & 15);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m0 = tok0 + 2 * i + (lane >> 4);
                if (m0 < cnt && col < rows) out_all[(off + m0) * rows + col] = acc[0][i];
                const int m1 = tok0 + 16 + 2 * i + (lane >> 4);
                if (m1 < cnt && col < rows) out_all[(off + m1) * rows + col] = acc[1][i];
            }
        } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_out = tok0 + m_tile + 2 * i + (lane >> 4);
            if (m_out < cnt) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = row0 + nt * 16 + (lane & 15);
                    if (col < rows) out_all[(off + m_out) * rows + col] = acc[nt][i];
                }
            }
        }
        }
        __syncthreads();
    }
}

inline int macro_block_bytes(uint32_t type) {
    switch (type) {
        case 0: return 1024;
        case 8: return 272;
        case 10: return 84;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        case 29: return 56;
        case 30: return 512;
        case 60: return 512;
        default: return 0;
    }
}

template <int Type>
static void launch_gemm_tiled_f32(hipStream_t stream, const void * w, const float * x,
                                  float * out, int m, int rows, int cols) {
    const int nb = cols / 256;
    const int mb = macro_block_bytes(Type);
    const int mtiles = (m + 63) / 64;
    const int ntiles = (rows + 31) / 32;
    const int base_blocks = mtiles * ntiles;
    int split = 1;
    if (base_blocks < 168)
        split = std::min(8, (168 + base_blocks - 1) / base_blocks);
    split = std::min(split, std::max(1, nb));
    if (split > 1) {
        // shortcut: process-global slab assumes one Backend stream; move to
        // per-stream state if concurrent multi-stream replicas are added.
        static float * partial_buf = nullptr;
        static size_t partial_cap = 0;
        const size_t need = static_cast<size_t>(m) * rows * split;
        if (need > partial_cap) {
            // Grow rarely: sync before freeing so no in-flight kernel reads it.
            if (partial_buf) (void)hipStreamSynchronize(stream);
            if (partial_buf) (void)hipFree(partial_buf);
            partial_buf = nullptr;
            partial_cap = 0;
            if (hipMalloc(&partial_buf, need * sizeof(float)) == hipSuccess) {
                partial_cap = need;
            } else {
                partial_buf = nullptr;
            }
        }
        if (partial_buf) {
            hipLaunchKernelGGL((gemm_typed_tiled_f32_kernel<Type>),
                               dim3(static_cast<unsigned int>(mtiles),
                                    static_cast<unsigned int>(ntiles),
                                    static_cast<unsigned int>(split)),
                               dim3(128), 0, stream,
                               static_cast<const uint8_t *>(w), mb, x, out,
                               partial_buf, static_cast<size_t>(m) * rows, m, rows, nb);
            const size_t n = static_cast<size_t>(m) * rows;
            hipLaunchKernelGGL(gemm_splitk_reduce_kernel,
                               dim3(static_cast<unsigned int>((n + 255) / 256)),
                               dim3(256), 0, stream, partial_buf, out, n, split);
            return;
        }
        split = 1;
    }
    hipLaunchKernelGGL((gemm_typed_tiled_f32_kernel<Type>),
                       dim3(static_cast<unsigned int>(mtiles),
                            static_cast<unsigned int>(ntiles), 1u),
                       dim3(128), 0, stream,
                       static_cast<const uint8_t *>(w), mb, x, out,
                       static_cast<float *>(nullptr), static_cast<size_t>(0), m, rows, nb);
}

static bool gemm_tiled_f32_any(hipStream_t stream, uint32_t type, int m, int rows, int cols,
                               float * out, const void * w, const float * x) {
    if (m <= 0 || rows <= 0 || cols <= 0 || macro_block_bytes(type) == 0 || (cols % 256) != 0)
        return false;
    switch (type) {
        case 0: launch_gemm_tiled_f32<0>(stream, w, x, out, m, rows, cols); return true;
        case 8: launch_gemm_tiled_f32<8>(stream, w, x, out, m, rows, cols); return true;
        case 10: launch_gemm_tiled_f32<10>(stream, w, x, out, m, rows, cols); return true;
        case 12: launch_gemm_tiled_f32<12>(stream, w, x, out, m, rows, cols); return true;
        case 13: launch_gemm_tiled_f32<13>(stream, w, x, out, m, rows, cols); return true;
        case 14: launch_gemm_tiled_f32<14>(stream, w, x, out, m, rows, cols); return true;
        case 16: launch_gemm_tiled_f32<16>(stream, w, x, out, m, rows, cols); return true;
        case 17: launch_gemm_tiled_f32<17>(stream, w, x, out, m, rows, cols); return true;
        case 18: launch_gemm_tiled_f32<18>(stream, w, x, out, m, rows, cols); return true;
        case 21: launch_gemm_tiled_f32<21>(stream, w, x, out, m, rows, cols); return true;
        case 22: launch_gemm_tiled_f32<22>(stream, w, x, out, m, rows, cols); return true;
        case 23: launch_gemm_tiled_f32<23>(stream, w, x, out, m, rows, cols); return true;
        case 29: launch_gemm_tiled_f32<29>(stream, w, x, out, m, rows, cols); return true;
        case 30: launch_gemm_tiled_f32<30>(stream, w, x, out, m, rows, cols); return true;
        default: return false;
    }
}

template <int Type>
static void launch_moe_gate_up_tiled(hipStream_t stream,
                                     const kata::MoePrefillGateUpArgs & a, int mb) {
    const int nb = static_cast<int>(a.cols / 256);
    const unsigned int gy = static_cast<unsigned int>(
        std::min<size_t>(4, std::max<size_t>(1, (a.max_cnt + 127) / 128)));
    hipLaunchKernelGGL((moe_prefill_gate_up_typed_kernel<Type>),
                       dim3(static_cast<unsigned int>((a.rows + 63) / 64), gy,
                            static_cast<unsigned int>(a.n_expert)),
                       dim3(256), 0, stream,
                       static_cast<int>(a.rows), nb, static_cast<int>(a.cols), mb,
                       a.gate_ptrs, a.up_ptrs, a.x_all, a.out_all,
                       a.d_tok, a.d_offsets, a.d_counts,
                       a.skip_empty_tokens ? 1 : 0, a.pair_dequant ? 1 : 0,
                       a.x_is_f16 ? 1 : 0, a.out_is_f16 ? 1 : 0);
}

template <int Type>
static void launch_moe_down_tiled(hipStream_t stream, const kata::MoePrefillGemmArgs & a,
                                  int mb, int) {
    const int nb = static_cast<int>(a.cols / 256);
    const unsigned int gy = static_cast<unsigned int>(
        std::min<size_t>(4, std::max<size_t>(1, (a.max_cnt + 127) / 128)));
    hipLaunchKernelGGL((moe_prefill_down_typed_kernel<Type>),
                       dim3(static_cast<unsigned int>((a.rows + 127) / 128), gy,
                            static_cast<unsigned int>(a.n_expert)),
                       dim3(256), 0, stream,
                       static_cast<int>(a.rows), nb, static_cast<int>(a.cols), mb,
                       a.w_ptrs, a.x_all,
                       a.out_all, a.d_offsets, a.d_counts,
                       a.skip_empty_tokens ? 1 : 0, a.x_is_f16 ? 1 : 0);
}

__global__ void moe_router_multi_f32_kernel(const float * __restrict__ gate_inp,
                                            const float * __restrict__ d_in,
                                            float * __restrict__ logits,
                                            size_t n_expert, size_t n_embd, size_t T) {
    const size_t e = blockIdx.x;
    if (e >= n_expert) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t n4 = n_embd >> 2;
    const auto * row4 = reinterpret_cast<const float4 *>(gate_inp + e * n_embd);
    float sum[12];
    for (size_t t = 0; t < T; ++t) sum[t] = 0.0f;
    for (size_t c = tid; c < n4; c += blockDim.x) {
        const float4 a = row4[c];
        for (size_t t = 0; t < T; ++t) {
            const auto * in4 = reinterpret_cast<const float4 *>(d_in + t * n_embd);
            const float4 b = in4[c];
            sum[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    __shared__ float sdata[256][12];
    for (size_t t = 0; t < T; ++t) sdata[tid][t] = sum[t];
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < static_cast<int>(s)) {
            for (size_t t = 0; t < T; ++t) sdata[tid][t] += sdata[tid + s][t];
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (size_t t = 0; t < T; ++t) logits[t * n_expert + e] = sdata[0][t];
    }
}

__global__ void moe_topk_multi_e256_kernel(const float * __restrict__ logits,
                                           size_t T, size_t n_expert, size_t n_used,
                                           bool sigmoid_gate,
                                           const float * __restrict__ exp_probs_b,
                                           float min_weight,
                                           uint32_t * __restrict__ out_ids,
                                           float * __restrict__ out_w,
                                           uint32_t * __restrict__ n_unique) {
    const size_t t = blockIdx.x;
    if (t >= T) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (t == 0 && lane == 0) *n_unique = 0;
    const float * lrow = logits + t * n_expert;
    const int n_cand = static_cast<int>((n_expert + 31) / 32);
    float v[8], pr[8];
    int idx[8];
    float local_mx = -1e38f;
    for (int c = 0; c < 8; ++c) { v[c] = -1e38f; pr[c] = 0.0f; idx[c] = -1; }
    for (int c = 0; c < n_cand && c < 8; ++c) {
        const int e = c * 32 + lane;
        if (e < static_cast<int>(n_expert)) {
            const float l = lrow[e];
            pr[c] = l;
            if (l > local_mx) local_mx = l;
            idx[c] = e;
        }
    }
    float mx = local_mx;
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffull, mx, off);
        if (om > mx) mx = om;
    }
    float local_sum = 0.0f;
    if (!sigmoid_gate) {
        for (int c = 0; c < n_cand && c < 8; ++c) {
            if (idx[c] >= 0) {
                pr[c] = expf(pr[c] - mx);
                local_sum += pr[c];
            }
        }
        for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffffull, local_sum, off);
    }
    const float inv_sum = (!sigmoid_gate && local_sum > 0.0f) ? (1.0f / local_sum) : 1.0f;
    __shared__ float s_probs[256];
    for (int c = 0; c < n_cand && c < 8; ++c) {
        const int e = idx[c];
        if (e >= 0) {
            const float p = sigmoid_gate ? (1.0f / (1.0f + expf(-pr[c]))) : (pr[c] * inv_sum);
            s_probs[e] = p;
            v[c] = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    }
    __syncthreads();
    uint32_t sel_ids[16];
    float sel_w[16];
    float wsum = 0.0f;
    for (size_t i = 0; i < n_used; ++i) {
        int best_idx = idx[0];
        float best_val = v[0];
        #pragma unroll
        for (int c = 1; c < 8; ++c) {
            if (v[c] > best_val || (v[c] == best_val && idx[c] >= 0 && (best_idx < 0 || idx[c] < best_idx))) {
                best_val = v[c];
                best_idx = idx[c];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffull, best_val, off);
            const int oi = __shfl_xor_sync(0xffffffffull, best_idx, off);
            if (ov > best_val || (ov == best_val && oi >= 0 && (best_idx < 0 || oi < best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0 && best_idx >= 0) {
            sel_ids[i] = static_cast<uint32_t>(best_idx);
            sel_w[i] = s_probs[best_idx];
            wsum += sel_w[i];
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) if (idx[c] == best_idx) v[c] = -1e38f;
    }
    if (lane == 0) {
        const float inv = 1.0f / fmaxf(wsum, 6.103515625e-5f);
        for (size_t i = 0; i < n_used; ++i) sel_w[i] *= inv;
        if (min_weight > 0.0f && n_used <= 16) {
            unsigned char keep[16];
            float sum = 0.0f;
            size_t nk = 0;
            for (size_t i = 0; i < n_used; ++i) {
                keep[i] = (sel_w[i] >= min_weight) ? 1 : 0;
                if (keep[i]) { sum += sel_w[i]; ++nk; }
            }
            if (nk == 0) {
                size_t best = 0;
                for (size_t i = 1; i < n_used; ++i) if (sel_w[i] > sel_w[best]) best = i;
                keep[best] = 1;
                sum = sel_w[best];
            }
            const float finv = 1.0f / fmaxf(sum, 6.103515625e-5f);
            size_t d = 0;
            for (size_t i = 0; i < n_used; ++i) {
                if (!keep[i]) continue;
                const float nw = sel_w[i] * finv;
                sel_w[d] = nw;
                sel_ids[d] = sel_ids[i];
                ++d;
            }
            for (size_t i = d; i < n_used; ++i) sel_w[i] = 0.0f;
        }
        for (size_t i = 0; i < n_used; ++i) {
            out_ids[t * n_used + i] = sel_ids[i];
            out_w[t * n_used + i] = sel_w[i];
        }
    }
}

__global__ void moe_group_experts_multi_kernel(const uint32_t * __restrict__ pair_ids,
                                               int n_pairs, int n_expert,
                                               uint32_t * __restrict__ unique_ids,
                                               uint32_t * __restrict__ unique_counts,
                                               uint32_t * __restrict__ unique_pairs,
                                               uint32_t * __restrict__ n_unique) {
    const int e = static_cast<int>(threadIdx.x);
    __shared__ uint32_t counts[256];
    __shared__ uint32_t offsets[256];
    uint32_t list[16];
    int n = 0;
    if (e < n_expert) {
        for (int p = 0; p < n_pairs; ++p) {
            if (pair_ids[p] == static_cast<uint32_t>(e)) {
                if (n < 16) list[n++] = static_cast<uint32_t>(p);
            }
        }
        counts[e] = static_cast<uint32_t>(n);
    }
    __syncthreads();
    if (e == 0) {
        uint32_t total = 0;
        for (int i = 0; i < n_expert; ++i) {
            offsets[i] = total;
            if (counts[i] > 0) ++total;
        }
        *n_unique = total;
    }
    __syncthreads();
    if (e < n_expert && n > 0) {
        const uint32_t u = offsets[e];
        unique_ids[u] = static_cast<uint32_t>(e);
        unique_counts[u] = static_cast<uint32_t>(n);
        for (int j = 0; j < n; ++j) unique_pairs[u * 16 + j] = list[j];
    }
}

template <int Type, int MaxP>
__global__ void moe_expert_gate_up_multi_kernel(const void * const * wg_ptrs,
                                                const void * const * wu_ptrs,
                                                const uint32_t * __restrict__ unique_ids,
                                                const uint32_t * __restrict__ unique_counts,
                                                const uint32_t * __restrict__ unique_pairs,
                                                const uint32_t * __restrict__ n_unique,
                                                const void * __restrict__ x_q8,
                                                float * __restrict__ out_gu,
                                                int rows, int nb, int nu) {
    const int uid = static_cast<int>(blockIdx.y);
    if (uid >= static_cast<int>(*n_unique)) return;
    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) return;
    const uint32_t e = unique_ids[uid];
    const int c = static_cast<int>(unique_counts[uid]);
    if (c > MaxP) return;
    const uint32_t * pairs = unique_pairs + uid * 16;
    using BlkT = typename BlockTypeOf<Type>::T;
    const auto * wg = static_cast<const BlkT *>(wg_ptrs[e]) + static_cast<size_t>(row) * nb;
    const auto * wu = static_cast<const BlkT *>(wu_ptrs[e]) + static_cast<size_t>(row) * nb;
    const auto * x = static_cast<const kata::block_q8_K *>(x_q8);
    const int grp = wlane >> 3;
    const int l8 = wlane & 7;
    if constexpr (MaxP == 2) {
        if (c < 1 || c > 2) return;
        if (c == 1) {
            const uint32_t p0 = pairs[0];
            const int tok0 = static_cast<int>(p0) / nu;
            float g0 = 0.0f, u0 = 0.0f;
            for (int bb = grp; bb < nb; bb += 4) {
                const kata::block_q8_K & xb0 = x[static_cast<size_t>(tok0) * nb + bb];
                float pg0 = 0.0f, pu0 = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int g = l8 + 8 * k;
                    IqDecoded8<Type> dwg, dwu;
                    if (!iq_load8<Type>(wg + bb, g, dwg)) return;
                    if (!iq_load8<Type>(wu + bb, g, dwu)) return;
                    const int8_t * xq0 = xb0.qs + g * 8;
                    pg0 += iq_apply8<Type>(dwg, xq0);
                    pu0 += iq_apply8<Type>(dwu, xq0);
                }
                g0 += pg0 * xb0.d;
                u0 += pu0 * xb0.d;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g0 += __shfl_xor_sync(0xffffffffull, g0, off, 32);
                u0 += __shfl_xor_sync(0xffffffffull, u0, off, 32);
            }
            if (wlane == 0) {
                out_gu[(static_cast<size_t>(p0) * 2) * rows + row] = g0;
                out_gu[(static_cast<size_t>(p0) * 2 + 1) * rows + row] = u0;
            }
            return;
        }
        const uint32_t p0 = pairs[0], p1 = pairs[1];
        const int tok0 = static_cast<int>(p0) / nu;
        const int tok1 = static_cast<int>(p1) / nu;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (int bb = grp; bb < nb; bb += 4) {
            const kata::block_q8_K & xb0 = x[static_cast<size_t>(tok0) * nb + bb];
            const kata::block_q8_K & xb1 = x[static_cast<size_t>(tok1) * nb + bb];
            float pg0 = 0.0f, pu0 = 0.0f, pg1 = 0.0f, pu1 = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int g = l8 + 8 * k;
                IqDecoded8<Type> dwg, dwu;
                if (!iq_load8<Type>(wg + bb, g, dwg)) return;
                if (!iq_load8<Type>(wu + bb, g, dwu)) return;
                const int8_t * xq0 = xb0.qs + g * 8;
                const int8_t * xq1 = xb1.qs + g * 8;
                pg0 += iq_apply8<Type>(dwg, xq0);
                pu0 += iq_apply8<Type>(dwu, xq0);
                pg1 += iq_apply8<Type>(dwg, xq1);
                pu1 += iq_apply8<Type>(dwu, xq1);
            }
            g0 += pg0 * xb0.d;
            u0 += pu0 * xb0.d;
            g1 += pg1 * xb1.d;
            u1 += pu1 * xb1.d;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_xor_sync(0xffffffffull, g0, off, 32);
            u0 += __shfl_xor_sync(0xffffffffull, u0, off, 32);
            g1 += __shfl_xor_sync(0xffffffffull, g1, off, 32);
            u1 += __shfl_xor_sync(0xffffffffull, u1, off, 32);
        }
        if (wlane == 0) {
            out_gu[(static_cast<size_t>(p0) * 2) * rows + row] = g0;
            out_gu[(static_cast<size_t>(p0) * 2 + 1) * rows + row] = u0;
            out_gu[(static_cast<size_t>(p1) * 2) * rows + row] = g1;
            out_gu[(static_cast<size_t>(p1) * 2 + 1) * rows + row] = u1;
        }
        return;
    }
    float accg[MaxP], accu[MaxP];
    for (int p = 0; p < c; ++p) { accg[p] = 0.0f; accu[p] = 0.0f; }
    for (int bb = grp; bb < nb; bb += 4) {
        float partg[MaxP], partu[MaxP];
        for (int p = 0; p < c; ++p) { partg[p] = 0.0f; partu[p] = 0.0f; }
        for (int k = 0; k < 4; ++k) {
            const int g = l8 + 8 * k;
            IqDecoded8<Type> dwg, dwu;
            if (!iq_load8<Type>(wg + bb, g, dwg)) return;
            if (!iq_load8<Type>(wu + bb, g, dwu)) return;
            for (int p = 0; p < c; ++p) {
                const uint32_t pair = pairs[p];
                const int tok = static_cast<int>(pair) / nu;
                const kata::block_q8_K & xb = x[static_cast<size_t>(tok) * nb + bb];
                const int8_t * xq = xb.qs + g * 8;
                partg[p] += iq_apply8<Type>(dwg, xq);
                partu[p] += iq_apply8<Type>(dwu, xq);
            }
        }
        for (int p = 0; p < c; ++p) {
            const uint32_t pair = pairs[p];
            const int tok = static_cast<int>(pair) / nu;
            const float xd = x[static_cast<size_t>(tok) * nb + bb].d;
            accg[p] += partg[p] * xd;
            accu[p] += partu[p] * xd;
        }
    }
    for (int p = 0; p < c; ++p) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            accg[p] += __shfl_xor_sync(0xffffffffull, accg[p], off, 32);
            accu[p] += __shfl_xor_sync(0xffffffffull, accu[p], off, 32);
        }
        if (wlane == 0) {
            const uint32_t pair = pairs[p];
            out_gu[(static_cast<size_t>(pair) * 2) * rows + row] = accg[p];
            out_gu[(static_cast<size_t>(pair) * 2 + 1) * rows + row] = accu[p];
        }
    }
}

template <int Type, int MaxP>
__global__ void moe_expert_down_multi_kernel(const void * const * wd_ptrs,
                                             const uint32_t * __restrict__ unique_ids,
                                             const uint32_t * __restrict__ unique_counts,
                                             const uint32_t * __restrict__ unique_pairs,
                                             const uint32_t * __restrict__ n_unique,
                                             const void * __restrict__ x_q8,
                                             float * __restrict__ out_down,
                                             int rows, int nb, int nu) {
    (void)nu;
    const int uid = static_cast<int>(blockIdx.y);
    if (uid >= static_cast<int>(*n_unique)) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) return;
    const uint32_t e = unique_ids[uid];
    const int c = static_cast<int>(unique_counts[uid]);
    if (c > MaxP) return;
    const uint32_t * pairs = unique_pairs + uid * 16;
    using BlkT = typename BlockTypeOf<Type>::T;
    const auto * wd = static_cast<const BlkT *>(wd_ptrs[e]) + static_cast<size_t>(row) * nb;
    const auto * x = static_cast<const kata::block_q8_K *>(x_q8);
    if constexpr (MaxP == 2) {
        if (c < 1 || c > 2) return;
        if (c == 1) {
            const uint32_t p0 = pairs[0];
            const kata::block_q8_K * xr0 = x + static_cast<size_t>(p0) * nb;
            float total0 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                IqDecoded8<Type> dw;
                if (!iq_load8<Type>(wd + b, lane, dw)) return;
                const kata::block_q8_K & xb0 = xr0[b];
                float lane_sum0 = iq_apply8<Type>(dw, xb0.qs + lane * 8) * xb0.d;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    lane_sum0 += __shfl_xor_sync(0xffffffffull, lane_sum0, off, 32);
                total0 += lane_sum0;
            }
            if (lane == 0) out_down[static_cast<size_t>(p0) * rows + row] = total0;
            return;
        }
        const uint32_t p0 = pairs[0], p1 = pairs[1];
        const kata::block_q8_K * xr0 = x + static_cast<size_t>(p0) * nb;
        const kata::block_q8_K * xr1 = x + static_cast<size_t>(p1) * nb;
        float total0 = 0.0f, total1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            IqDecoded8<Type> dw;
            if (!iq_load8<Type>(wd + b, lane, dw)) return;
            const kata::block_q8_K & xb0 = xr0[b];
            const kata::block_q8_K & xb1 = xr1[b];
            float lane_sum0 = iq_apply8<Type>(dw, xb0.qs + lane * 8) * xb0.d;
            float lane_sum1 = iq_apply8<Type>(dw, xb1.qs + lane * 8) * xb1.d;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lane_sum0 += __shfl_xor_sync(0xffffffffull, lane_sum0, off, 32);
                lane_sum1 += __shfl_xor_sync(0xffffffffull, lane_sum1, off, 32);
            }
            total0 += lane_sum0;
            total1 += lane_sum1;
        }
        if (lane == 0) {
            out_down[static_cast<size_t>(p0) * rows + row] = total0;
            out_down[static_cast<size_t>(p1) * rows + row] = total1;
        }
        return;
    }
    float total[MaxP];
    for (int p = 0; p < c; ++p) total[p] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        IqDecoded8<Type> dw;
        if (!iq_load8<Type>(wd + b, lane, dw)) return;
        for (int p = 0; p < c; ++p) {
            const uint32_t pair = pairs[p];
            const kata::block_q8_K & xb = x[static_cast<size_t>(pair) * nb + b];
            const int8_t * xq = xb.qs + lane * 8;
            float lane_sum = iq_apply8<Type>(dw, xq) * xb.d;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                lane_sum += __shfl_xor_sync(0xffffffffull, lane_sum, off, 32);
            total[p] += lane_sum;
        }
    }
    if (lane == 0) {
        for (int p = 0; p < c; ++p)
            out_down[static_cast<size_t>(pairs[p]) * rows + row] = total[p];
    }
}

__global__ void moe_weighted_sum_multi_kernel(const float * __restrict__ out_down,
                                              const float * __restrict__ pair_w,
                                              float * __restrict__ dst,
                                              size_t T, size_t nu, size_t n_embd) {
    const size_t t = blockIdx.y;
    if (t >= T) return;
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= n_embd) return;
    float acc = 0.0f;
    for (size_t i = 0; i < nu; ++i) {
        const float w = pair_w[t * nu + i];
        if (w != 0.0f)
            acc += w * out_down[(t * nu + i) * n_embd + c];
    }
    dst[t * n_embd + c] = acc;
}

__global__ void hc_combine_rms_multi_kernel(float * __restrict__ hc_x,
                                            const float * __restrict__ block_out,
                                            const float * __restrict__ inject_base,
                                            const float * __restrict__ norm_w,
                                            float * __restrict__ xn,
                                            size_t n_embd, size_t n_streams, size_t T,
                                            float scale, float eps,
                                            size_t inject_stride, size_t inject_off) {
    const size_t h = blockIdx.x;
    const size_t tok = blockIdx.y;
    if (h >= n_streams || tok >= T) return;
    const float * inject = inject_base + tok * inject_stride + inject_off;
    const size_t tid = threadIdx.x;
    float * xr = hc_x + (tok * n_streams + h) * n_embd;
    float * xnr = xn + (tok * n_streams + h) * n_embd;
    const float * br = block_out + tok * n_embd;
    const float * wr = norm_w ? norm_w + h * n_embd : nullptr;
    const float w = 2.0f / (1.0f + expf(-inject[h] * scale));
    const bool vec = (n_embd & 3u) == 0u;
    const size_t n4 = n_embd >> 2;
    float sum_sq = 0.0f;
    if (vec) {
        float4 * x4 = reinterpret_cast<float4 *>(xr);
        const float4 * b4 = reinterpret_cast<const float4 *>(br);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 old = x4[c];
            const float4 b = b4[c];
            float4 v;
            v.x = old.x + w * b.x;
            v.y = old.y + w * b.y;
            v.z = old.z + w * b.z;
            v.w = old.w + w * b.w;
            x4[c] = v;
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (size_t d = tid; d < n_embd; d += blockDim.x) {
            const float v = xr[d] + w * br[d];
            xr[d] = v;
            sum_sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
    __shared__ float sdata[8];
    const size_t wave = tid >> 5;
    if ((tid & 31) == 0) sdata[wave] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += sdata[i];
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(n_embd) + eps);
    if (vec) {
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        float4 * xn4 = reinterpret_cast<float4 *>(xnr);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 v = x4[c];
            float4 r;
            r.x = v.x * inv_rms;
            r.y = v.y * inv_rms;
            r.z = v.z * inv_rms;
            r.w = v.w * inv_rms;
            if (wr) {
                const size_t c0 = c * 4;
                r.x *= wr[c0];
                r.y *= wr[c0 + 1];
                r.z *= wr[c0 + 2];
                r.w *= wr[c0 + 3];
            }
            xn4[c] = r;
        }
    } else {
        for (size_t d = tid; d < n_embd; d += blockDim.x) {
            const float v = xr[d] * inv_rms;
            xnr[d] = wr ? (v * wr[d]) : v;
        }
    }
}

__global__ void gemv_bf16_f32_multi_kernel(size_t rows, size_t cols, size_t T,
                                           float * __restrict__ out, size_t out_stride,
                                           const uint16_t * __restrict__ w,
                                           const float * __restrict__ x) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t * wr = w + row * cols;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float sum[12];
    for (size_t t = 0; t < T; ++t) sum[t] = 0.0f;
    for (size_t c = tid; c < cols; c += 256) {
        const float wf = __uint_as_float(static_cast<unsigned int>(wr[c]) << 16);
        for (size_t t = 0; t < T; ++t) sum[t] += wf * x[t * cols + c];
    }
    __shared__ float ws[8][12];
    for (size_t t = 0; t < T; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum[t] += __shfl_xor_sync(0xffffffffull, sum[t], off, 32);
        if (lane == 0) ws[wave][t] = sum[t];
    }
    __syncthreads();
    if (tid == 0) {
        for (size_t t = 0; t < T; ++t) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += ws[i][t];
            out[t * out_stride + row] = tot;
        }
    }
}

} // namespace

void hc_combine_rms_multi(hipStream_t stream, const float * block_out,
                          const float * inject_base, float * hc_x, const float * norm_w,
                          float * xn, size_t tokens, size_t n_embd, size_t n_streams,
                          float scale, float eps, size_t inject_stride, size_t inject_off) {
    if (tokens == 0 || n_embd == 0 || n_streams == 0) return;
    hipLaunchKernelGGL(hc_combine_rms_multi_kernel,
                       dim3(static_cast<unsigned int>(n_streams), static_cast<unsigned int>(tokens)),
                       dim3(256), 0, stream, hc_x, block_out, inject_base, norm_w, xn,
                       n_embd, n_streams, tokens, scale, eps, inject_stride, inject_off);
}

bool gemv_bf16_f32_multi(hipStream_t stream, size_t tokens, size_t rows, size_t cols,
                         float * out, size_t out_stride, const void * w, const float * x) {
    if (tokens < 2 || tokens > 12 || rows == 0 || cols == 0) return false;
    hipLaunchKernelGGL(gemv_bf16_f32_multi_kernel,
                       dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream,
                       rows, cols, tokens, out, out_stride,
                       static_cast<const uint16_t *>(w), x);
    return true;
}

bool moe_gpu_layer_multi(hipStream_t stream, const kata::MoeGpuMultiArgs & a) {
    const size_t T = a.tokens;
    const size_t nu = a.n_expert_used;
    if (T < 2 || T > 12 || nu == 0 || nu > 16 || a.n_expert == 0 || a.n_expert > 256 ||
        a.n_embd == 0 || (a.n_embd % 256) != 0 || a.n_ff_exp == 0 ||
        (a.n_ff_exp % 256) != 0) return false;
    const int nb_in = static_cast<int>(a.n_embd / 256);
    const int nb_down = static_cast<int>(a.n_ff_exp / 256);
    if (nb_in < 4 || nb_in > 8 || nb_down <= 0 || a.t_ge != a.t_ue) return false;
    auto supported = [](uint32_t t) {
        return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29;
    };
    if (!supported(a.t_ge) || !supported(a.t_de)) return false;
    const size_t n_pairs = T * nu;
    const size_t max_unique = std::min<size_t>(a.n_expert, n_pairs);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    size_t off = 0;
    auto take = [&](size_t bytes) {
        const size_t o = off;
        off = align256(off + bytes);
        return o;
    };
    const size_t o_logits = take(T * a.n_expert * sizeof(float));
    const size_t o_ids = take(n_pairs * sizeof(uint32_t));
    const size_t o_w = take(n_pairs * sizeof(float));
    const size_t o_uid = take(max_unique * sizeof(uint32_t));
    const size_t o_ucount = take(max_unique * sizeof(uint32_t));
    const size_t o_upairs = take(max_unique * 16 * sizeof(uint32_t));
    const size_t o_nuniq = take(sizeof(uint32_t));
    const size_t o_gu = take(n_pairs * 2 * a.n_ff_exp * sizeof(float));
    const size_t o_aqd = take(n_pairs * nb_down * sizeof(kata::block_q8_K));
    const size_t o_down = take(n_pairs * a.n_embd * sizeof(float));
    if (off > a.workspace_bytes) return false;
    auto * ws = static_cast<uint8_t *>(a.workspace);
    auto * logits = reinterpret_cast<float *>(ws + o_logits);
    auto * pair_ids = reinterpret_cast<uint32_t *>(ws + o_ids);
    auto * pair_w = reinterpret_cast<float *>(ws + o_w);
    auto * unique_ids = reinterpret_cast<uint32_t *>(ws + o_uid);
    auto * unique_counts = reinterpret_cast<uint32_t *>(ws + o_ucount);
    auto * unique_pairs = reinterpret_cast<uint32_t *>(ws + o_upairs);
    auto * n_unique = reinterpret_cast<uint32_t *>(ws + o_nuniq);
    auto * d_gu = reinterpret_cast<float *>(ws + o_gu);
    auto * d_aqd = reinterpret_cast<kata::block_q8_K *>(ws + o_aqd);
    auto * d_down = reinterpret_cast<float *>(ws + o_down);

    quantize_q8_K_rows(stream, a.d_in, a.d_aq, T, a.n_embd);
    hipLaunchKernelGGL(moe_router_multi_f32_kernel, dim3(static_cast<unsigned int>(a.n_expert)),
                       dim3(256), 0, stream, a.gate_inp, a.d_in, logits,
                       a.n_expert, a.n_embd, T);
    hipLaunchKernelGGL(moe_topk_multi_e256_kernel, dim3(static_cast<unsigned int>(T)),
                       dim3(32), 0, stream, logits, T, a.n_expert, nu, a.sigmoid_gate,
                       a.exp_probs_b, a.min_weight, pair_ids, pair_w, n_unique);
    hipLaunchKernelGGL(moe_group_experts_multi_kernel, dim3(1), dim3(256), 0, stream,
                       pair_ids, static_cast<int>(n_pairs), static_cast<int>(a.n_expert),
                       unique_ids, unique_counts, unique_pairs, n_unique);

    const unsigned int ux = static_cast<unsigned int>((a.n_ff_exp + 7) / 8);
    const unsigned int uy = static_cast<unsigned int>(max_unique);
    auto launch_gu = [&](auto tag, auto mtag) {
        constexpr int Ty = decltype(tag)::value;
        constexpr int MP = decltype(mtag)::value;
        hipLaunchKernelGGL((moe_expert_gate_up_multi_kernel<Ty, MP>), dim3(ux, uy), dim3(256),
                           0, stream, a.exp_gate_ptrs, a.exp_up_ptrs, unique_ids,
                           unique_counts, unique_pairs, n_unique, a.d_aq, d_gu,
                           static_cast<int>(a.n_ff_exp), nb_in, static_cast<int>(nu));
    };
    auto launch_gu_t = [&](auto tag) {
        if (T <= 2) launch_gu(tag, std::integral_constant<int, 2>{});
        else launch_gu(tag, std::integral_constant<int, 16>{});
    };
    switch (a.t_ge) {
        case 16: launch_gu_t(std::integral_constant<int, 16>{}); break;
        case 17: launch_gu_t(std::integral_constant<int, 17>{}); break;
        case 18: launch_gu_t(std::integral_constant<int, 18>{}); break;
        case 21: launch_gu_t(std::integral_constant<int, 21>{}); break;
        case 22: launch_gu_t(std::integral_constant<int, 22>{}); break;
        case 29: launch_gu_t(std::integral_constant<int, 29>{}); break;
        default: return false;
    }
    hipLaunchKernelGGL(moe_silu_q8_opt_kernel,
                       dim3(static_cast<unsigned int>(nb_down), static_cast<unsigned int>(n_pairs)),
                       dim3(kata::QK_K), 0, stream, d_gu, d_aqd, a.n_ff_exp, pair_w);
    const unsigned int dx = static_cast<unsigned int>((a.n_embd + 7) / 8);
    auto launch_down = [&](auto tag, auto mtag) {
        constexpr int Ty = decltype(tag)::value;
        constexpr int MP = decltype(mtag)::value;
        hipLaunchKernelGGL((moe_expert_down_multi_kernel<Ty, MP>), dim3(dx, uy), dim3(256),
                           0, stream, a.exp_down_ptrs, unique_ids, unique_counts,
                           unique_pairs, n_unique, d_aqd, d_down,
                           static_cast<int>(a.n_embd), nb_down, static_cast<int>(nu));
    };
    auto launch_down_t = [&](auto tag) {
        if (T <= 2) launch_down(tag, std::integral_constant<int, 2>{});
        else launch_down(tag, std::integral_constant<int, 16>{});
    };
    switch (a.t_de) {
        case 16: launch_down_t(std::integral_constant<int, 16>{}); break;
        case 17: launch_down_t(std::integral_constant<int, 17>{}); break;
        case 18: launch_down_t(std::integral_constant<int, 18>{}); break;
        case 21: launch_down_t(std::integral_constant<int, 21>{}); break;
        case 22: launch_down_t(std::integral_constant<int, 22>{}); break;
        case 29: launch_down_t(std::integral_constant<int, 29>{}); break;
        default: return false;
    }
    const unsigned int sum_blocks = static_cast<unsigned int>((a.n_embd + 255) / 256);
    hipLaunchKernelGGL(moe_weighted_sum_multi_kernel, dim3(sum_blocks, static_cast<unsigned int>(T)),
                       dim3(256), 0, stream, d_down, pair_w, a.d_out, T, nu, a.n_embd);
    return true;
}

bool moe_prefill_gate_up_tiled_f32(hipStream_t stream, const kata::MoePrefillGateUpArgs & a) {
    if ((a.x_is_f16 || a.out_is_f16) && a.x_is_f16 != a.out_is_f16) return false;
    if (a.w_type == 12 && (a.x_is_f16 || a.out_is_f16)) return false;
    const int mb = macro_block_bytes(a.w_type);
    if (mb == 0 || a.n_expert == 0 || a.rows == 0 || (a.cols % 256) != 0) return false;
    switch (a.w_type) {
        case 0: launch_moe_gate_up_tiled<0>(stream, a, mb); return true;
        case 8: launch_moe_gate_up_tiled<8>(stream, a, mb); return true;
        case 10: launch_moe_gate_up_tiled<10>(stream, a, mb); return true;
        case 12: launch_moe_gate_up_tiled<12>(stream, a, mb); return true;
        case 13: launch_moe_gate_up_tiled<13>(stream, a, mb); return true;
        case 14: launch_moe_gate_up_tiled<14>(stream, a, mb); return true;
        case 16: launch_moe_gate_up_tiled<16>(stream, a, mb); return true;
        case 17: launch_moe_gate_up_tiled<17>(stream, a, mb); return true;
        case 18: launch_moe_gate_up_tiled<18>(stream, a, mb); return true;
        case 21: launch_moe_gate_up_tiled<21>(stream, a, mb); return true;
        case 22: launch_moe_gate_up_tiled<22>(stream, a, mb); return true;
        case 23: launch_moe_gate_up_tiled<23>(stream, a, mb); return true;
        case 29: launch_moe_gate_up_tiled<29>(stream, a, mb); return true;
        case 30: launch_moe_gate_up_tiled<30>(stream, a, mb); return true;
        default: return false;
    }
}

bool moe_prefill_gemm_tiled_f32(hipStream_t stream, const kata::MoePrefillGemmArgs & a) {
    if (!a.x_is_f32 && !a.x_is_f16) return false;
    if (a.x_is_f16) {
        if (a.w_type != 16 && a.w_type != 17 && a.w_type != 18 &&
            a.w_type != 21 && a.w_type != 22 && a.w_type != 29)
            return false;
    }
    const int mb = macro_block_bytes(a.w_type);
    if (mb == 0 || a.n_expert == 0 || a.rows == 0 || (a.cols % 256) != 0) return false;
    const int rpb = 1;
    switch (a.w_type) {
        case 0: launch_moe_down_tiled<0>(stream, a, mb, rpb); return true;
        case 8: launch_moe_down_tiled<8>(stream, a, mb, rpb); return true;
        case 10: launch_moe_down_tiled<10>(stream, a, mb, rpb); return true;
        case 12: launch_moe_down_tiled<12>(stream, a, mb, rpb); return true;
        case 13: launch_moe_down_tiled<13>(stream, a, mb, rpb); return true;
        case 14: launch_moe_down_tiled<14>(stream, a, mb, rpb); return true;
        case 16: launch_moe_down_tiled<16>(stream, a, mb, rpb); return true;
        case 17: launch_moe_down_tiled<17>(stream, a, mb, rpb); return true;
        case 18: launch_moe_down_tiled<18>(stream, a, mb, rpb); return true;
        case 21: launch_moe_down_tiled<21>(stream, a, mb, rpb); return true;
        case 22: launch_moe_down_tiled<22>(stream, a, mb, rpb); return true;
        case 23: launch_moe_down_tiled<23>(stream, a, mb, rpb); return true;
        case 29: launch_moe_down_tiled<29>(stream, a, mb, rpb); return true;
        case 30: launch_moe_down_tiled<30>(stream, a, mb, rpb); return true;
        default: return false;
    }
}

template <int Type>
static void launch_gemm_wmma_f32(hipStream_t stream, const void * w, const float * x,
                                 float * out, int m, int rows, int cols) {
    const int nb = cols / 256;
    const int mb = macro_block_bytes(Type);
    const bool m128 = m >= 128 && cols >= 512 && rows >= 512;
    const int mtiles = m128 ? (m + 127) / 128 : (m + 63) / 64;
    const int ntiles = (rows + 63) / 64;
    // M128 halves the output-tile count, so size split-K from actual tiles.
    const int base_blocks = m128 ? (mtiles * ntiles) : (((m + 31) / 32) * ntiles);
    if constexpr (Type == 60) {
        if (!m128 && mtiles * ntiles >= 168) {
            hipLaunchKernelGGL(gemm_f16_dense_wmma_prefetch_kernel,
                               dim3(static_cast<unsigned int>(ntiles),
                                    static_cast<unsigned int>(mtiles)),
                               dim3(256), 0, stream,
                               static_cast<const uint8_t *>(w),
                               static_cast<const float *>(x), out, m, rows, nb);
            return;
        }
    }
    int split = 1;
    if (base_blocks < 168)
        split = std::min(8, (168 + base_blocks - 1) / base_blocks);
    split = std::min(split, std::max(1, nb * 4));
    if (split > 1) {
        // shortcut: process-global slab assumes one Backend stream; move to
        // per-stream state if concurrent multi-stream replicas are added.
        static float * partial_buf = nullptr;
        static size_t partial_cap = 0;
        const size_t need = static_cast<size_t>(m) * rows * split;
        if (need > partial_cap) {
            if (partial_buf) (void)hipStreamSynchronize(stream);
            if (partial_buf) (void)hipFree(partial_buf);
            partial_buf = nullptr;
            partial_cap = 0;
            if (hipMalloc(&partial_buf, need * sizeof(float)) == hipSuccess) {
                partial_cap = need;
            } else {
                partial_buf = nullptr;
            }
        }
        if (partial_buf) {
            if (m128) {
                hipLaunchKernelGGL((gemm_typed_wmma_f32_m128_kernel<Type>),
                                   dim3(static_cast<unsigned int>(ntiles),
                                        static_cast<unsigned int>(mtiles),
                                        static_cast<unsigned int>(split)),
                                   dim3(256), 0, stream,
                                   static_cast<const uint8_t *>(w), mb, x, out,
                                   partial_buf, static_cast<size_t>(m) * rows, m, rows, nb);
            } else {
                hipLaunchKernelGGL((gemm_typed_wmma_f32_kernel<Type>),
                                   dim3(static_cast<unsigned int>(ntiles),
                                        static_cast<unsigned int>(mtiles),
                                        static_cast<unsigned int>(split)),
                                   dim3(256), 0, stream,
                                   static_cast<const uint8_t *>(w), mb, x, out,
                                   partial_buf, static_cast<size_t>(m) * rows, m, rows, nb);
            }
            const size_t n = static_cast<size_t>(m) * rows;
            hipLaunchKernelGGL(gemm_splitk_reduce_kernel,
                               dim3(static_cast<unsigned int>((n + 255) / 256)),
                               dim3(256), 0, stream, partial_buf, out, n, split);
            return;
        }
    }
    if (m128) {
        hipLaunchKernelGGL((gemm_typed_wmma_f32_m128_kernel<Type>),
                           dim3(static_cast<unsigned int>(ntiles),
                                static_cast<unsigned int>(mtiles), 1u),
                           dim3(256), 0, stream,
                           static_cast<const uint8_t *>(w), mb, x, out,
                           static_cast<float *>(nullptr), static_cast<size_t>(0), m, rows, nb);
    } else {
        hipLaunchKernelGGL((gemm_typed_wmma_f32_kernel<Type>),
                           dim3(static_cast<unsigned int>(ntiles),
                                static_cast<unsigned int>(mtiles), 1u),
                           dim3(256), 0, stream,
                           static_cast<const uint8_t *>(w), mb, x, out,
                           static_cast<float *>(nullptr), static_cast<size_t>(0), m, rows, nb);
    }
}

#ifndef KATA_WMMA_ARCH
#define KATA_WMMA_ARCH 0
#endif

bool gemm_wmma_f32_pub(hipStream_t stream, uint32_t type, size_t m, size_t rows, size_t cols,
                       float * out, const void * w, const float * x) {
#if !KATA_WMMA_ARCH
    (void)stream; (void)type; (void)m; (void)rows; (void)cols;
    (void)out; (void)w; (void)x;
    return false;
#else
    if (m == 0 || rows == 0 || cols == 0 || macro_block_bytes(type) == 0 || (cols % 256) != 0)
        return false;
    const int mi = static_cast<int>(m);
    const int ri = static_cast<int>(rows);
    const int ci = static_cast<int>(cols);
    switch (type) {
        case 0: launch_gemm_wmma_f32<0>(stream, w, x, out, mi, ri, ci); return true;
        case 8: launch_gemm_wmma_f32<8>(stream, w, x, out, mi, ri, ci); return true;
        case 10: launch_gemm_wmma_f32<10>(stream, w, x, out, mi, ri, ci); return true;
        case 12: launch_gemm_wmma_f32<12>(stream, w, x, out, mi, ri, ci); return true;
        case 13: launch_gemm_wmma_f32<13>(stream, w, x, out, mi, ri, ci); return true;
        case 14: launch_gemm_wmma_f32<14>(stream, w, x, out, mi, ri, ci); return true;
        case 16: launch_gemm_wmma_f32<16>(stream, w, x, out, mi, ri, ci); return true;
        case 17: launch_gemm_wmma_f32<17>(stream, w, x, out, mi, ri, ci); return true;
        case 18: launch_gemm_wmma_f32<18>(stream, w, x, out, mi, ri, ci); return true;
        case 21: launch_gemm_wmma_f32<21>(stream, w, x, out, mi, ri, ci); return true;
        case 22: launch_gemm_wmma_f32<22>(stream, w, x, out, mi, ri, ci); return true;
        case 23: launch_gemm_wmma_f32<23>(stream, w, x, out, mi, ri, ci); return true;
        case 29: launch_gemm_wmma_f32<29>(stream, w, x, out, mi, ri, ci); return true;
        case 30: launch_gemm_wmma_f32<30>(stream, w, x, out, mi, ri, ci); return true;
        case 60: launch_gemm_wmma_f32<60>(stream, w, x, out, mi, ri, ci); return true;
        default: return false;
    }
#endif
}

bool gemm_tiled_f32_pub(hipStream_t stream, uint32_t type, size_t m, size_t rows, size_t cols,
                        float * out, const void * w, const float * x) {
    // Prefill chunks of 64+ tokens want the matrix cores (4x the f32 tiled
    // kernel on qkv shapes at m=64). Small batches and single-token prefill
    // tails stay on exact f32 so short prompts match the decode/CPU path.
    if (m >= 64 && gemm_wmma_f32_pub(stream, type, m, rows, cols, out, w, x)) return true;
    return gemm_tiled_f32_any(stream, type, static_cast<int>(m), static_cast<int>(rows),
                              static_cast<int>(cols), out, w, x);
}

bool gemv_typed_q8_K_ptrs(hipStream_t stream, uint32_t ggml_type,
                          const void * const * w_ptrs, const void * const * x_ptrs,
                          float * const * out_ptrs, int rows, int nb, int nslab,
                          bool warp_rows) {
    if (rows <= 0 || nb <= 0 || nslab <= 0) return true;
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        if (warp_rows && nb >= 4 && nb <= 8) {
            hipLaunchKernelGGL((gemv_typed_q8_grouped_kernel<T>),
                               dim3(static_cast<unsigned int>((rows + 7) / 8),
                                    static_cast<unsigned int>(nslab)),
                               dim3(256), 0, stream, w_ptrs, x_ptrs, out_ptrs, rows, nb, nslab);
        } else if (warp_rows && nb <= 8) {
            hipLaunchKernelGGL((gemv_typed_q8_rows_kernel<T>),
                               dim3(static_cast<unsigned int>((rows + 7) / 8),
                                    static_cast<unsigned int>(nslab)),
                               dim3(256), 0, stream, w_ptrs, x_ptrs, out_ptrs, rows, nb, nslab);
        } else {
            hipLaunchKernelGGL((gemv_typed_q8_dev_ptrs_kernel<T>),
                               dim3(static_cast<unsigned int>(rows), static_cast<unsigned int>(nslab)),
                               dim3(256), 0, stream, w_ptrs, x_ptrs, out_ptrs, rows, nb, nslab);
        }
    };
    switch (ggml_type) {
        case 10: launch(std::integral_constant<int, 10>{}); return true;
        case 16: launch(std::integral_constant<int, 16>{}); return true;
        case 17: launch(std::integral_constant<int, 17>{}); return true;
        case 18: launch(std::integral_constant<int, 18>{}); return true;
        case 21: launch(std::integral_constant<int, 21>{}); return true;
        case 22: launch(std::integral_constant<int, 22>{}); return true;
        case 29: launch(std::integral_constant<int, 29>{}); return true;
        default: return false;
    }
}

bool gemv_typed_q8_K_batch16(hipStream_t stream, uint32_t ggml_type, int rows, int nb,
                             int nslab, const GemvPtrBatch16 & batch) {
    if (rows <= 0 || nb <= 0 || nslab <= 0) return true;
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((gemv_typed_q8_batch16_kernel<T>),
                           dim3(static_cast<unsigned int>(rows), static_cast<unsigned int>(nslab)),
                           dim3(256), 0, stream, batch, rows, nb, nslab);
    };
    switch (ggml_type) {
        case 10: launch(std::integral_constant<int, 10>{}); return true;
        case 16: launch(std::integral_constant<int, 16>{}); return true;
        case 17: launch(std::integral_constant<int, 17>{}); return true;
        case 18: launch(std::integral_constant<int, 18>{}); return true;
        case 21: launch(std::integral_constant<int, 21>{}); return true;
        case 22: launch(std::integral_constant<int, 22>{}); return true;
        case 29: launch(std::integral_constant<int, 29>{}); return true;
        default: return false;
    }
}

void gemv_typed_f32(hipStream_t stream, uint32_t ggml_type, size_t rows, size_t cols,
                    float * out, const void * w, const float * x) {
    if (rows == 0 || cols == 0) return;
    if (ggml_type == 8) {
        const size_t nb = cols / 32;
        if (rows <= 512 && nb >= 64) {
            const unsigned threads = nb <= 64 ? 128u : 256u;
            hipLaunchKernelGGL(gemv_q8_0_f32_rows1_kernel, dim3(static_cast<unsigned int>(rows)),
                               dim3(threads), 0, stream, nb, out,
                               static_cast<const kata::block_q8_0 *>(w), x);
        } else {
            hipLaunchKernelGGL(gemv_q8_0_f32_kernel, dim3(static_cast<unsigned int>((rows + 7) / 8)),
                               dim3(128), 0, stream, rows, nb, out,
                               static_cast<const kata::block_q8_0 *>(w), x);
        }
        return;
    }
    if (ggml_type == 30) {
        hipLaunchKernelGGL(gemv_bf16_f32_kernel, dim3(static_cast<unsigned int>(rows)),
                           dim3(256), 0, stream, rows, cols, out, static_cast<const uint16_t *>(w), x);
        return;
    }
    const size_t nb = cols / kata::QK_K;
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((gemv_typed_f32_kernel<T>), dim3(static_cast<unsigned int>(rows)),
                           dim3(256), 0, stream, rows, nb, out, w, x);
    };
    switch (ggml_type) {
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case 17: launch(std::integral_constant<int, 17>{}); break;
        case 18: launch(std::integral_constant<int, 18>{}); break;
        case 21: launch(std::integral_constant<int, 21>{}); break;
        case 22: launch(std::integral_constant<int, 22>{}); break;
        case 23: launch(std::integral_constant<int, 23>{}); break;
        case 29: launch(std::integral_constant<int, 29>{}); break;
        default: break;
    }
}

void dequant_typed_f16(hipStream_t stream, uint32_t ggml_type, const void * w,
                       void * out_f16, size_t rows, size_t cols) {
    const size_t n = rows * cols;
    if (n == 0) return;
    auto * dst = static_cast<_Float16 *>(out_f16);
    if (ggml_type == 0) {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        hipLaunchKernelGGL(float_to_f16_kernel, dim3(blocks), dim3(256), 0, stream,
                           static_cast<const float *>(w), dst, n);
        return;
    }
    if (ggml_type == 8) {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        hipLaunchKernelGGL((dequant_q8_0_kernel<_Float16>), dim3(blocks), dim3(256), 0, stream,
                           static_cast<const kata::block_q8_0 *>(w), dst, n / 32);
        return;
    }
    if (ggml_type == 30) {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        hipLaunchKernelGGL((dequant_bf16_kernel<_Float16>), dim3(blocks), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(w), dst, n);
        return;
    }
    const size_t nb = n / kata::QK_K;
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((dequant_typed_kernel<T, _Float16>), dim3(static_cast<unsigned int>(nb)),
                           dim3(32), 0, stream, w, dst, nb);
    };
    switch (ggml_type) {
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 12: launch(std::integral_constant<int, 12>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 14: launch(std::integral_constant<int, 14>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case 17: launch(std::integral_constant<int, 17>{}); break;
        case 18: launch(std::integral_constant<int, 18>{}); break;
        case 21: launch(std::integral_constant<int, 21>{}); break;
        case 22: launch(std::integral_constant<int, 22>{}); break;
        case 23: launch(std::integral_constant<int, 23>{}); break;
        case 29: launch(std::integral_constant<int, 29>{}); break;
        default: break;
    }
}

void dequant_typed_f32(hipStream_t stream, uint32_t ggml_type, const void * w,
                       float * out_f32, size_t n) {
    if (n == 0) return;
    if (ggml_type == 8) {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        hipLaunchKernelGGL((dequant_q8_0_kernel<float>), dim3(blocks), dim3(256), 0, stream,
                           static_cast<const kata::block_q8_0 *>(w), out_f32, n / 32);
        return;
    }
    if (ggml_type == 30) {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        hipLaunchKernelGGL((dequant_bf16_kernel<float>), dim3(blocks), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(w), out_f32, n);
        return;
    }
    const size_t nb = n / kata::QK_K;
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((dequant_typed_kernel<T, float>), dim3(static_cast<unsigned int>(nb)),
                           dim3(32), 0, stream, w, out_f32, nb);
    };
    switch (ggml_type) {
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case 17: launch(std::integral_constant<int, 17>{}); break;
        case 18: launch(std::integral_constant<int, 18>{}); break;
        case 21: launch(std::integral_constant<int, 21>{}); break;
        case 22: launch(std::integral_constant<int, 22>{}); break;
        case 23: launch(std::integral_constant<int, 23>{}); break;
        case 29: launch(std::integral_constant<int, 29>{}); break;
        default: break;
    }
}

void gemm_typed_f32(hipStream_t stream, uint32_t ggml_type, const kata::GemmArgs & a) {
    if (a.m == 0 || a.rows == 0 || a.cols == 0) return;
    if (gemm_tiled_f32_pub(stream, ggml_type, a.m, a.rows, a.cols, a.out, a.w,
                           static_cast<const float *>(a.x))) return;
    if (ggml_type == 8) {
        const dim3 g8(static_cast<unsigned int>((a.rows + 7) / 8), static_cast<unsigned int>(a.m));
        hipLaunchKernelGGL(gemm_q8_0_f32_kernel, g8, dim3(256), 0, stream,
                           a.m, a.rows, a.cols / 32, a.out,
                           static_cast<const kata::block_q8_0 *>(a.w), static_cast<const float *>(a.x));
        return;
    }
    const dim3 grid(static_cast<unsigned int>(a.rows), static_cast<unsigned int>(a.m));
    if (ggml_type == 30) {
        hipLaunchKernelGGL(gemm_bf16_f32_kernel, grid, dim3(256), 0, stream,
                           a.m, a.rows, a.cols, a.out,
                           static_cast<const uint16_t *>(a.w), static_cast<const float *>(a.x));
        return;
    }
    const size_t nb = a.cols / kata::QK_K;
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((gemm_typed_f32_kernel<T>), grid, dim3(256), 0, stream,
                           a.m, a.rows, nb, a.out, a.w, static_cast<const float *>(a.x));
    };
    switch (ggml_type) {
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case 17: launch(std::integral_constant<int, 17>{}); break;
        case 18: launch(std::integral_constant<int, 18>{}); break;
        case 21: launch(std::integral_constant<int, 21>{}); break;
        case 22: launch(std::integral_constant<int, 22>{}); break;
        case 23: launch(std::integral_constant<int, 23>{}); break;
        case 29: launch(std::integral_constant<int, 29>{}); break;
        default: break;
    }
}

void moe_prefill_gemm_typed(hipStream_t stream, const kata::MoePrefillGemmArgs & a,
                            uint32_t w_type) {
    if (a.n_expert == 0 || a.max_cnt == 0 || a.rows == 0 || a.cols == 0) return;
    if (!a.x_is_f32) return; // typed fallback covers the f32-activation path only
    const size_t nb = a.cols / kata::QK_K;
    const dim3 grid(static_cast<unsigned int>(a.rows),
                    static_cast<unsigned int>(a.max_cnt),
                    static_cast<unsigned int>(a.n_expert));
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((moe_gemm_typed_impl<T>), grid, dim3(256), 0, stream,
                           static_cast<int>(a.max_cnt), a.n_expert, static_cast<int>(a.rows),
                           static_cast<int>(nb), a.out_all,
                           static_cast<const void * const *>(a.w_ptrs),
                           static_cast<const float *>(a.x_all),
                           static_cast<const uint32_t *>(a.d_tok),
                           static_cast<const uint32_t *>(a.d_offsets),
                           static_cast<const uint32_t *>(a.d_counts));
    };
    switch (w_type) {
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case 17: launch(std::integral_constant<int, 17>{}); break;
        case 18: launch(std::integral_constant<int, 18>{}); break;
        case 21: launch(std::integral_constant<int, 21>{}); break;
        case 22: launch(std::integral_constant<int, 22>{}); break;
        case 23: launch(std::integral_constant<int, 23>{}); break;
        case 29: launch(std::integral_constant<int, 29>{}); break;
        default: break;
    }
}

void moe_prefill_gate_up_silu_typed(hipStream_t stream, const kata::MoePrefillGateUpArgs & a,
                                    uint32_t w_type) {
    if (a.n_expert == 0 || a.max_cnt == 0 || a.rows == 0 || a.cols == 0) return;
    if (a.x_is_f16 || a.out_is_f16) return; // typed fallback covers f32 activations/outputs
    const size_t nb = a.cols / kata::QK_K;
    const dim3 grid(static_cast<unsigned int>(a.rows),
                    static_cast<unsigned int>(a.max_cnt),
                    static_cast<unsigned int>(a.n_expert));
    auto launch = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        hipLaunchKernelGGL((moe_gate_up_typed_impl<T>), grid, dim3(256), 0, stream,
                           static_cast<int>(a.max_cnt), a.n_expert, static_cast<int>(a.rows),
                           static_cast<int>(nb), static_cast<float *>(a.out_all),
                           static_cast<const void * const *>(a.gate_ptrs),
                           static_cast<const void * const *>(a.up_ptrs),
                           static_cast<const float *>(a.x_all),
                           static_cast<const uint32_t *>(a.d_tok),
                           static_cast<const uint32_t *>(a.d_offsets),
                           static_cast<const uint32_t *>(a.d_counts));
    };
    switch (w_type) {
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        case 17: launch(std::integral_constant<int, 17>{}); break;
        case 18: launch(std::integral_constant<int, 18>{}); break;
        case 21: launch(std::integral_constant<int, 21>{}); break;
        case 22: launch(std::integral_constant<int, 22>{}); break;
        case 23: launch(std::integral_constant<int, 23>{}); break;
        case 29: launch(std::integral_constant<int, 29>{}); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// Qwen3.5 / Gated DeltaNet kernels
// ---------------------------------------------------------------------------
namespace {

__global__ void split_q_gate_rows_kernel(const float * __restrict__ qg,
                                         float * __restrict__ q,
                                         float * __restrict__ gate,
                                         size_t m, size_t n_heads, size_t head_dim) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = m * n_heads * head_dim;
    if (idx >= total) return;
    const size_t d = idx % head_dim;
    const size_t vh = idx / head_dim;
    const size_t tok = vh / n_heads;
    const size_t h = vh % n_heads;
    const size_t src = (tok * n_heads + h) * (2 * head_dim) + d;
    q[idx] = qg[src];
    gate[idx] = qg[src + head_dim];
}

// qwen4exp concatenates Q+gate, K and V into one `gl.wqkv` row so a single GEMV
// produces all of attention's inputs, which is why the row carries a stride the
// pure Q+gate split above cannot know: [Q+gate 2*n_heads*hd | K n_kv*hd | V n_kv*hd].
// Q+gate stays head-interleaved (q[h*hd+d] then gate[h*hd+d]) and V follows the
// whole K section, so the K/V half of the grid indexes off the same row base.
__global__ void split_qgatekv_rows_kernel(const float * __restrict__ qgkv,
                                          float * __restrict__ q,
                                          float * __restrict__ gate,
                                          float * __restrict__ k,
                                          float * __restrict__ v,
                                          size_t m, size_t n_heads, size_t n_kv_heads,
                                          size_t head_dim) {
    const size_t h = blockIdx.x;
    const size_t tok = blockIdx.y;
    const size_t d = threadIdx.x;
    const size_t row_stride = 2 * n_heads * head_dim + 2 * n_kv_heads * head_dim;
    if (h < n_heads) {
        const float * src = qgkv + tok * row_stride + h * 2 * head_dim;
        q[(tok * n_heads + h) * head_dim + d] = src[d];
        gate[(tok * n_heads + h) * head_dim + d] = src[head_dim + d];
    } else {
        const size_t kvh = h - n_heads;
        const float * ksrc = qgkv + tok * row_stride + 2 * n_heads * head_dim + kvh * head_dim;
        k[(tok * n_kv_heads + kvh) * head_dim + d] = ksrc[d];
        v[(tok * n_kv_heads + kvh) * head_dim + d] = ksrc[n_kv_heads * head_dim + d];
    }
}

__global__ void rms_norm_heads_kernel(const float * __restrict__ x,
                                      const float * __restrict__ w,
                                      float * __restrict__ out,
                                      size_t n_vecs, size_t head_dim, float eps) {
    const size_t v = blockIdx.x;
    if (v >= n_vecs) return;
    const size_t tid = threadIdx.x;
    const float * xv = x + v * head_dim;
    float * ov = out + v * head_dim;
    float ss = 0.0f;
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        const float val = xv[i];
        ss += val * val;
    }
    __shared__ float sdata[256];
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] / static_cast<float>(head_dim) + eps);
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        ov[i] = xv[i] * inv * w[i];
    }
}

__global__ void rope_partial_neox_kernel(float * __restrict__ x,
                                         size_t m, size_t n_heads, size_t head_dim,
                                         size_t rotary_dim, size_t pos0,
                                         float theta_base, const size_t * __restrict__ d_pos) {
    const size_t half = rotary_dim >> 1;
    const size_t total = m * n_heads * half;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t i = idx % half;
    const size_t vh = idx / half;
    const size_t tok = vh / n_heads;
    const size_t h = vh % n_heads;
    const size_t p = d_pos ? (*d_pos + tok) : (pos0 + tok);
    const float freq = powf(theta_base, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
    const float ang = static_cast<float>(p) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    float * xh = x + (tok * n_heads + h) * head_dim;
    const float x0 = xh[i];
    const float x1 = xh[i + half];
    xh[i] = x0 * c - x1 * s;
    xh[i + half] = x0 * s + x1 * c;
}

__global__ void sigmoid_mul_kernel(float * __restrict__ out, const float * __restrict__ gate, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] *= 1.0f / (1.0f + expf(-g));
    }
}

__global__ void gdn_conv_silu_kernel(const float * __restrict__ qkv,
                                     float * __restrict__ conv_hist,
                                     const float * __restrict__ conv_w,
                                     float * __restrict__ qkv_out,
                                     size_t m, size_t conv_dim, size_t d_conv,
                                     size_t qkv_stride) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const size_t kw = d_conv + 1;
    const float * w = conv_w + c * kw;
    float h0 = conv_hist[0 * conv_dim + c];
    float h1 = (d_conv > 1) ? conv_hist[1 * conv_dim + c] : 0.0f;
    float h2 = (d_conv > 2) ? conv_hist[2 * conv_dim + c] : 0.0f;
    for (size_t tok = 0; tok < m; ++tok) {
        const float x = qkv[tok * qkv_stride + c];
        float sum = w[d_conv] * x;
        if (d_conv == 3) {
            sum += w[0] * h0 + w[1] * h1 + w[2] * h2;
            h0 = h1; h1 = h2; h2 = x;
        } else {
            sum += w[0] * h0 + w[1] * h1;
            h0 = h1; h1 = x;
        }
        qkv_out[tok * conv_dim + c] = sum / (1.0f + expf(-sum));
    }
    conv_hist[0 * conv_dim + c] = h0;
    if (d_conv > 1) conv_hist[1 * conv_dim + c] = h1;
    if (d_conv > 2) conv_hist[2 * conv_dim + c] = h2;
}

template <int TILE_M>
__global__ void gdn_conv_silu_tiled_kernel(const float * __restrict__ qkv,
                                           float * __restrict__ conv_hist,
                                           const float * __restrict__ conv_w,
                                           float * __restrict__ qkv_out,
                                           size_t m, size_t conv_dim, size_t d_conv,
                                           size_t qkv_stride) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const size_t start = static_cast<size_t>(blockIdx.y) * TILE_M;
    if (start >= m) return;
    const size_t end = (start + TILE_M < m) ? (start + TILE_M) : m;
    const size_t kw = d_conv + 1;
    const float * w = conv_w + c * kw;
    float h0, h1, h2;
    if (start == 0) {
        h0 = conv_hist[c];
        h1 = (d_conv > 1) ? conv_hist[conv_dim + c] : 0.0f;
        h2 = (d_conv > 2) ? conv_hist[2 * conv_dim + c] : 0.0f;
    } else if (d_conv == 3) {
        h0 = qkv[(start - 3) * qkv_stride + c];
        h1 = qkv[(start - 2) * qkv_stride + c];
        h2 = qkv[(start - 1) * qkv_stride + c];
    } else {
        h0 = qkv[(start - 2) * qkv_stride + c];
        h1 = qkv[(start - 1) * qkv_stride + c];
        h2 = 0.0f;
    }
    for (size_t tok = start; tok < end; ++tok) {
        const float x = qkv[tok * qkv_stride + c];
        float sum = w[d_conv] * x;
        if (d_conv == 3) {
            sum += w[0] * h0 + w[1] * h1 + w[2] * h2;
            h0 = h1; h1 = h2; h2 = x;
        } else {
            sum += w[0] * h0 + w[1] * h1;
            h0 = h1; h1 = x;
        }
        qkv_out[tok * conv_dim + c] = sum / (1.0f + expf(-sum));
    }
}

__global__ void gdn_conv_hist_update_kernel(const float * __restrict__ qkv,
                                            float * __restrict__ conv_hist,
                                            size_t m, size_t conv_dim, size_t d_conv,
                                            size_t qkv_stride) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    if (d_conv == 3) {
        if (m >= 3) {
            conv_hist[c] = qkv[(m - 3) * qkv_stride + c];
            conv_hist[conv_dim + c] = qkv[(m - 2) * qkv_stride + c];
            conv_hist[2 * conv_dim + c] = qkv[(m - 1) * qkv_stride + c];
        } else if (m == 2) {
            const float o2 = conv_hist[2 * conv_dim + c];
            conv_hist[c] = o2;
            conv_hist[conv_dim + c] = qkv[c];
            conv_hist[2 * conv_dim + c] = qkv[qkv_stride + c];
        } else if (m == 1) {
            const float o1 = conv_hist[conv_dim + c];
            const float o2 = conv_hist[2 * conv_dim + c];
            conv_hist[c] = o1;
            conv_hist[conv_dim + c] = o2;
            conv_hist[2 * conv_dim + c] = qkv[c];
        }
    } else {
        if (m >= 2) {
            conv_hist[c] = qkv[(m - 2) * qkv_stride + c];
            conv_hist[conv_dim + c] = qkv[(m - 1) * qkv_stride + c];
        } else if (m == 1) {
            const float o1 = conv_hist[conv_dim + c];
            conv_hist[c] = o1;
            conv_hist[conv_dim + c] = qkv[c];
        }
    }
}

__global__ void gdn_l2_norm_qk_kernel(float * __restrict__ qkv_conv,
                                      size_t m, size_t conv_dim,
                                      size_t n_k_heads, size_t head_dim, float eps) {
    const size_t v = blockIdx.x; // 0 .. m * 2 * n_k_heads - 1
    const size_t n_vecs = m * 2 * n_k_heads;
    if (v >= n_vecs) return;
    const size_t tok = v / (2 * n_k_heads);
    const size_t hk = v % (2 * n_k_heads);
    float * vec = qkv_conv + tok * conv_dim + hk * head_dim;
    const size_t tid = threadIdx.x;
    float ss = 0.0f;
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        const float val = vec[i];
        ss += val * val;
    }
    __shared__ float sdata[128];
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] + eps);
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        vec[i] *= inv;
    }
}

__global__ void gdn_delta_kernel(const float * __restrict__ qkv_conv,
                                 const float * __restrict__ alpha,
                                 const float * __restrict__ beta,
                                 const float * __restrict__ dt_bias,
                                 const float * __restrict__ ssm_a,
                                 float * __restrict__ state,
                                 float * __restrict__ out,
                                 size_t m, size_t n_k_heads, size_t n_v_heads,
                                 size_t head_dim, float q_scale, size_t ab_stride) {
    const size_t vh = blockIdx.x;
    const size_t j0 = static_cast<size_t>(blockIdx.y) * 8;
    if (vh >= n_v_heads || j0 >= head_dim) return;
    const size_t tid = threadIdx.x; // 0..127 (head_dim == 128)
    const size_t wave = tid >> 5;
    const size_t lane = tid & 31;

    const size_t key_dim = n_k_heads * head_dim;
    const size_t conv_dim = 2 * key_dim + n_v_heads * head_dim;
    const size_t kh = vh % n_k_heads;
    const size_t ab = ab_stride ? ab_stride : n_v_heads;

    float * s_head = state + vh * head_dim * head_dim;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = (tid < head_dim) ? s_head[(j0 + r) * head_dim + tid] : 0.0f;
    }

    const float dt_b = dt_bias[vh];
    const float a_val = ssm_a[vh];
    __shared__ float s_g[64], s_b[64];
    const bool cache_gb = (m <= 64);
    if (cache_gb) {
        if (tid == 0) {
            for (size_t tok = 0; tok < m; ++tok) {
                const float al = alpha[tok * ab + vh] + dt_b;
                const float sp = (al > 20.0f) ? al : log1pf(expf(al));
                s_g[tok] = expf(a_val * sp);
                s_b[tok] = 1.0f / (1.0f + expf(-beta[tok * ab + vh]));
            }
        }
        __syncthreads();
    }
    // Two 128-byte cross-wave staging buffers replace the old scalar red[4].
    // Both alternate by token parity: flush token-1's output after token's
    // red-ready barrier while writing token's red2 into the other buffer, so
    // one barrier per token suffices without readers/writers aliasing.
    __shared__ float red[2][8][4];
    __shared__ float red2[2][8][4];

    for (size_t tok = 0; tok < m; ++tok) {
        const int par = static_cast<int>(tok & 1u);
        const float * row = qkv_conv + tok * conv_dim;
        const float q_i = (tid < head_dim) ? (row[kh * head_dim + tid] * q_scale) : 0.0f;
        const float k_i = (tid < head_dim) ? row[key_dim + kh * head_dim + tid] : 0.0f;
        const float * v_row = row + 2 * key_dim + vh * head_dim;

        float g, b;
        if (cache_gb) {
            g = s_g[tok];
            b = s_b[tok];
        } else {
            const float al = alpha[tok * ab + vh] + dt_b;
            const float sp = (al > 20.0f) ? al : log1pf(expf(al));
            g = expf(a_val * sp);
            b = 1.0f / (1.0f + expf(-beta[tok * ab + vh]));
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] *= g;
            float vp = s[r] * k_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) vp += __shfl_xor_sync(0xffffffffull, vp, off, 32);
            if (lane == 0) red[par][r][wave] = vp;
        }
        __syncthreads();
        if (tok > 0 && tid < 8) {
            const int prev = par ^ 1;
            out[((tok - 1) * n_v_heads + vh) * head_dim + j0 + tid] =
                red2[prev][tid][0] + red2[prev][tid][1] + red2[prev][tid][2] + red2[prev][tid][3];
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v_pred = red[par][r][0] + red[par][r][1] + red[par][r][2] + red[par][r][3];
            const float delta = b * (v_row[j0 + r] - v_pred);
            s[r] += k_i * delta;
            float o_val = s[r] * q_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_val += __shfl_xor_sync(0xffffffffull, o_val, off, 32);
            if (lane == 0) red2[par][r][wave] = o_val;
        }
    }
    __syncthreads();
    if (m > 0 && tid < 8) {
        const int last = static_cast<int>((m - 1) & 1u);
        out[((m - 1) * n_v_heads + vh) * head_dim + j0 + tid] =
            red2[last][tid][0] + red2[last][tid][1] + red2[last][tid][2] + red2[last][tid][3];
    }

    if (tid < head_dim) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_head[(j0 + r) * head_dim + tid] = s[r];
        }
    }
}

__global__ void gdn_norm_gated_kernel(float * __restrict__ out,
                                      const float * __restrict__ z,
                                      const float * __restrict__ w,
                                      size_t n_vecs, size_t head_dim, float eps,
                                      bool sigmoid_z, size_t n_v_heads, size_t z_stride) {
    const size_t v = blockIdx.x;
    if (v >= n_vecs) return;
    const size_t tid = threadIdx.x;
    float * ov = out + v * head_dim;
    const float * zv = z + v * head_dim;
    if (z_stride) {
        const size_t tok = v / n_v_heads;
        const size_t vh = v - tok * n_v_heads;
        zv = z + tok * z_stride + vh * head_dim;
    }
    float ss = 0.0f;
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        const float val = ov[i];
        ss += val * val;
    }
    // Wave shuffle + 4 shared partials: 1 barrier instead of the 7 of the old
    // sdata[128] tree. Decode calls this 30x/token at m*n_v_heads = 32 blocks,
    // so the barrier count was the whole cost of the kernel.
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31);
    const int n_waves = static_cast<int>(blockDim.x >> 5);
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off, 32);
    __shared__ float wv[8];
    if (lane == 0) wv[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < n_waves; ++w) tot += wv[w];
    const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    for (size_t i = tid; i < head_dim; i += blockDim.x) {
        const float zv_i = zv[i];
        const float sig = 1.0f / (1.0f + expf(-zv_i));
        const float gate = sigmoid_z ? sig : (zv_i * sig);
        ov[i] = ov[i] * inv * w[i] * gate;
    }
}

__global__ void hc_silu_scale_kernel(float * __restrict__ lo, size_t n_lo, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_lo) {
        const float v = lo[i] * scale;
        lo[i] = v / (1.0f + expf(-v));
    }
}

__global__ void hc_gate_mix_kernel(const float * __restrict__ xn,
                                   const float * __restrict__ gate,
                                   float * __restrict__ out,
                                   size_t n_embd, size_t n_streams, float scale) {
    const size_t d = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float s = 0.0f;
    for (size_t h = 0; h < n_streams; ++h) {
        const size_t idx = h * n_embd + d;
        const float g = 1.0f / (1.0f + expf(-gate[idx]));
        s += xn[idx] * g;
    }
    out[d] = s * scale;
}

__global__ void hc_combine_kernel(float * __restrict__ hc_x,
                                  const float * __restrict__ block_out,
                                  const float * __restrict__ inject,
                                  size_t n_embd, size_t n_streams, float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_streams * n_embd) return;
    const size_t h = idx / n_embd;
    const size_t d = idx - h * n_embd;
    const float w = 2.0f / (1.0f + expf(-inject[h] * scale));
    hc_x[idx] += w * block_out[d];
}

__global__ void hc_combine_rms_kernel(float * __restrict__ hc_x,
                                      const float * __restrict__ block_out,
                                      const float * __restrict__ inject,
                                      const float * __restrict__ norm_w,
                                      float * __restrict__ xn,
                                      size_t n_embd, size_t n_streams,
                                      float scale, float eps) {
    const size_t h = blockIdx.x;
    if (h >= n_streams) return;
    const size_t tid = threadIdx.x;
    float * xr = hc_x + h * n_embd;
    float * xnr = xn + h * n_embd;
    const float * wr = norm_w ? norm_w + h * n_embd : nullptr;
    const float w = 2.0f / (1.0f + expf(-inject[h] * scale));
    const bool vec = (n_embd & 3u) == 0u;
    const size_t n4 = n_embd >> 2;
    float sum_sq = 0.0f;
    if (vec) {
        float4 * x4 = reinterpret_cast<float4 *>(xr);
        const float4 * b4 = reinterpret_cast<const float4 *>(block_out);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 old = x4[c];
            const float4 b = b4[c];
            float4 v;
            v.x = old.x + w * b.x;
            v.y = old.y + w * b.y;
            v.z = old.z + w * b.z;
            v.w = old.w + w * b.w;
            x4[c] = v;
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (size_t d = tid; d < n_embd; d += blockDim.x) {
            const float v = xr[d] + w * block_out[d];
            xr[d] = v;
            sum_sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
    __shared__ float sdata[8];
    const size_t wave = tid >> 5;
    if ((tid & 31) == 0) sdata[wave] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += sdata[i];
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(n_embd) + eps);
    if (vec) {
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        float4 * xn4 = reinterpret_cast<float4 *>(xnr);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 v = x4[c];
            float4 r;
            r.x = v.x * inv_rms;
            r.y = v.y * inv_rms;
            r.z = v.z * inv_rms;
            r.w = v.w * inv_rms;
            if (wr) {
                const size_t c0 = c * 4;
                r.x *= wr[c0];
                r.y *= wr[c0 + 1];
                r.z *= wr[c0 + 2];
                r.w *= wr[c0 + 3];
            }
            xn4[c] = r;
        }
    } else {
        for (size_t d = tid; d < n_embd; d += blockDim.x) {
            const float v = xr[d] * inv_rms;
            xnr[d] = wr ? (v * wr[d]) : v;
        }
    }
}

__global__ void add_sigmoid_scaled_kernel(float * __restrict__ dst,
                                          const float * __restrict__ src,
                                          const float * __restrict__ d_logit,
                                          size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = 1.0f / (1.0f + expf(-(*d_logit)));
        dst[i] += g * src[i];
    }
}

} // namespace

namespace {
// T2.3: chunked GDN prefill. Each chunk computes its *local* contribution
// S_local = Σ_i U_i k_i^T and cumulative log-decay g_total; a tiny sequential
// pass over chunk_states then applies S_start <- exp(g_total)·S_start + S_local
// so the expensive per-chunk work stays parallel while the inter-chunk
// recurrence is O(n_chunks · head_dim²) instead of O(m · head_dim²).
// T2.3: Chunked UT-transform GDN prefill (FLA / Yang et al. 2024).
// For a chunk of length cl <= CHUNK with incoming state S_in:
//   S_t = exp(g_t) S_{t-1} + b_t (v_t - exp(g_t) S_{t-1} k_t) k_t^T
// With cumulative log-decay G_r = sum_{i=0..r} g_i:
//   T_{r,c} = I + tril(b_r exp(G_r - G_c) (k_r . k_c), -1)  (note: + sign!)
//   A = T^{-1}  (unit lower triangular)
//   W = A * (b_r exp(G_r) k_r)         [cl x D]
//   U = A * (b_r v_r)                  [cl x D]
//   U_new = U - W * S_in^T             (where S_in is [D_v x D_k], row-major [v][k])
//   S_end = exp(G_{cl-1}) S_in + sum_{r=0..cl-1} U_new[r] (exp(G_{cl-1} - G_r) k_r)^T
// Note: each chunk's T^{-1}, W, U are completely independent of S_in; the
// inter-chunk recurrence only multiplies S_in by W (a [cl x D] GEMM) and
// updates S_end. Output is computed directly via intra-chunk attention + S_in * q.
template <bool ReuseEg>
__global__ void gdn_chunk_coeffs_kernel(const float * __restrict__ qkv_conv,
                                        const float * __restrict__ alpha,
                                        const float * __restrict__ beta,
                                        const float * __restrict__ dt_bias,
                                        const float * __restrict__ ssm_a,
                                        size_t m, size_t n_k_heads, size_t n_v_heads,
                                        size_t head_dim, size_t chunk, size_t n_chunks,
                                        size_t ab_stride,
                                        float * __restrict__ u_mat,
                                        float * __restrict__ w_mat,
                                        float * __restrict__ g_cum) {
    const size_t vh = blockIdx.x;
    const size_t ci = blockIdx.y;
    const size_t tid = threadIdx.x;
    if (vh >= n_v_heads || ci >= n_chunks) return;
    const size_t key_dim = n_k_heads * head_dim;
    const size_t conv_dim = 2 * key_dim + n_v_heads * head_dim;
    const size_t kh = vh % n_k_heads;
    const size_t tok0 = ci * chunk;
    const size_t cl = (tok0 + chunk <= m) ? chunk : (m - tok0);

    const float dt_b = dt_bias[vh];
    const float a_val = ssm_a[vh];
    const size_t ab = ab_stride ? ab_stride : n_v_heads;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    __shared__ float s_eg[16];
    __shared__ float s_T[16][16];
    __shared__ float s_A[16][16];

    if (tid < cl) {
        const size_t tok = tok0 + tid;
        const float al = alpha[tok * ab + vh] + dt_b;
        const float sp = (al > 20.0f) ? al : log1pf(expf(al));
        s_g[tid] = a_val * sp;
        s_b[tid] = 1.0f / (1.0f + expf(-beta[tok * ab + vh]));
    }
    __syncthreads();

    // Prefix sum of log-decay within chunk: G_r = sum_{i=0..r} g_i.
    if (tid == 0) {
        float acc = 0.0f;
        for (size_t i = 0; i < cl; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            g_cum[(vh * n_chunks + ci) * chunk + i] = acc;
        }
    }
    __syncthreads();
    if constexpr (ReuseEg) {
        if (tid < cl) s_eg[tid] = expf(s_g[tid]);
    }

    // Build T_{r,c} = b_r * exp(G_r - G_c) * (k_r . k_c) for r > c, I on diag.
    // Loop with stride blockDim.x so cl * cl up to 256 (CHUNK=16) is covered.
    for (size_t idx = tid; idx < cl * cl; idx += blockDim.x) {
        const size_t r = idx / cl;
        const size_t c = idx % cl;
        float val = (r == c) ? 1.0f : 0.0f;
        if (r > c) {
            const float * kr = qkv_conv + (tok0 + r) * conv_dim + key_dim + kh * head_dim;
            const float * kc = qkv_conv + (tok0 + c) * conv_dim + key_dim + kh * head_dim;
            float dot = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) dot += kr[d] * kc[d];
            val = s_b[r] * expf(s_g[r] - s_g[c]) * dot;
        }
        s_T[r][c] = val;
        s_A[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Forward-substitution inversion A = T^{-1} (cl <= 16).
    // Row r depends on rows c..r-1; parallelise over columns c < r.
    for (size_t r = 1; r < cl; ++r) {
        if (tid < r) {
            const size_t c = tid;
            float sum = 0.0f;
            for (size_t j = c; j < r; ++j) sum += s_T[r][j] * s_A[j][c];
            s_A[r][c] = -sum;
        }
        __syncthreads();
    }

    // U[r, d] = sum_{c<=r} A[r,c] * (b_c * v_c[d])
    // W[r, d] = sum_{c<=r} A[r,c] * (b_c * exp(G_c) * k_c[d])
    // Each thread tid == d handles all r = 0..cl-1 for column d (head_dim == 128).
    if (tid < head_dim) {
        const size_t d = tid;
        float bv[16];
        float bgek[16];
        for (size_t c = 0; c < cl; ++c) {
            const float * row = qkv_conv + (tok0 + c) * conv_dim;
            bv[c] = s_b[c] * row[2 * key_dim + vh * head_dim + d];
            if constexpr (ReuseEg) {
                bgek[c] = s_b[c] * s_eg[c] * row[key_dim + kh * head_dim + d];
            } else {
                bgek[c] = s_b[c] * expf(s_g[c]) * row[key_dim + kh * head_dim + d];
            }
        }
        for (size_t r = 0; r < cl; ++r) {
            float su = 0.0f, sw = 0.0f;
            for (size_t c = 0; c <= r; ++c) {
                const float a_rc = s_A[r][c];
                su += a_rc * bv[c];
                sw += a_rc * bgek[c];
            }
            u_mat[((vh * n_chunks + ci) * chunk + r) * head_dim + d] = su;
            w_mat[((vh * n_chunks + ci) * chunk + r) * head_dim + d] = sw;
        }
    }
}

// Intra-chunk causal matrix M[t,c] = exp(G_t-G_c)*(q_t . k_c)*q_scale,
// precomputed once per (v_head, chunk) instead of once per 32-row tile.
__global__ void gdn_chunk_qkt_kernel(const float * __restrict__ qkv_conv,
                                     const float * __restrict__ g_cum,
                                     float * __restrict__ qkt,
                                     size_t m, size_t n_k_heads, size_t n_v_heads,
                                     size_t head_dim, size_t chunk, size_t n_chunks,
                                     float q_scale) {
    const size_t vh = blockIdx.x;
    const size_t ci = blockIdx.y;
    if (vh >= n_v_heads || ci >= n_chunks) return;
    const size_t tok0 = ci * chunk;
    const size_t cl = (tok0 + chunk <= m) ? chunk : (m - tok0);
    const size_t tid = threadIdx.x;
    const size_t key_dim = n_k_heads * head_dim;
    const size_t conv_dim = 2 * key_dim + n_v_heads * head_dim;
    const size_t kh = vh % n_k_heads;
    __shared__ __align__(16) float sQ[8][132];
    __shared__ __align__(16) float sK[8][132];
    __shared__ float s_g[8];
    if (tid < 8)
        s_g[tid] = (tid < cl) ? g_cum[(vh * n_chunks + ci) * chunk + tid] : 0.0f;
    for (size_t idx = tid; idx < 8 * head_dim; idx += 128) {
        const size_t t = idx / head_dim;
        const size_t k = idx - t * head_dim;
        if (t < cl) {
            sQ[t][k] = qkv_conv[(tok0 + t) * conv_dim + kh * head_dim + k] * q_scale;
            sK[t][k] = qkv_conv[(tok0 + t) * conv_dim + key_dim + kh * head_dim + k];
        } else {
            sQ[t][k] = 0.0f;
            sK[t][k] = 0.0f;
        }
    }
    __syncthreads();
    float * row = qkt + (vh * n_chunks + ci) * chunk * chunk;
    for (size_t idx = tid; idx < chunk * chunk; idx += 128) {
        const size_t t = idx / chunk;
        const size_t c = idx - t * chunk;
        float val = 0.0f;
        if (t < cl && c <= t) {
            const float4 * qp = reinterpret_cast<const float4 *>(&sQ[t][0]);
            const float4 * kp = reinterpret_cast<const float4 *>(&sK[c][0]);
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float4 qv = qp[k];
                const float4 kv = kp[k];
                dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
            }
            val = expf(s_g[t] - s_g[c]) * dot;
        }
        row[idx] = val;
    }
}

// Inter-chunk recurrence + output per (v_head, 32-row value tile).
// Holds 32 rows of state S[j0..j0+31, 0..127] in registers across chunks; the
// shared intra-chunk M[t,c] and W/Q/K staging are recomputed per tile, so 32
// rows cut that duplicate work and barriers 4x vs the old 8-row tile.
template <int RT, int CH>
__global__ void gdn_chunk_recurrence_out32_kernel(const float * __restrict__ qkv_conv,
                                                const float * __restrict__ u_mat,
                                                const float * __restrict__ w_mat,
                                                const float * __restrict__ g_cum,
                                                const float * __restrict__ qkt,
                                                float * __restrict__ state,
                                                float * __restrict__ out,
                                                size_t m, size_t n_k_heads, size_t n_v_heads,
                                                size_t head_dim, size_t chunk, size_t n_chunks,
                                                float q_scale) {
    const size_t vh = blockIdx.x;
    const size_t j0 = static_cast<size_t>(blockIdx.y) * RT;
    if (vh >= n_v_heads || j0 >= head_dim) return;
    const size_t tid = threadIdx.x;  // 0..127 == k-dimension d
    const size_t wave = tid >> 5;
    const size_t lane = tid & 31;

    const size_t key_dim = n_k_heads * head_dim;
    const size_t conv_dim = 2 * key_dim + n_v_heads * head_dim;
    const size_t kh = vh % n_k_heads;

    float * s_head = state + vh * head_dim * head_dim;
    float s[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        s[r] = (tid < head_dim) ? s_head[(j0 + r) * head_dim + tid] : 0.0f;
    }

    __shared__ float s_unew[CH][RT];  // u_new[t][r] for the RT value rows of this block
    __shared__ float s_qkt[CH][CH];   // M[t, c] = exp(G_t - G_c) * (q_t . k_c) * q_scale (c <= t)
    __shared__ float s_sq[CH][RT];    // (S_in * q_t)[r] * exp(G_t) * q_scale
    // Row stride 132 floats keeps the 8/4/16 shared rows on distinct bank
    // groups (stride 128 put every row on bank 0: 8-way float4 conflicts).
    __shared__ __align__(16) float s_S[RT][132];
    __shared__ float s_eg[CH];    // exp(G_t), one per chunk token
    __shared__ float s_kd[CH];    // exp(G_total - G_t)
    __shared__ float s_egtot;     // exp(G_total)

    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const size_t tok0 = ci * chunk;
        const size_t cl = (tok0 + chunk <= m) ? chunk : (m - tok0);
        const float * grow = g_cum + (vh * n_chunks + ci) * chunk;
        const float g_total = (tid < cl) ? grow[cl - 1] : 0.0f;
        // Precompute the decays once per chunk instead of per thread per token:
        // step 4 alone used to execute 16 expf per thread per chunk.
        if (tid < cl) {
            const float gs = grow[tid];
            s_eg[tid] = expf(gs);
            s_kd[tid] = expf(g_total - gs);
        }
        if (tid == 0) s_egtot = expf(grow[cl - 1]);
        // Only the state tile lives in shared; W/q/k are read from global
        // (they are reused via L1) so shared use drops from ~50 KB to ~24 KB
        // and two blocks fit per CU.
        if (tid < head_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) s_S[r][tid] = s[r];
        }
        {
            const float * qrow = qkt + (vh * n_chunks + ci) * CH * CH;
            #pragma unroll
            for (int idx = tid; idx < CH * CH; idx += 128)
                s_qkt[idx / CH][idx % CH] = qrow[idx];
        }
        __syncthreads();

        // 1. u_new[t][r] = U[t][j0+r] - S_in[j0+r,:] . W[t,:]
        //    s_sq[t][r]  = exp(G_t) * S_in[j0+r,:] . (q_t * q_scale)
        // A warp covers RT/4 distinct rows (broadcast across 32/(RT/4) tokens).
        constexpr int RPW = RT / 4;
        constexpr int TSHIFT = (RT == 32) ? 3 : 2;
        constexpr int TSTEP = 32 / RPW;
        const size_t warp_id = tid >> 5;
        const size_t lane_id = tid & 31;
        const size_t rr = warp_id * RPW + (lane_id & (RPW - 1));
        const size_t tl = lane_id >> TSHIFT;
        #pragma unroll
        for (size_t tb = 0; tb < CH; tb += TSTEP) {
            const size_t tt = tb + tl;
            if (tt >= cl) continue;
            const float4 * sp = reinterpret_cast<const float4 *>(&s_S[rr][0]);
            const float4 * wp = reinterpret_cast<const float4 *>(
                &w_mat[((vh * n_chunks + ci) * chunk + tt) * head_dim]);
            const float4 * qp = reinterpret_cast<const float4 *>(
                &qkv_conv[(tok0 + tt) * conv_dim + kh * head_dim]);
            float dw = 0.0f, dq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float4 sv = sp[k];
                const float4 wv = wp[k];
                const float4 qv = qp[k];
                dw = fmaf(sv.x, wv.x, fmaf(sv.y, wv.y, fmaf(sv.z, wv.z, fmaf(sv.w, wv.w, dw))));
                dq = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, dq))));
            }
            const float u = u_mat[((vh * n_chunks + ci) * chunk + tt) * head_dim + j0 + rr];
            s_unew[tt][rr] = u - dw;
            s_sq[tt][rr] = s_eg[tt] * dq * q_scale;
        }
        __syncthreads();

        // 3. Emit outputs: out[tok0+t, vh, j0+r] = s_sq[t][r] + sum_{c<=t} M[t, c] * u_new[c][r].
        #pragma unroll
        for (size_t idx = tid; idx < CH * RT; idx += 128) {
            const size_t t = idx / RT;
            const size_t r = idx % RT;
            if (t >= cl) continue;
            float acc = s_sq[t][r];
            #pragma unroll
            for (size_t c = 0; c < CH; ++c) {
                if (c <= t) acc += s_qkt[t][c] * s_unew[c][r];
            }
            out[((tok0 + t) * n_v_heads + vh) * head_dim + j0 + r] = acc;
        }

        // 4. Advance register state: S_end = exp(G_{cl-1}) S_in + sum_t u_new[t] * (exp(G_{cl-1} - G_t) k_t)^T.
        const float eg_tot = s_egtot;
        #pragma unroll
        for (int r = 0; r < RT; ++r) s[r] *= eg_tot;
        #pragma unroll
        for (size_t t = 0; t < CH; ++t) {
            if (t >= cl) continue;
            const float kt = (tid < head_dim)
                ? (s_kd[t] * qkv_conv[(tok0 + t) * conv_dim + key_dim + kh * head_dim + tid])
                : 0.0f;
            #pragma unroll
            for (int r = 0; r < RT; ++r) s[r] += s_unew[t][r] * kt;
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            s_head[(j0 + r) * head_dim + tid] = s[r];
        }
    }
}

// Baseline 8-row tile kept for same-binary A/B against the 32-row kernel.
__global__ void gdn_chunk_recurrence_out_kernel(const float * __restrict__ qkv_conv,
                                                const float * __restrict__ u_mat,
                                                const float * __restrict__ w_mat,
                                                const float * __restrict__ g_cum,
                                                float * __restrict__ state,
                                                float * __restrict__ out,
                                                size_t m, size_t n_k_heads, size_t n_v_heads,
                                                size_t head_dim, size_t chunk, size_t n_chunks,
                                                float q_scale) {
    const size_t vh = blockIdx.x;
    const size_t j0 = static_cast<size_t>(blockIdx.y) * 8;
    if (vh >= n_v_heads || j0 >= head_dim) return;
    const size_t tid = threadIdx.x;  // 0..127 == k-dimension d
    const size_t key_dim = n_k_heads * head_dim;
    const size_t conv_dim = 2 * key_dim + n_v_heads * head_dim;
    const size_t kh = vh % n_k_heads;

    float * s_head = state + vh * head_dim * head_dim;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        s[r] = (tid < head_dim) ? s_head[(j0 + r) * head_dim + tid] : 0.0f;

    __shared__ __align__(16) float s_g[16];
    __shared__ float s_unew[16][8];
    __shared__ float s_qkt[16][16];
    __shared__ float s_sq[16][8];
    __shared__ __align__(16) float s_S[8][132];
    __shared__ __align__(16) float s_W[16][132];
    __shared__ __align__(16) float s_Q[16][132];
    __shared__ __align__(16) float s_K[16][132];
    __shared__ float s_eg[16];
    __shared__ float s_kd[16];
    __shared__ float s_egtot;

    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const size_t tok0 = ci * chunk;
        const size_t cl = (tok0 + chunk <= m) ? chunk : (m - tok0);
        if (tid < cl) s_g[tid] = g_cum[(vh * n_chunks + ci) * chunk + tid];
        __syncthreads();
        const float g_total = s_g[cl - 1];
        if (tid < cl) {
            s_eg[tid] = expf(s_g[tid]);
            s_kd[tid] = expf(g_total - s_g[tid]);
        }
        if (tid == 0) s_egtot = expf(g_total);
        if (tid < head_dim) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) s_S[r][tid] = s[r];
        }
        for (size_t t = 0; t < cl; ++t) {
            const size_t base = (vh * n_chunks + ci) * chunk + t;
            if (tid < head_dim) {
                s_W[t][tid] = w_mat[base * head_dim + tid];
                s_Q[t][tid] = qkv_conv[(tok0 + t) * conv_dim + kh * head_dim + tid] * q_scale;
                s_K[t][tid] = qkv_conv[(tok0 + t) * conv_dim + key_dim + kh * head_dim + tid];
            }
        }
        __syncthreads();

        const size_t rr = tid & 7;
        const size_t tt = tid >> 3;
        if (tt < cl) {
            const float4 * sp = reinterpret_cast<const float4 *>(&s_S[rr][0]);
            const float4 * wp = reinterpret_cast<const float4 *>(&s_W[tt][0]);
            const float4 * qp = reinterpret_cast<const float4 *>(&s_Q[tt][0]);
            float dw = 0.0f, dq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float4 sv = sp[k];
                const float4 wv = wp[k];
                const float4 qv = qp[k];
                dw = fmaf(sv.x, wv.x, fmaf(sv.y, wv.y, fmaf(sv.z, wv.z, fmaf(sv.w, wv.w, dw))));
                dq = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, dq))));
            }
            const float u = u_mat[((vh * n_chunks + ci) * chunk + tt) * head_dim + j0 + rr];
            s_unew[tt][rr] = u - dw;
            s_sq[tt][rr] = s_eg[tt] * dq;
        }
        for (size_t idx = tid; idx < cl * cl; idx += blockDim.x) {
            const size_t t = idx / cl;
            const size_t c = idx % cl;
            float val = 0.0f;
            if (c <= t) {
                const float4 * qp = reinterpret_cast<const float4 *>(&s_Q[t][0]);
                const float4 * kp = reinterpret_cast<const float4 *>(&s_K[c][0]);
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const float4 qv = qp[k];
                    const float4 kv = kp[k];
                    dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
                }
                val = expf(s_g[t] - s_g[c]) * dot;
            }
            s_qkt[t][c] = val;
        }
        __syncthreads();

        if (tid < cl * 8) {
            const size_t t = tid >> 3;
            const size_t r = tid & 7;
            float acc = s_sq[t][r];
            for (size_t c = 0; c <= t; ++c) acc += s_qkt[t][c] * s_unew[c][r];
            out[((tok0 + t) * n_v_heads + vh) * head_dim + j0 + r] = acc;
        }

        const float eg_tot = s_egtot;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= eg_tot;
        for (size_t t = 0; t < cl; ++t) {
            const float kt = (tid < head_dim) ? (s_kd[t] * s_K[t][tid]) : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s[r] += s_unew[t][r] * kt;
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_head[(j0 + r) * head_dim + tid] = s[r];
    }
}
#include "gdn_wmma_g11.inc"
} // namespace

void split_q_gate_rows(hipStream_t stream, const float * qg, float * q, float * gate,
                       size_t m, size_t n_heads, size_t head_dim) {
    const size_t total = m * n_heads * head_dim;
    if (total == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(split_q_gate_rows_kernel, dim3(blocks), dim3(threads), 0, stream,
                       qg, q, gate, m, n_heads, head_dim);
}

void split_qgatekv_rows(hipStream_t stream, const float * qgkv, float * q, float * gate,
                        float * k, float * v, size_t m, size_t n_heads, size_t n_kv_heads,
                        size_t head_dim) {
    if (m == 0 || n_heads + n_kv_heads == 0 || head_dim == 0) return;
    const dim3 grid(static_cast<unsigned int>(n_heads + n_kv_heads), static_cast<unsigned int>(m));
    hipLaunchKernelGGL(split_qgatekv_rows_kernel, grid, dim3(static_cast<unsigned int>(head_dim)),
                       0, stream, qgkv, q, gate, k, v, m, n_heads, n_kv_heads, head_dim);
}

void rms_norm_heads(hipStream_t stream, const float * x, const float * w, float * out,
                    size_t n_vecs, size_t head_dim, float eps) {
    if (n_vecs == 0 || head_dim == 0) return;
    hipLaunchKernelGGL(rms_norm_heads_kernel, dim3(static_cast<unsigned int>(n_vecs)),
                       dim3(256), 0, stream, x, w, out, n_vecs, head_dim, eps);
}

void rope_partial_neox(hipStream_t stream, float * x, size_t m, size_t n_heads, size_t head_dim,
                       size_t rotary_dim, size_t pos0, float theta_base, const size_t * d_pos) {
    const size_t total = m * n_heads * (rotary_dim >> 1);
    if (total == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(rope_partial_neox_kernel, dim3(blocks), dim3(threads), 0, stream,
                       x, m, n_heads, head_dim, rotary_dim, pos0, theta_base, d_pos);
}

void sigmoid_mul(hipStream_t stream, float * out, const float * gate, size_t n) {
    if (n == 0) return;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    hipLaunchKernelGGL(sigmoid_mul_kernel, dim3(blocks), dim3(threads), 0, stream, out, gate, n);
}

void gdn_conv_silu(hipStream_t stream, const float * qkv, float * conv_hist, const float * conv_w,
                   float * qkv_out, size_t m, size_t conv_dim, size_t d_conv,
                   size_t qkv_stride) {
    if (m == 0 || conv_dim == 0) return;
    const size_t stride = qkv_stride ? qkv_stride : conv_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((conv_dim + threads - 1) / threads);
    if (qkv != qkv_out && m > 1 && (d_conv == 2 || d_conv == 3)) {
        constexpr size_t TILE_M = 128;
        const unsigned int tiles = static_cast<unsigned int>((m + TILE_M - 1) / TILE_M);
        hipLaunchKernelGGL((gdn_conv_silu_tiled_kernel<TILE_M>), dim3(blocks, tiles), dim3(threads),
                           0, stream, qkv, conv_hist, conv_w, qkv_out, m, conv_dim, d_conv,
                           stride);
        hipLaunchKernelGGL(gdn_conv_hist_update_kernel, dim3(blocks), dim3(threads), 0, stream,
                           qkv, conv_hist, m, conv_dim, d_conv, stride);
        return;
    }
    hipLaunchKernelGGL(gdn_conv_silu_kernel, dim3(blocks), dim3(threads), 0, stream,
                       qkv, conv_hist, conv_w, qkv_out, m, conv_dim, d_conv, stride);
}

void gdn_delta(hipStream_t stream, const float * qkv_conv, const float * alpha, const float * beta,
               const float * dt_bias, const float * ssm_a, const float * z,
               const float * ssm_norm, float * state, float * out,
               size_t m, size_t n_k_heads, size_t n_v_heads, size_t head_dim, float eps,
               bool sigmoid_z, size_t tile_rows, bool reuse_eg, size_t z_stride,
               size_t ab_stride, bool use_gdn_wmma) {
    if (m == 0 || n_v_heads == 0 || head_dim == 0) return;
    const size_t ab = ab_stride ? ab_stride : n_v_heads;
    const size_t zs = z_stride ? z_stride : n_v_heads * head_dim;
    const size_t conv_dim = 2 * n_k_heads * head_dim + n_v_heads * head_dim;
    hipLaunchKernelGGL(gdn_l2_norm_qk_kernel,
                       dim3(static_cast<unsigned int>(m * 2 * n_k_heads)),
                       dim3(128), 0, stream,
                       const_cast<float *>(qkv_conv), m, conv_dim, n_k_heads, head_dim, eps);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(n_v_heads),
                    static_cast<unsigned int>((head_dim + 7) / 8));
    const dim3 grid_chunk(static_cast<unsigned int>(n_v_heads),
                          static_cast<unsigned int>((head_dim + 31) / 32));

    // T2.3: chunked UT-transform path cuts barriers ~8x and holds state in
    // registers across chunks. Decode (m==1) and short prompts stay serial.
    // ponytail: per-call hipMalloc scratch; reuse a persistent slab if prefill
    // call count ever shows allocator overhead.
    constexpr size_t CHUNK = 8;
    const bool use_chunked = (m >= 64 && head_dim == 128);
    if (use_gdn_wmma && use_chunked && n_k_heads == GW_HK && n_v_heads == GW_HV &&
        ssm_norm && sigmoid_z) {
        const size_t nch = (m + GW_CK - 1) / GW_CK;
        const size_t ab_floats = m * n_v_heads;
        const size_t tp_bytes = nch * GW_HV * 4 * GW_CK * GW_CK * sizeof(_Float16);
        const size_t need = ab_floats * 2 * sizeof(float) + tp_bytes;
        // shortcut: process-global slab assumes one Backend stream.
        static unsigned char * gw_buf = nullptr;
        static size_t gw_cap = 0;
        if (need > gw_cap) {
            if (gw_buf) {
                (void)hipStreamSynchronize(stream);
                (void)hipFree(gw_buf);
            }
            gw_buf = nullptr;
            gw_cap = 0;
            if (hipMalloc(&gw_buf, need) == hipSuccess) gw_cap = need;
        }
        if (gw_buf) {
            float * gate = reinterpret_cast<float *>(gw_buf);
            float * betao = gate + ab_floats;
            _Float16 * tp = reinterpret_cast<_Float16 *>(betao + ab_floats);
            hipLaunchKernelGGL(gdn_gw_ab_kernel,
                               dim3(static_cast<unsigned int>((ab_floats + 255) / 256)),
                               dim3(256), 0, stream, alpha, beta, dt_bias, ssm_a, gate,
                               betao, m, n_v_heads, ab);
            hipLaunchKernelGGL(gdn_wmma_prep_kernel,
                               dim3(static_cast<unsigned int>(n_k_heads),
                                    static_cast<unsigned int>(nch)),
                               dim3(32 * GW_VPK), 0, stream, qkv_conv, gate, betao, tp,
                               static_cast<int64_t>(m));
            hipLaunchKernelGGL(gdn_wmma_scan_kernel,
                               dim3(static_cast<unsigned int>(n_v_heads)),
                               dim3(GW_NW * 32), 0, stream, state, qkv_conv, gate, betao,
                               z, ssm_norm, reinterpret_cast<const unsigned *>(tp), eps, out,
                               static_cast<int64_t>(m), static_cast<int64_t>(zs));
            return;
        }
    }
    if (use_chunked) {
        const size_t n_chunks = (m + CHUNK - 1) / CHUNK;
        const size_t uw_bytes = n_v_heads * n_chunks * CHUNK * head_dim * sizeof(float);
        const size_t g_bytes = n_v_heads * n_chunks * CHUNK * sizeof(float);
        const size_t qkt_bytes = n_v_heads * n_chunks * CHUNK * CHUNK * sizeof(float);
        const size_t total = 2 * uw_bytes + g_bytes + qkt_bytes;
        // Persistent scratch: hipMalloc+hipStreamSynchronize+hipFree per layer
        // serialised every GDN layer on WDDM (measured 3.2 ms/layer at ubatch 64).
        // shortcut: process-global slab assumes one Backend stream; move to
        // per-stream state if concurrent multi-stream replicas are added.
        static float * gdn_scratch = nullptr;
        static size_t gdn_scratch_cap = 0;
        if (total > gdn_scratch_cap) {
            if (gdn_scratch) {
                (void)hipStreamSynchronize(stream);
                (void)hipFree(gdn_scratch);
            }
            gdn_scratch = nullptr;
            gdn_scratch_cap = 0;
            if (hipMalloc(&gdn_scratch, total) != hipSuccess) {
                gdn_scratch = nullptr;
                gdn_scratch_cap = 0;
            } else {
                gdn_scratch_cap = total;
            }
        }
        float * scratch = gdn_scratch;
        if (scratch) {
            float * u_mat = scratch;
            float * w_mat = u_mat + uw_bytes / sizeof(float);
            float * g_cum = w_mat + uw_bytes / sizeof(float);
            float * qkt = g_cum + g_bytes / sizeof(float);

            if (reuse_eg) {
                hipLaunchKernelGGL((gdn_chunk_coeffs_kernel<true>),
                                   dim3(static_cast<unsigned int>(n_v_heads),
                                        static_cast<unsigned int>(n_chunks)),
                                   dim3(128), 0, stream,
                                   qkv_conv, alpha, beta, dt_bias, ssm_a,
                                   m, n_k_heads, n_v_heads, head_dim, CHUNK, n_chunks,
                                   ab, u_mat, w_mat, g_cum);
            } else {
                hipLaunchKernelGGL((gdn_chunk_coeffs_kernel<false>),
                                   dim3(static_cast<unsigned int>(n_v_heads),
                                        static_cast<unsigned int>(n_chunks)),
                                   dim3(128), 0, stream,
                                   qkv_conv, alpha, beta, dt_bias, ssm_a,
                                   m, n_k_heads, n_v_heads, head_dim, CHUNK, n_chunks,
                                   ab, u_mat, w_mat, g_cum);
            }
            if (tile_rows == 32 || tile_rows == 16) {
                hipLaunchKernelGGL(gdn_chunk_qkt_kernel,
                                   dim3(static_cast<unsigned int>(n_v_heads),
                                        static_cast<unsigned int>(n_chunks)),
                                   dim3(128), 0, stream,
                                   qkv_conv, g_cum, qkt,
                                   m, n_k_heads, n_v_heads, head_dim, CHUNK, n_chunks,
                                   q_scale);
                if (tile_rows == 32) {
                    hipLaunchKernelGGL((gdn_chunk_recurrence_out32_kernel<32, 8>),
                                       grid_chunk, dim3(128), 0, stream,
                                       qkv_conv, u_mat, w_mat, g_cum, qkt, state, out,
                                       m, n_k_heads, n_v_heads, head_dim, CHUNK, n_chunks,
                                       q_scale);
                } else {
                    hipLaunchKernelGGL((gdn_chunk_recurrence_out32_kernel<16, 8>),
                                       dim3(static_cast<unsigned int>(n_v_heads),
                                            static_cast<unsigned int>((head_dim + 15) / 16)),
                                       dim3(128), 0, stream,
                                       qkv_conv, u_mat, w_mat, g_cum, qkt, state, out,
                                       m, n_k_heads, n_v_heads, head_dim, CHUNK, n_chunks,
                                       q_scale);
                }
            } else {
                hipLaunchKernelGGL(gdn_chunk_recurrence_out_kernel,
                                   grid, dim3(128), 0, stream,
                                   qkv_conv, u_mat, w_mat, g_cum, state, out,
                                   m, n_k_heads, n_v_heads, head_dim, CHUNK, n_chunks,
                                   q_scale);
            }
        } else {
            hipLaunchKernelGGL(gdn_delta_kernel, grid, dim3(128), 0, stream,
                               qkv_conv, alpha, beta, dt_bias, ssm_a, state, out,
                               m, n_k_heads, n_v_heads, head_dim, q_scale, ab);
        }
    } else {
        hipLaunchKernelGGL(gdn_delta_kernel, grid, dim3(128), 0, stream,
                           qkv_conv, alpha, beta, dt_bias, ssm_a, state, out,
                           m, n_k_heads, n_v_heads, head_dim, q_scale, ab);
    }
    hipLaunchKernelGGL(gdn_norm_gated_kernel,
                       dim3(static_cast<unsigned int>(m * n_v_heads)),
                       dim3(128), 0, stream,
                       out, z, ssm_norm, m * n_v_heads, head_dim, eps, sigmoid_z,
                       n_v_heads, zs);
}

void hc_silu_scale(hipStream_t stream, float * lo, size_t n_lo, float scale) {
    if (n_lo == 0) return;
    hipLaunchKernelGGL(hc_silu_scale_kernel, dim3(static_cast<unsigned int>((n_lo + 255) / 256)),
                       dim3(256), 0, stream, lo, n_lo, scale);
}

void hc_gate_mix(hipStream_t stream, const float * xn, const float * gate,
                 float * out, size_t n_embd, size_t n_streams, float scale) {
    if (n_embd == 0) return;
    hipLaunchKernelGGL(hc_gate_mix_kernel, dim3(static_cast<unsigned int>((n_embd + 255) / 256)),
                       dim3(256), 0, stream, xn, gate, out, n_embd, n_streams, scale);
}

void hc_combine(hipStream_t stream, float * hc_x, const float * block_out,
                const float * inject, size_t n_embd, size_t n_streams, float scale) {
    const size_t tot = n_streams * n_embd;
    if (tot == 0) return;
    hipLaunchKernelGGL(hc_combine_kernel, dim3(static_cast<unsigned int>((tot + 255) / 256)),
                       dim3(256), 0, stream, hc_x, block_out, inject, n_embd, n_streams, scale);
}

void hc_combine_rms(hipStream_t stream, float * hc_x, const float * block_out,
                    const float * inject, const float * norm_w, float * xn,
                    size_t n_embd, size_t n_streams, float scale, float eps) {
    if (n_embd == 0 || n_streams == 0) return;
    hipLaunchKernelGGL(hc_combine_rms_kernel, dim3(static_cast<unsigned int>(n_streams)),
                       dim3(256), 0, stream, hc_x, block_out, inject, norm_w, xn,
                       n_embd, n_streams, scale, eps);
}

void add_sigmoid_scaled(hipStream_t stream, float * dst, const float * src,
                        const float * d_logit, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(add_sigmoid_scaled_kernel, dim3(static_cast<unsigned int>((n + 255) / 256)),
                       dim3(256), 0, stream, dst, src, d_logit, n);
}

// ---------------------------------------------------------------------------
// Fused decode epilogues: each removes one (or more) launch + activation
// round-trip per layer per token. Launch overhead on WDDM is 5-7 ms/token at
// ~1120 launches, so every fused launch pays for itself immediately.
// ---------------------------------------------------------------------------

namespace {

// hc_down Q8_0 GEMV with silu(out*scale) epilogue on rows [0, n_silu). Same
// rows1 layout and lane mapping as gemv_q8_0_f32_rows1_kernel (wave*8 +
// lane>>2 block stride), so per-row summation order is identical and parity
// against gemv_q8_0_f32_ref is bit-level; inject rows pass through unscaled.
__global__ void hc_down_silu_q8_0_kernel(size_t n_silu, size_t nb,
                                         float * __restrict__ out,
                                         const kata::block_q8_0 * __restrict__ w,
                                         const float * __restrict__ x, float scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_waves = static_cast<int>(blockDim.x >> 5);
    const size_t row = blockIdx.x;
    const kata::block_q8_0 * wr = w + row * nb;
    const int blk_off = wave * 8 + (lane >> 2);
    const int sub = (lane & 3) * 8;
    const size_t stride = static_cast<size_t>(n_waves) * 8;
    float acc = 0.0f;
    for (size_t b = blk_off; b < nb; b += stride) {
        const kata::block_q8_0 & blk = wr[b];
        acc += f16_dev(blk.d) * q8_dot8(blk.qs + sub, x + b * 32 + sub);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < n_waves; ++i) tot += ws[i];
        if (row < n_silu) {
            const float v = tot * scale;
            tot = v / (1.0f + expf(-v));
        }
        out[row] = tot;
    }
}

// hc_up Q8_0 GEMV + sigmoid gate mix: one wave32 per output d covers all
// n_streams rows (h*n_embd+d). For nb == 8 each lane's float4 pair of lo is
// loaded ONCE outside the stream loop and reused across streams — the lo read
// traffic drops n_streams-fold. lane*8 == (lane>>2)*32 + (lane&3)*8 exactly
// when only one block iteration runs, which is what nb == 8 guarantees.
__global__ void hc_up_gate_mix_q8_0_kernel(size_t n_embd, size_t n_streams, size_t nb,
                                           float * __restrict__ out,
                                           const kata::block_q8_0 * __restrict__ w,
                                           const float * __restrict__ lo,
                                           const float * __restrict__ xn, float scale) {
    const int lane = threadIdx.x & 31;
    const size_t d = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (d >= n_embd) return;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    const bool nb8 = (nb == 8);
    float4 x0, x1;
    if (nb8) {
        const float * xp = lo + lane * 8;
        x0 = *reinterpret_cast<const float4 *>(xp);
        x1 = *reinterpret_cast<const float4 *>(xp + 4);
    }
    float sum = 0.0f;
    for (size_t h = 0; h < n_streams; ++h) {
        const kata::block_q8_0 * wr = w + (h * n_embd + d) * nb;
        float acc = 0.0f;
        if (nb8) {
            uint32_t q0, q1;
            __builtin_memcpy(&q0, wr[blk_off].qs + sub, 4);
            __builtin_memcpy(&q1, wr[blk_off].qs + sub + 4, 4);
            acc = f16_dev(wr[blk_off].d) * q8_dot8_x(q0, q1, x0, x1);
        } else {
            for (size_t b = blk_off; b < nb; b += 8) {
                const kata::block_q8_0 & blk = wr[b];
                acc += f16_dev(blk.d) * q8_dot8(blk.qs + sub, lo + b * 32 + sub);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
        if (lane == 0) {
            const float g = xn[h * n_embd + d];
            sum += g * (1.0f / (1.0f + expf(-acc)));
        }
    }
    if (lane == 0) out[d] = sum * scale;
}

// Decode GDN conv + SiLU + QK L2 norm in one kernel: one block per head,
// head h owns channels [h*head_dim, (h+1)*head_dim) of the packed
// [2*n_k_heads q/k heads | n_v_heads v heads] row, which is exactly the order
// gdn_l2_norm_qk_kernel normalises — so a Q/K block can L2-normalise its own
// SiLU outputs in registers (wave shuffle + 4 shared partials, 1 barrier
// instead of 7). 2*n_k_heads + n_v_heads blocks replace two launches.
__global__ void gdn_conv_silu_l2_kernel(const float * __restrict__ qkv,
                                        float * __restrict__ conv_hist,
                                        const float * __restrict__ conv_w,
                                        float * __restrict__ qkv_out,
                                        size_t n_k_heads, size_t n_v_heads,
                                        size_t head_dim, size_t d_conv, float eps) {
    const size_t h = blockIdx.x;
    const size_t n_heads = 2 * n_k_heads + n_v_heads;
    if (h >= n_heads) return;
    const size_t tid = threadIdx.x;
    if (tid >= head_dim) return;
    const size_t conv_dim = n_heads * head_dim;
    const size_t c = h * head_dim + tid;
    const float * w = conv_w + c * (d_conv + 1);
    float h0 = conv_hist[c];
    float h1 = (d_conv > 1) ? conv_hist[conv_dim + c] : 0.0f;
    float h2 = (d_conv > 2) ? conv_hist[2 * conv_dim + c] : 0.0f;
    const float x = qkv[c];
    float sum = w[d_conv] * x;
    if (d_conv == 3) {
        sum += w[0] * h0 + w[1] * h1 + w[2] * h2;
        h0 = h1; h1 = h2; h2 = x;
    } else {
        sum += w[0] * h0 + w[1] * h1;
        h0 = h1; h1 = x;
    }
    conv_hist[c] = h0;
    if (d_conv > 1) conv_hist[conv_dim + c] = h1;
    if (d_conv > 2) conv_hist[2 * conv_dim + c] = h2;
    float val = sum / (1.0f + expf(-sum));
    if (h >= 2 * n_k_heads) {
        qkv_out[c] = val;   // V head: no L2 norm
        return;
    }
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31);
    const int n_waves = static_cast<int>((blockDim.x + 31) >> 5);
    float ss = val * val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off, 32);
    __shared__ float wv[32];
    if (lane == 0) wv[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < n_waves; ++w) tot += wv[w];
    const float inv = rsqrtf(tot + eps);
    qkv_out[c] = val * inv;
}

__global__ void gdn_conv_silu_l2_multi_kernel(const float * __restrict__ qkv,
                                              size_t qkv_stride,
                                              float * __restrict__ conv_hist,
                                              const float * __restrict__ conv_w,
                                              float * __restrict__ qkv_out,
                                              size_t tokens, size_t n_k_heads,
                                              size_t n_v_heads, size_t head_dim,
                                              size_t d_conv, float eps) {
    const size_t h = blockIdx.x;
    const size_t n_heads = 2 * n_k_heads + n_v_heads;
    if (h >= n_heads) return;
    const size_t tid = threadIdx.x;
    if (tid >= head_dim) return;
    const size_t conv_dim = n_heads * head_dim;
    const size_t c = h * head_dim + tid;
    const float * w = conv_w + c * (d_conv + 1);
    float h0 = conv_hist[c];
    float h1 = (d_conv > 1) ? conv_hist[conv_dim + c] : 0.0f;
    float h2 = (d_conv > 2) ? conv_hist[2 * conv_dim + c] : 0.0f;
    if (h >= 2 * n_k_heads) {
        for (size_t tok = 0; tok < tokens; ++tok) {
            const float x = qkv[tok * qkv_stride + c];
            float sum = w[d_conv] * x;
            if (d_conv == 3) {
                sum += w[0] * h0 + w[1] * h1 + w[2] * h2;
                h0 = h1; h1 = h2; h2 = x;
            } else {
                sum += w[0] * h0 + w[1] * h1;
                h0 = h1; h1 = x;
            }
            qkv_out[tok * conv_dim + c] = sum / (1.0f + expf(-sum));
        }
        conv_hist[c] = h0;
        if (d_conv > 1) conv_hist[conv_dim + c] = h1;
        if (d_conv > 2) conv_hist[2 * conv_dim + c] = h2;
        return;
    }
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31);
    const int n_waves = static_cast<int>((blockDim.x + 31) >> 5);
    __shared__ float wv[32];
    for (size_t tok = 0; tok < tokens; ++tok) {
        const float x = qkv[tok * qkv_stride + c];
        float sum = w[d_conv] * x;
        if (d_conv == 3) {
            sum += w[0] * h0 + w[1] * h1 + w[2] * h2;
            h0 = h1; h1 = h2; h2 = x;
        } else {
            sum += w[0] * h0 + w[1] * h1;
            h0 = h1; h1 = x;
        }
        const float val = sum / (1.0f + expf(-sum));
        float ss = val * val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off, 32);
        if (lane == 0) wv[wave] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int ww = 0; ww < n_waves; ++ww) tot += wv[ww];
        const float inv = rsqrtf(tot + eps);
        qkv_out[tok * conv_dim + c] = val * inv;
    }
    conv_hist[c] = h0;
    if (d_conv > 1) conv_hist[conv_dim + c] = h1;
    if (d_conv > 2) conv_hist[2 * conv_dim + c] = h2;
}

// shexp down Q8_0 GEMV + sigmoid(*d_logit) + residual add: the 2-rows-per-wave
// layout of gemv_q8_0_f32_kernel (shared x float4 pair per two rows) with the
// epilogue fused into dst, eliminating the gpu_shexp_out write+read and the
// add_sigmoid_scaled launch.
__global__ void shexp_down_add_q8_0_kernel(size_t rows, size_t nb,
                                           float * __restrict__ dst,
                                           const kata::block_q8_0 * __restrict__ w,
                                           const float * __restrict__ x,
                                           const float * __restrict__ d_logit) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * 8 + wave * 2;
    if (row0 >= rows) return;
    const bool two = row0 + 1 < rows;
    const kata::block_q8_0 * wr0 = w + row0 * nb;
    const kata::block_q8_0 * wr1 = wr0 + nb;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (size_t b = blk_off; b < nb; b += 8) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + b * 32 + sub);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + b * 32 + sub + 4);
        uint32_t q00, q01, q10, q11;
        __builtin_memcpy(&q00, wr0[b].qs + sub, 4);
        __builtin_memcpy(&q01, wr0[b].qs + sub + 4, 4);
        acc0 += f16_dev(wr0[b].d) * q8_dot8_x(q00, q01, x0, x1);
        if (two) {
            __builtin_memcpy(&q10, wr1[b].qs + sub, 4);
            __builtin_memcpy(&q11, wr1[b].qs + sub + 4, 4);
            acc1 += f16_dev(wr1[b].d) * q8_dot8_x(q10, q11, x0, x1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffull, acc0, off, 32);
        acc1 += __shfl_xor_sync(0xffffffffull, acc1, off, 32);
    }
    const float g = 1.0f / (1.0f + expf(-(*d_logit)));
    if (lane == 0) dst[row0] += g * acc0;
    if (two && lane == 0) dst[row0 + 1] += g * acc1;
}

// Q8_0 shexp gate/up paired GEMV with SiLU(gate)*up epilogue. Same lane
// mapping and reduction order as gemv_q8_0_f32_kernel; shares x loads across
// gate and up rows and removes the silu_mul launch.
__global__ void shexp_gate_up_silu_q8_0_kernel(size_t n_ff, size_t nb,
                                               float * __restrict__ out,
                                               const kata::block_q8_0 * __restrict__ w,
                                               const float * __restrict__ x) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t j = static_cast<size_t>(blockIdx.x) * 4 + wave;
    if (j >= n_ff) return;
    const kata::block_q8_0 * wg = w + j * nb;
    const kata::block_q8_0 * wu = w + (n_ff + j) * nb;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float g = 0.0f, u = 0.0f;
    for (size_t b = blk_off; b < nb; b += 8) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + b * 32 + sub);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + b * 32 + sub + 4);
        uint32_t q00, q01;
        __builtin_memcpy(&q00, wg[b].qs + sub, 4);
        __builtin_memcpy(&q01, wg[b].qs + sub + 4, 4);
        g += f16_dev(wg[b].d) * q8_dot8_x(q00, q01, x0, x1);
        __builtin_memcpy(&q00, wu[b].qs + sub, 4);
        __builtin_memcpy(&q01, wu[b].qs + sub + 4, 4);
        u += f16_dev(wu[b].d) * q8_dot8_x(q00, q01, x0, x1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffull, g, off, 32);
        u += __shfl_xor_sync(0xffffffffull, u, off, 32);
    }
    if (lane == 0) out[j] = (g / (1.0f + expf(-g))) * u;
}

// shexp down GEMV + routed-expert weighted sum + sigmoid(*d_logit) add:
// replaces moe_weighted_sum_dev_kernel followed by shexp_down_add_q8_0.
__global__ void shexp_down_add_moe_q8_0_kernel(size_t rows, size_t nb,
                                               float * __restrict__ dst,
                                               const kata::block_q8_0 * __restrict__ w,
                                               const float * __restrict__ x,
                                               const float * __restrict__ d_logit,
                                               const MoeDeviceScratch * __restrict__ sc,
                                               size_t count) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * 8 + wave * 2;
    if (row0 >= rows) return;
    const bool two = row0 + 1 < rows;
    const kata::block_q8_0 * wr0 = w + row0 * nb;
    const kata::block_q8_0 * wr1 = wr0 + nb;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (size_t b = blk_off; b < nb; b += 8) {
        const float4 x0 = *reinterpret_cast<const float4 *>(x + b * 32 + sub);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + b * 32 + sub + 4);
        uint32_t q00, q01, q10, q11;
        __builtin_memcpy(&q00, wr0[b].qs + sub, 4);
        __builtin_memcpy(&q01, wr0[b].qs + sub + 4, 4);
        acc0 += f16_dev(wr0[b].d) * q8_dot8_x(q00, q01, x0, x1);
        if (two) {
            __builtin_memcpy(&q10, wr1[b].qs + sub, 4);
            __builtin_memcpy(&q11, wr1[b].qs + sub + 4, 4);
            acc1 += f16_dev(wr1[b].d) * q8_dot8_x(q10, q11, x0, x1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffull, acc0, off, 32);
        acc1 += __shfl_xor_sync(0xffffffffull, acc1, off, 32);
    }
    if (lane == 0) {
        float r0 = 0.0f, r1 = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            const float wi = sc->weights[i];
            if (wi != 0.0f) {
                r0 += wi * sc->out_d[i][row0];
                if (two) r1 += wi * sc->out_d[i][row0 + 1];
            }
        }
        const float g = 1.0f / (1.0f + expf(-(*d_logit)));
        r0 += g * acc0;
        dst[row0] = r0;
        if (two) {
            r1 += g * acc1;
            dst[row0 + 1] = r1;
        }
    }
}

// Prefill preserves each decode kernel's arithmetic and reduction order; only
// activation and residual addresses gain a token stride. Flat 1-D grids avoid
// the measured gfx1100 2-D launch regression.
// Per-stream grouped RMSNorm over a chunk: row = tok*HC_STREAMS + h, and the
// gamma row is the stream h, not the linear row. rms_norm(w_stride) cannot do
// this: its w offset is row*w_stride, which walks past the gamma buffer as soon
// as the chunk has more than one token.
// gdn_conv_silu and gdn_delta both walk their input as dense [m][conv_dim] rows,
// but the Qwen4 graph keeps the merged projection [qkv(conv_dim) | z(ssm_d_inner)]
// in one buffer, so its rows are wider than conv_dim. Copying the conv columns out
// is cheaper than teaching both kernels a row stride.
__global__ void gather_conv_rows_kernel(const float * __restrict__ src, float * __restrict__ dst,
                                        size_t m, size_t conv_dim, size_t src_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m * conv_dim) return;
    const size_t tok = i / conv_dim;
    const size_t c = i - tok * conv_dim;
    dst[i] = src[tok * src_stride + c];
}

__global__ void hc_init_streams_kernel(const float * __restrict__ px,
                                       float * __restrict__ hc_x, size_t m, size_t cols,
                                       size_t n_streams) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m * cols) return;
    const size_t tok = i / cols;
    const size_t d = i - tok * cols;
    const float v = px[i];
    for (size_t h = 0; h < n_streams; ++h)
        hc_x[(tok * n_streams + h) * cols + d] = v;
}

__global__ void hc_rms_norm_batch_kernel(const float * __restrict__ x,
                                         const float * __restrict__ w,
                                         float * __restrict__ out, size_t rows, size_t cols,
                                         size_t n_streams, float eps) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const size_t h = row % n_streams;
    const float * xr = x + row * cols;
    float * orow = out + row * cols;
    const float * wr = w + h * cols;
    const size_t tid = threadIdx.x;
    const bool vec = (cols & 3u) == 0u;
    const size_t n4 = cols >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    float sum_sq = 0.0f;
    __shared__ float sdata[8];
    const size_t wave = tid >> 5;
    if (vec && n4 <= 2 * blockDim.x) {
        const size_t c0 = tid, c1 = tid + blockDim.x;
        const bool h0 = c0 < n4, h1 = c1 < n4;
        float4 r0 = {0, 0, 0, 0}, r1 = {0, 0, 0, 0};
        if (h0) {
            r0 = x4[c0];
            sum_sq += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
        }
        if (h1) {
            r1 = x4[c1];
            sum_sq += r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
        }
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
        if ((tid & 31) == 0) sdata[wave] = sum_sq;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sdata[i];
        const float inv = rsqrtf(total / static_cast<float>(cols) + eps);
        float4 * o4 = reinterpret_cast<float4 *>(orow);
        const float4 * w4 = reinterpret_cast<const float4 *>(wr);
        if (h0) {
            const float4 wv = w4[c0];
            o4[c0] = make_float4(r0.x * inv * wv.x, r0.y * inv * wv.y,
                                 r0.z * inv * wv.z, r0.w * inv * wv.w);
        }
        if (h1) {
            const float4 wv = w4[c1];
            o4[c1] = make_float4(r1.x * inv * wv.x, r1.y * inv * wv.y,
                                 r1.z * inv * wv.z, r1.w * inv * wv.w);
        }
        return;
    }
    if (vec) {
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 v = x4[c];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (size_t c = tid; c < cols; c += blockDim.x) sum_sq += xr[c] * xr[c];
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
    if ((tid & 31) == 0) sdata[wave] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += sdata[i];
    const float inv = rsqrtf(total / static_cast<float>(cols) + eps);
    if (vec) {
        float4 * o4 = reinterpret_cast<float4 *>(orow);
        const float4 * w4 = reinterpret_cast<const float4 *>(wr);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 xv = x4[c];
            const float4 wv = w4[c];
            o4[c] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                xv.z * inv * wv.z, xv.w * inv * wv.w);
        }
    } else {
        for (size_t c = tid; c < cols; c += blockDim.x) orow[c] = xr[c] * inv * wr[c];
    }
}

__global__ void hc_combine_rms_norm_batch_kernel(const float * __restrict__ block_out,
                                                 const float * __restrict__ inject,
                                                 float * __restrict__ x,
                                                 const float * __restrict__ w,
                                                 float * __restrict__ out, size_t rows,
                                                 size_t cols, size_t n_streams, float scale,
                                                 float eps) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const size_t tok = row / n_streams;
    const size_t h = row - tok * n_streams;
    float * xr = x + row * cols;
    const float * br = block_out + tok * cols;
    const float * wr = w + h * cols;
    float * orow = out + row * cols;
    const float wgt = 2.0f / (1.0f + expf(-inject[row] * scale));
    const size_t tid = threadIdx.x;
    const bool vec = (cols & 3u) == 0u;
    const size_t n4 = cols >> 2;
    float4 * x4 = reinterpret_cast<float4 *>(xr);
    const float4 * b4 = reinterpret_cast<const float4 *>(br);
    float sum_sq = 0.0f;
    __shared__ float sdata[8];
    const size_t wave = tid >> 5;
    if (vec && n4 <= 2 * blockDim.x) {
        const size_t c0 = tid, c1 = tid + blockDim.x;
        const bool h0 = c0 < n4, h1 = c1 < n4;
        float4 r0 = {0, 0, 0, 0}, r1 = {0, 0, 0, 0};
        if (h0) {
            r0 = x4[c0];
            const float4 b = b4[c0];
            r0.x += wgt * b.x; r0.y += wgt * b.y;
            r0.z += wgt * b.z; r0.w += wgt * b.w;
            x4[c0] = r0;
            sum_sq += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
        }
        if (h1) {
            r1 = x4[c1];
            const float4 b = b4[c1];
            r1.x += wgt * b.x; r1.y += wgt * b.y;
            r1.z += wgt * b.z; r1.w += wgt * b.w;
            x4[c1] = r1;
            sum_sq += r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
        }
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
        if ((tid & 31) == 0) sdata[wave] = sum_sq;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sdata[i];
        const float inv = rsqrtf(total / static_cast<float>(cols) + eps);
        float4 * o4 = reinterpret_cast<float4 *>(orow);
        const float4 * w4 = reinterpret_cast<const float4 *>(wr);
        if (h0) {
            const float4 wv = w4[c0];
            o4[c0] = make_float4(r0.x * inv * wv.x, r0.y * inv * wv.y,
                                 r0.z * inv * wv.z, r0.w * inv * wv.w);
        }
        if (h1) {
            const float4 wv = w4[c1];
            o4[c1] = make_float4(r1.x * inv * wv.x, r1.y * inv * wv.y,
                                 r1.z * inv * wv.z, r1.w * inv * wv.w);
        }
        return;
    }
    if (vec) {
        for (size_t c = tid; c < n4; c += blockDim.x) {
            float4 v = x4[c];
            const float4 b = b4[c];
            v.x += wgt * b.x;
            v.y += wgt * b.y;
            v.z += wgt * b.z;
            v.w += wgt * b.w;
            x4[c] = v;
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (size_t c = tid; c < cols; c += blockDim.x) {
            const float v = xr[c] + wgt * br[c];
            xr[c] = v;
            sum_sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off, 32);
    if ((tid & 31) == 0) sdata[wave] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += sdata[i];
    const float inv = rsqrtf(total / static_cast<float>(cols) + eps);
    if (vec) {
        float4 * o4 = reinterpret_cast<float4 *>(orow);
        const float4 * w4 = reinterpret_cast<const float4 *>(wr);
        for (size_t c = tid; c < n4; c += blockDim.x) {
            const float4 xv = x4[c];
            const float4 wv = w4[c];
            o4[c] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                xv.z * inv * wv.z, xv.w * inv * wv.w);
        }
    } else {
        for (size_t c = tid; c < cols; c += blockDim.x) orow[c] = xr[c] * inv * wr[c];
    }
}

__global__ void hc_pack_silu_inject_kernel(const float * __restrict__ src,
                                           float * __restrict__ dst, size_t m,
                                           size_t n_down, size_t n_silu, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m * n_down) return;
    const size_t tok = i / n_down;
    const size_t r = i - tok * n_down;
    if (r < n_silu) {
        const float v = src[i] * scale;
        dst[tok * n_silu + r] = v / (1.0f + expf(-v));
    } else {
        dst[m * n_silu + tok * (n_down - n_silu) + (r - n_silu)] = src[i];
    }
}

__global__ void shexp_add_sigmoid_rows_kernel(float * __restrict__ dst,
                                              const float * __restrict__ src,
                                              const float * __restrict__ d_logit,
                                              size_t m, size_t cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m * cols) return;
    const size_t tok = i / cols;
    const float g = 1.0f / (1.0f + expf(-d_logit[tok]));
    dst[i] += g * src[i];
}

__device__ __forceinline__ float ple_block_sum256(float v, float * red) {
    const int tid = threadIdx.x;
    v = warp_reduce_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? red[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) red[0] = t;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

// One block per (token, HC stream): normalise query (hc_x) and key, gate val
// by the signed sqrt of their scaled dot, normalise again, write conv input.
__global__ void ple_extract_kernel(const float * __restrict__ hc_x,
                                   const float * __restrict__ key,
                                   const float * __restrict__ val,
                                   const float * __restrict__ norm_key,
                                   const float * __restrict__ norm_query,
                                   const float * __restrict__ norm_conv,
                                   float * __restrict__ xout,
                                   float * __restrict__ gate_out,
                                   size_t n_embd, size_t n_streams, float eps) {
    const size_t t = blockIdx.x;
    const size_t h = blockIdx.y;
    const int tid = threadIdx.x;   // 256, n_embd % 2048 assumed (8 elems each)
    if (static_cast<size_t>(tid) * 8 >= n_embd) return;
    __shared__ float red[8];
    const size_t hc_off = (t * n_streams + h) * n_embd;
    const float * hc = hc_x + hc_off;
    const float * kr = key + hc_off;
    const float * nq = norm_query + h * n_embd;
    const float * nk = norm_key + h * n_embd;
    const float * nc = norm_conv + h * n_embd;
    const float * vt = val + t * n_embd;
    const size_t d0 = static_cast<size_t>(tid) * 8;
    float q[8], k[8];
    float ssq = 0.0f, ssk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = hc[d0 + i];
        k[i] = kr[d0 + i];
        ssq = fmaf(q[i], q[i], ssq);
        ssk = fmaf(k[i], k[i], ssk);
    }
    const float rq = rsqrtf(ple_block_sum256(ssq, red) / static_cast<float>(n_embd) + eps);
    const float rk = rsqrtf(ple_block_sum256(ssk, red) / static_cast<float>(n_embd) + eps);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = q[i] * rq * nq[d0 + i];
        k[i] = k[i] * rk * nk[d0 + i];
        dot = fmaf(q[i], k[i], dot);
    }
    const float s = ple_block_sum256(dot, red) / sqrtf(static_cast<float>(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float gate = 1.0f / (1.0f + expf(-(s > 0.0f ? mag : -mag)));
    if (tid == 0) gate_out[t * n_streams + h] = gate;
    float g[8];
    float ssg = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        g[i] = vt[d0 + i] * gate;
        ssg = fmaf(g[i], g[i], ssg);
    }
    const float rg = rsqrtf(ple_block_sum256(ssg, red) / static_cast<float>(n_embd) + eps);
    float * out = xout + hc_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[d0 + i] = g[i] * rg * nc[d0 + i];
}

__global__ void ple_conv_add_kernel(const float * __restrict__ val,
                                    const float * __restrict__ gate,
                                    const float * __restrict__ xout,
                                    const float * __restrict__ hist,
                                    const uint16_t * __restrict__ conv1d,
                                    float * __restrict__ hc_x,
                                    size_t m, size_t n_embd, size_t n_streams,
                                    size_t ngram) {
    const size_t t = blockIdx.x;
    const size_t h = blockIdx.y;
    const int tid = threadIdx.x;
    if (static_cast<size_t>(tid) * 8 >= n_embd) return;
    const size_t hc_dim = n_streams * n_embd;
    const size_t d0 = static_cast<size_t>(tid) * 8;
    const size_t cbase = h * n_embd + d0;
    const size_t hist_len = 3 * ngram;
    float conv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const long back = static_cast<long>(3 - k) * static_cast<long>(ngram);
        const long p = static_cast<long>(t) - back;
        const float * xsrc;
        if (p >= 0) {
            xsrc = xout + (static_cast<size_t>(p) * n_streams + h) * n_embd + d0;
        } else {
            xsrc = hist + (static_cast<size_t>(p + static_cast<long>(hist_len))) * hc_dim + cbase;
        }
        const uint16_t * cw = conv1d + cbase * 4 + k;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wv = __uint_as_float(static_cast<unsigned int>(cw[i * 4]) << 16);
            conv[i] = fmaf(wv, xsrc[i], conv[i]);
        }
    }
    const float g = gate[t * n_streams + h];
    const float * vt = val + t * n_embd + d0;
    float * dst = hc_x + (t * n_streams + h) * n_embd + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float cv = conv[i];
        dst[i] += vt[i] * g + cv / (1.0f + expf(-cv));
    }
}

__global__ void ple_hist_update_kernel(float * __restrict__ hist,
                                       const float * __restrict__ xout,
                                       size_t m, size_t hc_dim, size_t hist_len) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    for (size_t i = 0; i < hist_len; ++i) {
        const long pos = static_cast<long>(i) + static_cast<long>(m) -
                         static_cast<long>(hist_len);
        const float v = (pos < 0)
            ? hist[static_cast<size_t>(pos + static_cast<long>(hist_len)) * hc_dim + c]
            : xout[static_cast<size_t>(pos) * hc_dim + c];
        hist[i * hc_dim + c] = v;
    }
}

__global__ void hc_gate_mix_batch_kernel(const float * __restrict__ xn,
                                         const float * __restrict__ gate,
                                         float * __restrict__ out, size_t m,
                                         size_t n_embd, size_t n_streams, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m * n_embd) return;
    const size_t tok = i / n_embd;
    const size_t d = i - tok * n_embd;
    const size_t base = tok * n_streams * n_embd;
    float s = 0.0f;
    for (size_t h = 0; h < n_streams; ++h) {
        const size_t idx = base + h * n_embd + d;
        const float g = 1.0f / (1.0f + expf(-gate[idx]));
        s += xn[idx] * g;
    }
    out[i] = s * scale;
}

__global__ void hc_combine_batch_kernel(const float * __restrict__ block_out,
                                        const float * __restrict__ inject,
                                        float * __restrict__ hc_x_inout, size_t m,
                                        size_t n_embd, size_t n_streams, float scale) {
    const size_t d = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tok = blockIdx.y;
    if (tok >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float sw[8];
    if (n_streams <= 8) {
        if (tid < static_cast<int>(n_streams))
            sw[tid] = 2.0f / (1.0f + expf(-inject[tok * n_streams + tid] * scale));
        __syncthreads();
        if (d >= n_embd) return;
        const float bo = block_out[tok * n_embd + d];
        for (size_t h = 0; h < n_streams; ++h)
            hc_x_inout[(tok * n_streams + h) * n_embd + d] += sw[h] * bo;
        return;
    }
    if (d >= n_embd) return;
    const float bo = block_out[tok * n_embd + d];
    for (size_t h = 0; h < n_streams; ++h) {
        const float w = 2.0f / (1.0f + expf(-inject[tok * n_streams + h] * scale));
        hc_x_inout[(tok * n_streams + h) * n_embd + d] += w * bo;
    }
}

// Projection and inject rows are separate token-major matrices so the fixed
// hc_combine_batch signature receives packed per-token inject values directly.
// ponytail: per-activation-row weight re-reads (m independent GEMVs); upgrade
// to shared-weight GEMM tiling when m is large.
__global__ void hc_down_silu_q8_0_batch_kernel(size_t m, size_t n_down, size_t n_silu,
                                               size_t nb, float * __restrict__ out,
                                               const kata::block_q8_0 * __restrict__ w,
                                               const float * __restrict__ x, float scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_waves = static_cast<int>(blockDim.x >> 5);
    const size_t block = blockIdx.x;
    const size_t tok = block / n_down;
    const size_t row = block - tok * n_down;
    if (tok >= m) return;
    const kata::block_q8_0 * wr = w + row * nb;
    const float * xr = x + tok * nb * 32;
    const int blk_off = wave * 8 + (lane >> 2);
    const int sub = (lane & 3) * 8;
    const size_t stride = static_cast<size_t>(n_waves) * 8;
    float acc = 0.0f;
    for (size_t b = blk_off; b < nb; b += stride) {
        const kata::block_q8_0 & blk = wr[b];
        acc += f16_dev(blk.d) * q8_dot8(blk.qs + sub, xr + b * 32 + sub);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
    __shared__ float ws[8];
    if (lane == 0) ws[wave] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < n_waves; ++i) tot += ws[i];
        if (row < n_silu) {
            const float v = tot * scale;
            tot = v / (1.0f + expf(-v));
            out[tok * n_silu + row] = tot;
        } else {
            out[m * n_silu + tok * (n_down - n_silu) + row - n_silu] = tot;
        }
    }
}

// ponytail: per-activation-row weight re-reads (m independent GEMVs); upgrade
// to shared-weight GEMM tiling when m is large.
// Tiled HC fused up+gate-mix for prefill: each block owns 64 tokens x 64
// output dims. K loops in 64-wide chunks; each activation chunk is staged once
// and reused across the four streams, while four pair-of-fragment accumulators
// hold the gate tiles until the four-stream sigmoid mix is written directly
// (no m x 8192 gate buffer round trip).
template <bool F16>
__global__ void hc_up_gate_mix_q8_0_wmma_batch_kernel(
        size_t m, size_t n_embd, size_t n_streams, size_t lo_stride,
        float * __restrict__ out, const void * __restrict__ w_q8_0,
        const float * __restrict__ lo, const float * __restrict__ xn, float scale) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 32;
    const size_t ntiles = (n_embd + TILE_N - 1) / TILE_N;
    const size_t mtiles = (m + TILE_M - 1) / TILE_M;
    const size_t bid = blockIdx.x;
    if (bid >= mtiles * ntiles) return;
    const size_t mt = bid / ntiles;
    const size_t nt = bid - mt * ntiles;
    const size_t tok0 = mt * TILE_M;
    const size_t d0 = nt * TILE_N;
    if (tok0 >= m || d0 >= n_embd) return;
    __shared__ __align__(16) _Float16 sa[TILE_M][72];
    __shared__ __align__(16) _Float16 sb[2][TILE_N][72];
    const int tid = threadIdx.x;   // 256 = 8 warps: 4 M16 x 2 N16
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int mbase = (wave >> 1) * 16;
    const int n_tile = (wave & 1) * 16;
    const int arow = tid >> 2;      // 0..63
    const int ag = tid & 3;         // 16 dims per K64 chunk
    const size_t row_bytes = (256 / 32) * sizeof(kata::block_q8_0);
    const int wr = tid >> 3;        // 0..31
    const int wq = tid & 7;
    wmma_fp32x8 cs0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_fp32x8 cs1 = cs0, cs2 = cs0, cs3 = cs0;
    const int a_row0 = mbase + (lane & 15);
    const int b_row = n_tile + (lane & 15);
    for (int kc = 0; kc < 4; ++kc) {
        {
            const size_t tok = tok0 + arow;
            _Float16 * dst = &sa[arow][ag * 16];
            if (tok < m) {
                const float * src = lo + tok * lo_stride + kc * 64 + ag * 16;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = *reinterpret_cast<const float4 *>(src + j * 4);
                    dst[j * 4 + 0] = static_cast<_Float16>(v.x);
                    dst[j * 4 + 1] = static_cast<_Float16>(v.y);
                    dst[j * 4 + 2] = static_cast<_Float16>(v.z);
                    dst[j * 4 + 3] = static_cast<_Float16>(v.w);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) dst[i] = static_cast<_Float16>(0.0f);
            }
        }
        for (int hp = 0; hp < 2; ++hp) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int h = hp * 2 + j;
                _Float16 * d = &sb[j][wr][wq * 8];
                if constexpr (F16) {
                    const _Float16 * wsrc = static_cast<const _Float16 *>(w_q8_0) +
                        (static_cast<size_t>(h) * n_embd + d0 + wr) * 256 +
                        kc * 64 + wq * 8;
                    *reinterpret_cast<uint4 *>(d) = *reinterpret_cast<const uint4 *>(wsrc);
                } else {
                    const uint8_t * wbase = static_cast<const uint8_t *>(w_q8_0) +
                                            (static_cast<size_t>(h) * n_embd + d0 + wr) * row_bytes;
                    float w8[8];
                    dequant_8_elems<8>(wbase, kc * 8 + wq, w8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d[i] = static_cast<_Float16>(w8[i]);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int h = hp * 2 + j;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    wmma_fp16x16 af, bf;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        af[i] = sa[a_row0][sub * 16 + i];
                        bf[i] = sb[j][b_row][sub * 16 + i];
                    }
                    if (h == 0) cs0 = wmma_f16_16x16x16(af, bf, cs0);
                    else if (h == 1) cs1 = wmma_f16_16x16x16(af, bf, cs1);
                    else if (h == 2) cs2 = wmma_f16_16x16x16(af, bf, cs2);
                    else cs3 = wmma_f16_16x16x16(af, bf, cs3);
                }
            }
            __syncthreads();
        }
    }
    const size_t dim = d0 + n_tile + (lane & 15);
    if (dim >= n_embd) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t tok = tok0 + mbase + 2 * i + (lane >> 4);
        if (tok < m) {
            float s = 0.0f;
            s += xn[(tok * 4 + 0) * n_embd + dim] / (1.0f + expf(-cs0[i]));
            s += xn[(tok * 4 + 1) * n_embd + dim] / (1.0f + expf(-cs1[i]));
            s += xn[(tok * 4 + 2) * n_embd + dim] / (1.0f + expf(-cs2[i]));
            s += xn[(tok * 4 + 3) * n_embd + dim] / (1.0f + expf(-cs3[i]));
            out[tok * n_embd + dim] = s * scale;
        }
    }
}

__global__ void hc_up_gate_mix_q8_0_batch_kernel(size_t m, size_t n_embd, size_t n_streams,
                                                 size_t nb, size_t lo_stride,
                                                 float * __restrict__ out,
                                                 const kata::block_q8_0 * __restrict__ w,
                                                 const float * __restrict__ lo,
                                                 const float * __restrict__ xn, float scale) {
    const int lane = threadIdx.x & 31;
    const size_t d_blocks = (n_embd + 3) / 4;
    const size_t block = blockIdx.x;
    const size_t tok = block / d_blocks;
    if (tok >= m) return;
    const size_t d = (block - tok * d_blocks) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (d >= n_embd) return;
    const float * lo_row = lo + tok * lo_stride;
    const float * xn_row = xn + tok * n_streams * n_embd;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    const bool nb8 = (nb == 8);
    float4 x0, x1;
    if (nb8) {
        const float * xp = lo_row + lane * 8;
        x0 = *reinterpret_cast<const float4 *>(xp);
        x1 = *reinterpret_cast<const float4 *>(xp + 4);
    }
    float sum = 0.0f;
    for (size_t h = 0; h < n_streams; ++h) {
        const kata::block_q8_0 * wr = w + (h * n_embd + d) * nb;
        float acc = 0.0f;
        if (nb8) {
            uint32_t q0, q1;
            __builtin_memcpy(&q0, wr[blk_off].qs + sub, 4);
            __builtin_memcpy(&q1, wr[blk_off].qs + sub + 4, 4);
            acc = f16_dev(wr[blk_off].d) * q8_dot8_x(q0, q1, x0, x1);
        } else {
            for (size_t b = blk_off; b < nb; b += 8) {
                const kata::block_q8_0 & blk = wr[b];
                acc += f16_dev(blk.d) * q8_dot8(blk.qs + sub, lo_row + b * 32 + sub);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffull, acc, off, 32);
        if (lane == 0) {
            const float g = xn_row[h * n_embd + d];
            sum += g * (1.0f / (1.0f + expf(-acc)));
        }
    }
    if (lane == 0) out[tok * n_embd + d] = sum * scale;
}

// dst is independent of x so prefill can avoid the EXP-0106 §4 dgate race.
// ponytail: per-activation-row weight re-reads (m independent GEMVs); upgrade
// to shared-weight GEMM tiling when m is large.
__global__ void shexp_down_add_q8_0_batch_kernel(size_t m, size_t rows, size_t nb,
                                                 float * __restrict__ dst,
                                                 const kata::block_q8_0 * __restrict__ w,
                                                 const float * __restrict__ x,
                                                 const float * __restrict__ d_logit) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row_blocks = (rows + 7) / 8;
    const size_t block = blockIdx.x;
    const size_t tok = block / row_blocks;
    if (tok >= m) return;
    const size_t row0 = (block - tok * row_blocks) * 8 + wave * 2;
    if (row0 >= rows) return;
    const bool two = row0 + 1 < rows;
    const kata::block_q8_0 * wr0 = w + row0 * nb;
    const kata::block_q8_0 * wr1 = wr0 + nb;
    const float * xr = x + tok * nb * 32;
    float * dst_row = dst + tok * rows;
    const int blk_off = lane >> 2;
    const int sub = (lane & 3) * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (size_t b = blk_off; b < nb; b += 8) {
        const float4 x0 = *reinterpret_cast<const float4 *>(xr + b * 32 + sub);
        const float4 x1 = *reinterpret_cast<const float4 *>(xr + b * 32 + sub + 4);
        uint32_t q00, q01, q10, q11;
        __builtin_memcpy(&q00, wr0[b].qs + sub, 4);
        __builtin_memcpy(&q01, wr0[b].qs + sub + 4, 4);
        acc0 += f16_dev(wr0[b].d) * q8_dot8_x(q00, q01, x0, x1);
        if (two) {
            __builtin_memcpy(&q10, wr1[b].qs + sub, 4);
            __builtin_memcpy(&q11, wr1[b].qs + sub + 4, 4);
            acc1 += f16_dev(wr1[b].d) * q8_dot8_x(q10, q11, x0, x1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffull, acc0, off, 32);
        acc1 += __shfl_xor_sync(0xffffffffull, acc1, off, 32);
    }
    const float g = 1.0f / (1.0f + expf(-d_logit[tok]));
    if (lane == 0) dst_row[row0] += g * acc0;
    if (two && lane == 0) dst_row[row0 + 1] += g * acc1;
}

// Decode QKV prep in one launch (was split_q_gate_rows + 2x rms_norm_heads +
// 2x rope_partial_neox). One block per head over the packed
// dqkv = [q_and_gate (2*n_head*head_dim) | k | v] row: Q heads forward the
// gate and write normed+rope'd q to dq, K heads norm+rope dk in place. The
// wave-shuffle norm keeps 1 barrier, and s_v staging gives the NeoX pair
// exchange (d, d+half) the normed values after one more barrier.
__global__ void attn_qkv_prep_decode_kernel(const float * __restrict__ dqkv,
                                            float * __restrict__ dq,
                                            float * __restrict__ dgate,
                                            float * __restrict__ dk,
                                            const float * __restrict__ q_norm,
                                            const float * __restrict__ k_norm,
                                            size_t n_head, size_t n_head_kv,
                                            size_t head_dim, size_t rotary_dim,
                                            size_t pos, float theta_base, float eps,
                                            const float * __restrict__ cos_tab,
                                            const float * __restrict__ sin_tab) {
    const size_t h = blockIdx.x;
    const size_t d = threadIdx.x;
    if (h >= n_head + n_head_kv || d >= head_dim) return;
    const bool is_q = h < n_head;
    const float * nw;
    float val;
    if (is_q) {
        val = dqkv[h * 2 * head_dim + d];
        dgate[h * head_dim + d] = dqkv[(h * 2 + 1) * head_dim + d];
        nw = q_norm;
    } else {
        const size_t kh = h - n_head;
        val = dk[kh * head_dim + d];
        nw = k_norm;
    }
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_waves = static_cast<int>(blockDim.x >> 5);
    float ss = val * val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffull, ss, off, 32);
    __shared__ float wv[8];
    __shared__ float s_v[1024];
    if (lane == 0) wv[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < n_waves; ++w) tot += wv[w];
    const float v = val * rsqrtf(tot / static_cast<float>(head_dim) + eps) * nw[d];
    s_v[d] = v;
    __syncthreads();
    float * dst = is_q ? (dq + h * head_dim) : (dk + (h - n_head) * head_dim);
    const size_t half = rotary_dim >> 1;
    if (d < half) {
        float s, c;
        if (cos_tab != nullptr) {
            const size_t tab = pos * half + d;
            c = cos_tab[tab];
            s = sin_tab[tab];
        } else {
            sincosf(static_cast<float>(pos)
                        * powf(theta_base, -2.0f * static_cast<float>(d)
                                                    / static_cast<float>(rotary_dim)), &s, &c);
        }
        const float x0 = s_v[d];
        const float x1 = s_v[d + half];
        dst[d] = x0 * c - x1 * s;
        dst[d + half] = x0 * s + x1 * c;
    }
    if (d >= rotary_dim) dst[d] = s_v[d];
}

} // namespace

void hc_down_silu_q8_0(hipStream_t stream, size_t n_down, size_t n_silu, size_t cols,
                       float * out, const void * w_q8_0, const float * x, float scale) {
    if (n_down == 0 || cols == 0) return;
    const size_t nb = cols / 32;
    // Same wave-count tuning as the gemv_typed_f32 q8_0 rows1 path.
    const unsigned threads = nb <= 64 ? 128u : 256u;
    hipLaunchKernelGGL(hc_down_silu_q8_0_kernel, dim3(static_cast<unsigned int>(n_down)),
                       dim3(threads), 0, stream, n_silu, nb, out,
                       static_cast<const kata::block_q8_0 *>(w_q8_0), x, scale);
}

void hc_up_gate_mix_q8_0(hipStream_t stream, size_t n_embd, size_t n_streams, size_t cols,
                         const void * w_q8_0, const float * lo, const float * xn,
                         float * out, float scale) {
    if (n_embd == 0 || n_streams == 0 || cols == 0) return;
    const size_t nb = cols / 32;
    hipLaunchKernelGGL(hc_up_gate_mix_q8_0_kernel,
                       dim3(static_cast<unsigned int>((n_embd + 3) / 4)), dim3(128), 0, stream,
                       n_embd, n_streams, nb, out,
                       static_cast<const kata::block_q8_0 *>(w_q8_0), lo, xn, scale);
}

void gdn_decode_step(hipStream_t stream, const float * qkv, float * conv_hist,
                     const float * conv_w, float * qkv_conv, const float * alpha,
                     const float * beta, const float * dt_bias, const float * ssm_a,
                     const float * z, const float * ssm_norm, float * state, float * out,
                     size_t n_k_heads, size_t n_v_heads, size_t head_dim, size_t d_conv,
                     float eps, bool sigmoid_z) {
    const size_t n_heads = 2 * n_k_heads + n_v_heads;
    if (n_heads == 0 || head_dim == 0) return;
    hipLaunchKernelGGL(gdn_conv_silu_l2_kernel, dim3(static_cast<unsigned int>(n_heads)),
                       dim3(static_cast<unsigned int>(head_dim)), 0, stream,
                       qkv, conv_hist, conv_w, qkv_conv, n_k_heads, n_v_heads,
                       head_dim, d_conv, eps);
    // gdn_delta_kernel stays its own launch: fusing it with the norm would drop
    // the grid from 512 blocks (n_v_heads * head_dim/8, what keeps the 16 MB
    // state matrix read/write saturated) to 32. m == 1 always takes the serial
    // path (the chunked path needs m >= 64).
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(n_v_heads),
                    static_cast<unsigned int>((head_dim + 7) / 8));
    hipLaunchKernelGGL(gdn_delta_kernel, grid, dim3(128), 0, stream,
                       qkv_conv, alpha, beta, dt_bias, ssm_a, state, out,
                       1, n_k_heads, n_v_heads, head_dim, q_scale, 0);
    hipLaunchKernelGGL(gdn_norm_gated_kernel, dim3(static_cast<unsigned int>(n_v_heads)),
                       dim3(128), 0, stream,
                       out, z, ssm_norm, n_v_heads, head_dim, eps, sigmoid_z,
                       n_v_heads, 0);
}

void gdn_decode_multi(hipStream_t stream, size_t tokens,
                      const float * qkv, size_t qkv_stride, float * conv_hist,
                      const float * conv_w, float * qkv_conv,
                      const float * alpha, const float * beta, const float * dt_bias,
                      const float * ssm_a, const float * z, const float * ssm_norm,
                      float * state, float * out, size_t n_k_heads, size_t n_v_heads,
                      size_t head_dim, size_t d_conv, float eps, size_t ab_stride,
                      size_t z_stride) {
    const size_t n_heads = 2 * n_k_heads + n_v_heads;
    if (tokens == 0 || n_heads == 0 || head_dim == 0) return;
    hipLaunchKernelGGL(gdn_conv_silu_l2_multi_kernel,
                       dim3(static_cast<unsigned int>(n_heads)),
                       dim3(static_cast<unsigned int>(head_dim)), 0, stream,
                       qkv, qkv_stride, conv_hist, conv_w, qkv_conv, tokens,
                       n_k_heads, n_v_heads, head_dim, d_conv, eps);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(n_v_heads),
                    static_cast<unsigned int>((head_dim + 7) / 8));
    hipLaunchKernelGGL(gdn_delta_kernel, grid, dim3(128), 0, stream,
                       qkv_conv, alpha, beta, dt_bias, ssm_a, state, out,
                       tokens, n_k_heads, n_v_heads, head_dim, q_scale, ab_stride);
    const size_t n_vecs = tokens * n_v_heads;
    hipLaunchKernelGGL(gdn_norm_gated_kernel, dim3(static_cast<unsigned int>(n_vecs)),
                       dim3(128), 0, stream, out, z, ssm_norm, n_vecs, head_dim,
                       eps, true, n_v_heads, z_stride);
}

void shexp_down_add_q8_0(hipStream_t stream, size_t rows, size_t cols, float * dst,
                         const void * w_q8_0, const float * x, const float * d_logit) {
    if (rows == 0 || cols == 0) return;
    const size_t nb = cols / 32;
    hipLaunchKernelGGL(shexp_down_add_q8_0_kernel,
                       dim3(static_cast<unsigned int>((rows + 7) / 8)), dim3(128), 0, stream,
                       rows, nb, dst, static_cast<const kata::block_q8_0 *>(w_q8_0),
                       x, d_logit);
}

void shexp_gate_up_silu_q8_0(hipStream_t stream, size_t n_ff, size_t cols, float * out,
                             const void * w_q8_0, const float * x) {
    if (n_ff == 0 || cols == 0 || (cols % 32) != 0) return;
    const size_t nb = cols / 32;
    hipLaunchKernelGGL(shexp_gate_up_silu_q8_0_kernel,
                       dim3(static_cast<unsigned int>((n_ff + 3) / 4)), dim3(128), 0, stream,
                       n_ff, nb, out, static_cast<const kata::block_q8_0 *>(w_q8_0), x);
}

void shexp_down_add_moe_q8_0(hipStream_t stream, size_t rows, size_t cols, float * dst,
                             const void * w_q8_0, const float * x, const float * d_logit,
                             const void * moe_scratch, size_t count) {
    if (rows == 0 || cols == 0 || !moe_scratch) return;
    const size_t nb = cols / 32;
    hipLaunchKernelGGL(shexp_down_add_moe_q8_0_kernel,
                       dim3(static_cast<unsigned int>((rows + 7) / 8)), dim3(128), 0, stream,
                       rows, nb, dst, static_cast<const kata::block_q8_0 *>(w_q8_0),
                       x, d_logit, static_cast<const MoeDeviceScratch *>(moe_scratch), count);
}

void gather_conv_rows(hipStream_t stream, const float * src, float * dst, size_t m,
                      size_t conv_dim, size_t src_stride) {
    if (m == 0 || conv_dim == 0) return;
    const size_t total = m * conv_dim;
    hipLaunchKernelGGL(gather_conv_rows_kernel, dim3(static_cast<unsigned int>((total + 255) / 256)),
                       dim3(256), 0, stream, src, dst, m, conv_dim, src_stride);
}

void hc_init_streams(hipStream_t stream, const float * px, float * hc_x, size_t m,
                     size_t cols, size_t n_streams) {
    if (m == 0 || cols == 0 || n_streams == 0) return;
    const size_t total = m * cols;
    hipLaunchKernelGGL(hc_init_streams_kernel,
                       dim3(static_cast<unsigned int>((total + 255) / 256)), dim3(256),
                       0, stream, px, hc_x, m, cols, n_streams);
}

void hc_rms_norm_batch(hipStream_t stream, const float * x, const float * w, float * out,
                       size_t rows, size_t cols, size_t n_streams, float eps) {
    if (rows == 0 || cols == 0 || n_streams == 0) return;
    hipLaunchKernelGGL(hc_rms_norm_batch_kernel, dim3(static_cast<unsigned int>(rows)), dim3(256),
                       0, stream, x, w, out, rows, cols, n_streams, eps);
}

void hc_combine_rms_norm_batch(hipStream_t stream, const float * block_out,
                               const float * inject, float * hc_x_inout, const float * w,
                               float * out, size_t rows, size_t cols, size_t n_streams,
                               float scale, float eps) {
    if (rows == 0 || cols == 0 || n_streams == 0) return;
    hipLaunchKernelGGL(hc_combine_rms_norm_batch_kernel, dim3(static_cast<unsigned int>(rows)),
                       dim3(256), 0, stream, block_out, inject, hc_x_inout, w, out,
                       rows, cols, n_streams, scale, eps);
}

void hc_pack_silu_inject(hipStream_t stream, const float * src, float * dst, size_t m,
                         size_t n_down, size_t n_silu, float scale) {
    if (m == 0 || n_down == 0) return;
    const size_t total = m * n_down;
    hipLaunchKernelGGL(hc_pack_silu_inject_kernel,
                       dim3(static_cast<unsigned int>((total + 255) / 256)),
                       dim3(256), 0, stream, src, dst, m, n_down, n_silu, scale);
}

void shexp_add_sigmoid_rows(hipStream_t stream, float * dst, const float * src,
                            const float * d_logit, size_t m, size_t cols) {
    if (m == 0 || cols == 0) return;
    const size_t total = m * cols;
    hipLaunchKernelGGL(shexp_add_sigmoid_rows_kernel,
                       dim3(static_cast<unsigned int>((total + 255) / 256)),
                       dim3(256), 0, stream, dst, src, d_logit, m, cols);
}

void ple_tail_batch(hipStream_t stream, const kata::PleTailArgs & a) {
    // The extract/conv kernels assign exactly 8 channels per thread (256 threads).
    if (a.m == 0 || a.n_embd != 2048) return;
    const dim3 grid(static_cast<unsigned int>(a.m),
                    static_cast<unsigned int>(a.n_streams));
    hipLaunchKernelGGL(ple_extract_kernel, grid, dim3(256), 0, stream,
                       a.hc_x, a.key, a.val, a.norm_key, a.norm_query, a.norm_conv,
                       a.xout, a.gate, a.n_embd, a.n_streams, a.eps);
    hipLaunchKernelGGL(ple_conv_add_kernel, grid, dim3(256), 0, stream,
                       a.val, a.gate, a.xout, a.hist, a.conv1d_bf16, a.hc_x,
                       a.m, a.n_embd, a.n_streams, a.ngram);
    const size_t hc_dim = a.n_streams * a.n_embd;
    hipLaunchKernelGGL(ple_hist_update_kernel,
                       dim3(static_cast<unsigned int>((hc_dim + 255) / 256)),
                       dim3(256), 0, stream, a.hist, a.xout, a.m, hc_dim, 3 * a.ngram);
}

void hc_gate_mix_batch(hipStream_t stream, const float * xn, const float * gate,
                                   float * out, size_t m, size_t n_embd, size_t n_streams,
                                   float scale) {
    if (m == 0 || n_embd == 0 || n_streams == 0) return;
    const size_t total = m * n_embd;
    hipLaunchKernelGGL(hc_gate_mix_batch_kernel,
                       dim3(static_cast<unsigned int>((total + 255) / 256)), dim3(256), 0, stream,
                       xn, gate, out, m, n_embd, n_streams, scale);
}

void hc_combine_batch(hipStream_t stream, const float * block_out,
                                  const float * inject, float * hc_x_inout, size_t m,
                                  size_t n_embd, size_t n_streams, float scale) {
    if (m == 0 || n_embd == 0 || n_streams == 0) return;
    const unsigned int blocks = static_cast<unsigned int>((n_embd + 255) / 256);
    hipLaunchKernelGGL(hc_combine_batch_kernel,
                       dim3(blocks, static_cast<unsigned int>(m)), dim3(256), 0, stream,
                       block_out, inject, hc_x_inout, m, n_embd, n_streams, scale);
}

void hc_down_silu_q8_0_batch(hipStream_t stream, const void * w_q8_0,
                                         const float * x, float * out, size_t m, size_t n_down,
                                         size_t n_silu, size_t cols, float scale) {
    if (m == 0 || n_down == 0 || cols == 0) return;
    const size_t nb = cols / 32;
    const unsigned threads = nb <= 64 ? 128u : 256u;
    hipLaunchKernelGGL(hc_down_silu_q8_0_batch_kernel,
                       dim3(static_cast<unsigned int>(m * n_down)), dim3(threads), 0, stream,
                       m, n_down, n_silu, nb, out,
                       static_cast<const kata::block_q8_0 *>(w_q8_0), x, scale);
}

void hc_up_gate_mix_q8_0_batch(hipStream_t stream, const void * w_q8_0,
                                           const float * lo, const float * xn, float * out,
                                           size_t m, size_t n_embd, size_t n_streams,
                                           size_t cols, size_t lo_stride, float scale) {
    if (m == 0 || n_embd == 0 || n_streams == 0 || cols == 0) return;
    if (m >= 64 && n_streams == 4 && cols == 256 && (n_embd % 64) == 0) {
        const size_t ntiles = (n_embd + 31) / 32;
        const size_t mtiles = (m + 63) / 64;
        hipLaunchKernelGGL(hc_up_gate_mix_q8_0_wmma_batch_kernel<false>,
                           dim3(static_cast<unsigned int>(mtiles * ntiles)),
                           dim3(256), 0, stream, m, n_embd, n_streams, lo_stride, out,
                           w_q8_0, lo, xn, scale);
        return;
    }
    const size_t nb = cols / 32;
    const size_t d_blocks = (n_embd + 3) / 4;
    hipLaunchKernelGGL(hc_up_gate_mix_q8_0_batch_kernel,
                       dim3(static_cast<unsigned int>(m * d_blocks)), dim3(128), 0, stream,
                       m, n_embd, n_streams, nb, lo_stride, out,
                       static_cast<const kata::block_q8_0 *>(w_q8_0), lo, xn, scale);
}

void hc_up_gate_mix_f16_batch(hipStream_t stream, const void * w_f16,
                              const float * lo, const float * xn, float * out,
                              size_t m, size_t n_embd, size_t n_streams,
                              size_t cols, size_t lo_stride, float scale) {
    if (m == 0 || n_embd == 0 || n_streams == 0 || cols == 0) return;
    if (m >= 64 && n_streams == 4 && cols == 256 && (n_embd % 64) == 0) {
        const size_t ntiles = (n_embd + 31) / 32;
        const size_t mtiles = (m + 63) / 64;
        hipLaunchKernelGGL(hc_up_gate_mix_q8_0_wmma_batch_kernel<true>,
                           dim3(static_cast<unsigned int>(mtiles * ntiles)),
                           dim3(256), 0, stream, m, n_embd, n_streams, lo_stride, out,
                           w_f16, lo, xn, scale);
    }
}

void shexp_down_add_q8_0_batch(hipStream_t stream, const void * w_q8_0,
                                           const float * x, const float * d_logit, float * dst,
                                           size_t m, size_t rows, size_t cols) {
    if (m == 0 || rows == 0 || cols == 0) return;
    const size_t nb = cols / 32;
    const size_t row_blocks = (rows + 7) / 8;
    hipLaunchKernelGGL(shexp_down_add_q8_0_batch_kernel,
                       dim3(static_cast<unsigned int>(m * row_blocks)), dim3(128), 0, stream,
                       m, rows, nb, dst, static_cast<const kata::block_q8_0 *>(w_q8_0),
                       x, d_logit);
}

void attn_qkv_prep_decode(hipStream_t stream, const float * dqkv, float * dq, float * dgate,
                          float * dk_inout, const float * q_norm, const float * k_norm,
                          size_t n_head, size_t n_head_kv, size_t head_dim, size_t rotary_dim,
                          size_t pos, float theta_base, float eps,
                          const float * cos_tab, const float * sin_tab) {
    if (head_dim == 0 || head_dim > 1024) return;
    const size_t n_heads = n_head + n_head_kv;
    hipLaunchKernelGGL(attn_qkv_prep_decode_kernel,
                       dim3(static_cast<unsigned int>(n_heads)),
                       dim3(static_cast<unsigned int>(head_dim)), 0, stream,
                       dqkv, dq, dgate, dk_inout, q_norm, k_norm,
                       n_head, n_head_kv, head_dim, rotary_dim, pos, theta_base, eps,
                       cos_tab, sin_tab);
}

} // namespace kata::hip_kernels
