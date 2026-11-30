// Staging copy of the Wave-1/2 kernels from experiments/031_wave2_stacked,
// renamed with the k2_ prefix for integration into src/hip/hip_kernels.hip.
// Helpers f16_dev / scale_min_dev / sdot4_dev are provided by hip_kernels.hip.
namespace {

// Standalone copies of the helpers already present in hip_kernels.hip; when this
// file is pasted into the production .hip these definitions are dropped.
#ifndef KATA_PORT_HELPERS_READY
#define KATA_PORT_HELPERS_READY
__device__ inline float f16_dev(unsigned short h) {
    const unsigned int s = (h & 0x8000u) << 16;
    const unsigned int e = (h >> 10) & 0x1fu;
    unsigned int m = h & 0x03ffu;
    unsigned int bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else { int sh = 0; while ((m & 0x0400u) == 0) { m <<= 1; ++sh; } m &= 0x03ffu;
               bits = s | (static_cast<unsigned int>(113 - sh) << 23) | (m << 13); }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e - 15 + 127) << 23) | (m << 13);
    return __uint_as_float(bits);
}
__device__ inline void scale_min_dev(int j, const unsigned char * q, unsigned char * d, unsigned char * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = static_cast<unsigned char>((q[j+4] & 0x0f) | ((q[j-4] >> 6) << 4));
           *m = static_cast<unsigned char>((q[j+4] >> 4) | ((q[j] >> 6) << 4)); }
}
__device__ __forceinline__ int sdot4_dev(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
}
#endif

constexpr float K2_LOG2E = 1.4426950408889634f;

struct K2MoeScratch {
    float logits[256];
    const void * w_gu[32];
    const void * x_gu[32];
    float * out_gu[32];
    const void * w_d[16];
    const void * x_d[16];
    float * out_d[16];
    float weights[16];
};

__global__ void k2_gemv_q4_K_ilp4_ptrs(const void * const * w_ptrs, const void * const * x_ptrs,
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
        // block_q8_K::qs starts at byte 4, so uint4 loads from it are misaligned
        // and fault on gfx1100; use 4-byte aligned dword loads instead.
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0), * qw2 = reinterpret_cast<const unsigned int *>(&v1);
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

__global__ void k2_gemv_q4_K_sk2(const kata::block_q4_K * __restrict__ base,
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
        // block_q8_K::qs starts at byte 4, so uint4 loads from it are misaligned
        // and fault on gfx1100; use 4-byte aligned dword loads instead.
        const unsigned int * qw = reinterpret_cast<const unsigned int *>(&v0), * qw2 = reinterpret_cast<const unsigned int *>(&v1);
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

__global__ void k2_moe_router_gemv_64(size_t n_expert, size_t n_embd, const float * __restrict__ gate_inp,
                                       const float * __restrict__ d_in, K2MoeScratch * sc) {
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

__global__ void k2_moe_topk_wave64(size_t n_expert, size_t nu, size_t n_embd, size_t n_ff_exp,
                                    const float * __restrict__ exp_b, const void * const * g_ptrs,
                                    const void * const * u_ptrs, const void * const * d_ptrs,
                                    const void * d_aq, float * d_gu, float * d_down, void * d_aq_d, K2MoeScratch * sc) {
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

__global__ void k2_moe_silu_q8_opt(float * __restrict__ d_gu, kata::block_q8_K * __restrict__ d_aq_d, size_t n_ff_exp) {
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

__global__ void k2_moe_combine_opt(const K2MoeScratch * sc, size_t nu, size_t cols, float * __restrict__ dst) {
    const size_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (size_t i = 0; i < nu; ++i) s += sc->weights[i] * sc->out_d[i][c];
    dst[c] = s;
}

__global__ void k2_add_rms_norm_q8_K_wave32(float * __restrict__ x_inout, const float * __restrict__ add_src,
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
            // 4-byte aligned stores: qs starts at offset 4 inside block_q8_K,
            // so an int2/uint64 store here is misaligned and faults on gfx1100.
            *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8) = 0;
            *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8 + 4) = 0;
            if (lane < 16) out_q8_K[bi].bsums[lane] = 0; continue;
        }
        const float isc = -127.0f / maxv; int8_t q8[8]; int sum8 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { int q = __float2int_rn(isc*vals[k]); q = max(-128, min(127, q)); q8[k] = static_cast<int8_t>(q); sum8 += q; }
        uint64_t pk = 0; __builtin_memcpy(&pk, q8, 8);
        *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8) = static_cast<uint32_t>(pk);
        *reinterpret_cast<uint32_t *>(out_q8_K[bi].qs + lane * 8 + 4) = static_cast<uint32_t>(pk >> 32);
        int ps = sum8 + __shfl_xor_sync(0xffffffffull, sum8, 1);
        if ((lane & 1) == 0) out_q8_K[bi].bsums[lane >> 1] = static_cast<int16_t>(ps);
        if (lane == 0) out_q8_K[bi].d = 1.0f / isc;
    }
}

__global__ void k2_qk_rms_norm_rope_fused(float * __restrict__ q, float * __restrict__ k,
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

__global__ void k2_shortconv_step_q8_K(const float * __restrict__ b, const float * __restrict__ c,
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

__global__ void k2_attn_decode_opt_splitk(const float * __restrict__ q, const float * __restrict__ kc,
                                           const float * __restrict__ vc, size_t kv_len, size_t n_ctx,
                                           size_t n_heads, size_t n_kv, size_t hd, float scale, float * __restrict__ spl) {
    const size_t kvh = blockIdx.x, split = blockIdx.y, group = n_heads/n_kv, lane = threadIdx.x&31, wave = threadIdx.x>>5;
    const size_t qh0 = kvh*group, d0 = lane, d1 = lane+32, hoff = kvh*n_ctx*hd;
    float q0[8]={}, q1[8]={}, acc0[8]={}, acc1[8]={}, m_max[8], l_sum[8]; const float sl2 = scale*K2_LOG2E;
    for (size_t g=0;g<group;++g) { q0[g]=q[(qh0+g)*hd+d0]*sl2; q1[g]=q[(qh0+g)*hd+d1]*sl2; m_max[g]=-1e30f; l_sum[g]=0; }
    for (size_t t = split*4+wave; t < kv_len; t += 32*4) {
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
            float * dst = spl + ((kvh*32+split)*group+g)*st;
            if(lane==0){dst[0]=mt; dst[1]=lt;} dst[2+d0]=a0; dst[2+d1]=a1;
        }
    }
}

__global__ void k2_attn_decode_opt_reduce(const float * __restrict__ spl, size_t nh, size_t nkv, size_t hd, float * __restrict__ out) {
    const size_t kvh=blockIdx.x, group=nh/nkv, d=threadIdx.x, st=hd+2;
    for(size_t g=0;g<group;++g){
        float mt=-1e30f; for(int s=0;s<32;++s){ const float*src=spl+((kvh*32+s)*group+g)*st; if(src[1]>0&&src[0]>mt) mt=src[0]; }
        float lt=0,acc=0; for(int s=0;s<32;++s){ const float*src=spl+((kvh*32+s)*group+g)*st; if(src[1]>0){ float aw=exp2f(src[0]-mt); lt+=src[1]*aw; acc+=src[2+d]*aw; } }
        out[(kvh*group+g)*hd+d]=(lt>0)?(acc/lt):0;
    }
}

__global__ void k2_argmax_s1(const float * __restrict__ l, size_t n, float * bv, uint32_t * bi) {
    float b_v=-1e38f; uint32_t b_i=0;
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) if(l[i]>b_v){b_v=l[i];b_i=i;}
    for(int o=16;o>0;o>>=1){ float ov=__shfl_xor_sync(0xffffffffull,b_v,o); uint32_t oi=__shfl_xor_sync(0xffffffffull,b_i,o); if(ov>b_v||(ov==b_v&&oi<b_i)){b_v=ov;b_i=oi;} }
    __shared__ float sv[8]; __shared__ uint32_t si[8]; int w=threadIdx.x>>5, ln=threadIdx.x&31;
    if(ln==0){sv[w]=b_v;si[w]=b_i;} __syncthreads();
    if(w==0){ float v=(ln<8)?sv[ln]:-1e38f; uint32_t ix=(ln<8)?si[ln]:0; for(int o=4;o>0;o>>=1){ float ov=__shfl_xor_sync(0xffffffffull,v,o); uint32_t oi=__shfl_xor_sync(0xffffffffull,ix,o); if(ov>v||(ov==v&&oi<ix)){v=ov;ix=oi;} } if(ln==0){bv[blockIdx.x]=v;bi[blockIdx.x]=ix;} }
}
__global__ void k2_argmax_s2(const float * bv, const uint32_t * bi, size_t nb, uint32_t * out) {
    int ln=threadIdx.x&31; float v=-1e38f; uint32_t ix=0;
    for(size_t i=ln;i<nb;i+=32) if(bv[i]>v){v=bv[i];ix=bi[i];}
    for(int o=16;o>0;o>>=1){ float ov=__shfl_xor_sync(0xffffffffull,v,o); uint32_t oi=__shfl_xor_sync(0xffffffffull,ix,o); if(ov>v||(ov==v&&oi<ix)){v=ov;ix=oi;} }
    if(ln==0) *out=ix;
}

} // namespace
