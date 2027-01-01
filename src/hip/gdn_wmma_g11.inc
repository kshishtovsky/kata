// Derived from Strata/Carnelian engine/src/q4lite/q4_gdn_wmma_g11.inc
// (gfx11 chunked GDN WMMA) with kata adaptations: pairing, state layout,
// z stride, direct FP32 output and double-FP16 split/scale.
//
// MIT License
// Copyright (c) 2026 Imdad Ismail and the Carnelian contributors
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
constexpr int GW_S = 128;
constexpr int GW_HK = 16;
constexpr int GW_HV = 32;
constexpr int GW_C = 2 * GW_HK * GW_S + GW_HV * GW_S;
constexpr int GW_VPK = GW_HV / GW_HK;
constexpr int GW_CK = 16;
constexpr int GW_NW = GW_S / 16;
constexpr int GW_KP = GW_S + 8;
constexpr int GW_AHEAD = 3;
constexpr float GW_SC = 8.0f;
constexpr float GW_INV2 = 1.0f / (GW_SC * GW_SC);
typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));
#define GW_QH(vh) ((vh) % GW_HK)
#define GW_VH(qh, j) ((qh) + (j) * GW_HK)

__device__ __forceinline__ gw_f8 gw_mma(gw_h16 a, gw_h16 b, gw_f8 c) {
#if KATA_HAS_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
struct GwSel { unsigned even, odd; };
__device__ __forceinline__ GwSel gw_sel(int hi) {
    return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u};
}
template <bool Scale>
__device__ __forceinline__ void gw_acc_to_b2(gw_f8 x, GwSel ps, gw_h16 &bh, gw_h16 &bl) {
    unsigned wh[8], wl[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float x0 = (Scale ? x[2 * m] * GW_SC : x[2 * m]);
        const float x1 = (Scale ? x[2 * m + 1] * GW_SC : x[2 * m + 1]);
        const gw_h2 ph = {(_Float16)x0, (_Float16)x1};
        const gw_h2 pl = {(_Float16)(x0 - (float)ph[0]), (_Float16)(x1 - (float)ph[1])};
        const unsigned oh = __builtin_bit_cast(unsigned, ph);
        const unsigned ol = __builtin_bit_cast(unsigned, pl);
#if KATA_HAS_WMMA
        const unsigned xh = __builtin_amdgcn_permlanex16(oh, oh, 0x76543210u, 0xfedcba98u, false, false);
        const unsigned xl = __builtin_amdgcn_permlanex16(ol, ol, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned xh = oh, xl = ol;
#endif
        wh[2 * m] = __builtin_amdgcn_perm(xh, oh, ps.even);
        wh[2 * m + 1] = __builtin_amdgcn_perm(xh, oh, ps.odd);
        wl[2 * m] = __builtin_amdgcn_perm(xl, ol, ps.even);
        wl[2 * m + 1] = __builtin_amdgcn_perm(xl, ol, ps.odd);
    }
    bh = __builtin_bit_cast(gw_h16, wh);
    bl = __builtin_bit_cast(gw_h16, wl);
}
__device__ __forceinline__ gw_h16 gw_ld(const _Float16 *p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p), b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gw_h16, ab);
}
__device__ __forceinline__ void gw_lds_wait() {
#if KATA_HAS_WMMA
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
__device__ __forceinline__ void gw_lds_barrier() {
#if KATA_HAS_WMMA
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__global__ void gdn_gw_ab_kernel(const float *__restrict__ alpha, const float *__restrict__ beta,
                                 const float *__restrict__ dt_bias, const float *__restrict__ ssm_a,
                                 float *__restrict__ gate, float *__restrict__ beta_out,
                                 size_t m, size_t hv, size_t ab) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m * hv) return;
    const size_t t = i / hv, vh = i - t * hv;
    const float al = alpha[t * ab + vh] + dt_bias[vh];
    const float sp = (al > 20.0f) ? al : log1pf(expf(al));
    gate[i] = ssm_a[vh] * sp;
    beta_out[i] = 1.0f / (1.0f + expf(-beta[t * ab + vh]));
}

__global__ void __launch_bounds__(32 * GW_VPK) gdn_wmma_prep_kernel(
        const float *__restrict__ h, const float *__restrict__ gate,
        const float *__restrict__ beta, _Float16 *__restrict__ tp, int64_t T) {
    __shared__ float sa[GW_VPK][GW_CK * GW_CK], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    const int qh = blockIdx.x, ch = blockIdx.y;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = GW_VH(qh, w);
    const int64_t t0 = static_cast<int64_t>(ch) * GW_CK;
    gw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < T;
        const float *ht = h + (ok ? t0 + c : 0) * GW_C;
#pragma unroll
        for (int j = 0; j < GW_S / 16; ++j) {
            gw_h16 kah, kal, qah, qal;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const gw_f4 k4 = *reinterpret_cast<const gw_f4 *>(ht + GW_HK * GW_S + qh * GW_S + 16 * j + 4 * i);
                const gw_f4 q4 = *reinterpret_cast<const gw_f4 *>(ht + qh * GW_S + 16 * j + 4 * i);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float kv = (ok ? k4[e] : 0.0f) * GW_SC;
                    const float qv = (ok ? q4[e] : 0.0f) * GW_SC;
                    const _Float16 kh = (_Float16)kv, qh_ = (_Float16)qv;
                    kah[4 * i + e] = kh;
                    kal[4 * i + e] = (_Float16)(kv - (float)kh);
                    qah[4 * i + e] = qh_;
                    qal[4 * i + e] = (_Float16)(qv - (float)qh_);
                }
            }
            kk = gw_mma(kah, kah, kk);
            kk = gw_mma(kah, kal, kk);
            kk = gw_mma(kal, kah, kk);
            qk = gw_mma(qah, kah, qk);
            qk = gw_mma(qah, kal, qk);
            qk = gw_mma(qal, kah, qk);
        }
        #pragma unroll
        for (int v = 0; v < 8; ++v) { kk[v] *= GW_INV2; qk[v] *= GW_INV2; }
    }
    if (l < GW_CK) {
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * GW_HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * GW_HV + vh] : 0.0f;
    }
    gw_lds_wait();
    constexpr int TP_STRIDE = GW_CK * GW_CK;
    _Float16 *out = tp + ((int64_t)ch * GW_HV + vh) * (4 * TP_STRIDE);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[w][t * GW_CK + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        const float pv = (c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f) * GW_SC;
        const _Float16 ph = (_Float16)pv;
        out[2 * TP_STRIDE + t * GW_CK + c] = ph;
        out[3 * TP_STRIDE + t * GW_CK + c] = (_Float16)(pv - (float)ph);
    }
    gw_lds_wait();
    if (l < GW_CK) {
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            const float vs = v * GW_SC;
            const _Float16 th = (_Float16)vs;
            out[t * GW_CK + c] = th;
            out[TP_STRIDE + t * GW_CK + c] = (_Float16)(vs - (float)th);
        }
    }
}

struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp, tp1;
};
__device__ __forceinline__ void gw_load(GwChunk &in, const float *__restrict__ h,
                                        const float *__restrict__ gate, const float *__restrict__ beta,
                                        const unsigned *__restrict__ tp, int64_t t0, int64_t T,
                                        int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const float *ht = h + (t0 + t < T ? t0 + t : T - 1) * GW_C;
    const size_t tp_base = ((size_t)(t0 / GW_CK) * GW_HV + vh) * (2 * GW_CK * GW_CK);
    in.tp = tp[tp_base + threadIdx.x];
    in.tp1 = tp[tp_base + threadIdx.x + 256];
    in.k0 = *reinterpret_cast<const gw_f4 *>(ht + GW_HK * GW_S + qh * GW_S + r);
    in.k1 = *reinterpret_cast<const gw_f4 *>(ht + GW_HK * GW_S + qh * GW_S + r + 4);
    in.q0 = *reinterpret_cast<const gw_f4 *>(ht + qh * GW_S + r);
    in.q1 = *reinterpret_cast<const gw_f4 *>(ht + qh * GW_S + r + 4);
    in.v0 = *reinterpret_cast<const gw_f4 *>(ht + 2 * GW_HK * GW_S + vh * GW_S + r);
    in.v1 = *reinterpret_cast<const gw_f4 *>(ht + 2 * GW_HK * GW_S + vh * GW_S + r + 4);
    if (threadIdx.x < GW_CK) {
        const int64_t tl = t0 + threadIdx.x < T ? t0 + threadIdx.x : T - 1;
        in.g = gate[tl * GW_HV + vh];
        in.b = beta[tl * GW_HV + vh];
    }
}
__device__ __forceinline__ unsigned gw_touch(const float *__restrict__ h, const float *__restrict__ z,
                                             int64_t t0, int64_t T, int vh, int qh, int64_t zs) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const float *p = kind == 0 ? h + (t0 + t) * GW_C + GW_HK * GW_S + qh * GW_S
                    : kind == 1 ? h + (t0 + t) * GW_C + qh * GW_S
                    : kind == 2 ? h + (t0 + t) * GW_C + 2 * GW_HK * GW_S + vh * GW_S
                                : z + (t0 + t) * zs + vh * GW_S;
    return __float_as_uint(p[32 * (part & 3)]);
}

__global__ void __launch_bounds__(GW_NW * 32) gdn_wmma_scan_kernel(
        float *__restrict__ state, const float *__restrict__ h,
        const float *__restrict__ gate, const float *__restrict__ beta,
        const float *__restrict__ z, const float *__restrict__ gamma,
        const unsigned *__restrict__ tp, float eps, float *__restrict__ out,
        int64_t T, int64_t zs) {
    __shared__ __attribute__((aligned(16))) _Float16 skh[GW_CK * GW_KP], skl[GW_CK * GW_KP],
        sqh[GW_CK * GW_KP], sql[GW_CK * GW_KP], skth[GW_S * GW_CK], sktl[GW_S * GW_CK],
        stp[4 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * GW_S], so[GW_CK * GW_S],
        sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[GW_S];
    constexpr int TP_STRIDE = GW_CK * GW_CK;
    const _Float16 *th_ = stp, *tl_ = stp + TP_STRIDE;
    const _Float16 *ph_ = stp + 2 * TP_STRIDE, *pl_ = stp + 3 * TP_STRIDE;
    const int vh = blockIdx.x, qh = GW_QH(vh), w = threadIdx.x >> 5, l = threadIdx.x & 31,
              c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const GwSel ps = gw_sel(hi);
    float *sh = state + (size_t)vh * GW_S * GW_S;
    gw_f8 s[GW_S / 16];
#pragma unroll
    for (int j = 0; j < GW_S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = sh[col * GW_S + (16 * j + 2 * v + hi)];
    if (threadIdx.x < GW_S) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float)GW_S);
    GwChunk cur;
    gw_load(cur, h, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float *o = &so[st * GW_S + sr];
        float *dst = out + (c0 + st) * (GW_HV * GW_S) + vh * GW_S + sr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float zv = (i < 4 ? z0[i] : z1[i - 4]);
            dst[i] = o[i] / (1.0f + __expf(-zv));
        }
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {
            gw_h8 kh, kl, qq, ql;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float kf = (i < 4 ? cur.k0[i] : cur.k1[i - 4]) * GW_SC;
                const float qf = (i < 4 ? cur.q0[i] : cur.q1[i - 4]) * GW_SC;
                const _Float16 hk = (_Float16)kf, hq = (_Float16)qf;
                kh[i] = hk;
                kl[i] = (_Float16)(kf - (float)hk);
                qq[i] = hq;
                ql[i] = (_Float16)(qf - (float)hq);
                skth[(sr + i) * GW_CK + st] = kh[i];
                sktl[(sr + i) * GW_CK + st] = kl[i];
            }
            *reinterpret_cast<uint4 *>(&skh[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4 *>(&skl[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kl);
            *reinterpret_cast<uint4 *>(&sqh[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            *reinterpret_cast<uint4 *>(&sql[st * GW_KP + sr]) = __builtin_bit_cast(uint4, ql);
            *reinterpret_cast<gw_f4 *>(&sv[st * GW_S + sr]) = cur.v0;
            *reinterpret_cast<gw_f4 *>(&sv[st * GW_S + sr + 4]) = cur.v1;
            unsigned *stpw = reinterpret_cast<unsigned *>(stp);
            stpw[threadIdx.x] = cur.tp;
            stpw[threadIdx.x + 256] = cur.tp1;
            if (threadIdx.x < GW_CK) {
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T) gw_load(cur, h, gate, beta, tp, t0 + GW_CK, T, vh, qh);
        const unsigned touch_now = gw_touch(h, z, t0 + GW_AHEAD * GW_CK, T, vh, qh, zs);
        gw_lds_barrier();
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = (t0 + st < T) ? t0 + st : T - 1;
            z0 = *reinterpret_cast<const gw_f4 *>(z + tz * zs + vh * GW_S + sr);
            z1 = *reinterpret_cast<const gw_f4 *>(z + tz * zs + vh * GW_S + sr + 4);
        }
        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < GW_S / 16; ++j) {
            gw_h16 bh, bl;
            gw_acc_to_b2<true>(s[j], ps, bh, bl);
            const gw_h16 khv = gw_ld(skh + c * GW_KP + 16 * j);
            const gw_h16 klv = gw_ld(skl + c * GW_KP + 16 * j);
            const gw_h16 qhv = gw_ld(sqh + c * GW_KP + 16 * j);
            const gw_h16 qlv = gw_ld(sql + c * GW_KP + 16 * j);
            x = gw_mma(khv, bh, x);
            x = gw_mma(khv, bl, x);
            x = gw_mma(klv, bh, x);
            qs = gw_mma(qhv, bh, qs);
            qs = gw_mma(qhv, bl, qs);
            qs = gw_mma(qlv, bh, qs);
        }
        #pragma unroll
        for (int v = 0; v < 8; ++v) { x[v] *= GW_INV2; qs[v] *= GW_INV2; }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * GW_S + col] - __expf(sg[t]) * x[v]);
        }
        gw_h16 yh, yl;
        gw_acc_to_b2<true>(y, ps, yh, yl);
        const gw_h16 thv = gw_ld(th_ + c * GW_CK), tlv = gw_ld(tl_ + c * GW_CK);
        gw_f8 d = gw_mma(thv, yh, gw_f8{});
        d = gw_mma(thv, yl, d);
        d = gw_mma(tlv, yh, d);
        #pragma unroll
        for (int v = 0; v < 8; ++v) d[v] *= GW_INV2;
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        gw_h16 dh, dl;
        gw_acc_to_b2<true>(d, ps, dh, dl);
        const gw_h16 phv = gw_ld(ph_ + c * GW_CK), plv = gw_ld(pl_ + c * GW_CK);
        gw_f8 oadd = gw_mma(phv, dh, gw_f8{});
        oadd = gw_mma(phv, dl, oadd);
        oadd = gw_mma(plv, dh, oadd);
        #pragma unroll
        for (int v = 0; v < 8; ++v) o[v] += oadd[v] * GW_INV2;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        gw_h16 dbh, dbl;
        gw_acc_to_b2<true>(dd, ps, dbh, dbl);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < GW_S / 16; ++j) {
            const gw_h16 khv = gw_ld(skth + (16 * j + c) * GW_CK);
            const gw_h16 klv = gw_ld(sktl + (16 * j + c) * GW_CK);
            gw_f8 upd = gw_mma(khv, dbh, gw_f8{});
            upd = gw_mma(khv, dbl, upd);
            upd = gw_mma(klv, dbh, upd);
            #pragma unroll
            for (int v = 0; v < 8; ++v) s[j][v] = s[j][v] * eg + upd[v] * GW_INV2;
        }
        gw_lds_barrier();
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4 *>(&sn[t * GW_NW]);
            const gw_f4 n1 = *reinterpret_cast<const gw_f4 *>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * GW_S + col] = o[v] * rsqrtf(ss * (1.0f / GW_S) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw_lds_barrier();
    store_rows((T - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < GW_S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) sh[col * GW_S + (16 * j + 2 * v + hi)] = s[j][v];
}
