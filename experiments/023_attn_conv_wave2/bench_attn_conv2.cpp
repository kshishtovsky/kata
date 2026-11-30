// EXP-023: Attention Split-K Sweep (K=4,8,16,32,64), RoPE Table vs Recompute, and ShortConv Prefill Scan vs Vectorized 3-Tap
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/shortconv.h"
#include "experiments/010_harness/harness.h"

namespace {
constexpr float LOG2E = 1.4426950408889634f;

template <int SK>
__global__ void attn_decode_sk_sweep(const float * __restrict__ q, const float * __restrict__ kc,
                                     const float * __restrict__ vc, size_t kv_len, size_t n_ctx,
                                     size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale,
                                     float * __restrict__ split_scratch) {
    const size_t kvh = blockIdx.x, split = blockIdx.y;
    const size_t group = n_heads / n_kv_heads, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const size_t qh0 = kvh * group, d0 = lane, d1 = lane + 32, head_off = kvh * n_ctx * head_dim;
    float q0[8] = {}, q1[8] = {}, acc0[8] = {}, acc1[8] = {}, m_max[8], l_sum[8];
    const float sl2 = scale * LOG2E;
    for (size_t g = 0; g < group; ++g) {
        q0[g] = q[(qh0 + g) * head_dim + d0] * sl2;
        q1[g] = q[(qh0 + g) * head_dim + d1] * sl2;
        m_max[g] = -1e30f; l_sum[g] = 0.0f;
    }
    for (size_t t = split * 4 + wave; t < kv_len; t += SK * 4) {
        const float * kh = kc + head_off + t * head_dim, * vh = vc + head_off + t * head_dim;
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
            float * dst = split_scratch + ((kvh * SK + split) * group + g) * stride;
            if (lane == 0) { dst[0] = mt; dst[1] = lt; } dst[2 + d0] = a0; dst[2 + d1] = a1;
        }
    }
}

template <int SK>
__global__ void attn_reduce_sweep(const float * __restrict__ split_scratch, size_t n_heads,
                                  size_t n_kv_heads, size_t head_dim, float * __restrict__ out) {
    const size_t kvh = blockIdx.x, group = n_heads / n_kv_heads, d = threadIdx.x, stride = head_dim + 2;
    for (size_t g = 0; g < group; ++g) {
        float mt = -1e30f;
        for (int s = 0; s < SK; ++s) {
            const float * src = split_scratch + ((kvh * SK + s) * group + g) * stride;
            if (src[1] > 0.0f && src[0] > mt) mt = src[0];
        }
        float lt = 0.0f, acc = 0.0f;
        for (int s = 0; s < SK; ++s) {
            const float * src = split_scratch + ((kvh * SK + s) * group + g) * stride;
            if (src[1] > 0.0f) { const float aw = exp2f(src[0] - mt); lt += src[1] * aw; acc += src[2 + d] * aw; }
        }
        out[(kvh * group + g) * head_dim + d] = (lt > 0.0f) ? (acc / lt) : 0.0f;
    }
}

// H23b: RoPE Recompute (powf+sincosf) vs Precomputed Table
__global__ void rope_recompute_k(float * __restrict__ x, size_t n_heads, size_t head_dim, size_t pos, float base) {
    const size_t h = blockIdx.x, lane = threadIdx.x & 31, half = head_dim >> 1;
    float * v = x + h * head_dim;
    float freq = powf(base, -2.0f * static_cast<float>(lane) / static_cast<float>(head_dim));
    float s, c; sincosf(static_cast<float>(pos) * freq, &s, &c);
    float v0 = v[lane], v1 = v[lane + half];
    v[lane] = v0 * c - v1 * s; v[lane + half] = v0 * s + v1 * c;
}
__global__ void rope_table_k(float * __restrict__ x, const float * __restrict__ cos_tab,
                             const float * __restrict__ sin_tab, size_t head_dim, size_t pos) {
    const size_t h = blockIdx.x, lane = threadIdx.x & 31, half = head_dim >> 1;
    float * v = x + h * head_dim;
    float c = cos_tab[pos * half + lane], s = sin_tab[pos * half + lane];
    float v0 = v[lane], v1 = v[lane + half];
    v[lane] = v0 * c - v1 * s; v[lane + half] = v0 * s + v1 * c;
}
} // namespace

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const size_t n_head = 32, n_kv = 8, hd = 64, n_ctx = 8192;
    float * dq, * dkc, * dvc, * dout, * dspl, * dcos, * dsin;
    (void)hipMalloc(&dq, n_head * hd * 4); (void)hipMalloc(&dkc, n_kv * n_ctx * hd * 4);
    (void)hipMalloc(&dvc, n_kv * n_ctx * hd * 4); (void)hipMalloc(&dout, n_head * hd * 4);
    (void)hipMalloc(&dspl, n_kv * 64 * 4 * (hd + 2) * 4);
    (void)hipMalloc(&dcos, n_ctx * 32 * 4); (void)hipMalloc(&dsin, n_ctx * 32 * 4);
    (void)hipMemset(dq, 1, n_head * hd * 4); (void)hipMemset(dkc, 1, n_kv * n_ctx * hd * 4); (void)hipMemset(dvc, 1, n_kv * n_ctx * hd * 4);

    auto run_sk = [&](int sk) {
        return exp_harness::bench_hip_ms(st, 3, 15, [&]() {
            for (int l = 0; l < 10; ++l) {
                if (sk == 4) { hipLaunchKernelGGL(attn_decode_sk_sweep<4>, dim3(n_kv,4), dim3(128), 0, st, dq, dkc, dvc, n_ctx, n_ctx, n_head, n_kv, hd, 0.125f, dspl); hipLaunchKernelGGL(attn_reduce_sweep<4>, dim3(n_kv), dim3(hd), 0, st, dspl, n_head, n_kv, hd, dout); }
                else if (sk == 8) { hipLaunchKernelGGL(attn_decode_sk_sweep<8>, dim3(n_kv,8), dim3(128), 0, st, dq, dkc, dvc, n_ctx, n_ctx, n_head, n_kv, hd, 0.125f, dspl); hipLaunchKernelGGL(attn_reduce_sweep<8>, dim3(n_kv), dim3(hd), 0, st, dspl, n_head, n_kv, hd, dout); }
                else if (sk == 16) { hipLaunchKernelGGL(attn_decode_sk_sweep<16>, dim3(n_kv,16), dim3(128), 0, st, dq, dkc, dvc, n_ctx, n_ctx, n_head, n_kv, hd, 0.125f, dspl); hipLaunchKernelGGL(attn_reduce_sweep<16>, dim3(n_kv), dim3(hd), 0, st, dspl, n_head, n_kv, hd, dout); }
                else if (sk == 32) { hipLaunchKernelGGL(attn_decode_sk_sweep<32>, dim3(n_kv,32), dim3(128), 0, st, dq, dkc, dvc, n_ctx, n_ctx, n_head, n_kv, hd, 0.125f, dspl); hipLaunchKernelGGL(attn_reduce_sweep<32>, dim3(n_kv), dim3(hd), 0, st, dspl, n_head, n_kv, hd, dout); }
                else { hipLaunchKernelGGL(attn_decode_sk_sweep<64>, dim3(n_kv,64), dim3(128), 0, st, dq, dkc, dvc, n_ctx, n_ctx, n_head, n_kv, hd, 0.125f, dspl); hipLaunchKernelGGL(attn_reduce_sweep<64>, dim3(n_kv), dim3(hd), 0, st, dspl, n_head, n_kv, hd, dout); }
            }
        });
    };
    auto k4 = run_sk(4), k8 = run_sk(8), k16 = run_sk(16), k32 = run_sk(32), k64 = run_sk(64);
    std::printf("H23a Attn Split-K @8192 (x10): K=4 %.3f | K=8 %.3f | K=16 %.3f | K=32 %.3f | K=64 %.3f ms\n",
                k4.median, k8.median, k16.median, k32.median, k64.median);

    auto r_recomp = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < 10; ++l) hipLaunchKernelGGL(rope_recompute_k, dim3(n_head), dim3(32), 0, st, dq, n_head, hd, 1000, 10000.0f);
    });
    auto r_table = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < 10; ++l) hipLaunchKernelGGL(rope_table_k, dim3(n_head), dim3(32), 0, st, dq, dcos, dsin, hd, 1000);
    });
    std::printf("H23b RoPE (x10): recompute=%.4f ms vs table=%.4f ms\n", r_recomp.median, r_table.median);

    // H23c: CPU shortconv_prefill (m=512, nc=2048): scalar causal scan vs kata::shortconv_bx + shortconv_conv
    const size_t m = 512, nc = 2048;
    std::vector<float> bcx(m * 3 * nc, 0.5f), bx((m + 2) * nc, 0.0f), kern(nc * 3, 0.2f), out(m * nc);
    auto c_scan = exp_harness::bench_cpu_ms(2, 10, [&]() {
        for (size_t i = 0; i < m; ++i) {
            const float * b = &bcx[i * 3 * nc], * c = b + nc, * x = b + 2 * nc;
            for (size_t e = 0; e < nc; ++e) {
                float cur = b[e] * x[e];
                float p1 = (i >= 1) ? bcx[(i-1)*3*nc + e] * bcx[(i-1)*3*nc + 2*nc + e] : 0.0f;
                float p2 = (i >= 2) ? bcx[(i-2)*3*nc + e] * bcx[(i-2)*3*nc + 2*nc + e] : 0.0f;
                out[i * nc + e] = c[e] * (kern[e*3]*p2 + kern[e*3+1]*p1 + kern[e*3+2]*cur);
            }
        }
    });
    auto c_vec = exp_harness::bench_cpu_ms(2, 10, [&]() {
        kata::shortconv_bx(bcx.data(), bx.data() + 2 * nc, m, nc);
        kata::shortconv_conv(bx.data() + 2 * nc, bcx.data(), m, nc, 3, kern.data(), out.data());
    });
    std::printf("H23c CPU ShortConv prefill (m=512): scalar_scan=%.2f ms vs vec_3tap=%.2f ms (%.2fx)\n",
                c_scan.median, c_vec.median, c_scan.median / c_vec.median);

    FILE * jf = std::fopen("E:/pet/kata/experiments/023_attn_conv_wave2/results.json", "w");
    std::fprintf(jf, "{\n  \"sk4_ms\": %.3f, \"sk8_ms\": %.3f, \"sk16_ms\": %.3f, \"sk32_ms\": %.3f, \"sk64_ms\": %.3f,\n"
                     "  \"rope_recompute_ms\": %.4f, \"rope_table_ms\": %.4f,\n"
                     "  \"conv_prefill_scan_ms\": %.2f, \"conv_prefill_vec_ms\": %.2f\n}\n",
                 k4.median, k8.median, k16.median, k32.median, k64.median,
                 r_recomp.median, r_table.median, c_scan.median, c_vec.median);
    std::fclose(jf);
    return 0;
}
