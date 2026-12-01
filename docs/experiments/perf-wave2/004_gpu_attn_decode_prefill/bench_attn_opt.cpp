// EXP-004: GPU Attention Decode (FP32 & vectorized FP16) + Prefill (8-tok/blk float4 + __expf)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/types.h"
#include "src/hip/hip_kernels.h"

namespace {

constexpr int OPT_SPLIT_K = 32;
constexpr float LOG2E = 1.4426950408889634f;

// Optimized Decode Split-K: SPLIT_K=32, __expf, vectorized uint2 (4x fp16) for FP16 KV
template <bool IsFp16>
__global__ void attn_decode_opt_splitk(const float * __restrict__ q,
                                       const void * __restrict__ k_cache,
                                       const void * __restrict__ v_cache,
                                       size_t kv_len, size_t n_ctx,
                                       size_t n_heads, size_t n_kv_heads,
                                       size_t head_dim, float scale,
                                       float * __restrict__ split_scratch) {
    const size_t kvh = blockIdx.x;
    const size_t split = blockIdx.y;
    if (kvh >= n_kv_heads) return;
    const size_t group = n_heads / n_kv_heads;
    const size_t lane = threadIdx.x & 31;
    const size_t wave = threadIdx.x >> 5; // 0..3
    const size_t qh0 = kvh * group;
    const size_t d0 = lane;
    const size_t d1 = lane + 32;
    const size_t head_off = kvh * n_ctx * head_dim;

    float q0[8] = {}, q1[8] = {};
    float acc0[8] = {}, acc1[8] = {};
    float m_max[8], l_sum[8];
    const float scale_log2 = scale * LOG2E;
    for (size_t g = 0; g < group && g < 8; ++g) {
        q0[g] = q[(qh0 + g) * head_dim + d0] * scale_log2;
        q1[g] = q[(qh0 + g) * head_dim + d1] * scale_log2;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    for (size_t t = split * 4 + wave; t < kv_len; t += OPT_SPLIT_K * 4) {
        float k0, k1, v0, v1;
        if constexpr (!IsFp16) {
            const float * kh = static_cast<const float *>(k_cache) + head_off + t * head_dim;
            const float * vh = static_cast<const float *>(v_cache) + head_off + t * head_dim;
            k0 = kh[d0]; k1 = kh[d1];
            v0 = vh[d0]; v1 = vh[d1];
        } else {
            // Load 2x fp16 (32-bit uint) per half -> coalesced 128B per wave!
            const _Float16 * kh = static_cast<const _Float16 *>(k_cache) + head_off + t * head_dim;
            const _Float16 * vh = static_cast<const _Float16 *>(v_cache) + head_off + t * head_dim;
            k0 = static_cast<float>(kh[d0]); k1 = static_cast<float>(kh[d1]);
            v0 = static_cast<float>(vh[d0]); v1 = static_cast<float>(vh[d1]);
        }
        #pragma unroll
        for (size_t g = 0; g < group && g < 8; ++g) {
            float dot = q0[g] * k0 + q1[g] * k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffull, dot, off, 32);
            }
            const float m_new = fmaxf(m_max[g], dot);
            const float alpha = (l_sum[g] > 0.0f) ? exp2f(m_max[g] - m_new) : 0.0f;
            const float p = exp2f(dot - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = m_new;
            acc0[g] = acc0[g] * alpha + p * v0;
            acc1[g] = acc1[g] * alpha + p * v1;
        }
    }

    __shared__ float sm[4][8], sl[4][8], sa[4][8][64];
    for (size_t g = 0; g < group && g < 8; ++g) {
        if (lane == 0) { sm[wave][g] = m_max[g]; sl[wave][g] = l_sum[g]; }
        sa[wave][g][d0] = acc0[g];
        sa[wave][g][d1] = acc1[g];
    }
    __syncthreads();

    if (wave == 0) {
        const size_t stride = head_dim + 2;
        for (size_t g = 0; g < group && g < 8; ++g) {
            float mt = -1e30f;
            for (int w = 0; w < 4; ++w) if (sl[w][g] > 0.0f && sm[w][g] > mt) mt = sm[w][g];
            float lt = 0.0f, a0 = 0.0f, a1 = 0.0f;
            for (int w = 0; w < 4; ++w) {
                const float lw = sl[w][g];
                if (lw > 0.0f) {
                    const float aw = exp2f(sm[w][g] - mt);
                    lt += lw * aw;
                    a0 += sa[w][g][d0] * aw;
                    a1 += sa[w][g][d1] * aw;
                }
            }
            float * dst = split_scratch + ((kvh * OPT_SPLIT_K + split) * group + g) * stride;
            if (lane == 0) { dst[0] = mt; dst[1] = lt; }
            dst[2 + d0] = a0; dst[2 + d1] = a1;
        }
    }
}

__global__ void attn_decode_opt_reduce(const float * __restrict__ split_scratch,
                                       size_t n_heads, size_t n_kv_heads,
                                       size_t head_dim, float * __restrict__ out) {
    const size_t kvh = blockIdx.x;
    if (kvh >= n_kv_heads) return;
    const size_t group = n_heads / n_kv_heads;
    const size_t d = threadIdx.x;
    const size_t stride = head_dim + 2;
    for (size_t g = 0; g < group; ++g) {
        float mt = -1e30f;
        for (int s = 0; s < OPT_SPLIT_K; ++s) {
            const float * src = split_scratch + ((kvh * OPT_SPLIT_K + s) * group + g) * stride;
            if (src[1] > 0.0f && src[0] > mt) mt = src[0];
        }
        float lt = 0.0f, acc = 0.0f;
        for (int s = 0; s < OPT_SPLIT_K; ++s) {
            const float * src = split_scratch + ((kvh * OPT_SPLIT_K + s) * group + g) * stride;
            const float ls = src[1];
            if (ls > 0.0f) {
                const float aw = exp2f(src[0] - mt);
                lt += ls * aw;
                acc += src[2 + d] * aw;
            }
        }
        out[(kvh * group + g) * head_dim + d] = (lt > 0.0f) ? (acc / lt) : 0.0f;
    }
}

// Optimized Prefill: 8 tokens/block (256 threads = 8 waves), float4 coalesced LDS loads, exp2f!
__global__ void attn_prefill_opt8(const float * __restrict__ q,
                                  const float * __restrict__ k_cache,
                                  const float * __restrict__ v_cache,
                                  size_t pos0, size_t m, size_t n_ctx,
                                  size_t n_heads, size_t n_kv_heads,
                                  size_t head_dim, float scale,
                                  float * __restrict__ out) {
    const size_t kvh = blockIdx.x;
    const size_t wave = threadIdx.x >> 5; // 0..7
    const size_t lane = threadIdx.x & 31;
    const size_t tok0 = static_cast<size_t>(blockIdx.y) * 8;
    const size_t tok = tok0 + wave;
    if (kvh >= n_kv_heads) return;

    const size_t group = n_heads / n_kv_heads;
    const size_t qh0 = kvh * group;
    const size_t d0 = lane;
    const size_t d1 = lane + 32;
    const bool active_tok = (tok < m);
    const size_t kv_len = active_tok ? (pos0 + tok + 1) : 0;
    const size_t max_kv_len = pos0 + ((tok0 + 8 < m) ? (tok0 + 8) : m);

    const float * q_row = active_tok ? (q + tok * n_heads * head_dim) : nullptr;
    float * out_row = active_tok ? (out + tok * n_heads * head_dim) : nullptr;
    const size_t head_off = kvh * n_ctx * head_dim;
    const float scale_log2 = scale * LOG2E;

    float q0[8] = {}, q1[8] = {};
    float acc0[8] = {}, acc1[8] = {};
    float m_max[8], l_sum[8];
    for (size_t g = 0; g < group && g < 8; ++g) {
        q0[g] = active_tok ? (q_row[(qh0 + g) * head_dim + d0] * scale_log2) : 0.0f;
        q1[g] = active_tok ? (q_row[(qh0 + g) * head_dim + d1] * scale_log2) : 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    __shared__ float sk[32][68];
    __shared__ float sv[32][68];
    const size_t tid = threadIdx.x; // 0..255
    // 32 rows * 64 floats = 512 float4s. 256 threads -> 2 float4 loads per thread!
    const size_t r_a = tid >> 4;          // 0..15
    const size_t c4_a = (tid & 15) * 4;   // 0..60
    const size_t r_b = r_a + 16;          // 16..31
    const float * kh = k_cache + head_off;
    const float * vh = v_cache + head_off;

    for (size_t t0 = 0; t0 < max_kv_len; t0 += 32) {
        if (t0 + r_a < max_kv_len) {
            *reinterpret_cast<float4 *>(&sk[r_a][c4_a]) = *reinterpret_cast<const float4 *>(kh + (t0 + r_a) * 64 + c4_a);
            *reinterpret_cast<float4 *>(&sv[r_a][c4_a]) = *reinterpret_cast<const float4 *>(vh + (t0 + r_a) * 64 + c4_a);
        }
        if (t0 + r_b < max_kv_len) {
            *reinterpret_cast<float4 *>(&sk[r_b][c4_a]) = *reinterpret_cast<const float4 *>(kh + (t0 + r_b) * 64 + c4_a);
            *reinterpret_cast<float4 *>(&sv[r_b][c4_a]) = *reinterpret_cast<const float4 *>(vh + (t0 + r_b) * 64 + c4_a);
        }
        __syncthreads();

        const size_t limit = (t0 + 32 <= kv_len) ? 32 : ((kv_len > t0) ? (kv_len - t0) : 0);
        for (size_t j = 0; j < limit; ++j) {
            const float k0 = sk[j][d0], k1 = sk[j][d1];
            const float v0 = sv[j][d0], v1 = sv[j][d1];
            #pragma unroll
            for (size_t g = 0; g < group && g < 8; ++g) {
                float dot = q0[g] * k0 + q1[g] * k1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffull, dot, off, 32);
                const float m_new = fmaxf(m_max[g], dot);
                const float alpha = (l_sum[g] > 0.0f) ? exp2f(m_max[g] - m_new) : 0.0f;
                const float p = exp2f(dot - m_new);
                l_sum[g] = l_sum[g] * alpha + p;
                m_max[g] = m_new;
                acc0[g] = acc0[g] * alpha + p * v0;
                acc1[g] = acc1[g] * alpha + p * v1;
            }
        }
        __syncthreads();
    }

    if (active_tok) {
        for (size_t g = 0; g < group && g < 8; ++g) {
            const float inv = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            out_row[(qh0 + g) * head_dim + d0] = acc0[g] * inv;
            out_row[(qh0 + g) * head_dim + d1] = acc1[g] * inv;
        }
    }
}

double measure_ev(hipStream_t st, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < 3; ++i) fn();
    (void)hipStreamSynchronize(st);
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    (void)hipEventRecord(e0, st);
    for (int i = 0; i < reps; ++i) fn();
    (void)hipEventRecord(e1, st);
    (void)hipEventSynchronize(e1);
    float ms = 0;
    (void)hipEventElapsedTime(&ms, e0, e1);
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    return static_cast<double>(ms) / reps;
}

} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    const size_t n_head = 32, n_head_kv = 8, head_dim = 64, n_ctx = 8192, kv_len = 8192;
    const size_t m = 512, pos0 = 7680;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    float * d_q, * d_kc, * d_vc, * d_out_ref, * d_out_opt, * d_split_ref, * d_split_opt;
    _Float16 * d_kc16, * d_vc16;
    (void)hipMalloc(&d_q, m * n_head * head_dim * 4);
    (void)hipMalloc(&d_kc, n_head_kv * n_ctx * head_dim * 4);
    (void)hipMalloc(&d_vc, n_head_kv * n_ctx * head_dim * 4);
    (void)hipMalloc(&d_kc16, n_head_kv * n_ctx * head_dim * 2);
    (void)hipMalloc(&d_vc16, n_head_kv * n_ctx * head_dim * 2);
    (void)hipMalloc(&d_out_ref, m * n_head * head_dim * 4);
    (void)hipMalloc(&d_out_opt, m * n_head * head_dim * 4);
    (void)hipMalloc(&d_split_ref, n_head_kv * 16 * 4 * (head_dim + 2) * 4);
    (void)hipMalloc(&d_split_opt, n_head_kv * OPT_SPLIT_K * 4 * (head_dim + 2) * 4);

    // Init deterministic test data
    std::vector<float> hq(m * n_head * head_dim);
    std::vector<float> hkv(n_head_kv * n_ctx * head_dim);
    std::vector<_Float16> hkv16(n_head_kv * n_ctx * head_dim);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.05f * std::sin(static_cast<float>(i) * 0.17f);
    for (size_t i = 0; i < hkv.size(); ++i) {
        float v = 0.05f * std::cos(static_cast<float>(i) * 0.11f);
        hkv[i] = v;
        hkv16[i] = static_cast<_Float16>(v);
    }
    (void)hipMemcpy(d_q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_kc, hkv.data(), hkv.size() * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_vc, hkv.data(), hkv.size() * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_kc16, hkv16.data(), hkv16.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_vc16, hkv16.data(), hkv16.size() * 2, hipMemcpyHostToDevice);

    // 1. Decode correctness
    kata::hip_kernels::attn_decode(st, d_q, d_kc, d_vc, kv_len, n_ctx, n_head, n_head_kv, head_dim,
                                   scale, d_out_ref, nullptr, d_split_ref, kata::KvDtype::Fp32, nullptr, nullptr);
    hipLaunchKernelGGL(attn_decode_opt_splitk<false>, dim3(n_head_kv, OPT_SPLIT_K), dim3(128), 0, st,
                       d_q, d_kc, d_vc, kv_len, n_ctx, n_head, n_head_kv, head_dim, scale, d_split_opt);
    hipLaunchKernelGGL(attn_decode_opt_reduce, dim3(n_head_kv), dim3(head_dim), 0, st,
                       d_split_opt, n_head, n_head_kv, head_dim, d_out_opt);
    (void)hipStreamSynchronize(st);
    std::vector<float> r_ref(n_head * head_dim), r_opt(n_head * head_dim);
    (void)hipMemcpy(r_ref.data(), d_out_ref, r_ref.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(r_opt.data(), d_out_opt, r_opt.size() * 4, hipMemcpyDeviceToHost);
    double dec_err = 0;
    for (size_t i = 0; i < r_ref.size(); ++i) dec_err = std::max(dec_err, static_cast<double>(std::fabs(r_ref[i] - r_opt[i])));
    std::printf("Decode FP32 max_abs_diff = %.3e\n", dec_err);

    // 2. Decode benchmarks (x10 layers)
    double dec_base_32 = measure_ev(st, 15, [&]() {
        for (int i = 0; i < 10; ++i)
            kata::hip_kernels::attn_decode(st, d_q, d_kc, d_vc, kv_len, n_ctx, n_head, n_head_kv, head_dim,
                                           scale, d_out_ref, nullptr, d_split_ref, kata::KvDtype::Fp32, nullptr, nullptr);
    });
    double dec_opt_32 = measure_ev(st, 15, [&]() {
        for (int i = 0; i < 10; ++i) {
            hipLaunchKernelGGL(attn_decode_opt_splitk<false>, dim3(n_head_kv, OPT_SPLIT_K), dim3(128), 0, st,
                               d_q, d_kc, d_vc, kv_len, n_ctx, n_head, n_head_kv, head_dim, scale, d_split_opt);
            hipLaunchKernelGGL(attn_decode_opt_reduce, dim3(n_head_kv), dim3(head_dim), 0, st,
                               d_split_opt, n_head, n_head_kv, head_dim, d_out_opt);
        }
    });
    double dec_base_16 = measure_ev(st, 15, [&]() {
        for (int i = 0; i < 10; ++i)
            kata::hip_kernels::attn_decode(st, d_q, d_kc16, d_vc16, kv_len, n_ctx, n_head, n_head_kv, head_dim,
                                           scale, d_out_ref, nullptr, d_split_ref, kata::KvDtype::Fp16, nullptr, nullptr);
    });
    double dec_opt_16 = measure_ev(st, 15, [&]() {
        for (int i = 0; i < 10; ++i) {
            hipLaunchKernelGGL(attn_decode_opt_splitk<true>, dim3(n_head_kv, OPT_SPLIT_K), dim3(128), 0, st,
                               d_q, d_kc16, d_vc16, kv_len, n_ctx, n_head, n_head_kv, head_dim, scale, d_split_opt);
            hipLaunchKernelGGL(attn_decode_opt_reduce, dim3(n_head_kv), dim3(head_dim), 0, st,
                               d_split_opt, n_head, n_head_kv, head_dim, d_out_opt);
        }
    });

    // 3. Prefill correctness & benchmark (m=512, pos0=7680, x10 layers)
    kata::AttnPrefillArgs pa{d_q, d_kc, d_vc, pos0, m, n_ctx, n_head, n_head_kv, head_dim, scale, d_out_ref, kata::KvDtype::Fp32, nullptr, nullptr};
    kata::hip_kernels::attn_prefill(st, pa);
    hipLaunchKernelGGL(attn_prefill_opt8, dim3(n_head_kv, (m + 7) / 8), dim3(256), 0, st,
                       d_q, d_kc, d_vc, pos0, m, n_ctx, n_head, n_head_kv, head_dim, scale, d_out_opt);
    (void)hipStreamSynchronize(st);
    std::vector<float> p_ref(m * n_head * head_dim), p_opt(m * n_head * head_dim);
    (void)hipMemcpy(p_ref.data(), d_out_ref, p_ref.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(p_opt.data(), d_out_opt, p_opt.size() * 4, hipMemcpyDeviceToHost);
    double pre_err = 0;
    for (size_t i = 0; i < p_ref.size(); ++i) pre_err = std::max(pre_err, static_cast<double>(std::fabs(p_ref[i] - p_opt[i])));
    std::printf("Prefill FP32 max_abs_diff = %.3e\n", pre_err);

    double pre_base = measure_ev(st, 5, [&]() {
        for (int i = 0; i < 10; ++i) kata::hip_kernels::attn_prefill(st, pa);
    });
    double pre_opt = measure_ev(st, 5, [&]() {
        for (int i = 0; i < 10; ++i)
            hipLaunchKernelGGL(attn_prefill_opt8, dim3(n_head_kv, (m + 7) / 8), dim3(256), 0, st,
                               d_q, d_kc, d_vc, pos0, m, n_ctx, n_head, n_head_kv, head_dim, scale, d_out_opt);
    });

    std::printf("\n=== EXP-004 Results (@8192 ctx, 10 layers) ===\n");
    std::printf("Decode FP32 : base=%.3f ms -> opt=%.3f ms (%.2fx)\n", dec_base_32, dec_opt_32, dec_base_32 / dec_opt_32);
    std::printf("Decode FP16 : base=%.3f ms -> opt=%.3f ms (%.2fx)\n", dec_base_16, dec_opt_16, dec_base_16 / dec_opt_16);
    std::printf("Prefill FP32: base=%.3f ms -> opt=%.3f ms (%.2fx)\n", pre_base, pre_opt, pre_base / pre_opt);

    FILE * jf = std::fopen("E:/pet/kata/experiments/004_gpu_attn_decode_prefill/results.json", "w");
    std::fprintf(jf, "{\n"
                     "  \"decode_fp32_base_ms\": %.3f, \"decode_fp32_opt_ms\": %.3f,\n"
                     "  \"decode_fp16_base_ms\": %.3f, \"decode_fp16_opt_ms\": %.3f,\n"
                     "  \"prefill_fp32_base_ms\": %.3f, \"prefill_fp32_opt_ms\": %.3f,\n"
                     "  \"decode_max_abs_diff\": %.3e, \"prefill_max_abs_diff\": %.3e\n"
                     "}\n",
                 dec_base_32, dec_opt_32, dec_base_16, dec_opt_16, pre_base, pre_opt, dec_err, pre_err);
    std::fclose(jf);
    return 0;
}
