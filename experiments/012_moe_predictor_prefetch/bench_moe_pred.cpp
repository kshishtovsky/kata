// EXP-012: MoE Router/TopK Optimization & Next-Layer Predictor / Prefetch Sweep
// H12a: moe_topk_prepare_wave (64t) vs baseline moe_topk_prepare_kernel (1t) x38 layers
// H12b: 1-WG fused moe_router_topk_1wg vs 2-kernel multi-CU router + topk
// H12c: Next-layer transition predictor L -> L+1 & top-(k+m) prefetch sweep m={0,1,2,4,8}
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/config.h"
#include "kata/model.h"
#include "kata/types.h"
#include "experiments/010_harness/harness.h"

namespace {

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

__global__ void moe_router_gemv_64(size_t n_expert, size_t n_embd, const float * __restrict__ gate_inp,
                                   const float * __restrict__ d_in, MoeDevScratch * sc) {
    const size_t e = blockIdx.x;
    if (e >= n_expert) return;
    const float4 * row4 = reinterpret_cast<const float4 *>(gate_inp + e * n_embd);
    const float4 * in4 = reinterpret_cast<const float4 *>(d_in);
    float sum = 0.0f;
    for (size_t c = threadIdx.x; c < (n_embd >> 2); c += blockDim.x) {
        const float4 a = row4[c], b = in4[c];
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

__global__ void moe_topk_1t(size_t n_expert, size_t nu, size_t n_embd, size_t n_ff_exp,
                            const float * __restrict__ exp_b, const void * const * g_ptrs,
                            const void * const * u_ptrs, const void * const * d_ptrs,
                            const void * d_aq, float * d_gu, float * d_down, void * d_aq_d, MoeDevScratch * sc) {
    if (threadIdx.x != 0) return;
    float s_p[256], s_b[256];
    for (size_t e = 0; e < n_expert; ++e) {
        float p = 1.0f / (1.0f + expf(-sc->logits[e]));
        s_p[e] = p; s_b[e] = p + exp_b[e];
    }
    float wsum = 0.0f;
    const size_t st = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
    for (size_t i = 0; i < nu; ++i) {
        size_t be = 0; float bv = -1e30f;
        for (size_t e = 0; e < n_expert; ++e) if (s_b[e] > bv) { bv = s_b[e]; be = e; }
        s_b[be] = -1e38f; sc->weights[i] = s_p[be]; wsum += s_p[be];
        sc->w_gu[2*i] = g_ptrs[be]; sc->w_gu[2*i+1] = u_ptrs[be];
        sc->out_gu[2*i] = d_gu + 2*i*n_ff_exp; sc->out_gu[2*i+1] = d_gu + (2*i+1)*n_ff_exp;
        sc->x_gu[2*i] = d_aq; sc->x_gu[2*i+1] = d_aq;
        sc->w_d[i] = d_ptrs[be]; sc->out_d[i] = d_down + i*n_embd;
        sc->x_d[i] = static_cast<const char *>(d_aq_d) + i*st;
    }
    float inv = 1.0f / fmaxf(wsum, 6.1e-5f);
    for (size_t i = 0; i < nu; ++i) sc->weights[i] *= inv;
}

__global__ void moe_topk_wave64(size_t n_expert, size_t nu, size_t n_embd, size_t n_ff_exp,
                                const float * __restrict__ exp_b, const void * const * g_ptrs,
                                const void * const * u_ptrs, const void * const * d_ptrs,
                                const void * d_aq, float * d_gu, float * d_down, void * d_aq_d, MoeDevScratch * sc) {
    const int tid = static_cast<int>(threadIdx.x);
    float p = 0.0f, b = -1e38f;
    if (tid < static_cast<int>(n_expert)) {
        p = 1.0f / (1.0f + expf(-sc->logits[tid]));
        b = p + exp_b[tid];
    }
    __shared__ float sp[64], sb[64];
    sp[tid] = p; sb[tid] = b;
    __syncthreads();
    if (tid < 32) {
        float wsum = 0.0f;
        const size_t st = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
        for (size_t i = 0; i < nu; ++i) {
            float v0 = sb[tid], v1 = sb[tid + 32];
            int idx = (v1 > v0) ? (tid + 32) : tid;
            float val = (v1 > v0) ? v1 : v0;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffull, val, off);
                int oi = __shfl_xor_sync(0xffffffffull, idx, off);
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
        if (tid == 0) {
            float inv = 1.0f / fmaxf(wsum, 6.1e-5f);
            for (size_t i = 0; i < nu; ++i) sc->weights[i] *= inv;
        }
    }
}

__global__ void moe_router_topk_1wg(size_t n_expert, size_t nu, size_t n_embd, size_t n_ff_exp,
                                    const float * __restrict__ gate_inp, const float * __restrict__ d_in,
                                    const float * __restrict__ exp_b, const void * const * g_ptrs,
                                    const void * const * u_ptrs, const void * const * d_ptrs,
                                    const void * d_aq, float * d_gu, float * d_down, void * d_aq_d, MoeDevScratch * sc) {
    // 256 threads = 8 waves, each wave handles 8 experts (64 total)
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    __shared__ float sp[64], sb[64];
    for (int e = wave; e < static_cast<int>(n_expert); e += 8) {
        const float4 * r4 = reinterpret_cast<const float4 *>(gate_inp + e * n_embd);
        const float4 * i4 = reinterpret_cast<const float4 *>(d_in);
        float sum = 0.0f;
        for (size_t c = lane; c < (n_embd >> 2); c += 32) {
            const float4 a = r4[c], b = i4[c];
            sum += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffull, sum, off);
        if (lane == 0) {
            float p = 1.0f / (1.0f + expf(-sum));
            sp[e] = p; sb[e] = p + exp_b[e];
        }
    }
    __syncthreads();
    if (tid < 32) {
        float wsum = 0.0f;
        const size_t st = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
        for (size_t i = 0; i < nu; ++i) {
            float v0 = sb[tid], v1 = sb[tid + 32];
            int idx = (v1 > v0) ? (tid + 32) : tid;
            float val = (v1 > v0) ? v1 : v0;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffull, val, off);
                int oi = __shfl_xor_sync(0xffffffffull, idx, off);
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
        if (tid == 0) {
            float inv = 1.0f / fmaxf(wsum, 6.1e-5f);
            for (size_t i = 0; i < nu; ++i) sc->weights[i] *= inv;
        }
    }
}

} // namespace

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const size_t n_exp = 64, nu = 4, n_embd = 2048, n_ff_exp = 1536;
    float * d_gi, * d_in, * d_eb, * d_gu, * d_down;
    void ** d_gp, ** d_up, ** d_dp, * d_aq, * d_aqd;
    MoeDevScratch * d_sc;
    (void)hipMalloc(&d_gi, n_exp * n_embd * 4); (void)hipMalloc(&d_in, n_embd * 4);
    (void)hipMalloc(&d_eb, n_exp * 4); (void)hipMalloc(&d_gu, 8 * n_ff_exp * 4);
    (void)hipMalloc(&d_down, 4 * n_embd * 4); (void)hipMalloc(&d_gp, n_exp * 8);
    (void)hipMalloc(&d_up, n_exp * 8); (void)hipMalloc(&d_dp, n_exp * 8);
    (void)hipMalloc(&d_aq, 8 * sizeof(kata::block_q8_K)); (void)hipMalloc(&d_aqd, 24 * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_sc, sizeof(MoeDevScratch));
    (void)hipMemset(d_gi, 0, n_exp * n_embd * 4); (void)hipMemset(d_in, 0, n_embd * 4); (void)hipMemset(d_eb, 0, n_exp * 4);

    auto s_2k_1t = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < 38; ++l) {
            hipLaunchKernelGGL(moe_router_gemv_64, dim3(64), dim3(256), 0, st, n_exp, n_embd, d_gi, d_in, d_sc);
            hipLaunchKernelGGL(moe_topk_1t, dim3(1), dim3(1), 0, st, n_exp, nu, n_embd, n_ff_exp, d_eb, d_gp, d_up, d_dp, d_aq, d_gu, d_down, d_aqd, d_sc);
        }
    });
    auto s_2k_w64 = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < 38; ++l) {
            hipLaunchKernelGGL(moe_router_gemv_64, dim3(64), dim3(256), 0, st, n_exp, n_embd, d_gi, d_in, d_sc);
            hipLaunchKernelGGL(moe_topk_wave64, dim3(1), dim3(64), 0, st, n_exp, nu, n_embd, n_ff_exp, d_eb, d_gp, d_up, d_dp, d_aq, d_gu, d_down, d_aqd, d_sc);
        }
    });
    auto s_1wg = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < 38; ++l) {
            hipLaunchKernelGGL(moe_router_topk_1wg, dim3(1), dim3(256), 0, st, n_exp, nu, n_embd, n_ff_exp, d_gi, d_in, d_eb, d_gp, d_up, d_dp, d_aq, d_gu, d_down, d_aqd, d_sc);
        }
    });
    std::printf("H12a/b Router+TopK (x38): 2k_1t=%.3f ms | 2k_wave64=%.3f ms | 1wg_fused=%.3f ms\n",
                s_2k_1t.median, s_2k_w64.median, s_1wg.median);

    // H12c: Next-layer transition predictor L -> L+1 & top-(k+m) speculative prefetch sweep
    kata::Config c; c.threads = 16;
    kata::Model m(c); m.load("G:\\llm\\LFM2.5-24B-A2B-Q4_K_M.gguf", 512);
    std::vector<uint32_t> prompt(64);
    for (size_t i = 0; i < 64; ++i) prompt[i] = static_cast<uint32_t>((i * 173 + 29) % 5000 + 10);
    m.routing_record_start();
    kata::ModelState mst;
    const float * lgt = m.prefill(prompt.data(), prompt.size(), mst);
    uint32_t tok = static_cast<uint32_t>(std::max_element(lgt, lgt + m.n_vocab()) - lgt);
    for (int s = 0; s < 128; ++s) { lgt = m.forward(tok, mst); tok = static_cast<uint32_t>(std::max_element(lgt, lgt + m.n_vocab()) - lgt); }
    auto trouts = m.routing_record_take();
    const size_t S = trouts.size(), L = 38;
    // Train transition counts on first 64 steps, test on last 64 steps
    std::vector<std::vector<uint32_t>> trans(L - 1, std::vector<uint32_t>(n_exp * n_exp, 0));
    for (size_t s = 0; s < S / 2; ++s) {
        for (size_t l = 0; l + 1 < L; ++l) {
            for (size_t i = 0; i < nu; ++i) {
                uint32_t e0 = trouts[s].expert[l * nu + i];
                for (size_t j = 0; j < nu; ++j) trans[l][e0 * n_exp + trouts[s].expert[(l + 1) * nu + j]]++;
            }
        }
    }
    FILE * jf = std::fopen("E:/pet/kata/experiments/012_moe_predictor_prefetch/results.json", "w");
    std::fprintf(jf, "{\n  \"router_2k_1t_ms\": %.3f, \"router_2k_wave64_ms\": %.3f, \"router_1wg_ms\": %.3f,\n  \"prefetch_sweep\": [\n",
                 s_2k_1t.median, s_2k_w64.median, s_1wg.median);
    const size_t ms[] = {0, 1, 2, 4, 8};
    std::printf("\n=== H12c Next-Layer L->L+1 Predictor + top-(4+m) Prefetch ===\n");
    for (size_t mi = 0; mi < 5; ++mi) {
        size_t K = 4 + ms[mi];
        size_t hits = 0, tot = 0;
        for (size_t s = S / 2; s < S; ++s) {
            for (size_t l = 0; l + 1 < L; ++l) {
                std::vector<std::pair<uint32_t, uint32_t>> sc(n_exp);
                for (uint32_t e = 0; e < n_exp; ++e) sc[e] = {0, e};
                for (size_t i = 0; i < nu; ++i) {
                    uint32_t e0 = trouts[s].expert[l * nu + i];
                    for (uint32_t e1 = 0; e1 < n_exp; ++e1) sc[e1].first += trans[l][e0 * n_exp + e1];
                }
                std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](auto a, auto b) { return a.first > b.first; });
                for (size_t j = 0; j < nu; ++j) {
                    ++tot;
                    uint32_t target = trouts[s].expert[(l + 1) * nu + j];
                    for (size_t k = 0; k < K; ++k) if (sc[k].second == target) { ++hits; break; }
                }
            }
        }
        double acc = 100.0 * hits / tot;
        std::printf("m=%zu (prefetch %2zu experts): hit_rate = %5.2f%% (PCIe traffic = %.2fx)\n", ms[mi], K, acc, K / 4.0);
        std::fprintf(jf, "    {\"m\": %zu, \"k_prefetch\": %zu, \"hit_pct\": %.2f, \"traffic_x\": %.2f}%s\n",
                     ms[mi], K, acc, K / 4.0, mi < 4 ? "," : "");
    }
    std::fprintf(jf, "  ]\n}\n");
    std::fclose(jf);
    return 0;
}
