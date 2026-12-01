// EXP-015: GPU Split-K GEMV Sweep, __launch_bounds__ Occupancy Sweep, and Non-Temporal Loads
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/types.h"
#include "experiments/010_harness/harness.h"

namespace {
__device__ __forceinline__ float f16_dev(uint16_t h) { _Float16 f; __builtin_memcpy(&f, &h, 2); return static_cast<float>(f); }
__device__ __forceinline__ int sdot4_dev(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
__device__ __forceinline__ void scale_min_dev(int j, const uint8_t * q, unsigned char * sc, unsigned char * m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

// H15a: Split-K 2-pass GEMV (K = 1, 2, 4, 8) on 2048x2048 q4_K (nb=8)
template <int SPLIT_K>
__global__ void gemv_q4k_splitk(const kata::block_q4_K * __restrict__ base,
                                const kata::block_q8_K * __restrict__ x,
                                float * __restrict__ scratch, int rows, int nb) {
    // 8 threads/row, SPLIT_K blocks per row-group along K
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + qwarp;
    const int sk = blockIdx.y;
    if (row >= rows) return;
    const int lane = qlane & 3, b_half = qlane >> 2;
    const int nb_per_sk = nb / SPLIT_K;
    const int b_start = sk * nb_per_sk;
    float acc = 0.0f;
    for (int bb = b_start + b_half; bb < b_start + nb_per_sk; bb += 2) {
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
    if (qlane == 0) {
        if constexpr (SPLIT_K == 1) scratch[row] = acc;
        else atomicAdd(&scratch[row], acc);
    }
}

// H15b: __launch_bounds__(256, MIN_BLK) sweep on cold 1.35 GB q4_K GEMV
template <int MIN_BLK, bool NON_TEMP>
__global__ void __launch_bounds__(256, MIN_BLK)
gemv_q4k_lb(const kata::block_q4_K * __restrict__ base,
            const kata::block_q8_K * __restrict__ x,
            float * __restrict__ out, int rows, int nb) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + qwarp;
    if (row >= rows) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K * blk_p = &base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk_p->d) * ab.d, dmin = f16_dev(blk_p->dmin) * ab.d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_dev(2*lane+0, blk_p->scales, &sc0, &m0); scale_min_dev(2*lane+1, blk_p->scales, &sc1, &m1);
        uint4 v0, v1;
        if constexpr (NON_TEMP) {
            const uint32_t * p0 = reinterpret_cast<const uint32_t *>(blk_p->qs + 32*lane);
            const uint32_t * p1 = reinterpret_cast<const uint32_t *>(blk_p->qs + 32*lane + 16);
            v0 = make_uint4(__builtin_nontemporal_load(p0), __builtin_nontemporal_load(p0+1),
                            __builtin_nontemporal_load(p0+2), __builtin_nontemporal_load(p0+3));
            v1 = make_uint4(__builtin_nontemporal_load(p1), __builtin_nontemporal_load(p1+1),
                            __builtin_nontemporal_load(p1+2), __builtin_nontemporal_load(p1+3));
        } else {
            v0 = *reinterpret_cast<const uint4 *>(blk_p->qs + 32*lane);
            v1 = *reinterpret_cast<const uint4 *>(blk_p->qs + 32*lane + 16);
        }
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
    if (qlane == 0) out[row] = acc;
}
} // namespace

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const size_t total_bytes = 200ULL * 6144 * 8 * sizeof(kata::block_q4_K); // 1.35 GB cold
    uint8_t * d_w = nullptr; void * d_aq = nullptr; float * d_out = nullptr;
    (void)hipMalloc(&d_w, total_bytes); (void)hipMalloc(&d_aq, 8 * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_out, 6144 * 4);
    (void)hipMemset(d_w, 1, total_bytes); (void)hipMemset(d_aq, 1, 8 * sizeof(kata::block_q8_K));

    // H15a: Split-K sweep on 2048x2048 (600 calls = 1.35 GB cold!)
    const size_t slab2k = 2048ULL * 8 * sizeof(kata::block_q4_K);
    const size_t n_2k = 600;
    auto run_sk = [&](int sk) {
        return exp_harness::bench_hip_ms(st, 3, 12, [&]() {
            for (size_t s = 0; s < n_2k; ++s) {
                const auto * wp = reinterpret_cast<const kata::block_q4_K *>(d_w + (s % 600) * slab2k);
                if (sk == 1) hipLaunchKernelGGL(gemv_q4k_splitk<1>, dim3(2048/32, 1), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 2048, 8);
                else if (sk == 2) hipLaunchKernelGGL(gemv_q4k_splitk<2>, dim3(2048/32, 2), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 2048, 8);
                else if (sk == 4) hipLaunchKernelGGL(gemv_q4k_splitk<4>, dim3(2048/32, 4), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 2048, 8);
                else hipLaunchKernelGGL(gemv_q4k_splitk<8>, dim3(2048/32, 8), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 2048, 8);
            }
        });
    };
    auto sk1 = run_sk(1), sk2 = run_sk(2), sk4 = run_sk(4), sk8 = run_sk(8);
    double gb2k = (n_2k * slab2k) / 1e9;
    std::printf("H15a Split-K 2048x2048: K=1 %.2f ms (%.1f GB/s) | K=2 %.2f ms (%.1f) | K=4 %.2f ms (%.1f) | K=8 %.2f ms (%.1f)\n",
                sk1.median, gb2k/(sk1.median/1e3), sk2.median, gb2k/(sk2.median/1e3),
                sk4.median, gb2k/(sk4.median/1e3), sk8.median, gb2k/(sk8.median/1e3));

    // H15b + H15c: __launch_bounds__ sweep & non-temporal loads on 200 x 6144x2048
    const size_t slab6k = 6144ULL * 8 * sizeof(kata::block_q4_K);
    auto run_lb = [&](int mb, bool nt) {
        return exp_harness::bench_hip_ms(st, 3, 12, [&]() {
            for (size_t s = 0; s < 200; ++s) {
                const auto * wp = reinterpret_cast<const kata::block_q4_K *>(d_w + s * slab6k);
                if (!nt) {
                    if (mb == 1) hipLaunchKernelGGL((gemv_q4k_lb<1, false>), dim3(6144/32), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 6144, 8);
                    else if (mb == 2) hipLaunchKernelGGL((gemv_q4k_lb<2, false>), dim3(6144/32), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 6144, 8);
                    else if (mb == 4) hipLaunchKernelGGL((gemv_q4k_lb<4, false>), dim3(6144/32), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 6144, 8);
                    else hipLaunchKernelGGL((gemv_q4k_lb<6, false>), dim3(6144/32), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 6144, 8);
                } else {
                    hipLaunchKernelGGL((gemv_q4k_lb<2, true>), dim3(6144/32), dim3(256), 0, st, wp, static_cast<const kata::block_q8_K *>(d_aq), d_out, 6144, 8);
                }
            }
        });
    };
    auto lb1 = run_lb(1, false), lb2 = run_lb(2, false), lb4 = run_lb(4, false), lb6 = run_lb(6, false), nt2 = run_lb(2, true);
    double gb6k = total_bytes / 1e9;
    std::printf("H15b LaunchBounds: mb=1 %.2f (%.1f GB/s) | mb=2 %.2f (%.1f) | mb=4 %.2f (%.1f) | mb=6 %.2f (%.1f)\n",
                lb1.median, gb6k/(lb1.median/1e3), lb2.median, gb6k/(lb2.median/1e3),
                lb4.median, gb6k/(lb4.median/1e3), lb6.median, gb6k/(lb6.median/1e3));
    std::printf("H15c Non-Temporal loads (mb=2): %.2f ms (%.1f GB/s)\n", nt2.median, gb6k/(nt2.median/1e3));

    FILE * jf = std::fopen("E:/pet/kata/experiments/015_gpu_splitk_and_bounds/results.json", "w");
    std::fprintf(jf, "{\n  \"sk1_gbps\": %.1f, \"sk2_gbps\": %.1f, \"sk4_gbps\": %.1f, \"sk8_gbps\": %.1f,\n"
                     "  \"lb1_gbps\": %.1f, \"lb2_gbps\": %.1f, \"lb4_gbps\": %.1f, \"lb6_gbps\": %.1f, \"nontemp_gbps\": %.1f\n}\n",
                 gb2k/(sk1.median/1e3), gb2k/(sk2.median/1e3), gb2k/(sk4.median/1e3), gb2k/(sk8.median/1e3),
                 gb6k/(lb1.median/1e3), gb6k/(lb2.median/1e3), gb6k/(lb4.median/1e3), gb6k/(lb6.median/1e3), gb6k/(nt2.median/1e3));
    std::fclose(jf);
    return 0;
}
