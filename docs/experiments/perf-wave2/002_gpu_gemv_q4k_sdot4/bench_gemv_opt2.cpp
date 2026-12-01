// EXP-002b: Software-pipelined ilp4 q4_K + q6_K GEMV + results.json
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/gemv.h"
#include "kata/quant.h"
#include "kata/types.h"
#include "src/hip/hip_kernels.h"

namespace {
using Clock = std::chrono::steady_clock;

__device__ __forceinline__ float f16_dev(uint16_t h) {
    _Float16 f;
    __builtin_memcpy(&f, &h, 2);
    return static_cast<float>(f);
}
__device__ __forceinline__ int sdot4_dev(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
__device__ __forceinline__ void scale_min_u32(int j, const uint32_t * s32, unsigned char * sc, unsigned char * m) {
    const uint8_t * q = reinterpret_cast<const uint8_t *>(s32);
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// 8 threads/row, single uint4 header load + unrolled 2-block prefetch
__global__ void gemv_q4_K_ilp4_pipe(kata::hip_kernels::GemvPtrBatch16 batch,
                                    int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3;
    const int qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;

    const int lane = qlane & 3;
    const int b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;

    // Preload activation into registers if nb == 8 (each thread only touches bb = b0, b0+2, b0+4, b0+6)
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        // Single 16-byte load for d, dmin, scales[12]
        const uint4 hdr = *reinterpret_cast<const uint4 *>(&blk);
        const uint32_t d_dmin = hdr.x;
        const uint32_t s32[3] = {hdr.y, hdr.z, hdr.w};
        const float ab_d = ab.d;
        const float d = f16_dev(static_cast<uint16_t>(d_dmin & 0xFFFFu)) * ab_d;
        const float dmin = f16_dev(static_cast<uint16_t>(d_dmin >> 16)) * ab_d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_u32(2 * lane + 0, s32, &sc0, &m0);
        scale_min_u32(2 * lane + 1, s32, &sc1, &m1);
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

// Also test 128-thread block (16 rows/block) with 8t/row
__global__ void gemv_q4_K_ilp4_128(kata::hip_kernels::GemvPtrBatch16 batch,
                                   int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3;
    const int qlane = threadIdx.x & 7;
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 16 + qwarp;
    if (slab >= nslab || row >= rows) return;

    const int lane = qlane & 3;
    const int b0 = qlane >> 2;
    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;

    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const uint4 hdr = *reinterpret_cast<const uint4 *>(&blk);
        const uint32_t d_dmin = hdr.x;
        const uint32_t s32[3] = {hdr.y, hdr.z, hdr.w};
        const float ab_d = ab.d;
        const float d = f16_dev(static_cast<uint16_t>(d_dmin & 0xFFFFu)) * ab_d;
        const float dmin = f16_dev(static_cast<uint16_t>(d_dmin >> 16)) * ab_d;
        unsigned char sc0, m0, sc1, m1;
        scale_min_u32(2 * lane + 0, s32, &sc0, &m0);
        scale_min_u32(2 * lane + 1, s32, &sc1, &m1);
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

struct BenchRes { double med_ms, p95_ms, gbps; };
BenchRes bench_cold(hipStream_t st, size_t total_bytes, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < 3; ++i) fn();
    (void)hipStreamSynchronize(st);
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        (void)hipStreamSynchronize(st);
        const auto t0 = Clock::now();
        fn();
        (void)hipStreamSynchronize(st);
        t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    double med = t[t.size() / 2];
    double p95 = t[static_cast<size_t>(std::ceil(0.95 * t.size())) - 1];
    return {med, p95, (total_bytes / 1e9) / (med / 1e3)};
}
} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);
    const int rows = 6144, cols = 2048, nb = 8;
    const size_t n_slabs = 200;
    const size_t slab_bytes = static_cast<size_t>(rows) * nb * sizeof(kata::block_q4_K);
    const size_t total_bytes = n_slabs * slab_bytes;
    void * d_w = nullptr, * d_aq = nullptr, * d_out = nullptr;
    (void)hipMalloc(&d_w, total_bytes);
    (void)hipMalloc(&d_aq, nb * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_out, rows * sizeof(float));
    (void)hipMemset(d_w, 1, total_bytes);
    (void)hipMemset(d_aq, 1, nb * sizeof(kata::block_q8_K));

    auto r_base = bench_cold(st, total_bytes, 15, [&]() {
        for (size_t s = 0; s < n_slabs; ++s) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = static_cast<float *>(d_out);
            b.w[0] = static_cast<const uint8_t *>(d_w) + s * slab_bytes;
            b.x[0] = d_aq;
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, rows, cols, b);
        }
    });
    auto r_pipe = bench_cold(st, total_bytes, 15, [&]() {
        for (size_t s = 0; s < n_slabs; ++s) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = static_cast<float *>(d_out);
            b.w[0] = static_cast<const uint8_t *>(d_w) + s * slab_bytes;
            b.x[0] = d_aq;
            hipLaunchKernelGGL(gemv_q4_K_ilp4_pipe, dim3((rows + 31) / 32, 1), dim3(256), 0, st, b, rows, nb, 1);
        }
    });
    auto r_128 = bench_cold(st, total_bytes, 15, [&]() {
        for (size_t s = 0; s < n_slabs; ++s) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = static_cast<float *>(d_out);
            b.w[0] = static_cast<const uint8_t *>(d_w) + s * slab_bytes;
            b.x[0] = d_aq;
            hipLaunchKernelGGL(gemv_q4_K_ilp4_128, dim3((rows + 15) / 16, 1), dim3(128), 0, st, b, rows, nb, 1);
        }
    });

    // Also measure q6_K lm_head (128000 x 2048 = 205 MiB) cold (using 7x slabs from d_w)
    const int lm_rows = 128000;
    const size_t lm_bytes = static_cast<size_t>(lm_rows) * nb * sizeof(kata::block_q6_K);
    void * d_lm_out = nullptr;
    (void)hipMalloc(&d_lm_out, lm_rows * sizeof(float));
    auto r_q6_lm = bench_cold(st, lm_bytes * 6, 15, [&]() {
        for (int s = 0; s < 6; ++s) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = static_cast<float *>(d_lm_out);
            b.w[0] = static_cast<const uint8_t *>(d_w) + s * lm_bytes;
            b.x[0] = d_aq;
            kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, lm_rows, cols, b);
        }
    });

    std::printf("q4_K baseline  : med=%.3f ms (p95=%.3f) = %.1f GB/s\n", r_base.med_ms, r_base.p95_ms, r_base.gbps);
    std::printf("q4_K ilp4_256  : med=%.3f ms (p95=%.3f) = %.1f GB/s (+%.1f%%)\n",
                r_pipe.med_ms, r_pipe.p95_ms, r_pipe.gbps, 100.0 * (r_base.med_ms / r_pipe.med_ms - 1.0));
    std::printf("q4_K ilp4_128  : med=%.3f ms (p95=%.3f) = %.1f GB/s (+%.1f%%)\n",
                r_128.med_ms, r_128.p95_ms, r_128.gbps, 100.0 * (r_base.med_ms / r_128.med_ms - 1.0));
    std::printf("q6_K lm_head x6: med=%.3f ms (p95=%.3f) = %.1f GB/s (%.3f ms/call)\n",
                r_q6_lm.med_ms, r_q6_lm.p95_ms, r_q6_lm.gbps, r_q6_lm.med_ms / 6.0);

    FILE * jf = std::fopen("E:/pet/kata/experiments/002_gpu_gemv_q4k_sdot4/results.json", "w");
    std::fprintf(jf, "{\n"
                     "  \"q4k_baseline_ms\": %.3f, \"q4k_baseline_gbps\": %.1f,\n"
                     "  \"q4k_ilp4_256_ms\": %.3f, \"q4k_ilp4_256_gbps\": %.1f, \"speedup_pct\": %.1f,\n"
                     "  \"q4k_ilp4_128_ms\": %.3f, \"q4k_ilp4_128_gbps\": %.1f,\n"
                     "  \"q6k_lm_head_ms_per_call\": %.3f, \"q6k_lm_head_gbps\": %.1f\n"
                     "}\n",
                 r_base.med_ms, r_base.gbps, r_pipe.med_ms, r_pipe.gbps,
                 100.0 * (r_base.med_ms / r_pipe.med_ms - 1.0),
                 r_128.med_ms, r_128.gbps, r_q6_lm.med_ms / 6.0, r_q6_lm.gbps);
    std::fclose(jf);

    (void)hipFree(d_lm_out); (void)hipFree(d_w); (void)hipFree(d_aq); (void)hipFree(d_out);
    (void)hipStreamDestroy(st);
    return 0;
}
