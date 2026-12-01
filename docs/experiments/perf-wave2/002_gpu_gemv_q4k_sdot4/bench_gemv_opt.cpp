// EXP-002: Optimizing GPU q4_K and q6_K GEMV on gfx1100 (cold VRAM, zero-barrier wave32 + ILP)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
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
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ void scale_min_dev(int j, const uint8_t * q, unsigned char * sc, unsigned char * m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Variant A: Zero-barrier wave32 q4_K GEMV (for nb <= 8: 4 lanes/block * nb <= 32, 1 row per wave32, 8 rows per 256-thread block)
__global__ void gemv_q4_K_wave32_zb(kata::hip_kernels::GemvPtrBatch16 batch,
                                    int rows, int nb, int nslab) {
    const int warp = threadIdx.x >> 5;   // 0..7
    const int wlane = threadIdx.x & 31;  // 0..31
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 8 + warp;
    if (slab >= nslab || row >= rows) return;

    const int lane = wlane & 3;          // 0..3 within a block_q4_K
    const int b = wlane >> 2;            // 0..7 block index within wave

    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;

    for (int bb = b; bb < nb; bb += 8) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d;
        const float dmin = f16_dev(blk.dmin) * ab.d;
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

    // Pure wave32 shuffle reduction (no LDS, no __syncthreads)
    acc += __shfl_down_sync(0xffffffffull, acc, 16);
    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (wlane == 0) batch.out[slab][row] = acc;
}

// Variant B: 16 threads per row (for nb == 8: 2 blocks per thread -> higher ILP, 16 rows per 256-thread block!)
__global__ void gemv_q4_K_ilp2(kata::hip_kernels::GemvPtrBatch16 batch,
                               int rows, int nb, int nslab) {
    const int half_warp = threadIdx.x >> 4; // 0..15 (16 rows per block)
    const int hlane = threadIdx.x & 15;     // 0..15
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 16 + half_warp;
    if (slab >= nslab || row >= rows) return;

    const int lane = hlane & 3;   // 0..3
    const int b0 = hlane >> 2;    // 0..3

    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;

    for (int bb = b0; bb < nb; bb += 4) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d;
        const float dmin = f16_dev(blk.dmin) * ab.d;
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

    acc += __shfl_down_sync(0xffffffffull, acc, 8);
    acc += __shfl_down_sync(0xffffffffull, acc, 4);
    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (hlane == 0) batch.out[slab][row] = acc;
}

// Variant C: 8 threads per row (4 blocks per thread for nb=8 -> 32 rows per 256-thread block)
__global__ void gemv_q4_K_ilp4(kata::hip_kernels::GemvPtrBatch16 batch,
                               int rows, int nb, int nslab) {
    const int qwarp = threadIdx.x >> 3; // 0..31 (32 rows per block)
    const int qlane = threadIdx.x & 7;  // 0..7
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slab >= nslab || row >= rows) return;

    const int lane = qlane & 3;   // 0..3
    const int b0 = qlane >> 2;    // 0..1

    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;

    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d;
        const float dmin = f16_dev(blk.dmin) * ab.d;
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

// Variant D: 4 threads per row (1 block per thread, 64 rows per 256-thread block)
__global__ void gemv_q4_K_4t(kata::hip_kernels::GemvPtrBatch16 batch,
                             int rows, int nb, int nslab) {
    const int r = threadIdx.x >> 2;     // 0..63
    const int lane = threadIdx.x & 3;   // 0..3
    const int slab = blockIdx.y;
    const int row = blockIdx.x * 64 + r;
    if (slab >= nslab || row >= rows) return;

    const auto * base = static_cast<const kata::block_q4_K *>(batch.w[slab]);
    const auto * x = static_cast<const kata::block_q8_K *>(batch.x[slab]);
    float acc = 0.0f;

    for (int bb = 0; bb < nb; ++bb) {
        const kata::block_q4_K & blk = base[static_cast<size_t>(row) * nb + bb];
        const kata::block_q8_K & ab = x[bb];
        const float d = f16_dev(blk.d) * ab.d;
        const float dmin = f16_dev(blk.dmin) * ab.d;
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

    acc += __shfl_down_sync(0xffffffffull, acc, 2);
    acc += __shfl_down_sync(0xffffffffull, acc, 1);
    if (lane == 0) batch.out[slab][row] = acc;
}

double bench_cold(hipStream_t st, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < 3; ++i) fn();
    (void)hipStreamSynchronize(st);
    std::vector<double> times;
    for (int i = 0; i < reps; ++i) {
        (void)hipStreamSynchronize(st);
        const auto t0 = Clock::now();
        fn();
        (void)hipStreamSynchronize(st);
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    const int rows = 6144, cols = 2048, nb = cols / kata::QK_K; // 8
    const size_t n_slabs = 200; // 200 * 6.75 MiB = 1350 MiB cold!
    const size_t slab_bytes = static_cast<size_t>(rows) * nb * sizeof(kata::block_q4_K);
    const size_t total_bytes = n_slabs * slab_bytes;

    // Host test data for correctness on slab 0
    std::vector<kata::block_q4_K> h_w(static_cast<size_t>(rows) * nb);
    std::vector<float> h_x_f(cols);
    for (size_t i = 0; i < h_x_f.size(); ++i) h_x_f[i] = 0.01f * static_cast<float>((i % 37) - 18);
    std::vector<kata::block_q8_K> h_aq(nb);
    kata::quantize_row_q8_K(h_x_f.data(), h_aq.data(), cols);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i].d = 0x3C00; // 1.0
        h_w[i].dmin = 0x3800; // 0.5
        for (int j = 0; j < 12; ++j) h_w[i].scales[j] = static_cast<uint8_t>((i + j) & 63);
        for (int j = 0; j < 128; ++j) h_w[i].qs[j] = static_cast<uint8_t>((i * 7 + j * 13) & 255);
    }
    std::vector<float> h_ref(rows);
    kata::gemv_q4_K_q8_K_ref(rows, cols, h_ref.data(), h_w.data(), h_aq.data());

    void * d_w = nullptr, * d_aq = nullptr, * d_out = nullptr;
    (void)hipMalloc(&d_w, total_bytes);
    (void)hipMalloc(&d_aq, nb * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_out, rows * sizeof(float));
    (void)hipMemset(d_w, 1, total_bytes);
    (void)hipMemcpy(d_w, h_w.data(), slab_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_aq, h_aq.data(), nb * sizeof(kata::block_q8_K), hipMemcpyHostToDevice);
    (void)hipDeviceSynchronize();

    auto check_correctness = [&](const char * name, const std::function<void(kata::hip_kernels::GemvPtrBatch16)> & launcher) {
        kata::hip_kernels::GemvPtrBatch16 b{};
        b.out[0] = static_cast<float *>(d_out);
        b.w[0] = d_w;
        b.x[0] = d_aq;
        (void)hipMemset(d_out, 0, rows * sizeof(float));
        launcher(b);
        (void)hipStreamSynchronize(st);
        std::vector<float> h_got(rows);
        (void)hipMemcpy(h_got.data(), d_out, rows * sizeof(float), hipMemcpyDeviceToHost);
        double max_abs = 0.0, max_rel = 0.0;
        for (int r = 0; r < rows; ++r) {
            double d = std::fabs(h_got[r] - h_ref[r]);
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / std::max<double>(1.0, std::fabs(h_ref[r])));
        }
        std::printf("%-16s correctness: max_abs=%.3e, max_rel=%.3e\n", name, max_abs, max_rel);
    };

    check_correctness("baseline", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, rows, cols, b);
    });
    check_correctness("wave32_zb", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_wave32_zb, dim3((rows + 7) / 8, 1), dim3(256), 0, st, b, rows, nb, 1);
    });
    check_correctness("ilp2 (16t/row)", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_ilp2, dim3((rows + 15) / 16, 1), dim3(256), 0, st, b, rows, nb, 1);
    });
    check_correctness("ilp4 (8t/row)", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((rows + 31) / 32, 1), dim3(256), 0, st, b, rows, nb, 1);
    });
    check_correctness("4t/row", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_4t, dim3((rows + 63) / 64, 1), dim3(256), 0, st, b, rows, nb, 1);
    });

    auto bench_variant = [&](const char * name, const std::function<void(kata::hip_kernels::GemvPtrBatch16)> & launcher) {
        double ms = bench_cold(st, 12, [&]() {
            for (size_t s = 0; s < n_slabs; ++s) {
                kata::hip_kernels::GemvPtrBatch16 b{};
                b.out[0] = static_cast<float *>(d_out);
                b.w[0] = static_cast<const uint8_t *>(d_w) + s * slab_bytes;
                b.x[0] = d_aq;
                launcher(b);
            }
        });
        double gbps = (total_bytes / 1e9) / (ms / 1e3);
        std::printf("%-16s cold 1.35 GB: %.3f ms = %.1f GB/s (%.1f%% of 773.8)\n",
                    name, ms, gbps, 100.0 * gbps / 773.76);
    };

    std::printf("\n=== Cold 1.35 GB q4_K GEMV (200 x 6144x2048) ===\n");
    bench_variant("baseline", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, rows, cols, b);
    });
    bench_variant("wave32_zb", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_wave32_zb, dim3((rows + 7) / 8, 1), dim3(256), 0, st, b, rows, nb, 1);
    });
    bench_variant("ilp2 (16t/row)", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_ilp2, dim3((rows + 15) / 16, 1), dim3(256), 0, st, b, rows, nb, 1);
    });
    bench_variant("ilp4 (8t/row)", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_ilp4, dim3((rows + 31) / 32, 1), dim3(256), 0, st, b, rows, nb, 1);
    });
    bench_variant("4t/row", [&](kata::hip_kernels::GemvPtrBatch16 b) {
        hipLaunchKernelGGL(gemv_q4_K_4t, dim3((rows + 63) / 64, 1), dim3(256), 0, st, b, rows, nb, 1);
    });

    (void)hipFree(d_w); (void)hipFree(d_aq); (void)hipFree(d_out);
    (void)hipStreamDestroy(st);
    return 0;
}
