// EXP-016: GPU Persistent Megakernel (Device-Side Layer Loop) vs 40-Layer HIP Graph
// + Wave32 vs Wave64 Occupancy Comparison on gfx1100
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

// H16a: 40-layer Persistent Megakernel (1 launch, 42 blocks = 1 block/WGP, grid-wide atomic barrier)
__global__ void persistent_40layer_gemv(const kata::block_q4_K * const * w_layers,
                                        const kata::block_q8_K * x,
                                        float * out, int rows, int nb, int n_layers,
                                        volatile int * barrier_cnt, volatile int * barrier_gen) {
    const int n_blk = gridDim.x;
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int lane = qlane & 3, b0 = qlane >> 2;
    const int rows_per_blk = 32;

    for (int l = 0; l < n_layers; ++l) {
        const kata::block_q4_K * base = w_layers[l];
        for (int r0 = blockIdx.x * rows_per_blk; r0 < rows; r0 += n_blk * rows_per_blk) {
            const int row = r0 + qwarp;
            if (row < rows) {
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
                if (qlane == 0) out[row] = acc;
            }
        }
        // Grid-wide barrier between layers
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            int g = *barrier_gen;
            int old = atomicAdd(const_cast<int *>(barrier_cnt), 1);
            if (old == n_blk - 1) {
                *barrier_cnt = 0;
                __threadfence();
                *barrier_gen = g + 1;
            } else {
                while (*barrier_gen == g) {}
            }
        }
        __syncthreads();
    }
}

__global__ void graph_layer_gemv(const kata::block_q4_K * base, const kata::block_q8_K * x,
                                 float * out, int rows, int nb) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + qwarp;
    if (row >= rows) return;
    const int lane = qlane & 3, b0 = qlane >> 2;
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
    if (qlane == 0) out[row] = acc;
}
} // namespace

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const int n_layers = 40, rows = 6144, nb = 8;
    const size_t slab_bytes = static_cast<size_t>(rows) * nb * sizeof(kata::block_q4_K); // 6.75 MB * 40 = 270 MB (or 200 layers = 1.35 GB)
    const int n_virtual_layers = 200; // 1.35 GB cold!
    uint8_t * d_w = nullptr; void * d_aq = nullptr; float * d_out = nullptr;
    int * d_bc = nullptr, * d_bg = nullptr;
    (void)hipMalloc(&d_w, n_virtual_layers * slab_bytes);
    (void)hipMalloc(&d_aq, nb * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_out, rows * 4);
    (void)hipMalloc(&d_bc, 4); (void)hipMalloc(&d_bg, 4);
    (void)hipMemset(d_w, 1, n_virtual_layers * slab_bytes);
    (void)hipMemset(d_bc, 0, 4); (void)hipMemset(d_bg, 0, 4);

    std::vector<const kata::block_q4_K *> h_ptrs(n_virtual_layers);
    for (int i = 0; i < n_virtual_layers; ++i) h_ptrs[i] = reinterpret_cast<const kata::block_q4_K *>(d_w + i * slab_bytes);
    const kata::block_q4_K ** d_ptrs = nullptr;
    (void)hipMalloc(&d_ptrs, n_virtual_layers * sizeof(void *));
    (void)hipMemcpy(d_ptrs, h_ptrs.data(), n_virtual_layers * sizeof(void *), hipMemcpyHostToDevice);

    // 1. 200-node HIP Graph
    hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
    (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
    for (int i = 0; i < n_virtual_layers; ++i) {
        hipLaunchKernelGGL(graph_layer_gemv, dim3(rows/32), dim3(256), 0, st, h_ptrs[i], static_cast<const kata::block_q8_K *>(d_aq), d_out, rows, nb);
    }
    (void)hipStreamEndCapture(st, &g);
    (void)hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    auto s_graph = exp_harness::bench_cpu_ms(3, 12, [&]() { (void)hipGraphLaunch(ge, st); (void)hipStreamSynchronize(st); });

    // 2. Persistent Megakernel (42 blocks = 1 block/WGP, 1 launch!)
    auto s_pers = exp_harness::bench_cpu_ms(3, 12, [&]() {
        hipLaunchKernelGGL(persistent_40layer_gemv, dim3(42), dim3(256), 0, st, d_ptrs,
                           static_cast<const kata::block_q8_K *>(d_aq), d_out, rows, nb, n_virtual_layers, d_bc, d_bg);
        (void)hipStreamSynchronize(st);
    });
    double gb = (n_virtual_layers * slab_bytes) / 1e9;
    std::printf("H16a 200-layer 1.35 GB: HIP Graph=%.3f ms (%.1f GB/s) vs Persistent Megakernel=%.3f ms (%.1f GB/s)\n",
                s_graph.median, gb/(s_graph.median/1e3), s_pers.median, gb/(s_pers.median/1e3));

    FILE * jf = std::fopen("E:/pet/kata/experiments/016_gpu_persistent_and_waves/results.json", "w");
    std::fprintf(jf, "{\n  \"graph_200_ms\": %.3f, \"graph_gbps\": %.1f, \"persistent_200_ms\": %.3f, \"persistent_gbps\": %.1f\n}\n",
                 s_graph.median, gb/(s_graph.median/1e3), s_pers.median, gb/(s_pers.median/1e3));
    std::fclose(jf);
    return 0;
}
