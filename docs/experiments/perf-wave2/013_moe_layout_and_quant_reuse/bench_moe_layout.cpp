// EXP-013: MoE Layout (Interleaved vs Contiguous), Quantize-Once Reuse, and ilp4 inside moe_gpu_layer
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/types.h"
#include "src/hip/hip_kernels.h"
#include "experiments/010_harness/harness.h"

namespace {
__device__ __forceinline__ float f16_dev(uint16_t h) { _Float16 f; __builtin_memcpy(&f, &h, 2); return static_cast<float>(f); }
__device__ __forceinline__ int sdot4_dev(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
__device__ __forceinline__ void scale_min_dev(int j, const uint8_t * q, unsigned char * sc, unsigned char * m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

// H13a: Interleaved [row][expert][nb] vs per-expert [expert][row][nb]
__global__ void gemv_q4k_interleaved(const kata::block_q4_K * __restrict__ w_interleaved,
                                     const kata::block_q8_K * __restrict__ aq,
                                     const uint32_t * __restrict__ exp_ids,
                                     float * __restrict__ out, int rows, int nb, int n_exp, int top_k) {
    const int qwarp = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int slot = blockIdx.y;
    const int row = blockIdx.x * 32 + qwarp;
    if (slot >= top_k || row >= rows) return;
    const uint32_t e = exp_ids[slot];
    const int lane = qlane & 3, b0 = qlane >> 2;
    const kata::block_q4_K * row_ptr = w_interleaved + (static_cast<size_t>(row) * n_exp + e) * nb;
    float acc = 0.0f;
    for (int bb = b0; bb < nb; bb += 2) {
        const kata::block_q4_K & blk = row_ptr[bb];
        const kata::block_q8_K & ab = aq[bb];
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
    if (qlane == 0) out[slot * rows + row] = acc;
}
} // namespace

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    // Cold 38-layer MoE (each layer: 4 experts x 1536 x 2048 q4_K gate + up)
    const int n_moe = 38, n_exp = 64, top_k = 4, rows = 1536, cols = 2048, nb = 8;
    const size_t exp_bytes = static_cast<size_t>(rows) * nb * sizeof(kata::block_q4_K); // 1.69 MiB
    const size_t layer_bytes = top_k * exp_bytes; // 6.75 MiB (gate only; 38 layers = 256.5 MiB)
    // Use 4x copies of 38 layers = 1026 MiB cold!
    const size_t copies = 4;
    void * d_pool = nullptr;
    (void)hipMalloc(&d_pool, copies * n_moe * layer_bytes);
    (void)hipMemset(d_pool, 1, copies * n_moe * layer_bytes);
    void * d_aq = nullptr, * d_in = nullptr, * d_out = nullptr;
    uint32_t * d_eids = nullptr;
    (void)hipMalloc(&d_aq, nb * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_in, cols * 4);
    (void)hipMalloc(&d_out, top_k * rows * 4);
    (void)hipMalloc(&d_eids, top_k * 4);
    uint32_t h_eids[4] = {0, 1, 2, 3};
    (void)hipMemcpy(d_eids, h_eids, 16, hipMemcpyHostToDevice);

    // H13a: Per-expert contiguous vs Interleaved (4 slabs per call)
    auto s_contig = exp_harness::bench_hip_ms(st, 3, 12, [&]() {
        for (size_t c = 0; c < copies * n_moe; ++c) {
            kata::hip_kernels::GemvPtrBatch16 b{};
            const uint8_t * base = static_cast<const uint8_t *>(d_pool) + c * layer_bytes;
            for (int k = 0; k < top_k; ++k) {
                b.w[k] = base + k * exp_bytes; b.x[k] = d_aq; b.out[k] = static_cast<float *>(d_out) + k * rows;
            }
            kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, top_k, rows, cols, b);
        }
    });
    auto s_inter = exp_harness::bench_hip_ms(st, 3, 12, [&]() {
        for (size_t c = 0; c < copies * n_moe; ++c) {
            const auto * base = reinterpret_cast<const kata::block_q4_K *>(static_cast<const uint8_t *>(d_pool) + c * layer_bytes);
            hipLaunchKernelGGL(gemv_q4k_interleaved, dim3((rows + 31) / 32, top_k), dim3(256), 0, st,
                               base, static_cast<const kata::block_q8_K *>(d_aq), d_eids,
                               static_cast<float *>(d_out), rows, nb, top_k, top_k);
        }
    });

    // H13b: Quantize once vs quantize x4 per layer (x38 layers)
    auto s_q1 = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < n_moe; ++l) kata::hip_kernels::quantize_q8_K(st, static_cast<const float *>(d_in), d_aq, cols);
    });
    auto s_q4 = exp_harness::bench_hip_ms(st, 5, 20, [&]() {
        for (int l = 0; l < n_moe; ++l)
            for (int k = 0; k < 4; ++k) kata::hip_kernels::quantize_q8_K(st, static_cast<const float *>(d_in), d_aq, cols);
    });

    const double tot_gb = (copies * n_moe * layer_bytes) / 1e9;
    std::printf("H13a Contiguous 1.03 GB: %.3f ms (%.1f GB/s) | Interleaved: %.3f ms (%.1f GB/s)\n",
                s_contig.median, tot_gb / (s_contig.median / 1e3),
                s_inter.median, tot_gb / (s_inter.median / 1e3));
    std::printf("H13b Quantize x1 (38 layers): %.3f ms vs Quantize x4: %.3f ms (saved %.3f ms)\n",
                s_q1.median, s_q4.median, s_q4.median - s_q1.median);

    FILE * jf = std::fopen("E:/pet/kata/experiments/013_moe_layout_and_quant_reuse/results.json", "w");
    std::fprintf(jf, "{\n  \"contig_ms\": %.3f, \"contig_gbps\": %.1f,\n  \"interleaved_ms\": %.3f, \"interleaved_gbps\": %.1f,\n"
                     "  \"quant_1x_ms\": %.3f, \"quant_4x_ms\": %.3f\n}\n",
                 s_contig.median, tot_gb / (s_contig.median / 1e3),
                 s_inter.median, tot_gb / (s_inter.median / 1e3),
                 s_q1.median, s_q4.median);
    std::fclose(jf);
    return 0;
}
