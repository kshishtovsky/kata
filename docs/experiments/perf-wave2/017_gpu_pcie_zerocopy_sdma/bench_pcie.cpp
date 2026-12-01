// EXP-017: GPU PCIe Zero-Copy vs Explicit Pinned/Pageable Copy + Multi-Stream SDMA Overlap
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/types.h"
#include "experiments/010_harness/harness.h"

namespace {
__global__ void sum_u4_kernel(const uint4 * __restrict__ src, uint4 * __restrict__ out, size_t n_vec) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0xdeadbeefu && acc.y == 0xdeadbeefu) out[idx & 63] = acc;
}
} // namespace

int main() {
    hipStream_t st1 = nullptr, st2 = nullptr;
    (void)hipStreamCreate(&st1); (void)hipStreamCreate(&st2);

    const size_t max_bytes = 16ULL * 1024 * 1024;
    void * h_pinned = nullptr, * h_mapped = nullptr, * d_buf = nullptr, * d_buf2 = nullptr, * d_out = nullptr;
    (void)hipHostMalloc(&h_pinned, max_bytes);
    (void)hipHostMalloc(&h_mapped, max_bytes, hipHostMallocMapped);
    std::vector<uint8_t> h_page(max_bytes, 3);
    (void)hipMalloc(&d_buf, max_bytes);
    (void)hipMalloc(&d_buf2, max_bytes);
    (void)hipMalloc(&d_out, 4096);
    void * d_mapped_ptr = nullptr;
    (void)hipHostGetDevicePointer(&d_mapped_ptr, h_mapped, 0);

    FILE * jf = std::fopen("E:/pet/kata/experiments/017_gpu_pcie_zerocopy_sdma/results.json", "w");
    std::fprintf(jf, "{\n  \"pcie_sweep\": [\n");
    const size_t sizes[] = {64*1024, 256*1024, 1024*1024, 4*1024*1024, 16*1024*1024};
    std::printf("=== H17a/b PCIe Chunk Sweep (H2D+Read vs Zero-Copy Mapped) ===\n");
    for (size_t si = 0; si < 5; ++si) {
        size_t sz = sizes[si], nvec = sz / 16;
        auto s_pin = exp_harness::bench_hip_ms(st1, 3, 15, [&]() {
            (void)hipMemcpyAsync(d_buf, h_pinned, sz, hipMemcpyHostToDevice, st1);
            hipLaunchKernelGGL(sum_u4_kernel, dim3(42*4), dim3(256), 0, st1, static_cast<const uint4 *>(d_buf), static_cast<uint4 *>(d_out), nvec);
        });
        auto s_pag = exp_harness::bench_hip_ms(st1, 3, 15, [&]() {
            (void)hipMemcpyAsync(d_buf, h_page.data(), sz, hipMemcpyHostToDevice, st1);
            hipLaunchKernelGGL(sum_u4_kernel, dim3(42*4), dim3(256), 0, st1, static_cast<const uint4 *>(d_buf), static_cast<uint4 *>(d_out), nvec);
        });
        auto s_zc = exp_harness::bench_hip_ms(st1, 3, 15, [&]() {
            hipLaunchKernelGGL(sum_u4_kernel, dim3(42*4), dim3(256), 0, st1, static_cast<const uint4 *>(d_mapped_ptr), static_cast<uint4 *>(d_out), nvec);
        });
        double gb = sz / 1e9;
        std::printf("%5zu KB: pinned=%.3f ms (%.1f GB/s) | pageable=%.3f ms (%.1f GB/s) | zero-copy=%.3f ms (%.1f GB/s)\n",
                    sz/1024, s_pin.median, gb/(s_pin.median/1e3),
                    s_pag.median, gb/(s_pag.median/1e3),
                    s_zc.median, gb/(s_zc.median/1e3));
        std::fprintf(jf, "    {\"kb\": %zu, \"pinned_gbps\": %.2f, \"pageable_gbps\": %.2f, \"zerocopy_gbps\": %.2f}%s\n",
                     sz/1024, gb/(s_pin.median/1e3), gb/(s_pag.median/1e3), gb/(s_zc.median/1e3), si < 4 ? "," : "");
    }

    // H17c: 2-Stream SDMA H2D Copy + Compute overlap vs 1-Stream serial (8 x 4MB chunks)
    const size_t csz = 4 * 1024 * 1024, cnvec = csz / 16;
    auto s_1st = exp_harness::bench_hip_ms(st1, 3, 12, [&]() {
        for (int i = 0; i < 8; ++i) {
            (void)hipMemcpyAsync(d_buf, h_pinned, csz, hipMemcpyHostToDevice, st1);
            hipLaunchKernelGGL(sum_u4_kernel, dim3(42*4), dim3(256), 0, st1, static_cast<const uint4 *>(d_buf), static_cast<uint4 *>(d_out), cnvec);
        }
    });
    auto s_2st = exp_harness::bench_cpu_ms(3, 12, [&]() {
        for (int i = 0; i < 8; ++i) {
            hipStream_t s = (i & 1) ? st2 : st1;
            void * db = (i & 1) ? d_buf2 : d_buf;
            (void)hipMemcpyAsync(db, h_pinned, csz, hipMemcpyHostToDevice, s);
            hipLaunchKernelGGL(sum_u4_kernel, dim3(42*4), dim3(256), 0, s, static_cast<const uint4 *>(db), static_cast<uint4 *>(d_out), cnvec);
        }
        (void)hipStreamSynchronize(st1);
        (void)hipStreamSynchronize(st2);
    });
    std::printf("H17c SDMA 8x4MB: 1-stream=%.3f ms vs 2-stream=%.3f ms (%.2fx)\n",
                s_1st.median, s_2st.median, s_1st.median / s_2st.median);
    std::fprintf(jf, "  ],\n  \"sdma_1stream_ms\": %.3f, \"sdma_2stream_ms\": %.3f\n}\n", s_1st.median, s_2st.median);
    std::fclose(jf);
    return 0;
}
