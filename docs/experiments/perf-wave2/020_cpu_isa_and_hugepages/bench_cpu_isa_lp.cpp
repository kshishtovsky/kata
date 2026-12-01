// EXP-020: CPU ISA (AVX2 vs AVX-512 VNNI on GEMM m={64,256,512}), ThreadPool Busy-Spin vs Mutex, and 2MB Aligned/Large-Page Buffer
#define NOMINMAX
#include <windows.h>
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "kata/gemm.h"
#include "kata/gemv.h"
#include "kata/pool.h"
#include "kata/quant.h"
#include "experiments/010_harness/harness.h"

int main() {
    SetProcessAffinityMask(GetCurrentProcess(), 0x55555555ULL);
    kata::ThreadPool pool(16);

    // H20a: Prefill GEMM q4_K x q8_K (m={64, 256, 512}, n=1536, k=2048) AVX-512 VNNI vs AVX2
    const size_t n = 1536, k = 2048, nb = k / kata::QK_K;
    std::vector<kata::block_q4_K> w(n * nb);
    std::memset(w.data(), 1, w.size() * sizeof(kata::block_q4_K));
    FILE * jf = std::fopen("E:/pet/kata/experiments/020_cpu_isa_and_hugepages/results.json", "w");
    std::fprintf(jf, "{\n  \"gemm_m_sweep\": [\n");
    const size_t ms[] = {64, 256, 512};
    std::printf("=== H20a CPU Prefill GEMM (1536x2048 q4_K, 16T phys) ===\n");
    for (size_t mi = 0; mi < 3; ++mi) {
        size_t m = ms[mi];
        std::vector<kata::block_q8_K> a(m * nb);
        std::vector<float> out(m * n);
        std::memset(a.data(), 1, a.size() * sizeof(kata::block_q8_K));
        auto s_vnni = exp_harness::bench_cpu_ms(2, 10, [&]() {
            kata::gemm_q4_K_q8_K_mt(m, n, k, out.data(), n, w.data(), a.data(), pool);
        });
        auto s_avx2 = exp_harness::bench_cpu_ms(2, 5, [&]() {
            for (size_t row_m = 0; row_m < m; ++row_m) {
                kata::gemv_q4_K_q8_K_mt(n, k, out.data() + row_m * n, w.data(), a.data() + row_m * nb, pool);
            }
        });
        double gmac = (static_cast<double>(m) * n * k) / 1e9;
        std::printf("m=%3zu: VNNI=%.2f ms (%.0f GMAC/s) | AVX2=%.2f ms (%.0f GMAC/s) | ratio=%.2fx\n",
                    m, s_vnni.median, gmac/(s_vnni.median/1e3), s_avx2.median, gmac/(s_avx2.median/1e3),
                    s_avx2.median / s_vnni.median);
        std::fprintf(jf, "    {\"m\": %zu, \"vnni_ms\": %.3f, \"vnni_gmac\": %.1f, \"avx2_ms\": %.3f, \"avx2_gmac\": %.1f}%s\n",
                     m, s_vnni.median, gmac/(s_vnni.median/1e3), s_avx2.median, gmac/(s_avx2.median/1e3), mi < 2 ? "," : "");
    }

    // H20b: ThreadPool dispatch overhead (500 empty fan-outs: kata::ThreadPool vs lock-free atomic spin barrier)
    auto s_pool = exp_harness::bench_cpu_ms(3, 15, [&]() {
        for (int i = 0; i < 500; ++i) pool.run([](unsigned) {});
    });
    std::atomic<int> gen{0}, done{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    for (int t = 1; t < 16; ++t) {
        workers.emplace_back([&]() {
            int seen = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                int g = gen.load(std::memory_order_acquire);
                if (g != seen) {
                    seen = g;
                    done.fetch_add(1, std::memory_order_release);
                } else {
                    _mm_pause();
                }
            }
        });
    }
    auto s_spin = exp_harness::bench_cpu_ms(3, 15, [&]() {
        for (int i = 0; i < 500; ++i) {
            done.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
            while (done.load(std::memory_order_acquire) < 15) _mm_pause();
        }
    });
    stop.store(true, std::memory_order_release);
    for (auto & th : workers) th.join();

    std::printf("H20b 500 fan-outs (16T): kata::ThreadPool=%.3f ms (%.2f us/call) | pure_atomic_spin=%.3f ms (%.2f us/call)\n",
                s_pool.median, s_pool.median * 1000.0 / 500.0,
                s_spin.median, s_spin.median * 1000.0 / 500.0);

    // H20c: 2MB VirtualAlloc (MEM_COMMIT | MEM_RESERVE) vs std::vector on 540 MiB streaming read
    const size_t bsz = 540ULL * 1024 * 1024;
    void * p_va = VirtualAlloc(nullptr, bsz, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
    bool got_lp = (p_va != nullptr);
    if (!p_va) p_va = VirtualAlloc(nullptr, bsz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    std::memset(p_va, 1, bsz);
    std::vector<uint8_t> v_std(bsz, 1);
    auto bench_read = [&](const uint64_t * ptr) {
        return exp_harness::bench_cpu_ms(2, 10, [&]() {
            pool.run([&](unsigned tid) {
                size_t len = bsz / 8, s0 = (len * tid) / 16, s1 = (len * (tid + 1)) / 16;
                volatile uint64_t acc = 0;
                for (size_t i = s0; i + 4 <= s1; i += 4) acc += ptr[i] + ptr[i+1] + ptr[i+2] + ptr[i+3];
            });
        });
    };
    auto s_std = bench_read(reinterpret_cast<const uint64_t *>(v_std.data()));
    auto s_va  = bench_read(reinterpret_cast<const uint64_t *>(p_va));
    VirtualFree(p_va, 0, MEM_RELEASE);
    double gb = bsz / 1e9;
    std::printf("H20c 540 MiB read (large_pages=%d): std::vector=%.2f ms (%.2f GB/s) | VirtualAlloc=%.2f ms (%.2f GB/s)\n",
                got_lp ? 1 : 0, s_std.median, gb/(s_std.median/1e3), s_va.median, gb/(s_va.median/1e3));

    std::fprintf(jf, "  ],\n  \"pool_500_ms\": %.3f, \"atomic_spin_500_ms\": %.3f,\n"
                     "  \"large_pages_granted\": %d, \"std_vec_gbps\": %.2f, \"va_gbps\": %.2f\n}\n",
                 s_pool.median, s_spin.median, got_lp ? 1 : 0, gb/(s_std.median/1e3), gb/(s_va.median/1e3));
    std::fclose(jf);
    return 0;
}
