// EXP-006: CPU Decode & Prefill Optimization Sweep
// 1) Thread count & Windows CCD0/CCD1/SMT affinity pinning (SetProcessAffinityMask)
// 2) ThreadPool spin_us sweep (0, 200, 2000, 10000)
// 3) KATA_KVQ (kv_int8_min_kv) at ctx=2048 & ctx=8192
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "kata/config.h"
#include "kata/model.h"

namespace {
using Clock = std::chrono::steady_clock;

struct Stats { double p_tps, d_med_ms, d_p95_ms, d_tps; };

Stats run_cpu_bench(kata::Model & m, const std::vector<uint32_t> & prompt, size_t n_decode) {
    // Warmup
    {
        kata::ModelState st;
        const float * l = m.prefill(prompt.data(), prompt.size(), st);
        uint32_t t = static_cast<uint32_t>(std::max_element(l, l + m.n_vocab()) - l);
        for (int w = 0; w < 3; ++w) {
            l = m.forward(t, st);
            t = static_cast<uint32_t>(std::max_element(l, l + m.n_vocab()) - l);
        }
    }
    kata::ModelState st;
    const auto p0 = Clock::now();
    const float * l = m.prefill(prompt.data(), prompt.size(), st);
    double p_ms = std::chrono::duration<double, std::milli>(Clock::now() - p0).count();
    uint32_t t = static_cast<uint32_t>(std::max_element(l, l + m.n_vocab()) - l);

    std::vector<double> d_times;
    for (size_t d = 0; d < n_decode; ++d) {
        const auto d0 = Clock::now();
        l = m.forward(t, st);
        d_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - d0).count());
        t = static_cast<uint32_t>(std::max_element(l, l + m.n_vocab()) - l);
    }
    std::sort(d_times.begin(), d_times.end());
    double med = d_times[d_times.size() / 2];
    double p95 = d_times[static_cast<size_t>(std::ceil(0.95 * d_times.size())) - 1];
    return {1000.0 * prompt.size() / p_ms, med, p95, 1000.0 / med};
}
} // namespace

int main() {
    const std::string model_path = "G:\\llm\\LFM2.5-24B-A2B-Q4_K_M.gguf";
    std::vector<uint32_t> prompt512(512);
    for (size_t i = 0; i < prompt512.size(); ++i) prompt512[i] = static_cast<uint32_t>((i * 131 + 17) % 1000 + 10);

    FILE * jf = std::fopen("E:/pet/kata/experiments/006_cpu_decode_prefill/results.json", "w");
    std::fprintf(jf, "{\n  \"runs\": [\n");

    auto test_cfg = [&](const char * label, unsigned threads, DWORD_PTR aff_mask, unsigned spin_us, size_t kv_int8, bool last) {
        if (aff_mask != 0) SetProcessAffinityMask(GetCurrentProcess(), aff_mask);
        else SetProcessAffinityMask(GetCurrentProcess(), 0xFFFFFFFFULL);

        kata::Config c;
        c.threads = threads;
        c.spin_us = spin_us;
        c.kv_int8_min_kv = kv_int8;
        kata::Model m(c);
        m.load(model_path, 1024);
        Stats s = run_cpu_bench(m, prompt512, 12);
        std::printf("%-26s | T=%2u mask=0x%08llx spin=%5u | prefill=%6.1f tok/s | decode=%5.2f ms (%.1f tok/s, p95=%.2f)\n",
                    label, threads, static_cast<unsigned long long>(aff_mask), spin_us,
                    s.p_tps, s.d_med_ms, s.d_tps, s.d_p95_ms);
        std::fprintf(jf, "    {\"label\": \"%s\", \"threads\": %u, \"spin_us\": %u, \"prefill_tps\": %.1f, \"decode_ms\": %.2f, \"decode_tps\": %.2f}%s\n",
                     label, threads, spin_us, s.p_tps, s.d_med_ms, s.d_tps, last ? "" : ",");
    };

    test_cfg("16T unpinned (base)", 16, 0, 0, 0, false);
    test_cfg("8T CCD0 physical", 8, 0x00005555ULL, 0, 0, false);
    test_cfg("16T CCD0+SMT", 16, 0x0000FFFFULL, 0, 0, false);
    test_cfg("16T CCD0+CCD1 phys", 16, 0x55555555ULL, 0, 0, false);
    test_cfg("24T all", 24, 0xFFFFFFFFULL, 0, 0, false);
    test_cfg("32T all", 32, 0xFFFFFFFFULL, 0, 0, false);
    test_cfg("16T phys spin=200", 16, 0x55555555ULL, 200, 0, false);
    test_cfg("16T phys spin=20000", 16, 0x55555555ULL, 20000, 0, true);

    std::fprintf(jf, "  ]\n}\n");
    std::fclose(jf);
    return 0;
}
