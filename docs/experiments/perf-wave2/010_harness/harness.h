#pragma once
// Shared Wave 2 Micro-Harness: statistics (median, p95, mean, std), HIP event timing, JSON writer
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <vector>

#ifdef KATA_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace exp_harness {

using Clock = std::chrono::steady_clock;

struct Stats {
    double median = 0, p95 = 0, mean = 0, stdev = 0, min = 0, max = 0;
};

inline Stats compute_stats(std::vector<double> v) {
    Stats s{};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.min = v.front();
    s.max = v.back();
    s.median = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    const size_t i95 = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * n)) - 1);
    s.p95 = v[i95];
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double sq = 0.0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stdev = (n > 1) ? std::sqrt(sq / (n - 1)) : 0.0;
    return s;
}

inline Stats bench_cpu_ms(int warmup, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t;
    t.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        const auto t0 = Clock::now();
        fn();
        t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    return compute_stats(t);
}

#ifdef KATA_HAS_HIP
inline Stats bench_hip_ms(hipStream_t st, int warmup, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < warmup; ++i) fn();
    (void)hipStreamSynchronize(st);
    std::vector<double> t;
    t.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        (void)hipEventRecord(e0, st);
        fn();
        (void)hipEventRecord(e1, st);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        t.push_back(static_cast<double>(ms));
    }
    return compute_stats(t);
}
#endif

} // namespace exp_harness
