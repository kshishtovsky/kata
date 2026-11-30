// EXP-006b: CPU shortconv_step SoA vs AoS + Thread/Affinity GEMV microbenchmark
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "kata/gemv.h"
#include "kata/pool.h"
#include "kata/quant.h"
#include "kata/shortconv.h"

namespace {
using Clock = std::chrono::steady_clock;

__attribute__((target("avx2,fma")))
void shortconv_step_soa_avx2(const float * b, const float * c, const float * x,
                             float * hist, const float * kern_soa, size_t nc, float * out) {
    float * h0 = hist;
    float * h1 = hist + nc;
    const float * k0p = kern_soa;
    const float * k1p = kern_soa + nc;
    const float * k2p = kern_soa + 2 * nc;
    size_t e = 0;
    for (; e + 8 <= nc; e += 8) {
        const __m256 bxe = _mm256_mul_ps(_mm256_loadu_ps(b + e), _mm256_loadu_ps(x + e));
        const __m256 cv  = _mm256_loadu_ps(c + e);
        const __m256 h0v = _mm256_loadu_ps(h0 + e);
        const __m256 h1v = _mm256_loadu_ps(h1 + e);
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(k2p + e), bxe);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(k1p + e), h1v, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(k0p + e), h0v, acc);
        _mm256_storeu_ps(out + e, _mm256_mul_ps(cv, acc));
        _mm256_storeu_ps(h0 + e, h1v);
        _mm256_storeu_ps(h1 + e, bxe);
    }
    for (; e < nc; ++e) {
        const float bxe = b[e] * x[e];
        const float s = k0p[e] * h0[e] + k1p[e] * h1[e] + k2p[e] * bxe;
        out[e] = c[e] * s;
        h0[e] = h1[e]; h1[e] = bxe;
    }
}
} // namespace

int main() {
    const size_t nc = 2048;
    std::vector<float> b(nc, 0.5f), c(nc, 0.3f), x(nc, 0.7f);
    std::vector<float> hist1(2 * nc, 0.1f), hist2(2 * nc, 0.1f);
    std::vector<float> kern_aos(3 * nc), kern_soa(3 * nc);
    for (size_t e = 0; e < nc; ++e) {
        for (int t = 0; t < 3; ++t) {
            float v = 0.01f * static_cast<float>((e + t) % 17 + 1);
            kern_aos[e * 3 + t] = v;
            kern_soa[t * nc + e] = v;
        }
    }
    std::vector<float> out1(nc), out2(nc);
    kata::shortconv_step(b.data(), c.data(), x.data(), hist1.data(), kern_aos.data(), 2, nc, out1.data());
    shortconv_step_soa_avx2(b.data(), c.data(), x.data(), hist2.data(), kern_soa.data(), nc, out2.data());
    double err = 0;
    for (size_t e = 0; e < nc; ++e) err = std::max(err, static_cast<double>(std::fabs(out1[e] - out2[e])));
    std::printf("shortconv SoA max_abs_diff = %.3e\n", err);

    auto bench_conv = [&](bool soa) {
        std::vector<double> t;
        for (int r = 0; r < 50; ++r) {
            const auto t0 = Clock::now();
            for (int l = 0; l < 30; ++l) {
                if (soa) shortconv_step_soa_avx2(b.data(), c.data(), x.data(), hist2.data(), kern_soa.data(), nc, out2.data());
                else kata::shortconv_step(b.data(), c.data(), x.data(), hist1.data(), kern_aos.data(), 2, nc, out1.data());
            }
            if (r >= 10) t.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    double us_aos = bench_conv(false);
    double us_soa = bench_conv(true);
    std::printf("shortconv_step (x30): AoS=%.2f us -> SoA=%.2f us (%.2fx)\n", us_aos, us_soa, us_aos / us_soa);

    // Cold 512 MiB q4_K GEMV across thread/affinity configs
    const int rows = 6144, cols = 2048, nb = cols / kata::QK_K;
    const size_t n_slabs = 80; // 80 * 6.75 MiB = 540 MiB (> 96 MiB V-Cache!)
    const size_t slab_elems = static_cast<size_t>(rows) * nb;
    std::vector<kata::block_q4_K> w(n_slabs * slab_elems);
    std::vector<kata::block_q8_K> aq(nb);
    std::vector<float> out(rows);
    std::memset(w.data(), 1, w.size() * sizeof(kata::block_q4_K));
    std::memset(aq.data(), 1, aq.size() * sizeof(kata::block_q8_K));

    auto bench_gemv = [&](const char * label, unsigned thr, DWORD_PTR mask) {
        SetProcessAffinityMask(GetCurrentProcess(), mask);
        kata::ThreadPool pool(thr);
        std::vector<double> t;
        for (int r = 0; r < 12; ++r) {
            const auto t0 = Clock::now();
            for (size_t s = 0; s < n_slabs; ++s) {
                kata::gemv_q4_K_q8_K_mt(rows, cols, out.data(), w.data() + s * slab_elems, aq.data(), pool);
            }
            if (r >= 2) t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        double med = t[t.size() / 2];
        double gbps = (n_slabs * slab_elems * sizeof(kata::block_q4_K) / 1e9) / (med / 1e3);
        std::printf("%-24s: med=%.2f ms = %.2f GB/s\n", label, med, gbps);
        return gbps;
    };

    std::printf("\n=== Cold 540 MiB CPU q4_K GEMV ===\n");
    double g8 = bench_gemv("8T CCD0 physical", 8, 0x00005555ULL);
    double g16p = bench_gemv("16T CCD0+CCD1 physical", 16, 0x55555555ULL);
    double g16u = bench_gemv("16T unpinned", 16, 0xFFFFFFFFULL);
    double g32 = bench_gemv("32T all", 32, 0xFFFFFFFFULL);

    FILE * jf = std::fopen("E:/pet/kata/experiments/006_cpu_decode_prefill/results.json", "w");
    std::fprintf(jf, "{\n"
                     "  \"shortconv_aos_us\": %.2f, \"shortconv_soa_us\": %.2f,\n"
                     "  \"gemv_8t_ccd0_gbps\": %.2f, \"gemv_16t_phys_gbps\": %.2f,\n"
                     "  \"gemv_16t_unpinned_gbps\": %.2f, \"gemv_32t_all_gbps\": %.2f\n"
                     "}\n", us_aos, us_soa, g8, g16p, g16u, g32);
    std::fclose(jf);
    return 0;
}
