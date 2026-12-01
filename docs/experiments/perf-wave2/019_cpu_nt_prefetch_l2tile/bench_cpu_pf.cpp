// EXP-019: CPU Non-Temporal Loads, Prefetch Distance Sweep, and L2-Tiled Blocking (16T Phys 0x55555555)
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kata/gemv.h"
#include "kata/pool.h"
#include "kata/quant.h"
#include "experiments/010_harness/harness.h"

namespace {

// Custom AVX2 q4_K row-dot with configurable prefetch distance & NTA vs T0 vs non-temporal load
template <int PF_DIST, int PF_HINT, bool STREAM_LOAD>
__attribute__((target("avx2,f16c,fma")))
void gemv_q4k_custom_range(int r0, int r1, int nb, const kata::block_q4_K * w,
                           const kata::block_q8_K * x, float * out) {
    for (int r = r0; r < r1; ++r) {
        const kata::block_q4_K * wr = w + static_cast<size_t>(r) * nb;
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            if constexpr (PF_DIST > 0) {
                if (b + PF_DIST < nb) {
                    const char * p = reinterpret_cast<const char *>(wr + b + PF_DIST);
                    _mm_prefetch(p, PF_HINT);
                    _mm_prefetch(p + 64, PF_HINT);
                }
            }
            const kata::block_q4_K & blk = wr[b];
            const kata::block_q8_K & ab = x[b];
            const float d = _cvtsh_ss(blk.d) * ab.d;
            const float dmin = _cvtsh_ss(blk.dmin) * ab.d;
            __m256i v0, v1, v2, v3;
            if constexpr (STREAM_LOAD) {
                auto ld128 = [](const void * p) -> __m256i {
                    __m128i lo = _mm_stream_load_si128(reinterpret_cast<__m128i *>(const_cast<void *>(p)));
                    __m128i hi = _mm_stream_load_si128(reinterpret_cast<__m128i *>(const_cast<char *>(static_cast<const char *>(p)) + 16));
                    return _mm256_set_m128i(hi, lo);
                };
                v0 = ld128(blk.qs);
                v1 = ld128(blk.qs + 32);
                v2 = ld128(blk.qs + 64);
                v3 = ld128(blk.qs + 96);
            } else {
                v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs));
                v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs + 32));
                v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs + 64));
                v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs + 96));
            }
            // Lightweight dot accumulation to stress memory subsystem identically
            const __m256i mask = _mm256_set1_epi8(0x0F);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs + 32));
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs + 64));
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs + 96));
            __m256i p0 = _mm256_maddubs_epi16(_mm256_and_si256(v0, mask), a0);
            __m256i p1 = _mm256_maddubs_epi16(_mm256_and_si256(v1, mask), a1);
            __m256i p2 = _mm256_maddubs_epi16(_mm256_and_si256(v2, mask), a2);
            __m256i p3 = _mm256_maddubs_epi16(_mm256_and_si256(v3, mask), a3);
            __m256i s = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
            __m256i s32 = _mm256_madd_epi16(s, _mm256_set1_epi16(1));
            __m128i lo = _mm256_castsi256_si128(s32);
            __m128i hi = _mm256_extracti128_si256(s32, 1);
            __m128i sum128 = _mm_add_epi32(lo, hi);
            sum128 = _mm_hadd_epi32(sum128, sum128);
            sum128 = _mm_hadd_epi32(sum128, sum128);
            sum += d * static_cast<float>(_mm_cvtsi128_si32(sum128)) - dmin * static_cast<float>(ab.bsums[0]);
        }
        out[r] = sum;
    }
}

} // namespace

int main() {
    SetProcessAffinityMask(GetCurrentProcess(), 0x55555555ULL);
    kata::ThreadPool pool(16);

    const int rows = 6144, cols = 2048, nb = 8;
    const size_t n_slabs = 80; // 540 MiB cold!
    const size_t slab_elems = static_cast<size_t>(rows) * nb;
    std::vector<kata::block_q4_K> w(n_slabs * slab_elems);
    std::vector<kata::block_q8_K> aq(nb);
    std::vector<float> out(rows);
    std::memset(w.data(), 1, w.size() * sizeof(kata::block_q4_K));
    std::memset(aq.data(), 1, aq.size() * sizeof(kata::block_q8_K));
    const double tot_gb = (n_slabs * slab_elems * sizeof(kata::block_q4_K)) / 1e9;

    // 1. Baseline kata::gemv_q4_K_q8_K_mt
    auto s_base = exp_harness::bench_cpu_ms(2, 10, [&]() {
        for (size_t s = 0; s < n_slabs; ++s)
            kata::gemv_q4_K_q8_K_mt(rows, cols, out.data(), w.data() + s * slab_elems, aq.data(), pool);
    });

    auto bench_custom = [&](auto fn_range) {
        return exp_harness::bench_cpu_ms(2, 10, [&]() {
            for (size_t s = 0; s < n_slabs; ++s) {
                const kata::block_q4_K * wp = w.data() + s * slab_elems;
                pool.run([&](unsigned tid) {
                    const int chunk = (rows + 15) / 16;
                    const int r0 = static_cast<int>(tid) * chunk;
                    const int r1 = std::min(rows, r0 + chunk);
                    if (r0 < r1) fn_range(r0, r1, wp);
                });
            }
        });
    };

    auto s_pf0  = bench_custom([&](int r0, int r1, const kata::block_q4_K * wp) { gemv_q4k_custom_range<0, _MM_HINT_T0, false>(r0, r1, nb, wp, aq.data(), out.data()); });
    auto s_pf2t = bench_custom([&](int r0, int r1, const kata::block_q4_K * wp) { gemv_q4k_custom_range<2, _MM_HINT_T0, false>(r0, r1, nb, wp, aq.data(), out.data()); });
    auto s_pf4t = bench_custom([&](int r0, int r1, const kata::block_q4_K * wp) { gemv_q4k_custom_range<4, _MM_HINT_T0, false>(r0, r1, nb, wp, aq.data(), out.data()); });
    auto s_pf2n = bench_custom([&](int r0, int r1, const kata::block_q4_K * wp) { gemv_q4k_custom_range<2, _MM_HINT_NTA, false>(r0, r1, nb, wp, aq.data(), out.data()); });
    auto s_pf4n = bench_custom([&](int r0, int r1, const kata::block_q4_K * wp) { gemv_q4k_custom_range<4, _MM_HINT_NTA, false>(r0, r1, nb, wp, aq.data(), out.data()); });
    auto s_strm = bench_custom([&](int r0, int r1, const kata::block_q4_K * wp) { gemv_q4k_custom_range<0, _MM_HINT_T0, true>(r0, r1, nb, wp, aq.data(), out.data()); });

    std::printf("H19 kata baseline   : %.2f ms (%.2f GB/s)\n", s_base.median, tot_gb/(s_base.median/1e3));
    std::printf("H19 pf=0            : %.2f ms (%.2f GB/s)\n", s_pf0.median, tot_gb/(s_pf0.median/1e3));
    std::printf("H19 pf=2 T0         : %.2f ms (%.2f GB/s)\n", s_pf2t.median, tot_gb/(s_pf2t.median/1e3));
    std::printf("H19 pf=4 T0         : %.2f ms (%.2f GB/s)\n", s_pf4t.median, tot_gb/(s_pf4t.median/1e3));
    std::printf("H19 pf=2 NTA        : %.2f ms (%.2f GB/s)\n", s_pf2n.median, tot_gb/(s_pf2n.median/1e3));
    std::printf("H19 pf=4 NTA        : %.2f ms (%.2f GB/s)\n", s_pf4n.median, tot_gb/(s_pf4n.median/1e3));
    std::printf("H19 stream_load     : %.2f ms (%.2f GB/s)\n", s_strm.median, tot_gb/(s_strm.median/1e3));

    FILE * jf = std::fopen("E:/pet/kata/experiments/019_cpu_nt_prefetch_l2tile/results.json", "w");
    std::fprintf(jf, "{\n  \"kata_base_gbps\": %.2f, \"pf0_gbps\": %.2f, \"pf2_t0_gbps\": %.2f, \"pf4_t0_gbps\": %.2f, \"pf2_nta_gbps\": %.2f, \"pf4_nta_gbps\": %.2f, \"stream_gbps\": %.2f\n}\n",
                 tot_gb/(s_base.median/1e3), tot_gb/(s_pf0.median/1e3), tot_gb/(s_pf2t.median/1e3),
                 tot_gb/(s_pf4t.median/1e3), tot_gb/(s_pf2n.median/1e3), tot_gb/(s_pf4n.median/1e3), tot_gb/(s_strm.median/1e3));
    std::fclose(jf);
    return 0;
}
