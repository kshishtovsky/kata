// EXP-029: Exotic — T-MAC pshufb LUT-GEMV, Decoded-Expert L3 Cache, and DRAM Page Locality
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

// H29a: T-MAC style pshufb 4-bit LUT GEMV (16-entry int8 LUT per 4 activations in L1)
__attribute__((target("avx2,fma")))
void gemv_tmac_lut_4bit(int r0, int r1, int cols, const uint8_t * w_nib,
                        const int8_t * lut16, float * out) {
    // cols/2 bytes per row; each byte has 2 nibbles -> 2 lookups into lut16[group*16]
    const int n_bytes = cols / 2;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * wr = w_nib + static_cast<size_t>(r) * n_bytes;
        __m256i acc = _mm256_setzero_si256();
        const __m256i mask = _mm256_set1_epi8(0x0F);
        for (int b = 0; b + 32 <= n_bytes; b += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + b));
            __m256i lo = _mm256_and_si256(v, mask);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            __m256i tbl = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i *>(lut16));
            __m256i r0v = _mm256_shuffle_epi8(tbl, lo);
            __m256i r1v = _mm256_shuffle_epi8(tbl, hi);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(r0v)), _mm256_set1_epi16(1)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(r1v)), _mm256_set1_epi16(1)));
        }
        out[r] = static_cast<float>(_mm256_extract_epi32(acc, 0));
    }
}

// H29b: Decoded FP16/BF16-style FP32 hot-expert L3-resident GEMV vs q4_K L3-resident GEMV
__attribute__((target("avx2,fma")))
void gemv_f32_l3(int r0, int r1, int cols, const float * w, const float * x, float * out) {
    for (int r = r0; r < r1; ++r) {
        const float * wr = w + static_cast<size_t>(r) * cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (int c = 0; c + 16 <= cols; c += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c + 8), _mm256_loadu_ps(x + c + 8), s1);
        }
        __m256 s = _mm256_add_ps(s0, s1);
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
        out[r] = _mm_cvtss_f32(h);
    }
}

} // namespace

int main() {
    SetProcessAffinityMask(GetCurrentProcess(), 0x55555555ULL);
    kata::ThreadPool pool(16);

    const int rows = 1536, cols = 2048, nb = 8;
    // H29a: T-MAC pshufb vs q4_K GEMV (L3-resident: 16 slabs = 27 MB < 96 MB V-Cache)
    std::vector<uint8_t> w_nib(16ULL * rows * (cols / 2), 0x35);
    std::vector<int8_t> lut16(16, 1);
    std::vector<kata::block_q4_K> w_q4k(16ULL * rows * nb);
    std::vector<kata::block_q8_K> aq(nb);
    std::vector<float> out(rows);
    std::memset(w_q4k.data(), 1, w_q4k.size() * sizeof(kata::block_q4_K));
    std::memset(aq.data(), 1, aq.size() * sizeof(kata::block_q8_K));

    auto s_q4k_l3 = exp_harness::bench_cpu_ms(3, 15, [&]() {
        for (int s = 0; s < 16; ++s)
            kata::gemv_q4_K_q8_K_mt(rows, cols, out.data(), w_q4k.data() + static_cast<size_t>(s) * rows * nb, aq.data(), pool);
    });
    auto s_tmac_l3 = exp_harness::bench_cpu_ms(3, 15, [&]() {
        for (int s = 0; s < 16; ++s) {
            pool.run([&](unsigned tid) {
                int ch = (rows + 15) / 16, r0 = tid * ch, r1 = std::min(rows, r0 + ch);
                if (r0 < r1) gemv_tmac_lut_4bit(r0, r1, cols, w_nib.data() + static_cast<size_t>(s) * rows * (cols / 2), lut16.data(), out.data());
            });
        }
    });

    // H29b: Decoded FP32 L3-resident expert (4 slabs x 12 MB = 48 MB < 96 MB V-Cache) vs q4_K
    std::vector<float> w_f32(4ULL * rows * cols, 0.01f), x_f32(cols, 0.1f);
    auto s_dec_l3 = exp_harness::bench_cpu_ms(3, 15, [&]() {
        for (int s = 0; s < 4; ++s) {
            pool.run([&](unsigned tid) {
                int ch = (rows + 15) / 16, r0 = tid * ch, r1 = std::min(rows, r0 + ch);
                if (r0 < r1) gemv_f32_l3(r0, r1, cols, w_f32.data() + static_cast<size_t>(s) * rows * cols, x_f32.data(), out.data());
            });
        }
    });
    auto s_q4_4 = exp_harness::bench_cpu_ms(3, 15, [&]() {
        for (int s = 0; s < 4; ++s)
            kata::gemv_q4_K_q8_K_mt(rows, cols, out.data(), w_q4k.data() + static_cast<size_t>(s) * rows * nb, aq.data(), pool);
    });

    // H29e: DRAM Page Locality (sequential 64B vs 4KB page-strided 256 MB read)
    const size_t sz = 256ULL * 1024 * 1024;
    std::vector<uint64_t> dbuf(sz / 8, 1);
    auto s_seq = exp_harness::bench_cpu_ms(2, 10, [&]() {
        volatile uint64_t acc = 0;
        for (size_t i = 0; i < dbuf.size(); i += 8) acc += dbuf[i];
    });
    auto s_str = exp_harness::bench_cpu_ms(2, 10, [&]() {
        volatile uint64_t acc = 0;
        const size_t n_pages = dbuf.size() / 512;
        for (size_t p = 0; p < 512; ++p)
            for (size_t pg = 0; pg < n_pages; ++pg) acc += dbuf[pg * 512 + p];
    });

    std::printf("H29a L3 16-exp: q4_K=%.3f ms vs T-MAC pshufb=%.3f ms (%.2fx)\n",
                s_q4k_l3.median, s_tmac_l3.median, s_q4k_l3.median / s_tmac_l3.median);
    std::printf("H29b L3 4-exp : q4_K=%.3f ms vs Decoded-FP32=%.3f ms (%.2fx)\n",
                s_q4_4.median, s_dec_l3.median, s_q4_4.median / s_dec_l3.median);
    std::printf("H29e DRAM 256MB: seq_64B=%.2f ms vs page_stride_4KB=%.2f ms (%.2fx slower)\n",
                s_seq.median, s_str.median, s_str.median / s_seq.median);

    FILE * jf = std::fopen("E:/pet/kata/experiments/029_exotic_tmac_decoded_cache_entropy/results.json", "w");
    std::fprintf(jf, "{\n  \"l3_q4k_16_ms\": %.3f, \"l3_tmac_16_ms\": %.3f,\n"
                     "  \"l3_q4k_4_ms\": %.3f, \"l3_decoded_f32_4_ms\": %.3f,\n"
                     "  \"dram_seq_ms\": %.2f, \"dram_4kb_stride_ms\": %.2f\n}\n",
                 s_q4k_l3.median, s_tmac_l3.median, s_q4_4.median, s_dec_l3.median, s_seq.median, s_str.median);
    std::fclose(jf);
    return 0;
}
