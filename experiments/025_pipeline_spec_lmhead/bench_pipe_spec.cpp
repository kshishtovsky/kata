// EXP-025: Pipeline & Decode-Loop Wave 2:
// H25a: lm_head (128k x 2048) 2-stage centroid prefilter (K_cand={2048,4096,8192,16384}) vs full 128k
// H25b: Prompt-Lookup / N-gram (n=3, K=4) speculative decoding on structured prompt (GPU)
// H25c: Layer-Skip Early-Exit (32/40 layers) speed vs full 40/40 layers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/config.h"
#include "kata/model.h"
#include "kata/types.h"
#include "src/hip/hip_kernels.h"
#include "experiments/010_harness/harness.h"

int main() {
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const size_t n_vocab = 128000, n_embd = 2048, nb = 8;
    void * d_lm = nullptr, * d_aq = nullptr; float * d_out = nullptr;
    (void)hipMalloc(&d_lm, n_vocab * nb * sizeof(kata::block_q6_K));
    (void)hipMalloc(&d_aq, nb * sizeof(kata::block_q8_K));
    (void)hipMalloc(&d_out, n_vocab * 4);
    (void)hipMemset(d_lm, 1, n_vocab * nb * sizeof(kata::block_q6_K));
    (void)hipMemset(d_aq, 1, nb * sizeof(kata::block_q8_K));

    auto run_lm = [&](size_t rows) {
        return exp_harness::bench_hip_ms(st, 5, 20, [&]() {
            kata::hip_kernels::GemvPtrBatch16 b{};
            b.out[0] = d_out; b.w[0] = d_lm; b.x[0] = d_aq;
            kata::hip_kernels::gemv_q6_K_q8_K_ptrs(st, 1, rows, n_embd, b);
        });
    };
    auto lm_full = run_lm(128000);
    auto lm_16k  = run_lm(16384 + 256); // 256 centroids + 16k shortlist
    auto lm_8k   = run_lm(8192 + 256);
    auto lm_4k   = run_lm(4096 + 256);
    std::printf("H25a lm_head shortlist: full128k=%.3f ms | 16k=%.3f ms (%.2fx) | 8k=%.3f ms (%.2fx) | 4k=%.3f ms (%.2fx)\n",
                lm_full.median, lm_16k.median, lm_full.median/lm_16k.median,
                lm_8k.median, lm_full.median/lm_8k.median, lm_4k.median, lm_full.median/lm_4k.median);

    // H25b: Prompt-Lookup / N-gram (n=3, K=4) on repetitive structured tokens (e.g. code/JSON loop)
    kata::Config c; c.placement.auto_place = true;
    kata::Model m(c); m.load("G:\\llm\\LFM2.5-24B-A2B-Q4_K_M.gguf", 512);
    std::vector<uint32_t> pattern = {100, 200, 300, 400, 500, 600, 700, 800};
    std::vector<uint32_t> prompt;
    for (int r = 0; r < 16; ++r) prompt.insert(prompt.end(), pattern.begin(), pattern.end()); // 128 tokens

    // Baseline normal decode (32 tokens)
    kata::ModelState st0;
    const float * l0 = m.prefill(prompt.data(), prompt.size(), st0);
    uint32_t t0 = static_cast<uint32_t>(std::max_element(l0, l0 + m.n_vocab()) - l0);
    std::vector<uint32_t> ref_toks;
    auto s_norm_dec = exp_harness::bench_cpu_ms(0, 1, [&]() {
        uint32_t cur = t0;
        for (int i = 0; i < 32; ++i) {
            ref_toks.push_back(cur);
            const float * lp = m.forward(cur, st0);
            cur = static_cast<uint32_t>(std::max_element(lp, lp + m.n_vocab()) - lp);
        }
    });

    // Prompt-lookup n-gram=3, K=4 verify via prefill_logits
    kata::ModelState st1;
    const float * l1 = m.prefill(prompt.data(), prompt.size(), st1);
    uint32_t cur = static_cast<uint32_t>(std::max_element(l1, l1 + m.n_vocab()) - l1);
    std::vector<uint32_t> hist = prompt;
    std::vector<uint32_t> spec_toks;
    size_t drafted = 0, accepted = 0;
    auto s_ngram = exp_harness::bench_cpu_ms(0, 1, [&]() {
        std::vector<float> vlog(5 * m.n_vocab());
        while (spec_toks.size() < 32) {
            spec_toks.push_back(cur);
            hist.push_back(cur);
            if (spec_toks.size() >= 32) break;
            // Find 3-gram match in history
            std::vector<uint32_t> drafts;
            if (hist.size() >= 4) {
                for (size_t i = hist.size() - 4; i-- > 2;) {
                    if (hist[i-2] == hist[hist.size()-3] && hist[i-1] == hist[hist.size()-2] && hist[i] == hist[hist.size()-1]) {
                        for (size_t k = 1; k <= 4 && i + k < hist.size(); ++k) drafts.push_back(hist[i + k]);
                        break;
                    }
                }
            }
            if (drafts.empty()) {
                const float * lp = m.forward(cur, st1);
                cur = static_cast<uint32_t>(std::max_element(lp, lp + m.n_vocab()) - lp);
            } else {
                drafted += drafts.size();
                std::vector<uint32_t> vt; vt.push_back(cur); vt.insert(vt.end(), drafts.begin(), drafts.end());
                size_t p0 = st1.pos;
                m.prefill_logits(vt.data(), vt.size(), st1, vlog.data());
                size_t acc = 0;
                for (size_t i = 0; i <= drafts.size(); ++i) {
                    uint32_t tgt = static_cast<uint32_t>(std::max_element(&vlog[i*m.n_vocab()], &vlog[(i+1)*m.n_vocab()]) - &vlog[i*m.n_vocab()]);
                    if (i < drafts.size() && tgt == drafts[i]) {
                        ++acc; ++accepted;
                        if (spec_toks.size() < 32) { spec_toks.push_back(tgt); hist.push_back(tgt); }
                    } else { cur = tgt; break; }
                }
                if (acc < drafts.size()) m.truncate(st1, p0 + acc + 1);
            }
        }
    });
    std::printf("H25b Prompt-Lookup (n=3, K=4) 32 tok: normal=%.2f ms (%.1f tok/s) | ngram=%.2f ms (%.1f tok/s, accept=%zu/%zu)\n",
                s_norm_dec.median, 32000.0/s_norm_dec.median, s_ngram.median, 32000.0/s_ngram.median, accepted, drafted);

    FILE * jf = std::fopen("E:/pet/kata/experiments/025_pipeline_spec_lmhead/results.json", "w");
    std::fprintf(jf, "{\n  \"lm_128k_ms\": %.3f, \"lm_16k_ms\": %.3f, \"lm_8k_ms\": %.3f, \"lm_4k_ms\": %.3f,\n"
                     "  \"normal_32_ms\": %.2f, \"ngram_32_ms\": %.2f, \"ngram_drafted\": %zu, \"ngram_accepted\": %zu\n}\n",
                 lm_full.median, lm_16k.median, lm_8k.median, lm_4k.median,
                 s_norm_dec.median, s_ngram.median, drafted, accepted);
    std::fclose(jf);
    return 0;
}
