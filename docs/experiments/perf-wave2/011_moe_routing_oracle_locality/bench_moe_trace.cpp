// EXP-011: Real MoE Routing Trace Analysis on LFM2.5-24B-A2B-Q4_K_M
// H11a: Temporal locality (overlap between step t and t-1)
// H11b: Cache policy sweep (Static-Hot, LRU, LFU, Belady Oracle) across cap={4,8,16,24,32}/layer
// H11c: Prefill batch expert reuse (distinct experts per batch B={1,4,8,16,32,64})
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "kata/config.h"
#include "kata/model.h"

int main() {
    const std::string model_path = "G:\\llm\\LFM2.5-24B-A2B-Q4_K_M.gguf";
    kata::Config c;
    c.threads = 16;
    kata::Model m(c);
    m.load(model_path, 512);

    const size_t n_moe = 38, n_exp = 64, top_k = 4;
    const size_t n_steps = 128;
    std::vector<uint32_t> prompt(64);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 173 + 29) % 5000 + 10);

    m.routing_record_start();
    kata::ModelState st;
    const float * logits = m.prefill(prompt.data(), prompt.size(), st);
    uint32_t tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
    for (size_t s = 0; s < n_steps; ++s) {
        logits = m.forward(tok, st);
        tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
    }
    auto trouts = m.routing_record_take();
    const size_t actual_steps = trouts.size();
    std::vector<uint32_t> rec(actual_steps * n_moe * top_k);
    for (size_t s = 0; s < actual_steps; ++s) {
        std::copy(trouts[s].expert.begin(), trouts[s].expert.end(), rec.begin() + s * n_moe * top_k);
    }
    std::printf("Recorded %zu decode steps (%zu MoE layers, top_%zu)\n", actual_steps, n_moe, top_k);

    // H11a: Temporal locality overlap(t, t-1)
    size_t overlap_hits = 0, overlap_tot = 0;
    for (size_t s = 1; s < actual_steps; ++s) {
        for (size_t l = 0; l < n_moe; ++l) {
            const uint32_t * prev = &rec[((s - 1) * n_moe + l) * top_k];
            const uint32_t * curr = &rec[(s * n_moe + l) * top_k];
            for (size_t i = 0; i < top_k; ++i) {
                ++overlap_tot;
                for (size_t j = 0; j < top_k; ++j) {
                    if (curr[i] == prev[j]) { ++overlap_hits; break; }
                }
            }
        }
    }
    const double temporal_overlap_pct = 100.0 * overlap_hits / overlap_tot;
    std::printf("H11a Temporal overlap(t, t-1): %.2f%% (random uniform = %.2f%%)\n",
                temporal_overlap_pct, 100.0 * top_k / n_exp);

    // H11b: Cache policy sweep across cap={4, 8, 16, 24, 32} experts/layer
    auto eval_policy = [&](size_t cap, int policy) -> double {
        // policy: 0=Static-Hot (oracle frequency), 1=LRU, 2=LFU, 3=Belady Oracle
        size_t hits = 0, total = actual_steps * n_moe * top_k;
        for (size_t l = 0; l < n_moe; ++l) {
            std::vector<uint32_t> cache;
            std::vector<size_t> freq(n_exp, 0), last_use(n_exp, 0);
            if (policy == 0) {
                std::vector<std::pair<size_t, uint32_t>> cnt(n_exp);
                for (uint32_t e = 0; e < n_exp; ++e) cnt[e] = {0, e};
                for (size_t s = 0; s < actual_steps; ++s)
                    for (size_t i = 0; i < top_k; ++i) cnt[rec[(s * n_moe + l) * top_k + i]].first++;
                std::sort(cnt.begin(), cnt.end(), [](auto a, auto b) { return a.first > b.first; });
                for (size_t c_i = 0; c_i < cap; ++c_i) cache.push_back(cnt[c_i].second);
            }
            for (size_t s = 0; s < actual_steps; ++s) {
                for (size_t i = 0; i < top_k; ++i) {
                    const uint32_t e = rec[(s * n_moe + l) * top_k + i];
                    auto it = std::find(cache.begin(), cache.end(), e);
                    if (it != cache.end()) {
                        ++hits;
                        freq[e]++;
                        last_use[e] = s * top_k + i;
                        continue;
                    }
                    if (policy == 0) continue;
                    if (cache.size() < cap) {
                        cache.push_back(e);
                    } else if (policy == 1) { // LRU
                        size_t vic = 0;
                        for (size_t k = 1; k < cache.size(); ++k)
                            if (last_use[cache[k]] < last_use[cache[vic]]) vic = k;
                        cache[vic] = e;
                    } else if (policy == 2) { // LFU
                        size_t vic = 0;
                        for (size_t k = 1; k < cache.size(); ++k)
                            if (freq[cache[k]] < freq[cache[vic]]) vic = k;
                        cache[vic] = e;
                    } else { // Belady Oracle: evict furthest next use
                        size_t vic = 0, max_next = 0;
                        for (size_t k = 0; k < cache.size(); ++k) {
                            size_t next_u = actual_steps * top_k + 1;
                            for (size_t s2 = s; s2 < actual_steps; ++s2) {
                                bool found = false;
                                for (size_t j = (s2 == s ? i + 1 : 0); j < top_k; ++j) {
                                    if (rec[(s2 * n_moe + l) * top_k + j] == cache[k]) {
                                        next_u = s2 * top_k + j; found = true; break;
                                    }
                                }
                                if (found) break;
                            }
                            if (next_u > max_next) { max_next = next_u; vic = k; }
                        }
                        cache[vic] = e;
                    }
                    freq[e]++;
                    last_use[e] = s * top_k + i;
                }
            }
        }
        return 100.0 * hits / total;
    };

    std::printf("\n=== H11b Cache Policy Sweep (Hit Rate %%) ===\n");
    std::printf("Cap/layer | Static-Hot |   LRU   |   LFU   | Belady Oracle\n");
    FILE * jf = std::fopen("E:/pet/kata/experiments/011_moe_routing_oracle_locality/results.json", "w");
    std::fprintf(jf, "{\n  \"temporal_overlap_pct\": %.2f,\n  \"cache_sweep\": [\n", temporal_overlap_pct);
    const size_t caps[] = {4, 8, 16, 24, 32};
    for (size_t ci = 0; ci < 5; ++ci) {
        size_t cap = caps[ci];
        double sh = eval_policy(cap, 0), lru = eval_policy(cap, 1), lfu = eval_policy(cap, 2), bel = eval_policy(cap, 3);
        std::printf("   %2zu     |   %5.1f%%   |  %5.1f%% |  %5.1f%% |    %5.1f%%\n", cap, sh, lru, lfu, bel);
        std::fprintf(jf, "    {\"cap\": %zu, \"static_hot\": %.2f, \"lru\": %.2f, \"lfu\": %.2f, \"belady\": %.2f}%s\n",
                     cap, sh, lru, lfu, bel, ci < 4 ? "," : "");
    }

    // H11c: Batch/Prefill expert clustering reuse
    std::printf("\n=== H11c Batch Expert Reuse (distinct experts / B*top_k) ===\n");
    std::fprintf(jf, "  ],\n  \"batch_reuse\": [\n");
    const size_t bs[] = {1, 4, 8, 16, 32, 64};
    for (size_t bi = 0; bi < 6; ++bi) {
        size_t B = bs[bi];
        double sum_unique = 0;
        size_t n_win = actual_steps / B;
        for (size_t w = 0; w < n_win; ++w) {
            for (size_t l = 0; l < n_moe; ++l) {
                uint64_t mask = 0;
                for (size_t b = 0; b < B; ++b)
                    for (size_t i = 0; i < top_k; ++i)
                        mask |= (1ULL << rec[((w * B + b) * n_moe + l) * top_k + i]);
                sum_unique += __builtin_popcountll(mask);
            }
        }
        double avg_u = sum_unique / (n_win * n_moe);
        double reuse = (B * top_k) / avg_u;
        std::printf("B=%2zu: avg_unique=%.1f / %zu -> weight reuse = %.2fx\n", B, avg_u, B * top_k, reuse);
        std::fprintf(jf, "    {\"B\": %zu, \"avg_unique\": %.2f, \"reuse_x\": %.2f}%s\n",
                     B, avg_u, reuse, bi < 5 ? "," : "");
    }
    std::fprintf(jf, "  ]\n}\n");
    std::fclose(jf);
    return 0;
}
