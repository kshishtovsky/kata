// EXP-005: Hybrid Placement & Heatmap-Guided Expert Residency (4 GiB & 8 GiB VRAM)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

#include "kata/config.h"
#include "kata/model.h"

namespace {
using Clock = std::chrono::steady_clock;

struct Stats { double med, p95, tps_med; };
Stats calc_stats(std::vector<double> ms_v) {
    std::sort(ms_v.begin(), ms_v.end());
    double med = ms_v[ms_v.size() / 2];
    double p95 = ms_v[static_cast<size_t>(std::ceil(0.95 * ms_v.size())) - 1];
    return {med, p95, 1000.0 / med};
}

Stats run_decode_bench(kata::Model & m, const std::vector<uint32_t> & prompt, size_t n_decode) {
    kata::ModelState st;
    const float * logits = m.prefill(prompt.data(), prompt.size(), st);
    uint32_t tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
    for (int w = 0; w < 4; ++w) {
        logits = m.forward(tok, st);
        tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
    }
    std::vector<double> times;
    for (size_t d = 0; d < n_decode; ++d) {
        const auto t0 = Clock::now();
        logits = m.forward(tok, st);
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
    }
    return calc_stats(times);
}
} // namespace

int main() try {
    const std::string model_path = "G:\\llm\\LFM2.5-24B-A2B-Q4_K_M.gguf";
    std::vector<uint32_t> prompt(256);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 131 + 17) % 1000 + 10);

    // 1. Collect routing heatmap on CPU (or GPU) over 256 prefill + 64 decode tokens
    std::vector<uint64_t> heat;
    {
        kata::Config c;
        c.threads = 16;
        kata::Model m(c);
        m.load(model_path, 512);
        m.heatmap_start();
        kata::ModelState st;
        const float * logits = m.prefill(prompt.data(), prompt.size(), st);
        uint32_t tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
        for (int d = 0; d < 32; ++d) {
            logits = m.forward(tok, st);
            tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
        }
        heat = m.heatmap_take();
        if (heat.size() == 2560) heat.erase(heat.begin(), heat.begin() + 128);
    }

    // Build global top-K heatmap bitmap for K = 631 (4GB) and K = 1383 (8GB)
    auto make_heatmap_bitmap = [&](size_t k_gpu) {
        std::vector<std::pair<uint64_t, size_t>> ranked(heat.size());
        for (size_t i = 0; i < heat.size(); ++i) ranked[i] = {heat[i], i};
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        std::vector<uint8_t> bm(heat.size(), 0);
        uint64_t hit_sum = 0, tot_sum = 0;
        for (size_t i = 0; i < ranked.size(); ++i) {
            tot_sum += ranked[i].first;
            if (i < k_gpu) { bm[ranked[i].second] = 1; hit_sum += ranked[i].first; }
        }
        double hit_pct = tot_sum ? (100.0 * hit_sum / tot_sum) : 0.0;
        return std::make_pair(bm, hit_pct);
    };

    // Also compute uniform/prefix hit rate for default layer-ordered placement
    auto prefix_hit_pct = [&](size_t k_gpu) {
        uint64_t hit_sum = 0, tot_sum = 0;
        for (size_t i = 0; i < heat.size(); ++i) {
            tot_sum += heat[i];
            if (i < k_gpu) hit_sum += heat[i];
        }
        return tot_sum ? (100.0 * hit_sum / tot_sum) : 0.0;
    };

    // 2. Test 4 GiB (631 experts) & 8 GiB (1383 experts): Default vs Heatmap vs Router=CPU
    auto run_cfg = [&](const char * label, kata::Config c) {
        kata::Model m(c);
        m.load(model_path, 512);
        Stats s = run_decode_bench(m, prompt, 15);
        std::printf("%-28s | %s | med=%.2f ms (%.1f tok/s, p95=%.2f)\n",
                    label, m.placement_summary().c_str(), s.med, s.tps_med, s.p95);
        return s;
    };

    auto [bm4, hit4] = make_heatmap_bitmap(631);
    auto [bm8, hit8] = make_heatmap_bitmap(1383);
    std::printf("Heatmap hit rate @4GB (631/2432=25.9%%): prefix=%.1f%% vs heatmap=%.1f%%\n",
                prefix_hit_pct(631), hit4);
    std::printf("Heatmap hit rate @8GB (1383/2432=56.9%%): prefix=%.1f%% vs heatmap=%.1f%%\n",
                prefix_hit_pct(1383), hit8);

    kata::Config c4_def; c4_def.placement.auto_place = true; c4_def.placement.vram_budget_bytes = 4096ULL * 1024 * 1024;
    Stats s4_def = run_cfg("4GB default (prefix)", c4_def);

    kata::Config c4_hm; c4_hm.placement.fixed = kata::Device::Gpu; c4_hm.placement.kv = kata::Device::Gpu;
    c4_hm.placement.experts = kata::Device::Gpu; c4_hm.placement.router = kata::Device::Gpu;
    c4_hm.placement.experts_on_gpu = 631; c4_hm.placement.expert_bitmap = bm4;
    Stats s4_hm = run_cfg("4GB heatmap (631)", c4_hm);

    kata::Config c4_rcpu = c4_def; c4_rcpu.placement.auto_place = false;
    c4_rcpu.placement.fixed = kata::Device::Gpu; c4_rcpu.placement.kv = kata::Device::Gpu;
    c4_rcpu.placement.experts = kata::Device::Gpu; c4_rcpu.placement.router = kata::Device::Cpu;
    c4_rcpu.placement.experts_on_gpu = 631;
    Stats s4_rcpu = run_cfg("4GB prefix + router=CPU", c4_rcpu);

    kata::Config c8_def; c8_def.placement.auto_place = true; c8_def.placement.vram_budget_bytes = 8192ULL * 1024 * 1024;
    Stats s8_def = run_cfg("8GB default (prefix)", c8_def);

    kata::Config c8_hm; c8_hm.placement.fixed = kata::Device::Gpu; c8_hm.placement.kv = kata::Device::Gpu;
    c8_hm.placement.experts = kata::Device::Gpu; c8_hm.placement.router = kata::Device::Gpu;
    c8_hm.placement.experts_on_gpu = 1383; c8_hm.placement.expert_bitmap = bm8;
    Stats s8_hm = run_cfg("8GB heatmap (1383)", c8_hm);

    FILE * jf = std::fopen("E:/pet/kata/experiments/005_hybrid_placement_overlap/results.json", "w");
    std::fprintf(jf, "{\n"
                     "  \"hit_4gb_prefix_pct\": %.1f, \"hit_4gb_heatmap_pct\": %.1f,\n"
                     "  \"hit_8gb_prefix_pct\": %.1f, \"hit_8gb_heatmap_pct\": %.1f,\n"
                     "  \"4gb_default_tps\": %.2f, \"4gb_heatmap_tps\": %.2f, \"4gb_rcpu_tps\": %.2f,\n"
                     "  \"8gb_default_tps\": %.2f, \"8gb_heatmap_tps\": %.2f\n"
                     "}\n",
                 prefix_hit_pct(631), hit4, prefix_hit_pct(1383), hit8,
                 s4_def.tps_med, s4_hm.tps_med, s4_rcpu.tps_med,
                 s8_def.tps_med, s8_hm.tps_med);
    std::fclose(jf);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
