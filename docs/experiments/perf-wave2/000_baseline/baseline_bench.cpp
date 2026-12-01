// Baseline & Hardware/Model Passport Benchmark (Phase A3/A4/A5 + Phase B1/B2/B5)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

#include "kata/config.h"
#include "kata/cpu.h"
#include "kata/gguf.h"
#include "kata/model.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Stats {
    double median = 0, p95 = 0, mean = 0, stdev = 0, min = 0, max = 0;
};

Stats compute_stats(std::vector<double> v) {
    Stats s{};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.min = v.front();
    s.max = v.back();
    s.median = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    const size_t idx95 = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * n)) - 1);
    s.p95 = v[idx95];
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    s.mean = sum / n;
    double sq = 0.0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stdev = (n > 1) ? std::sqrt(sq / (n - 1)) : 0.0;
    return s;
}

__global__ void vram_read_kernel(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n_vec) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0xdeadbeefu && acc.y == 0xdeadbeefu) dst[idx & 63] = acc;
}

__global__ void empty_kernel() {}

void probe_hardware(FILE * jf) {
    std::printf("=== Hardware Passport ===\n");
    std::printf("CPU ISA: %s\n", kata::isa_name(kata::cpu_isa()));

    // 1. CPU DRAM streaming read (512 MiB)
    const size_t cpu_bytes = 512ULL * 1024 * 1024;
    std::vector<uint64_t> buf(cpu_bytes / sizeof(uint64_t), 1);
    auto bench_cpu_bw = [&](unsigned n_thr) {
        std::vector<double> gbps;
        for (int rep = 0; rep < 6; ++rep) {
            std::vector<std::thread> thrs;
            std::vector<uint64_t> sinks(n_thr, 0);
            const auto t0 = Clock::now();
            for (unsigned t = 0; t < n_thr; ++t) {
                thrs.emplace_back([&, t]() {
                    const size_t len = buf.size();
                    const size_t start = (len * t) / n_thr;
                    const size_t end = (len * (t + 1)) / n_thr;
                    uint64_t acc = 0;
                    const uint64_t * p = buf.data();
                    for (size_t i = start; i + 4 <= end; i += 4) {
                        acc += p[i] + p[i + 1] + p[i + 2] + p[i + 3];
                    }
                    sinks[t] = acc;
                });
            }
            for (auto & th : thrs) th.join();
            double dt = ms_since(t0);
            if (rep >= 1) gbps.push_back((cpu_bytes / 1e9) / (dt / 1e3));
        }
        return compute_stats(gbps);
    };
    Stats cpu_1t = bench_cpu_bw(1);
    Stats cpu_8t = bench_cpu_bw(8);
    Stats cpu_16t = bench_cpu_bw(16);
    Stats cpu_32t = bench_cpu_bw(32);
    std::printf("CPU DRAM read (512 MiB): 1T=%.2f GB/s, 8T=%.2f GB/s, 16T=%.2f GB/s, 32T=%.2f GB/s\n",
                cpu_1t.median, cpu_8t.median, cpu_16t.median, cpu_32t.median);

    // 2. GPU VRAM streaming read (1 GiB)
    const size_t gpu_bytes = 1024ULL * 1024 * 1024;
    uint4 * d_src = nullptr, * d_dst = nullptr;
    (void)hipMalloc(&d_src, gpu_bytes);
    (void)hipMalloc(&d_dst, 4096);
    (void)hipMemset(d_src, 1, gpu_bytes);
    (void)hipDeviceSynchronize();

    std::vector<double> vram_gbps;
    const size_t n_vec = gpu_bytes / sizeof(uint4);
    for (int rep = 0; rep < 12; ++rep) {
        (void)hipDeviceSynchronize();
        const auto t0 = Clock::now();
        hipLaunchKernelGGL(vram_read_kernel, dim3(42 * 8), dim3(256), 0, 0, d_src, d_dst, n_vec);
        (void)hipDeviceSynchronize();
        double dt = ms_since(t0);
        if (rep >= 2) vram_gbps.push_back((gpu_bytes / 1e9) / (dt / 1e3));
    }
    Stats vram_st = compute_stats(vram_gbps);
    std::printf("GPU VRAM read (1 GiB): median=%.2f GB/s, p95=%.2f GB/s\n", vram_st.median, vram_st.p95);

    // 3. PCIe H2D & D2H (64 MiB pinned vs pageable)
    const size_t pcie_bytes = 64ULL * 1024 * 1024;
    void * h_pinned = nullptr;
    (void)hipHostMalloc(&h_pinned, pcie_bytes);
    std::memset(h_pinned, 2, pcie_bytes);
    std::vector<uint8_t> h_pageable(pcie_bytes, 3);

    auto bench_pcie = [&](bool h2d, bool pinned) {
        std::vector<double> gbps;
        void * hptr = pinned ? h_pinned : h_pageable.data();
        for (int rep = 0; rep < 12; ++rep) {
            (void)hipDeviceSynchronize();
            const auto t0 = Clock::now();
            if (h2d) (void)hipMemcpy(d_src, hptr, pcie_bytes, hipMemcpyHostToDevice);
            else     (void)hipMemcpy(hptr, d_src, pcie_bytes, hipMemcpyDeviceToHost);
            (void)hipDeviceSynchronize();
            double dt = ms_since(t0);
            if (rep >= 2) gbps.push_back((pcie_bytes / 1e9) / (dt / 1e3));
        }
        return compute_stats(gbps);
    };
    Stats h2d_pin = bench_pcie(true, true);
    Stats d2h_pin = bench_pcie(false, true);
    Stats h2d_pag = bench_pcie(true, false);
    Stats d2h_pag = bench_pcie(false, false);
    std::printf("PCIe 64 MiB: H2D pinned=%.2f, D2H pinned=%.2f, H2D pageable=%.2f, D2H pageable=%.2f GB/s\n",
                h2d_pin.median, d2h_pin.median, h2d_pag.median, d2h_pag.median);

    // 4. Launch overhead & sync round-trip
    std::vector<double> sync_us, launch_batch_us, graph_us;
    for (int rep = 0; rep < 25; ++rep) {
        const auto t0 = Clock::now();
        hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(32), 0, 0);
        (void)hipDeviceSynchronize();
        double us = ms_since(t0) * 1000.0;
        if (rep >= 5) sync_us.push_back(us);
    }
    for (int rep = 0; rep < 25; ++rep) {
        (void)hipDeviceSynchronize();
        const auto t0 = Clock::now();
        for (int k = 0; k < 100; ++k) {
            hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(32), 0, 0);
        }
        (void)hipDeviceSynchronize();
        double us = ms_since(t0) * 1000.0 / 100.0;
        if (rep >= 5) launch_batch_us.push_back(us);
    }
    hipGraph_t g = nullptr;
    hipGraphExec_t gexec = nullptr;
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);
    (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
    for (int k = 0; k < 100; ++k) {
        hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(32), 0, st);
    }
    (void)hipStreamEndCapture(st, &g);
    (void)hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0);
    for (int rep = 0; rep < 25; ++rep) {
        (void)hipStreamSynchronize(st);
        const auto t0 = Clock::now();
        (void)hipGraphLaunch(gexec, st);
        (void)hipStreamSynchronize(st);
        double us = ms_since(t0) * 1000.0;
        if (rep >= 5) graph_us.push_back(us);
    }
    Stats st_sync = compute_stats(sync_us);
    Stats st_batch = compute_stats(launch_batch_us);
    Stats st_graph = compute_stats(graph_us);
    std::printf("HIP WDDM: 1-launch+sync=%.2f us, 100-launch/100=%.2f us/kern, 100-node graph+sync=%.2f us\n",
                st_sync.median, st_batch.median, st_graph.median);

    (void)hipGraphExecDestroy(gexec);
    (void)hipGraphDestroy(g);
    (void)hipStreamDestroy(st);
    (void)hipHostFree(h_pinned);
    (void)hipFree(d_src);
    (void)hipFree(d_dst);

    std::fprintf(jf, "  \"hardware\": {\n"
                     "    \"cpu_isa\": \"%s\",\n"
                     "    \"cpu_dram_read_gbps\": {\"t1\": %.2f, \"t8\": %.2f, \"t16\": %.2f, \"t32\": %.2f},\n"
                     "    \"gpu_vram_read_gbps\": {\"median\": %.2f, \"p95\": %.2f},\n"
                     "    \"pcie_gbps\": {\"h2d_pinned\": %.2f, \"d2h_pinned\": %.2f, \"h2d_pageable\": %.2f, \"d2h_pageable\": %.2f},\n"
                     "    \"hip_wddm_us\": {\"sync_1\": %.2f, \"launch_per_kern_100\": %.2f, \"graph_100_sync\": %.2f}\n"
                     "  },\n",
                 kata::isa_name(kata::cpu_isa()),
                 cpu_1t.median, cpu_8t.median, cpu_16t.median, cpu_32t.median,
                 vram_st.median, vram_st.p95,
                 h2d_pin.median, d2h_pin.median, h2d_pag.median, d2h_pag.median,
                 st_sync.median, st_batch.median, st_graph.median);
}

void inspect_model(const std::string & path, FILE * jf) {
    kata::GgufFile f;
    f.open(path);
    const uint32_t n_embd = f.u32("lfm2moe.embedding_length");
    const uint32_t n_layer = f.u32("lfm2moe.block_count");
    const uint32_t n_head = f.u32("lfm2moe.attention.head_count");
    const uint32_t n_ff = f.u32("lfm2moe.feed_forward_length");
    const uint32_t n_expert = f.u32("lfm2moe.expert_count");
    const uint32_t n_expert_used = f.u32("lfm2moe.expert_used_count");
    const uint32_t n_ff_exp = f.u32("lfm2moe.expert_feed_forward_length");
    const uint32_t l_cache = f.has_key("lfm2moe.shortconv.l_cache") ? f.u32("lfm2moe.shortconv.l_cache") : 3;

    size_t n_attn = 0, n_conv = 0, n_moe = 0, n_dense = 0;
    size_t fixed_bytes = 0, exp_bytes = 0, embd_bytes = 0;
    uint32_t n_head_kv = 0;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (const auto * tk = f.find(p + "attn_k.weight")) {
            ++n_attn;
            if (n_head_kv == 0) n_head_kv = static_cast<uint32_t>(tk->dims[1] / (n_embd / n_head));
        } else {
            ++n_conv;
        }
        if (f.find(p + "ffn_gate_inp.weight")) ++n_moe;
        else ++n_dense;
    }
    for (const auto & t : f.tensors()) {
        if (t.name == "token_embd.weight") embd_bytes += t.n_bytes;
        if (t.name.find("ffn_gate_exps.weight") != std::string::npos ||
            t.name.find("ffn_up_exps.weight") != std::string::npos ||
            t.name.find("ffn_down_exps.weight") != std::string::npos) {
            exp_bytes += t.n_bytes;
        } else {
            fixed_bytes += t.n_bytes;
        }
    }
    const double active_exp_bytes = static_cast<double>(exp_bytes) * n_expert_used / n_expert;
    const double active_tok_mb = (fixed_bytes + active_exp_bytes) / (1024.0 * 1024.0);
    std::printf("\n=== Model Passport ===\n");
    std::printf("n_embd=%u n_layer=%u (attn=%zu conv=%zu | moe=%zu dense=%zu) n_head=%u n_head_kv=%u head_dim=%u\n",
                n_embd, n_layer, n_attn, n_conv, n_moe, n_dense, n_head, n_head_kv, n_embd / n_head);
    std::printf("n_ff=%u n_expert=%u top_k=%u n_ff_exp=%u l_cache=%u\n",
                n_ff, n_expert, n_expert_used, n_ff_exp, l_cache);
    std::printf("Weights: fixed=%.2f MiB (embd=%.2f MiB), experts=%.2f MiB, active/tok=%.2f MiB\n",
                fixed_bytes / 1048576.0, embd_bytes / 1048576.0, exp_bytes / 1048576.0, active_tok_mb);

    std::fprintf(jf, "  \"model\": {\n"
                     "    \"n_embd\": %u, \"n_layer\": %u, \"n_attn\": %zu, \"n_conv\": %zu,\n"
                     "    \"n_moe\": %zu, \"n_dense\": %zu, \"n_head\": %u, \"n_head_kv\": %u,\n"
                     "    \"n_ff\": %u, \"n_expert\": %u, \"top_k\": %u, \"n_ff_exp\": %u,\n"
                     "    \"fixed_mib\": %.2f, \"embd_mib\": %.2f, \"experts_mib\": %.2f, \"active_tok_mib\": %.2f\n"
                     "  },\n",
                 n_embd, n_layer, n_attn, n_conv, n_moe, n_dense, n_head, n_head_kv,
                 n_ff, n_expert, n_expert_used, n_ff_exp,
                 fixed_bytes / 1048576.0, embd_bytes / 1048576.0, exp_bytes / 1048576.0, active_tok_mb);
}

void bench_mode(const std::string & model_path, const char * mode_name, kata::Config xcfg,
                const std::vector<size_t> & ctx_lens, size_t n_decode, size_t n_reps, FILE * jf, bool last_mode) {
    std::printf("\n=== Mode: %s ===\n", mode_name);
    const size_t max_ctx = *std::max_element(ctx_lens.begin(), ctx_lens.end()) + n_decode + 16;
    kata::Model m(xcfg);
    m.load(model_path, max_ctx);
    std::printf("placement: %s\n", m.placement_summary().c_str());

    std::fprintf(jf, "    \"%s\": {\n      \"placement\": \"%s\",\n      \"runs\": [\n",
                 mode_name, m.placement_summary().c_str());

    for (size_t ci = 0; ci < ctx_lens.size(); ++ci) {
        const size_t plen = ctx_lens[ci];
        std::vector<uint32_t> prompt(plen);
        for (size_t i = 0; i < plen; ++i) prompt[i] = static_cast<uint32_t>((i * 131 + 17) % 1000 + 10);

        // Warmup
        {
            kata::ModelState st;
            const float * logits = m.prefill(prompt.data(), prompt.size(), st);
            uint32_t tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
            for (size_t d = 0; d < 4; ++d) {
                logits = m.forward(tok, st);
                tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
            }
        }

        std::vector<double> prefill_ms_v, prefill_tps_v, decode_ms_v, decode_tps_v;
        // For CPU long contexts, fewer reps if very slow, otherwise >= 10 decode reps
        const size_t prefill_reps = (plen >= 2048 && std::string(mode_name) == "cpu") ? 3 : 5;
        for (size_t r = 0; r < prefill_reps; ++r) {
            kata::ModelState st;
            const auto t0 = Clock::now();
            const float * logits = m.prefill(prompt.data(), prompt.size(), st);
            double dt = ms_since(t0);
            prefill_ms_v.push_back(dt);
            prefill_tps_v.push_back(1000.0 * plen / dt);
            if (r == 0) {
                uint32_t tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
                for (size_t d = 0; d < n_reps; ++d) {
                    const auto d0 = Clock::now();
                    logits = m.forward(tok, st);
                    double ddt = ms_since(d0);
                    decode_ms_v.push_back(ddt);
                    decode_tps_v.push_back(1000.0 / ddt);
                    tok = static_cast<uint32_t>(std::max_element(logits, logits + m.n_vocab()) - logits);
                }
            }
        }
        Stats p_ms = compute_stats(prefill_ms_v);
        Stats p_tps = compute_stats(prefill_tps_v);
        Stats d_ms = compute_stats(decode_ms_v);
        Stats d_tps = compute_stats(decode_tps_v);
        std::printf("ctx=%4zu | prefill: med=%.2f ms (%.1f tok/s, p95=%.1f) | decode: med=%.2f ms/tok (%.1f tok/s, p95=%.2f ms, std=%.2f)\n",
                    plen, p_ms.median, p_tps.median, p_tps.p95, d_ms.median, d_tps.median, d_ms.p95, d_ms.stdev);
        std::fprintf(jf, "        {\"ctx\": %zu, \"prefill_ms_med\": %.3f, \"prefill_tps_med\": %.2f, "
                         "\"decode_ms_med\": %.3f, \"decode_ms_p95\": %.3f, \"decode_ms_std\": %.3f, \"decode_tps_med\": %.2f}%s\n",
                     plen, p_ms.median, p_tps.median, d_ms.median, d_ms.p95, d_ms.stdev, d_tps.median,
                     (ci + 1 < ctx_lens.size()) ? "," : "");
    }
    std::fprintf(jf, "      ]\n    }%s\n", last_mode ? "" : ",");
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model = (argc > 1) ? argv[1] : "G:\\llm\\LFM2.5-24B-A2B-Q4_K_M.gguf";
    const std::string out_json = (argc > 2) ? argv[2] : "experiments/000_baseline/results.json";
    FILE * jf = std::fopen(out_json.c_str(), "w");
    if (!jf) { std::perror("fopen json"); return 1; }
    std::fprintf(jf, "{\n");

    probe_hardware(jf);
    inspect_model(model, jf);

    std::fprintf(jf, "  \"baselines\": {\n");
    // 1. Full GPU
    {
        kata::Config c;
        c.placement.auto_place = true;
        bench_mode(model, "gpu_full", c, {128, 512, 2048, 8192}, 16, 15, jf, false);
    }
    // 2. Hybrid 8 GiB
    {
        kata::Config c;
        c.placement.auto_place = true;
        c.placement.vram_budget_bytes = 8192ULL * 1024 * 1024;
        bench_mode(model, "hybrid_8gb", c, {128, 512, 2048}, 12, 12, jf, false);
    }
    // 3. Hybrid 4 GiB
    {
        kata::Config c;
        c.placement.auto_place = true;
        c.placement.vram_budget_bytes = 4096ULL * 1024 * 1024;
        bench_mode(model, "hybrid_4gb", c, {128, 512}, 12, 12, jf, false);
    }
    // 4. Full CPU
    {
        kata::Config c;
        c.threads = 16;
        bench_mode(model, "cpu_full_16t", c, {128, 512, 2048}, 12, 12, jf, true);
    }
    std::fprintf(jf, "  }\n}\n");
    std::fclose(jf);
    std::printf("\nSaved %s\n", out_json.c_str());
    return 0;
}
