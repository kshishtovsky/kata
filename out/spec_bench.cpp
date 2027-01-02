#include "kata/model.h"
#include "kata/placement.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static uint32_t argmax(const float * p, size_t n) {
    uint32_t best = 0;
    for (size_t i = 1; i < n; ++i) if (p[i] > p[best]) best = (uint32_t)i;
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: spec_bench <model> <ple> <tokens>\n");
        return 2;
    }
    kata::Config cfg;
    cfg.placement.fixed = kata::Device::Gpu;
    cfg.placement.kv = kata::Device::Gpu;
    cfg.placement.experts = kata::Device::Gpu;
    cfg.placement.experts_on_gpu = 0;
    cfg.placement.router = kata::Device::Gpu;
    cfg.gpu_kv_dtype = kata::KvDtype::Int4;
    cfg.ubatch = 4096;
    cfg.gpu_argmax = false;
    kata::Model m(cfg);
    m.load(argv[1], 4096, argv[2]);
    std::vector<uint32_t> toks;
    {
        std::ifstream f(argv[3], std::ios::binary);
        f.seekg(0, std::ios::end);
        const size_t bytes = (size_t)f.tellg();
        f.seekg(0);
        toks.resize(bytes / 4);
        f.read(reinterpret_cast<char *>(toks.data()), (std::streamsize)(toks.size() * 4));
    }
    const size_t P = toks.size();
    const size_t N = 24;
    std::vector<uint32_t> serial(N);
    double serial_ms = 0.0;
    uint32_t t0 = 0;
    auto prep = [&](kata::ModelState & st) {
        m.reset();
        st = kata::ModelState{};
        const float * lp = m.prefill(toks.data(), P, st);
        return argmax(lp, m.n_vocab());
    };
    {
        kata::ModelState st;
        t0 = prep(st);
        serial[0] = t0;
        uint32_t cur = t0;
        const auto s0 = std::chrono::steady_clock::now();
        for (size_t i = 1; i < N; ++i) {
            const float * lp = m.forward(cur, st);
            cur = argmax(lp, m.n_vocab());
            serial[i] = cur;
        }
        serial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
    }
    const double fwd_ms = serial_ms / double(N - 1);
    std::printf("serial fwd=%.3f ms (5x=%.3f) tokens:", fwd_ms, 5.0 * fwd_ms);
    for (size_t i = 0; i < 8; ++i) std::printf(" %u", serial[i]);
    std::printf("\n");
    size_t fails = 0;
    auto check_arm = [&](const char * name, const std::vector<uint32_t> & drafts,
                         size_t expect_acc, const std::vector<uint32_t> & expect_acc_tokens) {
        kata::ModelState st;
        const uint32_t a0 = prep(st);
        if (a0 != t0) { std::printf("%s: prep t0 mismatch %u vs %u\n", name, a0, t0); ++fails; return; }
        std::vector<uint32_t> acc;
        size_t ac = 0;
        const auto v0 = std::chrono::steady_clock::now();
        const float * lp = m.verify_drafts(a0, st, drafts, acc, &ac);
        const double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v0).count();
        (void)lp;
        bool ok = (ac == expect_acc) && (acc.size() == expect_acc_tokens.size());
        if (ok) for (size_t i = 0; i < acc.size(); ++i) if (acc[i] != expect_acc_tokens[i]) ok = false;
        const size_t expect_pos = P + expect_acc + 1;
        if (st.pos != expect_pos) { ok = false; std::printf("%s: pos %zu vs %zu\n", name, st.pos, expect_pos); }
        uint32_t cur = acc.empty() ? a0 : acc.back();
        std::vector<uint32_t> tail;
        const size_t tail_start = expect_acc == 5 ? 7 : (expect_acc == 2 ? 4 : (expect_acc == 0 ? 2 : 0));
        for (size_t i = 0; i < 16; ++i) {
            const float * l2 = m.forward(cur, st);
            cur = argmax(l2, m.n_vocab());
            tail.push_back(cur);
            if (tail.back() != serial[tail_start + i]) ok = false;
        }
        std::printf("%s: verify=%.3f ms acc=%zu/%zu acc_tokens:", name, vms, ac, drafts.size());
        for (size_t i = 0; i < acc.size(); ++i) std::printf(" %u", acc[i]);
        std::printf(" tail%s:", ok ? " OK" : " MISMATCH");
        for (auto t : tail) std::printf(" %u", t);
        std::printf("\n");
        if (!ok) ++fails;
    };
    const std::vector<uint32_t> all = {serial[1], serial[2], serial[3], serial[4], serial[5]};
    check_arm("all5", all, 5, {serial[1], serial[2], serial[3], serial[4], serial[5], serial[6]});
    const uint32_t wrong0 = (serial[1] + 1) % (uint32_t)m.n_vocab();
    const std::vector<uint32_t> rej0 = {wrong0, serial[2], serial[3], serial[4], serial[5]};
    check_arm("rej0", rej0, 0, {serial[1]});
    const uint32_t wrong2 = (serial[3] + 1) % (uint32_t)m.n_vocab();
    const std::vector<uint32_t> rej2 = {serial[1], serial[2], wrong2, serial[4], serial[5]};
    check_arm("rej2", rej2, 2, {serial[1], serial[2], serial[3]});
    std::printf("fails=%zu\n", fails);
    return fails ? 1 : 0;
}
