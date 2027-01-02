#include "kata/model.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

static uint32_t amax(const float * p, size_t n) {
    uint32_t b = 0;
    for (size_t i = 1; i < n; ++i) if (p[i] > p[b]) b = (uint32_t)i;
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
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
        size_t bytes = (size_t)f.tellg();
        f.seekg(0);
        toks.resize(bytes / 4);
        f.read(reinterpret_cast<char *>(toks.data()), (std::streamsize)(toks.size() * 4));
    }
    const size_t P = toks.size();
    std::vector<uint32_t> serial(16);
    {
        kata::ModelState st;
        m.reset();
        st = kata::ModelState{};
        const float * lp = m.prefill(toks.data(), P, st);
        uint32_t cur = amax(lp, m.n_vocab());
        serial[0] = cur;
        for (int i = 1; i < 16; ++i) {
            lp = m.forward(cur, st);
            cur = amax(lp, m.n_vocab());
            serial[i] = cur;
        }
        std::printf("serial:");
        for (auto t : serial) std::printf(" %u", t);
        std::printf("\n");
    }
    kata::ModelState st;
    m.reset();
    st = kata::ModelState{};
    const float * lp = m.prefill(toks.data(), P, st);
    const uint32_t t0 = amax(lp, m.n_vocab());
    std::vector<uint32_t> drafts = {serial[1], serial[2], serial[3], serial[4]};
    std::vector<uint32_t> acc;
    size_t nad = 0;
    const auto v0 = std::chrono::steady_clock::now();
    m.verify_drafts(t0, st, drafts, acc, &nad);
    const double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v0).count();
    std::printf("verify %.2f ms acc=%zu pos=%zu acc_tokens:", vms, acc.size(), st.pos);
    for (auto t : acc) std::printf(" %u", t);
    std::printf("\n");
    uint32_t cur = acc.back();
    std::vector<uint32_t> tail;
    for (int i = 0; i < 12; ++i) {
        const float * l2 = m.forward(cur, st);
        cur = amax(l2, m.n_vocab());
        tail.push_back(cur);
    }
    const size_t start = acc.size();
    bool ok = tail.size() == 12;
    for (size_t i = 0; i < 12 && start + i < 16; ++i) if (tail[i] != serial[start + i]) ok = false;
    std::printf("tail%s:", ok ? " OK" : " MISMATCH");
    for (auto t : tail) std::printf(" %u", t);
    std::printf("\n");
    return ok ? 0 : 1;
}
