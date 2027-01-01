// Perplexity stand for kata (EXP-0051 prerequisite): teacher-forced NLL over a
// token file, so every lossy change gets a number instead of an assumption.
#include "kata/model.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <model.gguf> <tokens.bin> [n_ctx] [max_tokens]\n", argv[0]); return 2; }
    const size_t n_ctx = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 512;
    std::ifstream f(argv[2], std::ios::binary);
    if (!f) { std::fprintf(stderr, "kata: cannot open %s\n", argv[2]); return 1; }
    std::vector<uint32_t> tok;
    uint32_t t;
    while (f.read(reinterpret_cast<char *>(&t), sizeof t)) tok.push_back(t);
    const size_t max_tok = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 2048;
    if (tok.size() > max_tok) tok.resize(max_tok);
    if (tok.size() < 3) { std::fprintf(stderr, "kata: need at least 3 tokens\n"); return 1; }
    kata::Config cfg;
    // Quality gate for lossy GPU experiments (EXP-0103+): run PPL on the real
    // GPU placement instead of CPU-only.
    const char * gpu_env = std::getenv("KATA_PPL_GPU");
    if (gpu_env && gpu_env[0] == '1') {
        cfg.placement.fixed = kata::Device::Gpu;
        cfg.placement.kv = kata::Device::Gpu;
        cfg.placement.experts = kata::Device::Gpu;
        cfg.placement.experts_on_gpu = 0;
        cfg.placement.router = kata::Device::Gpu;
        cfg.gpu_kv_dtype = kata::KvDtype::Fp32;
        if (const char * kv = std::getenv("KATA_PPL_KV")) {
            const std::string k(kv);
            if (k == "int4") cfg.gpu_kv_dtype = kata::KvDtype::Int4;
            else if (k == "int8") cfg.gpu_kv_dtype = kata::KvDtype::Int8;
            else if (k == "fp16") cfg.gpu_kv_dtype = kata::KvDtype::Fp16;
            else if (k == "fp32") cfg.gpu_kv_dtype = kata::KvDtype::Fp32;
        }
    }
    try {
        const char * ple = std::getenv("KATA_PLE_GGUF");
        const kata::Config rcfg = kata::resolve_config(cfg);
        const char * kvname = "fp32";
        if (rcfg.gpu_kv_dtype == kata::KvDtype::Int4) kvname = "int4";
        else if (rcfg.gpu_kv_dtype == kata::KvDtype::Int8) kvname = "int8";
        else if (rcfg.gpu_kv_dtype == kata::KvDtype::Fp16) kvname = "fp16";
        std::fprintf(stderr, "ppl: kv=%s wmma_sparse=%d\n", kvname,
                     rcfg.qsa_sparse_wmma_int4_value() ? 1 : 0);
        kata::Model m(rcfg);
        m.load(argv[1], n_ctx + 1, ple ? std::string(ple) : std::string());
        // Optional prefill path (KATA_PPL_PREFILL=<chunk>): teacher-forced NLL
        // through prefill_logits so prefill-only kernels are exercised.
        const char * pf = std::getenv("KATA_PPL_PREFILL");
        if (pf && std::strtoul(pf, nullptr, 10) > 0) {
            const size_t chunk = std::strtoul(pf, nullptr, 10);
            const size_t nv = m.n_vocab();
            std::vector<float> buf(chunk * nv);
            kata::ModelState st{};
            st.pos = 0;
            double sum_nll = 0.0;
            size_t cnt = 0;
            for (size_t start = 0; start < tok.size(); start += chunk) {
                const size_t mm = std::min(chunk, tok.size() - start);
                m.prefill_logits(tok.data() + start, mm, st, buf.data());
                for (size_t r = 0; r < mm; ++r) {
                    const size_t ti = start + r + 1;
                    if (ti >= tok.size()) break;
                    const float * lg = buf.data() + r * nv;
                    float mx = lg[0];
                    for (size_t v = 1; v < nv; ++v) mx = std::max(mx, lg[v]);
                    double se = 0.0;
                    for (size_t v = 0; v < nv; ++v) se += std::exp(double(lg[v]) - double(mx));
                    sum_nll += double(mx) + std::log(se) - double(lg[tok[ti]]);
                    ++cnt;
                }
            }
            const double pp = cnt ? std::exp(sum_nll / double(cnt)) : 0.0;
            std::printf("PPL %.4f over %zu tokens (prefill chunk %zu, %zu of %zu used)\n",
                        pp, cnt, chunk, tok.size(), tok.size());
            return 0;
        }
        size_t counted = 0;
        const double pp = m.perplexity(tok.data(), tok.size(), n_ctx, &counted);
        std::printf("PPL %.4f over %zu tokens (n_ctx %zu, %zu of %zu used)\n",
                    pp, counted, n_ctx, tok.size(), tok.size());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ppl exception: %s\n", e.what());
        return 1;
    }
}
