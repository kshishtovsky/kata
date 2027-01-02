// Minimal driver: tokenise nothing yet (the CLI takes token ids), run N tokens
// through the model and dump logits so the forward pass can be diffed against a
// reference implementation.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "kata/config.h"
#include "kata/gguf.h"
#include "kata/model.h"
#include "kata/sampler.h"
#include "kata/server.h"
#include "kata/tokenizer.h"

int main(int argc, char ** argv) try {
    if (argc < 3) {
        std::fprintf(stderr, "usage: kata_run <model.gguf> <tok,tok,...> [--n-ctx N] [--dump F]\n"
                             "       kata_run <model.gguf> --tokens-file F [--n-ctx N]\n"
                             "       kata_run <model.gguf> --serve [--host 127.0.0.1] [--port 8080] [--n-ctx N]\n"
                             "       kata_run <model.gguf> --prompt \"text\" [--gen N] [--n-ctx N] [--ple-gguf F]\n"
                             "execution: --threads N --ubatch N --kv-int8 POS --spin US\n"
                             "           --profile --router-log\n"
                             "placement: --gpu-auto --vram-mb N --gpu-fixed --gpu-kv\n"
                             "           --gpu-experts N --gpu-experts-pct P --gpu-router\n");
        return 2;
    }
    std::string model = argv[1];
    std::vector<uint32_t> toks;
    const int arg_start = argv[2][0] == '-' ? 2 : 3;
    for (const char * p = arg_start == 3 ? argv[2] : ""; *p;) {
        char * end = nullptr;
        const unsigned long v = std::strtoul(p, &end, 10);
        if (end == p) break;
        toks.push_back(static_cast<uint32_t>(v));
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    size_t n_ctx = 64;
    size_t greedy = 0;   // argmax decode in the old sense: is set by --greedy N
    size_t gen = 0;
    size_t spec_k = 0;
    bool prompt_lookup = true;
    if (const char * e = std::getenv("KATA_PROMPT_LOOKUP"))
        prompt_lookup = std::string(e) != "0";
    const char * dump = nullptr;
    const char * save_heatmap = nullptr;
    bool serial = false;   // decode the prompt one token at a time (the old path)
    bool serve = false;
    std::string serve_host = "127.0.0.1";
    uint16_t serve_port = 8080;
    std::string model_name;
    std::string ple_path;
    std::string prompt_text;
    bool has_prompt_text = false;

    // The GGUF itself recommends sampling parameters; use them unless overridden.
    kata::SamplerConfig cfg;
    // Execution config (ADR 0002): resolved once, printed so a log names itself.
    kata::Config xcfg;
    uint32_t eos = UINT32_MAX;
    bool have_tk = false, have_tp = false, have_pp = false;
    {
        kata::GgufFile f;
        f.open(model);
        if (f.has_key("general.sampling.top_k")) { cfg.top_k = static_cast<int>(f.u32("general.sampling.top_k")); have_tk = true; }
        if (f.has_key("general.sampling.temp")) { cfg.temp = f.f32("general.sampling.temp"); }
        if (f.has_key("general.sampling.penalty_repeat")) { cfg.repeat_penalty = f.f32("general.sampling.penalty_repeat"); have_pp = true; }
        // No standard key for top_p; leave the default.
        if (f.has_key("general.sampling.top_p")) { cfg.top_p = f.f32("general.sampling.top_p"); have_tp = true; }
        // End of generation: the GGUF names one eos; the model also has a second
        // EOG id (124895) that the vocab flags as end-of-generation.
        if (f.has_key("tokenizer.ggml.eos_token_id")) eos = f.u32("tokenizer.ggml.eos_token_id");
    }
    for (int i = arg_start; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--n-ctx")) n_ctx = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--greedy")) greedy = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--gen")) gen = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--temp")) cfg.temp = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--top-k")) { cfg.top_k = std::atoi(argv[++i]); have_tk = true; }
        else if (!std::strcmp(argv[i], "--top-p")) { cfg.top_p = std::strtof(argv[++i], nullptr); have_tp = true; }
        else if (!std::strcmp(argv[i], "--repeat-penalty")) { cfg.repeat_penalty = std::strtof(argv[++i], nullptr); have_pp = true; }
        else if (!std::strcmp(argv[i], "--seed")) cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--repeat-last-n")) cfg.repeat_last_n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--dump")) dump = argv[++i];
        else if (!std::strcmp(argv[i], "--serial")) serial = true;
        else if (!std::strcmp(argv[i], "--threads")) xcfg.threads = (unsigned)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--ubatch")) xcfg.ubatch = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--kv-int8")) xcfg.kv_int8_min_kv = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--spin")) xcfg.spin_us = (unsigned)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--profile")) xcfg.profile = true;
        else if (!std::strcmp(argv[i], "--router-log")) xcfg.router_log = true;
        else if (!std::strcmp(argv[i], "--gpu-auto")) xcfg.placement.auto_place = true;
        else if (!std::strcmp(argv[i], "--vram-mb")) xcfg.placement.vram_budget_bytes = std::strtoull(argv[++i], nullptr, 10) * 1024ULL * 1024ULL;
        else if (!std::strcmp(argv[i], "--gpu-fixed")) xcfg.placement.fixed = kata::Device::Gpu;
        else if (!std::strcmp(argv[i], "--gpu-kv")) xcfg.placement.kv = kata::Device::Gpu;
        else if (!std::strcmp(argv[i], "--gpu-experts")) {
            xcfg.placement.experts = kata::Device::Gpu;
            xcfg.placement.experts_on_gpu = std::strtoul(argv[++i], nullptr, 10);
        } else if (!std::strcmp(argv[i], "--gpu-experts-pct")) {
            xcfg.placement.experts = kata::Device::Gpu;
            xcfg.placement.gpu_experts_pct = std::strtod(argv[++i], nullptr);
        } else if (!std::strcmp(argv[i], "--gpu-router")) xcfg.placement.router = kata::Device::Gpu;
        else if (!std::strcmp(argv[i], "--gpu-argmax")) xcfg.gpu_argmax = true;
        else if (!std::strcmp(argv[i], "--kv-type")) {
            const char * kt = argv[++i];
            if (!std::strcmp(kt, "int8")) xcfg.gpu_kv_dtype = kata::KvDtype::Int8;
            else if (!std::strcmp(kt, "fp16")) xcfg.gpu_kv_dtype = kata::KvDtype::Fp16;
            else if (!std::strcmp(kt, "fp32")) xcfg.gpu_kv_dtype = kata::KvDtype::Fp32;
            else if (!std::strcmp(kt, "int4")) xcfg.gpu_kv_dtype = kata::KvDtype::Int4;
            else { std::fprintf(stderr, "error: unknown --kv-type %s (use int8|fp16|fp32)\n", kt); return 2; }
        }
        else if (!std::strcmp(argv[i], "--spec")) spec_k = std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--prompt-lookup")) prompt_lookup = true;
        else if (!std::strcmp(argv[i], "--no-prompt-lookup")) prompt_lookup = false;
        else if (!std::strcmp(argv[i], "--serve")) serve = true;
        else if (!std::strcmp(argv[i], "--host")) serve_host = argv[++i];
        else if (!std::strcmp(argv[i], "--port")) serve_port = static_cast<uint16_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--model-name")) model_name = argv[++i];
        else if (!std::strcmp(argv[i], "--prompt")) { prompt_text = argv[++i]; has_prompt_text = true; }
        else if (!std::strcmp(argv[i], "--ple-gguf")) ple_path = argv[++i];
        else if (!std::strcmp(argv[i], "--save-heatmap")) save_heatmap = argv[++i];
        else if (!std::strcmp(argv[i], "--heatmap")) {
            FILE * f = std::fopen(argv[++i], "rb");
            if (!f) { std::perror("heatmap"); return 2; }
            std::fseek(f, 0, SEEK_END);
            long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (sz > 0) {
                xcfg.placement.expert_heatmap.resize(static_cast<size_t>(sz) / sizeof(uint64_t));
                if (std::fread(xcfg.placement.expert_heatmap.data(), sizeof(uint64_t),
                               xcfg.placement.expert_heatmap.size(), f) != xcfg.placement.expert_heatmap.size()) {
                    std::perror("heatmap read");
                    std::fclose(f);
                    return 2;
                }
            }
            std::fclose(f);
        }
        else if (!std::strcmp(argv[i], "--tokens-file")) {
            FILE * f = std::fopen(argv[++i], "rb");
            if (!f) { std::perror("tokens-file"); return 2; }
            uint32_t v;
            while (std::fread(&v, sizeof v, 1, f) == 1) toks.push_back(v);
            std::fclose(f);
        }
    }
    (void)have_tp; (void)have_pp; (void)have_tk;
    std::fprintf(stderr, "sampling: temp=%.3f top_k=%d top_p=%.3f repeat=%.3f\n",
                 cfg.temp, cfg.top_k, cfg.top_p, cfg.repeat_penalty);

    // Results-changing knobs are named in every log, and an env override is
    // reported as such: a benchmark record that cannot say which configuration
    // produced it is what produced the false A/B in EXP-0027.
    if (!xcfg.ubatch && std::getenv("KATA_UBATCH"))
        std::fprintf(stderr, "note: ubatch comes from KATA_UBATCH\n");
    if (!xcfg.kv_int8_min_kv && std::getenv("KATA_KVQ"))
        std::fprintf(stderr, "note: kv int8 comes from KATA_KVQ\n");
    const kata::Config resolved_early = kata::resolve_config(xcfg);
    const bool auto_mtp_vocab =
        !resolved_early.mtp_dir.empty() && !resolved_early.mtp_vocab.has_value();
    kata::Tokenizer tok;
    if (serve || has_prompt_text || (!toks.empty() && auto_mtp_vocab)) {
        kata::GgufFile tf;
        tf.open(model);
        tok.load(tf);
        if (has_prompt_text && toks.empty()) {
            toks = tok.encode(prompt_text, true, true);
        }
        if (auto_mtp_vocab && !toks.empty()) {
            const size_t n = std::min<size_t>(toks.size(), 2048);
            const std::string text = tok.decode(std::vector<uint32_t>(toks.begin(), toks.begin() + n), true);
            size_t cyr = 0, latin = 0;
            for (size_t i = 0; i < text.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(text[i]);
                if (c >= 0xD0 && c <= 0xD1 && i + 1 < text.size()) {
                    ++cyr;
                    ++i;
                } else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
                    ++latin;
                }
            }
            if (cyr * 10 > (cyr + latin) * 3) {
                const std::string vpath = resolved_early.mtp_dir + "/draft_vocab_cyrillic.bin";
                FILE * vf = std::fopen(vpath.c_str(), "rb");
                if (vf) {
                    std::fclose(vf);
                    xcfg.mtp_vocab = std::string("draft_vocab_cyrillic.bin");
                }
            }
        }
    }
    const size_t default_mtp_k =
        (xcfg.mtp_vocab.has_value() &&
         *xcfg.mtp_vocab == "draft_vocab_cyrillic.bin") ? 1 : 4;

    // GPU argmax skips the 1 MB logits D2H, valid only for pure greedy
    // sampling (no repeat penalty, no logits dump).
    const bool use_gpu_argmax = xcfg.gpu_argmax && cfg.temp <= 0.0f && cfg.repeat_penalty == 1.0f && !dump;
    if (xcfg.gpu_argmax && !use_gpu_argmax) {
        std::fprintf(stderr, "note: --gpu-argmax ignored (requires temp<=0, repeat_penalty=1)\n");
        xcfg.gpu_argmax = false;
    }
    kata::Model m(xcfg);
    m.load(model, n_ctx, ple_path);
    std::fprintf(stderr, "config: %s\n", kata::describe(kata::resolve_config(xcfg)).c_str());
    std::fprintf(stderr, "placement: %s\n", m.placement_summary().c_str());
    std::fprintf(stderr, "loaded: n_vocab=%zu n_embd=%zu n_layer=%zu\n", m.n_vocab(), m.n_embd(), m.n_layer());

    if (serve) {
        if (model_name.empty()) {
            auto slash = model.find_last_of("/\\");
            model_name = (slash == std::string::npos) ? model : model.substr(slash + 1);
        }
        kata::ServerConfig scfg;
        scfg.host = serve_host;
        scfg.port = serve_port;
        scfg.model_name = model_name;
        scfg.n_ctx = n_ctx;
        scfg.default_sampling = cfg;
        scfg.exec_cfg = xcfg;
        return kata::run_openai_server(m, tok, scfg);
    }

    kata::ModelState st;
    kata::Sampler smp(cfg);
    std::vector<uint32_t> history(toks);
    const float * logits = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (save_heatmap) m.heatmap_start();
    // Prefill the prompt as one chunk, then decode: a prompt token re-decoded
    // one at a time is the same arithmetic with the weights read 512 times.
    const auto p0 = std::chrono::steady_clock::now();
    if (toks.size() > 1 && !serial) {
        logits = m.prefill(toks.data(), toks.size(), st);
    } else {
        for (uint32_t t : toks) logits = m.forward(t, st);
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
    if (toks.size() > 1 && !serial)
        std::fprintf(stderr, "prefill %zu tok in %.2f ms = %.1f tok/s\n",
                     toks.size(), prefill_ms, 1000.0 * toks.size() / prefill_ms);
    double gen_ms = 0.0;
    size_t actual_gen = 0;
    size_t spec_drafted = 0, spec_accepted = 0;
    bool lookup_active = prompt_lookup && !serial;
    if (gen) {
        const auto g0 = std::chrono::steady_clock::now();
        if (m.mtp_active() && cfg.temp == 0.0f && !lookup_active) {
            uint32_t first_tok = smp.sample(logits, m.n_vocab(), history);
            const size_t mtp_k = spec_k > 0 ? spec_k : default_mtp_k;
            bool mtp_gate = true;
            size_t mtp_rounds = 0, gate_serial_tokens = 0;
            while (actual_gen < gen) {
                if (first_tok == eos || first_tok == 124895) {
                    std::printf("<eog:%u> ", first_tok); std::fflush(stdout); break;
                }
                std::printf("%u ", first_tok);
                history.push_back(first_tok);
                ++actual_gen;
                if (actual_gen >= gen) break;
                if (!mtp_gate) {
                    const size_t gate_start = actual_gen;
                    logits = m.forward(first_tok, st);
                    uint32_t next = use_gpu_argmax ? st.gpu_argmax_token
                                                   : smp.sample(logits, m.n_vocab(), history);
                    while (actual_gen < gen) {
                        if (next == eos || next == 124895) {
                            std::printf("<eog:%u> ", next); break;
                        }
                        std::printf("%u ", next);
                        history.push_back(next);
                        ++actual_gen;
                        if (actual_gen >= gen) break;
                        logits = m.forward(next, st);
                        next = use_gpu_argmax ? st.gpu_argmax_token
                                              : smp.sample(logits, m.n_vocab(), history);
                    }
                    std::fprintf(stderr, "[mtp-gate] serial_tokens=%zu (before=%zu)\n",
                                 actual_gen - gate_start, gate_start - gate_serial_tokens);
                    break;
                }
                std::vector<uint32_t> acc;
                const size_t k = std::min<size_t>(mtp_k, gen - actual_gen);
                logits = m.mtp_speculative_step(first_tok, st, k, acc, &spec_drafted, &spec_accepted);
                ++mtp_rounds;
                if (mtp_rounds >= 2 && spec_drafted >= 16 &&
                    spec_accepted * 4 < spec_drafted * 3) {
                    mtp_gate = false;
                    gate_serial_tokens = actual_gen;
                    std::fprintf(stderr, "[mtp-gate] disable drafted=%zu accepted=%zu\n",
                                 spec_drafted, spec_accepted);
                }
                for (size_t j = 0; j + 1 < acc.size() && actual_gen < gen; ++j) {
                    const uint32_t t = acc[j];
                    if (t == eos || t == 124895) {
                        std::printf("<eog:%u> ", t); first_tok = eos; break;
                    }
                    std::printf("%u ", t);
                    history.push_back(t);
                    ++actual_gen;
                }
                if (first_tok == eos || actual_gen >= gen) break;
                first_tok = acc.back();
            }
            std::fflush(stdout);
        } else if (spec_k > 0 && cfg.temp == 0.0f) {
            uint32_t first_tok = smp.sample(logits, m.n_vocab(), history);
            while (actual_gen < gen) {
                if (first_tok == eos || first_tok == 124895) { std::printf("<eog:%u> ", first_tok); std::fflush(stdout); break; }
                std::printf("%u ", first_tok);
                history.push_back(first_tok);
                ++actual_gen;
                if (actual_gen >= gen) break;
                std::vector<uint32_t> acc;
                logits = m.speculative_step(first_tok, st, std::min(spec_k, gen - actual_gen),
                                            acc, &spec_drafted, &spec_accepted);
                for (size_t j = 0; j + 1 < acc.size() && actual_gen < gen; ++j) {
                    const uint32_t t = acc[j];
                    if (t == eos || t == 124895) { std::printf("<eog:%u> ", t); first_tok = eos; break; }
                    std::printf("%u ", t);
                    history.push_back(t);
                    ++actual_gen;
                }
                if (first_tok == eos || actual_gen >= gen) break;
                first_tok = acc.back();
            }
            std::fflush(stdout);
        } else if (lookup_active && cfg.temp == 0.0f) {
            uint32_t cur = smp.sample(logits, m.n_vocab(), history);
            while (actual_gen < gen) {
                if (cur == eos || cur == 124895) { std::printf("<eog:%u> ", cur); std::fflush(stdout); break; }
                std::printf("%u ", cur);
                history.push_back(cur);
                ++actual_gen;
                if (actual_gen >= gen) break;
                std::vector<uint32_t> drafts;
                if (lookup_active && history.size() >= 4) {
                    const size_t max_k = std::min<size_t>(11, gen - actual_gen);
                    size_t best_i = SIZE_MAX;
                    size_t best_avail = 0;
                    for (size_t i = history.size() - 4; i-- > 2;) {
                        if (history[i - 2] == history[history.size() - 3] &&
                            history[i - 1] == history[history.size() - 2] &&
                            history[i] == history[history.size() - 1]) {
                            const size_t avail = history.size() - 1 - i;
                            if (avail >= max_k) {
                                best_i = i;
                                best_avail = max_k;
                                break;
                            }
                            if (avail > best_avail) {
                                best_i = i;
                                best_avail = avail;
                            }
                        }
                    }
                    if (best_i != SIZE_MAX) {
                        for (size_t k = 1; k <= best_avail; ++k)
                            drafts.push_back(history[best_i + k]);
                    }
                }
                std::vector<uint32_t> acc;
                if (drafts.empty()) {
                    if (!m.mtp_active() || lookup_active) {
                        logits = m.forward(cur, st);
                        cur = kata::resolve_config(xcfg).gpu_argmax ? st.gpu_argmax_token : smp.sample(logits, m.n_vocab(), history);
                        continue;
                    }
                    const size_t k = std::min<size_t>(spec_k > 0 ? spec_k : default_mtp_k,
                                                       gen - actual_gen);
                    logits = m.mtp_speculative_step(cur, st, k, acc, &spec_drafted, &spec_accepted);
                } else {
                    spec_drafted += drafts.size();
                    logits = m.verify_drafts(cur, st, drafts, acc, &spec_accepted);
                    if (drafts.size() < 4 ||
                        (drafts.size() >= 2 && (acc.size() < 2 || (acc.size() - 1) * 2 < drafts.size())))
                        lookup_active = false;
                }
                for (size_t j = 0; j + 1 < acc.size() && actual_gen < gen; ++j) {
                    const uint32_t t = acc[j];
                    if (t == eos || t == 124895) { std::printf("<eog:%u> ", t); cur = eos; break; }
                    std::printf("%u ", t);
                    history.push_back(t);
                    ++actual_gen;
                }
                if (cur == eos || actual_gen >= gen) break;
                cur = acc.back();
            }
            std::fflush(stdout);
        } else {
            for (size_t i = 0; i < gen; ++i) {
                const uint32_t t = (use_gpu_argmax && i > 0)
                    ? st.gpu_argmax_token : smp.sample(logits, m.n_vocab(), history);
                if (t == eos || t == 124895) { std::printf("<eog:%u> ", t); std::fflush(stdout); break; }
                std::printf("%u ", t);
                std::fflush(stdout);
                history.push_back(t);
                logits = m.forward(t, st);
                ++actual_gen;
            }
        }
        gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
        std::printf("\n");
    }
    if (greedy) {
        const auto g0 = std::chrono::steady_clock::now();
        size_t next_best = 0;
        for (size_t v = 1; v < m.n_vocab(); ++v) if (logits[v] > logits[next_best]) next_best = v;
        for (size_t i = 0; i < greedy; ++i) {
            const size_t best = next_best;
            std::printf("%zu ", best);
            std::fflush(stdout);
            logits = m.forward(static_cast<uint32_t>(best), st);
            if (use_gpu_argmax) {
                next_best = st.gpu_argmax_token;
            } else {
                next_best = 0;
                for (size_t v = 1; v < m.n_vocab(); ++v) if (logits[v] > logits[next_best]) next_best = v;
            }
        }
        gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
        std::printf("\n");
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (dump) {
        FILE * f = std::fopen(dump, "wb");
        if (!f) { std::perror("dump"); return 1; }
        std::fwrite(logits, sizeof(float), m.n_vocab(), f);
        std::fclose(f);
    }
    if (save_heatmap) {
        auto hm = m.heatmap_take();
        FILE * f = std::fopen(save_heatmap, "wb");
        if (!f) { std::perror("save-heatmap"); return 1; }
        std::fwrite(hm.data(), sizeof(uint64_t), hm.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "saved heatmap (%zu entries) to %s\n", hm.size(), save_heatmap);
    }
    size_t best = 0;
    if (use_gpu_argmax && (gen || greedy)) {
        best = st.gpu_argmax_token;
        std::printf("argmax=%zu  prefilled %zu tokens\n", best, toks.size());
    } else {
        for (size_t i = 1; i < m.n_vocab(); ++i) if (logits[i] > logits[best]) best = i;
        std::printf("argmax=%zu logit=%.5f  prefilled %zu tokens\n", best, logits[best], toks.size());
    }
    if (gen || greedy) {
        const size_t n_tok_gen = gen ? actual_gen : greedy;
        std::printf("generated %zu tokens in %.2f ms = %.2f ms/token, %.2f tok/s\n",
                    n_tok_gen, gen_ms, gen_ms / n_tok_gen, n_tok_gen * 1000.0 / gen_ms);
        if (spec_drafted > 0) {
            std::printf("[spec] drafted %zu, accepted %zu (%.1f%%)\n",
                        spec_drafted, spec_accepted, 100.0 * spec_accepted / spec_drafted);
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
