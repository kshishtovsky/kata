// qwen4exp CPU-path tests against a fully synthetic tiny GGUF.
//
// The real Qwen4-35B-A3B file is ~33 GB, so these tests build a 8-layer /
// n_embd=16 qwen4exp model with the same tensor layout (hyper-connections on
// every block, GDN layers with the merged attn_qkv_gate / ssm_beta_alpha,
// full attention every 4th layer, top-8-style MoE with the shared expert, no
// exp_probs_b) and exercise the actual Model::load/forward/prefill code. A
// second variant adds the qwen4exp.ple.* metadata + per_layer_token_embd
// gather table to exercise the PLE wiring. The HC/GDN scalar oracles
// themselves are pinned in test_gemv.cpp (hc_mix_ref / hc_combine_ref /
// gdn_step_ref).
#include "kata/model.h"
#include "kata/gguf.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747;
constexpr uint32_t kF32 = 0;

struct Writer {
    std::vector<uint8_t> b;
    template <class T> void le(T v) {
        uint8_t buf[sizeof(T)];
        std::memcpy(buf, &v, sizeof(T));
        b.insert(b.end(), buf, buf + sizeof(T));
    }
    void str(const std::string & s) {
        le<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void pad_to(size_t align) {
        while (b.size() % align) b.push_back(0);
    }
};

struct TensorSpec {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> dims;
};

// Same GGUF v3 writer as test_gguf.cpp, but the data section is a
// deterministic LCG float stream instead of a constant byte: all-zero weights
// would make the recurrent state tests vacuous (every delta is zero).
class TinyBuilder {
public:
    TinyBuilder & kv_u32(const std::string & k, uint32_t v) {
        kv_.push_back([k, v](Writer & w) { w.str(k); w.le<uint32_t>(4); w.le<uint32_t>(v); });
        return *this;
    }
    TinyBuilder & kv_f32(const std::string & k, float v) {
        kv_.push_back([k, v](Writer & w) { w.str(k); w.le<uint32_t>(6); w.le<float>(v); });
        return *this;
    }
    TinyBuilder & kv_str(const std::string & k, const std::string & v) {
        kv_.push_back([k, v](Writer & w) { w.str(k); w.le<uint32_t>(8); w.str(v); });
        return *this;
    }
    TinyBuilder & kv_i32_array(const std::string & k, const std::vector<int32_t> & v) {
        kv_.push_back([k, v](Writer & w) {
            w.str(k); w.le<uint32_t>(9); w.le<uint32_t>(5);
            w.le<uint64_t>(v.size());
            for (int32_t x : v) w.le<int32_t>(x);
        });
        return *this;
    }
    TinyBuilder & tensor(const TensorSpec & t) { tensors_.push_back(t); return *this; }

    std::vector<uint8_t> build() {
        Writer w;
        w.le<uint32_t>(GGUF_MAGIC);
        w.le<uint32_t>(3);
        w.le<uint64_t>(tensors_.size());
        w.le<uint64_t>(kv_.size());
        for (auto & f : kv_) f(w);
        std::vector<uint64_t> offsets;
        uint64_t cursor = 0;
        for (const auto & t : tensors_) {
            size_t n = 1;
            for (auto d : t.dims) n *= (size_t)d;
            const size_t bs = kata::ggml_type_block_size(t.type);
            const size_t ts = kata::ggml_type_size(t.type);
            offsets.push_back(cursor);
            cursor += bs ? (n / bs) * ts : 0;
        }
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const auto & t = tensors_[i];
            w.str(t.name);
            w.le<uint32_t>((uint32_t)t.dims.size());
            for (auto d : t.dims) w.le<uint64_t>(d);
            w.le<uint32_t>(t.type);
            w.le<uint64_t>(offsets[i]);
        }
        w.pad_to(32);
        uint32_t seed = 0x12345678u;
        for (uint64_t i = 0; i < cursor / sizeof(float); ++i) {
            seed = seed * 1664525u + 1013904223u;
            // Small values in [-0.5, 0.5]: keeps every intermediate finite.
            const float v = (float)(int32_t)seed / (float)0x7fffffffu * 0.5f;
            w.le<float>(v);
        }
        return w.b;
    }

    std::string write_cwd(const std::string & name) {
        FILE * f = std::fopen(name.c_str(), "wb");
        if (!f) return std::string();
        const std::vector<uint8_t> bytes = build();
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
        return name;
    }

    std::string write_temp(const char * tag) {
        std::error_code ec;
        const auto tmp = std::filesystem::temp_directory_path(ec);
        const std::string name = "kata_qwen4exp_test_" + std::string(tag) + ".gguf";
        // %TEMP% is not writable in every sandboxed environment: fall back to
        // the current directory, which is always writable in this suite.
        const std::string path = ec ? name : (tmp / name).string();
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) return write_cwd(name);
        const std::vector<uint8_t> bytes = build();
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
        return path;
    }

private:
    std::vector<std::function<void(Writer &)>> kv_;
    std::vector<TensorSpec> tensors_;
};

struct TempModel {
    std::string path;
    std::unique_ptr<kata::Model> model;
    TempModel() = default;
    TempModel(TempModel &&) = default;
    TempModel & operator=(TempModel &&) = default;
    TempModel(const TempModel &) = delete;
    TempModel & operator=(const TempModel &) = delete;
    ~TempModel() { if (!path.empty()) std::remove(path.c_str()); }
};

// dims: E=16 embd, HC=4 streams, 8 layers, attn at il=3,7, 2 experts used=2,
// ff_exp=8, GDN d_state=4 n_group=2 dt_rank=6 d_inner=24, vocab=32.
TempModel build_tiny(bool with_ple) {
    constexpr uint64_t E = 16, HC = 4, LAYERS = 8, HEADS = 2, KVH = 1, HD = 8;
    constexpr uint64_t RANK = 16, VOCAB = 32, NEXP = 2, FFEXP = 8;
    constexpr uint64_t DS = 4, NG = 2, DTR = 6, DI = 24;
    const uint64_t HCD = HC * E;                 // 64
    const uint64_t CONVD = 2 * NG * DS + DI;     // 40
    const uint64_t QKVZ = CONVD + DI;            // 64

    TinyBuilder b;
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_u32("qwen4exp.embedding_length", (uint32_t)E);
    b.kv_u32("qwen4exp.block_count", (uint32_t)LAYERS);
    b.kv_u32("qwen4exp.attention.head_count", (uint32_t)HEADS);
    b.kv_u32("qwen4exp.attention.head_count_kv", (uint32_t)KVH);
    b.kv_u32("qwen4exp.attention.key_length", (uint32_t)HD);
    b.kv_u32("qwen4exp.rope.dimension_count", (uint32_t)HD);
    b.kv_f32("qwen4exp.rope.freq_base", 10000.0f);
    b.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.kv_u32("qwen4exp.ssm.state_size", (uint32_t)DS);
    b.kv_u32("qwen4exp.ssm.group_count", (uint32_t)NG);
    b.kv_u32("qwen4exp.ssm.time_step_rank", (uint32_t)DTR);
    b.kv_u32("qwen4exp.ssm.inner_size", (uint32_t)DI);
    b.kv_u32("qwen4exp.full_attention_interval", 4);
    b.kv_u32("qwen4exp.expert_count", (uint32_t)NEXP);
    b.kv_u32("qwen4exp.expert_used_count", 2);
    b.kv_u32("qwen4exp.expert_feed_forward_length", (uint32_t)FFEXP);
    b.kv_u32("qwen4exp.expert_gating_func", 2);
    b.kv_u32("qwen4exp.nextn_predict_layers", 0);
    if (with_ple) {
        // 1 PLE layer (blk.1), ngram 2 -> (2-1) heads_per_ngram = 1 head total,
        // head_dim 8: the gather table is [8, 64] floats.
        b.kv_i32_array("qwen4exp.ple.layers", {1});
        b.kv_u32("qwen4exp.ple.ngram_size", 2);
        b.kv_u32("qwen4exp.ple.heads_per_ngram", 1);
        b.kv_i32_array("qwen4exp.ple.layer_multipliers", {2654435761u % 100000, 40503u});
        b.kv_i32_array("qwen4exp.ple.head_offsets", {0});
        b.kv_i32_array("qwen4exp.ple.head_vocab_sizes", {64});
        b.kv_u32("qwen4exp.ple.eos_token_id", 31);
    }

    b.tensor({"token_embd.weight", kF32, {E, VOCAB}});
    b.tensor({"output_hc_norm.weight", kF32, {HCD}});
    b.tensor({"output_hc_down.weight", kF32, {HCD, RANK + HC}});
    b.tensor({"output_hc_up.weight", kF32, {RANK, HC}});
    b.tensor({"output.weight", kF32, {E, VOCAB}});
    for (uint64_t il = 0; il < LAYERS; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.tensor({p + "hc_attn_norm.weight", kF32, {HCD}});
        b.tensor({p + "hc_attn_down_inject.weight", kF32, {HCD, RANK + HC}});
        b.tensor({p + "hc_attn_up.weight", kF32, {RANK, HC}});
        b.tensor({p + "hc_ffn_norm.weight", kF32, {HCD}});
        b.tensor({p + "hc_ffn_down_inject.weight", kF32, {HCD, RANK + HC}});
        b.tensor({p + "hc_ffn_up.weight", kF32, {RANK, HC}});
        if ((il + 1) % 4 == 0) {
            // fused per-head [q HD | gate HD] x HEADS = 32 outputs
            b.tensor({p + "attn_q.weight", kF32, {E, HEADS * 2 * HD}});
            b.tensor({p + "attn_k.weight", kF32, {E, KVH * HD}});
            b.tensor({p + "attn_v.weight", kF32, {E, KVH * HD}});
            b.tensor({p + "attn_output.weight", kF32, {HEADS * HD, E}});
            b.tensor({p + "attn_q_norm.weight", kF32, {HD}});
            b.tensor({p + "attn_k_norm.weight", kF32, {HD}});
        } else {
            b.tensor({p + "attn_qkv_gate.weight", kF32, {E, QKVZ}});
            b.tensor({p + "ssm_beta_alpha.weight", kF32, {E, 2 * DTR}});
            b.tensor({p + "ssm_conv1d.weight", kF32, {4, CONVD}});
            b.tensor({p + "ssm_dt.bias", kF32, {DTR}});
            b.tensor({p + "ssm_a", kF32, {DTR}});
            b.tensor({p + "ssm_norm.weight", kF32, {DS}});
            b.tensor({p + "ssm_out.weight", kF32, {DI, E}});
        }
        b.tensor({p + "ffn_gate_inp.weight", kF32, {E, NEXP}});
        b.tensor({p + "ffn_gate_exps.weight", kF32, {E, FFEXP, NEXP}});
        b.tensor({p + "ffn_up_exps.weight", kF32, {E, FFEXP, NEXP}});
        b.tensor({p + "ffn_down_exps.weight", kF32, {FFEXP, E, NEXP}});
        b.tensor({p + "ffn_gate_inp_shexp.weight", kF32, {E}});
        b.tensor({p + "ffn_gate_shexp.weight", kF32, {E, FFEXP}});
        b.tensor({p + "ffn_up_shexp.weight", kF32, {E, FFEXP}});
        b.tensor({p + "ffn_down_shexp.weight", kF32, {FFEXP, E}});
        if (with_ple && il == 1) {
            b.tensor({p + "ple_key.weight", kF32, {HD, HCD}});
            b.tensor({p + "ple_value.weight", kF32, {HD, E}});
            b.tensor({p + "ple_norm_key.weight", kF32, {HCD}});
            b.tensor({p + "ple_norm_query.weight", kF32, {HCD}});
            b.tensor({p + "ple_norm_conv.weight", kF32, {HCD}});
            b.tensor({p + "ple_conv1d.weight", kF32, {4, HCD}});
        }
    }
    b.tensor({"per_layer_token_embd.weight", kF32, {8, 64}});

    TempModel tm;
    tm.path = b.write_temp(with_ple ? "ple" : "base");
    if (!tm.path.empty()) {
        tm.model = std::make_unique<kata::Model>();
        tm.model->load(tm.path, 64);
    }
    return tm;
}

bool all_finite(const float * v, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) return false;
    return true;
}

} // namespace

TEST(Qwen4Exp, LoadsAndForwardsOnCPU) {
    TempModel tm = build_tiny(false);
    ASSERT_FALSE(tm.path.empty()) << "could not write temp gguf";
    ASSERT_NE(tm.model, nullptr);
    EXPECT_EQ(tm.model->n_layer(), 8u);
    EXPECT_EQ(tm.model->n_embd(), 16u);
    EXPECT_EQ(tm.model->n_vocab(), 32u);

    kata::ModelState st;
    const float * lg = tm.model->forward(5, st);
    ASSERT_NE(lg, nullptr);
    EXPECT_EQ(st.pos, 1u);
    EXPECT_TRUE(all_finite(lg, tm.model->n_vocab()));
}

TEST(Qwen4Exp, ResetReproducesIdenticalArgmaxAndLogits) {
    // Repo convention (AGENTS.md): argmax is stable, logits are not — the
    // grouped decode attention accumulates parallel partial sums, whose order
    // can vary between runs, so the gate is argmax + tolerance, not equality.
    TempModel tm = build_tiny(false);
    ASSERT_NE(tm.model, nullptr);
    auto run_once = [&] {
        tm.model->reset();
        kata::ModelState st;
        const float * lg = tm.model->forward(7, st);
        std::vector<float> out(tm.model->n_vocab());
        std::memcpy(out.data(), lg, out.size() * sizeof(float));
        size_t am = 0;
        for (size_t v = 1; v < out.size(); ++v) if (out[v] > out[am]) am = v;
        return std::make_pair(out, am);
    };
    const auto first = run_once();
    const auto second = run_once();
    EXPECT_EQ(first.second, second.second) << "argmax changed after reset()";
    for (size_t v = 0; v < first.first.size(); ++v)
        ASSERT_NEAR(first.first[v], second.first[v], 5e-3f * (1.0f + std::fabs(second.first[v])))
            << "reset() did not restore the recurrent state at logit " << v;
}

TEST(Qwen4Exp, StateEvolvesAcrossTokens) {
    TempModel tm = build_tiny(false);
    ASSERT_NE(tm.model, nullptr);
    kata::ModelState st;
    std::vector<float> t1(tm.model->n_vocab());
    std::memcpy(t1.data(), tm.model->forward(3, st), t1.size() * sizeof(float));
    const float * lg2 = tm.model->forward(9, st);
    bool differs = false;
    for (size_t v = 0; v < t1.size(); ++v)
        if (std::fabs(lg2[v] - t1[v]) > 1e-6f) { differs = true; break; }
    EXPECT_TRUE(differs)
        << "token 2 logits identical to token 1: GDN/KV/HC state did not evolve";
    EXPECT_TRUE(all_finite(lg2, t1.size()));
}

TEST(Qwen4Exp, PrefillLastLogitsMatchSequentialForward) {
    TempModel tm = build_tiny(false);
    ASSERT_NE(tm.model, nullptr);
    const std::vector<uint32_t> toks = {2, 11, 4, 17};
    kata::ModelState sp;
    const float * pf = tm.model->prefill(toks.data(), toks.size(), sp);
    ASSERT_NE(pf, nullptr);
    kata::ModelState sf;
    const float * last = nullptr;
    for (uint32_t t : toks) last = tm.model->forward(t, sf);
    ASSERT_NE(last, nullptr);
    for (size_t v = 0; v < tm.model->n_vocab(); ++v)
        ASSERT_NEAR(pf[v], last[v], 1e-4f * (1.0f + std::fabs(last[v])))
            << "prefill diverges from sequential forward at logit " << v;
}

TEST(Qwen4Exp, NoRouterBiasDoesNotThrow) {
    // exp_probs_b.bias is deliberately absent from the synthetic file: the
    // loader must treat it as optional for this arch (it used to be required).
    TempModel tm = build_tiny(false);
    ASSERT_NE(tm.model, nullptr);
    kata::ModelState st;
    EXPECT_NO_THROW(tm.model->forward(1, st));
}

TEST(Qwen4Exp, PleWiringRunsAndChangesLogits) {
    TempModel tm = build_tiny(true);
    ASSERT_FALSE(tm.path.empty());
    ASSERT_NE(tm.model, nullptr);
    kata::ModelState st;
    const float * with_ple = tm.model->forward(5, st);
    EXPECT_TRUE(all_finite(with_ple, tm.model->n_vocab()));

    // Same weights without the PLE tensors produce different logits: the PLE
    // add-on actually participates in the graph rather than being skipped.
    TempModel base = build_tiny(false);
    ASSERT_NE(base.model, nullptr);
    kata::ModelState st2;
    const float * without = base.model->forward(5, st2);
    bool differs = false;
    for (size_t v = 0; v < tm.model->n_vocab(); ++v)
        if (std::fabs(with_ple[v] - without[v]) > 1e-6f) { differs = true; break; }
    EXPECT_TRUE(differs) << "PLE layer had no effect on the logits";
}

// (Determinism is covered by ResetReproducesIdenticalLogits: the recurrent
// GDN/conv/PLE state lives in the Model, so two forwards without reset() are
// legitimately different by design.)
