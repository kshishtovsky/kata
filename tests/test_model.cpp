// Model-level tests. src/model.cpp is the largest file in the project (904
// lines) and sat at 1.44% coverage, because exercising it needs a GGUF with a
// real architecture. These tests use the smallest compatible model on hand
// (LFM2.5-8B-A1B, ~5 GB) and SKIP cleanly when it is absent, so the suite still
// passes on a machine without it -- silently passing on a machine WITH it is
// what we want; silently skipping while claiming coverage is what we must not
// do, hence the explicit GTEST_SKIP message.
//
// Override the path with KATA_TEST_MODEL=<path.gguf>.
#include "kata/model.h"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr const char * kDefaultModel = "/home/medovarov/models/gguf/LFM2.5-8B-A1B-Q4_K_M.gguf";

std::string model_path() {
    if (const char * p = std::getenv("KATA_TEST_MODEL")) return p;
    return kDefaultModel;
}

// One shared model: loading 5 GB per test would dominate the suite's runtime,
// and every test below starts from reset() anyway.
kata::Model & shared_model() {
    // Model is non-copyable, so it is held behind a pointer rather than returned
    // by value from the initialiser.
    static auto m = [] {
        auto x = std::make_unique<kata::Model>();
        x->load(model_path(), 2048);
        return x;
    }();
    return *m;
}

bool model_available() { return std::filesystem::exists(model_path()); }

#define REQUIRE_MODEL()                                        \
    if (!model_available())                                     \
    GTEST_SKIP() << "no model at " << model_path()               \
                 << " (set KATA_TEST_MODEL to run these)"

} // namespace

TEST(Model, LoadReportsConsistentDimensions) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    EXPECT_GT(m.n_vocab(), 0u);
    EXPECT_GT(m.n_embd(), 0u);
    EXPECT_GT(m.n_layer(), 0u);
    // A model either has MoE layers or does not; the count must never exceed
    // the layer count, which is the bug that made the routing record empty
    // (EXP-0078).
    EXPECT_LE(m.n_moe_layer_count(), m.n_layer());
}

TEST(Model, RejectsMissingFile) {
    kata::Model m;
    EXPECT_THROW(m.load("/tmp/kata_no_such_model.gguf", 64), std::runtime_error);
}

TEST(Model, ForwardReturnsFiniteLogitsOfVocabularyLength) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    const float * lg = m.forward(1, st);
    ASSERT_NE(lg, nullptr);
    EXPECT_EQ(st.pos, 1u);
    // Every logit finite: a NaN here would silently poison sampling later.
    for (size_t v = 0; v < m.n_vocab(); ++v) {
        ASSERT_TRUE(std::isfinite(lg[v])) << "logit " << v << " is not finite";
    }
}

TEST(Model, ForwardIsDeterministicAcrossReset) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    std::vector<float> first;
    {
        shared_model().reset();
        kata::ModelState st;
        const float * lg = m.forward(1, st);
        first.assign(lg, lg + m.n_vocab());
    }
    shared_model().reset();
    kata::ModelState st;
    const float * lg = m.forward(1, st);
    // reset() must clear the KV cache and the shortconv history; if it does not,
    // the same token in a fresh state produces different logits.
    for (size_t v = 0; v < m.n_vocab(); ++v)
        ASSERT_FLOAT_EQ(lg[v], first[v]) << "logit " << v << " changed after reset";
}

TEST(Model, ForwardRejectsTokenOutsideVocabulary) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    EXPECT_THROW(m.forward(static_cast<uint32_t>(m.n_vocab()), st), std::runtime_error);
}

TEST(Model, ForwardRespectsContextLimit) {
    REQUIRE_MODEL();
    kata::Model m;
    // A context this small makes the boundary reachable in a few hundred
    // forward calls instead of thousands.
    m.load(model_path(), 8);
    shared_model().reset();
    kata::ModelState st;
    for (size_t i = 0; i < 8; ++i) m.forward(1, st);
    EXPECT_EQ(st.pos, 8u);
    EXPECT_THROW(m.forward(1, st), std::runtime_error);
}

TEST(Model, PrefillIsDeterministicAcrossRepeatedRuns) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    const std::vector<uint32_t> toks = { 1, 2, 3, 4, 5 };
    std::vector<float> first(m.n_vocab());
    for (int rep = 0; rep < 2; ++rep) {
        shared_model().reset();
        kata::ModelState st;
        const float * lg = m.prefill(toks.data(), toks.size(), st);
        if (rep == 0) {
            std::copy(lg, lg + m.n_vocab(), first.begin());
        } else {
            // Same code path, so this must be bit-exact; a drift here means
            // state leaked between runs (KV, shortconv history, a pool race).
            for (size_t v = 0; v < m.n_vocab(); ++v)
                ASSERT_FLOAT_EQ(lg[v], first[v]) << "logit " << v << " drifted";
        }
    }
}

TEST(Model, PrefillAndDecodeAgreeToWithinAGrossTolerance) {
    REQUIRE_MODEL();
    // Decode runs GEMV, prefill runs a chunked GEMM; the two sum floats in
    // different orders, so they are NOT bit-identical and their argmax can
    // differ on a near-tie (measured max|diff| 0.85-2.0 over 40 layers). This
    // test therefore only guards against gross corruption -- a wrong weight,
    // a bad norm, a broken rope -- which moves logits by an order of magnitude
    // more than float order can -- measured worst case on this pair of
    // prompts is 5.7 over a 17.4 peak, so 20 catches corruption and nothing else.
    kata::Model & m = shared_model();
    const std::vector<uint32_t> toks = { 1, 2, 3, 4, 5 };

    std::vector<float> looped;
    {
        shared_model().reset();
        kata::ModelState st;
        const float * lg = nullptr;
        for (uint32_t t : toks) lg = m.forward(t, st);
        looped.assign(lg, lg + m.n_vocab());
    }
    std::vector<float> rows(toks.size() * m.n_vocab());
    {
        shared_model().reset();
        kata::ModelState st;
        m.prefill_logits(toks.data(), toks.size(), st, rows.data());
    }
    const float * batched = rows.data() + (toks.size() - 1) * m.n_vocab();
    for (size_t v = 0; v < m.n_vocab(); ++v) {
        ASSERT_TRUE(std::isfinite(batched[v])) << "prefill logit " << v << " not finite";
        ASSERT_LT(std::abs(looped[v] - batched[v]), 20.0f) << "logit " << v;
    }
}

TEST(Model, PrefillAdvancesPositionByTokenCount) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    const std::vector<uint32_t> toks(7, 5);
    m.prefill(toks.data(), toks.size(), st);
    EXPECT_EQ(st.pos, toks.size());
}

TEST(Model, PrefillRejectsEmptyAndOverflow) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    kata::ModelState st;
    EXPECT_THROW(m.prefill(nullptr, 0, st), std::runtime_error);

    kata::Model small;
    small.load(model_path(), 4);
    shared_model().reset();
    kata::ModelState st2;
    const std::vector<uint32_t> too_many(5, 1);
    EXPECT_THROW(small.prefill(too_many.data(), too_many.size(), st2), std::runtime_error);
}

TEST(Model, PrefillRejectsTokenOutsideVocabulary) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    const std::vector<uint32_t> bad = { 1, static_cast<uint32_t>(m.n_vocab()) };
    EXPECT_THROW(m.prefill(bad.data(), bad.size(), st), std::runtime_error);
}

TEST(Model, PrefillLogitsFillsOneRowPerToken) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    const std::vector<uint32_t> toks = { 10, 11, 12 };
    std::vector<float> out(toks.size() * m.n_vocab(), 0.0f);
    shared_model().reset();
    kata::ModelState st;
    m.prefill_logits(toks.data(), toks.size(), st, out.data());
    EXPECT_EQ(st.pos, toks.size());
    // The last row must be a real distribution, not the zero fill.
    bool any = false;
    for (size_t v = 0; v < m.n_vocab(); ++v) any |= out[(toks.size() - 1) * m.n_vocab() + v] != 0.0f;
    EXPECT_TRUE(any);
}

TEST(Model, PrefillLogitsRejectsEmpty) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    std::vector<float> out(m.n_vocab());
    kata::ModelState st;
    EXPECT_THROW(m.prefill_logits(nullptr, 0, st, out.data()), std::runtime_error);
}

TEST(Model, TruncateToCurrentPositionIsANoop) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    m.prefill(std::vector<uint32_t>(3, 1).data(), 3, st);
    const size_t before = st.pos;
    m.truncate(st, before);
    EXPECT_EQ(st.pos, before);
}

TEST(Model, TruncateRejectsForwardPosition) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    m.prefill(std::vector<uint32_t>(3, 1).data(), 3, st);
    EXPECT_THROW(m.truncate(st, st.pos + 1), std::runtime_error);
}

TEST(Model, TruncateThenReplayReproducesTheSameLogits) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    const std::vector<uint32_t> toks = { 1, 2, 3, 4 };

    std::vector<float> straight;
    {
        shared_model().reset();
        kata::ModelState st;
        m.prefill(toks.data(), toks.size(), st);
        const float * lg = m.forward(9, st);
        straight.assign(lg, lg + m.n_vocab());
    }
    // Same sequence, but the last token is rolled back and replayed. This is
    // exactly what a rejected speculative candidate does, and the shortconv
    // history is the only state that makes it non-trivial. Architectures whose
    // recurrence (GDN/attention state) is not rewindable refuse the call by
    // design, so those skip explicitly instead of counting as coverage.
    std::vector<float> replayed;
    {
        shared_model().reset();
        kata::ModelState st;
        m.prefill(toks.data(), toks.size(), st);
        const size_t mark = st.pos;
        (void)m.forward(9, st);
        try {
            m.truncate(st, mark);
        } catch (const std::runtime_error & e) {
            GTEST_SKIP() << "model refuses rewind: " << e.what();
        }
        const float * lg = m.forward(9, st);
        replayed.assign(lg, lg + m.n_vocab());
    }
    ASSERT_EQ(straight.size(), replayed.size());
    for (size_t v = 0; v < straight.size(); ++v)
        ASSERT_FLOAT_EQ(straight[v], replayed[v]) << "logit " << v;
}

TEST(Model, TruncateOutsideTheChunkFailsLoudly) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    shared_model().reset();
    kata::ModelState st;
    // Two chunks: position 0 is no longer inside the snapshot window, so the
    // shortconv history for it cannot be restored. Continuing on a stale state
    // would produce plausible garbage; the engine refuses instead.
    m.prefill(std::vector<uint32_t>(1100, 1).data(), 1100, st);
    EXPECT_THROW(m.truncate(st, 0), std::runtime_error);
}

TEST(Model, PerplexityIsFiniteAndRepeatable) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    const std::vector<uint32_t> toks = { 1, 2, 3, 4, 5, 6, 7, 8 };
    size_t counted = 0;
    const double p1 = m.perplexity(toks.data(), toks.size(), 512, &counted);
    EXPECT_EQ(counted, toks.size() - 1);
    EXPECT_TRUE(std::isfinite(p1));
    EXPECT_GT(p1, 1.0);
    const double p2 = m.perplexity(toks.data(), toks.size(), 512);
    EXPECT_DOUBLE_EQ(p1, p2);
}

TEST(Model, PerplexityOfTooShortInputIsZeroAndSmallChunksRejected) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    const std::vector<uint32_t> one = { 1 };
    EXPECT_DOUBLE_EQ(m.perplexity(one.data(), 1, 512), 0.0);
    const std::vector<uint32_t> toks = { 1, 2, 3 };
    EXPECT_THROW(m.perplexity(toks.data(), toks.size(), 1), std::runtime_error);
}

TEST(Model, HeatmapCountsEverySelectionOnce) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    if (m.n_moe_layer_count() == 0) GTEST_SKIP() << "dense model, no routing to count";
    shared_model().reset();
    kata::ModelState st;
    m.heatmap_start();
    const std::vector<uint32_t> toks(4, 3);
    m.prefill(toks.data(), toks.size(), st);
    const std::vector<uint64_t> heat = m.heatmap_take();
    ASSERT_EQ(heat.size(), m.n_layer() * m.n_expert());
    // take() must disarm: a second take on an un-armed map is empty.
    EXPECT_TRUE(m.heatmap_take().empty());
    uint64_t total = 0;
    for (uint64_t v : heat) total += v;
    EXPECT_GT(total, 0u);
}

TEST(Model, RoutingRecordHasOneSlotPerMoEExpertSelection) {
    REQUIRE_MODEL();
    kata::Model & m = shared_model();
    if (m.n_moe_layer_count() == 0) GTEST_SKIP() << "dense model, no routing to record";
    shared_model().reset();
    kata::ModelState st;
    m.routing_record_start();
    m.forward(3, st);
    m.forward(4, st);
    const std::vector<kata::Model::TokenRouting> rec = m.routing_record_take();
    ASSERT_EQ(rec.size(), 2u);
    for (const auto & r : rec) {
        EXPECT_EQ(r.n_moe_layer, m.n_moe_layer_count());
        EXPECT_GT(r.n_expert_used, 0u);
        EXPECT_EQ(r.expert.size(), r.n_moe_layer * r.n_expert_used);
        for (uint32_t e : r.expert) EXPECT_LT(e, m.n_expert());
    }
    // Take disarms, so a later forward records nothing.
    m.forward(5, st);
    EXPECT_TRUE(m.routing_record_take().empty());
}

// Permanent regression for the qwen4exp PLE batch gather: n-gram hash, rolling
// window, EOS cut, chunk boundaries and reset must match the per-token path
// bitwise on the full logits vector. Gated on the real Qwen4 model + PLE
// sidecar because the small synthetic qwen4exp model exercises the CPU path.
TEST(Model, Qwen4PleGatherBatchMatchesSeqWithEosAndReset) {
    const char * qm = std::getenv("KATA_TEST_Q4_MODEL");
    const char * qp = std::getenv("KATA_TEST_Q4_PLE");
    if (!qm || !qp) GTEST_SKIP() << "set KATA_TEST_Q4_MODEL and KATA_TEST_Q4_PLE";
    kata::Config c;
    c.placement.fixed = kata::Device::Gpu;
    c.placement.kv = kata::Device::Gpu;
    c.placement.experts = kata::Device::Gpu;
    c.placement.experts_on_gpu = 0;
    c.placement.router = kata::Device::Gpu;
    c.gpu_kv_dtype = kata::KvDtype::Fp16;
    c.ubatch = 64;
    auto run_arm = [&](bool seq) {
        c.ple_seq = seq;
        kata::Model m(c);
        m.load(qm, 1024, qp);
        std::vector<uint32_t> p128(128), p512(512), peos(128);
        for (size_t i = 0; i < 512; ++i) p512[i] = static_cast<uint32_t>(100 + i);
        for (size_t i = 0; i < 128; ++i) {
            p128[i] = static_cast<uint32_t>(100 + i);
            peos[i] = static_cast<uint32_t>(100 + i);
        }
        peos[37] = 248044;
        peos[80] = 248044;
        auto grab = [&](const std::vector<uint32_t> & p) {
            kata::ModelState st;
            const float * l = m.prefill(p.data(), p.size(), st);
            return std::vector<float>(l, l + m.n_vocab());
        };
        std::vector<std::vector<float>> out;
        out.push_back(grab(p128));
        m.reset();
        out.push_back(grab(p512));
        m.reset();
        out.push_back(grab(peos));
        m.reset();
        out.push_back(grab(p128));
        return out;
    };
    const auto seq = run_arm(true);
    const auto batch = run_arm(false);
    ASSERT_EQ(seq.size(), batch.size());
    for (size_t k = 0; k < seq.size(); ++k) {
        ASSERT_EQ(seq[k].size(), batch[k].size());
        size_t bad = 0;
        for (size_t i = 0; i < seq[k].size(); ++i)
            if (seq[k][i] != batch[k][i]) ++bad;
        EXPECT_EQ(bad, 0u) << "case " << k;
    }
    ASSERT_EQ(batch[0].size(), batch[3].size());
    size_t reset_bad = 0;
    for (size_t i = 0; i < batch[0].size(); ++i)
        if (batch[0][i] != batch[3][i]) ++reset_bad;
    EXPECT_EQ(reset_bad, 0u) << "reset did not reproduce the first prompt";
}

// Regression pin for the multi-chunk MTP prompt bridge (EXP-0111 Addendum
// 144): a 5000-token prompt crosses the 4096 chunk boundary, so draft KV
// cell 4095 must come from the saved previous-chunk R plus tokens[4096].
TEST(Model, Qwen4MtpMultiChunkBridgeRuns) {
    const char * qm = std::getenv("KATA_TEST_Q4_MODEL");
    const char * qp = std::getenv("KATA_TEST_Q4_PLE");
    const char * md = std::getenv("KATA_TEST_MTP_DIR");
    if (!qm || !qp || !md)
        GTEST_SKIP() << "set KATA_TEST_Q4_MODEL, KATA_TEST_Q4_PLE and KATA_TEST_MTP_DIR";
    kata::Config c;
    c.placement.fixed = kata::Device::Gpu;
    c.placement.kv = kata::Device::Gpu;
    c.placement.experts = kata::Device::Gpu;
    c.placement.experts_on_gpu = 0;
    c.placement.router = kata::Device::Gpu;
    c.gpu_kv_dtype = kata::KvDtype::Int4;
    c.ubatch = 4096;
    c.gpu_argmax = true;
    c.mtp_dir = md;
    kata::Model m(c);
    m.load(qm, 8192, qp);
    if (!m.mtp_active()) GTEST_SKIP() << "model has no blk.40 MTP tensors or MTP draft vocab";
    std::vector<uint32_t> prompt(5000);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = static_cast<uint32_t>(1000 + (i % 100));
    m.reset();
    kata::ModelState st;
    const float * lp = m.prefill(prompt.data(), prompt.size(), st);
    ASSERT_EQ(st.pos, 5000u);
    uint32_t cur = 0;
    for (size_t i = 1; i < m.n_vocab(); ++i)
        if (lp[i] > lp[cur]) cur = static_cast<uint32_t>(i);
    // Mixed path: a lookup/verify round must leave the MTP KV/R state
    // synced so a subsequent MTP fallback round still drafts and verifies.
    std::vector<uint32_t> verified;
    size_t vdrafted = 0;
    std::vector<uint32_t> lookup_draft = {1000u};
    m.verify_drafts(cur, st, lookup_draft, verified, &vdrafted);
    ASSERT_FALSE(verified.empty());
    const size_t pos_after_verify = st.pos;
    std::vector<uint32_t> acc;
    size_t drafted = 0, accepted = 0;
    m.mtp_speculative_step(verified.back(), st, 1, acc, &drafted, &accepted);
    EXPECT_EQ(drafted, 1u);
    EXPECT_FALSE(acc.empty());
    EXPECT_GE(st.pos, pos_after_verify + 1);
}

// Verifies speculative drafts across the QSA sparse-attention threshold
// (pos+1 > 2051): the batch verifier must match serial sparse attention and
// restore the accepted prefix exactly on a partial reject.
TEST(Model, Qwen4VerifyDraftsBeyondQsa2051WindowMatchesSerial) {
    const char * qm = std::getenv("KATA_TEST_Q4_MODEL");
    const char * qp = std::getenv("KATA_TEST_Q4_PLE");
    if (!qm || !qp) GTEST_SKIP() << "set KATA_TEST_Q4_MODEL and KATA_TEST_Q4_PLE";
    kata::Config c;
    c.placement.fixed = kata::Device::Gpu;
    c.placement.kv = kata::Device::Gpu;
    c.placement.experts = kata::Device::Gpu;
    c.placement.experts_on_gpu = 0;
    c.placement.router = kata::Device::Gpu;
    c.gpu_kv_dtype = kata::KvDtype::Int4;
    c.ubatch = 4096;
    c.gpu_argmax = false;
    kata::Model m(c);
    m.load(qm, 4096, qp);
    auto am = [&](const float * lp) -> uint32_t {
        uint32_t best = 0;
        for (size_t i = 1; i < m.n_vocab(); ++i) if (lp[i] > lp[best]) best = static_cast<uint32_t>(i);
        return best;
    };
    for (size_t plen : {size_t(2048), size_t(2050), size_t(2100), size_t(2235)}) {
        std::vector<uint32_t> prompt(plen);
        for (size_t i = 0; i < prompt.size(); ++i)
            prompt[i] = static_cast<uint32_t>(1000 + (i % 100));
        std::vector<uint32_t> serial(16);
        {
            m.reset();
            kata::ModelState st;
            const float * lp = m.prefill(prompt.data(), prompt.size(), st);
            serial[0] = am(lp);
            for (size_t i = 1; i < serial.size(); ++i) {
                lp = m.forward(serial[i - 1], st);
                serial[i] = am(lp);
            }
        }
        auto check = [&](const std::vector<uint32_t> & drafts, size_t want_acc) {
            m.reset();
            kata::ModelState st;
            const float * lp = m.prefill(prompt.data(), prompt.size(), st);
            ASSERT_EQ(am(lp), serial[0]) << "plen=" << plen;
            std::vector<uint32_t> acc;
            size_t got_acc = 0;
            m.verify_drafts(serial[0], st, drafts, acc, &got_acc);
            EXPECT_EQ(got_acc, want_acc) << "plen=" << plen;
            ASSERT_EQ(acc.size(), want_acc + 1) << "plen=" << plen;
            for (size_t i = 0; i < acc.size(); ++i)
                EXPECT_EQ(acc[i], serial[i + 1]) << "plen=" << plen << " i=" << i;
            uint32_t cur = acc.back();
            for (size_t i = 0; i < 6; ++i) {
                lp = m.forward(cur, st);
                cur = am(lp);
                EXPECT_EQ(cur, serial[acc.size() + 1 + i]) << "plen=" << plen << " tail=" << i;
            }
        };
        check({serial[1], serial[2], serial[3], serial[4], serial[5]}, 5);
        const uint32_t wrong = (serial[3] + 1) % static_cast<uint32_t>(m.n_vocab());
        check({serial[1], serial[2], wrong, serial[4], serial[5]}, 2);
    }
}

// Repeated identical tokens force duplicate experts across verifier rows;
// the batched MoE grouping must stay deterministic across fresh runs.
TEST(Model, Qwen4VerifyDraftsRepeatedTokensDeterministic) {
    const char * qm = std::getenv("KATA_TEST_Q4_MODEL");
    const char * qp = std::getenv("KATA_TEST_Q4_PLE");
    if (!qm || !qp) GTEST_SKIP() << "set KATA_TEST_Q4_MODEL and KATA_TEST_Q4_PLE";
    kata::Config c;
    c.placement.fixed = kata::Device::Gpu;
    c.placement.kv = kata::Device::Gpu;
    c.placement.experts = kata::Device::Gpu;
    c.placement.experts_on_gpu = 0;
    c.placement.router = kata::Device::Gpu;
    c.gpu_kv_dtype = kata::KvDtype::Int4;
    c.ubatch = 4096;
    c.gpu_argmax = false;
    kata::Model m(c);
    m.load(qm, 4096, qp);
    auto am = [&](const float * lp) -> uint32_t {
        uint32_t best = 0;
        for (size_t i = 1; i < m.n_vocab(); ++i) if (lp[i] > lp[best]) best = static_cast<uint32_t>(i);
        return best;
    };
    std::vector<uint32_t> prompt(2100);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = static_cast<uint32_t>(1000 + (i % 100));
    auto run = [&]() {
        std::vector<uint32_t> out;
        m.reset();
        kata::ModelState st;
        const float * lp = m.prefill(prompt.data(), prompt.size(), st);
        uint32_t last = am(lp);
        out.push_back(last);
        for (int r = 0; r < 8; ++r) {
            std::vector<uint32_t> drafts(4, last);
            std::vector<uint32_t> acc;
            size_t ad = 0;
            lp = m.verify_drafts(last, st, drafts, acc, &ad);
            EXPECT_FALSE(acc.empty());
            if (acc.empty()) break;
            out.insert(out.end(), acc.begin(), acc.end());
            last = acc.back();
        }
        return out;
    };
    const auto a = run();
    const auto b = run();
    EXPECT_EQ(a, b);
}

