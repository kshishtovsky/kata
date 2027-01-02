#include <gtest/gtest.h>

#include <cstdlib>
#include <memory>
#include <string>

#include "kata/config.h"

// ADR 0002: the environment is read exactly once, in resolve_config, and an
// explicit value must win over it. These tests exist because every one of the
// engine's result-changing knobs used to be an invisible env var, and a stale
// KATA_KVQ silently made weeks of A/B comparisons compare float with float
// (EXP-0049).
namespace {

class EnvGuard {
public:
    EnvGuard(const char * name, const char * value) : name_(name), old_(nullptr) {
        if (const char * o = std::getenv(name)) old_ = std::make_unique<std::string>(o);
        set_env(name, value);
    }
    ~EnvGuard() {
        if (old_) set_env(name_.c_str(), old_->c_str());
        else set_env(name_.c_str(), nullptr);
    }

private:
    static void set_env(const char * name, const char * value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value) setenv(name, value, 1);
        else unsetenv(name);
#endif
    }
    std::string name_;
    std::unique_ptr<std::string> old_;
};

TEST(Config, DefaultsLeaveAutoFieldsUnset) {
    const kata::Config c = kata::resolve_config(kata::Config());
    // 0 means "auto" everywhere: the loader decides from n_ctx and the core count.
    EXPECT_EQ(c.threads, 0u);
    EXPECT_EQ(c.ubatch, 0u);
    EXPECT_EQ(c.kv_int8_min_kv, 0u);
    EXPECT_FALSE(c.profile);
}

TEST(Config, ExplicitValueBeatsEnvironment) {
    EnvGuard g("KATA_UBATCH", "77");
    kata::Config want;
    want.ubatch = 512;
    EXPECT_EQ(kata::resolve_config(want).ubatch, 512u);
    // and the environment is still honoured when the caller says nothing
    EXPECT_EQ(kata::resolve_config(kata::Config()).ubatch, 77u);
}

TEST(Config, EnvironmentReachesEveryResultChangingKnob) {
    EnvGuard u("KATA_UBATCH", "256");
    EnvGuard k("KATA_KVQ", "4096");
    EnvGuard t("KATA_THREADS", "3");
    EnvGuard s("KATA_SPIN", "9000");
    const kata::Config c = kata::resolve_config(kata::Config());
    EXPECT_EQ(c.ubatch, 256u);
    EXPECT_EQ(c.kv_int8_min_kv, 4096u);
    EXPECT_EQ(c.threads, 3u);
    EXPECT_EQ(c.spin_us, 9000u);
}

TEST(Config, BooleansAreOnOnlyWhenTheEnvironmentSaysSo) {
    EnvGuard p("KATA_PROF", "1");
    const kata::Config c = kata::resolve_config(kata::Config());
    EXPECT_TRUE(c.profile);
    EXPECT_FALSE(c.router_log);
}

TEST(Config, DescribeNamesTheResultsChangingKnobs) {
    kata::Config c;
    c.ubatch = 1024;
    c.kv_int8_min_kv = 2048;
    const std::string s = kata::describe(c);
    EXPECT_NE(s.find("ubatch=1024"), std::string::npos) << s;
    EXPECT_NE(s.find("kv_int8_min_kv=2048"), std::string::npos) << s;
}

// KATA_SPEC_TOPK used to be read by a static getenv lambda inside
// forward_gpu (src/model.cpp) -- off the ADR 0002 single-resolution path and
// invisible to describe(). It now resolves like every other knob.
TEST(Config, SpecTopkDefaultsToOneAndHonoursEnvironment) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_EQ(none.spec_topk, 1u);
    EnvGuard g("KATA_SPEC_TOPK", "3");
    const kata::Config c = kata::resolve_config(kata::Config());
    EXPECT_EQ(c.spec_topk, 3u);
    EXPECT_NE(kata::describe(c).find("spec_topk=3"), std::string::npos);
    // explicit 0 falls back to the same default the env-unset case had
    kata::Config want;
    want.spec_topk = 4;
    EXPECT_EQ(kata::resolve_config(want).spec_topk, 4u);
    EXPECT_TRUE(kata::describe(none).find("spec_topk") == std::string::npos);
}

TEST(Config, MtpVocabHonoursEnvironmentAndExplicitBeatsIt) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.mtp_vocab.has_value());
    EXPECT_EQ(kata::describe(none).find("mtp_vocab"), std::string::npos);
    EnvGuard g("KATA_MTP_VOCAB", "draft_vocab_cyrillic.bin");
    const kata::Config env = kata::resolve_config(kata::Config());
    ASSERT_TRUE(env.mtp_vocab.has_value());
    EXPECT_EQ(*env.mtp_vocab, "draft_vocab_cyrillic.bin");
    EXPECT_NE(kata::describe(env).find("mtp_vocab=draft_vocab_cyrillic.bin"),
              std::string::npos);
    kata::Config explicit_c;
    explicit_c.mtp_vocab = "custom.bin";
    ASSERT_TRUE(kata::resolve_config(explicit_c).mtp_vocab.has_value());
    EXPECT_EQ(*kata::resolve_config(explicit_c).mtp_vocab, "custom.bin");
    kata::Config explicit_off;
    explicit_off.mtp_vocab = std::string();
    const kata::Config off = kata::resolve_config(explicit_off);
    ASSERT_TRUE(off.mtp_vocab.has_value());
    EXPECT_TRUE(off.mtp_vocab->empty());
    EXPECT_NE(kata::describe(off).find("mtp_vocab=off"), std::string::npos);
}

TEST(Config, MoeMinWeightDefaultsOffAndHonoursEnvironment) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.moe_min_weight.has_value());
    EXPECT_EQ(none.moe_min_weight_value(), 0.0f);
    EXPECT_EQ(kata::describe(none).find("moe_min_w"), std::string::npos);
    EnvGuard g("KATA_MOE_MIN_W", "0.1");
    const kata::Config c = kata::resolve_config(kata::Config());
    ASSERT_TRUE(c.moe_min_weight.has_value());
    EXPECT_FLOAT_EQ(*c.moe_min_weight, 0.1f);
    EXPECT_NE(kata::describe(c).find("moe_min_w=0.1"), std::string::npos);
    kata::Config explicit_c;
    explicit_c.moe_min_weight = 0.02f;
    EXPECT_FLOAT_EQ(kata::resolve_config(explicit_c).moe_min_weight_value(), 0.02f);
    // explicit 0 must beat a stale environment value (ADR 0002 precedence)
    kata::Config explicit_off;
    explicit_off.moe_min_weight = 0.0f;
    const kata::Config off = kata::resolve_config(explicit_off);
    ASSERT_TRUE(off.moe_min_weight.has_value());
    EXPECT_FLOAT_EQ(*off.moe_min_weight, 0.0f);
    EnvGuard bad("KATA_MOE_MIN_W", "nan");
    EXPECT_EQ(kata::resolve_config(kata::Config()).moe_min_weight_value(), 0.0f);
}

// GDN 8/16/32-row tiles are a same-binary A/B; 16 is the confirmed default
// with the qkt precompute, 8 keeps the baseline arm reachable.
TEST(Config, GdnRowTileDefaultsTo16AndExplicitBeatsEnv) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_EQ(none.gdn_row_tile_value(), 16u);
    EXPECT_EQ(kata::describe(none).find("gdn_tile"), std::string::npos);
    EnvGuard g("KATA_GDN_TILE", "8");
    const kata::Config env = kata::resolve_config(kata::Config());
    EXPECT_EQ(env.gdn_row_tile_value(), 8u);
    EXPECT_NE(kata::describe(env).find("gdn_tile=8"), std::string::npos);
    kata::Config explicit_c;
    explicit_c.gdn_row_tile = 32;
    EXPECT_EQ(kata::resolve_config(explicit_c).gdn_row_tile_value(), 32u);
    kata::Config mid;
    mid.gdn_row_tile = 16;
    EXPECT_EQ(kata::resolve_config(mid).gdn_row_tile_value(), 16u);
    kata::Config bad;
    bad.gdn_row_tile = 64;
    EXPECT_EQ(kata::resolve_config(bad).gdn_row_tile_value(), 16u);
}


TEST(Config, MoeSkipEmptyWmmaDefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.moe_skip_empty_wmma_value());
    EXPECT_EQ(kata::describe(none).find("moe_skip_empty"), std::string::npos);
    EnvGuard g("KATA_MOE_SKIP_EMPTY", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.moe_skip_empty_wmma_value());
    EXPECT_NE(kata::describe(off).find("moe_skip_empty=off"), std::string::npos);
    kata::Config explicit_on;
    explicit_on.moe_skip_empty_wmma = true;
    EXPECT_TRUE(kata::resolve_config(explicit_on).moe_skip_empty_wmma_value());
}

TEST(Config, MoeWarpRowsDefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.moe_warp_rows_value());
    EXPECT_EQ(kata::describe(none).find("moe_warp_rows"), std::string::npos);
    EnvGuard g("KATA_MOE_WARP_ROWS", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.moe_warp_rows_value());
    EXPECT_NE(kata::describe(off).find("moe_warp_rows=off"), std::string::npos);
}

TEST(Config, MoeRouterFuseKnobDefaultsOnAndReadsEnvOnce) {
    const kata::Config none = kata::resolve_config({});
    EXPECT_TRUE(none.moe_router_fuse_value());
    EXPECT_EQ(kata::describe(none).find("moe_router_fuse"), std::string::npos);
    _putenv_s("KATA_MOE_ROUTER_FUSE", "0");
    kata::Config off = kata::resolve_config({});
    _putenv_s("KATA_MOE_ROUTER_FUSE", "");
    EXPECT_FALSE(off.moe_router_fuse_value());
    EXPECT_NE(kata::describe(off).find("moe_router_fuse=off"), std::string::npos);
}

TEST(Config, GdnEgReuseDefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.gdn_eg_value());
    EXPECT_EQ(kata::describe(none).find("gdn_eg"), std::string::npos);
    EnvGuard g("KATA_GDN_EG", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.gdn_eg_value());
    EXPECT_NE(kata::describe(off).find("gdn_eg=off"), std::string::npos);
}

TEST(Config, MoePairDequantDefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.moe_pair_dequant_value());
    EXPECT_EQ(kata::describe(none).find("moe_pair_dequant"), std::string::npos);
    EnvGuard g("KATA_MOE_PAIR_DEQUANT", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.moe_pair_dequant_value());
    EXPECT_NE(kata::describe(off).find("moe_pair_dequant=off"), std::string::npos);
}

TEST(Config, QsaSparseLegacyIsOptInAndDescribed) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.qsa_sparse_legacy_value());
    EXPECT_EQ(kata::describe(none).find("qsa_sparse=legacy"), std::string::npos);
    EnvGuard g("KATA_QSA_SPARSE_LEGACY", "1");
    const kata::Config leg = kata::resolve_config(kata::Config());
    EXPECT_TRUE(leg.qsa_sparse_legacy_value());
    EXPECT_NE(kata::describe(leg).find("qsa_sparse=legacy"), std::string::npos);
}

TEST(Config, QsaSparseFp16IsOptInAndDescribed) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.qsa_sparse_fp16_value());
    EXPECT_EQ(kata::describe(none).find("qsa_sparse=fp16"), std::string::npos);
    EnvGuard g("KATA_QSA_SPARSE_FP16", "1");
    const kata::Config fp16 = kata::resolve_config(kata::Config());
    EXPECT_TRUE(fp16.qsa_sparse_fp16_value());
    EXPECT_NE(kata::describe(fp16).find("qsa_sparse=fp16"), std::string::npos);
}

TEST(Config, QsaSparseWmmaInt4DefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.qsa_sparse_wmma_int4_value());
    EXPECT_NE(kata::describe(none).find("qsa_sparse=wmma_int4"), std::string::npos);
    EnvGuard g("KATA_QSA_SPARSE_WMMA", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.qsa_sparse_wmma_int4_value());
    EXPECT_EQ(kata::describe(off).find("wmma_int4"), std::string::npos);
}

TEST(Config, PrefillSyncDefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.prefill_sync_value());
    EXPECT_EQ(kata::describe(none).find("prefill_sync"), std::string::npos);
    EnvGuard g("KATA_PREFILL_SYNC", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.prefill_sync_value());
    EXPECT_NE(kata::describe(off).find("prefill_sync=off"), std::string::npos);
}

TEST(Config, QsaPreRoundDefaultsOnAndEnvCanDisable) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_TRUE(none.qsa_pre_round_value());
    EXPECT_EQ(kata::describe(none).find("qsa_preround"), std::string::npos);
    EnvGuard g("KATA_QSA_PREROUND", "0");
    const kata::Config off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(off.qsa_pre_round_value());
    EXPECT_NE(kata::describe(off).find("qsa_preround=off"), std::string::npos);
}

TEST(Config, QsaScoresLegacyIsOptInAndDescribed) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.qsa_scores_legacy_value());
    EXPECT_TRUE(none.qsa_scores_wmma_value());
    EXPECT_NE(kata::describe(none).find("qsa_scores=wmma"), std::string::npos);
    EnvGuard woff("KATA_QSA_SCORES_WMMA", "0");
    const kata::Config wmma_off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(wmma_off.qsa_scores_wmma_value());
    EXPECT_EQ(kata::describe(wmma_off).find("qsa_scores=wmma"), std::string::npos);
    EXPECT_TRUE(wmma_off.dense_attn_wmma_value());
    EXPECT_NE(kata::describe(wmma_off).find("dense_attn=wmma"), std::string::npos);
    EnvGuard doff("KATA_DENSE_ATTN_WMMA", "0");
    const kata::Config dense_off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(dense_off.dense_attn_wmma_value());
    EXPECT_EQ(kata::describe(dense_off).find("dense_attn=wmma"), std::string::npos);
    EXPECT_TRUE(dense_off.qsa_proj_wmma_value());
    EXPECT_NE(kata::describe(dense_off).find("qsa_proj=wmma"), std::string::npos);
    EnvGuard poff("KATA_QSA_PROJ_WMMA", "0");
    const kata::Config proj_off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(proj_off.qsa_proj_wmma_value());
    EXPECT_EQ(kata::describe(proj_off).find("qsa_proj=wmma"), std::string::npos);
    EXPECT_TRUE(proj_off.gdn_predequant_value());
    EXPECT_NE(kata::describe(proj_off).find("gdn_dense=f16"), std::string::npos);
    EnvGuard goff("KATA_GDN_PREDEQUANT", "0");
    const kata::Config gdn_off = kata::resolve_config(kata::Config());
    EXPECT_FALSE(gdn_off.gdn_predequant_value());
    EXPECT_EQ(kata::describe(gdn_off).find("gdn_dense=f16"), std::string::npos);
    EnvGuard g("KATA_QSA_SCORES_LEGACY", "1");
    const kata::Config leg = kata::resolve_config(kata::Config());
    EXPECT_TRUE(leg.qsa_scores_legacy_value());
    EXPECT_NE(kata::describe(leg).find("qsa_scores=legacy"), std::string::npos);
}

TEST(Config, PleSeqIsOptInAndDescribed) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.ple_seq);
    EXPECT_EQ(kata::describe(none).find("ple=seq"), std::string::npos);
    EnvGuard g("KATA_PLE_SEQ", "1");
    const kata::Config seq = kata::resolve_config(kata::Config());
    EXPECT_TRUE(seq.ple_seq);
    EXPECT_NE(kata::describe(seq).find("ple=seq"), std::string::npos);
}

// The batched qwen4exp prefill needs a same-binary A arm to compare against
// (EXP-0106 addendum): A/B means one executable, both arms alternating.
TEST(Config, GdnWmmaPrefillDefaultAndEnvOverride) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.gdn_wmma_value());
    EXPECT_FALSE(none.gdn_wmma_for_prefill(2047));
    EXPECT_TRUE(none.gdn_wmma_for_prefill(2048));
    EXPECT_NE(kata::describe(none).find("gdn_wmma=from2048"), std::string::npos);
    EnvGuard g("KATA_GDN_WMMA", "1");
    const kata::Config on = kata::resolve_config(kata::Config());
    EXPECT_TRUE(on.gdn_wmma_value());
    EXPECT_NE(kata::describe(on).find("gdn_wmma=on"), std::string::npos);
    kata::Config explicit_off;
    explicit_off.gdn_wmma = false;
    EXPECT_FALSE(kata::resolve_config(explicit_off).gdn_wmma_value());
    EXPECT_FALSE(kata::resolve_config(explicit_off).gdn_wmma_for_prefill(8192));
}

TEST(Config, PrefillQ4SeqIsOffByDefaultAndOnWhenAsked) {
    const kata::Config none = kata::resolve_config(kata::Config());
    EXPECT_FALSE(none.prefill_q4_seq);
    EXPECT_EQ(kata::describe(none).find("prefill_q4"), std::string::npos);
    EnvGuard g("KATA_PREFILL_Q4_SEQ", "1");
    const kata::Config c = kata::resolve_config(kata::Config());
    EXPECT_TRUE(c.prefill_q4_seq);
    EXPECT_NE(kata::describe(c).find("prefill_q4=seq"), std::string::npos);
}

} // namespace
