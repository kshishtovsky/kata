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

} // namespace
