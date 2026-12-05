#include "kata/config.h"

#include <cstdlib>

namespace kata {
namespace {

// Env vars are a research input only (ADR 0002 rule 1). Each one is read here,
// once, never from a hot path.
size_t env_size(const char * name, size_t fallback) {
    if (const char * e = std::getenv(name)) return std::strtoull(e, nullptr, 10);
    return fallback;
}

} // namespace

Config resolve_config(const Config & explicit_cfg) {
    Config c = explicit_cfg;
    if (c.threads == 0) c.threads = static_cast<unsigned>(env_size("KATA_THREADS", 0));
    if (c.ubatch == 0) c.ubatch = env_size("KATA_UBATCH", 0);
    if (c.kv_int8_min_kv == 0) c.kv_int8_min_kv = env_size("KATA_KVQ", 0);
    if (c.spin_us == 0) c.spin_us = static_cast<unsigned>(env_size("KATA_SPIN", 0));
    if (c.dump_pos == 0) c.dump_pos = env_size("KATA_DUMP_POS", 0);
    if (c.dump_dir.empty()) {
        if (const char * d = std::getenv("KATA_DUMP")) c.dump_dir = d;
    }
    // Booleans cannot distinguish "unset" from "false", so an env var can only
    // turn these ON; a caller that wants them off leaves the field false and
    // does not set the variable.
    if (std::getenv("KATA_PROF")) c.profile = true;
    if (std::getenv("KATA_ROUTER")) c.router_log = true;
    if (std::getenv("KATA_GPU_AUTO")) c.placement.auto_place = true;
    if (c.placement.vram_budget_bytes == 0) {
        const size_t mb = env_size("KATA_VRAM_MB", 0);
        if (mb > 0) c.placement.vram_budget_bytes = mb * 1024ULL * 1024ULL;
    }
    if (c.placement.fixed == Device::Cpu && std::getenv("KATA_GPU_FIXED")) c.placement.fixed = Device::Gpu;
    if (c.placement.kv == Device::Cpu && std::getenv("KATA_GPU_KV")) c.placement.kv = Device::Gpu;
    if (c.placement.experts == Device::Cpu) {
        const size_t n_exp = env_size("KATA_GPU_EXPERTS", 0);
        if (n_exp > 0) {
            c.placement.experts = Device::Gpu;
            c.placement.experts_on_gpu = n_exp;
        }
    }
    if (c.spec_topk == 0) {
        const size_t k = env_size("KATA_SPEC_TOPK", 1);
        c.spec_topk = k < 1 ? 1 : k;
    }
    if (c.placement.router == Device::Cpu && std::getenv("KATA_GPU_ROUTER")) c.placement.router = Device::Gpu;
    return c;
}

std::string describe(const Config & c) {
    std::string s = "threads=";
    s += c.threads ? std::to_string(c.threads) : std::string("auto");
    s += " ubatch=";
    s += c.ubatch ? std::to_string(c.ubatch) : std::string("auto");
    s += " kv_int8_min_kv=";
    s += std::to_string(c.kv_int8_min_kv);
    if (c.spin_us) s += " spin_us=" + std::to_string(c.spin_us);
    s += c.profile ? " prof=on" : " prof=off";
    s += c.router_log ? " router_log=on" : " router_log=off";
    if (c.placement.auto_place) s += " gpu=auto";
    if (c.placement.vram_budget_bytes) {
        s += " vram_mb=" + std::to_string(c.placement.vram_budget_bytes / (1024ULL * 1024ULL));
    }
    if (c.spec_topk != 1) s += " spec_topk=" + std::to_string(c.spec_topk);
    if (!c.dump_dir.empty()) s += " dump=" + c.dump_dir + "@" + std::to_string(c.dump_pos);
    return s;
}

} // namespace kata