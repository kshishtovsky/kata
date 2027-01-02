#include "kata/config.h"

#include <cmath>
#include <cstdio>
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
    if (std::getenv("KATA_PREFILL_Q4_SEQ")) c.prefill_q4_seq = true;
    if (std::getenv("KATA_PLE_SEQ")) c.ple_seq = true;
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
    if (!c.gdn_row_tile.has_value()) {
        if (const char * e = std::getenv("KATA_GDN_TILE")) {
            const unsigned long v = std::strtoul(e, nullptr, 10);
            if (v == 8 || v == 16 || v == 32) c.gdn_row_tile = static_cast<size_t>(v);
        }
    } else if (*c.gdn_row_tile != 8 && *c.gdn_row_tile != 16 && *c.gdn_row_tile != 32) {
        c.gdn_row_tile = 16;
    }
    if (!c.gdn_wmma.has_value()) {
        if (const char * e = std::getenv("KATA_GDN_WMMA"))
            c.gdn_wmma = std::string(e) != "0";
    }
    if (!c.moe_min_weight.has_value()) {
        if (const char * e = std::getenv("KATA_MOE_MIN_W")) {
            const float w = std::strtof(e, nullptr);
            if (std::isfinite(w) && w > 0.0f) c.moe_min_weight = w;
        }
    } else {
        const float w = *c.moe_min_weight;
        if (!std::isfinite(w) || w < 0.0f) c.moe_min_weight = 0.0f;
    }
    if (!c.moe_skip_empty_wmma.has_value()) {
        if (const char * e = std::getenv("KATA_MOE_SKIP_EMPTY")) {
            c.moe_skip_empty_wmma = std::string(e) != "0";
        }
    }
    if (!c.qsa_scores_legacy.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_SCORES_LEGACY")) {
            c.qsa_scores_legacy = std::string(e) != "0";
        }
    }
    if (!c.qsa_scores_wmma.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_SCORES_WMMA")) {
            c.qsa_scores_wmma = std::string(e) != "0";
        }
    }
    if (!c.dense_attn_wmma.has_value()) {
        if (const char * e = std::getenv("KATA_DENSE_ATTN_WMMA")) {
            c.dense_attn_wmma = std::string(e) != "0";
        }
    }
    if (!c.qsa_proj_wmma.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_PROJ_WMMA")) {
            c.qsa_proj_wmma = std::string(e) != "0";
        }
    }
    if (!c.gdn_predequant.has_value()) {
        if (const char * e = std::getenv("KATA_GDN_PREDEQUANT")) {
            c.gdn_predequant = std::string(e) != "0";
        }
    }
    if (!c.qsa_pre_round.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_PREROUND")) {
            c.qsa_pre_round = std::string(e) != "0";
        }
    }
    if (!c.qsa_sparse_legacy.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_SPARSE_LEGACY")) {
            c.qsa_sparse_legacy = std::string(e) != "0";
        }
    }
    if (!c.qsa_sparse_fp16.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_SPARSE_FP16")) {
            c.qsa_sparse_fp16 = std::string(e) != "0";
        }
    }
    if (!c.qsa_sparse_wmma_int4.has_value()) {
        if (const char * e = std::getenv("KATA_QSA_SPARSE_WMMA")) {
            c.qsa_sparse_wmma_int4 = std::string(e) != "0";
        }
    }
    if (!c.prefill_sync.has_value()) {
        if (const char * e = std::getenv("KATA_PREFILL_SYNC")) {
            c.prefill_sync = std::string(e) != "0";
        }
    }
    if (!c.moe_pair_dequant.has_value()) {
        if (const char * e = std::getenv("KATA_MOE_PAIR_DEQUANT")) {
            c.moe_pair_dequant = std::string(e) != "0";
        }
    }
    if (!c.gdn_eg.has_value()) {
        if (const char * e = std::getenv("KATA_GDN_EG")) {
            c.gdn_eg = std::string(e) != "0";
        }
    }
    if (!c.moe_warp_rows.has_value()) {
        if (const char * e = std::getenv("KATA_MOE_WARP_ROWS")) {
            c.moe_warp_rows = std::string(e) != "0";
        }
    }
    if (!c.moe_router_fuse.has_value()) {
        if (const char * e = std::getenv("KATA_MOE_ROUTER_FUSE")) {
            c.moe_router_fuse = std::string(e) != "0";
        }
    }
    if (c.mtp_dir.empty()) {
        if (const char * e = std::getenv("KATA_MTP_DIR")) c.mtp_dir = e;
    }
    if (!c.mtp_vocab.has_value()) {
        if (const char * e = std::getenv("KATA_MTP_VOCAB")) c.mtp_vocab = std::string(e);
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
    if (!c.mtp_dir.empty()) s += " mtp=on";
    if (c.mtp_vocab.has_value())
        s += " mtp_vocab=" + (c.mtp_vocab->empty() ? std::string("off") : *c.mtp_vocab);
    if (c.ple_seq) s += " ple=seq";
    if (!c.moe_skip_empty_wmma_value()) s += " moe_skip_empty=off";
    if (c.qsa_scores_legacy_value()) s += " qsa_scores=legacy";
    else if (c.qsa_scores_wmma_value()) s += " qsa_scores=wmma";
    if (c.dense_attn_wmma_value()) s += " dense_attn=wmma";
    if (c.qsa_proj_wmma_value()) s += " qsa_proj=wmma";
    if (c.gdn_predequant_value()) s += " gdn_dense=f16";
    if (!c.gdn_eg_value()) s += " gdn_eg=off";
    if (!c.moe_warp_rows_value()) s += " moe_warp_rows=off";
    if (!c.moe_router_fuse_value()) s += " moe_router_fuse=off";
    if (!c.qsa_pre_round_value()) s += " qsa_preround=off";
    if (c.qsa_sparse_legacy_value()) s += " qsa_sparse=legacy";
    if (c.qsa_sparse_fp16_value()) s += " qsa_sparse=fp16";
    if (c.qsa_sparse_wmma_int4_value()) s += " qsa_sparse=wmma_int4";
    if (!c.prefill_sync_value()) s += " prefill_sync=off";
    if (!c.moe_pair_dequant_value()) s += " moe_pair_dequant=off";
    if (c.gdn_row_tile_value() != 16) {
        s += " gdn_tile=" + std::to_string(c.gdn_row_tile_value());
    }
    if (c.gdn_wmma.has_value()) s += c.gdn_wmma_value() ? " gdn_wmma=on" : " gdn_wmma=off";
    else s += " gdn_wmma=from2048";
    if (c.moe_min_weight_value() > 0.0f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.6g", c.moe_min_weight_value());
        s += " moe_min_w=" + std::string(buf);
    }
    if (c.prefill_q4_seq) s += " prefill_q4=seq";
    if (!c.dump_dir.empty()) s += " dump=" + c.dump_dir + "@" + std::to_string(c.dump_pos);
    return s;
}

} // namespace kata