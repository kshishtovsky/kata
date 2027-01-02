#pragma once
#include <cstddef>
#include <optional>
#include <string>

#include "kata/placement.h"

namespace kata {

// Runtime configuration, resolved ONCE and then read from this struct.
//
// ADR 0002: the engine used to read KATA_* environment variables inside hot
// paths, which made a benchmark log unable to say which configuration produced
// it and produced at least one false A/B (EXP-0027). The environment stays
// available for research, but only as an input to resolve_config; nothing below
// calls getenv.
//
// Placement (`fixed`/`kv`/`experts`/`router`) is deliberately NOT here yet: per
// ADR 0002 rule 5, a placement field without a device backend is a stub that
// looks like an implementation. It lands with the backend.
struct Config {
    // 0 = physical core count, capped by KATA_MAX_THREADS when that is set.
    unsigned threads = 0;
    // 0 = 1024 capped by n_ctx (EXP-0033 measured 1024 best).
    size_t ubatch = 0;
    // int8 V cache: 0 disables (EXP-0049 measured a whole-token regression from
    // 4k with the shipped kernel). >0 enables from that cached position.
    size_t kv_int8_min_kv = 0;
    // 0 = the pool's adaptive spin budget (EXP-0030).
    unsigned spin_us = 0;
    bool profile = false;
    bool router_log = false;
    // Directory for per-layer dumps diffed against a reference; empty = off.
    std::string dump_dir;
    // Which decode position the per-layer dumps capture.
    size_t dump_pos = 0;
    // Write intermediates for every position instead of just dump_pos.
    bool dump_all = false;
    // Hybrid CPU/GPU placement (ADR 0002). Resolved and validated at Model::load.
    Placement placement;
    // GPU KV cache storage format (default Int8 for 4x VRAM reduction & 256k support).
    KvDtype gpu_kv_dtype = KvDtype::Int8;
    // P7: two-stage GPU argmax and 4-byte D2H for greedy decode.
    bool gpu_argmax = false;
    // Speculative draft-graph overdraw (KATA_SPEC_TOPK). 0 = 1 (no overdraw);
    // env and explicit values are clamped to >= 1.
    size_t spec_topk = 0;
    // Non-empty enables the qwen4 MTP draft layer (blk.40 in the main GGUF).
    std::string mtp_dir;
    // Draft vocab file under mtp_dir; nullopt keeps legacy en/default order.
    std::optional<std::string> mtp_vocab;
    // GPU MoE adaptive gating (EXP-0110): drop top-k experts whose normalized
    // router weight is below this epsilon, renormalize the rest. nullopt = unset
    // (environment may supply it); 0 is an explicit off that beats the env.
    std::optional<float> moe_min_weight;
    float moe_min_weight_value() const { return moe_min_weight.value_or(0.0f); }
    // GDN chunked recurrence value rows per block: 16 (default; 16K pinned
    // A/B beat 32 by ~7.5% on the delta stage), 8 baseline, or 32.
    std::optional<size_t> gdn_row_tile;
    size_t gdn_row_tile_value() const { return gdn_row_tile.value_or(16); }
    // Qwen4 GDN prefill WMMA scan: unset = prefill chunks m >= 2048,
    // KATA_GDN_WMMA=1 forces on, =0 forces scalar.
    std::optional<bool> gdn_wmma;
    bool gdn_wmma_value() const { return gdn_wmma.value_or(false); }
    // Unset means the m >= 2048 prefill rule (PPL gated; keeping m<2048
    // scalar preserves the tok512 greedy continuation and lookup speed).
    bool gdn_wmma_for_prefill(size_t m) const {
        return gdn_wmma.has_value() ? gdn_wmma_value() : (m >= 2048);
    }
    // Force qwen4exp prefill back onto the one-token-at-a-time path
    // (KATA_PREFILL_Q4_SEQ). This is the A arm of the batched-graph A/B: the
    // repo rule is one binary, both arms, alternating, median-of-N (EXP-0106),
    // so the old path has to stay reachable from the same executable.
    bool prefill_q4_seq = false;
    // Force the pre-tile per-token PLE gather (KATA_PLE_SEQ) as the A arm of
    // the batch-gather A/B (EXP-0109).
    bool ple_seq = false;
    // Skip WMMA warps whose 16-token half has no routed tokens in the tiled
    // MoE kernels. nullopt means default on; KATA_MOE_SKIP_EMPTY=0 is the
    // baseline arm for the same-binary A/B.
    std::optional<bool> moe_skip_empty_wmma;
    bool moe_skip_empty_wmma_value() const { return moe_skip_empty_wmma.value_or(true); }
    // Legacy one-warp-per-block QSA score kernel (KATA_QSA_SCORES_LEGACY=1)
    // as the A arm of the multi-block warp A/B.
    std::optional<bool> qsa_scores_legacy;
    bool qsa_scores_legacy_value() const { return qsa_scores_legacy.value_or(false); }
    std::optional<bool> qsa_scores_wmma;
    bool qsa_scores_wmma_value() const { return qsa_scores_wmma.value_or(true); }
    std::optional<bool> dense_attn_wmma;
    bool dense_attn_wmma_value() const { return dense_attn_wmma.value_or(true); }
    std::optional<bool> qsa_proj_wmma;
    bool qsa_proj_wmma_value() const { return qsa_proj_wmma.value_or(true); }
    std::optional<bool> gdn_predequant;
    bool gdn_predequant_value() const { return gdn_predequant.value_or(true); }
    // Round the QSA activation to BF16 once per chunk instead of per output
    // warp (KATA_QSA_PREROUND=0 is the A arm of the A/B).
    std::optional<bool> qsa_pre_round;
    bool qsa_pre_round_value() const { return qsa_pre_round.value_or(true); }
    // Legacy per-cell online-softmax sparse prefill attention
    // (KATA_QSA_SPARSE_LEGACY=1) as the A arm of the tile-softmax A/B.
    std::optional<bool> qsa_sparse_legacy;
    bool qsa_sparse_legacy_value() const { return qsa_sparse_legacy.value_or(false); }
    // Opt-in lossy arm for the sparse prefill kernel (Q/K rounded to FP16
    // before fdot2); default stays FP32 until the PPL gate is run.
    std::optional<bool> qsa_sparse_fp16;
    bool qsa_sparse_fp16_value() const { return qsa_sparse_fp16.value_or(false); }
    // Exact-int4 WMMA sparse prefill kernel (KATA_QSA_SPARSE_WMMA=0 falls
    // back to scalar FP32); two-corpus PPL gate passed in EXP-0111 Addendum 116.
    std::optional<bool> qsa_sparse_wmma_int4;
    bool qsa_sparse_wmma_int4_value() const { return qsa_sparse_wmma_int4.value_or(true); }
    // Paired 16-element gate_up dequant for IQ2_XXS (KATA_MOE_PAIR_DEQUANT=0
    // is the single-block A arm).
    std::optional<bool> moe_pair_dequant;
    bool moe_pair_dequant_value() const { return moe_pair_dequant.value_or(true); }
    // GDN chunk coefficients reuse one shared expf(G) per chunk token
    // (KATA_GDN_EG=0 is the recompute-per-column A arm).
    std::optional<bool> gdn_eg;
    bool gdn_eg_value() const { return gdn_eg.value_or(true); }
    // Decode MoE typed GEMV: one warp per output row iterating all K blocks
    // (KATA_MOE_WARP_ROWS=0 is the block-per-row-wave A arm).
    std::optional<bool> moe_warp_rows;
    bool moe_warp_rows_value() const { return moe_warp_rows.value_or(true); }
    // Decode E=256 MoE router GEMV + activation q8_K in one launch.
    std::optional<bool> moe_router_fuse;
    bool moe_router_fuse_value() const { return moe_router_fuse.value_or(true); }
    // Qwen4 GPU prefill stage synchronize (KATA_PREFILL_SYNC=0 disables).
    std::optional<bool> prefill_sync;
    bool prefill_sync_value() const { return prefill_sync.value_or(true); }
};

// Explicit values win, then KATA_* environment variables, then the defaults.
Config resolve_config(const Config & explicit_cfg);

// The values that change results rather than only speed. Callers that print a
// benchmark header use this so a log always names its own configuration.
std::string describe(const Config & c);

} // namespace kata