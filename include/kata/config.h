#pragma once
#include <cstddef>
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
};

// Explicit values win, then KATA_* environment variables, then the defaults.
Config resolve_config(const Config & explicit_cfg);

// The values that change results rather than only speed. Callers that print a
// benchmark header use this so a log always names its own configuration.
std::string describe(const Config & c);

} // namespace kata