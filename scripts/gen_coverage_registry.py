#!/usr/bin/env python3
"""Regenerate docs/coverage.json from the code-derived entity lists plus the
page map maintained here. Run after changing CLI, CMake options, env vars,
quant types, modes, block types, public API, or the doc tree.

  python3 scripts/gen_coverage_registry.py
  python3 scripts/docs_coverage.py            # verify

The page map is explicit: an entity with no page entry is a coverage gap, and
"INTERNAL: <reason>" is the only way to declare an entity undocumented on
purpose. scripts/docs_coverage.py re-derives flags/options/env/quant from the
sources, so a code change that adds an entity fails verification until this
file is updated.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = "docs/cli-reference.md"
BUILD = "docs/build.md"
MODELS = "docs/models.md"
LAYOUTS = "docs/memory-layouts.md"
USAGE = "docs/usage.md"
API = "docs/api.md"
TROUBLE = "docs/troubleshooting.md"
ARCH = "docs/architecture/overview.md"
MODELS_ARCH = "docs/models.md"

# flag -> page (only flags whose home is not docs/cli-reference.md)
FLAG_PAGE = {}

# env var -> page (only vars whose home is not docs/cli-reference.md sec.7)
ENV_PAGE = {}

QUANT_PAGE = {}

MODES = [
    ("cpu-only", USAGE, "full CPU: default when no --gpu-* flag is given"),
    ("gpu-full", USAGE, "--gpu-fixed --gpu-kv --gpu-experts (0 = all) --gpu-router (GPU build)"),
    ("hybrid-fixed-gpu-experts-cpu", USAGE, "--gpu-fixed (no experts flag): fixed weights on GPU, experts+KV on CPU"),
    ("hybrid-kv-gpu-weights-cpu", USAGE, "--gpu-kv: KV on GPU, weights on CPU"),
    ("hybrid-experts-split", USAGE, "--gpu-experts N (0 = all) / --gpu-experts-pct P: per-(layer,expert) split"),
    ("auto-placement", USAGE, "--gpu-auto: heatmap-ranked auto residency"),
    ("serve", USAGE, "--serve: OpenAI-compatible HTTP server, one engine, no CLI parsing"),
    ("speculative", USAGE, "--spec N / --prompt-lookup N: prompt-lookup drafts + verify"),
    ("cpu-execution", "docs/architecture/cpu-backend.md", "CpuBackend, SIMD dispatch"),
    ("gpu-execution", "docs/architecture/gpu-backend.md", "HipBackend, requires -DKATA_HIP=ON"),
]

# The engine has no multi-replica server: --replicas does not exist in any
# parser (verified by grep). KATA_REPLICAS is a bench_real_weights-only knob
# (bench/bench_real_weights.cpp:135) and lives in env_vars.

BLOCK_TYPES = [
    ("gated-shortconv", "docs/models.md", "shortconv mixer: in_proj b|c|x, conv taps, d_conv=l_cache-1"),
    ("gqa-attention", "docs/models.md", "attention mixer: per-head QK RMSNorm, NeoX RoPE, GQA"),
    ("moe-ffn", "docs/models.md", "router + top-k experts, per-(layer,expert) residency"),
    ("dense-ffn", "docs/models.md", "silu(gate)*up -> down, layers without ffn_gate_inp"),
    ("router", "docs/architecture/moe-routing.md", "gemv_f32 + exp_probs_b ranking bias"),
    ("embeddings", "docs/models.md", "token_embd, tied lm_head"),
    ("rmsnorm", "docs/architecture/tensors-and-kernels.md", "attn_norm, ffn_norm, output_norm"),
    ("rope-table", "docs/memory-layouts.md", "cos/sin tables, prefill chunk-sized"),
    ("kv-cache", "docs/architecture/kv-cache-and-state.md", "head-major f32/int8 V on CPU"),
    ("conv-state", "docs/architecture/kv-cache-and-state.md", "bx history, O(1) per layer"),
    ("gdn-state", "docs/architecture/kv-cache-and-state.md", "qwen35 delta rule, GPU-only"),
    ("gdn-mixer", "docs/models.md", "qwen35 Gated DeltaNet layer (GPU only)"),
]

PUBLIC_API = [
    ("Model::load", API, "load(GgufFile&, n_ctx) — config, tensors, placement"),
    ("Model::forward", API, "one decode step, returns logits"),
    ("Model::prefill", API, "chunked prefill"),
    ("Model::prefill_logits", API, "teacher-forced logits for the whole prompt (not reentrant)"),
    ("Model::speculative_step", API, "--spec path"),
    ("Model::verify_drafts", API, "draft verification (not reentrant)"),
    ("Model::truncate", API, "rollback pos + conv_seq"),
    ("Model::perplexity", API, "kata_ppl gate"),
    ("Model::heatmap_start/take", API, "routing counters"),
    ("Tokenizer::load/encode/decode", API, "GPT-2 BPE and SentencePiece styles"),
    ("Tokenizer::format_chat", API, "chat_template application"),
    ("Sampler::sample", API, "greedy/top-k/top-p/repeat penalty"),
    ("GgufFile::open", API, "metadata + mmap'd tensor data"),
    ("run_openai_server", API, "blocking HTTP server"),
    ("resolve_config / Config::describe", API, "env + CLI resolution, self-describing line"),
    ("resolve_placement / validate_placement", API, "plan + loud validation"),
    ("cpu_backend / gpu_backend / backend", API, "backend selection (backend() is CPU-only)"),
    ("DeviceBuffer / DeviceGraph", API, "move-only RAII VRAM"),
    ("ThreadPool", API, "shared pool, caller participates"),
    ("ModelMemoryProfile", "docs/memory-layouts.md", "measured residency profile"),
]

DIAGNOSTICS = [
    ("kata: unsupported weight type in prefill: N", TROUBLE, "model.cpp:1178-1187"),
    ("gguf: unsupported tensor type N", TROUBLE, "gguf.cpp:292-293"),
    ("gguf: unsupported version N", TROUBLE, "gguf.cpp:248"),
    ("gguf: missing key K", TROUBLE, "gguf.cpp u32/str accessors"),
    ("kata: missing tensor NAME", TROUBLE, "model.cpp:82,88,497,504"),
    ("kata: context full", TROUBLE, "decode step at n_ctx"),
    ("kata: no attention layer found", TROUBLE, "model.cpp:2567"),
    ("kata: n_expert_used exceeds supported maximum (16)", TROUBLE, "model.cpp:2545"),
    ("kata: invalid n_expert_used", TROUBLE, "model.cpp:2542"),
    ("kata: l_cache must be positive", TROUBLE, "model.cpp:2541"),
    ("kata: attn_k dim not divisible by head_dim", TROUBLE, "model.cpp:2565"),
    ("kata: sampler temperature must be a finite number", TROUBLE, "sampler.cpp:15"),
    ("kata: sampler top_p must be in (0, 1]", TROUBLE, "sampler.cpp:18"),
    ("kata: sampler repeat_penalty must be positive", TROUBLE, "sampler.cpp:21"),
    ("kata: sampler logits pointer is null", TROUBLE, "sampler.cpp:47,68"),
    ("kata: NaN in logits", TROUBLE, "sampler.cpp:80,84"),
    ("kata: prefill_logits is not reentrant", TROUBLE, "model.cpp:2816"),
    ("kata: verify_drafts is not reentrant", TROUBLE, "model.cpp:2891"),
    ("kata placement: GPU placement requested, but no GPU device is available", TROUBLE, "placement.cpp:56"),
    ("kata placement: gpu_experts_pct must be in [0, 100]", TROUBLE, "placement.cpp:72"),
    ("kata placement: GPU router requires experts on GPU (EXP-0088)", TROUBLE, "placement.cpp:87"),
    ("tokenizer: empty vocab in GGUF", TROUBLE, "tokenizer.cpp:146"),
    ("kata: invalid --kv-type value", TROUBLE, "kata_run.cpp:110"),
    ("HTTP 404 {\"error\":{\"message\":\"Not found\"}}", TROUBLE, "server.cpp:658"),
    ("HTTP 400 {\"error\":{\"message\":\"Prompt exceeds n_ctx\"}}", TROUBLE, "server.cpp:753"),
    ("HTTP 400 engine exception in message", TROUBLE, "server.cpp:669"),
    ("SIGILL (exit 132) on AVX-512 paths", TROUBLE, "tests/, tools/peak_bench.cpp"),
    ("unrecognized command-line option '--offload-arch=...'", TROUBLE, "CMakeLists.txt:47-50"),
    ("'__builtin_amdgcn_sdot4' needs target feature dot1-insts", TROUBLE, "hip_kernels.hip:45-53"),
    ("DWORD_PTR was not declared (Linux build)", TROUBLE, "pool.cpp:67"),
    ("error: kata: sampler needs a vocabulary", TROUBLE, "sampler.cpp:67"),
]


def main():
    der = json.loads(subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "docs_coverage.py"), "--emit"],
        check=True, capture_output=True, text=True).stdout)

    reg = {
        "flags": [{"id": f, "binaries": b, "page": FLAG_PAGE.get(f, CLI)}
                  for f, b in sorted(der["flags"].items())],
        "cmake_options": [{"id": o, "page": BUILD} for o in der["cmake_options"]],
        "env_vars": [{"id": v, "page": ENV_PAGE.get(v, CLI)} for v in der["env_vars"]],
        "quant_types": [{"id": tid, "name": nm, "page": QUANT_PAGE.get(tid, MODELS)}
                        for tid, nm in der["quant_types"]],
        "modes": [{"id": i, "page": p, "note": n} for i, p, n in MODES],
        "block_types": [{"id": i, "page": p, "note": n} for i, p, n in BLOCK_TYPES],
        "public_api": [{"id": i, "page": p, "note": n} for i, p, n in PUBLIC_API],
        "diagnostics": [{"id": i, "page": p, "note": n} for i, p, n in DIAGNOSTICS],
    }
    out = os.path.join(ROOT, "docs", "coverage.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote %s" % out)
    for k, v in reg.items():
        print("  %-14s %d" % (k, len(v)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
