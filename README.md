# kata

LLM inference engine in C++20 for consumer hardware: limited RAM, limited VRAM, AMD CPU + AMD GPU.
No external runtime — no llama.cpp, no ggml, no torch, no Python. Static library `libkata_core.a`
plus 17 executables. MoE-first: the architecture the engine executes end to end is **lfm2moe**
(hybrid gated short-conv + GQA attention, sparse MoE FFN).

**Audience:** user (run a model), contributor, AI agent.
**Source of truth:** `run/kata_run.cpp` (CLI), `CMakeLists.txt` (build), `docs/performance.md`
(every number below) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01). Documentation index: `docs/DOC-MAP.md`.
Coverage contract: `docs/coverage.json` (197 entities) + `scripts/docs_coverage.py`.

## What it does, with numbers

| Capability | Status | Measured / cited |
|---|---|---|
| lfm2moe inference, full CPU | **works** | LFM2.5-8B-A1B-Q4_K_M (5.16 GB): **19.17 tok/s** decode at 6302-token context, **27.91 tok/s** at 512, **105 tok/s** prefill (6 threads, Ryzen 5 5500U, AVX2) — `docs/performance.md` §2 |
| Peak RSS for a 5.16 GB model | **works** | **5.70 GiB** at `--n-ctx 8192` — `docs/performance.md` §3 |
| Perplexity gate | **works** | PPL 2.1871 (1023 tokens, n_ctx 2048) — `docs/performance.md` §8 |
| OpenAI-compatible HTTP server | **works** | `/health`, `/v1/models`, `/v1/chat/completions` + SSE, verified with `curl` — `docs/usage.md` §8 |
| Routing telemetry | **works** | `kata_heat`: chi² 901 vs uniform, hottest 4 experts = 17.7 % of selections — `docs/performance.md` §8 |
| Hybrid CPU/GPU offload, expert placement | **implemented, code-verified; UNTESTED on this machine** | dev GPU here is `gfx90c` (7 CU), which kata's kernels cannot target (`docs/troubleshooting.md` §1). Published GPU numbers are gfx1100 (RX 7900 XT) on Windows — not portable. |
| `qwen35` (GQA + Gated DeltaNet) | **loads; GPU-only execution** | loads (`loaded: n_vocab=248320 n_embd=4096 n_layer=32`) then dies on CPU with `kata: unsupported weight type in prefill: 0` — no CPU GDN path (`src/model.cpp:2433-2439`) |
| `llama`, `gemma`, `mixtral`, `qwen` (bare) | **not implemented** — not in code | `docs/models.md` §1 |

Sampling (temp/top-k/top-p/repeat penalty), prompt-lookup, `--spec`, truncate, heatmap round-trip,
int8 V-cache (off by default: a measured loss), int8/int4 KV on GPU, 12 microbenchmark harnesses,
165 unit tests, coverage tooling: all documented in `docs/cli-reference.md`.

## Quickstart (measured on a 6-core Zen 2: 16 s build, 2 s run; model download ~30 min)

```bash
# 1. dependencies: GCC >= 13 (or Clang), CMake >= 3.25, Ninja, libgtest
git clone <this repo> && cd kata

# 2. build. On Linux the tree does not compile as-is (src/pool.cpp:67 uses the
#    Windows-only type DWORD_PTR outside its #ifdef); this shim fixes it
#    without touching the source. Windows: skip the -DCMAKE_CXX_FLAGS.
printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build build -j"$(nproc)"          # 16 s on 6 cores, 154 warnings (all -Wunused-parameter)

# 3. model: LFM2.5-8B-A1B, Q4_K_M, 5.16 GB, Liquid AI license (lfm1.0)
curl -L -o LFM2.5-8B-A1B-Q4_K_M.gguf \
  https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf

# 4. run (prints ids; 32 tokens in ~1.2 s on a 6-core Zen 2)
./build/kata_run LFM2.5-8B-A1B-Q4_K_M.gguf \
    --prompt "The capital of France is" --n-ctx 512 --threads 6 --seed 137 --gen 32 --temp 0.8

# 5. serve
./build/kata_run LFM2.5-8B-A1B-Q4_K_M.gguf --serve --host 127.0.0.1 --port 8080 --n-ctx 1024
curl -s http://127.0.0.1:8080/v1/models
```

Step 4 prints, verbatim from a real run:

```
config: threads=6 ubatch=auto kv_int8_min_kv=0 prof=off router_log=off
placement: placement=cpu-only
loaded: n_vocab=128000 n_embd=2048 n_layer=24
prefill 6 tok in 167.48 ms = 35.8 tok/s
generated 32 tokens in 1146.38 ms = 35.82 ms/token, 27.91 tok/s
```

Four gotchas that cost newcomers an hour: unknown flags are **silently ignored**; `--flag=value`
does not parse (two-token form only); `--gen 0` (default) prefills and generates nothing;
`--n-ctx` defaults to **64**. All of it in `docs/cli-reference.md` §1.6 and
`docs/troubleshooting.md` §2.

## Documentation map

| I want to… | Read |
|---|---|
| build on my machine, with my toolchain | `docs/build.md` (all CMake options, the Linux defect, ROCm blockers) |
| run a model in a specific mode (CPU / GPU / hybrid / server) | `docs/usage.md` (9 scenarios, each a verified command) |
| know what a flag does | `docs/cli-reference.md` (all 63 flags, 28 env vars, defaults + file:line) |
| pick a model / quant / understand an arch error | `docs/models.md` (support matrix, config keys, licenses) |
| understand the engine internals | `docs/architecture/overview.md` → 8 subsystem pages |
| read byte layouts, KV sizing, B/elem | `docs/memory-layouts.md` |
| measure, tune, reproduce a number | `docs/performance.md` (methodology + matrix + portability audit) |
| add an architecture / quant / kernel | `docs/extending.md` (checklists, invariants) |
| use the C++ API | `docs/api.md` (contracts, ownership, compiled example) |
| run tests and benches | `docs/testing.md` (incl. the AVX2 filter for the SIGILL tests) |
| an error message | `docs/troubleshooting.md` §1 (index of 31 messages) |
| what was tried before, and what it cost | `docs/experiments/INDEX.md` (53 EXP ids + 24 spike dirs + perf report) |
| words and notation used across the docs | `docs/glossary.md` |
| work on this repo as an AI agent | `AGENTS.md` (repo map, commands, invariants, doc-update table) |

## Rules of the project

Every change: one task, built, tested, measured, documented — the log is
`docs/experiments/EXPERIMENT_LOG.md` (+ `docs/experiments/INDEX.md`). A number without its
`config:` / `placement:` / `loaded:` lines and its hardware is not a measurement.

`src/` is the source of truth; the docs state what the code does (`docs/DOC-REPORT.md` §2 lists
where the old docs disagreed with it). Where a claim is not reproducible on a given machine it is
labelled **UNTESTED** with the reason — that list is `docs/DOC-REPORT.md` §4.

## Status and open items

License file: absent from the repo (the *weights* carry `lfm1.0`); target OS support: Linux verified
via the shim, Windows is the record's platform; the one-line Linux build defect at `src/pool.cpp:67`
awaits an owner decision. All open questions: `docs/DOC-REPORT.md` §3.
