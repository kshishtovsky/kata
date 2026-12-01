# AGENTS.md — working notes for AI agents in this repo

**Audience:** AI agent doing any code work here (and humans who read them).
**Source of truth:** the whole tree; this page is a map, not a spec — the pages it links to carry
the contracts.
**Verified against commit:** `db9eb9f` (2026-12-01).

## 1. What this repo is

C++20 LLM inference engine for consumer hardware. `libkata_core.a` + 17 executables. The only
architecture that executes end-to-end today is **lfm2moe** (`src/model.cpp:2528`); `qwen35` parses
and runs **GPU-only** (`src/model.cpp:2504`, no CPU GDN branch). No external runtime, no Python,
no CMake presets. Full picture: `README.md`, `docs/architecture/overview.md`.

## 2. Commands

```bash
# build (Linux needs the shim: src/pool.cpp:67 uses DWORD_PTR outside #ifdef _WIN32)
printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build build -j"$(nproc)"                      # 16 s on 6 cores, 154 warnings (all -Wunused-parameter)
cmake --build build --target kata_tests               # kata_tests is EXCLUDE_FROM_ALL: build it explicitly

# tests (165 tests, 30 suites; on an AVX2 machine the AVX-512 tests SIGILL)
./build/kata_tests --gtest_filter='-Gemv.Avx512MatchesRef:Gemv.SingleRowAllKernels:Gemv.FourRowsExactGroup:Gemv.KnownDotValue'
ctest --test-dir build -R unit                        # ctest name is "unit"
KATA_TEST_MODEL=/path/to/lfm2moe.gguf ./build/kata_tests   # enables the model-dependent tests (149 pass)

# benches (all CPU-runnable; peak_bench and bench_qk_layout --selftest are AVX-512-only → SIGILL)
./build/bench_gemv --mb 512 --threads 6 --rows 2048 --cols 4096
./build/bench_gemm --threads 6 ; ./build/bench_attn --heads 32 --kv-heads 8 --head-dim 64
bash scripts/bench-matrix.sh <model.gguf> ./build /tmp/matrix.log   # the whole matrix, ~45 min

# run / serve
./build/kata_run <model.gguf> --prompt "hi" --n-ctx 512 --threads 6 --gen 32 --temp 0.8
./build/kata_run <model.gguf> --serve --host 127.0.0.1 --port 8080 --n-ctx 1024

# quality gate (run before keeping any kernel change)
./build/kata_ppl <model.gguf> <tokens.bin> 2048 1024      # expect PPL ≈ 2.19 on LFM2.5-8B-A1B

# coverage
bash scripts/coverage.sh                              # -DKATA_COVERAGE=ON, scripts/coverage.py
python3 scripts/docs_coverage.py                      # docs coverage: exit 1 on gaps
python3 scripts/gen_coverage_registry.py              # regenerate docs/coverage.json
```

Model used for every verification in the docs:
`/home/medovarov/models/gguf/LFM2.5-8B-A1B-Q4_K_M.gguf` (5.16 GB, lfm2moe) — the default of
`tests/test_model.cpp:23` (`KATA_TEST_MODEL` overrides). A token file for the `tools/` binaries is
a raw `uint32` array; there is no `--dump-tokens`, encode it with `Tokenizer::encode`
(`scripts/bench-matrix.sh` shows how).

## 3. Layout

```
include/kata/   public headers (Model, Tokenizer, Sampler, GgufFile, Backend, Config, Placement, Device, Pool)
src/            implementation; model.cpp is the engine (2,967 lines of 9,680 in src/)
src/hip/        HIP backend + kernels (only compiled with -DKATA_HIP=ON)
run/            kata_run.cpp (CLI + server entry)
tools/          kata_ppl, kata_heat, kata_place, peak_bench
bench/          12 microbenchmark harnesses
tests/          17 gtest files
scripts/        coverage.sh, coverage.py, bench-matrix.sh, docs_coverage.py, gen_coverage_registry.py
docs/           the documentation set (see docs/DOC-MAP.md)
docs/experiments/          EXP-NNNN.md + EXPERIMENT_LOG.md + INDEX.md (5-digit namespace)
docs/experiments/perf-wave2/  the perf-agent Windows run: NNN_slug dirs, LOG.md, REPORT.md (3-digit namespace)
docs/adr/       2 ADRs; ADR-0001 is SUPERSEDED before implementation (KV tiled layout was never built)
```

## 4. Invariants — do not break, do not "optimize" away

| # | Invariant | Where |
|---|---|---|
| 1 | Env is read **once** in `resolve_config`; never on a hot path. Known deviations: `KATA_SPEC_TOPK` (`model.cpp:2378`), `KATA_ATTN_SPARSE` (`hip_kernels.hip:5443`) — do not add more. | `include/kata/config.h:11-15` |
| 2 | Placement validation stays loud: never silently downgrade a requested GPU placement. | `src/placement.cpp:51-91` |
| 3 | KV strides are head-major: `stride_pos = head_dim`, `stride_head = n_ctx * head_dim`. A layout change must move all readers/writers at once (ADR-0001's tiled layout was never implemented — do not assume it exists). | `model.cpp:1022-1023`, `include/kata/attn.h:88-99` |
| 4 | RoPE NeoX vs interleaved is not interchangeable, and quality collapses **silently**. LFM2/Qwen = NeoX. | `include/kata/rope.h:9-13`, `model.cpp:988-990` |
| 5 | Per-head QK RMSNorm runs **before** RoPE. | `model.cpp:985-986` |
| 6 | CPU int8 quantizes **V only**; K never int8 on CPU (softmax argmax changes). int8 V is off by default: measured 0.72-0.74× / +0.6 % (AVX2). | `model.cpp:219-229`, `include/kata/attn.h:39-52` |
| 7 | MoE: top-k cap 16; ranking key `prob + exp_probs_b[e]` (bias for ranking only); output weights are unbiased probs / sum, `wsum` clamped to 2⁻¹⁴; no shared expert exists. | `model.cpp:2545,1063,1077-1080` |
| 8 | `mm_batch` caps a batched GEMM at 32 matrices. | `model.cpp:915` |
| 9 | Weights are permanently resident on exactly one device; a hybrid run moves activations, never weights per token. | `tools/kata_place.cpp:3-12` |
| 10 | Layer kind is decided by **tensor presence** (`attn_q` → attention, `ffn_gate_inp` → MoE), never by an interval knob; `n_head_kv` is derived from `attn_k.dims[1]/head_dim`. GGUF metadata keys like `leading_dense_block_count` / the `head_count_kv` array are ignored. | `model.cpp:2577,2579,2560-2568` |
| 11 | CPU forward executes ggml types **12 (q4_K) and 14 (q6_K) only**; widening the gate means adding GEMV+GEMM+dequant+tests, not just removing an `if`. | `model.cpp:71-78,1178-1187` |
| 12 | One `Model` drives one sequence: `prefill_logits` and `verify_drafts` throw on reentry. No thread-safety contract in the public headers. | `model.cpp:2816,2891` |
| 13 | Every SIMD kernel ships with a scalar reference and a parity test (`2e-4f`-class tolerance). Frozen microbenchmark oracles are frozen on purpose: do not "fix" `peak_bench` constants or `bench_qk_layout`'s 2.48× for your machine. | `tests/test_gemv.cpp:65-100`, `tools/peak_bench.cpp:98`, `bench/bench_qk_layout.cpp:201-203`, `CMakeLists.txt:169-170` |
| 14 | `--profile` phase sums must reconcile (`[reconcile]` lines). A new phase is unmeasured work. | `model.cpp` phase timers |
| 15 | Self-describing log contract: `sampling:` / `config:` / `placement:` / `loaded:` lines stay printed and stay informative; `Config::describe()` exists for that. | `run/kata_run.cpp:147-171` |

`src/pool.cpp:67` (DWORD_PTR outside `#ifdef _WIN32`) is a known **defect**, not an invariant: the
fix is a one-line move into the guard, pending owner approval (`docs/DOC-REPORT.md` §3).

## 5. Workflow

- **Experiments live outside `src/`.** New ids: `docs/experiments/EXP-NNNN.md` (5-digit, continue
  after 0088) for measured questions; `experiments/NNN_slug/` (3-digit, continue after 032) for
  spike code. **Never merge the two namespaces** (EXP-0007 and 007 are unrelated experiments).
- Every perf claim records: hardware passport, exact command + flags, reps, the `config:` line, and
  the PPL gate result if a kernel changed. Append to `docs/experiments/INDEX.md`.
- Refuted experiments are **not deleted**; mark status REFUTED/SUPERSEDED in the header and index.
- `src/` changes: one task, built, tested, measured, documented (repo rule).
- Quality gate for anything touching math: `kata_ppl` at n_ctx 2048, delta > 1 % = bug
  (`docs/performance.md` §8). Greedy parity vs llama.cpp is the external gate the record uses
  (EXP-0019, 16/16) — needs llama.cpp, which is not installed here.

## 6. You change X → update docs Y

| Change in code | Update |
|---|---|
| any CLI flag (`run/`, `tools/`, `bench/`) | `docs/cli-reference.md` (+ `docs/usage.md` example) → `python3 scripts/gen_coverage_registry.py && python3 scripts/docs_coverage.py` |
| CMake option / target / build flag | `docs/build.md` (+ `AGENTS.md` §2, `README.md` quickstart if the command changes) |
| `KATA_*` env var | `docs/cli-reference.md` §7 |
| arch dispatch, config keys, tensor requirements | `docs/models.md` §1-3 + `docs/architecture/overview.md` §3 |
| quant type (gguf tables, dequant, GEMV/GEMM, gates) | `docs/models.md` §4 + `docs/memory-layouts.md` §2 + `docs/extending.md` §3 |
| KV / conv / GDN state layout | `docs/memory-layouts.md` §3-6 + `docs/architecture/kv-cache-and-state.md` |
| placement rules, validation, auto policy | `docs/architecture/placement-and-offload.md` + `docs/usage.md` §3-5 + `docs/glossary.md` |
| backend interface, GPU kernels, ISA dispatch | `docs/architecture/cpu-backend.md` / `gpu-backend.md` + `docs/troubleshooting.md` §3 |
| thread pool, pinning, spin/throttle | `docs/architecture/cpu-backend.md` §threads |
| tokenizer, sampler | `docs/architecture/tokenizer.md` / `sampler.md` + `docs/cli-reference.md` |
| public header (`include/kata/*.h`) | `docs/api.md` (+ `docs/extending.md` if the contract changes) |
| test file, harness, filter set | `docs/testing.md` §4 + `AGENTS.md` §2 |
| any perf number | `docs/performance.md` §2-§8 (machine A) **or** `docs/experiments/` (other machines) — never both |
| new error string | `docs/troubleshooting.md` §1 + registry `diagnostics` |

Page headers carry "Source of truth" + "Verified against commit" (the contract above). If you
change a source listed in a header, that page is stale by definition.

## 7. Known defects and traps (so you do not rediscover them)

1. Linux build breaks at `src/pool.cpp:67`; shim documented in `docs/build.md` §5.
2. GPU build fails on gfx90c (no `dot1`); `.hip` files compile with `LANGUAGE CXX`, so
   `--offload-arch` needs `-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc`
   (`docs/troubleshooting.md` §1, `docs/build.md` §6).
3. `Backend` base methods are silent no-ops; `CpuBackend` does not override the
   typed/repack/MoE-prefill/GDN set → silent zero work. The header comment "throws loudly" is false
   (`not_implemented` has 0 call sites). `docs/architecture/overview.md` §10.
4. `backend()` ignores the GPU (`backend.cpp:309-311`).
5. GPU repack (1012/1014) is off unless `KATA_GPU_REPACK` is set — numbers change 12.5-37.5 %.
6. hipBLAS/hipBLASLt paths are `_WIN32`-only: the `m ≥ 32` fast path does not exist on Linux.
7. No ISA gate in tests/`peak_bench`/`bench_qk_layout` → SIGILL on AVX2 machines; use the filter
   in §2 (5th filter entry `SimdExp.Exp512MatchesStdExp` is harmless — that test *is* gated).
8. Unknown CLI flags are silently ignored; `--flag=value` does not parse; 15 flags are missing from
   `--help`; `--kv-type` help omits `int4`; `--serve` ignores all CLI knobs (uses `ServerConfig`,
   `n_ctx` 4096) — `docs/troubleshooting.md` §2.
9. `--kv-int8 0` = **disabled**; an A/B that compares "off" with `--kv-int8 0` compares float
   against float (the EXP-0050 defect). Check `kv_int8_min_kv=` in the `config:` line.
10. `--greedy` + `--spec` silently runs the plain loop (spec is gated on `temp > 0`).
11. Cold start pays mmap page-in: 156 ms/token first run vs 52.8 steady. Repeat runs; report
    steady state.
12. CPU KV is allocated for all layers, not for attention layers only (4× over-suspend on
    LFM2.5-8B: 6 attention layers of 24).
13. `gemm.cpp:51` sets `MR = 16` unconditionally while the comment says AVX2 needs 4 — re-measure
    before trusting either.
14. No golden-token test exists (the record's 56085/17568 ids are prose only,
    `EXPERIMENT_LOG.md:37-38`); the external parity gate is llama.cpp, not installed here.
15. No license file in the repo; model weights carry `lfm1.0`.

## 8. Where to read next

`docs/extending.md` (how to add arch / block / quant / kernel, with checklists) →
`docs/architecture/overview.md` §9 (per-task reading list) →
`docs/experiments/INDEX.md` (what has been tried, with verdicts) →
`docs/DOC-MAP.md` (docs index) → `docs/DOC-REPORT.md` (coverage, doc-vs-code discrepancies,
open questions, UNTESTED list).

Working language of the docs: English (the existing record is English; code comments English).
Machine-readable entity contract: `docs/coverage.json`; experiment index:
`docs/experiments/INDEX.md`. Do not push to a remote without being asked.
