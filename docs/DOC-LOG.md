# kata — documentation build log

**Audience:** whoever resumes this work (human or agent).
**Source of truth:** this file is a work log, not a spec; the specs are the pages it produced.
**Verified against commit:** starts at `db9eb9f`, branch `docs/full-documentation`. Nothing is
pushed to any remote.

Ruleset in force: `src/`, `include/`, `run/`, `tools/`, `tests/`, `bench/` are read-only (verified
`git diff --stat` over those paths is empty at every checkpoint). Docs language: **English**
(existing record, code comments, and experiments are English; the task statement was Russian —
choice recorded in `docs/DOC-REPORT.md` §3).

## Checkpoint 1 — inventory (Phase A)

- Branch `docs/full-documentation` cut at `db9eb9f`.
- Repo map: 18 `add_executable` targets, 17 bench harnesses, 17 gtest files, 3 CMake options,
  63 CLI flags, 28 `KATA_*` names, 31 ggml type names.
- Doc audit started: `README.md` (stale by ~87 iterations), `docs/adr/0001` (SUPERSEDED, never
  implemented), `docs/adr/0002`, `docs/ROADMAP_NOTES.md`, `docs/superpowers/specs/` (2),
  `docs/experiments/EXPERIMENT_LOG.md` (3,565 lines), 33 `EXP-00{56..88}.md`,
  `DEEP_BOTTLENECK_AND_EXPERIMENTS.md`, `experiments/` (24 spike dirs + LOG + REPORT).
- Entity lists derived by script (flags/options/env/quant) → basis of `docs/coverage.json`.

## Checkpoint 2 — verification by running (Phase B)

- Clean-clone CPU build: **fails** at `src/pool.cpp:67` (`DWORD_PTR` outside `#ifdef _WIN32`);
  documented non-invasive shim `-include /tmp/kata_winshim.h` → full build, 154 warnings (all
  `-Wunused-parameter` from `include/kata/backend.h` no-op bodies).
- GPU build: two code-confirmed blockers (`LANGUAGE CXX` + `--offload-arch` on g++;
  `sdot4` needs `dot1-insts`, WMMA gated gfx1100-1103) vs this machine's `gfx90c`. Both configure
  attempts fail. → all GPU docs are code-derived and labelled **UNTESTED**.
- `kata_run` usage block, `--serve` probes (`/health`, `/v1/models`, 404), qwen35 model run
  (`loaded: …` then `kata: unsupported weight type in prefill: 0`), microbenches, `peak_bench`
  and `bench_qk_layout --selftest` → SIGILL (exit 132) on Zen 2, root-caused to unguarded
  AVX-512 intrinsics in tools/tests.
- Environment recorded: Arch Linux, Ryzen 5 5500U (6C/12T Zen 2, AVX2 only), 15 GiB, gfx90c 7 CU,
  ROCm 7.2.4, GCC 16.2.1, Clang 22.0.0, CMake 4.4.5, Ninja, GTest 118.
- Language decision: English, fixed.

## Checkpoint 3 — reference layer

Wrote `docs/build.md` (toolchain, all CMake options, target map, the Linux defect + shim, HIP
blockers, troubleshooting), `docs/cli-reference.md` (all 63 flags with defaults + file:line, all
28 env vars, server HTTP surface, help-vs-parser diff), `docs/usage.md` (9 scenarios; GPU rows
marked UNTESTED with reason).
Wrote `scripts/docs_coverage.py` (registry verifier).

## Checkpoint 4 — internals, API, experiments (parallel agents)

- 8 architecture subsystem pages + `docs/memory-layouts.md` + `docs/glossary.md` +
  `docs/extending.md` + `docs/api.md` + `docs/testing.md`.
- Agent-reported corrections to my brief, adopted (code wins): `not_implemented` has 0 call sites
  (header comment "throws loudly" is false); conv ring shift lines; int8 V pick is not
  `Avx512Vnni`-gated; hipblas/hipblaslt bodies are `_WIN32`-only; `gpu_backend()` line numbers;
  `test_model.cpp` default path at `:23`; `bench_qk_layout` frozen oracle at `:201-203`;
  `tests/test_model.cpp` has **no** golden-token test (56085/17568 exist only as prose in
  `EXPERIMENT_LOG.md:37-38`); `SimdExp.Exp512MatchesStdExp` **is** ISA-gated (4-test filter
  suffices); per-(layer,expert) evidence is `model.cpp:686` + `placement.h:49-50`, not
  ADR-0002:97-104.
- API example compiled and run against `libkata_core.a`: real output (`arch=lfm2moe …
  pos=7 next=3270 city`), so `docs/api.md` runtime is **TESTED**.
- Experiment history: `git mv experiments → docs/experiments/perf-wave2/` (76 files, 100 % rename
  similarity, binaries kept); 33 `EXP-*.md` got a 2-line metadata header as a **strict prepend**
  (verified `new.endswith(original_bytes)` 33/33); `docs/experiments/INDEX.md` (464 lines) indexes
  all four namespaces + record-integrity defects; `perf-wave2/README.md` added.
  `EXPERIMENT_LOG.md` left byte-identical (md5 match).

## Checkpoint 5 — lfm2moe model run, benchmark matrix, top layer

- Downloaded `LFM2.5-8B-A1B-Q4_K_M.gguf` (5,155,564,768 B) from `LiquidAI/LFM2.5-8B-A1B-GGUF`.
  **The engine runs it on CPU.** Filled `docs/usage.md` §7 with the verbatim run
  (27.91 tok/s, 35.82 ms/token).
- Added `scripts/bench-matrix.sh` + a `Tokenizer::encode` helper for the binary token files the
  `tools/` binaries require. Ran the matrix (33 measurement blocks, log `/tmp/matrix.log`):
  threads×ctx decode matrix, peak RSS 5.70 GiB, prompt-length sweep, ubatch sweep, int8 V A/B,
  `kata_ppl` (5.3240 @ 512 / 2.1871 @ 2048), `kata_heat` (chi² 901/167), `kata_place` budget
  curve, 7 microbenches, server smoke (`/health`, `/v1/models`, non-stream + SSE chat).
- Caught my own measurement trap: `--kv-int8 0` means **disabled** (`model.cpp:222-229`), so the
  first A/B compared float against float — the EXP-0050 defect. Redone with `--kv-int8 256`, 3
  reps: int8 is **+0.6 % slower** on this AVX2 box.
- Cold-start artifact found: first run 156 ms/token vs 52.8 steady (mmap page-in) → documented.
- Wrote `docs/models.md` (both arch contracts read out of real GGUF files with python3; quant
  support matrix; licenses), `docs/performance.md` (two-machine audit + all matrices),
  `docs/troubleshooting.md` (31-message index + 10 silent traps), `docs/architecture/overview.md`,
  `README.md` (rewritten), `AGENTS.md`, `docs/DOC-MAP.md`.
- Coverage registry: `scripts/gen_coverage_registry.py` + regeneration. Two real registry bugs
  found and fixed: (a) 5 env vars are read through the `env_size` helper (`src/config.cpp:10`), so
  a `getenv`-only scan missed `KATA_THREADS/UBATCH/SPIN/DUMP_POS/VRAM_MB/GPU_EXPERTS`;
  (b) I had registered an **invented mode** `--replicas` — no parser contains it (grep verified),
  removed. Final: 197 entities, all mapped, `docs_coverage.py` exit 0.
- **Semantic error of my own, corrected in 4 pages:** `--gpu-experts N` turns residency ON and
  `N = 0` means **all** experts (`placement.h:45-46`, `placement.cpp:184-194`); the `EXP-0088`
  throw fires when the flag is *absent*, not when it is 0.

## Checkpoint 6 — cross-check (Phase D)

- Coverage: 197/197 mapped, exit 0 (after removing the invented `--replicas` mode and closing the
  `KATA_SPIN` env gap; `docs/DOC-MAP.md` §3 page counts recomputed from the registry).
- `git diff --stat -- src include run tools tests bench` → empty at every checkpoint.
- **Quickstart replayed from fresh clones of this branch**, exactly as written in `README.md`:
  `/tmp/kata-qs`, then `/tmp/kata-qs2` (`git clone --branch docs/full-documentation`) →
  configure **0.4 s**, build **15.8 s** (54 targets, `-j6`, 154 warnings), `kata_tests` target
  builds clean; run 1.7 s wall, `generated 32 tokens in 1159.12 ms = 27.61 tok/s` (vs 27.91 in
  the first run — same command, run-to-run noise). The "≈4 min build" estimate in the README's
  first draft is **replaced by the measured 16 s** (no ccache on this box).
- Tests on the clean clone with the documented AVX2 filter: **149 passed, 16 skipped, exit 0**;
  with `KATA_TEST_MODEL` set the model-dependent tests run too. The 16 skips are the HIP-kernel
  parity tests (no HIP build here).
- Link check: 28 pages, **0 broken relative links**; Mermaid blocks parse (flowchart syntax,
  quoted node labels).
- R9 header sweep: all 27 new pages carry audience + source of truth + verified commit (README
  and the perf-wave2 README got a compact header after the first sweep flagged them).
- Number consistency sweep (README / usage / performance / overview / troubleshooting):
  27.91 tok/s ×4, 19.17 tok/s ×3, 105 tok/s ×2, 5.70 GiB ×2, PPL 2.1871 ×2, +0.6 % ×3, 16 s ×3 —
  one value per claim, no contradictions.
- Terminology sweep against `docs/glossary.md`; registry mode notes aligned with the
  `--gpu-experts 0 = all` semantics.
- Final list of UNTESTED/UNVERIFIED items in `docs/DOC-REPORT.md` §4.

## State at the end

- Commits on `docs/full-documentation`: `d2c0e15` (internals + experiments + registry),
  `4769983` (README/AGENTS/performance/overview + registry fixes), plus the report commit.
- Nothing pushed. Working tree clean.
- Open questions for the owner (license, `pool.cpp:67` fix, CPU-GDN intent, gfx90c support, model
  provenance policy, public-API intent) → `docs/DOC-REPORT.md` §3.
