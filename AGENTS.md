# AGENTS.md — working in `kata`

`kata` is a from-scratch C++20 LLM inference engine for weak hardware (no external
runtime deps) whose *real* output is measurement, not features. Almost every non-obvious
convention in this repo exists because a measurement was once wrong and cost an iteration.
Read this before touching kernels, benchmarks, or the experiment log.

The project rule (`README.md`): **one task, built, tested, measured, documented.** An
unmeasured change is an incomplete change.

---

## 1. Commands

```sh
# CPU build + unit tests (kata_tests is EXCLUDE_FROM_ALL: it is NOT built by a plain build)
cmake -S . -B build -G Ninja
cmake --build build --target kata_tests kata_run bench_gemv
./build/kata_tests                 # 165 tests, ~4 s on a machine without a model or GPU
ctest --test-dir build             # one registered test: `unit` -> kata_tests

# Interactive / server
./build/kata_run <model.gguf> <tok,tok,...> [--n-ctx N] [--gen N] [--greedy N]
./build/kata_run <model.gguf> --serve [--host 127.0.0.1] [--port 8080]

# Quality gate (teacher-forced perplexity over a raw uint32 token file)
./build/kata_ppl <model.gguf> <tokens.bin> [n_ctx] [max_tokens]

# Placement pricing / routing telemetry
./build/kata_place <model.gguf> <tokens.bin> <n_tokens> [--gen N] [--gpu-gbs X]
./build/kata_heat  <model.gguf> <tokens.bin> <n_tokens> [--gen N]

# Frozen oracles — run these before trusting any new GB/s number
./build/peak_bench      # exit code 2 if CPU peaks drift >10% from the frozen values
./build/bench_qk_layout --selftest

# Line coverage of kata's own sources (needs gcov/python3)
./scripts/coverage.sh   # configures build-cov with -DKATA_COVERAGE=ON, deletes stale .gcda first
```

Windows/ROCm specifics that are easy to get wrong:

- Both committed build trees use **MinGW Makefiles**, not Ninja: `build/` is
  `KATA_HIP=OFF` with `C:/ProgramData/mingw64/.../c++.exe`; `build-hip/` is
  `KATA_HIP=ON -DKATA_HIP_ARCH=gfx1100` with `G:/llm/rocm-win/Scripts/amdclang++.exe`.
  **That ROCm path does not exist on this machine**, so a HIP configure currently fails;
  do not "fix" the CPU build by touching HIP.
- HIP GPU kernels and every `bench/hip/*.hip` / `bench/bench_hip_*.cpp` are **not** CMake
  targets (the only mention of `bench_hip_gemv` in `CMakeLists.txt:113` is a comment).
  They are hand-built:
  `hipcc -O3 bench/hip/bench_token_gpu.hip -o /tmp/tokg -I include -L build -lkata_core -lpthread`
  (the same form is in each file's header). `bench/bench_spec2.cpp` is likewise unbuilt.
- `bench_vs_ggml`, `bench_k4`, `bench_real_weights` `dlopen` a local llama.cpp/ggml build
  and take `--lib <path>`; without it they cannot run.
- `bench_gemv --mb 512` inflates the row count so weights outgrow L3 — it forces the
  DRAM-bound regime. It is **not** a VRAM flag (`--vram-mb` on `kata_run` is different),
  and `--allow-full-load` is a documented no-op because the cap is env-driven.
- There is no CI config and no top-level `Makefile`, despite comments saying "CI/make bench".
  The frozen oracles above are how those tools are meant to be run.
- The README status line ("Phase B … iteration 001: q4_0 x q8_0 GEMV") is **stale**.
  HEAD contains the HIP backend, placement, tokenizer, HTTP/SSE server and Qwen3.5 support.

---

## 2. Architecture, and where the interesting coupling lives

Four layers, deliberately separated so a Vulkan backend could replace HIP:

1. **`include/kata/device.h`** — `DeviceBuffer` / `DeviceGraph` are RAII handles over an
   opaque `*Impl`; no vendor types cross this boundary.
2. **`include/kata/backend.h`** — one `Backend` virtual interface = one complete set of
   kernel primitives, expressed as `*Args` structs. `cpu_backend()` is always available and
   is the reference; `gpu_backend()` returns `nullptr` unless compiled **and** a device
   exists; `backend()` picks the fastest once per process. Many GPU-only methods (`gemv_gpu_q4_K_ptrs`,
   `gemm_*_f32`, `moe_prefill_*`, `repack_*`) are non-pure with **empty bodies**, so a kernel the
   GPU backend has not implemented silently does nothing rather than throwing — the parity tests in
   `tests/test_hip_kernels.cpp` are what catch that class.
3. **`include/kata/placement.h` + `src/placement.cpp`** — pure C++, no GPU API, fully unit
   testable. `Placement` → `resolve_placement()` → `PlacementPlan` with exact byte accounting
   against `ModelMemoryProfile` and `DeviceCaps`; impossible placements **throw**.
4. **`src/model.cpp`** (~3 k lines, the largest file) — one `Model::Impl` holding *both* CPU
   scratch vectors and `DeviceBuffer` slabs. `forward()` / `prefill()` / `prefill_gpu()` are
   single control flows that dispatch per stage by the resolved placement; there is no
   `CpuModel`/`GpuModel` and adding one is against ADR 0002.

Non-obvious control/data flow:

- **Decode ≠ prefill, structurally.** Decode is GEMV over one activation row; prefill is a
  chunked GEMM with `ubatch`-sized `[ubatch][width]` buffers reused across chunks. Only the
  last row's logits are returned by `prefill()`; `prefill_logits()` exists only for
  speculative verification and costs `n * n_vocab` floats.
- **KV cache is head-major**: `[layer][kv_head][position][head_dim]`, reached through
  `AttnArgs::stride_pos/stride_head` (0 means the old position-major meaning). The tiled-transposed
  `kt` layout that replaced it was deleted (EXP-0049); `bench/bench_qk_layout.cpp` remains.
- **Three-tier dispatch** for every hot kernel: `foo_ref` (scalar oracle) → `foo_avx2` /
  `foo_avx512` (with `__attribute__((target(...)))`) → `foo_best()` selected at runtime from
  `cpu_isa()`, which hand-parses CPUID leaves (`src/cpu.cpp`) because
  `__builtin_cpu_supports` will not take a computed string.
- **`src/pool.cpp` is not a normal thread pool.** Workers spin-then-park on an atomic
  `generation` (no mutex on the hot path), the *caller* also runs the job, and the spin
  budget self-tunes to 4× the observed gap between fan-outs. `run()` is called thousands of
  times per prefill, so "obvious" rewrites of it have cost real iterations before.
- Threads default to **physical cores** (`hardware_concurrency()/2`) capped by
  `throttle::max_threads()`; on Windows workers are pinned one-per-core via
  `GetLogicalProcessorInformationEx`. Every benchmark must cap load: sustained all-core
  saturation has hard-reset the machine.
- Model support is branched on the GGUF `general.architecture`: `lfm2moe` (attention +
  shortconv layers, 38 MoE + 2 dense) and `qwen35` (Gated DeltaNet + periodic full
  attention, `full_attention_interval`, `nextn_predict_layers` stripped). Tensor names differ
  (`ffn_norm` vs `post_attention_norm`) and `head_dim > 64` silently downgrades
  `gpu_kv_dtype` Int4/Int8 → Fp16 in `src/model.cpp:2525`.

---

## 3. Configuration: the env is a research instrument, not an interface

ADR 0002 (`docs/adr/0002-placement-and-execution-config.md`) is load-bearing: `KATA_*`
variables are read **exactly once, inside `resolve_config` (src/config.cpp)**. Precedence is
explicit argument → env → default. Nothing on a hot path may call `getenv`; a benchmark
log that cannot name its configuration is considered broken (`describe()` exists for this).

Env knobs in use today: `KATA_THREADS KATA_UBATCH KATA_KVQ KATA_SPIN KATA_DUMP KATA_DUMP_POS
KATA_PROF KATA_ROUTER KATA_MAX_THREADS KATA_DUTY KATA_GPU_AUTO KATA_VRAM_MB KATA_GPU_FIXED
KATA_GPU_KV KATA_GPU_EXPERTS KATA_GPU_ROUTER KATA_SPEC_TOPK KATA_PROMPT_LOOKUP KATA_TEST_MODEL
KATA_PPL_GPU KATA_REPLICAS KATA_GPU_REPACK KATA_USE_ROCBLAS KATA_ROCBLAS_PATH
KATA_USE_HIPBLASLT KATA_HIPBLASLT_PATH KATA_ATTN_SPARSE`.

Two of them change *results* (`KATA_UBATCH`, `KATA_KVQ`) and `kata_run` prints a note when
they are set. `hip_backend.cpp` loads `rocblas.dll` / hipBLASLt **at runtime**, falling back
to a hardcoded `G:\llm\bin\rocm\rocblas.dll`; those paths are machine-specific.

---

## 4. Measurement discipline (the thing to imitate)

Rules that recur in the log and ADRs, phrased as they are enforced:

- **Compute the ceiling before writing code.** Expectation stated as a falsifiable magnitude;
  EXP-0056's adopted wording: ceiling on the *smallest real unit the kernel runs on* (one row,
  one tile, one block), not on the whole batch. A number above the hardware ceiling is a bug,
  not a result (this caught 4560 and 11503 GB/s readings).
- **A/B means same binary, both arms, alternating, pinned, median-of-N**, with the baseline
  re-measured via `git stash` + rebuild in the same session. Machine drift is >5% between
  builds, so anything under ~10% at high thread counts is not a result. Unpinned runs vary
  10–30%; pinned 0.1–2.5%.
- **Correctness before speed.** Every format has a scalar `*_ref` oracle in `src/quant.cpp`;
  GPU kernels are verified against the C++ refs before timing, at **1e-5 relative against a
  double-precision reference** (a float-vs-float gate hid a case where the GPU was *closer*
  to truth). Pointer/layout refactors demand bit-identity (`max|diff| 0.0`) — any tolerance
  would hide a wrong slab pointer.
- **Stages must reconcile.** `include/kata/prof.h` (`check_stages`, 5% tolerance) exists because
  four iterations in a row were lost to a denominator that measured something other than its
  name. Print `print_stage_check` in any benchmark that reports a breakdown.
- **Quality gate before any lossy change**: `ΔPPL ≤ 0.5%` at 2048 tokens **and** `≤ 1.0%`
  at 8192 tokens, thresholds set *before* the run, on **≥2 corpora** (EXP-0070), never `--chunks 1`,
  always with a no-override requantise control. `tools/pata_ppl.cpp` → target `kata_ppl` is
  the deterministic "stand" (11.8221 / 18.5469 baselines).
- **Golden points gate behaviour**: `argmax` is ubatch-stable, **logits are not**; the gate is
  argmax plus tolerance, never logit equality. Known points: 5 tok `56085 / 17.78026`;
  522 tok `440`; 16384 tok `17778`; 544 tok `17568` (a near-tie, *not* a usable oracle).
  `kata_run` prints argmax after generation, so prefill comparisons run without `--gen`.
- **Frozen constants are CI-like**: `tools/peak_bench.cpp` exits 2 if the 16-thread peaks
  drift >10% from `fp32 2642 GFLOP/s`, `int8 VNNI 4975 GMAC/s`. `bench_qk_layout --selftest`
  checks three *structural* counters plus a ±10% speed drift bound. Add a counter, not a memo.
- **Rejected work leaves only prose.** Revert with `git checkout <file>`, patch the log, and
  (where a shape was abandoned) leave a comment at the site. A no-op that looks like an
  implementation is worse than an absent one (ADR 0002 rule 5, the deleted `rope()` stub).
- **Corrections are appended, never rewritten** (`## Correction`, `## Addendum`). Projections
  that shrank as each term got measured (8.5x → 6.3x → 5.3x) are recorded so the optimism
  cannot be reintroduced. Do not quote a ratio out of its context.

---

## 5. Where documentation lives, and its traps

| Path | Role |
|---|---|
| `docs/experiments/EXPERIMENT_LOG.md` | index table + full write-ups for EXP-0001…0054 |
| `docs/experiments/EXP-0056.md … EXP-0088.md` | one file per later experiment |
| `docs/experiments/DEEP_BOTTLENECK_AND_EXPERIMENTS.md` | newest planning doc (2026-11-30), roadmap EXP-0089…0102, Tier A/B/C |
| `docs/adr/0001…md` | **SUPERSEDED before implementation** — its 64x traffic claim was an oracle artefact; its golden points and the 1.15x bar remain valid |
| `docs/adr/0002…md` | ACCEPTED; the config/placement rules quoted above |
| `docs/superpowers/specs/` | design specs with an "Iteration N" roadmap (hybrid backend is APPROVED) |
| `docs/ROADMAP_NOTES.md` | unscheduled backlog: shrink bytes without quality loss |
| `experiments/NNN_name/` | **a second, separate track**: standalone harnesses + `.exe` + `results.json`, `experiments/LOG.md` (Phase A/B/C, Wave 1/2) and `experiments/REPORT.md` (Russian prose). `src/` is **read-only** in that track; findings say "Integration: `src/hip/hip_kernels.hip`" without touching it. |

Traps:

- Grep the **whole** log, never just its top table: rows for EXP-0061…0066 sit inside EXP-0024's
  measurement table (~line 1628) and rows for EXP-0070…0088 are at the **end** of the file.
- `EXP-0032` and `EXP-0055` are cited in prose but have no section or file.
- `src/hip/hip_kernels.hip` cites EXP-0089/0090/0092/0094/0095/0097/0104 and commits cite
  EXP-0103/0105: **no write-ups exist**. The code is ahead of the log; trust the code for what
  exists, the log for what was tried and rejected.
- Paths in the docs (`/home/medovarov/models/gguf/...`, `/tmp/*.hip`, `kata-work/`) belong to a
  Linux box mirrored here and do not exist on this checkout. Model paths are Windows now
  (`G:\llm\...`). Heavy artefacts never go in `/tmp`.
- New experiment files follow numbered sections (`1. Problem` … `11. Next Iteration`) plus
  `**Status:**`, `**Date:**`, `## Traps`, `## Conclusion`. Old ones use bolded `**Hypothesis.**`
  paragraphs. Follow the newer shape.

Common vocabulary not defined in code: `frozen` (an enforced constant), `oracle` (the truth
source a measurement is compared against — also "the oracle was wrong" has happened 3 times),
`ceiling`/`floor`, `arm A/B/D/E` (arms differing in exactly one thing), `kt` (deleted transposed-K
API), `qk`/`PV` (score pass / value accumulation), `glue` (gather/SiLU/requantise/scatter/router
work around the GEMMs), `residency` (a slab permanently on one tier — L3 or VRAM), `hot set`
(most-routed experts), `SoA` (structure-of-arrays shortconv, e.g. `conv_soa`), `T-MAC` (10¹²
int8 MACs), `pp`/`tg` (llama.cpp baseline labels), `df` (chi-square degrees of freedom, 63),
`ub`/`ubatch` (prefill chunk size), `stand` (a fixed deterministic reference measurement),
`Pačka N` (commit label for GPU integration waves, in `git log`, not EXP numbers),
`Wave 1/2` and `Tier A/B/C` (GPU research waves / priority tiers).

---

## 6. Settled numbers on this machine (use as denominators, re-derive if hardware changes)

- CPU peaks (`tools/peak_bench.cpp`): fp32 FMA **165 GFLOP/s per core, 2642 @16 threads**;
  int8 VNNI **311 GMAC/s per core, 4975 @16**. A MAC is 2 flops → per-core ceiling
  **80.5 GMAC/s**. State the unit on both sides of any "% of peak".
- DRAM read ceiling **73.5 GB/s at 16 threads** (62.0 at 1; the older "78 GB/s" figure
  came from an L3-resident working set). L3 = **96 MB** and only on CCD0.
- GPU (`gfx1100`, RX 7900 XT): VRAM read **~764 GB/s**, 84 CUs, Infinity Cache **80 MiB**
  (a 67 MB working set reported 815 GB/s = bug), `v_dot4_i32_i8` **12151 GMAC/s** isolated
  vs 3338 for scalar `imad`.
- Interconnect/latency: PCIe **16–24 GB/s**; empty kernel launch **2.77 µs**; graph node
  **2.83 µs** (graph replay bought nothing); `hipDeviceSynchronize` round trip **17.2 µs**;
  pinned D2H+H2D **33.2 µs**; zero-copy+sync **28.5 µs**; 38 per-layer handoffs ≈ **1.12 ms/token**.
- Model (LFM2.5-24B-A2B-Q4_K_M): 14.52 GB, 13.84 GB of it MoE experts, 77.6% Q4_K / 22.3% Q6_K
  (`q4_0` appears in **none** of the shipped models); per token **~1517 MB of weights**, floor
  **~19.6 ms**; one expert slab **5.84 MB**; 40 layers = 10 attention + 30 shortconv, 38 MoE +
  2 dense, 32 q-heads / 8 kv-heads / `head_dim 64`, 64 experts top-4.
- CPU decode today sits at ~93% of the memory ceiling; the CPU lever is nearly exhausted
  and the frontier is placement and KV traffic.

## 7. Dead ends — measured, do not re-propose

CPU: VNNI for `q4_K` GEMV (0.83x, Zen 4 splits 512-bit ops); multi-row GEMV tiling;
grouped-KV decode attention in its first form (EXP-0012 — the *later* grouped kernel is shipped,
different mechanism); score-pass batch beyond N=4; more positions per QK tile; the tiled/`kt`
KV layout (ADR 0001, deleted); int8 V cache (0.68–0.72x, code still present but **off by default**
behind `--kv-int8`/`KATA_KVQ`); int4 V (probe measured a different program); `MADV_HUGEPAGE` on
KV; VNNI for `q6_K` (16 sub-blocks double the epilogue, kept AVX2 `maddubs`); q3_K experts
(+6.2% PPL on down, corpus-dependent −4.5%/+3.1% on gate/up); hot-expert L3 residency (skew is
real, 1.7 GB hot set vs 96 MB L3); prompt-lookup speculation (0.08–0.18 accepted tokens/cycle;
verification is not flat: 8-token blocks cost 115.2 ms/pass, so a block must return >2.1 tokens);
every QK-score micro-lever (register-budget bound, not structure); int8/int4 score pass;
naive `B × forward()` batching (0x; honest CPU ceiling ~1.75x, blocked on per-sequence KV ownership).

GPU: HIP graph replay to kill launch tax (2.83 vs 2.77 µs); per-block zero-copy activation reads
(61 vs 268 GB/s — zero-copy is right only for the small host handoff payload); 2-D launch grids
(60 vs 268 GB/s; keep grids flat 1-D); splitting one MoE layer between CPU and GPU (0.50x —
**hybrid must be residency, not per-layer splitting**); batch amortisation on GPU (2.55x per token
at B=16 but bandwidth collapses while GMAC/s plateaus at 3338–3270, i.e. the CPU's own rate →
"batching is close to pointless there"; `bench/hip/bench_gpu_batch.hip` still unreachable from `Model`).

Unmeasured-but-present flags to distrust: `KATA_GPU_REPACK` (no write-up; the CPU analogue was
rejected as removing nothing), GPU KV fp16/int8/int4 (shipped without a write-up — do **not**
apply EXP-0047's CPU 0.68x verdict to it), `KATA_ATTN_SPARSE`, `KATA_SPEC_TOPK`/`--prompt-lookup`,
`KATA_USE_ROCBLAS`/`KATA_USE_HIPBLASLT`. The bucket-stream GPU benchmarks share one synthetic
activation row across buckets, so real decode will serialise buckets those probes parallelise.

## 8. Front (as of 2026-12-01)

CPU decode is at the memory wall; GPU decode is integrated (`Pačka 1..3`, Split-K attention,
packed Int4 KV, RoPE table, tile-mix FP16 LDS, GPU argmax verify + `--spec`, Qwen3.5 Gated
DeltaNet on GPU, hipBLASLt GEMM). Planned next, from `DEEP_BOTTLENECK_AND_EXPERIMENTS.md`:
EXP-0089 cooperative GPU MoE router, 0090 GQA-grouped `attn_decode` (64–128 blocks per kv head),
0091 graph replay with device-side `pos`/`n_kv`, 0092 fused shortconv+norm+quant, 0093
heatmap-clustered placement, 0094 GPU prefill; then Tier B/C (GPU int4/fp8 KV, `sdot4` prefill
GEMM, two-stage `lm_head`, CPU/GPU overlap, GPU-native aligned quant formats, self-speculative
MoE, persistent mega-kernel, pinned cold-expert streaming). Each is unmeasured until written up.

## 9. Style conventions worth matching

- Comments explain **why**, and cite the experiment or failure that caused them (often a whole
  paragraph with numbers). No "what" comments, no TODO markers in shipped code.
- Wire formats are pinned with `static_assert` on `sizeof`/`offsetof` (`include/kata/types.h`)
  because they must match gguf byte-for-byte; a new format gets one block struct, its asserts,
  a `*_ref`, a SIMD path, and a test.
- SIMD helper and caller must carry the **same** `target(...)` string or GCC refuses to inline
  ("target specific option mismatch") — see `include/kata/simd.h:2`.
- Tests are regression pins written against **historical failures** ("EXP-0050 found it reading
  `a.n_kv` before that field was assigned"), and they name the class of bug they close. Model
  tests `GTEST_SKIP()` with an explicit message when `KATA_TEST_MODEL` is absent; HIP tests skip
  when `gpu_backend()` is null. A silent skip that is counted as coverage is a lie.
- Commit style: conventional commits with scopes (`feat(hip)`, `perf(cpu,hybrid)`,
  `fix(server)`, `docs`) and experiment commits titled `EXP-00NN: <finding, with numbers>`.
  Bodies/subjects must be readable without knowing internal names.
