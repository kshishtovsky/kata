# kata — troubleshooting

**Audience:** user (hit an error), contributor, AI agent (searchable error index).
**Source of truth:** the `throw` sites listed per row (`src/model.cpp`, `src/gguf.cpp`, `src/sampler.cpp`, `src/placement.cpp`, `src/tokenizer.cpp`, `src/server.cpp`, `run/kata_run.cpp`) plus the CMake GPU block `CMakeLists.txt:44-57`.
**Verified against commit:** `db9eb9f` (2026-12-01). Every "verified" row below was produced by a real run on the machine in `docs/build.md` §1 (Ryzen 5 5500U, 15 GiB, gfx90c, Linux, GCC 16.2.1, ROCm 7.2.4). UNVERIFIED = recorded from code only.

## 1. Error message index

| Message | Where it is thrown | Root cause | Fix |
|---|---|---|---|
| `error: kata: unsupported weight type in prefill: N` | `model.cpp:1178-1187` | the CPU forward executes only q4_K (12) / q6_K (14); the model feeds any other type — in practice F32 (0) from qwen35 GDN tensors, or F32 `ssm_*`/`token_embd` | use a q4_K/q6_K lfm2moe GGUF; **verified** on `Qwythos-9B-Q4_K_M.gguf` (qwen35): loads (`loaded: n_vocab=248320 n_embd=4096 n_layer=32`) then dies on the first prefill. qwen35 is GPU-only (no CPU GDN branch, `model.cpp:2433-2439`) |
| `gguf: unsupported tensor type N` | `gguf.cpp:292-293` (`ggml_type_size` returns 0) | type not in the size table (e.g. TQ1_0 = 34, TQ2_0 = 35) | re-quantize with a supported format; `docs/models.md` §4 |
| `gguf: unsupported version N` | `gguf.cpp:248` | GGUF v0/v1 (only 2 and 3 parse) | re-download a current GGUF |
| `gguf: missing key <k>` | `gguf.cpp` typed accessors | the file is not lfm2moe and not qwen35: any non-qwen35 arch string goes down the lfm2moe branch (`model.cpp:2528`) and asks for `lfm2moe.embedding_length` | there is no llama.cpp/gemma/mixtral support; confirm with `general.architecture` |
| `kata: missing tensor <name>` | `model.cpp:82,88,497,504` | required tensor absent (see `docs/models.md` §2.2/§3 per-layer sets) | the checkpoint's layout does not match what the loader requires |
| `error: kata: context full` | decode step at `pos == n_ctx` | prompt + `--gen` exceeds `--n-ctx` (default **64**) | raise `--n-ctx`; **verified**: `--tokens-file` with 168/6302 tokens at `--n-ctx 512/2048` prints this and exits 1 |
| `kata: no attention layer found` | `model.cpp:2567` | no layer has `attn_q.weight` (all-shortconv checkpoint) | not supported |
| `kata: n_expert_used exceeds supported maximum (16): N` | `model.cpp:2545` | MoE top-k cap | not adjustable |
| `kata: invalid n_expert_used: N` | `model.cpp:2542` | `expert_used_count` ≤ 0 or > `expert_count` | broken GGUF |
| `kata: l_cache must be positive` | `model.cpp:2541` | `lfm2moe.shortconv.l_cache` ≤ 0 | broken GGUF |
| `kata: attn_k dim not divisible by head_dim` | `model.cpp:2565` | `n_head_kv` derivation (`model.cpp:2560-2568`) | broken GGUF |
| `kata: sampler temperature must be a finite number` / `top_p must be in (0, 1]` / `repeat_penalty must be positive` | `sampler.cpp:15,18,21` (`std::invalid_argument`) | `--temp 0` is allowed only through `--greedy`; NaN/inf from a shell | `--temp` must be finite, > 0 for sampling; `--top-p ≤ 1` |
| `kata: sampler logits pointer is null` | `sampler.cpp:47,68` | API misuse: logits buffer invalidated by the next engine call | `docs/api.md` ownership contract |
| `kata: NaN in logits` | `sampler.cpp:80,84` | numerical blow-up (bad quant file, bad RoPE mode) | check the file; `docs/models.md` §4 |
| `kata: prefill_logits is not reentrant` / `kata: verify_drafts is not reentrant` | `model.cpp:2816, 2891` | one `Model` drives one sequence at a time; no thread-safety contract in the headers | one engine instance per sequence (`docs/api.md`) |
| `kata placement: GPU placement requested, but no GPU device is available` | `placement.cpp:56` | `--gpu-*` flag with a CPU-only build (no `KATA_HIP`) | build with `-DKATA_HIP=ON` (see §3) or drop the flag |
| `kata placement: gpu_experts_pct must be in [0, 100]` | `placement.cpp:72` | out-of-range `--gpu-experts-pct` | range check |
| `kata placement: GPU router requires experts on GPU (EXP-0088)` | `placement.cpp:75-78` | `--gpu-router` while expert residency is **off** (`experts != Device::Gpu`). Trap: `--gpu-experts 0` means **all** experts on GPU (`placement.h:45-46`), so it satisfies this rule; the throw fires when the `--gpu-experts`/`--gpu-experts-pct` flag is absent | add `--gpu-experts 0` (all) or `--gpu-experts-pct P`, or drop `--gpu-router` |
| `tokenizer: empty vocab in GGUF` | `tokenizer.cpp:146` | `tokenizer.ggml.tokens` present but length 0 | broken GGUF |
| `kata: invalid --kv-type value: X` | `run/kata_run.cpp:105-112` | value not in `fp32\|fp16\|int8\|int4`; **the message text lists only `int8\|fp16\|fp32`** (`run/kata_run.cpp:110-111`) — `int4` is accepted by the parser | use `int4` when you want it; doc bug in `--help` |
| HTTP `404 {"error":{"message":"Not found"}}` | `server.cpp:658` | any path outside `/health`, `/v1/models`, `/v1/chat/completions` | **verified** with `curl` |
| HTTP `400 {"error":{"message":"Prompt exceeds n_ctx"}}` | `server.cpp:753` | request longer than the server's `n_ctx` | raise `--n-ctx` (the server default is 4096 — `ServerConfig`, overridden by the `--n-ctx` default 64 when going through `kata_run`, see §2.3) |
| HTTP `400 {"error":{"message":"<engine exception>"}}` | `server.cpp:669` | any engine throw during generation (e.g. `context full`, `unsupported weight type`) | the message is the engine's text; **verified**: a chat POST on a qwen35 model printed prefill progress, then the engine throw killed the request (`/tmp/serve.log`) |
| SIGILL, exit 132 | `tests/test_gemv.cpp:82-118`, `tests/test_attn.cpp:202-206`, `tools/peak_bench.cpp:20-32`, `bench/bench_qk_layout.cpp` | AVX-512 intrinsics with **no runtime ISA gate** in tests/tools | run the filtered suite (`docs/testing.md` §4) and skip `peak_bench`/`bench_qk_layout --selftest` on AVX2 machines — **verified** on Zen 2 (5500U) |
| `unrecognized command-line option '--offload-arch=gfx90c'` | `CMakeLists.txt:47-50` | `.hip` files are compiled with `LANGUAGE CXX`, so `--offload-arch` reaches plain g++ | `-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc` — **verified** (configures as Clang 22.0.0) |
| `'__builtin_amdgcn_sdot4' needs target feature dot1-insts` | `src/hip/hip_kernels.hip:45-53` | `sdot4_dev` falls back to `sdot4` for any non-gfx1100-1103 target; gfx90c (Vega iGPU) has no dot1 instruction; WMMA GEMM is also gated to gfx1100-1103 (`hip_kernels.hip:3155-3160`) | GPU build is impossible on gfx90c — **verified**, `build-hip` and `build-hip2` both fail. Needs a gfx1100-1103 target (RX 6000/7000) — UNVERIFIED here (no such GPU) |
| `error: 'DWORD_PTR' was not declared in this scope` (`src/pool.cpp:67`) | `src/pool.cpp:67` | `std::vector<DWORD_PTR> core_masks;` sits **outside** the `#ifdef _WIN32` block (`:69` init, `:92` pin): the Linux build cannot compile | documented workaround: shim header + `-include` (`docs/build.md` §5, verified end-to-end). The real fix is one line in `src/` — owner decision pending, `docs/DOC-REPORT.md` §3 |

## 2. Non-error traps (silent, code-verified)

1. **Unknown flags are silently ignored.** The parser has no `else` branch for unrecognized
   arguments (`run/kata_run.cpp:75-145`) — a typo (`--tempr 0.8`) runs with defaults and no warning.
2. **`--flag=value` does not parse.** Only the two-token form is recognized: `--temp=0.8` consumes
   the token as a positional (filename) argument.
3. **Server ignores all CLI knobs.** `--serve` never reads `ServerConfig` from the command line
   (`src/server.cpp` has no `argc` path); `--temp`, `--top-k`, sampling defaults, and `--n-ctx` are
   not applied — the server uses `ServerConfig::n_ctx = 4096` (`include/kata/server.h:14-21`),
   while `kata_run`'s `--n-ctx` default is 64. Verify the effective value in the banner.
4. **`--greedy` + `--spec` silently runs the plain loop** — the speculative loop is gated on
   `temp > 0` (`run/kata_run.cpp:211,233`).
5. **`backend()` returns the CPU backend unconditionally** (`src/backend.cpp:309-311`) despite the
   header comment "picks the fastest" (`include/kata/backend.h:393`).
6. **`Backend` base methods are empty bodies** (`include/kata/backend.h:348-380`); `CpuBackend` does
   not override the typed/repack/MoE-prefill/GDN ones (`src/backend.cpp:61-292`) → the call does
   nothing, no error (the header comment claims a loud throw — it does not; `not_implemented` at
   `hip_backend.cpp:79-81` has zero call sites).
7. **GPU repack (1012/1014) is off unless `KATA_GPU_REPACK` is set** (`hip_backend.cpp:471-474`); a
   GPU run's numbers change by 12.5 %/37.5 % per element with the env var.
8. **`--gen 0` (default) prefills only** — no token is generated; "it ran fast and printed nothing"
   is expected, not a hang.
9. **The `--help` list is incomplete:** 15 parser flags are absent from it
   (`docs/cli-reference.md` §1.6). Absence from `--help` ≠ absence from the parser.
10. **Peak constants are machine-frozen:** `tools/peak_bench.cpp:98` hard-codes 2642 GFLOP/s fp32 /
    4975 GMAC/s vnni (7950X3D); on another CPU the drift check (`nt ≥ 16`, ±10 %, exit 2) fires by
    construction — that is not a regression.

## 3. AMD / ROCm specifics (Linux)

- **Only gfx1100-1103 are supported by the kernels.** WMMA GEMM is `#if`-gated
  (`hip_kernels.hip:3155-3160`); `sdot4_dev` has `sudot4` for gfx1100-1103 and a `sdot4` device
  fallback (`:45-53`) that needs the `dot1-insts` feature (RDNA2+). gfx90c, gfx908/90a (MI series,
  no `dot1` in that path) and consumer RDNA1 (gfx1030) are outside those gates. **Verified on
  gfx90c: both GPU configure attempts fail.** Other targets: UNVERIFIED (no hardware).
- `KATA_HIP_ARCH` (CMake cache, `CMakeLists.txt:14-34`) selects `--offload-arch`; on Windows the
  ADR record targets gfx1100 (`docs/experiments/perf-wave2/LOG.md`).
- hipBLAS / hipBLASLt init bodies are whole-function `#ifdef _WIN32` (`src/hip/hip_backend.cpp`):
  the `m ≥ 32` BLAS fast path **does not exist on Linux**; `KATA_USE_ROCBLAS`,
  `KATA_USE_HIPBLASLT`, `KATA_ROCBLAS_PATH`, `KATA_HIPBLASLT_PATH` are Windows-only levers
  (`docs/cli-reference.md` §7).
- Consumer-RDMA/Resizable-BAR behaviour of the KV+expert split: nothing in `src/` tunes BAR size —
  claims about it in `docs/experiments/` are Windows-machine observations.

## 4. Performance "problems" that are properties, not bugs

| Symptom | Explanation | Evidence |
|---|---|---|
| 12 threads not faster than 6 | 6C/12T machine; decode is bandwidth-bound | measured: 19.17 (th=6) vs 18.85 tok/s (th=12) at n_ctx 8192, `docs/performance.md` §2 |
| Prefill 21 tok/s at threads=1, 85 at threads=6 | GEMM scales; per-token decode does not | same table |
| int8 V-cache is slower | default off; measured 0.72-0.74x on the AVX-512 machine, K-never-int8 | `model.cpp:219-229`, `docs/experiments/EXP-0047.md` |
| `--spec` acceptance ~0 | self-speculative on the same weights, measured net loss | `docs/experiments/perf-wave2/REPORT.md` §spec (007) |
| `n_gpu_layers`-style knob absent | kata's model is per-(layer,expert) residency, not layer counts | `include/kata/placement.h:41-60`, `docs/adr/0002` |
| Q4_0 model loads then dies | forward gate accepts 12/14 only | §1 row 1 |
| Server prints `n_ctx=4096` when you passed `--n-ctx 8192` | trap 3 | `server.cpp` |

## 5. How to report a kata problem (self-describing log)

Include the four lines `kata_run` prints before any timing (`run/kata_run.cpp:147-171`):
`sampling:`, `config:`, `placement:`, `loaded:` — they encode sampling, threads, ubatch,
`kv_int8_min_kv`, prof, placement, and model geometry. Add the CPU flags (`lscpu`), the exact
command, `exit=` code, and the version (`git rev-parse HEAD`). `Config::describe()`
(`include/kata/config.h:51`) exists precisely so a log line is self-contained; a number without
those lines is not a measurement (the rule the experiment record follows, `docs/experiments/INDEX.md`).
