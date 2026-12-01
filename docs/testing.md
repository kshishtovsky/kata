# kata — testing

**Audience:** anyone running the suite, and AI agents that must add a correctness test and prove it runs.
**Source of truth:** `CMakeLists.txt:122-172`, `tests/*.cpp` (17 files), `scripts/coverage.sh`, `scripts/coverage.py`, `bench/*.cpp`. Update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

Machine for every number here: AMD Ryzen 5 5500U (Zen 2, AVX2, **no AVX-512**), 6C/12T, 15 GiB RAM, `gfx90c` (ROCm present, `/dev/kfd` exists), Linux, GCC 16.2.1, CMake 4.4.5, Ninja 1.13.2, system GTest 1.18.0.

## 1. The two facts that break a first run

| Fact | Evidence | Consequence |
|---|---|---|
| `cmake --build build` **fails on Linux** at `std::vector<DWORD_PTR> core_masks;` — the declaration sits outside the `#ifdef _WIN32` in `init_core_masks` | `src/pool.cpp:67-69`; observed: `error: 'DWORD_PTR' was not declared in this scope`, build rc=1 | Needs a one-line shim: `printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h` then `-DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"`. Full build then succeeds: 154 warnings, **all** `-Wunused-parameter`, all from the no-op bodies in `include/kata/backend.h` (observed lines 309-329, 352-354, 373-374, 379-380). |
| `kata_tests` is `EXCLUDE_FROM_ALL` | `CMakeLists.txt:147` | A plain `cmake --build build` does **not** build the tests. You must name the target. |

Working command set (verified, this is what produced every number below):

```sh
printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build build --target kata_tests
```

## 2. Running the tests

`add_test(NAME unit COMMAND kata_tests)` (`CMakeLists.txt:167`) — the CTest test is named **`unit`**, and there is exactly one (`ctest -N` → `Total Tests: 1`).

**165 tests in 30 suites** (counted with `--gtest_list_tests`; 31 lines match `^[A-Za-z]` including gtest's own banner line, 165 indented test names).

### 2.1 The AVX2-machine filter (required on Zen 2)

Running `./build/kata_tests` unfiltered **dies with SIGILL** (exit 132, `Illegal instruction (core dumped)`) inside `Gemv.Avx512MatchesRef` — verified, and `ctest -R unit` reports `1 - unit (ILLEGAL)`, `0% tests passed`.

Cause: four `Gemv` tests call the AVX-512 kernel **directly with no ISA gate in the test** (`tests/test_gemv.cpp:79-84, 86-93, 95-100, 102-123`; the calls are at `:82, 88, 98, 118`). The kernel itself is gated correctly — `gemv_q4_0_q8_0_best()` only returns it on `Isa::Avx512Vnni` (`src/gemv.cpp:242-249`) — so this is a test-side gap, not an engine bug. Compare `SimdExp.Exp512MatchesStdExp`, which *is* gated (`tests/test_attn.cpp:224-225`) and skips cleanly.

Use this filter on an AVX2 machine:

```sh
./build/kata_tests --gtest_filter='-Gemv.Avx512MatchesRef:Gemv.SingleRowAllKernels:Gemv.FourRowsExactGroup:Gemv.KnownDotValue'
```

`Gemv.KnownDotValue` must be filtered because its AVX-512 loop is at `tests/test_gemv.cpp:118`. Adding `:SimdExp.Exp512MatchesStdExp` is harmless (it self-skips) and keeps the filter portable to machines where `cpu_isa()` reports something odd.

Measured with a real `lfm2moe` model present via `KATA_TEST_MODEL`:

| Run | Result |
|---|---|
| unfiltered | exit 132 (SIGILL) at `Gemv.Avx512MatchesRef` |
| filtered, no model | 161 tests from 30 suites ran (995 ms) → **129 passed, 32 skipped** |
| filtered, model present | 161 tests from 30 suites ran (11,642 ms) → **149 passed, 12 skipped** |
| filtered, under ctest | `1/1 Test #1: unit .... Passed 11.71 sec` |

The 12 skips that remain with a model present: 10 `HipKernels.*` (gate `if (!gpu) GTEST_SKIP() << "no GPU backend available"` — the build has no `KATA_HIP`, `tests/test_hip_kernels.cpp:18`), `Attn.PhaseProfilerCoversTheWholeKernel` and `SimdExp.Exp512MatchesStdExp` (both need AVX-512, `tests/test_attn.cpp:279-280, 224-225`).

The extra 20 skips in the no-model run are the whole `Model.*` suite: it `GTEST_SKIP()`s with an explicit message naming the path when `KATA_TEST_MODEL` is unset (`tests/test_model.cpp:45-48`). **Do not read a green suite as model coverage** — the file's own header comment says a silent skip on a machine that *has* a model is the failure mode to avoid (`tests/test_model.cpp:1-9`).

### 2.2 Model-backed tests

Default path is `/home/medovarov/models/gguf/LFM2.5-8B-A1B-Q4_K_M.gguf` (`tests/test_model.cpp:23`), overridable with `KATA_TEST_MODEL=<path.gguf>` (`tests/test_model.cpp:25-28`). One `Model` is loaded once for the whole suite and every test starts from `reset()` (`tests/test_model.cpp:32-41`), because loading ~5 GB per test would dominate the runtime. Full `Model.*` run against a real file: 21/21 passed, 10.6 s.

```sh
KATA_TEST_MODEL=/path/model.gguf GTEST_FILTER='-Gemv.Avx512MatchesRef:Gemv.SingleRowAllKernels:Gemv.FourRowsExactGroup:Gemv.KnownDotValue' ctest -R unit
```

`GTEST_FILTER` is honoured by gtest as an environment variable, so this is how the AVX2 filter reaches `ctest`.

## 3. Suite inventory (what each file guards)

| File | Tests | Suites | Guards |
|---|---|---|---|
| `test_quant.cpp` | 9 | `F16`, `Quant` | f16 round-trip incl. subnormals and round-to-nearest-even; q8 round-trip error bound; q4_0 dequant layout; ref dot vs dequant; scale anchors the extreme weight |
| `test_gemv.cpp` | 19 | `Isa`, `Gemv`, `GemvK`, `GemvK6`, `GemvF32`, `GemvQKV` | ISA detection ↔ kernel selection; ref/AVX2/AVX-512 agreement; tail shapes; **`Gemv.KnownDotValue`** hand-computed dot (`:102-123`); MT driver = ref; q4_K/q6_K ref = dequantised dot; subnormal super-block scales; per-sub-block scales not duplicated; fused QKV = three independent calls |
| `test_gemm.cpp` | 5 | `GemmQ4K`, `GemmQ6K`, `Gemm` | **`MatchesPerRowGemv`** (GEMM == one GEMV per activation row, `:68,88`); batch-of-1 == GEMV; MT == single-threaded; empty dimensions |
| `test_attn.cpp` | 14 | `Attn`, `SimdExp` | vector == ref across shapes; first token == exactly V; equal scores == mean of V; slot disjointness; grouped == plain; extreme scores after clamp; MT split == single-threaded; phase profiler covers the kernel; head-major == position-major; write_kv round-trip; int8 V cache == float cache **and** is actually selected; SIMD exp vs `std::exp` |
| `test_prefill.cpp` | 7 | `Prefill` | prefill == ref across shapes; first row of empty cache == V; **causality — rows do not see the future**; MT == single-threaded; weighted partition balancing + monotonicity; head-major == position-major |
| `test_shortconv.cpp` | 6 | `ShortConv` | definition on a contiguous chunk; history carries across chunks like one long run; chunk shorter than the kernel still uses history; zero-C; reset == identity; step == chunk driver |
| `test_norm.cpp` | 6 | `RmsNorm`, `Backend` | RMS definition; weightless path; unaligned widths; zero row → 0 not NaN; `cpu_backend()` routes norm and both quantised GEMV formats |
| `test_rope.cpp` | 6 | `Rope` | definition in **both** layouts (NeoX + interleaved); vector == ref; pos 0 == identity; pair norms preserved; tables agree with full apply; backend routes |
| `test_sampler.cpp` | 18 | `Sampler` | greedy/argmax; temp ≤ 0 greedy; top-k 1 == greedy; top-k 0 disabled; seeded determinism; nucleus; repeat-penalty lowering, negative-logit push, window, dedup, out-of-range history; empty vocab throws; distribution follows weights; validation rejects null/NaN logits and bad parameters |
| `test_pool.cpp` | 8 | `ThreadPool`, `Throttle`, `Pool` | 1 thread runs inline; every worker runs exactly once; disjoint writes no loss; `default_threads` sane and cap-respecting; throttle defaults leave headroom; pause proportional to work |
| `test_gguf.cpp` | 9 | `Gguf` | metadata + tensor lookup; byte size from type × shape; rejects bad magic, unsupported version, missing file, truncated file; **missing key throws instead of returning 0**; data pointer in range and distinct per tensor; alignment falls back to 32 |
| `test_config.cpp` | 5 | `Config` | auto fields left unset; explicit beats env; every result-changing knob reaches the result; booleans ON only when env says so; `describe()` names the result-changing knobs |
| `test_placement.cpp` | 7 | `Placement` | CPU-only needs no GPU; auto-place falls back to CPU; fits fixed+KV+experts in a budget; explicit fixed/kv; percentage + bitmap; **rejects impossible placements loudly**; 64k/128k/256k windows |
| `test_backend.cpp` | 4 | `DeviceBuffer`, `Backend` | alloc/upload/download/zero + move; cpu `silu_mul`/`vec_add`; `gemv_*_ptrs` == single calls; `gpu_backend()` pointer consistent with the build flags |
| `test_routing.cpp` | 4 | `Routing` | starts disarmed, returns nothing; arm/disarm idempotent; expert count reported before any run; `TokenRouting` layout matches the declared shape |
| `test_prof.cpp` | 7 | `StageCheck` | sum==total ok; 10% short = under; sum>total = over; sub-phase tolerance looser; zero total treated as empty; tolerance symmetric at the boundary |
| `test_hip_kernels.cpp` | 10 | `HipKernels` | GPU kernels vs CPU: rms_norm+rope, silu_mul+vec_add, gemv ptrs, quantize q8_K, shortconv+attn_decode, int4 KV, gemv_f32+moe_weighted_sum, tiled GEMM, repacked GPU blocks, typed dequant/GEMV. All skip when `gpu_backend()` is null. |
| `test_model.cpp` | 21 | `Model` | load dimensions; missing file; finite logits of vocab length; determinism across `reset()`; token/context validation; prefill determinism; **prefill and decode agree**; position advances by token count; `prefill_logits` fills one row per token; truncate no-op / rejects-forward / **replay reproduces the same logits** / outside-chunk fails loudly; perplexity finite + repeatable; heatmap counts every selection once; routing record has one slot per selection |

## 4. The testing convention, in one rule

**Every SIMD kernel has a scalar reference and a test asserting they agree.** `gemv.h:11-13`, `gemm.h:18-27`, `norm.h:8-11`, `rope.h:14-15`, `attn.h:54-55,78`, `prefill.h:14,20` all expose `*_ref` beside the vector path, and the tests compare them.

The tolerance is **relative to the reference magnitude**, not absolute, because a dot product that cancels to ~0 makes a plain relative check meaningless:

```cpp
const float tol = std::fabs(d.ref[i]) * rel + 1e-3f;   // tests/test_gemv.cpp:47
ASSERT_NEAR(got[i], d.ref[i], tol) << "row " << i;      // tests/test_gemv.cpp:48
```

The canonical call is `expect_same(d, got, 2e-4f)` (`tests/test_gemv.cpp:44-50`, used at `:76, 83, 91, 99`). `test_gemm.cpp` normalises by the largest reference value instead (`max_rel_err`, `tests/test_gemm.cpp:57-64`). Golden-value tests exist on top of the reference equality: `Gemv.KnownDotValue` compares against a hand-computed `d_w * d_x` (`tests/test_gemv.cpp:102-123`).

One thing to know before copying that pattern: the golden **token ids** 56085 / 17568 that the experiment journal quotes as "exact numerical match" (`docs/experiments/EXPERIMENT_LOG.md:37-38`) are **not in `tests/`** — `grep -rn '56085\|17568' tests/` returns nothing. A token-level golden test does not exist; the closest is `Model.PrefillAndDecodeAgreeToWithinAGrossTolerance` (`tests/test_model.cpp:143`), which is self-consistency, not a fixed expected token.

## 5. Coverage

```sh
scripts/coverage.sh
```

It configures `build-cov` with `-DKATA_COVERAGE=ON` (which adds `--coverage -O0 -g` to `kata_core` and `kata_tests`, `CMakeLists.txt:66-69,163-165`), builds **`kata_tests` explicitly**, deletes stale `.gcda` files (a comment in `scripts/coverage.sh:7` — stale counters trip checksum errors on recompile), runs the binary, and pipes `gcov` output into `scripts/coverage.py`.

Read the `coverage.py` docstring before trusting any headline number: gcov only emits a `.gcda` for a TU that executed at least one line, so a never-touched file is **absent**, not 0%. The script enumerates `src/` and `include/kata/` itself and charges 0% to files with no `.gcda` (`scripts/coverage.py:1-14`). That is the whole point — `src/model.cpp` was missing from the report for months and the headline figure was **21 points too high**. The number is designed to fall when a file is first executed, not jump.

## 6. Benchmarks

Harnesses that run on this AVX2 box, with real measured output. `bench_norm`, `bench_rope`, `bench_attn`, `bench_gemv`, `bench_gemm` all accept the flags listed; numbers below are medians from this machine.

| Command | Measured |
|---|---|
| `./bench_norm --rows 32 --cols 2048 --iters 50` | scalar 57.13 us (13.77 GB/s) vs vector 11.52 us (68.24 GB/s) = **4.96x**; prints `max\|diff\|/max\|val\| = 1.588e-07` |
| `./bench_rope --heads 16 --head-dim 64 --pos 128` | neox 1.89 us, interleaved 1.96 us scalar / 1.89 us vector = **1.04x** (RoPE is not vectorisation-bound at this shape) |
| `./bench_attn --heads 32 --kv-heads 8 --head-dim 64` | 128 pos: 38.13 vs ref 185.08 us (4.85x); 1024: 783.70 vs 3093.74 (3.95x); 32768: 66666.70 vs 174723.70 (**2.62x**) |
| `./bench_gemm` (no flags; shapes from LFM2.5-24B-A2B) | q4_K `dense_up(11776x2048)` m=512: gemm 80.61 ms vs gemv 180.72 ms = **x2.24**, relerr 2.0e-07; `attn_k(512x2048)` m=512 x1.64–x2.16 across reps |
| `./bench_gemv --rows 64 --cols 4096` | prints a `CSV,` line and the L3-residency classifier `weights_mb=0.14 l3_mb=4.00 workout_of_l3=no`, plus median/p10/p90/spread and `GB_per_s` |

The `CSV,` lines are the machine-readable channel — grep for `^CSV,`. `--threads` in every harness is clamped by `throttle::max_threads()` (`bench/bench_gemv.cpp:105-109`); sustained all-core saturation has hard-reset this machine, and `KATA_DUTY` (default 0.90) idles a slice of each iteration (`include/kata/throttle.h:10,26-44`).

**AVX-512-only, do not run on Zen 2:**

| Harness | Verified behaviour |
|---|---|
| `peak_bench N` | SIGILL, exit 132 — AVX-512 intrinsics with no runtime gate (`tools/peak_bench.cpp:19-32`). Frozen constants `kFrozenFp32 = 2642.0`, `kFrozenVnni = 4975.0` describe a 7950X3D (`:98`); the drift check fires **only for `nt >= 16`** (`:101`), so a small-thread run reports nothing. Every "we are at X% of peak" claim divides by those two constants (`:5-6`). |
| `bench_qk_layout --selftest` | SIGILL, exit 132 — `#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))` (`bench/bench_qk_layout.cpp:36`). Frozen oracle: 5/5 structural checks (`:184`) and **2.48x at nq=64 ±10%** (`:201-203`). |

The frozen-microbenchmark discipline is deliberate: `CMakeLists.txt:169-170` says `bench_qk_layout --selftest` is meant to run in the bench target "because three iterations were lost to un-frozen oracle numbers". Note that **no `make bench` target exists** — there is no `add_custom_target` in `CMakeLists.txt` and no `Makefile` in the repo, and the comment itself says `make bench` on a CMake/Ninja project where that is not a target. Run the harnesses by name.

`bench_batch` and `bench_spec` take a model + `tokens.bin` (`bench/bench_batch.cpp:23`, `bench/bench_spec.cpp:68`). `bench_real_weights`, `bench_k4`, `bench_vs_ggml` `dlopen` a reference library (`--lib`). `bench_hip_*` are not in the C++ build at all — `CMakeLists.txt:113-116` gives the manual `hipcc` line.

## 7. Adding a correctness test — checklist

1. Put it in the file for its subsystem, and add the file to `kata_tests` in `CMakeLists.txt:147-157` if it is new. A test in a file not listed there is never built.
2. Write the **scalar reference first** (or reuse the existing `*_ref`), then assert agreement with the SIMD path using the magnitude-relative tolerance of §4.
3. Add the shapes, not just one: odd row counts and tails (`tests/test_gemv.cpp:73` "odd row count exercises the tail"), `m == 0`/empty dimensions (`tests/test_gemm.cpp:137`), subnormal scales (`tests/test_gemv.cpp:214`).
4. If you add a multi-threaded driver, prove `MT == single-threaded` on a prime-ish row count (`tests/test_gemv.cpp:125-133`, `tests/test_attn.cpp:239`).
5. Gate anything ISA-specific on `kata::cpu_isa()` and `GTEST_SKIP()` — the pattern at `tests/test_attn.cpp:224-225`. The four ungated `Gemv` AVX-512 tests (§2.1) are the counter-example; do not add a fifth.
6. If you need a GPU, gate on `kata::gpu_backend()` + `GTEST_SKIP()` (`tests/test_hip_kernels.cpp:17-18`).
7. If you need a model, use the `REQUIRE_MODEL()` macro and `KATA_TEST_MODEL`, and make the skip message name the path (`tests/test_model.cpp:23-48`).
8. Run the filtered command from §2.1 and confirm your test appears in the run, not in the skip list.

## 8. Not covered

No token-level golden test (§4). No end-to-end test of the OpenAI server (`src/server.cpp` is in `kata_core` and has no test file). `tools/` (`kata_heat`, `kata_place`, `pata_ppl`, `peak_bench`) and `run/kata_run.cpp` have no tests — coverage of `kata_core` is driven entirely by `kata_tests`. The qwen35 CPU path is untested by construction: the CPU loops have no GDN branch, so there is no expected output to assert (see `docs/extending.md`).
