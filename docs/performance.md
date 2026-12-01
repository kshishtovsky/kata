# kata — performance: methodology, results, tuning

**Audience:** user (what to expect), contributor (what to measure), AI agent (reproduce before claiming).
**Source of truth:** `bench/*.cpp` (harnesses), `src/model.cpp:219-229,426,1550,1893` (knobs), `tools/peak_bench.cpp` (peak freeze), `scripts/bench-matrix.sh` (the matrix runner added by this documentation set), `docs/experiments/` (the published record).
**Verified against commit:** `db9eb9f` (2026-12-01).

## 0. Two machines. Read this before quoting any number.

| | **Machine A — this documentation set** | **Machine B — the whole published record** |
|---|---|---|
| CPU | AMD Ryzen 5 5500U, 6C/12T Zen 2, **AVX2 only** (no AVX-512, no VNNI) | AMD Ryzen 9 7950X3D, 16C/32T Zen 4, AVX-512 + VNNI, 3D V-Cache |
| RAM / ceiling | 15 GiB DDR4 (dual-channel, ~51 GB/s theoretical) | DDR5 + 96 MB L3; measured ceilings 68.3 GB/s (achieved in decode) / 78 GB/s |
| GPU | AMD iGPU `gfx90c`, 7 CU — **cannot run kata's kernels** | Radeon RX 7900 XT `gfx1100`, 84 CU, ~764 GB/s |
| OS / toolchain | Linux, GCC 16.2.1, CMake 4.4.5, Ninja, ROCm 7.2.4 | Windows (all of `docs/experiments/perf-wave2/`), plus a Linux/ROCm 10.1 run in `EXP-0074.md` |
| Engine build | `-include DWORD_PTR` shim (`docs/build.md` §5) | native (Windows) |

Consequences, stated plainly:

1. Every published CPU number (EXPERIMENT_LOG, `perf-wave2/REPORT.md`, EXP-00xx) is an AVX-512
   VNNI, 16-core, 68-78 GB/s machine. **None of them is reproducible on machine A.**
2. Every published GPU number is gfx1100. Machine A's GPU build fails (`docs/troubleshooting.md` §1,
   verified) → **all GPU rows in this document are UNTESTED.**
3. `tools/peak_bench.cpp:98` hard-codes 2642 GFLOP/s fp32 and 4975 GMAC/s VNNI (machine B). On
   machine A, `peak_bench` dies with SIGILL (verified, exit 132) and `bench_msweep` prints
   "1.6-1.9 % of VNNI peak" — a meaningless ratio on an AVX2 box. Do not chase it.
4. The frozen oracle of `bench_qk_layout --selftest` (2.48× at nq=64 ±10 %,
   `bench/bench_qk_layout.cpp:201-203`) is AVX-512-only: SIGILL on machine A (verified).

Rules this project enforces (from `docs/experiments/INDEX.md` and `docs/extending.md`): a number
without `config:` / `placement:` / `loaded:` lines and a flag list is not a measurement; experiments
live outside `src/`; microbenchmark oracles are frozen on purpose (`CMakeLists.txt:169-170`).

## 1. Reproduce

```bash
# 1. build (docs/build.md §5: shim is required on Linux)
printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build build

# 2. model (5.16 GB, lfm1.0 license): docs/models.md §6
curl -L -o LFM2.5-8B-A1B-Q4_K_M.gguf \
  https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf

# 3. the matrix (builds the token file with the engine's own tokenizer first)
bash scripts/bench-matrix.sh /path/to/model.gguf ./build /tmp/matrix.log
```

`scripts/bench-matrix.sh` is part of this documentation set; its log is the evidence for §2-§5.
The matrix takes ~45 min on machine A (prefill dominates: 6302 tokens × 9 configs).
Token-file note: `kata_ppl` / `kata_heat` / `kata_place` / `bench_spec` / `bench_batch` take a
binary `uint32` token file; the engine has no `--dump-tokens`, so the matrix encodes it with
`Tokenizer::encode` through a 25-line helper.

Cold-start caveat (measured, §6): the first run after loading the model pays mmap page-in —
156 ms/token vs 52.8 ms/token steady state. Every number below is steady state (second run).

## 2. Decode: threads × context (the headline)

LFM2.5-8B-A1B-Q4_K_M, 6302-token prompt, greedy, 16 generated tokens, steady state, machine A:

| threads | prefill tok/s | decode ms/token | decode tok/s |
|---|---|---|---|
| 1 | 21.1 | 95.10 | 10.51 |
| 6 | 84.8 | 52.15 | **19.17** |
| 12 (SMT) | 85.7 | 53.06 | 18.85 |

- Prefill scales **4.0×** 1→6 threads (GEMM is compute-bound).
- Decode scales **1.8×** 1→6 and **not at all** 6→12: decode is GEMV = bandwidth-bound; SMT
  siblings share the same bus. Set `--threads` = physical cores.
- Short run, small context (`--prompt "The capital of France is" --n-ctx 512 --gen 32`):
  27.91 tok/s (35.82 ms/token) — short context is 35 % faster than the 6.3k-token context, because
  attention reads 6.3k × 24 KiB of KV per token (§4).
- `--n-ctx` < prompt+gen exits 1 with `error: kata: context full` (verified at 512 and 2048 with
  the 6302-token prompt): a long prompt silently "fast" is a bug in your script, not a fast engine.

## 3. Memory: peak RSS

`VmHWM = 5,975,752 KiB = 5.70 GiB` (threads=6, n_ctx=8192, 6302-token prompt; measured by sampling
`/proc/<pid>/status` in a loop). Model file is 5.16 GB, KV at 8192 positions ≈ 768 MiB
(96 KiB/token × 8192 — the 4× over-allocation in `docs/memory-layouts.md` §3). Fits in 15 GiB
without swap; the 24B-A2B model of the published record (14.53 GB) does not fit at all.

## 4. Prefill and context growth

Prompt-length sweep (threads=6, n_ctx=8192, 1 token generated):

| prompt tokens | prefill tok/s | decode tok/s (next token) |
|---|---|---|
| 168 | 103.5 | 28.08 |
| 512 | 106.6 | 26.68 |
| 1024 | 105.1 | 26.65 |
| 2048 | 101.4 | 23.93 |
| 4096 | 93.4 | 21.57 |
| 6302 | 84.8 | 19.17 |

Prefill is flat ~105 tok/s up to ~1k then decays (attention core grows as O(n²) work per chunk:
at 1024 positions the core already costs 1551 ms vs 959 ms for qkv in a 1024-token chunk, verified
`--profile` output). Decode decays with context: 28.1 → 19.2 tok/s from 168 → 6302 positions.

`--ubatch` sweep (2048-token prompt, threads=6): 128 → 96.3, 256 → 96.1, 512 → 101.3,
1024 → 102.1, 2048 → 102.2 tok/s. Plateau at ≥512, ~6 % above 128. Default `min(n_ctx,1024)`
(`model.cpp:426`) is already at the plateau; the GPU path caps a chunk at 512 (`model.cpp:1550`).

int8 V-cache A/B (n_ctx 8192, 6302-token prompt, 16 tokens, 3 reps each, gate `--kv-int8 256`):

| V cache | ms/token (3 reps) | Δ |
|---|---|---|
| fp32 (default) | 52.83 / 52.76 / 52.84 | — |
| int8 | 53.23 / 53.07 / 53.15 | **+0.6 % slower**, consistently |

Machine A is AVX2, so the int8 kernel runs the per-head AVX2 fallback (`src/attn.cpp:560-566`);
machine B measured 0.72-0.74× with the AVX-512 kernel (`model.cpp:224-229`, EXP-0047: 1.5 %
whole-token regression). Both machines agree: **int8 V is a loss in the shipped kernel**; it stays
opt-in for the int4 argument in `model.cpp:226-227`.
Trap (this documentation set hit it): `--kv-int8 0` means **disabled** (`model.cpp:222-229`:
`KATA_KVQ=<n>` enables from n positions, 0 disables). An A/B of "off" vs `--kv-int8 0` compares
float against float — the exact defect EXP-0050 found in the gate. Check `kv_int8_min_kv=` in the
`config:` line of both runs.

## 5. Where the time goes (verified `--profile` output, threads=1, 1024-token chunk)

```
[prefill] chunk 1024 tok in 38963.14 ms = 26.3 tok/s
[phase] emb 3.0 norm 83.2 mix 11224.8 (attn 3194.0 conv 8030.8) res 64.0 ffn 27587.8
[moe] router 285.9 | pack 0.3 | q8gather 566.4 | gemm 15981.8 | silu+q8 578.9 | down 7765.3 | scatter 98.4 ms (buckets 655, pairs 90112)
[attn] qkv 959.2 | prep(norm+rope+kv) 23.1 | core 1551.6 | o_proj 660.0 ms
[conv] in_proj 5872.2 | core 72.3 | out_proj 1860.1 ms
[reconcile] prefill-chunk sum 38962.9 vs total 38963.1 = -0.00% ok
[reconcile] moe-subphases sum 25277.0 vs total 27587.8 = -8.38% ok
```

Shares of a 1024-token chunk, threads=1: **FFN 70.8 %** (of which MoE GEMM 41 % + down 20 %),
mixer 28.8 % (shortconv 20.6 % — `in_proj` alone is 15 % of the chunk — and attention 8.2 %).
The `[reconcile]` lines are the internal consistency check (phase sum vs wall total, −0.00 %);
`moe-subphases` −8.38 % is uninstrumented glue, i.e. the phase split is honest to ±8 %.
For decode on machine A: 1.11 GB of weights touched per token (§7) at 52.15 ms/token = **21.3 GB/s
effective**, ~42 % of the theoretical DDR4-3200 dual-channel 51.2 GB/s. The cold-stream ceiling of
the same box is 15.4 GB/s (`bench_gemv` 512 MB, 6 threads, spread 9.7 %) — warm pages put decode
above it, which is the whole game on a machine whose RAM holds the whole model.

## 6. Kernel-level baselines (machine A, AVX2, re-measured for this document)

| Harness | Result | Reading |
|---|---|---|
| `bench_gemv --rows 2048 --cols 4096 --mb 512 --threads 6` | 15.363 GB/s, 34.95 ms, spread 9.7 %, `workout_of_l3=yes` | cold-weights streaming ceiling ≈ 15.4 GB/s |
| `bench_gemv --rows 64 --cols 4096` | 13.93 GB/s, 0.0109 ms, spread 26.3 % | L3-resident: timing noise dominates, do not tune on it |
| `bench_norm --rows 32 --cols 2048` | scalar 83.95 µs (9.37 GB/s) → vector 16.27 µs (48.33 GB/s), **5.16×**, relerr 1.6e-07 | vector norm is near bandwidth |
| `bench_rope --heads 16 --head-dim 64 --pos 128` | neox 2.44 µs, interleaved 2.86 µs (1.17×/1.15×) | rope is negligible; NeoX vs interleaved is a correctness issue, not speed (`docs/architecture/sampler.md`, `rope.h:9-13`) |
| `bench_attn --heads 32 --kv-heads 8 --head-dim 64` | 128 pos 5.07×; 1024 4.39×; 4096 2.83×; 16384 2.85×; 32768 2.75× vs scalar ref | vector attention gains shrink as KV goes DRAM-bound (128 MiB at 32768) |
| `bench_gemm --threads 6` (q4_K) | m=512: attn_k ×2.21, attn_o ×1.14, dense_up(11776×2048) ×1.90, expert_gate ×1.19; m=128 ×1.24; relerr ≤ 2e-07 | prefill GEMM beats per-row GEMV 1.1-2.2×; wide expert shapes gain least (the MR=16 tile issue, `docs/architecture/overview.md` §10.5) |
| `bench_msweep 6` | 78-93 GMAC/s = 1.6-1.9 % of the frozen 4975 VNNI peak | meaningless on AVX2 (see §0.3); use it on an AVX-512 VNNI box only |
| `peak_bench 1`, `bench_qk_layout --selftest` | **SIGILL, exit 132** | AVX-512-only tools; skip on AVX2 (§0) |

## 7. Bytes per token, and the expert budget

Per token, LFM2.5-8B-A1B (read from the file, `docs/models.md` §2):
fixed 485 MB (embeddings 215 + shortconv projections 128 + dense FFN 58 + attention 63 + norms)
+ 4 experts × 22 MoE layers × 7.14 MB = **628 MB** = **1.11 GB/token**, plus KV
(176 positions × 24 KiB = 4 MB at that point). At 52.15 ms/token → 21.3 GB/s.
The MoE ratio: 628/1113 = **56 % of the bytes per token are the experts the router selected** —
which is why expert residency is the tuning lever, and why a GPU router with experts left on the CPU
is refused by the validator (`EXP-0088`, `src/placement.cpp:75-78`).

`kata_place` prices exactly that (real output, 8 decode steps captured, cpu-gbs achieved 68.3,
gpu-gbs 280 assumed, handoff 28 µs × 24 layers):

| VRAM budget | expert slabs resident | per-token CPU bytes (today / ideal) | predicted tok/s | speedup |
|---|---|---|---|---|
| 0 GB | 0 | 16.4 / 16.4 MB | 58.7 | 1.04× |
| 1 GB | 71 | 15.6 / 8.5 | 107.6 | 1.10× |
| 2 GB | 211 | 14.0 / 6.9 | 129.5 | 1.13× |
| 4 GB | 491 | 10.7 / 3.6 | 184.5 | 1.52× |
| 6 GB | 648 (all) | 8.8 / 1.8 | 199.4 | **2.84×** |
| 8-16 GB | 648 (saturated) | 8.8 / 1.8 | 199.4 | 2.84× |

Readings: the curve is flat above 6 GB because 648 = 22 layers × ~29 hot slabs covers every
selection in the sample; "today" (spread of real routing) is 5.7 GB/s worse than "ideal" (perfect
LRU) at 0 GB — routing skew is a real cost. Predictions use a CPU ceiling of 68.3 GB/s (machine B);
on machine A the same tool prints 15-21 GB/s ceilings, so the absolute tok/s is machine-specific
while the *shape* (knee at 4-6 GB, saturation at full residency) is portable.

## 8. Quality gates (the numbers that license the fast paths)

| Gate | Machine A value (measured 2026-12-01) | Record on machine B |
|---|---|---|
| `kata_ppl` (1024 tokens, sliding window) | **5.3240** @ n_ctx 512; **2.1871** @ n_ctx 2048 (1023 tokens) — the window, not the model, moves PPL: 2.4× | 11.8221 @ 2048 / 18.5469 @ 8192 on LFM2.5-24B-A2B (EXP-0050) |
| greedy parity vs llama.cpp | not measured here (no llama.cpp on this box) — UNTESTED | 16/16 tokens, EXP-0019 |
| int8 V PPL impact | not run (gate is a loss, §4) | 1.5 % whole-token regression, EXP-0047 |
| kernel == scalar reference | every SIMD kernel tested against a scalar ref, 149 passed / 12 skipped with the AVX2 filter (`docs/testing.md` §4) | same suite on AVX-512 |

PPL gate discipline (from `docs/extending.md`): any kernel change runs `kata_ppl` at n_ctx 2048
before the change is kept; a PPL delta > 1 % is a bug, not a rounding artifact.

Routing skew, `kata_heat` on machine A (14784 prefill + 2816 decode selections, 22 layers × 32 experts):

```
hottest 4 experts hold 17.7% of all selections (uniform would be 12.5%)
chi-square vs uniform: prefill 901, decode 167   (df=31, 99.9% point ~105)
top: e0=4.90% e23=4.32% e9=4.31%   coldest: e14=1.77% e4=1.90%
```

Skew is real (chi² ≫ 105 in both phases) → the `--gpu-auto` heatmap ranking
(`src/placement.cpp:157-164`) has signal to rank on; a uniform router would make residency
placement arbitrary.

## 9. HTTP server (CPU, verified)

`kata_run --serve --host 127.0.0.1 --port 18081 --n-ctx 1024 --threads 6`, model as above:

- `GET /health` → `{"status":"ok"}`
- `GET /v1/models` → id = the file basename (`LFM2.5-8B-A1B-Q4_K_M.gguf`), `owned_by: kata`
- `POST /v1/chat/completions` (stream=false, max_tokens=16, temperature=0) → 200,
  `usage: 18 prompt / 16 completion / 34 total`, `finish_reason: length`
- SSE streaming works: `data: {"object":"chat.completion.chunk",...}` deltas, terminating `data: [DONE]`
- The reply body lands in `message.reasoning_content`, `content` is `""`: the LFM2 chat template
  opens a thinking block (`tokenizer.chat_template` has `preserve_thinking`), and 16 tokens were all
  reasoning. Ask for more `max_tokens` to see `content` fill.

Throughput is the engine's (§2) minus the single-request loop: one engine, sequential requests, no
continuous batching (verified non-goal, `docs/glossary.md`).

## 10. Published record (machine B) — kept as history, not as this machine's numbers

Quoted for the record, with hardware, from `docs/experiments/` (full text in each file):

| Claim | Value | Source |
|---|---|---|
| prefill vs llama.cpp | **1.09-1.26× by context** (7950X3D, q4_K, LFM2.5-24B-A2B) | EXP-0052 |
| 16k decode, per-token ms | **79.6 → 37.2** over the optimization wave (−53 %) | EXP-0043 |
| int8 V-cache | **0.72-0.74×**, 1.5 % whole-token regression → reverted | EXP-0047, `model.cpp:224-229` |
| sampler share of a token | **0.44 %** | EXP-0022 |
| greedy parity llama.cpp | 16/16 tokens | EXP-0019 |
| self-speculative `--spec` | net loss (acceptance ≈ 0 on same weights) | `perf-wave2/REPORT.md` (dir 007) |
| GPU full-placement speedup | gfx1100 numbers in `perf-wave2/REPORT.md`; **not portable, UNTESTED here** | REPORT.md |

The integration rule of this documentation set: these stay in `docs/experiments/` verbatim with
their headers, indexed by `docs/experiments/INDEX.md`; `docs/performance.md` (this page) carries
only machine-A measurements plus pointers.

## 11. Tuning guide (machine A, each row a measurement or a code gate)

| Knob | What it does | Measured effect |
|---|---|---|
| `--threads N` | pool size, caller participates | 1→6: decode ×1.8, prefill ×4.0. 6→12: nothing. = physical cores |
| `--ubatch N` | prefill chunk | 128→512: prefill +5.2 %; flat above; default is at the plateau |
| `--kv-int8 N` | int8 V from N positions | +0.6 % cost here (AVX2), 0.72-0.74× on AVX-512 → leave off |
| `--n-ctx` | KV allocation, 96 KiB/token on this model | 8192 → 768 MiB; big contexts are paid in RAM and decode speed (§4) |
| `KATA_MAX_THREADS` | caps `default_threads` (`pool.cpp:195-200`) | use on shared machines |
| `KATA_PROF=1` / `--profile` | phase timers + `[reconcile]` | use for any claim about where time goes (§5) |
| `KATA_SPEC_TOPK`, `KATA_ATTN_SPARSE`, `KATA_GPU_*`, `--gpu-*` | GPU-path levers | **UNTESTED** — machine A cannot build the GPU path |
| `--spin N` (µs) / `KATA_SPIN` | pins the pool spin budget; the CLI value wins, the env applies only when it is 0 (`src/config.cpp:22`), and it reaches the pool through `ThreadPool::set_spin_us` (`src/pool.cpp:38-42` — the comment naming `KATA_SPIN` is historical, the read is in `config.cpp`) | adaptive default: 4× observed gap, cap 20000 µs, floor 8000 µs (`include/kata/throttle.h:15,28`); no measurement here |
| quant choice | q4_K vs q6_K mix is fixed in the checkpoint | bytes/token scale with B/elem (`docs/memory-layouts.md` §2) |

Do not tune on: `bench_gemv` L3-resident rows (26 % spread), `bench_msweep` peak % on AVX2,
single-run cold starts (mmap: 156 vs 52.8 ms/token), or the frozen `peak_bench` constants (§0).

## 12. How to add a measurement here

1. Put the experiment outside `src/` (`experiments/NNN_slug/` or `docs/experiments/EXP-NNNN.md`),
   record the hardware passport, the exact command, reps, and the `config:` line.
2. Run the quality gate for any kernel change (§8).
3. Add a row to `docs/experiments/INDEX.md` and, only if it changes this machine's baseline, to
   §2-§8 of this page. Numbers from machine B belong in `docs/experiments/`, not in §2.
