# kata — experiment index

**Audience:** contributor, AI agent, researcher.
**Source of truth:** `docs/experiments/*`, `docs/experiments/perf-wave2/*`, `docs/adr/*` — append here when you run an experiment.
**Verified against commit:** `db9eb9f` (2026-12-01).

This file is the single entry point for every experiment record in the repo. Nothing
here is a summary that replaces the originals: every number quoted lives in the linked
file, and the originals are complete and unedited (see [Record integrity](#record-integrity)).

Four schemes exist. Read the next section before citing any id.

## Two namespaces, do not merge

`EXP-NNNN` (five digits) and `NNN_slug` (three digits) are **independent numbering
systems for different experiments**. Merging them on the number silently fuses two
unrelated results. The collision is not hypothetical:

| id | file | what it actually is | result |
|---|---|---|---|
| `EXP-0007` | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) line 11 (index), line 487 (body) | q4_K **multi-row tiling + multi-thread driver on the CPU** | PASSED (threads) / REJECTED (tiling): tiling 13.5 vs 26.7 GB/s |
| `007` (`007_speculative_moe`) | **no directory**; recorded in [perf-wave2/LOG.md](perf-wave2/LOG.md) line 29 and [perf-wave2/REPORT.md](perf-wave2/REPORT.md) line 187 | `--spec` **top-2 self-speculative MoE on the GPU** | Опровергнуто (REFUTED): 95.5% accept, 150.39 → 125.91 tok/s |

Both are "experiment 7". One is a CPU GEMM tiling study that was rejected for tiling and
kept for threading; the other is a GPU speculative-decoding study that was rejected for
speed. Quoting "EXP-007" after a merge would describe both at once.

The same collision recurs for the whole overlapping range: `EXP-0011` (decode attention +
KV layout, CPU) vs `011_moe_routing_oracle_locality` (MoE routing trace, GPU);
`EXP-0023` (batched prefill GEMM, CPU) vs `023_attn_conv_wave2` (attention Split-K sweep,
GPU); `EXP-0025` (honest CPU baseline) vs `025_pipeline_spec_lmhead` (`lm_head` shortlist,
GPU); `EXP-0027`/`027` and `EXP-0029`/`029` likewise.

**Rule:** in prose, write `EXP-0007` only for the five-digit scheme and `wave2/007` for the
three-digit scheme. Never write a bare `007`.

Namespaces in this repo:

| namespace | location | ids | shape of a record |
|---|---|---|---|
| A — journal | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | `EXP-0001`..`EXP-0054` | one index table row + one `## EXP-NNNN — title` body, all in one 3565-line file |
| B — standalone files | `docs/experiments/EXP-*.md` | `EXP-0056`..`EXP-0088` (33 files) | one file per experiment, header block + body |
| C — perf-agent wave 1+2 | [perf-wave2/](perf-wave2/) (moved from the repo root `experiments/` on this commit) | `000`..`032` | one directory per experiment: `.cpp` + committed Windows `.exe` + `results.json`, interpreted in `perf-wave2/LOG.md` and `perf-wave2/REPORT.md` |
| D — design notes | [../superpowers/specs/](../superpowers/specs/), [../../.pi-flow/](../../.pi-flow/) | date/slug | dated design doc, no numeric verdict of its own |

## Namespace B — standalone files `docs/experiments/EXP-*.md` (33 files)

Date and hardware are taken from each file's own metadata; where a file records neither,
the cell says so. 19 of the 33 files carry `Date: 2026-11-27`; 14 record no date. Only
EXP-0074 states hardware explicitly. Every perf number in this namespace is 7950X3D /
gfx1100 — see [Hardware context](#hardware-context).

| id | date | status | result (one line) | hardware | link |
|---|---|---|---|---|---|
| EXP-0056 | 2026-11-27 | CONFIRMED (of a failed hypothesis) — FAILED | Blocked QK+PV prefill (flash shape): 0.87x, reverted | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0056.md](./EXP-0056.md) |
| EXP-0057 | 2026-11-27 | CONFIRMED (measurement) / REFUTED (all three optimisations) | The logged "18% of fp32 peak" was a unit error; QK is within 1.6x of the lossless ceiling | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0057.md](./EXP-0057.md) |
| EXP-0058 | 2026-11-27 | CONFIRMED | Parallel activation-tile packing: +12%/+5.6%/+8.7% at m=34/512/1024, prefill 16384 tok 399.1 → 417.3 tok/s | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0058.md](./EXP-0058.md) |
| EXP-0059 | 2026-11-27 | CONFIRMED | One fan-out for the MoE gate+up pair: 1.14–1.18x isolated, prefill 16k +3.6% | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0059.md](./EXP-0059.md) |
| EXP-0060 | 2026-11-27 | CONFIRMED | One 4-way horizontal reduce instead of four serial ones: attention core 1.17x | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0060.md](./EXP-0060.md) |
| EXP-0061 | not recorded | CONFIRMED (diagnosis), no code kept | One `vpbroadcastd` per `vpdpbusd` caps the q4_K VNNI tile at 50% of peak; every attempted fix measured worse | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0061.md](./EXP-0061.md) |
| EXP-0062 | not recorded | REFUTED | The `{1to16}` weight broadcast is not expressible for q4_K; GCC broadcasts src2, not src1 | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0062.md](./EXP-0062.md) |
| EXP-0063 | not recorded | REFUTED | The broadcast is worth 2.0%, not 50%; the weight repack removes nothing (0.7% at m=512) | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0063.md](./EXP-0063.md) |
| EXP-0064 | not recorded | REFUTED | Folding the q4_K min pass into the main loop spills: 49.9% (int) / 53.5% (float) vs 54.6% | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0064.md](./EXP-0064.md) |
| EXP-0065 | not recorded | CONFIRMED | Prefill RoPE rebuilt the same tables 16384 times per layer: prep 61 → 16 ms/layer | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0065.md](./EXP-0065.md) |
| EXP-0066 | not recorded | CONFIRMED (measurement, no code) | Prefill attention is ALU-bound: 1 MB → 64 MB of footprint moves the rate 7%; PV is 60% of the core | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0066.md](./EXP-0066.md) |
| EXP-0067 | not recorded | REFUTED | int8 score pass measured 0.70x at best; the fp32 arm already runs at 82–99% of its peak | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0067.md](./EXP-0067.md) |
| EXP-0068 | not recorded | CONFIRMED | Hold q in registers across the position loop: core 1.15x, prefill 1.04x, logits identical | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0068.md](./EXP-0068.md) |
| EXP-0069 | not recorded | CONFIRMED (measurement) | kata prefill 1.15–1.35x over llama.cpp CPU, decode parity (0.98x); the real DRAM ceiling is 73.5 GB/s, not 78 | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0069.md](./EXP-0069.md) |
| EXP-0070 | 2026-11-27 | REFUTED (as a usable win) | q3_K on MoE gate/up: −4.5% PPL on WikiText-2, +3.1% on source code — corpus-dependent, do not adopt | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0070.md](./EXP-0070.md) |
| EXP-0071 | 2026-11-27 | CONFIRMED (measurement), headline SUPERSEDED by its own correction | Continuous batching: 3.09x at B=16 → corrected in-file to ~1.75x / 55 rows/s (shared-KV contamination, 21.2 GB traffic) | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0071.md](./EXP-0071.md) |
| EXP-0072 | 2026-11-27 | CONFIRMED (correctness) / PARTIAL (throughput) | q4_K GEMV on GPU correct to 1.4e-06; 381 GB/s = 50% of the 764 ceiling; 7.8x decode projected | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0072.md](./EXP-0072.md) |
| EXP-0073 | 2026-11-27 | CONFIRMED, projection SUPERSEDED (8.5x → 6.3x → 5.3x → 7.1x) | q6_K on GPU correct (1.9e-06); 221 tensors / 1517.6 MB in 3.72 ms = 408 GB/s, 16% launch overhead | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0073.md](./EXP-0073.md) |
| EXP-0074 | not recorded | CONFIRMED (traffic floor) / NEEDS_RESEARCH (kernel) | K+V = 336 MB at a 1.14 ms plateau = 590 GB/s (77% of ceiling) vs CPU 9.06 ms | **Ryzen 9 7950X3D, Radeon RX 7900 XT (gfx1100, 21.4 GB), ROCm 10.1** (the only namespace-B file that states hardware; line 7) | [EXP-0074.md](./EXP-0074.md) |
| EXP-0075 | not recorded | CONFIRMED (supersedes the EXP-0073 projection) | Real GPU decode attention at 16k: 1.34 ms at 64 blocks/kv head = 500 GB/s, 6.8x over CPU | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0075.md](./EXP-0075.md) |
| EXP-0076 | not recorded | CONFIRMED (bound) / NEEDS_RESEARCH (implementations) | 284 glue launches/token = 2.75 ms; fused to 40 launches = 0.90 ms; token 5.96 ms → 168 tok/s | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0076.md](./EXP-0076.md) |
| EXP-0077 | not recorded | CONFIRMED | One launch per (format, nb) bucket: 5 launches, 1517.6 MB in 2.241 ms = 677.3 GB/s = 88.6% of ceiling | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0077.md](./EXP-0077.md) |
| EXP-0078 | not recorded | CONFIRMED (tool + curve); its free-running 82 tok/s is SUPERSEDED by EXP-0080 | VRAM budget curve: 0 → 2 GB is 33.3 → 81.8 tok/s (2.5x); 2 → 8 GB adds only 1.6x. GPU modelled at 280 GB/s, explicitly "this machine's 764 is not representative" | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0078.md](./EXP-0078.md) |
| EXP-0079 | 2026-11-27 | CONFIRMED | Model/GGUF suites: model.cpp 1.44% → 86.84%, total 62.06% → 82.82%; fixed a truncate-rollback bug (max\|diff\| 12.4 → 0) | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0079.md](./EXP-0079.md) |
| EXP-0080 | 2026-11-27 | CONFIRMED | Hybrid residency survives the layer dependency: 1–11% at 2–8 GB, 1.7–2.1x at 12 GB+; 8 GB = 116 tok/s | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0080.md](./EXP-0080.md) |
| EXP-0081 | 2026-11-27 | CONFIRMED | One CPU↔GPU handoff: launch+sync 19.7 us, zero-copy 28.5 us, 1.12 ms/token tax over 40 layers | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0081.md](./EXP-0081.md) |
| EXP-0082 | 2026-11-27 | CONFIRMED | No CPU/GPU bandwidth contention; a token's 930 MB expert footprint runs on the GPU in 1.690 ms = 8.40x the CPU. Hybrid = residency, not splitting | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0082.md](./EXP-0082.md) |
| EXP-0083 | 2026-11-27 | CONFIRMED | Whole token's weight stream, all resident: 5 buckets, 1517.6 MB in 3.241 ms = 468.3 GB/s; launch count was the whole story | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0083.md](./EXP-0083.md) |
| EXP-0084 | 2026-11-27 | CONFIRMED (compute ceiling found); its aggregate projection SUPERSEDED by EXP-0085 | Batch amortisation is real but small (2.55x per-token weight time at B=16); GMAC/s plateaus at 3270 = the CPU's VNNI rate | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0084.md](./EXP-0084.md) |
| EXP-0085 | 2026-11-27 | REFUTED (instruction fast, kernel not) | `v_dot4_i32_i8` is 3.6x scalar imad in isolation and buys 1.12x at B=8; B=1 is memory-bound at 727 GB/s | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0085.md](./EXP-0085.md) |
| EXP-0086 | 2026-11-27 | CONFIRMED (pipeline holds at 83.6 tok/s) | MoE pipeline cost accounting: launches 2.4 us × 456, handoff 22.5 us × 38; arithmetic is only 47% | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0086.md](./EXP-0086.md) |
| EXP-0087 | 2026-11-27 | CONFIRMED | Pointer-array launches (456 → 152) + device-side combine: 3.669 → 2.411 ms (1.52x), token 93.4 tok/s | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0087.md](./EXP-0087.md) |
| EXP-0088 | 2026-11-27 | CONFIRMED | The host router's 38 syncs cost 17.2 us × 38 = 0.655 ms; token 10.05 ms = 99.5 tok/s (2.27x) | 7950X3D / gfx1100 (inferred from the run context; not stated in the file) | [EXP-0088.md](./EXP-0088.md) |

## Namespace A — the journal `EXPERIMENT_LOG.md` (EXP-0001..0053)

All 53 entries live inside one 3565-line file: a `| ID | Task | Status | Result |` table in
lines 3–57, then one `## EXP-NNNN — title` body per entry. There is no per-entry file to
link to, so each row gives the line number of the body and of the index row.

| id | task | status | result | link |
|---|---|---|---|---|
| EXP-0001 | q4_0 x q8_0 AVX-512 VNNI GEMV vs ggml | PASSED (compute-bound) / NEEDS_RESEARCH (DRAM) | 1.26x faster L3-resident, 0.88x when DRAM-bound | [body line 58](EXPERIMENT_LOG.md) · index row line 5 |
| EXP-0002 | Multi-threaded GEMV + thread pool | PASSED | 19.20 → 82.77 GB/s (4.31x) at 32 threads; 90.84% coverage | [body line 108](EXPERIMENT_LOG.md) · index row line 6 |
| EXP-0003 | Real weights from the shipped models | PASSED | quantiser byte-identical to ggml; 1.11x L3, 0.88x DRAM at 1 thread | [body line 163](EXPERIMENT_LOG.md) · index row line 7 |
| EXP-0004 | Load guard for benchmarks | PASSED | `KATA_MAX_THREADS` + duty cycle; noise 10–30% → 0.2% | [body line 241](EXPERIMENT_LOG.md) · index row line 8 |
| EXP-0005 | Where single-thread GEMV time goes | PASSED | instruction-throughput bound, not latency; 4-row interleave is a loss in the DRAM regime | [body line 310](EXPERIMENT_LOG.md) · index row line 9 |
| EXP-0006 | q4_K GEMV on real model weights (CPU-first format pivot) | PASSED | 1.006x ggml at 26.95 GB/s DRAM-bound; AVX-512 path 0.83x, rejected | [body line 395](EXPERIMENT_LOG.md) · index row line 10 |
| EXP-0007 | q4_K multi-row tiling + multi-thread driver | PASSED (threads) / REJECTED (tiling) | tiling 13.5 vs 26.7 GB/s; 1–2 threads 1.05–1.08x, 4 threads 0.99x (DRAM saturated) | [body line 487](EXPERIMENT_LOG.md) · index row line 11 |
| EXP-0008 | q6_K GEMV (22.3% of the shipped models) | PASSED | 1.03x ggml at 35.92 GB/s; caught a two-sub-block-per-maddubs scale bug | [body line 546](EXPERIMENT_LOG.md) · index row line 12 |
| EXP-0009 | RMSNorm + backend boundary | PASSED | 5.5–6.3x over scalar, 97–112 GB/s; coverage tool under-reported by 19pp | [body line 611](EXPERIMENT_LOG.md) · index row line 13 |
| EXP-0010 | RoPE | PASSED | 1.05–1.15x over scalar after caching the frequency table; both layouts supported | [body line 682](EXPERIMENT_LOG.md) · index row line 14 |
| EXP-0011 | Decode attention + KV layout | PASSED | 2.2–2.9x over scalar; 17.5 ms at 32k context becomes dominant | [body line 750](EXPERIMENT_LOG.md) · index row line 15 |
| EXP-0012 | Grouped-KV decode attention | FAILED | All 4 variants slower at 32k (24.2 vs 17.5 ms); reverted | [body line 825](EXPERIMENT_LOG.md) · index row line 16 |
| EXP-0013 | Register accumulators + vectorised exp | PASSED | 32k decode 17.5 → 11.7 ms (1.50x); gain over scalar 2.84x → 4.16x | [body line 894](EXPERIMENT_LOG.md) · index row line 17 |
| EXP-0014 | Batched score pass (4 positions/iter) | PASSED | 16k 4206 → 3863 us (1.09x); 32k flat; N=8/16/32 all worse | [body line 972](EXPERIMENT_LOG.md) · index row line 18 |
| EXP-0015 | Grouped decode (one kv walk per GQA group) | PASSED | 32k 13.3 → 8.0 ms (1.66x); 16k 3.81 → 2.05 ms (1.86x) | [body line 1013](EXPERIMENT_LOG.md) · index row line 19 |
| EXP-0016 | Tiled score pass (8x8 transpose) | PASSED | 32k 8.0 → 7.2 ms (1.11x); 16k 2.05 → 1.78 ms (1.15x) | [body line 1078](EXPERIMENT_LOG.md) · index row line 20 |
| EXP-0017 | More positions per score tile (MLP) | FAILED | NP=2 7.17 ms, NP=3 9.15, NP=4 8.13 ms at 32k — reverted | [body line 1132](EXPERIMENT_LOG.md) · index row line 21 |
| EXP-0018 | Transposed K cache for the score pass | PASSED | 32k 8478 → 6199 us (1.37x); 16k 1.17x; 4k 1.14x | [body line 1171](EXPERIMENT_LOG.md) · index row line 22 |
| EXP-0019 | Real forward pass: LFM2.5-24B-A2B end to end | PASSED | 16/16 greedy tokens identical to llama.cpp; 35–36 tok/s vs 30.5 | [body line 1242](EXPERIMENT_LOG.md) · index row line 23 |
| EXP-0020 | Where the per-token time goes | PASSED | 76% in the two GEMV kernels; 503 mm calls/token, dispatch-bound | [body line 1327](EXPERIMENT_LOG.md) · index row line 24 |
| EXP-0021 | Batched expert GEMV (one pool wake per layer) | PASSED | 1.40x at 8 threads, 1.72x at 16; 32.7 → 26.4–28.8 ms/token | [body line 1389](EXPERIMENT_LOG.md) · index row line 25 |
| EXP-0022 | Sampler (top_k/top_p/temp/repeat penalty/eos) | PASSED | 0.44% of a token; generation stops at EOG in 3/3 seeds | [body line 1452](EXPERIMENT_LOG.md) · index row line 26 |
| EXP-0023 | Batched prefill GEMM, phase A | PASSED | 1.7–7.1x over per-row GEMV, relerr 1e-7; prefill wired end to end | [body line 1518](EXPERIMENT_LOG.md) · index row line 27 |
| EXP-0024 | AVX-512 VNNI microkernel for prefill GEMM | PASSED | 160.7 vs 57.5 GMAC/s (2.79x); prefill 113 → 145.7 tok/s | [body line 1588](EXPERIMENT_LOG.md) · index row line 28 |
| EXP-0025 | Load-guard pool fix + honest CPU baseline | PASSED | spin 15.8% → 5.3%; llama.cpp CPU prefill is 441 tok/s, not 4540 | [body line 1648](EXPERIMENT_LOG.md) · index row line 29 |
| EXP-0026 | VNNI microkernel for q6_K | FAILED | prefill 145.0 → 87.8 tok/s (0.61x); 16 sub-block epilogues vs q4_K's 8 | [body line 1681](EXPERIMENT_LOG.md) · index row line 30 |
| EXP-0027 | Parallel prefill attention + parallel expert glue | PASSED | prefill 146.4 → 231.9 tok/s (1.58x); attention 654 → 196 ms, MoE glue 1032 → 450 ms | [body line 1731](EXPERIMENT_LOG.md) · index row line 31 |
| EXP-0028 | Grouped prefill attention (4 query heads share one kv head) | PASSED | 25070 tok 108.7 → 137.0 tok/s (1.26x); argmax unchanged vs llama.cpp batched | [body line 1796](EXPERIMENT_LOG.md) · index row line 32 |
| EXP-0029 | VNNI microkernel for q6_K, bias folded into the scale multiply | PASSED | 651 → 1415 GMAC/s (2.2x); prefill 260 → 268 tok/s | [body line 1832](EXPERIMENT_LOG.md) · index row line 33 |
| EXP-0030 | Spin-then-park thread pool (the CPU load "wave") | PASSED | prefill 268 → 330 tok/s; 25070 tok 138.6 → 154.7; decode 36.1 → 41.6 tok/s | [body line 1873](EXPERIMENT_LOG.md) · index row line 34 |
| EXP-0031 | Reuse MoE scratch across layers; ring-buffer shortconv | PASSED | prefill 330 → 354–370 tok/s; shortconv 331 → 364 tok/s alone; OOB at m<l_cache fixed | [body line 1906](EXPERIMENT_LOG.md) · index row line 35 |
| EXP-0032 | **not recorded** — the id appears only in prose | — | gap: the only citation in the corpus is inside the EXP-0051 body, [EXPERIMENT_LOG.md line 3222](EXPERIMENT_LOG.md) ("…see EXP-0032/0049") | no file, no index row, no body |
| EXP-0033 | Multithreaded prefill quantisation (`q8_rows_mt`); decode scratch reuse | PASSED (prefill) / NEUTRAL (decode) | 544 tok 354–370 → 445.3–467.6 tok/s (parity with llama.cpp 465.23); decode 41.55–42.31 vs 45.78 | [body line 2012](EXPERIMENT_LOG.md) · index row line 36 |
| EXP-0034 | Vectorised router GEMV (`gemv_f32_avx2`) and shortconv decode step | PASSED | decode 24.1 → 22.8 ms/token (41.5 → 42.9 tok/s); router GEMV 1.36 → 0.16 ms (8.3x) | [body line 2090](EXPERIMENT_LOG.md) · index row line 37 |
| EXP-0035 | Fused attention QKV (`gemv_qkv_mt`), vectorised MoE down accumulation, lock-free ThreadPool | PASSED | decode 22.8 → 23.13 ms/tok (42.9 → 43.24 tok/s); 20 pool dispatches removed | [body line 2159](EXPERIMENT_LOG.md) · index row line 38 |
| EXP-0036 | Weighted thread partitioning for causal prefill attention | PASSED | attention 5.39 → 2.86 ms (1.88x); imbalance 30x → <1.15x; bitwise exact logits | [body line 2230](EXPERIMENT_LOG.md) · index row line 39 |
| EXP-0037 | Optimized group4 attention, decoupled AVX-512 dispatch, expanded head_dim | PASSED | 2048-tok prefill 450.6 → 522.4 tok/s (1.16x); attn 710 → 489 ms; coverage 80.02% → 81.61% | [body line 2301](EXPERIMENT_LOG.md) · index row line 40 |
| EXP-0038 | Tiled attention exploration, AVX2 2-head tiling, group4 prefetch, AVX-512 register bounds | PASSED | AVX2 2-head tiling 8.4% faster; group4 prefetch 5% long-context; B=1/G=4 register sweet spot | [body line 2369](EXPERIMENT_LOG.md) · index row line 41 |
| EXP-0039 | Sampler optimization: zero-alloc min-heap top-k, streaming top-p, greedy repeat penalty | PASSED | top-k latency 10.37 → 0.24 ms (43.8x); greedy 325 → 56 us (5.8x); 91/91 tests | [body line 2445](EXPERIMENT_LOG.md) · index row line 42 |
| EXP-0040 | MoE scratch reduction (−220 MB), counting buckets, parallel embed_rows | PASSED | 2048-tok prefill 521.2 → 535.8 tok/s; freed >220 MB; `std::sort` → linear buckets | [body line 2515](EXPERIMENT_LOG.md) · index row line 43 |
| EXP-0041 | Vectorised AVX-512/AVX2 SiLU in SwiGLU with 1.45 ULP Cody-Waite exp | PASSED | `silu_mul` 4.52 → 0.22 ms (20.5x); 2048-tok prefill 535.8 → 545.4 tok/s | [body line 2590](EXPERIMENT_LOG.md) · index row line 44 |
| EXP-0042 | Vectorised exp in the prefill group4 attention fast path | PASSED | 25070-tok prefill 202.5–206.1 → 234.2–239.6 tok/s (1.16x); attn chunk 7747 → 5615 ms | [body line 2662](EXPERIMENT_LOG.md) · index row line 45 |
| EXP-0043 | Parallel decode attention by kv head | PASSED | 16k decode 79.6 → 37.2 ms/token (12.6 → 26.9 tok/s, 2.14x); 8k 51.2 → 29.6 | [body line 2766](EXPERIMENT_LOG.md) · index row line 46 |
| EXP-0044 | Phase profiler measured inside the real grouped kernel | PASSED | corrected 8k split: FFN 49%, attention core 24%, shortconv 14%, lm_head 10% | [body line 2822](EXPERIMENT_LOG.md) · index row line 47 |
| EXP-0045 | Head-major KV cache `[kv_head][position][head_dim]` | PASSED | KV walk 45.0 → 73.3 GB/s at 8k (1.63x); decode 8k 26.9 → 37.2 tok/s; layouts bit-exact | [body line 2869](EXPERIMENT_LOG.md) · index row line 48 |
| EXP-0046 | Prompt-lookup draft acceptance for speculative decoding | FAILED | 0.08–0.13 tok/cycle on code, 0.10–0.18 on dialogue; best case 1.49x, typical 0.30–0.80x | [body line 2936](EXPERIMENT_LOG.md) · index row line 49 |
| EXP-0047 | int8 V cache with per-block fp16 scales | FAILED | 0.68–0.70x at every depth 512..131072; f32 v already runs 75.5 of 78 GB/s | [body line 3006](EXPERIMENT_LOG.md) · index row line 50 |
| EXP-0048 | int4 V cache prototype, and why the prototype disagreed with the engine | NEEDS_RESEARCH | prototype claims i4 1.5–1.6x, but it overstated int8 (1.6x vs the shipped 0.72x) — only an engine A/B decides | [body line 3050](EXPERIMENT_LOG.md) · index row line 51 |
| EXP-0049 | int8 V shipped ON by default at a 1.5% loss; dead-code removal | PASSED | int8 V now off by default (`KATA_KVQ` opts in); MADV_HUGEPAGE 1.6% WORSE, dropped; 183 dead lines deleted | [body line 3089](EXPERIMENT_LOG.md) · index row line 52 |
| EXP-0050 | Perplexity stand (teacher-forced NLL) | PASSED | baseline PPL 11.8221 (2048 tok) / 18.5469 (8192); int8 V 11.6715 / 18.2293 — no quality loss | [body line 3130](EXPERIMENT_LOG.md) · index row line 53 |
| EXP-0051 | MoE experts to q3_K: per-tensor quality probe | FAILED (down) / NEEDS_RESEARCH (gate+up) | `ffn_down_exps` → q3_K: **+6.20% PPL**, all 24 chunks worse; `gate/up` → q3_K: **−5.24%** (sign contradicts bit count) | [body line 3207](EXPERIMENT_LOG.md) · index row line 54 |
| EXP-0052 | Prefill: is there really a gap to llama.cpp? (length sweep) | PASSED | kata is FASTER at every length (512 1.09x … 32768 1.03x); the assumed gap does not exist; TTFT still 114 s at 32k | [body line 3315](EXPERIMENT_LOG.md) · index row line 56 |
| EXP-0053 | Expert routing heat, measured in-engine | PASSED (measurement) / REJECTED (residency) | hottest 8 of 64 experts hold 20.4% prefill / 19.6% decode vs 12.5% uniform, chi-square 19841 (df 63) | [body line 3377](EXPERIMENT_LOG.md) · index row line 57 |
| EXP-0054 | Two diagnostics: MoE GEMM vs m, and the 32k attention decomposition | PASSED (measurement) | freezes the machine peak (`tools/peak_bench.cpp`) and rebases every percentage in the journal; the "26% prefill deficit" and "453 vs 443" were length/run artefacts | [body line 3448](EXPERIMENT_LOG.md) · **no index row** (see integrity) |

## Namespace C — `docs/experiments/perf-wave2/NNN_slug/`

The tree was a Windows perf-agent run rooted at `E:\pet\kata`; it was moved here from the
repo root `experiments/` with `git mv` on this commit, so every file — including the
committed `.exe` binaries — carries its history. See
[perf-wave2/README.md](perf-wave2/README.md) for the page describing it.

Numbering runs `000..032` (33 slots). 24 directories are present; 9 ids are missing from
disk. Of those 9, **7 (`018`, `021`, `022`, `024`, `026`, `028`, `030`) are recorded only
in prose** — a hypothesis line in `perf-wave2/LOG.md`'s assumption list; `007` is also
prose-only but carries a complete numeric refutation, and **`008` is recorded nowhere at
all**. Conversely, one directory that is present — `010_harness` — is never mentioned by
number in the prose.

| dir | topic (from the source file / results.json) | results.json | committed .exe | where the interpretation lives |
|---|---|---|---|---|
| 000_baseline | Hardware/model passport + prefill/decode baselines for `gpu_full`, `hybrid_8gb/4gb`, `cpu_full_16t` | yes | yes (1,150,464 B) | LOG.md:12–21; REPORT.md:9 (section 1) |
| 001_gpu_attribution | GPU decode attribution: host-device boundary, 560-node graph tax vs cold 1.6 GB streaming | no | yes (514,560 + 548,864 B) | LOG.md:19; REPORT.md:9, 17 (section 1) |
| 002_gpu_gemv_q4k_sdot4 | `q4_K` GEMV `ilp4` 8-threads/row, `q6_K` `lm_head`; `bench_gemv_opt2` (uint4 hdr) refuted | yes | yes (587,776 + 528,896 B) | LOG.md:24; REPORT.md:41 (card 1), 186 (refutation) |
| 003_gpu_norm_router_fusion | Fusions: `add_rms_norm_q8_K_wave32`, `qk_norm+rope`, `shortconv+q8_K`, GPU `argmax` | yes | yes (553,984 B) | LOG.md:25; REPORT.md:52, 109, 120, 142 (cards 2, 7, 8, 10) |
| 004_gpu_attn_decode_prefill | Attention decode Split-K (FP32/FP16 KV) and `prefill_opt8` 8-tok/block `float4` | yes | yes (551,936 B) | LOG.md:26; REPORT.md:76, 87 (cards 4, 5) |
| 005_hybrid_placement_overlap | Heatmap-guided `expert_bitmap` residency at 4 GiB / 8 GiB VRAM | yes | yes (1,099,776 B) | LOG.md:27; REPORT.md:63 (card 3) |
| 006_cpu_decode_prefill | CPU affinity pinning (`0x55555555`, no SMT), ThreadPool spin sweep, `shortconv` SoA | yes | yes (1,089,536 + 81,408 B) | LOG.md:28; REPORT.md:98, 131 (cards 6, 9), 188 (32T refutation) |
| 007_speculative_moe | **directory absent.** `--spec` top-2 self-speculative MoE on the GPU | — | — | LOG.md:29 (Phase C/D/E), 39, 43; REPORT.md:187 (refuted: 150.39 → 125.91 tok/s) |
| 008 | **directory absent, and no record of this id anywhere in the corpus** | — | — | none found (grep of LOG.md and REPORT.md for `008` returns nothing) |
| 009_stacked_gpu_e2e | Wave 1 stacked 40-layer GPU decode: `ctx=128` 6.109 → 5.238 ms, `ctx=8191` 7.481 → 5.951 ms | yes | yes (566,784 B) | LOG.md:30; REPORT.md:153 (section 4) |
| 010_harness | Shared Wave 2 micro-harness only (`harness.h`: median/p95/mean/std, HIP event timing, JSON writer) | no | no | **no record of `010` in LOG.md/REPORT.md**; it is a dependency of 011–031 |
| 011_moe_routing_oracle_locality | MoE routing trace: 32.45% temporal overlap, Static-Hot/LRU/LFU/Belady cache sweep, batch reuse | yes | yes (1,094,656 B) | LOG.md:82; REPORT.md:226 (card 11) |
| 012_moe_predictor_prefetch | `moe_topk_wave64` 3.66x; next-layer expert predictor `top-(4+m)` | yes | yes (1,129,472 B) | LOG.md:83; REPORT.md:233 (card 12) |
| 013_moe_layout_and_quant_reuse | Interleaved `[row][expert][nb]` layout 622.2 vs 510.8 GB/s; quantize-once reuse | yes | yes (523,776 B) | LOG.md:84; REPORT.md:240 (card 13) |
| 014_moe_pipeline_compression_svd | CPU+GPU overlap 1.33x (kept); cold LZ/RLE compression 0.52x (refuted); SVD rank-64 delta | yes | yes (562,688 B) | LOG.md:85; REPORT.md:247 (card 14) |
| 015_gpu_splitk_and_bounds | Split-K=2 on `2048x2048`, `__launch_bounds__` occupancy, non-temporal loads (refuted) | yes | yes (65,536 B) | LOG.md:88; REPORT.md:254 (card 15) |
| 016_gpu_persistent_and_waves | Persistent megakernel vs HIP Graph (408.8 vs 571.8 GB/s) | yes | yes (39,424 B) | LOG.md:89; REPORT.md:261 (card 16, refuted) |
| 017_gpu_pcie_zerocopy_sdma | PCIe zero-copy mapped vs pinned vs pageable; 2-stream SDMA overlap | yes | yes (38,912 B) | LOG.md:90; REPORT.md:267 (card 17) |
| 018 | **directory absent.** Pinned zero-copy host read by the GPU kernel vs SDMA async copy | — | — | prose only: LOG.md:56 (assumption A9), 74 |
| 019_cpu_nt_prefetch_l2tile | CPU prefetch-distance sweep (`pf=2 T0` 77.96 GB/s), NTA and `stream_load` (refuted) | yes | yes (90,112 B) | LOG.md:93; REPORT.md:274 (card 18) |
| 020_cpu_isa_and_hugepages | AVX-512 VNNI vs AVX2 GEMM, atomic spin vs `ThreadPool`, `VirtualAlloc` / large pages | yes | yes (114,688 B) | LOG.md:94; REPORT.md:274 (card 18) |
| 021 | **directory absent.** AVX2 vs AVX-512 vs `-mprefer-vector-width` sweep | — | — | prose only: LOG.md:59 (assumption A12). Partially covered by `020` |
| 022 | **directory absent.** ThreadPool spin-duration / work-stealing sweep | — | — | prose only: LOG.md:60 (assumption A13). Partially covered by `020` |
| 023_attn_conv_wave2 | Attention Split-K `K=4..64` (sweet spot 32), RoPE table vs recompute, vectorized shortconv prefill | yes | yes (109,056 B) | LOG.md:97; REPORT.md:281 (card 19) |
| 024 | **directory absent.** Precomputed RoPE cos/sin table vs `sincosf` recompute; FlashDecoding Split-K | — | — | prose only: LOG.md:62 (A15), 76. Result landed in `023` |
| 025_pipeline_spec_lmhead | `lm_head` 128k shortlist (4k–16k, 10.96–15.59x), prompt-lookup n-gram speculation (+69.1%) | yes | yes (1,098,752 B) | LOG.md:98; REPORT.md:281 (card 19) |
| 026 | **directory absent.** Async readback / GPU-side `embed` + ring buffer | — | — | prose only: LOG.md:64 (assumption A17) |
| 027_quant_iq_mixed_hadamard_mxfp4 | Hadamard/QuaRot rotation (MSE 2.08–2.76x lower), MXFP4 (E2M1 + E8M0) at 499.8 GB/s | yes | yes (41,472 B) | LOG.md:101; REPORT.md:287 (card 20) |
| 028 | **directory absent.** Mixed per-layer bits + Hadamard + MXFP4 | — | — | prose only: LOG.md:65 (A18), 77, 78. Merged into `027` |
| 029_exotic_tmac_decoded_cache_entropy | T-MAC `pshufb` LUT-GEMV (3.38x in L3), decoded-FP32 expert cache, DRAM page locality (53.5x) | yes | yes (78,848 B) | LOG.md:102; REPORT.md:287 (card 20) |
| 030 | **directory absent.** Decoded FP16/INT8 hot-expert cache + entropy-coded cold weights | — | — | prose only: LOG.md:67 (assumption A20). Partially covered by `029` |
| 031_wave2_stacked | Wave 2 stacked 40-layer GPU decode: `ctx=128` 4.244 ms (+43.9%), `ctx=8191` 4.944 ms (+51.3%) | yes | yes (577,536 B) | LOG.md:103; REPORT.md:295 (section 11) |
| 032_engine_port | Correctness gate for the Wave 1/2 kernels before wiring into the engine (`opt_kernels.inc`) | no | no | no prose record of `032` in LOG.md/REPORT.md; intent is stated in the file header |

## Record integrity

Verified against `db9eb9f` on 2026-12-01. Each defect below was checked programmatically
by parsing the pipe cells and the `## EXP-NNNN` headings, not read by eye.

1. **Index rows pasted inside a body.** `EXP-0070`..`EXP-0088` (18 rows, lines 3547–3564)
   sit at the end of the `## EXP-0054` body, after its last prose line (line 3546). They
   are outside any table — the index table's header and separator are lines 3 and 4, and
   nothing near line 3547 provides a header, so no Markdown renderer attaches them to it.
   They render as continuation text of EXP-0054.
2. **Rows with more cells than the table.** The table declares 4 columns
   (`| ID | Task | Status | Result |`, line 3). Rows `EXP-0071` (line 3548), `EXP-0085`
   (line 3561) and `EXP-0087` (line 3563) carry 5–6 cells: each has a trailing
   "Correction: …" cell the table has no column for.
   *Correction to the stated defect:* the 5-column rows are **0071, 0085, 0087**, not
   `EXP-0061..0066`. Those six rows (lines 1628–1633) are well-formed 4-column rows.
3. **A table broken by unrelated rows.** Lines 1627 and 1634 (`| EXP-0023 AVX2 batched
   GEMM | 113-127 |` and `| + VNNI microkernel | 130.5 |`) are 2-column rows from the
   prefill-stage table of the `EXP-0023` body. The `EXP-0061..0066` index rows were
   pasted **between them**, at line 1628, splitting one table into two half-tables.
4. **Missing index rows.** No `| EXP-… |` row exists for `EXP-0032`, `EXP-0054`,
   `EXP-0055`, `EXP-0056`..`EXP-0060`, `EXP-0067`..`EXP-0069`, `EXP-0078`.
   `EXP-0054` is the only entry in the whole corpus with a body and no index row.
   `EXP-0056`..`EXP-0088` (namespace B) have bodies in their own files, so their absence
   from the journal table is by design; the journal table simply stopped being maintained
   after line 57.
5. **`EXP-0055` has no document at all.** It is cited as a completed result by code —
   [include/kata/prof.h:7](../../include/kata/prof.h) "Per-stage accounting check
   (EXP-0055)" — and by two documents:
   [EXPERIMENT_LOG.md:3544](EXPERIMENT_LOG.md) ("the scatter share originally listed here
   as 'a pure engineering fix' was disproven in EXP-0055 — it runs at 63 of a 77 GB/s
   replicated ceiling") and [EXP-0057.md:26](EXP-0057.md) ("the scatter claim in the same
   paragraph was also corrected against EXP-0055"), plus
   [EXP-0060.md:41](EXP-0060.md) (the "fp32-reassociation class of difference, same as the
   ubatch sweep in EXP-0055"). No file, no index row, no body. Its conclusions are load-
   bearing and exist nowhere.
6. **`EXP-0032` is a gap.** One prose citation,
   [EXPERIMENT_LOG.md:3222](EXPERIMENT_LOG.md), inside the `EXP-0051` body:
   "…see EXP-0032/0049". No document, no index row, no body.
7. **A duplicated index key.** `EXP-0023` appears twice as a line-initial row: the real
   index row at line 27, and the prefill-stage table row at line 1627
   (`| EXP-0023 AVX2 batched GEMM | 113-127 |`). A naive parser keyed on `| EXP-` yields
   77 rows for 53 distinct ids in `EXP-0001..0088`.
8. **A blank line inside the table.** Line 55 is empty, between the `EXP-0051` (line 54)
   and `EXP-0052` (line 56) rows. Most Markdown parsers close the table there, so
   `EXP-0052` and `EXP-0053` render as plain text, not table rows.
9. **`EXP-0089`..`EXP-0105`: planned, partly implemented, undocumented.**
   [DEEP_BOTTLENECK_AND_EXPERIMENTS.md](DEEP_BOTTLENECK_AND_EXPERIMENTS.md) plans
   `EXP-0089`..`EXP-0102` in three tiers (its table ends at `EXP-0102`, line 63 — so
   **`EXP-0103`..`EXP-0105` are not in the roadmap file**; the only citation of `EXP-0103`
   is the code comment below). Several are already implemented in `src/` with no document:

   | id | code citation | state |
   |---|---|---|
   | EXP-0089 | [src/hip/hip_kernels.hip:930](../../src/hip/hip_kernels.hip) "Multi-CU coalesced router GEMV + top-k preparation (EXP-0089)" | in code, planned in the roadmap (line 40), no document |
   | EXP-0090 | [src/hip/hip_kernels.hip:443](../../src/hip/hip_kernels.hip) "GQA-grouped decode attention (EXP-0075 / EXP-0090)" | in code, planned (line 41), no document |
   | EXP-0092 | [src/hip/hip_kernels.hip:274](../../src/hip/hip_kernels.hip) "Fused RMSNorm + q8_K quantisation (EXP-0092), Wave-1 wave32 rewrite (P2)" | in code, planned (line 43), no document |
   | EXP-0094 | [src/hip/hip_kernels.hip:2320](../../src/hip/hip_kernels.hip) "BM=4 weight-reusing GEMM tile (EXP-0084 / EXP-0094b)" | in code, planned (line 45), no document |
   | EXP-0095 | [src/hip/hip_kernels.hip:56](../../src/hip/hip_kernels.hip) "Vectorised dword-loaded q6_K x q8_K sub-block dot product (EXP-0095)" | in code, planned (line 51), no document. Note: the roadmap describes EXP-0095 as int4/fp8 KV compression, which is not what the cited kernel is |
   | EXP-0097 | [src/hip/hip_kernels.hip:1534](../../src/hip/hip_kernels.hip) "Zero-barrier wave32 q6_K GEMV kernel (EXP-0097)" | in code, planned (line 53), no document. Roadmap EXP-0097 is a two-stage `lm_head`; the kernel is not that |
   | EXP-0100 | [include/kata/model.h:55](../../include/kata/model.h) "Self-speculative MoE decoding (EXP-0100): drafts up to `k_draft` tokens" | in code, planned (line 61), no document |
   | EXP-0103 | [tools/pata_ppl.cpp:20](../../tools/pata_ppl.cpp) "Quality gate for lossy GPU experiments (EXP-0103+): run PPL on the real" | in code, **not in the roadmap file**, no document |
   | EXP-0104 | [src/hip/hip_kernels.hip:2907](../../src/hip/hip_kernels.hip) "EXP-0104 TileMix: FP16 LDS tiles (8.7 KB total -> 2x occupancy vs FP32 LDS)" | in code, **not in the roadmap file**, no document |
   | EXP-0091, 0093, 0096, 0098, 0099, 0101, 0102 | no code citation found | planned only, no document |

   Grep used: `EXP-(0089|009x|010x)` over `src/`, `include/`, `tests/`, `bench/`, `tools/`,
   `run/`, `CMakeLists.txt`. Nine ids `EXP-0089..0104` appear; none above `EXP-0104`.
10. **Dead absolute paths.** The corpus points at machines and roots that no longer exist.
    The repo root is `/home/medovarov/Documents/pet/kata`.
    - `/home/medovarov/kata/...` — [EXP-0056.md:22](EXP-0056.md),
      [EXPERIMENT_LOG.md:3144](EXPERIMENT_LOG.md), [3146](EXPERIMENT_LOG.md),
      [3167](EXPERIMENT_LOG.md)
    - `/home/medovarov/kata-work/...` — [EXP-0070.md:54](EXP-0070.md),
      [EXP-0083.md:23](EXP-0083.md), [EXPERIMENT_LOG.md:3230](EXPERIMENT_LOG.md)
    - `E:\pet\kata\...` — [perf-wave2/LOG.md:1](perf-wave2/LOG.md) (title) and 20
      `file:///E:/pet/kata/experiments/...` links in
      [perf-wave2/REPORT.md](perf-wave2/REPORT.md) (lines 47, 58, 71, 82, 93, 104, 115,
      126, 137, 148, 230, 237, 244, 251, 258, 265, 271, 278, 285, 291)
    - `G:\llm\...` — [perf-wave2/LOG.md:7](perf-wave2/LOG.md),
      [perf-wave2/LOG.md:8](perf-wave2/LOG.md),
      [perf-wave2/REPORT.md:7](perf-wave2/REPORT.md), and compiled into the product at
      [src/hip/hip_backend.cpp:540](../../src/hip/hip_backend.cpp) as the `rocblas.dll`
      fallback path (Windows-only; documented in
      [../architecture/gpu-backend.md:39](../architecture/gpu-backend.md))

    These paths were left untouched: R6 requires the record be preserved, and rewriting a
    path inside a dated record would silently change what was measured where.

## Hardware context

Two machines appear in this corpus. Every number is bound to one of them.

### Machine 1 — the record machine (namespaces A, B, C)

Verbatim passport strings, with line numbers:

- [perf-wave2/LOG.md:5](perf-wave2/LOG.md) —
  `CPU: AMD Ryzen 9 7950X3D (16C/32T, Zen 4, CCD0 96 MiB 3D V-Cache + CCD1 32 MiB L3, 1 MiB L2/core, 64 GiB DDR5-6000 dual-channel).`
- [perf-wave2/LOG.md:6](perf-wave2/LOG.md) —
  `GPU: AMD Radeon RX 7900 XT (gfx1100, RDNA 3, 42 WGPs / 84 CUs, wave32, 64 KB LDS/block, 128 KB LDS/WGP, 6 MiB L2 + 80 MiB Infinity Cache, 20 GiB GDDR6 320-bit @ 1250 MHz / 20 Gbps, isLargeBar=0).`
- [perf-wave2/LOG.md:7](perf-wave2/LOG.md) —
  `Model: G:\llm\LFM2.5-24B-A2B-Q4_K_M.gguf (14.53 GB, 40 layers, n_embd=2048, n_vocab=128000).`
- [perf-wave2/LOG.md:8](perf-wave2/LOG.md) —
  `Toolchain: G:\llm\rocm-win\Lib\site-packages\_rocm_sdk_devel (amdclang++, hipcc), VS 2022 Community, CMake + Ninja.`
- [perf-wave2/LOG.md:13](perf-wave2/LOG.md) —
  `Hardware: CPU DRAM 1T=54.91, 8T=77.11, 16T=78.39, 32T=76.25 GB/s; GPU VRAM 773.76 GB/s (96.7% of 800 GB/s); PCIe H2D/D2H pinned 27.48/27.53 GB/s; HIP WDDM 1-sync 39.10 us, 560-node graph 0.674 ms (1.121 us/node).`
- [perf-wave2/REPORT.md:4](perf-wave2/REPORT.md) (Russian) —
  `CPU: AMD Ryzen 9 7950X3D (Zen 4, 16C/32T; CCD0 8C + 96 MiB 3D V-Cache, CCD1 8C + 32 MiB L3; L2 1 MiB/core; avx512-vnni), 64 GiB DDR5-6000 (теор. пик 2 * 8 B * 6000 MT/s = 96.0 GB/s; факт streaming read 000_baseline: 1T=54.91, 8T=77.11, 16T=78.39 GB/s, 32T=76.25 GB/s).`
- [perf-wave2/REPORT.md:5](perf-wave2/REPORT.md) (Russian) —
  `GPU: AMD Radeon RX 7900 XT (gfx1100, RDNA 3, 42 WGPs / 84 CUs, wave32, 64 KB LDS/block, 128 KB LDS/WGP, 6 MiB L2, 80 MiB Infinity Cache, 20 GiB GDDR6 320-bit @ 20 Gbps; теор. пик 320 / 8 * 20 = 800.0 GB/s; факт 000_baseline 1 GiB read: 773.76 GB/s = 96.7%; isLargeBar=0).`
- [perf-wave2/REPORT.md:6](perf-wave2/REPORT.md) —
  `PCIe / WDDM: H2D/D2H pinned = 27.48 / 27.53 GB/s (87.4% от PCIe 4.0 x16 31.5 GB/s), pageable = 17.85 / 21.88 GB/s; 1-launch+sync = 39.10 us, 100-launch async = 1.58 us/kern, 560-node HIP Graph + sync = 0.674 ms (1.121 us/node).`
- [DEEP_BOTTLENECK_AND_EXPERIMENTS.md:5](DEEP_BOTTLENECK_AND_EXPERIMENTS.md) (namespace A/B
  hardware baseline, 2026-11-30) —
  `CPU: AMD Ryzen 9 7950X3D (16C/32T, 96 MiB 3D V-Cache on CCD0, ~78 GB/s DRAM, 2642 GFLOP/s fp32, 4975 GMAC/s VNNI)`
- [DEEP_BOTTLENECK_AND_EXPERIMENTS.md:6](DEEP_BOTTLENECK_AND_EXPERIMENTS.md) —
  `GPU: AMD Radeon RX 7900 XT (gfx1100, 20 GiB VRAM, 764 GB/s VRAM, 80 MiB Infinity Cache, 84 CU, 12151 GMAC/s v_dot4_i32_i8 peak)`

### The two competing VRAM ceilings

Two numbers for the same card's read bandwidth are in circulation, from two different
measurements, and the whole GPU chain is normalised against the lower one:

| value | source | used as the denominator by |
|---|---|---|
| **773.76 GB/s** (96.7% of the 800 GB/s theoretical peak) | `000_baseline`, 1 GiB read. [perf-wave2/LOG.md:13](perf-wave2/LOG.md), [perf-wave2/REPORT.md:5](perf-wave2/REPORT.md), [perf-wave2/000_baseline/results.json](perf-wave2/000_baseline/results.json) (`gpu_vram_read_gbps.median`) | the Wave 1/2 cards, e.g. `lm_head q6_K` 750.9 GB/s = "97.0% of 773.8" ([perf-wave2/REPORT.md:220](perf-wave2/REPORT.md)) |
| **764.3 GB/s** (usually written 764) | read-only probe in EXP-0071, quoted as 764 from EXP-0072 on. [EXP-0071.md:211](EXP-0071.md), [EXP-0072.md:19](EXP-0072.md), [DEEP_BOTTLENECK_AND_EXPERIMENTS.md:6](DEEP_BOTTLENECK_AND_EXPERIMENTS.md) | EXP-0072 (50%), EXP-0073 (53%), EXP-0074 (77%), EXP-0076, EXP-0077 (88.6%), EXP-0082 (88.6%), EXP-0083 (62%), EXP-0084, EXP-0085 (95%) — i.e. every percentage in namespace B |

The two differ by 1.3% and were measured by different harnesses on the same card, so no
percentage is comparable across the two families without saying which ceiling it uses.
The corpus itself flags the failure mode: a 67 MB working set sat in the 80 MB Infinity
Cache and reported **815 GB/s**, above the card's own ceiling
([EXP-0074.md](EXP-0074.md) probe bug 2), and a best-of-N per-tensor probe reported
**2485 GB/s**, and **11503 GB/s** for the same reason
([EXP-0072.md:51](EXP-0072.md), [EXP-0082.md:113](EXP-0082.md)).

There is a third ceiling for the CPU side, and it was corrected in place: earlier
experiments used **78 GB/s**, [EXP-0069.md](EXP-0069.md) re-measured it at **73.5 GB/s**
(16 threads, 4 GiB buffer) and states decode is therefore at 93% of its floor, not 88%.
[EXP-0078.md:38](EXP-0078.md) deliberately models the GPU at **280 GB/s**, noting
"this machine's 764 is not representative" — that file's curve is a consumer-card
projection, not a 7900 XT measurement.

### Machine 2 — the machine this index is written on

Portability verdict: **no published perf number in this corpus is reproducible here.**

Current machine identity (verified on 2026-12-01):

| component | this machine | the record's machine | gap |
|---|---|---|---|
| CPU | AMD Ryzen 5 5500U (Zen 2, 6C/12T, **AVX2 only**, ~4.06 GHz) | Ryzen 9 7950X3D (Zen 4, 16C/32T, **AVX-512 VNNI**) | no AVX-512 at all; 6 vs 16 cores |
| DRAM | 15 GiB total (`MemTotal 15680804 kB`) | 64 GiB DDR5-6000, measured ceiling 78.39 → 73.5 GB/s | the model is 14.53 GB and does not fit with the OS |
| GPU | `gfx90c` Vega 7 iGPU, **7 CU**, memory shared with RAM | RX 7900 XT `gfx1100`, **84 CU**, 20 GiB GDDR6 @ 764 GB/s | 12x fewer CUs, no dedicated VRAM, no Infinity Cache |
| OS / toolchain | Linux, GCC 16.2.1 | Windows, WDDM, `amdclang++`/`hipcc`, VS 2022 | the 17.2 us host-sync vs 2.77 us launch numbers are driver properties of the other platform |
| model path | n/a | `G:\llm\LFM2.5-24B-A2B-Q4_K_M.gguf` | Windows drive path; does not exist here |

Independent statement in the repo: [../../.pi-flow/speculative-draft-spike/01-analysis.md:15-22](../../.pi-flow/speculative-draft-spike/01-analysis.md)
records the same device facts and concludes, at line 21:
"машина не та, на которой считались все записи в `docs/experiments/`" — the machine is not
the one on which every record in `docs/experiments/` was computed, and "Цифры 43.9 t/s
decode, 1490 MB/токен и «гибрид даёт 8.12x» на это устройство не переносимы."

Consequences for anyone reusing these numbers:

- Every published **CPU** number is AVX-512 VNNI on 16 Zen 4 cores at ~78 GB/s. On Zen 2
  with AVX2 there is no VNNI path, and [perf-wave2/LOG.md:94](perf-wave2/LOG.md) measured
  VNNI beating AVX2 by **6.36–7.21x** (1617 vs 224 GMAC/s) on the same machine. AVX2
  numbers in the corpus are the fallback arms, which are the relevant ones here.
- Every published **GPU** number is 84 CU / ~764 GB/s discrete GDDR6. Here there are 7 CU
  and one shared RAM bus, so a bandwidth-bound weight stream gets no gain at all
  ([../../.pi-flow/speculative-draft-spike/01-analysis.md:26-28](../../.pi-flow/speculative-draft-spike/01-analysis.md)).
  `gfx90c` is also not in ROCm 7.x's supported targets, while `CMakeLists.txt` defaults
  `KATA_HIP_ARCH=gfx1100`.
- The hardware-specific findings of the record machine — `__builtin_amdgcn_sudot4` being
  mandatory on `gfx1100` ([perf-wave2/REPORT.md:164](perf-wave2/REPORT.md)), the 96 MiB
  3D V-Cache, `0x55555555` SMT pinning, `isLargeBar=0`
  ([perf-wave2/REPORT.md:161-169](perf-wave2/REPORT.md)) — are Zen 4 + RDNA 3 + Windows
  WDDM properties and do not transfer.
- Direction of use: treat namespaces A/B/C as **method and negative results** (which
  hypotheses are closed, which probes lie, which units were mis-stated) rather than as a
  baseline to compare against. Re-measure on this machine before quoting any tok/s.

## Status legend

The corpus uses three Russian verdicts (in `perf-wave2/REPORT.md` and
`perf-wave2/LOG.md`) and English `PASSED` / `FAILED` / `REJECTED` / `NEEDS_RESEARCH` in
namespaces A and B. Mapping:

| label | meaning | source wording |
|---|---|---|
| **CONFIRMED** | measured, kept, and the mechanism is understood | `подтверждено`; `PASSED`; `PASSED (measurement)` when the finding itself is the result |
| **REFUTED** | measured and rejected; the negative result is the record | `опровергнуто`; `FAILED`; `REJECTED`; `FAILED, reverted` |
| **SUPERSEDED** | was true as recorded, and a later experiment in this corpus narrowed or replaced the number | applied to a projection that a later entry corrected in-file |
| NEEDS_RESEARCH | open: measured, not decided | `NEEDS_RESEARCH`; `PARTIAL` |

`PASSED (measurement)` entries are CONFIRMED: the measurement is the result even when no
code was kept. Where an entry is CONFIRMED for a measurement and REFUTED for a fix, both
are listed.

| experiment | label | note |
|---|---|---|
| EXP-0001 | CONFIRMED (compute-bound) / NEEDS_RESEARCH (DRAM) | |
| EXP-0002..0006 | CONFIRMED | EXP-0006 also REFUTED its AVX-512 arm |
| EXP-0007 | CONFIRMED (threads) / REFUTED (tiling) | the namespace collision example |
| EXP-0008..0011 | CONFIRMED | |
| EXP-0012 | REFUTED | |
| EXP-0013..0016 | CONFIRMED | |
| EXP-0017 | REFUTED | |
| EXP-0018..0025 | CONFIRMED | |
| EXP-0026 | REFUTED | q6_K VNNI, first attempt; EXP-0029 is the CONFIRMED fix |
| EXP-0027..0045 | CONFIRMED | |
| EXP-0046, EXP-0047 | REFUTED | prompt-lookup acceptance; int8 V cache |
| EXP-0048 | NEEDS_RESEARCH | prototype disagreed with the engine |
| EXP-0049, EXP-0050 | CONFIRMED | EXP-0049 SUPERSEDES EXP-0047's default-off state |
| EXP-0051 | REFUTED (`ffn_down_exps` → q3_K) / NEEDS_RESEARCH (gate+up) | the gate/up anomaly was settled by EXP-0070 → REFUTED |
| EXP-0052, EXP-0053 | CONFIRMED | EXP-0052 SUPERSEDES the "26% prefill deficit"; EXP-0053 REFUTED expert residency on arithmetic |
| EXP-0054 | CONFIRMED (measurement) | freezes the machine peak; SUPERSEDES the pre-EXP-0054 percentages |
| EXP-0055 | **undocumented** — cannot be labelled | see defect 5 |
| EXP-0056 | REFUTED (0.87x, reverted) | |
| EXP-0057 | CONFIRMED (measurement) / REFUTED (all 3 optimisations) | SUPERSEDES the "18% of fp32 peak" figure |
| EXP-0058, 0059, 0060 | CONFIRMED | |
| EXP-0061 | CONFIRMED (diagnosis, no code kept) | |
| EXP-0062, 0063, 0064 | REFUTED | |
| EXP-0065, 0066, 0068, 0069 | CONFIRMED | EXP-0069 SUPERSEDES the 78 GB/s DRAM ceiling with 73.5 |
| EXP-0067 | REFUTED | |
| EXP-0070 | REFUTED | closes EXP-0051's NEEDS_RESEARCH |
| EXP-0071 | CONFIRMED, headline SUPERSEDED by its own in-file correction | 3.09x → ~1.75x |
| EXP-0072 | CONFIRMED (correctness) / PARTIAL (throughput) | its 7.8x projection SUPERSEDED by EXP-0073/0075/0076/0077 |
| EXP-0073 | CONFIRMED; 8.5x projection SUPERSEDED | |
| EXP-0074 | CONFIRMED (floor) / NEEDS_RESEARCH (kernel) | the scratch kernel's 72.5 ms is explicitly not a result |
| EXP-0075, 0076, 0077 | CONFIRMED | 0076 NEEDS_RESEARCH for real implementations |
| EXP-0078 | CONFIRMED (tool + curve); its free-running figure SUPERSEDED by EXP-0080 | |
| EXP-0079..0084 | CONFIRMED | EXP-0084's aggregate projection SUPERSEDED by EXP-0085 |
| EXP-0085 | REFUTED | instruction fast, kernel not; corrects EXP-0084 |
| EXP-0086, 0087, 0088 | CONFIRMED | the ladder 8.40x → 3.87x → 5.90x → 8.12x |
| EXP-0089..0104 | **undocumented** — cannot be labelled; several are implemented in code | see defect 9 |
| wave2/000, 001 | CONFIRMED (passport + attribution) | measurement, no verdict |
| wave2/002 | CONFIRMED (`ilp4` +20.7%) / REFUTED (`opt2` uint4 hdr, −11.4%) | |
| wave2/003, 004, 005, 006 | CONFIRMED | 006 REFUTED its 32T arm (18.20 GB/s) |
| wave2/007 | REFUTED | prose only; 150.39 → 125.91 tok/s at 95.5% accept |
| wave2/008, 010, 018, 021, 022, 024, 026, 028, 030 | no verdict on disk | directory absent; 7 recorded only as hypotheses (008 and 010 not even that) |
| wave2/009 | CONFIRMED (stacked, +16.6% / +25.7%) | SUPERSEDED by wave2/031 |
| wave2/011, 012, 013, 014, 015 | CONFIRMED | 014 REFUTED cold compression (0.52x); 012 REFUTED `1wg_fused`; 015 REFUTED non-temporal loads |
| wave2/016 | REFUTED | megakernel 408.8 vs graph 571.8 GB/s |
| wave2/017, 019, 020, 023, 025, 027, 029 | CONFIRMED | 019 REFUTED NTA and `stream_load` |
| wave2/031 | CONFIRMED (stacked wave 2, +43.9% / +51.3%) | |
| wave2/032 | no verdict recorded | gate files only, no prose |

## How to add a record

1. Pick a number: `EXP-NNNN` continuing namespace B (next free: `EXP-0089` — which is
   already planned in the roadmap and partly in code, so claim it explicitly), **never** a
   bare three-digit id, which belongs to namespace C.
2. Create `docs/experiments/EXP-NNNN.md` with the header block on line 1:
   `> **Experiment:** EXP-NNNN · **Date:** YYYY-MM-DD · **Hardware:** <machine, as measured> · **Status:** <one of the legend labels> · **Hypothesis:** <one line> · **Result:** <one line> · **Index:** [INDEX.md](INDEX.md)`
   Date and hardware are mandatory: 14 of the 33 namespace-B files have no date and 32 of
   33 have no hardware, and reconstructing them is what the "inferred from the run
   context" cells in the table above are for.
3. Add a row to the namespace B table here, and append a `| EXP-NNNN | task | status |
   result |` row to the `EXPERIMENT_LOG.md` table **inside the table**, at line 58, with
   exactly 4 cells. Defects 1, 2, 3 and 8 are what happens otherwise.
4. If the result supersedes an older number, label the older entry SUPERSEDED in the
   status table and name the superseding id in its row. Do not edit the older body.
