# `perf-wave2` — the relocated perf-agent experiment tree

**Audience:** contributor, AI agent, researcher.
**Source of truth:** the files in this tree (`*.cpp`, `results.json`, `LOG.md`, `REPORT.md`) —
their content is historical record and is not edited.
**Verified against commit:** `db9eb9f` (2026-12-01).
**Master index:** [../INDEX.md](../INDEX.md) — this tree is namespace C there.

This is a self-contained Windows performance-agent run: two waves of micro-benchmark
experiments against `kata`, kept with its sources, its raw machine-readable results, and
the binaries that produced them. It is **not** part of the `docs/experiments/EXP-NNNN`
numbering, and its ids must not be merged with that namespace
([why, with the concrete collision](../INDEX.md#two-namespaces-do-not-merge)).

## Provenance

The tree lived at the repo root as `experiments/`. It was moved to
`docs/experiments/perf-wave2/` with `git mv` on this commit, so `git log --follow`
recovers each file's history at the old path. Its original root is recorded in its own
text and is not rewritten here:

- `# Experiments Log (\`E:\pet\kata\experiments\`)` — [LOG.md:1](LOG.md)
- Model: `G:\llm\LFM2.5-24B-A2B-Q4_K_M.gguf` (14.53 GB) — [LOG.md:7](LOG.md)
- Toolchain: `G:\llm\rocm-win\...\_rocm_sdk_devel` (`amdclang++`, `hipcc`), VS 2022
  Community, CMake + Ninja — [LOG.md:8](LOG.md)
- `src/` was strictly READ-ONLY for this run, and LOG.md:104 records `git diff` on `src/`
  and `include/` verified empty.
- 20 in-text links in [REPORT.md](REPORT.md) point at `file:///E:/pet/kata/experiments/…`
  (lines 47, 58, 71, 82, 93, 104, 115, 126, 137, 148, 230, 237, 244, 251, 258, 265, 271,
  278, 285, 291). Those paths are dead; resolve them against this directory instead.

## Hardware passport

All numbers in this tree are from this machine and no other. Verbatim, with line numbers:

- [LOG.md:5](LOG.md) — `CPU: AMD Ryzen 9 7950X3D (16C/32T, Zen 4, CCD0 96 MiB 3D V-Cache
  + CCD1 32 MiB L3, 1 MiB L2/core, 64 GiB DDR5-6000 dual-channel).`
- [LOG.md:6](LOG.md) — `GPU: AMD Radeon RX 7900 XT (gfx1100, RDNA 3, 42 WGPs / 84 CUs,
  wave32, 64 KB LDS/block, 128 KB LDS/WGP, 6 MiB L2 + 80 MiB Infinity Cache, 20 GiB GDDR6
  320-bit @ 1250 MHz / 20 Gbps, isLargeBar=0).`
- [LOG.md:7](LOG.md) — `Model: G:\llm\LFM2.5-24B-A2B-Q4_K_M.gguf (14.53 GB, 40 layers,
  n_embd=2048, n_vocab=128000).`
- [LOG.md:8](LOG.md) — `Toolchain: G:\llm\rocm-win\Lib\site-packages\_rocm_sdk_devel
  (amdclang++, hipcc), VS 2022 Community, CMake + Ninja.`
- [LOG.md:13](LOG.md) — `Hardware: CPU DRAM 1T=54.91, 8T=77.11, 16T=78.39, 32T=76.25
  GB/s; GPU VRAM 773.76 GB/s (96.7% of 800 GB/s); PCIe H2D/D2H pinned 27.48/27.53 GB/s;
  HIP WDDM 1-sync 39.10 us, 560-node graph 0.674 ms (1.121 us/node).`

The Russian original carries the same passport with theoretical peaks:
[REPORT.md:4](REPORT.md) (CPU, `96.0 GB/s` theoretical, measured 16T = **78.39 GB/s**),
[REPORT.md:5](REPORT.md) (GPU, `320 / 8 * 20 = 800.0 GB/s` theoretical, measured 1 GiB
read = **773.76 GB/s**), [REPORT.md:6](REPORT.md) (PCIe/WDDM launch and graph tax),
[REPORT.md:7](REPORT.md) (model geometry and `active/tok = 1467.64 MiB`, whose theoretical
floors are 1.99 ms at 773.76 GB/s and 19.63 ms at 78.39 GB/s).

This README is the English hardware passport. **REPORT.md has not been translated**: it is
Russian (title: "Эмпирически подтверждённый отчёт по ускорению prefill/decode"), and its
body — section headings, verdicts (`подтверждено` / `опровергнуто`), card prose — is
Russian throughout. The English you need to read it is the passport above, plus the status
legend in [../INDEX.md](../INDEX.md#status-legend)
(`подтверждено` → CONFIRMED, `опровергнуто` → REFUTED).

Note the ceiling in circulation here is **773.76 GB/s**; the `EXP-0072..0088` chain in
`docs/experiments/` normalises against **764.3 GB/s** from a different probe. The two are
not interchangeable, and [../INDEX.md](../INDEX.md#the-two-competing-vram-ceilings) lists
which entry uses which.

## Layout: 24 directories of a `000..032` numbering

21 of the 24 have a `results.json` (the machine-readable numbers). 22 of the 24 have at
least one committed `.exe`.

**With `results.json` (21):** `000_baseline`, `002_gpu_gemv_q4k_sdot4`,
`003_gpu_norm_router_fusion`, `004_gpu_attn_decode_prefill`,
`005_hybrid_placement_overlap`, `006_cpu_decode_prefill`, `009_stacked_gpu_e2e`,
`011_moe_routing_oracle_locality`, `012_moe_predictor_prefetch`,
`013_moe_layout_and_quant_reuse`, `014_moe_pipeline_compression_svd`,
`015_gpu_splitk_and_bounds`, `016_gpu_persistent_and_waves`,
`017_gpu_pcie_zerocopy_sdma`, `019_cpu_nt_prefetch_l2tile`,
`020_cpu_isa_and_hugepages`, `023_attn_conv_wave2`, `025_pipeline_spec_lmhead`,
`027_quant_iq_mixed_hadamard_mxfp4`, `029_exotic_tmac_decoded_cache_entropy`,
`031_wave2_stacked`.

**Without `results.json` (3):** `001_gpu_attribution` (two `.cpp` + two `.exe`,
attribution probes whose numbers are only in LOG.md/REPORT.md), `010_harness`
(`harness.h` only — the shared median/p95/mean/std, HIP-event-timing and JSON-writing
header that 011–031 include), `032_engine_port` (`bench_port.cpp` + `opt_kernels.inc`, a
correctness gate whose stated purpose is in its own file header).

One caution about `results.json`: it is the raw dump of whichever binary was last run in
that directory, not the wave's conclusion. `002_gpu_gemv_q4k_sdot4/results.json` records
the **refuted** `bench_gemv_opt2` variant — `q4k_ilp4_256_gbps: 414.3`,
`speedup_pct: -11.4` — while the accepted result of that experiment, `ilp4` at
**577.2 GB/s (+20.7%)**, is the one in [LOG.md:24](LOG.md) and
[REPORT.md:46](REPORT.md). Read the JSON and the prose together.

## The 9 missing directories

Numbering runs `000..032` (33 slots); 24 are on disk. The 9 gaps:

| missing id | topic | where its result lives in prose |
|---|---|---|
| `007_speculative_moe` | `--spec` top-2 self-speculative MoE on the GPU | [LOG.md:29](LOG.md) (rejected, 95.5% accept, 125.9 vs 150.4 tok/s), [LOG.md:39](LOG.md), [LOG.md:43](LOG.md), [REPORT.md:187](REPORT.md) (full refutation: 150.39 → 125.91 tok/s at K=2; 116.11 at K=3; 115.39 at K=4, with the cause) |
| `008` | unknown | **no record anywhere** — `grep` for `008` in LOG.md and REPORT.md returns nothing |
| `018` | Pinned zero-copy host read by the GPU kernel vs SDMA async copy | [LOG.md:56](LOG.md) (assumption A9), [LOG.md:74](LOG.md). The measured outcome landed in `017` |
| `021` | AVX2 vs AVX-512 vs `-mprefer-vector-width` sweep | [LOG.md:59](LOG.md) (assumption A12). Partially covered by `020` |
| `022` | ThreadPool spin-duration / work-stealing sweep | [LOG.md:60](LOG.md) (assumption A13). Partially covered by `020` |
| `024` | Precomputed RoPE cos/sin table vs `sincosf`; FlashDecoding Split-K | [LOG.md:62](LOG.md) (assumption A15), [LOG.md:76](LOG.md). Result landed in `023` |
| `026` | Async readback / GPU-side `embed` + ring buffer | [LOG.md:64](LOG.md) (assumption A17). No measured result found |
| `028` | Mixed per-layer bits + Hadamard/QuaRot + MXFP4 | [LOG.md:65](LOG.md) (assumption A18), [LOG.md:77](LOG.md), [LOG.md:78](LOG.md). Merged into `027` |
| `030` | Decoded FP16/INT8 hot-expert cache + entropy-coded cold weights | [LOG.md:67](LOG.md) (assumption A20). Partially covered by `029` |

**Exactly 7 of the 9 (`018`, `021`, `022`, `024`, `026`, `028`, `030`) survive only as a
hypothesis line** in LOG.md's "Assumption Inversions" list. `007` is not a hole: it has a
complete refutation with numbers, just no directory. `008` leaves nothing at all. Do not
read a missing directory as "not done" — for `024` and `028` the measurements were folded
into `023` and `027`.

One directory is present on disk but absent from the prose: `010_harness`, which is only
[010_harness/harness.h](010_harness/harness.h) and is never mentioned by number in LOG.md
or REPORT.md. It is a dependency of `011`..`031`.

## The 25 committed `.exe` files

**12,838,912 bytes** of Windows PE binaries are committed alongside their sources. They
are kept **for provenance**: they are the exact artefacts that produced the numbers in
`results.json` and in the prose, on a machine nobody has any more. They are not build
outputs to be regenerated, and they are not part of the shipped product. They do not run
on Linux.

| directory | binary | bytes |
|---|---|---|
| 000_baseline | baseline_bench.exe | 1,150,464 |
| 001_gpu_attribution | attr_e2e_gap.exe | 514,560 |
| 001_gpu_attribution | gpu_attr.exe | 548,864 |
| 002_gpu_gemv_q4k_sdot4 | bench_gemv_opt.exe | 587,776 |
| 002_gpu_gemv_q4k_sdot4 | bench_gemv_opt2.exe | 528,896 |
| 003_gpu_norm_router_fusion | bench_fusion.exe | 553,984 |
| 004_gpu_attn_decode_prefill | bench_attn_opt.exe | 551,936 |
| 005_hybrid_placement_overlap | bench_hybrid.exe | 1,099,776 |
| 006_cpu_decode_prefill | bench_cpu.exe | 1,089,536 |
| 006_cpu_decode_prefill | bench_cpu_micro.exe | 81,408 |
| 009_stacked_gpu_e2e | bench_stacked.exe | 566,784 |
| 011_moe_routing_oracle_locality | bench_moe_trace.exe | 1,094,656 |
| 012_moe_predictor_prefetch | bench_moe_pred.exe | 1,129,472 |
| 013_moe_layout_and_quant_reuse | bench_moe_layout.exe | 523,776 |
| 014_moe_pipeline_compression_svd | bench_moe_pipe_comp.exe | 562,688 |
| 015_gpu_splitk_and_bounds | bench_gpu_sk_lb.exe | 65,536 |
| 016_gpu_persistent_and_waves | bench_persistent.exe | 39,424 |
| 017_gpu_pcie_zerocopy_sdma | bench_pcie.exe | 38,912 |
| 019_cpu_nt_prefetch_l2tile | bench_cpu_pf.exe | 90,112 |
| 020_cpu_isa_and_hugepages | bench_cpu_isa_lp.exe | 114,688 |
| 023_attn_conv_wave2 | bench_attn_conv2.exe | 109,056 |
| 025_pipeline_spec_lmhead | bench_pipe_spec.exe | 1,098,752 |
| 027_quant_iq_mixed_hadamard_mxfp4 | bench_quant2.exe | 41,472 |
| 029_exotic_tmac_decoded_cache_entropy | bench_exotic.exe | 78,848 |
| 031_wave2_stacked | bench_wave2_stacked.exe | 577,536 |

`010_harness` and `032_engine_port` have sources only (`harness.h`;
`bench_port.cpp` + `opt_kernels.inc`) — a header and a staging translation unit, nothing
to link.

## Reading the tree

- [LOG.md](LOG.md) (104 lines, English) — the run's control log: the passport, the Wave 1
  checkpoint numbers per directory, the Wave 2 coverage audit and quota gaps, 20 assumption
  inversions, 10 literature transplantations, and the per-batch checkpoints.
- [REPORT.md](REPORT.md) (298 lines, Russian) — the ranked plan: 10 confirmed optimizations
  with full cards (status, applicability, theory, evidence, minimal reproducible code,
  risks, integration point), the hardware-specific section for Zen 4 + RDNA 3 + WDDM, the
  coverage matrix, 5 refuted hypotheses, and the Wave 2 cards `011`–`031`.
- Rebuilding: the sources are HIP/Windows benchmarks from a ROCm-on-Windows toolchain
  (`#include <windows.h>` in 019/029, `--offload-arch=gfx1100`, `-lkata_hip -lkata_core`).
  They are not wired into `CMakeLists.txt` and are not built by the project.

Portability: none of these numbers reproduce on the machine this documentation set is
maintained on (Ryzen 5 5500U, AVX2 only, 15 GiB RAM, `gfx90c` 7 CU, Linux). See
[../INDEX.md#hardware-context](../INDEX.md#hardware-context).
