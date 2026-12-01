# Experiments Log (`E:\pet\kata\experiments`)

## Checkpoint Status
- **Phase A (Inventory)**: Complete.
  - CPU: AMD Ryzen 9 7950X3D (16C/32T, Zen 4, CCD0 96 MiB 3D V-Cache + CCD1 32 MiB L3, 1 MiB L2/core, 64 GiB DDR5-6000 dual-channel).
  - GPU: AMD Radeon RX 7900 XT (`gfx1100`, RDNA 3, 42 WGPs / 84 CUs, wave32, 64 KB LDS/block, 128 KB LDS/WGP, 6 MiB L2 + 80 MiB Infinity Cache, 20 GiB GDDR6 320-bit @ 1250 MHz / 20 Gbps, `isLargeBar=0`).
  - Model: `G:\llm\LFM2.5-24B-A2B-Q4_K_M.gguf` (14.53 GB, 40 layers, `n_embd=2048`, `n_vocab=128000`).
  - Toolchain: `G:\llm\rocm-win\Lib\site-packages\_rocm_sdk_devel` (`amdclang++`, `hipcc`), VS 2022 Community, CMake + Ninja.
  - `src/` is strictly READ-ONLY.
- **Phase B (Baseline & Profiling)**: In progress -> `experiments/000_baseline/`.

## Phase B Results (`000_baseline` & `001_gpu_attribution`)
- **Hardware**: CPU DRAM 1T=54.91, 8T=77.11, 16T=78.39, 32T=76.25 GB/s; GPU VRAM 773.76 GB/s (96.7% of 800 GB/s); PCIe H2D/D2H pinned 27.48/27.53 GB/s; HIP WDDM 1-sync 39.10 us, 560-node graph 0.674 ms (1.121 us/node).
- **Baselines (`LFM2.5-24B-A2B-Q4_K_M`, active=1467.64 MiB/tok)**:
  - `gpu_full`: prefill 2510/4427/3445/1726 tok/s (@128/512/2048/8192); decode 6.32/6.40/6.84/8.35 ms/tok (158.4/156.3/146.3/119.7 tok/s).
  - `hybrid_8gb`: prefill 468/910/845 tok/s; decode 19.17/18.87/19.67 ms/tok (52.2/53.0/50.8 tok/s).
  - `hybrid_4gb`: prefill 318/624 tok/s; decode 26.82/27.93 ms/tok (37.3/35.8 tok/s).
  - `cpu_full_16t`: prefill 236/372/390 tok/s; decode 26.70/25.39/26.58 ms/tok (37.5/39.4/37.6 tok/s).
- **GPU Attribution**: Cold 1.54 GB GEMV (~3.22 ms @ 478.6 GB/s) + 560-node graph (0.674 ms) + H2D/D2H/argmax (0.367 ms) + norms/conv/attn/moe-glue (~1.26 ms) + lm_head/serial topk (~0.8 ms) = 6.32 ms.
- **KATA_GPU_REPACK=1**: Rejected in current form (109.5 vs 158.4 tok/s, +2.26 GB VRAM).
- **GPU KV FP16/INT8 @2048**: Currently slower than FP32 (7.20 / 7.37 vs 6.84 ms/tok) due to scalar loads.

## Phase C/D/E Complete
- `002_gpu_gemv_q4k_sdot4`: `ilp4 (8t/row)` = 577.2 GB/s (+20.7% vs 478.1 GB/s); `q6_K lm_head` = 750.9 GB/s.
- `003_gpu_norm_router_fusion`: `add_rms_norm_q8_K_wave32` 3.83x (-0.636 ms), `qk_norm+rope` 5.81x (-0.116 ms), `shortconv+q8_K` 1.94x (-0.027 ms), `gpu_argmax` 2.52x (-0.120 ms).
- `004_gpu_attn_decode_prefill`: `decode_opt` 1.75x FP32 / 2.15x FP16 @8k; `prefill_opt8` 2.06x @8k.
- `005_hybrid_placement_overlap`: `4GB heatmap` 50.8 tok/s (+28.3%, hit 26.2%->84.4%); `8GB` 58.1 tok/s (98.0% hit, limited by `all_exp_on_gpu==false`).
- `006_cpu_decode_prefill`: `16T phys (0x55555555)` 74.38 GB/s (+18.3% vs 62.87 GB/s unpinned); `shortconv SoA` 1.70x.
- `007_speculative_moe`: `--spec 2..4` rejected (95.5% accept, 125.9 vs 150.4 tok/s).
- `009_stacked_gpu_e2e`: `ctx=128` 6.109->5.238 ms (+16.6%); `ctx=8191` 7.481->5.951 ms (+25.7%).
- Final report written to `experiments/REPORT.md`.

---
# WAVE 2 — Gap Diagnostics & Hypothesis Registry

## 1.1 Wave 1 Coverage Audit
- Wave 1 tested **10 confirmed optimizations** + **5 refuted** across `000..009`.
- **Quota gaps from Wave 1**:
  - MoE: 2 (`005` heatmap, `007` spec) -> **need >=12 new**
  - Attention/Conv: 4 (`003` qk_norm_rope, `003` shortconv_q8, `004` attn_decode/prefill, `006` shortconv SoA) -> **need >=8 new**
  - CPU: 2 (`006` affinity, `006` shortconv SoA) -> **need >=10 new**
  - GPU: 5 (`002` ilp4, `003` wave32 norm, `003` argmax, `004` attn, `009` stacked) -> **need >=12 new**
  - Pipeline/Decode-loop: 2 (`003` argmax, `007` spec) -> **need >=8 new**
  - Quantization: 0 (only `KATA_GPU_REPACK` & `KV FP16/INT8` tested) -> **need >=8 new**
  - Exotic: 0 -> **need >=5 new**

## 1.4 Assumption Inversions (>=20)
1. **A1**: "MoE experts are independent across tokens" -> **Inv**: Temporal locality + Belady oracle hit rate (`011`).
2. **A2**: "Next layer's experts are unknown until router runs" -> **Inv**: Linear/cosine predictor from current hidden state + speculative prefetch `top-(k+m)` (`012`).
3. **A3**: "Experts are stored per-expert `[E][rows][cols]`" -> **Inv**: Interleaved-tile `[rows][E]` layout for contiguous `top-k` reads (`013`).
4. **A4**: "CPU and GPU execute MoE layers serially" -> **Inv**: Per-layer double-buffered CPU+GPU pipeline overlap (`014`).
5. **A5**: "Cold experts in RAM are stored uncompressed" -> **Inv**: Fast LZ4/RLE compression in RAM + on-the-fly unpack (`014`).
6. **A6**: "1 block per row-group is optimal for GPU GEMV" -> **Inv**: Split-K 2-pass GEMV with `K=2,4,8,16` (`015`).
7. **A7**: "Default compiler VGPR allocation is optimal" -> **Inv**: `__launch_bounds__` occupancy vs spill sweep (`016`).
8. **A8**: "Decode loop must launch 400+ kernels from host/graph" -> **Inv**: Persistent megakernel / device-side loop (`017`).
9. **A9**: "Hybrid cold weights must be copied via `hipMemcpy`" -> **Inv**: Pinned zero-copy host memory read directly by GPU kernel vs SDMA async copy (`018`).
10. **A10**: "GEMV streams weights through L1/L2/L3 polluting cache" -> **Inv**: Non-temporal `_mm_stream_load_si128` + `prefetchnta` (`019`).
11. **A11**: "Default 4KB pages are fine for 14GB weights" -> **Inv**: 2MB Large Pages (`VirtualAlloc` / `MEM_LARGE_PAGES` or TLB-friendly blocking) (`020`).
12. **A12**: "AVX-512 VNNI is always faster than AVX2 on Zen 4" -> **Inv**: Sweep AVX2 vs AVX-512 vs `-mprefer-vector-width=256/512` (`021`).
13. **A13**: "Static `ThreadPool` spin+mutex is optimal" -> **Inv**: Spin-duration sweep + work-stealing vs static chunking (`022`).
14. **A14**: "Shortconv prefill must be a sequential causal scan" -> **Inv**: Im2col / unrolled 3-tap SIMD vs causal scan (`023`).
15. **A15**: "RoPE cos/sin must be computed with `sincosf`/`powf` per step" -> **Inv**: Precomputed LDS/constant table vs recompute (`024`).
16. **A16**: "`lm_head` (128k vocab) must compute all 128k rows on every token" -> **Inv**: Clustered centroid / coarse-to-fine 2-stage `lm_head` (`025`).
17. **A17**: "Next token must be downloaded synchronously before next `embed`" -> **Inv**: Async readback / GPU-side `embed` + ring buffer (`026`).
18. **A18**: "All MoE layers need uniform 4.5-bit (`q4_K`) precision" -> **Inv**: Mixed per-layer bits + Hadamard/QuaRot rotation + MXFP4 (`027`, `028`).
19. **A19**: "Dequant+FMA is faster than LUT on CPU for 2–3 bit" -> **Inv**: T-MAC `pshufb` 4-bit/2-bit LUT-GEMV (`029`).
20. **A20**: "Hot experts must stay quantized in L3/VRAM" -> **Inv**: Decoded FP16/INT8 hot-expert cache + entropy-coded cold weights (`030`).

## 1.5 Literature Transplantations (>=10)
1. **llama.cpp `--n-cpu-moe` / repack (`Q4_0_4_8`)**: Tested GPU repack (refuted); testing CPU L2-tiled repack & T-MAC (`019`, `029`).
2. **PowerInfer / PowerInfer-2**: Hot/cold neuron/expert split +Belady oracle (`011`).
3. **Pre-gated MoE**: Layer `L` hidden state predicting `L+1` experts (`012`).
4. **MoE-Infinity / AdapMoE**: Temporal locality + LRU/LFU cache + dynamic `top-k` (`011`, `014`).
5. **ktransformers**: CPU+GPU heterogeneous MoE overlap + pinned memory (`014`, `018`).
6. **T-MAC**: `pshufb` LUT-based low-bit GEMM/GEMV in L1 (`029`).
7. **FlashDecoding**: Split-K attention sweep across `K=4,8,16,32,64` (`024`).
8. **QuaRot / SpinQuant**: Orthogonal Hadamard rotation before low-bit quant (`028`).
9. **MXFP4 (OCP)**: E8M0 shared exponent + 4-bit E2M1 dequant (`028`).
10. **Prompt-Lookup / N-gram + Self-Speculative Early-Exit**: Free draft on structured text + layer-skip (`025`).

## Batch 1 Checkpoint (MoE: 12+ hypotheses)
- `011`: Temporal overlap(t,t-1) = **32.45%** (5.2x random). Cache sweep (`cap=4..32`): at `cap=8`, Static-Hot=88.1%, LRU=88.6%, Belady=91.9%; at `cap=16`, Static-Hot=97.5%. Batch reuse: `B=4` 2.08x, `B=8` 3.58x, `B=16` 6.19x, `B=64` 15.09x.
- `012`: `moe_topk_wave64` **0.270 ms** vs `1t` **0.988 ms** (3.66x, -0.718 ms/tok); `1wg_fused` 0.734 ms. `L->L+1` predictor: `m=0` 79.2%, `m=2` 88.8%, `m=4` 93.3%, `m=8` 96.8%.
- `013`: Interleaved `ilp4` **622.2 GB/s** vs contiguous `510.8 GB/s` (+21.8%). Quantize 1x vs 4x saves **0.272 ms/tok**.
- `014`: Hybrid CPU+GPU overlap **1.33x** (`2.292 -> 1.728 ms`); cold compression+unpack **0.52x** (refuted: `1.852 -> 3.586 ms`); SVD rank-64 delta `0.109 ms`.

## Batch 2 Checkpoint (GPU: 13+ hypotheses)
- `015`: Split-K `2048x2048` `K=2` **532.6 GB/s (+9.3%)** vs `K=1` 487.3 GB/s (`K=4` 527.8, `K=8` 370.5). `__launch_bounds__` `mb=4` **652.4 GB/s**. Non-temporal scalar `uint32` loads **612.6 GB/s** (refuted vs `uint4` 649.2).
- `016`: Persistent megakernel (42 blocks + `__threadfence()` barrier) **408.8 GB/s** (refuted vs HIP Graph **571.8 GB/s**).
- `017`: `zero-copy` (`hipHostMallocMapped`) **3.4x faster** than `pinned` H2D+read at 64 KB (`0.016 vs 0.055 ms`), **2.8x** at 256 KB (`0.022 vs 0.061 ms`), saturates PCIe 4.0 x16 at **27.8 GB/s** (16 MB).

## Batch 3 Checkpoint (CPU: 11+ hypotheses)
- `019`: Prefetch sweep (16T phys): `pf=0` 74.42 GB/s, **`pf=2 T0` 77.96 GB/s (+4.8%, 99.5% of DRAM ceiling)**, `pf=4 T0` 75.81 GB/s, `pf=2 NTA` 73.90, `pf=4 NTA` 67.81, `stream_load` 71.22 GB/s.
- `020`: Prefill GEMM VNNI vs AVX2: `m=64` **1413 vs 222 GMAC/s (6.36x)**, `m=256` **1617 vs 224 (7.21x)**, `m=512` **1481 vs 222 (6.67x)**. Pure atomic spin **1.00 us/call** vs `ThreadPool` **1.46 us/call** (-31.5%). `VirtualAlloc` 4KB parity (`82.63` vs `83.37 GB/s`; `MEM_LARGE_PAGES` requires `SeLockMemoryPrivilege`).

## Batch 4 Checkpoint (Attention/Conv + Pipeline: 16+ hypotheses)
- `023`: Attn Split-K @8192: `K=4` 4.325, `K=8` 2.282, `K=16` 1.341, **`K=32` 0.971 ms (sweet spot)**, `K=64` 1.105 ms. RoPE table `0.0357` vs recompute `0.0396 ms`. CPU shortconv prefill `vec_3tap` **0.59 ms (2.99x)** vs `scalar_scan` 1.77 ms.
- `025`: `lm_head` shortlist: `full128k` 0.422 ms -> `16k` 0.038 ms (10.96x), `8k` 0.031 ms (13.49x), `4k` 0.027 ms (15.59x). Prompt-Lookup (`n=3, K=4`) on repetitive prompt: `153.6 -> 259.7 tok/s (+69.1%, 28/28 accept)`.

## Batch 5 & Wave 2 Stacked Checkpoint
- `027`: Hadamard/QuaRot cuts MSE 2.76x (Q4), 2.08x (Q3), 2.70x (MXFP4); GPU MXFP4 cold 1.34 GB = 499.8 GB/s.
- `029`: T-MAC `pshufb` L3 = **3.38x** vs `q4_K`; Decoded-FP32 L3 = **1.18x**; 4KB page-stride = **53.50x slower** than sequential.
- `031_wave2_stacked`: **ctx=128: 4.244 ms (235.6 tok/s, +43.9% vs 6.109 ms)**; **ctx=8191: 4.944 ms (202.3 tok/s, +51.3% vs 7.481 ms)**.
- Wave 2 REPORT.md updated; `git diff` on `src/` & `include/` verified empty.
