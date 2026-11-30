# Deep Bottleneck Analysis & Experiment Roadmap (CPU + GPU / Hybrid)

Date: 2026-11-30
Hardware baseline:
- **CPU**: AMD Ryzen 9 7950X3D (16C/32T, 96 MiB 3D V-Cache on CCD0, ~78 GB/s DRAM, 2642 GFLOP/s fp32, 4975 GMAC/s VNNI)
- **GPU**: AMD Radeon RX 7900 XT (`gfx1100`, 20 GiB VRAM, 764 GB/s VRAM, 80 MiB Infinity Cache, 84 CU, 12151 GMAC/s `v_dot4_i32_i8` peak)
- **Interconnect / Driver**: PCIe (~16–24 GB/s), Windows WDDM / Linux ROCm (`~2.4–2.8 us` launch on Linux, `~17.2 us` host sync round-trip)

---

## 1. Where Time Actually Goes (Measured Attribution)

### 1.1 Decode (Current: `16.0–16.8 ms/token` on `--gpu-auto` vs `4.48–5.48 ms` Hardware Floor)
Measured hardware floor in `EXP-0077`/`EXP-0083` on `gfx1100` is **4.48–5.48 ms/token (182–223 tok/s)**.
The **~11 ms gap** in the current `Model::forward_gpu()` comes from 4 concrete bottlenecks:

1. **1-CU Serial MoE Router (`moe_router_topk_kernel`)**:
   - Currently launches `dim3(1)` (1 workgroup = 1 CU out of 84) where 64 threads sequentially loop over `n_embd = 2048` floats (`38 layers`). Uncoalesced + serialized across 1 CU.
2. **Per-Tensor Kernel Launch Count (~500–600 launches/token, WDDM tax)**:
   - Every attention/shortconv/norm/rope/quantize/gemv dispatches separately. On Windows WDDM, kernel submission + queue barriers add multi-millisecond overhead. `EXP-0077` proved bucketed launches cut weight streaming from 221 launches (`408 GB/s`) to 5 launches (`677 GB/s`).
3. **Naive `attn_decode_kernel` (`1 block per q_head`, 4x KV re-read)**:
   - Currently launches `32` blocks (under-utilizing 84 CUs) and each of the 4 query heads in a GQA group re-reads the entire K/V history independently (`4x` redundant VRAM traffic). `EXP-0074`/`EXP-0075` measured `500–590 GB/s` (`1.14–1.34 ms` at 16k) using `64–128` blocks per KV head with shared K/V loads.
4. **Hybrid Split Overhead (`--vram-mb 4096`: `43.6 ms/token`)**:
   - Uniform round-robin expert placement leaves CPU experts in all 38 MoE layers, forcing 38 D2H/H2D syncs per token (`EXP-0081`: `~20–28 us` per sync + PCIe/CPU stall).

### 1.2 Prefill (Current: 100% on CPU)
- `Model::prefill()` does not use the GPU yet.
- At 32k context on CPU (`EXP-0054`, `140.7 s` total):
  - **42.7% (`60.0 s`)**: Attention core (`QK + softmax + PV` in fp32, `480 GMAC/s`, single-chain reduction).
  - **~38%**: MoE FFN (`GEMM` + `scatter_add` glue, where `scatter_add` hits the `63/77 GB/s` memory wall).

---

## 2. Experiment Roadmap

### Tier A — 100% Guaranteed Engineering Wins (Backed by EXP-0074..0088)

| ID | Experiment | Hypothesis & Hardware Mechanism | Expected Gain |
|---|---|---|---|
| **EXP-0089** | **Multi-CU Cooperative `moe_router_topk_kernel`** | Use 64 workgroups (1 per expert, 256 threads each, coalesced `float4` loads + LDS reduction) + 1 small top-k pass instead of 1 workgroup. | Cuts router time from ~5–6 ms to `<0.3 ms` (**~1.3–1.5x** decode). |
| **EXP-0090** | **GQA-Grouped `attn_decode` on GPU (`EXP-0075`)** | 64–128 blocks per `kv_head`, 4 `q_head`s share one K/V walk in registers/LDS, wave32 shuffle for `gfx1100`. | **4x less KV traffic**, `500–590 GB/s` at 16k–32k context (**6–8x** attention speedup). |
| **EXP-0091** | **HIP Graph Replay for Fixed-Shape Decode Loop** | Capture the `forward_gpu()` decode graph (with device-side `pos` / `n_kv` indirection) and replay with 1 driver call on Windows WDDM. | Eliminates WDDM per-kernel submission tax across ~500 launches. |
| **EXP-0092** | **Fused `shortconv` + `rms_norm + quantize_q8_K` Kernels** | Fuse `rms_norm` directly into `quantize_q8_K` (read `x` once, write `q8_K` once) and fuse `in_proj` epilogue with `shortconv_step`. | Cuts 80+ global memory round-trips and ~120 launches/token. |
| **EXP-0093** | **Heatmap-Guided & Layer-Clustered Hybrid Placement** | Rank `(layer, expert)` by `heatmap` (`EXP-0053`) and pack whole MoE layers into VRAM before splitting layers, cutting CPU↔GPU sync layers from 38 to ~10–15 on 4–8 GB cards. | Major hybrid speedup on 4–8 GB consumer GPUs without extra VRAM. |
| **EXP-0094** | **GPU Prefill (Tiled Flash-Attention + Batched GEMM)** | Move prefill `attention` and `GEMM` (`fp16` / `v_dot4_i32_i8`) to GPU. | **5–10x** faster TTFT at 4k–32k context (`114 s` -> `10–20 s`). |

### Tier B — High-Potential Architectural / Algorithmic Experiments

| ID | Experiment | Hypothesis & Hardware Mechanism | Risk / Tradeoff |
|---|---|---|---|
| **EXP-0095** | **GPU-Side `int4` / `fp8` KV Cache Compression** | Unlike CPU (`EXP-0047` ALU-bound), GPU has massive ALU headroom vs VRAM bandwidth (`764 GB/s`). Quantizing K/V to `q4` or `fp8` cuts KV traffic 2–4x and fits 32k–128k context in 4–8 GB VRAM. | Needs perplexity check (`EXP-0050` stand). |
| **EXP-0096** | **`v_dot4_i32_i8` (`sdot4`) for GPU Prefill GEMM (`B >= 8`)** | `EXP-0085` showed `12.1 TMAC/s` in isolation but `B=1` is memory-bound. For prefill (`m = 64..1024`), `sdot4` breaks the `3.3 TMAC/s` scalar `imad` ceiling. | Register pressure at high `B`; tile tuning needed. |
| **EXP-0097** | **Two-Stage / Clustered `lm_head` (`128k x 2048`, 215 MB)** | `lm_head` is 14% of per-token traffic. Coalesced `uint4` weight layout + optional centroid pre-filter for greedy/low-temp decode. | Approximate pre-filter needs quality gate. |
| **EXP-0098** | **Async CPU+GPU Hybrid Overlap (Double-Buffered MoE)** | Overlap CPU expert execution with GPU attention/shortconv or independent GPU streams so CPU and GPU never wait serially on `4–8 GB` cards. | Complex sync, stream management. |

### Tier C — Experimental / Hardware-Level R&D

| ID | Experiment | Hypothesis & Hardware Mechanism |
|---|---|---|
| **EXP-0099** | **GPU-Native Custom Quant (`128B`-Aligned `q4_amd` / `q3_exp`)** | `q4_K` (144 B/256) was built for CPU and wastes GPU ALU on bit-unpacking `scale_min_dev` + unaligned 144 B strides. A 128-byte-aligned GPU format (`uint4` loads, no `dmin`, or 3-bit MoE experts) cuts VRAM traffic 25–40% and removes unpack ALU. |
| **EXP-0100** | **Self-Speculative MoE (`top-1` Draft -> `top-4` Batched Verify)** | Draft 4–6 tokens using only `top-1` expert per layer (**4x less MoE weight traffic** -> `~3–4 ms/tok`), then verify all 4–6 tokens in one `B=5` GPU batch (`EXP-0084`/`0085` sweet spot: `B=4..8` amortizes weight reads 2–2.5x!). |
| **EXP-0101** | **Persistent Mega-Kernel / Device Work Queue** | Eliminate host launch loop completely: 1 persistent kernel loops over all 40 layers using LDS barriers / global atomics, targeting the `4.48 ms` physical floor even under Windows WDDM. |
| **EXP-0102** | **ReBAR / Pinned Zero-Copy Cold Expert Streaming** | On consumer PCs with Resizable BAR, stream rare cold experts directly from pinned RAM via PCIe without interrupting GPU-resident layers. |
