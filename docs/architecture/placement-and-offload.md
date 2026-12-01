# kata — placement and CPU/GPU offload

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/placement.h:10-90` (`Device`, `KvDtype`, `DeviceCaps`, `ModelMemoryProfile`, `Placement:41-60`, `PlacementPlan:63-78`), `src/placement.cpp:13-216` (`AUTO_VRAM_HEADROOM_BYTES`, `PlacementPlan::describe:36-49`, `validate_placement:51-91`, `resolve_placement:93-216`), `src/model.cpp:2636-2678` (profile build), `src/model.cpp:544-791` (upload + residency), `src/model.cpp:2066-2104` and `src/model.cpp:2152-2305` (offload execution), `tools/kata_place.cpp:1-14` (residency rationale) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

Decide **which device each tensor class lives on**, once, at load. The engine does not stream weights per token: at ~16 GB/s a 6.1 MB expert costs 0.4 ms and one token activates 152 of them, so an expert lives permanently on one device and the token is routed to it (`tools/kata_place.cpp:3-6`). Offload is therefore per-layer **activation** movement, never weight movement. The tool prices that policy from real routing data using a measured 73.5 GB/s CPU ceiling (`tools/kata_place.cpp:8-12`).

## Knobs

| field | meaning | default | line |
|---|---|---|---|
| `fixed` | norms, attention, shortconv, dense FFN, `token_embd`/lm_head | `Cpu` | `placement.h:42` |
| `kv` | KV cache | `Cpu` | `placement.h:43` |
| `experts` | MoE expert pool | `Cpu` | `placement.h:44` |
| `experts_on_gpu` | how many experts; 0 = all that fit | 0 | `placement.h:46` |
| `gpu_experts_pct` | `[0, 100]` share, used when `experts_on_gpu == 0` | 0.0 | `placement.h:48` |
| `expert_bitmap` | explicit `[n_moe_layers * n_experts_per_layer]`, 1 = GPU | empty | `placement.h:50` |
| `expert_heatmap` | routing counts used to fill `expert_bitmap` with the hottest that fit | empty | `placement.h:53` |
| `router` | routing GEMV | `Cpu` | `placement.h:55` |
| `auto_place` | fill VRAM up to `vram_budget_bytes` (or free VRAM) | false | `placement.h:57` |
| `vram_budget_bytes` | explicit ceiling; 0 = free VRAM minus headroom | 0 | `placement.h:59` |

`PlacementPlan` (`placement.h:63-78`) is the resolved plan with exact accounting: `fixed_vram_bytes`, `kv_vram_bytes`, `experts_vram_bytes`, `scratch_vram_bytes`, `experts_on_gpu_count`, `vram_required_bytes`, and `uses_gpu()` — true if any of the four fields is GPU (`placement.h:72-75`). `describe()` prints `placement=cpu-only` when nothing is on GPU, else `placement=hybrid fixed=… kv=… experts=…(N) router=… vram=…MiB` (`placement.cpp:36-49`), surfaced as `Model::placement_summary()` (`model.cpp:2727`). There is no per-field reason string; the plan is numbers.

Env entry points, all read in `resolve_config` and never in a hot path (`config.cpp:32-46`): `KATA_GPU_AUTO` → `auto_place`, `KATA_VRAM_MB` → `vram_budget_bytes`, `KATA_GPU_FIXED`, `KATA_GPU_KV`, `KATA_GPU_EXPERTS=<count>` → `experts=Gpu` + `experts_on_gpu=count`, `KATA_GPU_ROUTER`.

## Validation: seven throws

`validate_placement` (`placement.cpp:51-91`) is called at the end of both `resolve_placement` branches (`placement.cpp:173`, `placement.cpp:214`). It throws `std::runtime_error` with a `kata placement: ` prefix; it never warns and never downgrades.

| # | condition | message | line |
|---|---|---|---|
| 1 | `uses_gpu() && !caps.available` | `GPU placement requested, but no GPU device is available` | `placement.cpp:55-57` |
| 2 | `expert_bitmap.size() != total_experts()` | `expert_bitmap size (N) does not match model total experts (M)` | `placement.cpp:59-63` |
| 3 | `experts == Gpu && experts_on_gpu_count > total_experts()` | `experts_on_gpu (N) exceeds model total experts (M)` | `placement.cpp:65-69` |
| 4 | `gpu_experts_pct < 0 || > 100` | `gpu_experts_pct must be in [0, 100]` | `placement.cpp:71-73` |
| 5 | `router == Gpu && experts != Gpu` | `GPU router requires experts on GPU (EXP-0088)` | `placement.cpp:75-78` |
| 6 | `vram_budget_bytes > 0 && vram_required_bytes > vram_budget_bytes` | `required VRAM (N MiB) exceeds configured vram_budget_bytes (M MiB)` | `placement.cpp:80-84` |
| 7 | `uses_gpu() && vram_required_bytes > caps.free_vram_bytes` | `required VRAM (N MiB) exceeds available device VRAM (M MiB)` | `placement.cpp:86-90` |

Condition 5 encodes EXP-0088, recorded at the field itself: a GPU router is "only meaningful on GPU when experts are on GPU" (`placement.h:54`). There is no clamp and no implicit CPU fallback anywhere in this file — the only writes to `resolved` are the explicit assignments in `resolve_placement`.

## Auto resolution order

```mermaid
flowchart TD
  A[auto_place] --> B{caps.available}
  B -->|no| C["all four = Cpu, experts_on_gpu=0,<br/>bitmap cleared, early return<br/>placement.cpp:101-109"]
  B -->|yes| D["budget = vram_budget_bytes, else<br/>free_vram - headroom (min 0);<br/>if budget set: min(budget, free_vram)<br/>placement.cpp:112-119"]
  D --> E["scratch reserved first, only if it fits<br/>placement.cpp:122-127"]
  E --> F{"P1 remaining >= fixed_bytes"}
  F -->|yes| G["fixed = Gpu, placement.cpp:130-133<br/>comment: ~674 MB on LFM2.5 -> ~2.5x"]
  F -->|no| H["fixed = Cpu placement.cpp:135"]
  G --> I{"P2 remaining >= kv_bytes()"}
  I -->|yes| J["kv = Gpu placement.cpp:140-143"]
  I -->|no| K["kv = Cpu placement.cpp:145"]
  J --> L{"P3 total_exp>0 && expert_bytes>0 &&<br/>remaining >= expert_bytes"}
  L -->|yes| M["fit = min(total_exp, remaining/expert_bytes)<br/>experts = Gpu, router = Gpu, placement.cpp:151-156"]
  L -->|no| N["experts = Cpu, experts_on_gpu = 0,<br/>router = Cpu, placement.cpp:166-168"]
  M --> O{"fit < total_exp && bitmap empty &&<br/>heatmap.size() == total_exp"}
  O -->|yes| P["partial_sort order by heatmap desc, placement.cpp:160-161<br/>bitmap set for the top fit, :162-163"]
  O -->|no| Q[no bitmap built]
  P --> R["vram_required = sum of the four, placement.cpp:171-172"]
  Q --> R
  R --> S["validate_placement placement.cpp:173"]
```

The "expert" unit is `profile.expert_bytes` = one `(gate + up + down)` slab (`placement.h:30-31`), and `total_experts() = n_moe_layers * n_experts_per_layer` (`placement.h:36`), so a count of N means N slabs spread over all MoE layers. A heatmap ranking is **descending by count only** — no id tie-break, so the order among equal counts is the partial_sort's (`placement.cpp:160-161`). The explicit mode has the identical ranking block for a partial placement (`placement.cpp:196-204`).

Expert count selection in explicit mode, in precedence order: `expert_bitmap` → `count_bitmap_gpu` (`placement.cpp:186-187`, helper `placement.h:19-25`), else `experts_on_gpu` (`placement.cpp:188-189`), else `floor(total_exp * gpu_experts_pct / 100)` (`placement.cpp:190-192`), else all (`placement.cpp:193-194`). Scratch VRAM is booked for any GPU use in explicit mode (`placement.cpp:208-210`), unlike auto, where it is booked only if it fits.

## Headroom

`AUTO_VRAM_HEADROOM_BYTES` = 1536 MiB on `_WIN32`, 128 MiB elsewhere (`placement.cpp:13-17`), reserved so driver allocations, scratch buffers and Windows WDDM desktop reservations do not trigger eviction (`placement.cpp:11-12`). It is subtracted only when `vram_budget_bytes == 0` (`placement.cpp:113-116`); an explicit budget is clamped to `free_vram_bytes` and gets no headroom (`placement.cpp:118`).

## Where the plan becomes residency

`Model::load` builds `ModelMemoryProfile` from real GGUF byte sizes **before** allocating, so placement is resolved loudly (ADR 0002 rule 2, `model.cpp:2634-2678`):

| profile field | computation | line |
|---|---|---|
| `kv_bytes_per_token` | `n_attn_layers * 2 * (bytes per head_dim + scale bytes)`, dtype-aware | `model.cpp:2645-2651` |
| `scratch_bytes` | conv state + 16 MiB decode + prefill_fixed + prefill_moe + rope table | `model.cpp:2652-2662` |
| `expert_bytes` | expert tensors summed and divided by `n_expert`, then by `n_moe_layer` | `model.cpp:2670-2671`, `model.cpp:2676` |
| `fixed_bytes` | every non-expert tensor, at **repacked** size when repack is on | `model.cpp:2665-2673` |

Expert tensors are recognised by the substrings `ffn_gate_exps.weight`, `ffn_up_exps.weight`, `ffn_down_exps.weight` (`model.cpp:2667-2669`). `resolve_placement` is called with `gpu->device_caps()` (`model.cpp:2677-2678`), then `alloc()` and `alloc_gpu()` (`model.cpp:2680-2681`). `alloc_gpu` returns immediately when `!placement.uses_gpu()` and throws when placement resolved GPU with no backend (`model.cpp:544-546`).

Residency is decided in `alloc_gpu`: per (MoE layer, expert) the flag is `expert_bitmap[moe_idx*n_expert + e]` when a bitmap exists, else the flat index `< experts_on_gpu_count` (`model.cpp:685-689`) → `gl.exp_on_gpu[e]` (`model.cpp:689`); `gl.all_exp_on_gpu = (layer_gpu_count == n_expert)` (`model.cpp:745`); `all_moe_on_gpu` requires every MoE layer to be fully resident (`model.cpp:788-792`). GPU router uploads the router weights (`model.cpp:653`). No allocation, upload, repack, or free happens on the per-token path.

## Activation movement on the decode hot path

| case | per-token movement | source |
|---|---|---|
| `fixed=Gpu, kv=Gpu` | none for attention: `write_kv` + `attn_decode` on device | `model.cpp:2066-2082` |
| `fixed=Gpu, kv=Cpu` | 3 D2H (q,k,v) + 1 H2D (attn_out) per attention layer; `write_kv_head_major` + `attention_decode_grouped_mt` on CPU | `model.cpp:2083-2104` |
| `fixed=Gpu, experts=Cpu` | 1 D2H (norm_out) + 1 H2D (ffn_down) per MoE layer, CPU `moe_ffn` between | `model.cpp:2171-2174` |
| `fixed=Gpu, experts=split` | router on the chosen side; GPU experts via `gpu_mm_ptrs` ×3 + `moe_weighted_sum`, CPU experts via `mm_batch` + `moe_accumulate`, then one H2D or a `vec_add` | `model.cpp:2175-2305` |
| `fixed=Cpu` | pure CPU forward, GPU untouched | `model.cpp:544-546`, `model.cpp:1888-1890` |

The split is per token: `gl.exp_on_gpu[e]` partitions the top-`nu` selection into `gpu_idx[16]`/`cpu_idx[16]` (`model.cpp:2215-2229`). GPU weights are pre-normalised `w_all[i]/wsum` (`model.cpp:2222`) and CPU weights stay raw, normalised later by `moe_accumulate` (`model.cpp:2226`, `model.cpp:2298`). When the router is on GPU, `norm_out` is downloaded **before** queuing GPU expert kernels so the CPU experts overlap (`model.cpp:2182-2185`). CUDA-graph decode is gated on `fixed == Gpu` (`model.cpp:2369`).

`Model::verify_drafts` requires `fixed`, `kv`, `router` on GPU **and** `all_moe_on_gpu` before the GPU speculative path, and falls back to a CPU argmax loop otherwise (`model.cpp:2861-2873`).

## Heatmap feed

`Model::heatmap_start()` zeroes `n_layer * n_expert` counters (`model.cpp:2729-2732`); decode and prefill add counts only while the vector is non-empty (`model.cpp:1068-1070`, `model.cpp:1456-1459`). `heatmap_take()` returns and **clears** (`model.cpp:2762-2767`), so the vector handed to `Placement::expert_heatmap` is a per-window sample — matching `expert_heatmap.size() == total_experts()` is what enables ranking (`placement.cpp:157`, `model.cpp:197`).

## Invariants

1. Placement is resolved exactly once, from the real GGUF byte profile, at `model.cpp:2636-2678`; nothing re-places mid-run.
2. `validate_placement` has exactly two callers, both inside `resolve_placement` (`placement.cpp:173`, `placement.cpp:214`) — a `PlacementPlan` built by hand is never validated.
3. Weight residency is permanent: `exp_on_gpu[e]`/`all_exp_on_gpu` are computed at load (`model.cpp:685-745`) and the decode path only reads them.
4. `router == Gpu` implies `experts == Gpu`; the reverse is not required.
5. Any GPU field implies a GPU: non-HIP builds return `nullptr` from `gpu_backend()` (`backend.cpp:301-307`), and `alloc_gpu` throws (`model.cpp:546`).
6. `vram_required_bytes` is the sum of exactly four components (`placement.cpp:171-172`, `placement.cpp:212-213`); adding a GPU buffer without booking it makes condition 7 dead.
7. `experts_on_gpu_count` is derived, not requested: it comes from the bitmap, the count, the percentage, or all (`placement.cpp:186-194`), and condition 3 checks it against `total_experts()`.

**What to update when you change this:** every row of the validation table (`placement.cpp:51-91`), the headroom constants (`placement.cpp:13-17`), the auto priority order and the expert-count precedence (`placement.cpp:100-206`), the `ModelMemoryProfile` sizing (`model.cpp:2636-2678`), the residency mapping (`model.cpp:685-745`, `model.cpp:788-792`), and any new per-token transfer (`model.cpp:2066-2104`, `model.cpp:2152-2305`).
