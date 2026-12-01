# kata — MoE routing

**Audience:** contributor, AI agent.
**Source of truth:** `src/model.cpp:168-174` (`moe_accumulate`), `src/model.cpp:1050-1162` (`moe_ffn` decode), `src/model.cpp:1423-1536` (`moe_ffn_rows` prefill), `src/model.cpp:912-931` (`mm_batch`), `src/model.cpp:2533-2545` (config + caps), `src/model.cpp:2579`, `src/model.cpp:2611-2616` (layer flags/tensors), `src/hip/hip_backend.cpp:444-463`, `src/hip/hip_kernels.hip:2203-2240` (`moe_prefill_route_topk_kernel`) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Model

lfm2moe uses top-k routing over `n_expert` experts with **no shared expert**. `shared_expert`, `shard_up`, `ffn_gate_shexp`, `moe_layer_freq` and `moe_dense_interval` appear in no source file (repo-wide grep: zero hits), and there is no dense-interval knob: `L.moe` is decided by tensor presence, `L.moe = !is_qwen35 && (f.find("blk.N.ffn_gate_inp.weight") != nullptr)` (`model.cpp:2579`). qwen35 has no MoE at all — `n_expert`, `n_expert_used`, `n_ff_exp` are forced to 0 (`model.cpp:2524`).

| config key | field | required |
|---|---|---|
| `lfm2moe.expert_count` | `n_expert` | yes (`model.cpp:2533`) |
| `lfm2moe.expert_used_count` | `n_expert_used` | yes (`model.cpp:2534`) |
| `lfm2moe.expert_feed_forward_length` | `n_ff_exp` | yes (`model.cpp:2535`) |
| `lfm2moe.expert_gating_func` | `sigmoid_gate = (value == 2)` | optional, default false (`model.cpp:2539`) |
| `blk.N.ffn_gate_inp.weight` | router matrix `L.gate_inp` | per MoE layer (`model.cpp:2612`) |
| `blk.N.exp_probs_b.bias` | ranking bias `L.exp_probs_b` | per MoE layer (`model.cpp:2613`) |
| `blk.N.ffn_{gate,up,down}_exps.weight` | stacked expert slabs | per MoE layer (`model.cpp:2614-2616`) |

Load-time validation: `n_expert_used == 0 || > n_expert` → `kata: invalid n_expert_used: N` (`hip_kernels.hip:2542-2543`); `n_expert_used > 16` → `kata: n_expert_used exceeds supported maximum (16): N` (`hip_kernels.hip:2544-2545`). The 16 cap is not decorative: `d_sel.resize(n_expert)` and the scratch arrays are `float[16]`/`uint32_t[16]` (`hip_kernels.hip:1062`, `hip_kernels.hip:2215-2216`), and the GPU kernels use `ce[16]`/`cw[16]` (`hip_kernels.hip:2226-2227`) with `moe_gpu_layer` throwing above 16 active / 256 total (`hip_backend.cpp:446-449`).

## Routing arithmetic (three call sites, one rule)

```
prob[e] = sigmoid_gate ? 1/(1+exp(-logit[e])) : logit[e]
rank_key[e] = prob[e] + exp_probs_b[e]        // bias participates in selection only
top-k by rank_key, descending, via std::partial_sort
w[i] = prob[sel[i]]                            // unbiased prob, bias excluded
wsum = sum_i w[i];  if (wsum < 2^-14) wsum = 2^-14
weight[i] = w[i] / wsum
```

| site | router GEMV | ranking | normalisation |
|---|---|---|---|
| decode, CPU (`model.cpp:1052`) | `gemv_f32(n_expert, n_embd, ...)` | sigmoid `model.cpp:1055-1056`, bias `model.cpp:1063`, `partial_sort :1064-1065` | `model.cpp:1077-1080` |
| prefill, CPU (`model.cpp:1428`) | `gemm_f32_mt(m, n_expert, n_embd, ...)` | `model.cpp:1438-1440` | `model.cpp:1442-1447` |
| decode, GPU placement (`model.cpp:2180`) | `gpu->gemv_f32` if `router == Gpu`, else CPU `gemv_f32` (`model.cpp:2190`) | `model.cpp:2201-2205` | `model.cpp:2207-2213` |

`wsum` is clamped to `6.103515625e-5f` = 2^-14 (`model.cpp:1080`, `model.cpp:1443`, `model.cpp:2213`), the shared floor for all three paths. The source comment at `model.cpp:1058` states the rule ("Selection uses probs + bias; the weight comes from the unbiased prob."): the bias is added only to the comparison key (`model.cpp:1063`), never to a weight — changing that changes token output.

The prefill loop is per-token (`model.cpp:1435-1448`) and its `partial_sort` is per token, so it is the serial part of routing; the GPU device-side route (`moe_prefill_route_topk_kernel`, `hip_kernels.hip:2203`) replaces it with a 64-256-thread-per-token kernel plus a scan and a scatter (`hip_kernels.hip:4610`, launcher body to `hip_kernels.hip:4626`).

## Decode hot path (CPU)

```mermaid
flowchart TD
  A["norm_out -> quantize_row_q8_K<br/>model.cpp:1107-1108"] --> B["router gemv_f32 model.cpp:1052"] --> C["sigmoid (optional) model.cpp:1055-1056"]
  C --> D["bias-add + partial_sort top-16 model.cpp:1063-1065"] --> E["weights / wsum clamp model.cpp:1077-1080"]
  E --> F["slab pointers wgu[2*nu] model.cpp:1101-1106"]
  F --> G["mm_batch(t_ge==t_ue ? 2*nu : nu x1) model.cpp:1121-1128"]
  G --> H["silu_mul + per-slot quantize_row_q8_K model.cpp:1137-1143"]
  H --> I["mm_batch(t_de, nu) model.cpp:1152"] --> J["moe_accumulate w[i]/wsum model.cpp:168-174"]
```

Expert slabs are strided, not gathered. `sb_g = n_ff_exp * n_embd / QK_K * ggml_type_size(t_ge)`, `sb_u` and `sb_d` likewise (`model.cpp:1097-1099`; prefill repeats the computation at `model.cpp:1487-1489`), and expert `e`'s matrix starts at `base + e * sb_*` (`model.cpp:1103-1105`). Because the expert weights all consume the **same** quantised activation, gate+up go out as `2 * nu` matrices in one pool wake-up when `t_ge == t_ue` (`model.cpp:1121-1122`); mixed types degrade to `nu` calls of 1 (`model.cpp:1124-1127`). The down projection cannot share: each expert has its own `aq_down` slot, `n_ff_exp / QK_K` blocks each (`model.cpp:1141-1143`), so it is one `mm_batch` with per-slot `x` pointers (`model.cpp:1152`).

`mm_batch` throws above 32 (`kata: mm_batch batch size exceeds maximum of 32`, `model.cpp:915`) and the stack arrays are `const block_q4_K * wp[32]` (`model.cpp:918`, `model.cpp:922`), so `2 * n_expert_used <= 32` — the 16-expert cap and the 32-batch cap are the same constraint.

## Prefill hot path (CPU): pair packing

1. Router GEMM over `m` rows: `gemm_f32_mt(m, n_expert, n_embd, ...)` (`model.cpp:1428`), then sigmoid in place (`model.cpp:1430-1431`).
2. Per-token top-k, recording `choices[t*nu + i] = {expert, prob/wsum}` and `m_counts[e]++` (`model.cpp:1444-1448`).
3. Linear counting sort: prefix sums into `m_offsets`, copy to `m_head` (`model.cpp:1461-1467`), then emit `(expert, token, weight)` pairs bucketed by expert (`model.cpp:1469-1475`).
4. Per non-empty bucket: gather + quantise the bucket's rows (`q8_rows_gather_mt`, `model.cpp:1501`), gate+up in one fused call when both are q4_K (`gemm_q4_K_q8_K_mt2`, `model.cpp:1504-1510`), `silu_mul_mt` (`model.cpp:1517`), re-quantise (`q8_rows_mt`, `model.cpp:1518`), down via `mmn` on the expert slice (`model.cpp:1521`), then `scatter_add` into the `pexpacc` accumulator with the router weights (`model.cpp:1525`).
5. `pexpacc` → `pffn_out` is one `memcpy` of `m * n_embd * sizeof(float)` = 4.5 MB at ubatch 544 (`model.cpp:1534-1536`).

The bucket count `moe_buckets` and `moe_pairs` are reported by the `[moe]` profile line (`model.cpp:1154`, `model.cpp:1528-1529`, `model.cpp:2469-2472`). The bucket glue is threaded because it was single-threaded and cost 1.03 s of a 3.18 s prefill — 64 buckets/layer x 38 layers at ~425 us of serial work each (`model.cpp:1205-1208`). The gather-into-quantiser fusion removed one copy of every expert input: 544 tokens x 38 layers x 4 experts = 660 MB of `memcpy` (`model.cpp:1193-1196`). Per-expert scratch is sized to one bucket (`ubatch` rows), not `ubatch * n_expert_used`, saving ~160 MB (`model.cpp:462-463`).

## GPU paths

| path | condition | shape |
|---|---|---|
| whole-layer device MoE | `all_exp_on_gpu && router == Gpu && supports_device_moe()` (`model.cpp:2154-2156`) | `moe_gpu_layer` (`model.cpp:2157-2170`), device-side route + expert GEMV + scatter |
| experts on CPU | `placement.resolved.experts != Gpu` (`model.cpp:2171`) | D2H norm → CPU `moe_ffn` → H2D ffn_down (`model.cpp:2172-2174`) |
| split experts | else (`model.cpp:2175`) | per-token `gl.exp_on_gpu[e]` partition into `gpu_idx[16]`/`cpu_idx[16]` (`model.cpp:2215-2229`) |

In the split path the GPU side batches the `n_gpu` experts as pointer-batched GEMMs (`gpu_mm_ptrs` for gate, up, then down, `model.cpp:2251-2257`), SiLU + `quantize_q8_K` per slot on device (`model.cpp:2253-2256`), and `moe_weighted_sum` folds them (`model.cpp:2258`) — that call throws if `count > 16` (`hip_backend.cpp:437-439`). The CPU side normalises by `wsum` inside `moe_accumulate` (`model.cpp:2298`), the GPU side pre-normalises `gpu_w[i] = w_all[i]/wsum` (`model.cpp:2222`); GPU weights are `w_all[i]/wsum` while CPU weights stay raw `w_all[i]` — that asymmetry is intentional and load-bearing (`model.cpp:2222` vs `model.cpp:2226`).

Device-side MoE prefill (`moe_prefill_route` → `moe_prefill_gemm` → `moe_prefill_gate_up_silu`) is gated on the same `all_exp_on_gpu && router == Gpu && supports_device_moe()` test in `prefill_gpu` (`model.cpp:1747-1748`), and its launcher returns without launching when `m`, `n_expert` or `n_expert_used` is 0 (`hip_kernels.hip:4610-4611`).

## Routing observability

`routing_record_start()` arms a flat buffer; `forward()` appends `n_moe_layer * n_expert_used` slots per step pre-filled with `0xffffffffu` (`model.cpp:2419-2421`) and each MoE layer writes its own slice, `rec.data() + rec.size() - n_moe_layer*nu + rec_moe_index*nu` (`model.cpp:1072-1075`). `routing_record_take()` drops any step still containing the sentinel (`model.cpp:2754`). `n_moe_layer` is counted **after** `L.moe` is assigned (`model.cpp:2623-2628`); counting it earlier produced 0 and silently emitted nothing (EXP-0078).

Heat counters are `n_layer * n_expert` and are only written while non-empty (`model.cpp:1068-1070` decode, `model.cpp:1456-1459` prefill); `heatmap_take()` clears them, so the feed to `Placement::expert_heat` is per-window (`model.cpp:2762-2767`).

## Invariants

1. `n_expert_used <= 16` at load (`model.cpp:2544`) and in every kernel gate (`hip_backend.cpp:437`, `hip_backend.cpp:447`, `hip_kernels.hip:2226-2227`); `2 * n_expert_used <= 32` for `mm_batch` (`model.cpp:915`).
2. `prob` must be computed before the bias is added, and the bias must not reach the weights (`model.cpp:1063` vs `model.cpp:1078`).
3. `wsum` floor is exactly 2^-14 in all three sites — keep them identical (`model.cpp:1080`, `model.cpp:1443`, `model.cpp:2213`).
4. Slab stride uses `ggml_type_size(t_*)` of **that** matrix; gate/up/down may have different types, and `mm_batch`'s single-type fast path requires `t_ge == t_ue` (`model.cpp:1121`).
5. `t_ge`/`t_ue`/`t_de` must be 12 or 14 to reach the CPU kernels via `mmn`/`gemv_quant` (`model.cpp:76`, `model.cpp:1185`).
6. `exp_probs_b.bias` is required per MoE layer (`model.cpp:2613`); a model without it fails at load, not at routing.
7. Prefill's `pexpacc` must be zeroed before the bucket loop (`model.cpp:1485`) — it is an accumulator, not a buffer.
8. No shared expert, no dense-interval knob: adding one requires new GGUF keys and new `L.moe` logic (`model.cpp:2579`), not a config flag.

**What to update when you change this:** the routing block at `model.cpp:1052-1083` (and its two mirrors at `model.cpp:1428-1447`, `model.cpp:2180-2213`), the 16 and 32 caps, the slab stride formulas (`model.cpp:1097-1099`, `model.cpp:1487-1489`), and the GPU MoE gates in `hip_backend.cpp:437-463`.
