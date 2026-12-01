# kata — KV cache and per-layer state

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/attn.h:35-99` (`VQ_BLK`, `kvq_gate`, `write_kv_head_major`), `src/quant.cpp:299-314` (`quantize_row_i8`), `src/attn.cpp:414-454` (`v_group_q8`), `src/attn.cpp:560-577`, `src/attn.cpp:620-634`, `src/model.cpp:369-382` (alloc), `src/model.cpp:994-1038` (decode attention), `src/model.cpp:1355-1405` (prefill attention), `src/model.cpp:2066-2104` (GPU KV), `src/model.cpp:2688-2724` (`reset`, conv snapshot), `src/model.cpp:2827-2852` (`truncate`) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

Cache K and V per attention layer so decode reads the whole history once per head instead of recomputing it, and keep the shortconv (and GDN, on GPU) rolling state that a causal convolution cannot derive from the cache.

## CPU layout: one flat head-major vector

```mermaid
flowchart LR
  subgraph v_cache["std::vector&lt;float&gt; v_cache / k_cache (model.cpp:372,376)"]
    direction TB
    L0["layer 0"] --> H0["kv head 0: pos 0..n_ctx-1 x head_dim"] --> H1["kv head 1: ..."] --> L1["layer 1: ..."]
  end
```

| fact | value | source |
|---|---|---|
| allocation | `n_layer * n_ctx * (n_head_kv * head_dim)` floats, `k_cache` then `v_cache` | `model.cpp:372`, `model.cpp:376` |
| element addressing | `(h * n_ctx + pos) * head_dim + d`, base = layer `* n_ctx * kv` | `model.cpp:997-1004`, `model.cpp:1357-1358` |
| published strides | `stride_pos = head_dim`, `stride_head = n_ctx * head_dim` | `model.cpp:1022-1023`, `model.cpp:2095-2096` |
| prefill passes the same strides | `attention_prefill_mt(..., head_dim, n_ctx * head_dim)` | `model.cpp:1392-1394` |
| stride 0 means position-major | `pos_stride = n_kv_heads*head_dim`, `head_stride = head_dim` | `prefill.cpp:26-31` |
| writer | `write_kv_head_major` (`attn.h:88-99`), used by decode and prefill | `model.cpp:1375`, `model.cpp:2089` |

Head-major is the shipped layout: one kv head is a contiguous stream, which took the same walk from 45 to 75 GB/s (EXP-0045, `attn.h:24-29`). Position-major is only the `stride == 0` default in `attn.h:29-30` / `prefill.cpp:26-31`; the engine always passes the head-major pair.

**ADR-0001 (tiled K + head-major V, one buffer) was never implemented.** `docs/adr/0001-kv-layout-tiled-transposed.md:3` reads `Status: **SUPERSEDED before implementation**`, and `write_kv_tiled` appears in no source file (repo-wide grep: zero hits). Do not describe the cache as tiled.

## CPU int8 V cache (V only, opt-in, off by default)

| item | detail | source |
|---|---|---|
| switch | `cfg.kv_int8_min_kv`, env `KATA_KVQ`; 0 = off | `config.h:25-27`, `config.cpp:21`, `model.cpp:370` |
| threshold | engaged when `a.n_kv = pos + 1 >= min_kv` | `attn.h:45-52` |
| block | `VQ_BLK = 32` | `attn.h:43` |
| codes | `std::vector<int8_t> v_q`, same element count as `v_cache` | `model.cpp:222`, `model.cpp:378` |
| scales | `std::vector<uint16_t> v_scale`, one f16 per 32 codes, **separate array** of length `v_q.size()/32` | `model.cpp:223`, `model.cpp:379` |
| quantiser | `quantize_row_i8`: per 32 values `amax`, `d = amax>0 ? amax/127 : 1`, stored as `f32_to_f16(d)`, codes `lrint(x/d)` clamped ±127 | `quant.cpp:299-314` |
| kernel | `v_group_q8<G=4,NZ>`, `target("avx512f,avx512vl,avx512bw,fma")`, block scale folded into the probability once per 32 values | `attn.cpp:414-454`, `attn.cpp:433-439` |
| reachability | only from `attention_decode_avx2_grouped_range`, entered when ISA is Avx512/Avx512Vnni and `g==4 && hd%16==0 && hd<=64`; the int8 pick is `a.v_q != nullptr && hd % VQ_BLK == 0` | `attn.cpp:625-634`, `attn.cpp:496`, `attn.cpp:560-566` |
| measured | kernel alone 0.72-0.74x (EXP-0047); whole token 31.5 → 28.8 ms at 16k (EXP-0050b) | `model.cpp:1018-1020`, `model.cpp:224-228` |
| int4 CPU path | does not exist: no int4 quantiser, no int4 attention kernel | `quant.h:19`, `attn.h:31-36` |

Only **decode** writes the int8 arrays: the `if (v_int8_min_kv > 0)` guard is inside the per-head decode loop (`model.cpp:1007-1011`), the arrays are only allocated under that same guard (`model.cpp:377-380`), and the prefill attention signature takes no int8 arguments at all (`prefill.h:20-34`, `model.cpp:1392-1394`). A run that prefills then decodes therefore reaches the int8 kernel on positions the prefill did not quantise — the source notes the float32 cache "is allocated but never written in decode" as the paired shortcut (`model.cpp:373-375`).

`kvq_gate` (`attn.h:45-52`) sets `a.n_kv = pos + 1` first, then sets `a.v_q = v_q + base_off` and `a.v_scale = v_scale + base_off / VQ_BLK`; it never touches `a.v_cache`. It must be called **after** the position is known and **before** `attention_decode_grouped*` reads `n_kv`: EXP-0050 found the gate reading `a.n_kv` before that field was assigned, so int8 never engaged and two experiments silently compared float against float (`attn.h:39-42`). The scale offset uses `base_off / VQ_BLK` (`attn.h:50`), matching the decode quantiser's `(base_off + voff) / VQ_BLK` (`model.cpp:1010`).

```mermaid
flowchart TD
  A[attention_decode_grouped attn.cpp:620] --> B{"cpu_isa == Scalar"}
  B -->|yes| C[attention_decode_ref]
  B -->|no| D{"cpu_isa == Avx2"}
  D -->|yes| E["per-head AVX2, v always f32<br/>int8 V unreachable, ~2x slower at long context"]
  D -->|no| F{"g==4 && hd%16==0 && hd<=64<br/>attn.cpp:496"}
  F -->|no| G["per-head AVX-512, v f32<br/>sliced call returns without writing"]
  F -->|yes| H{"a.v_q != nullptr && hd % 32 == 0<br/>attn.cpp:560"}
  H -->|yes| I["v_group_q8 attn.cpp:415"]
  H -->|no| J["v_group f32 attn.cpp:380"]
```

## GPU KV cache

| dtype | bytes per element | scales | notes |
|---|---|---|---|
| Fp32 | 4 | none | `KvDtype::Fp32` (`device.h:10-15`) |
| Fp16 | 2 | none | auto-selected when `head_dim > 64` and Int8/Int4 requested (`model.cpp:2525-2527`) |
| Int8 | 1 | f16, 1 per 32 values | `scale = amax/127` (`hip_kernels.hip:2767-2768`) |
| Int4 | 0.5 (packed pairs, `+8` bias, low nibble = even index) | f16, 1 per 32 values | `scale = amax/7`, clamp ±7 (`hip_kernels.hip:2744-2759`) |

Allocation is per attn layer, K and V in separate buffers, head-major (`model.cpp:553-564`): `kv_bytes = n_attn_layers * n_ctx * kv * bytes_per_elem` (Int4 uses `kv/2`), scales `n_attn_layers * n_ctx * (kv/32) * sizeof(uint16_t)`. Addressing at use time: `kv_off = attn_idx * n_ctx * (kv_stride >> 1)` for Int4, else `... * bytes_per_elem` (`model.cpp:2067-2071`); scale offset `attn_idx * n_ctx * (kv_stride / 32)` (`model.cpp:2073-2078`). `gpu_kv_dtype` defaults to Int8 (`config.h:40-41`).

The dtype is validated at allocation size only; the placement memory profile uses the same formula (`model.cpp:2645-2651`), so a mismatch between the two silently under-allocates.

## Shortconv state

| item | detail | source |
|---|---|---|
| shape | `conv_state[n_layer][l_cache - 1][n_embd]` f32, decl `model.cpp:230` | `model.cpp:382` |
| contents | the `bx = b * x` history of the previous `d_conv` positions | `shortconv.cpp:120`, `shortconv.cpp:135` |
| `d_conv` | `l_cache - 1` (tap count), `l_cache` from `lfm2moe.shortconv.l_cache`, default 3 | `model.cpp:946`, `model.cpp:2538` |
| decode update | ring shift `h0 = h1; h1 = bxe`, i.e. `hist[j] = hist[j+1]` then `hist[d_conv-1] = bxe` | `shortconv.cpp:138-139`, `shortconv.cpp:148-149` |
| conv weight | AoS `w[e*l_cache + t]` in the GGUF; SoA `L.conv_soa[t*n_embd + e]` built once at load | `model.cpp:2599-2607` |
| prefill state carry | `seq = [history][chunk bx]`, tail `m..m+d_conv` becomes the next history | `model.cpp:1309-1331` |
| GPU | `gpu_conv_state` = `n_layer * (l_cache-1) * n_embd` floats + `gpu_conv_snap` | `model.cpp:582-584` |
| GDN (GPU only) | conv hist `n_gdn*(ssm_d_conv-1)*conv_dim`, state `n_gdn*ssm_dt_rank*ssm_d_state^2` | `model.cpp:577-578` |

The SoA copy at load is required, not an optimisation: `shortconv_step_soa` reads taps as `kern_soa[t*nc + e]` — for `d_conv == 2`, `ks0 = kern_soa`, `ks1 = kern_soa + nc`, `ks2 = kern_soa + 2*nc` (`shortconv.cpp:113-115`, `shortconv.cpp:124-126`), and the generic tail as `kern_soa[j*nc + e]` (`shortconv.cpp:145-146`) — while the GGUF stores `w[e*l_cache + t]`, the layout the prefill kernel indexes (`shortconv_conv`, `shortconv.cpp:21`, `shortconv.cpp:33-38`, `shortconv.cpp:46`). The two kernels therefore take opposite layouts: decode is called with `L.conv_soa` (`model.cpp:951-952`, `shortconv.h:21-23`) and prefill is called with the **raw AoS** `L.conv` (`model.cpp:1326-1327`). Passing the wrong one to either is silent, because both are `const float *`.

## Rollback: truncate, snapshot

`truncate(st, pos)` refuses to move forward (`kata: cannot truncate forward`, `model.cpp:2829`) and touches only the conv state: KV slots past `pos` are never read because attention uses `n_kv = pos + 1` (`model.cpp:2832-2833`). Cheap rollback requires the per-chunk `conv_seq` snapshot, sized `n_layer * (ubatch + (l_cache - 1)) * n_embd` (`model.cpp:233`, `model.cpp:436`), written in `shortconv_rows` **after** the history copy (`model.cpp:1324-1325`; snapshotting earlier saved the previous layer's leftovers, max|diff| 12.4, `model.cpp:1319-1323`). A truncate outside `[conv_seq_pos0, conv_seq_pos0 + conv_seq_rows]` throws `kata: truncate outside the last chunk is unsupported` (`model.cpp:2835-2849`).

`save_conv_state` / `restore_conv_state` move `n_layer * (l_cache-1) * n_embd` floats, preferring the GPU buffer when it is valid (`model.cpp:2702-2724`); the snapshot has no KV component, so a full replay state is `st.pos` + conv state only.

`Model::reset()` zeroes `k_cache`, `v_cache`, `v_q`, `v_scale`, `conv_state`, and every valid GPU buffer (`gpu_k_cache`, `gpu_v_cache`, `gpu_conv_state`, `gpu_gdn_conv_hist`, `gpu_gdn_state`) — `model.cpp:2688-2700`. It does **not** clear `conv_seq`, so `conv_seq_valid` can outlive a reset: callers reset `st.pos` explicitly (e.g. `model.cpp:2784-2785`).

## Invariants

1. `n_ctx` is the only KV bound; `pos >= n_ctx` throws `kata: context full` before any write (`model.cpp:2416`, `model.cpp:1546`).
2. `head_dim` must be a multiple of 32 for int8/int4 scales (`kv / 32` at `model.cpp:561`, `model.cpp:2649-2650`) and even for Int4 packing (`model.cpp:553-554`); the qwen35 auto-downgrade to Fp16 at `head_dim > 64` is the guard that ships (`model.cpp:2525-2527`).
3. `v_scale` length is `v_q.size() / VQ_BLK` (`model.cpp:380`); indexing scales as `(base_off + voff) / VQ_BLK` (`model.cpp:1010`) is only consistent with that.
4. `n_head_kv` for lfm2moe is **derived** from `attn_k.weight` dims[1] / head_dim (`model.cpp:2560-2568`), and `m.alloc()` — which sizes the cache from `kv = n_head_kv * head_dim` (`model.cpp:366`, `model.cpp:372`) — is only called at `model.cpp:2680`, after that derivation. Any reordering that moves `alloc()` earlier sizes the cache with `n_head_kv == 0`.
5. The int8 V kernel is reachable only inside `attention_decode_avx2_grouped_range`, i.e. ISA is Avx512/Avx512Vnni (never Avx2/Scalar, `attn.cpp:625-634`), `g == 4 && hd % 16 == 0 && hd <= 64` (`attn.cpp:496`), and `a.v_q != nullptr && hd % VQ_BLK == 0` (`attn.cpp:560`). The grouped float path is AVX-512-only and an AVX2 host must take the per-head kernel — the source records SIGILL as the alternative (`attn.cpp:625-629`).
6. Prefill writes KV for all `m` rows **before** `attention_prefill_mt` runs, because row `t` attends to `0 .. n_kv_begin + t` (`prefill.h:8-13`, `model.cpp:1375-1394`).

**What to update when you change this:** the stride pair at `model.cpp:1022-1023` and any new consumer of `AttnArgs`, the int8 gate at `attn.cpp:560-566`, `VQ_BLK` (`attn.h:43`), the GPU KV sizing at `model.cpp:553-564` and `model.cpp:2645-2651`, and the conv-state geometry (`model.cpp:382`, `model.cpp:436`, `shortconv.cpp:138-139`).
