# kata — glossary

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/model.h:10-17,33-74`, `run/kata_run.cpp:42-145`, `include/kata/config.h:20-44`, `include/kata/placement.h:10-78`, `include/kata/attn.h:11-99`, `include/kata/cpu.h:5`, `include/kata/types.h`, `src/model.cpp:2560-2568,2827-2965`, `src/hip/hip_kernels.hip:45-54,3156-3172`, `src/gguf.cpp:234-241` — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

Definitions are the **code** meaning. Where a doc disagrees with the code, the code wins and the conflict is listed in §10. Byte layouts and every `B/elem` figure: `docs/memory-layouts.md`. Flags: `docs/cli-reference.md`.

## 1. Inference phases

| term | meaning | code |
|---|---|---|
| **prefill** | process a chunk of prompt tokens in one batched pass, writing KV for all `m` rows; only the last row's logits are returned by default. `Model::prefill(tokens, n, st)` | `model.h:38-41`, `model.cpp:1887-1916` |
| **decode** | one token in, next-token logits out: `Model::forward(token, st)`; reads the whole KV history. | `model.h:33-35`, `model.cpp:2412-2450` |
| **ubatch** | the prefill chunk width in rows. `Config::ubatch`, 0 → `min(n_ctx, 1024)`; every prefill buffer is `[ubatch][width]`. GPU caps the chunk at 512 regardless. | `config.h:24`, `model.cpp:425-430`, `model.cpp:1550` |
| **chunk** | one `m = min(ubatch, remaining)` slice of a prompt. `pos0 = st.pos + done` per chunk (CPU, `model.cpp:1893-1895`); the GPU loop advances `st.pos += m` per chunk (`model.cpp:1839`), the CPU one advances `st.pos += n` after the loop (`model.cpp:1985`). | `model.cpp:1893-1895,1839,1985` |
| **serial mode** | `--serial`: feed the prompt token-by-token through the decode path instead of prefilling. | `run/kata_run.cpp:86,197-203` |
| **`prefill_logits`** | prefill that keeps **every** row's logits (`n * n_vocab` floats) — only for verification, never a plain prefill. | `model.h:43-49`; used by `bench/bench_batch.cpp`, and `verify_drafts` uses the same all-rows trick through `prefill_gpu` + `all_argmax_out` (`model.cpp:2891-2896`) |

## 2. Speculative decoding

| term | meaning | code |
|---|---|---|
| **self-speculative (`--spec K`)** | the model drafts `K` tokens with a reduced-expert forward (top-1 expert per MoE layer, `KATA_SPEC_TOPK`), then verifies them in one batched pass. `Model::speculative_step`. | `model.h:55-61`, draft loop `model.cpp:2953-2960`, top-1 gate `model.cpp:2377-2381` |
| **prompt-lookup (`--prompt-lookup`)** | n-gram drafting: a 3-token match in the history proposes the next ≤4 tokens; **no draft model exists**. `Model::verify_drafts`. | `run/kata_run.cpp:114,234-252`, `model.h:63-68` |
| **draft** | a proposed token. The verified block is `verify_toks = [last_token, drafts...]`, i.e. `K+1` rows. | `model.cpp:2885-2888` |
| **verify** | one batched forward of the draft block, then per-row greedy (`argmax`) comparison against the drafted tokens. Needs `fixed=kv=router=Gpu` **and** `all_moe_on_gpu`; otherwise it degrades to a plain single `forward`. | `model.cpp:2861-2873`, `model.cpp:2891-2909` |
| **acceptance rate** | `accepted / drafted`, printed as `[spec] drafted N, accepted M (P%)`. The accept count is the matching prefix length; on a miss the conv state is rewound by `copy_d2d` and `st.pos = pos0 + acc + 1`. | `run/kata_run.cpp:325-326`, `model.cpp:2900-2921` |
| **greedy token parity** | the correctness gate for any lossy change: `--greedy` output must match a reference trajectory token-for-token (EXP-0019: 16/16 vs llama.cpp). Logits are **not** ubatch-stable; argmax is — so the gate is argmax plus tolerance, never logit equality. | `docs/usage.md:117`, `docs/adr/0001-kv-layout-tiled-transposed.md:108-112` |

## 3. Placement, offload, residency

| term | meaning | code |
|---|---|---|
| **placement** | which device each tensor class lives on, decided **once at load**, never mid-run: `fixed`, `kv`, `experts`, `router`, each `Cpu`/`Gpu`. There is no mode enum. | `placement.h:41-60`, `model.cpp:2636-2678` |
| **offload (weights)** | **does not happen per token.** An expert lives permanently on one device; ~16 GB/s PCIe vs 6.1 MB/expert × 152 experts/token makes streaming irrational. | `tools/kata_place.cpp:3-6`, `docs/architecture/placement-and-offload.md:9` |
| **offload (activations)** | the only per-token movement: e.g. `kv=Gpu`→none for attention; `kv=Cpu`→3 D2H (q,k,v) + 1 H2D (attn_out) per attn layer; `experts=Cpu`→1 D2H (`norm_out`) + 1 H2D (`ffn_down`) per MoE layer. | `model.cpp:2083-2104` (kv=Cpu), `model.cpp:2171-2174` (experts=Cpu) |
| **fixed weights** | the non-expert class: norms, attention projections, shortconv, dense FFN, `token_embd`/`lm_head`. Placed by `--gpu-fixed`, which is a **boolean**, not a budget. | `placement.h:42`, `run/kata_run.cpp:95`, `placement.h:23` |
| **expert residency** | how many `(layer, expert)` slabs sit on GPU: `--gpu-experts N` / `--gpu-experts-pct P` / an explicit bitmap / the hottest-that-fit from a heatmap. `0` = all that fit. | `placement.h:46-53`, `placement.cpp:186-194` |
| **per-(layer, expert) slot** | the residency unit `gl.exp_on_gpu[e]`, indexed `moe_idx*n_expert + e`; `all_exp_on_gpu` when a whole layer is resident, `all_moe_on_gpu` when every MoE layer is. | `model.cpp:684-691`, `model.cpp:745`, `model.cpp:788-795` |
| **auto-place** | `--gpu-auto [--vram-mb N]`: fills VRAM in priority order scratch → fixed → KV → experts+router, then validates loudly (7 throws, no silent downgrade). | `placement.cpp:100-174`, `placement.cpp:51-91` |
| **VRAM headroom** | subtracted from free VRAM only when no explicit budget is given: 1536 MiB on Windows, 128 MiB elsewhere. | `placement.cpp:13-17` |

## 4. Model structure (lfm2moe)

| term | meaning | code |
|---|---|---|
| **expert** | one gate+up+down FFN slab, strided inside the stacked `ffn_{gate,up,down}_exps.weight` tensors: expert `e` starts at `bg + e*sb_g`, `sb_g = n_ff_exp*n_embd/QK_K*ggml_type_size(t_ge)`. | `model.cpp:1097-1099,1113-1114`, `model.cpp:2614-2616` |
| **router** | the per-MoE-layer GEMV `ffn_gate_inp.weight` producing `n_expert` logits. | `model.cpp:1052`, `model.cpp:2612` |
| **top-k / `n_expert_used`** | rank key = `prob[e] + exp_probs_b[e]`, `std::partial_sort`, weights = unbiased `prob/wsum` (`wsum` floor 2^-14). Capped at **16** (and `2*nu ≤ 32` for `mm_batch`). | `model.cpp:1055-1080`, `model.cpp:2544-2545`, `model.cpp:915` |
| **`exp_probs_b` bias** | participates in **selection only**, never in a weight. Required per MoE layer. | `model.cpp:1063` vs `model.cpp:1078`, `model.cpp:2613` |
| **shared expert** | **NOT implemented.** `shared_expert`, `shard_up`, `ffn_gate_shexp` have zero hits repo-wide; there is no shared-expert path in the routing code. | grep: 0 hits; `docs/architecture/moe-routing.md:9` |
| **dense FFN** | a non-MoE layer's `ffn_gate/up/down` triple, chosen by tensor absence of `ffn_gate_inp.weight`. | `model.cpp:2579`, `model.cpp:1041-1047` |
| **MoE layer** | `L.moe = !is_qwen35 && (ffn_gate_inp.weight exists)`; count `n_moe_layer` is summed after that assignment. qwen35 has no MoE at all (`n_expert = n_expert_used = n_ff_exp = 0`). | `model.cpp:2579`, `model.cpp:2623-2628`, `model.cpp:2524` |

## 5. Attention and state

| term | meaning | code |
|---|---|---|
| **GQA** | grouped-query attention: `n_heads / n_kv_heads` query heads share one KV head; the grouped decode kernel walks the cache once per group. | `attn.h:17`, `attn.h:66-69` |
| **`n_head`** | query heads. lfm2moe: `attention.head_count`. qwen35: `qwen35.attention.head_count`. | `model.cpp:2531`, `model.cpp:2510` |
| **`n_head_kv`** | **derived, not read from metadata** for lfm2moe: the first `blk.N.attn_k.weight` gives `n_head_kv = dims[1] / head_dim`; throws `kata: no attention layer found` if absent. qwen35 reads the metadata key. | `model.cpp:2560-2568`, `model.cpp:2511` |
| **`head_dim`** | lfm2moe: derived `n_embd / n_head`. qwen35: `attention.key_length`. Must be %32==0 for int8/int4 scale blocks, and `> 64` forces KV to fp16. | `model.cpp:2548`, `model.cpp:2513`, `model.cpp:561`, `model.cpp:2525-2527` |
| **group** | one kv head plus its query heads; the unit of the grouped decode walk and of the MT split (bit-identical across workers). | `attn.h:66-77`, `attn.cpp:485-579` |
| **KV cache** | CPU: one flat `std::vector<float>` per of K and V, `n_layer*n_ctx*(n_head_kv*head_dim)`. GPU: separate K/V buffers per dtype. | `model.cpp:372,376`, `model.cpp:556-557` |
| **head-major** | the shipped layout `[layer][kv_head][position][head_dim]`, strides `stride_pos = head_dim`, `stride_head = n_ctx*head_dim`; EXP-0045 45 → 75 GB/s. | `attn.h:24-30`, `model.cpp:1022-1023` |
| **position-major** | `[position][kv_head][head_dim]`, expressed only as the **`stride == 0` default**; the engine always passes the head-major pair. | `attn.h:29-30`, `prefill.cpp:26-31` |
| **KV dtype** | GPU cache format: `Fp32` 4, `Fp16` 2, `Int8` 1.0625, `Int4` 0.5625 B/value. Default `Int8`; `--kv-type int8\|fp16\|fp32\|int4`. | `placement.h:11`, `config.h:41`, `model.cpp:553-565`, `run/kata_run.cpp:105-112` |
| **int8 V-cache** | **V only**, CPU, off by default (`--kv-int8 POS` / `KATA_KVQ`). K is never int8 on CPU: an 8-bit rounding in K changes which token wins the softmax; V is a weighted sum. Codes and f16 scales in two separate arrays, `VQ_BLK = 32`. | `model.cpp:219-229`, `model.cpp:377-380`, `attn.h:43` |
| **conv-state** | shortconv rolling history, `conv_state[n_layer][l_cache-1][n_embd]` f32, holding `b*x` (not raw `x`). O(1) per layer, independent of `n_ctx`. | `model.cpp:230,382`, `model.cpp:945-946`, `shortconv.cpp:135-139` |
| **GDN state** | qwen35 Gated DeltaNet state, **GPU-only** (no CPU GDN branch): conv history `n_gdn*(ssm_d_conv-1)*conv_dim` and delta state `n_gdn*ssm_dt_rank*ssm_d_state²` f32. Also O(1) per layer. | `model.cpp:576-578`, `model.cpp:2116-2117`, `model.cpp:2433-2439` |
| **truncate / rollback** | `Model::truncate(st, pos)`: refuses to move forward; touches **only** conv state (KV slots past `pos` are simply never read, since `n_kv = pos+1`). Cheap only inside the last chunk's `conv_seq` snapshot, else throws. | `model.cpp:2827-2852` |

## 6. Quantization

| term | meaning | code |
|---|---|---|
| **K-quant / super-block** | 256 elements per block (`QK_K`), 8 sub-blocks of 32 sharing 12 packed 6-bit scale+min bytes (`K_SCALE_SIZE`). | `types.h:24-28` |
| **q4_K** | 4-bit weights, `weight = d*scale[i]*q - dmin*min[i]`, 144 B, **0.5625 B/elem**. One of only two types the CPU forward executes. | `types.h:31-36,57`, `model.cpp:74` (gemv), `model.cpp:1181` (gemm) |
| **q6_K** | 6-bit weights in [-32,31], 16 sub-blocks of 16 with signed 8-bit scales, 210 B, **0.8203125 B/elem**. The other CPU-forward type. | `types.h:41-47`, `model.cpp:75` (gemv), `model.cpp:1183` (gemm) |
| **q8_K (activations)** | the activation side of every CPU dot: f32 `d`, 256 int8 codes, and **`bsums[16]`** per-16 sums that let the per-sub-block min be applied with integer math. 292 B, 1.140625 B/elem. | `types.h:38-39,50-54,58`, `quant.h:23` (`quantize_row_q8_K`) |
| **IQ-quant** | codebook formats with no CPU dot: dequantizable (`dequantize_row` covers 10,12,14,16,17,18,21,22,23,29,30) but not forward-executable; `IQ1_S` (type 19) has **no struct at all**. | `quant.cpp:539-560`, `types.h:68-117`, `gguf.cpp:155` |
| **B/elem** | bytes per element = `sizeof(block)/block_elems`. The single number that predicts decode speed, because decode is DRAM-bound. | `docs/memory-layouts.md §2` |

## 7. SIMD paths and GPU execution

| term | meaning | code |
|---|---|---|
| **`Isa` = Scalar / Avx2 / Avx512 / Avx512Vnni** | CPU dispatch, detected **at runtime from CPUID** (`cpu_isa()`), never from compile flags; ordering is used for `>=` gates. Non-x86 is always Scalar. The grouped attention kernels are AVX-512-only, so the dispatcher keeps Avx2 hosts away from them (SIGILL otherwise). | `cpu.h:5`, `src/cpu.cpp:42-49`, `attn.cpp:625-634` |
| **`sdot4` / `dot1`** | the AMD int8 dot4 intrinsic. `sdot4_dev` maps gfx1100-1103 → `__builtin_amdgcn_sudot4`, any other device target → `__builtin_amdgcn_sdot4`, which **requires the `dot1-insts` ISA feature; gfx90c (Vega) has no `dot1`** and fails to compile it (no scalar fallback). Host build → identity. | `hip_kernels.hip:45-54`, `docs/build.md:137` |
| **wave32 / wave64** | RDNA3 runs 32 lanes per wave (CDNA 64). kata's kernels use warp-size-32 shuffles with no LDS/barriers (`__shfl_xor_sync(0xffffffffull, …)`, width 32); a `wave64` top-k kernel exists for the ≤64-expert router. | `hip_kernels.hip:278,1092,2741-2743` |
| **WMMA** | the 16×16×16 f16 matrix instruction. `KATA_HAS_WMMA` is 1 **only** for gfx1100-1103; when disabled `wmma_f16_16x16x16` returns `c` unchanged, so a WMMA GEMM compiled for e.g. gfx90c produces **zeros**. | `hip_kernels.hip:3156-3172` |
| **repack (1012 / 1014)** | GPU-native weight layouts `GpuQ4KBlock` (160 B, type 1012) and `GpuQ6KBlock` (288 B, type 1014): scales pre-multiplied, 6-bit codes pre-unpacked. **OFF unless `KATA_GPU_REPACK` is set**; costs 1.111× / 1.371× more VRAM. | `types.h:120-134`, `hip_backend.cpp:471-481`, `model.cpp:479-493` |

## 8. Metrics

| term | definition | where it is produced |
|---|---|---|
| **tok/s** | generated tokens / wall time. | `run/kata_run.cpp:320-323`, `[prefill]` line `model.cpp:1945` |
| **ms/token** | wall time per decoded token — the primary decode metric, since one token is one full weight pass. | `run/kata_run.cpp:322`, `server.cpp:1052-1053` |
| **TTFT** | time to first token ≈ prefill wall time + first decode. **The string `TTFT` does not appear in `src/`, `run/`, `tools/`, `bench/`** — it exists only in experiment prose, so measure it from the printed prefill line. | grep: 0 code hits; prose at `docs/experiments/DEEP_BOTTLENECK_AND_EXPERIMENTS.md:45`; the lines to read are `prefill N tok in X ms` (`run/kata_run.cpp:204`) and `[prefill] chunk N tok in X ms` (`model.cpp:1945`) |
| **GMAC/s** | signed int8 MACs per second — the correct unit for the quantised dot path (1 MAC = 1 multiply-accumulate, not 2 flops). Frozen peaks 2642 fp32 GFLOP/s, 4975 VNNI GMAC/s (7950X3D, 16 threads); >10% drift at ≥16 threads exits 2. | `tools/peak_bench.cpp:98-105` |
| **GB/s** | achieved bytes/s. Decode attention is at the DRAM ceiling (77.6 of a ~78 GB/s STREAM-triad), so layout and ILP cannot help it. | `attn.cpp:374-377`, `bench/bench_norm.cpp:5-6` |
| **cold weights** | a GEMV benchmark must stream **>1.3 GB of weights**: the RX 7900 XT's 6 MiB L2 + 80 MiB Infinity Cache absorb single-layer/single-expert working sets, which is why 1-layer microbenchmarks reported false 2-3× wins. | `docs/experiments/perf-wave2/REPORT.md:166` |
| **PPL** | perplexity gate: `Model::perplexity` = teacher-forced mean of `exp(-log p)` over `tokens[1..n-1]`, chunked at `n_ctx` with a fresh context per chunk (llama.cpp convention). Every lossy experiment is gated on it. Baselines 11.8221 (2048 tok) / 18.5469 (8192 tok) on LFM2.5-24B-A2B. | `model.h:70-74`, `tools/pata_ppl.cpp`, `docs/usage.md:217-220` |
| **teacher-forced** | scoring a known token sequence (never sampled) so the loss is deterministic and comparable across builds. | `model.h:70-72` |

## 9. Terms the repo does NOT use

Every "absent" below is a repo-wide grep over `src/`, `include/`, `run/`, `tools/`, `bench/`, `tests/` returning zero hits (the `mmap` row is the deliberate exception, where the grep **does** hit); the batching and parallelism rows also carry their doc status:

| term | status |
|---|---|
| shared expert (`shared_expert`, `shard_up`, `ffn_gate_shexp`) | absent; §4 |
| `moe_layer_freq`, `moe_dense_interval` | absent — MoE-ness is decided by tensor presence, not a frequency knob (`model.cpp:2579`) |
| `--n-gpu-layers` / `n_gpu_layers` | absent. The nearest code identifiers are `run_gpu_layers` (`model.cpp:1989`), which is a loop over the layer array, not a residency count. Use `--gpu-fixed` / `--gpu-experts`. |
| flash attention | **no implementation** (zero hits in code). Blocked-QK+PV prefill in the flash shape was measured and **failed at 0.87×** (EXP-0056); GPU "flash-tile" prefill naming exists only in experiment prose. |
| continuous batching | **not implemented; design goal only.** Explicitly a non-goal of the shipped batched-prefill design (`docs/superpowers/specs/2026-11-25-batched-prefill-design.md:34`). EXP-0071 measured the curve, then corrected its own headline from 3.09× to **~1.75×/3× at B=16** and recorded the blocker: `ModelState` holds only `pos` (`model.h:10-17`) while the KV cache lives in `Model::Impl`, so B independent sequences need B caches (10.7 GB at B=16, 16k) — "continuous batching has no implementation to measure". |
| tensor / data / pipeline parallelism | absent; zero hits repo-wide. Parallelism is (a) the thread pool over rows/heads and (b) `Placement` splitting **layers by class across two devices**. |
| mmap'ed weights | **the loader does mmap** — the whole GGUF is `mmap(PROT_READ, MAP_PRIVATE)` and tensors are read in place (`gguf.cpp:234-241`), with `munmap` in the destructor (`gguf.cpp:210`). Phrase it as: weights are mmap'd (not copied) on CPU; GPU placement copies them into VRAM once at load (`model.cpp:473-476`). There is no `--mmap` toggle and no `madvise`. |
| **two-model speculation (draft model)** | **not in the engine.** `bench/bench_spec2.cpp:37` takes a separate `<target.gguf> <draft.gguf>` pair but has **no CMake target**, so no build produces it; the shipped speculative paths are self-speculative and prompt-lookup only (`docs/cli-reference.md:229`). |
| **`--help`** | does not exist; under-argued invocations print a usage block and exit 2 (`run/kata_run.cpp:20-30`). |

## 10. Doc-vs-code conflicts (code wins)

| doc says | code says | cite |
|---|---|---|
| ADR 0002: `--gpu-fixed MB` (a byte budget) | `--gpu-fixed` is a **boolean**; the budget is the separate `--vram-mb`. | `docs/adr/0002-placement-and-execution-config.md:117` vs `run/kata_run.cpp:95` |
| ADR 0001: tiled-transposed K, `write_kv_tiled` | **never implemented**; shipped layout is head-major. | `docs/adr/0001-kv-layout-tiled-transposed.md:3` vs `model.cpp:1000-1004` |
| `--kv-type` error text: "use `int8|fp16|fp32`" | the parser also accepts `int4`. | `run/kata_run.cpp:110-111` |
| Any page that sizes GDN state from `model.cpp:201` | that line holds the **struct defaults** (`ssm_dt_rank = 48`, `ssm_d_inner = 6144`); the loaded values come from `qwen35.ssm.*` (`model.cpp:2517-2521`), and in the Qwythos file `time_step_rank = 32`, `inner_size = 4096` — delta state **48 MiB**, not the 72 MiB the defaults imply. `docs/architecture/gpu-backend.md:86` gives the formula only (correct); compute from metadata, never from defaults. | `model.cpp:201`, `model.cpp:2520` |
| "backend() picks the fastest" (header comment) | `backend()` returns `cpu_backend()` unconditionally. | `backend.h:393` vs `backend.cpp:309-311` |

**What to update when you change this:** every term whose definition is a code fact above — the speculative loops, the `n_head_kv`/`head_dim` derivation, the KV dtype table, the repack gate, the ISA gate, and the §9 zero-hit list (re-grep before asserting "not implemented").
