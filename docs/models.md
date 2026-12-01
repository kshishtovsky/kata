# kata — models, formats, quantization

**Audience:** user (which file to download), contributor (loader contracts), AI agent (what the code can execute).
**Source of truth:** `src/gguf.cpp:126-347` (parser + ggml type tables), `src/model.cpp:2503-2680` (arch dispatch, config keys, tensor requirements), `include/kata/types.h` (block structs), `src/quant.cpp:539-560` (CPU dequant dispatcher), `src/model.cpp:71-78,1178-1187` (forward-pass type gates).
**Verified against commit:** `db9eb9f` (2026-12-01). Metadata quoted below was read from real files with `python3` on 2026-12-01; the two files examined are named in §2/§3.

## 1. Architectures: the dispatch, and the exact support status

There is one dispatch, in `Model::load`:

```cpp
const std::string arch = f.str("general.architecture");     // model.cpp:2503
if (arch == "qwen35") { ... }                                // model.cpp:2504
else { /* lfm2moe keys */ }                                  // model.cpp:2528 — a bare else
```

| Status | Fact | Evidence |
|---|---|---|
| `lfm2moe` **supported (the default)** | every arch string that is not `qwen35` is parsed with `lfm2moe.*` keys | `model.cpp:2528-2539` |
| `qwen35` **parses; GPU-only execution** | GDN kernels exist only under `KATA_HAS_HIP`; the CPU loops have no GDN branch (`model.cpp:2433-2439, 1913-1914`), and GDN's F32 tensors hit `mmn` which accepts types 12/14 only (`model.cpp:1178-1187`) | verified: a qwen35 model loads (`loaded: n_vocab=248320 n_embd=4096 n_layer=32`) then dies in prefill with `kata: unsupported weight type in prefill: 0` |
| `llama`, `gemma`, `qwen` (bare), `mixtral`, `deepseek`, `gpt-oss`, `phi3`, `plamo`, `recurrentgemma`, `Mamba` | **not implemented.** These strings do not exist in code (repo-wide grep). `llama` exists only as a tokenizer style (`tokenizer.ggml.model == "llama"`, `tokenizer.cpp:154`); `gemma`/`qwen`/`mixtral` appear only as *applicability notes* in `docs/experiments/perf-wave2/REPORT.md` | verified absence |
| No arch registry, no "unsupported architecture" error | a foreign GGUF falls into the lfm2moe branch and fails as `gguf: missing key lfm2moe.embedding_length` | `model.cpp:2529`, `gguf.cpp` `u32()` throws |

## 2. lfm2moe — the flagship architecture, block by block

Decode op order per layer (`model.cpp:2426-2459`): embed → `rms_norm(attn_norm)` → mixer
(`attention` if the layer has `attn_q.weight`, else `shortconv`) → residual → `rms_norm(ffn_norm)`
→ FFN (`moe_ffn` if `ffn_gate_inp.weight` exists, else `dense_ffn`) → residual. After all layers:
`rms_norm(output_norm|token_embd_norm)` → lm_head GEMV against `token_embd.weight` (tied,
`model.cpp:2462`).

Verified against a real file: `LiquidAI/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-Q4_K_M.gguf`
(5,155,564,768 B; `general.architecture = lfm2moe`). The engine loads it and generates
(`loaded: n_vocab=128000 n_embd=2048 n_layer=24`).

### 2.1 GGUF config keys the loader reads (`model.cpp:2529-2539`)

| Key | Field | Required | Value in the 8B-A1B file |
|---|---|---|---|
| `lfm2moe.embedding_length` | `n_embd` | yes | 2048 |
| `lfm2moe.block_count` | `n_layer` | yes | 24 |
| `lfm2moe.attention.head_count` | `n_head` | yes | 32 |
| `lfm2moe.feed_forward_length` | `n_ff` | yes | 7168 |
| `lfm2moe.expert_count` | `n_expert` | yes | 32 |
| `lfm2moe.expert_used_count` | `n_expert_used` | yes | 4 |
| `lfm2moe.expert_feed_forward_length` | `n_ff_exp` | yes | 1792 |
| `lfm2moe.attention.layer_norm_rms_epsilon` | `eps` | yes | 1e-5 |
| `lfm2moe.rope.freq_base` | `rope_base` | yes | 5,000,000 |
| `lfm2moe.shortconv.l_cache` | conv taps | optional, default 3 | 3 |
| `lfm2moe.expert_gating_func` | `sigmoid_gate = (v == 2)` | optional, default true | 2 (sigmoid) |
| `lfm2moe.vocab_size` | (not read by `Model::load`; vocab comes from `token_embd.dims`) | — | 128000 |
| `lfm2moe.context_length` | (not read — `--n-ctx` sizes the allocation) | — | 128000 |
| `lfm2moe.attention.head_count_kv` | **array, ignored by code** (only `qwen35.attention.head_count_kv` scalar is read, `model.cpp:2511`) | — | `[0,0,8,0,0,0,8,…]` |
| `lfm2moe.leading_dense_block_count` | **ignored by code** | — | 2 |

Derived, never read (`model.cpp:2548, 2560-2568`): `head_dim = n_embd / n_head` (= 64);
**`n_head_kv = attn_k.weight.dims[1] / head_dim`** — scanning layers for the first `attn_k`
(= 512/64 = 8 for 8B-A1B). There is no lfm2moe `head_count_kv` key in code; guessing it was a
documented past bug (`tools/kata_place.cpp:148-161`).

Loader validation throws: `kata: l_cache must be positive`, `kata: invalid n_expert_used: N`,
`kata: n_expert_used exceeds supported maximum (16): N`, `kata: n_embd must be divisible by n_head`,
`kata: attn_k dim not divisible by head_dim`, `kata: no attention layer found`
(`model.cpp:2541-2547, 2562-2568`).

### 2.2 Layer taxonomy — decided by tensor presence, not by an interval

| Kind | Rule | 8B-A1B counts (read from the file) |
|---|---|---|
| attention layer | `blk.N.attn_q.weight` exists → `L.attn` (`model.cpp:2577`) | 6: layers 2, 6, 10, 14, 18, 21 |
| shortconv layer | else (`model.cpp:2597-2609`) | 18 |
| MoE FFN | `blk.N.ffn_gate_inp.weight` exists → `L.moe` (`model.cpp:2579`) | 22: layers 2..23 |
| dense FFN | else (`model.cpp:2618-2620`) | 2: layers 0, 1 (matches the file's ignored `leading_dense_block_count = 2`) |

There is **no** `moe_layer_freq` / `moe_dense_interval` knob (verified absence, code and docs).

### 2.3 Shortconv (gated short conv) — not attention

- `in_proj` emits `b | c | x` = 3 × `n_embd` (`shortconv.in_proj.weight [2048, 6144]` in the file; `3*n_embd` at `model.cpp:1299,1305`).
- `bx = b * x`, then `out[e] = c[e] * Σ_t kern[e][t] · bx[t]` (`src/shortconv.cpp:8-19, 39-52, 78-91`).
- State = the `bx` history, `d_conv = l_cache - 1` rows (2 for LFM2), layout
  `conv_state[n_layer][l_cache-1][n_embd]` f32 (`model.cpp:230, 382`), ring-shifted every token
  (`shortconv.cpp:138-139, 148-149`). O(1) per layer vs KV's O(n_ctx).
- Conv weight is AoS `[channel][tap]` in the file; an SoA copy `[tap][channel]` is built at load
  for the decode fast path (`model.cpp:2599-2607`).
- RoPE: LFM2 is a NeoX model (`interleaved = false`, `model.cpp:988-990`); per-head QK RMSNorm runs
  **before** RoPE (`model.cpp:985-986`); attention scale `1/sqrt(head_dim)` (`model.cpp:1027`).

### 2.4 MoE routing (code contract)

Router = F32 `ffn_gate_inp.weight` × `gemv_f32` (`model.cpp:1052, 1428, 2180`). Ranking key
`prob + exp_probs_b[e]` (bias for **ranking only**, `model.cpp:1063`); top-k via `std::partial_sort`
(`:1064-1065`); output weights are the **unbiased** probs normalized by their sum, `wsum` clamped to
2⁻¹⁴ = `6.103515625e-5f` (`model.cpp:1077-1080`). Per-expert slab address `base + e * stride` with
the three strides computed at `model.cpp:1097-1099`. Expert math: `silu(gate) * up` → requantize to
q8_K → `down` (`model.cpp:1140-1152`). **No shared expert exists** (verified absence repo-wide).
`n_expert_used` is hard-capped at 16 (`model.cpp:2545`); batched expert GEMV caps at 32 matrices
(`model.cpp:915`). Routing telemetry: `heat[n_layer*n_expert]` counters (`model.cpp:1068-1071`),
`--save-heatmap` / `--heatmap` round-trip (`docs/cli-reference.md` §1.5).

## 3. qwen35 — hybrid GQA + Gated DeltaNet

Read from `Qwythos-9B-Q4_K_M.gguf` (5,629,108,896 B, `general.architecture = qwen35`, 427 tensors).

| Key (`model.cpp:2506-2527`) | Value |
|---|---|
| `qwen35.block_count` | 32 |
| `qwen35.embedding_length` | 4096 |
| `qwen35.attention.head_count` / `head_count_kv` | 16 / 4 |
| `qwen35.attention.key_length` (→ `head_dim`) | 256 |
| `qwen35.rope.dimension_count` (→ `rotary_dim`) | 64 |
| `qwen35.rope.freq_base` | 1e7 |
| `qwen35.ssm.conv_kernel` / `state_size` / `group_count` / `time_step_rank` / `inner_size` | 4 / 128 / 16 / 32 / 4096 |
| `qwen35.full_attention_interval` (default 4) | 4 — attention iff `(il+1) % 4 == 0` (`model.cpp:2522, 2577-2578`) → 8 attn, 24 GDN layers |

Per-layer tensors (file): GDN layers carry `attn_qkv [4096,8192] Q6_K`, `attn_gate Q4_K`,
`ssm_conv1d.weight F32 [4,8192]`, `ssm_dt.bias F32`, `ssm_a F32`, `ssm_norm.weight F32`,
`ssm_alpha/ssm_beta Q4_K`, `ssm_out Q4_K`; attention layers carry `attn_q/k/v`, `attn_q_norm/k_norm
F32 [256]`, `attn_output`. `post_attention_norm.weight` (not `ffn_norm`) is required for qwen35
(`model.cpp:2575-2576`). MoE is disabled for qwen35 (`L.moe = !is_qwen35 && …`, `model.cpp:2579`).

**Execution status:** `qwen35` **runs only on GPU** (GDN kernels under `KATA_HAS_HIP`); on CPU it
dies in prefill (see §1 table, reproduced on this machine). Its `head_dim = 256` also disables the
auto int8/int4 KV path (downgrade to fp16 at `model.cpp:2525-2527`).

## 4. Quantization formats — support matrix

Type ids are raw ggml ids in `GgufTensor::type` (`include/kata/gguf.h:15`); there is no enum. The
three tables (block size, size, name) are `src/gguf.cpp:126-132, 134-166, 169-202`. Byte layouts:
`docs/memory-layouts.md` §2. Kata-private GPU ids: `GGML_TYPE_GPU_Q4_K = 1012`,
`GGML_TYPE_GPU_Q6_K = 1014` (`types.h:133-134`).

| id | name | B/elem | parsed by loader | CPU dequant | CPU GEMV | CPU GEMM | GPU |
|---|---|---|---|---|---|---|---|
| 0 | F32 | 4.0 | yes | yes (`quant.cpp:540`) | `gemv_f32` (`gemv.cpp:634-678`) | `gemm_f32` (`gemm.cpp:610-630`) | yes |
| 1 | F16 | 2.0 | yes | yes (loop `quant.cpp:541-545`) | no | no | no |
| 2 | Q4_0 | 0.5625 | yes | **no in dispatcher** (`quant.cpp:539-560` has no `case 2`) | kernels exist (`gemv.cpp:19,87,126,191`) — **unreachable from the forward pass** | no | no |
| 3,6,7,9,11,13,19,20 | Q4_1, Q5_0, Q5_1, Q8_1, Q3_K, Q5_K, IQ1_S, IQ4_NL | 0.625,0.6875,0.75,1.125,0.4297,0.65625,0.15625,0.5625 | **yes** (sized) | no | no | no | no |
| 8 | Q8_0 | 1.0625 | yes | no | GEMV activation side | — | no |
| 10 | Q2_K | 0.328125 | yes | yes | no | no | typed kernels (`hip_kernels.hip:5876-5972`) |
| 12 | **Q4_K** | 0.5625 | yes | yes | **yes** (`gemv.cpp:561-575`) | **yes** (`gemm.cpp:569`) | yes (+1012 repack) |
| 14 | **Q6_K** | 0.8203125 | yes | yes | **yes** (`gemv.cpp:511-521`) | **yes** (`gemm.cpp:582`) | yes (+1014 repack) |
| 15 | Q8_K | 1.140625 | yes | activation format (`quant.h:23`) | — | — | — |
| 16,17,22 | IQ2_XXS/XS/S | 0.2578/0.2891/0.3203 | yes | yes | no | no | typed kernels |
| 18,21 | IQ3_XXS/S | 0.3828/0.4297 | yes | yes | no | no | typed kernels |
| 23 | IQ4_XS | 0.53125 | yes | yes | no | no | typed kernels |
| 29 | IQ1_M | 0.21875 | yes | yes | no | no | typed kernels |
| 30 | BF16 | 2.0 | yes | yes | no | no | typed kernels |
| 24-28 | I8/I16/I32/I64/F64 | 1/2/4/8/8 | yes | no | no | no | no |
| 34,35 | TQ1_0/TQ2_0 | — | **no** (no size → `gguf: unsupported tensor type`) | — | — | — | — |
| 1012/1014 | GPU_Q4_K/GPU_Q6_K (repacked) | 0.625/1.125 | internal | — | — | — | yes; repack OFF unless `KATA_GPU_REPACK` (`hip_backend.cpp:471-474`) |

The hard gates (`model.cpp:71-78` decode, `:1178-1187` prefill, `:808,863,882` GPU): **the CPU
forward pass executes only 12/14**; typed GPU ops reach 10/16/17/18/21/22/23/29/30.
Embeddings (`token_embd`) dequantize through `dequantize_row` (§ first table column set), so a
**Q4_0 `token_embd` throws** (`model.cpp:938`).

**Practical selection rule: Q4_K_M, Q4_K_S, Q5_K_M, Q6_K.** The shipped checkpoints are
q4_K/q6_K mixes: the 8B-A1B file is Q4_K 3,936.5 MB (76.5 %) + Q6_K 1,204.2 MB (23.4 %) +
F32 6.6 MB, matching the 77.6/22.3 split recorded for LFM2.5-24B-A2B in
`docs/experiments/EXPERIMENT_LOG.md:408`.

## 5. Weight loading, memory, formats

- **Format:** GGUF version 2 or 3 (`gguf: unsupported version N`, `gguf.cpp:248`), metadata u32 type
  codes, strings u64-length-prefixed. Tensor data is **mmap'd, not copied** (`gguf.cpp:234-241`),
  aligned to `general.alignment` (default 32; `gguf.cpp:273`). A GPU placement copies selected
  tensors to VRAM once at load (`model.cpp:495-540`).
- Required tensors: `token_embd.weight`; `output_norm.weight` **or** `token_embd_norm.weight`
  (`model.cpp:2552-2557`); per-layer sets per §2.2/§3. Missing → `kata: missing tensor <name>`
  (`model.cpp:82,88,497,504`). lm_head is tied to `token_embd.weight` on CPU (`model.cpp:2462`);
  GPU uses `output.weight` if present (`model.cpp:570`).
- Sampling metadata honored: `general.sampling.top_k/.temp/.penalty_repeat/.top_p`,
  `tokenizer.ggml.eos_token_id` (`run/kata_run.cpp:66-73`).
- Tokenizer keys: `tokenizer.ggml.tokens/.model/.bos_token_id/.eos_token_id/.token_type/.merges`,
  `tokenizer.chat_template` (`tokenizer.cpp:145-152`); GPT-2 BPE vs SentencePiece style at
  `tokenizer.cpp:154`. `tokenizer: empty vocab in GGUF` (`tokenizer.cpp:146`).

## 6. Where to get models, and their licenses

Source observed and used for the verified runs (network reachable on 2026-12-01):

| Model | Repo / file | Size | License metadata in the GGUF |
|---|---|---|---|
| LFM2.5-8B-A1B Q4_K_M (lfm2moe) | `LiquidAI/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-Q4_K_M.gguf` (Hugging Face) | 5.16 GB | `general.license.name = lfm1.0` (Liquid AI Foundation Model license), `general.license.link = LICENSE` |
| Qwythos 9B (qwen35) | local `/home/medovarov/models/qwythos/Qwythos-9B-Q4_K_M.gguf` | 5.63 GB | (Empero AI community fine-tune; check upstream terms) |
| LFM2.5-24B-A2B Q4_K_M (the model of the whole experiment record) | `LiquidAI/LFM2.5-24B-A2B-GGUF` | 14.53 GB (`docs/experiments/perf-wave2/LOG.md:7`) | lfm1.0 family |

Weights are **not** Apache/MIT because the code has no license file (open question in
`docs/DOC-REPORT.md` §3): the *weights* carry the LFM-1.0 license. The repo ships no conversion
tooling: input must already be GGUF (no safetensors→GGUF path exists in code).

## 7. Known format gotchas (all code-verified)

1. `Q4_0`/`Q8_0` single-quant files load and die in forward (`model.cpp:71-78`). Use K-quant files.
2. `--kv-type` help says `int8|fp16|fp32` but the parser also accepts `int4` (`run/kata_run.cpp:105-112`).
3. Any non-qwen35 GGUF is treated as lfm2moe: a llama.cpp GGUF will produce
   `gguf: missing key lfm2moe.embedding_length`, not "unsupported arch" (§1).
4. `lfm2moe.leading_dense_block_count` and the `lfm2moe.attention.head_count_kv` array exist in
   real files and are **ignored**; the loader uses tensor presence + `attn_k` shape. A checkpoint
   whose tensor layout contradicts its metadata is executed per its tensors.
5. IQ-format checkpoints (e.g. IQ4_XS MoE quants): parse + GPU typed kernels; **CPU: no GEMV** —
   such a model cannot run on the CPU path.
6. `--spec` requires `--temp > 0` (the loop is gated at `run/kata_run.cpp:211,233`); greedy +
   `--spec` silently uses the plain decode loop.
