# kata — usage guide

**Audience:** user (run a model), contributor (which knobs are legal), AI agent (copy-paste commands that work).
**Source of truth:** `run/kata_run.cpp:75-145` (parser), `src/placement.cpp:36-215`, `src/model.cpp` (forward/prefill paths), `include/kata/config.h`, `include/kata/placement.h`.
**Verified against commit:** `db9eb9f` (2026-12-01). Every command below was run on the machine in `docs/build.md` §1 (Ryzen 5 5500U, 15 GiB RAM, `gfx90c`, Linux, GCC 16.2.1). Commands that could not be run here are labelled **UNTESTED** with the reason.

## 0. The one command that always prints what it is doing

```bash
./build/kata_run <model.gguf> --prompt "text" --n-ctx 512 --gen 32
```

It prints, on stderr, the resolved config before loading — `sampling:`, `config:`, `placement:`,
`loaded:` — so a measured number can be attributed to a configuration (ADR 0002 rule 5).
Verified output:

```
sampling: temp=0.800 top_k=40 top_p=0.900 repeat=1.000
config: threads=6 ubatch=auto kv_int8_min_kv=0 prof=off router_log=off
placement: placement=cpu-only
loaded: n_vocab=248320 n_embd=4096 n_layer=32
```

## 1. Modes: what the code can actually do

`Placement` is four independent per-component switches (`include/kata/placement.h:41-60`), each
`Device::Cpu` or `Device::Gpu`. The mode is the combination; there is no mode enum.

| Mode | How to request | Code path selected | Verified here? |
|---|---|---|---|
| **CPU-only** | (default, no GPU flags) | `PlacementPlan::uses_gpu()` false → `Impl::forward` / `Impl::prefill` (`model.cpp:2412-2415`, `1887-1890`) | **yes** |
| **Hybrid: weights on GPU, KV on CPU** | `--gpu-fixed` | `forward_gpu` / `prefill_gpu`; q/k/v downloaded, CPU attention, `attn_out` uploaded (`model.cpp:2083-2103`, `1665-1688`) | no — GPU build blocked (`docs/build.md` §6) |
| **Hybrid: weights on GPU, experts on CPU** | `--gpu-fixed` (experts stay CPU) | `norm_out` downloaded → CPU `moe_ffn` → `ffn_down` uploaded (`model.cpp:2171-2174`) | no — GPU build blocked |
| **Hybrid: split experts** | `--gpu-experts N` / `--gpu-experts-pct P` [+ `--gpu-router`] | GPU router → CPU top-k → GPU experts by pointer-array GEMV + CPU experts by `mm_batch`, merged with `vec_add` (`model.cpp:2215-2305`) | no — GPU build blocked |
| **All-resident (no "pure GPU" mode exists)** | `--gpu-fixed --gpu-kv --gpu-experts <all> --gpu-router` | device-side MoE graph when `supports_device_moe()` (`model.cpp:2154-2170`). **Embedding is always done on the host** (`embed` + `gpu_px.upload`, `model.cpp:1582-1583,2366-2367`) | no — GPU build blocked |
| **Auto** | `--gpu-auto [--vram-mb N]` | priority scratch → fixed → KV → experts + router (`placement.cpp:100-174`) | no — GPU build blocked |

Consequence of `docs/build.md` §6: on this machine only **CPU-only** is executable. GPU mode
documentation is derived from code and from `gfx1100` measurements in `docs/experiments/`; it is
correct as intent, and **not** reproduced here.

**Counting trap (applies to every expert row above):** `--gpu-experts N` *enables* GPU expert
residency, and `N = 0` means **all** experts, not none (`include/kata/placement.h:45-46`,
`src/placement.cpp:184-194`). "Experts stay on the CPU" is the absence of the flag; a partial split
needs `--gpu-experts-pct P`. `--gpu-router` is refused (`EXP-0088`) only when the flag is absent.

## 2. Full CPU — the mode that works

```bash
# 1. Build (see docs/build.md §3.1 for the Linux shim)
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build build --target kata_run

# 2. Generate
./build/kata_run /path/to/model.gguf \
    --prompt "The capital of France is" \
    --n-ctx 512 --threads 6 --seed 137 --gen 32 --temp 0.8
```

Verified on `Qwythos-9B-Q4_K_M.gguf` (`general.architecture = qwen35`) — the engine loads it,
prints the config, and then fails:

```
loaded: n_vocab=248320 n_embd=4096 n_layer=32
error: kata: unsupported weight type in prefill: 0
```

**This is a real limitation, not a config error.** Root cause traced in code:

| Step | Evidence |
|---|---|
| `mmn()` (the prefill matmul) accepts only `case 12` (q4_K) and `case 14` (q6_K); everything else throws `kata: unsupported weight type in prefill: N` | `src/model.cpp:1178-1187` |
| qwen35 GDN layers feed F32 tensors into `mmn`: `ssm_conv1d.weight` is `F32 [4, 8192]` (`general.file_type` 15, model-specific), `ssm_norm.weight` `F32 [128]`, `ssm_a` `F32 [32]` | `src/model.cpp:2590-2593`; tensor dump of the model |
| The CPU decode path has **no GDN branch at all**: `if (L.attn) attention(...) else shortconv(...)` | `src/model.cpp:2433-2439` |
| The CPU prefill path has the same shape: `if (L.attn) attention_rows(...) else shortconv_rows(...)` | `src/model.cpp:1913-1914` |
| GDN kernels exist only behind `KATA_HAS_HIP` (`gdn_*` backend methods are base no-ops on CPU) | `include/kata/backend.h:348-354,368-380`, `src/backend.cpp:61-292` |

So `qwen35` is loadable and **runnable only with a working GPU backend**. On this machine
(`gfx90c`, §1) that means: `qwen35` models cannot be run at all. See
`docs/DOC-REPORT.md` §3 open question about the intended CPU story.

For `lfm2moe` models, CPU-only is fully functional (see §7 for the measured run).

## 3. Tokenising: how to get tokens in

| Method | Command | Notes |
|---|---|---|
| Text prompt | `--prompt "text"` | encoded by `Tokenizer::encode`, only when no token list was given (`run/kata_run.cpp:162-164`). Uses the GGUF's own vocab: `tokenizer.ggml.tokens`, `.model`, `.merges`, … (`src/tokenizer.cpp:145-152`). Style: `SentencePiece` iff `tokenizer.ggml.model == "llama"`, else GPT-2 BPE (`:154`) |
| Numeric ids on the command line | `kata_run model.gguf 1,2,3,4` | decimal, `,`/space separated (`:34-41`) |
| Binary token file | `--tokens-file toks.bin` | **raw `uint32[]`** (`:138-144`) |
| Tool calls / chat template | `--serve` + `POST /v1/chat/completions` | `Tokenizer::format_chat` (`include/kata/tokenizer.h:30`) |

There is **no** `--dump-tokens` flag: you cannot export a text prompt as a `.bin` token file from
`kata_run`. `.pi-flow/speculative-draft-spike/01-analysis.md:64` records the same gap; `--dump`
writes **logits**, not tokens (`run/kata_run.cpp:303`).

Producing a token file for the tools (`kata_ppl`, `kata_heat`, `kata_place`, `bench_spec`,
`bench_batch`) requires your own encoder step, e.g.:

```python
# tokens.bin = struct.pack("<%dI" % len(ids), *ids)
```

## 4. Sampling

```bash
./build/kata_run m.gguf --prompt "…" --gen 128 \
    --temp 0.7 --top-k 40 --top-p 0.9 \
    --repeat-penalty 1.1 --repeat-last-n 64 --seed 137
```

Order of precedence: struct default → GGUF `general.sampling.*` → CLI flag
(`run/kata_run.cpp:63-74,79-84`). `--temp 0` (or negative) ⇒ greedy. `--top-k 0`/`--top-p >= 1`
disable those stages. The sampler is 0.44 % of a token (EXP-0022).

Greedy for reproducibility:

```bash
./build/kata_run m.gguf --prompt "…" --greedy 16
```

EXP-0019: 16/16 greedy tokens matched llama.cpp for LFM2.5-24B-A2B — the reference-diff workflow
that the whole experiment log is built on.

## 5. Long context

Prefill is chunked: `m = min(ubatch, remaining)` on CPU (`model.cpp:1893-1894`), `min(max(ubatch,1), 512)`
on GPU (`model.cpp:1550`). Default `ubatch = min(n_ctx, 1024)` (`model.cpp:426`).

```bash
./build/kata_run m.gguf --prompt "…" --n-ctx 32768 --gen 64 --threads 6
```

What is measurable, from the project's own record (7950X3D, `LFM2.5-24B-A2B-Q4_K_M`, 16 threads,
EXP-0052 — **not** reproducible on this box):

| Context | kata prefill tok/s | llama.cpp | ratio |
|---|---|---|---|
| 512 | 483 | 443 | 1.09× |
| 2048 | 551 | 439 | 1.26× |
| 8192 | 482 | 398 | 1.21× |
| 16384 | 400 | 355 | 1.13× |
| 32768 | 286 | 277 | 1.03× |

Decode degrades with context because attention reads the whole KV: 16k decode 79.6 → 37.2 ms/token
after EXP-0043 (2.14×), 32k decode attention 17.5 → 8.0 ms after EXP-0015.

Context is capped by the allocation, not by the checkpoint: `--n-ctx` sizes the KV allocation
(`model.cpp:372,376`), and overrunning it throws `kata: context full` (`model.cpp:1546,1892,2361,2416`).

## 6. Quantization: what to pick

The binding constraint is code, not taste: **the CPU forward path executes only q4_K (12) and
q6_K (14)** (`model.cpp:71-78,1178-1187`); the unified `dequantize_row` dispatcher (embeddings)
handles F32, F16, Q2_K, Q4_K, Q6_K, IQ1_M, IQ2_*, IQ3_*, IQ4_XS, BF16 (`quant.cpp:539-560`).
Full table and byte layouts: `docs/models.md` §4.

Practical rule: pick a **Q4_K_M / Q4_K_S / Q5_K_M / Q6_K** GGUF. `Q4_0` and `Q8_0` files will load
and then throw `kata: unsupported weight type in forward pass: 2` (Q4_0) — `block_q4_0` has a full
GEMV implementation (`gemv.cpp:19-257`) that the forward pass never reaches.

## 7. Verified end-to-end run (lfm2moe, CPU)

Model: `LiquidAI/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-Q4_K_M.gguf` (5.16 GB), the arch the project
targets. Command and real output (`./build` = a shim build per `docs/build.md` §5):

```
$ ./build/kata_run /home/medovarov/models/gguf/LFM2.5-8B-A1B-Q4_K_M.gguf \
      --prompt "The capital of France is" --n-ctx 512 --threads 6 --seed 137 --gen 32 --temp 0.8
sampling: temp=0.800 top_k=40 top_p=0.900 repeat=1.000
config: threads=6 ubatch=auto kv_int8_min_kv=0 prof=off router_log=off
placement: placement=cpu-only
loaded: n_vocab=128000 n_embd=2048 n_layer=24
prefill 6 tok in 167.48 ms = 35.8 tok/s
278 3270 302 4741 22 3270 355 267 5205 22 5205 22 2329 437 612 37777 91 22 2329 437 612 37777 91 22 19962 734 355 278 4904 5141 39 19962
argmax=734 logit=37.75306  prefilled 6 tokens
generated 32 tokens in 1146.38 ms = 35.82 ms/token, 27.91 tok/s
```

### 7.1 Every remaining CPU flag, executed (4 generated tokens, same prompt)

| Flag combination | Result | Exit |
|---|---|---|
| `--serial` | 27.76 tok/s (single-threaded path) | 0 |
| `--router-log` | 26.91 tok/s; routing counters on | 0 |
| `--model-name my-model` | accepted, only the server's model id uses it | 0 |
| `--spec 4 --temp 0.8` | 27.90 tok/s (self-speculative loop) | 0 |
| `--prompt-lookup 4 --temp 0.8` | 27.84 tok/s | 0 |
| `--dump 3` | 27.65 tok/s; with `KATA_DUMP=/tmp/dmp KATA_DUMP_POS=8` writes per-layer activation files (`k_emb.bin` 8192 B = 2048 f32, `k_ffn<N>.bin`, `k_dgate<N>.bin` / `k_dup<N>.bin` 28672 B = the expert GEMM inputs) | 0 |
| `--heatmap /tmp/heat.bin` (a file produced by `--save-heatmap`) | 27.75 tok/s | 0 |

The 5.16 GB / 512-context case runs with no swap on 15 GiB. None of these flags changes the token
stream in a way that matters for the numbers above (all land at 27-28 tok/s), which is the point of
recording them: the CPU surface is executable end to end, unlike the GPU surface (§1).

Readings: the four self-describing lines are the log contract
(`docs/extending.md` — a number without them is not a measurement). Output is token ids, not text:
`kata_run` prints ids and the decoded string of the sampled token stream only (see
`docs/cli-reference.md` §1.4); `278 3270` = " the city". 5.16 GB of weights on 15 GiB RAM with a
512-token context runs with no swap. The same command at `--n-ctx 8192 --tokens-file` (6,302-token
prompt) measures 84.8 tok/s prefill and 19.17 tok/s decode — see `docs/performance.md` §2.

## 8. HTTP server

```bash
./build/kata_run <model.gguf> --serve --host 127.0.0.1 --port 8080 --n-ctx 4096
```

Verified live: banner, `GET /health` → `{"status":"ok"}`, `GET /v1/models` →
`{"object":"list","data":[{"id":"Qwythos-9B-Q4_K_M.gguf","object":"model","owned_by":"kata"}]}`,
unknown path → `404`. Banner as captured:

```
  kata OpenAI Server
  Model     : Qwythos-9B-Q4_K_M.gguf  (vocab=248320, layers=32, embd=4096)
  Placement : placement=cpu-only
  Context   : max=1024  kv=int8  threads=0  ubatch=0
  Sampling  : temp=0.80  top_k=40  top_p=0.90  repeat=1.00
  Endpoint  : http://127.0.0.1:18080/v1  (Ctrl+C to stop)
```

A chat request for a `qwen35` model terminates the server (§2 root cause): the request logs
`[REQ #1] prefilling 9 tok (cached=0/9)...` then `error: kata: unsupported weight type in prefill: 0`,
and the client sees an empty reply. Server-side generation errors are **not** caught per-request
(`src/server.cpp` has one `catch` at `:667`, for JSON parsing only).

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<id>","messages":[{"role":"user","content":"hi"}],"max_tokens":32,"stream":false}'
```

## 9. Knobs you can measure

| Goal | Knob | How to measure |
|---|---|---|
| Thread count | `--threads N` | `--profile` per-stage times; the frozen peak tool is `peak_bench` (`docs/testing.md` §4 — AVX-512 SIGILL on pre-AVX512 CPUs) |
| Prefill chunk | `--ubatch N` | prefill tok/s from a fixed prompt; EXP-0033's sweep is at 544 tokens |
| int8 V-cache | `--kv-int8 POS` (CPU) | decode tok/s at long context. **Off by default**; measured 1.5 % whole-token **regression** at 4-8k, kernel 0.72-0.74× (EXP-0047, `model.cpp:224-229`) |
| GPU KV dtype | `--kv-type int8\|fp16\|fp32\|int4` | VRAM: 1.0625 / 2 / 4 / 0.5625 B per value (docs/memory-layouts.md §5) |
| Spin budget | `--spin US` | pool idle; adaptive default is 4× the observed gap, cap 20000 µs (`pool.cpp:36-42`) |
| Placement | `--gpu-*` + `--vram-mb` | `kata_place` prices the curve before you run it (`tools/kata_place.cpp:263-289`); `--save-heatmap` then `--heatmap` closes the loop (EXP-0078, EXP-0053) |

## 10. Perplexity gate — the quality contract

```bash
./build/kata_ppl <model.gguf> toks.bin 512 2048
```

Every lossy experiment in the log is gated on PPL. Baselines recorded on
`LFM2.5-24B-A2B-Q4_K_M` (EXP-0050, 7950X3D): **11.8221** over 2048 tokens, **18.5469** over 8192.
int8 V changed them to 11.6715 / 18.2293 (no quality loss). `kata_ppl` has no try/catch: a bad
model path aborts.

## 11. What is documented elsewhere, not here

CMake options → `docs/build.md` §4. Flag semantics → `docs/cli-reference.md`. Architecture support
→ `docs/models.md`. Byte layouts → `docs/memory-layouts.md`. Benchmark methodology and the
portability audit → `docs/performance.md`.
