# kata — architecture overview

**Audience:** contributor, AI agent.
**Source of truth:** `run/kata_run.cpp:19-145` (CLI), `src/model.cpp:2503-2680` (load), `src/model.cpp:1887-1922` (CPU prefill), `src/model.cpp:2412-2462` (CPU decode), `src/placement.cpp:100-215`, `src/backend.cpp:296-311`, `src/pool.cpp:101-210`.
**Verified against commit:** `db9eb9f` (2026-12-01).

## 1. What the engine is

Single-process C++20 inference engine, no external runtime (no llama.cpp, no torch, no ggml):
`libkata_core.a` + 17 executables (`CMakeLists.txt:71-144`). MoE-first; the one fully executable
architecture is `lfm2moe` (hybrid gated short-conv + GQA attention, sparse MoE FFN). Weights are
mmap'd; GPU is an optional HIP backend. There is no Python, no server-side batching, no dynamic
graph: layers run in a fixed order over flat `std::vector<float>` buffers.

## 2. Module map

```mermaid
flowchart LR
  subgraph front["entry points"]
    R[run/kata_run.cpp] --> S[src/server.cpp]
    T[tools/pata_ppl.cpp, kata_heat.cpp,<br/>kata_place.cpp, peak_bench.cpp]
    B[bench/*.cpp]
  end
  subgraph core["libkata_core"]
    M[src/model.cpp<br/>load + forward]
    G[src/gguf.cpp<br/>parse + mmap]
    TK[src/tokenizer.cpp]
    SA[src/sampler.cpp]
    PL[src/placement.cpp]
    K[src/gemv.cpp src/gemm.cpp src/attn.cpp<br/>src/shortconv.cpp src/norm.cpp src/rope.cpp src/quant.cpp]
    P[src/pool.cpp]
    C[src/cpu.cpp CPUID]
  end
  subgraph dev["device"]
    CB[src/backend.cpp CpuBackend]
    HB["src/hip/hip_backend.cpp<br/>+ hip_kernels.hip  (KATA_HIP)"]
  end
  R --> TK
  R --> M
  T --> M
  B --> K
  S --> M
  M --> G
  M --> TK
  M --> SA
  M --> PL
  M --> K
  M --> P
  M --> C
  M --> CB
  M --> HB
  K --> C
  CB --> K
```

| Module | Responsibility | Page |
|---|---|---|
| `src/gguf.cpp` | GGUF v2/v3 metadata, tensor table, mmap, ggml type tables | `tensors-and-kernels.md`, `memory-layouts.md` |
| `src/model.cpp` (2,967 lines — the engine) | arch dispatch, config, tensor binding, KV/state allocation, prefill, decode, MoE, PPL, heatmap, truncate, speculative | `models.md`, this page |
| `src/{gemv,gemm,attn,shortconv,norm,rope,quant}.cpp` | kernels, SIMD dispatch | `tensors-and-kernels.md`, `cpu-backend.md` |
| `src/prefill.cpp` | prefill attention (many queries over a shared KV prefix, online softmax; EXP-0024) — a different kernel from decode attention | `tensors-and-kernels.md` |
| `src/config.cpp` | `resolve_config`: the single place `KATA_*` env is read (`env_size`, `:10`) | `cli-reference.md` §7 |
| `src/device.cpp` | `DeviceBuffer`/`DeviceGraph` RAII wrappers over a backend impl | `api.md`, `gpu-backend.md` |
| `src/placement.cpp` | residency plan (fixed / KV / experts / router), validation, heatmap ranking | `placement-and-offload.md` |
| `src/backend.cpp`, `src/hip/*` | CPU backend; HIP backend + kernels | `cpu-backend.md`, `gpu-backend.md` |
| `src/pool.cpp`, `include/kata/throttle.h` | thread pool, spin/duty, pinning | `cpu-backend.md` |
| `src/tokenizer.cpp` | GPT-2 BPE / SentencePiece, chat template | `tokenizer.md` |
| `src/sampler.cpp` | temp / top-k / top-p / repeat penalty | `sampler.md` |
| `src/server.cpp` | HTTP + SSE, OpenAI-compatible surface | `usage.md` §8 |
| `src/cpu.cpp` | CPUID → `Isa{Scalar,Avx2,Avx512,Avx512Vnni}` | `cpu-backend.md` |

## 3. Load pipeline

```mermaid
flowchart TD
  A["open + mmap (gguf.cpp:234-241)"] --> B["parse metadata, version gate (gguf.cpp:248)"]
  B --> C["arch == qwen35 ? (model.cpp:2504)<br/>else lfm2moe (2528)"]
  C --> D["read config keys, derive head_dim (2548)<br/>n_head_kv from attn_k dims (2560-2568)"]
  D --> E["validate: l_cache, n_expert_used ≤ 16,<br/>n_embd % n_head, attn_k % head_dim, ≥1 attn layer"]
  E --> F["per-layer binding: L.attn = attn_q exists (2577)<br/>L.moe = ffn_gate_inp exists (2579)"]
  F --> G["allocate: KV (372,376), V int8 (377-380),<br/>conv_state (382), prefill scratch (437-452),<br/>RoPE table (412-413), MoE scratch (462-470)"]
  G --> H["resolve_config (env, once) + resolve_placement"]
  H --> I["validate_placement (placement.cpp:51-91) — loud"]
  I --> J{"GPU tensors requested?"}
  J -->|yes| K["upload once (model.cpp:495-540)"]
  J -->|no| L["CPU: mmap is the residency, no copy"]
  K --> M["ModelMemoryProfile + print config/placement/loaded"]
  L --> M
```

The SoA conv-weight copy (`model.cpp:2599-2607`) and the F32 router matrix are built at load, not
on the hot path. Env is read exactly once in `resolve_config` (`include/kata/config.h:11-15`);
exceptions: `KATA_SPEC_TOPK` (`model.cpp:2378`) and `KATA_ATTN_SPARSE`
(`src/hip/hip_kernels.hip:5443`) are read per call — a documented deviation.

## 4. Prefill (CPU)

```
m = min(ubatch, n - done)            model.cpp:1893-1894, ubatch default = min(n_ctx,1024) (:426)
per chunk:
  emb = row of token_embd (dequantize_row, model.cpp:938)
  for each layer:
    rms_norm → mixer (attention | shortconv) → residual
    rms_norm → FFN (moe_ffn | dense_ffn) → residual
  final rms_norm → logits = token_embd^T · x (tied lm_head, model.cpp:2462)
```
Attention in prefill writes K/V for the whole chunk (`model.cpp:1904-1922`), shortconv shifts the
`bx` window per token; MoE prefill sorts `(token, expert)` pairs by a linear counting sort
(`model.cpp:1461-1475`) and runs batched GEMM per expert bucket, batch capped at 32 (`model.cpp:915`).
`--profile` prints per-phase timings plus a `[reconcile]` line that checks the phase sum against
the total (verified output, `docs/performance.md` §5).

## 5. Decode (CPU), per token — the hot path

```mermaid
flowchart LR
  E["emb row<br/>(1 x n_embd)"] --> N1[rms_norm]
  N1 --> X{L.attn?}
  X -->|yes| A["qkv gemv → per-head QK RMSNorm →<br/>NeoX rope → KV append → attn → o_proj"]
  X -->|no, shortconv| C["in_proj gemv → b*x →<br/>conv taps (ring shift) → out_proj"]
  A --> R1[+ residual]
  C --> R1
  R1 --> N2[rms_norm]
  N2 --> F{L.moe?}
  F -->|yes| M["router gemv_f32 → +exp_probs_b →<br/>partial_sort top-k → Σ w · expert gemv →"]
  F -->|no| D["dense FFN gemv"]
  M --> R2[+ residual]
  D --> R2
  R2 --> L2["final norm → lm_head gemv → argmax/sample"]
```

Every matmul here is a **GEMV over one row**: the token cost is the bytes read, so
`ms/token ≈ (bytes read per token) / (effective GB/s)`. The MoE consequence: a token touches only
`n_expert_used` of `n_expert` experts per MoE layer, so per-token expert bytes are
`n_expert_used/n_expert` of the expert stack — the architecture's whole point
(`docs/architecture/moe-routing.md`).

## 6. CPU ↔ GPU dataflow (the hybrid axes)

Weights are permanently resident on exactly one device (`tools/kata_place.cpp:3-12` rationale); a
"hybrid" run moves **activations** across PCIe per token, per layer:

| Plan | Weights | KV | Per-token traffic over PCIe | Code |
|---|---|---|---|---|
| `cpu-only` | CPU | CPU | 0 | default |
| `--gpu-fixed --gpu-kv --gpu-experts … --gpu-router` (full GPU) | GPU | GPU | ~1 message/token (input+output rows) | — |
| `--gpu-fixed` (experts flag omitted) | fixed GPU | CPU | fixed layers' activations cross; experts run on CPU | `model.cpp:2083-2103, 2171-2174` |
| `--gpu-kv` | CPU | GPU | K/V rows + activations | `model.cpp:2066, 2171-2174` |
| `--gpu-experts-pct P` | P % of each MoE layer's experts on GPU | — | per-layer split, expert hits split CPU/GPU | `model.cpp:2215-2305` |
| `--gpu-auto` | auto by heatmap | auto | auto | `placement.cpp:100-174` |

**Counting rule (a real trap, `placement.h:45-46` + `placement.cpp:184-194`):** `--gpu-experts N`
*turns expert residency on* and `N == 0` means **all** experts, not none. "Experts on CPU" is the
absence of the flag, and `--gpu-experts 0 --gpu-router` is therefore legal (router GPU + all
experts GPU) — the `EXP-0088` throw fires only when `experts != Device::Gpu`, i.e. when the flag is
omitted. A partial split needs `--gpu-experts-pct P` (or an explicit bitmap via the API).
Auto priority: scratch → fixed → KV → experts+router, with a headroom of 1536 MiB (Windows) /
128 MiB (else) (`placement.cpp:13-17`); experts ranked by `partial_sort` on heatmap counts
(`placement.cpp:157-164, 196-204`).

## 7. Threading model

- `ThreadPool` (`src/pool.cpp`): caller participates, adaptive spin (4× observed gap, cap 20000 µs,
  floor 8000 µs, `include/kata/throttle.h:15,28`), atomic completion counter, only the last worker
  takes the mutex. `KATA_MAX_THREADS` caps `default_threads` (`pool.cpp:195-200`).
- Core pinning exists for `_WIN32` only (`pool.cpp:36-99,101-107`); Linux is unpinned.
  `pool.cpp:67` (`std::vector<DWORD_PTR> core_masks;`) is outside the `#ifdef` → the Linux build
  breaks there (`docs/build.md` §5, `docs/troubleshooting.md` §1).
- Kernel parallelism: row-split GEMV/GEMM via `pool.run`; decode GEMV is bandwidth-bound so
  measured scaling is ~1.8× from 1→6 threads (10.51 → 19.17 tok/s), prefill 4.0× (21.1 → 84.8
  tok/s) — `docs/performance.md` §2. 12 threads (SMT siblings) is not faster.
- One `Model` = one sequence; `prefill_logits`/`verify_drafts` explicitly throw on reentry
  (`model.cpp:2816, 2891`). No thread-safety contract in the public headers (`docs/api.md`).

## 8. Memory model

- Weights: mmap of the GGUF, `general.alignment` (default 32) — `gguf.cpp:234-241, 273`. Pages are
  demand-in; a 5.16 GB Q4_K file exceeds 15 GiB? no — it fits, and RSS growth tracks touched
  experts (measured peak RSS: `docs/performance.md` §3).
- Activations: flat `std::vector<float>`, ubatch-sized (`model.cpp:437-452`), preallocated at load;
  no per-token allocation in the decode loop.
- KV: head-major f32, `n_layer × n_ctx × n_head_kv × head_dim` (`model.cpp:372,376`), int8 V
  optional; CPU allocation uses `n_layer`, not the number of attention layers → a 4× over-suspend
  for LFM2.5-8B (6 attn layers of 24) (`docs/memory-layouts.md` §3).
- Conv state: O(1) per layer (`model.cpp:382`).
- All byte layouts, offsets, and formulas: `docs/memory-layouts.md`.

## 9. Where to start reading, per task

| Task | Read |
|---|---|
| add an architecture | `docs/extending.md` §1, `model.cpp:2503-2680` |
| add a block type | `docs/extending.md` §2 + the 4 loops (`2412-2462`, `1887-1922`, GPU decode, GPU prefill) |
| add a quant format | `docs/extending.md` §3 (10 touch points) |
| add a kernel | `docs/extending.md` §4 + dispatch precedent `gemv.cpp:561-575` |
| change KV layout | `docs/memory-layouts.md` §3 + `docs/architecture/kv-cache-and-state.md` |
| change placement rules | `docs/architecture/placement-and-offload.md` + `placement.cpp:51-91` (validation must stay loud) |
| run a benchmark | `docs/performance.md`, `docs/testing.md`, `docs/experiments/INDEX.md` |

## 10. Known structural weaknesses (code-verified, not opinions)

1. No CPU path for qwen35 GDN: `model.cpp:2433-2439` and `1913-1914` have no branch, and `mmn`
   accepts types 12/14 only (`1178-1187`) → the second supported arch cannot execute on CPU at all.
2. Forward-pass type gates (12/14) are narrower than the kernel set: Q4_0 GEMV exists
   (`gemv.cpp:19-243`) but is unreachable.
3. `Backend` base methods are silent no-ops; `CpuBackend` leaves the typed/GDN/repack set
   unimplemented (`backend.cpp:61-292`) → silent zero-work calls are possible.
4. `backend()` ignores the GPU (`backend.cpp:309-311`) despite its comment.
5. `gemm.cpp:51` sets `MR = 16` unconditionally while the adjacent comment says 16 needs AVX-512 —
   the AVX2 build runs the 16-row tile the comment warns against (re-measure before trusting it).
6. CPU KV is allocated for all layers, not for the attention layers only (4× at LFM2.5-8B).
7. hipBLAS/hipBLASLt fast paths are `_WIN32`-only: the `m ≥ 32` path does not exist on Linux.
8. `pool.cpp:67` breaks the Linux build (one line, fix pending owner decision).
9. No ISA gate in tests/tools → SIGILL on AVX2 machines (`docs/testing.md` §4).
10. No `--help` for 15 parser flags; unknown flags silently ignored (`docs/cli-reference.md`).
