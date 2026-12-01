# kata — public C++ API surface

**Audience:** anyone embedding the engine, and AI agents that must call it correctly.
**Source of truth:** `include/kata/*.h` (all 24 headers) plus the implementations in `src/` that define each contract. Update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

Everything below was read from the headers and the implementing `.cpp`, and the example in §9 was compiled and run on this machine: AMD Ryzen 5 5500U (Zen 2, AVX2, no AVX-512), 6C/12T, 15 GiB, Linux, GCC 16.2.1. The library was built from a clean copy of `db9eb9f` at `/tmp/kata-clean` with the `src/pool.cpp:67` shim described in `docs/build.md`.

## 1. Header map

| Header | What it owns |
|---|---|
| `model.h` | `Model`, `ModelState`, all inference entry points (`model.h:19-109`) |
| `config.h` | `Config`, `resolve_config`, `describe` (`config.h:20-51`) |
| `placement.h` | `Device`, `KvDtype`, `DeviceCaps`, `ModelMemoryProfile`, `Placement`, `PlacementPlan`, resolvers (`placement.h:10-89`) |
| `sampler.h` | `SamplerConfig`, `Sampler` (`sampler.h:11-47`) |
| `tokenizer.h` | `Tokenizer`, `ChatMessage` (`tokenizer.h:11-61`) |
| `gguf.h` | `GgufFile`, `GgufTensor`, the ggml type tables (`gguf.h:11-62`) |
| `backend.h` | `Backend` interface + all kernel arg structs, `cpu_backend()/gpu_backend()/backend()` (`backend.h:293-394`) |
| `device.h` | `DeviceBuffer`, `DeviceGraph` — move-only RAII handles (`device.h:24-73`) |
| `pool.h` | `ThreadPool` (`pool.h:10-34`) |
| `throttle.h` | `max_threads()`, `duty()`, `pause_since()` — benchmark load guard, header-only (`throttle.h:13-45`) |
| `server.h` | `ServerConfig`, `run_openai_server` (`server.h:14-26`) |
| `types.h` | Block layouts + `static_assert`ed sizes for every quant format (`types.h:8-134`) |
| `quant.h`, `gemv.h`, `gemm.h`, `norm.h`, `rope.h`, `attn.h`, `prefill.h`, `shortconv.h` | Kernel families. Each exposes a scalar `*_ref` and the SIMD path side by side |
| `cpu.h` | `Isa` enum + `cpu_isa()` runtime detection (`cpu.h:5-9`) |
| `prof.h` | `StageCheck`, `check_stages`, `print_stage_check` — stage-sum reconciliation (`prof.h:18,28,46`) |
| `simd.h`, `iq_tables.h` | Internal x86 helpers and IQ codebooks; not stable API |

## 2. `Model` — the inference surface

`Model` is non-copyable and pimpl'd: the only members are `cfg_` and `std::unique_ptr<Impl> p_`, plus five cached sizes (`model.h:102-108`). `cfg_` is declared before `p_` deliberately so the impl is constructed from the already-resolved config (`model.h:104-107`, `model.cpp:2495`).

| Member | Line | Contract |
|---|---|---|
| `Model(Config cfg = {})` | `model.h:23` | Resolves config **once** here via `resolve_config` (`model.cpp:2495`); creates the shared `ThreadPool` at `default_threads(cfg.threads)` (`model.cpp:2489`). |
| `load(path, n_ctx)` | `model.h:28` | Opens the GGUF, reads arch metadata, resolves + validates placement, mmaps weights. Throws on every failure (see §7). |
| `forward(token, ModelState&)` | `model.h:35` | Returns `n_vocab` floats **owned by the Model, valid until the next call** — the impl returns `logits.data()` of a member vector (`model.cpp:2485`, member declared `model.cpp:239`). |
| `prefill(tokens, n, st)` | `model.h:40` | One pass over `n` tokens; only the **last** row's logits come back, same ownership rule (`model.h:37-40`). |
| `prefill_logits(tokens, n, st, out)` | `model.h:47` | Caller-owned `out` of `n * n_vocab()` floats, row-major (`model.h:42-47`). For verification only: it costs one extra `lm_head` per row. |
| `truncate(st, pos)` | `model.h:53` | Rewinds the shortconv ring buffers and the position counter; the KV cache needs no work (`model.h:49-53`). |
| `speculative_step(...)` | `model.h:58` | Self-speculative MoE decode: drafts with top-1 expert per layer, verifies in one batched pass. |
| `verify_drafts(...)` | `model.h:65` | Batched verification of externally proposed drafts. |
| `perplexity(tokens, n, n_ctx_chunk, counted)` | `model.h:74` | Teacher-forced mean of `exp(-log p)`, llama.cpp chunking convention (`model.h:70-74`). |
| `heatmap_start()` / `heatmap_take()` | `model.h:83-84` | Arm, run anything, collect pooled `[layer][expert]` counts, disarm (`model.h:80-85`). |
| `routing_record_start()` / `routing_record_take()` | `model.h:97-98` | Per-decode-step expert list, `TokenRouting{expert, n_moe_layer, n_expert_used}` (`model.h:92-98`). |
| `n_vocab()/n_embd()/n_layer()/n_expert()/n_moe_layer_count()` | `model.h:76-99` | Cached metadata, valid after `load`. |
| `reset()`, `save_conv_state()`, `restore_conv_state()` | `model.h:29-31` | Sequential-state snapshot/rewind (`model.cpp:2688,2715`). |
| `placement_summary()` | `model.h:100` | `PlacementPlan::describe()` string (`model.cpp:2727`). |

## 3. Supporting types

| API | Line | Notes |
|---|---|---|
| `Sampler(SamplerConfig)` / `sample(logits, n_vocab, history)` | `sampler.h:22,24` | `temp <= 0` = greedy, `top_k <= 0` disables, `top_p >= 1` disables, `repeat_penalty == 1.0` disables (`sampler.h:12-17`). `history` is the whole sequence; only the last `repeat_last_n` are used. |
| `Tokenizer::load(const GgufFile&)` | `tokenizer.h:20` | Throws `"tokenizer: empty vocab in GGUF"` if the file has no vocab (`tokenizer.cpp:146`). |
| `Tokenizer::encode(text, add_bos, parse_special)` | `tokenizer.h:22` | BOS is appended only when `add_bos && bos_id_ < vocab_.size()` (`tokenizer.cpp:266`). |
| `decode` / `decode_token` / `format_chat` | `tokenizer.h:26,28,30` | `format_chat` picks ChatML / LFM2 / Llama3 templates (`tokenizer.h:16-17`). |
| `GgufFile::open(path)` | `gguf.h:28` | `std::runtime_error` on malformed/unsupported file; metadata is memory-mapped and never copied (`gguf.h:9-10`). |
| `ggml_type_block_size / _size / _name` | `gguf.h:60-62` | The three tables that decide whether a tensor can be loaded at all (see `docs/extending.md`). |
| `run_openai_server(model, tok, cfg)` | `server.h:26` | Blocking single-model HTTP/1.1 + SSE server. Endpoints handled: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions` (plus the `/v1`-less aliases) — `server.cpp:641,646,655,656`. |
| `resolve_config` / `describe` | `config.h:47,51` | Env precedence: explicit value → `KATA_*` → default (`config.h:46`, `config.cpp:17-48`). `describe` names only results-changing knobs (`config.cpp:50-66`). |
| `resolve_placement` / `validate_placement` | `placement.h:82,87` | `resolve_placement` is `[[nodiscard]]`; both throw on an impossible placement (`placement.cpp:51-91`). |
| `cpu_backend()` / `gpu_backend()` / `backend()` | `backend.h:388,391,394` | See the caveat in §6. |
| `DeviceBuffer` / `DeviceGraph` | `device.h:24,56` | Move-only, copy-deleted; `upload/download/zero`, `valid()`, `explicit operator bool` (`device.h:30-43`). |
| `ThreadPool::run(fn)` | `pool.h:21` | Runs `fn(worker_index)` on every worker **including the caller as worker 0**, returns when all are done (`pool.h:19-21`). |
| `ThreadPool::default_threads(requested)` | `pool.h:25` | `requested == 0` → `hardware_concurrency()/2`, then `min` with `throttle::max_threads()` (`pool.cpp:195-200`). |
| `ThreadPool::set_spin_us(us)` | `pool.h:28` | `0` keeps the adaptive spin budget (`pool.h:27`, `pool.cpp:202`). |

## 4. Ownership rules

| Object | Owner | Lifetime rule |
|---|---|---|
| `forward`/`prefill` logits | `Model` | Pointer invalidated by the next engine call; copy it if you need both rows (`model.h:33-35`). |
| `prefill_logits` output | caller | Exactly `n * n_vocab()` floats, `out[i*n_vocab + v]` is row `i` (`model.h:46`). |
| Weights | `GgufFile` (mmap) inside `Model::Impl` | Never copied; `Model::load` opens its own `GgufFile` (`model.cpp:2500`). Pointers into it are valid while the `Model` lives. |
| `DeviceBuffer` | the handle | Move-only RAII (`device.h:32-33`). |
| `ThreadPool` | `Model::Impl` | One pool per `Model`, shared by every kernel inside it (`model.cpp:2489`). |
| KV cache, conv state | `Model::Impl` | `std::vector` slabs; `truncate` rewinds, nothing is reallocated (`model.h:49-53`). |

## 5. Threading and reentrancy — the honest position

No header declares a reentrancy guarantee. The verified position:

- **A single `Model` drives one sequence.** `ModelState` is per-sequence and the KV/conv slabs are per-`Model` (`model.h:11-17`, `model.cpp:217-230`).
- **Two engine calls are explicitly rejected as non-reentrant**, by a sentinel pointer that is armed for the duration of the call:
  - `kata: prefill_logits is not reentrant` — `model.cpp:2816`
  - `kata: verify_drafts is not reentrant` — `model.cpp:2891`
- **The pool is shared inside a `Model`.** Kernel drivers take it by reference (`gemv.h:32`, `gemm.h:38`) and `run` is a fan-out/join barrier (`pool.h:19-21`), so kernels must not recursively call `run`.
- **Safe to share across threads:** `GgufFile::tensors()`/metadata reads (read-only after `open`), `Tokenizer` (`encode`/`decode` are `const`, `tokenizer.h:22-28`), `Sampler::apply_penalty` (declared `const`, mutates only `logits`), `Placement`/`ModelMemoryProfile` pure functions.
- **`Sampler::sample` is not `const`** — it consumes the RNG and reuses scratch members (`sampler.h:24,39-42`). One `Sampler` per thread.
- `ThreadPool::run` is safe from the caller thread, which acts as worker 0 (`pool.h:19-21`).

## 6. Backend selection caveat

`backend.h:393` documents `backend()` as "Picks the fastest available on first call." The implementation is unconditional:

```cpp
const Backend & backend() { return cpu_backend(); }   // backend.cpp:309-311
```

`gpu_backend()` returns `hip_backend_if_available()` under `KATA_HAS_HIP` and `nullptr` otherwise (`backend.cpp:301-307`). So code that wants the GPU must call `gpu_backend()` and check for `nullptr` (that is exactly what the HIP tests do — `tests/test_hip_kernels.cpp:17-18`). Treat the header comment as stale; the code is the contract.

## 7. Exception surface

Everything throws `std::exception`-derived types; there are no error codes.

| Condition | Type | Message site |
|---|---|---|
| Missing GGUF key (e.g. a foreign architecture) | `runtime_error` | `gguf: missing key <k>` — `gguf.cpp:330-333` (`u32`); same shape for `f32/str/str_array/i32_array` at `gguf.cpp:325-348` |
| Unknown tensor type in the GGUF | `runtime_error` | `gguf: unsupported tensor type N` — `gguf.cpp:291-293` |
| Truncated / out-of-range tensor | `runtime_error` | `gguf.cpp:246,248,280,294,303,312` |
| Unsupported weight type in the CPU forward | `runtime_error` | `model.cpp:76` (`gemv_quant` accepts 12/14) |
| Unsupported weight type in the CPU prefill | `runtime_error` | `model.cpp:1185` (`mmn` accepts 12/14) |
| `n_expert_used` out of range / > 16 | `runtime_error` | `model.cpp:2542-2545` |
| `n_embd % n_head != 0` | `runtime_error` | `model.cpp:2546-2547` |
| Token outside vocabulary | `runtime_error` | `model.cpp:935,1271` |
| Context full | `runtime_error` | `model.cpp:1546,1892,2361,2416` |
| `truncate` forward / outside chunk | `runtime_error` | `model.cpp:2829,2849` |
| Non-reentrant verifier call | `runtime_error` | `model.cpp:2816,2891` |
| Impossible placement | `runtime_error` | `placement.cpp:55-90` |
| Bad sampler parameters, null logits | `invalid_argument` | `sampler.cpp:15,18,21,47-48,68` |
| Empty vocabulary, NaN logits | `runtime_error` | `sampler.cpp:67,80,102,131` |
| CpuBackend called on a GPU-only op | `runtime_error` | `backend.cpp:281-291` (`moe_gpu_layer`, `capture_graph`, `launch_graph`) |

Note the asymmetry: `Backend` base methods that are GPU-only are **empty no-op bodies**, not `= 0` — `backend.h:309-310,312-313,315,317-321,323,328-329,344-345,348-354,370-372,379-380` — and `CpuBackend` does not override them (`backend.cpp:61-292` contains no `gemv_typed`, `gemm_typed_f32`, `dequant_to_f32`, `gdn_delta`, `repack_q4_K` or `moe_prefill_*`). Calling those on `cpu_backend()` does **nothing, silently**. `docs/extending.md` lists this as the top hazard when adding a format.

## 8. Minimal working example

`/tmp/api_example.cpp` (GGUF metadata → tokenizer → `Model` → greedy `Sampler` → decode). Library build:

```sh
printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h
cmake -S /tmp/kata-clean -B /tmp/kata-shim2 -G Ninja \
      -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build /tmp/kata-shim2 --target kata_core
```

Compile and link command, run verbatim:

```sh
g++ -std=c++20 -O2 -I /tmp/kata-clean/include /tmp/api_example.cpp -o /tmp/api_example \
    -L /tmp/kata-shim2 -lkata_core -lpthread
```

That compile emitted **no diagnostics**. Program output (real, `exit=0`, wall 0.6 s, byte-identical on two consecutive runs) with `KATA_TEST_MODEL`-style path `/home/medovarov/models/gguf/LFM2.5-8B-A1B-Q4_K_M.gguf.part` (a complete `lfm2moe` file, 5,155,564,768 bytes, 256 tensors):

```
arch=lfm2moe alignment=32 n_tensors=256
prompt=6 tokens bos=124894 eos=124900
first5: 124894 597 5205 302 3980
roundtrip=The capital of France is
loaded: n_vocab=128000 n_embd=2048 n_layer=24
pos=6 next=278  the
pos=7 next=3270  city
```

The same binary against `/home/medovarov/models/qwythos/Qwythos-9B-Q4_K_M.gguf` (`qwen35`) shows the CPU-path gap end to end — loading succeeds, the first prefill does not (stdout lines above, then stderr, `exit=1`):

```
arch=qwen35 alignment=32 n_tensors=427
prompt=5 tokens bos=4294967295 eos=248046
first5: 760 6511 314 9338 369
roundtrip=The capital of France is
loaded: n_vocab=248320 n_embd=4096 n_layer=32
ERROR: kata: unsupported weight type in prefill: 0
```

The `F32` (`type 0`) `token_embd` reaches `mmn`, which accepts 12 and 14 only (`model.cpp:1178-1186`). `bos=4294967295` is `UINT32_MAX`, the "no BOS" sentinel (`tokenizer.h:51`), so `encode(..., add_bos=true)` legitimately added nothing (`tokenizer.cpp:266`).

## 9. API docs generation

**Not configured.** There is no `Doxyfile` and no doxygen config anywhere in the tree (verified: `find . -iname 'Doxyfile*' -o -iname '*doxygen*'` returns nothing), and no API docs target exists in `CMakeLists.txt`. The `///`-comment style used in `placement.h`, `device.h`, `server.h`, `tokenizer.h` is not wired to a generator. Prescribing one is out of scope for this page; the human-maintained tables above are the API docs of record.
