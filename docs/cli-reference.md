# kata — CLI reference

**Audience:** user (flags to run with), contributor (defaults you must not change silently), AI agent (the surface of record).
**Source of truth:** `run/kata_run.cpp:19-145` (parser), `include/kata/config.h:20-44` (`Config`), `include/kata/placement.h:41-60` (`Placement`), `include/kata/sampler.h:11-18` (`SamplerConfig`), `include/kata/server.h:14-21` (`ServerConfig`), `bench/*.cpp` (each benchmark's own parser).
**Verified against commit:** `db9eb9f` (2026-12-01). Defaults are the C++ initializer values, cited per row.

## 0. Facts that apply to every binary

| Fact | Evidence |
|---|---|
| Parsing is hand-rolled `strcmp` over `argv`. There is **no** `--help` flag in the repo; running with too few arguments prints a usage block and exits `2`. | `run/kata_run.cpp:20-30`, no `--help` string anywhere |
| **No short options** (`-t`) exist. | `run/kata_run.cpp:76-144` |
| **No `--flag=value` form.** The value is always the next `argv` element. | `run/kata_run.cpp:76` (`argv[++i]`) |
| Unknown flags are **silently ignored** — the `if/else if` chain has no trailing `else`. A typo is a no-op. | `run/kata_run.cpp:75-145` |
| A flag given as the **last** argument dereferences `argv[argc] == nullptr`. UB, not a clean error. | every `argv[++i]` at `run/kata_run.cpp:76-144` |
| `src/server.cpp` parses **no** CLI (no `argc`/`argv`); all server flags come from `kata_run`. | grep `argc\|argv` in `src/server.cpp` → 0 matches |

## 1. `kata_run` — the engine binary

`CMakeLists.txt:90`, `run/kata_run.cpp`.

### 1.1 Positional arguments

| Position | Type | Rule | Evidence |
|---|---|---|---|
| `argv[1]` `<model.gguf>` | path, **required** (`argc < 3` → usage, exit 2) | opened twice: once for sampling metadata (`:65`), once for the tokenizer (`:160`) and the model (`:168`) | `run/kata_run.cpp:20,31,65,160,168` |
| `argv[2]` `<tok,tok,...>` | comma/space-separated decimal token ids, **optional** | if `argv[2][0] == '-'` it is treated as a flag and parsing starts at `argv[2]`; otherwise tokens are `strtoul`-parsed from `argv[2]` and flags start at `argv[3]` | `run/kata_run.cpp:33-41` |

### 1.2 Execution flags

| Flag | Type | Default (initializer) | Accepted values / rule | Effect | Parse / use |
|---|---|---|---|---|---|
| `--n-ctx` | `size_t` | `64` (`run/kata_run.cpp:42`) | `strtoul`, unvalidated | context length for `Model::load`; also becomes `ServerConfig.n_ctx` | `:76` → `:168`, `:182` |
| `--threads` | `unsigned` | `Config::threads = 0` (`config.h:22`) → physical cores, capped by `KATA_MAX_THREADS` | `strtoul` | thread-pool size | `:87` → `model.cpp:2489`, `pool.cpp:195-200` |
| `--ubatch` | `size_t` | `Config::ubatch = 0` (`config.h:24`) → `min(n_ctx, 1024)` (`model.cpp:426`) | `strtoul` | prefill chunk width; on the GPU path the chunk is additionally capped at 512 (`model.cpp:1550`) | `:88` → `model.cpp:427-431` |
| `--kv-int8` | `size_t` | `Config::kv_int8_min_kv = 0` (`config.h:27`) = **off** | `strtoul` | CPU int8 **V-cache** from that cached position. K is never int8-quantized on CPU (`model.cpp:219-221`) | `:89` → `model.cpp:370` |
| `--spin` | `unsigned` µs | `Config::spin_us = 0` (`config.h:29`) = adaptive | `strtoul` | pins the pool spin budget | `:90` → `model.cpp:2490` → `pool.cpp:202` |
| `--serial` | none | `false` (`:49`) | presence | decode the prompt token-by-token instead of one prefill chunk | `:86` → `:197,200,203` |
| `--profile` | none | `Config::profile = false` (`config.h:30`) | presence | per-stage timing + reconciliation (`[reconcile]` lines, `prof.h:47`) | `:91` → `model.cpp:2631` |
| `--router-log` | none | `Config::router_log = false` (`config.h:31`) | presence | MoE routing log | `:92` → `model.cpp:2632` |

### 1.3 Sampling flags

Defaults come from `SamplerConfig` (`include/kata/sampler.h:11-18`) and are **overridden by the GGUF**
before the flag loop runs (`run/kata_run.cpp:63-74`): `general.sampling.top_k`,
`general.sampling.temp`, `general.sampling.penalty_repeat`, `general.sampling.top_p`. A CLI flag
wins over the GGUF value.

| Flag | Type | Struct default | GGUF key read first | Rule | Parse |
|---|---|---|---|---|---|
| `--temp` | `float` | `0.8f` (`sampler.h:12`) | `general.sampling.temp` (`:67`) | `strtof`; `<= 0` ⇒ greedy | `:79` |
| `--top-k` | `int` | `40` (`sampler.h:13`) | `general.sampling.top_k` (`:66`) | `atoi`; `<= 0` disables | `:80` |
| `--top-p` | `float` | `0.9f` (`sampler.h:14`) | `general.sampling.top_p` (`:70`) | `strtof`; `>= 1` disables | `:81` |
| `--repeat-penalty` | `float` | `1.0f` (`sampler.h:15`) | `general.sampling.penalty_repeat` (`:68`) | `strtof`; `1.0` disables | `:82` |
| `--repeat-last-n` | `int` | `64` (`sampler.h:16`) | — | `atoi` | `:84` |
| `--seed` | `uint64_t` | `0` (`sampler.h:17`) | — | `strtoull` | `:83` |

Sampling validation throws: `kata: sampler temperature must be a finite number`,
`top_p must be in (0, 1]`, `repeat_penalty must be positive` (`src/sampler.cpp:15-21`), and
`kata: NaN in logits` (`sampler.cpp:80-131`).

### 1.4 Generation-mode flags (mutually exclusive loops)

| Flag | Type | Default | What the loop does | Use |
|---|---|---|---|---|
| `--greedy` | `size_t` N | `0` (`:43`) | legacy argmax decode of N steps, no sampling | `:288-299`, summary `:320-323` |
| `--gen` | `size_t` N | `0` (`:44`) | sampled generation of N tokens; stops at EOG | `:209,213,233,275` |
| `--spec` | `size_t` K | `0` (`:45`) | self-speculative MoE decode with draft width K (`Model::speculative_step`) | `:113` → `:211,220` |
| `--prompt-lookup` | none | `false`, **preset by env** `KATA_PROMPT_LOOKUP` (`:46`) | n-gram prompt-lookup drafting (`Model::verify_drafts`) | `:114` → `:233,241-271` |

End-of-generation: `tokenizer.ggml.eos_token_id` from the GGUF (`:73`) **plus a hard-coded second
EOG id `124895`** (`:214,224,236,264,277`).

### 1.5 Placement flags (CPU / GPU / hybrid)

`Placement` defaults from `include/kata/placement.h:41-60`. Every GPU flag on a CPU-only build or a
build with no GPU device throws `kata placement: GPU placement requested, but no GPU device is
available` (`src/placement.cpp:56`).

| Flag | Type | Default | Effect | Parse / use |
|---|---|---|---|---|
| `--gpu-auto` | none | `auto_place = false` (`placement.h:57`) | auto-place components into VRAM by priority: scratch → fixed → KV → experts+router (`placement.cpp:100-174`) | `:93` |
| `--vram-mb` | `size_t` MiB | `vram_budget_bytes = 0` (`placement.h:59`) = no cap | VRAM cap; `strtoull × 1024²` | `:94` → `placement.cpp:112,118,80-84` |
| `--gpu-fixed` | **none (bool)** | `fixed = Device::Cpu` (`placement.h:42`) | non-expert weights on GPU. **Boolean** — the budget is `--vram-mb` (ADR 0002 documents `--gpu-fixed MB`, which does not exist) | `:95` |
| `--gpu-kv` | none | `kv = Device::Cpu` (`placement.h:43`) | KV cache on GPU | `:96` |
| `--gpu-experts` | `size_t` | `experts_on_gpu = 0` (`placement.h:46`) = **all** | pins N `(layer, expert)` slabs on GPU and sets `experts = Gpu` | `:97-99` → `placement.cpp:188-189` |
| `--gpu-experts-pct` | `double` | `gpu_experts_pct = 0.0` (`placement.h:48`) | fraction of experts on GPU; validated `∈ [0,100]` (`placement.cpp:71-73`) | `:100-102` |
| `--gpu-router` | none | `router = Device::Cpu` (`placement.h:55`) | MoE router on GPU. Requires experts on GPU: throws `kata placement: GPU router requires experts on GPU (EXP-0088)` | `:103` → `placement.cpp:75-78` |
| `--gpu-argmax` | none | `Config::gpu_argmax = false` (`config.h:43`) | two-stage GPU argmax: 4-byte D2H instead of `n_vocab` floats | `:104` → `model.cpp:2393,2869,2945` |
| `--kv-type` | enum string | `gpu_kv_dtype = KvDtype::Int8` (`config.h:41`) | accepts `int8`, `fp16`, `fp32`, **`int4`**. The error message lists only `int8|fp16|fp32` — it is **wrong about the parser**, which does accept `int4` (`:110`, `KvDtype::Int4` at `placement.h:11`) | `:105-112` → `model.cpp:553-560` |
| `--save-heatmap` | path | `nullptr` (`:48`) | start routing telemetry, write `[n_layer*n_expert]` `uint64` counts | `:120` → `:193,309-316` |
| `--heatmap` | path | empty vector (`placement.h:53`) | read a binary `uint64[]` of measured routing heat so the hottest experts fill VRAM. Size must be `n_moe_layer × n_expert` for ranking to apply (`placement.cpp:157,197`); a length mismatch is **silently ignored** | `:121-137` |

### 1.6 I/O and server flags

| Flag | Type | Default | Effect | Parse / use |
|---|---|---|---|---|
| `--dump` | path | `nullptr` (`:47`) | write final logits, `n_vocab` floats, raw binary. fopen failure → `perror("dump")`, exit 1 | `:85` → `:303-308` |
| `--tokens-file` | path | appends to the token list | **binary `uint32[]`** of token ids. fopen failure → `perror("tokens-file")`, exit 2 | `:138-144` |
| `--prompt` | string | `""` (`:54`) | text prompt; encoded only when the token list is empty (`Tokenizer::encode`) | `:119` → `:162-164` |
| `--serve` | none | `false` (`:50`) | start the OpenAI HTTP/SSE server (blocking) | `:115` → `:158,173-186` |
| `--host` | string | `"127.0.0.1"` (`:51`, matches `server.h:15`) | bind address | `:116` → `server.cpp:588,611` |
| `--port` | `uint16_t` | `8080` (`:52`, `server.h:16`) | bind port; `strtoul` then a silent narrowing cast | `:117` |
| `--model-name` | string | `""` → basename of the model path (`:53,174-177`; `server.h:17` says `"kata"` which `kata_run` overrides) | id reported by `/v1/models` | `:118` → `:181,646-650` |

**Trap:** `ServerConfig::n_ctx` defaults to 4096 (`server.h:18`), but `kata_run` overwrites it with
`--n-ctx`, whose default is **64**. `--serve` without `--n-ctx` therefore serves a 64-token context.
Verified server banner: `Context : max=1024 kv=int8 threads=0 ubatch=0` for `--n-ctx 1024`.

### 1.7 Help-text vs. parser (required diff)

Help is printed at `run/kata_run.cpp:21-28`. Diffed against the parser:

- Implemented **and** in help (23): `<model.gguf>`, `<tok,tok,...>`, `--n-ctx`, `--dump`,
  `--tokens-file`, `--serve`, `--host`, `--port`, `--prompt`, `--gen`, `--threads`, `--ubatch`,
  `--kv-int8`, `--spin`, `--profile`, `--router-log`, `--gpu-auto`, `--vram-mb`, `--gpu-fixed`,
  `--gpu-kv`, `--gpu-experts`, `--gpu-experts-pct`, `--gpu-router`.
- Accepted by the parser, **missing from help** (15): `--greedy` `:77`, `--temp` `:79`, `--top-k` `:80`,
  `--top-p` `:81`, `--repeat-penalty` `:82`, `--seed` `:83`, `--repeat-last-n` `:84`, `--serial` `:86`,
  `--gpu-argmax` `:104`, `--kv-type` `:105`, `--spec` `:113`, `--prompt-lookup` `:114`,
  `--model-name` `:118`, `--save-heatmap` `:120`, `--heatmap` `:121`.
- In help but **not** accepted by the parser: none.
- Exit codes: `2` usage / bad `--kv-type` / file-open failures (`:29,111,123,133,140`), `1` on any
  `std::exception` (`:330-332`) and on `--dump` / `--save-heatmap` write failures (`:305,312`),
  `0` on success (`:329`).

### 1.8 Self-describing output

Every `kata_run` invocation prints the resolved configuration before loading, so a log line names
its own conditions (ADR 0002 rule 5):

```
sampling: temp=0.800 top_k=40 top_p=0.900 repeat=1.000
config: threads=6 ubatch=auto kv_int8_min_kv=0 prof=off router_log=off
placement: placement=cpu-only
loaded: n_vocab=248320 n_embd=4096 n_layer=32
```

Real capture, `db9eb9f`, Linux. The placement line is produced by
`PlacementPlan::describe()` (`placement.cpp:36-48`); a hybrid run prints
`placement=hybrid fixed=… kv=… experts=(N) router=… vram=…`.

## 2. `kata_ppl` — perplexity gate

Target `kata_ppl` (`CMakeLists.txt:71`), source `tools/pata_ppl.cpp` (filename typo). Positional
only — **it accepts no flags**:

| Argument | Type | Default | Rule | Use |
|---|---|---|---|---|
| `argv[1]` `<model.gguf>` | path, required | — | `argc < 3` → usage, exit 2 (`:9`) | `m.load(argv[1], n_ctx + 1)` `:33` |
| `argv[2]` `<tokens.bin>` | path, required | — | binary `uint32[]`; open failure → `kata: cannot open %s`, exit 1 (`:12`) | `:35` |
| `argv[3]` `n_ctx` | `size_t` | `512` (`:10`) | `strtoul` | perplexity chunk, and `n_ctx+1` for the model |
| `argv[4]` `max_tokens` | `size_t` | `2048` (`:16`) | `strtoul`; truncates the token list | `:17` |

Guard: fewer than 3 usable tokens → `kata: need at least 3 tokens`, exit 1 (`:18`).
Env: `KATA_PPL_GPU=1` switches to full-GPU placement (fixed+kv+experts+router, `gpu_kv_dtype = Fp32`)
(`:22-31`). Note it has **no try/catch**: a model-load failure aborts with an uncaught exception
(`:32-35`).

## 3. `kata_heat` — expert-routing skew

`tools/kata_heat.cpp`. Requires ≥ 3 args (`argc < 4` → usage, exit 1, `:91-94`).

| Argument / flag | Type | Default | Rule | Use |
|---|---|---|---|---|
| `argv[1]` `<model.gguf>` | path, required | — | — | `m.load(argv[1], max(n+gen+8, 64))` `:102` |
| `argv[2]` `<tokens.bin>` | path, required | — | binary `uint32[]`, capped at `n` | `:103` |
| `argv[3]` `<n_tokens>` | `size_t` | — | `strtoul` | prompt length |
| `--gen` | `size_t` | `0` (`:96`) | `strtoul`, loop `i + 1 < argc` from `i = 4` → **`--gen` as the last argument is ignored** | decode-half sampling loop `:113-131` |

Sampling is hard-coded (`temp 0.1`, `top_k 50`, `top_p 0.9`, `repeat 1.05`, `seed 1`, `:114-119`).
Reports chi-square vs uniform and top-8 / coldest-4 shares (`report()` `:35-86`).

## 4. `kata_place` — VRAM budget → tok/s curve

`tools/kata_place.cpp`. Requires ≥ 3 args (`argc < 4` → usage, exit 1, `:52-57`).

| Argument / flag | Type | Default | Rule | Use |
|---|---|---|---|---|
| `argv[1]` `<model.gguf>` | path, required | — | — | `:70`, GGUF re-opened `:120,142` |
| `argv[2]` `<tokens.bin>` | path, required | — | binary `uint32[]` | `:71` |
| `argv[3]` `<n_tokens>` | `size_t` | — | `strtoul` | `:58,70` |
| `--gen` | `size_t` | `32` (`:59`) | `strtoul` | decode steps captured `:103-107` |
| `--gpu-gbs` | `double` | `280.0` (`:60`) | `strtod` | assumed GPU bandwidth `:267,281,297` |
| `--handoff-us` | `double` | `28.0` (`:61`) | `strtod` | per-layer CPU↔GPU handoff cost `:288,298` |

**Help/parser gap:** the usage string (`:54`) documents `--gen` and `--gpu-gbs` only;
**`--handoff-us` is accepted (`:65`) and undocumented.** Fixed VRAM budgets are a hard-coded table
(`:216-219`) and the CPU rate is hard-coded `68.3e9` (`:223`) — model-specific constants, not
measured on the invoking machine.

## 5. `peak_bench` — frozen CPU peaks

`tools/peak_bench.cpp`, links **only** `Threads::Threads` (`CMakeLists.txt:96`).

| Argument | Type | Default | Use |
|---|---|---|---|
| `argv[1]` threads | `int` (positional) | `1` (`:74`) | `multi(nt, …)` `:57-68,79-91` |

Prints fp32 FMA GFLOP/s and int8 VNNI GMAC/s at unroll N ∈ {1,4,8,12}. Frozen constants
`kFrozenFp32 = 2642.0`, `kFrozenVnni = 4975.0` (`:98`); drift > 10 % **and** `nt >= 16` →
`peak drift: fp32 …(frozen …), vnni …` and exit 2 (`:99-105`).

**Verified:** on this machine (Zen 2, no AVX-512) `peak_bench 1` dies with `Illegal instruction`
(exit 132, core dumped) — the AVX-512 intrinsics at `peak_bench.cpp:20-32` have no ISA gate.
The frozen constants describe the 7950X3D. See `docs/testing.md` §4.

## 6. Benchmarks — all flags, per binary

Verified runners: `bench_gemv`, `bench_attn`, `bench_rope`, `bench_norm`, `bench_gemm`,
`bench_msweep` (CPU, no model). `bench_real_weights`, `bench_k4`, `bench_vs_ggml`, `bench_spec`,
`bench_batch`, `bench_qk_layout` are documented from the parser; `bench_qk_layout` SIGILLs on
this CPU (`docs/testing.md` §4).

| Binary | Flags (all) | Positional | Evidence |
|---|---|---|---|
| `bench_gemv` | `--rows` `--cols` `--mb` `--iters` `--threads` `--reps` `--kernel` `--allow-full-load` | — | `bench/bench_gemv.cpp:52-63`; **errors on an unknown flag** (`:62`) |
| `bench_attn` | `--heads` `--kv-heads` `--head-dim` `--iters` `--vector-only` `--phases` `--grouped` | — | `bench/bench_attn.cpp` |
| `bench_rope` | `--heads` `--head-dim` `--pos` `--iters` | — | `bench/bench_rope.cpp` |
| `bench_norm` | `--rows` `--cols` `--iters` | — | `bench/bench_norm.cpp` |
| `bench_gemm` | `--threads` `--q6` `--reps` | — | `bench/bench_gemm.cpp` |
| `bench_msweep` | *(none)* | `threads` (default 16, `:39`) | `bench/bench_msweep.cpp:39` |
| `bench_real_weights` | `--model` `--tensor` `--iters` `--list` `--threads` `--threads-list` | — | `bench/bench_real_weights.cpp:135` also reads `KATA_REPLICAS` |
| `bench_k4` | `--model` `--tensor` `--lib` `--mb` `--iters` `--threads` `--q6` | — | `bench/bench_k4.cpp` |
| `bench_vs_ggml` | `--rows` `--cols` `--mb` `--iters` `--lib` | — | `bench/bench_vs_ggml.cpp` |
| `bench_spec` | `--gen` `--depth` `--min-order` | `<model.gguf> <tok.bin>` | usage at `:68` |
| `bench_batch` | *(none)* | `<model.gguf> <tokens.bin>` | usage at `:68` |
| `bench_qk_layout` | `--selftest` `--npos` `--heads` `--nq` | — | `bench/bench_qk_layout.cpp:141,184`; frozen `2.48x @ nq=64`, ±10 % |
| `bench_spec2` | **no CMake target** | `<target.gguf> <draft.gguf> <tokens.bin> <K> [n_gen]` | usage at `:37` |
| `bench_hip_*` (4 files), `bench/hip/*.hip` (6 files) | HIP-only, no targets | — | `CMakeLists.txt:113-116` |

## 7. Environment variables — all 28

The ADR 0002 rule is: `KATA_*` is a research input, read **once** in `resolve_config`
(`include/kata/config.h:11-15`), never on a hot path. The documented exceptions are marked below.

| Variable | Read at | Default when unset | Effect |
|---|---|---|---|
| `KATA_THREADS` | `src/config.cpp:19` | `0` → physical cores, capped by `KATA_MAX_THREADS` | pool size, only when `Config::threads == 0` |
| `KATA_UBATCH` | `config.cpp:20` | `0` → `min(n_ctx,1024)` | prefill chunk width; `kata_run` prints `note: ubatch comes from KATA_UBATCH` (`run/kata_run.cpp:153`) |
| `KATA_KVQ` | `config.cpp:21` | `0` = int8 V-cache off | int8 V-cache start position; `kata_run` prints a note (`:155`) |
| `KATA_SPIN` | `config.cpp:22` | `0` = adaptive spin | pins pool spin budget. Note: **not** read by `pool.cpp` — `pool.cpp:40` says "this used to be", the value arrives via `ThreadPool::set_spin_us` |
| `KATA_DUMP` | `config.cpp:25` | empty = off | directory for per-layer `k_<name>.bin` intermediates (`model.cpp:357-358`) |
| `KATA_DUMP_POS` | `config.cpp:23` | `0` | decode position captured by those dumps |
| `KATA_PROF` | `config.cpp:30` | off | stage reconciliation `[reconcile]` (`prof.h:47`); env can only turn it ON |
| `KATA_ROUTER` | `config.cpp:31` | off | MoE routing log; ON only |
| `KATA_GPU_AUTO` | `config.cpp:32` | off | `placement.auto_place` |
| `KATA_VRAM_MB` | `config.cpp:33-36` | `0` = no cap | VRAM cap, MiB |
| `KATA_GPU_FIXED` | `config.cpp:37` | CPU | fixed weights on GPU (only if not already set) |
| `KATA_GPU_KV` | `config.cpp:38` | CPU | KV on GPU |
| `KATA_GPU_EXPERTS` | `config.cpp:39-45` | `0` = off | `experts = Gpu` + `experts_on_gpu = N` |
| `KATA_GPU_ROUTER` | `config.cpp:46` | CPU | router on GPU |
| `KATA_MAX_THREADS` | `include/kata/throttle.h:15` | `hardware_concurrency()/2` | hard cap on every thread count (`pool.cpp:199`) and in benches |
| `KATA_DUTY` | `throttle.h:28` | `0.90` (valid `(0,1]`) | duty-cycle idle **in benchmark harnesses only** — never read by the engine |
| `KATA_PROMPT_LOOKUP` | `run/kata_run.cpp:46` | off | enables prompt-lookup drafting (presence only) |
| `KATA_PPL_GPU` | `tools/pata_ppl.cpp:22` | CPU | full-GPU placement for the PPL gate; only a leading `1` counts |
| `KATA_GPU_REPACK` | `src/hip/hip_backend.cpp:472` | repack **off** | enables GPU-native q4_K/q6_K repack (types 1012/1014) |
| `KATA_SPEC_TOPK` | `src/model.cpp:2378` | `1` | active-expert count in the draft-argmax GPU graph, `max(1, v)`. **Lazily read once in a static** — the documented hot-path exception |
| `KATA_ATTN_SPARSE` | `src/hip/hip_kernels.hip:5443` | dense | sparse prefill attention for `head_dim <= 64`. Read inside `attn_prefill` (`static` init) — a `getenv` on a kernel-launch path |
| `KATA_USE_ROCBLAS` | `hip_backend.cpp:532` | disabled | rocBLAS GEMM. **`#ifdef _WIN32` only** (`:530`) — no effect on Linux |
| `KATA_ROCBLAS_PATH` | `hip_backend.cpp:535` | `rocblas.dll` default search | explicit DLL path (Windows only) |
| `KATA_USE_HIPBLASLT` | `hip_backend.cpp:643` | disabled | hipBLASLt heuristic GEMM (Windows only) |
| `KATA_HIPBLASLT_PATH` | `hip_backend.cpp:646` | `libhipblaslt.dll` default | explicit DLL path (Windows only) |
| `KATA_REPLICAS` | `bench/bench_real_weights.cpp:135` | auto-tiles to 768 MB, max 64 | weight replica count |
| `KATA_TEST_MODEL` | `tests/test_model.cpp:26` | `/home/medovarov/models/gguf/LFM2.5-8B-A1B-Q4_K_M.gguf` | model path for the test suite |
| `KATA_HIP_ARCH` | `CMakeLists.txt:45` | `gfx1100` | CMake cache variable → `--offload-arch`, not `getenv` |

`KATA_*` names that appear **only** in `docs/adr/0002` and are not read by code: `KATA_DUMP` is real,
`KATA_DUTY` is bench-only, and the ADR's `src/pool.cpp: KATA_SPIN` attribution is stale
(`pool.cpp:40`).

## 8. HTTP surface of `--serve`

No CLI of its own; all values come from `kata_run`. Endpoints, from `src/server.cpp`:

| Method / path | Line | Response |
|---|---|---|
| `OPTIONS` (preflight) | `:637` | CORS |
| `GET /health` | `:641` | `{"status":"ok"}` — **verified live** |
| `GET /v1/models`, `/models` | `:646` | `{"object":"list","data":[{"id":"<name>","object":"model","owned_by":"kata"}]}` — **verified live** |
| `POST /v1/chat/completions`, `/chat/completions` | `:655` | chat, SSE when `stream: true` |
| `POST /v1/completions`, `/completions` | `:656` | completions |
| anything else | `:657-661` | `404 Not Found {"error":{"message":"Not found"}}` — **verified live** |

Request JSON keys (`Json::num_or/bool_or/str_or` helpers `:61-71`):

| Key | Type | Default | Line |
|---|---|---|---|
| `stream` | bool | `false` | `:674` |
| `temperature` | number | server default (GGUF/CLI) | `:676` |
| `top_p`, `top_k`, `repeat_penalty`, `seed` | number | server defaults | `:677-682` |
| `max_tokens` (fallback `max_completion_tokens`) | number | `1024`, clamped to `n_ctx - prompt_len` | `:683-684,757` |
| `stop` | string or string[] | none | `:686-695` |
| `tools[].function.name/description/arguments` | array | none | `:700-709,415-416` |
| `messages[].role/content/tool_calls` | array | role defaults to `"user"` | `:715-738` |
| `prompt` (completions) | string | `""` | `:742` |

Error responses: `400 Bad Request {"error":{"message":"<json parse error>"}}` (`:666-670`),
`400 … "Prompt exceeds n_ctx"` (`:749-753`), `404 … "Not found"`. Socket failures
(`socket()`, `bind(%s:%u)`, `listen()`, `WSAStartup`) **print and continue** — they do not throw
(`:566,573,588,593`). A generation-time exception is **not** caught per-request: it propagates to
`kata_run`'s handler and terminates the server (observed: `error: kata: unsupported weight type in
prefill: 0` killed the process).
