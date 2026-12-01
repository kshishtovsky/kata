# kata — extending the engine

**Audience:** the next contributor, and AI agents adding an architecture, block type, quant format, kernel, test, or experiment.
**Source of truth:** `src/model.cpp`, `src/gguf.cpp`, `src/quant.cpp`, `src/gemv.cpp`, `src/gemm.cpp`, `src/backend.cpp`, `include/kata/*.h`, `CMakeLists.txt`, `tests/`. Update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01). Every line reference below was opened and read. The empirical claims (a qwen35 model loading then dying, the AVX2 test filter, the SIGILL benchmarks) were reproduced on this machine: Ryzen 5 5500U, AVX2, no AVX-512, GCC 16.2.1, CMake 4.4.5, Ninja.

Project truth hierarchy, in force for this whole repo: **code > tests/benches > docs > comments.** This page cites code. `docs/experiments/` is a journal of what was tried, not a source of facts; the `Backend` header comment at `backend.h:393` is already stale (see `docs/api.md` §6).

## 0. The five integration points

| You are adding | Touch points (all of them, or the change is incomplete) |
|---|---|
| Model architecture | `model.cpp:2504-2550` (arch dispatch + metadata), `:2571-2622` (per-layer `require()`), the four loops in §2 |
| Block type (layer kind) | `Layer` struct `model.cpp:42-68`; kind detection `:2577-2579`; decode `:2426-2460`; CPU prefill `:1904-1925`; GPU decode `:2038,2109,2130,2152`; GPU prefill `:1609,1694,1715,1728` |
| Quantization format | the 3 GGUF tables `gguf.cpp:126-204`; block struct + `static_assert` `types.h`; dequant `quant.cpp` + `dequantize_row:539-560`; GEMV/GEMM; forward gates `model.cpp:71-78,1178-1187`; GPU switches `hip_kernels.hip:5876,5906,5934,5962` |
| Kernel | scalar ref + SIMD + `cpu_isa()` dispatch + a test asserting agreement (see `docs/testing.md` §4) |
| Anything at all | `tests/` + `CMakeLists.txt:147-157`, and the invariants in §5 |

## 1. Adding a model architecture

### 1.1 How dispatch works today

There is no registry, no factory, and **no "unsupported architecture" error**. The entire dispatch is one `if` and a bare `else`:

```cpp
const std::string arch = f.architecture();
if (arch == "qwen35") { ... }        // model.cpp:2504
} else {                             // model.cpp:2528  → lfm2moe, unconditionally
    m.n_embd = f.u32("lfm2moe.embedding_length");   // :2529
```

Consequence, stated precisely: a foreign architecture is treated as `lfm2moe` and fails **at the first metadata key** with `gguf: missing key lfm2moe.<...>` thrown from `GgufFile::u32` (`gguf.cpp:330-333`). The message names a key, not the architecture. If you add an arch, the first change is adding a branch at `model.cpp:2504`; if you want an explicit "unsupported arch" error, you must add it — it does not exist.

Metadata is read per arch inside those branches: `model.cpp:2506-2527` (qwen35: 16 keys, 3 read through `has_key`, incl. `ssm_*`, `full_attention_interval`, `rope.dimension_count`) and `:2529-2539` (lfm2moe: 11 keys, 2 optional). Head dims differ by source: qwen35 reads `attention.key_length` (`:2513`), lfm2moe derives `head_dim = n_embd / n_head` (`:2548`). Validation throws live at `:2541-2547` (lfm2moe only: `l_cache > 0`, `0 < n_expert_used <= n_expert`, `n_expert_used <= 16`, `n_embd % n_head == 0`) and `:2562-2568` (`attn_k` divisible by `head_dim`; at least one attention layer). qwen35 gets **no** validation at all.

### 1.2 Layer kind and the tensor contract

Layer kind is decided by tensor presence, not by metadata:

```cpp
L.attn   = m.is_qwen35 ? (((il + 1) % m.full_attn_interval) == 0)   // model.cpp:2577
                       : (f.find(p + "attn_q.weight") != nullptr);
L.is_gdn = m.is_qwen35 && !L.attn;                                   // :2578
L.moe    = !m.is_qwen35 && (f.find(p + "ffn_gate_inp.weight") != nullptr);  // :2579
```

`require()` (`model.cpp:80-84`) throws `kata: missing tensor <name>`, so **your new block type must declare its tensor set** in the `if/else if/else` at `model.cpp:2580-2610` and match what your forward path reads:

| Kind | Required tensors (`model.cpp`) |
|---|---|
| attention | `attn_q/attn_k/attn_v/attn_output` + `attn_q_norm/attn_k_norm` (`:2581-2586`) |
| GDN (qwen35) | `attn_qkv`, `attn_gate`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`, `ssm_norm`, `ssm_alpha`, `ssm_beta`, `ssm_out` (`:2588-2596`) |
| shortconv | `shortconv.conv.weight`, `shortconv.in_proj.weight`, `shortconv.out_proj.weight` (`:2598-2609`) — the conv kernel is transposed into SoA at load (`:2599-2607`) |
| MoE FFN | `ffn_gate_inp`, `exp_probs_b.bias`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (`:2612-2616`) |
| dense FFN | `ffn_gate`, `ffn_up`, `ffn_down` (`:2618-2620`) |

Every layer also needs `attn_norm.weight` and `ffn_norm.weight` — for qwen35 the second is `post_attention_norm.weight` (`:2575-2576`).

### 1.3 Checklist for a new architecture

1. Branch at `model.cpp:2504`. Read every metadata key you need **in the branch** — the per-arch key lists are the contract.
2. Add the derived fields you need to `Impl` (`model.cpp:210-230`) and set `head_dim`/`rotary_dim` there, in the branch.
3. Add the `Layer` fields (`model.cpp:42-68`) and the `require()` calls (`:2580-2610`). Add the type ids (`t_*`) alongside the pointers; every consumer reads the pair.
4. Add validation next to `:2541-2547` — the existing style is one specific `throw` per violated invariant.
5. Add a branch to **all four** layer loops listed in §2. Doing only the CPU decode loop is the failure mode described next.
6. Extend `ModelMemoryProfile` accounting (`placement.h:22-38`) if your layers have new byte classes; placement resolution sums those fields.
7. Add a test. See `docs/testing.md` §7 — and note the model-backed tests skip silently without `KATA_TEST_MODEL`.

## 2. Adding a block type — and the cautionary example

The engine runs the same layer kind in **four** loops. A new `Layer` flag must be branched in each:

| Loop | Location | Shape of the dispatch |
|---|---|---|
| CPU decode | `model.cpp:2426-2460` | `if (L.attn) attention(...) else shortconv(...)` at `:2433-2439` |
| CPU prefill | `model.cpp:1904-1925` | `if (L.attn) attention_rows(...) else shortconv_rows(...)` at `:1913-1914` |
| GPU decode | `model.cpp:2038, 2109, 2130` | `if (L.attn) ... else if (L.is_gdn) ... else shortconv` |
| GPU prefill | `model.cpp:1609, 1694, 1715` | same three-way |
| FFN (all four) | `:2451, 1919, 2152, 1728` | `if (L.moe) ... else dense ...` |

**The qwen35 GDN gap is what happens when you skip three of the five.** `is_gdn` is branched only in the GPU paths (`:2109`, `:1694`). The CPU loops have no GDN branch (`:2433-2439`, `:1913-1914`), so a GDN layer falls into the shortconv path with `L.conv == nullptr`. And the GDN GPU code is only reachable through `prefill_gpu`/`forward_gpu`, which require a non-null `gpu_backend()` (`:1547-1548`).

Reproduced on this machine with a real qwen35 GGUF (see `docs/api.md` §8): `Model::load` succeeds and prints `n_vocab=248320 n_embd=4096 n_layer=32`, then the first `prefill` throws

```
kata: unsupported weight type in prefill: 0
```

That is `mmn` (`model.cpp:1178-1187`), which accepts ggml types **12 (Q4_K) and 14 (Q6_K) only**; `token_embd.weight` in that file is F32 (type 0). The CPU decode dispatcher `gemv_quant` has the identical 12/14 gate and its own message (`model.cpp:71-78`). So a qwen35 model is loadable and **not runnable on CPU**, and it fails at the embedding, before the GDN layer is ever reached.

**Checklist for a new block type:** (1) `Layer` flags + fields; (2) kind detection at `:2577-2579`; (3) `require()` block; (4) all five dispatch sites above; (5) `reset()`/`truncate()` state handling if the block has recurrent state (`model.h:49-53` explains why truncate exists: KV slots past `pos` are simply overwritten, ring buffers are not); (6) GPU upload path if the block's weights must be offloadable (`model.cpp:601-625`); (7) tests for the CPU path, since that is what CI on a CPU-only machine runs.

## 3. Adding a quantization format

Nine steps. Steps 1-3 are the load gate; skipping any of 4-7 gives a format that loads and produces nothing.

| # | File | What to add | Notes |
|---|---|---|---|
| 1 | `gguf.cpp:126-132` `ggml_type_block_size` | elements per block | `default:` returns 256, so a K-quant-style format needs **no** entry; a 1- or 32-element format does |
| 2 | `gguf.cpp:134-166` `ggml_type_size` | bytes per block | `default:` returns **0**, and a 0 size throws `gguf: unsupported tensor type N` at `gguf.cpp:291-293`. This is the load gate. |
| 3 | `gguf.cpp:169-204` `ggml_type_name` | string | `default:` returns `"UNKNOWN"`; used in diagnostics only |
| 4 | `include/kata/types.h` | `struct block_*` + `static_assert(sizeof(...) == ...)` | Byte layout must equal ggml's (`types.h:10-11`); every existing block has the assert, e.g. `types.h:57,66,110` |
| 5 | `quant.cpp` + `dequantize_row` (`quant.cpp:539-560`) | scalar dequant, then a `case` in the dispatcher | The dispatcher's `default:` throws `kata: unsupported ggml_type in dequantize_row: N` (`:558`) — good, loud |
| 6 | `gemv.cpp` | scalar ref + SIMD under `__attribute__((target(...)))` | Target strings: `"avx2,f16c,fma"` (`gemv.cpp:79`), `"avx512f,avx512vl,avx512bw,avx512vnni,f16c,fma"` (`:125`). A helper without a matching target is refused by GCC ("target specific option mismatch", `simd.h:2-3`) |
| 7 | `gemm.cpp` | prefill counterpart + `_mt` driver | `gemm.h:18-41` shows the required shape: `ref`, plain, `_mt`, and `gemm_*_mt2` where two matrices share an activation tile |
| 8 | `model.cpp:71-78` and `:1178-1187` | add a `case` in **both** gates | These are the 12/14 allowlists. Add to both, plus `mm_batch` (`:912-925`) and `ModelMemoryProfile::expert_bytes` accounting if experts use it |
| 9 | GPU side | `Backend` method + HIP override + typed switches | `backend.h:352-354` (`gemv_typed`, `gemm_typed_f32`, `dequant_to_f32`); HIP overrides `hip_backend.cpp:326-343`; switches at `hip_kernels.hip:5876,5906,5934,5962`; the GPU-native repacked block structs `GpuQ4KBlock`/`GpuQ6KBlock` (`types.h:120-131`) with `GGML_TYPE_GPU_Q4_K = 1012`, `GGML_TYPE_GPU_Q6_K = 1014` |

**The hazard that makes a new format silently do nothing:** `Backend` GPU-only methods have **empty bodies**, not `= 0` (`backend.h:348-354,370-372,379-380`), and `CpuBackend` (`backend.cpp:61-292`) does not override `gemv_typed`, `gemm_typed_f32`, `dequant_to_f32`, `gdn_delta`, `repack_q4_K`, `moe_prefill_*`. A call on `cpu_backend()` returns immediately, writes nothing, and the caller sees a zeroed output buffer. Only three CpuBackend methods throw at all: `moe_gpu_layer`, `capture_graph`, `launch_graph` (`backend.cpp:281-291`). If your format is reachable through a typed `Backend` call, add the CpuBackend override, or gate on `supports_repack()`/`supports_device_moe()` (`backend.h:368,378`) first.

## 4. Adding a kernel

Copy the dispatch precedent, do not invent one. Two measured precedents, both deliberate:

- **q4_K GEMV uses the AVX2 loop at every ISA level**, including on AVX-512 VNNI machines (`gemv.cpp:561-575`). The comment at `:563-565` records why: the VNNI variant measured **0.83x** of the AVX2 loop on Zen 4 (split 512-bit ops), and the note says "revisit only on a real 512-bit core". `gemv_K_best_name()` returns `"avx2"` unconditionally (`:573-575`).
- **K-GEMM takes VNNI only under a condition**: `if (cpu_isa() == Isa::Avx512Vnni && k % QK_K == 0)` (`gemm.cpp:572` for q4_K, `:585` for q6_K), else AVX2. The `k % QK_K` term is a correctness gate, not a tuning knob.
- For contrast, q4_0 GEMV *does* dispatch to AVX-512 on VNNI (`gemv.cpp:242-249`). So the rule is per-kernel and measured, never "prefer the widest ISA".

Rules: `cpu_isa()` is the only ISA input, and it is detected from CPUID at runtime, not from compile flags (`cpu.h:7-8`, `src/cpu.cpp:15-31`). Always add the scalar reference beside the SIMD path — every kernel family in `include/kata/` exposes `*_ref` for exactly this reason — and always add the agreement test. See `docs/testing.md` §4 for the tolerance convention and §7 for the test checklist. `include/kata/prof.h` (`check_stages`, `print_stage_check`) exists because four iterations were lost to a stage split that did not sum to the wall clock (`prof.h:5-16`); if your kernel adds a per-token cost, add it to a bucket the reconciler knows about.

## 5. Invariants you must not break

Each row was verified at the cited line. Breaking one of these is the difference between a fast change and a wrong engine.

| Invariant | Site | Why |
|---|---|---|
| `KATA_*` env is read **once**, in `resolve_config`; nothing below calls `getenv` | `config.h:11-15`, `config.cpp:17-48` | ADR 0002 rule 1; a benchmark log must be able to name its own configuration; at least one false A/B (EXP-0027) came from hot-path env reads |
| Two known exceptions, both static-once and research-only | `model.cpp:2378` (`KATA_SPEC_TOPK`), `hip_kernels.hip:5443` (`KATA_ATTN_SPARSE`) | Do not add a third without the same `static` + a log line |
| Placement validation stays **loud** | `placement.cpp:51-91` | ADR 0002 rule 2: silent CPU fallback made weeks of A/B compare float against float (EXP-0049) |
| KV cache is **head-major**: `stride_pos = head_dim`, `stride_head = n_ctx * head_dim` | `model.cpp:1022-1023`, `attn.h:26-30` | Decode streams one head contiguously: 45 → 75 GB/s (EXP-0045). The struct defaults (`stride_pos = 0` meaning position-major) describe the *other* layout |
| NeoX vs interleaved RoPE are **not interchangeable** | `rope.h:9-13` | Wrong pairing keeps pair norms correct, so nothing looks broken; generation quality collapses silently |
| `n_expert_used` ≤ 16 | `model.cpp:2544-2545` | Load-time throw; the MoE combine path uses fixed 16-wide buffers |
| `mm_batch` batch ≤ 32 | `model.cpp:915` | Throws; the drivers stack-allocate `wp[32]` (`:918,922`) |
| int8 quantizes **V only**, never K, on CPU | `model.cpp:219-222` | K feeds softmax, where 8-bit rounding changes which token wins; V is a weighted sum. Off by default (`:229`) |
| MoE weight-sum clamp at 2⁻¹⁴ (6.1035e-5) | `model.cpp:1077-1080` | Prevents a 0/0 in the normalisation |
| Expert placement is per **(layer, expert) slot**, not per layer | `model.cpp:686` (`expert_bitmap[moe_idx * n_expert + e]`), `placement.h:49-50` (`[n_moe_layers * n_experts]` bitmap) | A layer's hottest expert is not another layer's; a per-layer count would offload the wrong experts |
| A weight is **permanently resident on one device** | `kata_place.cpp:3-12` | Streaming weights across PCIe costs 0.4 ms per 6.1 MB expert × 152 experts/token; the token is routed to the expert, not the reverse |
| `n_moe_layer` is counted **after** `L.moe` is assigned | `model.cpp:2623-2628` | Counting earlier saw all-false layers, `n_moe_layer` stayed 0, and the routing record silently produced nothing (EXP-0078) |
| `int8` gate must be evaluated **after** `a.n_kv` is assigned | `attn.h:43-52` (`kvq_gate`, `VQ_BLK`) | EXP-0050: it read `a.n_kv` too early, int8 never engaged, and two experiments compared float against float |

## 6. Experiment workflow rules

| Rule | Evidence / mechanism |
|---|---|
| Experiments live **outside** `src/`: code in `experiments/NNN_slug/`, write-up in `docs/experiments/EXP-NNNN.md` | Both trees exist; `experiments/` holds 26 dirs of the `000_baseline` … `025_pipeline_spec_lmhead` form, `docs/experiments/` holds 35 files of the `EXP-0056.md` form |
| The two numbering schemes are **not** interchangeable and must not be merged | `NNN_slug` numbers a code directory; `EXP-NNNN` numbers a journal entry. They are not the same counter |
| Every perf claim records **hardware + reps + flags** | Frozen benches carry them in-code: `peak_bench.cpp:4-6` ("every 'we are at X% of peak' claim in the journal divides by these two constants"), `bench_qk_layout.cpp:191-195` (frozen at 7950X3D, 1 thread, 32k positions, nq=64) |
| A log must name its own configuration | `describe()` at `config.h:51` names exactly the results-changing knobs (`config.cpp:50-66`); `kata_run` prints `sampling:` / `config:` / `placement:` / `loaded:` lines (`run/kata_run.cpp:147,169,170,171`) and flags env-sourced values as such (`:153-156`) |
| Frozen numbers are the regression net for microbenchmarks | `CMakeLists.txt:169-170`: `bench_qk_layout --selftest` is meant to run in the bench target "because three iterations were lost to un-frozen oracle numbers"; `bench_qk_layout.cpp:201-203` freezes 2.48x at nq=64 ±10%. Caveat: **no `make bench` target exists** — there is no `add_custom_target` in `CMakeLists.txt`. Run the binary. |
| Frozen constants describe a specific machine, and the drift check is narrow | `peak_bench.cpp:98` `kFrozenFp32 = 2642.0`, `kFrozenVnni = 4975.0` (7950X3D); the exit-2 drift check fires only for `nt >= 16` (`:101`). `peak_bench` and `bench_qk_layout` SIGILL on Zen 2 (AVX-512, no runtime gate) — see `docs/testing.md` §6 |
| Coverage numbers must charge unexecuted files 0% | `scripts/coverage.py:1-14`: gcov omits never-executed TUs, and `src/model.cpp` was absent from the report for months, making the headline 21 points too high |

## 7. Adding a backend / device

`Backend` (`backend.h:293-385`) is the boundary: `name/device_kind/available/device_caps`, `alloc_buffer`, `synchronize`, then the kernel families. Two contracts, both stated at the interface: "a backend must never silently return garbage: `available()` gates selection and unimplemented kernels throw loudly" (`backend.h:290-292`) — the second half is not true of the base class, whose optional methods are empty (see §3). `CpuBackend` is the reference implementation and is deliberately correct on every host, not just x86 (`backend.cpp:59-60`). Selection: `cpu_backend()` is a static instance (`backend.cpp:296-299`), `gpu_backend()` returns the HIP backend under `KATA_HAS_HIP` else `nullptr` (`:301-307`), `backend()` is **unconditionally CPU** (`:309-311`). Callers that want the GPU must check `gpu_backend() != nullptr`, which is what the HIP tests do (`tests/test_hip_kernels.cpp:17-18`).

## 8. Quick self-review, before you call a change done

1. Did I add the branch in **all** loops, not just the one I tested? (§2, five sites)
2. Does my new path throw, or does it do nothing? An empty `Backend` method is a silent no-op. (§3)
3. Does a load succeed while the forward dies? A model that loads is not a model that runs — verify a forward + prefill end-to-end, on CPU, on the machine you claim to support. (§1.3, §2)
4. Does my kernel have a scalar reference and an agreement test at the §4 tolerance of `docs/testing.md`?
5. Did I break any row in §5?
6. Does my number record hardware + reps + flags, and does the machine it was measured on match the frozen constants it is compared against?
7. Did `cmake --build <dir> --target kata_tests` build, and did `./<dir>/kata_tests --gtest_filter='-Gemv.Avx512MatchesRef:Gemv.SingleRowAllKernels:Gemv.FourRowsExactGroup:Gemv.KnownDotValue'` stay green? (On an AVX2 machine the unfiltered run dies with SIGILL; see `docs/testing.md` §2.1.)
