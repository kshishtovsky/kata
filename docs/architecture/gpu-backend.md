# kata — GPU backend (ROCm/HIP)

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/backend.h:290-395` (`Backend`), `src/backend.cpp:296-311` (`cpu_backend`, `gpu_backend`, `backend`), `src/hip/hip_backend.cpp:97-508` (`HipBackend`), `src/hip/hip_kernels.hip` (`sdot4_dev:45-54`, `precompute_rope_table_kernel:132-144`, quant write/attention `2744-2783`, `KATA_HAS_WMMA:3156-3160`, typed switches `5876-5972`), `src/model.cpp:547-740` (`alloc_gpu`), `src/model.cpp:858-893` (`gpu_gemv`, `gpu_mm`) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

A ROCm backend that keeps weights resident on the device and runs whole layers there, selected only through placement (`fixed == Gpu`). The build is opt-in: `-DKATA_HIP=ON` (default OFF, `CMakeLists.txt:12`) adds the `kata_hip` target with `--offload-arch=${KATA_HIP_ARCH}`, whose cache default is `gfx1100` (`CMakeLists.txt:44-52`), and defines `KATA_HAS_HIP=1` (`CMakeLists.txt:55`). Without it `gpu_backend()` returns `nullptr` (`backend.cpp:301-307`). On this box (gfx90c) the GPU path does not complete — see blockers.

## Backend interface: virtual + no-op base

`Backend` (`backend.h:293-385`) is pure virtual for buffers, sync, caps, and the core kernels, and **virtual-with-empty-body** for the GPU-only families. The base bodies are `{}` — they return without writing anything. `not_implemented` (`hip_backend.cpp:79-81`) exists and throws, but has **zero call sites** repo-wide, so nothing in the interface throws on a missing kernel; the header comment claiming "unimplemented kernels throw loudly" (`backend.h:290-292`) is not what the base class does.

Methods with an empty base body and no `CpuBackend` override (`backend.h:293-385` vs the override list in `backend.cpp:61-292`) — a CPU-backend call to any of these is a silent no-op:

| group | methods | line |
|---|---|---|
| attention prep | `precompute_rope_table`, `split_qkv_rows`, `split_q_gate_rows`, `rms_norm_heads`, `rope_partial_neox`, `sigmoid_mul` | `backend.h:310`, `backend.h:313`, `backend.h:315`, `backend.h:317`, `backend.h:318`, `backend.h:321` |
| GDN | `gdn_conv_silu`, `gdn_delta`, `silu_mul_strided` | `backend.h:322`, `backend.h:324`, `backend.h:329` |
| native-layout / typed | `gemv_gpu_q4_K_ptrs`, `gemv_gpu_q6_K_ptrs`, `gemm_q4_K_f32`, `gemm_q6_K_f32`, `gemm_gpu_q4_K_f32`, `gemm_gpu_q6_K_f32`, `gemv_typed`, `gemm_typed_f32`, `dequant_to_f32` | `backend.h:344-354` |
| MoE prefill | `moe_prefill_route`, `moe_prefill_gemm`, `moe_prefill_gate_up_silu`, `moe_gather_f16` | `backend.h:370-374` |
| repack | `repack_q4_K`, `repack_q6_K` | `backend.h:379-380` |

`copy_d2d` has a real base body (`std::memcpy`, `backend.h:375-377`), so the CPU backend gets it for free. `supports_device_moe()` (`backend.h:368`), `supports_repack()` (`backend.h:378`) and `supports_graph()` (`backend.h:382`) return false in the base. `CpuBackend` throws on exactly three: `moe_gpu_layer`, `capture_graph`, `launch_graph` — all with `"… is GPU-only"` (`backend.cpp:281-291`). Everything else in the pure-virtual set is implemented, including `gemm_f32`, which is a per-row `gemv_f32` loop (`backend.cpp:181-187`). That silent no-op set is the top landmine in this file.

| capability | CpuBackend | HipBackend |
|---|---|---|
| `supports_repack()` | base → false | true only if `KATA_GPU_REPACK` is set (`hip_backend.cpp:471-474`) |
| `supports_graph()` | base → false | true (`hip_backend.cpp:484`) |
| `supports_device_moe()` | base → false | true (`hip_backend.cpp:444`) |
| `gemm_f32` | `gemv_f32` loop (`backend.cpp:181-187`) | `hip_kernels::gemm_f32` (`hip_backend.cpp:390`) |
| `gemv_typed` | **silent no-op** | `hip_kernels::gemv_typed_f32` (`hip_backend.cpp:326-327`) |

## Device model

`HipBackend()` ctor: `hipGetDeviceCount` → if >0, `available_ = true`, create one `hipStream_t`, allocate a 2 MiB `attn_split_buf_`, and `init_hipblas()` / `init_hipblaslt()` (`hip_backend.cpp:99-112`). Every op enqueues on that single stream; `synchronize()` is `hipStreamSynchronize` (`hip_backend.cpp:149-151`). Buffers are `hipMalloc`/`hipFree` with range-checked sync copies and `out_of_range` on overflow (`hip_backend.cpp:46-66`).

Both BLAS paths are `_WIN32`-only. `init_hipblas()` is `#ifdef _WIN32` for the whole body (`hip_backend.cpp:531-570`), gated on `KATA_USE_ROCBLAS`, with hard-coded fallback paths `G:\llm\bin\rocm\rocblas.dll` (`hip_backend.cpp:540`); `init_hipblaslt()` is the same shape (`hip_backend.cpp:642-687`), gated on `KATA_USE_HIPBLASLT`, loading `libhipblaslt.dll` with a `G:\llm\bin\rocm\` fallback (`hip_backend.cpp:644-652`) and a 16 MiB workspace (`hip_backend.cpp:626`). On Linux both flags stay false, so the `m >= 32` BLAS fast path in the F32 GEMMs is never taken (`hip_backend.cpp:287-296`, `hip_backend.cpp:301-310`, `hip_backend.cpp:332-337`) and `direct.scratch = nullptr` (`hip_backend.cpp:296`, `hip_backend.cpp:310`). The destructor's `FreeLibrary` calls are likewise `_WIN32`-only (`hip_backend.cpp:117-123`).

`capture_graph` uses stream capture (`hipStreamBeginCapture` → `hipGraphInstantiate`) and cleans the graph on exception (`hip_backend.cpp:486-501`).

## Type coverage on the GPU

```mermaid
flowchart LR
  T[weight ggml_type] --> G{"gpu_mm model.cpp:885-893<br/>(decode, one token)"}
  G -->|"12, 14, 1012, 1014"| Q["quantize_q8_K model.cpp:888<br/>then gpu_gemv :878-881<br/>q8_K-activation kernels"]
  G -->|"any other type"| V["gemv_typed model.cpp:891<br/>switch at hip_kernels.hip:5876+"]
  T --> P{prefill}
  P -->|"m >= 16, typed, F32, F16,<br/>or 1012/1014"| M["gpu_gemm_f32 model.cpp:866-874<br/>12/14 native, 1012/1014 repacked,<br/>else gemm_typed_f32"]
  P -->|"q4_K/q6_K, m < 16"| Q2["quantize_q8_K_rows +<br/>gpu_gemm model.cpp:858-863, strictly 12/14"]
```

`gpu_gemm` accepts **only** 12 and 14 and throws `kata: unsupported weight type in GPU gemm: N` (`model.cpp:858-863`). `gpu_gemv` accepts 12, 14, 1012, 1014 and throws `kata: unsupported weight type on GPU: N` (`model.cpp:876-883`). Widening to the typed families happens only in `gpu_mm` (else-branch `gemv_typed`, `model.cpp:891`) and in `gpu_gemm_f32`'s final `else gpu.gemm_typed_f32(type, args)` (`model.cpp:873`). The typed switches in `hip_kernels.hip` cover 10, 16, 17, 18, 21, 22, 23, 29, with 30 (BF16) as a separate early branch (`gemv_typed_f32:5876-5886`, `dequant_typed_f16:5906-5914`, `dequant_typed_f32:5934-5942`, `gemm_typed_f32:5962-5971`); an unlisted type hits `default: break;` and launches nothing.

Prefill chooses `m >= 16 || !is_q4k_q6k(type) || type is 1012/1014` → `gpu_gemm_f32`, else quantise rows to q8_K and use the q4_K/q6_K GEMM (`model.cpp:1594-1602`).

## Repack 12→1012, 14→1014 (off by default)

`GpuQ4KBlock` 160 B (`types.h:120-125`), `GpuQ6KBlock` 288 B (`types.h:127-131`). `repacked_type_bytes` grows the VRAM footprint by 160/144 = 1.111x (q4_K) and 288/210 = 1.371x (q6_K), and only when `supports_repack()` is true (`model.cpp:479-485`). `supports_repack()` is `getenv("KATA_GPU_REPACK") != nullptr`, read once into a `static const bool` (`hip_backend.cpp:471-474`).

When repacking is on, q/q/k/v of one type are concatenated into one buffer (`wqkv`) so a fused QKV GEMV reads one base pointer (`model.cpp:606-617`), and the MoE expert slabs are repacked on upload (`model.cpp:655-670`). The native-layout GEMMs (`gemm_gpu_q4_K_f32` launcher at `hip_kernels.hip:5147`) require `w.type == GGML_TYPE_GPU_Q4_K`; `gpu_gemm_f32` enforces that at `model.cpp:869`.

## WMMA path is gfx1100-1103 only

`sdot4_dev` (`hip_kernels.hip:45-54`) maps `__gfx1100/1101/1102/1103` → `__builtin_amdgcn_sudot4`, any other `__HIP_DEVICE_COMPILE__` target → `__builtin_amdgcn_sdot4` (needs the dot1 ISA extension; gfx90c lacks it), host → identity. `KATA_HAS_WMMA` is 1 only under `__HIP_DEVICE_COMPILE__ && gfx1100..1103` (`hip_kernels.hip:3156-3160`); `wmma_f16_16x16x16` (`hip_kernels.hip:3165-3172`) returns `c` unchanged when disabled, so a WMMA kernel compiled for gfx90c produces zeros. The WMMA GEMM kernels are `gemm_gpu_q4_K_wmma_f32_kernel` (`hip_kernels.hip:3572`), `gemm_gpu_q6_K_wmma_f32_kernel` (`hip_kernels.hip:3582`), and the 64-row WMMA variants (`hip_kernels.hip:3784`, `hip_kernels.hip:3928`).

## RoPE table and KV cache

The GPU builds a **full-context** table once at load: `n_ctx * (head_dim/2)` floats for each of cos and sin, filled inside the non-qwen35 branch (`model.cpp:585-592`; kernel `hip_kernels.hip:132-144`), which uses the same `double` angle math and the `head_dim` (not `2*half`) denominator as the CPU (`hip_kernels.hip:140-141`, cf. `src/rope.cpp:27-28`). Decode passes a device-side position (`gpu_pos.upload(&pos, ...)`, `model.cpp:2375`) into `rope`/`write_kv`/`attn_decode` (`model.cpp:2057-2082`), so `truncate()` needs no table rebuild.

| item | layout | source |
|---|---|---|
| K/V cache | head-major, per attn layer: `attn_idx * n_ctx * kv_stride * bytes_per_elem` | `model.cpp:2067-2071` |
| bytes/elem | Int4 → `kv >> 1` elements, Int8 → 1, Fp16 → 2, Fp32 → 4 | `model.cpp:553-555` |
| scales | f16, one per 32 values: `n_attn_layers * n_ctx * (kv/32) * 2` B | `model.cpp:561-564` |
| quant rule | int8 `scale = amax/127`; int4 `scale = amax/7`, nibbles packed pairs | `hip_kernels.hip:2744-2783` |
| auto-downgrade | `head_dim > 64` and Int8/Int4 → Fp16 | `model.cpp:2525-2527` |

`gpu_kv_dtype` defaults to Int8 (`config.h:41`) for 4x VRAM reduction. All buffers are zeroed at allocation (`model.cpp:556-559`) and by `Model::reset()` (`model.cpp:2695-2699`).

## State on device

- conv state: `n_layer * (l_cache - 1) * n_embd` floats (`model.cpp:582`), plus a same-size `gpu_conv_snap` (`model.cpp:584`); both are allocated only on the non-qwen35 branch, zeroed at load, saved/restored by `save_conv_state`/`restore_conv_state` via D2H/H2D (`model.cpp:2707-2722`).
- GDN (qwen35): conv history `n_gdn * (ssm_d_conv - 1) * conv_dim` and state `n_gdn * ssm_dt_rank * ssm_d_state^2` floats, `conv_dim = 2*ssm_n_group*ssm_d_state + ssm_d_inner` (`model.cpp:574-580` (inside `if (is_qwen35)`)); per-token use at `model.cpp:2116-2126`.
- Prefill chunk cap is 512 tokens regardless of `ubatch`: `max_chunk = min(max(ubatch,1), 512)` (`model.cpp:1550`), and device buffers are sized to that cap by `ensure_gpu_prefill_buffers(max_chunk)` (`model.cpp:811`, called at `model.cpp:1551`). CPU prefill buffers are sized to `ubatch` (`model.cpp:448-468`).

## Decode placement branches (fixed=GPU)

```mermaid
flowchart TD
  A[decode forward, fixed=Gpu] --> B{kv == Gpu}
  B -->|yes| C["write_kv + attn_decode on device model.cpp:2066-2082"]
  B -->|no| D["D2H q,k,v -> CPU KV write + attention_decode_grouped_mt -> H2D model.cpp:2083-2104"]
  C --> E{L.moe}
  D --> E
  E -->|"all experts + router on GPU"| F["moe_gpu_layer: whole layer on device model.cpp:2154-2170"]
  E -->|experts on CPU| G["download norm, CPU moe_ffn, upload ffn_down model.cpp:2171-2174"]
  E -->|split| H["router either side; per-expert gpu_idx/cpu_idx split model.cpp:2176-2305"]
```

`moe_gpu_layer` throws if `n_expert > 256 || n_expert_used > 16` (`hip_backend.cpp:446-451`); `moe_weighted_sum` throws if `count > 16` (`hip_backend.cpp:437-439`); `attn_prefill` throws if `head_dim > 256` (`hip_backend.cpp:423`); `shortconv_prefill` throws if `d_conv > 2` (`hip_backend.cpp:428`). The device-side MoE prefill route is taken only when `all_exp_on_gpu && router == Gpu && supports_device_moe()` (`model.cpp:1747-1748`) and its top-k kernel keeps `ce[16]`/`cw[16]` on chip, i.e. `n_expert_used <= 16` (`hip_kernels.hip:2226-2227`); the launcher returns without launching when `m`, `n_expert` or `n_expert_used` is 0 (`hip_kernels.hip:4610-4611`).

## Blockers observed on this box (Linux, gfx90c)

1. Typed/repack ops are unreachable on a CPU backend by construction (`backend.h:348-354`, `backend.cpp:61-292`) — silent no-op, not an error.
2. `sdot4_dev`'s non-gfx1100 branch needs dot1-insts; gfx90c fails to compile it (`hip_kernels.hip:48-49`).
3. WMMA is compiled out for gfx90c and the fallback returns `c` (`hip_kernels.hip:3156-3172`).
4. qwen35 on CPU fails as `kata: unsupported weight type in prefill: 0` (`model.cpp:1185`) because GDN tensors are F32 and the CPU decode/prefill loops have no GDN branch (`model.cpp:2433-2439`, `model.cpp:1913-1914`) — so qwen35 requires this backend.

## Invariants

1. Never call a `Backend` method whose base body is `{}` on the CPU backend; add an override or route around it.
2. Weight residency is permanent; the engine never streams weights per token (`tools/kata_place.cpp:3-6`: 16 GB/s PCIe vs 6.1 MB per expert x 152 experts per token).
3. The KV dtype used by a kernel must match the allocation sizing in `model.cpp:553-564`; `head_dim` must be a multiple of 32 for scale blocks (Int4 requires even `head_dim`, `model.cpp:2525-2527`).
4. `gpu->synchronize()` before reading results: every `upload`/`download` is a synchronous copy (`hip_backend.cpp:46-66`), and profiling hooks sync explicitly (`model.cpp:1570-1574`).
5. `placement.uses_gpu()` is the gate for `alloc_gpu`; it throws if placement resolved GPU but `gpu_backend()` is null (`model.cpp:549-551`).
6. `backend()` is `cpu_backend()` unconditionally (`backend.cpp:309-311`) despite the comment at `backend.h:393` claiming it "picks the fastest".

**What to update when you change this:** the `Backend` base bodies in `backend.h:348-380`, the type sets at `model.cpp:858-893` and the switches at `hip_kernels.hip:5876-5972`, the gfx gates at `hip_kernels.hip:45-54,3156-3160`, `supports_repack` (`hip_backend.cpp:471-474`), and the GPU buffer sizing in `model.cpp:547-592`.
