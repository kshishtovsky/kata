# kata — tensor formats and kernel layer

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/types.h`, `src/quant.cpp:539-560` (`dequantize_row`), `src/gemv.cpp` (`gemv_q4_K_q8_K_best`, `gemv_q6_K_q8_K_best`, `gemv_qkv_mt`, `gemv_q4_K_q8_K_mt_batch`), `src/gemm.cpp:569-593` (`gemm_q4_K_q8_K`, `gemm_q6_K_q8_K`), `src/gguf.cpp:126-167` (`ggml_type_block_size`, `ggml_type_size`), `src/model.cpp:71-78` (`gemv_quant`), `src/model.cpp:1178-1187` (`mmn`) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

Byte-compatible ggml block formats read straight out of a `.gguf` with no conversion pass (`types.h:10-11`), plus the decode (GEMV) and prefill (GEMM) kernels that consume them. Weight rows are the quantised side; every activation is quantised to `block_q8_K` on the fly before a matmul (`model.cpp:896-900`).

## Block formats

| type | name | bytes/block | elements/block | B/elem | dequant fn | CPU forward path |
|---|---|---|---|---|---|---|
| 0 | F32 | 1 | 1 | 4 | `memcpy` `quant.cpp:541` | no (`mmn` throws) |
| 1 | F16 | 2 | 1 | 2 | `quant.cpp:542-546` | no |
| 2 | Q4_0 | 18 | 32 | 0.5625 | `quant.cpp:180` | GEMV exists, unreachable |
| 10 | Q2_K | 84 | 256 | 0.328 | `quant.cpp:323` | no |
| 12 | Q4_K | 144 | 256 | 0.5625 | `quant.cpp:251` | yes — GEMV + GEMM |
| 14 | Q6_K | 210 | 256 | 0.820 | `quant.cpp:13` | yes — GEMV + GEMM |
| 15 | Q8_K | 292 | 256 | 1.141 | n/a (activation only) | activation side |
| 16/17/18/21/22/23/29 | IQ2_XXS/XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS, IQ1_M | 66-136 | 256 | 0.26-0.53 | `quant.cpp:348-537` | no |
| 30 | BF16 | 2 | 1 | 2 | `quant.cpp:316-321` | no |
| 1012/1014 | GPU-native Q4_K/Q6_K | 160/288 | 256 | 0.625/1.125 | GPU only | no |

Sizes come from `ggml_type_size` (`gguf.cpp:134-167`); block granularity from `ggml_type_block_size` (`gguf.cpp:126-132`, default 256 for all K/IQ types). `QK = 32`, `QK_K = 256`, `K_SCALE_SIZE = 12` (`types.h:8,27,28`).

`static_assert`s pin the layouts and are the real invariants: `block_q4_K` 144 B (`types.h:57`), `block_q8_K` 292 B (`types.h:58`), `block_q6_K` field order (`types.h:47-48`), `block_q4_0` 18 B / `block_q8_0` 34 B (`types.h:21-22`), `GpuQ4KBlock` 160 B (`types.h:125`), `GpuQ6KBlock` 288 B (`types.h:131`).

## Type gates — the layer that most surprises people

```mermaid
flowchart TD
  T[weight ggml_type] --> D{forward path}
  D -->|decode| A["gemv_quant model.cpp:71-78<br/>case 12, case 14, else throw"]
  D -->|prefill| B["mmn model.cpp:1178-1187<br/>case 12, case 14, else throw"]
  D -->|embedding row / lm_head F32 input| C["dequantize_row quant.cpp:539-560<br/>0,1,10,12,14,16,17,18,21,22,23,29,30"]
  D -->|GPU| E["gpu_gemv/gpu_gemm model.cpp:858-883<br/>12,14,1012,1014; typed switch adds 10,16,17,18,21,22,23,29,30"]
```

- Only types 12 and 14 reach the CPU matmul kernels: `gemv_quant` throws `kata: unsupported weight type in forward pass: N` (`model.cpp:76`) and `mmn` throws `kata: unsupported weight type in prefill: N` (`model.cpp:1185`).
- Q4_0 (type 2) GEMV kernels exist (`gemv.cpp:19,87,126,191,243`) and are tested, but no forward call site can select them — `gemv_quant` has no `case 2`.
- `dequantize_row` is the only wide gate; it is used for `token_embd` rows (`model.cpp:938`) and prefill embedding rows (`model.cpp:1277,1284`). It throws `kata: unsupported ggml_type in dequantize_row: N` for anything else (`quant.cpp:558`).
- The message wording matters for triage: a `F32` (type 0) tensor fed to `mmn` fails as `unsupported weight type in prefill: 0` (`model.cpp:1185`).

## f16 codec — the highest-risk 60 lines

`f16_to_f32` (`quant.cpp:70-102`) is the classic bit trick with an explicit subnormal normalisation loop. The exponent constant is `113 - shift` (`quant.cpp:91`); the comment records that `112 - shift` made every subnormal half its true size, which corrupted q4_K blocks 3/4/6 of a real model. `tests/test_quant.cpp:18-30` (`F16.SubnormalsAreNotHalved`) checks all 1023 subnormals against `mantissa * 2^-24`. `f32_to_f16` (`quant.cpp:104-133`) is round-to-nearest-even: half-up rounding disagreed with ggml on 1.6 % of blocks (`quant.cpp:105-106`), and it stays scalar because it only runs at load/quantise time. Hot kernels use the hardware `_cvtsh_ss` instead (`simd.h:16-17`), because the branchy scalar path cost ~20 % of row time.

## Hot path — decode GEMV

`out[i] = dot(W[i], x)` with `cols % QK_K == 0`. Selection is runtime CPUID, not compile flags:

| ISA | q4_K fn | q6_K fn | source |
|---|---|---|---|
| Avx512Vnni / Avx512 / Avx2 | `gemv_q4_K_q8_K_avx2` | `gemv_q6_K_q8_K_avx2` | `gemv.cpp:561-571`, `gemv.cpp:511-521` |
| Scalar | `_ref` | lambda over `vec_dot_q6_K_q8_K_ref` | `gemv.cpp:569`, `gemv.cpp:516-519` |

q4_K deliberately stays on the AVX2 loop at every x86 ISA level: the AVX-512 VNNI version measured 0.83x of it on Zen4, because 512-bit ops split in two and the extra zmm inserts did not pay for the removed byte shuffle (`gemv.cpp:563-565`). `gemv_K_best_name()` therefore returns `"avx2"` for every non-Scalar host (`gemv.cpp:573-575`).

Per-block structure of the AVX2 q4_K loop (`gemv.cpp:345-408`): unpack 12 scale bytes via `unpack_k_scales` (`simd.h:90-99`); the min term is one `_mm_madd_epi16` against `bsums` folded with `_mm_hadd_epi16` (`gemv.cpp:369-374`); the value term walks `QK_K/64` iterations of `maddubs` + `madd` with a shuffle mask advanced by 2 per half (`gemv.cpp:381-399`). The two nibbles of one byte are value `j` (low) and `j+32` (high) — `types.h:35`, `gemv.cpp:382`. Prefetch is 2 blocks ahead (`gemv.cpp:356`).

q6_K folds the `-32` value bias out through `bsums` as `32 << 5` (`gemv.cpp:435`, `gemv.cpp:480`), so the hot loop is all integer. One `maddubs` spans 32 values = **two** 16-value sub-blocks, so the scale vector must carry `s` in the low 64 bits and `s+1` in the high (`scale_pair`, `gemv.cpp:60-66`, used at `gemv.cpp:467-470`); a duplicated scale silently misweights half of every block (`gemv.cpp:463-466`).

Pooled drivers, all row-parallel with one contiguous slice per worker:
- `gemv_q4_K_q8_K_mt` / `gemv_q6_K_q8_K_mt` (`gemv.cpp:577-586`, `gemv.cpp:523-532`).
- `gemv_q4_K_q8_K_mt_batch` / `_q6_` (same, `gemv.cpp:298-318`, `gemv.cpp:534-554`): `n_batch` independent matrices sharing nothing but the fan-out; the split is by global row index so one wake-up covers all of them. Header comment records why: a 1536-row call moves ~1.5 MB and a worker is still starting when the slice ends (`gemv.h:44-51`).
- `gemv_qkv_mt` (`gemv.cpp:588-621`): Q (Q4_K) + K (Q4_K) + V (Q6_K) over one activation in one fan-out; the caller must pass exactly `tq==12 && tk==12 && tv==14` (`model.cpp:964-972`).
- `mm_batch` caps `n` at 32 and throws `kata: mm_batch batch size exceeds maximum of 32` above it (`model.cpp:915`); the stack arrays `wp[32]` are sized to that cap.

## Hot path — prefill GEMM

`out[i*ldc + r] = dot(W[r], a[i])`; weight-row outer, activation-tile inner, so the weight matrix is read once per GEMM (`gemm.cpp:1-8`).

| ISA | path | tile shape | notes |
|---|---|---|---|
| Avx2 / Avx512 | `gemm_q4_K_q8_K_avx2` `gemm.cpp:212-224` | `MR = 16` rows (`gemm.cpp:51`) | activation packed block-major into `packed[b*MR + j]` (`gemm.cpp:220`) |
| Avx512Vnni && `k % QK_K == 0` | `q4_K_vnni_rows` `gemm.cpp:569-580` | `VRN = 8` rows x `VTN = 16` tokens (`gemm.cpp:255-256`) | 64 MACs/instr via `vpdpbusd`; 160 vs 57 GMAC/s single-thread (`gemm.cpp:246-247`) |
| non-x86 | `_ref` (one GEMV per row) | 1 | `gemm.cpp:597-605` |

Register pressure is the stated design constraint: `MR` is the number of activation rows sharing one unpacked weight block, and every weight byte is re-read `m/MR` times — at `m = 512` a tile of 4 costs 128 passes over the weights (302 MB for one 2048x2048 layer), a tile of 16 costs 32 (`gemm.cpp:45-50`). The code sets `MR = 16` unconditionally (`gemm.cpp:51`); the adjacent comment says 16 needs AVX-512 and 4 is all AVX2 can do (`gemm.cpp:48-50`, budget note `gemm.cpp:53-54`), and no `#ifdef` selects a smaller tile, so the AVX2 build runs the 16-row tile the comment warns against — 16 `accf` + 16 `sumi` ymm (`gemm.cpp:73,96`). Treat `gemm.cpp:51` as the number to re-measure, not the comment. `#pragma GCC unroll 8` on every row loop is load-bearing, and folding the q4_K min term into the `dpbusd` loop costs 8 live zmm and spills (`gemm.cpp:249-254`). The q6_K VNNI variant has 16 sub-blocks of 16 instead of 8 of 32, and folds the `-32` bias into the scale multiply (`raw = acc - 32*bsum`, one `mullo`) rather than a second pass, which was EXP-0026 at −39 % (`gemm.cpp:421-433`).

The `_mt` drivers pack activation tiles **once** outside the row split — packing per worker duplicated the same bytes and showed up as 4.4 % of prefill; the pack itself is parallel over tiles (`gemm.cpp:645-678`, pack-range form at `gemm.cpp:283-296`). `gemm_q4_K_q8_K_mt2` fuses gate+up of one expert (same activation tile, two weight matrices, one fan-out) and splits rows of the larger matrix, each worker doing both (`gemm.cpp:680-714`). `q4_K_vnni_rows` (`gemm.cpp:402-419`) uses a `thread_local` unpack buffer: 38 layers x 64 expert buckets x 3 matmuls made a fresh 21 KB vector per call pure malloc churn (`gemm.cpp:404-407`).

`gemm_f32` is 4-way-unrolled scalar over `k` (`gemm.cpp:610-628`); `gemm_f32_mt` splits weight rows and falls back to serial when `n < nt` (`gemm.cpp:630-640`). The MoE router uses it (`model.cpp:1428`).

## Measured on this box (AVX2, 6C/12T)

`bench_gemm q4_K m=512 dense_up(11776x2048)`: gemm 57.69 ms vs gemv 179.40 ms = 3.11x, relerr 2.0e-07. This is the amortisation the batching is for; at `m = 1` the GEMM degenerates to GEMV.

## Invariants

1. `cols % QK_K == 0` for every K-quant kernel; `gemv.h:8` states the same for `QK` on the q4_0 family. `nb = cols / QK_K` is used as a row stride everywhere (`gemv.cpp:321`, `gemm.cpp:214`).
2. `block_q8_K.bsums` must be filled: the q4_K min term and the q6_K bias term are computed from it (`gemv.cpp:369`, `gemv.cpp:431`). `quantize_row_q8_K` fills it (`quant.cpp:242-246`) with the ggml scale rule `iscale = -127/max`, so the extreme value lands on −127 (`quant.cpp:237-241`, `quant.h:22-23`).
3. `quantize_row_q8_0` clamps to ±127 (`quant.cpp:150-151`); `quantize_row_q4_0` maps the extreme to −8 exactly, hence `d = maxv / -8` (`quant.cpp:168-169`).
4. `gemv_*_best()` must never return a kernel wider than `cpu_isa()` reports; `attention_decode_grouped` documents the failure mode — `v_group` is AVX-512-only, so an AVX2 host takes SIGILL at the call (`attn.cpp:625-633`).
5. Non-x86 builds get reference implementations of every SIMD entry point (`gemv.cpp:230-240,498-509`, `gemm.cpp:595-607`, `norm.cpp:75-81`, `rope.cpp:130-136,194-211`).
6. `simd.h` helpers carry a `__attribute__((target(...)))` matching their callers; without it GCC refuses to inline ("target specific option mismatch", `simd.h:2-4`).

## References

Kernels: `src/gemv.cpp`, `src/gemm.cpp`, `src/quant.cpp`, `include/kata/simd.h`. Tests: `tests/test_quant.cpp` (f16 subnormals, round-trip), `tests/test_gemv.cpp`, `tests/test_gemm.cpp`. Benches: `bench/bench_gemv.cpp`, `bench/bench_gemm.cpp`, `bench/bench_k4.cpp`, `bench/bench_qk_layout.cpp`.

**What to update when you change this:** every row of the format table and any new `case` in `gemv_quant`/`mmn`/`dequantize_row`; the ISA dispatch tables in `gemv.cpp:511-521,561-575` and `gemm.cpp:569-593`; `MR`/`VRN`/`VTN` in `gemm.cpp:51,255-256`; the `mm_batch` cap at `model.cpp:915`.
