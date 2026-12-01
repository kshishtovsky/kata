# kata — memory layouts

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/types.h` (block structs), `src/gguf.cpp:126-167,234-241,273-303` (type table, mmap, alignment), `src/model.cpp:217-236,365-471,542-592,992-1023,1357-1394,2066-2078,2560-2568,2636-2678` (alloc, addressing, profile), `include/kata/attn.h:29-52,88-99`, `include/kata/quant.h:15-19`, `src/quant.cpp:299-314`, `src/hip/hip_kernels.hip:132-144,2712-2783`, `src/hip/hip_backend.cpp:471-481`, `include/kata/placement.h:11,22-38` — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

Every byte offset below is computed from the struct fields cited on the same row, not copied from another doc. Numbers labelled *from the file* were read out of a GGUF with `python3` on 2026-12-01 and are data, not code facts.

## 1. Conventions

| fact | value | source |
|---|---|---|
| elements per block, `q4_0`/`q8_0` family | `QK = 32` | `types.h:8` |
| elements per super-block, K-quant + IQ family | `QK_K = 256` | `types.h:27` |
| K-quant packed scale bytes | `K_SCALE_SIZE = 12` | `types.h:28` |
| GPU-native repacked type ids | `1012` (q4_K), `1014` (q6_K) | `types.h:133-134` |
| bytes per element | `sizeof(struct) / block_elems` | derived, per row below |

Byte layout is deliberately ggml/gguf-identical so `.gguf` weights load without conversion (`types.h:10-11`). Tensor byte size comes from the table in §2: `n_bytes = n_elements / block_size * type_size` (`gguf.cpp:289-295`), with `ggml_type_block_size` = 32 for the `q4_0`/`q8_0` family (types 2,3,6,7,8,9,20), 1 for scalars (0,1,24-28,30), **256 for every K-quant and IQ type** (`gguf.cpp:126-132`).

## 2. Block layouts — `include/kata/types.h`

Master table. `sizeof` is what the cited `static_assert` pins.

| struct | decl | assert | elems | sizeof | B/elem |
|---|---|---|---|---|---|
| `block_q4_0` | `types.h:12-15` | `:21` | 32 (`QK`) | 18 | 0.5625 |
| `block_q8_0` | `types.h:16-19` | `:22` | 32 (`QK`) | 34 | 1.0625 |
| `block_q2_K` | `types.h:60-65` | `:66` | 256 (`QK_K`) | 84 | 0.328125 |
| `block_q4_K` | `types.h:31-36` | `:57` | 256 | 144 | 0.5625 |
| `block_q6_K` | `types.h:41-46` | `:47-48` | 256 | 210 | 0.8203125 |
| `block_q8_K` (activations) | `types.h:50-54` | `:58` | 256 | 292 | 1.140625 |
| `block_iq2_xxs` | `types.h:68-71` | `:72` | 256 | 66 | 0.2578125 |
| `block_iq2_xs` | `types.h:74-78` | `:79` | 256 | 74 | 0.2890625 |
| `block_iq2_s` | `types.h:81-86` | `:87` | 256 | 82 | 0.3203125 |
| `block_iq3_xxs` | `types.h:89-92` | `:93` | 256 | 98 | 0.3828125 |
| `block_iq3_s` | `types.h:95-101` | `:102` | 256 | 110 | 0.4296875 |
| `block_iq4_xs` | `types.h:104-109` | `:110` | 256 | 136 | 0.53125 |
| `block_iq1_m` | `types.h:112-117` | `:117` | 256 | 56 | 0.21875 |
| `GpuQ4KBlock` (type 1012) | `types.h:120-125` | `:125` | 256 | 160 | 0.625 |
| `GpuQ6KBlock` (type 1014) | `types.h:127-131` | `:131` | 256 | 288 | 1.125 |

Byte maps. Offsets are listed at each field boundary; `sizeof` is the last number, and every struct has **zero padding** (field-size sum = `sizeof`).

```
block_q4_0   18 B = 2+16  (types.h:21, offsetof(qs)==2 at :55)
  0          2                                   18
  [ d: f16   ][ qs[QK/2 = 16] 4-bit nibbles   ]   elem j = low nibble qs[j], elem j+16 = high nibble qs[j]
block_q8_0   34 B = 2+32  (types.h:22, offsetof(qs)==2 at :56)
  0          2                                   34
  [ d: f16   ][ qs[QK = 32] int8              ]   one signed byte per element, one shared f16 scale
block_q2_K   84 B = 16+64+2+2  (types.h:66)
  0            16          80     82         84
  [ scales[16] ][ qs[64]   ][ d  ][ dmin  ]     16 sub-blocks of 16; 4-bit scale + 4-bit min packed per byte
block_q4_K   144 B = 2+2+12+128  (types.h:57)
  0     2    4            16                              144
  [ d   ][dmin][ scales[12]][ qs[QK_K/2 = 128]          ]  weight = d*scale[i]*q - dmin*min[i], q in [0,15] (:30)
block_q6_K   210 B = 128+64+16+2  (types.h:47; field order asserted at :48)
  0                128        192           208      210
  [ ql[QK_K/2]     ][ qh[64] ][ scales[16] ][ d: f16 ]   6-bit value = low 4 bits in ql | high 2 bits in qh
block_q8_K   292 B = 4+256+32  (types.h:58, asserted literally as "4 + 256 + 32")
  0      4                        260            292
  [ d: f32 ][ qs[QK_K] int8      ][ bsums[16] i16 ]      activation side; bsums = per-16 sums (:38-39)
block_iq4_xs 136 B = 2+2+4+128  (types.h:110)
  0     2          4            8                              136
  [ d   ][ scales_h][ scales_l[4]][ qs[QK_K/2 = 128]         ]  scales = 16-bit high word + 4-bit-per-sub-block low
block_iq1_m  56 B = 32+16+8  (types.h:117)
  0          32            48        56
  [ qs[32]   ][ qh[16]     ][ scales[8]]                    no `d` field: the scale lives only per sub-block
GpuQ4KBlock  160 B = 16+16+128  (types.h:125, GPU-native repack of q4_K)
  0              16             32                             160
  [ fs[8]: f16   ][ fm[8]: f16  ][ qs[128] 4-bit nibbles    ]  fs = d*scale[0..7], fm = dmin*min[0..7] pre-multiplied
GpuQ6KBlock  288 B = 32+256  (types.h:131, GPU-native repack of q6_K)
  0              32                                                  288
  [ fs[16]: f16  ][ qs[256] pre-unpacked int8, [-32,31]           ]  no ql/qh split at use time
```

IQ code-index blocks share the convention `d` f16 at offset 0, code stream next, per-sub-block scales last: `iq2_xxs` `[d][qs[QK_K/8] × uint16 = 64 B of 3-bit grid indices]` (`:68-71`); `iq2_xs` adds `scales[QK_K/32]` (`:74-78`); `iq2_s` `[d][qs[QK_K/4]][qh[QK_K/32]][scales[QK_K/32]]` (`:81-86`); `iq3_xxs` `[d][qs[3*QK_K/8 = 96]]` — 3-bit value plus 2-bit grid index in one stream (`:89-92`); `iq3_s` `[d][qs[QK_K/4]][qh][signs[QK_K/8]][scales[QK_K/64]]` (`:95-101`).

## 3. Cross-check against `ggml_type_size` (`src/gguf.cpp:134-166`)

Every struct above agrees with the loader table. The disagreements are the **table entries with no struct in `types.h`** — the loader can size them, nothing in the engine can decode them.

| type id | gguf table (`gguf.cpp`) | struct sizeof | verdict |
|---|---|---|---|
| 2, 8, 10, 12, 14, 15 | 18, 34, 84, 144, 210, 292 (`:138,142,144,146,148,149`) | 18, 34, 84, 144, 210, 292 (`:21,22,66,57,47,58`) | match |
| 16, 17, 18, 21, 22, 23, 29 | 66, 74, 98, 110, 82, 136, 56 (`:152,153,154,156,157,151,158`) | 66, 74, 98, 110, 82, 136, 56 (`:72,79,93,102,87,110,117`) | match |
| 15 `Q8_K` (alone, called out) | 292 (`:149`) | 292 (`:58`) | match — **292 includes the 32-byte `bsums` tail**, not 260 |
| 19 `IQ1_S` | **50** (`:155`, comment `2 + 32 + 16`) | **no struct** | **disagreement**: the loader sizes such tensors, but there is no `block_iq1_s` and no dequantizer in `dequantize_row` (`quant.cpp:539-560`) |
| 11 `Q3_K` | 110 (`:145`) | **no struct** | **disagreement**: sizes only |
| 3, 6, 7, 9, 20 (`Q4_1`,`Q5_0`,`Q5_1`,`Q8_1`,`IQ4_NL`) | 20, 22, 24, 36, 18 (`:139-143,150`) | **no structs** | **disagreement**: sizes only |

All 13 matched structs have **zero padding**: the field-size sum equals `sizeof` in every row. The table comments understate some sizes (`IQ3_S: 2 + 13*8 + 4` at `:156`); the struct field sums (2+64+8+32+4 = 110) are the authority.

## 4. Alignment and packing

- **No `#pragma pack`, no `__packed__`, no `alignas` anywhere in `include/kata/types.h`** (grep over the file: zero hits). Every struct is naturally aligned; the size sums above confirm no tail padding, so `reinterpret_cast` from the mmap'ed GGUF stream is layout-safe.
- All CPU caches and activation buffers are plain `std::vector<float>` / `int8_t` / `uint16_t` / `block_q8_K` (`model.cpp:218-263`) — default-allocator heap blocks. **No over-alignment, no huge pages, no custom allocator** (grep `aligned_alloc`, `posix_memalign`, `alignas` in `src/`/`include/`: nothing).
- Weights are **not copied**: the whole GGUF is `mmap(PROT_READ, MAP_PRIVATE)` and tensors are read in place (`gguf.cpp:239-241`; Windows `CreateFileMappingA`/`MapViewOfFile` `gguf.cpp:226-231`). `GgufFile::data()` = `map_ + data_offset_ + t.offset` (`gguf.cpp:310-313`).
- GGUF tensor-data alignment = the `general.alignment` metadata (`gguf.cpp:262`), clamped at `gguf.cpp:273`:

  ```cpp
  if (alignment_ == 0 || (alignment_ & (alignment_ - 1))) alignment_ = 32;
  ```
  so a missing, zero, or non-power-of-two `general.alignment` becomes **32**. The data section base is that value rounded up past the tensor table (`gguf.cpp:299-303`): `pad = (alignment_ - (pos % alignment_)) % alignment_; data_offset_ = pos + pad;`. Per-tensor offsets inside the section are already aligned by the writer; the loader only aligns the base.

## 5. CPU KV cache — one flat head-major `std::vector<float>`

| fact | value | source |
|---|---|---|
| allocation | `k_cache = n_layer * n_ctx * (n_head_kv*head_dim)` floats, then `v_cache` same size, both `assign(..., 0.0f)` | `model.cpp:372`, `model.cpp:376` |
| allocation guard | only when `placement.resolved.kv == Device::Cpu` | `model.cpp:371` |
| `kv` width | `kv = n_head_kv * head_dim` | `model.cpp:366` |
| layer base | `kbase = k_cache.data() + il * n_ctx * kv` | `model.cpp:997-998`, `model.cpp:1357-1358` |
| published strides | `a.stride_pos = head_dim`, `a.stride_head = n_ctx * head_dim` | `model.cpp:1022-1023` |
| writer | `write_kv_head_major` | `attn.h:88-99` |
| stride 0 = position-major | `pos_stride = n_kv_heads*head_dim`, `head_stride = head_dim` | `attn.h:29-30`, `prefill.cpp:26-31` |

Address formula (head-major, what the engine always uses):

```
elem(layer, h, pos, d) = k_cache.data() + layer*(n_ctx*kv) + (h*n_ctx + pos)*head_dim + d
                                        \__ layer base __/  \__ kv_head major __/  \_ dim _/
bytes  = 4 * ( layer*(n_ctx*kv) + (h*n_ctx + pos)*head_dim + d )
```

```
          d=0 ............ head_dim        d=0 ............ head_dim
 pos 0  +--------------------+          +--------------------+
 pos 1  | kv head 0          |          | kv head 1          |
  ...   | stride_pos=head_dim|          | stride_head=n_ctx*  |
 pos N  +--------------------+          +--------------------+
        <---- n_ctx*head_dim ---->     <---- n_ctx*head_dim ---->
        \_______ kv head h=0 ______/ \__ h=1 __/  ...  layer il+1
```

Bytes per token per layer = `2 * n_head_kv * head_dim * 4` (K and V, f32). Prefill uses the identical strides — `attention_prefill_mt(..., head_dim, n_ctx * head_dim)` (`model.cpp:1392-1394`) — and writes every row through `write_kv_head_major` **before** the score pass (`model.cpp:1375-1376`).

**ADR-0001's tiled-transposed K layout was never implemented.** `docs/adr/0001-kv-layout-tiled-transposed.md:3` reads `Status: **SUPERSEDED before implementation**`, and `write_kv_tiled` has zero hits repo-wide (grep `write_kv_tiled` over `*.cpp/*.h/*.hip`: none). The only `tiled` identifiers in code are the GEMM tile helpers (`hip_kernels.hip:1937,2056,2175,2292`) and comments; the shipped KV layout is the head-major one measured in EXP-0045 (45 → 75 GB/s, `attn.h:24-29`).

## 6. CPU int8 V cache — V only, two separate arrays, off by default

| item | detail | source |
|---|---|---|
| codes array | `std::vector<int8_t> v_q`, same element count as `v_cache` | `model.cpp:222`, `model.cpp:378` |
| scale array | `std::vector<uint16_t> v_scale`, length `v_q.size() / VQ_BLK`, **separate allocation** | `model.cpp:223`, `model.cpp:379` |
| block | `VQ_BLK = 32` values per f16 scale | `attn.h:43` |
| bytes per value | `1 + 2/32 = 1.0625` | derived from `:378-379` |
| quantiser | per 32 values: `amax`, `d = amax > 0 ? amax/127 : 1`, `scales[b] = f32_to_f16(d)`, code = `lrint(x/d)` clamped to ±127 | `quant.cpp:299-313` |
| write site | inside the per-kv-head decode loop, `voff = (h*n_ctx + pos)*head_dim`, scale at `(base_off + voff)/VQ_BLK` | `model.cpp:1007-1011` |
| gate | `kvq_gate`: sets `a.n_kv = pos + 1` **first**, then points `v_q`/`v_scale` when `n_kv >= min_kv` | `attn.h:45-52` |
| kernel pick | `a.v_q != nullptr && hd % VQ_BLK == 0` → `v_group_q8<G=4,NZ>` | `attn.cpp:560-566` |

Why two arrays and not interleaved codes+scales: "KV needs the scale and the codes in two arrays: the v pass streams codes and reads a scale per 32 values, so interleaving them would put 34-byte blocks in the byte stream" (`quant.h:15-19`). That is exactly `block_q8_0`'s 34-byte shape (`types.h:16-19`) — the int8 KV format is `Q8_0`'s block size with the scale moved out of band.

- **K is never int8 on CPU.** Only `v_q`/`v_scale` exist (`model.cpp:222-223`); the reason is in the comment: k feeds the softmax, where 8-bit rounding changes which token wins, while v is a weighted sum (`model.cpp:219-221`).
- **int4 on the CPU does not exist.** No int4 quantiser and no int4 attention kernel; `quant.h` exposes only `quantize_row_i8` (`quant.h:19`), and `AttnArgs` has only `v_q`/`v_scale` (`attn.h:35-36`). The comment at `model.cpp:226-227` states int4 V is the known next step ("removes twice the bytes for the same dequant ALU") and `model.cpp:224-229` records why the whole path stays off by default (`v_int8_min_kv = 0`, `model.cpp:229`).

## 7. GPU KV cache — dtype-selected, head-major, scales out of band

`KvDtype { Fp32, Fp16, Int8, Int4 }` (`placement.h:11`), default `Int8` (`config.h:41`).

| dtype | code bytes / elem | scale bytes / elem | total B/elem | allocation |
|---|---|---|---|---|
| Fp32 | 4 | 0 | **4** | `n_attn * n_ctx * kv * 4` per buffer (`model.cpp:555`) |
| Fp16 | 2 | 0 | **2** | `... * 2` (`model.cpp:555`) |
| Int8 | 1 | 2/32 | **1.0625** | codes `... * 1` (`model.cpp:555`) + `n_attn*n_ctx*(kv/32)*2` (`model.cpp:561`) |
| Int4 | 0.5 (packed pairs) | 2/32 | **0.5625** | codes `n_attn*n_ctx*(kv >> 1)` (`model.cpp:553-554`) + same scale buffer |

K and V are **separate** buffers, each sized `kv_bytes`, per attn layer, head-major: `gpu_k_cache`/`gpu_v_cache` (`model.cpp:556-559`), scales `gpu_k_scales`/`gpu_v_scales` (`model.cpp:562-565`), all zeroed at allocation. `n_attn_layers` counts only layers with `L.attn` (`model.cpp:549-550`) — unlike the CPU cache, which is sized with `n_layer` (`model.cpp:372`).

Use-time addressing: `kv_off = attn_idx * n_ctx * (kv_stride >> 1)` for Int4, else `attn_idx * n_ctx * kv_stride * bytes_per_elem` (`model.cpp:2067-2071`); scale offset `attn_idx * n_ctx * (kv_stride / 32)` (`model.cpp:2073-2078`).

Quant rules, one warp per 32 values, `amax` reduced with `__shfl_xor_sync`:
- Int8: `scale = amax/127`, code = `__float2int_rn(v/scale)` clamped ±127 (`hip_kernels.hip:2766-2776`), scale stored by `lane == 0` at `(h*n_ctx + pos0 + tok)*(head_dim>>5) + (d>>5)` (`hip_kernels.hip:2777-2781`).
- Int4: `scale = amax/7`, clamp ±7, `+8` bias, pair nibble packing — the even lane writes `((q+8)&0x0F) | ((partner+8)<<4)` at byte `(h*n_ctx + pos0 + tok)*(head_dim>>1) + (d>>1)` (`hip_kernels.hip:2744-2759`). Same scale block as int8 (`:2760-2765`).
- Auto-downgrade: `head_dim > 64` with Int8/Int4 requested becomes Fp16 (`model.cpp:2525-2527`) — the scale block needs `head_dim % 32 == 0` and Int4 needs even `head_dim` (`model.cpp:553-554`, `model.cpp:561`).

## 8. Shortconv state (lfm2moe) and GDN state (qwen35, GPU only)

| item | layout | source |
|---|---|---|
| conv state | `conv_state[n_layer][l_cache-1][n_embd]` f32, `n_layer*(l_cache-1)*n_embd` floats | `model.cpp:230`, `model.cpp:382` |
| per-layer base | `hist = conv_state.data() + il * d_conv * n_embd`, `d_conv = l_cache - 1` | `model.cpp:945-946`, `model.cpp:1301-1302` |
| contents | the `b*x` history of the previous `d_conv` positions (not raw `x`) | `shortconv.cpp:131-139`, `shortconv.cpp:145-149` |
| decode update | ring shift: `hist[j] = hist[j+1]`, `hist[d_conv-1] = b*x` | `shortconv.cpp:138-139`, `shortconv.cpp:148-149` |
| prefill carry | `seq = [history][chunk bx]` in `pbx`; tail `seq + m*n_embd` becomes the next history | `model.cpp:1309-1311`, `model.cpp:1331` |
| truncate snapshot | `conv_seq[n_layer][ubatch + (l_cache-1)][n_embd]` f32, absolute base `conv_seq_pos0` | `model.cpp:233`, `model.cpp:436`, `model.cpp:2834-2843` |
| GPU mirror | `gpu_conv_state` and `gpu_conv_snap`, each `n_layer*(l_cache-1)*n_embd` floats | `model.cpp:582`, `model.cpp:584` |

Total bytes = `n_layer * (l_cache - 1) * n_embd * 4`. This is **O(1) per layer** — independent of `n_ctx` — because a causal convolution only needs the last `l_cache-1` rows; the KV cache for the same layer is `O(n_ctx)` (§5). `conv_seq` is the only per-chunk-sized state: `n_layer*(ubatch + l_cache - 1)*n_embd*4` (`model.cpp:436`), and `truncate()` copies `d_conv*n_embd` floats per layer out of it (`model.cpp:2840-2843`); outside its window it throws `kata: truncate outside the last chunk is unsupported` (`model.cpp:2835-2844`). KV slots past `pos` need no work because attention uses `n_kv = pos + 1` (`model.cpp:2831-2833`).

qwen35 GDN state, **GPU-only, no CPU counterpart** (`gpu_gdn_*` are `DeviceBuffer`s at `model.cpp:302`; the CPU forward has no GDN branch, `model.cpp:2433-2439`, `model.cpp:1913-1914`):

| buffer | elements | source |
|---|---|---|
| conv history | `n_gdn * (ssm_d_conv - 1) * conv_dim`, `conv_dim = 2*ssm_n_group*ssm_d_state + ssm_d_inner`, f32 | `model.cpp:576-577` |
| delta state | `n_gdn * ssm_dt_rank * ssm_d_state * ssm_d_state`, f32 | `model.cpp:578` |

Per-layer offsets at use time: `dhist = gpu_gdn_conv_hist + gdn_idx*(ssm_d_conv-1)*conv_dim`, `dstate = gpu_gdn_state + gdn_idx*ssm_dt_rank*ssm_d_state*ssm_d_state` (`model.cpp:1701-1702` prefill, `model.cpp:2116-2117` decode). Like conv-state this is O(1) per layer: it does not grow with `n_ctx`.

## 9. RoPE tables

| table | size | source |
|---|---|---|
| CPU prefill `rope_cos`/`rope_sin` | `ubatch * (head_dim/2)` floats each at alloc (`model.cpp:412-413`), resized per chunk to `m * (head_dim/2)` (`model.cpp:1364-1367`) | `[position][head_dim/2]`, NeoX pairs `(i, i+head_dim/2)` |
| GPU full-context | `n_ctx * (head_dim >> 1) * sizeof(float)` bytes per table, built once at load | `model.cpp:585-591`, kernel `hip_kernels.hip:132-144` |

The CPU pair exists because cos/sin depend only on `(pos, head_dim, rope_base)`: one build per chunk replaces 64 `std::sin`/`std::cos` per row per layer, which was 614 ms of a 16k prefill (`model.cpp:1359-1363`). The GPU table is built for the whole context, so `truncate()` needs no rebuild (`model.cpp:589-591`). GPU table bytes = `n_ctx * (head_dim >> 1) * 4`; profile books `2 * n_ctx * (head_dim >> 1) * 4` for both (`model.cpp:2661`).

## 10. GPU repacked blocks — VRAM cost, and it is OFF by default

| raw | repacked | ratio | B/elem raw → repacked |
|---|---|---|---|
| `block_q4_K` 144 B | `GpuQ4KBlock` 160 B | 160/144 = **1.1111x** | 0.5625 → **0.625** |
| `block_q6_K` 210 B | `GpuQ6KBlock` 288 B | 288/210 = **1.3714x** | 0.8203125 → **1.125** |

The extra bytes are precomputed per-sub-block scales: `GpuQ4KBlock.fs[8] = d*scale[i]` and `fm[8] = dmin*min[i]` in f16 (`types.h:121-122`), and `GpuQ6KBlock.qs[256]` fully unpacked to int8 (`types.h:129`) — the repack buys the kernel a load with no bit extraction.

Repacking is **off unless `KATA_GPU_REPACK` is set**: `supports_repack()` is `getenv("KATA_GPU_REPACK") != nullptr` cached in a `static const bool` (`hip_backend.cpp:471-474`), and the size/type mapping applies only when it is true (`model.cpp:479-493`). On the LFM2.5-8B-Q4_K_M file (weights read with `python3` on 2026-12-01: 3,936,485,376 B of q4_K + 1,204,224,000 B of q6_K + 6,616,832 B of F32 = 4,908.9 MiB of weight bytes), fully resident + repacked costs **+417.1 MiB** on the q4_K tensors and **+426.6 MiB** on the q6_K ones = **+843.7 MiB of VRAM** (4,908.9 MiB → 5,752.6 MiB).

## 11. Prefill activation buffers

Every buffer below is `[ubatch][width]` and reused across chunks (`model.cpp:254-263`); `ubatch = min(n_ctx, 1024)` by default (`model.cpp:425`), overridable by `--ubatch` (`model.cpp:427-430`). Worked bytes for `ubatch = 1024`, `n_embd = 2048`, `head_dim = 64`, `n_head = 32`, `n_head_kv = 8`, `n_ff = 7168`, `n_ff_exp = 1792`, `l_cache = 3` (MiB = 2^20):

| buffer | elements | bytes | MiB | source |
|---|---|---|---|---|
| `px`, `pprev`, `pnorm`, `pffn_out`, `pexpacc`, `pconv_out` | `ubatch*n_embd` each | 8,388,608 | 8.00 | `model.cpp:438-443,449-450` |
| `pffn`, `pffn2` | `ubatch*max(n_ff,n_ff_exp)` = `ubatch*7168` (`wide` at `:432`) | 29,360,128 | 28.00 | `model.cpp:441-442` |
| `pq`, `pattn` | `ubatch*n_head*head_dim` = `ubatch*2048` | 8,388,608 | 8.00 | `model.cpp:444,447` |
| `pk`, `pv` | `ubatch*n_head_kv*head_dim` = `ubatch*512` (`pkv` at `:431`) | 2,097,152 | 2.00 | `model.cpp:445-446` |
| `pbcx` / `pbx` | `ubatch*3*n_embd` / `(ubatch + l_cache)*n_embd` | 25,165,824 / 8,413,184 | 24.00 / 8.02 | `model.cpp:448`, `model.cpp:451` |
| `paq` / `paq_final` (q8_K, 292 B) | `ubatch*max(n_embd,n_ff,n_ff_exp)/QK_K` / `ubatch*(n_embd/QK_K)` | 8,372,224 / 2,392,064 | 7.98 / 2.28 | `model.cpp:452`, `model.cpp:437` |
| `rope_cos` + `rope_sin` | `2*ubatch*(head_dim/2)` | 262,144 | 0.25 | `model.cpp:412-413` |
| MoE bucket scratch `mgout`, `muout`, `mdout`, `maq_g`, `maq_d`, `mptok`, `mpw` | sized per **single expert bucket**, not `ubatch*n_expert_used` | 27,561,984 | 26.29 | `model.cpp:462-470` |
| `conv_seq` | `n_layer*(ubatch + l_cache - 1)*n_embd` × 4 | 201,719,808 | 192.38 | `model.cpp:436` |

Sum of the ubatch-sized rows ≈ **193 MiB**; with `conv_seq` ≈ **385 MiB**. The MoE scratch is deliberately sized to one bucket because `ubatch*n_expert_used` sizing cost "hundreds of MB of allocation churn" (`model.cpp:264-265`, `model.cpp:462-463`). `pbx` carries the `l_cache` extra rows so the conv can read the previous `d_conv` positions from the same contiguous stream (`model.cpp:451`, `model.cpp:1309-1311`).

## 12. Measure it, don't trust this page

`ModelMemoryProfile` (`placement.h:22-38`) is computed from real GGUF tensor sizes in `Model::load`, before any cache is allocated (`model.cpp:2636-2678`):

| field | formula in code | line |
|---|---|---|
| `kv_bytes_per_token` | `n_attn_layers * 2 * (kv_per_head_dim_bytes + kv_scale_per_tok)`, dtype-aware (Int4 → `kv/2`, Int8 → 1, Fp16 → 2, Fp32 → 4; scales `(kv/32)*2` for Int8/Int4) | `model.cpp:2645-2651` |
| `expert_bytes` | sum of `ffn_{gate,up,down}_exps.weight` ÷ `n_expert` ÷ `n_moe_layer` — one (gate+up+down) slab | `model.cpp:2665-2676` |
| `fixed_bytes` | every non-expert tensor, at **repacked** size when repack is on (`model.cpp:2666`) | `model.cpp:2672-2674` |
| `scratch_bytes` | conv state + 16 MiB decode + `prefill_cap*(n_embd*8 + n_head*head_dim*2 + 2*n_head_kv*head_dim + 2*n_ff)*4` + MoE prefill + `2*n_ctx*(head_dim>>1)*4` rope, `prefill_cap = min(max(ubatch,1),512)` | `model.cpp:2652-2662` |

Nothing here is a constant: dims come from the GGUF, so the numbers move with the checkpoint. Two asymmetries make a hand-computed estimate differ from the profile: `scratch_bytes` books prefill at `prefill_cap` ≤ 512 rows while the CPU allocates at `ubatch` (up to 1024) plus `conv_seq` (§11), and books a flat 16 MiB of decode scratch rather than the real vectors (`model.cpp:2655`). `kv_bytes()` / `all_experts_bytes()` are `kv_bytes_per_token*n_ctx` / `n_moe_layers*n_experts_per_layer*expert_bytes` (`placement.h:35-37`).

## 13. Worked example — `LFM2.5-8B-A1B-Q4_K_M.gguf` (lfm2moe)

The engine prints `loaded: n_vocab=%zu n_embd=%zu n_layer=%zu` from `m.n_vocab()/n_embd()/n_layer()` (`run/kata_run.cpp:171`); for this file that is `loaded: n_vocab=128000 n_embd=2048 n_layer=24`. **UNVERIFIED by execution on this box**: the Linux build of `kata_run` fails at `src/pool.cpp:67` (`std::vector<DWORD_PTR>` outside the `_WIN32` guard — known defect, `docs/architecture/cpu-backend.md:24`), so the line below is quoted from the project record, not re-run. Every number after it was computed from the GGUF file, read with `python3` on 2026-12-01: `n_layer=24`, `n_embd=2048`, `n_head=32`, `expert_count=32`, `expert_used_count=4`, `shortconv.l_cache=3`; 256 tensors of which **6** have `attn_q.weight` and **22** have `ffn_gate_inp.weight`; `blk.2.attn_k.weight` is `[2048, 512]`; q4_K = 3,936,485,376 B, q6_K = 1,204,224,000 B, F32 = 6,616,832 B.

Derivation rules, all from code:
- `head_dim = n_embd / n_head = 2048 / 32 = 64` (`model.cpp:2548`) — for lfm2moe it is *derived*, not a metadata key.
- `n_head_kv = attn_k.dims[1] / head_dim = 512 / 64 = 8` (`model.cpp:2560-2568`, first layer that has `attn_k.weight`). Cross-check: the file's `lfm2moe.attention.head_count_kv` array is `[0,0,8,0,0,0,8,...,0,0]` (6 non-zero entries, all 8) — the code never reads that array; it reads the tensor shape.
- `n_attn_layers` = count of `L.attn` = 6 (`model.cpp:2640-2643`; `L.attn` from tensor presence `model.cpp:2577`).
- GQA group = `n_head / n_head_kv` = 4 (`attn.h:17`).

`kv_bytes_per_token` symbolically, then numerically:

```
kv = n_head_kv * head_dim = 8 * 64 = 512 elements per (layer, token)
CPU  (f32, K+V)        = 2 * kv * 4                        =  4,096  B / token / layer
     profile formula   = n_attn_layers * 2 * (kv*4)        =  24,576 B / token = 24.0 KiB
CPU  allocation        = n_layer * 2 * kv * 4              =  98,304 B / token = 96.0 KiB
GPU  fp32 / fp16       = 6 * 2 * 512 * {4,2}               =  24,576 / 12,288  B/token
GPU  int8              = 6 * 2 * (512*1 + (512/32)*2)      =   6,528 B/token  (6.375 KiB, 1.0625 B/elem)
GPU  int4              = 6 * 2 * (512/2 + (512/32)*2)      =   3,456 B/token  (3.375 KiB, 0.5625 B/elem)
```

At `n_ctx = 4096`: CPU allocation **384 MiB** (of which 96 MiB is behind attention layers), GPU fp32 96 MiB, fp16 48 MiB, int8 25.5 MiB, int4 13.5 MiB. At `n_ctx = 32768`: 3072 / 768 / 384 / 204 / 108 MiB.

Other per-model state at these dims: conv state 393,216 B = `24*(3-1)*2048*4` (`model.cpp:382`); `conv_seq` at ubatch 1024 = 201,719,808 B = `24*(1024+2)*2048*4` (`model.cpp:436`); GPU rope tables 2 × `n_ctx*(head_dim>>1)*4` = 1,048,576 B at `n_ctx=4096` (`model.cpp:586-588`); one expert slab (gate+up+down) is 2048×1792×32 q4_K + 2048×1792×32 q4_K + 1792×2048×32 q6_K per the file, divided by `n_expert` then `n_moe_layer` for the profile (`model.cpp:2670-2671`).

qwen35 (`Qwythos-9B-Q4_K_M.gguf`, read with `python3` on 2026-12-01: `n_layer=32`, `n_embd=4096`, `full_attention_interval=4` → `n_attn=8`, `n_gdn=24`, `ssm.conv_kernel=4`, `ssm.state_size=128`, `ssm.group_count=16`, `ssm.time_step_rank=32`, `ssm.inner_size=4096`, `attention.key_length=256`): `conv_dim = 2*16*128 + 4096 = 8192`, conv history `24*3*8192*4 = 2,359,296 B` (2.25 MiB), delta state `24*32*128*128*4 = 50,331,648 B` (48 MiB). Note `head_dim = 256 > 64`, so an Int8/Int4 KV request is silently downgraded to Fp16 (`model.cpp:2525-2527`) — for this model GPU KV is 2 B/elem, not 1.0625.
