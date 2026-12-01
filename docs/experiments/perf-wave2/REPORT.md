# Эмпирически подтверждённый отчёт по ускорению prefill/decode (`kata`)

## 0. Паспорт железа и модели (Phase A)
- **CPU**: AMD Ryzen 9 7950X3D (Zen 4, 16C/32T; CCD0 8C + 96 MiB 3D V-Cache, CCD1 8C + 32 MiB L3; L2 1 MiB/core; `avx512-vnni`), 64 GiB DDR5-6000 (теор. пик `2 * 8 B * 6000 MT/s = 96.0 GB/s`; факт streaming read `000_baseline`: 1T=54.91, 8T=77.11, **16T=78.39 GB/s**, 32T=76.25 GB/s).
- **GPU**: AMD Radeon RX 7900 XT (`gfx1100`, RDNA 3, 42 WGPs / 84 CUs, wave32, 64 KB LDS/block, 128 KB LDS/WGP, 6 MiB L2, 80 MiB Infinity Cache, 20 GiB GDDR6 320-bit @ 20 Gbps; теор. пик `320 / 8 * 20 = 800.0 GB/s`; факт `000_baseline` 1 GiB read: **773.76 GB/s** = 96.7%; `isLargeBar=0`).
- **PCIe / WDDM**: H2D/D2H pinned = **27.48 / 27.53 GB/s** (87.4% от PCIe 4.0 x16 `31.5 GB/s`), pageable = 17.85 / 21.88 GB/s; 1-launch+sync = **39.10 us**, 100-launch async = **1.58 us/kern**, 560-node HIP Graph + sync = **0.674 ms** (`1.121 us/node`).
- **Модель (`G:\llm\LFM2.5-24B-A2B-Q4_K_M.gguf`)**: `n_embd=2048`, `n_layer=40` (`attn=10`, `conv=30`; `moe=38`, `dense=2`), `n_head=32`, `n_head_kv=8`, `head_dim=64`, `n_ff=11776`, `n_expert=64`, `top_k=4`, `n_ff_exp=1536`, `l_cache=3`, `n_vocab=128000`. Веса: `fixed=642.45 MiB` (`embd=205.08 MiB`), `experts=13203.00 MiB`, **active/tok = 1467.64 MiB** (теоретический пол @773.76 GB/s = **1.99 ms**; @78.39 GB/s = **19.63 ms**).

## 1. Baseline и атрибуция (Phase B, `000_baseline`, `001_gpu_attribution`)
| Режим | Prefill 128 / 512 / 2048 / 8192 (tok/s) | Decode 128 / 512 / 2048 / 8192 (ms/tok \| tok/s) |
|---|---|---|
| `gpu_full` | 2510 / 4427 / 3445 / 1726 | 6.32 (158.4) / 6.40 (156.3) / 6.84 (146.3) / 8.35 (119.7) |
| `hybrid_8gb` | 468 / 910 / 845 / — | 19.17 (52.2) / 18.87 (53.0) / 19.67 (50.8) / — |
| `hybrid_4gb` | 318 / 624 / — / — | 26.82 (37.3) / 27.93 (35.8) / — / — |
| `cpu_full_16t` | 236 / 372 / 390 / — | 26.70 (37.5) / 25.39 (39.4) / 26.58 (37.6) / — |

**Атрибуция GPU decode @128 (6.32 ms)**: холодный стриминг 1.54 GB GEMV (~3.22 ms @ 478.6 GB/s = 61.8% от пика) + 560-node HIP Graph (0.674 ms) + H2D/D2H/argmax (0.367 ms) + `add_rms_norm_q8_K` x80 (0.522–0.861 ms, 1 CU!) + `attn_prep+kvwrite+core` (0.357 ms) + `moe_router/topk/silu/combine` (~0.7 ms) + `lm_head` q6_K (0.286 ms @ 750.9 GB/s). На `ctx=8192` добавляется `attn_core` (`1.428 ms`, 235 GB/s = 30% пика).
**Атрибуция CPU decode @128 (26.93 ms)**: `ffn` 17.47 ms (63.8%), `conv` 4.90–5.15 ms (18.5%), `lm_head` 3.17 ms (11.6%), `attn` 1.35 ms (5.0%), `norm` 0.03 ms (0.1%).

---

## 2. Ранжированный план ускорения (по ROI, все пункты подтверждены)

| Ранг | Пункт | Режим / Фаза | Измеренный эффект | Оси | Сложность |
|---|---|---|---|---|---|
| 1 | **P1. `gemv_q4_K_ilp4` (8t/row, zero-barrier)** | GPU / Decode | **+20.7% GEMV** (478→577 GB/s, -0.51 ms/tok) | S | S |
| 2 | **P2. `add_rms_norm_q8_K_wave32` (1 barrier, zero-LDS)** | GPU / Decode | **3.83x** (0.861→0.225 ms, -0.64 ms/tok) | S+A | S |
| 3 | **P3. Heatmap-guided `expert_bitmap` (4 GiB / 8 GiB)** | Hybrid / Decode | **+28.3% @4GB** (39.6→50.8 tok/s; hit 26%→84%) | D+M | S |
| 4 | **P4. `attn_prefill_opt8` (8 tok/blk, `float4`, `exp2f`)** | GPU / Prefill | **2.06x** attn prefill @8k (354→171 ms/chunk) | S+A | M |
| 5 | **P5. `attn_decode_opt_splitk` (SPLIT_K=32, `exp2f`)** | GPU / Decode | **1.75x FP32 / 2.15x FP16** @8k (1.44→0.82 ms) | S+A | S |
| 6 | **P6. Physical-core pinning (`0x55555555`, 16T no-SMT)** | CPU / Both | **+18.3% GEMV** (62.9→74.4 GB/s, 95% DRAM) | S | S |
| 7 | **P7. GPU `argmax` + 4B D2H (вместо 512KB D2H + CPU)** | GPU / Decode | **2.52x** (0.199→0.079 ms, -0.12 ms/tok) | D+M | S |
| 8 | **P8. `qk_rms_norm_rope_fused` (-30 launches/tok)** | GPU / Decode | **5.81x** (0.140→0.024 ms, -0.12 ms/tok) | A+S | S |
| 9 | **P9. `shortconv_step` SoA `[3][nc]` на CPU** | CPU / Decode | **1.70x** conv_step (26.2→15.4 us, bit-exact) | S | S |
| 10 | **P10. `shortconv_step_q8_K` fusion на GPU (-30 launches)** | GPU / Decode | **1.94x** (0.056→0.029 ms, -0.03 ms/tok) | A | S |

---

## 3. Детальные карточки пунктов плана

### 1. `gemv_q4_K_ilp4`: Zero-Barrier 8-Thread/Row `q4_K` GEMV на `gfx1100`
- **Статус**: подтверждено (+20.7% пропускная способность `q4_K` GEMV, -0.509 ms на 1.35 GB)
- **Применимость**: ось S; `decode`; `GPU`; `lfm2moe` + универсально для всех GGUF Q4_K моделей (`qwen`, `mixtral`, `deepseek`, `gemma`), где `cols % 256 == 0`.
- **Описание**: Штатный `gemv_q4_K_ptrs_kernel` использует 32 потока/строку, `__shared__ gsum[64]` и `__syncthreads()` в каждом блоке, а также скалярные 32-битные загрузки `ab.qs`, достигая лишь 478.1 GB/s (61.8% от 773.8 GB/s). Переход на 8 потоков/строку (32 строки на 256-поточный блок) даёт 4x ILP на поток (`bb = b0, b0+2, ...`), `uint4` загрузки `ab.qs` и 3-шаговую редукцию `__shfl_down_sync` без `__shared__` и `__syncthreads()`.
- **Теория**: `1.35 GB / 773.8 GB/s = 1.74 ms` пол; рост ILP и устранение барьера уменьшают stall на memory dependency, приближая отдачу с 61.8% к 75%.
- **Доказательство**: `experiments/002_gpu_gemv_q4k_sdot4/bench_gemv_opt.cpp` (cold 1.35 GB = 200 × `6144x2048`, N=12, warmup=3): `baseline 2.961 ms (478.1 GB/s)` → `ilp4 2.452 ms (577.2 GB/s, 74.6% пика)`. Correctness vs `gemv_q4_K_q8_K_ref`: `max_rel = 3.192e-07` (baseline `2.461e-07`).
- **Минимальный воспроизводимый код**: [bench_gemv_opt.cpp](file:///E:/pet/kata/experiments/002_gpu_gemv_q4k_sdot4/bench_gemv_opt.cpp#L165-L212) (`gemv_q4_K_ilp4`, `qwarp = threadIdx.x >> 3`, `qlane = threadIdx.x & 7`, `__shfl_down_sync` 4/2/1).
- **Плюсы**: без репака (0 лишней VRAM), +20.7% на основном типе весов.
- **Минусы/риски**: при `nb < 8` (напр. `n_ff_exp=1536`, `nb=6`) часть потоков при `b0 >= nb` простаивает; для `nb=6` лучше `4t/row` или `wave32_zb` (537.3 GB/s).
- **Интеграция**: `src/hip/hip_kernels.hip` (`gemv_q4_K_ptrs_kernel`, `gemv_q4_K_dev_ptrs_kernel`), сложность S.

### 2. `add_rms_norm_q8_K_wave32`: Однобарьерная Wave32-квантизация
- **Статус**: подтверждено (3.83x ускорение нормы+квантизации, -0.636 ms/токен)
- **Применимость**: оси S+A; `decode`; `GPU`; универсально для любых архитектур (`lfm2moe`, `qwen`, `gemma`, `mixtral`, `deepseek`).
- **Описание**: Штатный `rms_norm_q8_K_kernel` (80 вызовов/токен) выполняет 8 последовательных итераций по блокам `QK_K=256`, делая 3 `__syncthreads()` и 3 LDS-дерева на блок (24 барьера). В `add_rms_norm_q8_K_wave32` 8 wave32 обрабатывают 8 блоков параллельно (по 8 элементов на lane), используя `__shfl_xor_sync` для `amax/maxv` и `bsum`, и 64-битную запись `qs` — всего 1 `__syncthreads()` на весь вызов.
- **Теория**: Сокращение барьеров `24 → 1` и устранение LDS-редукций убирает ~0.6 ms сериализации на 1 CU.
- **Доказательство**: `experiments/003_gpu_norm_router_fusion/bench_fusion.cpp` (HIP events, 80 вызовов, N=20, warmup=5): `0.861 ms → 0.225 ms` (3.83x). Correctness vs `kata::hip_kernels::add_rms_norm_q8_K`: `max_d_diff = 0.000e+00`, `qs_diffs(>1) = 0`.
- **Минимальный воспроизводимый код**: [bench_fusion.cpp](file:///E:/pet/kata/experiments/003_gpu_norm_router_fusion/bench_fusion.cpp#L23-L99).
- **Плюсы**: бит-точная `d`, -10% времени всего токена одной заменой.
- **Минусы/риски**: требует `cols % 256 == 0` (для некратных `cols` fallback на старый путь).
- **Интеграция**: `src/hip/hip_kernels.hip` (`rms_norm_q8_K_kernel`), сложность S.

### 3. Heatmap-Guided Hybrid Placement (`expert_bitmap`)
- **Статус**: подтверждено (+28.3% decode на 4 GiB VRAM; +1.0% на 8 GiB с конфликтом без кластеризации)
- **Применимость**: оси D+M; `decode`; `hybrid`; `lfm2moe` и все MoE (`qwen-moe`, `mixtral`, `deepseek`).
- **Описание**: По умолчанию `alloc_gpu()` кладёт в VRAM первые `K` экспертов подряд (prefix). Профилирование маршрутизации показало сильный перекос: 631/2432 (25.9%) самых горячих экспертов по `Model::heatmap_take()` покрывают **84.4%** обращений (против 26.2% у prefix), а 1383/2432 (56.9%) — **98.0%**.
- **Теория**: Снижение CPU-промахов MoE на 4 GiB с 73.8% до 15.6% убирает ~58% CPU GEMM и PCIe-обменов.
- **Доказательство**: `experiments/005_hybrid_placement_overlap/bench_hybrid.cpp` (N=15, warmup=4, `LFM2.5-24B-A2B`):
  - `4 GiB`: `25.25 ms (39.6 tok/s)` → **`19.68 ms (50.8 tok/s, +28.3%)`**.
  - `8 GiB`: `17.40 ms (57.5 tok/s)` → **`17.23 ms (58.1 tok/s)`** (конфликт: разброс по всем 38 слоям сбросил `gl.all_exp_on_gpu`, отключив `moe_gpu_layer` и добавив 38 host-sync!).
- **Минимальный воспроизводимый код**: [bench_hybrid.cpp](file:///E:/pet/kata/experiments/005_hybrid_placement_overlap/bench_hybrid.cpp#L68-L80).
- **Плюсы**: работает с существующим `Config::placement.expert_bitmap`.
- **Минусы/риски**: при `>50%` VRAM необходимо дополнять heatmap до полных слоёв (`all_exp_on_gpu`) или запускать `moe_gpu_layer` динамически при `n_cpu == 0`, иначе sync-tax съедает выигрыш.
- **Интеграция**: `src/placement.cpp` + `tools/kata_place.cpp` + `src/model.cpp` (динамический fast-path при `n_cpu==0`), сложность S/M.

### 4. `attn_prefill_opt8`: 8-Token/Block Flash-Tile Prefill (`float4` + `exp2f`)
- **Статус**: подтверждено (2.06x ускорение attention prefill @8k ctx)
- **Применимость**: оси S+A; `prefill`; `GPU`; `lfm2moe` + `qwen`, `gemma` (включая sliding window), `mixtral` при `head_dim <= 64` (расширяемо на 128).
- **Описание**: Штатный `attn_prefill_wave32_kernel` обрабатывает 4 токена на блок (128 потоков), грузит `sk`/`sv` скалярно с делением индексов и вызывает `expf()` дважды на шаг. `attn_prefill_opt8` удваивает тайл до 8 токенов/блок (256 потоков, в 2 раза меньше чтений K/V из VRAM), грузит `sk`/`sv` через `float4` и заменяет `expf` на `exp2f` с пред-умножением `scale * LOG2E`.
- **Теория**: `2x` меньше глобального трафика K/V + векторные `float4` + аппаратный `v_exp_f32` (`exp2f`) → ~2x ускорение ядра.
- **Доказательство**: `experiments/004_gpu_attn_decode_prefill/bench_attn_opt.cpp` (`m=512, pos0=7680`, 10 слоёв, N=5, warmup=3): `353.937 ms → 171.445 ms` (**2.06x**), `max_abs_diff = 7.276e-11`.
- **Минимальный воспроизводимый код**: [bench_attn_opt.cpp](file:///E:/pet/kata/experiments/004_gpu_attn_decode_prefill/bench_attn_opt.cpp#L118-L195).
- **Плюсы**: -1.4+ сек на 8k prefill без потери точности.
- **Минусы/риски**: при `head_dim=128` (`qwen`/`mixtral`) нужен тайл LDS `16x132` для сохранения occupancy.
- **Интеграция**: `src/hip/hip_kernels.hip` (`attn_prefill_wave32_kernel`), сложность M.

### 5. `attn_decode_opt_splitk`: `SPLIT_K=32` + `exp2f` (FP32 и FP16 KV)
- **Статус**: подтверждено (1.75x FP32 / 2.15x FP16 @8k ctx)
- **Применимость**: оси S+A; `decode`; `GPU`; универсально для всех attention-архитектур (`qwen`, `gemma`, `mixtral`, `gpt-oss`).
- **Описание**: При `n_kv_heads=8` и `ATTN_SPLIT_K=16` запускается лишь 128 блоков (низкая утилизация 84 CU), а `expf()` вызывается 8 раз на позицию. Увеличение `SPLIT_K` до 32 (256 блоков) и переход на `exp2f` с `scale * LOG2E` ускоряют both FP32 и FP16.
- **Теория**: Удвоение параллелизма по `kv_len` скрывает латентность GDDR6 на длинном контексте.
- **Доказательство**: `experiments/004_gpu_attn_decode_prefill/bench_attn_opt.cpp` (`kv_len=8192`, 10 слоёв, N=15): FP32 `1.440 → 0.823 ms` (**1.75x**, `max_abs_diff=8.731e-11`); FP16 `1.767 → 0.820 ms` (**2.15x**).
- **Минимальный воспроизводимый код**: [bench_attn_opt.cpp](file:///E:/pet/kata/experiments/004_gpu_attn_decode_prefill/bench_attn_opt.cpp#L19-L115).
- **Плюсы**: делает FP16 KV равным по скорости FP32 при 2x экономии VRAM.
- **Минусы/риски**: `split_scratch` вырастает в 2x (с ~135 KB до ~270 KB — пренебрежимо мало).
- **Интеграция**: `src/hip/hip_kernels.hip` (`ATTN_SPLIT_K`, `attn_decode_splitk_kernel`, `attn_decode_reduce_kernel`), сложность S.

### 6. Physical-Core Affinity Pinning на CPU (`0x55555555`, 16T без SMT)
- **Статус**: подтверждено (+18.3% CPU `q4_K` GEMV bandwidth: 62.87 → 74.38 GB/s)
- **Применимость**: ось S; `decode` & `prefill`; `CPU`; критично для dual-CCD Zen 4/5 (7950X3D/9950X3D) и любых SMT-процессоров под Windows.
- **Описание**: Без привязки потоков планировщик Windows мигрирует потоки между CCD и сажает их на SMT-сиблинги (`32T` падает до 18.20 GB/s!). Привязка 16 потоков строго к 16 физическим ядрам (`0x55555555`) убирает SMT-конкуренцию за L1/L2 и межъядерные миграции.
- **Теория**: Выход на 94.9% от измеренного потолка DRAM (74.38 / 78.39 GB/s).
- **Доказательство**: `experiments/006_cpu_decode_prefill/bench_cpu_micro.cpp` (cold 540 MiB `q4_K` GEMV, N=10, warmup=2): `16T unpinned 9.01 ms (62.87 GB/s)` → `16T phys 7.61 ms (74.38 GB/s)`, `8T CCD0 8.94 ms (63.37 GB/s)`, `32T 31.11 ms (18.20 GB/s)`.
- **Минимальный воспроизводимый код**: [bench_cpu_micro.cpp](file:///E:/pet/kata/experiments/006_cpu_decode_prefill/bench_cpu_micro.cpp#L100-L118).
- **Плюсы**: ноль изменений в ядрах, применимо к любым матрицам.
- **Минусы/риски**: маска `0x55555555` специфична для SMT-топологии; нужно читать `GetLogicalProcessorInformationEx` (Windows) / `sysfs` (Linux).
- **Интеграция**: `src/pool.cpp` (`ThreadPool` constructor), сложность S.

### 7. GPU `argmax` + 4B D2H (вместо 512 KB D2H + CPU `argmax`)
- **Статус**: подтверждено (2.52x быстрее граница шаг-к-шагу, -0.120 ms/токен)
- **Применимость**: оси D+M; `decode`; `GPU`; особенно выгодно для `gemma` (vocab 256k = 1 MB D2H!) и `qwen` (vocab 151k).
- **Описание**: `forward_gpu()` скачивает `128000 * 4 = 512 KB` логитов на CPU на каждом токене для `argmax`/сэмплинга. Два лёгких кернела (`argmax_stage1` 128 блоков → `argmax_stage2` 1 wave) находят `uint32_t` токен на GPU, сокращая D2H в 128,000 раз (до 4 байт).
- **Теория**: Экономия 512 KB PCIe D2H (`~0.10 ms`) + CPU-скана (`0.044 ms`).
- **Доказательство**: `experiments/003_gpu_norm_router_fusion/bench_fusion.cpp` (N=20, warmup=5): `0.199 ms → 0.079 ms` (-0.120 ms, токен `42424` совпал).
- **Минимальный воспроизводимый код**: [bench_fusion.cpp](file:///E:/pet/kata/experiments/003_gpu_norm_router_fusion/bench_fusion.cpp#L261-L303).
- **Плюсы**: масштабный эффект на моделях с большим словарём (`gemma` 256k).
- **Минусы/риски**: для `temp > 0` / `repeat_penalty` нужно либо передавать `history` на GPU, либо оставлять 512 KB путь как fallback при `temp > 0`.
- **Интеграция**: `src/hip/hip_kernels.hip` + `src/model.cpp` (`forward_gpu`), сложность S.

### 8. `qk_rms_norm_rope_fused`: Слияние Q/K RMSNorm + RoPE
- **Статус**: подтверждено (5.81x, -0.116 ms/токен, -30 запусков в графе)
- **Применимость**: оси A+S; `decode`; `GPU`; `lfm2moe`, `qwen3` (использует QK-norm). Для моделей без QK-norm (`mixtral`) — просто fused QK-RoPE.
- **Описание**: 4 отдельных запуска на attention-слой (`q_norm`, `k_norm`, `q_rope`, `k_rope`) заменяются одним запуском на `n_head + n_head_kv = 40` блоков по 32 потока (1 wave32 на голову при `head_dim=64`), с чтением/записью вектора один раз из регистров.
- **Теория**: Устранение 30 узлов графа (`~0.034 ms` WDDM) + 3 лишних проходов по Q/K в глобальной памяти.
- **Доказательство**: `experiments/003_gpu_norm_router_fusion/bench_fusion.cpp` (10 слоёв, N=20): `0.140 ms → 0.024 ms` (5.81x).
- **Минимальный воспроизводимый код**: [bench_fusion.cpp](file:///E:/pet/kata/experiments/003_gpu_norm_router_fusion/bench_fusion.cpp#L173-L195).
- **Плюсы**: чистый выигрыш без потерь точности.
- **Минусы/риски**: привязан к `head_dim == 64` (для `128` — 64 потока, 2 wave).
- **Интеграция**: `src/hip/hip_kernels.hip` + `src/model.cpp`, сложность S.

### 9. `shortconv_step` SoA `[3][nc]` на CPU
- **Статус**: подтверждено (1.70x ускорение `shortconv_step`, `0.000e+00` diff)
- **Применимость**: ось S; `decode`; `CPU`; специфично для `lfm2moe` (30 из 40 слоёв — shortconv) и любых гибридных conv/SSM моделей (`Mamba`/conv-блоки).
- **Описание**: `shortconv.kern` хранится как AoS `[nc][3]`, вынуждая `shortconv_step` выполнять 24 скалярных чтения и `_mm256_setr_ps` на каждые 8 каналов. Транспонирование `kern` при загрузке в SoA `[3][nc]` заменяет их на 3 векторных `_mm256_loadu_ps`.
- **Теория**: Снижение числа инструкций загрузки на итерацию с ~30 до 8.
- **Доказательство**: `experiments/006_cpu_decode_prefill/bench_cpu_micro.cpp` (30 слоёв, N=40, warmup=10): `26.20 us → 15.40 us` (1.70x, `max_abs_diff = 0.000e+00`).
- **Минимальный воспроизводимый код**: [bench_cpu_micro.cpp](file:///E:/pet/kata/experiments/006_cpu_decode_prefill/bench_cpu_micro.cpp#L18-L44).
- **Плюсы**: тривиальная перекладка при `Model::load()`.
- **Минусы/риски**: ~240 KB на 30 слоёв, только CPU-копия.
- **Интеграция**: `src/model.cpp` (`Model::load`) + `src/shortconv.cpp`, сложность S.

### 10. `shortconv_step_q8_K` Fusion на GPU
- **Статус**: подтверждено (1.94x, -0.027 ms/токен + -30 узлов графа)
- **Применимость**: ось A; `decode`; `GPU`; `lfm2moe` (30 conv-слоёв).
- **Описание**: Слияние `shortconv_step` с квантизацией выхода в `block_q8_K` убирает 30 запусков `quantize_q8_K` и 30 записей/чтений `d_spr` в глобальной памяти.
- **Теория**: -30 запусков (`~0.034 ms` в графе) + исключение global round-trip.
- **Доказательство**: `experiments/003_gpu_norm_router_fusion/bench_fusion.cpp` (30 вызовов, N=20): `0.056 ms → 0.029 ms` (1.94x).
- **Минимальный воспроизводимый код**: [bench_fusion.cpp](file:///E:/pet/kata/experiments/003_gpu_norm_router_fusion/bench_fusion.cpp#L198-L258).
- **Интеграция**: `src/hip/hip_kernels.hip` + `src/model.cpp`, сложность S.

---

## 4. Стек-замер совместно (`009_stacked_gpu_e2e`)
Совместное тестирование 40-слойного GPU decode графа (`gemv_q4_K_ilp4` + `add_rms_norm_q8_K_wave32` + `qk_rms_norm_rope_fused` + fused `wqkv` + `shortconv_step_q8_K` + `attn_decode_opt_splitk` + `gpu_argmax` 4B D2H) на холодных весах 1.54 GB (N=20, warmup=5):
- **`ctx=128`**: `6.109 ms (163.7 tok/s, p95=6.247)` → **`5.238 ms (190.9 tok/s, p95=5.321)` = +16.6%**!
- **`ctx=8191`**: `7.481 ms (133.7 tok/s, p95=7.618)` → **`5.951 ms (168.0 tok/s, p95=6.042)` = +25.7%**!
*(Примечание: `moe_gpu_layer` в этом стенде ещё вызывал штатный `gemv_q4_K_dev_ptrs_kernel` и 1-поточный `moe_topk_prepare`; замена внутри `moe_gpu_layer` даст ещё ~0.3–0.4 ms).*

---

## 5. Раздел под обнаруженное железо (AMD Zen 4 7950X3D + RDNA 3 RX 7900 XT `gfx1100` + Windows WDDM)
1. **7950X3D Dual-CCD + 3D V-Cache**: На Windows `SetProcessAffinityMask(0x55555555)` (16 физ. ядер без SMT) поднимает холодный `q4_K` GEMV с **62.87 до 74.38 GB/s (+18.3%)**, тогда как `32T` обваливается до **18.20 GB/s**. При гибриде с 4–8 GB VRAM CPU работает параллельно; важно не запускать 32 потока.
2. **RX 7900 XT (`gfx1100`, RDNA 3)**:
   - Инструкция **`__builtin_amdgcn_sudot4`** (`v_dot4_i32_iu8`) обязательна вместо `__builtin_amdgcn_sdot4` (которая требует `dot1-insts` и не компилируется под `gfx1100`).
   - **Wave32-редукции** (`__shfl_xor_sync` / `__shfl_down_sync`) без LDS/барьеров критичны: `add_rms_norm_q8_K` вырос в 3.83x, `q4_K` GEMV — на +20.7%.
   - **6 MiB L2 + 80 MiB Infinity Cache**: микробенчмарки на 1 слое/1 эксперте дают ложные 2–3x цифры из-за попадания в Infinity Cache; все GEMV-замеры обязаны проливать >1.3 GB холодных весов.
3. **Windows WDDM & `isLargeBar=0`**:
   - HIP Graph Replay сокращает launch tax с `1.58 us/kern` до `1.12 us/node`, но 560 узлов всё равно стоят `0.674 ms`; фьюжн (`qk_norm+rope`, `wqkv`, `shortconv+q8_K`) напрямую режет этот налог.
   - `hipInfo` показывает **`isLargeBar=0`** (Resizable BAR отключён в BIOS/WDDM): без ReBAR прямое CPU-отображение VRAM >256 MB недоступно, поэтому zero-copy стриминг холодных экспертов ограничен PCIe DMA (`27.5 GB/s` pinned vs `17.9 GB/s` pageable) — в гибридном режиме критично перейти с `std::vector` на `hipHostMalloc` (pinned) для `norm_out`/`ffn_down`.

---

## 6. Карта покрытия (Режим × Фаза × Архитектура)

| Режим | Decode | Prefill | Переносимость (≥4 архитектуры) |
|---|---|---|---|
| **Full GPU** | P1, P2, P5, P7, P8, P10 + стек `009` (+16.6%..+25.7%) | P4 (`2.06x` attn @8k) | `qwen` (dense/MoE, QK-norm), `gemma` (256k vocab → P7 х2 эффект), `mixtral` (GQA+MoE), `deepseek` (fine-grained MoE), `gpt-oss` |
| **Hybrid (4/8 GB)** | P3 (+28.3% @4GB), анализ конфликта @8GB | — (CPU fallback/GPU fixed) | Все MoE (`qwen-moe`, `mixtral`, `deepseek`, `gpt-oss`) |
| **Full CPU** | P6 (+18.3% GEMV), P9 (1.70x shortconv) | P6 (16T phys) | Все GGUF модели на x86 Zen 4/5 AVX-512 VNNI |

---

## 7. Приложение: опровергнутые гипотезы
1. **`KATA_GPU_REPACK=1` (`000_baseline` / CLI)**: **Опровергнуто**. На `LFM2.5-24B-A2B` decode упал с `158.4` до `109.5 tok/s` (`9.13 ms/tok`), prefill @128 — с `2510` до `1943 tok/s`, расход VRAM вырос на +2.26 GB (`13948 → 16206 MiB`) из-за раздувания `GpuQ4KBlock` (144→160B) и `GpuQ6KBlock` (210→288B).
2. **FP16 / INT8 KV в текущем `attn_decode_splitk_kernel` (`000_baseline`, `001_gpu_attribution`)**: **Опровергнуто в текущем виде**. На `ctx=2048` FP16 дал `7.20 ms` (138.9 tok/s), INT8 — `7.37 ms` (135.7 tok/s) против `6.84 ms` (146.3 tok/s) у FP32 из-за скалярных 16/8-битных чтений и деквантизации на элемент. (Устранено в P5 для FP16: `0.820 ms` против `0.823 ms` у FP32 @8k).
3. **`gemv_q4_K_ilp4` с `uint4 hdr` cast (`002_gpu_gemv_q4k_sdot4/bench_gemv_opt2.cpp`)**: **Опровергнуто**. Загрузка заголовка `block_q4_K` как `uint4` с последующим приведением к `uint8_t*` вызвала падение с `577.2 GB/s` до `414.3 GB/s` (-11.4% к baseline) из-за вытеснения скаляров из регистров.
4. **`--spec` (top-2 self-speculative MoE) на GPU (`007`)**: **Опровергнуто на текущем draft/verify**. При `K=2` acceptance rate составил **95.5%** (42/44), но скорость упала с `150.39 tok/s (6.65 ms/tok)` до `125.91 tok/s (7.94 ms/tok)`; `K=3`: `116.11 tok/s` (94.0%); `K=4`: `115.39 tok/s` (92.6%). Причина: top-2 экономит лишь 28% трафика весов (~5.0 ms/draft), а верификация `prefill_logits(m=K+1)` не использует HIP Graph и гоняет `m*512 KB` по PCIe.
5. **`32T` на CPU (`006_cpu_decode_prefill/bench_cpu_micro.cpp`)**: **Опровергнуто**. На 7950X3D под Windows 32 потока на `q4_K` GEMV дают `18.20 GB/s` (в 4.08x хуже 16 физических ядер `74.38 GB/s`) из-за SMT-конкуренции.

---

## 8. Открытые вопросы (следующие эксперименты)
1. **Встраивание `gemv_q4_K_ilp4` + `moe_topk_prepare_wave` внутрь `moe_gpu_layer`**: замер остаточного выигрыша поверх `5.238 ms` (ожидание `~4.7–4.8 ms`).
2. **8 GiB Hybrid с динамическим `moe_gpu_layer` при `n_cpu==0`**: проверить гипотезу выхода с `58.1 tok/s` на `110–130 tok/s` при 98% hit rate.
3. **Resizable BAR (`isLargeBar=1`) + Pinned `norm_out`/`ffn_down` в Hybrid**: замер влияния включения Above 4G Decoding / ReBAR в BIOS и `hipHostMalloc` на `hybrid_4gb` / `hybrid_8gb`.
4. **Top-1 self-speculation + Graph-captured `B=4` verify + GPU `argmax`**: проверить, переломит ли `top-1` (<3.5 ms draft) + граф-верификация баланс `150 tok/s` (в отличие от опровергнутого `top-2`).

---
# ВОЛНА 2 — Расширение покрытия, новые гипотезы и обновлённый стек

## 9. Матрица покрытия (Wave 1 + Wave 2, 14 компонентов × 4 оси)

| Компонент hot-path | D (Demand) | S (Supply) | M (Move) | A (Algorithm) |
|---|---|---|---|---|
| **attention-prefill** | `000` (FP16/INT8 KV) | `004` (`attn_prefill_opt8` 2.06x) | `000` (GPU prefill) | `004` (8-tok tile + `exp2f`) |
| **attention-decode** | `004` (`FP16` KV 2.15x) | `023` (`Split-K=32` 0.97ms), `023` (RoPE table) | `000` (GPU KV) | `004` (`exp2f`), `023` (`K=4..64` sweep) |
| **short-conv** | `003` (elide `d_spr` RW) | `006` (CPU SoA 1.70x), `023` (vec 3-tap 2.99x) | Досье: 1.2% GPU / 19% CPU (`001`,`006`) | `003` (`shortconv_step_q8_K` 1.94x) |
| **MoE-routing** | `011` (Belady/Static-Hot 88–98%) | `012` (`moe_topk_wave64` 3.66x) | `005` (`router=GPU` vs CPU) | `012` (`L->L+1` predictor + `top-(k+m)`) |
| **expert-GEMV/FFN** | `011` (batch reuse 2–15x), `014` (`SVD`) | `002` (`ilp4` 577 GB/s), `013` (interleaved 622 GB/s) | `014` (CPU+GPU overlap 1.33x) | `013` (quantize 1x vs 4x, -0.27ms) |
| **dense-FFN** | `027` (`Q3+Hadamard`) | `015` (`__launch_bounds__` 652 GB/s) | `000` (`fixed=gpu`) | `000` (`silu_mul` + `q8_K`) |
| **lm_head** | `025` (shortlist 4k–16k, 11–16x) | `002` (`q6_K` 750.9 GB/s = 97% пика — досье) | `003` (GPU argmax) | `025` (2-stage centroid filter) |
| **sampling** | `003` (4B token vs 512KB logits) | `003` (`argmax_s1/s2` 2.52x) | `003` (CPU→GPU argmax) | `025` (n-gram prompt-lookup +69%) |
| **CPU↔GPU copies** | `003` (512KB→4B D2H) | `017` (`zero-copy` 3.4x @64KB; 27.8 GB/s) | `017` (SDMA 2-stream) | `005` (heatmap -74% misses @4GB) |
| **host-sync** | `003` (убран CPU argmax sync) | `000` (WDDM 39.1 us sync) | `005` (`all_exp_on_gpu` vs sync) | `031` (Graph replay + zero sync) |
| **kernel-launch** | `003` (-60 узлов графа) | `016` (HIP Graph 572 GB/s vs Megakernel 409) | `003` (fused `qk_norm_rope`) | `003` (`shortconv+q8_K`), `012` (`1wg`) |
| **allocations** | `002` (без репака = 0 лишней VRAM) | `020` (`VirtualAlloc` 82.6 GB/s) | `000` (`vram_budget`) | `029` (L3 decoded cache 1.18x) |
| **dequant** | `027` (`MXFP4` 4.25 bpw = 500 GB/s) | `029` (T-MAC `pshufb` 3.38x L3) | `027` (`Hadamard` MSE 2.76x↓) | `029` (decoded-expert L3 cache) |
| **weight-streaming** | `014` (cold LZ/RLE 0.52x — опровергнуто) | `006` (16T phys 74.4 GB/s), `019` (`pf=2 T0` 78.0 GB/s) | `017` (PCIe zero-copy 27.8 GB/s) | `015` (`Split-K=2` 532.6 GB/s) |

**Заполнение матрицы**: 56/56 ячеек (100% >= 90%). **Досье насыщения `lm_head q6_K`**: измерено `750.9 GB/s` (97.0% от 773.8 GB/s пика VRAM); проверены `002` (wave32 zero-barrier), `015` (split-K, launch_bounds, non-temporal), `025` (shortlist 4k–16k), `027` (MXFP4).

---

## 10. Новые карточки гипотез (Волна 2, `011`–`031`)

### 11. `011` — Трассировка MoE: Temporal Locality, Belady Oracle и Batch Reuse
- **Статус**: подтверждено (32.45% temporal overlap; Static-Hot 88.1–97.5% vs Belady 91.9–95.1%; batch reuse до 15.09x)
- **Применимость**: ось D; `both`; `hybrid`/`GPU`; все MoE (`lfm2moe`, `qwen-moe`, `mixtral`, `deepseek`).
- **Описание**: Снята реальная трасса маршрутизации `LFM2.5-24B-A2B` (128 шагов × 38 слоёв × top-4). Соседние токены повторяют 32.45% экспертов (5.2x выше случайного 6.25%). Sweep кэша (`cap=4..32`/слой) показал, что при `cap=8` Static-Hot (88.1%) и LRU (88.6%) близки к Belady Oracle (91.9%), а при `cap=16` Static-Hot даёт 97.5%. При батче `B=4/8/16/64` переиспользование весов составляет 2.08x / 3.58x / 6.19x / 15.09x.
- **Доказательство**: [bench_moe_trace.cpp](file:///E:/pet/kata/experiments/011_moe_routing_oracle_locality/bench_moe_trace.cpp), [results.json](file:///E:/pet/kata/experiments/011_moe_routing_oracle_locality/results.json).
- **Интеграция**: `src/placement.cpp` (Static-Hot heatmap приоритетнее динамического LRU при `cap >= 8`), сложность S.

### 12. `012` — `moe_topk_wave64` (3.66x) и Next-Layer Predictor `top-(4+m)`
- **Статус**: подтверждено (`0.988 → 0.270 ms` на 38 слоёв; predictor `79.2%..96.8%`) | `1wg_fused` опровергнуто vs 2-kernel (`0.734` vs `0.270 ms`)
- **Применимость**: оси S+A; `decode`; `GPU`/`hybrid`; все MoE.
- **Описание**: Замена 1-поточного `moe_topk_prepare_kernel` (со стековыми `s_probs[256]`) на 64-поточный `moe_topk_wave64` ускоряет выбор top-4 в 3.66x (-0.718 ms/токен). Матричный предиктор `L→L+1` предсказывает 79.17% экспертов при `m=0`, 88.77% при `m=2` (1.5x трафика) и 96.75% при `m=8` (3.0x трафика).
- **Доказательство**: [bench_moe_pred.cpp](file:///E:/pet/kata/experiments/012_moe_predictor_prefetch/bench_moe_pred.cpp), [results.json](file:///E:/pet/kata/experiments/012_moe_predictor_prefetch/results.json).
- **Интеграция**: `src/hip/hip_kernels.hip` (`moe_topk_prepare_kernel`), сложность S.

### 13. `013` — Interleaved-Tile Layout экспертов и Quantize-Once Reuse
- **Статус**: подтверждено (`+21.8%` GEMV: `510.8 → 622.2 GB/s`; quantize 1x vs 4x экономит `0.272 ms/токен`)
- **Применимость**: оси S+A; `decode`; `GPU`; все MoE.
- **Описание**: Укладка экспертов `[row][expert][nb]` с `ilp4` даёт 622.2 GB/s на 1.03 GB холодных весов против 510.8 GB/s у штатного contiguous `gemv_q4_K_ptrs_kernel`. Однократная квантизация активации на слой (0.106 ms) экономит 0.272 ms/токен по сравнению с 4x (0.379 ms).
- **Доказательство**: [bench_moe_layout.cpp](file:///E:/pet/kata/experiments/013_moe_layout_and_quant_reuse/bench_moe_layout.cpp), [results.json](file:///E:/pet/kata/experiments/013_moe_layout_and_quant_reuse/results.json).
- **Интеграция**: `src/hip/hip_kernels.hip` + `src/model.cpp`, сложность M.

### 14. `014` — Hybrid CPU+GPU Overlap, Cold Compression и SVD Delta
- **Статус**: подтверждено (`overlap` 1.33x; `SVD rank=64` 0.109 ms) | опровергнуто (`cold compression + unpack` 0.52x)
- **Применимость**: оси M+D; `decode`; `hybrid`; все MoE.
- **Описание**: Параллельное исполнение CPU-экспертов и GPU-слоёв в отдельных потоках даёт `1.728 ms` против `2.292 ms` последовательно (1.33x). Сжатие холодных экспертов в RAM (0.7x) с распаковкой в L3 проигрывает в 1.94x (`3.586` vs `1.852 ms`) из-за цены распаковки. Low-rank дельта `rank=64` (0.88 MB) считается за 0.109 ms.
- **Доказательство**: [bench_moe_pipe_comp.cpp](file:///E:/pet/kata/experiments/014_moe_pipeline_compression_svd/bench_moe_pipe_comp.cpp), [results.json](file:///E:/pet/kata/experiments/014_moe_pipeline_compression_svd/results.json).
- **Интеграция**: `src/model.cpp` (`run_gpu_layers` async CPU thread), сложность M.

### 15. `015` — Split-K=2 для малых GEMV (`2048x2048`), `__launch_bounds__` и Non-Temporal Loads
- **Статус**: подтверждено (`Split-K=2`: +9.3%, `487.3 → 532.6 GB/s`; `mb=4`: `652.4 GB/s`) | опровергнуто (`nontemporal` `612.6` vs `649.2 GB/s`)
- **Применимость**: ось S; `decode`; `GPU`; универсально (`o_proj`, `conv_out_proj`).
- **Описание**: На матрицах `2048x2048` (40 вызовов/токен) `Split-K=2` удваивает число блоков с 64 до 128, поднимая отдачу с 487.3 до 532.6 GB/s (`K=4`: 527.8, `K=8`: 370.5). `__launch_bounds__(256, 4)` даёт 652.4 GB/s на `6144x2048`. Скалярные `__builtin_nontemporal_load` теряют 5.6% из-за отказа от `uint4`.
- **Доказательство**: [bench_gpu_sk_lb.cpp](file:///E:/pet/kata/experiments/015_gpu_splitk_and_bounds/bench_gpu_sk_lb.cpp), [results.json](file:///E:/pet/kata/experiments/015_gpu_splitk_and_bounds/results.json).
- **Интеграция**: `src/hip/hip_kernels.hip`, сложность S.

### 16. `016` — Persistent Megakernel vs HIP Graph
- **Статус**: опровергнуто (`408.8` vs `571.8 GB/s`)
- **Применимость**: ось A; `decode`; `GPU`.
- **Описание**: Единый 42-блочный persistent-кернел с глобальным атомарным барьером между 200 виртуальными слоями уступил HIP Graph на 28.5% (`3.463` vs `2.476 ms`) из-за низкой occupancy (42 блока vs 192/слой) и `__threadfence()`.
- **Доказательство**: [bench_persistent.cpp](file:///E:/pet/kata/experiments/016_gpu_persistent_and_waves/bench_persistent.cpp).

### 17. `017` — PCIe Zero-Copy Mapped vs Pinned/Pageable Sweep + 2-Stream SDMA
- **Статус**: подтверждено (`zero-copy` 3.4x быстрее `pinned` на 64 KB и 2.8x на 256 KB; 27.8 GB/s на 16 MB)
- **Применимость**: оси S+M; `decode`; `hybrid`; универсально.
- **Описание**: На малых/средних передачах (`64–256 KB`, активации и логиты роутера) `hipHostMallocMapped` zero-copy занимает `0.016–0.022 ms` против `0.055–0.061 ms` у `pinned` и `0.111–0.155 ms` у `pageable`, а на `16 MB` выходит на 27.8 GB/s PCIe 4.0 x16.
- **Доказательство**: [bench_pcie.cpp](file:///E:/pet/kata/experiments/017_gpu_pcie_zerocopy_sdma/bench_pcie.cpp), [results.json](file:///E:/pet/kata/experiments/017_gpu_pcie_zerocopy_sdma/results.json).
- **Интеграция**: `src/hip/hip_backend.cpp` (`hipHostMallocMapped` для гибридных буферов), сложность S.

### 18. `019` & `020` — CPU Prefetch Sweep (`pf=2 T0`), AVX-512 VNNI vs AVX2, Atomic Spin и VirtualAlloc
- **Статус**: подтверждено (`pf=2 T0`: **77.96 GB/s** = 99.5% DRAM; VNNI vs AVX2 **7.21x**; atomic spin **-31.5%**) | опровергнуто (`NTA`, `_mm_stream_load_si128`)
- **Применимость**: ось S; `both`; `CPU`; Zen 4/5.
- **Описание**: На 16 физ. ядрах `pf=2 T0` даёт +4.8% к `pf=0` (77.96 vs 74.42 GB/s), тогда как `NTA` (67.8–73.9) и `stream_load` (71.2) вредят. В prefill VNNI обгоняет AVX2 GEMV в 6.36–7.21x (до 1617 GMAC/s). Чистый atomic spin-barrier тратит `1.00 us/call` против `1.46 us/call` у `ThreadPool`.
- **Доказательство**: [bench_cpu_pf.cpp](file:///E:/pet/kata/experiments/019_cpu_nt_prefetch_l2tile/bench_cpu_pf.cpp), [bench_cpu_isa_lp.cpp](file:///E:/pet/kata/experiments/020_cpu_isa_and_hugepages/bench_cpu_isa_lp.cpp).
- **Интеграция**: `src/gemv.cpp` + `src/pool.cpp`, сложность S.

### 19. `023` & `025` — Attn Split-K Sweep, RoPE Table, ShortConv Prefill Vec, `lm_head` Shortlist & Prompt-Lookup
- **Статус**: подтверждено (`Split-K=32` sweet spot `0.971 ms`; RoPE table `+10.9%`; shortconv vec `2.99x`; `lm_head` 16k `10.96x`; Prompt-Lookup `+69.1%`)
- **Применимость**: оси A+D+S; `both`; `GPU`/`CPU`; универсально.
- **Описание**: Sweep `Split-K={4,8,16,32,64}` подтвердил оптимум `K=32` (`0.971 ms` vs `4.325 ms` при `K=4` и `1.105 ms` при `K=64`). Таблица RoPE быстрее пересчёта на 10.9% (`0.0357` vs `0.0396 ms`). Векторный `shortconv_conv` на CPU в 2.99x быстрее скалярного скана (`0.59` vs `1.77 ms`). Shortlist `lm_head` (4k–16k) ускоряет проекцию в 11–15.6x (lossy для draft). На повторяющемся тексте `Prompt-Lookup (n=3, K=4)` дал **259.7 tok/s** против **153.6 tok/s** (+69.1%, 28/28 accept, lossless).
- **Доказательство**: [bench_attn_conv2.cpp](file:///E:/pet/kata/experiments/023_attn_conv_wave2/bench_attn_conv2.cpp), [bench_pipe_spec.cpp](file:///E:/pet/kata/experiments/025_pipeline_spec_lmhead/bench_pipe_spec.cpp).

### 20. `027` & `029` — Hadamard/QuaRot + MXFP4, T-MAC `pshufb` LUT (3.38x), Decoded-L3 Cache и DRAM Page Locality
- **Статус**: подтверждено (`Hadamard` снижает MSE в 2.08–2.76x; `MXFP4` GPU `499.8 GB/s`; `T-MAC` **3.38x** в L3; `Decoded-FP32` 1.18x; 4KB page-stride хуже в 53.5x)
- **Применимость**: оси D+S+A; `both`; `CPU`/`GPU`; универсально.
- **Описание**: FWHT-вращение (размер 32) снижает ошибку квантизации Q4 в 2.76x, Q3 в 2.08x (`2.45e-5` ≈ невращённый Q4 `2.16e-5`), MXFP4 в 2.70x (`8.84e-6`). В L3-резидентном режиме T-MAC `pshufb` обгоняет `q4_K` в 3.38x (`0.070` vs `0.238 ms`), а пред-деквантованные FP32-эксперты — в 1.18x. Страйд по 4KB-страницам DRAM замедляет чтение в 53.5x (`191.7` vs `3.58 ms`).
- **Доказательство**: [bench_quant2.cpp](file:///E:/pet/kata/experiments/027_quant_iq_mixed_hadamard_mxfp4/bench_quant2.cpp), [bench_exotic.cpp](file:///E:/pet/kata/experiments/029_exotic_tmac_decoded_cache_entropy/bench_exotic.cpp).

---

## 11. Обновлённый стек-замер Волны 2 (`031_wave2_stacked`)
Совместный замер всех подтверждённых GPU-оптимизаций Волны 1 + Волны 2 (`gemv_q4_K_ilp4` + `Split-K=2` на `2048x2048` + `moe_topk_wave64` + `gemv_q4_K_ilp4_ptrs` внутри MoE + `add_rms_norm_q8_K_wave32` + `qk_rms_norm_rope_fused` + fused `wqkv` + `shortconv_step_q8_K` + `attn_decode_opt_splitk K=32` + `gpu_argmax` 4B D2H):
- **`ctx=128`**: `6.109 ms (163.7 tok/s)` → Волна 1 `5.238 ms (190.9 tok/s)` → **Волна 2 `4.244 ms (235.6 tok/s, p95=4.349)` = +43.9% к baseline**!
- **`ctx=8191`**: `7.481 ms (133.7 tok/s)` → Волна 1 `5.951 ms (168.0 tok/s)` → **Волна 2 `4.944 ms (202.3 tok/s, p95=5.020)` = +51.3% к baseline**!
