# kata — CPU backend

**Audience:** contributor, AI agent.
**Source of truth:** `src/cpu.cpp:15-49` (`detect_isa`, `cpu_isa`), `include/kata/cpu.h:5` (`enum class Isa`), `src/backend.cpp:61-311` (`CpuBackend`, `cpu_backend`, `backend`), `src/norm.cpp`, `src/rope.cpp`, `src/attn.cpp`, `src/prefill.cpp`, `src/pool.cpp:45-200` (`ThreadPool::Impl`, `run`, `default_threads`), `include/kata/throttle.h`, `src/config.cpp:17-48` (`resolve_config`) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

The CPU is the reference backend: `backend()` returns `cpu_backend()` unconditionally (`backend.cpp:309-311`), so every code path that does not resolve a GPU placement runs here. It must be correct on every host, not just x86 (`backend.cpp:59-60`).

## ISA selection is runtime, from CPUID

`cpu_isa()` (`cpu.cpp:42-49`) returns a `static const Isa` initialised once by `detect_isa()`. `Isa { Scalar, Avx2, Avx512, Avx512Vnni }` (`cpu.h:5`); the ordering is used for `>=` comparisons (`gemv.cpp:680`).

| level | required CPUID bits |
|---|---|
| Avx512Vnni | leaf 7 ECX bit 11 + all Avx512 bits (`cpu.cpp:31-34`) |
| Avx512 | EBX bits 16 (f), 30 (bw), 31 (vl) + AVX, F16C, FMA (`cpu.cpp:28-30,33-35`) |
| Avx2 | EBX bit 5 + AVX (ECX 28), F16C (ECX 29), FMA (ECX 12) (`cpu.cpp:22-24,37`) |
| Scalar | everything else, and **all non-x86** (`cpu.cpp:38,46-47`) |

There is no NEON/aarch64 code anywhere in the tree; `#if defined(__x86_64__) || defined(__i386__)` guards every intrinsic block, with a reference fallback compiled in the `#else` branch. `__cpuid_count` is used directly because `__builtin_cpu_supports` needs literal strings (`cpu.cpp:8-13`).

**Known defect:** `src/pool.cpp:67` declares `std::vector<DWORD_PTR> core_masks;` outside the `#ifdef _WIN32` block that includes `<windows.h>` (`pool.cpp:19-24`), so the Linux build fails at that line. The fix (moving the member inside the guard) is pending an owner decision; workarounds in use are a `DWORD_PTR` shim. Verify with a clean `g++ -c src/pool.cpp` before trusting a Linux build claim.

`src/shortconv.cpp:3` includes `<immintrin.h>` **unguarded**, unlike every other kernel file (`gemv.cpp:13-15`, `norm.cpp:7-9`), so that TU is x86-only in practice.

## Kernel inventory (CPU)

| kernel | scalar ref | vector | dispatch |
|---|---|---|---|
| `rms_norm` | `norm.cpp:13-24` | `rms_norm_avx2` `norm.cpp:28-73` | `cpu_isa() == Scalar` (`norm.cpp:84-85`) |
| `rope` | `rope.cpp:60-74` | `rope_avx2` `rope.cpp:78-128` | `Scalar` **or `head_dim < 2`** (`rope.cpp:139-143`) |
| `rope_tab` (table-driven) | no `_ref` export; the non-x86 body is scalar, `rope.cpp:196-209` | `rope_tab_avx2` `rope.cpp:149-192` | unconditional, no ISA check (`rope.cpp:213-216`) |
| `attention_decode` | `attn.cpp:42-74` | `attention_decode_avx2` `attn.cpp:459-472` | `Scalar` (`attn.cpp:666-670`) |
| `attention_decode_grouped` | same | `attention_decode_avx2_grouped_range` `attn.cpp:485-579` | see gate below |
| `attention_prefill` | `prefill.cpp:34-68` | `attention_prefill` `prefill.cpp:459` (non-x86 form `prefill.cpp:554`) | `attention_prefill_mt` `prefill.cpp:523-551` |
| GEMV / GEMM | `gemv.cpp`, `gemm.cpp` | see tensors-and-kernels.md | `cpu_isa()` in the `*_best()` selectors |
| `shortconv_step{_soa}`, `shortconv_bx`, `shortconv_conv` | inline scalar tails | `shortconv.cpp:7-151` | none — `target("avx2,fma")` bodies with scalar tails |

`rms_norm` reference accumulates the sum of squares in **`double`** (`norm.cpp:19-21`): float accumulation over 4096 squares changes the scale in the last digits of every element. The AVX2 path uses two float chains + a scalar tail (`norm.cpp:36-56`) and accepts `w == nullptr` as "no scaling" (`norm.h:9`, `norm.cpp:68-71`).

`shortconv_conv` specialises `ntaps == 3` — the only width LFM2 uses — so the taps stay in registers, with a generic `ntaps` loop as the tail (`shortconv.cpp:30-51`).

## Attention gate: the grouped kernel is AVX-512-only

`v_group` / `v_group_q8` are compiled `target("avx512f,avx512vl,avx512bw,fma")` (`attn.cpp:379`, `attn.cpp:415`) and GCC emits them out-of-line, so an AVX2-only host would take **SIGILL at the call**. The dispatcher keeps them away:

```mermaid
flowchart TD
  A[attention_decode_grouped attn.cpp:620] --> B{cpu_isa == Scalar}
  B -->|yes| C[attention_decode_ref]
  B -->|no| D{cpu_isa == Avx2}
  D -->|yes| E["attention_decode_avx2 per-head<br/>~2x slower at long context"]
  D -->|no| F{"g==4 && hd%16==0 && hd&lt;=64"}
  F -->|yes| G["grouped_range: 2 pos x 4 heads<br/>v_group in zmm"]
  F -->|no| H["grouped_range returns without<br/>writing anything when sliced"]
```

The `g != 4 || hd % 16 != 0 || hd > 64` check (`attn.cpp:496-499`) is deliberate: the per-head fallback ignores `gb0/gb1` and writes every head, so a sliced MT call must not fall back — two workers doing it would race on `a.out`. `attention_decode_grouped_mt` keeps `nw == 1` for those shapes (`attn.cpp:646-652`, `nw = 1` when `!fast`); the kernel makes it a property of the kernel.

Per-head fast path (`attn.cpp:459-472`): scores → softmax → weighted-v per query head, with `one.base = head_of(...) * head_stride(a)` (`attn.cpp:466`). `attn_head_scores` scores `SCORE_N = 4` positions per iteration via the templated `scores_n<N>` (`attn.cpp:259-276`, `attn.cpp:11-12`, `attn.cpp:226-253`); the grouped path uses `scores_8x` = 2 positions x 4 query heads of one kv group, one k load feeding all four heads (`attn.cpp:326-345`), where an 8x8 `transpose8` produces eight horizontal sums in one vector add, replacing a per-pair `hadd` chain that was 32 % of the kernel (`attn.cpp:295-324`). Softmax is `softmax_exp_inplace` (`attn.cpp:128-173`): the shifted score is clamped to `[-87, 88]` (`attn.cpp:132-133`), `exp` comes from `exp256_ps` — degree-5 minimax for `2^f` on `[-0.5, 0.5]` plus an exponent-field add for `2^k`, `k` in `[-126, 127]` (`attn.cpp:103-126`) — over 4 independent accumulator chains, because one chain measures the add latency (`attn.cpp:107`, `attn.cpp:140-157`); the tail accumulates into a scalar because `_mm256_set1_ps` would inflate the sum eightfold, a bug caught at `n_kv = 1` (`attn.cpp:159-165`). `v_accum<NV>` is instantiated for NV = 1, 2, 4, 8, 16 with `v_accum_generic` as the spill fallback (`attn.cpp:285-292`). The grouped v pass is `v_group<G=4,NZ>` with `NZ` compile-time on purpose: a runtime bound put the accumulator array on the stack and GCC emitted one `kmovw` per spill reload, 35 % of the kernel (`attn.cpp:370-373`).

Head-major strides are the default choice of the engine: `stride_pos = head_dim`, `stride_head = n_ctx * head_dim`, so one decode worker streams one kv head's whole history (`attn.h:24-30`, `attn.cpp:33-38`; EXP-0045 45 → 75 GB/s).

## Thread pool

Caller participates: `run` executes `fn(0)` on the calling thread (`pool.cpp:179`), the only thread guaranteed free; `n_ == 1` short-circuits to a direct call (`pool.cpp:156`).

- Publication: `generation` (atomic, release) carries `job`; spinning workers load acquire (`pool.cpp:56-58,109-110`).
- Completion: `waiting` is an atomic decrement; **only the last worker takes the mutex**, and only to wake the caller (`pool.cpp:51-55,126-131`). At 16 threads the old mutex-decrement path was 15.75 % of prefill in `native_queued_spin_lock_slowpath`.
- Adaptive spin: on each `run`, the gap since the last call is measured and the budget set to `4 * gap`, clamped to `kSpinCap = 20000 us` and floored at `8000 us` (`pool.cpp:42,158-165`). `set_spin_us(0)` restores adaptive; anything else pins it (`pool.cpp:202-204`). Rationale: a prefill step issues ~10 112 fan-outs for 544 tokens, and parking 15 threads on each left them idle 502 ms of a 2060 ms prefill (`pool.cpp:29-34`).
- Wake path: `notify_all` is only issued when `sleepers != 0` (`pool.cpp:167-177`).
- Default size: `max(1, hardware_concurrency()/2)` (physical cores — SMT gives latency hiding, not throughput, for GEMV), capped by `throttle::max_threads()` = `KATA_MAX_THREADS` or `hw/2` (`pool.cpp:195-200`, `throttle.h:13-24`).
- Core pinning is implemented **for `_WIN32` only** (`pool.cpp:68-99`); `pin_thread` on other platforms is `(void)id` (`pool.cpp:96-98`, body `(void)id`).
- `pool_for(n_threads)` caches one pool per thread count so repeated calls do not respawn workers (`gemv.cpp:277-285`).

## Configuration

`resolve_config` is the only place `KATA_*` is read (ADR 0002, `config.cpp:8-9`); no forward/prefill path calls `getenv`. `describe()` prints the values that change results, so a log names its own configuration (`config.cpp:50-66`).

| env | field | default |
|---|---|---|
| `KATA_THREADS` | `threads` (0 = auto) | 0 (`config.cpp:19`) |
| `KATA_UBATCH` | `ubatch` (0 → 1024 capped by `n_ctx`, `model.cpp:425`) | 0 (`model.cpp:20`) |
| `KATA_KVQ` | `kv_int8_min_kv` — 0 disables int8 V cache | 0 (`model.cpp:21`) |
| `KATA_SPIN` | `spin_us` pin | 0 (`model.cpp:22`) |
| `KATA_DUMP`, `KATA_DUMP_POS` | per-layer dumps for reference diffing | off (`model.cpp:23-26`) |
| `KATA_PROF`, `KATA_ROUTER` | booleans; env can only turn **on** (unset ≠ false) | off (`model.cpp:27-31`) |
| `KATA_MAX_THREADS`, `KATA_DUTY` | read inside `throttle.h`, not `config.cpp` | `hw/2`, 0.90 |

Profiling is instrumented in place, never re-implemented: `attention_decode_phases` runs the real grouped kernel with its phase counters on, because an earlier probe re-implemented the passes per head and silently profiled dead code (`attn.cpp:602-618`). The `Tick` RAII timer in `model.cpp:353-355` is the same idea.

## Measured on this box (AVX2, 6C/12T, -j6)

| bench | shape | scalar | vector | ratio |
|---|---|---|---|---|
| `bench_norm` | rows=32 cols=2048 | 57.13 us, 13.77 GB/s | 11.80 us, 66.63 GB/s | 4.84x |
| `bench_rope` | 16 heads x 64 dim, pos 128, neox | 1.89 us | — | 1.04x vs interleaved |
| `bench_attn` | 32 heads / 8 kv / dim 64, 128 pos | 184.24 us | 38.69 us | 4.76x |
| `bench_attn` | 32 heads / 8 kv / dim 64, 32768 pos | 174690 us | 66598 us | 2.62x |

`bench/bench_norm.cpp:51` computes bytes as `rows*cols*4*3` (read x, read w, write out) against a ~78 GB/s STREAM-triad ceiling (`bench/bench_norm.cpp:3-6`); at 66.63 GB/s the vector norm is at the machine limit, so it is not the bottleneck. Attention at 32768 positions is the case where the vector win shrinks to 2.62x — the v pass runs at 129 GB/s over L3 and 77.6 GB/s end to end, i.e. at the DRAM ceiling, so extra ILP does nothing (`attn.cpp:374-377`).

## Invariants

1. Every `target("...")` kernel needs a non-x86 `#else` fallback; adding a kernel without one breaks the Scalar path (`norm.cpp:75-81` is the template).
2. `rms_norm` must keep the `double` accumulator in the reference and accept `w == nullptr`.
3. Grouped attention may not fall back inside a sliced range call (`attn.cpp:489-499`); MT scratch must be `attention_scratch_floats_grouped_mt(a, n_threads)` = `per * min(n_threads, n_kv_heads)` (`attn.cpp:637-641`), sized once at load (`model.cpp:414-417`).
4. `kvq_gate` (`attn.h:45-52`) sets `a.n_kv = pos + 1` before testing the int8 threshold; reading `a.n_kv` before assigning it made two experiments compare float against float (EXP-0050, `attn.h:39-43`).
5. No `getenv` below `resolve_config`.
6. `throttle`'s duty cycle exists because sustained all-core saturation has hard-reset the benchmark machine (`throttle.h:8-10`); keep it in benches.

**What to update when you change this:** the ISA bit table, any new `target(` string or missing `#else` fallback, the attention gate conditions at `attn.cpp:496`, `attn.cpp:620-663`, the spin budget constants at `pool.cpp:42,162-163`, and the env table when a `KATA_*` variable is added to `config.cpp`.
