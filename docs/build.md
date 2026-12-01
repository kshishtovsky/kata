# kata — build guide

**Audience:** user (getting a binary), contributor (adding a kernel/backend), AI agent (needs the exact working command set).
**Source of truth:** `CMakeLists.txt`, `src/pool.cpp:67`, `src/hip/hip_kernels.hip:45-53`, `include/kata/cpu.h`, `scripts/coverage.sh`.
**Verified against commit:** `db9eb9f` (2026-12-01). Every command below was run on the machine named in §1.

## 1. Toolchain used for verification

Everything in this file was executed on one machine, recorded so any number in the docs can be attributed:

| Field | Value |
|---|---|
| OS | Arch Linux, kernel `7.2.15-arch1-1` |
| CPU | AMD Ryzen 5 5500U, 6 cores / 12 threads, Zen 2: AVX2 + FMA + F16C, **no AVX-512, no VNNI** |
| RAM | 15 GiB |
| GPU | `gfx90c` (Vega-class iGPU, **7 compute units**, shared system RAM) |
| ROCm / HIP | ROCm `7.2.4`, `hipcc` / `rocminfo` present at `/opt/rocm/bin` |
| Compiler | `g++ (GCC) 16.2.1 20260810`; `clang` present |
| CMake / generator | CMake `4.4.5`, Ninja |
| GTest | system GTest 1.18.0 found by `find_package(GTest)` (`CMakeLists.txt:122`) |

The published experiment record in `docs/experiments/` was produced on a **different** machine
(Ryzen 9 7950X3D + Radeon RX 7900 XT `gfx1100`, Windows). See `docs/performance.md` §5 and
`docs/experiments/INDEX.md` for which numbers transfer.

## 2. Required and optional dependencies

Required: a C++20 compiler, CMake ≥ 3.20, a thread library (`find_package(Threads REQUIRED)`, `CMakeLists.txt:38`).
No runtime dependencies beyond libc/libstdc++ and pthreads — `kata_core` links only `Threads::Threads`
(plus `ws2_32` on Windows, `CMakeLists.txt:40-42`).

Optional:

| Dependency | Needed for | How it is found |
|---|---|---|
| GTest | the `kata_tests` target | `find_package(GTest)` → `pkg-config gtest_main` → `FetchContent` googletest v1.15.2 (`CMakeLists.txt:122-144`) |
| ROCm / HIP | the `kata_hip` GPU backend | `find_package(hip CONFIG REQUIRED)` (`CMakeLists.txt:46`) |
| `dlopen` (`libdl`) | `bench_real_weights`, `bench_k4`, `bench_vs_ggml` load a local `libggml` for comparison | `${CMAKE_DL_LIBS}` (`CMakeLists.txt:102-104,120`) |

## 3. Configure + build (CPU only)

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

The default build type is forced to `Release` when unset (`CMakeLists.txt:7-9`), and `kata_core`
is compiled `-Wall -Wextra -Wpedantic -O3` (`CMakeLists.txt:36`).

**Build from a clean clone at `db9eb9f` on Linux FAILS.** Reproduced:

```
src/pool.cpp:67:17: error: 'DWORD_PTR' was not declared in this scope
   67 |     std::vector<DWORD_PTR> core_masks;
```

`std::vector<DWORD_PTR> core_masks;` sits **outside** the `#ifdef _WIN32` block that starts at
`pool.cpp:69` (`init_core_masks`) and `pool.cpp:92` (`pin_thread`), so the member's type is
Windows-only while its declaration is unconditional. The commit that introduced it is `bfc50f9`
("physical-core pinning"); the tree was last built on Linux at `5b3a6f8` and every Linux build
since has used the workaround in §3.1.

### 3.1 Workaround that was used for every verified run in these docs

One-line, non-invasive (no `src/` change), via a compile flag only:

```bash
printf 'typedef unsigned long DWORD_PTR;\n' > /tmp/kata_winshim.h
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-include /tmp/kata_winshim.h"
cmake --build build -j"$(nproc)"
```

Result: configure 0.5 s, full build succeeds, **154 warnings** (all `-Wunused-parameter` from the
no-op base `Backend` methods in `include/kata/backend.h:348-380`), binaries produced:
`kata_run`, `kata_ppl`, `kata_heat`, `kata_place`, `peak_bench`, 12 benchmark binaries,
`bench_qk_layout`. The proper fix (move line 67 inside `#ifdef _WIN32`) is a `src/` change and is
listed in `docs/DOC-REPORT.md` §3 as a question for the owner.

`nproc` on this box is 12; `-j 6` was used for the runs quoted in `docs/performance.md` to keep the
measured machine quiet.

## 4. CMake options — complete list

`option()` declares exactly two (`CMakeLists.txt:11-12`); `KATA_HIP_ARCH` and `CMAKE_BUILD_TYPE` are
cache variables that also change the result.

| Option | Default | Effect (code-enforced) | Verified |
|---|---|---|---|
| `KATA_HIP` | `OFF` | builds static lib `kata_hip` from `src/hip/hip_backend.cpp` + `src/hip/hip_kernels.hip`, links `hip::host`, and defines `KATA_HAS_HIP=1` on `kata_core` (`CMakeLists.txt:44-57`) | yes — see §6 |
| `KATA_HIP_ARCH` | `gfx1100` | passed as `--offload-arch=${KATA_HIP_ARCH}` to the `.hip` TU (`CMakeLists.txt:45,49`) | yes — `gfx1100` is not this GPU |
| `KATA_COVERAGE` | `OFF` | `--coverage -O0 -g` on `kata_core` and `kata_tests` (`CMakeLists.txt:66-69,163-165`) | no (UNTESTED: coverage path is `scripts/coverage.sh`, §7) |
| `CMAKE_BUILD_TYPE` | forced `Release` if unset (`CMakeLists.txt:7-9`) | standard; `-O3` is added on top for `kata_core` regardless | yes |

There is **no** option for CPU ISA selection, no AVX-512 toggle, no `KATA_AVX512` option in
`CMakeLists.txt`. AVX-512 code is selected at **runtime** by CPUID (`src/cpu.cpp:15-49`,
`include/kata/cpu.h:5` `Isa { Scalar, Avx2, Avx512, Avx512Vnni }`) through
`__attribute__((target(...)))` kernels. `KATA_X86=1` is defined automatically for
`x86_64|AMD64` (`CMakeLists.txt:59-60`).

## 5. Build profiles that matter

| Goal | Command |
|---|---|
| Everything buildable by default | `cmake --build build` |
| Engine only | `cmake --build build --target kata_run` |
| Unit tests (target is `EXCLUDE_FROM_ALL`, `CMakeLists.txt:147`) | `cmake --build build --target kata_tests` |
| One benchmark | `cmake --build build --target bench_gemv` |
| Coverage run | `scripts/coverage.sh` (configures its own `build-cov`) |
| GPU | `cmake -S . -B build -G Ninja -DKATA_HIP=ON -DKATA_HIP_ARCH=<your-gfx>` (needs §6 fix) |

`kata_tests` is `EXCLUDE_FROM_ALL`, so a bare `cmake --build build` does **not** build the test
binary. `README.md` (pre-rewrite) told users to build `bench_gemv kata_tests`; that builds 2 of the
~18 targets and never built the engine.

## 6. Building the GPU backend: two blockers, both verified

**Blocker 1 — the `.hip` TU is not given a HIP compiler.**
`CMakeLists.txt:47-50` sets `LANGUAGE CXX` plus `COMPILE_OPTIONS "-x;hip;--offload-arch=…"`, so the
`--offload-arch` flag reaches the plain host compiler. Verified with GCC as the C++ compiler:

```
c++: error: unrecognized command-line option '--offload-arch=gfx90c'
```

Workaround that got past it: configure with `-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc`
(configure then reports `The CXX compiler identification is Clang 22.0.0`).

**Blocker 2 — the kernel source needs a device that has `dot1` instructions.**
After Blocker 1 is worked around, compiling `src/hip/hip_kernels.hip` for `gfx90c` fails:

```
src/hip/hip_kernels.hip:49:12: error: '__builtin_amdgcn_sdot4' needs target feature dot1-insts
```

`sdot4_dev` (`hip_kernels.hip:45-53`) branches `__gfx1100__|__gfx1101__|__gfx1102__|__gfx1103__` →
`__builtin_amdgcn_sudot4`, `#elif __HIP_DEVICE_COMPILE__` → `__builtin_amdgcn_sdot4`. The fallback
path assumes a `dot1`-capable ISA (RDNA3+ / CDNA); `gfx90c` (Vega) has no `dot1`, and there is no
scalar fallback. `WMMA` tensor-core GEMM is likewise gated to `gfx1100/1101/1102/1103`
(`hip_kernels.hip:3155-3160`).

Practical conclusion for this class of hardware: **build CPU-only (do not pass `-DKATA_HIP=ON`).**
`docs/DOC-REPORT.md` §3 asks whether `gfx90c` support (scalar `sdot4` fallback) is wanted.

Verified working HIP architectures: none on this machine. All published GPU numbers in
`docs/experiments/EXP-0072 … EXP-0088` are `gfx1100` and are marked non-portable in
`docs/performance.md` §5.

## 7. Targets reference

From `CMakeLists.txt` (19 sources in `kata_core` at `:14-34`):

| Target | Source | CMake line | Notes |
|---|---|---|---|
| `kata_core` (library) | 18 files: `backend,config,cpu,device,norm,placement,gguf,gemv,gemm,pool,attn,prefill,model,sampler,quant,shortconv,tokenizer,server` | `:14-34` | engine |
| `kata_hip` (static) | `src/hip/hip_backend.cpp`, `src/hip/hip_kernels.hip` | `:51` | only under `KATA_HIP` |
| `kata_run` | `run/kata_run.cpp` | `:90` | **the engine binary**: generate, PPL-style dumps, server |
| `kata_ppl` | `tools/pata_ppl.cpp` | `:71` | perplexity gate. Filename is a typo (`pata_`), the target is `kata_ppl` |
| `kata_heat` | `tools/kata_heat.cpp` | `:74` | expert-routing skew |
| `kata_place` | `tools/kata_place.cpp` | `:77` | VRAM budget → tok/s curve |
| `peak_bench` | `tools/peak_bench.cpp` | `:95` | **links only `Threads::Threads`**, not `kata_core` |
| `bench_gemv` `bench_attn` `bench_rope` `bench_norm` `bench_real_weights` `bench_k4` `bench_msweep` `bench_gemm` `bench_spec` `bench_batch` `bench_vs_ggml` `bench_qk_layout` | `bench/*.cpp` | `:80-104,171` | 12 CPU benches |
| `kata_tests` | 17 `tests/test_*.cpp` | `:147-157` | `EXCLUDE_FROM_ALL`, registered as CTest `unit` (`:167`) |

Sources present on disk with **no target** (built by hand, if at all):
`bench/bench_spec2.cpp`; the HIP benches `bench/bench_hip_{attn,fused,glue,gemv}.cpp` (a hand-build
line for one of them is a comment at `CMakeLists.txt:113-116`); and 6 files in `bench/hip/*.hip`.

## 8. Benchmarks and HIP benches that are not in the build

`CMakeLists.txt:113-116` documents one hand-build:

```bash
hipcc -O3 bench/bench_hip_gemv.cpp -o build/bench_hip_gemv \
      -I include -L build -lkata_core -lpthread
```

UNTESTED on this machine (GPU build blocked, §6).

## 9. Build troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `'DWORD_PTR' was not declared in this scope` (`src/pool.cpp:67`) | Windows-only type used outside `#ifdef _WIN32`; Linux build broken since `bfc50f9` | §3.1 shim, or move the declaration into the guard (pending owner decision) |
| `unrecognized command-line option '--offload-arch=gfxNNN'` | `.hip` TU compiled by the host C++ compiler (`CMakeLists.txt:47-50`) | `-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc` |
| `'__builtin_amdgcn_sdot4' needs target feature dot1-insts` | target GPU has no `dot1` (e.g. `gfx90c`); no scalar fallback in `sdot4_dev` | do not enable `KATA_HIP` on that GPU |
| `ninja: error: unknown target 'kata_tests'` | target is `EXCLUDE_FROM_ALL` and was not configured with GTest available | install GTest, or let `FetchContent` fetch it (`CMakeLists.txt:134-142`) |
| Test binary dies with `Illegal instruction` on a pre-AVX-512 CPU | unit tests call AVX-512 kernels directly with no ISA gate; see `docs/testing.md` §4 | run with the documented filter |
