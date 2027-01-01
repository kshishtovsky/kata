# kata

LLM inference engine for weak and memory-limited hardware. C++20, no external
runtime dependencies.

## Status

Hybrid CPU/HIP (RDNA3 `gfx1100`) inference for `lfm2moe` (attention + shortconv),
`qwen35` (Gated DeltaNet + periodic Gated Full Attention), and `qwen4exp` (4-stream
Hyper-Connections, PLE, GDN, 256-expert MoE), with heatmap-based
hybrid placement (per-stage CPU vs VRAM residency), BPE tokenizer loaded from the
GGUF, an OpenAI-compatible HTTP/SSE server, and optional rocBLAS/hipBLASLt loaded
at runtime (`KATA_USE_ROCBLAS` / `KATA_USE_HIPBLASLT`).

## Build

Windows/ROCm committed trees use **MinGW Makefiles**:

    cmake -S . -B build -G "MinGW Makefiles"          # CPU: KATA_HIP=OFF
    cmake --build build --target kata_tests kata_run bench_gemv
    ./build/kata_tests

HIP tree: `cmake -S . -B build-hip -G "MinGW Makefiles" -DKATA_HIP=ON -DKATA_HIP_ARCH=gfx1100`.

HIP runtime lookup: `hip_backend.cpp` resolves `amdhip64_7.dll`, `rocblas.dll` and
`hipblaslt.dll` via env override -> bare DLL name -> `$ROCM_PATH`/`$HIP_PATH` -> the
executable's own directory. On this machine the HIP binaries only start from
`C:\Program Files\AMD\ROCm\6.4\bin\`; launched from `build-hip\` the runtime reports
`mem e=1 free=0.00GB` and no device is found. Copy `kata_run.exe` / `kata_tests.exe`
into that bin directory (or set `ROCM_PATH` / `HIP_PATH`, `KATA_ROCBLAS_PATH`,
`KATA_HIPBLASLT_PATH`) rather than editing the loader.

## Run

    ./build/kata_run <model.gguf> <tok,tok,...> [--n-ctx N] [--gen N]
    ./build/kata_run <model.gguf> --serve [--host 127.0.0.1] [--port 8080]   # HTTP/SSE

Measured numbers are only comparable under the protocol in
docs/experiments/EXP-0106.md: idle machine, `--vram-mb 19000`, `--temp 0`, `--gen 64`,
discard the first 8 tokens (cold expert pages), median of 7, stage times recorded.
Background desktop load moves `moe_cpu` from 3.5 to 22 ms/token, i.e. it halves the
reported decode rate without any code change.

## Layout

    include/kata/   public headers: types, quant, cpu, backend, device, placement, model
    src/            implementation (src/hip/ = RDNA3 kernels)
    bench/          benchmark harnesses
    tests/          gtest suites
    docs/           experiment log, research, architecture

## Rules

Every change: one task, built, tested, measured, documented. See
docs/experiments/EXPERIMENT_LOG.md.
