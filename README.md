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

## Run

    ./build/kata_run <model.gguf> <tok,tok,...> [--n-ctx N] [--gen N]
    ./build/kata_run <model.gguf> --serve [--host 127.0.0.1] [--port 8080]   # HTTP/SSE

## Layout

    include/kata/   public headers: types, quant, cpu, backend, device, placement, model
    src/            implementation (src/hip/ = RDNA3 kernels)
    bench/          benchmark harnesses
    tests/          gtest suites
    docs/           experiment log, research, architecture

## Rules

Every change: one task, built, tested, measured, documented. See
docs/experiments/EXPERIMENT_LOG.md.
