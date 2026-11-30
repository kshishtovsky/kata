# Hybrid CPU/GPU Backend & Placement Architecture — Design

Date: 2026-11-30
Status: **APPROVED**
Related: [ADR 0002](../adr/0002-placement-and-execution-config.md), EXP-0072..0088

## 1. Goal

Support consumer PCs with an AMD GPU (ROCm/HIP on Windows and Linux) via a unified, maintainable execution architecture that:
1. Handles CPU-only, GPU-only, and hybrid CPU+GPU execution in **one** `Model` pipeline (no duplicated `CpuModel` / `GpuModel` / `HybridModel` forward passes).
2. Allows flexible placement — both **automatic** (from a VRAM budget) and **explicit** (per-component flags/proportions).
3. Keeps `kata_core` cleanly decoupled from HIP so a future **Vulkan** backend can plug into the same `Backend` + `DeviceBuffer` boundary without rewriting `Model` or `PlacementResolver`.

## 2. Four Architectural Layers

### Layer 1: Device Memory & Compute Boundary (`include/kata/device.h`, `include/kata/backend.h`)
- **`DeviceBuffer`** (RAII handle): owns device memory (`void *` / opaque handle, byte size, `DeviceKind`), with `upload(host_ptr, bytes)`, `download(host_ptr, bytes)`, and `zero()`. No HIP types leak into `include/kata/`.
- **`DeviceCaps`**: `bool available`, `std::string name`, `size_t total_vram_bytes`, `size_t free_vram_bytes`.
- **`Backend`**: extended beyond single-tensor CPU ops to stage-level / batched ops required by `EXP-0077`, `EXP-0087`, `EXP-0088`:
  - `rms_norm`, `rope`, `silu_mul`, `vec_add`
  - `gemv_q4_K_q8_K`, `gemv_q6_K_q8_K`, and `gemv_ptrs` (pointer-array batched GEMV)
  - `attn_decode` (and device KV cache management)
  - `shortconv_step`
  - `moe_stage` (device router + top-k + pointer-array gate/up/down + weighted combine)

### Layer 2: Placement & Budget Resolver (`include/kata/placement.h`, `src/placement.cpp`)
Pure C++ module with zero GPU API dependencies (100% unit-testable without a GPU):
- **`Placement`**: `fixed` (`Cpu`/`Gpu`), `kv` (`Cpu`/`Gpu`), `experts` (`Cpu`/`Gpu`), `experts_on_gpu` (count) / `gpu_experts_pct` (proportion), `expert_bitmap`, `router` (`Cpu`/`Gpu`), `vram_budget_bytes` (`0` = explicit, `>0` = auto-fit).
- **`ModelMemoryProfile`**: exact byte sizes computed from model dimensions (`fixed_bytes`, `kv_bytes_per_token`, `expert_bytes`, `n_moe_layers`, `n_experts`).
- **`resolve_placement(Placement, ModelMemoryProfile, DeviceCaps)`**:
  - In `auto` / `--vram-mb N` mode, allocates VRAM in order of measured speed-per-byte (`EXP-0078`):
    1. `fixed` (~674 MB on LFM2.5)
    2. `kv` (for `n_ctx`)
    3. Remaining VRAM -> top `N` hot experts + `router` on GPU.
  - **`validate()`** fails loudly with exact byte requirements vs available VRAM (ADR 0002 rule 2).

### Layer 3: Unified `Model` Execution (`src/model.cpp`)
- `Model::load()` runs `resolve_placement()`, allocates `DeviceBuffer`s for tensors/KV assigned to `Gpu`, and uploads them once.
- `Model::forward()` and `Model::prefill()` remain a **single** control flow dispatching each stage according to the resolved `Placement`:
  - CPU-only: zero overhead, identical to current path.
  - GPU-only: activation enters VRAM once per token, all layers run on one stream without per-layer host sync (`EXP-0088`), logits return to host.
  - Hybrid: only the required boundary transfers happen when a stage transitions between `Cpu` and `Gpu`.

### Layer 4: Cross-Platform Build (`CMakeLists.txt`)
- `option(KATA_HIP "Enable ROCm/HIP GPU backend" OFF)` (cross-platform Windows + Linux).
- When `KATA_HIP=ON`, `find_package(hip CONFIG REQUIRED)` builds `kata_hip` (`src/hip/*.hip`) and links it into `kata_core`.
- When `KATA_HIP=OFF`, `kata_core` builds pure CPU with zero ROCm dependency.

## 3. Implementation Roadmap

1. **Iteration 1**: Verify Windows build + `kata_tests`; implement `Placement`, `DeviceCaps`, `ModelMemoryProfile`, and `PlacementResolver` with full unit tests.
2. **Iteration 2**: Add `DeviceBuffer` & extended `Backend` interface + `KATA_HIP` CMake integration + minimal `HipBackend` (`available()`, `DeviceCaps`, memory ops).
3. **Iteration 3**: Offload `fixed` + `KV` cache to VRAM (`rms_norm`, `rope`, `gemv`, `attn_decode`, `shortconv`) and verify numerical parity vs CPU (`56085 / 17.78026`).
4. **Iteration 4**: Hybrid MoE (`experts` + `router` on GPU via pointer-array launches from `EXP-0087`/`EXP-0088`) + auto VRAM-budget placement.
5. **Iteration 5**: GPU `prefill` + benchmarks across consumer VRAM budgets (2 / 4 / 8 / 16 GB).
