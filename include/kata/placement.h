#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kata {

enum class Device { Cpu, Gpu };
enum class KvDtype { Fp32, Fp16, Int8, Int4 };

/// Hardware capabilities of the selected GPU device (0 / unavailable on CPU-only builds).
struct DeviceCaps {
    bool available = false;
    std::string name;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
};

/// Exact byte footprint of a loaded model, derived from GGUF tensor dimensions.
struct ModelMemoryProfile {
    /// Norms, attention projections, shortconv, dense FFN, token_embd / lm_head.
    size_t fixed_bytes = 0;
    /// KV cache bytes per context position across all attention layers.
    size_t kv_bytes_per_token = 0;
    size_t n_ctx = 0;
    size_t n_moe_layers = 0;
    size_t n_experts_per_layer = 0;
    /// Size of one (gate + up + down) expert slab.
    size_t expert_bytes = 0;
    /// Exact per-expert sizes when mixed quantisations make layers unequal.
    /// Empty means uniform expert_bytes for every (layer, expert).
    std::vector<size_t> expert_bytes_by_index;
    /// Runtime GPU scratch buffers (conv state, decode/prefill activations, MoE scratch).
    size_t scratch_bytes = 0;

    [[nodiscard]] size_t kv_bytes() const { return kv_bytes_per_token * n_ctx; }
    [[nodiscard]] size_t total_experts() const { return n_moe_layers * n_experts_per_layer; }
    [[nodiscard]] size_t all_experts_bytes() const { return total_experts() * expert_bytes; }
};

/// User-requested or auto-derived placement across CPU and GPU (ADR 0002).
struct Placement {
    Device fixed = Device::Cpu;
    Device kv = Device::Cpu;
    Device experts = Device::Cpu;
    /// Total experts resident on GPU when `experts == Device::Gpu` (0 = all).
    size_t experts_on_gpu = 0;
    /// Optional proportion [0.0, 100.0] of experts on GPU when `experts_on_gpu == 0`.
    double gpu_experts_pct = 0.0;
    /// Optional explicit [n_moe_layers * n_experts_per_layer] bitmap (1 = GPU, 0 = CPU).
    std::vector<uint8_t> expert_bitmap;
    /// Optional routing counts [n_moe_layers * n_experts_per_layer] to populate `expert_bitmap`
    /// with the hottest experts that fit in VRAM when `expert_bitmap` is empty.
    std::vector<uint64_t> expert_heatmap;
    /// Where the MoE router runs. Only meaningful on GPU when experts are on GPU (EXP-0088).
    Device router = Device::Cpu;
    /// When true, automatically fill VRAM up to `vram_budget_bytes` (or free VRAM if 0).
    bool auto_place = false;
    /// Optional VRAM cap in bytes (used with `auto_place` or as an explicit ceiling).
    size_t vram_budget_bytes = 0;
};

/// Resolved placement with exact per-component VRAM accounting.
struct PlacementPlan {
    Placement resolved;
    size_t fixed_vram_bytes = 0;
    size_t kv_vram_bytes = 0;
    size_t experts_vram_bytes = 0;
    size_t scratch_vram_bytes = 0;
    size_t experts_on_gpu_count = 0;
    size_t vram_required_bytes = 0;

    [[nodiscard]] bool uses_gpu() const {
        return resolved.fixed == Device::Gpu || resolved.kv == Device::Gpu ||
               resolved.experts == Device::Gpu || resolved.router == Device::Gpu;
    }

    [[nodiscard]] std::string describe() const;
};

/// Resolves an explicit or auto-budget Placement against the model profile and device caps,
/// then validates it loudly (throws std::runtime_error on impossible placements).
[[nodiscard]] PlacementPlan resolve_placement(const Placement & requested,
                                              const ModelMemoryProfile & profile,
                                              const DeviceCaps & caps);

/// Validates an already-resolved PlacementPlan against model profile and device caps.
void validate_placement(const PlacementPlan & plan,
                      const ModelMemoryProfile & profile,
                      const DeviceCaps & caps);

} // namespace kata
