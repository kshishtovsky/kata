#include "kata/placement.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace kata {
namespace {

// Reserve headroom when auto-sizing against free VRAM so driver allocations,
// scratch buffers, and Windows WDDM desktop reservations do not trigger eviction.
#ifdef _WIN32
constexpr size_t AUTO_VRAM_HEADROOM_BYTES = 2048ULL * 1024 * 1024;
#else
constexpr size_t AUTO_VRAM_HEADROOM_BYTES = 128ULL * 1024 * 1024;
#endif

size_t count_bitmap_gpu(const std::vector<uint8_t> & bitmap) {
    size_t n = 0;
    for (uint8_t b : bitmap) {
        if (b != 0) ++n;
    }
    return n;
}

std::string format_mib(size_t bytes) {
    std::ostringstream oss;
    oss.precision(1);
    oss << std::fixed << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

size_t expert_size(const ModelMemoryProfile & profile, size_t index) {
    return profile.expert_bytes_by_index.empty() ? profile.expert_bytes
                                                 : profile.expert_bytes_by_index[index];
}

} // namespace

std::string PlacementPlan::describe() const {
    if (!uses_gpu()) return "placement=cpu-only";
    std::ostringstream oss;
    oss << "placement=hybrid"
        << " fixed=" << (resolved.fixed == Device::Gpu ? "gpu" : "cpu")
        << " kv=" << (resolved.kv == Device::Gpu ? "gpu" : "cpu")
        << " experts=" << (resolved.experts == Device::Gpu ? "gpu" : "cpu");
    if (resolved.experts == Device::Gpu) {
        oss << "(" << experts_on_gpu_count << ")";
    }
    oss << " router=" << (resolved.router == Device::Gpu ? "gpu" : "cpu")
        << " vram=" << format_mib(vram_required_bytes);
    return oss.str();
}

void validate_placement(const PlacementPlan & plan,
                        const ModelMemoryProfile & profile,
                        const DeviceCaps & caps) {
    const Placement & r = plan.resolved;
    if (plan.uses_gpu() && !caps.available) {
        throw std::runtime_error("kata placement: GPU placement requested, but no GPU device is available");
    }

    if (!r.expert_bitmap.empty() && r.expert_bitmap.size() != profile.total_experts()) {
        throw std::runtime_error(
            "kata placement: expert_bitmap size (" + std::to_string(r.expert_bitmap.size()) +
            ") does not match model total experts (" + std::to_string(profile.total_experts()) + ")");
    }

    if (r.experts == Device::Gpu && plan.experts_on_gpu_count > profile.total_experts()) {
        throw std::runtime_error(
            "kata placement: experts_on_gpu (" + std::to_string(plan.experts_on_gpu_count) +
            ") exceeds model total experts (" + std::to_string(profile.total_experts()) + ")");
    }

    if (!profile.expert_bytes_by_index.empty() &&
        profile.expert_bytes_by_index.size() != profile.total_experts()) {
        throw std::runtime_error(
            "kata placement: expert_bytes_by_index size (" +
            std::to_string(profile.expert_bytes_by_index.size()) + ") does not match model total experts (" +
            std::to_string(profile.total_experts()) + ")");
    }

    if (r.gpu_experts_pct < 0.0 || r.gpu_experts_pct > 100.0) {
        throw std::runtime_error("kata placement: gpu_experts_pct must be in [0, 100]");
    }

    if (r.router == Device::Gpu && r.experts != Device::Gpu) {
        throw std::runtime_error(
            "kata placement: GPU router requires experts on GPU (EXP-0088)");
    }

    if (r.vram_budget_bytes > 0 && plan.vram_required_bytes > r.vram_budget_bytes) {
        throw std::runtime_error(
            "kata placement: required VRAM (" + format_mib(plan.vram_required_bytes) +
            ") exceeds configured vram_budget_bytes (" + format_mib(r.vram_budget_bytes) + ")");
    }

    if (plan.uses_gpu() && plan.vram_required_bytes > caps.free_vram_bytes) {
        throw std::runtime_error(
            "kata placement: required VRAM (" + format_mib(plan.vram_required_bytes) +
            ") exceeds available device VRAM (" + format_mib(caps.free_vram_bytes) + ")");
    }
}

PlacementPlan resolve_placement(const Placement & requested,
                                const ModelMemoryProfile & profile,
                                const DeviceCaps & caps) {
    PlacementPlan plan;
    plan.resolved = requested;
    Placement & r = plan.resolved;

    // Reject malformed bitmaps before any auto or explicit branch indexes
    // them (short bitmaps used to cause OOB reads/writes in both paths).
    if (!r.expert_bitmap.empty() && r.expert_bitmap.size() != profile.total_experts()) {
        throw std::runtime_error(
            "kata placement: expert_bitmap size (" +
            std::to_string(r.expert_bitmap.size()) +
            ") does not match model total experts (" +
            std::to_string(profile.total_experts()) + ")");
    }

    if (r.auto_place) {
        if (!caps.available) {
            // Auto-placement on a CPU-only machine stays cleanly on CPU.
            r.fixed = Device::Cpu;
            r.kv = Device::Cpu;
            r.experts = Device::Cpu;
            r.router = Device::Cpu;
            r.experts_on_gpu = 0;
            r.expert_bitmap.clear();
            return plan;
        }

        size_t budget = r.vram_budget_bytes;
        if (budget == 0) {
            budget = caps.free_vram_bytes > AUTO_VRAM_HEADROOM_BYTES
                         ? caps.free_vram_bytes - AUTO_VRAM_HEADROOM_BYTES
                         : 0;
        } else {
            budget = std::min(budget, caps.free_vram_bytes);
        }

        size_t remaining = budget;
        if (profile.scratch_bytes > 0 && remaining > profile.scratch_bytes) {
            plan.scratch_vram_bytes = profile.scratch_bytes;
            remaining -= profile.scratch_bytes;
        } else if (profile.scratch_bytes > 0) {
            plan.scratch_vram_bytes = 0;
        }

        // Priority 1 (EXP-0078): fixed weights (~674 MB on LFM2.5 -> ~2.5x).
        if (profile.fixed_bytes > 0 && remaining >= profile.fixed_bytes) {
            r.fixed = Device::Gpu;
            plan.fixed_vram_bytes = profile.fixed_bytes;
            remaining -= profile.fixed_bytes;
        } else {
            r.fixed = Device::Cpu;
        }

        // Priority 2: KV cache for the configured context length.
        const size_t kv_bytes = profile.kv_bytes();
        if (kv_bytes > 0 && remaining >= kv_bytes) {
            r.kv = Device::Gpu;
            plan.kv_vram_bytes = kv_bytes;
            remaining -= kv_bytes;
        } else {
            r.kv = Device::Cpu;
        }

        // Priority 3: fit experts by exact bytes. Qwen4's last layers use heavier
        // Q5_K/Q6_K slabs; average expert_bytes underestimated them and selected a
        // partial last layer even though a whole cheaper layer fit instead.
        const size_t total_exp = profile.total_experts();
        if (total_exp > 0 && profile.expert_bytes > 0 && remaining >= expert_size(profile, 0)) {
            if (r.expert_bitmap.empty()) r.expert_bitmap.assign(total_exp, 0);
            if (r.expert_heatmap.size() == total_exp) {
                std::vector<size_t> order(total_exp);
                for (size_t i = 0; i < total_exp; ++i) order[i] = i;
                std::sort(order.begin(), order.end(),
                          [&](size_t a, size_t b) { return r.expert_heatmap[a] > r.expert_heatmap[b]; });
                for (size_t e : order) {
                    const size_t bytes = expert_size(profile, e);
                    if (bytes > remaining) continue;
                    r.expert_bitmap[e] = 1;
                    ++plan.experts_on_gpu_count;
                    plan.experts_vram_bytes += bytes;
                    remaining -= bytes;
                }
            } else if (!profile.expert_bytes_by_index.empty()) {
                // Keep whole layers contiguous: hybrid execution is much cheaper when
                // a layer is entirely GPU or entirely CPU, not split expert-by-expert.
                for (size_t il = 0; il < profile.n_moe_layers; ++il) {
                    size_t layer_bytes = 0;
                    for (size_t e = 0; e < profile.n_experts_per_layer; ++e)
                        layer_bytes += expert_size(profile, il * profile.n_experts_per_layer + e);
                    if (layer_bytes > remaining) continue;
                    for (size_t e = 0; e < profile.n_experts_per_layer; ++e)
                        r.expert_bitmap[il * profile.n_experts_per_layer + e] = 1;
                    plan.experts_on_gpu_count += profile.n_experts_per_layer;
                    plan.experts_vram_bytes += layer_bytes;
                    remaining -= layer_bytes;
                }
                // Spend a non-layer-sized remainder on prefix experts, exact bytes.
                for (size_t e = 0; e < total_exp && !r.expert_bitmap[e]; ++e) {
                    const size_t bytes = expert_size(profile, e);
                    if (bytes > remaining) continue;
                    r.expert_bitmap[e] = 1;
                    ++plan.experts_on_gpu_count;
                    plan.experts_vram_bytes += bytes;
                    remaining -= bytes;
                }
            } else {
                const size_t fit = std::min(total_exp, remaining / profile.expert_bytes);
                for (size_t e = 0; e < fit; ++e) r.expert_bitmap[e] = 1;
                plan.experts_on_gpu_count = fit;
                plan.experts_vram_bytes = fit * profile.expert_bytes;
                remaining -= plan.experts_vram_bytes;
            }
            r.experts = Device::Gpu;
            r.experts_on_gpu = plan.experts_on_gpu_count;
            r.router = Device::Gpu;
        } else {
            r.experts = Device::Cpu;
            r.experts_on_gpu = 0;
            r.router = Device::Cpu;
        }

        plan.vram_required_bytes =
            plan.fixed_vram_bytes + plan.kv_vram_bytes + plan.experts_vram_bytes + plan.scratch_vram_bytes;
        validate_placement(plan, profile, caps);
        return plan;
    }

    // Explicit placement mode.
    if (r.fixed == Device::Gpu) {
        plan.fixed_vram_bytes = profile.fixed_bytes;
    }
    if (r.kv == Device::Gpu) {
        plan.kv_vram_bytes = profile.kv_bytes();
    }
    if (r.experts == Device::Gpu) {
        const size_t total_exp = profile.total_experts();
        if (r.experts_on_gpu > total_exp) {
            throw std::runtime_error(
                "kata placement: experts_on_gpu (" +
                std::to_string(r.experts_on_gpu) +
                ") exceeds model total experts (" +
                std::to_string(total_exp) + ")");
        }
        if (!r.expert_bitmap.empty()) {
            plan.experts_on_gpu_count = count_bitmap_gpu(r.expert_bitmap);
        } else if (r.experts_on_gpu > 0) {
            plan.experts_on_gpu_count = r.experts_on_gpu;
        } else if (r.gpu_experts_pct > 0.0 && r.gpu_experts_pct <= 100.0) {
            plan.experts_on_gpu_count = static_cast<size_t>(
                std::floor(static_cast<double>(total_exp) * (r.gpu_experts_pct / 100.0)));
        } else {
            plan.experts_on_gpu_count = total_exp;
        }
        if (plan.experts_on_gpu_count > 0 && plan.experts_on_gpu_count < total_exp &&
            r.expert_bitmap.empty() && r.expert_heatmap.size() == total_exp) {
            std::vector<size_t> order(total_exp);
            for (size_t i = 0; i < total_exp; ++i) order[i] = i;
            std::partial_sort(order.begin(), order.begin() + plan.experts_on_gpu_count, order.end(),
                              [&](size_t a, size_t b) { return r.expert_heatmap[a] > r.expert_heatmap[b]; });
            r.expert_bitmap.assign(total_exp, 0);
            for (size_t i = 0; i < plan.experts_on_gpu_count; ++i) r.expert_bitmap[order[i]] = 1;
        }
        if (r.expert_bitmap.empty()) {
            r.expert_bitmap.assign(total_exp, 0);
            for (size_t e = 0; e < plan.experts_on_gpu_count; ++e) r.expert_bitmap[e] = 1;
        }
        plan.experts_vram_bytes = 0;
        for (size_t e = 0; e < total_exp; ++e) {
            if (r.expert_bitmap[e]) plan.experts_vram_bytes += expert_size(profile, e);
        }
        if (!profile.expert_bytes_by_index.empty())
            plan.experts_on_gpu_count = count_bitmap_gpu(r.expert_bitmap);
    }

    if (plan.uses_gpu() && profile.scratch_bytes > 0) {
        plan.scratch_vram_bytes = profile.scratch_bytes;
    }

    plan.vram_required_bytes =
        plan.fixed_vram_bytes + plan.kv_vram_bytes + plan.experts_vram_bytes + plan.scratch_vram_bytes;
    validate_placement(plan, profile, caps);
    return plan;
}

} // namespace kata
