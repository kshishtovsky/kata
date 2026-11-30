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
constexpr size_t AUTO_VRAM_HEADROOM_BYTES = 1536ULL * 1024 * 1024;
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

        // Priority 3: fit as many MoE experts as remaining VRAM allows, plus GPU router.
        const size_t total_exp = profile.total_experts();
        if (total_exp > 0 && profile.expert_bytes > 0 && remaining >= profile.expert_bytes) {
            const size_t fit = std::min(total_exp, remaining / profile.expert_bytes);
            r.experts = Device::Gpu;
            r.experts_on_gpu = fit;
            r.router = Device::Gpu;
            plan.experts_on_gpu_count = fit;
            plan.experts_vram_bytes = fit * profile.expert_bytes;
            if (fit < total_exp && r.expert_bitmap.empty() && r.expert_heatmap.size() == total_exp) {
                std::vector<size_t> order(total_exp);
                for (size_t i = 0; i < total_exp; ++i) order[i] = i;
                std::partial_sort(order.begin(), order.begin() + fit, order.end(),
                                  [&](size_t a, size_t b) { return r.expert_heatmap[a] > r.expert_heatmap[b]; });
                r.expert_bitmap.assign(total_exp, 0);
                for (size_t i = 0; i < fit; ++i) r.expert_bitmap[order[i]] = 1;
            }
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
        plan.experts_vram_bytes = plan.experts_on_gpu_count * profile.expert_bytes;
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
