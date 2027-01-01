#include <gtest/gtest.h>

#include <stdexcept>

#include "kata/placement.h"

namespace {

// LFM2.5-24B-A2B-shaped profile (EXP-0078): ~674 MiB fixed, ~5.84 MiB per expert,
// 38 MoE layers x 64 experts = 2432 experts total.
kata::ModelMemoryProfile lfm_profile(size_t n_ctx = 4096) {
    kata::ModelMemoryProfile p;
    p.fixed_bytes = 674ULL * 1024 * 1024;
    p.kv_bytes_per_token = 40ULL * 1024;   // ~160 MiB at 4k
    p.n_ctx = n_ctx;
    p.n_moe_layers = 38;
    p.n_experts_per_layer = 64;
    p.expert_bytes = 6000000ULL;           // ~5.72 MiB
    return p;
}

kata::DeviceCaps gpu_with_vram(size_t mib) {
    kata::DeviceCaps c;
    c.available = true;
    c.name = "AMD Radeon Test GPU";
    c.total_vram_bytes = mib * 1024ULL * 1024ULL;
    c.free_vram_bytes = mib * 1024ULL * 1024ULL;
    return c;
}

TEST(Placement, CpuOnlyDefaultsNeedNoGpu) {
    const kata::ModelMemoryProfile p = lfm_profile();
    const kata::DeviceCaps no_gpu;
    const kata::Placement req;
    const kata::PlacementPlan plan = kata::resolve_placement(req, p, no_gpu);
    EXPECT_FALSE(plan.uses_gpu());
    EXPECT_EQ(plan.vram_required_bytes, 0u);
    EXPECT_EQ(plan.describe(), "placement=cpu-only");
}

TEST(Placement, AutoPlaceFallsBackToCpuWhenNoGpuAvailable) {
    const kata::ModelMemoryProfile p = lfm_profile();
    const kata::DeviceCaps no_gpu;
    kata::Placement req;
    req.auto_place = true;
    const kata::PlacementPlan plan = kata::resolve_placement(req, p, no_gpu);
    EXPECT_FALSE(plan.uses_gpu());
    EXPECT_EQ(plan.resolved.fixed, kata::Device::Cpu);
    EXPECT_EQ(plan.resolved.kv, kata::Device::Cpu);
    EXPECT_EQ(plan.resolved.experts, kata::Device::Cpu);
}

TEST(Placement, AutoPlaceFitsFixedKvAndExpertsInsideBudget) {
    const kata::ModelMemoryProfile p = lfm_profile(4096);
    const kata::DeviceCaps gpu = gpu_with_vram(8192);
    kata::Placement req;
    req.auto_place = true;
    req.vram_budget_bytes = 2048ULL * 1024 * 1024;   // 2 GiB consumer budget

    const kata::PlacementPlan plan = kata::resolve_placement(req, p, gpu);
    EXPECT_TRUE(plan.uses_gpu());
    EXPECT_EQ(plan.resolved.fixed, kata::Device::Gpu);
    EXPECT_EQ(plan.resolved.kv, kata::Device::Gpu);
    EXPECT_EQ(plan.resolved.experts, kata::Device::Gpu);
    EXPECT_EQ(plan.resolved.router, kata::Device::Gpu);
    EXPECT_GT(plan.experts_on_gpu_count, 100u);
    EXPECT_LE(plan.vram_required_bytes, req.vram_budget_bytes);
}

TEST(Placement, ExplicitFixedAndKvWithoutExperts) {
    const kata::ModelMemoryProfile p = lfm_profile(2048);
    const kata::DeviceCaps gpu = gpu_with_vram(4096);
    kata::Placement req;
    req.fixed = kata::Device::Gpu;
    req.kv = kata::Device::Gpu;

    const kata::PlacementPlan plan = kata::resolve_placement(req, p, gpu);
    EXPECT_EQ(plan.fixed_vram_bytes, p.fixed_bytes);
    EXPECT_EQ(plan.kv_vram_bytes, p.kv_bytes());
    EXPECT_EQ(plan.experts_vram_bytes, 0u);
    EXPECT_EQ(plan.vram_required_bytes, p.fixed_bytes + p.kv_bytes());
}

TEST(Placement, ExplicitExpertPercentageAndBitmap) {
    const kata::ModelMemoryProfile p = lfm_profile(1024);
    const kata::DeviceCaps gpu = gpu_with_vram(16384);

    kata::Placement pct_req;
    pct_req.experts = kata::Device::Gpu;
    pct_req.gpu_experts_pct = 25.0;
    const kata::PlacementPlan pct_plan = kata::resolve_placement(pct_req, p, gpu);
    EXPECT_EQ(pct_plan.experts_on_gpu_count, p.total_experts() / 4);

    kata::Placement bmp_req;
    bmp_req.experts = kata::Device::Gpu;
    bmp_req.expert_bitmap.assign(p.total_experts(), 0);
    bmp_req.expert_bitmap[0] = 1;
    bmp_req.expert_bitmap[10] = 1;
    const kata::PlacementPlan bmp_plan = kata::resolve_placement(bmp_req, p, gpu);
    EXPECT_EQ(bmp_plan.experts_on_gpu_count, 2u);
    EXPECT_EQ(bmp_plan.experts_vram_bytes, 2u * p.expert_bytes);
}

TEST(Placement, RejectsImpossiblePlacementsLoudly) {
    const kata::ModelMemoryProfile p = lfm_profile(4096);
    const kata::DeviceCaps no_gpu;
    const kata::DeviceCaps small_gpu = gpu_with_vram(512);

    // Requesting GPU when none exists must throw.
    kata::Placement no_dev;
    no_dev.fixed = kata::Device::Gpu;
    EXPECT_THROW((void)kata::resolve_placement(no_dev, p, no_gpu), std::runtime_error);

    // Exceeding free VRAM must throw.
    kata::Placement oom;
    oom.fixed = kata::Device::Gpu;
    EXPECT_THROW((void)kata::resolve_placement(oom, p, small_gpu), std::runtime_error);

    // GPU router without GPU experts must throw (EXP-0088).
    kata::Placement bad_router;
    bad_router.router = kata::Device::Gpu;
    EXPECT_THROW((void)kata::resolve_placement(bad_router, p, gpu_with_vram(4096)), std::runtime_error);

    // Bad bitmap length must throw.
    kata::Placement bad_bmp;
    bad_bmp.experts = kata::Device::Gpu;
    bad_bmp.expert_bitmap = {1, 0, 1};
    EXPECT_THROW((void)kata::resolve_placement(bad_bmp, p, gpu_with_vram(16384)), std::runtime_error);
}

TEST(Placement, MalformedExpertBitmapWithMixedSizesThrowsBeforeIndexing) {
    // Regression: explicit placement used to index r.expert_bitmap[e] for all
    // total_exp experts before validate_placement threw on a short bitmap,
    // causing an intermittent OOB read (SEH 0xc0000005 in full-suite runs).
    kata::ModelMemoryProfile p = lfm_profile(1024);
    p.expert_bytes_by_index.assign(p.total_experts(), 0);
    for (size_t i = 0; i < p.total_experts(); ++i)
        p.expert_bytes_by_index[i] = 100 + (i % 7) * 10;
    kata::Placement req;
    req.experts = kata::Device::Gpu;
    req.expert_bitmap = {1, 0, 1};
    EXPECT_THROW((void)kata::resolve_placement(req, p, gpu_with_vram(16384)),
                 std::runtime_error);
    // auto_place also loads the heatmap/bitmap before validation; it must reject
    // the malformed length up front too.
    req.auto_place = true;
    req.vram_budget_bytes = 2048ULL * 1024 * 1024;
    EXPECT_THROW((void)kata::resolve_placement(req, p, gpu_with_vram(8192)),
                 std::runtime_error);
    // experts_on_gpu > total_experts used to fill past the newly allocated
    // bitmap before validate_placement rejected it; must throw before the fill.
    kata::Placement over;
    over.experts = kata::Device::Gpu;
    over.experts_on_gpu = p.total_experts() + 1;
    EXPECT_THROW((void)kata::resolve_placement(over, p, gpu_with_vram(16384)),
                 std::runtime_error);
}

TEST(Placement, MixedQuantLayersUseExactBytesAndWholeLayers) {
    // Qwen4 tail: blk.32..39 are 562 MiB while earlier layers are 448 MiB.
    // A 450 MiB remainder must not split one heavy layer into 204/256 experts.
    kata::ModelMemoryProfile p;
    p.n_moe_layers = 3;
    p.n_experts_per_layer = 4;
    p.expert_bytes = 100;
    p.expert_bytes_by_index = {100, 100, 100, 100,
                               100, 100, 100, 100,
                               140, 140, 140, 140};
    kata::Placement req;
    req.auto_place = true;
    req.vram_budget_bytes = 450;
    const kata::DeviceCaps caps = gpu_with_vram(1);
    const kata::PlacementPlan plan = kata::resolve_placement(req, p, caps);
    EXPECT_EQ(plan.experts_on_gpu_count, 4u);
    EXPECT_EQ(plan.experts_vram_bytes, 400u);
    EXPECT_EQ(plan.vram_required_bytes, 400u);
    for (size_t e = 0; e < 4; ++e) EXPECT_EQ(plan.resolved.expert_bitmap[e], 1);
    for (size_t e = 4; e < p.total_experts(); ++e) EXPECT_EQ(plan.resolved.expert_bitmap[e], 0);

    req.vram_budget_bytes = 560;
    const kata::PlacementPlan tail = kata::resolve_placement(req, p, caps);
    EXPECT_EQ(tail.experts_on_gpu_count, 4u);
    EXPECT_EQ(tail.experts_vram_bytes, 400u);
    EXPECT_EQ(tail.resolved.expert_bitmap[0], 1);
    EXPECT_EQ(tail.resolved.expert_bitmap[8], 0);
}

TEST(Placement, AutoPlaceLongContextWindows64k128k256k) {
    // 7900 XT-like 20464 MiB VRAM with 1536 MiB WDDM headroom + ~128 MiB scratch.
    const kata::DeviceCaps gpu = gpu_with_vram(20000);
    for (size_t ctx : {65536ULL, 131072ULL, 262144ULL}) {
        kata::ModelMemoryProfile p = lfm_profile(ctx);
        p.kv_bytes_per_token = 8ULL * 2 * 512 * sizeof(float); // 32 KiB/tok
        p.scratch_bytes = 128ULL * 1024 * 1024;
        kata::Placement req;
        req.auto_place = true;
        const kata::PlacementPlan plan = kata::resolve_placement(req, p, gpu);
        EXPECT_EQ(plan.resolved.fixed, kata::Device::Gpu);
        EXPECT_EQ(plan.resolved.kv, kata::Device::Gpu);
        EXPECT_EQ(plan.resolved.experts, kata::Device::Gpu);
        EXPECT_GT(plan.experts_on_gpu_count, 0u);
        EXPECT_LE(plan.vram_required_bytes, gpu.free_vram_bytes);
    }
}

} // namespace
