#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "kata/backend.h"
#include "kata/gemv.h"
#include "kata/quant.h"

namespace {

TEST(DeviceBuffer, AllocUploadDownloadZeroAndMove) {
    const kata::Backend & b = kata::cpu_backend();
    kata::DeviceBuffer buf = b.alloc_buffer(16);
    EXPECT_TRUE(buf.valid());
    EXPECT_EQ(buf.bytes(), 16u);
    EXPECT_EQ(buf.device(), kata::Device::Cpu);

    const uint32_t src[4] = {10, 20, 30, 40};
    buf.upload(src, sizeof(src));

    uint32_t dst[4] = {};
    buf.download(dst, sizeof(dst));
    for (int i = 0; i < 4; ++i) EXPECT_EQ(dst[i], src[i]);

    buf.zero();
    buf.download(dst, sizeof(dst));
    for (int i = 0; i < 4; ++i) EXPECT_EQ(dst[i], 0u);

    kata::DeviceBuffer moved = std::move(buf);
    EXPECT_FALSE(buf.valid());
    EXPECT_TRUE(moved.valid());
    EXPECT_EQ(moved.bytes(), 16u);

    EXPECT_THROW(moved.upload(src, 32), std::out_of_range);
    EXPECT_THROW(moved.download(dst, 32), std::out_of_range);
    EXPECT_THROW(buf.zero(), std::runtime_error);
}

TEST(Backend, CpuBackendSiluMulAndVecAdd) {
    const kata::Backend & b = kata::cpu_backend();
    EXPECT_STREQ(b.name(), "cpu");
    EXPECT_EQ(b.device_kind(), kata::Device::Cpu);
    EXPECT_TRUE(b.available());
    EXPECT_FALSE(b.device_caps().available);

    const float gate[4] = {-2.0f, 0.0f, 1.0f, 3.0f};
    const float up[4] = {1.5f, 2.0f, -0.5f, 4.0f};
    float out[4] = {};
    b.silu_mul({gate, up, out, 4});
    for (int i = 0; i < 4; ++i) {
        const float want = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        EXPECT_NEAR(out[i], want, 1e-6f);
    }

    float dst[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    b.vec_add({dst, up, 4});
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(dst[i], float(i + 1) + up[i], 1e-6f);
    }
}

TEST(Backend, CpuGemvPtrsMatchesSingleCalls) {
    const kata::Backend & b = kata::cpu_backend();
    const size_t rows = 8, cols = kata::QK_K;
    std::vector<kata::block_q4_K> w0(rows), w1(rows);
    std::vector<kata::block_q8_K> x0(1), x1(1);
    std::memset(w0.data(), 0x11, rows * sizeof(kata::block_q4_K));
    std::memset(w1.data(), 0x22, rows * sizeof(kata::block_q4_K));
    std::memset(x0.data(), 0x03, sizeof(kata::block_q8_K));
    std::memset(x1.data(), 0x05, sizeof(kata::block_q8_K));

    std::vector<float> want0(rows), want1(rows), got0(rows), got1(rows);
    b.gemv_q4_K_q8_K({rows, cols, want0.data(), w0.data(), x0.data()});
    b.gemv_q4_K_q8_K({rows, cols, want1.data(), w1.data(), x1.data()});

    float * outs[2] = {got0.data(), got1.data()};
    const void * ws[2] = {w0.data(), w1.data()};
    const void * xs[2] = {x0.data(), x1.data()};
    b.gemv_q4_K_q8_K_ptrs({2, rows, cols, outs, ws, xs});

    for (size_t r = 0; r < rows; ++r) {
        EXPECT_FLOAT_EQ(got0[r], want0[r]);
        EXPECT_FLOAT_EQ(got1[r], want1[r]);
    }
}

TEST(Backend, GpuBackendPointerIsConsistentWithBuild) {
    const kata::Backend * gpu = kata::gpu_backend();
#ifndef KATA_HAS_HIP
    EXPECT_EQ(gpu, nullptr);
#else
    if (gpu) {
        EXPECT_EQ(gpu->device_kind(), kata::Device::Gpu);
        EXPECT_TRUE(gpu->available());
        const kata::DeviceCaps caps = gpu->device_caps();
        EXPECT_TRUE(caps.available);
        EXPECT_GT(caps.total_vram_bytes, 0u);
        EXPECT_GT(caps.free_vram_bytes, 0u);

        kata::DeviceBuffer dbuf = gpu->alloc_buffer(16);
        EXPECT_TRUE(dbuf.valid());
        EXPECT_EQ(dbuf.device(), kata::Device::Gpu);
        const uint32_t src[4] = {11, 22, 33, 44};
        dbuf.upload(src, sizeof(src));
        uint32_t dst[4] = {};
        dbuf.download(dst, sizeof(dst));
        for (int i = 0; i < 4; ++i) EXPECT_EQ(dst[i], src[i]);
    }
#endif
}

} // namespace
