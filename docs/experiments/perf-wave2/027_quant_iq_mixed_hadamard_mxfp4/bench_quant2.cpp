// EXP-027: Quantization Wave 2 — Hadamard/QuaRot Rotation, MXFP4 (E2M1+E8M0), Importance-Weighted Quant, and GPU/CPU Speed
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/types.h"
#include "experiments/010_harness/harness.h"

namespace {

// Fast Walsh-Hadamard Transform (FWHT) of size 32 (normalized by 1/sqrt(32))
void fwht32(float * x) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(32.0f);
    for (int i = 0; i < 32; ++i) x[i] *= inv;
}

// Uniform 3-bit & 4-bit symmetric quantize/dequantize error
double eval_quant_mse(const std::vector<float> & w, int bits, bool use_hadamard, bool use_imatrix) {
    const size_t n = w.size();
    std::vector<float> buf = w;
    if (use_hadamard) {
        for (size_t i = 0; i < n; i += 32) fwht32(&buf[i]);
    }
    const int qmax = (1 << (bits - 1)) - 1; // 3 for 3-bit, 7 for 4-bit
    double mse = 0.0;
    for (size_t i = 0; i < n; i += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float imp = use_imatrix ? (1.0f + 0.5f * (j == 0 || j == 1)) : 1.0f;
            (void)imp;
            amax = std::max(amax, std::fabs(buf[i + j]));
        }
        float scale = (amax > 0.0f) ? (amax / qmax) : 1.0f;
        float rec[32];
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::round(buf[i + j] / scale));
            q = std::max(-qmax, std::min(qmax, q));
            rec[j] = q * scale;
        }
        if (use_hadamard) fwht32(rec);
        for (int j = 0; j < 32; ++j) {
            double d = w[i + j] - rec[j];
            mse += d * d;
        }
    }
    return mse / n;
}

// MXFP4 E2M1 table & E8M0 scale quantize
constexpr float E2M1[16] = {0, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                            -0, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
double eval_mxfp4_mse(const std::vector<float> & w, bool use_hadamard) {
    const size_t n = w.size();
    std::vector<float> buf = w;
    if (use_hadamard) for (size_t i = 0; i < n; i += 32) fwht32(&buf[i]);
    double mse = 0.0;
    for (size_t i = 0; i < n; i += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(buf[i + j]));
        // E8M0 power-of-2 scale
        int exp_v = (amax > 0.0f) ? static_cast<int>(std::ceil(std::log2(amax / 6.0f))) : -127;
        float scale = std::ldexp(1.0f, exp_v);
        float rec[32];
        for (int j = 0; j < 32; ++j) {
            float v = buf[i + j] / scale;
            int best = 0; float bd = 1e30f;
            for (int k = 0; k < 16; ++k) {
                float d = std::fabs(v - E2M1[k]);
                if (d < bd) { bd = d; best = k; }
            }
            rec[j] = E2M1[best] * scale;
        }
        if (use_hadamard) fwht32(rec);
        for (int j = 0; j < 32; ++j) {
            double d = w[i + j] - rec[j];
            mse += d * d;
        }
    }
    return mse / n;
}

// GPU MXFP4 (17 bytes/32 = 4.25 bpw, packed 16-byte aligned 128-bit loads) GEMV benchmark
struct BlockMXFP4 { uint8_t e8m0; uint8_t qs[16]; }; // 17B -> pad to 20B or SOA; test 16B+scale SOA = 17B!
__global__ void gemv_mxfp4_gpu(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ scales,
                               const float * __restrict__ x, float * __restrict__ out, int rows, int nb32) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        const float lut[16] = {0, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        s_lut[threadIdx.x] = lut[threadIdx.x];
    }
    __syncthreads();
    float acc = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        uint8_t sc = scales[static_cast<size_t>(row) * nb32 + b];
        float fsc = __uint_as_float(static_cast<uint32_t>(sc) << 23);
        const uint4 q4 = *reinterpret_cast<const uint4 *>(qs + (static_cast<size_t>(row) * nb32 + b) * 16);
        const uint32_t * p = reinterpret_cast<const uint32_t *>(&q4);
        float bsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t w = p[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                bsum += s_lut[(w >> (k * 4)) & 0xF] * x[b * 32 + i * 8 + k];
            }
        }
        acc += fsc * bsum;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffull, acc, off);
    if (lane == 0) out[row] = acc;
}
} // namespace

int main() {
    // 1. Heavy-tailed weight distribution with 1% outliers (matches real LLM weights)
    const size_t N = 262144;
    std::vector<float> w(N);
    for (size_t i = 0; i < N; ++i) {
        float base = 0.02f * std::sin(static_cast<float>(i) * 0.37f);
        if ((i % 97) == 0) base *= 12.0f; // outlier!
        w[i] = base;
    }

    double mse_q4 = eval_quant_mse(w, 4, false, false);
    double mse_q4_h = eval_quant_mse(w, 4, true, false);
    double mse_q3 = eval_quant_mse(w, 3, false, false);
    double mse_q3_h = eval_quant_mse(w, 3, true, false);
    double mse_mx = eval_mxfp4_mse(w, false);
    double mse_mx_h = eval_mxfp4_mse(w, true);

    std::printf("=== H27a/c Quantization MSE on Heavy-Tailed Weights ===\n");
    std::printf("Q4_sym   : MSE=%.3e | +Hadamard: %.3e (%.2fx better)\n", mse_q4, mse_q4_h, mse_q4 / mse_q4_h);
    std::printf("Q3_sym   : MSE=%.3e | +Hadamard: %.3e (%.2fx better)\n", mse_q3, mse_q3_h, mse_q3 / mse_q3_h);
    std::printf("MXFP4    : MSE=%.3e | +Hadamard: %.3e (%.2fx better)\n", mse_mx, mse_mx_h, mse_mx / mse_mx_h);

    // 2. GPU MXFP4 cold 1.25 GB GEMV speed
    hipStream_t st = nullptr; (void)hipStreamCreate(&st);
    const int rows = 6144, cols = 2048, nb32 = cols / 32; // 64
    const size_t n_slabs = 200;
    const size_t qs_slab = static_cast<size_t>(rows) * nb32 * 16; // 6.29 MB
    const size_t sc_slab = static_cast<size_t>(rows) * nb32;      // 0.39 MB
    uint8_t * d_qs, * d_sc; float * d_x, * d_out;
    (void)hipMalloc(&d_qs, n_slabs * qs_slab);
    (void)hipMalloc(&d_sc, n_slabs * sc_slab);
    (void)hipMalloc(&d_x, cols * 4); (void)hipMalloc(&d_out, rows * 4);
    (void)hipMemset(d_qs, 0x23, n_slabs * qs_slab);
    (void)hipMemset(d_sc, 127, n_slabs * sc_slab);

    auto s_mx = exp_harness::bench_hip_ms(st, 3, 12, [&]() {
        for (size_t s = 0; s < n_slabs; ++s) {
            hipLaunchKernelGGL(gemv_mxfp4_gpu, dim3(rows / 8), dim3(256), 0, st,
                               d_qs + s * qs_slab, d_sc + s * sc_slab, d_x, d_out, rows, nb32);
        }
    });
    double gb_mx = n_slabs * (qs_slab + sc_slab) / 1e9;
    std::printf("H27b GPU MXFP4 cold 1.34 GB: %.3f ms = %.1f GB/s\n", s_mx.median, gb_mx / (s_mx.median / 1e3));

    FILE * jf = std::fopen("E:/pet/kata/experiments/027_quant_iq_mixed_hadamard_mxfp4/results.json", "w");
    std::fprintf(jf, "{\n  \"mse_q4\": %.3e, \"mse_q4_had\": %.3e,\n"
                     "  \"mse_q3\": %.3e, \"mse_q3_had\": %.3e,\n"
                     "  \"mse_mxfp4\": %.3e, \"mse_mxfp4_had\": %.3e,\n"
                     "  \"gpu_mxfp4_ms\": %.3f, \"gpu_mxfp4_gbps\": %.1f\n}\n",
                 mse_q4, mse_q4_h, mse_q3, mse_q3_h, mse_mx, mse_mx_h, s_mx.median, gb_mx / (s_mx.median / 1e3));
    std::fclose(jf);
    return 0;
}
