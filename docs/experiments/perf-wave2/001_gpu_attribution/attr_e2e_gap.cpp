// Investigate the 3.86 ms unattributed gap in GPU decode:
// 1) Host-device boundary (embed + H2D x + H2D pos + D2H logits 512KB + argmax)
// 2) 560-node HIP graph launch/barrier tax vs cold 1.6 GB VRAM streaming
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>
#include "src/hip/hip_kernels.h"

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
__global__ void empty_node() {}
} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    const size_t n_embd = 2048, n_vocab = 128000;
    std::vector<float> h_x(n_embd, 1.0f), h_logits(n_vocab, 0.0f);
    void * d_x = nullptr, * d_pos = nullptr, * d_logits = nullptr;
    (void)hipMalloc(&d_x, n_embd * 4);
    (void)hipMalloc(&d_pos, sizeof(size_t));
    (void)hipMalloc(&d_logits, n_vocab * 4);
    (void)hipMemset(d_logits, 0, n_vocab * 4);

    // 1. Host<->Device boundary per token
    double sum_h2d = 0, sum_d2h = 0, sum_argmax = 0;
    const int reps = 30;
    for (int r = 0; r < reps + 5; ++r) {
        size_t pos = r;
        const auto t0 = Clock::now();
        (void)hipMemcpyAsync(d_x, h_x.data(), n_embd * 4, hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(d_pos, &pos, sizeof(size_t), hipMemcpyHostToDevice, st);
        (void)hipStreamSynchronize(st);
        const auto t1 = Clock::now();
        (void)hipMemcpyAsync(h_logits.data(), d_logits, n_vocab * 4, hipMemcpyDeviceToHost, st);
        (void)hipStreamSynchronize(st);
        const auto t2 = Clock::now();
        volatile size_t best = 0;
        for (size_t i = 1; i < n_vocab; ++i) {
            if (h_logits[i] > h_logits[best]) best = i;
        }
        const auto t3 = Clock::now();
        if (r >= 5) {
            sum_h2d += std::chrono::duration<double, std::milli>(t1 - t0).count();
            sum_d2h += std::chrono::duration<double, std::milli>(t2 - t1).count();
            sum_argmax += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
    }
    std::printf("H2D (x 8KB + pos 8B + sync) : %.3f ms\n", sum_h2d / reps);
    std::printf("D2H (logits 512KB + sync)   : %.3f ms\n", sum_d2h / reps);
    std::printf("CPU argmax (128k floats)    : %.3f ms\n", sum_argmax / reps);

    // 2. 560-node empty HIP graph vs 1-node empty HIP graph
    auto bench_graph = [&](int n_nodes) {
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
        for (int i = 0; i < n_nodes; ++i) {
            hipLaunchKernelGGL(empty_node, dim3(1), dim3(32), 0, st);
        }
        (void)hipStreamEndCapture(st, &g);
        (void)hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        for (int i = 0; i < 5; ++i) {
            (void)hipGraphLaunch(ge, st);
            (void)hipStreamSynchronize(st);
        }
        double tot = 0;
        for (int i = 0; i < 20; ++i) {
            const auto t0 = Clock::now();
            (void)hipGraphLaunch(ge, st);
            (void)hipStreamSynchronize(st);
            tot += ms_since(t0);
        }
        (void)hipGraphExecDestroy(ge);
        (void)hipGraphDestroy(g);
        return tot / 20.0;
    };
    double g1 = bench_graph(1);
    double g560 = bench_graph(560);
    std::printf("HIP Graph 1-node+sync       : %.3f ms\n", g1);
    std::printf("HIP Graph 560-node+sync     : %.3f ms (%.3f us/node)\n", g560, (g560 - g1) * 1000.0 / 559.0);

    // 3. Cold 1.54 GB weight streaming across 560-node-like structure vs warm
    const size_t cold_bytes = 1540ULL * 1024 * 1024;
    void * d_cold = nullptr;
    if (hipMalloc(&d_cold, cold_bytes) == hipSuccess) {
        // Stream 1.54 GB as 40 layers of q4_K/q6_K GEMV
        void * d_aq = nullptr, * d_out = nullptr;
        (void)hipMalloc(&d_aq, 8 * sizeof(kata::block_q8_K));
        (void)hipMalloc(&d_out, 128000 * 4);
        (void)hipMemset(d_cold, 1, cold_bytes);
        (void)hipMemset(d_aq, 1, 8 * sizeof(kata::block_q8_K));
        (void)hipDeviceSynchronize();

        // 220 GEMV calls of ~6 MB each = 1.32 GB + 205 MB lm_head = 1.525 GB
        auto run_cold = [&](bool use_graph) {
            hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
            auto emit = [&]() {
                size_t off = 0;
                for (int i = 0; i < 200; ++i) {
                    kata::hip_kernels::GemvPtrBatch16 b{};
                    b.out[0] = static_cast<float *>(d_out);
                    b.w[0] = static_cast<const uint8_t *>(d_cold) + off;
                    b.x[0] = d_aq;
                    kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, 6144, 2048, b); // 6.75 MB each
                    off += 6144ULL * 8 * sizeof(kata::block_q4_K);
                    if (off + 6144ULL * 8 * sizeof(kata::block_q4_K) > cold_bytes) off = 0;
                }
            };
            if (use_graph) {
                (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
                emit();
                (void)hipStreamEndCapture(st, &g);
                (void)hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
            }
            for (int r = 0; r < 3; ++r) {
                if (use_graph) (void)hipGraphLaunch(ge, st); else emit();
                (void)hipStreamSynchronize(st);
            }
            double tot = 0;
            for (int r = 0; r < 10; ++r) {
                const auto t0 = Clock::now();
                if (use_graph) (void)hipGraphLaunch(ge, st); else emit();
                (void)hipStreamSynchronize(st);
                tot += ms_since(t0);
            }
            if (use_graph) { (void)hipGraphExecDestroy(ge); (void)hipGraphDestroy(g); }
            return tot / 10.0;
        };
        double ms_stream = run_cold(false);
        double ms_graph = run_cold(true);
        std::printf("Cold 1.35 GB (200 GEMVs) stream: %.3f ms | graph: %.3f ms (eff %.1f GB/s)\n",
                    ms_stream, ms_graph, (200.0 * 6144 * 8 * 144 / 1e9) / (ms_graph / 1e3));
        (void)hipFree(d_cold); (void)hipFree(d_aq); (void)hipFree(d_out);
    }

    (void)hipFree(d_x); (void)hipFree(d_pos); (void)hipFree(d_logits);
    (void)hipStreamDestroy(st);
    return 0;
}
