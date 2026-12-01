// Correctness gate for the Wave-1/2 kernels before they are wired into the engine.
// Build (from E:/pet/kata, with ROCm env active):
//   hipcc -O3 --offload-arch=gfx1100 -Iinclude -I. experiments/032_engine_port/bench_port.cpp \
//         -o build-hip/bench_port.exe -Lbuild-hip -lkata_hip -lkata_core -lpthread
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/types.h"
#include "src/hip/hip_kernels.h"
#include "experiments/032_engine_port/opt_kernels.inc"

static uint16_t half_from_float(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
    int ei = int(e) - 127 + 15;
    if (ei <= 0) return uint16_t(s);
    if (ei >= 31) return uint16_t(s | 0x7c00u);
    return uint16_t(s | (uint32_t(ei) << 10) | (m >> 13));
}

int main() {
    hipStream_t st = nullptr; hipError_t he = hipStreamCreate(&st);
    std::printf("stream create: %d\n", int(he)); std::fflush(stdout);
    std::mt19937 rng(12345);
    int fails = 0;

    // ---- q4_K GEMV: production ptrs kernel vs ilp4 ----
    std::printf("start q4 test\n"); std::fflush(stdout);
    {
        const size_t rows = 2048, nb = 8;
        std::vector<kata::block_q4_K> hw(rows * nb);
        std::vector<kata::block_q8_K> hx(nb);
        for (auto & b : hw) {
            b.d = half_from_float(0.01f + 0.01f * (rng() % 100) / 100.0f);
            b.dmin = half_from_float(0.005f);
            for (int i = 0; i < 12; ++i) b.scales[i] = uint8_t(rng());
            for (int i = 0; i < 128; ++i) b.qs[i] = uint8_t(rng());
        }
        for (auto & a : hx) {
            a.d = 0.01f;
            for (int i = 0; i < 256; ++i) a.qs[i] = int8_t(rng() % 256);
            for (int i = 0; i < 16; ++i) { int s = 0; for (int j = 0; j < 16; ++j) s += a.qs[i*16+j]; a.bsums[i] = int16_t(s); }
        }
        kata::block_q4_K * dw = nullptr; kata::block_q8_K * dx = nullptr;
        float * dref = nullptr, * dopt = nullptr;
        (void)hipMalloc(&dw, hw.size() * sizeof(*dw)); (void)hipMalloc(&dx, hx.size() * sizeof(*dx));
        (void)hipMalloc(&dref, rows * 4); (void)hipMalloc(&dopt, rows * 4);
        (void)hipMemcpy(dw, hw.data(), hw.size() * sizeof(*dw), hipMemcpyHostToDevice);
        (void)hipMemcpy(dx, hx.data(), hx.size() * sizeof(*dx), hipMemcpyHostToDevice);
        std::printf("allocs=%d %d %d %d copies=%d %d\n", int(dw!=nullptr), int(dx!=nullptr), int(dref!=nullptr), int(dopt!=nullptr),
                    int(hipMemcpy(dw, hw.data(), hw.size()*sizeof(*dw), hipMemcpyHostToDevice)),
                    int(hipMemcpy(dx, hx.data(), hx.size()*sizeof(*dx), hipMemcpyHostToDevice))); std::fflush(stdout);
        kata::hip_kernels::GemvPtrBatch16 b1{}; b1.out[0]=dref; b1.w[0]=dw; b1.x[0]=dx;
        kata::hip_kernels::gemv_q4_K_q8_K_ptrs(st, 1, rows, rows, b1);
        std::printf("after production gemv=%d\n", int(hipGetLastError())); std::fflush(stdout);
        const void * wp[1] = {dw}, * xp[1] = {dx}; float * op[1] = {dopt};
        const void ** d_wp = nullptr; const void ** d_xp = nullptr; float ** d_op = nullptr;
        (void)hipMalloc(&d_wp, 8); (void)hipMalloc(&d_xp, 8); (void)hipMalloc(&d_op, 8);
        (void)hipMemcpy(d_wp, wp, 8, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_xp, xp, 8, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_op, op, 8, hipMemcpyHostToDevice);
        k2_gemv_q4_K_ilp4_ptrs<<<dim3(rows/32,1), dim3(256), 0, st>>>(d_wp, d_xp, d_op, int(rows), int(nb), 1);
        (void)hipStreamSynchronize(st);
        std::printf("after k2 gemv sync err=%d\n", int(hipGetLastError())); std::fflush(stdout);
        (void)hipFree(d_wp); (void)hipFree(d_xp); (void)hipFree(d_op);
        std::printf("after k2 gemv err=%d\n", int(hipGetLastError())); std::fflush(stdout);
        std::vector<float> hr(rows), ho(rows);
        (void)hipMemcpy(hr.data(), dref, rows*4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ho.data(), dopt, rows*4, hipMemcpyDeviceToHost);
        double mx = 0; size_t bad = 0;
        for (size_t i = 0; i < rows; ++i) { double e = std::fabs(double(hr[i])-double(ho[i])); if (e > mx) mx = e; double scale = std::fabs(double(hr[i])); if (scale < 1.0) scale = 1.0; if (e > 1e-4 * scale) ++bad; }
        std::printf("q4_K ilp4 vs production: max_abs=%.3g, outside 1e-4=%zu\n", mx, bad);
        fails += (bad != 0);
        (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dref); (void)hipFree(dopt);
    }

    // ---- wave32 norm+q8_K: production vs optimised ----
    {
        const size_t cols = 2048;
        std::vector<float> hx(cols), hw(cols);
        for (size_t i = 0; i < cols; ++i) { hx[i] = float(int(rng()%2001)-1000)/1000.0f; hw[i] = float(int(rng()%2001)-1000)/1000.0f; }
        float * dx = nullptr, * dw = nullptr, * df1 = nullptr, * df2 = nullptr;
        void * dq1 = nullptr, * dq2 = nullptr;
        (void)hipMalloc(&dx, cols*4); (void)hipMalloc(&dw, cols*4);
        (void)hipMalloc(&df1, cols*4); (void)hipMalloc(&df2, cols*4);
        (void)hipMalloc(&dq1, (cols/256)*sizeof(kata::block_q8_K));
        (void)hipMalloc(&dq2, (cols/256)*sizeof(kata::block_q8_K));
        (void)hipMemcpy(dx, hx.data(), cols*4, hipMemcpyHostToDevice);
        (void)hipMemcpy(dw, hw.data(), cols*4, hipMemcpyHostToDevice);
        kata::hip_kernels::add_rms_norm_q8_K(st, dx, nullptr, dw, df1, dq1, cols, 1e-5f);
        (void)hipStreamSynchronize(st);
        std::printf("after production norm sync err=%d\n", int(hipGetLastError())); std::fflush(stdout);
        (void)hipMemcpy(dx, hx.data(), cols*4, hipMemcpyHostToDevice);
        k2_add_rms_norm_q8_K_wave32<<<dim3(1), dim3(256), 0, st>>>(
            dx, nullptr, dw, df2, static_cast<kata::block_q8_K*>(dq2), cols, 1e-5f);
        std::printf("after k2 norm err=%d\n", int(hipGetLastError())); std::fflush(stdout);
        std::vector<float> f1(cols), f2(cols);
        std::vector<kata::block_q8_K> q1(cols/256), q2(cols/256);
        (void)hipMemcpy(f1.data(), df1, cols*4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(f2.data(), df2, cols*4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(q1.data(), dq1, q1.size()*sizeof(kata::block_q8_K), hipMemcpyDeviceToHost);
        (void)hipMemcpy(q2.data(), dq2, q2.size()*sizeof(kata::block_q8_K), hipMemcpyDeviceToHost);
        double mdf = 0; for (size_t i=0;i<cols;++i) { double e=std::fabs(double(f1[i])-double(f2[i])); if (e>mdf) mdf=e; }
        size_t qdiff = 0; for (size_t i=0;i<cols;++i) qdiff += (q1[i/256].qs[i%256] != q2[i/256].qs[i%256]);
        std::printf("wave32 norm: max|d diff|=%.3g, qs diffs=%zu\n", mdf, qdiff);
        fails += (mdf > 2e-6 || qdiff > 4);
        (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(df1); (void)hipFree(df2); (void)hipFree(dq1); (void)hipFree(dq2);
    }

    // ---- GPU argmax vs CPU ----
    {
        const size_t n = 128000, nb = 128;
        std::vector<float> hlog(n);
        for (size_t i=0;i<n;++i) hlog[i] = float(rng()%100000)/100000.0f;
        const size_t truth = size_t(std::max_element(hlog.begin(), hlog.end()) - hlog.begin());
        float * dl = nullptr, * bv = nullptr; uint32_t * bi = nullptr, * dtok = nullptr;
        int m0=hipMalloc(&dl, n*4), m1=hipMalloc(&bv, nb*4), m2=hipMalloc(&bi, nb*4), m3=hipMalloc(&dtok, 4);
        std::printf("argmax alloc=%d %d %d %d\n", m0,m1,m2,m3); std::fflush(stdout);
        std::printf("argmax memcpy err=%d hlog0=%.4f hlog_truth=%.4f\n", int(hipMemcpy(dl, hlog.data(), n*4, hipMemcpyHostToDevice)), hlog[0], hlog[truth]); std::fflush(stdout);
        k2_argmax_s1<<<dim3(nb), dim3(256), 0, st>>>(dl, n, bv, bi);
        std::vector<float> hbv(nb); std::vector<uint32_t> hbi(nb);
        (void)hipMemcpy(hbv.data(), bv, nb*4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(hbi.data(), bi, nb*4, hipMemcpyDeviceToHost);
        size_t bt = 0; for (size_t i=1;i<nb;++i) if (hbv[i]>hbv[bt]) bt=i;
        std::printf("s1 best block=%zu val=%.6g idx=%u (bv0=%.6g bi0=%u)\n", bt, hbv[bt], hbi[bt], hbv[0], hbi[0]);
        k2_argmax_s2<<<dim3(1), dim3(32), 0, st>>>(bv, bi, nb, dtok);
        uint32_t got = 0; (void)hipMemcpy(&got, dtok, 4, hipMemcpyDeviceToHost);
        std::printf("gpu argmax: got=%u truth=%zu %s\n", got, truth, got==truth ? "OK" : "FAIL");
        fails += (got != truth);
        (void)hipFree(dl); (void)hipFree(bv); (void)hipFree(bi); (void)hipFree(dtok);
    }

    std::printf("TOTAL FAILS=%d\n", fails);
    (void)hipStreamDestroy(st);
    return fails ? 1 : 0;
}
