// Host-side SYNTAX CHECK of the HIP translation unit, not a HIP build.
// The real device build needs the ROCm SDK (amdclang++); this shim only lets a
// host compiler parse src/hip/hip_kernels.hip so syntax errors are caught on a
// machine without the SDK. Every __global__/__device__ function is compiled as
// an ordinary C++ function; launch syntax is macro-expanded to a call.
//
//   g++ -std=c++20 -fsyntax-only -I src/hip/host_shim -I src/hip -I include \
//       -x c++ src/hip/hip_kernels.hip
//
// Not part of any CMake target on purpose: a green run here says "parses",
// never "runs correctly on the GPU".
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>

#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __restrict__
#define __restrict__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

using hipStream_t = void *;
using hipError_t = int;
static constexpr hipError_t hipSuccess = 0;
static constexpr int hipMemcpyDeviceToDevice = 0;
static constexpr int hipMemcpyHostToDevice = 1;
static constexpr int hipMemcpyDeviceToHost = 2;

struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
    dim3() = default;
    explicit dim3(unsigned int x_, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};

// One thread's view; enough for parsing, useless for execution.
static dim3 blockIdx{}, blockDim{1, 1, 1}, gridDim{1, 1, 1};
static dim3 threadIdx{};

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct int4 { int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct half { unsigned short v; };

inline void __syncthreads() {}
inline unsigned int __lane_id() { return 0; }
inline unsigned long long __ballot_sync(unsigned int, bool) { return 0; }
inline int __popc(unsigned int v) { return __builtin_popcount(v); }
inline int __ffsll(unsigned long long v) { return __builtin_ffsll(v); }
inline float __uint_as_float(unsigned int u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned int __float_as_uint(float f) { unsigned int u; std::memcpy(&u, &f, 4); return u; }
template <typename T> inline T __shfl_sync(unsigned int, T v, int, int = 64) { return v; }
template <typename T> inline T __shfl_xor_sync(unsigned int, T v, int, int = 64) { return v; }
template <typename T> inline T __shfl_down_sync(unsigned int, T v, unsigned int, int = 64) { return v; }
template <typename T> inline T __shfl_up_sync(unsigned int, T v, unsigned int, int = 64) { return v; }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __powf(float a, float b) { return std::pow(a, b); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __saturatef(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
inline int __float2int_rn(float x) { return (int)std::nearbyint(x); }
inline float __int2float_rn(int x) { return (float)x; }

// CUDA/HIP device intrinsics that map onto host libm in the shim.
using ::expf;
using ::logf;
using ::log1pf;
using ::sqrtf;
using ::fabsf;
using ::fmaxf;
using ::fminf;
using ::powf;
using ::tanhf;
using ::floorf;
using ::ceilf;
using ::roundf;
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }

#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    do { (void)(grid); (void)(block); (void)(shmem); (void)(stream); \
         if constexpr (false) kernel(__VA_ARGS__); } while (0)

inline hipError_t hipMalloc(void ** p, size_t n) { *p = nullptr; (void)n; return 1; }
inline hipError_t hipFree(void * p) { (void)p; return 0; }
inline hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, int kind, hipStream_t st) {
    (void)d; (void)s; (void)n; (void)kind; (void)st; return 0;
}
inline hipError_t hipMemsetAsync(void * d, int v, size_t n, hipStream_t st) {
    (void)d; (void)v; (void)n; (void)st; return 0;
}
inline hipError_t hipStreamSynchronize(hipStream_t s) { (void)s; return 0; }

inline unsigned int atomicAdd(unsigned int * p, unsigned int v) { const unsigned int o = *p; *p += v; return o; }
inline float atomicAdd(float * p, float v) { const float o = *p; *p += v; return o; }
inline void __syncwarp(unsigned long long = ~0ull) {}

// WMMA fragments. The device build declares
//   using wmma_fp16x16 = _Float16 __attribute__((ext_vector_type(16)));
//   using wmma_fp32x8  = float   __attribute__((ext_vector_type(8)));
// GCC has neither _Float16 nor ext_vector_type, so the shim rewrites the two
// alias names into complete `using` declarations that swallow their original
// right-hand side, and provides array-like structs with operator[] and brace
// initialisation. Only used for -fsyntax-only; nothing here runs on a GPU.
struct kata_shim_f16 {
    float v = 0.f;
    kata_shim_f16() = default;
    kata_shim_f16(float f) : v(f) {}
    operator float() const { return v; }
};
template <typename T, int N> struct kata_shim_vec {
    T e[N];
    T & operator[](int i) { return e[i]; }
    const T & operator[](int i) const { return e[i]; }
};
using kata_shim_wm16_t = kata_shim_vec<kata_shim_f16, 16>;
using kata_shim_wm8_t = kata_shim_vec<float, 8>;

// `using wmma_fp32x8 = float __attribute__((ext_vector_type(8)));`
// becomes `using kata_shim_wm8 = ...` with the right-hand side discarded by
// the trailing macro, which consumes everything up to the semicolon.
#define KATA_SHIM_ALIAS(name, type) using name = type
