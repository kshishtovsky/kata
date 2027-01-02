#include "kata/backend.h"
#include "hip_kernels.h"

#include <hip/hip_runtime.h>

#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace kata {
namespace {

void hip_check(hipError_t err, const char * what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("kata hip: ") + what + ": " + hipGetErrorString(err));
    }
}

// One-time runtime-DLL discovery for rocblas / hipblasLt (ADR 0002: resolved
// once at init, never per call). Replaces the machine-specific hardcoded
// G:\llm\bin\rocm fallback. Order: explicit env override -> bare name
// (standard DLL search / PATH / executable dir) -> $ROCM_PATH|$HIP_PATH ->
// directory of this executable. Returns nullptr when nothing loads.
// maybe_unused: Windows-only today; keeps the Linux dlopen path warning-free.
[[maybe_unused]] void * load_rocm_dll(const char * env_override, const char * dll_name) {
#ifdef _WIN32
    auto try_load = [](const std::string & path) -> void * {
        return LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    };
    void * h = nullptr;
    if (env_override && env_override[0]) h = try_load(env_override);
    if (!h) h = LoadLibraryA(dll_name);
    if (!h) {
        for (const char * root : {"ROCM_PATH", "HIP_PATH"}) {
            if (const char * base = std::getenv(root)) {
                h = try_load(std::string(base) + "\\bin\\" + dll_name);
                if (h) break;
            }
        }
    }
    if (!h) {
        char exe[MAX_PATH] = {0};
        if (GetModuleFileNameA(nullptr, exe, MAX_PATH) > 0) {
            std::string dir(exe);
            const size_t slash = dir.find_last_of("\\/");
            if (slash != std::string::npos) {
                dir.resize(slash + 1);
                h = try_load(dir + dll_name);
            }
        }
    }
    return h;
#else
    auto try_open = [](const std::string & path) -> void * {
        return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    };
    void * h = nullptr;
    if (env_override && env_override[0]) h = try_open(env_override);
    if (!h) h = dlopen(dll_name, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        for (const char * root : {"ROCM_PATH", "HIP_PATH"}) {
            if (const char * base = std::getenv(root)) {
                h = try_open(std::string(base) + "/lib/" + dll_name);
                if (h) break;
            }
        }
    }
    return h;
#endif
}

class HipBufferImpl final : public DeviceBufferImpl {
public:
    explicit HipBufferImpl(size_t bytes) : bytes_(bytes) {
        if (bytes_ > 0) {
            hip_check(hipMalloc(&ptr_, bytes_), "hipMalloc");
        }
    }

    ~HipBufferImpl() override {
        if (ptr_) (void)hipFree(ptr_);
    }

    void * data() const override { return ptr_; }
    size_t bytes() const override { return bytes_; }
    Device device() const override { return Device::Gpu; }

    void upload(const void * src, size_t n_bytes, size_t offset) override {
        if (offset + n_bytes > bytes_) {
            throw std::out_of_range("kata HipBuffer: upload out of range");
        }
        if (n_bytes > 0) {
            hip_check(hipMemcpy(static_cast<char *>(ptr_) + offset, src, n_bytes,
                                hipMemcpyHostToDevice),
                      "hipMemcpy H2D");
        }
    }

    void download(void * dst, size_t n_bytes, size_t offset) const override {
        if (offset + n_bytes > bytes_) {
            throw std::out_of_range("kata HipBuffer: download out of range");
        }
        if (n_bytes > 0) {
            hip_check(hipMemcpy(dst, static_cast<const char *>(ptr_) + offset, n_bytes,
                                hipMemcpyDeviceToHost),
                      "hipMemcpy D2H");
        }
    }

    void zero() override {
        if (bytes_ > 0) {
            hip_check(hipMemset(ptr_, 0, bytes_), "hipMemset");
        }
    }

private:
    void * ptr_ = nullptr;
    size_t bytes_ = 0;
};

[[noreturn]] void not_implemented(const char * op) {
    throw std::runtime_error(std::string("kata HipBackend: ") + op + " is not implemented yet");
}

class HipGraphImpl final : public DeviceGraphImpl {
public:
    HipGraphImpl(hipGraph_t graph, hipGraphExec_t exec) : graph_(graph), exec_(exec) {}
    ~HipGraphImpl() override {
        if (exec_) (void)hipGraphExecDestroy(exec_);
        if (graph_) (void)hipGraphDestroy(graph_);
    }
    hipGraphExec_t exec() const { return exec_; }

private:
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
};

class HipBackend final : public Backend {
public:
    HipBackend() {
        int count = 0;
        if (hipGetDeviceCount(&count) == hipSuccess && count > 0) {
            available_ = true;
            hipDeviceProp_t prop {};
            if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
                name_ = prop.name;
            }
            // TEMP DIAG: the failure is environmental (hipInfo sees the device), so
            // report VRAM and the raw code instead of only the stringified error.
            const hipError_t serr = hipStreamCreate(&stream_);
            if (serr != hipSuccess) {
                size_t fb = 0, tb = 0;
                const hipError_t merr = hipMemGetInfo(&fb, &tb);
                std::fprintf(stderr,
                             "kata hip diag: hipStreamCreate=%d (%s) hipMemGetInfo=%d (%s) free=%zuMB total=%zuMB\n",
                             static_cast<int>(serr), hipGetErrorString(serr),
                             static_cast<int>(merr), hipGetErrorString(merr), fb >> 20, tb >> 20);
                hip_check(serr, "hipStreamCreate");
            }
            // 4 MiB covers up to 32 Q-heads * 128 splits * (256+2) * 4B = 4.03 MiB
            // (or 16 Q-heads * 128 * 258 * 4B = 2.02 MiB for Qwen4-35B-A3B).
            hip_check(hipMalloc(&attn_split_buf_, 4ULL * 1024 * 1024 + 65536), "hipMalloc attn_split_buf");
            init_hipblas();
            init_hipblaslt();
        }
    }

    ~HipBackend() override {
        if (hipblaslt_handle_ && hipblaslt_destroy_) (void)hipblaslt_destroy_(hipblaslt_handle_);
        if (hipblaslt_workspace_) (void)hipFree(hipblaslt_workspace_);
#ifdef _WIN32
        if (hipblaslt_dll_) FreeLibrary(static_cast<HMODULE>(hipblaslt_dll_));
#endif
        if (hipblas_handle_ && hipblas_destroy_) (void)hipblas_destroy_(hipblas_handle_);
#ifdef _WIN32
        if (hipblas_dll_) FreeLibrary(static_cast<HMODULE>(hipblas_dll_));
#endif
        if (attn_split_buf_) (void)hipFree(attn_split_buf_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    const char * name() const override { return "hip"; }
    Device device_kind() const override { return Device::Gpu; }
    bool available() const override { return available_; }

    DeviceCaps device_caps() const override {
        DeviceCaps caps;
        if (!available_) return caps;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return caps;
        caps.available = true;
        caps.name = name_;
        caps.free_vram_bytes = free_b;
        caps.total_vram_bytes = total_b;
        return caps;
    }

    DeviceBuffer alloc_buffer(size_t bytes) const override {
        if (!available_) throw std::runtime_error("kata HipBackend: no HIP device available");
        return DeviceBuffer(std::make_unique<HipBufferImpl>(bytes));
    }

    void synchronize() const override {
        hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    }

    void * native_stream() const override { return static_cast<void *>(stream_); }

    void rms_norm(const RmsNormArgs & a) const override {
        hip_kernels::rms_norm(stream_, a.x, a.w, a.out, a.rows, a.cols, a.eps, a.w_stride);
    }

    void rope(const RopeArgs & a) const override {
        hip_kernels::rope(stream_, a.x, a.n_heads, a.head_dim, a.pos, a.theta_base,
                          a.interleaved, a.d_pos, a.cos_t, a.sin_t);
    }

    void precompute_rope_table(float * cos_t, float * sin_t, size_t n_ctx,
                               size_t head_dim, float theta_base) const override {
        hip_kernels::precompute_rope_table(stream_, cos_t, sin_t, n_ctx, head_dim, theta_base);
    }

    void silu_mul(const SiluMulArgs & a) const override {
        hip_kernels::silu_mul(stream_, a.gate, a.up, a.out, a.n);
    }

    void vec_add(const VecAddArgs & a) const override {
        hip_kernels::vec_add(stream_, a.dst, a.src, a.n);
    }

    void add_broadcast_rows(const float * src, float * dst, size_t m, size_t cols,
                            size_t n_streams) const override {
        hip_kernels::add_broadcast_rows(stream_, src, dst, m, cols, n_streams);
    }

    void quantize_q8_K(const float * src, void * dst_q8_K, size_t cols) const override {
        hip_kernels::quantize_q8_K(stream_, src, dst_q8_K, cols);
    }

    void rms_norm_q8_K(const float * x, const float * w, float * out_f32,
                       void * out_q8_K, size_t cols, float eps) const override {
        hip_kernels::rms_norm_q8_K(stream_, x, w, out_f32, out_q8_K, cols, eps);
    }

    void add_rms_norm_q8_K(float * x_inout, const float * add_src, const float * w,
                           float * out_f32, void * out_q8_K, size_t cols, float eps) const override {
        hip_kernels::add_rms_norm_q8_K(stream_, x_inout, add_src, w, out_f32, out_q8_K, cols, eps);
    }

    void shortconv_step(const ShortconvStepArgs & a) const override {
        hip_kernels::shortconv_step(stream_, a.b, a.c, a.x, a.hist, a.kern,
                                    a.d_conv, a.nc, a.out);
    }

    void write_kv(const WriteKvArgs & a) const override {
        hip_kernels::write_kv(stream_, a.k_cache, a.v_cache, a.pos, a.n_ctx,
                              a.n_kv_heads, a.head_dim, a.src_k, a.src_v, a.d_pos,
                              a.kv_dtype, a.k_scales, a.v_scales);
    }

    void attn_decode(const AttnDecodeArgs & a) const override {
        if (a.head_dim > 256) {
            throw std::runtime_error("kata HipBackend: attn_decode head_dim > 256 not supported");
        }
        hip_kernels::attn_decode(stream_, a.q, a.k_cache, a.v_cache, a.n_kv, a.n_ctx,
                                 a.n_heads, a.n_kv_heads, a.head_dim, a.scale, a.out, a.d_pos,
                                 static_cast<float *>(attn_split_buf_),
                                 a.kv_dtype, a.k_scales, a.v_scales);
    }

    void gemv_q4_K_q8_K(const GemvArgs & a) const override {
        float * out_p[1] = {a.out};
        const void * w_p[1] = {a.w};
        const void * x_p[1] = {a.x};
        gemv_q4_K_q8_K_ptrs({1, a.rows, a.cols, out_p, w_p, x_p});
    }

    void gemv_q6_K_q8_K(const GemvArgs & a) const override {
        float * out_p[1] = {a.out};
        const void * w_p[1] = {a.w};
        const void * x_p[1] = {a.x};
        gemv_q6_K_q8_K_ptrs({1, a.rows, a.cols, out_p, w_p, x_p});
    }

    bool hc_down_silu_q8_0_multi(size_t tokens, size_t n_down, size_t n_silu, size_t cols,
                                 float * out, const void * w_q8_0, const float * x,
                                 float scale) const override {
        return hip_kernels::hc_down_silu_q8_0_multi(stream_, tokens, n_down, n_silu, cols,
                                                    out, w_q8_0, x, scale);
    }

    bool hc_up_gate_mix_q8_0_multi(size_t tokens, size_t n_embd, size_t n_streams, size_t cols,
                                   size_t lo_stride, float * out, const void * w_q8_0,
                                   const float * lo, const float * xn, float scale) const override {
        return hip_kernels::hc_up_gate_mix_q8_0_multi(stream_, tokens, n_embd, n_streams, cols,
                                                      lo_stride, out, w_q8_0, lo, xn, scale);
    }

    bool shexp_gate_up_silu_q8_0_multi(size_t tokens, size_t n_ff, size_t cols, float * out,
                                       const void * w_q8_0, const float * x) const override {
        return hip_kernels::shexp_gate_up_silu_q8_0_multi(stream_, tokens, n_ff, cols, out,
                                                          w_q8_0, x);
    }

    bool shexp_down_add_q8_0_multi(size_t tokens, size_t rows, size_t cols, float * dst,
                                   const void * w_q8_0, const float * x,
                                   const float * d_logit) const override {
        return hip_kernels::shexp_down_add_q8_0_multi(stream_, tokens, rows, cols, dst,
                                                      w_q8_0, x, d_logit);
    }

    bool gemv_q8_K_multi(uint32_t ggml_type, size_t tokens, size_t rows, size_t cols,
                         float * out, const void * w, const void * x_q8) const override {
        if (ggml_type == 12)
            return hip_kernels::gemv_q4_K_q8_K_multi(stream_, tokens, rows, cols, out, w, x_q8);
        if (ggml_type == 13)
            return hip_kernels::gemv_q5_K_q8_K_multi(stream_, tokens, rows, cols, out, w, x_q8);
        if (ggml_type == 14)
            return hip_kernels::gemv_q6_K_q8_K_multi(stream_, tokens, rows, cols, out, w, x_q8);
        if (ggml_type == 23)
            return hip_kernels::gemv_iq4_xs_q8_K_multi(stream_, tokens, rows, cols, out, w, x_q8);
        return false;
    }

    void gemv_q4_K_q8_K_ptrs(const GemvPtrsArgs & a) const override {
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            hip_kernels::gemv_q4_K_q8_K_ptrs(stream_, n, a.rows, a.cols, batch);
        }
    }

    void gemv_q5_K_q8_K_ptrs(const GemvPtrsArgs & a) const override {
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            hip_kernels::gemv_q5_K_q8_K_ptrs(stream_, n, a.rows, a.cols, batch);
        }
    }

    void gemv_iq4_xs_q8_K_ptrs(const GemvPtrsArgs & a) const override {
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            hip_kernels::gemv_iq4_xs_q8_K_ptrs(stream_, n, a.rows, a.cols, batch);
        }
    }

    void gemv_q6_K_q8_K_ptrs(const GemvPtrsArgs & a) const override {
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            hip_kernels::gemv_q6_K_q8_K_ptrs(stream_, n, a.rows, a.cols, batch);
        }
    }

    void gemv_gpu_q4_K_ptrs(const GemvPtrsArgs & a) const override {
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            hip_kernels::gemv_gpu_q4_K_ptrs(stream_, n, a.rows, a.cols, batch);
        }
    }

    void gemv_gpu_q6_K_ptrs(const GemvPtrsArgs & a) const override {
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            hip_kernels::gemv_gpu_q6_K_ptrs(stream_, n, a.rows, a.cols, batch);
        }
    }

    void gemm_q4_K_q8_K(const GemmArgs & a) const override {
        hip_kernels::gemm_q4_K_q8_K(stream_, a);
    }

    void gemm_q6_K_q8_K(const GemmArgs & a) const override {
        hip_kernels::gemm_q6_K_q8_K(stream_, a);
    }

    void gemm_q4_K_f32(const GemmArgs & a) const override {
        if ((hipblaslt_ok_ || hipblas_ok_) && a.scratch && a.m >= 32) {
            void * w_f16 = a.scratch;
            void * x_f16 = static_cast<uint16_t *>(a.scratch) + a.rows * a.cols;
            hip_kernels::dequant_q4_K_f16(stream_, a.w, w_f16, a.rows, a.cols);
            hip_kernels::float_to_f16(stream_, static_cast<const float *>(a.x), x_f16, a.m * a.cols);
            if (hipblaslt_ok_ && run_hipblaslt_gemm_f16_f32(w_f16, x_f16, a.out, a.rows, a.m, a.cols)) return;
            if (hipblas_ok_ && run_hipblas_gemm_f16_f32(w_f16, x_f16, a.out, a.rows, a.m, a.cols)) return;
        }
        GemmArgs direct = a;
        if (!hipblas_ok_ && !hipblaslt_ok_) direct.scratch = nullptr;
        hip_kernels::gemm_q4_K_f32(stream_, direct);
    }

    void gemm_q6_K_f32(const GemmArgs & a) const override {
        if ((hipblaslt_ok_ || hipblas_ok_) && a.scratch && a.m >= 32) {
            void * w_f16 = a.scratch;
            void * x_f16 = static_cast<uint16_t *>(a.scratch) + a.rows * a.cols;
            hip_kernels::dequant_q6_K_f16(stream_, a.w, w_f16, a.rows, a.cols);
            hip_kernels::float_to_f16(stream_, static_cast<const float *>(a.x), x_f16, a.m * a.cols);
            if (hipblaslt_ok_ && run_hipblaslt_gemm_f16_f32(w_f16, x_f16, a.out, a.rows, a.m, a.cols)) return;
            if (hipblas_ok_ && run_hipblas_gemm_f16_f32(w_f16, x_f16, a.out, a.rows, a.m, a.cols)) return;
        }
        GemmArgs direct = a;
        if (!hipblas_ok_ && !hipblaslt_ok_) direct.scratch = nullptr;
        hip_kernels::gemm_q6_K_f32(stream_, direct);
    }

    void gemm_gpu_q4_K_f32(const GemmArgs & a) const override {
        GemmArgs direct = a;
        if (!hipblas_ok_) direct.scratch = nullptr;
        hip_kernels::gemm_gpu_q4_K_f32(stream_, direct);
    }

    void gemm_gpu_q6_K_f32(const GemmArgs & a) const override {
        GemmArgs direct = a;
        if (!hipblas_ok_) direct.scratch = nullptr;
        hip_kernels::gemm_gpu_q6_K_f32(stream_, direct);
    }

    void gemv_typed(uint32_t ggml_type, const GemvArgs & a) const override {
        hip_kernels::gemv_typed_f32(stream_, ggml_type, a.rows, a.cols,
                                    a.out, a.w, static_cast<const float *>(a.x));
    }

    bool gemv_typed_q8_K_ptrs(uint32_t ggml_type, const GemvPtrsArgs & a) const override {
        if (a.count == 0 || a.rows == 0 || a.cols == 0) return true;
        const int nb = static_cast<int>(a.cols / kata::QK_K);
        for (size_t off = 0; off < a.count; off += 16) {
            const size_t n = std::min<size_t>(16, a.count - off);
            hip_kernels::GemvPtrBatch16 batch {};
            for (size_t i = 0; i < n; ++i) {
                batch.out[i] = a.out_ptrs[off + i];
                batch.w[i] = a.w_ptrs[off + i];
                batch.x[i] = a.x_ptrs[off + i];
            }
            if (!hip_kernels::gemv_typed_q8_K_batch16(stream_, ggml_type,
                                                      static_cast<int>(a.rows), nb,
                                                      static_cast<int>(n), batch))
                return false;
        }
        return true;
    }

    void gemm_typed_f32(uint32_t ggml_type, const GemmArgs & a) const override {
        if ((hipblaslt_ok_ || hipblas_ok_) && a.scratch && a.m >= 32) {
            const bool pre_f16 = ggml_type == kata::GGML_TYPE_GPU_F16_DENSE;
            void * w_f16 = pre_f16 ? const_cast<void *>(a.w) : a.scratch;
            void * x_f16 = static_cast<uint16_t *>(a.scratch) + (pre_f16 ? 0 : a.rows * a.cols);
            if (!pre_f16)
                hip_kernels::dequant_typed_f16(stream_, ggml_type, a.w, w_f16, a.rows, a.cols);
            hip_kernels::float_to_f16(stream_, static_cast<const float *>(a.x), x_f16, a.m * a.cols);
            if (hipblaslt_ok_ && run_hipblaslt_gemm_f16_f32(w_f16, x_f16, a.out, a.rows, a.m, a.cols)) return;
            if (hipblas_ok_ && run_hipblas_gemm_f16_f32(w_f16, x_f16, a.out, a.rows, a.m, a.cols)) return;
        }
        hip_kernels::gemm_typed_f32(stream_, ggml_type, a);
    }

    void dequant_to_f32(uint32_t ggml_type, const void * src, float * dst, size_t n) const override {
        hip_kernels::dequant_typed_f32(stream_, ggml_type, src, dst, n);
    }

    void dequant_to_f16(uint32_t ggml_type, const void * src, void * dst, size_t n) const override {
        hip_kernels::dequant_typed_f16(stream_, ggml_type, src, dst, 1, n);
    }

    void split_qkv_rows(const float * qkv, float * q, float * k, float * v,
                        size_t m, size_t qw, size_t kw) const override {
        hip_kernels::split_qkv_rows(stream_, qkv, q, k, v, m, qw, kw);
    }

    void split_q_gate_rows(const float * qg, float * q, float * gate,
                           size_t m, size_t n_heads, size_t head_dim) const override {
        hip_kernels::split_q_gate_rows(stream_, qg, q, gate, m, n_heads, head_dim);
    }

    void split_qgatekv_rows(const float * qgkv, float * q, float * gate,
                            float * k, float * v, size_t m, size_t n_heads,
                            size_t n_kv_heads, size_t head_dim) const override {
        hip_kernels::split_qgatekv_rows(stream_, qgkv, q, gate, k, v, m, n_heads, n_kv_heads,
                                        head_dim);
    }

    void rms_norm_heads(const float * x, const float * w, float * out,
                        size_t n_vecs, size_t head_dim, float eps) const override {
        hip_kernels::rms_norm_heads(stream_, x, w, out, n_vecs, head_dim, eps);
    }

    void gather_rows(const float * src, float * dst, size_t m, size_t cols,
                     size_t src_stride) const override {
        hip_kernels::gather_conv_rows(stream_, src, dst, m, cols, src_stride);
    }

    void hc_combine_rms_norm_batch(const float * block_out, const float * inject,
                                   float * hc_x_inout, const float * w, float * out,
                                   size_t rows, size_t cols, size_t n_streams, float scale,
                                   float eps) const override {
        hip_kernels::hc_combine_rms_norm_batch(stream_, block_out, inject, hc_x_inout, w,
                                               out, rows, cols, n_streams, scale, eps);
    }

    void hc_init_streams(const float * px, float * hc_x, size_t m, size_t cols,
                         size_t n_streams) const override {
        hip_kernels::hc_init_streams(stream_, px, hc_x, m, cols, n_streams);
    }

    void hc_rms_norm_batch(const float * x, const float * w, float * out, size_t rows,
                           size_t cols, size_t n_streams, float eps) const override {
        hip_kernels::hc_rms_norm_batch(stream_, x, w, out, rows, cols, n_streams, eps);
    }

    void rope_partial_neox(float * x, size_t m, size_t n_heads, size_t head_dim,
                           size_t rotary_dim, size_t pos0, float theta_base,
                           const size_t * d_pos) const override {
        hip_kernels::rope_partial_neox(stream_, x, m, n_heads, head_dim, rotary_dim, pos0, theta_base, d_pos);
    }

    void sigmoid_mul(float * out, const float * gate, size_t n) const override {
        hip_kernels::sigmoid_mul(stream_, out, gate, n);
    }

    void gdn_conv_silu(const float * qkv, float * conv_hist, const float * conv_w,
                       float * qkv_out, size_t m, size_t conv_dim, size_t d_conv,
                       size_t qkv_stride = 0) const override {
        hip_kernels::gdn_conv_silu(stream_, qkv, conv_hist, conv_w, qkv_out, m, conv_dim, d_conv,
                                   qkv_stride);
    }

    void gdn_delta(const float * qkv_conv, const float * alpha, const float * beta,
                   const float * dt_bias, const float * ssm_a, const float * z,
                   const float * ssm_norm, float * state, float * out,
                   size_t m, size_t n_k_heads, size_t n_v_heads, size_t head_dim, float eps,
                   bool sigmoid_z = false, size_t tile_rows = 8,
                   bool reuse_eg = true, size_t z_stride = 0,
                   size_t ab_stride = 0, bool use_wmma = true) const override {
        hip_kernels::gdn_delta(stream_, qkv_conv, alpha, beta, dt_bias, ssm_a, z, ssm_norm,
                               state, out, m, n_k_heads, n_v_heads, head_dim, eps, sigmoid_z,
                               tile_rows, reuse_eg, z_stride, ab_stride, use_wmma);
    }

    void hc_silu_scale(float * lo, size_t n_lo, float scale) const override {
        hip_kernels::hc_silu_scale(stream_, lo, n_lo, scale);
    }

    void hc_pack_silu_inject(const float * src, float * dst, size_t m, size_t n_down,
                             size_t n_silu, float scale) const override {
        hip_kernels::hc_pack_silu_inject(stream_, src, dst, m, n_down, n_silu, scale);
    }

    void shexp_add_sigmoid_rows(float * dst, const float * src, const float * d_logit,
                                size_t m, size_t cols) const override {
        hip_kernels::shexp_add_sigmoid_rows(stream_, dst, src, d_logit, m, cols);
    }

    void ple_tail_batch(const PleTailArgs & a) const override {
        hip_kernels::ple_tail_batch(stream_, a);
    }

    void hc_gate_mix(const float * xn, const float * gate, float * out,
                     size_t n_embd, size_t n_streams, float scale) const override {
        hip_kernels::hc_gate_mix(stream_, xn, gate, out, n_embd, n_streams, scale);
    }

    void hc_combine(float * hc_x, const float * block_out, const float * inject,
                    size_t n_embd, size_t n_streams, float scale) const override {
        hip_kernels::hc_combine(stream_, hc_x, block_out, inject, n_embd, n_streams, scale);
    }

    void hc_combine_rms(float * hc_x, const float * block_out, const float * inject,
                        const float * norm_w, float * xn, size_t n_embd,
                        size_t n_streams, float scale, float eps) const override {
        hip_kernels::hc_combine_rms(stream_, hc_x, block_out, inject, norm_w, xn,
                                    n_embd, n_streams, scale, eps);
    }

    void add_sigmoid_scaled(float * dst, const float * src,
                            const float * d_logit, size_t n) const override {
        hip_kernels::add_sigmoid_scaled(stream_, dst, src, d_logit, n);
    }

    void hc_down_silu_q8_0(size_t n_down, size_t n_silu, size_t cols, float * out,
                           const void * w_q8_0, const float * x, float scale) const override {
        hip_kernels::hc_down_silu_q8_0(stream_, n_down, n_silu, cols, out, w_q8_0, x, scale);
    }

    void hc_up_gate_mix_q8_0(size_t n_embd, size_t n_streams, size_t cols,
                             const void * w_q8_0, const float * lo, const float * xn,
                             float * out, float scale) const override {
        hip_kernels::hc_up_gate_mix_q8_0(stream_, n_embd, n_streams, cols, w_q8_0, lo, xn,
                                         out, scale);
    }

    void gdn_decode_step(const float * qkv, float * conv_hist, const float * conv_w,
                         float * qkv_conv, const float * alpha, const float * beta,
                         const float * dt_bias, const float * ssm_a, const float * z,
                         const float * ssm_norm, float * state, float * out,
                         size_t n_k_heads, size_t n_v_heads, size_t head_dim,
                         size_t d_conv, float eps, bool sigmoid_z) const override {
        hip_kernels::gdn_decode_step(stream_, qkv, conv_hist, conv_w, qkv_conv, alpha, beta,
                                     dt_bias, ssm_a, z, ssm_norm, state, out,
                                     n_k_heads, n_v_heads, head_dim, d_conv, eps, sigmoid_z);
    }

    void shexp_down_add_q8_0(size_t rows, size_t cols, float * dst,
                             const void * w_q8_0, const float * x,
                             const float * d_logit) const override {
        hip_kernels::shexp_down_add_q8_0(stream_, rows, cols, dst, w_q8_0, x, d_logit);
    }

    void shexp_gate_up_silu_q8_0(size_t n_ff, size_t cols, float * out,
                                 const void * w_q8_0, const float * x) const override {
        hip_kernels::shexp_gate_up_silu_q8_0(stream_, n_ff, cols, out, w_q8_0, x);
    }

    void shexp_down_add_moe_q8_0(size_t rows, size_t cols, float * dst,
                                 const void * w_q8_0, const float * x,
                                 const float * d_logit, const void * moe_scratch,
                                 size_t count) const override {
        hip_kernels::shexp_down_add_moe_q8_0(stream_, rows, cols, dst, w_q8_0, x,
                                             d_logit, moe_scratch, count);
    }

    void hc_gate_mix_batch(const float * xn, const float * gate, float * out, size_t m,
                           size_t n_embd, size_t n_streams, float scale) const override {
        hip_kernels::hc_gate_mix_batch(stream_, xn, gate, out, m, n_embd, n_streams, scale);
    }

    void hc_combine_batch(const float * block_out, const float * inject, float * hc_x_inout,
                          size_t m, size_t n_embd, size_t n_streams, float scale) const override {
        hip_kernels::hc_combine_batch(stream_, block_out, inject, hc_x_inout, m, n_embd,
                                      n_streams, scale);
    }

    void hc_down_silu_q8_0_batch(const void * w_q8_0, const float * x, float * out, size_t m,
                                 size_t n_down, size_t n_silu, size_t cols,
                                 float scale) const override {
        hip_kernels::hc_down_silu_q8_0_batch(stream_, w_q8_0, x, out, m, n_down, n_silu,
                                             cols, scale);
    }

    void hc_up_gate_mix_f16_batch(const void * w_f16, const float * lo, const float * xn,
                                  float * out, size_t m, size_t n_embd, size_t n_streams,
                                  size_t cols, size_t lo_stride, float scale) const override {
        hip_kernels::hc_up_gate_mix_f16_batch(stream_, w_f16, lo, xn, out, m, n_embd,
                                              n_streams, cols, lo_stride, scale);
    }

    void hc_up_gate_mix_q8_0_batch(const void * w_q8_0, const float * lo, const float * xn,
                                   float * out, size_t m, size_t n_embd, size_t n_streams,
                                   size_t cols, size_t lo_stride, float scale) const override {
        hip_kernels::hc_up_gate_mix_q8_0_batch(stream_, w_q8_0, lo, xn, out, m, n_embd,
                                               n_streams, cols, lo_stride, scale);
    }

    void shexp_down_add_q8_0_batch(const void * w_q8_0, const float * x, const float * d_logit,
                                   float * dst, size_t m, size_t rows,
                                   size_t cols) const override {
        hip_kernels::shexp_down_add_q8_0_batch(stream_, w_q8_0, x, d_logit, dst, m, rows, cols);
    }

    void attn_qkv_prep_decode(const float * dqkv, float * dq, float * dgate, float * dk_inout, const float * q_norm, const float * k_norm, size_t n_head,
                              size_t n_head_kv, size_t head_dim, size_t rotary_dim, size_t pos,
                              float theta_base, float eps,
                              const float * cos_tab, const float * sin_tab) const override {
        hip_kernels::attn_qkv_prep_decode(stream_, dqkv, dq, dgate, dk_inout, q_norm, k_norm,
                                          n_head, n_head_kv, head_dim, rotary_dim, pos,
                                          theta_base, eps, cos_tab, sin_tab);
    }

    void silu_mul_strided(const float * gu, float * out, size_t m, size_t n_ff) const override {
        hip_kernels::silu_mul_strided(stream_, gu, out, m, n_ff);
    }

    void gemm_f32(const GemmArgs & a) const override {
        hip_kernels::gemm_f32(stream_, a);
    }

    void moe_gather_q8_K(const void * src_q8_K, void * dst_q8_K,
                         const uint32_t * tok_idx, size_t n_pairs, size_t cols) const override {
        hip_kernels::moe_gather_q8_K(stream_, src_q8_K, dst_q8_K, tok_idx, n_pairs, cols);
    }

    void moe_gather_f16(const float * src, void * dst_f16,
                        const uint32_t * tok_idx, size_t n_pairs, size_t cols) const override {
        hip_kernels::moe_gather_f16(stream_, src, dst_f16, tok_idx, n_pairs, cols);
    }

    void moe_scatter_add(const float * src_down, float * dst,
                         const uint32_t * tok_pair_idx, const float * tok_pair_w,
                         size_t m, size_t nu, size_t cols) const override {
        hip_kernels::moe_scatter_add(stream_, src_down, dst, tok_pair_idx, tok_pair_w, m, nu, cols);
    }

    void quantize_q8_K_rows(const float * src, void * dst_q8_K, size_t m, size_t cols) const override {
        hip_kernels::quantize_q8_K_rows(stream_, src, dst_q8_K, m, cols);
    }

    void rope_batch(const RopeBatchArgs & a) const override {
        hip_kernels::rope_batch(stream_, a);
    }

    void write_kv_batch(const WriteKvBatchArgs & a) const override {
        hip_kernels::write_kv_batch(stream_, a);
    }

    void attn_prefill(const AttnPrefillArgs & a) const override {
        if (a.head_dim > 256) throw std::runtime_error("kata HipBackend: attn_prefill head_dim > 256");
        hip_kernels::attn_prefill(stream_, a);
    }

    void qsa_bf16_proj(const QsaBf16ProjArgs & a) const override {
        hip_kernels::qsa_bf16_proj(stream_, a);
    }
    void qsa_bf16_round(const QsaBf16RoundArgs & a) const override {
        hip_kernels::qsa_bf16_round(stream_, a);
    }
    void rope_partial_neox_table(const RopePartialNeoxTableArgs & a) const override {
        hip_kernels::rope_partial_neox_table(stream_, a);
    }
    void qsa_norm_rope_q(const QsaNormRopeArgs & a) const override {
        hip_kernels::qsa_norm_rope_q(stream_, a);
    }
    void qsa_append_keys(const QsaAppendKeysArgs & a) const override {
        hip_kernels::qsa_append_keys(stream_, a);
    }
    void qsa_block_scores(const QsaScoreArgs & a) const override {
        hip_kernels::qsa_block_scores(stream_, a);
    }
    void qsa_select_topk(const QsaSelectArgs & a) const override {
        hip_kernels::qsa_select_topk(stream_, a);
    }
    void qsa_sparse_attn(const QsaAttnArgs & a) const override {
        hip_kernels::qsa_sparse_attn(stream_, a);
    }

    void shortconv_prefill(const ShortconvPrefillArgs & a) const override {
        if (a.d_conv > 2) throw std::runtime_error("kata HipBackend: shortconv_prefill d_conv > 2");
        hip_kernels::shortconv_prefill(stream_, a);
    }

    void gemv_f32(const GemvF32Args & a) const override {
        hip_kernels::gemv_f32(stream_, a.rows, a.cols, a.out, a.w, a.x);
    }

    bool gemv_f32_multi(size_t tokens, size_t rows, size_t cols, float * out,
                        size_t out_stride, const float * w, const float * x) const override {
        return hip_kernels::gemv_f32_multi(stream_, tokens, rows, cols, out, out_stride, w, x);
    }

    void moe_weighted_sum(const MoeWeightedSumArgs & a) const override {
        if (a.count > 16) {
            throw std::runtime_error("kata HipBackend: moe_weighted_sum count > 16 not supported");
        }
        hip_kernels::moe_weighted_sum(stream_, a.count, a.cols, a.src_ptrs, a.weights,
                                      a.dst, a.add_to_dst);
    }

    bool supports_device_moe() const override { return true; }

    void moe_gpu_layer(const MoeGpuLayerArgs & a) const override {
        if (a.n_expert > 256 || a.n_expert_used > 16) {
            throw std::runtime_error("kata HipBackend: moe_gpu_layer exceeds 256 experts or 16 active");
        }
        hip_kernels::moe_gpu_layer(stream_, a);
    }
    bool moe_gpu_layer_multi(const MoeGpuMultiArgs & a) const override {
        return hip_kernels::moe_gpu_layer_multi(stream_, a);
    }
    void hc_combine_rms_multi(const float * block_out, const float * inject_base,
                              float * hc_x, const float * norm_w, float * xn,
                              size_t tokens, size_t n_embd, size_t n_streams,
                              float scale, float eps, size_t inject_stride,
                              size_t inject_off) const override {
        hip_kernels::hc_combine_rms_multi(stream_, block_out, inject_base, hc_x, norm_w, xn,
                                          tokens, n_embd, n_streams, scale, eps,
                                          inject_stride, inject_off);
    }
    bool gemv_bf16_f32_multi(size_t tokens, size_t rows, size_t cols, float * out,
                             size_t out_stride, const void * w, const float * x) const override {
        return hip_kernels::gemv_bf16_f32_multi(stream_, tokens, rows, cols, out, out_stride,
                                                w, x);
    }
    void gdn_decode_multi(size_t tokens, const float * qkv, size_t qkv_stride,
                          float * conv_hist, const float * conv_w, float * qkv_conv,
                          const float * alpha, const float * beta, const float * dt_bias,
                          const float * ssm_a, const float * z, const float * ssm_norm,
                          float * state, float * out, size_t n_k_heads, size_t n_v_heads,
                          size_t head_dim, size_t d_conv, float eps, size_t ab_stride,
                          size_t z_stride) const override {
        hip_kernels::gdn_decode_multi(stream_, tokens, qkv, qkv_stride, conv_hist, conv_w,
                                      qkv_conv, alpha, beta, dt_bias, ssm_a, z, ssm_norm,
                                      state, out, n_k_heads, n_v_heads, head_dim, d_conv,
                                      eps, ab_stride, z_stride);
    }

    void moe_prefill_route(const MoePrefillRouteArgs & a) const override {
        hip_kernels::moe_prefill_route(stream_, a);
    }

    void moe_prefill_gemm(const MoePrefillGemmArgs & a) const override {
        hip_kernels::moe_prefill_gemm(stream_, a);
    }

    void moe_prefill_gate_up_silu(const MoePrefillGateUpArgs & a) const override {
        hip_kernels::moe_prefill_gate_up_silu(stream_, a);
    }

    void copy_d2d(void * dst, const void * src, size_t n_bytes) const override {
        if (n_bytes > 0) {
            hip_check(hipMemcpyAsync(dst, src, n_bytes, hipMemcpyDeviceToDevice, stream_), "hipMemcpyAsync D2D");
        }
    }

    bool supports_repack() const override {
        static const bool on = (std::getenv("KATA_GPU_REPACK") != nullptr);
        return on;
    }

    void repack_q4_K(const void * src, void * dst, size_t n_blocks) const override {
        hip_kernels::repack_q4_K(stream_, src, dst, n_blocks);
    }

    void repack_q6_K(const void * src, void * dst, size_t n_blocks) const override {
        hip_kernels::repack_q6_K(stream_, src, dst, n_blocks);
    }

    bool supports_graph() const override { return true; }

    DeviceGraph capture_graph(const std::function<void()> & fn) const override {
        hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize before capture");
        hip_check(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal), "hipStreamBeginCapture");
        hipGraph_t graph = nullptr;
        try {
            fn();
            hip_check(hipStreamEndCapture(stream_, &graph), "hipStreamEndCapture");
        } catch (...) {
            (void)hipStreamEndCapture(stream_, &graph);
            if (graph) (void)hipGraphDestroy(graph);
            throw;
        }
        hipGraphExec_t exec = nullptr;
        hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hipGraphInstantiate");
        return DeviceGraph(std::make_unique<HipGraphImpl>(graph, exec));
    }

    void launch_graph(const DeviceGraph & graph) const override {
        const auto * impl = dynamic_cast<const HipGraphImpl *>(graph.impl());
        if (!impl) throw std::runtime_error("kata HipBackend: invalid DeviceGraph");
        hip_check(hipGraphLaunch(impl->exec(), stream_), "hipGraphLaunch");
    }

private:
    bool available_ = false;
    std::string name_;
    hipStream_t stream_ = nullptr;
    void * attn_split_buf_ = nullptr;

    using rocblas_create_fn = int (*)(void **);
    using rocblas_destroy_fn = int (*)(void *);
    using rocblas_set_stream_fn = int (*)(void *, hipStream_t);
    using rocblas_gemm_ex_fn = int (*)(void *, int, int, int, int, int,
                                       const void *, const void *, int, int,
                                       const void *, int, int,
                                       const void *, const void *, int, int,
                                       void *, int, int,
                                       int, int, int32_t, uint32_t);
    void * hipblas_dll_ = nullptr;
    void * hipblas_handle_ = nullptr;
    rocblas_destroy_fn hipblas_destroy_ = nullptr;
    rocblas_gemm_ex_fn hipblas_gemm_ex_ = nullptr;
    bool hipblas_ok_ = false;

    void init_hipblas() {
#ifdef _WIN32
        if (!std::getenv("KATA_USE_ROCBLAS")) return;
        HMODULE mod = static_cast<HMODULE>(load_rocm_dll(std::getenv("KATA_ROCBLAS_PATH"), "rocblas.dll"));
        if (!mod) return;
        auto create_fn = reinterpret_cast<rocblas_create_fn>(GetProcAddress(mod, "rocblas_create_handle"));
        auto destroy_fn = reinterpret_cast<rocblas_destroy_fn>(GetProcAddress(mod, "rocblas_destroy_handle"));
        auto set_stream_fn = reinterpret_cast<rocblas_set_stream_fn>(GetProcAddress(mod, "rocblas_set_stream"));
        auto gemm_ex_fn = reinterpret_cast<rocblas_gemm_ex_fn>(GetProcAddress(mod, "rocblas_gemm_ex"));
        if (!create_fn || !destroy_fn || !set_stream_fn || !gemm_ex_fn) {
            FreeLibrary(mod);
            return;
        }
        void * h = nullptr;
        if (create_fn(&h) != 0 || !h) {
            FreeLibrary(mod);
            return;
        }
        if (set_stream_fn(h, stream_) != 0) {
            destroy_fn(h);
            FreeLibrary(mod);
            return;
        }
        using rocblas_init_fn = void (*)();
        if (auto init_fn = reinterpret_cast<rocblas_init_fn>(GetProcAddress(mod, "rocblas_initialize"))) {
            init_fn();
        }
        hipblas_dll_ = mod;
        hipblas_handle_ = h;
        hipblas_destroy_ = destroy_fn;
        hipblas_gemm_ex_ = gemm_ex_fn;
        hipblas_ok_ = true;
#endif
    }

    bool run_hipblas_gemm_f16_f32(const void * w_f16, const void * x_f16, float * out,
                                  size_t rows, size_t m, size_t cols) const {
        if (!hipblas_ok_) return false;
        const float alpha = 1.0f, beta = 0.0f;
        // rocblas_operation_transpose=112, none=111, f16_r=150, f32_r=151, algo_standard=0
        const int st = hipblas_gemm_ex_(
            hipblas_handle_, 112, 111,
            static_cast<int>(rows), static_cast<int>(m), static_cast<int>(cols),
            &alpha,
            w_f16, 150, static_cast<int>(cols),
            x_f16, 150, static_cast<int>(cols),
            &beta,
            out, 151, static_cast<int>(rows),
            out, 151, static_cast<int>(rows),
            151, 0, 0, 0);
        if (st != 0) {
            static bool warned = false;
            if (!warned) { std::fprintf(stderr, "rocblas_gemm_ex failed with status=%d\n", st); warned = true; }
        }
        return st == 0;
    }

    struct HipblasLtAlgo {
        uint8_t data[16] = {0};
        size_t max_workspace_bytes = 0;
    };
    struct HipblasLtHeuristicResult {
        HipblasLtAlgo algo;
        size_t workspaceSize = 0;
        int state = 0;
        float wavesCount = 1.0f;
        int reserved[4] = {0};
    };

    using lt_create_fn = int (*)(void **);
    using lt_destroy_fn = int (*)(void *);
    using lt_layout_create_fn = int (*)(void **, int, uint64_t, uint64_t, int64_t);
    using lt_layout_destroy_fn = int (*)(void *);
    using lt_desc_create_fn = int (*)(void **, int, int);
    using lt_desc_destroy_fn = int (*)(void *);
    using lt_desc_set_attr_fn = int (*)(void *, int, const void *, size_t);
    using lt_pref_create_fn = int (*)(void **);
    using lt_pref_destroy_fn = int (*)(void *);
    using lt_pref_set_attr_fn = int (*)(void *, int, const void *, size_t);
    using lt_get_heuristic_fn = int (*)(void *, void *, void *, void *, void *, void *, void *, int,
                                        HipblasLtHeuristicResult *, int *);
    using lt_matmul_fn = int (*)(void *, void *, const void *, const void *, void *,
                                 const void *, void *, const void *, const void *, void *,
                                 void *, void *, const HipblasLtAlgo *, void *, size_t, hipStream_t);

    void * hipblaslt_dll_ = nullptr;
    void * hipblaslt_handle_ = nullptr;
    void * hipblaslt_workspace_ = nullptr;
    size_t hipblaslt_ws_bytes_ = 16ULL * 1024 * 1024;
    lt_destroy_fn hipblaslt_destroy_ = nullptr;
    lt_layout_create_fn lt_layout_create_ = nullptr;
    lt_layout_destroy_fn lt_layout_destroy_ = nullptr;
    lt_desc_create_fn lt_desc_create_ = nullptr;
    lt_desc_destroy_fn lt_desc_destroy_ = nullptr;
    lt_desc_set_attr_fn lt_desc_set_attr_ = nullptr;
    lt_pref_create_fn lt_pref_create_ = nullptr;
    lt_pref_destroy_fn lt_pref_destroy_ = nullptr;
    lt_pref_set_attr_fn lt_pref_set_attr_ = nullptr;
    lt_get_heuristic_fn lt_get_heuristic_ = nullptr;
    lt_matmul_fn lt_matmul_ = nullptr;
    bool hipblaslt_ok_ = false;
    mutable std::unordered_map<uint64_t, HipblasLtHeuristicResult> lt_algo_cache_;

    void init_hipblaslt() {
#ifdef _WIN32
        if (!std::getenv("KATA_USE_HIPBLASLT")) return;
        HMODULE mod = static_cast<HMODULE>(load_rocm_dll(std::getenv("KATA_HIPBLASLT_PATH"), "hipblaslt.dll"));
        if (!mod) return;
        auto create_fn = reinterpret_cast<lt_create_fn>(GetProcAddress(mod, "hipblasLtCreate"));
        auto destroy_fn = reinterpret_cast<lt_destroy_fn>(GetProcAddress(mod, "hipblasLtDestroy"));
        lt_layout_create_ = reinterpret_cast<lt_layout_create_fn>(GetProcAddress(mod, "hipblasLtMatrixLayoutCreate"));
        lt_layout_destroy_ = reinterpret_cast<lt_layout_destroy_fn>(GetProcAddress(mod, "hipblasLtMatrixLayoutDestroy"));
        lt_desc_create_ = reinterpret_cast<lt_desc_create_fn>(GetProcAddress(mod, "hipblasLtMatmulDescCreate"));
        lt_desc_destroy_ = reinterpret_cast<lt_desc_destroy_fn>(GetProcAddress(mod, "hipblasLtMatmulDescDestroy"));
        lt_desc_set_attr_ = reinterpret_cast<lt_desc_set_attr_fn>(GetProcAddress(mod, "hipblasLtMatmulDescSetAttribute"));
        lt_pref_create_ = reinterpret_cast<lt_pref_create_fn>(GetProcAddress(mod, "hipblasLtMatmulPreferenceCreate"));
        lt_pref_destroy_ = reinterpret_cast<lt_pref_destroy_fn>(GetProcAddress(mod, "hipblasLtMatmulPreferenceDestroy"));
        lt_pref_set_attr_ = reinterpret_cast<lt_pref_set_attr_fn>(GetProcAddress(mod, "hipblasLtMatmulPreferenceSetAttribute"));
        lt_get_heuristic_ = reinterpret_cast<lt_get_heuristic_fn>(GetProcAddress(mod, "hipblasLtMatmulAlgoGetHeuristic"));
        lt_matmul_ = reinterpret_cast<lt_matmul_fn>(GetProcAddress(mod, "hipblasLtMatmul"));
        if (!create_fn || !destroy_fn || !lt_layout_create_ || !lt_layout_destroy_ ||
            !lt_desc_create_ || !lt_desc_destroy_ || !lt_desc_set_attr_ ||
            !lt_pref_create_ || !lt_pref_destroy_ || !lt_pref_set_attr_ ||
            !lt_get_heuristic_ || !lt_matmul_) {
            FreeLibrary(mod);
            return;
        }
        void * h = nullptr;
        if (create_fn(&h) != 0 || !h) {
            FreeLibrary(mod);
            return;
        }
        if (hipMalloc(&hipblaslt_workspace_, hipblaslt_ws_bytes_) != hipSuccess) {
            destroy_fn(h);
            FreeLibrary(mod);
            return;
        }
        hipblaslt_dll_ = mod;
        hipblaslt_handle_ = h;
        hipblaslt_destroy_ = destroy_fn;
        hipblaslt_ok_ = true;
#endif
    }

    bool run_hipblaslt_gemm_f16_f32(const void * w_f16, const void * x_f16, float * out,
                                    size_t rows, size_t m, size_t cols) const {
        if (!hipblaslt_ok_) return false;
        void * matmul_desc = nullptr;
        void * a_desc = nullptr;
        void * b_desc = nullptr;
        void * c_desc = nullptr;
        // HIPBLAS_COMPUTE_32F=2, HIP_R_32F=0, HIP_R_16F=2, HIPBLAS_OP_N=111, HIPBLAS_OP_T=112
        if (lt_desc_create_(&matmul_desc, 2, 0) != 0) return false;
        const int op_t = 112, op_n = 111;
        lt_desc_set_attr_(matmul_desc, 0, &op_t, sizeof(op_t));
        lt_desc_set_attr_(matmul_desc, 1, &op_n, sizeof(op_n));
        if (lt_layout_create_(&a_desc, 2, cols, rows, static_cast<int64_t>(cols)) != 0 ||
            lt_layout_create_(&b_desc, 2, cols, m, static_cast<int64_t>(cols)) != 0 ||
            lt_layout_create_(&c_desc, 0, rows, m, static_cast<int64_t>(rows)) != 0) {
            if (a_desc) lt_layout_destroy_(a_desc);
            if (b_desc) lt_layout_destroy_(b_desc);
            if (c_desc) lt_layout_destroy_(c_desc);
            lt_desc_destroy_(matmul_desc);
            return false;
        }

        const uint64_t key = (static_cast<uint64_t>(rows) << 40) ^ (static_cast<uint64_t>(cols) << 20) ^ static_cast<uint64_t>(m);
        auto it = lt_algo_cache_.find(key);
        if (it == lt_algo_cache_.end()) {
            void * pref = nullptr;
            HipblasLtHeuristicResult res {};
            int ret_cnt = 0;
            if (lt_pref_create_(&pref) == 0) {
                const uint64_t max_ws = hipblaslt_ws_bytes_;
                lt_pref_set_attr_(pref, 1, &max_ws, sizeof(max_ws));
                lt_get_heuristic_(hipblaslt_handle_, matmul_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &ret_cnt);
                lt_pref_destroy_(pref);
            }
            if (ret_cnt > 0 && res.state == 0) {
                it = lt_algo_cache_.emplace(key, res).first;
            }
        }
        const float alpha = 1.0f, beta = 0.0f;
        const HipblasLtAlgo * algo_ptr = (it != lt_algo_cache_.end()) ? &it->second.algo : nullptr;
        const size_t ws_bytes = (it != lt_algo_cache_.end()) ? it->second.workspaceSize : 0;
        const int st = lt_matmul_(hipblaslt_handle_, matmul_desc,
                                  &alpha, w_f16, a_desc,
                                  x_f16, b_desc,
                                  &beta, out, c_desc,
                                  out, c_desc,
                                  algo_ptr,
                                  ws_bytes > 0 ? hipblaslt_workspace_ : nullptr, ws_bytes,
                                  stream_);
        lt_layout_destroy_(a_desc);
        lt_layout_destroy_(b_desc);
        lt_layout_destroy_(c_desc);
        lt_desc_destroy_(matmul_desc);
        return st == 0;
    }
};

} // namespace

const Backend * hip_backend_if_available() {
    static const HipBackend hip;
    return hip.available() ? &hip : nullptr;
}

} // namespace kata
