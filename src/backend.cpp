#include "kata/backend.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "kata/attn.h"
#include "kata/cpu.h"
#include "kata/gemm.h"
#include "kata/gemv.h"
#include "kata/norm.h"
#include "kata/prefill.h"
#include "kata/quant.h"
#include "kata/rope.h"
#include "kata/shortconv.h"

namespace kata {

#ifdef KATA_HAS_HIP
const Backend * hip_backend_if_available();
#endif

namespace {

class CpuBufferImpl final : public DeviceBufferImpl {
public:
    explicit CpuBufferImpl(size_t bytes) : buf_(bytes, 0) {}

    void * data() const override {
        return const_cast<uint8_t *>(buf_.data());
    }
    size_t bytes() const override { return buf_.size(); }
    Device device() const override { return Device::Cpu; }

    void upload(const void * src, size_t n_bytes, size_t offset) override {
        if (offset + n_bytes > buf_.size()) {
            throw std::out_of_range("kata CpuBuffer: upload out of range");
        }
        if (n_bytes > 0) std::memcpy(buf_.data() + offset, src, n_bytes);
    }

    void download(void * dst, size_t n_bytes, size_t offset) const override {
        if (offset + n_bytes > buf_.size()) {
            throw std::out_of_range("kata CpuBuffer: download out of range");
        }
        if (n_bytes > 0) std::memcpy(dst, buf_.data() + offset, n_bytes);
    }

    void zero() override {
        std::fill(buf_.begin(), buf_.end(), uint8_t{0});
    }

private:
    std::vector<uint8_t> buf_;
};

// The CPU backend is the reference: it is selected whenever nothing faster is
// available, so it must be correct on every host, not just x86.
class CpuBackend final : public Backend {
public:
    const char * name() const override { return "cpu"; }
    Device device_kind() const override { return Device::Cpu; }
    bool available() const override { return true; }
    DeviceCaps device_caps() const override { return DeviceCaps{}; }

    DeviceBuffer alloc_buffer(size_t bytes) const override {
        return DeviceBuffer(std::make_unique<CpuBufferImpl>(bytes));
    }

    void synchronize() const override {}

    void rms_norm(const RmsNormArgs & a) const override {
        if (a.w_stride == 0) {
            kata::rms_norm(a.rows, a.cols, a.out, a.x, a.w, a.eps);
            return;
        }
        // Grouped per-row gamma: row r uses w + r * w_stride.
        for (size_t r = 0; r < a.rows; ++r) {
            kata::rms_norm(1, a.cols, a.out + r * a.cols, a.x + r * a.cols,
                           a.w + r * a.w_stride, a.eps);
        }
    }

    void rope(const RopeArgs & a) const override {
        kata::rope(a.n_heads, a.head_dim, a.x, a.pos, a.theta_base, a.interleaved);
    }

    void silu_mul(const SiluMulArgs & a) const override {
        for (size_t i = 0; i < a.n; ++i) {
            const float g = a.gate[i];
            a.out[i] = (g / (1.0f + std::exp(-g))) * a.up[i];
        }
    }

    void vec_add(const VecAddArgs & a) const override {
        for (size_t i = 0; i < a.n; ++i) a.dst[i] += a.src[i];
    }

    void quantize_q8_K(const float * src, void * dst_q8_K, size_t cols) const override {
        kata::quantize_row_q8_K(src, static_cast<block_q8_K *>(dst_q8_K), cols);
    }

    void rms_norm_q8_K(const float * x, const float * w, float * out_f32,
                       void * out_q8_K, size_t cols, float eps) const override {
        std::vector<float> tmp;
        float * f32 = out_f32;
        if (!f32) {
            tmp.resize(cols);
            f32 = tmp.data();
        }
        kata::rms_norm(1, cols, f32, x, w, eps);
        kata::quantize_row_q8_K(f32, static_cast<block_q8_K *>(out_q8_K), cols);
    }

    void add_rms_norm_q8_K(float * x_inout, const float * add_src, const float * w,
                           float * out_f32, void * out_q8_K, size_t cols, float eps) const override {
        for (size_t i = 0; i < cols; ++i) x_inout[i] += add_src[i];
        rms_norm_q8_K(x_inout, w, out_f32, out_q8_K, cols, eps);
    }

    void shortconv_step(const ShortconvStepArgs & a) const override {
        kata::shortconv_step(a.b, a.c, a.x, a.hist, a.kern, a.d_conv, a.nc, a.out);
    }

    void write_kv(const WriteKvArgs & a) const override {
        kata::write_kv_head_major(static_cast<float *>(a.k_cache), static_cast<float *>(a.v_cache),
                                  a.pos, a.n_ctx, a.n_kv_heads, a.head_dim, a.src_k, a.src_v);
    }

    void attn_decode(const AttnDecodeArgs & a) const override {
        AttnArgs args;
        args.q = a.q;
        args.k_cache = static_cast<const float *>(a.k_cache);
        args.v_cache = static_cast<const float *>(a.v_cache);
        args.n_kv = a.n_kv;
        args.n_heads = a.n_heads;
        args.n_kv_heads = a.n_kv_heads;
        args.head_dim = a.head_dim;
        args.scale = a.scale;
        args.out = a.out;
        args.stride_pos = a.head_dim;
        args.stride_head = a.n_ctx * a.head_dim;
        std::vector<float> scratch(attention_scratch_floats(args));
        kata::attention_decode(args, scratch.data());
    }

    void gemv_q4_K_q8_K(const GemvArgs & a) const override {
        gemv_q4_K_q8_K_best()(a.rows, a.cols, a.out, static_cast<const block_q4_K *>(a.w),
                              static_cast<const block_q8_K *>(a.x));
    }

    void gemv_q6_K_q8_K(const GemvArgs & a) const override {
        gemv_q6_K_q8_K_best()(a.rows, a.cols, a.out, static_cast<const block_q6_K *>(a.w),
                              static_cast<const block_q8_K *>(a.x));
    }

    void gemv_q4_K_q8_K_ptrs(const GemvPtrsArgs & a) const override {
        auto fn = gemv_q4_K_q8_K_best();
        for (size_t i = 0; i < a.count; ++i) {
            fn(a.rows, a.cols, a.out_ptrs[i],
               static_cast<const block_q4_K *>(a.w_ptrs[i]),
               static_cast<const block_q8_K *>(a.x_ptrs[i]));
        }
    }

    void gemv_q6_K_q8_K_ptrs(const GemvPtrsArgs & a) const override {
        auto fn = gemv_q6_K_q8_K_best();
        for (size_t i = 0; i < a.count; ++i) {
            fn(a.rows, a.cols, a.out_ptrs[i],
               static_cast<const block_q6_K *>(a.w_ptrs[i]),
               static_cast<const block_q8_K *>(a.x_ptrs[i]));
        }
    }

    void gemm_q4_K_q8_K(const GemmArgs & a) const override {
        kata::gemm_q4_K_q8_K(a.m, a.rows, a.cols, a.out, a.rows,
                             static_cast<const block_q4_K *>(a.w),
                             static_cast<const block_q8_K *>(a.x));
    }

    void gemm_q6_K_q8_K(const GemmArgs & a) const override {
        kata::gemm_q6_K_q8_K(a.m, a.rows, a.cols, a.out, a.rows,
                             static_cast<const block_q6_K *>(a.w),
                             static_cast<const block_q8_K *>(a.x));
    }

    void gemm_f32(const GemmArgs & a) const override {
        const float * w = static_cast<const float *>(a.w);
        const float * x = static_cast<const float *>(a.x);
        for (size_t r = 0; r < a.m; ++r) {
            kata::gemv_f32(a.rows, a.cols, a.out + r * a.rows, w, x + r * a.cols);
        }
    }

    void moe_gather_q8_K(const void * src_q8_K, void * dst_q8_K,
                         const uint32_t * tok_idx, size_t n_pairs, size_t cols) const override {
        const size_t nb = cols / QK_K;
        const auto * src = static_cast<const block_q8_K *>(src_q8_K);
        auto * dst = static_cast<block_q8_K *>(dst_q8_K);
        for (size_t p = 0; p < n_pairs; ++p) {
            std::memcpy(dst + p * nb, src + tok_idx[p] * nb, nb * sizeof(block_q8_K));
        }
    }

    void moe_scatter_add(const float * src_down, float * dst,
                         const uint32_t * tok_pair_idx, const float * tok_pair_w,
                         size_t m, size_t nu, size_t cols) const override {
        for (size_t t = 0; t < m; ++t) {
            float * d = dst + t * cols;
            for (size_t c = 0; c < cols; ++c) d[c] = 0.0f;
            for (size_t k = 0; k < nu; ++k) {
                const uint32_t p = tok_pair_idx[t * nu + k];
                if (p == UINT32_MAX) continue;
                const float w = tok_pair_w[t * nu + k];
                const float * s = src_down + p * cols;
                for (size_t c = 0; c < cols; ++c) d[c] += w * s[c];
            }
        }
    }

    void quantize_q8_K_rows(const float * src, void * dst_q8_K, size_t m, size_t cols) const override {
        const size_t nb = cols / QK_K;
        auto * dst = static_cast<block_q8_K *>(dst_q8_K);
        for (size_t r = 0; r < m; ++r) {
            kata::quantize_row_q8_K(src + r * cols, dst + r * nb, cols);
        }
    }

    void rope_batch(const RopeBatchArgs & a) const override {
        for (size_t r = 0; r < a.m; ++r) {
            kata::rope(a.n_heads, a.head_dim, a.x + r * a.n_heads * a.head_dim,
                       a.pos0 + r, a.theta_base, a.interleaved);
        }
    }

    void write_kv_batch(const WriteKvBatchArgs & a) const override {
        const size_t kv = a.n_kv_heads * a.head_dim;
        for (size_t r = 0; r < a.m; ++r) {
            kata::write_kv_head_major(static_cast<float *>(a.k_cache), static_cast<float *>(a.v_cache),
                                      a.pos0 + r, a.n_ctx, a.n_kv_heads, a.head_dim,
                                      a.src_k + r * kv, a.src_v + r * kv);
        }
    }

    void attn_prefill(const AttnPrefillArgs & a) const override {
        for (size_t r = 0; r < a.m; ++r) {
            AttnArgs aa{};
            aa.q = a.q + r * a.n_heads * a.head_dim;
            aa.k_cache = static_cast<const float *>(a.k_cache);
            aa.v_cache = static_cast<const float *>(a.v_cache);
            aa.n_kv = a.pos0 + r + 1;
            aa.n_heads = a.n_heads;
            aa.n_kv_heads = a.n_kv_heads;
            aa.head_dim = a.head_dim;
            aa.scale = a.scale;
            aa.out = a.out + r * a.n_heads * a.head_dim;
            aa.stride_pos = a.head_dim;
            aa.stride_head = a.n_ctx * a.head_dim;
            std::vector<float> scratch(attention_scratch_floats(aa));
            kata::attention_decode(aa, scratch.data());
        }
    }

    void shortconv_prefill(const ShortconvPrefillArgs & a) const override {
        for (size_t r = 0; r < a.m; ++r) {
            const float * row = a.bcx + r * 3 * a.nc;
            kata::shortconv_step(row, row + a.nc, row + 2 * a.nc, a.hist,
                                 a.kern, a.d_conv, a.nc, a.out + r * a.nc);
        }
    }

    void gemv_f32(const GemvF32Args & a) const override {
        kata::gemv_f32(a.rows, a.cols, a.out, a.w, a.x);
    }

    void moe_weighted_sum(const MoeWeightedSumArgs & a) const override {
        if (!a.add_to_dst) {
            for (size_t c = 0; c < a.cols; ++c) a.dst[c] = 0.0f;
        }
        for (size_t i = 0; i < a.count; ++i) {
            const float w = a.weights[i];
            const float * s = a.src_ptrs[i];
            for (size_t c = 0; c < a.cols; ++c) a.dst[c] += w * s[c];
        }
    }

    void moe_gpu_layer(const MoeGpuLayerArgs &) const override {
        throw std::runtime_error("kata CpuBackend: moe_gpu_layer is GPU-only");
    }

    DeviceGraph capture_graph(const std::function<void()> &) const override {
        throw std::runtime_error("kata CpuBackend: capture_graph is GPU-only");
    }

    void launch_graph(const DeviceGraph &) const override {
        throw std::runtime_error("kata CpuBackend: launch_graph is GPU-only");
    }
};

} // namespace

const Backend & cpu_backend() {
    static const CpuBackend cpu;
    return cpu;
}

const Backend * gpu_backend() {
#ifdef KATA_HAS_HIP
    return hip_backend_if_available();
#else
    return nullptr;
#endif
}

const Backend & backend() {
    return cpu_backend();
}

} // namespace kata
