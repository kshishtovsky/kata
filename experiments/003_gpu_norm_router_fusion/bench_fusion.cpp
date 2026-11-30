// EXP-003: GPU Kernel Fusions & 1-CU Bottleneck Fixes
// 1) add_rms_norm_q8_K_wave32 (1 barrier total, zero-LDS wave32 quantize)
// 2) moe_topk_prepare_wave (64 threads, no local-memory s_probs[256] spill)
// 3) fused qk_rms_norm_rope (4 launches -> 1 launch per attn layer)
// 4) fused shortconv_step_q8_K (eliminates 30 quantize_q8_K launches + global round-trip)
// 5) gpu_argmax_128k (512KB D2H -> 4B D2H)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>

#include "kata/quant.h"
#include "kata/types.h"
#include "src/hip/hip_kernels.h"

namespace {
using Clock = std::chrono::steady_clock;

// 1. Wave32 add_rms_norm_q8_K: 256 threads (8 waves), 1 __syncthreads() total!
// After RMS norm, each of the 8 waves quantizes one 256-element block_q8_K (8 elems/lane)
// using pure wave32 __shfl_xor_sync — ZERO LDS, ZERO barriers in the quantize phase!
__global__ void add_rms_norm_q8_K_wave32(float * __restrict__ x_inout,
                                         const float * __restrict__ add_src,
                                         const float * __restrict__ w,
                                         float * __restrict__ out_f32,
                                         kata::block_q8_K * __restrict__ out_q8_K,
                                         size_t cols, float eps) {
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31

    float sum_sq = 0.0f;
    for (size_t c = static_cast<size_t>(tid); c < cols; c += 256) {
        float v = x_inout[c];
        if (add_src) {
            v += add_src[c];
            x_inout[c] = v;
        }
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffull, sum_sq, off);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[wave] = sum_sq;
    __syncthreads();

    float tot = s_warp[lane & 7];
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffull, tot, off);
    const float inv_rms = rsqrtf(tot / static_cast<float>(cols) + eps);

    // Each wave quantizes blocks bi = wave, wave + 8, ...
    const size_t nb = cols / kata::QK_K;
    for (size_t bi = static_cast<size_t>(wave); bi < nb; bi += 8) {
        // 32 lanes x 8 elements = 256 elements.
        // Assign lane `l` to elements `l*8 + 0..7`? Wait: contiguous 8 elements per lane
        // means 2 lanes = 16 elements = 1 bsum! That makes bsum reduction trivial!
        const size_t base = bi * kata::QK_K + static_cast<size_t>(lane) * 8;
        float vals[8];
        float amax = 0.0f;
        float maxv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = (x_inout[base + k] * inv_rms) * (w ? w[base + k] : 1.0f);
            vals[k] = v;
            if (out_f32) out_f32[base + k] = v;
            const float av = fabsf(v);
            if (av > amax) { amax = av; maxv = v; }
        }
        // Wave32 max-abs reduction
        for (int off = 16; off > 0; off >>= 1) {
            const float o_amax = __shfl_xor_sync(0xffffffffull, amax, off);
            const float o_maxv = __shfl_xor_sync(0xffffffffull, maxv, off);
            if (o_amax > amax) { amax = o_amax; maxv = o_maxv; }
        }
        if (amax == 0.0f) {
            if (lane == 0) out_q8_K[bi].d = 0.0f;
            *reinterpret_cast<int2 *>(out_q8_K[bi].qs + lane * 8) = make_int2(0, 0);
            if (lane < 16) out_q8_K[bi].bsums[lane] = 0;
            continue;
        }
        const float iscale = -127.0f / maxv;
        int8_t q8[8];
        int sum8 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = __float2int_rn(iscale * vals[k]);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            q8[k] = static_cast<int8_t>(q);
            sum8 += q;
        }
        // Write 8 bytes in one 64-bit store
        uint64_t packed = 0;
        __builtin_memcpy(&packed, q8, 8);
        *reinterpret_cast<uint64_t *>(out_q8_K[bi].qs + lane * 8) = packed;
        // Pair of adjacent lanes (2*g, 2*g+1) forms 16 elements = bsums[g]
        const int pair_sum = sum8 + __shfl_xor_sync(0xffffffffull, sum8, 1);
        if ((lane & 1) == 0) out_q8_K[bi].bsums[lane >> 1] = static_cast<int16_t>(pair_sum);
        if (lane == 0) out_q8_K[bi].d = 1.0f / iscale;
    }
}

// 2. Parallel 64-thread (2-wave) moe_topk_prepare_wave (no s_probs[256] stack spill!)
struct MoeDevScratchTest {
    float logits[256];
    const void * w_gu[32];
    const void * x_gu[32];
    float * out_gu[32];
    const void * w_d[16];
    const void * x_d[16];
    float * out_d[16];
    float weights[16];
};

__global__ void moe_topk_prepare_wave(size_t n_expert, size_t n_expert_used,
                                      size_t n_embd, size_t n_ff_exp,
                                      bool sigmoid_gate,
                                      const float * __restrict__ exp_probs_b,
                                      const void * const * __restrict__ exp_gate_ptrs,
                                      const void * const * __restrict__ exp_up_ptrs,
                                      const void * const * __restrict__ exp_down_ptrs,
                                      const void * d_aq,
                                      float * d_gu, float * d_down, void * d_aq_down,
                                      MoeDevScratchTest * sc) {
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    float p = 0.0f;
    float biased = -1e38f;
    if (tid < static_cast<int>(n_expert)) {
        const float l = sc->logits[tid];
        p = sigmoid_gate ? (1.0f / (1.0f + expf(-l))) : l;
        biased = p + exp_probs_b[tid];
    }
    __shared__ float s_p[64], s_b[64];
    s_p[tid] = p;
    s_b[tid] = biased;
    __syncthreads();

    if (tid < 32) {
        float wsum = 0.0f;
        const size_t aq_d_stride = (n_ff_exp / kata::QK_K) * sizeof(kata::block_q8_K);
        for (size_t i = 0; i < n_expert_used; ++i) {
            // Compare tid (0..31) vs tid+32
            float v0 = s_b[tid], v1 = s_b[tid + 32];
            int idx = (v1 > v0) ? (tid + 32) : tid;
            float val = (v1 > v0) ? v1 : v0;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffull, val, off);
                int oi = __shfl_xor_sync(0xffffffffull, idx, off);
                if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
            }
            if (tid == 0) {
                s_b[idx] = -1e38f;
                const float wi = s_p[idx];
                sc->weights[i] = wi;
                wsum += wi;
                sc->w_gu[2 * i] = exp_gate_ptrs[idx];
                sc->w_gu[2 * i + 1] = exp_up_ptrs[idx];
                sc->out_gu[2 * i] = d_gu + (2 * i) * n_ff_exp;
                sc->out_gu[2 * i + 1] = d_gu + (2 * i + 1) * n_ff_exp;
                sc->x_gu[2 * i] = d_aq;
                sc->x_gu[2 * i + 1] = d_aq;
                sc->w_d[i] = exp_down_ptrs[idx];
                sc->out_d[i] = d_down + i * n_embd;
                sc->x_d[i] = static_cast<const char *>(d_aq_down) + i * aq_d_stride;
            }
        }
        if (tid == 0) {
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
            const float inv = 1.0f / wsum;
            for (size_t i = 0; i < n_expert_used; ++i) sc->weights[i] *= inv;
        }
    }
}

// 3. Fused Q+K rms_norm + rope in ONE kernel launch (40 blocks: 32 Q heads + 8 K heads)
__global__ void qk_rms_norm_rope_fused(float * __restrict__ q, float * __restrict__ k,
                                       const float * __restrict__ q_norm_w,
                                       const float * __restrict__ k_norm_w,
                                       size_t n_q_heads, size_t n_k_heads, size_t head_dim,
                                       size_t pos, float theta_base, float eps) {
    const size_t h = blockIdx.x;
    const bool is_q = (h < n_q_heads);
    float * vec = is_q ? (q + h * head_dim) : (k + (h - n_q_heads) * head_dim);
    const float * nw = is_q ? q_norm_w : k_norm_w;
    const size_t half = head_dim >> 1;
    const size_t lane = threadIdx.x & 31; // head_dim == 64 -> 32 lanes handle (i, i+32)

    float v0 = vec[lane];
    float v1 = vec[lane + half];
    float ssq = v0 * v0 + v1 * v1;
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xffffffffull, ssq, off);
    const float inv_rms = rsqrtf(ssq / static_cast<float>(head_dim) + eps);
    v0 *= inv_rms * nw[lane];
    v1 *= inv_rms * nw[lane + half];

    const float exp_val = -2.0f * static_cast<float>(lane) / static_cast<float>(head_dim);
    const float freq = powf(theta_base, exp_val);
    const float ang = static_cast<float>(pos) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    vec[lane]        = v0 * c - v1 * s;
    vec[lane + half] = v0 * s + v1 * c;
}

// 4. Fused shortconv_step + quantize_q8_K (eliminates 30 quantize_q8_K launches + global d_spr round-trip)
__global__ void shortconv_step_q8_K(const float * __restrict__ b,
                                    const float * __restrict__ c,
                                    const float * __restrict__ x,
                                    float * __restrict__ hist,
                                    const float * __restrict__ kern,
                                    size_t d_conv, size_t nc,
                                    kata::block_q8_K * __restrict__ out_q8_K) {
    const size_t bi = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const size_t col = bi * kata::QK_K + static_cast<size_t>(tid);
    float out_v = 0.0f;
    if (col < nc) {
        const float bx = b[col] * x[col];
        const float * kw = kern + col * (d_conv + 1);
        float acc = bx * kw[d_conv];
        if (d_conv == 2) {
            const float h0 = hist[col];
            const float h1 = hist[nc + col];
            acc += h0 * kw[0] + h1 * kw[1];
            hist[col] = h1;
            hist[nc + col] = bx;
        } else {
            for (size_t d = 0; d < d_conv; ++d) {
                const float hd = hist[d * nc + col];
                acc += hd * kw[d];
                if (d + 1 < d_conv) hist[d * nc + col] = hist[(d + 1) * nc + col];
            }
            if (d_conv > 0) hist[(d_conv - 1) * nc + col] = bx;
        }
        out_v = c[col] * acc;
    }

    // Quantize 256 elements in block `bi` using LDS (1 barrier)
    __shared__ float s_abs[256], s_val[256];
    __shared__ int s_qs[256];
    s_abs[tid] = fabsf(out_v);
    s_val[tid] = out_v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_abs[tid + s] > s_abs[tid]) {
            s_abs[tid] = s_abs[tid + s];
            s_val[tid] = s_val[tid + s];
        }
        __syncthreads();
    }
    const float amax = s_abs[0];
    const float maxv = s_val[0];
    if (amax == 0.0f) {
        if (tid == 0) out_q8_K[bi].d = 0.0f;
        out_q8_K[bi].qs[tid] = 0;
        if (tid < 16) out_q8_K[bi].bsums[tid] = 0;
        return;
    }
    const float iscale = -127.0f / maxv;
    int q = __float2int_rn(iscale * out_v);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    out_q8_K[bi].qs[tid] = static_cast<int8_t>(q);
    s_qs[tid] = q;
    __syncthreads();
    if (tid < 16) {
        int bsum = 0;
        const int base = tid * 16;
        for (int k = 0; k < 16; ++k) bsum += s_qs[base + k];
        out_q8_K[bi].bsums[tid] = static_cast<int16_t>(bsum);
    }
    if (tid == 0) out_q8_K[bi].d = 1.0f / iscale;
    (void)wave; (void)lane;
}

// 5. GPU Argmax over 128k floats (2-stage: 128 blocks -> 1 block -> uint32_t out)
__global__ void argmax_stage1(const float * __restrict__ logits, size_t n,
                              float * __restrict__ blk_val, uint32_t * __restrict__ blk_idx) {
    float best_v = -1e38f;
    uint32_t best_i = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = static_cast<uint32_t>(i); }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffull, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffull, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[wave] = best_v; si[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? sv[lane] : -1e38f;
        uint32_t ix = (lane < 8) ? si[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffull, v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffull, ix, off);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = v; blk_idx[blockIdx.x] = ix; }
    }
}

__global__ void argmax_stage2(const float * __restrict__ blk_val, const uint32_t * __restrict__ blk_idx,
                              size_t n_blk, uint32_t * __restrict__ out_tok) {
    const int lane = threadIdx.x & 31;
    float v = -1e38f; uint32_t ix = 0;
    for (size_t i = lane; i < n_blk; i += 32) {
        if (blk_val[i] > v) { v = blk_val[i]; ix = blk_idx[i]; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffull, v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffull, ix, off);
        if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
    }
    if (lane == 0) *out_tok = ix;
}

double measure_ev(hipStream_t st, int reps, const std::function<void()> & fn) {
    for (int i = 0; i < 5; ++i) fn();
    (void)hipStreamSynchronize(st);
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    (void)hipEventRecord(e0, st);
    for (int i = 0; i < reps; ++i) fn();
    (void)hipEventRecord(e1, st);
    (void)hipEventSynchronize(e1);
    float ms = 0;
    (void)hipEventElapsedTime(&ms, e0, e1);
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    return static_cast<double>(ms) / reps;
}

} // namespace

int main() {
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    const size_t n_embd = 2048, n_head = 32, n_head_kv = 8, head_dim = 64, n_vocab = 128000;
    const size_t nb = n_embd / kata::QK_K;
    float * d_x, * d_add, * d_w, * d_f32_ref, * d_f32_new;
    kata::block_q8_K * d_aq_ref, * d_aq_new;
    (void)hipMalloc(&d_x, n_embd * 4); (void)hipMalloc(&d_add, n_embd * 4);
    (void)hipMalloc(&d_w, n_embd * 4); (void)hipMalloc(&d_f32_ref, n_embd * 4); (void)hipMalloc(&d_f32_new, n_embd * 4);
    (void)hipMalloc(&d_aq_ref, nb * sizeof(kata::block_q8_K)); (void)hipMalloc(&d_aq_new, nb * sizeof(kata::block_q8_K));

    std::vector<float> hx(n_embd), ha(n_embd), hw(n_embd);
    for (size_t i = 0; i < n_embd; ++i) {
        hx[i] = 0.1f * std::sin(static_cast<float>(i) * 0.13f);
        ha[i] = 0.05f * std::cos(static_cast<float>(i) * 0.07f);
        hw[i] = 1.0f + 0.01f * static_cast<float>(i % 19);
    }
    (void)hipMemcpy(d_x, hx.data(), n_embd * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_add, ha.data(), n_embd * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_w, hw.data(), n_embd * 4, hipMemcpyHostToDevice);

    // Correctness: add_rms_norm_q8_K_wave32 vs baseline
    float * d_x2; (void)hipMalloc(&d_x2, n_embd * 4);
    (void)hipMemcpy(d_x2, hx.data(), n_embd * 4, hipMemcpyHostToDevice);
    kata::hip_kernels::add_rms_norm_q8_K(st, d_x, d_add, d_w, d_f32_ref, d_aq_ref, n_embd, 1e-5f);
    hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x2, d_add, d_w, d_f32_new, d_aq_new, n_embd, 1e-5f);
    (void)hipStreamSynchronize(st);
    std::vector<kata::block_q8_K> aq_ref(nb), aq_new(nb);
    (void)hipMemcpy(aq_ref.data(), d_aq_ref, nb * sizeof(kata::block_q8_K), hipMemcpyDeviceToHost);
    (void)hipMemcpy(aq_new.data(), d_aq_new, nb * sizeof(kata::block_q8_K), hipMemcpyDeviceToHost);
    int q_diffs = 0; float max_d_diff = 0;
    for (size_t b = 0; b < nb; ++b) {
        max_d_diff = std::max(max_d_diff, std::fabs(aq_ref[b].d - aq_new[b].d));
        for (int k = 0; k < 256; ++k) if (std::abs(aq_ref[b].qs[k] - aq_new[b].qs[k]) > 1) ++q_diffs;
    }
    std::printf("add_rms_norm_q8_K_wave32 correctness: max_d_diff=%.3e, qs_diffs(>1)=%d\n", max_d_diff, q_diffs);

    // 1. Bench add_rms_norm_q8_K (x80)
    double norm_base = measure_ev(st, 20, [&]() {
        for (int i = 0; i < 80; ++i)
            kata::hip_kernels::add_rms_norm_q8_K(st, d_x, d_add, d_w, nullptr, d_aq_ref, n_embd, 1e-5f);
    });
    double norm_wave = measure_ev(st, 20, [&]() {
        for (int i = 0; i < 80; ++i)
            hipLaunchKernelGGL(add_rms_norm_q8_K_wave32, dim3(1), dim3(256), 0, st, d_x2, d_add, d_w, nullptr, d_aq_new, n_embd, 1e-5f);
    });

    // 2. Bench qk_rms_norm_rope (x10)
    float * d_q, * d_k, * d_qn, * d_kn;
    (void)hipMalloc(&d_q, n_head * head_dim * 4); (void)hipMalloc(&d_k, n_head_kv * head_dim * 4);
    (void)hipMalloc(&d_qn, head_dim * 4); (void)hipMalloc(&d_kn, head_dim * 4);
    double qk_base = measure_ev(st, 20, [&]() {
        for (int i = 0; i < 10; ++i) {
            kata::hip_kernels::rms_norm(st, d_q, d_qn, d_q, n_head, head_dim, 1e-5f);
            kata::hip_kernels::rms_norm(st, d_k, d_kn, d_k, n_head_kv, head_dim, 1e-5f);
            kata::hip_kernels::rope(st, d_q, n_head, head_dim, 100, 10000.0f, false, nullptr);
            kata::hip_kernels::rope(st, d_k, n_head_kv, head_dim, 100, 10000.0f, false, nullptr);
        }
    });
    double qk_fused = measure_ev(st, 20, [&]() {
        for (int i = 0; i < 10; ++i)
            hipLaunchKernelGGL(qk_rms_norm_rope_fused, dim3(n_head + n_head_kv), dim3(32), 0, st,
                               d_q, d_k, d_qn, d_kn, n_head, n_head_kv, head_dim, 100, 10000.0f, 1e-5f);
    });

    // 3. Bench shortconv_step + quantize_q8_K (x30)
    float * d_bcx, * d_hist, * d_ck, * d_spr;
    (void)hipMalloc(&d_bcx, 3 * n_embd * 4); (void)hipMalloc(&d_hist, 2 * n_embd * 4);
    (void)hipMalloc(&d_ck, 3 * n_embd * 4); (void)hipMalloc(&d_spr, n_embd * 4);
    double conv_base = measure_ev(st, 20, [&]() {
        for (int i = 0; i < 30; ++i) {
            kata::hip_kernels::shortconv_step(st, d_bcx, d_bcx + n_embd, d_bcx + 2 * n_embd, d_hist, d_ck, 2, n_embd, d_spr);
            kata::hip_kernels::quantize_q8_K(st, d_spr, d_aq_ref, n_embd);
        }
    });
    double conv_fused = measure_ev(st, 20, [&]() {
        for (int i = 0; i < 30; ++i)
            hipLaunchKernelGGL(shortconv_step_q8_K, dim3(nb), dim3(256), 0, st,
                               d_bcx, d_bcx + n_embd, d_bcx + 2 * n_embd, d_hist, d_ck, 2, n_embd, d_aq_new);
    });

    // 4. Bench GPU argmax + 4B D2H vs 512KB D2H + CPU argmax
    float * d_logits, * d_bval; uint32_t * d_bidx, * d_tok;
    (void)hipMalloc(&d_logits, n_vocab * 4);
    (void)hipMalloc(&d_bval, 128 * 4); (void)hipMalloc(&d_bidx, 128 * 4); (void)hipMalloc(&d_tok, 4);
    std::vector<float> h_logits(n_vocab, 0.0f);
    h_logits[42424] = 99.0f;
    (void)hipMemcpy(d_logits, h_logits.data(), n_vocab * 4, hipMemcpyHostToDevice);
    uint32_t h_tok = 0;
    auto wall_cpu_argmax = [&]() {
        (void)hipMemcpyAsync(h_logits.data(), d_logits, n_vocab * 4, hipMemcpyDeviceToHost, st);
        (void)hipStreamSynchronize(st);
        volatile size_t best = 0;
        for (size_t i = 1; i < n_vocab; ++i) if (h_logits[i] > h_logits[best]) best = i;
    };
    auto wall_gpu_argmax = [&]() {
        hipLaunchKernelGGL(argmax_stage1, dim3(128), dim3(256), 0, st, d_logits, n_vocab, d_bval, d_bidx);
        hipLaunchKernelGGL(argmax_stage2, dim3(1), dim3(32), 0, st, d_bval, d_bidx, 128, d_tok);
        (void)hipMemcpyAsync(&h_tok, d_tok, 4, hipMemcpyDeviceToHost, st);
        (void)hipStreamSynchronize(st);
    };
    for (int i = 0; i < 5; ++i) { wall_cpu_argmax(); wall_gpu_argmax(); }
    double ms_cpu_am = 0, ms_gpu_am = 0;
    for (int i = 0; i < 20; ++i) {
        auto t0 = Clock::now(); wall_cpu_argmax();
        ms_cpu_am += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        auto t1 = Clock::now(); wall_gpu_argmax();
        ms_gpu_am += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
    }
    ms_cpu_am /= 20.0; ms_gpu_am /= 20.0;

    std::printf("\n=== EXP-003 Results ===\n");
    std::printf("add_rms_norm_q8_K (x80): base=%.3f ms -> wave32=%.3f ms (-%.3f ms, %.2fx)\n",
                norm_base, norm_wave, norm_base - norm_wave, norm_base / norm_wave);
    std::printf("qk_norm+rope      (x10): base=%.3f ms -> fused =%.3f ms (-%.3f ms, %.2fx)\n",
                qk_base, qk_fused, qk_base - qk_fused, qk_base / qk_fused);
    std::printf("shortconv+q8_K    (x30): base=%.3f ms -> fused =%.3f ms (-%.3f ms, %.2fx)\n",
                conv_base, conv_fused, conv_base - conv_fused, conv_base / conv_fused);
    std::printf("argmax+D2H       (x1)  : cpu512K=%.3f ms -> gpu4B=%.3f ms (-%.3f ms, tok=%u)\n",
                ms_cpu_am, ms_gpu_am, ms_cpu_am - ms_gpu_am, h_tok);

    FILE * jf = std::fopen("E:/pet/kata/experiments/003_gpu_norm_router_fusion/results.json", "w");
    std::fprintf(jf, "{\n"
                     "  \"norm_base_ms\": %.3f, \"norm_wave32_ms\": %.3f,\n"
                     "  \"qk_base_ms\": %.3f, \"qk_fused_ms\": %.3f,\n"
                     "  \"conv_base_ms\": %.3f, \"conv_fused_ms\": %.3f,\n"
                     "  \"argmax_cpu_ms\": %.3f, \"argmax_gpu_ms\": %.3f\n"
                     "}\n",
                 norm_base, norm_wave, qk_base, qk_fused, conv_base, conv_fused, ms_cpu_am, ms_gpu_am);
    std::fclose(jf);
    return 0;
}
