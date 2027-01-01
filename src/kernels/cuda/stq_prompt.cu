// src/kernels/cuda/stq_prompt.cu - dense STQ-Trellis (PAIR1) prompt path (M = 1..kChunk):
//   - Default prompt mode Mxfp8All: block-scaled MXFP8 (mxf8f6f4) for both Attention and MLP;
//     Hybrid (FP16 Attention + MXFP8 MLP) and Fp16 (FP16->FP32 reference) are retained for parity tests.
//   - Fused FP32 RMS norm + gate/up Hadamard-128 + FP16 block scaling (Fp16 path).
//   - Row-invariant across M, chunk splits, and multi-GPU splits with zero persistent weight dequantization buffer.
#include "basalt/kernels/stq_dense.hpp"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if BASALT_CUDA_CC < 100
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp8.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

#if BASALT_CUDA_CC >= 100
std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Mxfp8All)};
#else
// No MXFP8 on sm_89: Hybrid is the FP16 path (f16 per-128-K-block partial accum, f32 outer accum) for every matrix.
std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Hybrid)};
#endif

// ---- FP32 RMS norm (same 1024-thread reduction order as glue.cu's ffn_end) -------------------------------------------

constexpr int kNormThreads = 1024;
constexpr int kNormHeld = 8;

__device__ __forceinline__ float block_sum_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kNormThreads) stq_rms_norm_f32_kernel(const float* x, const float* w, float eps,
                                                                        int width, float* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x, n = (width - tid + kNormThreads - 1) / kNormThreads;
    const float* xr = x + (size_t) blockIdx.x * (size_t) width;
    float* yr = out + (size_t) blockIdx.x * (size_t) width;
    float xv[kNormHeld], wv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kNormThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kNormThreads] : 0.f;
        if (j < n) ss += xv[j] * xv[j];
    }
    const float inv = 1.0f / sqrtf(block_sum_1024(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j)
        if (j < n) yr[tid + j * kNormThreads] = xv[j] * inv * wv[j];
}

// ---- Stage 1: prompt input Hadamard-128 + per-128-block FP16 scaling (coalesced K-block-major inv) -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                             const uint16_t* suh1, __half* hi, float* inv, int K,
                                                             int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    split128_hi_t(v, smax, hi, inv, m, t, M, K, b, (unsigned) i128);
}

// Fused FP32 RMS norm + gate/up input Hadamard-128 + FP16 block scaling (Fp16 mode Stage-3 fusion).
__global__ void __launch_bounds__(kNormThreads) stq_prompt_norm_fp16_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    __half* hi, float* inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
                const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                hi[row * (size_t) K + (size_t) blk * kHad + frag_pos(i128)] = __float2half_rn(vh * s);
                if (i128 == 0) {
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] =
                        nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2: fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM (64 rows x 128 tokens/CTA) ---------
// ACC_F16 = false: FP16->FP32 exact block accum; ACC_F16 = true: FP16->FP16 per-128-K-block partial accum
// folded into FP32 outer accum (overflow-proof because split128_hi_t scales amax <= 64).

struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    // Each matrix's codeword mask (0xFFFF for W16, 0x3FFFF for W18): a dual's two matrices may differ in window.
    uint32_t cw_mask, cw_mask1;
};

constexpr int kPromptWarps = 8;

template<int N>
struct StaticPromptPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.cw_mask, af);
    }
};

template<int KIND>
struct DynPromptPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, pp.cw_mask, af);
    }
};

template<class Policy, bool ACC_F16>
__device__ __forceinline__ void prompt_gemm_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                  uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;   // 0..1 (band-pair within the 64-row CTA tile)
    const int warp_m = warp & 3;    // 0..3 (32-token quarter within the 128-token CTA tile)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const PairParams pp{a.mult, a.mask0, a.mask1, (m == 0) ? a.cw_mask : a.cw_mask1};
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    // Preload stage-0 static weights via cp.async.cg before pdl_wait(); signal dependents only after the K-loop.
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            if constexpr (ACC_F16) {
                uint32_t dh0[4][2] = {};
                uint32_t dh1[4][2] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
                        lw.load(t0, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af, bv[g].x, bv[g].y);
                        lw.load(t1, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
                    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][0]));
                    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][1]));
                    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][0]));
                    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][1]));
                    rh0[g][0] = fmaf(p0a.x, s0, rh0[g][0]);
                    rh0[g][1] = fmaf(p0a.y, s1, rh0[g][1]);
                    rh0[g][2] = fmaf(p0b.x, s0, rh0[g][2]);
                    rh0[g][3] = fmaf(p0b.y, s1, rh0[g][3]);
                    rh1[g][0] = fmaf(p1a.x, s0, rh1[g][0]);
                    rh1[g][1] = fmaf(p1a.y, s1, rh1[g][1]);
                    rh1[g][2] = fmaf(p1b.x, s0, rh1[g][2]);
                    rh1[g][3] = fmaf(p1b.y, s1, rh1[g][3]);
                }
            } else {
                float dh0[4][4] = {};
                float dh1[4][4] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
                        lw.load(t0, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
                        lw.load(t1, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rh0[g][j] = fmaf(dh0[g][j], sc, rh0[g][j]);
                        rh1[g][j] = fmaf(dh1[g][j], sc, rh1[g][j]);
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}

template<class Policy, bool ACC_F16>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    prompt_gemm_stage<Policy, ACC_F16>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

// 2a variant: 128 rows x 128 tokens/CTA, 8 warps = 4 row bands (32 rows each) x 2 token pairs (64 tokens each).
// Each weight band is decoded by 2 warps per CTA instead of 4, and one decoded A fragment feeds 8 MMAs
// (2 token quarters x 4 groups) instead of 4.  Requires strip_rows % 128 == 0.
template<class Policy, bool ACC_F16>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm2a_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][4][256];   // 8 KiB (4 bands of 32 rows)
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 1;   // 0..3: 32-row band within the 128-row CTA tile
    const int warp_m = warp & 1;    // 0..1: pair of token quarters (2*warp_m, 2*warp_m+1)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 128;
    const int m = (int) blockIdx.x / n_tiles;
    const PairParams pp{a.mult, a.mask0, a.mask1, (m == 0) ? a.cw_mask : a.cw_mask1};
    const int block_n = (int) blockIdx.x % n_tiles;
    const int block_m = (int) blockIdx.y;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 4 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int wg = tid / n, wi = tid - wg * n;
    const bool wa = tid < 4 * n;
    const uint32_t* pt_wg = wbase + (size_t) (pb_base + wg) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (wa) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_wg + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][wg]) + wi, src_w + wi);
        }
    };
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;
    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    float rh[2][2][4][4] = {};   // [quarter][dh0/dh1][g][4]
    const int qbase[2] = {32 * (2 * warp_m), 32 * (2 * warp_m + 1)};

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            if constexpr (ACC_F16) {
                uint32_t dh[2][2][4][2] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[2][4];
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
#pragma unroll
                            for (int g = 0; g < 4; ++g) bv[q][g] = bsmem[stage][i][qbase[q] + 8 * g + gid][tig];
                        }
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
#pragma unroll
                            for (int g = 0; g < 4; ++g) mma16816_f16(dh[q][0][g], af, bv[q][g].x, bv[q][g].y);
                        }
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
#pragma unroll
                            for (int g = 0; g < 4; ++g) mma16816_f16(dh[q][1][g], af, bv[q][g].x, bv[q][g].y);
                        }
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int c0 = min(128 * block_m + qbase[q] + 8 * g + 2 * tig, a.M - 1);
                        const int c1 = min(128 * block_m + qbase[q] + 8 * g + 2 * tig + 1, a.M - 1);
                        const float s0 = __ldg(inv_b + c0);
                        const float s1 = __ldg(inv_b + c1);
                        const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh[q][0][g][0]));
                        const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh[q][0][g][1]));
                        const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh[q][1][g][0]));
                        const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh[q][1][g][1]));
                        rh[q][0][g][0] = fmaf(p0a.x, s0, rh[q][0][g][0]);
                        rh[q][0][g][1] = fmaf(p0a.y, s1, rh[q][0][g][1]);
                        rh[q][0][g][2] = fmaf(p0b.x, s0, rh[q][0][g][2]);
                        rh[q][0][g][3] = fmaf(p0b.y, s1, rh[q][0][g][3]);
                        rh[q][1][g][0] = fmaf(p1a.x, s0, rh[q][1][g][0]);
                        rh[q][1][g][1] = fmaf(p1a.y, s1, rh[q][1][g][1]);
                        rh[q][1][g][2] = fmaf(p1b.x, s0, rh[q][1][g][2]);
                        rh[q][1][g][3] = fmaf(p1b.y, s1, rh[q][1][g][3]);
                    }
                }
            } else {
                float dh[2][2][4][4] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[2][4];
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
#pragma unroll
                            for (int g = 0; g < 4; ++g) bv[q][g] = bsmem[stage][i][qbase[q] + 8 * g + gid][tig];
                        }
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
#pragma unroll
                            for (int g = 0; g < 4; ++g) mma16816(dh[q][0][g], af, bv[q][g].x, bv[q][g].y);
                        }
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
#pragma unroll
                            for (int g = 0; g < 4; ++g) mma16816(dh[q][1][g], af, bv[q][g].x, bv[q][g].y);
                        }
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int c0 = min(128 * block_m + qbase[q] + 8 * g + 2 * tig, a.M - 1);
                        const int c1 = min(128 * block_m + qbase[q] + 8 * g + 2 * tig + 1, a.M - 1);
                        const float s0 = __ldg(inv_b + c0);
                        const float s1 = __ldg(inv_b + c1);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sc = (j & 1) ? s1 : s0;
                            rh[q][0][g][j] = fmaf(dh[q][0][g][j], sc, rh[q][0][g][j]);
                            rh[q][1][g][j] = fmaf(dh[q][1][g][j], sc, rh[q][1][g][j]);
                        }
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 128 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int tb = 128 * block_m + qbase[q];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int c0 = tb + 8 * g + 2 * tig;
            const int c1 = c0 + 1;
            if (c0 < a.M) {
                om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh[q][0][g][0];
                om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh[q][0][g][2];
                om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh[q][1][g][0];
                om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh[q][1][g][2];
            }
            if (c1 < a.M) {
                om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh[q][0][g][1];
                om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh[q][0][g][3];
                om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh[q][1][g][1];
                om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh[q][1][g][3];
            }
        }
    }
}


// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + fused down input transform -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_kernel(const float* ug, const float* uu,
                                                                       const uint16_t* svh_g, const uint16_t* svh_u,
                                                                       int row0, int strip_rows, int total_rows, int M,
                                                                       float* y_f32, uint16_t* act_h,
                                                                       const uint16_t* down_suh, __half* down_hi,
                                                                       float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        split128_hi_t(dv, smax, down_hi, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x, threadIdx.x);
    }
}

void validate_prompt_mat(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) basalt::throw_invalid("stq_prompt: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        basalt::throw_invalid("stq_prompt: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        basalt::throw_invalid("stq_prompt: invalid PAIR1 rate_n");
    if (m.window != 16 && m.window != 18) basalt::throw_invalid("stq_prompt: window must be 16 or 18");
    if (m.window == 18 && (m.rate_n < 44 || m.rate_n > 64))
        basalt::throw_invalid("stq_prompt: W18 rate_n outside 44..64");
    if (M < 1 || M > sc.max_rows) basalt::throw_invalid("stq_prompt: M outside 1..max_rows");
}

template<bool ACC_F16>
void launch_prompt_gemm_t(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 blk(32 * kPromptWarps);
    // 2a kernel: 128-row CTA tiles, one decode feeds 8 MMAs. Same arithmetic order as the 64-row kernel
    // (bit-identical output per row); requires the call's strip_rows to be a multiple of 128.
    if (a.strip_rows % 128 == 0) {
        const dim3 grd2((unsigned) (a.n_mat * (a.strip_rows / 128)), (unsigned) ((a.M + 127) / 128));
        switch (a.n) {
            case 40: bk::launch_pdl(stq_prompt_gemm2a_kernel<StaticPromptPolicy<40>, ACC_F16>, grd2, blk, 0, st, a); break;
            case 48: bk::launch_pdl(stq_prompt_gemm2a_kernel<StaticPromptPolicy<48>, ACC_F16>, grd2, blk, 0, st, a); break;
            case 56: bk::launch_pdl(stq_prompt_gemm2a_kernel<StaticPromptPolicy<56>, ACC_F16>, grd2, blk, 0, st, a); break;
            case 64: bk::launch_pdl(stq_prompt_gemm2a_kernel<StaticPromptPolicy<64>, ACC_F16>, grd2, blk, 0, st, a); break;
            default:
                if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm2a_kernel<DynPromptPolicy<1>, ACC_F16>, grd2, blk, 0, st, a);
                else bk::launch_pdl(stq_prompt_gemm2a_kernel<DynPromptPolicy<2>, ACC_F16>, grd2, blk, 0, st, a);
                break;
        }
        check_cuda("stq_prompt_gemm2a");
        return;
    }
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<40>, ACC_F16>, grd, blk, 0, st, a); break;
        case 42: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<42>, ACC_F16>, grd, blk, 0, st, a); break;
        case 44: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<44>, ACC_F16>, grd, blk, 0, st, a); break;
        case 46: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<46>, ACC_F16>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<48>, ACC_F16>, grd, blk, 0, st, a); break;
        case 50: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<50>, ACC_F16>, grd, blk, 0, st, a); break;
        case 52: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<52>, ACC_F16>, grd, blk, 0, st, a); break;
        case 54: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<54>, ACC_F16>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<56>, ACC_F16>, grd, blk, 0, st, a); break;
        case 58: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<58>, ACC_F16>, grd, blk, 0, st, a); break;
        case 60: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<60>, ACC_F16>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<64>, ACC_F16>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<1>, ACC_F16>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<2>, ACC_F16>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm");
}

bool stq_prompt_use_acc_f16() {
#if BASALT_CUDA_CC < 100
    static const bool acc_f16 = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_ACC_F32");
        return !(v && v[0] == '1' && v[1] == '\0');
    }();
    return acc_f16;
#else
    return false;
#endif
}

void launch_prompt_gemm_fp16(const PromptGemmArgs& a, cudaStream_t st) {
    if (stq_prompt_use_acc_f16()) launch_prompt_gemm_t<true>(a, st);
    else launch_prompt_gemm_t<false>(a, st);
}

#if BASALT_CUDA_CC < 100
// ---- Ada sm_89: single-decode STQ PAIR1 -> row-major FP16 strip + cuBLAS FP16 GEMM ---------------------------------
// Eliminates the 64x redundant on-the-fly trellis decoding per 2048-token chunk in the fused kernel.
// Power-of-2 per-row activation scaling keeps max |x_fp16| <= 1.0 (K <= 8192) or <= 0.5 (K > 8192), so even
// worst-case |dot| <= 39,936 < 65,504 (overflow-proof for CUBLAS_COMPUTE_16F).

constexpr int kCublasMinM = 64;
constexpr size_t kCublasWBytesFull = 128u << 20;     // 19968x6656 (126.8 MiB) or 6656x19968 (126.8 MiB) in FP8
constexpr size_t kCublasUBytesFull = 160u << 20;     // 2 x 19968 x 2048 x sizeof(bf16) = 156 MiB
constexpr size_t kCublasWBytesCompact = 40u << 20;   // 2048x6656 (26 MiB) or 1024x19968 (39 MiB)
constexpr size_t kCublasUBytesCompact = 32u << 20;   // 2 x 2048 x 4096 x sizeof(bf16): keeps strip=2048 at kChunk=4096
constexpr size_t kCublasFullMinFreeBytes = 600ull << 20;
constexpr size_t kCublasWsBytes = 32u << 20;
constexpr int kCublasInvCap = 2 * 4096;
constexpr int kFp8MaxStripRows = 24576;
constexpr int kFp8MaxHeur = 8;

bool stq_prompt_use_cublas() {
    static const bool enabled = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_CUBLAS");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

bool stq_prompt_cublas_f32() {
    static const bool use_f32 = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_CUBLAS_F32");
        return (v && v[0] == '1' && v[1] == '\0');
    }();
    return use_f32;
}

bool stq_prompt_use_fp8() {
    static const bool use_fp8 = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_FP8");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return use_fp8;
}

bool stq_prompt_fp8_fast_accum() {
    static const bool fa = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_FP8_FAST_ACCUM");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return fa;
}

bool stq_prompt_fp8_autotune() {
    static const bool enabled = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_FP8_AUTOTUNE");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

bool stq_prompt_fp8_full() {
    static const bool full = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_FP8_FULL");
        return (v && v[0] == '1' && v[1] == '\0');
    }();
    return full;
}

size_t stq_prompt_fp8_w_bytes() {
    static const size_t bytes = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_FP8_W_MIB");
        if (v && v[0] != '\0') {
            const long mib = std::strtol(v, nullptr, 10);
            if (mib >= 8 && mib <= 256) return (size_t) mib << 20;
        }
        return kCublasWBytesCompact;
    }();
    return bytes;
}

int stq_prompt_fp8_strip_max(bool is_full) {
    static const int override_max = [] {
        const char* v = std::getenv("BASALT_STQ_PROMPT_FP8_STRIP_MAX");
        if (v && v[0] != '\0') {
            const long r = std::strtol(v, nullptr, 10);
            if (r >= 128 && r <= kFp8MaxStripRows) return (int) ((r / 128) * 128);
        }
        return 0;
    }();
    if (override_max > 0) return override_max;
    return is_full ? kFp8MaxStripRows : 2048;
}

struct Fp8AlgoEntry {
    int n, m, k, ldb;
    bool fast_accum;
    bool valid;
    cublasLtMatmulAlgo_t algo;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
};

struct CublasStqState {
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    __half* w_fp16 = nullptr;
    __half* u_fp16 = nullptr;
    float* inv_row = nullptr;
    void* ws = nullptr;
    size_t w_bytes = 0;
    size_t u_bytes = 0;
    Fp8AlgoEntry fp8_cache[64] = {};
    int fp8_cache_n = 0;
    bool failed = false;
    bool fp8_failed = false;

    void release() {
        for (int i = 0; i < fp8_cache_n; ++i) {
            if (fp8_cache[i].c_desc) cublasLtMatrixLayoutDestroy(fp8_cache[i].c_desc);
            if (fp8_cache[i].b_desc) cublasLtMatrixLayoutDestroy(fp8_cache[i].b_desc);
            if (fp8_cache[i].a_desc) cublasLtMatrixLayoutDestroy(fp8_cache[i].a_desc);
            if (fp8_cache[i].op) cublasLtMatmulDescDestroy(fp8_cache[i].op);
            fp8_cache[i] = {};
        }
        fp8_cache_n = 0;
        if (w_fp16) cudaFree(w_fp16);
        if (u_fp16) cudaFree(u_fp16);
        if (inv_row) cudaFree(inv_row);
        if (ws) cudaFree(ws);
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (handle) cublasDestroy(handle);
        w_fp16 = nullptr;
        u_fp16 = nullptr;
        inv_row = nullptr;
        ws = nullptr;
        w_bytes = 0;
        u_bytes = 0;
        lt_handle = nullptr;
        handle = nullptr;
    }
};

CublasStqState* get_cublas_state() {
    static std::mutex mu;
    static CublasStqState states[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    CublasStqState& s = states[dev];
    if (s.handle) return &s;
    if (s.failed) return nullptr;
    if (cublasCreate(&s.handle) != CUBLAS_STATUS_SUCCESS) {
        s.failed = true;
        return nullptr;
    }
    if (cublasLtCreate(&s.lt_handle) != CUBLAS_STATUS_SUCCESS) {
        s.lt_handle = nullptr;
        s.fp8_failed = true;
    }
    cublasSetMathMode(s.handle, CUBLAS_DEFAULT_MATH);
    cublasSetPointerMode(s.handle, CUBLAS_POINTER_MODE_HOST);
    if (cudaMalloc(&s.inv_row, (size_t) kCublasInvCap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.ws, kCublasWsBytes) != cudaSuccess) {
        cudaGetLastError();
        s.release();
        s.failed = true;
        return nullptr;
    }
    size_t free_b = 0, total_b = 0;
    bool got_full = false;
    if (stq_prompt_fp8_full() && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
        free_b >= kCublasFullMinFreeBytes) {
        if (cudaMalloc(&s.w_fp16, kCublasWBytesFull) == cudaSuccess &&
            cudaMalloc(&s.u_fp16, kCublasUBytesFull) == cudaSuccess) {
            s.w_bytes = kCublasWBytesFull;
            s.u_bytes = kCublasUBytesFull;
            got_full = true;
        } else {
            cudaGetLastError();
            if (s.w_fp16) { cudaFree(s.w_fp16); s.w_fp16 = nullptr; }
            if (s.u_fp16) { cudaFree(s.u_fp16); s.u_fp16 = nullptr; }
        }
    }
    if (!got_full) {
        const size_t w_compact = stq_prompt_fp8_w_bytes();
        if (cudaMalloc(&s.w_fp16, w_compact) != cudaSuccess ||
            cudaMalloc(&s.u_fp16, kCublasUBytesCompact) != cudaSuccess) {
            cudaGetLastError();
            s.release();
            s.failed = true;
            return nullptr;
        }
        s.w_bytes = w_compact;
        s.u_bytes = kCublasUBytesCompact;
    }
    return &s;
}

__device__ __forceinline__ float block_max_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) m = fmaxf(m, part[i]);
        total = m;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

template<int kHeld>
__global__ void __launch_bounds__(kNormThreads) stq_prompt_in_row_fp16_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    __half* out_fp16, float* inv_row, int K, int M) {
    __shared__ float sm[8][kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    float xv[kHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128);
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = norm_w ? (1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps)) : 1.0f;
    if (norm_w) {
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) xv[j] *= inv_rms * norm_w[(size_t) blk * kHad + (size_t) i128];
        }
    }
    const int target_exp = K > 8192 ? -1 : 0;
    const int n_mat = suh1 ? 2 : 1;
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = m == 0 ? suh0 : suh1;
        float vh[kHeld];
        float mx = 0.f;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            const bool live = blk < nb;
            const int idx = live ? (blk * kHad + i128) : 0;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float v = fwht128(live ? xv[j] * sv : 0.f, sm[grp], i128);
            vh[j] = v;
            if (live) mx = fmaxf(mx, fabsf(v));
        }
        const float amax = block_max_1024(mx);
        const bool nz = amax >= 0x1p-100f;
        const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = nz ? __uint_as_float((uint32_t) (127 + target_exp - ex) << 23) : 0.f;
        const size_t row = (size_t) m * (size_t) M + (size_t) t;
        __half* dst = out_fp16 + row * (size_t) K;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) dst[(size_t) blk * kHad + (size_t) i128] = __float2half_rn(vh[j] * s);
        }
        if (tid == 0) inv_row[row] = nz ? __uint_as_float((uint32_t) (127 + ex - target_exp) << 23) : 0.f;
    }
}

template<int kHeld>
__global__ void __launch_bounds__(kNormThreads) stq_rescale_blocks_to_row_fp16_kernel(
    __half* hi_down, const float* inv_down, float* inv_row_down, int K, int M) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    float vh[kHeld];
    float mx = 0.f;
    __half* row_p = hi_down + (size_t) t * (size_t) K;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = __half2float(row_p[(size_t) blk * kHad + (size_t) i128]) *
                            __ldg(inv_down + (size_t) blk * (size_t) M + (size_t) t);
            vh[j] = v;
            mx = fmaxf(mx, fabsf(v));
        } else {
            vh[j] = 0.f;
        }
    }
    const float amax = block_max_1024(mx);
    const bool nz = amax >= 0x1p-100f;
    const int target_exp = K > 8192 ? -1 : 0;
    const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = nz ? __uint_as_float((uint32_t) (127 + target_exp - ex) << 23) : 0.f;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) row_p[(size_t) blk * kHad + (size_t) i128] = __float2half_rn(vh[j] * s);
    }
    if (tid == 0) inv_row_down[t] = nz ? __uint_as_float((uint32_t) (127 + ex - target_exp) << 23) : 0.f;
}

template<class Policy>
__global__ void __launch_bounds__(256) stq_dequant_pair1_fp16_kernel(
    const uint32_t* __restrict__ w, __half* __restrict__ w_fp16, int K, int row0, int n, PairParams pp) {
    alignas(16) __shared__ uint32_t sh[32][68];   // 128 FP16 cols + 8-FP16 pad -> 16B aligned rows
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int bx = (int) blockIdx.x;
    const int b = (int) blockIdx.y;
    const int pb = (row0 >> 5) + bx;
    const int kt_n = K >> 4;
    const int kt = b * 8 + warp;
    const int W = n >> 1;
    const uint32_t* t0 = w + ((size_t) pb * (size_t) kt_n + (size_t) kt) * (size_t) n;
    const uint32_t* t1 = t0 + W;

    PromptGemmArgs dummy{};
    dummy.n = n;
    const typename Policy::LW lw = Policy::make(lane, n);
    uint32_t wv[Policy::LW::NW], af[4];

    // Band 0 (rows 0..15)
#pragma unroll
    for (int j = 0; j < Policy::LW::NW; ++j) wv[j] = __ldg(t0 + lw.idx[j]);
    Policy::frag(lw, wv, pp, af);
    const int col0 = 8 * warp + tig;
    sh[gid][col0] = af[0];
    sh[gid + 8][col0] = af[1];
    sh[gid][col0 + 4] = af[2];
    sh[gid + 8][col0 + 4] = af[3];

    // Band 1 (rows 16..31)
#pragma unroll
    for (int j = 0; j < Policy::LW::NW; ++j) wv[j] = __ldg(t1 + lw.idx[j]);
    Policy::frag(lw, wv, pp, af);
    sh[16 + gid][col0] = af[0];
    sh[24 + gid][col0] = af[1];
    sh[16 + gid][col0 + 4] = af[2];
    sh[24 + gid][col0 + 4] = af[3];

    __syncthreads();

    // 32 rows x 128 FP16 = 512 uint4 stores across 256 threads (2 stores/thread, fully coalesced).
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + tid;
        const int r = idx >> 4;
        const int q = idx & 15;
        const uint4 val = *reinterpret_cast<const uint4*>(&sh[r][4 * q]);
        *reinterpret_cast<uint4*>(w_fp16 + (size_t) (32 * bx + r) * (size_t) K + (size_t) b * 128u + (size_t) q * 8u) =
            val;
    }
}

void launch_dequant_pair1_fp16(const StqDenseMat& m, int row0, int strip_rows, __half* w_fp16, cudaStream_t st) {
    const PairRow pr = pair_row(m.rate_n);
    const PairParams pp{pr.mult, pr.mask0, pair_mask1_rot3(pr), pair_cw_mask(m.window)};
    const uint32_t* w = reinterpret_cast<const uint32_t*>(m.trellis);
    const dim3 grd((unsigned) (strip_rows / 32), (unsigned) (m.K / kHad));
    const dim3 blk(256);
    switch (m.rate_n) {
        case 40: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<40>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 42: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<42>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 44: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<44>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 46: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<46>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 48: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<48>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 50: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<50>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 52: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<52>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 54: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<54>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 56: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<56>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 58: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<58>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 60: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<60>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        case 64: stq_dequant_pair1_fp16_kernel<StaticPromptPolicy<64>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp); break;
        default:
            if (m.rate_n <= 42)
                stq_dequant_pair1_fp16_kernel<DynPromptPolicy<1>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp);
            else
                stq_dequant_pair1_fp16_kernel<DynPromptPolicy<2>><<<grd, blk, 0, st>>>(w, w_fp16, (int) m.K, row0, m.rate_n, pp);
            break;
    }
    check_cuda("stq_dequant_pair1_fp16");
}

__global__ void __launch_bounds__(kHad) stq_prompt_out_strip_fp16_kernel(
    const __half* __restrict__ u_fp16, const float* __restrict__ inv_row, const uint16_t* __restrict__ svh,
    float* __restrict__ y, int64_t ld_y, int row0, int strip_rows) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const float v = __half2float(u_fp16[(size_t) t * (size_t) strip_rows + (size_t) r_local]) * __ldg(inv_row + t);
    y[(size_t) t * (size_t) ld_y + (size_t) r] = fwht128(v, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[r]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_out_strip_f32_kernel(
    float* __restrict__ y, const float* __restrict__ inv_row, const uint16_t* __restrict__ svh,
    int64_t ld_y, int row0) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r = row0 + (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) r;
    *p = fwht128(*p * __ldg(inv_row + t), sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[r]));
}

template<bool U_FP16>
__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_cublas_kernel(
    const void* __restrict__ ug, const void* __restrict__ uu, const float* __restrict__ inv_g,
    const float* __restrict__ inv_u, const uint16_t* __restrict__ svh_g, const uint16_t* __restrict__ svh_u,
    int row0, int strip_rows, int total_rows, int M, float* y_f32, uint16_t* act_h,
    const uint16_t* down_suh, __half* down_hi, float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float raw_g = U_FP16 ? __half2float(static_cast<const __half*>(ug)[idx_s]) : static_cast<const float*>(ug)[idx_s];
    const float raw_u = U_FP16 ? __half2float(static_cast<const __half*>(uu)[idx_s]) : static_cast<const float*>(uu)[idx_s];
    const float gv = fwht128(raw_g * __ldg(inv_g + t), sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(raw_u * __ldg(inv_u + t), sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        const int tx = (int) threadIdx.x;
        const int warp = tx >> 5, lane = tx & 31;
        float mx = fabsf(dv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) smax[warp] = mx;
        __syncthreads();
        const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        const bool nz = amax >= 0x1p-100f;
        const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
        const int blk = (row0 / kHad) + (int) blockIdx.x;
        // Standard contiguous layout (not frag_pos) so down can read row-major FP16 after rescaling.
        down_hi[(size_t) t * (size_t) total_rows + (size_t) r] = __float2half_rn(dv * s);
        if (tx == 0) down_inv[(size_t) blk * (size_t) M + (size_t) t] = nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    }
}

void cublas_gemm_strip(CublasStqState& cs, const __half* w_fp16, const __half* x_fp16, void* y, int64_t ld_y,
                       int strip_rows, int M, int K, bool use_f32, cudaStream_t st) {
    cublasSetStream(cs.handle, st);
    cublasSetWorkspace(cs.handle, cs.ws, kCublasWsBytes);
    cublasStatus_t e;
    if (use_f32) {
        const float alpha = 1.0f, beta = 0.0f;
        e = cublasGemmEx(cs.handle, CUBLAS_OP_T, CUBLAS_OP_N, strip_rows, M, K, &alpha, w_fp16, CUDA_R_16F, K, x_fp16,
                         CUDA_R_16F, K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        const __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
        e = cublasGemmEx(cs.handle, CUBLAS_OP_T, CUBLAS_OP_N, strip_rows, M, K, &alpha, w_fp16, CUDA_R_16F, K, x_fp16,
                         CUDA_R_16F, K, &beta, y, CUDA_R_16F, (int) ld_y, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
    }
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("stq_prompt cublasGemmEx failed with status " + std::to_string((int) e));
}

void run_cublas_gemm(const StqDenseMat& m, const __half* x_fp16, const float* inv_row, float* y, int64_t ld_y, int M,
                     CublasStqState& cs, cudaStream_t st) {
    const int K = (int) m.K;
    const bool use_f32 = stq_prompt_cublas_f32();
    const int max_by_w = (int) (((cs.w_bytes / (2u * (size_t) K)) / 128u) * 128u);
    const int max_by_u = use_f32 ? 2048 : (int) (((cs.u_bytes / (2u * (size_t) M)) / 128u) * 128u);
    const int max_strip = std::max(128, std::min({2048, max_by_w, max_by_u}));
    for (int r0 = 0; r0 < (int) m.rows; r0 += max_strip) {
        const int strip = std::min(max_strip, (int) m.rows - r0);
        launch_dequant_pair1_fp16(m, r0, strip, cs.w_fp16, st);
        if (use_f32) {
            cublas_gemm_strip(cs, cs.w_fp16, x_fp16, y + r0, ld_y, strip, M, K, true, st);
            stq_prompt_out_strip_f32_kernel<<<dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0, st>>>(
                y, inv_row, m.svh, ld_y, r0);
        } else {
            cublas_gemm_strip(cs, cs.w_fp16, x_fp16, cs.u_fp16, strip, strip, M, K, false, st);
            stq_prompt_out_strip_fp16_kernel<<<dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0, st>>>(
                cs.u_fp16, inv_row, m.svh, y, ld_y, r0, strip);
        }
        check_cuda("stq_prompt_out_strip");
    }
}

void launch_prompt_in_row_fp16(const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0,
                               const uint16_t* suh1, __half* out_fp16, float* inv_row, int K, int M, cudaStream_t st) {
    if (K <= 8192)
        stq_prompt_in_row_fp16_kernel<8><<<dim3((unsigned) M), dim3(kNormThreads), 0, st>>>(
            x, x_bf16, norm_w, eps, suh0, suh1, out_fp16, inv_row, K, M);
    else if (K <= 24576)
        stq_prompt_in_row_fp16_kernel<24><<<dim3((unsigned) M), dim3(kNormThreads), 0, st>>>(
            x, x_bf16, norm_w, eps, suh0, suh1, out_fp16, inv_row, K, M);
    else
        throw std::invalid_argument("stq_prompt_in_row_fp16: K exceeds 24576");
    check_cuda("stq_prompt_in_row_fp16");
}

void run_cublas_swiglu_strips(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                              const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                              const uint16_t* down_suh, __half* down_hi, float* down_inv,
                              const StqPromptScratch& sc, CublasStqState& cs, cudaStream_t st) {
    const int K = (int) gate.K;
    const int F = (int) gate.rows;
    const bool use_f32 = stq_prompt_cublas_f32();
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    launch_prompt_in_row_fp16(x, x_bf16, norm_w, eps, gate.suh, up.suh, hi_in, cs.inv_row, K, M, st);
    const int max_by_w = (int) (((cs.w_bytes / (2u * (size_t) K)) / 128u) * 128u);
    const int max_by_u = use_f32 ? StqPromptScratch::kStripRows
                                 : (int) (((cs.u_bytes / (4u * (size_t) M)) / 128u) * 128u);
    const int max_strip = std::max(128, std::min({StqPromptScratch::kStripRows, max_by_w, max_by_u}));
    const __half* x_g = hi_in;
    const __half* x_u = hi_in + (size_t) M * (size_t) K;
    const float* inv_g = cs.inv_row;
    const float* inv_u = cs.inv_row + M;
    for (int f0 = 0; f0 < F; f0 += max_strip) {
        const int strip = std::min(max_strip, F - f0);
        void* ug = use_f32 ? static_cast<void*>(sc.u_gu) : static_cast<void*>(cs.u_fp16);
        void* uu = use_f32 ? static_cast<void*>(sc.u_gu + (size_t) M * (size_t) strip)
                           : static_cast<void*>(cs.u_fp16 + (size_t) M * (size_t) strip);
        launch_dequant_pair1_fp16(gate, f0, strip, cs.w_fp16, st);
        cublas_gemm_strip(cs, cs.w_fp16, x_g, ug, strip, strip, M, K, use_f32, st);
        launch_dequant_pair1_fp16(up, f0, strip, cs.w_fp16, st);
        cublas_gemm_strip(cs, cs.w_fp16, x_u, uu, strip, strip, M, K, use_f32, st);
        const dim3 grd((unsigned) (strip / kHad), (unsigned) M);
        if (use_f32)
            stq_prompt_swiglu_strip_cublas_kernel<false><<<grd, dim3(kHad), 0, st>>>(
                ug, uu, inv_g, inv_u, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        else
            stq_prompt_swiglu_strip_cublas_kernel<true><<<grd, dim3(kHad), 0, st>>>(
                ug, uu, inv_g, inv_u, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip_cublas");
    }
}

void run_cublas_down(const StqDenseMat& down, __half* hi_down, const float* inv_down, float* y, int64_t ld_y, int M,
                     CublasStqState& cs, cudaStream_t st) {
    const int F = (int) down.K;
    if (F <= 8192)
        stq_rescale_blocks_to_row_fp16_kernel<8><<<dim3((unsigned) M), dim3(kNormThreads), 0, st>>>(
            hi_down, inv_down, cs.inv_row, F, M);
    else if (F <= 24576)
        stq_rescale_blocks_to_row_fp16_kernel<24><<<dim3((unsigned) M), dim3(kNormThreads), 0, st>>>(
            hi_down, inv_down, cs.inv_row, F, M);
    else
        throw std::invalid_argument("stq_rescale_blocks_to_row_fp16: K exceeds 24576");
    check_cuda("stq_rescale_blocks_to_row_fp16");
    run_cublas_gemm(down, hi_down, cs.inv_row, y, ld_y, M, cs, st);
}

// ---- Ada sm_89: single-decode STQ PAIR1 -> E4M3 FP8 strip + cublasLtMatmul (BF16 out) -------------------------------
// Exact weight scale 64.0f maps PAIR1 |w| <= 4.0 to |w * 64| <= 256 < 448 (E4M3 normal range).
// Per-token activation scale 448.0f / amax uses full E4M3 dynamic range.

constexpr float kFp8WeightScale = 64.0f;
constexpr float kFp8InvWeightScale = 1.0f / 64.0f;
constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ uint16_t pack_h2_to_fp8x2(uint32_t af, __half2 sc) {
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&af), sc);
    return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3);
}

template<class Policy>
__global__ void __launch_bounds__(256) stq_dequant_pair1_fp8_kernel(
    const uint32_t* __restrict__ w, uint8_t* __restrict__ w_fp8, int K, int row0, int n, PairParams pp) {
    alignas(16) __shared__ uint16_t sh[32][72];   // 128 FP8 cols + 16-byte pad -> 16B aligned rows
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int bx = (int) blockIdx.x;
    const int b = (int) blockIdx.y;
    const int pb = (row0 >> 5) + bx;
    const int kt_n = K >> 4;
    const int kt = b * 8 + warp;
    const int W = n >> 1;
    const uint32_t* t0 = w + ((size_t) pb * (size_t) kt_n + (size_t) kt) * (size_t) n;
    const uint32_t* t1 = t0 + W;

    const __half2 sc = __float2half2_rn(kFp8WeightScale);
    const typename Policy::LW lw = Policy::make(lane, n);
    uint32_t wv[Policy::LW::NW], af[4];

    // Band 0 (rows 0..15)
#pragma unroll
    for (int j = 0; j < Policy::LW::NW; ++j) wv[j] = __ldg(t0 + lw.idx[j]);
    Policy::frag(lw, wv, pp, af);
    const int col0 = 8 * warp + tig;
    sh[gid][col0] = pack_h2_to_fp8x2(af[0], sc);
    sh[gid + 8][col0] = pack_h2_to_fp8x2(af[1], sc);
    sh[gid][col0 + 4] = pack_h2_to_fp8x2(af[2], sc);
    sh[gid + 8][col0 + 4] = pack_h2_to_fp8x2(af[3], sc);

    // Band 1 (rows 16..31)
#pragma unroll
    for (int j = 0; j < Policy::LW::NW; ++j) wv[j] = __ldg(t1 + lw.idx[j]);
    Policy::frag(lw, wv, pp, af);
    sh[16 + gid][col0] = pack_h2_to_fp8x2(af[0], sc);
    sh[24 + gid][col0] = pack_h2_to_fp8x2(af[1], sc);
    sh[16 + gid][col0 + 4] = pack_h2_to_fp8x2(af[2], sc);
    sh[24 + gid][col0 + 4] = pack_h2_to_fp8x2(af[3], sc);

    __syncthreads();

    // 32 rows x 128 FP8 = 256 uint4 stores across 256 threads (1 coalesced 16B store/thread).
    const int r = tid >> 3;
    const int q = tid & 7;
    const uint4 val = *reinterpret_cast<const uint4*>(&sh[r][8 * q]);
    *reinterpret_cast<uint4*>(w_fp8 + (size_t) (32 * bx + r) * (size_t) K + (size_t) b * 128u + (size_t) q * 16u) = val;
}

void launch_dequant_pair1_fp8(const StqDenseMat& m, int row0, int strip_rows, uint8_t* w_fp8, cudaStream_t st) {
    const PairRow pr = pair_row(m.rate_n);
    const PairParams pp{pr.mult, pr.mask0, pair_mask1_rot3(pr), pair_cw_mask(m.window)};
    const uint32_t* w = reinterpret_cast<const uint32_t*>(m.trellis);
    const dim3 grd((unsigned) (strip_rows / 32), (unsigned) (m.K / kHad));
    const dim3 blk(256);
    switch (m.rate_n) {
        case 40: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<40>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 42: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<42>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 44: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<44>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 46: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<46>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 48: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<48>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 50: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<50>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 52: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<52>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 54: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<54>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 56: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<56>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 58: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<58>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 60: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<60>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        case 64: stq_dequant_pair1_fp8_kernel<StaticPromptPolicy<64>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp); break;
        default:
            if (m.rate_n <= 42)
                stq_dequant_pair1_fp8_kernel<DynPromptPolicy<1>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp);
            else
                stq_dequant_pair1_fp8_kernel<DynPromptPolicy<2>><<<grd, blk, 0, st>>>(w, w_fp8, (int) m.K, row0, m.rate_n, pp);
            break;
    }
    check_cuda("stq_dequant_pair1_fp8");
}

// Bit-exact 1-barrier 128-point Sylvester-Hadamard transform for 128-thread groups.
// Caller must double-buffer `sm` (2 x 128 floats) or synchronize before reusing `sm`.
// When bar_id >= 0 (1..15), uses a named 128-thread barrier instead of block-wide __syncthreads().
__device__ __forceinline__ float fwht128_1bar(float v, float* sm, int i, int bar_id = -1) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? o - v : v + o;
    }
    sm[i] = v;
    if (bar_id >= 0) asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
    else __syncthreads();
    const int lane = i & 31, w = i >> 5;
    const float a0 = sm[lane];
    const float a1 = sm[32 + lane];
    const float a2 = sm[64 + lane];
    const float a3 = sm[96 + lane];
    const float b0 = (w & 1) ? (a0 - a1) : (a0 + a1);
    const float b1 = (w & 1) ? (a2 - a3) : (a2 + a3);
    const float r = (w & 2) ? (b0 - b1) : (b0 + b1);
    return r * 0.08838834764831845f;
}

template<int kHeld>
__global__ void __launch_bounds__(kNormThreads) stq_prompt_in_row_fp8_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    uint8_t* out_fp8, float* inv_row, int K, int M, int M_pad) {
    __shared__ float sm[8][2][kHad];   // double-buffered per 128-thread group -> 1 independent barrier/FWHT
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const int n_mat = suh1 ? 2 : 1;
    if (t >= M) {
        for (int m = 0; m < n_mat; ++m) {
            const size_t row = (size_t) m * (size_t) M_pad + (size_t) t;
            uint8_t* dst = out_fp8 + row * (size_t) K;
            for (int j = 0; j < n_iter; ++j) {
                const int blk = j * 8 + grp;
                if (blk < nb) dst[(size_t) blk * kHad + (size_t) i128] = 0;
            }
            if (tid == 0) inv_row[row] = 0.f;
        }
        return;
    }
    float xv[kHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128);
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = norm_w ? (1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps)) : 1.0f;
    if (norm_w) {
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) xv[j] *= inv_rms * norm_w[(size_t) blk * kHad + (size_t) i128];
        }
    }
    int slot = 0;
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = m == 0 ? suh0 : suh1;
        float vh[kHeld];
        float mx = 0.f;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            const bool live = blk < nb;
            const int idx = live ? (blk * kHad + i128) : 0;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float v = fwht128_1bar(live ? xv[j] * sv : 0.f, sm[grp][slot & 1], i128, grp + 1);
            ++slot;
            vh[j] = v;
            if (live) mx = fmaxf(mx, fabsf(v));
        }
        const float amax = block_max_1024(mx);
        const bool nz = amax >= 0x1p-30f;
        const float s = nz ? (kFp8Max / amax) : 0.f;
        const size_t row = (size_t) m * (size_t) M_pad + (size_t) t;
        uint8_t* dst = out_fp8 + row * (size_t) K;
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb)
                dst[(size_t) blk * kHad + (size_t) i128] =
                    static_cast<uint8_t>(__nv_cvt_float_to_fp8(vh[j] * s, __NV_SATFINITE, __NV_E4M3));
        }
        if (tid == 0) inv_row[row] = nz ? (amax / kFp8Max) : 0.f;
    }
}

// Disjoint per-row in-place conversion from __half hi_down[t * K .. (t+1) * K - 1] (byte stride 2 * K) to
// E4M3 FP8 in the first K bytes of each row's 2 * K-byte slot (ldb = 2 * K for cublasLtMatmul).
template<int kHeld>
__global__ void __launch_bounds__(kNormThreads) stq_rescale_blocks_to_row_fp8_kernel(
    __half* hi_down, const float* inv_down, float* inv_row_down, int K, int M, int M_pad) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    uint8_t* out_row = reinterpret_cast<uint8_t*>(hi_down + (size_t) t * (size_t) K);
    if (t >= M) {
        for (int j = 0; j < n_iter; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) out_row[(size_t) blk * kHad + (size_t) i128] = 0;
        }
        if (tid == 0) inv_row_down[t] = 0.f;
        return;
    }
    float vh[kHeld];
    float mx = 0.f;
    const __half* row_p = hi_down + (size_t) t * (size_t) K;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = __half2float(row_p[(size_t) blk * kHad + (size_t) i128]) *
                            __ldg(inv_down + (size_t) blk * (size_t) M + (size_t) t);
            vh[j] = v;
            mx = fmaxf(mx, fabsf(v));
        } else {
            vh[j] = 0.f;
        }
    }
    const float amax = block_max_1024(mx);
    const bool nz = amax >= 0x1p-30f;
    const float s = nz ? (kFp8Max / amax) : 0.f;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb)
            out_row[(size_t) blk * kHad + (size_t) i128] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(vh[j] * s, __NV_SATFINITE, __NV_E4M3));
    }
    if (tid == 0) inv_row_down[t] = nz ? (amax / kFp8Max) : 0.f;
}

__global__ void __launch_bounds__(kHad) stq_prompt_out_strip_bf16_kernel(
    const uint16_t* __restrict__ u_bf16, const float* __restrict__ inv_row, const uint16_t* __restrict__ svh,
    float* __restrict__ y, int64_t ld_y, int row0, int strip_rows) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const float v = __bfloat162float(__ushort_as_bfloat16(u_bf16[(size_t) t * (size_t) strip_rows + (size_t) r_local])) *
                    __ldg(inv_row + t);
    y[(size_t) t * (size_t) ld_y + (size_t) r] =
        fwht128_1bar(v, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[r]));
}

template<bool U_FP16>
__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_cublas_bf16_kernel(
    const uint16_t* __restrict__ ug, const uint16_t* __restrict__ uu, const float* __restrict__ inv_g,
    const float* __restrict__ inv_u, const uint16_t* __restrict__ svh_g, const uint16_t* __restrict__ svh_u,
    int row0, int strip_rows, int total_rows, int M, float* y_f32, uint16_t* act_h,
    const uint16_t* down_suh, __half* down_hi, float* down_inv) {
    (void) U_FP16;
    __shared__ float sm[2][kHad];
    __shared__ float smax[4];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float raw_g = __bfloat162float(__ushort_as_bfloat16(ug[idx_s]));
    const float raw_u = __bfloat162float(__ushort_as_bfloat16(uu[idx_s]));
    const float gv = fwht128_1bar(raw_g * __ldg(inv_g + t), sm[0], (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128_1bar(raw_u * __ldg(inv_u + t), sm[1], (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = __fdividef(gv, 1.0f + __expf(-gv)) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128_1bar(h * __half2float(__ushort_as_half(down_suh[r])), sm[0], (int) threadIdx.x);
        const int tx = (int) threadIdx.x;
        const int warp = tx >> 5, lane = tx & 31;
        float mx = fabsf(dv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) smax[warp] = mx;
        __syncthreads();
        const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        const bool nz = amax >= 0x1p-100f;
        const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
        const int blk = (row0 / kHad) + (int) blockIdx.x;
        down_hi[(size_t) t * (size_t) total_rows + (size_t) r] = __float2half_rn(dv * s);
        if (tx == 0) down_inv[(size_t) blk * (size_t) M + (size_t) t] = nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    }
}

bool cublaslt_fp8_gemm_strip(CublasStqState& cs, const uint8_t* w_fp8, const uint8_t* x_fp8, int64_t ldb,
                             uint16_t* u_bf16, int strip_rows, int M_pad, int K, cudaStream_t st) {
    if (!cs.lt_handle || cs.fp8_failed) return false;
    const bool fast_accum = stq_prompt_fp8_fast_accum();
    const float alpha = kFp8InvWeightScale, beta = 0.0f;
    // Fast path: reuse cached descriptors + autotuned algo with zero Create/Destroy overhead.
    for (int i = 0; i < cs.fp8_cache_n; ++i) {
        const Fp8AlgoEntry& e = cs.fp8_cache[i];
        if (e.n == strip_rows && e.m == M_pad && e.k == K && e.ldb == (int) ldb && e.fast_accum == fast_accum) {
            if (!e.valid) return false;
            const cublasStatus_t ms = cublasLtMatmul(
                cs.lt_handle, e.op, &alpha, w_fp8, e.a_desc, x_fp8, e.b_desc, &beta, u_bf16, e.c_desc, u_bf16, e.c_desc,
                &e.algo, cs.ws, kCublasWsBytes, st);
            if (ms != CUBLAS_STATUS_SUCCESS) { cs.fp8_failed = true; return false; }
            return true;
        }
    }
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        const int8_t fa = fast_accum ? 1 : 0;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)) != CUBLAS_STATUS_SUCCESS)
            break;
        if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) strip_rows, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) M_pad, ldb) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, (uint64_t) strip_rows, (uint64_t) M_pad, strip_rows) != CUBLAS_STATUS_SUCCESS)
            break;

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
        const size_t ws_lim = kCublasWsBytes;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) != CUBLAS_STATUS_SUCCESS)
            break;
        cublasLtMatmulHeuristicResult_t heurs[kFp8MaxHeur]{};
        int returned = 0;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            cs.lt_handle, op, a_desc, b_desc, c_desc, c_desc, pref, kFp8MaxHeur, heurs, &returned);
        Fp8AlgoEntry entry{};
        entry.n = strip_rows;
        entry.m = M_pad;
        entry.k = K;
        entry.ldb = (int) ldb;
        entry.fast_accum = fast_accum;
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
            int best_idx = 0;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool can_time = returned > 1 && M_pad >= 512 && stq_prompt_fp8_autotune() &&
                                  cudaStreamIsCapturing(st, &cap) == cudaSuccess &&
                                  cap == cudaStreamCaptureStatusNone;
            if (can_time) {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    int tuned_idx = -1;
                    for (int i = 0; i < returned; ++i) {
                        if (cublasLtMatmul(cs.lt_handle, op, &alpha, w_fp8, a_desc, x_fp8, b_desc,
                                           &beta, u_bf16, c_desc, u_bf16, c_desc,
                                           &heurs[i].algo, cs.ws, kCublasWsBytes, st) != CUBLAS_STATUS_SUCCESS) {
                            continue;
                        }
                        if (cudaEventRecord(ev0, st) != cudaSuccess) break;
                        bool ran_ok = true;
                        for (int r = 0; r < 2; ++r) {
                            if (cublasLtMatmul(cs.lt_handle, op, &alpha, w_fp8, a_desc, x_fp8, b_desc,
                                               &beta, u_bf16, c_desc, u_bf16, c_desc,
                                               &heurs[i].algo, cs.ws, kCublasWsBytes, st) != CUBLAS_STATUS_SUCCESS) {
                                ran_ok = false;
                                break;
                            }
                        }
                        if (!ran_ok) continue;
                        if (cudaEventRecord(ev1, st) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) {
                            cudaGetLastError();
                            break;
                        }
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            tuned_idx = i;
                        }
                    }
                    if (tuned_idx >= 0) best_idx = tuned_idx;
                } else {
                    cudaGetLastError();
                }
                if (ev1) cudaEventDestroy(ev1);
                if (ev0) cudaEventDestroy(ev0);
            }
            entry.valid = true;
            entry.algo = heurs[best_idx].algo;
        } else {
            entry.valid = false;
        }
        const cublasStatus_t ms = entry.valid
            ? cublasLtMatmul(cs.lt_handle, op, &alpha, w_fp8, a_desc, x_fp8, b_desc, &beta, u_bf16, c_desc, u_bf16,
                             c_desc, &entry.algo, cs.ws, kCublasWsBytes, st)
            : CUBLAS_STATUS_NOT_SUPPORTED;
        ok = (ms == CUBLAS_STATUS_SUCCESS);
        if (entry.valid && !ok) cs.fp8_failed = true;
        if (cs.fp8_cache_n < 64) {
            if (entry.valid && ok) {
                entry.op = op; entry.a_desc = a_desc; entry.b_desc = b_desc; entry.c_desc = c_desc;
                op = nullptr; a_desc = nullptr; b_desc = nullptr; c_desc = nullptr;
            }
            cs.fp8_cache[cs.fp8_cache_n++] = entry;
        }
    } while (false);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op) cublasLtMatmulDescDestroy(op);
    return ok;
}

void launch_prompt_in_row_fp8(const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0,
                              const uint16_t* suh1, uint8_t* out_fp8, float* inv_row, int K, int M, int M_pad, cudaStream_t st) {
    if (K <= 8192)
        stq_prompt_in_row_fp8_kernel<8><<<dim3((unsigned) M_pad), dim3(kNormThreads), 0, st>>>(
            x, x_bf16, norm_w, eps, suh0, suh1, out_fp8, inv_row, K, M, M_pad);
    else if (K <= 24576)
        stq_prompt_in_row_fp8_kernel<24><<<dim3((unsigned) M_pad), dim3(kNormThreads), 0, st>>>(
            x, x_bf16, norm_w, eps, suh0, suh1, out_fp8, inv_row, K, M, M_pad);
    else
        throw std::invalid_argument("stq_prompt_in_row_fp8: K exceeds 24576");
    check_cuda("stq_prompt_in_row_fp8");
}

bool run_cublas_fp8_gemm(const StqDenseMat& m, const uint8_t* x_fp8, int64_t ldb, const float* inv_row, float* y,
                         int64_t ld_y, int M, int M_pad, CublasStqState& cs, cudaStream_t st) {
    if (!cs.lt_handle || cs.fp8_failed) return false;
    const int K = (int) m.K;
    const int strip_max = stq_prompt_fp8_strip_max(cs.w_bytes >= kCublasWBytesFull);
    const int max_by_w = (int) (((cs.w_bytes / (size_t) K) / 128u) * 128u);
    const int max_by_u = (int) (((cs.u_bytes / (2u * (size_t) M_pad)) / 128u) * 128u);
    const int max_strip = std::max(128, std::min({strip_max, max_by_w, max_by_u}));
    uint8_t* w_fp8 = reinterpret_cast<uint8_t*>(cs.w_fp16);
    uint16_t* u_bf16 = reinterpret_cast<uint16_t*>(cs.u_fp16);
    for (int r0 = 0; r0 < (int) m.rows; r0 += max_strip) {
        const int strip = std::min(max_strip, (int) m.rows - r0);
        launch_dequant_pair1_fp8(m, r0, strip, w_fp8, st);
        if (!cublaslt_fp8_gemm_strip(cs, w_fp8, x_fp8, ldb, u_bf16, strip, M_pad, K, st)) return false;
        stq_prompt_out_strip_bf16_kernel<<<dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0, st>>>(
            u_bf16, inv_row, m.svh, y, ld_y, r0, strip);
        check_cuda("stq_prompt_out_strip_bf16");
    }
    return true;
}

bool run_cublas_fp8_swiglu_strips(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                                  const float* norm_w, float eps, int M, int M_pad, float* y_f32, uint16_t* act_h,
                                  const uint16_t* down_suh, __half* down_hi, float* down_inv,
                                  const StqPromptScratch& sc, CublasStqState& cs, cudaStream_t st) {
    if (!cs.lt_handle || cs.fp8_failed) return false;
    const int K = (int) gate.K;
    const int F = (int) gate.rows;
    uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(sc.hi_in);
    launch_prompt_in_row_fp8(x, x_bf16, norm_w, eps, gate.suh, up.suh, x_fp8, cs.inv_row, K, M, M_pad, st);
    const int strip_max = stq_prompt_fp8_strip_max(cs.w_bytes >= kCublasWBytesFull);
    const int max_by_w = (int) (((cs.w_bytes / (size_t) K) / 128u) * 128u);
    const int max_by_u = (int) (((cs.u_bytes / (4u * (size_t) M_pad)) / 128u) * 128u);
    const int max_strip = std::max(128, std::min({strip_max, max_by_w, max_by_u}));
    uint8_t* w_fp8 = reinterpret_cast<uint8_t*>(cs.w_fp16);
    const uint8_t* x_g = x_fp8;
    const uint8_t* x_u = x_fp8 + (size_t) M_pad * (size_t) K;
    const float* inv_g = cs.inv_row;
    const float* inv_u = cs.inv_row + M_pad;
    for (int f0 = 0; f0 < F; f0 += max_strip) {
        const int strip = std::min(max_strip, F - f0);
        uint16_t* ug = reinterpret_cast<uint16_t*>(cs.u_fp16);
        uint16_t* uu = ug + (size_t) M_pad * (size_t) strip;
        launch_dequant_pair1_fp8(gate, f0, strip, w_fp8, st);
        if (!cublaslt_fp8_gemm_strip(cs, w_fp8, x_g, K, ug, strip, M_pad, K, st)) return false;
        launch_dequant_pair1_fp8(up, f0, strip, w_fp8, st);
        if (!cublaslt_fp8_gemm_strip(cs, w_fp8, x_u, K, uu, strip, M_pad, K, st)) return false;
        const dim3 grd((unsigned) (strip / kHad), (unsigned) M);
        stq_prompt_swiglu_strip_cublas_bf16_kernel<false><<<grd, dim3(kHad), 0, st>>>(
            ug, uu, inv_g, inv_u, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip_cublas_bf16");
    }
    return true;
}

bool run_cublas_fp8_down(const StqDenseMat& down, __half* hi_down, const float* inv_down, float* y, int64_t ld_y,
                         int M, int M_pad, CublasStqState& cs, cudaStream_t st) {
    if (!cs.lt_handle || cs.fp8_failed) return false;
    const int F = (int) down.K;
    if (F <= 8192)
        stq_rescale_blocks_to_row_fp8_kernel<8><<<dim3((unsigned) M_pad), dim3(kNormThreads), 0, st>>>(
            hi_down, inv_down, cs.inv_row, F, M, M_pad);
    else if (F <= 24576)
        stq_rescale_blocks_to_row_fp8_kernel<24><<<dim3((unsigned) M_pad), dim3(kNormThreads), 0, st>>>(
            hi_down, inv_down, cs.inv_row, F, M, M_pad);
    else
        throw std::invalid_argument("stq_rescale_blocks_to_row_fp8: K exceeds 24576");
    check_cuda("stq_rescale_blocks_to_row_fp8");
    const uint8_t* x_fp8 = reinterpret_cast<const uint8_t*>(hi_down);
    return run_cublas_fp8_gemm(down, x_fp8, 2 * (int64_t) F, cs.inv_row, y, ld_y, M, M_pad, cs, st);
}
#endif

PromptGemmArgs make_prompt_args(const StqDenseMat& m0, const StqDenseMat* m1, const __half* hi, const float* inv,
                                float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    const PairRow pr = pair_row(m0.rate_n);
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out;
    a.ld_y = ld_y;
    a.K = (int) m0.K;
    a.M = M;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.cw_mask = pair_cw_mask(m0.window);
    a.cw_mask1 = pair_cw_mask(m1 ? m1->window : m0.window);
    return a;
}

void run_swiglu_strips_fp16(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                            const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                            const uint16_t* down_suh, __half* down_hi, float* down_inv,
                            const StqPromptScratch& sc, cudaStream_t st, bool acc_f16) {
    const auto launch = [&](const PromptGemmArgs& ga) {
        if (acc_f16) launch_prompt_gemm_t<true>(ga, st);
        else launch_prompt_gemm_t<false>(ga, st);
    };
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_fp16_in_kernel, dim3((unsigned) M), dim3(kNormThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, hi_in, sc.inv_in,
                       (int) gate.K, M);
        check_cuda("stq_prompt_norm_fp16_in");
    } else {
        bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, hi_in, sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_in_gu");
    }
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch(make_prompt_args(gate, &up, hi_in, sc.inv_in, sc.u_gu, strip, M, f0, strip));
        } else {
            launch(make_prompt_args(gate, nullptr, hi_in, sc.inv_in, ug, strip, M, f0, strip));
            launch(make_prompt_args(up, nullptr, hi_in + (size_t) M * (size_t) gate.K,
                                    sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M, f0, strip));
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip");
    }
}

}  // namespace

StqPromptMode stq_prompt_mode() {
    return static_cast<StqPromptMode>(g_prompt_mode.load(std::memory_order_acquire));
}

void stq_set_prompt_mode(StqPromptMode mode) { g_prompt_mode.store((int) mode, std::memory_order_release); }

void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width > kNormHeld * kNormThreads)
        basalt::throw_invalid("stq_rms_norm_f32: width outside 1..8192");
    bk::launch_pdl(stq_rms_norm_f32_kernel, dim3((unsigned) rows), dim3(kNormThreads), 0,
                   static_cast<cudaStream_t>(stream), x, w, eps, width, out);
    check_cuda("stq_rms_norm_f32");
}

void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(m, M, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const StqPromptMode mode = stq_prompt_mode();
#if BASALT_CUDA_CC >= 100
    if (mode == StqPromptMode::Mxfp8All) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
#endif
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) basalt::throw_invalid("stq_prompt_gemm: K exceeds scratch");
#if BASALT_CUDA_CC < 100
    if (mode != StqPromptMode::Mxfp8All && M >= kCublasMinM && M <= 4096 && m.K <= 24576 && stq_prompt_use_cublas()) {
        if (CublasStqState* cs = get_cublas_state()) {
            const int M_pad = (M + 15) & ~15;
            if (stq_prompt_use_fp8() && M_pad <= sc.max_rows && cs->lt_handle && !cs->fp8_failed) {
                uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(use_wide ? sc.hi_down : sc.hi_in);
                launch_prompt_in_row_fp8(x, x_bf16, nullptr, 0.f, m.suh, nullptr, x_fp8, cs->inv_row, (int) m.K, M, M_pad, st);
                if (run_cublas_fp8_gemm(m, x_fp8, (int64_t) m.K, cs->inv_row, y, ld_y, M, M_pad, *cs, st)) return;
            }
            __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
            launch_prompt_in_row_fp16(x, x_bf16, nullptr, 0.f, m.suh, nullptr, hi, cs->inv_row, (int) m.K, M, st);
            run_cublas_gemm(m, hi, cs->inv_row, y, ld_y, M, *cs, st);
            return;
        }
    }
#endif
    __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, inv, (int) m.K, M);
    check_cuda("stq_prompt_in");
    const PromptGemmArgs args = make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows);
    if (mode == StqPromptMode::Hybrid) launch_prompt_gemm_t<true>(args, st);
    else launch_prompt_gemm_t<false>(args, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   m.svh, ld_y);
    check_cuda("stq_prompt_out_inplace");
}

void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || gate.K > sc.max_e)
        basalt::throw_invalid("stq_prompt_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool acc_f16 = stq_prompt_mode() != StqPromptMode::Fp16;
#if BASALT_CUDA_CC >= 100
    if (acc_f16) {
        stq_prompt_mxfp8_swiglu(gate, up, x, x_bf16, y_f32, act_h, M, sc, st);
        return;
    }
#else
    if (stq_prompt_mode() != StqPromptMode::Mxfp8All && M >= kCublasMinM && M <= 4096 && gate.K <= 24576 && stq_prompt_use_cublas()) {
        if (CublasStqState* cs = get_cublas_state()) {
            const int M_pad = (M + 15) & ~15;
            if (stq_prompt_use_fp8() && M_pad <= sc.max_rows && cs->lt_handle && !cs->fp8_failed) {
                if (run_cublas_fp8_swiglu_strips(gate, up, x, x_bf16, nullptr, 0.f, M, M_pad, y_f32, act_h, nullptr, nullptr, nullptr, sc, *cs, st))
                    return;
            }
            run_cublas_swiglu_strips(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, *cs, st);
            return;
        }
    }
#endif
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st, acc_f16);
}

void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        basalt::throw_invalid("stq_prompt_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool acc_f16 = stq_prompt_mode() != StqPromptMode::Fp16;
#if BASALT_CUDA_CC >= 100
    if (acc_f16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, nullptr, 0.f, y, ld_y, M, sc, st);
        return;
    }
#else
    if (stq_prompt_mode() != StqPromptMode::Mxfp8All && M >= kCublasMinM && M <= 4096 && gate.K <= 24576 && down.K <= 24576 && stq_prompt_use_cublas()) {
        if (CublasStqState* cs = get_cublas_state()) {
            __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
            const int M_pad = (M + 15) & ~15;
            if (stq_prompt_use_fp8() && M_pad <= sc.max_rows && cs->lt_handle && !cs->fp8_failed) {
                if (run_cublas_fp8_swiglu_strips(gate, up, x, x_bf16, nullptr, 0.f, M, M_pad, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, *cs, st) &&
                    run_cublas_fp8_down(down, hi_down, sc.inv_down, y, ld_y, M, M_pad, *cs, st))
                    return;
            }
            run_cublas_swiglu_strips(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, *cs, st);
            run_cublas_down(down, hi_down, sc.inv_down, y, ld_y, M, *cs, st);
            return;
        }
    }
#endif
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st,
                           acc_f16);
    const PromptGemmArgs dargs = make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows);
    if (acc_f16) launch_prompt_gemm_t<true>(dargs, st);
    else launch_prompt_gemm_t<false>(dargs, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_down_out");
}

void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f ||
        gate.K > kNormHeld * kNormThreads)
        basalt::throw_invalid("stq_prompt_norm_mlp: shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool acc_f16 = stq_prompt_mode() != StqPromptMode::Fp16;
#if BASALT_CUDA_CC >= 100
    if (acc_f16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, false, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
#else
    if (stq_prompt_mode() != StqPromptMode::Mxfp8All && M >= kCublasMinM && M <= 4096 && gate.K <= 24576 && down.K <= 24576 && stq_prompt_use_cublas()) {
        if (CublasStqState* cs = get_cublas_state()) {
            __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
            const int M_pad = (M + 15) & ~15;
            if (stq_prompt_use_fp8() && M_pad <= sc.max_rows && cs->lt_handle && !cs->fp8_failed) {
                if (run_cublas_fp8_swiglu_strips(gate, up, x, false, norm_w, eps, M, M_pad, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, *cs, st) &&
                    run_cublas_fp8_down(down, hi_down, sc.inv_down, y, ld_y, M, M_pad, *cs, st))
                    return;
            }
            run_cublas_swiglu_strips(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, *cs, st);
            run_cublas_down(down, hi_down, sc.inv_down, y, ld_y, M, *cs, st);
            return;
        }
    }
#endif
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st,
                           acc_f16);
    const PromptGemmArgs dargs = make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows);
    if (acc_f16) launch_prompt_gemm_t<true>(dargs, st);
    else launch_prompt_gemm_t<false>(dargs, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_norm_down_out");
}

}  // namespace basalt::kernels
