// Reference-only depthwise-1D kernels NOT used by the deployed PyTorch extension
// (dw_1d_ext.cu). Kept for future large-K work, not for active development.
//
// Full K=3..127 sweep (N=64, L4, both axes) settled which variant wins per precision:
//   - f32: dw1d_f32 (non-pipe, in dw_1d.cuh) ties or beats dw1d_smem_pipe_f32 (here) at
//     EVERY K (within ~+-3%, occasionally +5-7% for non-pipe) -> non-pipe f32 is simpler
//     AND at least as fast, so it stays the deployed kernel (p3d.dw_1d). pipe_f32 buys
//     nothing measurable and is kept here only as a stepping stone / fallback should a
//     future change (e.g. much larger K) revive the case for double-buffering f32.
//   - h2: dw1d_smem_pipe_h2 (in dw_1d.cuh) beats dw1d_smem_h2 (here) increasingly with K
//     (roughly tied at K<=35, up to +37% at K~47, settling ~+10% at K>=100) -> pipe h2
//     stays deployed (p3d.dw_1d_half_pipe). Non-pipe h2 is kept here for reference (e.g.
//     if a future K range or GPU makes the double-buffer's extra smem too costly).
//
// Neither kernel has a parallel-build slice/_mt router, or even a dispatcher (they were
// never production-ized) — this file is source-only, kept for reference/future use. Copy
// the kernel body and write a dispatcher (see dw_1d.cuh's dispatch_smem_f32_cd or
// dispatch_smem_pipe_h2_cd for the pattern) if a future need actually revives one of these.
// See dw_1d.md for the full K-sweep numbers and the decision writeup.
#pragma once

#include "dw_1d.cuh"

// ---- non-pipe h2 (tiled smem, single-buffered) ------------------------------
// Same "stage tile+halo into smem once, K taps from smem" design as dw1d_f32, but for
// half2 data (accumulates in float2 for accuracy, matching the pipe h2 kernel).
template <int K, int RX, int CB, int DBT, int T>
__global__ void dw1d_smem_h2(const half *__restrict__ x, const half *__restrict__ w,
                             half *__restrict__ out, int C, int D)
{
    __shared__ half2 sm2[(DBT * RX) + K - 1][CB]; // CB = half2-channels/block (<=CT); DBT = width-tiles/block
    const int r = K / 2;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int workingStart = blockIdx.y * (DBT * RX);
    const int gx = workingStart + (tx * RX);
    const long long line = (long long)blockIdx.x; // folded non-working dims; on grid.x (>65535)
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int SW = (DBT * RX) + K - 1;

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int workingIdx = workingStart + s - r;
        sm2[s][ch] = (workingIdx >= 0 && workingIdx < D)
                         ? x2[((leadingIdx * D + workingIdx) * T + trailingIdx) * Ch + c]
                         : __float2half2_rn(0.f);
    }
    __syncthreads();

    float2 acc[RX]; // accumulate in float for accuracy (matches the pipe h2 kernel)
#pragma unroll
    for (int i = 0; i < RX; ++i)
        acc[i] = make_float2(0.f, 0.f);

    const int oc0 = tx * RX;
    DW_UNROLL(KUNROLL)
    for (int kx = 0; kx < K; ++kx)
    {
        const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const float2 xv = __half22float2(sm2[oc0 + rx + kx][ch]);
            acc[rx].x = fmaf(xv.x, wv.x, acc[rx].x);
            acc[rx].y = fmaf(xv.y, wv.y, acc[rx].y);
        }
    }
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        const int workingIdx = gx + rx;
        out2[((leadingIdx * D + workingIdx) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
    }
}

// ---- pipe f32 (tiled smem, double-buffered cp.async) ------------------------
// 'line' is the folded non-working-dim index (leading*T + trailing), matching dw1d_f32's
// grid.x fold. T=1 (W pass) collapses leadingIdx=line, trailingIdx=0 -> bit-identical to
// the old rowIdx*D addressing; T=D (H pass) decodes leadingIdx=n, trailingIdx=w.
template <int K, int RX, int DBT, int T>
__device__ __forceinline__ void pipe_load_f32(float *dst, const float *__restrict__ x,
                                              long long line, int C, int D, int ch, int c)
{
    const int r = K / 2;
    const int SW = (DBT * RX) + K - 1;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    for (int s = threadIdx.y; s < SW; s += blockDim.y)
    {
        const int workingIdx = s - r + blockIdx.y * (DBT * RX);
        if (workingIdx >= 0 && workingIdx < D)
            __pipeline_memcpy_async(&dst[s * CT + ch], &x[((leadingIdx * D + workingIdx) * T + trailingIdx) * C + c], sizeof(float));
        else
            dst[s * CT + ch] = 0.f; // halo padding (cp.async cannot zero)
    }
    __pipeline_commit();
}

// __launch_bounds__ caps registers to 128/thread so the CT*(D/RX)=512-thread block
// (D=128, RX=8) always fits; larger K unrolls more FMAs and would otherwise blow past
// 128 regs -> cudaErrorLaunchOutOfResources. Kernel is memory-bound, so the cap is free.
template <int K, int RX, int G, int DBT, int T>
__global__ void __launch_bounds__(CT * (128 / RX))
    dw1d_smem_pipe_f32(const float *__restrict__ x, const float *__restrict__ w,
                       float *__restrict__ out, int C, int D)
{
    extern __shared__ float sm[]; // 2 * ((DBT*RX) + K - 1) * CT, opt-in dynamic smem
    const int SW = (DBT * RX) + K - 1;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * blockDim.x + ch;
    const int tx = threadIdx.y;
    const int oc0 = tx * RX;
    const int workingStart = blockIdx.y * (DBT * RX);
    const int gx = workingStart + (tx * RX);
    const long long row0 = (long long)blockIdx.x * G; // first folded line this block owns; on grid.x
    float *buf[2] = {sm, sm + SW * CT};

    pipe_load_f32<K, RX, DBT, T>(buf[0], x, row0, C, D, ch, c); // prefetch line 0
#pragma unroll
    for (int g = 0; g < G; ++g)
    {
        float *cur = buf[g & 1];
        if (g + 1 < G)
            pipe_load_f32<K, RX, DBT, T>(buf[(g + 1) & 1], x, row0 + g + 1, C, D, ch, c);
        __pipeline_wait_prior(g + 1 < G ? 1 : 0); // 'cur' load complete
        __syncthreads();

        float acc[RX];
#pragma unroll
        for (int i = 0; i < RX; ++i)
            acc[i] = 0.f;
        // Bounded unroll: the pipelined f32 kernel holds RX accumulators + the cp.async
        // double buffer live, so full-unrolling K=127 spills to local memory (128-reg cap).
        // The non-pipe f32 kernel does NOT need this (40 regs, no spill) — pipe only.
        DW_UNROLL(KUNROLL)
        for (int kx = 0; kx < K; ++kx)
        {
            const float wv = w[(long long)kx * C + c];
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
                acc[rx] += cur[(oc0 + rx + kx) * CT + ch] * wv;
        }
        const long long line = row0 + g;
        const long long leadingIdx = line / T;
        const long long trailingIdx = line % T;
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int workingIdx = gx + rx;
            out[((leadingIdx * D + workingIdx) * T + trailingIdx) * C + c] = acc[rx];
        }
        __syncthreads(); // finish reading 'cur' before it is prefetched into
    }
}
