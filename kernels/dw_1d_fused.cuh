#pragma once

// Separable depthwise conv (NHWC), forward: convolve along W with one tap set, then along H with
// another -- out[N][D][D][C] = conv_H( conv_W(x, w_w), w_h ). Exposed as ONE call
// (dispatch_fused_wh) so callers never touch the two-pass split, the intermediate, or the tiling.
//
// Every entry is flat runtime (c, d, k) and delegates to the any-D single-axis dispatchers, so the
// whole file accepts ANY d >= 3 (not just multiples of 32).
//
// Why not a single kernel? True on-chip fusion (W then H without spilling the intermediate to
// DRAM) needs an O(K*TW) shared-memory ring buffer, which forces the width tile TW ~ 1/K and a
// QUADRATIC width re-read as K grows -- it only wins for small K (<=~16) and was removed. Instead
// we keep the flat-in-K single-axis kernel (dw1d_f32 from dw_1d.cuh, O(D) smem) and process the
// batch in slabs of SB images through a small REUSED scratch: each slab's W-pass output stays
// L2-resident for the immediately following H-pass and never round-trips DRAM, giving ~2x data
// traffic (like ideal fusion) that holds at ALL K. The slab loop is an internal launch strategy
// over the existing kernel -- not a new kernel.
//
// The backward (dispatch_fused_wh_back, at the bottom) follows the same principle: it reuses the
// unified backward entry dispatch_back_f32 (dX + dW for one axis) and the same SB-slab / L2-resident
// scratch idea to keep both backward intermediates off DRAM.
//
// An fp16 (half2) twin of both directions lives at the very bottom (dispatch_fused_wh_h2 /
// dispatch_fused_wh_back_h2). It is identical in structure but built on the SLICE ROUTERS
// (dispatch_smem_pipe_h2_mt for the forward pass, dispatch_back_h2_accum for the backward) rather
// than the compile-time template tree, so it lives entirely on the parallel-build slices and is
// exercised via the extension. The two dW reductions accumulate in FP32 across slabs (fp16
// accumulation drops small terms at large K) and are down-converted to fp16 once at the end.

#include "common.cuh" // unified both-axis kernel dw1d_f32 + Dw1dAxis + dispatch_smem_f32_cd + h2 pipe router

// Stream-ordered scratch allocator for the slab intermediates (mid/dmid, dW staging). Defaults to
// cudaMallocAsync; the PyTorch extension overrides it with the caching allocator, because the default
// async pool (release threshold 0) unmaps its memory at every sync, which made each fused call
// re-map up to SB planes of scratch (~1.5 ms for a 512 MB slab on A100).
#ifndef DW1D_SCRATCH_ALLOC
#define DW1D_SCRATCH_ALLOC(pp, bytes, stream) cudaMallocAsync((pp), (bytes), (stream))
#define DW1D_SCRATCH_FREE(p, stream) cudaFreeAsync((p), (stream))
#endif
#include "bwd/dw_1d_f32_back.cuh"
#include "bwd/dw_1d_half_back.cuh"

// Per-axis stride makes the three planes DIFFERENT sizes -- this is the whole reason the loops
// below could not simply reuse one imgsz. Single source of truth for that geometry, shared by the
// forward slab and the backward slab:
//   in   = H * W    * C   (x, and dx)
//   mid  = H * Wout * C   (the W pass shrinks W only; also dmid)
//   out  = Hout * Wout * C
// Neither pass ever indexes the leading Z axis as anything but a batch-like fold (see Dw1dAxis in
// dw_1d.cuh: T depends only on axes AFTER the working one), so a 3D (N,Z,H,W,C) call is
// bit-identical to a 2D (N*Z,H,W,C) call with Z folded into the batch count -- the reshape is free
// (same contiguous memory). That keeps the slab chunking at ONE-PLANE granularity instead of whole
// cubic volumes (d*d*d*c at D=128 is 256 MiB/image -- bigger than L2 by itself).
struct Dw1dFusedPlanes
{
    int H, W, Hout, Wout;
    long long Neff;      // folded image count = N * Z
    size_t in, mid, out; // elements per plane
};

static inline Dw1dFusedPlanes dw1d_fused_planes(int c, const int *spatial, int rank, int sw, int sh, int N)
{
    Dw1dFusedPlanes p;
    const int Z = (rank == 3) ? spatial[0] : 1;
    p.H = spatial[rank - 2];
    p.W = spatial[rank - 1];
    p.Wout = dw1d_stride_dout(p.W, sw);
    p.Hout = dw1d_stride_dout(p.H, sh);
    p.Neff = (long long)N * Z;
    p.in = (size_t)p.H * p.W * c;
    p.mid = (size_t)p.H * p.Wout * c;
    p.out = (size_t)p.Hout * p.Wout * c;
    return p;
}

// One line per block, unmodified -- bit-identical to the pre-coarsening kernel. KEPT alongside
// the coarsened variant below (not merged) because the coarsened kernel's g-loop + the
// __launch_bounds__ needed to keep it launchable regress large-K (>=25), S=2 codegen even at
// G==1 (measured up to 3x slower vs this kernel, see dw_1d_back.md) -- purely from the loop
// *shape*/register-cap change, unrelated to any actual coarsening benefit at G==1. The dispatcher
// only ever calls this variant when G==1 (dw1d_back_g_for(D)==1, i.e. D>32), which zero-risk
// guarantees no regression there: it is exactly the kernel that shipped before this work.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
__global__ void dw1d_fused_back_f32_single(const float *__restrict__ x, const float *__restrict__ w,
                                           const float *__restrict__ v, float *__restrict__ dW,
                                           float *__restrict__ dX, int C, int D, int Dout, int Targ,
                                           const float *__restrict__ preactivation = nullptr, float *__restrict__ dbias = nullptr)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    float (*sv)[CB] = reinterpret_cast<float (*)[CB]>(smf);            // [VW][CB] v window (dX AND dW)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB] partial dW
    float *biasPartials = smf + (VW + K) * CB;

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = dw1d_padding_left(K);
    const int ch = threadIdx.x;                   // channel within block
    const int c = blockIdx.z * CB + ch;           // global channel
    const bool cValid = !Tail || c < C;
    const int tx = threadIdx.y;                   // col-subtile within block
    const int base = blockIdx.y * DB;             // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x; // folded non-working dims (leading*T + trailing); on grid.x
    const long long leadingIdx = line / T;        // W (T=1): folded (n,row); H (T=D): n
    const long long trailingIdx = line % T;       // W (T=1): 0;              H (T=D): col

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation
    float biasSum = 0.f;
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (cValid && opos >= 0 && opos < Dout)
                        ? dw1d_load_grad<Activation>(v, preactivation, ((leadingIdx * Dout + opos) * T + trailingIdx) * C + c)
                        : 0.f;
        if (dbias && cValid && opos >= 0 && opos < Dout && opos * S >= base && opos * S < base + DB)
            biasSum += sv[s][ch];
    }
    if (dbias)
        biasPartials[tx * CB + ch] = biasSum;
    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f;
    __syncthreads();

    const int oc0 = tx * RX;
    float acc[RX]; // dX accumulators (output-stationary)
    float xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = 0.f;
        const int ipos = base + oc0 + rx;
        xq[rx] = (cValid && ipos < D) ? x[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] : 0.f;
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            const int kx = j;
            const float wv = cValid ? w[(long long)kx * C + c] : 0.f;
            float dwsum = 0.f; // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float vv = sv[opos - oposLo][ch];
                acc[rx] = fmaf(vv, wv, acc[rx]);
                dwsum = fmaf(vv, xq[rx], dwsum);
            }
            atomicAdd(&dwp[kx][ch], dwsum);
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                const int rq = (ipos + r) % S;
                const int kx = rq + j * S;
                if (kx < K)
                {
                    const int opos0 = (ipos + r) / S;
                    const float vv = sv[opos0 - j - oposLo][ch];
                    const float wv = cValid ? w[(long long)kx * C + c] : 0.f;
                    acc[rx] = fmaf(vv, wv, acc[rx]);
                    atomicAdd(&dwp[kx][ch], vv * xq[rx]); // no cross-rx kx sharing possible here
                }
            }
        }
    }

    // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store guard, the
    // common full-tile case) vs a guarded path for the trailing partial tile when D is not a
    // multiple of DB (ceil-div grid.y). `base + DB <= D` is warp-uniform, so no divergence.
    if (cValid)
    {
        if (base + DB <= D)
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
                dX[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * C + c] = acc[rx];
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                if (ipos < D)
                    dX[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] = acc[rx];
            }
        }
    }
    __syncthreads(); // all threads' dwp atomicAdds above must land before the flush reads them
    if (cValid)
    {
        for (int s = tx; s < K; s += blockDim.y)
            atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
    }
    if (dbias && tx == 0 && cValid)
    {
        float partial = 0.f;
#pragma unroll
        for (int tile = 0; tile < DBT; ++tile)
            partial += biasPartials[tile * CB + ch];
        atomicAdd(&dbias[c], partial);
    }
}

// ---- A) fused dX + dW (one pass, small K) — h2 I/O, float2 accum ------------
// v-window-only decomposition (no x-halo, x read as a per-thread register), same as the f32
// fused kernel above -- generic over S (hardcoded to 1 by the dispatcher below).
//
// One line per block, unmodified -- bit-identical to the pre-coarsening kernel. KEPT alongside
// the coarsened variant below for the same reason as dw1d_fused_back_f32_single (see its
// comment): the coarsened kernel's loop+launch_bounds regress large-K, S=2 codegen even at G==1.
// The dispatcher only calls this variant when G==1.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
__global__ void dw1d_fused_back_h2_single(const E *__restrict__ x, const E *__restrict__ w,
                                          const E *__restrict__ v, float *__restrict__ dW,
                                          E *__restrict__ dX, int C, int D, int Dout, int Targ,
                                          const E *__restrict__ preactivation = nullptr, float *__restrict__ dbias = nullptr)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    P(*sv)
    [CB] = reinterpret_cast<P(*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
    // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an 8-byte stride -> 2-way
    // bank conflicts (2*ch); separate float planes are bank=ch, conflict-free. Same bytes as float2[K][CB].
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB);          // [K][CB]
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]
    float *biasX = smf + (VW + 2 * K) * CB;
    float *biasY = biasX + DBT * CB;

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = dw1d_padding_left(K);
    const int Ch = C / 2;                         // half2-channels
    const int ch = threadIdx.x;                   // half2-channel within block
    const int c = blockIdx.z * CB + ch;           // global half2-channel
    const bool cValid = !Tail || c < Ch;
    const int tx = threadIdx.y;                   // col-subtile within block
    const int base = blockIdx.y * DB;             // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x; // folded non-working dims (leading*T + trailing); on grid.x
    const long long leadingIdx = line / T;        // W (T=1): folded (n,row); H (T=D): n
    const long long trailingIdx = line % T;       // W (T=1): 0;              H (T=D): col

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *w2 = reinterpret_cast<const P *>(w);
    const P *v2 = reinterpret_cast<const P *>(v);
    P *dX2 = reinterpret_cast<P *>(dX);

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation
    float2 biasSum = make_float2(0.f, 0.f);
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (cValid && opos >= 0 && opos < Dout)
                        ? dw1d_load_grad_pair<Activation, E>(v2, preactivation, ((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c)
                        : Tr::zero();
        if (dbias && cValid && opos >= 0 && opos < Dout && opos * S >= base && opos * S < base + DB)
        {
            const float2 value = Tr::to_f2(sv[s][ch]);
            biasSum.x += value.x;
            biasSum.y += value.y;
        }
    }
    if (dbias)
    {
        biasX[tx * CB + ch] = biasSum.x;
        biasY[tx * CB + ch] = biasSum.y;
    }
    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f;
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 acc[RX]; // dX accumulators (output-stationary)
    float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = make_float2(0.f, 0.f);
        const int ipos = base + oc0 + rx;
        xq[rx] = (cValid && ipos < D) ? Tr::to_f2(x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c]) : make_float2(0.f, 0.f);
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            const int kx = j;
            const float2 wv = cValid ? Tr::to_f2(w2[(long long)kx * Ch + c]) : make_float2(0.f, 0.f);
            float2 dwsum = make_float2(0.f, 0.f); // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
                acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                dwsum.x = fmaf(vv.x, xq[rx].x, dwsum.x);
                dwsum.y = fmaf(vv.y, xq[rx].y, dwsum.y);
            }
            atomicAdd(&dwx[kx][ch], dwsum.x);
            atomicAdd(&dwy[kx][ch], dwsum.y);
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                const int rq = (ipos + r) % S;
                const int kx = rq + j * S;
                if (kx < K)
                {
                    const int opos0 = (ipos + r) / S;
                    const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
                    const float2 wv = cValid ? Tr::to_f2(w2[(long long)kx * Ch + c]) : make_float2(0.f, 0.f);
                    acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                    acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                    atomicAdd(&dwx[kx][ch], vv.x * xq[rx].x); // no cross-rx kx sharing possible here
                    atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
                }
            }
        }
    }

    // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded trailing tile.
    if (cValid)
    {
        if (base + DB <= D)
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
                dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                if (ipos < D)
                    dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
            }
        }
    }
    __syncthreads(); // all threads' dwx/dwy atomicAdds above must land before the flush reads them
    if (cValid)
    {
        for (int s = tx; s < K; s += blockDim.y)
        {
            atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]); // fp32 scratch, real channel 2*c
            atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
        }
    }
    if (dbias && tx == 0 && cValid)
    {
        float2 partial = make_float2(0.f, 0.f);
#pragma unroll
        for (int tile = 0; tile < DBT; ++tile)
        {
            partial.x += biasX[tile * CB + ch];
            partial.y += biasY[tile * CB + ch];
        }
        atomicAdd(&dbias[2 * c], partial.x);
        atomicAdd(&dbias[2 * c + 1], partial.y);
    }
}

// Coarsened (G>1) variant of the kernel above (see dw1d_fused_back_f32's coarsened-kernel comment
// for the rationale). Only ever launched for G>1 (D<=32); G==1 uses
// dw1d_fused_back_h2_single above instead (see its comment for why: avoids a measured large-K,
// S=2 regression from this kernel's loop+launch_bounds). Same size-conditional
// __launch_bounds__ reasoning as the f32 kernel applies (see its comment) -- strict cap only at
// the large CB*DBT=512 case, permissive elsewhere; in practice dead code today since G>1 only
// launches at small CB*DBT.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
__launch_bounds__(CB *DBT, (CB * DBT > 256 ? 1 : 4))
    __global__ void dw1d_fused_back_h2(const E *__restrict__ x, const E *__restrict__ w,
                                       const E *__restrict__ v, float *__restrict__ dW,
                                       E *__restrict__ dX, int C, int D, int Dout, int Targ,
                                       long long NLines, int G, const E *__restrict__ preactivation = nullptr,
                                       float *__restrict__ dbias = nullptr)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    P(*sv)
    [CB] = reinterpret_cast<P(*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
    // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an 8-byte stride -> 2-way
    // bank conflicts (2*ch); separate float planes are bank=ch, conflict-free. Same bytes as float2[K][CB].
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB);          // [K][CB] (accumulated across this block's G lines)
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]
    float *biasX = smf + (VW + 2 * K) * CB;
    float *biasY = biasX + DBT * CB;

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = dw1d_padding_left(K);
    const int Ch = C / 2;                              // half2-channels
    const int ch = threadIdx.x;                        // half2-channel within block
    const int c = blockIdx.z * CB + ch;                // global half2-channel
    const bool cValid = !Tail || c < Ch;
    const int tx = threadIdx.y;                        // col-subtile within block
    const int base = blockIdx.y * DB;                  // first ipos (D-space) this block owns
    const long long line0 = (long long)blockIdx.x * G; // first of this block's G lines, on grid.x
    const int oc0 = tx * RX;
    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *w2 = reinterpret_cast<const P *>(w);
    const P *v2 = reinterpret_cast<const P *>(v);
    P *dX2 = reinterpret_cast<P *>(dX);

    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f; // zeroed once; every g below accumulates into it (no per-line flush)
        dwy[s][ch] = 0.f;
    }
    if (dbias)
    {
        biasX[tx * CB + ch] = 0.f;
        biasY[tx * CB + ch] = 0.f;
    }

    for (int g = 0; g < G; ++g)
    {
        const long long line = line0 + g;
        const bool lineValid = line < NLines; // last block may own fewer than G lines
        const long long leadingIdx = lineValid ? line / T : 0;
        const long long trailingIdx = lineValid ? line % T : 0;

        float2 biasSum = make_float2(0.f, 0.f);
        for (int s = tx; s < VW; s += blockDim.y)
        {
            const int opos = oposLo + s;
            sv[s][ch] = (cValid && lineValid && opos >= 0 && opos < Dout)
                            ? dw1d_load_grad_pair<Activation, E>(v2, preactivation, ((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c)
                            : Tr::zero();
            if (dbias && cValid && lineValid && opos >= 0 && opos < Dout && opos * S >= base && opos * S < base + DB)
            {
                const float2 value = Tr::to_f2(sv[s][ch]);
                biasSum.x += value.x;
                biasSum.y += value.y;
            }
        }
        if (dbias)
        {
            biasX[tx * CB + ch] += biasSum.x;
            biasY[tx * CB + ch] += biasSum.y;
        }
        __syncthreads(); // RAW for sv (+ dwx/dwy zero on g==0); also the WAR barrier for the PREVIOUS g's sv reads

        float2 acc[RX]; // dX accumulators (output-stationary)
        float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            acc[rx] = make_float2(0.f, 0.f);
            const int ipos = base + oc0 + rx;
            xq[rx] = (cValid && lineValid && ipos < D) ? Tr::to_f2(x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c]) : make_float2(0.f, 0.f);
        }

#pragma unroll
        for (int j = 0; j < JMAX; ++j)
        {
            if constexpr (S == 1)
            {
                const int kx = j;
                const float2 wv = cValid ? Tr::to_f2(w2[(long long)kx * Ch + c]) : make_float2(0.f, 0.f);
                float2 dwsum = make_float2(0.f, 0.f); // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int opos = base + oc0 + rx + r - kx;
                    const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
                    acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                    acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                    dwsum.x = fmaf(vv.x, xq[rx].x, dwsum.x);
                    dwsum.y = fmaf(vv.y, xq[rx].y, dwsum.y);
                }
                atomicAdd(&dwx[kx][ch], dwsum.x);
                atomicAdd(&dwy[kx][ch], dwsum.y);
            }
            else
            {
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int ipos = base + oc0 + rx;
                    const int rq = (ipos + r) % S;
                    const int kx = rq + j * S;
                    if (kx < K)
                    {
                        const int opos0 = (ipos + r) / S;
                        const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
                        const float2 wv = cValid ? Tr::to_f2(w2[(long long)kx * Ch + c]) : make_float2(0.f, 0.f);
                        acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                        acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                        atomicAdd(&dwx[kx][ch], vv.x * xq[rx].x); // no cross-rx kx sharing possible here
                        atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
                    }
                }
            }
        }

        // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded trailing tile.
        if (cValid && lineValid)
        {
            if (base + DB <= D)
            {
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                    dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
            }
            else
            {
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int ipos = base + oc0 + rx;
                    if (ipos < D)
                        dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
                }
            }
        }
        __syncthreads(); // all reads of sv (+ dX writes) must finish before the next g overwrites sv;
                         // for the LAST g this is also the RAW barrier the flush below needs.
    }

    if (cValid)
    {
        for (int s = tx; s < K; s += blockDim.y)
        {
            atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]); // fp32 scratch, real channel 2*c
            atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
        }
    }
    if (dbias && tx == 0 && cValid)
    {
        float2 partial = make_float2(0.f, 0.f);
#pragma unroll
        for (int tile = 0; tile < DBT; ++tile)
        {
            partial.x += biasX[tile * CB + ch];
            partial.y += biasY[tile * CB + ch];
        }
        atomicAdd(&dbias[2 * c], partial.x);
        atomicAdd(&dbias[2 * c + 1], partial.y);
    }
}

// Coarsened (G>1) variant of the kernel above: folds G lines (folded leading/trailing dims, i.e.
// grid.x) per block. The per-line fixed cost here (v-window smem staging + a global atomicAdd
// flush of the [K][CB] partial into the tiny [K,C] dW) doesn't shrink with D, but at small D each
// block's real work (DB output cols x K taps) does -- so at small D that fixed cost, and above
// all the GLOBAL atomic contention on dW (every block's flush hits the same K*C floats),
// dominates and the block count itself is the problem. Folding G lines into one block divides the
// block count (and so the dW flush traffic/contention) by ~G while leaving the per-line
// v-window/tap-loop work unchanged; the dwp partial simply accumulates across all G lines before
// a single flush. Only ever launched for G>1 (D<=32, small blocks, see dw1d_back_g_for) -- G==1
// (D>32) uses dw1d_fused_back_f32_single above instead (see its comment for why).
//
// KNOWN PRE-EXISTING HANG (2026-09-22, out of scope here, see dw_1d_back.md): some large-D odd-K
// shapes (e.g. K=17/25/27/31/33/35, D>=200, various S) intermittently hang -- CONFIRMED present
// in the untouched pre-coarsening kernel too (bisected against git HEAD), so it predates and is
// unrelated to the G-coarsening work in this file. Does not reproduce under `compute-sanitizer
// --tool synccheck` or `cuda-gdb` (both change scheduling enough to avoid it -- the fingerprint
// of a race, not a deterministic logic bug). Left for a dedicated future debugging session. Also
// out of reach here since this kernel is never launched at the D>=128 shapes where it was seen
// (G==1 there routes to dw1d_fused_back_f32_single).
template <int K, int RX, int CB, int DBT, int S, bool TrivialT,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
// Size-conditional minBlocksPerSM: strict (1) only for the large CB*DBT=512 (DBF=16) case where
// the g-loop's reg pressure can hit the SM's per-thread budget (e.g. K=27+,S=2 -> 128 regs ->
// silent cudaErrorLaunchOutOfResources); permissive (4) everywhere else -- a flat `,1` here was
// measured to regress large-K, S=2 codegen at smaller block sizes (e.g. K=37,D=48,S=2: 3x slower)
// even though no crash risk exists there. In practice G>1 only ever launches at D<=32 (small
// blocks, CB*DBT well under 256), so the strict branch is dead code today -- kept as a guard rail
// in case dw1d_back_g_for's bucket ever grows.
__launch_bounds__(CB *DBT, (CB * DBT > 256 ? 1 : 4))
    __global__ void dw1d_fused_back_f32(const float *__restrict__ x, const float *__restrict__ w,
                                        const float *__restrict__ v, float *__restrict__ dW,
                                        float *__restrict__ dX, int C, int D, int Dout, int Targ,
                                        long long NLines, int G, const float *__restrict__ preactivation = nullptr,
                                        float *__restrict__ dbias = nullptr)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    float (*sv)[CB] = reinterpret_cast<float (*)[CB]>(smf);            // [VW][CB] v window (dX AND dW)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB] partial dW (accumulated across this block's G lines)
    float *biasPartials = smf + (VW + K) * CB;

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = dw1d_padding_left(K);
    const int ch = threadIdx.x;                        // channel within block
    const int c = blockIdx.z * CB + ch;                // global channel
    const bool cValid = !Tail || c < C;
    const int tx = threadIdx.y;                        // col-subtile within block
    const int base = blockIdx.y * DB;                  // first ipos (D-space) this block owns
    const long long line0 = (long long)blockIdx.x * G; // first of this block's G lines, on grid.x
    const int oc0 = tx * RX;
    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation

    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f; // zeroed once; every g below accumulates into it (no per-line flush)
    if (dbias)
        biasPartials[tx * CB + ch] = 0.f;

    for (int g = 0; g < G; ++g)
    {
        const long long line = line0 + g;
        const bool lineValid = line < NLines; // last block may own fewer than G lines
        const long long leadingIdx = lineValid ? line / T : 0;
        const long long trailingIdx = lineValid ? line % T : 0;

        float biasSum = 0.f;
        for (int s = tx; s < VW; s += blockDim.y)
        {
            const int opos = oposLo + s;
            sv[s][ch] = (cValid && lineValid && opos >= 0 && opos < Dout)
                            ? dw1d_load_grad<Activation>(v, preactivation, ((leadingIdx * Dout + opos) * T + trailingIdx) * C + c)
                            : 0.f;
            if (dbias && cValid && lineValid && opos >= 0 && opos < Dout && opos * S >= base && opos * S < base + DB)
                biasSum += sv[s][ch];
        }
        if (dbias)
            biasPartials[tx * CB + ch] += biasSum;
        __syncthreads(); // RAW for sv (+ dwp zero on g==0); also the WAR barrier for the PREVIOUS g's sv reads

        float acc[RX]; // dX accumulators (output-stationary)
        float xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            acc[rx] = 0.f;
            const int ipos = base + oc0 + rx;
            xq[rx] = (cValid && lineValid && ipos < D) ? x[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] : 0.f;
        }

#pragma unroll
        for (int j = 0; j < JMAX; ++j)
        {
            if constexpr (S == 1)
            {
                const int kx = j;
                const float wv = cValid ? w[(long long)kx * C + c] : 0.f;
                float dwsum = 0.f; // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int opos = base + oc0 + rx + r - kx;
                    const float vv = sv[opos - oposLo][ch];
                    acc[rx] = fmaf(vv, wv, acc[rx]);
                    dwsum = fmaf(vv, xq[rx], dwsum);
                }
                atomicAdd(&dwp[kx][ch], dwsum);
            }
            else
            {
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int ipos = base + oc0 + rx;
                    const int rq = (ipos + r) % S;
                    const int kx = rq + j * S;
                    if (kx < K)
                    {
                        const int opos0 = (ipos + r) / S;
                        const float vv = sv[opos0 - j - oposLo][ch];
                        const float wv = cValid ? w[(long long)kx * C + c] : 0.f;
                        acc[rx] = fmaf(vv, wv, acc[rx]);
                        atomicAdd(&dwp[kx][ch], vv * xq[rx]); // no cross-rx kx sharing possible here
                    }
                }
            }
        }

        // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store guard, the
        // common full-tile case) vs a guarded path for the trailing partial tile when D is not a
        // multiple of DB (ceil-div grid.y). `base + DB <= D` is warp-uniform, so no divergence.
        if (cValid && lineValid)
        {
            if (base + DB <= D)
            {
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                    dX[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * C + c] = acc[rx];
            }
            else
            {
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int ipos = base + oc0 + rx;
                    if (ipos < D)
                        dX[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] = acc[rx];
                }
            }
        }
        __syncthreads(); // all reads of sv (+ dX writes) must finish before the next g overwrites sv;
                         // for the LAST g this is also the RAW barrier the flush below needs.
    }

    if (cValid)
    {
        for (int s = tx; s < K; s += blockDim.y)
            atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
    }
    if (dbias && tx == 0 && cValid)
    {
        float partial = 0.f;
#pragma unroll
        for (int tile = 0; tile < DBT; ++tile)
            partial += biasPartials[tile * CB + ch];
        atomicAdd(&dbias[c], partial);
    }
}

// ---- launch dispatch (templated on <CBF,DBF,S>, runtime K walk; mirrors dw_1d.cuh) --------
template <int CBF, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
static void dispatch_fused_back_f32(int c, int k, const float *x, const float *w, const float *v,
                                    float *dW, float *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                    const float *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int DB = DBF * RX;
            constexpr int JMAX = (K + S - 1) / S;
            constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
            const int D = e.dwork, Dout = e.dout;
            const int G = dw1d_back_g_for(D);
            dim3 b(CBF, DBF);
            const size_t smem = (size_t)(VW + K + (dbias ? DBF : 0)) * CBF * sizeof(float);
            if (G == 1 || (K >= 35 && S != 1))
            {
                dim3 gs((unsigned)e.lines, (D + DB - 1) / DB, (c + CBF - 1) / CBF);
                if (e.t == 1)
                {
                    cudaFuncSetAttribute(dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, true, Activation, Tail>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, true, Activation, Tail><<<gs, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, preactivation, dbias);
                }
                else
                {
                    cudaFuncSetAttribute(dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, false, Activation, Tail>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, false, Activation, Tail><<<gs, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, preactivation, dbias);
                }
                return;
            }
            dim3 g((unsigned)((e.lines + G - 1) / G), (D + DB - 1) / DB, (c + CBF - 1) / CBF);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, S, true, Activation, Tail>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, S, true, Activation, Tail><<<g, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, e.lines, G, preactivation, dbias);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, S, false, Activation, Tail>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, S, false, Activation, Tail><<<g, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, e.lines, G, preactivation, dbias);
            }
        }
        else
            dispatch_fused_back_f32<CBF, DBF, S, K + 1, Khi, Activation, Tail>(c, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    }
}

// -- fused (dX + dW in one pass) --
template <int CBF, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
static void dispatch_fused_back_f32_c(int c, int dbf, int k, const float *x, const float *w, const float *v,
                                      float *dW, float *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                      const float *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_fused_back_f32<CBF, DBF, S, Klo, Khi, Activation, Tail>(c, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
        else
            dispatch_fused_back_f32_c<CBF, Klo, Khi, S, DBF + 1, DBFhi, Activation, Tail>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    }
}

// Select C=3, multiple-of-32 fast path, or tail-guarded even C for a fixed (template) S.
template <int Klo, int Khi, int S,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_f32_cwalk(int c, int k, const float *x, const float *w, const float *v,
                                          float *dW, float *dX, Dw1dExtents e, cudaStream_t stream,
                                          const float *preactivation = nullptr, float *dbias = nullptr)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
        dispatch_fused_back_f32_c<3, Klo, Khi, S, 1, TX, Activation, false>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
        return;
    }
    const int dbf = dw1d_back_dbf_for(e.dwork, dw1d_rx_for_s(S), k);
    if (c % CT == 0)
        dispatch_fused_back_f32_c<CT, Klo, Khi, S, 1, TX, Activation, false>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    else
        dispatch_fused_back_f32_c<CT, Klo, Khi, S, 1, TX, Activation, true>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
}

// ---- fused separable W->H, slab-blocked with an L2-resident intermediate ----------------------
// out = conv_H(conv_W(x, w_w, s_w), w_h, s_h) over the whole NHWC batch. The SB-image scratch is
// allocated internally on `stream` (DW1D_SCRATCH_ALLOC) so the caller supplies nothing beyond the
// input, the two tap sets, and the output. SB (default 2) sizes the L2-resident working set:
// SB*midPlane bytes must fit L2 (48 MB on L4) for the fusion to pay off; too large spills L2 and
// degrades to a plain whole-batch two-pass.
//
// The slab loop lives HERE, once, parameterized on how a single-axis pass is launched:
//   pass(spatial2, axis, stride, nb, src, wts, dst)
// The deployed entry passes a slice-router launcher; a single-TU harness passes a header-only one.
// Both drive the identical loop, so the strided/non-square plane arithmetic is what gets tested
// rather than a copy of it.
template <int SB, class E, class PassFn>
static inline void dw1d_fused_slab(int c, const int *spatial, int rank, int sw, int sh,
                                   const E *x, const E *w_w, const E *w_h, E *out, int N,
                                   cudaStream_t stream, PassFn &&pass)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};

    E *mid = nullptr; // reused SB-plane intermediate (stays L2-resident)
    DW1D_SCRATCH_ALLOC(&mid, (size_t)SB * p.mid * sizeof(E), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB); // last slab may be short
        pass(spIn, Dw1dAxis::W, sw, nb, x + (size_t)s * p.in, w_w, mid);
        pass(spMid, Dw1dAxis::H, sh, nb, (const E *)mid, w_h, out + (size_t)s * p.out);
    }
    DW1D_SCRATCH_FREE(mid, stream);
}

template <int SB, Dw1dActivation Activation, class E, class PassFn>
static inline void dw1d_fused_slab_activated(int c, const int *spatial, int rank, int sw, int sh,
                                             const E *x, const E *w_w, const E *w_h, E *out,
                                             E *preactivation, int N, cudaStream_t stream, PassFn &&pass)
{
    auto axis_pass = [&](const int *s2, Dw1dAxis axis, int stride, int nb,
                         const E *src, const E *wts, E *dst)
    {
        if (axis == Dw1dAxis::W)
            pass(s2, axis, stride, nb, src, wts, dst, static_cast<E *>(nullptr),
                 Dw1dActivationTag<Dw1dActivation::None>{});
        else
        {
            E *saved = nullptr;
            if constexpr (Activation != Dw1dActivation::None)
                saved = preactivation ? preactivation + (dst - out) : nullptr;
            pass(s2, axis, stride, nb, src, wts, dst, saved, Dw1dActivationTag<Activation>{});
        }
    };
    dw1d_fused_slab<SB>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, axis_pass);
}

template <int SB, Dw1dActivation Activation, class E, class PassFn, class BackFn>
static inline void dw1d_fused_back_slab_activated(int c, const int *spatial, int rank, int sw, int sh,
                                                  const E *x, const E *w_w, const E *w_h,
                                                  const E *dout, const E *preactivation, E *dx,
                                                  float *dw_w, float *dw_h, int k, int N,
                                                  cudaStream_t stream, PassFn &&pass, BackFn &&back)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};
    E *mid = nullptr, *dmid = nullptr;
    DW1D_SCRATCH_ALLOC(&mid, (size_t)SB * p.mid * sizeof(E), stream);
    DW1D_SCRATCH_ALLOC(&dmid, (size_t)SB * p.mid * sizeof(E), stream);
    cudaMemsetAsync(dw_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dw_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long slab = 0; slab < p.Neff; slab += SB)
    {
        const int nb = (int)((p.Neff - slab < SB) ? p.Neff - slab : SB);
        const E *saved = nullptr;
        if constexpr (Activation != Dw1dActivation::None)
            saved = preactivation + (size_t)slab * p.out;
        pass(spIn, Dw1dAxis::W, sw, nb, x + (size_t)slab * p.in, w_w, mid,
             static_cast<E *>(nullptr), Dw1dActivationTag<Dw1dActivation::None>{});
        back(spMid, Dw1dAxis::H, sh, nb, mid, w_h, dout + (size_t)slab * p.out,
             dmid, dw_h, saved, Dw1dActivationTag<Activation>{});
        back(spIn, Dw1dAxis::W, sw, nb, x + (size_t)slab * p.in, w_w, dmid,
             dx + (size_t)slab * p.in, dw_w, static_cast<const E *>(nullptr),
             Dw1dActivationTag<Dw1dActivation::None>{});
    }
    DW1D_SCRATCH_FREE(mid, stream);
    DW1D_SCRATCH_FREE(dmid, stream);
}

// Deployed f32 entry: drives the slab loop through the slice routers. `spatial`/`rank` carry the
// real extents and s_w/s_h the per-axis stride, so this is now the same generality as the _ext
// twin below -- that one just skips the slices (single-TU builds).
// Guarded by DW1D_DTYPES_F32 (the DW1D_DTYPES build filter): the f32 slice routers it calls are
// generated only in f32-including builds.
#if DW1D_DTYPES_F32
static inline void dispatch_fused_wh(int c, const int *spatial, int rank, int k, int sw, int sh,
                                     const float *x, const float *w_w, const float *w_h, float *out,
                                     int N, cudaStream_t stream = 0, int SBsel = 2,
                                     Dw1dActivation activation = Dw1dActivation::None, float *preactivation = nullptr,
                                     const float *bias_w = nullptr, const float *bias_h = nullptr)
{
    auto pass = [&](const int *s2, Dw1dAxis ax, int st, int nb, const float *src, const float *wts, float *dst)
    {
        const auto mode = ax == Dw1dAxis::H ? activation : Dw1dActivation::None;
        float *saved = ax == Dw1dAxis::H && preactivation ? preactivation + (dst - out) : nullptr;
        const float *bias = ax == Dw1dAxis::W ? bias_w : bias_h;
        dispatch_smem_f32_mt(c, s2, 2, k, src, wts, dst, nb, stream, ax, st, mode, saved, bias);
    };
    if (SBsel >= 32)
        dw1d_fused_slab<32>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 16)
        dw1d_fused_slab<16>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 8)
        dw1d_fused_slab<8>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 4)
        dw1d_fused_slab<4>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 2)
        dw1d_fused_slab<2>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else
        dw1d_fused_slab<1>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
}
#endif // DW1D_DTYPES_F32

// ---- fused separable W->H BACKWARD, slab-blocked with L2-resident mid/dmid ---------------------
// Backward of the forward above: given the upstream gradient dout = dL/dout, produce dx, dw_w, dw_h
// for out = conv_H(conv_W(x, w_w), w_h). Backprop runs the two 1D-conv backwards in reverse order
// (H then W), each through the SAME unified backward entry dispatch_back_f32 (dX + dW for one axis)
// that the standalone backward uses -- exactly how the forward above reuses the unified forward
// kernel. It is flat/runtime (not a template chain like the forward) because dispatch_back_f32 is
// itself a flat runtime entry; there is no compile-time leaf to reach.
//
//   mid        = conv_W(x, w_w)            recomputed here (the forward W intermediate is not saved),
//                                          so backward is self-contained given x, w_w, w_h and dout.
//   dmid, dw_h = back_H(mid, w_h; dout)    dispatch_back_f32 axis=H -> dX=dmid, dW=dw_h
//   dx,   dw_w = back_W(x,   w_w; dmid)    dispatch_back_f32 axis=W -> dX=dx,   dW=dw_w
//
// Same slab concept as the forward: process SB images at a time through small REUSED mid/dmid
// scratches (allocated internally on `stream`) so both stay L2-resident across the three passes and
// never round-trip DRAM. dw_w/dw_h are split-K reductions over the WHOLE batch, so they are zeroed
// ONCE here and each slab ACCUMULATES into them -- dispatch_back_f32 is called with zero=false (it
// would otherwise memset dW per slab and drop earlier slabs). SB occupies the same template slot as
// the forward; override via dispatch_fused_wh_back<SB>(...).

// Deployed any-shape fused backward (slice-routed). Pass structure and extents per pass are
// identical to dispatch_fused_wh_back_ext below; only the launcher differs.
// Guarded by DW1D_DTYPES_F32 (the DW1D_DTYPES build filter), as dispatch_fused_wh above.
#if DW1D_DTYPES_F32
static inline void dispatch_fused_wh_back(int c, const int *spatial, int rank, int k, int sw, int sh,
                                          const float *x, const float *w_w, const float *w_h,
                                          const float *dout, float *dx, float *dw_w, float *dw_h,
                                          int N, cudaStream_t stream = 0, int SB = 2,
                                          Dw1dActivation activation = Dw1dActivation::None, const float *preactivation = nullptr,
                                          const float *bias_w = nullptr, float *dbias_w = nullptr, float *dbias_h = nullptr)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};
    float *mid = nullptr, *dmid = nullptr;
    DW1D_SCRATCH_ALLOC(&mid, (size_t)SB * p.mid * sizeof(float), stream);
    DW1D_SCRATCH_ALLOC(&dmid, (size_t)SB * p.mid * sizeof(float), stream);
    cudaMemsetAsync(dw_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dw_h, 0, (size_t)k * c * sizeof(float), stream);
    if (dbias_w)
        cudaMemsetAsync(dbias_w, 0, (size_t)c * sizeof(float), stream);
    if (dbias_h)
        cudaMemsetAsync(dbias_h, 0, (size_t)c * sizeof(float), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
        const float *xs = x + (size_t)s * p.in;
        const float *douts = dout + (size_t)s * p.out;
        float *dxs = dx + (size_t)s * p.in;
        dispatch_smem_f32_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, sw,
                             Dw1dActivation::None, nullptr, bias_w);
        const float *saved = preactivation ? preactivation + (size_t)s * p.out : nullptr;
        dispatch_back_f32(c, spMid, 2, k, mid, w_h, dmid, dw_h, douts, nb, stream, Dw1dAxis::H, false, sh, activation, saved, dbias_h);
        dispatch_back_f32(c, spIn, 2, k, xs, w_w, dxs, dw_w, dmid, nb, stream, Dw1dAxis::W, false, sw,
                          Dw1dActivation::None, nullptr, dbias_w);
    }
    DW1D_SCRATCH_FREE(mid, stream);
    DW1D_SCRATCH_FREE(dmid, stream);
}
#endif // DW1D_DTYPES_F32

// Deployed any-shape h2 fused backward; dW accumulates in FP32 and is down-converted once.
template <typename E>
static inline void dispatch_fused_wh_back_h2(int c, const int *spatial, int rank, int k, int sw, int sh,
                                             const E *x, const E *w_w, const E *w_h,
                                             const E *dout, E *dx, E *dw_w, E *dw_h,
                                             int N, cudaStream_t stream = 0, int SB = 4,
                                             Dw1dActivation activation = Dw1dActivation::None, const E *preactivation = nullptr,
                                             const E *bias_w = nullptr, E *dbias_w = nullptr, E *dbias_h = nullptr)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};
    E *mid = nullptr, *dmid = nullptr;
    DW1D_SCRATCH_ALLOC(&mid, (size_t)SB * p.mid * sizeof(E), stream);
    DW1D_SCRATCH_ALLOC(&dmid, (size_t)SB * p.mid * sizeof(E), stream);
    float *dWf_w = nullptr, *dWf_h = nullptr;
    const size_t weightCount = (size_t)k * c;
    const size_t count_w = weightCount + (dbias_w ? c : 0);
    const size_t count_h = weightCount + (dbias_h ? c : 0);
    DW1D_SCRATCH_ALLOC(&dWf_w, count_w * sizeof(float), stream);
    DW1D_SCRATCH_ALLOC(&dWf_h, count_h * sizeof(float), stream);
    cudaMemsetAsync(dWf_w, 0, count_w * sizeof(float), stream);
    cudaMemsetAsync(dWf_h, 0, count_h * sizeof(float), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
        const E *xs = x + (size_t)s * p.in;
        const E *douts = dout + (size_t)s * p.out;
        E *dxs = dx + (size_t)s * p.in;
        dispatch_smem_pipe_h2_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, sw,
                                 Dw1dActivation::None, nullptr, bias_w);
        const E *saved = preactivation ? preactivation + (size_t)s * p.out : nullptr;
        dispatch_back_h2_accum(c, spMid, 2, k, mid, w_h, dmid, dWf_h, douts, nb, stream, Dw1dAxis::H, sh,
                               activation, saved, dbias_h ? dWf_h + weightCount : nullptr);
        dispatch_back_h2_accum(c, spIn, 2, k, xs, w_w, dxs, dWf_w, dmid, nb, stream, Dw1dAxis::W, sw,
                               Dw1dActivation::None, static_cast<const E *>(nullptr), dbias_w ? dWf_w + weightCount : nullptr);
    }
    const long long n = (long long)k * c;
    const int nthr = 256, nblk = (int)((n + nthr - 1) / nthr);
    if (dbias_w)
        dw1d_cast_gradients<<<(count_w + nthr - 1) / nthr, nthr, 0, stream>>>(dWf_w, dw_w, n, dbias_w, c);
    else
        dw1d_cast_f32_to<<<nblk, nthr, 0, stream>>>(dWf_w, dw_w, n);
    if (dbias_h)
        dw1d_cast_gradients<<<(count_h + nthr - 1) / nthr, nthr, 0, stream>>>(dWf_h, dw_h, n, dbias_h, c);
    else
        dw1d_cast_f32_to<<<nblk, nthr, 0, stream>>>(dWf_h, dw_h, n);
    DW1D_SCRATCH_FREE(mid, stream);
    DW1D_SCRATCH_FREE(dmid, stream);
    DW1D_SCRATCH_FREE(dWf_w, stream);
    DW1D_SCRATCH_FREE(dWf_h, stream);
}

// ---- fused separable W->H, half2 (fp16) forward -----------------------------------------------
// fp16 twin of dispatch_fused_wh. Same slab-blocked / L2-resident-intermediate design, but built on
// the deployed pipelined h2 forward (dispatch_smem_pipe_h2_mt -- the slice router the standalone
// p3d.dw_1d_half_pipe op uses) as the single-axis building block. Because the building block is a
// slice router (flat runtime, TUs linked at extension-build time), this path is flat runtime (c,d,k)
// and is exercised via the extension, not a single-TU harness -- exactly like the backward below.
//
// SB default is 4 (not the f32 side's 2): fp16 images are 2MB, so SB=4's 16MB working set still keeps
// mid L2-resident while giving 2x more blocks/launch than SB=2 -- measured ~1.07-1.20x over SB=2 for
// the h2 forward across K (the block-starved large-K passes benefit most). SB=2 stays optimal for f32
// because its 4MB images put SB=4 at 32MB, near the L2 edge.
// Deployed h2 entry; twin of dispatch_fused_wh.
template <typename E>
static inline void dispatch_fused_wh_h2(int c, const int *spatial, int rank, int k, int sw, int sh,
                                        const E *x, const E *w_w, const E *w_h, E *out,
                                        int N, cudaStream_t stream = 0, int SBsel = 4,
                                        Dw1dActivation activation = Dw1dActivation::None, E *preactivation = nullptr,
                                        const E *bias_w = nullptr, const E *bias_h = nullptr)
{
    auto pass = [&](const int *s2, Dw1dAxis ax, int st, int nb, const E *src, const E *wts, E *dst)
    {
        const auto mode = ax == Dw1dAxis::H ? activation : Dw1dActivation::None;
        E *saved = ax == Dw1dAxis::H && preactivation ? preactivation + (dst - out) : nullptr;
        const E *bias = ax == Dw1dAxis::W ? bias_w : bias_h;
        dispatch_smem_pipe_h2_mt(c, s2, 2, k, src, wts, dst, nb, stream, ax, st, mode, saved, bias);
    };
    if (SBsel >= 32)
        dw1d_fused_slab<32>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 16)
        dw1d_fused_slab<16>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 8)
        dw1d_fused_slab<8>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 4)
        dw1d_fused_slab<4>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 2)
        dw1d_fused_slab<2>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else
        dw1d_fused_slab<1>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
}

template <int CBH, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
static void dispatch_fused_back_h2(int c, int k, const E *x, const E *w, const E *v,
                                   float *dW, E *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                   const E *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int DB = DBF * RX;
            constexpr int JMAX = (K + S - 1) / S;
            constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
            const int D = e.dwork, Dout = e.dout;
            const int Ch = c / 2;
            const int G = dw1d_back_g_for(D);
            dim3 b(CBH, DBF);
            const size_t smem = (size_t)(VW * CBH) * sizeof(typename Dw1dPair<E>::P) + (size_t)((K + (dbias ? DBF : 0)) * CBH) * sizeof(float2);
            if (G == 1 || (K >= 35 && S != 1))
            {
                dim3 gs((unsigned)e.lines, (D + DB - 1) / DB, (Ch + CBH - 1) / CBH);
                if (e.t == 1)
                {
                    cudaFuncSetAttribute(dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, true, E, Activation, Tail>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, true, E, Activation, Tail><<<gs, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, preactivation, dbias);
                }
                else
                {
                    cudaFuncSetAttribute(dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, false, E, Activation, Tail>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, false, E, Activation, Tail><<<gs, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, preactivation, dbias);
                }
                return;
            }
            dim3 g((unsigned)((e.lines + G - 1) / G), (D + DB - 1) / DB, (Ch + CBH - 1) / CBH);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, S, true, E, Activation, Tail>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, S, true, E, Activation, Tail><<<g, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, e.lines, G, preactivation, dbias);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, S, false, E, Activation, Tail>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, S, false, E, Activation, Tail><<<g, b, smem, stream>>>(x, w, v, dW, dX, c, D, Dout, e.t, e.lines, G, preactivation, dbias);
            }
        }
        else
            dispatch_fused_back_h2<CBH, DBF, S, K + 1, Khi, E, Activation, Tail>(c, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    }
}

// -- fused (dX + dW in one pass) -- (walk DBF, D runtime; mirrors the f32 backward side)
template <int CBH, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, typename E,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
static void dispatch_fused_back_h2_c(int c, int dbf, int k, const E *x, const E *w, const E *v,
                                     float *dW, E *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                     const E *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_fused_back_h2<CBH, DBF, S, Klo, Khi, E, Activation, Tail>(c, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
        else
            dispatch_fused_back_h2_c<CBH, Klo, Khi, S, DBF + 1, DBFhi, E, Activation, Tail>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    }
}

// Select C=3, fast multiple-of-64/32 paths, or tail-guarded even C for a fixed (template) S.
template <int Klo, int Khi, int S, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_h2_cwalk(int c, int k, const E *x, const E *w, const E *v,
                                         float *dW, E *dX, Dw1dExtents e, cudaStream_t stream,
                                         const E *preactivation = nullptr, float *dbias = nullptr)
{
    if (c == 3)
    {
        dispatch_back_scalar_c3<S, true, true, false, E, Activation>(k, x, w, v, dW, dX, e, stream, preactivation, dbias);
        return;
    }
    const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
    if (c % (2 * CT) == 0)
        dispatch_fused_back_h2_c<CT, Klo, Khi, S, 1, TX, E, Activation, false>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    else if (c % CT == 0)
        dispatch_fused_back_h2_c<CT / 2, Klo, Khi, S, 1, TX, E, Activation, false>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    else
        dispatch_fused_back_h2_c<CT, Klo, Khi, S, 1, TX, E, Activation, true>(c, dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
}
