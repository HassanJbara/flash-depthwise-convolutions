// 1D depthwise conv (NHWC), along the W axis, on the SAME 2D input as the other
// kernels (x[N][D][D][C], N=8 C=64 D=128). Purpose: test whether a 1D depthwise
// stays flat in K to large K (the factorization hypothesis: 3x fused 1D passes give
// flat scaling because each pass is K taps/out (linear) with ~1-pass load traffic).
//
// Design mirrors the register-blocked 2D kernel so the comparison is apples-to-apples:
//   NHWC, warp = 32 contiguous channels (coalesced). Each thread owns 1 channel and
//   RX output columns; loads a register window win[RX+K-1] along W ONCE and reuses each
//   value across the K taps -> loads/out = (RX+K-1)/RX, FMAs/out = K.
//   half2 path, interior fast-path (skip bounds checks), optional compile-time D (DCONST).
#pragma once

#include <cstdio> // fprintf for the K>D degenerate-conv warning
#include <cuda_fp16.h>
#include <cuda_pipeline.h> // cp.async for the double-buffered pipelined variant

#define CT 32 // channels per block-x (one warp), coalesced in NHWC

#ifndef RXV
#define RXV 8 // output columns per thread (register blocking along W)
#endif

#ifndef GVAL
#define GVAL 2 // rows processed per block in the double-buffered pipelined variant
#endif

#ifndef TX
#define TX 16 // column tiles per block (TX*RX = output columns per block)
#endif

#ifndef KUNROLL
#define KUNROLL 48 // bounded unroll factor for the K (tap) loop in the fp32-accumulate h2 kernels.
                   // should stay below large K — U>=K re-triggers the full-unroll register-spill cliff (U=96 @K=95).
#endif

// #pragma unroll does not macro-expand its argument; route through _Pragma so KUNROLL
// (a plain integer macro, overridable via -DKUNROLL=N) expands to its value.
#define DW_DO_PRAGMA(x) _Pragma(#x)
#define DW_UNROLL(n) DW_DO_PRAGMA(unroll n)

constexpr int dw1d_cbf(int C) { return (C < CT) ? C : CT; }             // channels/block, f32
constexpr int dw1d_cbh(int C) { return ((C / 2) < CT) ? (C / 2) : CT; } // half2-channels/block, h2
// working-axis tile count (blockDim.y). Clamped to >=1 so tiny D (D<RX) still launches one tile
// (its DB=RX>D positions are covered by the in-kernel bounds guards + ceil-div grid.y). Caps at TX,
// so DB=TX*RX is the per-block span for any D>=TX*RX and larger D is covered by extra grid.y tiles.
constexpr int dw1d_dbf(int D, int RX)
{
    const int t = (D < (TX * RX)) ? (D / RX) : TX;
    return t < 1 ? 1 : t;
}

enum class Dw1dAxis
{
    W, // last spatial axis (fastest-varying in memory)  -> T = 1
    H, // spatial axis before W                          -> T = D
    Z, // spatial axis before H                          -> T = D*D
};

// ---- tiled-row shared-memory variant (unified across axes via the trailing factor T) -----
// One block owns CB channels and DB = DBT*RX positions along the WORKING axis of one folded
// line. The tile + its K-1 zero-padded halo is staged into smem ONCE, cooperatively, so every
// input element is read from DRAM once + halo overlap. The window lives in smem, not registers,
// so per-thread register use is O(RX) (only acc[RX]) and constant in K -> no spill/occupancy
// cliff as K grows. blockDim.y = DBT tiles and grid.y = D/(DBT*RX) cover the working axis, so it
// scales to any D. smem = (DBT*RX+K-1)*CB*sizeof(elem). DBT: working-axis tile count, blockDim.y.
//
// The SAME body computes any single-axis 1D pass; only the compile-time trailing factor T changes:
//   addr = ((leadingIdx*D + workingIdx)*T + trailingIdx)*C + c   (NHWC),
//   leadingIdx = blockIdx.x / T, trailingIdx = blockIdx.x % T.
//   T = product of spatial axes AFTER the working axis:
//     W-pass: T = 1  -> leadingIdx = folded (n,h), trailingIdx = 0
//     H-pass: T = D  -> leadingIdx = n,            trailingIdx = w
//   T is a compile-time constant: T=1 folds /T,%T,*T away (W is bit-identical to the old
//   rowbase = blockIdx.x*D code); T=D (a power of two) strength-reduces /T,%T to a shift/mask.
//   grid.x = folded non-working dims (leading*T+trailing); grid.y = working tiles; grid.z = channels.

template <int K, int RX, int CB, int DBT, Dw1dAxis Axis>
__global__ void dw1d_f32(const float *__restrict__ x, const float *__restrict__ w,
                         float *__restrict__ out, int C, int D)
{
    __shared__ float sm[(DBT * RX) + K - 1][CB]; // CB = channels/block (<=CT); sized to the tile, no CT over-alloc
    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1; // W-pass folds to 1
    else if constexpr (Axis == Dw1dAxis::H)
        T = D; // H-pass is runtime D
    else
        T = (long long)D * D; // Z-pass is runtime D*D
    const int r = K / 2;
    const int ch = threadIdx.x;                       // channel within block (0..CB-1)
    const int c = blockIdx.z * CB + ch;               // global channel
    const int ty = threadIdx.y;                       // working-axis tile within the block (0..DBT-1)
    const long long line = (long long)blockIdx.x;     // folded non-working dims (leading*T + trailing); on grid.x (>65535)
    const long long leadingIdx = line / T;            // W (T=1): folded (n,h); H (T=D): n
    const long long trailingIdx = line % T;           // W (T=1): 0;            H (T=D): w
    const int workingStart = blockIdx.y * (DBT * RX); // first output position this block owns along the working axis
    const int SW = (DBT * RX) + K - 1;                // staged positions [-r .. DBT*RX-1+r]

    // Additive addressing: addr = ((leadingIdx*D + workingIdx)*T + trailingIdx)*C + c expands to
    // base0 + workingIdx*strideW with strideW = T*C. Consecutive loop steps advance workingIdx by a
    // constant, so we carry `addr` by a constant `step` instead of recomputing workingIdx*T*C each
    // iteration. This matters because T is now a runtime value on the H-pass (see above): without it,
    // the fold-free `*T` becomes a per-iteration 64-bit multiply over the ~(D+K) halo loads and costs
    // ~10% on H at large K. With it, the H-pass matches the old compile-time-T speed. (W-pass, T=1,
    // is unaffected either way.)
    const long long strideW = (long long)T * C;
    const long long base0 = (leadingIdx * (long long)D * T + trailingIdx) * C + c; // addr at workingIdx = 0
    const long long step = (long long)blockDim.y * strideW;
    long long addr = base0 + (long long)(workingStart + ty - r) * strideW;

    for (int i = ty; i < SW; i += blockDim.y, addr += step)
    {
        const int workingIdx = workingStart + i - r;
        if (workingIdx >= 0 && workingIdx < D)
            sm[i][ch] = x[addr];
        else
            sm[i][ch] = 0.f; // halo padding
    }
    __syncthreads();

    float acc[RX];
#pragma unroll
    for (int i = 0; i < RX; ++i)
        acc[i] = 0.f;

    const int o0 = ty * RX; // first output this thread owns
#pragma unroll
    for (int kx = 0; kx < K; ++kx)
    {
        const float wv = w[(long long)kx * C + c];
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            acc[rx] += sm[o0 + rx + kx][ch] * wv;
    }
    // Same additive addressing as the load: consecutive outputs advance workingIdx by 1 -> addr by strideW.
    long long oaddr = base0 + (long long)(workingStart + o0) * strideW;
#pragma unroll
    for (int j = 0; j < RX; j++, oaddr += strideW)
    {
        const int workingIdx = workingStart + o0 + j;
        // Guard the partial trailing tile when D is not a multiple of DBT*RX (grid.y is ceil-divided).
        // workingIdx depends only on block/tile indices, not on ch, so the whole warp takes the same
        // branch -> a warp-uniform predicated store, no divergence.
        if (workingIdx < D)
            out[oaddr] = acc[j];
    }
}

// ---- tiled smem, double-buffered cp.async pipeline ----------------------
// The plain tiled-width kernels above serialize DRAM (bulk load) and compute (bulk FMA)
// within a block; ncu shows they sit at ~89% of the DRAM roofline but de-saturate
// slightly at large K because the growing per-block compute phase is only overlapped
// across the 3 resident blocks/SM. This variant makes each block process G rows in a
// loop and prefetches row g+1 into a second smem buffer (via cp.async) WHILE computing
// row g from the first, so the DRAM engine stays busy through the compute phase.
// Cost: 2x smem/block (may drop occupancy at large K -> opt-in >48KB smem is required).
// (Only the h2 variant lives here — dw1d_smem_pipe_f32 is a reference-only kernel now in
// dw_1d_alt.cuh; the full K-sweep showed non-pipe f32 ties/beats it everywhere, so the
// simpler non-pipe dw1d_f32 above stays the deployed f32 kernel. See dw_1d.md.)

template <int K, int RX, int DBT, Dw1dAxis Axis>
__device__ __forceinline__ void pipe_load_h2(half2 *dst, const half2 *__restrict__ x2,
                                             long long line, int Ch, int D, int ch, int c, bool lineValid)
{
    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1; // W-pass folds to 1
    else if constexpr (Axis == Dw1dAxis::H)
        T = D; // H-pass is runtime D
    else
        T = (long long)D * D; // Z-pass is runtime D*D
    const int r = K / 2;
    const int SW = (DBT * RX) + K - 1;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int wstart = blockIdx.y * (DBT * RX);
    const int ty = threadIdx.y; // int copy: threadIdx.y is unsigned, so (wstart+ty-r) must not wrap
    // Inline (non-additive) addressing: unlike dw1d_f32, this kernel is register-bound (cp.async +
    // double buffering under __launch_bounds__(512), 64-reg ceiling for 2 blocks/SM). Carrying an
    // additive 64-bit `addr` here spills at large K; recomputing from the live int workingIdx keeps
    // the working set in registers. `line`'s single runtime div/mod (H-pass) is hoisted out of the loop.
    // NOTE: on the H-pass (runtime T=D) the extra div/mod + per-element runtime *T costs ~10-17% at
    // K>=95 vs the base kernel's compile-time power-of-2 T=128 (shift/mask); this is the accepted
    // price of arbitrary-D coverage (kept a single general kernel rather than a size-specialized fork).
    for (int s = ty; s < SW; s += blockDim.y)
    {
        const int workingIdx = s - r + wstart;
        // lineValid is false for a prefetched line that runs past N*D (odd N*D vs G): load zeros with
        // no global read so the commit still happens (keeps wait_prior counts compile-time) and the
        // block's bogus outputs for that line are later dropped by the `line < NLines` store guard.
        if (lineValid && workingIdx >= 0 && workingIdx < D)
            __pipeline_memcpy_async(&dst[s * CT + ch],
                                    &x2[((leadingIdx * (long long)D + workingIdx) * T + trailingIdx) * Ch + c], sizeof(half2));
        else
            dst[s * CT + ch] = __float2half2_rn(0.f);
    }
    __pipeline_commit();
}

template <int K, int RX, int G, int DBT, Dw1dAxis Axis>
__global__ void __launch_bounds__(CT * (128 / RX))
    dw1d_smem_pipe_h2(const half *__restrict__ x, const half *__restrict__ w,
                      half *__restrict__ out, int C, int D, int NLines)
{
    extern __shared__ half2 sm2[]; // 2 * ((DBT*RX) + K - 1) * CT, opt-in dynamic smem
    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1; // W-pass folds to 1
    else if constexpr (Axis == Dw1dAxis::H)
        T = D; // H-pass is runtime D
    else
        T = (long long)D * D; // Z-pass is runtime D*D
    const int SW = (DBT * RX) + K - 1;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * blockDim.x + ch;
    const int tx = threadIdx.y;
    const int oc0 = tx * RX;
    const int workingStart = blockIdx.y * (DBT * RX);
    const int gx = workingStart + (tx * RX);
    const long long row0 = (long long)blockIdx.x * G; // first folded line this block owns; on grid.x
    half2 *buf[2] = {sm2, sm2 + SW * CT};

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    // row0 is always < NLines (ceil-div grid); later rows in the G-loop may run past NLines when
    // N*D is not a multiple of G -> guard both the prefetch (avoids OOB global reads) and the store.
    pipe_load_h2<K, RX, DBT, Axis>(buf[0], x2, row0, Ch, D, ch, c, true);
#pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const long long line = row0 + g;
        half2 *cur = buf[g & 1];
        // Issue the prefetch whenever the compile-time slot exists (g+1<G) so the commit/wait_prior
        // counts stay compile-time immediates -- a runtime wait_prior arg serializes the cp.async
        // pipeline and cost ~15% at large K. Out-of-range lines are handled inside pipe_load_h2.
        if (g + 1 < G)
            pipe_load_h2<K, RX, DBT, Axis>(buf[(g + 1) & 1], x2, row0 + g + 1, Ch, D, ch, c,
                                           row0 + g + 1 < NLines);
        __pipeline_wait_prior(g + 1 < G ? 1 : 0);
        __syncthreads();

        float2 acc[RX]; // accumulate in float for accuracy
#pragma unroll
        for (int i = 0; i < RX; ++i)
            acc[i] = make_float2(0.f, 0.f);
        // Bounded unroll: fully unrolling K (up to 127) while holding RX float2
        // accumulators live makes ptxas cache the whole smem window in registers and
        // spill gigabytes to local memory at large K. Capping the factor keeps live
        // registers bounded (smem reloads are cheap; we are DRAM-bound, not smem-bound).
        DW_UNROLL(KUNROLL)
        for (int kx = 0; kx < K; ++kx)
        {
            const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const float2 xv = __half22float2(cur[(oc0 + rx + kx) * CT + ch]);
                acc[rx].x = fmaf(xv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(xv.y, wv.y, acc[rx].y);
            }
        }
        const long long leadingIdx = line / T;
        const long long trailingIdx = line % T;
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int workingIdx = gx + rx;
            // Skip lines past N*D (odd N*D vs G) and the partial trailing tile (odd D); warp-uniform.
            if (line < NLines && workingIdx < D)
                out2[((leadingIdx * (long long)D + workingIdx) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
        }
        __syncthreads();
    }
}

// ---- launch dispatch -------------------------------------------------------
// Each dispatcher is templated on <C, D, RX[, G]> and derives the per-block tiles
// (CBF/CBH via dw1d_cbf/cbh, DBF via dw1d_dbf) at compile time, so the caller only
// supplies the problem shape — no hand-computed CBF/CBH/DBF needed. K is selected at
// runtime by a recursive compile-time walk over odd K in [Klo, Khi] (defaults 3..127):
// the compiler instantiates every specialization and the runtime branch collapses to a
// single comparison chain. To change the supported range, pass explicit <..., Klo, Khi>.
// grid.x carries the folded non-working-dim count (N*D*D can exceed the 65535 grid.y/z cap);
// grid.z carries the channel-group count.

static inline int dw1d_clampK(int k, int D)
{
    if (k <= D)
        return k;
    int kk = D - ((D & 1) ? 0 : 1); // largest odd <= D
    static bool warned = false;
    if (!warned)
    {
        fprintf(stderr, "[dw1d] warning: K=%d > D=%d; clamping effective K to %d\n", k, D, kk);
        warned = true;
    }
    return kk;
}

template <int C, int D, int RX = RXV, int K = 3, int Khi = 127>
static void dispatch_smem_f32_cd(int k, const float *x, const float *w, float *o, int N,
                                 cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DBF = dw1d_dbf(D, RX);
            constexpr int DB = DBF * RX; // positions per block along the working axis
            dim3 g(N * D, (D + DB - 1) / DB, C / CBF);
            dim3 b(CBF, DBF);

            if (axis == Dw1dAxis::W)
                dw1d_f32<K, RX, CBF, DBF, Dw1dAxis::W><<<g, b, 0, stream>>>(x, w, o, C, D);
            else if (axis == Dw1dAxis::H)
                dw1d_f32<K, RX, CBF, DBF, Dw1dAxis::H><<<g, b, 0, stream>>>(x, w, o, C, D);
            else
                dw1d_f32<K, RX, CBF, DBF, Dw1dAxis::Z><<<g, b, 0, stream>>>(x, w, o, C, D);
        }
        else
            dispatch_smem_f32_cd<C, D, RX, K + 2, Khi>(k, x, w, o, N, stream, axis);
    }
}

// ---- forward f32 launch chain: full any-D>=3 coverage via a DBF walk (D stays runtime) ----------
// D is NOT a template parameter here (that would need ~126 instantiations); instead we walk the
// per-block tile count DBF = dw1d_dbf(D, RX) in [1, TX] (16 values) and pass D as a runtime arg.
// grid.y is ceil-divided so any D -- odd, non-power-of-2, or > TX*RX -- is fully covered, with the
// partial trailing tile handled by the in-kernel output guard. (The compile-time-D leaf
// dispatch_smem_f32_cd above is kept for the fused/backward callers that need <C,D> specialization.)
template <int C, int DBF, int RX = RXV, int K = 3, int Khi = 127>
static void dispatch_smem_f32_dbf(int k, const float *x, const float *w, float *o, int N, int D,
                                  cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX; // positions per block along the working axis
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 g(NLines, (D + DB - 1) / DB, C / CBF);
            dim3 b(CBF, DBF);

            if (axis == Dw1dAxis::W)
                dw1d_f32<K, RX, CBF, DBF, Dw1dAxis::W><<<g, b, 0, stream>>>(x, w, o, C, D);
            else if (axis == Dw1dAxis::H)
                dw1d_f32<K, RX, CBF, DBF, Dw1dAxis::H><<<g, b, 0, stream>>>(x, w, o, C, D);
            else
                dw1d_f32<K, RX, CBF, DBF, Dw1dAxis::Z><<<g, b, 0, stream>>>(x, w, o, C, D);
        }
        else
            dispatch_smem_f32_dbf<C, DBF, RX, K + 2, Khi>(k, x, w, o, N, D, stream, axis, use_3d);
    }
}

// Walk DBF in [1, TX]; the runtime dbf = dw1d_dbf(d, RX) selects the specialization.
template <int C, int Klo, int Khi, int RX = RXV, int DBF = 1, int DBFhi = TX>
static void dispatch_smem_f32_c(int dbf, int k, const float *x, const float *w, float *o, int N, int D,
                                cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_smem_f32_dbf<C, DBF, RX, Klo, Khi>(k, x, w, o, N, D, stream, axis, use_3d);
        else
            dispatch_smem_f32_c<C, Klo, Khi, RX, DBF + 1, DBFhi>(dbf, k, x, w, o, N, D, stream, axis, use_3d);
    }
}

template <int Klo = 3, int Khi = 127, int RX = RXV, int C = 32, int Chi = 128>
static void dispatch_smem_f32(int c, int d, int k, const float *x, const float *w, float *o, int N,
                              cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(d, RX);
            dispatch_smem_f32_c<C, Klo, Khi, RX>(dbf, k, x, w, o, N, d, stream, axis, use_3d);
        }
        else
            dispatch_smem_f32<Klo, Khi, RX, C + 32, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    }
}

template <int C, int D, int RX = RXV, int G = GVAL, int K = 3, int Khi = 127>
static void dispatch_smem_pipe_h2_cd(int k, const half *x, const half *w, half *o, int N,
                                     cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DBF = dw1d_dbf(D, RX);
            constexpr int DB = DBF * RX; // columns per block along W dimension
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBH, DBF);
            dim3 g((NLines + G - 1) / G, (D + DB - 1) / DB, (C / 2) / CBH); // pipelined: G rows per block
            const size_t smem_ph = (size_t)2 * (DB + K - 1) * CT * sizeof(half2);

            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::W><<<g, b, smem_ph, stream>>>(x, w, o, C, D, NLines);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::H><<<g, b, smem_ph, stream>>>(x, w, o, C, D, NLines);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::Z><<<g, b, smem_ph, stream>>>(x, w, o, C, D, NLines);
            }
        }
        else
        {
            dispatch_smem_pipe_h2_cd<C, D, RX, G, K + 2, Khi>(k, x, w, o, N, stream, axis, use_3d);
        }
    }
}

template <int C, int DBF, int RX = RXV, int G = GVAL, int K = 3, int Khi = 127>
static void dispatch_smem_pipe_h2_dbf(int k, const half *x, const half *w, half *o, int N, int D,
                                      cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX; // columns per block along W dimension
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBH, DBF);
            dim3 g((NLines + G - 1) / G, (D + DB - 1) / DB, (C / 2) / CBH); // pipelined: G rows per block
            const size_t smem_ph = (size_t)2 * (DB + K - 1) * CT * sizeof(half2);

            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::W><<<g, b, smem_ph, stream>>>(x, w, o, C, D, NLines);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::H><<<g, b, smem_ph, stream>>>(x, w, o, C, D, NLines);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, Dw1dAxis::Z><<<g, b, smem_ph, stream>>>(x, w, o, C, D, NLines);
            }
        }
        else
        {
            dispatch_smem_pipe_h2_dbf<C, DBF, RX, G, K + 2, Khi>(k, x, w, o, N, D, stream, axis, use_3d);
        }
    }
}

template <int C, int Klo, int Khi, int RX = RXV, int G = GVAL, int DBF = 1, int DBFhi = TX>
static void dispatch_smem_pipe_h2_c(int dbf, int k, const half *x, const half *w, half *o, int N, int D,
                                    cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
        {
            dispatch_smem_pipe_h2_dbf<C, DBF, RX, G, Klo, Khi>(k, x, w, o, N, D, stream, axis, use_3d);
        }
        else
        {
            dispatch_smem_pipe_h2_c<C, Klo, Khi, RX, G, DBF + 1, DBFhi>(dbf, k, x, w, o, N, D, stream, axis, use_3d);
        }
    }
}

template <int Klo = 3, int Khi = 127, int RX = RXV, int G = GVAL, int C = 32, int Chi = 128>
static void dispatch_smem_pipe_h2(int c, int d, int k, const half *x, const half *w, half *o, int N,
                                  cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(d, RX);
            dispatch_smem_pipe_h2_c<C, Klo, Khi, RX, G>(dbf, k, x, w, o, N, d, stream, axis, use_3d);
        }
        else
        {
            dispatch_smem_pipe_h2<Klo, Khi, RX, G, C + 32, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
        }
    }
}

// ---- parallel-build slice entry points -------------------------------------
// The full C x D x K instantiation tree is ~1000 kernels per op, and nvcc compiles
// a translation unit with a single-threaded cicc pass, so one .cu file cannot use
// more than one core. Each slice_*.cu below compiles one K-range (defined via the
// Klo/Khi template args above) in its own TU, so ninja builds them in parallel.
// The routers pick the TU whose range contains the runtime k. K buckets are chosen
// so the per-slice work (~sum of K, since the K-loop is fully unrolled) is balanced.
void dw1d_f32_slice0(int c, int d, int k, const float *x, const float *w, float *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_f32_slice1(int c, int d, int k, const float *x, const float *w, float *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_f32_slice2(int c, int d, int k, const float *x, const float *w, float *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_f32_slice3(int c, int d, int k, const float *x, const float *w, float *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);

void dw1d_pipe_h2_slice0(int c, int d, int k, const half *x, const half *w, half *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_pipe_h2_slice1(int c, int d, int k, const half *x, const half *w, half *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_pipe_h2_slice2(int c, int d, int k, const half *x, const half *w, half *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_pipe_h2_slice3(int c, int d, int k, const half *x, const half *w, half *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);

static inline void dispatch_smem_f32_mt(int c, int d, int k, const float *x, const float *w, float *o, int N,
                                        cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    k = dw1d_clampK(k, d); // K > D is degenerate; clamp to largest odd <= D (warns once)
    if (k <= 63)
        dw1d_f32_slice0(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (k <= 91)
        dw1d_f32_slice1(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (k <= 113)
        dw1d_f32_slice2(c, d, k, x, w, o, N, stream, axis, use_3d);
    else
        dw1d_f32_slice3(c, d, k, x, w, o, N, stream, axis, use_3d);
}

static inline void dispatch_smem_pipe_h2_mt(int c, int d, int k, const half *x, const half *w, half *o, int N,
                                            cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    k = dw1d_clampK(k, d);
    if (k <= 63)
        dw1d_pipe_h2_slice0(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (k <= 91)
        dw1d_pipe_h2_slice1(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (k <= 113)
        dw1d_pipe_h2_slice2(c, d, k, x, w, o, N, stream, axis, use_3d);
    else
        dw1d_pipe_h2_slice3(c, d, k, x, w, o, N, stream, axis, use_3d);
}
