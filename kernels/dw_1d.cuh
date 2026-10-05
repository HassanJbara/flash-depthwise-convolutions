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

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h> // cp.async for the double-buffered pipelined variant

#include "dw_1d_config.gen.cuh"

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

// 16-bit element traits for the "h2" (channel-pair) kernels: E = half or __nv_bfloat16 (sm_80+).
template <typename E>
struct Dw1dPair;

template <>
struct Dw1dPair<half>
{
    using P = half2;
    static __device__ __forceinline__ float2 to_f2(P v) { return __half22float2(v); }
    static __device__ __forceinline__ P from_f2(float2 v) { return __float22half2_rn(v); }
    static __device__ __forceinline__ float to_f(half v) { return __half2float(v); }
    static __device__ __forceinline__ half from_f(float v) { return __float2half_rn(v); }
    static __device__ __forceinline__ P zero() { return __float2half2_rn(0.f); }
};

template <>
struct Dw1dPair<__nv_bfloat16>
{
    using P = __nv_bfloat162;
    static __device__ __forceinline__ float2 to_f2(P v) { return __bfloat1622float2(v); }
    static __device__ __forceinline__ P from_f2(float2 v) { return __float22bfloat162_rn(v); }
    static __device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
    static __device__ __forceinline__ __nv_bfloat16 from_f(float v) { return __float2bfloat16_rn(v); }
    static __device__ __forceinline__ P zero() { return __float2bfloat162_rn(0.f); }
};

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

// Selects which spatial axis a pass convolves. Only used to BUILD the extents (dw1d_extents
// indexes spatial[] by it); the kernels themselves see just `bool TrivialT` (= T==1), since H
// and Z are indistinguishable once T is a runtime value.
enum class Dw1dAxis
{
    W, // last spatial axis (fastest-varying in memory)  -> T = 1
    H, // spatial axis before W                          -> T = trailing extent
    Z, // spatial axis before H                          -> T = product of the two trailing
};

// ---- tiled-row shared-memory variant (unified across axes via the trailing factor T) -----
// One block owns CB channels and DB = DBT*RX positions along the WORKING axis of one folded
// line. The tile + its K-1 zero-padded halo is staged into smem ONCE, cooperatively, so every
// input element is read from DRAM once + halo overlap. The window lives in smem, not registers,
// so per-thread register use is O(RX) (only acc[RX]) and constant in K -> no spill/occupancy
// cliff as K grows. blockDim.y = DBT tiles and grid.y = Dout/(DBT*RX) cover the working axis, so
// it scales to any D. smem = ((DBT*RX-1)*S+K)*CB*sizeof(elem). DBT: working-axis tile count.
//
// The SAME body computes any single-axis 1D pass; only the trailing factor T changes:
//   addr = ((leadingIdx*D + workingIdx)*T + trailingIdx)*C + c   (NHWC),
//   leadingIdx = blockIdx.x / T, trailingIdx = blockIdx.x % T.
//   T = product of spatial extents AFTER the working axis, passed in as a runtime arg:
//     2D W-pass: T = 1      -> leadingIdx = folded (n,h), trailingIdx = 0
//     2D H-pass: T = W      -> leadingIdx = n,            trailingIdx = w
//     3D Z-pass: T = H*W
//   Only T=1 (the W pass) is compile-time, selected by the TrivialT template so /T,%T,*T fold away.
//   Nothing here requires H==W: T and D are independent, which is what lets a strided pass along
//   one axis ([N][H][W/S][C]) feed the next pass along another. See Dw1dExtents below.
//   grid.x = folded non-working dims (paired for C=3, S=2); grid.y = working tiles; grid.z = channels.
//
// Also generalized over a compile-time stride S: output extent along the working axis is
// Dout = floor((D-1)/S)+1 (same-style padding, pad = K/2, matches PyTorch Conv1d stride
// semantics). At S=1, Dout==D and this is bit-identical to the unstrided kernel it replaces
// (SW=(DBT*RX-1)*S+K == DBT*RX+K-1, sm[(o0+rx)*S+kx] == sm[o0+rx+kx]).
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, int ROWS = 1, bool Causal = false>
__global__ void dw1d_f32(const float *__restrict__ x, const float *__restrict__ w,
                         float *__restrict__ out, int C, int D, int Dout, int Targ, long long NLines)
{
    constexpr int SW = (DBT * RX - 1) * S + K; // input positions needed for one block's output tile
    static_assert((long long)ROWS * SW * CB * (long long)sizeof(float) <= 48LL * 1024LL,
                  "dw1d_f32: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or add dynamic-smem opt-in");
    __shared__ float sm[ROWS][SW][CB];
    long long T;
    if constexpr (TrivialT)
        T = 1; // contiguous axis (the W pass): /T, %T, *T fold away
    else
        T = Targ; // trailing extent, which need not equal D once the tensor is non-square.
                  // Keep this an int: nvcc proves the sign-extended value fits 32 bits and
                  // strength-reduces line/T, %T to a 32-bit divide. A long long param here
                  // forces full 64-bit division and costs up to 18% on the H pass.
    constexpr int pad = Causal ? K - 1 : K / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int ty = threadIdx.y;
    const long long line = (long long)blockIdx.x * ROWS + threadIdx.z;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int workingStart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns

    const long long strideW = (long long)T * C;
    const long long baseIn = (leadingIdx * (long long)D * T + trailingIdx) * C + c;
    const long long step = (long long)blockDim.y * strideW;
    long long addr = baseIn + (long long)(workingStart * S + ty - pad) * strideW;

    for (int i = ty; i < SW; i += blockDim.y, addr += step)
    {
        const int workingIdx = workingStart * S + i - pad;
        if ((ROWS == 1 || line < NLines) && workingIdx >= 0 && workingIdx < D)
            sm[threadIdx.z][i][ch] = x[addr];
        else
            sm[threadIdx.z][i][ch] = 0.f; // halo padding
    }
    __syncthreads();

    const int o0 = ty * RX; // first output this thread owns (output-space, unscaled)
    // When DBT is chosen larger than the exact-fit dw1d_dbf(Dout,RX) (extra warps kept around
    // purely to add more parallelism to the cooperative halo load above, amortizing its loop
    // trip count over more warps when Dout/DBT is small), this whole warp's RX-block can be
    // entirely beyond Dout. The only block-wide barrier is above, so inactive lanes can exit
    // without skipping a later synchronization or doing RX*K FMAs for discarded results.
    if ((ROWS > 1 && line >= NLines) || workingStart + o0 >= Dout)
        return;

    float acc[RX];
#pragma unroll
    for (int i = 0; i < RX; ++i)
        acc[i] = 0.f;

    // (o0+rx)*S is loop-invariant w.r.t. kx -- hoist the multiply out of the K-iteration loop
    // so the hot loop only ever does a cheap add (base[rx]+kx), matching the S=1 addressing cost.
    int base[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        base[rx] = (o0 + rx) * S;

#pragma unroll
    for (int kx = 0; kx < K; ++kx)
    {
        const float wv = w[(long long)kx * C + c];
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            acc[rx] += sm[threadIdx.z][base[rx] + kx][ch] * wv;
    }

    const long long baseOut = (leadingIdx * (long long)Dout * T + trailingIdx) * C + c;
    long long oaddr = baseOut + (long long)(workingStart + o0) * strideW;
#pragma unroll
    for (int j = 0; j < RX; j++, oaddr += strideW)
    {
        const int workingIdx = workingStart + o0 + j;
        if (workingIdx < Dout)
            out[oaddr] = acc[j];
    }
}

// Output extent for same-style padding (pad = K/2), matching PyTorch Conv1d stride semantics.
constexpr int dw1d_stride_dout(int D, int S) { return (D - 1) / S + 1; }

// The four quantities a 1D pass actually needs. Spatial extents are otherwise unconstrained --
// nothing here assumes a square/cubic tensor, which is what lets a strided pass along one axis
// feed the next pass along another (after a strided W pass the tensor is [N][H][W/S][C]).
struct Dw1dExtents
{
    int dwork;       // working-axis INPUT extent
    int dout;        // working-axis OUTPUT extent = (dwork-1)/S + 1
    int t;           // product of the spatial extents AFTER the working axis
    long long lines; // folded non-working line count (batch included) = N * leading * t
};

// spatial[] is in memory order, slowest first: 2D {H,W}, 3D {Z,H,W}. axis follows Dw1dAxis.
static inline Dw1dExtents dw1d_extents(const int *spatial, int rank, int axis, int S, int N)
{
    const int wd = rank - 1 - axis; // working axis' index within spatial[]
    Dw1dExtents e;
    e.dwork = spatial[wd];
    e.dout = dw1d_stride_dout(e.dwork, S);
    e.t = 1;
    for (int i = wd + 1; i < rank; ++i)
        e.t *= spatial[i];
    long long lead = 1;
    for (int i = 0; i < wd; ++i)
        lead *= spatial[i];
    e.lines = (long long)N * lead * e.t;
    return e;
}

static inline Dw1dExtents dw1d_extents_square(int d, int rank, int axis, int S, int N)
{
    const int sp[3] = {d, d, d};
    return dw1d_extents(sp, rank, axis, S, N);
}

// RX is tied to S alone (not derived per-D via an occupancy search): S<=2 keeps the default
// RXV; S>=3 halves it, since Dout shrinks faster than a fixed-RX DBF tile count can compensate.
// This keeps RX from becoming an independent dispatch axis crossed against S (which would
// multiply the already-large C x DBF x K x Axis instantiation tree by another 4x on top of S's
// 4x) -- S and RX together only cost ~4x total, not ~16x. Restricting supported strides to
// {1,2,3,4} (see dispatch_smem_f32/_mt below) keeps this a small closed set.
constexpr int dw1d_rx_for_s(int S) { return S <= 2 ? RXV : 4; }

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
// simpler non-pipe kernel above stays the deployed f32 kernel. See dw_1d.md.)
// Generalized over the same compile-time stride S as dw1d_f32 above (S=1 today).

template <int K, int RX, int DBT, int S, bool TrivialT, typename E, bool Causal = false>
__device__ __forceinline__ void pipe_load_h2(typename Dw1dPair<E>::P *dst, const typename Dw1dPair<E>::P *__restrict__ x2,
                                             long long line, int Ch, int D, int Targ, int ch, int c, bool lineValid)
{
    using P = typename Dw1dPair<E>::P;
    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = Causal ? K - 1 : K / 2;
    const int SW = (DBT * RX - 1) * S + K;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int wstart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns
    const int ty = threadIdx.y;
    for (int s = ty; s < SW; s += blockDim.y)
    {
        const int workingIdx = wstart * S + s - r; // INPUT position
        if (lineValid && workingIdx >= 0 && workingIdx < D)
            __pipeline_memcpy_async(&dst[s * CT + ch],
                                    &x2[((leadingIdx * (long long)D + workingIdx) * T + trailingIdx) * Ch + c], sizeof(P));
        else
            dst[s * CT + ch] = Dw1dPair<E>::zero();
    }
    __pipeline_commit();
}

template <int K, int RX, int G, int DBT, int S, bool TrivialT, typename E, bool Causal = false>
__global__ void __launch_bounds__(CT * (128 / RX))
    dw1d_smem_pipe_h2(const E *__restrict__ x, const E *__restrict__ w,
                      E *__restrict__ out, int C, int D, int Dout, int NLines, int Targ)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    // P is a template-dependent type; extern smem must be declared with a fixed type then cast.
    extern __shared__ __align__(16) unsigned char sm_raw[]; // 2 * ((DBT*RX-1)*S + K) * CT pairs, opt-in dynamic smem
    P *sm2 = reinterpret_cast<P *>(sm_raw);
    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int SW = (DBT * RX - 1) * S + K;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * blockDim.x + ch;
    const int tx = threadIdx.y;
    const int oc0 = tx * RX;
    const int workingStart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns
    const int gx = workingStart + oc0;                // first OUTPUT position this thread owns
    const long long row0 = (long long)blockIdx.x * G; // first folded line this block owns; on grid.x
    P *buf[2] = {sm2, sm2 + SW * CT};

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *w2 = reinterpret_cast<const P *>(w);
    P *out2 = reinterpret_cast<P *>(out);

    pipe_load_h2<K, RX, DBT, S, TrivialT, E, Causal>(buf[0], x2, row0, Ch, D, Targ, ch, c, true);
#pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const long long line = row0 + g;
        P *cur = buf[g & 1];
        if (g + 1 < G)
            pipe_load_h2<K, RX, DBT, S, TrivialT, E, Causal>(buf[(g + 1) & 1], x2, row0 + g + 1, Ch, D, Targ, ch, c,
                                                     row0 + g + 1 < NLines);
        __pipeline_wait_prior(g + 1 < G ? 1 : 0);
        __syncthreads();

        float2 acc[RX]; // accumulate in float for accuracy
#pragma unroll
        for (int i = 0; i < RX; ++i)
            acc[i] = make_float2(0.f, 0.f);

        // (oc0+rx)*S is loop-invariant w.r.t. kx -- same hoist as the f32 strided kernel.
        int base[RX];
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            base[rx] = (oc0 + rx) * S;

        // Bounded unroll: fully unrolling K (up to 127) while holding RX float2
        // accumulators live makes ptxas cache the whole smem window in registers and
        // spill gigabytes to local memory at large K. Capping the factor keeps live
        // registers bounded (smem reloads are cheap; we are DRAM-bound, not smem-bound).
        DW_UNROLL(KUNROLL)
        for (int kx = 0; kx < K; ++kx)
        {
            const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const float2 xv = Tr::to_f2(cur[(base[rx] + kx) * CT + ch]);
                acc[rx].x = fmaf(xv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(xv.y, wv.y, acc[rx].y);
            }
        }
        const long long leadingIdx = line / T;
        const long long trailingIdx = line % T;
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int workingIdx = gx + rx; // OUTPUT position
            // Skip lines past NLines (odd NLines vs G) and the partial trailing tile (Dout not a
            // multiple of DBT*RX); warp-uniform (workingIdx depends only on block/tile indices).
            if (line < NLines && workingIdx < Dout)
                out2[((leadingIdx * (long long)Dout + workingIdx) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
        }
        __syncthreads();
    }
}

template <int S, bool TrivialT, typename E, bool Causal = false>
__global__ void dw1d_scalar_c3(const E *__restrict__ x, const E *__restrict__ w,
                               E *__restrict__ out, int K, int D, int Dout, int Targ)
{
    constexpr int RX = S <= 2 ? RXV : 4;
    extern __shared__ float sm[];
    const int DB = blockDim.y * RX;
    const int SW = (DB - 1) * S + K;
    const int ch = threadIdx.x;
    const int ty = threadIdx.y;
    const long long line = blockIdx.x;
    const long long T = TrivialT ? 1 : Targ;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int workingStart = blockIdx.y * DB;
    const long long baseIn = (leadingIdx * (long long)D * T + trailingIdx) * 3 + ch;
    const long long strideIn = T * 3;

    for (int i = ty; i < SW; i += blockDim.y)
    {
        const int workingIdx = workingStart * S + i - (Causal ? K - 1 : K / 2);
        sm[i * 3 + ch] = (workingIdx >= 0 && workingIdx < D)
                             ? Dw1dPair<E>::to_f(x[baseIn + (long long)workingIdx * strideIn])
                             : 0.f;
    }
    __syncthreads();

    const int o0 = ty * RX;
    if (workingStart + o0 >= Dout)
        return;
    float acc[RX] = {};
    for (int kx = 0; kx < K; ++kx)
    {
        const float wv = Dw1dPair<E>::to_f(w[(long long)kx * 3 + ch]);
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            acc[rx] = fmaf(sm[((o0 + rx) * S + kx) * 3 + ch], wv, acc[rx]);
    }

    const long long baseOut = (leadingIdx * (long long)Dout * T + trailingIdx) * 3 + ch;
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        const int workingIdx = workingStart + o0 + rx;
        if (workingIdx < Dout)
            out[baseOut + (long long)workingIdx * strideIn] = Dw1dPair<E>::from_f(acc[rx]);
    }
}

template <int S, typename E, bool Causal = false>
static void dispatch_smem_scalar_c3(int k, const E *x, const E *w, E *o, Dw1dExtents e,
                                    cudaStream_t stream)
{
    constexpr int RX = dw1d_rx_for_s(S);
    const int dbf = dw1d_dbf(e.dout, RX);
    const int db = dbf * RX;
    const int sw = (db - 1) * S + k;
    dim3 grid((unsigned)e.lines, (e.dout + db - 1) / db);
    dim3 block(3, dbf);
    const size_t smem = (size_t)sw * 3 * sizeof(float);
    if (e.t == 1)
        dw1d_scalar_c3<S, true, E, Causal><<<grid, block, smem, stream>>>(x, w, o, k, e.dwork, e.dout, e.t);
    else
        dw1d_scalar_c3<S, false, E, Causal><<<grid, block, smem, stream>>>(x, w, o, k, e.dwork, e.dout, e.t);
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

// K > Dwork needs no special casing: the cooperative smem load zero-pads every position
// outside [0, D), so a window wider than the line is just a fully padded window.

template <int C, int D, int RX = RXV, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX>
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

            // Targ still needs the 3-way axis distinction (compile-time D, no Dw1dExtents here),
            // but the kernel only cares whether it is 1.
            const int targ = axis == Dw1dAxis::W ? 1 : (axis == Dw1dAxis::H ? D : D * D);
            if (targ == 1)
                dw1d_f32<K, RX, CBF, DBF, 1, true><<<g, b, 0, stream>>>(x, w, o, C, D, D, targ, (long long)N * D);
            else
                dw1d_f32<K, RX, CBF, DBF, 1, false><<<g, b, 0, stream>>>(x, w, o, C, D, D, targ, (long long)N * D);
        }
        else
            dispatch_smem_f32_cd<C, D, RX, K + 2, Khi>(k, x, w, o, N, stream, axis);
    }
}

// ---- forward f32 launch chain: full any-D>=3 coverage via a DBF walk (D stays runtime) ----------
// D is NOT a template parameter here (that would need ~126 instantiations); instead we walk the
// per-block tile count DBF = dw1d_dbf(Dout, RX) in [1, TX] (16 values) and pass D as a runtime arg.
// grid.y is ceil-divided so any D -- odd, non-power-of-2, or > TX*RX -- is fully covered, with the
// partial trailing tile handled by the in-kernel output guard. (The compile-time-D leaf
// dispatch_smem_f32_cd above is kept for the fused/backward callers that need <C,D> specialization,
// and stays stride=1-only.) S is a template parameter here (RX = dw1d_rx_for_s(S), see above);
// dispatch_smem_f32_cwalk below selects S from a runtime value restricted to {1,2,3,4}.
template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false>
static void dispatch_smem_f32_dbf(int k, const float *x, const float *w, float *o, Dw1dExtents e,
                                  cudaStream_t stream = 0)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX; // positions per block along the working axis
            constexpr int ROWS = C == 3 && S == 2 ? 2 : 1;
            dim3 g((unsigned)((e.lines + ROWS - 1) / ROWS), (e.dout + DB - 1) / DB, C / CBF);
            dim3 b(CBF, DBF, ROWS);

            if (e.t == 1)
                dw1d_f32<K, RX, CBF, DBF, S, true, ROWS, Causal><<<g, b, 0, stream>>>(x, w, o, C, e.dwork, e.dout, e.t, e.lines);
            else
                dw1d_f32<K, RX, CBF, DBF, S, false, ROWS, Causal><<<g, b, 0, stream>>>(x, w, o, C, e.dwork, e.dout, e.t, e.lines);
        }
        else
            dispatch_smem_f32_dbf<C, DBF, S, K + 2, Khi, Causal>(k, x, w, o, e, stream);
    }
}

// Walk DBF in [1, TX]; the runtime dbf = dw1d_dbf(dout, dw1d_rx_for_s(S)) selects the specialization.
template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, bool Causal = false>
static void dispatch_smem_f32_c(int dbf, int k, const float *x, const float *w, float *o, Dw1dExtents e,
                                cudaStream_t stream = 0)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_smem_f32_dbf<C, DBF, S, Klo, Khi, Causal>(k, x, w, o, e, stream);
        else
            dispatch_smem_f32_c<C, Klo, Khi, S, DBF + 1, DBFhi, Causal>(dbf, k, x, w, o, e, stream);
    }
}

// Select C=3 or walk C in 32-steps for a fixed (template) S.
template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, bool Causal = false>
static void dispatch_smem_f32_cwalk_ext(int c, int k, const float *x, const float *w, float *o,
                                        Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
        dispatch_smem_f32_c<3, Klo, Khi, S, 1, TX, Causal>(dbf, k, x, w, o, e, stream);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_smem_f32_c<C, Klo, Khi, S, 1, TX, Causal>(dbf, k, x, w, o, e, stream);
        }
        else
            dispatch_smem_f32_cwalk_ext<Klo, Khi, S, C + DW1D_C_STEP, Chi, Causal>(c, k, x, w, o, e, stream, axis);
    }
}

template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_smem_f32_causal_cwalk_ext(int c, int k, const float *x, const float *w, float *o,
                                               Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_smem_f32_cwalk_ext<Klo, Khi, S, C, Chi, true>(c, k, x, w, o, e, stream, axis);
}

// Square/cubic-shaped wrapper kept at the ORIGINAL signature: the generated slices/*.cu call this.
template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_smem_f32_cwalk(int c, int d, int k, const float *x, const float *w, float *o, int N,
                                    cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_smem_f32_cwalk_ext<Klo, Khi, S, C, Chi>(
        c, k, x, w, o, dw1d_extents_square(d, use_3d ? 3 : 2, (int)axis, S, N), stream, axis);
}

// Top-level runtime-shape entry (unchanged signature + trailing `s` default so existing callers
// -- kernels/fused_dw_1d.cuh, csrc/main*.cu -- keep compiling with implicit stride=1 behavior).
// `s` is restricted to {1,2,3,4} (see dw1d_rx_for_s); selects the S-templated C-walk above.
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_smem_f32(int c, int d, int k, const float *x, const float *w, float *o, int N,
                              cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false, int s = 1)
{
    if (s == 1)
        dispatch_smem_f32_cwalk<Klo, Khi, 1, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (s == 2)
        dispatch_smem_f32_cwalk<Klo, Khi, 2, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (s == 3)
        dispatch_smem_f32_cwalk<Klo, Khi, 3, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    else
        dispatch_smem_f32_cwalk<Klo, Khi, 4, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
}

// Any-shape entry: spatial[] carries the extents in memory order (2D {H,W}, 3D {Z,H,W}), so the
// working axis' trailing/leading products are derived rather than assumed equal. Builds the
// extents itself so `s` can never disagree with the Dout they were computed from.
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_smem_f32_ext(int c, const int *spatial, int rank, int k, const float *x,
                                  const float *w, float *o, int N, cudaStream_t stream = 0,
                                  Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_smem_f32_cwalk_ext<Klo, Khi, 1, C, Chi>(c, k, x, w, o, e, stream, axis);
    else if (s == 2)
        dispatch_smem_f32_cwalk_ext<Klo, Khi, 2, C, Chi>(c, k, x, w, o, e, stream, axis);
    else if (s == 3)
        dispatch_smem_f32_cwalk_ext<Klo, Khi, 3, C, Chi>(c, k, x, w, o, e, stream, axis);
    else
        dispatch_smem_f32_cwalk_ext<Klo, Khi, 4, C, Chi>(c, k, x, w, o, e, stream, axis);
}

template <int C, int D, int RX = RXV, int G = GVAL, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E>
static void dispatch_smem_pipe_h2_cd(int k, const E *x, const E *w, E *o, int N,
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
            const size_t smem_ph = (size_t)2 * (DB + K - 1) * CT * sizeof(typename Dw1dPair<E>::P);

            const int targ = axis == Dw1dAxis::W ? 1 : (axis == Dw1dAxis::H ? D : D * D);
            if (targ == 1)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, 1, true, E>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, 1, true, E><<<g, b, smem_ph, stream>>>(x, w, o, C, D, D, NLines, targ);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, 1, false, E>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, 1, false, E><<<g, b, smem_ph, stream>>>(x, w, o, C, D, D, NLines, targ);
            }
        }
        else
        {
            dispatch_smem_pipe_h2_cd<C, D, RX, G, K + 2, Khi>(k, x, w, o, N, stream, axis, use_3d);
        }
    }
}

template <int C, int DBF, int S, int G = GVAL, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E, bool Causal = false>
static void dispatch_smem_pipe_h2_dbf(int k, const E *x, const E *w, E *o, Dw1dExtents e,
                                      cudaStream_t stream = 0)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX; // columns per block along W dimension
            dim3 b(CBH, DBF);
            dim3 g((unsigned)((e.lines + G - 1) / G), (e.dout + DB - 1) / DB, (C / 2) / CBH); // pipelined: G rows per block
            constexpr int SW = (DB - 1) * S + K;
            const size_t smem_ph = (size_t)2 * SW * CT * sizeof(typename Dw1dPair<E>::P);
            const int NLines = (int)e.lines;

            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, S, true, E, Causal>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, S, true, E, Causal><<<g, b, smem_ph, stream>>>(x, w, o, C, e.dwork, e.dout, NLines, e.t);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, S, false, E, Causal>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, S, false, E, Causal><<<g, b, smem_ph, stream>>>(x, w, o, C, e.dwork, e.dout, NLines, e.t);
            }
        }
        else
        {
            dispatch_smem_pipe_h2_dbf<C, DBF, S, G, K + 2, Khi, E, Causal>(k, x, w, o, e, stream);
        }
    }
}

template <int C, int Klo, int Khi, int S, int G = GVAL, int DBF = 1, int DBFhi = TX, typename E, bool Causal = false>
static void dispatch_smem_pipe_h2_c(int dbf, int k, const E *x, const E *w, E *o, Dw1dExtents e,
                                    cudaStream_t stream = 0)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
        {
            dispatch_smem_pipe_h2_dbf<C, DBF, S, G, Klo, Khi, E, Causal>(k, x, w, o, e, stream);
        }
        else
        {
            dispatch_smem_pipe_h2_c<C, Klo, Khi, S, G, DBF + 1, DBFhi, E, Causal>(dbf, k, x, w, o, e, stream);
        }
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int G, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E, bool Causal = false>
static void dispatch_smem_pipe_h2_cwalk_ext(int c, int k, const E *x, const E *w, E *o,
                                            Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    if (c == 3)
    {
        dispatch_smem_scalar_c3<S, E, Causal>(k, x, w, o, e, stream);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_smem_pipe_h2_c<C, Klo, Khi, S, G, 1, TX, E, Causal>(dbf, k, x, w, o, e, stream);
        }
        else
        {
            dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, S, G, C + DW1D_C_STEP, Chi, E, Causal>(c, k, x, w, o, e, stream, axis);
        }
    }
}
template <int Klo, int Khi, int S, int G, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_smem_pipe_h2_causal_cwalk_ext(int c, int k, const E *x, const E *w, E *o,
                                                   Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, S, G, C, Chi, E, true>(c, k, x, w, o, e, stream, axis);
}


// Square/cubic-shaped wrapper kept at the ORIGINAL signature: the generated slices/*.cu call this.
template <int Klo, int Khi, int S, int G, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_smem_pipe_h2_cwalk(int c, int d, int k, const E *x, const E *w, E *o, int N,
                                        cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, S, G, C, Chi>(
        c, k, x, w, o, dw1d_extents_square(d, use_3d ? 3 : 2, (int)axis, S, N), stream, axis);
}

// Top-level runtime-shape entry (unchanged signature + trailing `s` default, see dispatch_smem_f32).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int G = GVAL, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_smem_pipe_h2(int c, int d, int k, const E *x, const E *w, E *o, int N,
                                  cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false, int s = 1)
{
    if (s == 1)
        dispatch_smem_pipe_h2_cwalk<Klo, Khi, 1, G, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (s == 2)
        dispatch_smem_pipe_h2_cwalk<Klo, Khi, 2, G, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    else if (s == 3)
        dispatch_smem_pipe_h2_cwalk<Klo, Khi, 3, G, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
    else
        dispatch_smem_pipe_h2_cwalk<Klo, Khi, 4, G, C, Chi>(c, d, k, x, w, o, N, stream, axis, use_3d);
}

// Any-shape h2 entry; twin of dispatch_smem_f32_ext (see there for the spatial[] convention).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int G = GVAL, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_smem_pipe_h2_ext(int c, const int *spatial, int rank, int k, const E *x,
                                      const E *w, E *o, int N, cudaStream_t stream = 0,
                                      Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, 1, G, C, Chi>(c, k, x, w, o, e, stream, axis);
    else if (s == 2)
        dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, 2, G, C, Chi>(c, k, x, w, o, e, stream, axis);
    else if (s == 3)
        dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, 3, G, C, Chi>(c, k, x, w, o, e, stream, axis);
    else
        dispatch_smem_pipe_h2_cwalk_ext<Klo, Khi, 4, G, C, Chi>(c, k, x, w, o, e, stream, axis);
}

// ---- parallel-build slice entry points -------------------------------------
// The full C x D x K x S instantiation tree is large, and nvcc compiles a translation
// unit with a single-threaded cicc pass, so one .cu file cannot use more than one core.
// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination (see that
// script for why stride needs its own split, not just K) plus this include's routers.
#include "dw_1d_slices.gen.cuh"
