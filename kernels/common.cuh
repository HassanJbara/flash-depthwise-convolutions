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

template <typename E>
static __global__ void dw1d_cast_f32_to(const float *__restrict__ src, E *__restrict__ dst, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = Dw1dPair<E>::from_f(src[i]);
}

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
    W, //  --> T = 1
    H, //  --> T = trailing extent
    Z, //  --> T = product of the two trailing
};

constexpr int dw1d_stride_dout(int D, int S) { return (D - 1) / S + 1; } // same-padding, matching PyTorch Conv1d.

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

// RX is tied to S alone (not derived per-D via an occupancy search): S<=2 keeps the default
// RXV; S>=3 halves it, since Dout shrinks faster than a fixed-RX DBF tile count can compensate.
// This keeps RX from becoming an independent dispatch axis crossed against S (which would
// multiply the already-large C x DBF x K x Axis instantiation tree by another 4x on top of S's
// 4x) -- S and RX together only cost ~4x total, not ~16x. Restricting supported strides to
// {1,2,3,4} (see dispatch_smem_f32/_mt below) keeps this a small closed set.
constexpr int dw1d_rx_for_s(int S) { return S <= 2 ? RXV : 4; }

// ---- parallel-build slice entry points -------------------------------------
// The full C x D x K x S instantiation tree is large, and nvcc compiles a translation
// unit with a single-threaded cicc pass, so one .cu file cannot use more than one core.
// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination (see that
// script for why stride needs its own split, not just K) plus this include's routers.
#include "dw_1d_slices.gen.cuh"
