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

#ifndef DW1D_C_MIN
#define DW1D_C_MIN 32
#endif

constexpr bool dw1d_channels_supported(int channels)
{
    return channels == 3 || (channels >= DW1D_C_MIN && channels <= DW1D_C_MAX &&
                             (channels - DW1D_C_MIN) % DW1D_C_STEP == 0);
}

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

enum class Dw1dActivation
{
    None,
    Relu,
    Silu,
};

template <typename E>
static __global__ void dw1d_cast_gradients(const float *__restrict__ src, E *__restrict__ weights,
                                           long long weightCount, E *__restrict__ bias, int channels)
{
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < weightCount)
        weights[index] = Dw1dPair<E>::from_f(src[index]);
    else if (index < weightCount + channels)
        bias[index - weightCount] = Dw1dPair<E>::from_f(src[index]);
}

template <Dw1dActivation Activation>
struct Dw1dActivationTag
{
    static constexpr Dw1dActivation value = Activation;
};

template <Dw1dActivation Activation>
static __device__ __forceinline__ float dw1d_activate(float value)
{
    if constexpr (Activation == Dw1dActivation::Relu)
        return value <= 0.f ? 0.f : value;
    else if constexpr (Activation == Dw1dActivation::Silu)
        return value / (1.f + expf(-value));
    else
        return value;
}

template <Dw1dActivation Activation>
static __device__ __forceinline__ float dw1d_activation_grad(float value, float grad)
{
    if constexpr (Activation == Dw1dActivation::Relu)
        return value <= 0.f ? 0.f : grad;
    else if constexpr (Activation == Dw1dActivation::Silu)
    {
        const float sigmoid = 1.f / (1.f + expf(-value));
        return grad * sigmoid * (1.f + value * (1.f - sigmoid));
    }
    else
        return grad;
}

template <Dw1dActivation Activation>
static __device__ __forceinline__ float dw1d_load_grad(const float *grad, const float *preactivation,
                                                       long long index)
{
    if constexpr (Activation == Dw1dActivation::None)
        return grad[index];
    else
        return dw1d_activation_grad<Activation>(preactivation[index], grad[index]);
}

template <Dw1dActivation Activation, typename E>
static __device__ __forceinline__ E dw1d_load_grad(const E *grad, const E *preactivation, long long index)
{
    if constexpr (Activation == Dw1dActivation::None)
        return grad[index];
    else if constexpr (Activation == Dw1dActivation::Relu)
        return Dw1dPair<E>::to_f(preactivation[index]) <= 0.f ? Dw1dPair<E>::from_f(0.f) : grad[index];
    else
        return Dw1dPair<E>::from_f(dw1d_activation_grad<Activation>(Dw1dPair<E>::to_f(preactivation[index]),
                                                                    Dw1dPair<E>::to_f(grad[index])));
}

template <Dw1dActivation Activation, typename E>
static __device__ __forceinline__ typename Dw1dPair<E>::P dw1d_load_grad_pair(
    const typename Dw1dPair<E>::P *grad, const E *preactivation, long long index)
{
    using Tr = Dw1dPair<E>;
    if constexpr (Activation == Dw1dActivation::None)
        return grad[index];
    else if constexpr (Activation == Dw1dActivation::Relu)
    {
        const auto *saved = reinterpret_cast<const typename Tr::P *>(preactivation);
        const float2 value = Tr::to_f2(saved[index]);
        auto result = grad[index];
        if (value.x <= 0.f)
            result.x = Tr::from_f(0.f);
        if (value.y <= 0.f)
            result.y = Tr::from_f(0.f);
        return result;
    }
    else
    {
        const auto *saved = reinterpret_cast<const typename Tr::P *>(preactivation);
        const float2 value = Tr::to_f2(saved[index]);
        const float2 upstream = Tr::to_f2(grad[index]);
        return Tr::from_f2(make_float2(dw1d_activation_grad<Activation>(value.x, upstream.x),
                                       dw1d_activation_grad<Activation>(value.y, upstream.y)));
    }
}

template <Dw1dActivation Activation, typename E>
static __device__ __forceinline__ E dw1d_activate_scalar(float accumulator, E *preactivation, long long index)
{
    using Tr = Dw1dPair<E>;
    const E value = Tr::from_f(accumulator);
    if (preactivation)
        preactivation[index] = value;
    return Tr::from_f(dw1d_activate<Activation>(Tr::to_f(value)));
}

template <Dw1dActivation Activation, typename E>
static __device__ __forceinline__ typename Dw1dPair<E>::P dw1d_activate_pair(
    float2 accumulator, E *preactivation, long long index)
{
    using Tr = Dw1dPair<E>;
    const auto value = Tr::from_f2(accumulator);
    if (preactivation)
        reinterpret_cast<typename Tr::P *>(preactivation)[index] = value;
    const float2 rounded = Tr::to_f2(value);
    return Tr::from_f2(make_float2(dw1d_activate<Activation>(rounded.x), dw1d_activate<Activation>(rounded.y)));
}

constexpr int dw1d_cbf(int C) { return (C < CT) ? C : CT; }               // channels/block, f32
constexpr int dw1d_cbh(int C) { return C % (2 * CT) == 0 ? CT : CT / 2; } // half2-channels/block, h2
// working-axis tile count (blockDim.y). Clamped to >=1 so tiny D (D<RX) still launches one tile
// (its DB=RX>D positions are covered by the in-kernel bounds guards + ceil-div grid.y). Caps at TX,
// so DB=TX*RX is the per-block span for any D>=TX*RX and larger D is covered by extra grid.y tiles.
// The exact-fit policy below was chosen on L40S/sm_89; -DDW1D_DBF_OVERRIDE=N pins DBF (capped at
// TX) for tuning sweeps, so other SMs can re-derive the policy.
#ifdef DW1D_DBF_OVERRIDE
constexpr int dw1d_dbf(int D, int RX)
{
    const int t = DW1D_DBF_OVERRIDE < TX ? DW1D_DBF_OVERRIDE : TX;
    return t < 1 ? 1 : t;
}
#else
constexpr int dw1d_dbf(int D, int RX)
{
    const int t = (D < (TX * RX)) ? (D / RX) : TX;
    return t < 1 ? 1 : t;
}
#endif

// Selects which spatial axis a pass convolves. Only used to BUILD the extents (dw1d_extents
// indexes spatial[] by it); the kernels themselves see just `bool TrivialT` (= T==1), since H
// and Z are indistinguishable once T is a runtime value.
enum class Dw1dAxis
{
    W, //  --> T = 1
    H, //  --> T = trailing extent
    Z, //  --> T = product of the two trailing
};

__host__ __device__ constexpr int dw1d_padding_left(int K, bool causal = false)
{
    return causal ? K - 1 : (K - 1) / 2;
}

constexpr int dw1d_stride_dout(int D, int S) { return (D - 1) / S + 1; } // fixed total padding K-1.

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
// -DDW1D_RX_OVERRIDE=N pins RX for tuning sweeps (bypasses the S bucket).
#ifdef DW1D_RX_OVERRIDE
constexpr int dw1d_rx_for_s(int S) { return DW1D_RX_OVERRIDE; }
#else
constexpr int dw1d_rx_for_s(int S) { return S <= 2 ? RXV : 4; }
#endif

// ---- backward-pass DBF policy (A100/sm_80 re-tune) -------------------------
// The fused-back and dX-gather kernels' smem windows scale with the per-block span
// DB = DBF*RX; capping DBF at 8 doubles the resident-block count and wins at small/mid K
// (N64 256x256: fused +8..14% at K=9..47, dX +3..5%), ties around K=55, and LOSES at
// large K (fused -13% @K=95, -29% @K=127; dX -11%/-17%) where the halo re-read and
// per-block compute dominate. dW_r keeps the exact fit (measured best at every K).
// -DDW1D_BACK_DBF8_KMAX=N moves the boundary for sweeps.
#ifndef DW1D_BACK_DBF8_KMAX
#define DW1D_BACK_DBF8_KMAX 55
#endif
constexpr int dw1d_back_dbf_for(int dwork, int rx, int k)
{
    const int exact = dw1d_dbf(dwork, rx);
    return (k <= DW1D_BACK_DBF8_KMAX && exact > 8) ? 8 : exact;
}

// ---- parallel-build slice entry points -------------------------------------
// The full C x D x K x S instantiation tree is large, and nvcc compiles a translation
// unit with a single-threaded cicc pass, so one .cu file cannot use more than one core.
// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination (see that
// script for why stride needs its own split, not just K) plus this include's routers.
#include "dw_1d_slices.gen.cuh"

// Coarsening factor G for dw1d_fused_back_f32/h2: how many lines one block folds together (see
// the kernel's header comment). Re-measured on A100/sm_80 (N256 16x16/32x32 + N64 32x32):
// D<=16 wants G=4 for both dtypes and every K (unchanged). At D=32 the winner is K- and
// dtype-dependent (f32: G=1 at K=9..31; bf16: G=4 at K<=9 but G=1 at K=31), so the sm_89-era
// "d<=32 -> G=4" bucket is kept as-is: it is never far off and a K/dtype split would regress
// the common small-K bf16 cells (K=3/5 D=32: G=1 measured 24% SLOWER than G=4).
// -DDW1D_BACK_G_OVERRIDE=N pins G to a fixed value for tuning sweeps (bypasses the D buckets).
#ifdef DW1D_BACK_G_OVERRIDE
constexpr int dw1d_back_g_for(int d)
{
    return DW1D_BACK_G_OVERRIDE;
}
#else
constexpr int dw1d_back_g_for(int d)
{
    return d <= 32 ? 4 : 1;
}
#endif

// ---- runtime (c,d,k) dispatch walks (mirror dw_1d.cuh) ----------------------
// The dispatch_{fused_back_f32,dW_f32_r} above are the innermost K-walk (templated on
// <C,D,...>, like dw_1d.cuh's dispatch_smem_f32_cd). Wrap them in a D-walk then a C-walk
// so the caller passes only the runtime shape (c,d,k), exactly like dispatch_smem_f32.
// K is selected at runtime by the recursive compile-time walk over integer K in [Klo,Khi].

// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination for each of the
// 3 f32 backward kernel families (fused/dW_r/dX), plus the extern decls and _mt routers
// below (needed by dispatch_back_f32 right below), all in one generated header.
#include "dw_1d_back_slices_f32.gen.cuh"

// ---- combined backward: pick the envelope winner by K ----------
// sm_89/L40S: fused (dX + dW in one pass, v loaded once, ~3x traffic) won only for
// K<=37 -- past that its [K][CB] smem partial (~69KB at K=95) plus the double halo
// window forced 1 block/SM on the ~100KB/SM parts, and the separate path (dedicated
// dX gather + register-tiled split-K dW, ~4x traffic) finished sooner (dw_1d_back.md).
// Re-measured on A100/sm_80 (164KB smem/SM): the fused kernel keeps 2 blocks/SM at
// every K, and fused beats separate at ALL K (N64 256x256 axis W: 1.27x faster at K=3
// rising to 1.7x at K=31..39, settling ~1.34x at K=127; H axis agrees), so the whole
// range routes to the fused kernel. KHI=128 covers every supported K.
#ifndef DW1D_BACK_FUSED_KHI
#define DW1D_BACK_FUSED_KHI 128 // fused everywhere on sm_80 (see dw_1d_back.md for the sm_89 history)
#endif

// ---- combined h2 backward: envelope by K, fp32-scratch dW then down-convert -------
// Re-measured on A100/sm_80: like the f32 side (see DW1D_BACK_FUSED_KHI above), the fused
// dX+dW kernel wins at EVERY K -- 1.02x @K3 rising to 1.65x @K47 and still 1.48x @K127
// (N64 256x256 axis W) -- because the 164KB smem/SM keeps it at 2 blocks/SM where the
// L40S's ~100KB pushed it to 1 past the old crossover. KHI=128 covers every supported K.
#ifndef DW1D_BACK_H2_FUSED_KHI
#define DW1D_BACK_H2_FUSED_KHI 128
#endif

// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination for each of the
// 6 backward kernel families (fused/dW_r/dX x f32/h2), plus the extern decls and _mt routers
// below, all in one generated header (see kernels/dw_1d.cuh's forward-side comment for why
// stride needs its own split, not just K).
#include "dw_1d_back_slices_h2.gen.cuh"