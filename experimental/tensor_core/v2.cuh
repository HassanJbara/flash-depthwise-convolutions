#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>

template <typename E> struct V2T;
template <> struct V2T<float> {
    using P = float2;
    static __device__ __forceinline__ float2 f2(P v) { return v; }
    static __device__ __forceinline__ P from(float2 v) { return v; }
};
template <> struct V2T<half> {
    using P = half2;
    static __device__ __forceinline__ float2 f2(P v) { return __half22float2(v); }
    static __device__ __forceinline__ P from(float2 v) { return __float22half2_rn(v); }
};
template <> struct V2T<__nv_bfloat16> {
    using P = __nv_bfloat162;
    static __device__ __forceinline__ float2 f2(P v) { return __bfloat1622float2(v); }
    static __device__ __forceinline__ P from(float2 v) { return __float22bfloat162_rn(v); }
};

// Forward 1D depthwise pass, S=1. Each thread: 2 channels x RX consecutive outputs.
// Block: 32 lanes (64 channels) x WARPS rows; DB = WARPS*RX outputs along the working axis.
// grid.x: line groups of G; grid.y: working tiles; grid.z: channel groups of 64.
template <int K, int RX, int WARPS, int G, bool TrivialT, typename E>
__global__ void __launch_bounds__(32 * WARPS)
    dw1d_v2(const E *__restrict__ x, const E *__restrict__ w, E *__restrict__ out,
            int C, int D, int NLines, int Targ)
{
    using P = typename V2T<E>::P;
    constexpr int DB = WARPS * RX;
    constexpr int SW = DB + K - 1;
    constexpr int pad = (K - 1) / 2;
    extern __shared__ __align__(16) unsigned char smraw[];
    float2 *wsm = reinterpret_cast<float2 *>(smraw);             // [K][32]
    P *xs = reinterpret_cast<P *>(smraw + K * 32 * sizeof(float2)); // [2][SW][32]
    const int lane = threadIdx.x, ty = threadIdx.y;
    const int Ch = C / 2;
    const int c2 = blockIdx.z * 32 + lane; // channel-pair index
    const long long T = TrivialT ? 1 : Targ;
    const int wstart = blockIdx.y * DB;
    const long long row0 = (long long)blockIdx.x * G;
    const P *x2 = reinterpret_cast<const P *>(x);
    P *o2 = reinterpret_cast<P *>(out);
    const P *w2 = reinterpret_cast<const P *>(w);

    auto load = [&](int buf, long long line) {
        P *dst = xs + buf * SW * 32;
        const bool lv = line < NLines;
        const long long li = line / T, ti = line % T;
        for (int s = ty; s < SW; s += WARPS) {
            const int wi = wstart + s - pad;
            if (lv && wi >= 0 && wi < D)
                __pipeline_memcpy_async(&dst[s * 32 + lane], &x2[((li * D + wi) * T + ti) * Ch + c2], sizeof(P));
            else
                dst[s * 32 + lane] = V2T<E>::from(make_float2(0.f, 0.f));
        }
        __pipeline_commit();
    };
    load(0, row0);
    for (int k = ty; k < K; k += WARPS)
        wsm[k * 32 + lane] = V2T<E>::f2(w2[(long long)k * Ch + c2]);

    const int o0 = ty * RX;
    for (int g = 0; g < G; ++g) {
        const long long line = row0 + g;
        if (g + 1 < G) load((g + 1) & 1, line + 1);
        __pipeline_wait_prior(g + 1 < G ? 1 : 0);
        __syncthreads();
        const P *cur = xs + (g & 1) * SW * 32 + lane;
        float2 acc[RX], xr[RX];
#pragma unroll
        for (int r = 0; r < RX; ++r) {
            acc[r] = make_float2(0.f, 0.f);
            xr[r] = V2T<E>::f2(cur[(o0 + r) * 32]);
        }
        auto tap = [&](int kx) {
            const float2 wv = wsm[kx * 32 + lane];
#pragma unroll
            for (int r = 0; r < RX; ++r) {
                acc[r].x = fmaf(xr[r].x, wv.x, acc[r].x);
                acc[r].y = fmaf(xr[r].y, wv.y, acc[r].y);
            }
#pragma unroll
            for (int r = 0; r < RX - 1; ++r) xr[r] = xr[r + 1];
            xr[RX - 1] = V2T<E>::f2(cur[(o0 + RX + kx) * 32]);
        };
        constexpr int KC = RX;
        constexpr int KM = (K / KC) * KC;
#pragma unroll 1
        for (int kb = 0; kb < KM; kb += KC) {
#pragma unroll
            for (int j = 0; j < KC; ++j) tap(kb + j);
        }
#pragma unroll
        for (int j = 0; j < K - KM; ++j) tap(KM + j);
        if (line < NLines) {
            const long long li = line / T, ti = line % T;
#pragma unroll
            for (int r = 0; r < RX; ++r) {
                const int wi = wstart + o0 + r;
                if (wi < D) o2[((li * D + wi) * T + ti) * Ch + c2] = V2T<E>::from(acc[r]);
            }
        }
        __syncthreads();
    }
}

template <int K, int RX, int WARPS, int G, typename E>
void launch_v2(const E *x, const E *w, E *o, int C, int D, long long lines, int T, cudaStream_t st = 0)
{
    using P = typename V2T<E>::P;
    constexpr int DB = WARPS * RX, SW = DB + K - 1;
    size_t smem = K * 32 * sizeof(float2) + (2 * SW + 1) * 32 * sizeof(P);
    dim3 b(32, WARPS), g((unsigned)((lines + G - 1) / G), (D + DB - 1) / DB, C / 64);
    if (T == 1) {
        auto k = dw1d_v2<K, RX, WARPS, G, true, E>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<g, b, smem, st>>>(x, w, o, C, D, (int)lines, T);
    } else {
        auto k = dw1d_v2<K, RX, WARPS, G, false, E>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<g, b, smem, st>>>(x, w, o, C, D, (int)lines, T);
    }
}
