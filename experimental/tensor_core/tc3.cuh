#pragma once
#include "tc.cuh"
#include <cuda_pipeline.h>

// Tensor-core 1D depthwise forward pass (S=1), fp16/bf16 in, fp32 accumulate.
// Block: 8 warps, CB channels (warp owns CPW=CB/8 adjacent channels), 8 lines per group,
// DB outputs along D, G line-groups per block, NBUF-deep cp.async buffering.
template <int K, int DB, int CB, int PR = 0>
struct Tc3Geom {
    static constexpr int NB = (K + 15 + 15) / 16;
    static constexpr int SWR = DB - 16 + NB * 16;
    static constexpr int RS = CB + PR;                              // row stride (halves)
    static constexpr int LS = SWR * RS + 8;                         // line stride (halves)
    static constexpr int IN = 8 * LS;
    static constexpr int OCS = CB + 8;                              // staging row stride
    static constexpr int OUT = 8 * DB * OCS;
    static constexpr int WP = NB * 16 + 16;
};
template <int K, int DB, int CB, int NBUF, int PR = 0>
constexpr size_t tc3_smem() { using G = Tc3Geom<K, DB, CB, PR>; return 2 * (NBUF * G::IN + G::OUT) + CB * G::WP * 4; }

template <int CPW> struct VecT;
template <> struct VecT<1> { using T = uint16_t; };
template <> struct VecT<2> { using T = uint32_t; };
template <> struct VecT<4> { using T = uint2; };
template <> struct VecT<8> { using T = uint4; };
template <int CPW>
__device__ __forceinline__ uint16_t vget(const typename VecT<CPW>::T &v, int q)
{
    if constexpr (CPW == 1) return v;
    else if constexpr (CPW == 2) return (uint16_t)(q ? (v >> 16) : (v & 0xffff));
    else if constexpr (CPW == 4) { const uint32_t u = q < 2 ? v.x : v.y; return (uint16_t)((q & 1) ? (u >> 16) : (u & 0xffff)); }
    else { const uint32_t u = q < 2 ? v.x : q < 4 ? v.y : q < 6 ? v.z : v.w; return (uint16_t)((q & 1) ? (u >> 16) : (u & 0xffff)); }
}

template <int K, int DB, int G, int CB, int NBUF, bool TrivialT, typename E, bool Flip = false, int PR = 0>
__global__ void __launch_bounds__(256)
    dw1d_tc3(const E *__restrict__ x, const E *__restrict__ w, E *__restrict__ out, int C, int D, int NLines, int Targ)
{
    using Geo = Tc3Geom<K, DB, CB, PR>;
    constexpr int NB = Geo::NB, SWR = Geo::SWR, RS = Geo::RS, LS = Geo::LS, IN = Geo::IN, WP = Geo::WP, OCS = Geo::OCS;
    constexpr int pad = (K - 1) / 2, NT = DB / 16, CPW = CB / 8, CQ = CB / 8;
    using V = typename VecT<CPW>::T;
    extern __shared__ __align__(16) unsigned char smraw[];
    uint16_t *xs = reinterpret_cast<uint16_t *>(smraw);          // [NBUF][8][LS]
    uint16_t *os = xs + NBUF * IN;                               // [8][DB][OCS]
    uint32_t *wp = reinterpret_cast<uint32_t *>(os + Geo::OUT);  // [CB][WP]
    const int tid = threadIdx.x + threadIdx.y * 32, lane = threadIdx.x, warp = threadIdx.y;
    const int T = TrivialT ? 1 : Targ;
    const int c0 = blockIdx.x * CB;
    const int wstart = blockIdx.y * DB;
    const int grp0 = blockIdx.z * G;
    const uint16_t *xg = reinterpret_cast<const uint16_t *>(x);
    const uint16_t *wg = reinterpret_cast<const uint16_t *>(w);
    uint16_t *og = reinterpret_cast<uint16_t *>(out);
    const long long DT = (long long)D * T;

    auto load = [&](int buf, int grp) {
        uint16_t *dst = xs + buf * IN;
        for (int i = tid; i < 8 * SWR * CQ; i += 256) {
            const int cq = i % CQ, s = (i / CQ) % SWR, ln = i / (CQ * SWR);
            const int line = grp * 8 + ln;
            const int wi = wstart + s - pad;
            uint16_t *d = dst + ln * LS + s * RS + cq * 8;
            if (line < NLines && s < DB + K - 1 && wi >= 0 && wi < D) {
                const int li = line / T, ti = line - li * T;
                __pipeline_memcpy_async(d, &xg[(li * DT + (long long)wi * T + ti) * C + c0 + cq * 8], 16);
            } else {
                *reinterpret_cast<uint4 *>(d) = make_uint4(0, 0, 0, 0);
            }
        }
        __pipeline_commit();
    };
#pragma unroll
    for (int p = 0; p < NBUF; ++p)
        if (p < G) load(p, grp0 + p);
    for (int i = tid; i < CB * WP; i += 256) {
        const int c = i / WP, j = i % WP - 15;
        const int j0 = Flip ? K - 1 - j : j, j1 = Flip ? K - 2 - j : j + 1;
        const uint16_t lo = (j >= 0 && j < K) ? wg[(long long)j0 * C + c0 + c] : (uint16_t)0;
        const uint16_t hi = (j + 1 >= 0 && j + 1 < K) ? wg[(long long)j1 * C + c0 + c] : (uint16_t)0;
        wp[i] = pack2(lo, hi);
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
    uint32_t a[CPW][NB][4];
#pragma unroll
    for (int q = 0; q < CPW; ++q) {
        const uint32_t *wc = wp + (warp * CPW + q) * WP + 15;
#pragma unroll
        for (int jb = 0; jb < NB; ++jb) {
            const int k0 = jb * 16 + t * 2;
            a[q][jb][0] = wc[k0 - g];
            a[q][jb][1] = wc[k0 - g - 8];
            a[q][jb][2] = wc[k0 + 8 - g];
            a[q][jb][3] = wc[k0 - g];
        }
    }

    for (int gi = 0; gi < G; ++gi) {
        const int grp = grp0 + gi;
        const int buf = gi % NBUF;
        if constexpr (NBUF == 2) { if (gi + 1 < G) __pipeline_wait_prior(1); else __pipeline_wait_prior(0); }
        else __pipeline_wait_prior(0);
        __syncthreads();
        const uint16_t *xb = xs + buf * IN + g * LS + warp * CPW;
        // raw window block jb: rows s = jb*16 + {2t, 2t+1, 2t+8, 2t+9}
        auto ldraw = [&](int jb, V *r) {
            const uint16_t *p = xb + (jb * 16 + 2 * t) * RS;
            r[0] = *reinterpret_cast<const V *>(p);
            r[1] = *reinterpret_cast<const V *>(p + RS);
            r[2] = *reinterpret_cast<const V *>(p + 8 * RS);
            r[3] = *reinterpret_cast<const V *>(p + 9 * RS);
        };
        V bw[NB][4];
#pragma unroll
        for (int jb = 0; jb < NB - 1; ++jb) ldraw(jb, bw[jb]);
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            ldraw(ti + NB - 1, bw[(ti + NB - 1) % NB]);
            float acc[CPW][4];
#pragma unroll
            for (int q = 0; q < CPW; ++q) {
                acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
                for (int jb = 0; jb < NB; ++jb) {
                    const V *r = bw[(ti + jb) % NB];
                    const uint32_t b0 = pack2(vget<CPW>(r[0], q), vget<CPW>(r[1], q));
                    const uint32_t b1 = pack2(vget<CPW>(r[2], q), vget<CPW>(r[3], q));
                    mma16816<TcT<E>::bf>(acc[q], a[q][jb], b0, b1);
                }
            }
            auto cvt = [](float f) -> uint16_t {
                if constexpr (TcT<E>::bf) { __nv_bfloat16 h = __float2bfloat16_rn(f); return *reinterpret_cast<uint16_t *>(&h); }
                else { half h = __float2half_rn(f); return *reinterpret_cast<uint16_t *>(&h); }
            };
            const int d = ti * 16 + g;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ln = 2 * t + (e & 1), dd = d + (e >> 1) * 8;
                uint16_t *op = os + (ln * DB + dd) * OCS + warp * CPW;
                if constexpr (CPW == 1) op[0] = cvt(acc[0][e]);
                else if constexpr (CPW == 2) *reinterpret_cast<uint32_t *>(op) = pack2(cvt(acc[0][e]), cvt(acc[1][e]));
                else if constexpr (CPW == 4) *reinterpret_cast<uint2 *>(op) = make_uint2(pack2(cvt(acc[0][e]), cvt(acc[1][e])), pack2(cvt(acc[2][e]), cvt(acc[3][e])));
                else *reinterpret_cast<uint4 *>(op) = make_uint4(pack2(cvt(acc[0][e]), cvt(acc[1][e])), pack2(cvt(acc[2][e]), cvt(acc[3][e])),
                                                                 pack2(cvt(acc[4][e]), cvt(acc[5][e])), pack2(cvt(acc[6][e]), cvt(acc[7][e])));
            }
        }
        __syncthreads();
        if (gi + NBUF < G) load(buf, grp + NBUF);
        for (int i = tid; i < 8 * DB * CQ; i += 256) {
            const int cq = i % CQ, dd = (i / CQ) % DB, ln = i / (CQ * DB);
            const int line = grp * 8 + ln;
            const int wi = wstart + dd;
            if (line < NLines && wi < D) {
                const int li = line / T, ti = line - li * T;
                *reinterpret_cast<uint4 *>(&og[(li * DT + (long long)wi * T + ti) * C + c0 + cq * 8]) =
                    *reinterpret_cast<const uint4 *>(&os[(ln * DB + dd) * OCS + cq * 8]);
            }
        }
    }
}

template <int K, int DB, int G, int CB, int NBUF, typename E, bool Flip = false, int PR = 0>
void launch_tc3(const E *x, const E *w, E *o, int C, int D, long long lines, int T, cudaStream_t st = 0)
{
    size_t smem = tc3_smem<K, DB, CB, NBUF, PR>();
    long long groups = (lines + 7) / 8;
    dim3 b(32, 8), gr(C / CB, (D + DB - 1) / DB, (unsigned)((groups + G - 1) / G));
    if (T == 1) {
        auto k = dw1d_tc3<K, DB, G, CB, NBUF, true, E, Flip, PR>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, w, o, C, D, (int)lines, T);
    } else {
        auto k = dw1d_tc3<K, DB, G, CB, NBUF, false, E, Flip, PR>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, w, o, C, D, (int)lines, T);
    }
}
