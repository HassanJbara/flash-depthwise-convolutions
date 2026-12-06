#pragma once
#include "tc.cuh"
#include <cuda_pipeline.h>

// Tensor-core dW for the 1D depthwise pass (S=1): dW[k,c] = sum_{line,d} V[line,d,c] * X[line, d+k-pad, c].
// Per channel and DB tile: C[m][j] = sum_e Vt[e-m] * Xt[e+16j]  ==  dW[16j+m]  (m<16, j<8, K<=128).
// A (16x16, row) = Toeplitz of V (pair table Vp[i] = (V[i], V[i+1])), B (16x8, col) from pair table Xp.
// Block: 8 warps, CB=16 channels (warp owns 2), loops over G lines with double-buffered cp.async raw tiles.
template <int K, int DB>
struct TcdwGeom {
    static constexpr int XR = DB + K - 1;                 // raw X rows needed
    static constexpr int XRP = (XR + 7) / 8 * 8;
    static constexpr int VOFF = 16;                       // Vp index offset (i = e - m >= -15)
    static constexpr int VPL = DB + 32 + 8;               // Vp words per channel (padded)
    static constexpr int XPL = DB + 16 + 128 + 8;         // Xp words per channel (padded)
    static constexpr int RAW = (XRP + DB) * 16;           // halves per raw buffer (X rows then V rows)
};
template <int K, int DB, int NST = 2>
constexpr size_t tcdw_smem() { using G = TcdwGeom<K, DB>; return NST * G::RAW * 2 + 16 * (G::VPL + G::XPL) * 4; }

template <int K, int DB, int G, bool TrivialT, typename E, int NST = 2>
__global__ void __launch_bounds__(256)
    dw1d_dw_tc(const E *__restrict__ x, const E *__restrict__ v, float *__restrict__ dW, int C, int D, int NLines, int Targ)
{
    static_assert(K <= 128, "dw1d_dw_tc: K<=128");
    using Geo = TcdwGeom<K, DB>;
    constexpr int XR = Geo::XR, XRP = Geo::XRP, VPL = Geo::VPL, XPL = Geo::XPL, RAW = Geo::RAW, VOFF = Geo::VOFF;
    constexpr int pad = (K - 1) / 2;
    constexpr int J = (K + 15) / 16;
    extern __shared__ __align__(16) unsigned char smraw[];
    uint16_t *raw = reinterpret_cast<uint16_t *>(smraw);             // [2][(XRP + DB)][16]
    uint32_t *vp = reinterpret_cast<uint32_t *>(raw + NST * RAW);    // [16][VPL]
    uint32_t *xp = vp + 16 * VPL;                                    // [16][XPL]
    const int tid = threadIdx.x + threadIdx.y * 32, lane = threadIdx.x, warp = threadIdx.y;
    const int T = TrivialT ? 1 : Targ;
    const int c0 = blockIdx.x * 16;
    const int dbase = blockIdx.y * DB;
    const int l0 = blockIdx.z * G;
    const long long DT = (long long)D * T;
    const uint16_t *xg = reinterpret_cast<const uint16_t *>(x);
    const uint16_t *vg = reinterpret_cast<const uint16_t *>(v);

    auto load = [&](int buf, int line) {
        uint16_t *dst = raw + buf * RAW;
        const bool lv = line < NLines;
        const int li = lv ? line / T : 0, ti = lv ? line - li * T : 0;
        const long long lbase = li * DT + ti;
        for (int i = tid; i < (XR + DB) * 2; i += 256) {
            const int cq = i & 1, r = i >> 1;
            int row, pos;
            if (r < XR) { row = r; pos = dbase + r - pad; }
            else { row = XRP + (r - XR); pos = dbase + (r - XR); }
            const uint16_t *src = r < XR ? xg : vg;
            uint16_t *d = dst + row * 16 + cq * 8;
            if (lv && pos >= 0 && pos < D)
                __pipeline_memcpy_async(d, &src[(lbase + (long long)pos * T) * C + c0 + cq * 8], 16);
            else
                *reinterpret_cast<uint4 *>(d) = make_uint4(0, 0, 0, 0);
        }
        __pipeline_commit();
    };

    // zero the table regions that are never rewritten (Vp outside [VOFF-1, VOFF+DB), Xp beyond XR)
    for (int i = tid; i < 16 * VPL; i += 256) vp[i] = 0u;
    for (int i = tid; i < 16 * XPL; i += 256) xp[i] = 0u;
#pragma unroll
    for (int p = 0; p < NST - 1; ++p) { if (p < G) load(p, l0 + p); else __pipeline_commit(); }

    const int g = lane >> 2, t = lane & 3;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int li = 0; li < G; ++li) {
        __pipeline_wait_prior(NST - 2);
        __syncthreads();
        if (li + NST - 1 < G) load((li + NST - 1) % NST, l0 + li + NST - 1); else __pipeline_commit();
#ifndef TCDW_NOTAB
        // build pair tables: Xp[c][s] = (X[s], X[s+1]) for s < XR; Vp[c][VOFF + s] = (V[s], V[s+1]) for s in [-1, DB)
        {
            const uint16_t *rb = raw + (li % NST) * RAW;
            for (int i = tid; i < (XR + DB + 1) * 2; i += 256) {
                const int cq = i & 1, r = i >> 1;
                const uint16_t *p0, *p1; uint32_t *dst; int stride;
                uint4 a, b;
                if (r < XR) {
                    p0 = rb + r * 16 + cq * 8;
                    a = *reinterpret_cast<const uint4 *>(p0);
                    b = (r + 1 < XR) ? *reinterpret_cast<const uint4 *>(p0 + 16) : make_uint4(0, 0, 0, 0);
                    dst = xp + cq * 8 * XPL + r; stride = XPL;
                } else {
                    const int s = r - XR - 1; // -1 .. DB-1
                    p1 = rb + (XRP + s) * 16 + cq * 8;
                    a = s >= 0 ? *reinterpret_cast<const uint4 *>(p1) : make_uint4(0, 0, 0, 0);
                    b = (s + 1 < DB) ? *reinterpret_cast<const uint4 *>(p1 + 16) : make_uint4(0, 0, 0, 0);
                    dst = vp + cq * 8 * VPL + VOFF + s; stride = VPL;
                }
                const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dst[(2 * q) * stride] = __byte_perm(aw[q], bw[q], 0x5410);
                    dst[(2 * q + 1) * stride] = __byte_perm(aw[q], bw[q], 0x7632);
                }
            }
        }
#endif
        __syncthreads();
#ifndef TCDW_NOMMA
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int c = warp * 2 + q;
            const uint32_t *vc = vp + c * VPL + VOFF;
            const uint32_t *xc = xp + c * XPL + 16 * g + 2 * t;
            uint32_t a2p = vc[2 * t - g - 8]; // = a1 for e0 = 0
            constexpr bool SH = J >= 6;
            uint32_t bb0 = 0u, bb1 = 0u;
            if constexpr (SH) {
            // B(e0+16) at lane g == B(e0) at lane g+1: shift down by one g-group, top group loads
            bb0 = xc[0]; bb1 = xc[8];
            }
#pragma unroll 4
            for (int e0 = 0; e0 < DB + 16; e0 += 16) {
                uint32_t af[4];
                af[0] = vc[e0 + 2 * t - g];
                af[1] = a2p;
                af[2] = vc[e0 + 2 * t + 8 - g];
                af[3] = af[0];
                a2p = af[2];
                if constexpr (SH) {
                mma16816<TcT<E>::bf>(acc[q], af, g < J ? bb0 : 0u, g < J ? bb1 : 0u);
                const uint32_t n0 = __shfl_down_sync(0xffffffffu, bb0, 4), n1 = __shfl_down_sync(0xffffffffu, bb1, 4);
                if (g == 7) { bb0 = xc[e0 + 16]; bb1 = xc[e0 + 24]; } else { bb0 = n0; bb1 = n1; }
                } else {
                const uint32_t b0 = (g < J) ? xc[e0] : 0u;
                const uint32_t b1 = (g < J) ? xc[e0 + 8] : 0u;
                mma16816<TcT<E>::bf>(acc[q], af, b0, b1);
                }
            }
        }
#endif
    }
    // acc: c0 (m=g, j=2t) c1 (g, 2t+1) c2 (g+8, 2t) c3 (g+8, 2t+1); k = 16j + m
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int c = c0 + warp * 2 + q;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = 16 * (2 * t + (e & 1)) + g + (e >> 1) * 8;
            if (k < K) atomicAdd(&dW[(long long)k * C + c], acc[q][e]);
        }
    }
}

template <int K, int DB, int G, typename E, int NST = 2>
void launch_dw_tc(const E *x, const E *v, float *dW, int C, int D, long long lines, int T, cudaStream_t st = 0)
{
    size_t smem = tcdw_smem<K, DB, NST>();
    dim3 b(32, 8), gr(C / 16, (D + DB - 1) / DB, (unsigned)((lines + G - 1) / G));
    if (T == 1) {
        auto k = dw1d_dw_tc<K, DB, G, true, E, NST>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, v, dW, C, D, (int)lines, T);
    } else {
        auto k = dw1d_dw_tc<K, DB, G, false, E, NST>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, v, dW, C, D, (int)lines, T);
    }
}
