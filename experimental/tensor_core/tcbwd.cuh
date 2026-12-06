#pragma once
#include "tc3.cuh"
#include "tcdw.cuh"

// Fused tensor-core backward for the 1D depthwise pass (S=1, odd K):
//   dX[d] = sum_j w[K-1-j] v[d+j-pad]       (tc3 Toeplitz MMA, lines as N)
//   dW[K-1-k] = sum_d x[d] v[d+k-pad]        (tcdw Toeplitz MMA, k as N; A from x, B from halo'd v)
// One HBM read of v (with halo) and x, one write of dX. Block: 16 channels, 8 lines per group, G groups.
template <int K, int DB, int PR, int HC = 4>
struct TcbGeom {
    using T3 = Tc3Geom<K, DB, 16, PR>;
    static constexpr int XR = DB + K - 1;
    static constexpr int VPL = DB + 32 + 8;        // pair table from x (non-halo), Toeplitz A
    static constexpr int XPL = DB + 16 + 128 + 8;  // pair table from v (halo), B
    static constexpr int XS = 8 * DB * 16;         // x raw halves per buffer
    static constexpr int J = (K + 15) / 16;
    static constexpr bool SH = J >= 6;
    static constexpr int VPLW = DB + 40;
    static constexpr int XPLW = DB + 16 * (SH ? 8 : J) + 24;
    static constexpr int TAB = 8 * HC * (VPLW + XPLW); // words (per-warp tables)
    static constexpr int OUTW = (T3::OUT + 1) / 2; // staging words
    static constexpr int UNI0 = TAB;
    static constexpr int UNI = UNI0 > 2048 ? UNI0 : 2048;
};
template <int K, int DB, int NBUF, int PR, int HC = 4>
constexpr size_t tcb_smem()
{
    using G = TcbGeom<K, DB, PR, HC>;
    return 2 * NBUF * (G::T3::IN + G::XS) + 4 * (G::UNI + 16 * G::T3::WP);
}

template <int K, int DB, int G, int NBUF, bool TrivialT, typename E, int PR = 0, int HC = 4>
__global__ void __launch_bounds__(256)
    dw1d_bwd_tc(const E *__restrict__ x, const E *__restrict__ v, const E *__restrict__ w, E *__restrict__ dx, float *__restrict__ dW,
                int C, int D, int NLines, int Targ)
{
    static_assert(K <= 128 && (K & 1), "dw1d_bwd_tc: odd K<=128");
    using Geo = TcbGeom<K, DB, PR, HC>;
    using T3 = typename Geo::T3;
    constexpr int NB = T3::NB, SWR = T3::SWR, RS = T3::RS, LS = T3::LS, IN = T3::IN, WP = T3::WP, OCS = T3::OCS;
    constexpr int XR = Geo::XR, VPLW = Geo::VPLW, XPLW = Geo::XPLW, XS = Geo::XS;
    constexpr bool SH = Geo::SH;
    constexpr int pad = (K - 1) / 2, NT = DB / 16, J = (K + 15) / 16, VOFF = 16;
    constexpr int ZA = (VOFF - 1) + (VPLW - VOFF - DB), ZB = XPLW - XR;
    static_assert(RS % 8 == 0, "row stride must allow 16B access");
    extern __shared__ __align__(16) unsigned char smraw[];
    uint16_t *vs = reinterpret_cast<uint16_t *>(smraw);           // [NBUF][8][LS]   v with halo
    uint16_t *xs = vs + NBUF * IN;                                // [NBUF][8][DB][16]
    uint32_t *uni = reinterpret_cast<uint32_t *>(xs + NBUF * XS); // union: dX staging | pair tables
    uint32_t *wp = uni + Geo::UNI;                                // [16][WP]
    const int tid = threadIdx.x + threadIdx.y * 32, lane = threadIdx.x, warp = threadIdx.y;
    const int T = TrivialT ? 1 : Targ;
    const int c0 = blockIdx.x * 16;
    const int wstart = blockIdx.y * DB;
    const int grp0 = blockIdx.z * G;
    const uint16_t *xg = reinterpret_cast<const uint16_t *>(x);
    const uint16_t *vg = reinterpret_cast<const uint16_t *>(v);
    const uint16_t *wg = reinterpret_cast<const uint16_t *>(w);
    uint16_t *og = reinterpret_cast<uint16_t *>(dx);
    const long long DT = (long long)D * T;

    auto load = [&](int buf, int grp) {
        uint16_t *dv = vs + buf * IN, *dxx = xs + buf * XS;
        for (int i = tid; i < 8 * (SWR + DB) * 2; i += 256) {
            const int cq = i & 1, r = (i >> 1) % (SWR + DB), ln = (i >> 1) / (SWR + DB);
            const int line = grp * 8 + ln;
            const bool isv = r < SWR;
            const int s = isv ? r : r - SWR;
            const int wi = isv ? wstart + s - pad : wstart + s;
            uint16_t *d = isv ? dv + ln * LS + s * RS + cq * 8 : dxx + (ln * DB + s) * 16 + cq * 8;
            if (line < NLines && (!isv || s < XR) && wi >= 0 && wi < D) {
                const int li = line / T, ti = line - li * T;
                __pipeline_memcpy_async(d, &(isv ? vg : xg)[(li * DT + (long long)wi * T + ti) * C + c0 + cq * 8], 16);
            } else {
                *reinterpret_cast<uint4 *>(d) = make_uint4(0, 0, 0, 0);
            }
        }
        __pipeline_commit();
    };
#pragma unroll
    for (int p = 0; p < NBUF; ++p)
        if (p < G) load(p, grp0 + p);
    for (int i = tid; i < 16 * WP; i += 256) {
        const int c = i / WP, j = i % WP - 15;
        const uint16_t lo = (j >= 0 && j < K) ? wg[(long long)(K - 1 - j) * C + c0 + c] : (uint16_t)0;
        const uint16_t hi = (j + 1 >= 0 && j + 1 < K) ? wg[(long long)(K - 2 - j) * C + c0 + c] : (uint16_t)0;
        wp[i] = pack2(lo, hi);
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
    uint32_t a[2][NB][4];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint32_t *wc = wp + (warp * 2 + q) * WP + 15;
#pragma unroll
        for (int jb = 0; jb < NB; ++jb) {
            const int k0 = jb * 16 + t * 2;
            a[q][jb][0] = wc[k0 - g];
            a[q][jb][1] = wc[k0 - g - 8];
            a[q][jb][2] = wc[k0 + 8 - g];
            a[q][jb][3] = wc[k0 - g];
        }
    }
    float dacc[16][4];
#pragma unroll
    for (int q = 0; q < 16; ++q) dacc[q][0] = dacc[q][1] = dacc[q][2] = dacc[q][3] = 0.f;
    auto cvt = [](float f) -> uint16_t {
        if constexpr (TcT<E>::bf) { __nv_bfloat16 h = __float2bfloat16_rn(f); return *reinterpret_cast<uint16_t *>(&h); }
        else { half h = __float2half_rn(f); return *reinterpret_cast<uint16_t *>(&h); }
    };

    for (int gi = 0; gi < G; ++gi) {
        const int grp = grp0 + gi;
        const int buf = gi % NBUF;
        if constexpr (NBUF == 2) { if (gi + 1 < G) __pipeline_wait_prior(1); else __pipeline_wait_prior(0); }
        else __pipeline_wait_prior(0);
        __syncthreads();
        const uint16_t *vb = vs + buf * IN;
        const uint16_t *xbuf = xs + buf * XS;
        // ---- dX = Toeplitz(flip w) * v ----
#ifndef TCB_NODX
        {
            const uint16_t *xb = vb + g * LS + warp * 2;
            auto ldraw = [&](int jb, uint32_t *r) {
                const uint16_t *p = xb + (jb * 16 + 2 * t) * RS;
                r[0] = *reinterpret_cast<const uint32_t *>(p);
                r[1] = *reinterpret_cast<const uint32_t *>(p + RS);
                r[2] = *reinterpret_cast<const uint32_t *>(p + 8 * RS);
                r[3] = *reinterpret_cast<const uint32_t *>(p + 9 * RS);
            };
            uint32_t bw[NB][4];
#pragma unroll
            for (int jb = 0; jb < NB - 1; ++jb) ldraw(jb, bw[jb]);
#pragma unroll
            for (int ti = 0; ti < NT; ++ti) {
                ldraw(ti + NB - 1, bw[(ti + NB - 1) % NB]);
                float acc[2][4];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
                    for (int jb = 0; jb < NB; ++jb) {
                        const uint32_t *r = bw[(ti + jb) % NB];
                        const uint32_t b0 = q ? __byte_perm(r[0], r[1], 0x7632) : __byte_perm(r[0], r[1], 0x5410);
                        const uint32_t b1 = q ? __byte_perm(r[2], r[3], 0x7632) : __byte_perm(r[2], r[3], 0x5410);
                        mma16816<TcT<E>::bf>(acc[q], a[q][jb], b0, b1);
                    }
                }
                const int d = ti * 16 + g;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int ln = 2 * t + (e & 1), wi = wstart + d + (e >> 1) * 8;
                    const int line = grp * 8 + ln;
                    if (line < NLines && wi < D) {
                        const int li = line / T, tl = line - li * T;
                        *reinterpret_cast<uint32_t *>(&og[(li * DT + (long long)wi * T + tl) * C + c0 + warp * 2]) = pack2(cvt(acc[0][e]), cvt(acc[1][e]));
                    }
                }
            }
        }
#endif
#ifndef TCB_NODW
        // ---- dW: warp owns line `warp`, per-warp pair tables for 8 channels at a time ----
        {
            uint32_t *wta = uni + warp * HC * (VPLW + XPLW), *wtb = wta + HC * VPLW;
            const uint16_t *rv = vb + warp * LS, *rx = xbuf + warp * DB * 16;
#pragma unroll
            for (int h = 0; h < 16 / HC; ++h) {
                __syncwarp();
                for (int i = lane; i < HC * ZA; i += 32) { const int q = i / ZA, z = i % ZA; wta[q * VPLW + (z < VOFF - 1 ? z : z - (VOFF - 1) + VOFF + DB)] = 0u; }
                for (int i = lane; i < HC * ZB; i += 32) { const int q = i / ZB, z = i % ZB; wtb[q * XPLW + XR + z] = 0u; }
                for (int r = lane; r < XR + DB + 1; r += 32) {
                    using HV = typename VecT<HC>::T;
                    constexpr int NW = HC / 2;
                    HV a0{}, b0{}; uint32_t *dst; int stride;
                    if (r < XR) {
                        const uint16_t *p0 = rv + r * RS + h * HC;
                        a0 = *reinterpret_cast<const HV *>(p0);
                        if (r + 1 < XR) b0 = *reinterpret_cast<const HV *>(p0 + RS);
                        dst = wtb + r; stride = XPLW;
                    } else {
                        const int s = r - XR - 1;
                        const uint16_t *p1 = rx + s * 16 + h * HC;
                        if (s >= 0) a0 = *reinterpret_cast<const HV *>(p1);
                        if (s + 1 < DB) b0 = *reinterpret_cast<const HV *>(p1 + 16);
                        dst = wta + VOFF + s; stride = VPLW;
                    }
                    const uint32_t *aw = reinterpret_cast<const uint32_t *>(&a0), *bw4 = reinterpret_cast<const uint32_t *>(&b0);
#pragma unroll
                    for (int q = 0; q < NW; ++q) {
                        dst[(2 * q) * stride] = __byte_perm(aw[q], bw4[q], 0x5410);
                        dst[(2 * q + 1) * stride] = __byte_perm(aw[q], bw4[q], 0x7632);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int q = 0; q < HC; ++q) {
                    const uint32_t *vc = wta + q * VPLW + VOFF;
                    const uint32_t *xc = wtb + q * XPLW + 16 * g + 2 * t;
                    float *ac = dacc[h * HC + q];
                    uint32_t a2p = vc[2 * t - g - 8];
                    uint32_t bb0 = 0u, bb1 = 0u;
                    if constexpr (SH) { bb0 = xc[0]; bb1 = xc[8]; }
#pragma unroll 4
                    for (int e0 = 0; e0 < DB + 16; e0 += 16) {
                        uint32_t af[4];
                        af[0] = vc[e0 + 2 * t - g];
                        af[1] = a2p;
                        af[2] = vc[e0 + 2 * t + 8 - g];
                        af[3] = af[0];
                        a2p = af[2];
                        if constexpr (SH) {
                            mma16816<TcT<E>::bf>(ac, af, g < J ? bb0 : 0u, g < J ? bb1 : 0u);
                            const uint32_t n0 = __shfl_down_sync(0xffffffffu, bb0, 4), n1 = __shfl_down_sync(0xffffffffu, bb1, 4);
                            if (g == 7) { bb0 = xc[e0 + 16]; bb1 = xc[e0 + 24]; } else { bb0 = n0; bb1 = n1; }
                        } else {
                            const uint32_t b0 = (g < J) ? xc[e0] : 0u;
                            const uint32_t b1 = (g < J) ? xc[e0 + 8] : 0u;
                            mma16816<TcT<E>::bf>(ac, af, b0, b1);
                        }
                    }
                }
            }
        }
#endif
        __syncthreads();
        if (gi + NBUF < G) load(buf, grp + NBUF);
    }
    float *red = reinterpret_cast<float *>(uni); // [16 c][128 k]
    for (int i = tid; i < 16 * 128; i += 256) red[i] = 0.f;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = 16 * (2 * t + (e & 1)) + g + (e >> 1) * 8;
            if (k < K) atomicAdd(&red[q * 128 + k], dacc[q][e]);
        }
    __syncthreads();
    for (int i = tid; i < 16 * K; i += 256) {
        const int q = i / K, k = i % K;
        atomicAdd(&dW[(long long)(K - 1 - k) * C + c0 + q], red[q * 128 + k]);
    }
}

template <int K, int DB, int G, int NBUF, typename E, int PR = 0, int HC = 4>
void launch_bwd_tc(const E *x, const E *v, const E *w, E *dx, float *dW, int C, int D, long long lines, int T, cudaStream_t st = 0)
{
    size_t smem = tcb_smem<K, DB, NBUF, PR, HC>();
    long long groups = (lines + 7) / 8;
    dim3 b(32, 8), gr(C / 16, (D + DB - 1) / DB, (unsigned)((groups + G - 1) / G));
    if (T == 1) {
        auto k = dw1d_bwd_tc<K, DB, G, NBUF, true, E, PR, HC>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, v, w, dx, dW, C, D, (int)lines, T);
    } else {
        auto k = dw1d_bwd_tc<K, DB, G, NBUF, false, E, PR, HC>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, v, w, dx, dW, C, D, (int)lines, T);
    }
}
