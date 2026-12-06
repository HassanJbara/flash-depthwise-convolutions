#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

// Tensor-core forward 1D depthwise pass (S=1), fp16/bf16 in, fp32 accumulate.
// Per channel: out[d0+m, n] = sum_j Toep[m][j] * X[d0+j, n], Toep[m][j] = w[j-m] (0<=j-m<K).
// mma.m16n8k16: M = 16 outputs along D, N = 8 lines, K = 16 window positions.
template <typename E> struct TcT;
template <> struct TcT<half> { static constexpr bool bf = false; };
template <> struct TcT<__nv_bfloat16> { static constexpr bool bf = true; };

__device__ __forceinline__ uint32_t pack2(uint16_t a, uint16_t b) { return (uint32_t)a | ((uint32_t)b << 16); }

template <bool BF>
__device__ __forceinline__ void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1)
{
    if constexpr (BF)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p)
{
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t &r0, uint32_t &r1, const void *p)
{
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}

template <int K, int DB>
struct TcGeom {
    static constexpr int NB = (K + 15 + 15) / 16;           // k16 blocks per output tile
    static constexpr int SWR = DB - 16 + NB * 16;           // window rows read by ldmatrix
    static constexpr int SWP = ((SWR + 63 - 8) / 64) * 64 + 8; // row stride (halves), == 8 mod 64
    static constexpr int WP = NB * 16 + 16;                 // padded weight row (index j-m+15)
};

// Block: NW warps, CB channels, 8 lines, DB outputs. Warp w handles channels w, w+NW, ...
template <int K, int DB, int CB, int NW, bool TrivialT, typename E>
__global__ void __launch_bounds__(32 * NW)
    dw1d_tc(const E *__restrict__ x, const E *__restrict__ w, E *__restrict__ out, int C, int D, int NLines, int Targ)
{
    using G = TcGeom<K, DB>;
    constexpr int L = 8, NB = G::NB, SWP = G::SWP, WP = G::WP, pad = (K - 1) / 2;
    constexpr int CBO = CB + 8;                 // output staging channel stride
    constexpr int OLS = DB * CBO + 8;           // output staging line stride
    extern __shared__ __align__(16) unsigned char smraw[];
    uint16_t *xs = reinterpret_cast<uint16_t *>(smraw);          // [CB][L][SWP]
    uint16_t *ws = xs + CB * L * SWP;                            // [CB][WP]
    uint16_t *os = ws + CB * WP;                                 // [L][DB][CBO]
    const int tid = threadIdx.x + threadIdx.y * 32, lane = threadIdx.x, warp = threadIdx.y;
    constexpr int NT = 32 * NW;
    const long long T = TrivialT ? 1 : Targ;
    const int c0 = blockIdx.z * CB;
    const int wstart = blockIdx.y * DB;
    const long long line0 = (long long)blockIdx.x * L;
    const uint16_t *xg = reinterpret_cast<const uint16_t *>(x);
    const uint16_t *wg = reinterpret_cast<const uint16_t *>(w);
    uint16_t *og = reinterpret_cast<uint16_t *>(out);

    // weights: ws[c][i] = w[i-15] for 0<=i-15<K else 0
    for (int i = tid; i < CB * WP; i += NT) {
        const int c = i / WP, j = i % WP - 15;
        ws[i] = (j >= 0 && j < K) ? wg[(long long)j * C + c0 + c] : (uint16_t)0;
    }
    // input window: rows s in [0, SWR), wi = wstart + s - pad
    constexpr int CG = CB / 8, SWR = G::SWR;
    for (int i = tid; i < L * SWR * CG; i += NT) {
        const int cg = i % CG, s = (i / CG) % SWR, ln = i / (CG * SWR);
        const long long line = line0 + ln;
        const int wi = wstart + s - pad;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (line < NLines && wi >= 0 && wi < D) {
            const long long li = line / T, ti = line % T;
            v = *reinterpret_cast<const uint4 *>(&xg[((li * D + wi) * T + ti) * C + c0 + cg * 8]);
        }
        const uint16_t *e = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
        for (int q = 0; q < 8; ++q) xs[((cg * 8 + q) * L + ln) * SWP + s] = e[q];
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
    for (int c = warp; c < CB; c += NW) {
        // Toeplitz A fragments: A[m][k] = ws[c][jb*16 + k - m + 15]
        uint32_t a[NB][4];
        const uint16_t *wc = ws + c * WP + 15;
#pragma unroll
        for (int jb = 0; jb < NB; ++jb) {
            const int k0 = jb * 16 + t * 2;
            a[jb][0] = pack2(wc[k0 - g], wc[k0 + 1 - g]);
            a[jb][1] = pack2(wc[k0 - g - 8], wc[k0 + 1 - g - 8]);
            a[jb][2] = pack2(wc[k0 + 8 - g], wc[k0 + 9 - g]);
            a[jb][3] = pack2(wc[k0 + 8 - g - 8], wc[k0 + 9 - g - 8]);
        }
        const uint16_t *xc = xs + (c * L + (lane & 7)) * SWP + (lane >> 3) * 8;
#pragma unroll 1
        for (int d0 = 0; d0 < DB; d0 += 16) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int jb = 0; jb + 1 < NB; jb += 2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, xc + d0 + jb * 16);
                mma16816<TcT<E>::bf>(acc, a[jb], b0, b1);
                mma16816<TcT<E>::bf>(acc, a[jb + 1], b2, b3);
            }
            if constexpr (NB % 2) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, xc + d0 + (NB - 1) * 16);
                mma16816<TcT<E>::bf>(acc, a[NB - 1], b0, b1);
            }
            // acc: (m=g, n=2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)
            auto cvt = [](float f) -> uint16_t {
                if constexpr (TcT<E>::bf) { __nv_bfloat16 h = __float2bfloat16_rn(f); return *reinterpret_cast<uint16_t *>(&h); }
                else { half h = __float2half_rn(f); return *reinterpret_cast<uint16_t *>(&h); }
            };
            os[(2 * t) * OLS + (d0 + g) * CBO + c] = cvt(acc[0]);
            os[(2 * t + 1) * OLS + (d0 + g) * CBO + c] = cvt(acc[1]);
            os[(2 * t) * OLS + (d0 + g + 8) * CBO + c] = cvt(acc[2]);
            os[(2 * t + 1) * OLS + (d0 + g + 8) * CBO + c] = cvt(acc[3]);
        }
    }
    __syncthreads();
    for (int i = tid; i < L * DB * CG; i += NT) {
        const int cg = i % CG, dd = (i / CG) % DB, ln = i / (CG * DB);
        const long long line = line0 + ln;
        const int wi = wstart + dd;
        if (line < NLines && wi < D) {
            const long long li = line / T, ti = line % T;
            *reinterpret_cast<uint4 *>(&og[((li * D + wi) * T + ti) * C + c0 + cg * 8]) =
                *reinterpret_cast<const uint4 *>(&os[ln * OLS + dd * CBO + cg * 8]);
        }
    }
}

template <int K, int DB, int CB, int NW, typename E>
size_t tc_smem()
{
    using G = TcGeom<K, DB>;
    return 2 * ((size_t)CB * 8 * G::SWP + CB * G::WP + 8 * (DB * (CB + 8) + 8));
}

template <int K, int DB, int CB, int NW, typename E>
void launch_tc(const E *x, const E *w, E *o, int C, int D, long long lines, int T, cudaStream_t st = 0)
{
    size_t smem = tc_smem<K, DB, CB, NW, E>();
    dim3 b(32, NW), g((unsigned)((lines + 7) / 8), (D + DB - 1) / DB, C / CB);
    if (T == 1) {
        auto k = dw1d_tc<K, DB, CB, NW, true, E>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<g, b, smem, st>>>(x, w, o, C, D, (int)lines, T);
    } else {
        auto k = dw1d_tc<K, DB, CB, NW, false, E>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<g, b, smem, st>>>(x, w, o, C, D, (int)lines, T);
    }
}
