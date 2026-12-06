#pragma once
#include "tc.cuh"
#include <cuda_pipeline.h>

// Tensor-core dW (S=1) without pair tables: fragments are built directly from the raw [row][16 ch]
// cp.async tiles (each lane loads a 32-bit word = its warp's 2 channels, then byte-permutes).
// C[m][j] = sum_e Vt[e-m] * Xt[e+16j] = dW[16j+m], Xt[s] = X[dbase+s-pad], Vt[i] = V[dbase+i].
// Block: 8 warps x 2 channels = 16 channels; LPS lines per pipeline stage, double buffered; G stages.
template <int K, int DB, int LPS>
struct Tcdw2Geom {
    static constexpr int XR = DB + K - 1;                       // X rows loaded
    static constexpr int XROWS = XR + 16;                       // + zero tail (read by masked-off taps)
    static constexpr int VZ = 16;                               // zero rows before V
    static constexpr int VROWS = VZ + DB + 16;
    static constexpr int LROWS = XROWS + VROWS;                 // rows per line
    static constexpr int STAGE = LPS * LROWS * 16;              // halves per stage
};
template <int K, int DB, int LPS>
constexpr size_t tcdw2_smem() { return 2 * Tcdw2Geom<K, DB, LPS>::STAGE * 2; }

template <int K, int DB, int LPS, int G, bool TrivialT, typename E>
__global__ void __launch_bounds__(256)
    dw1d_dw_tc2(const E *__restrict__ x, const E *__restrict__ v, float *__restrict__ dW, int C, int D, int NLines, int Targ)
{
    static_assert(K <= 128, "dw1d_dw_tc2: K<=128");
    using Geo = Tcdw2Geom<K, DB, LPS>;
    constexpr int XR = Geo::XR, XROWS = Geo::XROWS, VZ = Geo::VZ, LROWS = Geo::LROWS, STAGE = Geo::STAGE;
    constexpr int pad = (K - 1) / 2, J = (K + 15) / 16;
    extern __shared__ __align__(16) unsigned char smraw[];
    uint16_t *raw = reinterpret_cast<uint16_t *>(smraw);
    const int tid = threadIdx.x + threadIdx.y * 32, lane = threadIdx.x, warp = threadIdx.y;
    const int T = TrivialT ? 1 : Targ;
    const int c0 = blockIdx.x * 16;
    const int dbase = blockIdx.y * DB;
    const int l0 = blockIdx.z * (G * LPS);
    const long long DT = (long long)D * T;
    const uint16_t *xg = reinterpret_cast<const uint16_t *>(x);
    const uint16_t *vg = reinterpret_cast<const uint16_t *>(v);

    // zero everything once (zero halos are never overwritten)
    for (int i = tid; i < 2 * STAGE / 8; i += 256) reinterpret_cast<uint4 *>(raw)[i] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    auto load = [&](int buf, int st) {
        uint16_t *dst = raw + buf * STAGE;
        for (int i = tid; i < LPS * (XR + DB) * 2; i += 256) {
            const int cq = i & 1, r = (i >> 1) % (XR + DB), ln = (i >> 1) / (XR + DB);
            const int line = l0 + st * LPS + ln;
            int row, pos;
            const uint16_t *src;
            if (r < XR) { row = r; pos = dbase + r - pad; src = xg; }
            else { row = XROWS + VZ + (r - XR); pos = dbase + (r - XR); src = vg; }
            uint16_t *d = dst + (ln * LROWS + row) * 16 + cq * 8;
            if (line < NLines && pos >= 0 && pos < D) {
                const int li = line / T, ti = line - li * T;
                __pipeline_memcpy_async(d, &src[(li * DT + (long long)pos * T + ti) * C + c0 + cq * 8], 16);
            } else {
                *reinterpret_cast<uint4 *>(d) = make_uint4(0, 0, 0, 0);
            }
        }
        __pipeline_commit();
    };
    load(0, 0);
    if (G > 1) load(1, 1);

    const int g = lane >> 2, t = lane & 3;
    const bool bon = g < J;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int st = 0; st < G; ++st) {
        if (st + 1 < G) __pipeline_wait_prior(1); else __pipeline_wait_prior(0);
        __syncthreads();
        const uint32_t *rb = reinterpret_cast<const uint32_t *>(raw + (st & 1) * STAGE) + warp; // word stride 8 per row
#pragma unroll 1
        for (int ln = 0; ln < LPS; ++ln) {
            const uint32_t *xr = rb + ln * LROWS * 8;
            const uint32_t *vr = xr + (XROWS + VZ) * 8;
            auto V2 = [&](int i) { return vr[i * 8]; };
            auto X2 = [&](int s) { return xr[s * 8]; };
            uint32_t p0 = V2(2 * t - g - 8), p1 = V2(2 * t - g - 7); // a1 rows for e0 = 0
#pragma unroll
            for (int e0 = 0; e0 < DB + 16; e0 += 16) {
                const uint32_t r0 = V2(e0 + 2 * t - g), r1 = V2(e0 + 2 * t - g + 1);
                const uint32_t r2 = V2(e0 + 2 * t + 8 - g), r3 = V2(e0 + 2 * t + 9 - g);
                uint32_t b0r = 0, b1r = 0, b2r = 0, b3r = 0;
                if (bon) {
                    const int s = e0 + 2 * t + 16 * g;
                    b0r = X2(s); b1r = X2(s + 1); b2r = X2(s + 8); b3r = X2(s + 9);
                }
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint32_t sel = q ? 0x7632 : 0x5410;
                    uint32_t af[4];
                    af[0] = __byte_perm(r0, r1, sel);
                    af[1] = __byte_perm(p0, p1, sel);
                    af[2] = __byte_perm(r2, r3, sel);
                    af[3] = af[0];
                    mma16816<TcT<E>::bf>(acc[q], af, __byte_perm(b0r, b1r, sel), __byte_perm(b2r, b3r, sel));
                }
                p0 = r2; p1 = r3;
            }
        }
        __syncthreads();
        if (st + 2 < G) load(st & 1, st + 2);
    }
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

template <int K, int DB, int LPS, int G, typename E>
void launch_dw_tc2(const E *x, const E *v, float *dW, int C, int D, long long lines, int T, cudaStream_t st = 0)
{
    size_t smem = tcdw2_smem<K, DB, LPS>();
    const long long per = (long long)G * LPS;
    dim3 b(32, 8), gr(C / 16, (D + DB - 1) / DB, (unsigned)((lines + per - 1) / per));
    if (T == 1) {
        auto k = dw1d_dw_tc2<K, DB, LPS, G, true, E>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, v, dW, C, D, (int)lines, T);
    } else {
        auto k = dw1d_dw_tc2<K, DB, LPS, G, false, E>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        k<<<gr, b, smem, st>>>(x, v, dW, C, D, (int)lines, T);
    }
}
