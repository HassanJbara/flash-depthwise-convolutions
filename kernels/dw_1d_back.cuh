#pragma once

// Backward pass of the 1D depthwise conv (NHWC), conv along the W (col) axis, on the
// SAME folded layout as the forward kernel (dw_1d.cuh): x/v[N][D][D][C], w[K][C], the
// leading (n,row) dims folded onto grid.x so each block owns one 1D row along col.
//
// Given upstream grad v = dL/dout, we need (r = K/2, odd K):
//   dW[kx,c] = sum_{n,row,col} v[n,row,col,c] * x[n,row,col+kx-r,c]      (reduction -> [K,C])
//   dX[n,row,col',c] = sum_kx v[n,row,col'-kx+r,c] * w[kx,c]            ([N,D,D,C], like fwd)
//
// KEY STRUCTURE:
//  * dX is the FORWARD conv of v with the weights REVERSED: substitute j=K-1-kx and (odd K)
//    dX[col'] = sum_j v[col'+j-r] * w[K-1-j] -> identical offsets/bounds/zero-pad as forward,
//    so it reuses the forward kernel's tiling (output-stationary, no atomics).
//  * dW is a reduction over the whole (n,row,col) domain into a tiny [K,C]. Each block owns a
//    slice of that domain, so it can only form a PARTIAL dW -> split-K: accumulate a per-block
//    partial in smem, then atomicAdd it into the global dW (alt: a 2nd-pass scratch reduction).
//
// Two implementations to A/B (see main_back.cu):
//  A) dw1d_fused_back_f32  : ONE pass computes dX and dW, loading v ONCE (v shared by both
//     grads) -> ~3x data DRAM traffic. Pays smem for v-halo + x-halo + dW partial.
//  B) separate: dX via the forward kernel (reversed w) + dw1d_dW_f32 -> v loaded TWICE
//     (~4x data traffic). Simpler per-kernel, dX path is the already-tuned forward.

#include <cuda_runtime.h> // cudaMallocAsync/cudaFreeAsync for the combined separate-path scratch
#include "dw_1d.cuh"      // CT, RXV, KUNROLL/DW_UNROLL, dw1d_cbf/cbh/dbf, forward kernels+dispatch

// ---- A) fused dX + dW -------------------------------------------------------
// Block owns CB channels and DB=DBT*RX cols of one folded row (grid.x). smem stages the
// v window (halo, for dX AND as the dW "center") and the x window (halo, for dW), plus a
// [K][CB] block-partial dW. Each thread owns RX output cols:
//   dX (output-stationary): acc[rx] = sum_kx vw[oc0+rx+kx] * w[K-1-kx]     -> write dX
//   dW (split-K partial):   p        = sum_rx vc[rx] * xw[oc0+rx+kx]       -> atomicAdd dwp[kx]
// One smem atomicAdd/thread/kx (contenders = DBT threads sharing a channel), then the block
// flushes dwp[k][ch] to global dW with one atomicAdd per (k,ch).
template <int K, int RX, int CB, int DBT, Dw1dAxis Axis>
__global__ void dw1d_fused_back_f32(const float *__restrict__ x, const float *__restrict__ w,
                                    const float *__restrict__ v, float *__restrict__ dW,
                                    float *__restrict__ dX, int C, int D)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = DB + K - 1; // staged columns [base-r .. base+DB-1+r]
    extern __shared__ float smf[];
    float (*vw)[CB] = reinterpret_cast<float (*)[CB]>(smf);                // [SW][CB] v (halo)
    float (*xw)[CB] = reinterpret_cast<float (*)[CB]>(smf + SW * CB);      // [SW][CB] x (halo)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smf + 2 * SW * CB); // [K][CB] partial dW

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = D * D;
    const int r = K / 2;
    const int ch = threadIdx.x;                   // channel within block
    const int c = blockIdx.z * CB + ch;           // global channel
    const int tx = threadIdx.y;                   // col-subtile within block
    const int base = blockIdx.y * DB;             // first col of this block's tile
    const int gx = base + tx * RX;                // first output col this thread owns
    const long long line = (long long)blockIdx.x; // folded non-working dims (leading*T + trailing); on grid.x
    const long long leadingIdx = line / T;        // W (T=1): folded (n,row); H (T=D): n
    const long long trailingIdx = line % T;       // W (T=1): 0;              H (T=D): col

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = s - r + base;
        const bool in = (gcol >= 0 && gcol < D);
        vw[s][ch] = in ? v[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
        xw[s][ch] = in ? x[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f;
    __syncthreads();

    const int oc0 = tx * RX;
    float acc[RX]; // dX accumulators (output-stationary)
    float vc[RX];  // center v[col] for dW (col=base+oc0+rx -> vw[oc0+rx+r])
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = 0.f;
        vc[rx] = vw[oc0 + rx + r][ch];
    }

    DW_UNROLL(KUNROLL)
    for (int kx = 0; kx < K; ++kx)
    {
        const float wv = w[(long long)(K - 1 - kx) * C + c]; // reversed weight -> dX
        float p = 0.f;                                       // dW[kx][ch] partial over this thread's RX cols
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            acc[rx] += vw[oc0 + rx + kx][ch] * wv;      // dX
            p = fmaf(vc[rx], xw[oc0 + rx + kx][ch], p); // dW
        }
        atomicAdd(&dwp[kx][ch], p);
    }
    __syncthreads();

    // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store guard, the
    // common full-tile case) vs a guarded path for the trailing partial tile when D is not a
    // multiple of DB (ceil-div grid.y). `base + DB <= D` is warp-uniform, so no divergence.
    if (base + DB <= D)
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            dX[((leadingIdx * D + (gx + rx)) * T + trailingIdx) * C + c] = acc[rx];
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            if (gx + rx < D)
                dX[((leadingIdx * D + (gx + rx)) * T + trailingIdx) * C + c] = acc[rx];
    }
    for (int s = tx; s < K; s += blockDim.y)
        atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
}

// ---- B) standalone dW (paired with the forward kernel for dX) ---------------
// Same split-K partial-then-atomic scheme as the fused dW half, but loads v CENTER only
// (no halo — dW never slides v) and no dX/w. This is the honest "separate" traffic: v+x read.
template <int K, int RX, int CB, int DBT, Dw1dAxis Axis>
__global__ void dw1d_dW_f32(const float *__restrict__ x, const float *__restrict__ v,
                            float *__restrict__ dW, int C, int D)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = DB + K - 1;
    extern __shared__ float smd[];
    float (*xw)[CB] = reinterpret_cast<float (*)[CB]>(smd);                   // [SW][CB] x (halo)
    float (*vc)[CB] = reinterpret_cast<float (*)[CB]>(smd + SW * CB);         // [DB][CB] v (center)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB); // [K][CB] partial dW

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = D * D;
    const int r = K / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB;
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = s - r + base;
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = s + base;
        vc[s][ch] = (gcol < D) ? v[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f;
    __syncthreads();

    const int oc0 = tx * RX;
    float vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = vc[oc0 + rx][ch];

    DW_UNROLL(KUNROLL)
    for (int kx = 0; kx < K; ++kx)
    {
        float p = 0.f;
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            p = fmaf(vreg[rx], xw[oc0 + rx + kx][ch], p);
        atomicAdd(&dwp[kx][ch], p);
    }
    __syncthreads();
    for (int s = tx; s < K; s += blockDim.y)
        atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
}

// ---- launch dispatch (templated on <C,D,RX>, runtime K walk; mirrors dw_1d.cuh) --------

template <int C, int DBF, int RX = RXV, int K = 3, int Khi = 127>
static void dispatch_fused_back_f32(int k, const float *x, const float *w, const float *v,
                                    float *dW, float *dX, int N, int D, cudaStream_t stream = 0,
                                    Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = DB + K - 1;
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBF, DBF);
            dim3 g(NLines, (D + DB - 1) / DB, C / CBF);
            const size_t smem = (size_t)(2 * SW + K) * CBF * sizeof(float);
            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, Dw1dAxis::W><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, Dw1dAxis::H><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D);
            }
        }
        else
            dispatch_fused_back_f32<C, DBF, RX, K + 2, Khi>(k, x, w, v, dW, dX, N, D, stream, axis, use_3d);
    }
}

template <int C, int DBF, int RX = RXV, int K = 3, int Khi = 127>
static void dispatch_dW_f32(int k, const float *x, const float *v, float *dW, int N, int D, cudaStream_t stream = 0,
                            Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = DB + K - 1;
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBF, DBF);
            dim3 g(NLines, (D + DB - 1) / DB, C / CBF);
            const size_t smem = (size_t)(SW + DB + K) * CBF * sizeof(float);
            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_dW_f32<K, RX, CBF, DBF, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32<K, RX, CBF, DBF, Dw1dAxis::W><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_dW_f32<K, RX, CBF, DBF, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32<K, RX, CBF, DBF, Dw1dAxis::H><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_f32<K, RX, CBF, DBF, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32<K, RX, CBF, DBF, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
        }
        else
            dispatch_dW_f32<C, DBF, RX, K + 2, Khi>(k, x, v, dW, N, D, stream, axis, use_3d);
    }
}

// ---- B3) register-tiled dW: the L1/smem pipe (not occupancy) caps (B). ncu @K=95: 248M
// shared LOADS dominate 45M shared ATOMICS -> the x-window re-reads (K*RX per thread) are the wall.
// Here each thread loads the x sub-window for a kx-chunk into REGISTERS once (RX+KC-1 values) and
// reuses it across the chunk's KC taps: shared loads drop from K*RX to (K/KC)*(RX+KC-1) (~3x @KC=8).
// The rolling [KC][CB] dwp keeps smem small (2 blocks/SM up to K=127). The register window is
// clamped to SW-1 so the trailing partial chunk never reads OOB (those lanes feed kx>=K, unused).
template <int K, int RX, int CB, int DBT, int KC, Dw1dAxis Axis>
__global__ void dw1d_dW_f32_r(const float *__restrict__ x, const float *__restrict__ v,
                              float *__restrict__ dW, int C, int D)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = DB + K - 1;
    extern __shared__ float smd[];
    float (*xw)[CB] = reinterpret_cast<float (*)[CB]>(smd);                   // [SW][CB]
    float (*vc)[CB] = reinterpret_cast<float (*)[CB]>(smd + SW * CB);         // [DB][CB]
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB); // [KC][CB]

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = D * D;
    const int r = K / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB;
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = s - r + base;
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = s + base;
        vc[s][ch] = (gcol < D) ? v[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = vc[oc0 + rx][ch];

    for (int s = tx; s < KC; s += blockDim.y)
        dwp[s][ch] = 0.f; // zeroed once; each chunk re-zeros its slots during the flush
    __syncthreads();

    for (int kc0 = 0; kc0 < K; kc0 += KC)
    {
        float xr[RX + KC - 1]; // x sub-window for this chunk, reused across the KC taps
#pragma unroll
        for (int t = 0; t < RX + KC - 1; ++t)
        {
            const int idx = oc0 + kc0 + t;
            xr[t] = xw[idx < SW ? idx : SW - 1][ch]; // clamp: trailing lanes feed unused kx>=K
        }
#pragma unroll
        for (int j = 0; j < KC; ++j)
        {
            const int kx = kc0 + j;
            if (kx < K)
            {
                float p = 0.f;
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                    p = fmaf(vreg[rx], xr[rx + j], p);
                atomicAdd(&dwp[j][ch], p);
            }
        }
        __syncthreads();
        for (int s = tx; s < KC && kc0 + s < K; s += blockDim.y)
        {
            atomicAdd(&dW[(long long)(kc0 + s) * C + c], dwp[s][ch]);
            dwp[s][ch] = 0.f; // re-zero for the next chunk (saves a separate zeroing barrier)
        }
        __syncthreads();
    }
}

template <int C, int DBF, int RX = RXV, int KC = 16, int K = 3, int Khi = 127>
static void dispatch_dW_f32_r(int k, const float *x, const float *v, float *dW, int N, int D, cudaStream_t stream = 0,
                              Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = DB + K - 1;
            constexpr int KCcap = (KC < K ? KC : K);                // never exceed K or the requested cap
            constexpr int KCc = (K > 121 && KCcap > 8) ? 8 : KCcap; // large K: KC=8 keeps 2 blocks/SM
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBF, DBF);
            dim3 g(NLines, (D + DB - 1) / DB, C / CBF);
            const size_t smem = (size_t)(SW + DB + KCc) * CBF * sizeof(float);
            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, Dw1dAxis::W><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, Dw1dAxis::H><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
        }
        else
            dispatch_dW_f32_r<C, DBF, RX, KC, K + 2, Khi>(k, x, v, dW, N, D, stream, axis, use_3d);
    }
}

// ---- runtime (c,d,k) dispatch walks (mirror dw_1d.cuh) ----------------------
// The dispatch_{fused_back_f32,dW_f32_r} above are the innermost K-walk (templated on
// <C,D,...>, like dw_1d.cuh's dispatch_smem_f32_cd). Wrap them in a D-walk then a C-walk
// so the caller passes only the runtime shape (c,d,k), exactly like dispatch_smem_f32.
// K is selected at runtime by the recursive compile-time walk over odd K in [Klo,Khi].

// -- fused (dX + dW in one pass) --
// D is NOT a template parameter (that would need ~126 instantiations); instead walk the
// per-block tile count DBF = dw1d_dbf(D, RX) in [1, TX] and pass D as a runtime arg, exactly
// like the forward dispatch_smem_f32_c. grid.y is ceil-divided so any D is covered.
template <int C, int Klo, int Khi, int RX = RXV, int DBF = 1, int DBFhi = TX>
static void dispatch_fused_back_f32_c(int dbf, int k, const float *x, const float *w, const float *v,
                                      float *dW, float *dX, int N, int D, cudaStream_t stream = 0,
                                      Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_fused_back_f32<C, DBF, RX, Klo, Khi>(k, x, w, v, dW, dX, N, D, stream, axis, use_3d);
        else
            dispatch_fused_back_f32_c<C, Klo, Khi, RX, DBF + 1, DBFhi>(dbf, k, x, w, v, dW, dX, N, D, stream, axis, use_3d);
    }
}

template <int Klo = 3, int Khi = 127, int RX = RXV, int C = 32, int Chi = 128>
static void dispatch_fused_back_f32_rt(int c, int d, int k, const float *x, const float *w, const float *v,
                                       float *dW, float *dX, int N, cudaStream_t stream = 0,
                                       Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(d, RX);
            dispatch_fused_back_f32_c<C, Klo, Khi, RX>(dbf, k, x, w, v, dW, dX, N, d, stream, axis, use_3d);
        }
        else
            dispatch_fused_back_f32_rt<Klo, Khi, RX, C + 32, Chi>(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    }
}

// -- register-tiled split-K dW (the tuned dW half; adaptive KC baked into the K-walk) --
template <int C, int Klo, int Khi, int RX = RXV, int KC = 16, int DBF = 1, int DBFhi = TX>
static void dispatch_dW_f32_r_c(int dbf, int k, const float *x, const float *v, float *dW, int N, int D, cudaStream_t stream = 0,
                                Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dW_f32_r<C, DBF, RX, KC, Klo, Khi>(k, x, v, dW, N, D, stream, axis, use_3d);
        else
            dispatch_dW_f32_r_c<C, Klo, Khi, RX, KC, DBF + 1, DBFhi>(dbf, k, x, v, dW, N, D, stream, axis, use_3d);
    }
}

template <int Klo = 3, int Khi = 127, int RX = RXV, int KC = 16, int C = 32, int Chi = 128>
static void dispatch_dW_f32_r_rt(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream = 0,
                                 Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(d, RX);
            dispatch_dW_f32_r_c<C, Klo, Khi, RX, KC>(dbf, k, x, v, dW, N, d, stream, axis, use_3d);
        }
        else
            dispatch_dW_f32_r_rt<Klo, Khi, RX, KC, C + 32, Chi>(c, d, k, x, v, dW, N, stream, axis, use_3d);
    }
}

// ---- parallel-build slices + routers (mirror dw_1d.cuh) --------------------
// The fully-unrolled backward template tree is ~1000 kernels/op and nvcc compiles a TU
// single-threaded, so each slice_back_*.cu instantiates one K bucket in its own TU (ninja
// builds them across cores). The routers pick the TU whose range contains the runtime k;
// buckets match the forward slices (3-63, 65-91, 93-113, 115-127, balanced by ~sum(K)).
void dw1d_fused_back_f32_slice0(int c, int d, int k, const float *x, const float *w, const float *v, float *dW, float *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_fused_back_f32_slice1(int c, int d, int k, const float *x, const float *w, const float *v, float *dW, float *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_fused_back_f32_slice2(int c, int d, int k, const float *x, const float *w, const float *v, float *dW, float *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_fused_back_f32_slice3(int c, int d, int k, const float *x, const float *w, const float *v, float *dW, float *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);

void dw1d_dW_f32_r_slice0(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_dW_f32_r_slice1(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_dW_f32_r_slice2(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_dW_f32_r_slice3(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);

static inline void dispatch_fused_back_f32_mt(int c, int d, int k, const float *x, const float *w, const float *v,
                                              float *dW, float *dX, int N, cudaStream_t stream = 0,
                                              Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if (k <= 63)
        dw1d_fused_back_f32_slice0(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    else if (k <= 91)
        dw1d_fused_back_f32_slice1(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    else if (k <= 113)
        dw1d_fused_back_f32_slice2(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    else
        dw1d_fused_back_f32_slice3(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
}

static inline void dispatch_dW_f32_r_mt(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream = 0,
                                        Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if (k <= 63)
        dw1d_dW_f32_r_slice0(c, d, k, x, v, dW, N, stream, axis, use_3d);
    else if (k <= 91)
        dw1d_dW_f32_r_slice1(c, d, k, x, v, dW, N, stream, axis, use_3d);
    else if (k <= 113)
        dw1d_dW_f32_r_slice2(c, d, k, x, v, dW, N, stream, axis, use_3d);
    else
        dw1d_dW_f32_r_slice3(c, d, k, x, v, dW, N, stream, axis, use_3d);
}

// ---- combined backward: pick the envelope winner by K (see dw_1d_back.md) ----------
// Analysis envelope: the FUSED path (dX + dW in one pass, v loaded once, ~3x traffic) wins
// K<=35; the SEPARATE path (forward conv of v with REVERSED w for dX + register-tiled split-K
// dW, ~4x traffic) wins K>=39. Crossover ~37. The separate dX reuses the forward kernel
// verbatim on a reversed-weight scratch built here (dX == forward conv of v with w reversed).
static __global__ void dw1d_reverse_w_f32(const float *__restrict__ w, float *__restrict__ wrev, int K, int C)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)K * C)
    {
        const int kx = (int)(i / C), c = (int)(i % C);
        wrev[i] = w[(long long)(K - 1 - kx) * C + c];
    }
}

#ifndef DW1D_BACK_FUSED_KHI
#define DW1D_BACK_FUSED_KHI 37 // fused for K<=37, separate above (dw_1d_back.md envelope: fused<=35, sep>=39)
#endif

// One entry point that computes BOTH grads (dX, dW) from x, w and the upstream grad v, picking
// the right kernel by K. Argument order mirrors the forward routers: (c,d,k, ...tensors, N, stream).
// zero=true memsets dW first; callers that accumulate dW across several launches (e.g. the
// slab-blocked fused separable backward) zero it once themselves and pass zero=false.
static inline void dispatch_back_f32(int c, int d, int k, const float *x, const float *w,
                                     float *dX, float *dW, const float *v, int N, cudaStream_t stream = 0,
                                     Dw1dAxis axis = Dw1dAxis::W, bool zero = true, bool use_3d = false)
{
    // Both dW paths (fused and register-tiled split-K) atomicAdd their per-block partials into dW, so dW must start at zero.
    if (zero)
        cudaMemsetAsync(dW, 0, (size_t)k * c * sizeof(float), stream);

    if (k <= DW1D_BACK_FUSED_KHI)
    {
        dispatch_fused_back_f32_mt(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    }
    else
    {
        // separate: forward(v, reversed w) -> dX  +  register-tiled split-K dW
        float *wrev = nullptr;
        cudaMallocAsync(&wrev, (size_t)k * c * sizeof(float), stream);
        const int nthr = 256, nblk = (k * c + nthr - 1) / nthr;
        dw1d_reverse_w_f32<<<nblk, nthr, 0, stream>>>(w, wrev, k, c);
        dispatch_smem_f32_mt(c, d, k, v, wrev, dX, N, stream, axis, use_3d); // dX = forward conv of v with reversed w
        dispatch_dW_f32_r_mt(c, d, k, x, v, dW, N, stream, axis, use_3d);
        cudaFreeAsync(wrev, stream);
    }
}

// ============================================================================
// FP16 (half2) backward — mirrors the f32 trio above.
// ============================================================================
// Same math and split-K structure as f32; the only differences follow the forward
// h2 learnings (dw_1d.md / repo memory): load/store as half2 for DRAM bandwidth but
// ACCUMULATE IN FLOAT (float2 here) — half2 accumulation swallows small terms in the
// K-tap sum and the split-K reduction. Each thread owns one half2 channel (= 2 real
// channels) so CB = dw1d_cbh(C) half2-channels/block and grid.z = (C/2)/CB.
//
// dW PRECISION: dW is a reduction over the whole (n,row,col) domain into [K,C], split
// across ~N*D blocks. A fp16 atomic reduction over thousands of partials would lose
// most of its precision, so the cross-block reduction accumulates into an fp32 scratch
// dW[K][C] (block partial is two SoA float planes dwx/dwy; each thread flushes two float atomicAdds into
// the real channels 2*c and 2*c+1). dispatch_back_h2 down-converts the scratch to fp16.

// ---- A) fused dX + dW (one pass, small K) — h2 I/O, float2 accum ------------
template <int K, int RX, int CB, int DBT, Dw1dAxis Axis>
__global__ void dw1d_fused_back_h2(const half *__restrict__ x, const half *__restrict__ w,
                                   const half *__restrict__ v, float *__restrict__ dW,
                                   half *__restrict__ dX, int C, int D)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = DB + K - 1;
    extern __shared__ float smf[];                                  // half2 windows (4B) then two float dW planes (SoA, bank=ch)
    half2(*vw)[CB] = reinterpret_cast<half2(*)[CB]>(smf);           // [SW][CB] v (halo, half2)
    half2(*xw)[CB] = reinterpret_cast<half2(*)[CB]>(smf + SW * CB); // [SW][CB] x (halo, half2)
    // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an 8-byte stride -> 2-way
    // bank conflicts (2*ch); separate float planes are bank=ch, conflict-free. Same bytes as float2[K][CB].
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + 2 * SW * CB);          // [K][CB]
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smf + 2 * SW * CB + K * CB); // [K][CB]

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = D * D;
    const int r = K / 2;
    const int Ch = C / 2;                         // half2-channels
    const int ch = threadIdx.x;                   // half2-channel within block
    const int c = blockIdx.z * CB + ch;           // global half2-channel
    const int tx = threadIdx.y;                   // col-subtile within block
    const int base = blockIdx.y * DB;             // first col of this block's tile
    const int gx = base + tx * RX;                // first output col this thread owns
    const long long line = (long long)blockIdx.x; // folded non-working dims (leading*T + trailing); on grid.x
    const long long leadingIdx = line / T;        // W (T=1): folded (n,row); H (T=D): n
    const long long trailingIdx = line % T;       // W (T=1): 0;              H (T=D): col

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    const half2 *v2 = reinterpret_cast<const half2 *>(v);
    half2 *dX2 = reinterpret_cast<half2 *>(dX);

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = s - r + base;
        const bool in = (gcol >= 0 && gcol < D);
        vw[s][ch] = in ? v2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
        xw[s][ch] = in ? x2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f;
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 acc[RX]; // dX accumulators (output-stationary)
    float2 vc[RX];  // center v[col] for dW (col=base+oc0+rx -> vw[oc0+rx+r])
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = make_float2(0.f, 0.f);
        vc[rx] = __half22float2(vw[oc0 + rx + r][ch]);
    }

    DW_UNROLL(KUNROLL)
    for (int kx = 0; kx < K; ++kx)
    {
        const float2 wv = __half22float2(w2[(long long)(K - 1 - kx) * Ch + c]); // reversed weight -> dX
        float2 p = make_float2(0.f, 0.f);                                       // dW[kx][ch] partial over this thread's RX cols
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const float2 vv = __half22float2(vw[oc0 + rx + kx][ch]);
            const float2 xv = __half22float2(xw[oc0 + rx + kx][ch]);
            acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x); // dX
            acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
            p.x = fmaf(vc[rx].x, xv.x, p.x); // dW
            p.y = fmaf(vc[rx].y, xv.y, p.y);
        }
        atomicAdd(&dwx[kx][ch], p.x);
        atomicAdd(&dwy[kx][ch], p.y);
    }
    __syncthreads();

    // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded trailing tile.
    if (base + DB <= D)
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            dX2[((leadingIdx * D + (gx + rx)) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            if (gx + rx < D)
                dX2[((leadingIdx * D + (gx + rx)) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
    }
    for (int s = tx; s < K; s += blockDim.y)
    {
        atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]); // fp32 scratch, real channel 2*c
        atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
    }
}

// ---- B) standalone dW (atomic reference, paired with the forward for dX) ----
template <int K, int RX, int CB, int DBT, Dw1dAxis Axis>
__global__ void dw1d_dW_h2(const half *__restrict__ x, const half *__restrict__ v,
                           float *__restrict__ dW, int C, int D)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = DB + K - 1;
    extern __shared__ float smd[];
    half2(*xw)[CB] = reinterpret_cast<half2(*)[CB]>(smd);                              // [SW][CB] x (halo, half2)
    half2(*vc2)[CB] = reinterpret_cast<half2(*)[CB]>(smd + SW * CB);                   // [DB][CB] v (center, half2)
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB);          // [K][CB] SoA partial
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB + K * CB); // [K][CB] SoA partial

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = D * D;
    const int r = K / 2;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB;
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *v2 = reinterpret_cast<const half2 *>(v);

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = s - r + base;
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = s + base;
        vc2[s][ch] = (gcol < D) ? v2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f;
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = __half22float2(vc2[oc0 + rx][ch]);

    DW_UNROLL(KUNROLL)
    for (int kx = 0; kx < K; ++kx)
    {
        float2 p = make_float2(0.f, 0.f);
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const float2 xv = __half22float2(xw[oc0 + rx + kx][ch]);
            p.x = fmaf(vreg[rx].x, xv.x, p.x);
            p.y = fmaf(vreg[rx].y, xv.y, p.y);
        }
        atomicAdd(&dwx[kx][ch], p.x);
        atomicAdd(&dwy[kx][ch], p.y);
    }
    __syncthreads();
    for (int s = tx; s < K; s += blockDim.y)
    {
        atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]);
        atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
    }
}

// ---- B3) register-tiled dW (the winner) — h2 I/O, float2 accum -------------
// Same idea as dw1d_dW_f32_r: per kx-chunk, stage the x sub-window into REGISTERS once
// (as float2, converted from the half2 smem) and reuse across the chunk's KC taps, so
// shared LOADS drop from K*RX to (K/KC)*(RX+KC-1). The rolling [KC][CB] SoA partial (see below)
// keeps smem small; v stays register-cached; the window index is clamped to SW-1.
template <int K, int RX, int CB, int DBT, int KC, Dw1dAxis Axis>
__launch_bounds__(CB *DBT, 2) // guarantee >=2 blocks/SM (cap regs to 65536/(512*2)=64): the staged xr[]
    __global__ void dw1d_dW_h2_r(const half *__restrict__ x, const half *__restrict__ v,
                                 float *__restrict__ dW, int C, int D)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = DB + K - 1;
    extern __shared__ float smd[];
    half2(*xw)[CB] = reinterpret_cast<half2(*)[CB]>(smd);            // [SW][CB]
    half2(*vc2)[CB] = reinterpret_cast<half2(*)[CB]>(smd + SW * CB); // [DB][CB]
    // dW partial as struct-of-arrays (two float planes) rather than float2: the interleaved float2
    // gives every flush read/atomic an 8-byte stride -> banks 2*ch -> 2-way conflicts; separate float
    // planes are bank=ch (conflict-free). Same byte footprint (2*KC*CB float == KC*CB float2).
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB);           // [KC][CB]
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB + KC * CB); // [KC][CB]

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = (long long)D * D;
    const int r = K / 2;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB;
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *v2 = reinterpret_cast<const half2 *>(v);

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = s - r + base;
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = s + base;
        vc2[s][ch] = (gcol < D) ? v2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = __half22float2(vc2[oc0 + rx][ch]);

    for (int s = tx; s < KC; s += blockDim.y)
    {
        dwx[s][ch] = 0.f; // zeroed once; each chunk re-zeros its slots during the flush
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    for (int kc0 = 0; kc0 < K; kc0 += KC)
    {
        float2 xr[RX + KC - 1]; // x sub-window for this chunk, reused across the KC taps
#pragma unroll
        for (int t = 0; t < RX + KC - 1; ++t)
        {
            const int idx = oc0 + kc0 + t;
            xr[t] = __half22float2(xw[idx < SW ? idx : SW - 1][ch]); // clamp: trailing lanes feed unused kx>=K
        }
#pragma unroll
        for (int j = 0; j < KC; ++j)
        {
            const int kx = kc0 + j;
            if (kx < K)
            {
                float2 p = make_float2(0.f, 0.f);
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    p.x = fmaf(vreg[rx].x, xr[rx + j].x, p.x);
                    p.y = fmaf(vreg[rx].y, xr[rx + j].y, p.y);
                }
                atomicAdd(&dwx[j][ch], p.x);
                atomicAdd(&dwy[j][ch], p.y);
            }
        }
        __syncthreads();
        for (int s = tx; s < KC && kc0 + s < K; s += blockDim.y)
        {
            atomicAdd(&dW[(long long)(kc0 + s) * C + 2 * c], dwx[s][ch]);
            atomicAdd(&dW[(long long)(kc0 + s) * C + 2 * c + 1], dwy[s][ch]);
            dwx[s][ch] = 0.f; // re-zero for the next chunk
            dwy[s][ch] = 0.f;
        }
        __syncthreads();
    }
}

// ---- launch dispatch (templated on <C,D,RX[,KC]>, runtime K walk; mirrors the f32 side) --

template <int C, int DBF, int RX = RXV, int K = 3, int Khi = 127>
static void dispatch_fused_back_h2(int k, const half *x, const half *w, const half *v,
                                   float *dW, half *dX, int N, int D, cudaStream_t stream = 0,
                                   Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = DB + K - 1;
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBH, DBF);
            dim3 g(NLines, (D + DB - 1) / DB, (C / 2) / CBH);
            const size_t smem = (size_t)(2 * SW * CBH) * sizeof(half2) + (size_t)(K * CBH) * sizeof(float2);
            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, Dw1dAxis::W><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, Dw1dAxis::H><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D);
            }
        }
        else
            dispatch_fused_back_h2<C, DBF, RX, K + 2, Khi>(k, x, w, v, dW, dX, N, D, stream, axis, use_3d);
    }
}

template <int C, int DBF, int RX = RXV, int K = 3, int Khi = 127>
static void dispatch_dW_h2(int k, const half *x, const half *v, float *dW, int N, int D, cudaStream_t stream = 0,
                           Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = DB + K - 1;
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBH, DBF);
            dim3 g(NLines, (D + DB - 1) / DB, (C / 2) / CBH);
            const size_t smem = (size_t)((SW + DB) * CBH) * sizeof(half2) + (size_t)(K * CBH) * sizeof(float2);
            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_dW_h2<K, RX, CBH, DBF, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2<K, RX, CBH, DBF, Dw1dAxis::W><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_dW_h2<K, RX, CBH, DBF, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2<K, RX, CBH, DBF, Dw1dAxis::H><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_h2<K, RX, CBH, DBF, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2<K, RX, CBH, DBF, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
        }
        else
            dispatch_dW_h2<C, DBF, RX, K + 2, Khi>(k, x, v, dW, N, D, stream, axis, use_3d);
    }
}

template <int C, int DBF, int RX = RXV, int KC = 16, int K = 3, int Khi = 127>
static void dispatch_dW_h2_r(int k, const half *x, const half *v, float *dW, int N, int D, cudaStream_t stream = 0,
                             Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = DB + K - 1;
            // Occupancy-aware chunk size: pick the largest KC that still lets TWO blocks co-reside
            // per SM (66% occ on L4), which is what makes the staged reduction fast (profiled: the
            // dW reduction is shared-memory LATENCY bound, so occupancy beats cutting loads). Two
            // limits gate 2-block residency: shared memory (the x window + rolling [KC] partial must
            // fit ~2x under the ~100KB/SM) and registers (the float2 xr[] staging grows with KC; for
            // RX=8 on sm_89, KC>10 spills past the 64-reg/thread 2-block ceiling into 1 block). Take
            // the smaller cap; large K is smem-bound (KC shrinks), mid/small K is register-bound (KC=10).
            constexpr int winB = (int)((SW + DB) * CBH * sizeof(half2));
            constexpr int budget = 50176; // per-block smem target for a 2-block SM (~100KB minus reserve)
            constexpr int KCsmem = (budget - winB) / (int)(CBH * sizeof(float2));
            constexpr int KCreg = 10; // register-driven 2-block cap for xr[] (RX=8)
            constexpr int KClim = KCsmem < KCreg ? KCsmem : KCreg;
            constexpr int KCcap = (KC < K ? KC : K); // never exceed the requested cap or K
            constexpr int KCc = KClim < 1 ? 1 : (KClim < KCcap ? KClim : KCcap);
            const int NLines = use_3d ? N * D * D : N * D;
            dim3 b(CBH, DBF);
            dim3 g(NLines, (D + DB - 1) / DB, (C / 2) / CBH);
            const size_t smem = (size_t)((SW + DB) * CBH) * sizeof(half2) + (size_t)(KCc * CBH) * sizeof(float2);
            if (axis == Dw1dAxis::W)
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, Dw1dAxis::W>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, Dw1dAxis::W><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else if (axis == Dw1dAxis::H)
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, Dw1dAxis::H>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, Dw1dAxis::H><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, Dw1dAxis::Z>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, v, dW, C, D);
            }
        }
        else
            dispatch_dW_h2_r<C, DBF, RX, KC, K + 2, Khi>(k, x, v, dW, N, D, stream, axis, use_3d);
    }
}

// ---- runtime (c,d,k) dispatch walks (mirror the f32 backward side) ----------
// dispatch_{fused_back_h2,dW_h2_r} above are the innermost K-walk (templated on <C,D,...>).
// Wrap them in a D-walk then a C-walk so the caller passes only the runtime shape (c,d,k),
// exactly like dispatch_{fused_back_f32,dW_f32_r}_rt on the f32 side.

// -- fused (dX + dW in one pass) -- (walk DBF, D runtime; mirrors the f32 backward side)
template <int C, int Klo, int Khi, int RX = RXV, int DBF = 1, int DBFhi = TX>
static void dispatch_fused_back_h2_c(int dbf, int k, const half *x, const half *w, const half *v,
                                     float *dW, half *dX, int N, int D, cudaStream_t stream = 0,
                                     Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_fused_back_h2<C, DBF, RX, Klo, Khi>(k, x, w, v, dW, dX, N, D, stream, axis, use_3d);
        else
            dispatch_fused_back_h2_c<C, Klo, Khi, RX, DBF + 1, DBFhi>(dbf, k, x, w, v, dW, dX, N, D, stream, axis, use_3d);
    }
}

template <int Klo = 3, int Khi = 127, int RX = RXV, int C = 32, int Chi = 128>
static void dispatch_fused_back_h2_rt(int c, int d, int k, const half *x, const half *w, const half *v,
                                      float *dW, half *dX, int N, cudaStream_t stream = 0,
                                      Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(d, RX);
            dispatch_fused_back_h2_c<C, Klo, Khi, RX>(dbf, k, x, w, v, dW, dX, N, d, stream, axis, use_3d);
        }
        else
            dispatch_fused_back_h2_rt<Klo, Khi, RX, C + 32, Chi>(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    }
}

// -- register-tiled split-K dW (adaptive KC baked into the K-walk) --
template <int C, int Klo, int Khi, int RX = RXV, int KC = 16, int DBF = 1, int DBFhi = TX>
static void dispatch_dW_h2_r_c(int dbf, int k, const half *x, const half *v, float *dW, int N, int D, cudaStream_t stream = 0,
                               Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dW_h2_r<C, DBF, RX, KC, Klo, Khi>(k, x, v, dW, N, D, stream, axis, use_3d);
        else
            dispatch_dW_h2_r_c<C, Klo, Khi, RX, KC, DBF + 1, DBFhi>(dbf, k, x, v, dW, N, D, stream, axis, use_3d);
    }
}

template <int Klo = 3, int Khi = 127, int RX = RXV, int KC = 16, int C = 32, int Chi = 128>
static void dispatch_dW_h2_r_rt(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream = 0,
                                Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(d, RX);
            dispatch_dW_h2_r_c<C, Klo, Khi, RX, KC>(dbf, k, x, v, dW, N, d, stream, axis, use_3d);
        }
        else
            dispatch_dW_h2_r_rt<Klo, Khi, RX, KC, C + 32, Chi>(c, d, k, x, v, dW, N, stream, axis, use_3d);
    }
}

// ---- combined h2 backward: envelope by K, fp32-scratch dW then down-convert -------
static __global__ void dw1d_reverse_w_h2(const half *__restrict__ w, half *__restrict__ wrev, int K, int C)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)K * C)
    {
        const int kx = (int)(i / C), c = (int)(i % C);
        wrev[i] = w[(long long)(K - 1 - kx) * C + c];
    }
}

static __global__ void dw1d_cast_f32_to_h(const float *__restrict__ src, half *__restrict__ dst, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2half_rn(src[i]);
}

#ifndef DW1D_BACK_H2_FUSED_KHI
#define DW1D_BACK_H2_FUSED_KHI 31 // fused for K<=31, separate above (profiled on L4: crossover at K~33,
                                  // where the register-tiled dW + separate dX starts to win over fused)
#endif

// End-to-end h2 backward: BOTH grads (half dX, half dW) from half x, w and upstream grad v.
// Templated on <C,D,RX,KC> (no runtime c,d walk / slices — standalone use only). The dW
// reduction runs into an fp32 scratch that is down-converted to fp16 at the end.
template <int C, int D, int RX = RXV, int KC = 16>
static inline void dispatch_back_h2(int k, const half *x, const half *w,
                                    half *dX, half *dW, const half *v, int N, cudaStream_t stream = 0,
                                    Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    float *dWf = nullptr; // fp32 scratch for the split-K reduction (see note at top of section)
    cudaMallocAsync(&dWf, (size_t)k * C * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)k * C * sizeof(float), stream);

    constexpr int DBF = dw1d_dbf(D, RX);
    if (k <= DW1D_BACK_H2_FUSED_KHI)
    {
        dispatch_fused_back_h2<C, DBF, RX>(k, x, w, v, dWf, dX, N, D, stream, axis, use_3d);
    }
    else
    {
        // separate: forward(v, reversed w) -> dX  +  register-tiled split-K dW
        half *wrev = nullptr;
        cudaMallocAsync(&wrev, (size_t)k * C * sizeof(half), stream);
        const int nthr = 256, nblk = (k * C + nthr - 1) / nthr;
        dw1d_reverse_w_h2<<<nblk, nthr, 0, stream>>>(w, wrev, k, C);
        dispatch_smem_pipe_h2_cd<C, D, RX>(k, v, wrev, dX, N, stream, axis, use_3d); // dX = forward conv of v w/ reversed w
        dispatch_dW_h2_r<C, DBF, RX, KC>(k, x, v, dWf, N, D, stream, axis, use_3d);
        cudaFreeAsync(wrev, stream);
    }

    const long long n = (long long)k * C;
    const int nthr2 = 256, nblk2 = (int)((n + nthr2 - 1) / nthr2);
    dw1d_cast_f32_to_h<<<nblk2, nthr2, 0, stream>>>(dWf, dW, n);
    cudaFreeAsync(dWf, stream);
}

// ---- parallel-build slices + routers (mirror the f32 backward side) ---------
// The fully-unrolled h2 backward template tree is ~1000 kernels/op and nvcc compiles a TU
// single-threaded, so each slice_back_{h2,dW_h2}_*.cu instantiates one K bucket in its own
// TU (ninja builds them across cores). The routers pick the TU whose range contains the
// runtime k; buckets match the f32 backward slices (3-63, 65-91, 93-113, 115-127).
void dw1d_fused_back_h2_slice0(int c, int d, int k, const half *x, const half *w, const half *v, float *dW, half *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_fused_back_h2_slice1(int c, int d, int k, const half *x, const half *w, const half *v, float *dW, half *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_fused_back_h2_slice2(int c, int d, int k, const half *x, const half *w, const half *v, float *dW, half *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_fused_back_h2_slice3(int c, int d, int k, const half *x, const half *w, const half *v, float *dW, half *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);

void dw1d_dW_h2_r_slice0(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_dW_h2_r_slice1(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_dW_h2_r_slice2(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);
void dw1d_dW_h2_r_slice3(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d = false);

static inline void dispatch_fused_back_h2_mt(int c, int d, int k, const half *x, const half *w, const half *v,
                                             float *dW, half *dX, int N, cudaStream_t stream = 0,
                                             Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if (k <= 63)
        dw1d_fused_back_h2_slice0(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    else if (k <= 91)
        dw1d_fused_back_h2_slice1(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    else if (k <= 113)
        dw1d_fused_back_h2_slice2(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
    else
        dw1d_fused_back_h2_slice3(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
}

static inline void dispatch_dW_h2_r_mt(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream = 0,
                                       Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if (k <= 63)
        dw1d_dW_h2_r_slice0(c, d, k, x, v, dW, N, stream, axis, use_3d);
    else if (k <= 91)
        dw1d_dW_h2_r_slice1(c, d, k, x, v, dW, N, stream, axis, use_3d);
    else if (k <= 113)
        dw1d_dW_h2_r_slice2(c, d, k, x, v, dW, N, stream, axis, use_3d);
    else
        dw1d_dW_h2_r_slice3(c, d, k, x, v, dW, N, stream, axis, use_3d);
}

// Core runtime-shape h2 backward: writes the fp16 dX and ACCUMULATES the split-K dW partials into
// the caller-owned fp32 accumulator dWf (via atomicAdd; the caller must zero it first). Does NOT
// allocate/zero/cast dWf. Envelope by K (fused dX+dW for small K, else separate), as f32. Shared by
// the standalone wrapper dispatch_back_h2_mt (which owns dWf and casts it to fp16 dW) and the fused
// W->H backward (which owns per-tap-set fp32 accumulators across slabs and casts once at the end).
static inline void dispatch_back_h2_accum(int c, int d, int k, const half *x, const half *w,
                                          half *dX, float *dWf, const half *v, int N, cudaStream_t stream = 0,
                                          Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    if (k <= DW1D_BACK_H2_FUSED_KHI)
    {
        dispatch_fused_back_h2_mt(c, d, k, x, w, v, dWf, dX, N, stream, axis, use_3d);
    }
    else
    {
        // separate: forward(v, reversed w) -> dX  +  register-tiled split-K dW
        half *wrev = nullptr;
        cudaMallocAsync(&wrev, (size_t)k * c * sizeof(half), stream);
        const int nthr = 256, nblk = (k * c + nthr - 1) / nthr;
        dw1d_reverse_w_h2<<<nblk, nthr, 0, stream>>>(w, wrev, k, c);
        dispatch_smem_pipe_h2_mt(c, d, k, v, wrev, dX, N, stream, axis, use_3d); // dX = forward conv of v w/ reversed w
        dispatch_dW_h2_r_mt(c, d, k, x, v, dWf, N, stream, axis, use_3d);
        cudaFreeAsync(wrev, stream);
    }
}

// Runtime-shape combined h2 backward (mirrors dispatch_back_f32): BOTH grads (half dX, half
// dW) from half x, w and upstream grad v, taking only the runtime shape (c,d,k). Uses the
// slice routers above so the template tree is split across TUs. The dW split-K reduction runs
// into an fp32 scratch that is down-converted to fp16 at the end. Envelope by K, as f32.
static inline void dispatch_back_h2_mt(int c, int d, int k, const half *x, const half *w,
                                       half *dX, half *dW, const half *v, int N, cudaStream_t stream = 0,
                                       Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    float *dWf = nullptr; // fp32 scratch for the split-K reduction
    cudaMallocAsync(&dWf, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)k * c * sizeof(float), stream);

    dispatch_back_h2_accum(c, d, k, x, w, dX, dWf, v, N, stream, axis, use_3d);

    const long long n = (long long)k * c;
    const int nthr2 = 256, nblk2 = (int)((n + nthr2 - 1) / nthr2);
    dw1d_cast_f32_to_h<<<nblk2, nthr2, 0, stream>>>(dWf, dW, n);
    cudaFreeAsync(dWf, stream);
}
