#pragma once

// Strided backward: separate path (register-tiled dW + a dedicated dX gather kernel) plus a
// fused dX+dW kernel. f32 only. S restricted to {1,2,3,4}, K selected by explicit spot-values
// in the harness (no runtime K-walk / slice-file tree yet -- this is a first validation pass,
// see documentation/dw_1d_back.md conventions this mirrors and /memories/session/plan.md).
//
// Math (r = K/2, Dout = dw1d_stride_dout(D,S), opos in [0,Dout) is the strided-output index):
//   dW[kx,c] = sum_{n,row,opos} v[opos,c] * x[opos*S+kx-r,c]
//   dX[ipos,c] = sum_{opos,kx : opos*S+kx-r=ipos} v[opos,c] * w[kx,c]
//
// dW is a MECHANICAL combination of two already-proven patterns: dw1d_dW_f32_r's
// register-tiled reduction (dw_1d_back.cuh) + the forward strided kernel's input-tap
// addressing (dw_1d_stride.cuh: SW=(DB-1)*S+K, base[rx]=(o0+rx)*S). v lives in Dout-space
// (like "out" in the forward kernel) so it loads as a plain contiguous window, no *S.
//
// dX is a NEW kernel: for S>1 it is NOT reusable via "forward conv of v with reversed
// weights" (that trick only holds at S=1). Substituting kx=rq+j*S (rq=(ipos+r)%S,
// j=0..JMAX-1, JMAX=ceil(K/S)) shows only kx with kx===(ipos+r) (mod S) contribute, and the
// corresponding opos is opos0-j (opos0=(ipos+r)/S, integer div) -- i.e. per ipos it's a
// JMAX-tap dot product against a CONTIGUOUS, DECREASING window of v and a STRIDED (step S)
// walk through w. At S=1, rq=0 always and this collapses exactly to the original
// sum_kx v[ipos-kx+r]*w[kx] (same smem window width DB+K-1, same tiling as the existing dX) --
// confirmed by construction, not just at the formula level (see the S==1 branch in the
// kernel below, which mirrors that exact loop shape so S=1 performance matches baseline).

#include "dw_1d_back.cuh"   // CT, RXV, dw1d_cbf/cbh/dbf, Dw1dAxis, dw1d_dW_f32_r (baseline reference)
#include "dw_1d_stride.cuh" // dw1d_stride_dout, dw1d_stride_rxf

// ---- dW, register-tiled, strided ---------------------------------------------------------
// Block owns CB channels x DB=DBT*RX opos positions (Dout-space, like the forward kernel's
// output tile). x is staged into a halo window (input-space, SW=(DB-1)*S+K, same formula as
// dw1d_f32_strided) and register-tiled per KC-chunk exactly as dw1d_dW_f32_r does, except the
// per-thread x sub-window spans XRLEN=(RX-1)*S+KC positions (not RX+KC-1): consecutive rx are
// S apart in x-space now, so the union of taps needed across RX outputs x KC taps is wider by
// a factor of S. xr[rx*S+j] is the tap for output rx, chunk-relative index j (verified: equals
// xw[(o0+rx)*S+kx] for kx=kc0+j, the exact address the unstrided kernel would use at S=1).
template <int K, int RX, int CB, int DBT, int KC, int S, Dw1dAxis Axis>
__global__ void dw1d_dW_f32_r_strided(const float *__restrict__ x, const float *__restrict__ v,
                                      float *__restrict__ dW, int C, int D, int Dout)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int XRLEN = (RX - 1) * S + KC; // union of x taps needed for one thread's KC-chunk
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
        T = (long long)D * D;
    const int r = K / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB; // first opos (Dout-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = base * S + s - r; // input (D-space) position
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x[((leadingIdx * D + gcol) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = base + s; // output (Dout-space) position -- v lives in Dout-space, no *S
        vc[s][ch] = (gcol < Dout) ? v[((leadingIdx * Dout + gcol) * T + trailingIdx) * C + c] : 0.f;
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
        float xr[XRLEN];
#pragma unroll
        for (int t = 0; t < XRLEN; ++t)
        {
            const int idx = oc0 * S + kc0 + t;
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
                    p = fmaf(vreg[rx], xr[rx * S + j], p);
                atomicAdd(&dwp[j][ch], p);
            }
        }
        __syncthreads();
        for (int s = tx; s < KC && kc0 + s < K; s += blockDim.y)
        {
            atomicAdd(&dW[(long long)(kc0 + s) * C + c], dwp[s][ch]);
            dwp[s][ch] = 0.f; // re-zero for the next chunk
        }
        __syncthreads();
    }
}

// ---- dX, strided gather (see header comment for the derivation) -----------------------
template <int K, int RX, int CB, int DBT, int S, Dw1dAxis Axis>
__global__ void dw1d_dX_f32_strided(const float *__restrict__ w, const float *__restrict__ v,
                                    float *__restrict__ dX, int C, int D, int Dout)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;           // max taps contributing to any single ipos
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX; // safe (over-)estimate of the v window width
    static_assert((long long)VW * CB * (long long)sizeof(float) <= 48LL * 1024LL,
                  "dw1d_dX_f32_strided: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or switch to dynamic smem opt-in");
    __shared__ float sv[VW][CB];

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = (long long)D * D;
    const int r = K / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB; // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    // Anchor derived so every ipos in [base, base+DB) needs only opos in [oposLo, oposLo+VW)
    // (proven via floor((a+b)/S)-floor(a/S) <= ceil(b/S); see /memories/session/plan.md).
    const int oposLo = (base + r) / S - (JMAX - 1);
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v[((leadingIdx * Dout + opos) * T + trailingIdx) * C + c] : 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float acc[RX];
#pragma unroll
    for (int i = 0; i < RX; ++i)
        acc[i] = 0.f;

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            // rq=(ipos+r)%1=0 always -> kx=j is the SAME for every rx, so the weight load is
            // shared across RX (matches the unstrided dX kernel's loop shape/instruction count).
            const int kx = j;
            const float wv = w[(long long)kx * C + c];
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                acc[rx] = fmaf(sv[opos - oposLo][ch], wv, acc[rx]);
            }
        }
        else
        {
            // S>1: rq depends on ipos mod S, so different rx genuinely need different taps --
            // no cross-rx weight sharing is possible here (unlike the S==1 case above).
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                const int rq = (ipos + r) % S;
                const int kx = rq + j * S;
                if (kx < K)
                {
                    const int opos0 = (ipos + r) / S;
                    acc[rx] = fmaf(sv[opos0 - j - oposLo][ch], w[(long long)kx * C + c], acc[rx]);
                }
            }
        }
    }

    if (base + DB <= D)
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            dX[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * C + c] = acc[rx];
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int ipos = base + oc0 + rx;
            if (ipos < D)
                dX[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] = acc[rx];
        }
    }
}

// ---- fused dX + dW, strided --------------------------------------------------------------
// Unlike the unstrided fused kernel (v-centered / x-windowed), dW's natural tile (opos/Dout)
// and dX's (ipos/D) don't coincide once S>1, so that decomposition doesn't carry over. Instead:
// every (opos,kx) pair maps to exactly ONE ipos=opos*S+kx-r (a function, not a relation), which
// is the SAME (rq,opos0,j) enumeration dw1d_dX_f32_strided already walks. So this kernel tiles
// by ipos exactly like dw1d_dX_f32_strided (same v-window smem, same oposLo/VW anchor -- proof
// in /memories/session/plan.md) and, for each valid tap, ALSO does dW[kx] += v[opos]*x[ipos] --
// x[ipos] is read ONCE per owned position (a plain register, no halo/window needed at all).
// Net: no x-halo -> smaller smem than the unstrided fused kernel; S==1 batches the dW atomic
// per kx (rq=0 makes kx shared across all RX, mirroring the unstrided fused kernel's own
// per-kx accumulate-then-atomicAdd); S>1 has no such sharing, so it's one atomicAdd per tap.
template <int K, int RX, int CB, int DBT, int S, Dw1dAxis Axis>
__global__ void dw1d_fused_back_f32_strided(const float *__restrict__ x, const float *__restrict__ w,
                                            const float *__restrict__ v, float *__restrict__ dW,
                                            float *__restrict__ dX, int C, int D, int Dout)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    float (*sv)[CB] = reinterpret_cast<float (*)[CB]>(smf);            // [VW][CB] v window (dX AND dW)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB] partial dW

    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = (long long)D * D;
    const int r = K / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB; // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32_strided for the bounds proof
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v[((leadingIdx * Dout + opos) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f;
    __syncthreads();

    const int oc0 = tx * RX;
    float acc[RX]; // dX accumulators (output-stationary, as dw1d_dX_f32_strided)
    float xq[RX];  // x centered at this thread's own ipos -- no halo needed (see header comment)
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = 0.f;
        const int ipos = base + oc0 + rx;
        xq[rx] = (ipos < D) ? x[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] : 0.f;
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            const int kx = j;
            const float wv = w[(long long)kx * C + c];
            float dwsum = 0.f; // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float vv = sv[opos - oposLo][ch];
                acc[rx] = fmaf(vv, wv, acc[rx]);
                dwsum = fmaf(vv, xq[rx], dwsum);
            }
            atomicAdd(&dwp[kx][ch], dwsum);
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                const int rq = (ipos + r) % S;
                const int kx = rq + j * S;
                if (kx < K)
                {
                    const int opos0 = (ipos + r) / S;
                    const float vv = sv[opos0 - j - oposLo][ch];
                    acc[rx] = fmaf(vv, w[(long long)kx * C + c], acc[rx]);
                    atomicAdd(&dwp[kx][ch], vv * xq[rx]); // no cross-rx kx sharing possible here
                }
            }
        }
    }

    if (base + DB <= D)
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            dX[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * C + c] = acc[rx];
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int ipos = base + oc0 + rx;
            if (ipos < D)
                dX[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] = acc[rx];
        }
    }
    __syncthreads(); // all threads' dwp atomicAdds above must land before the flush reads them
    for (int s = tx; s < K; s += blockDim.y)
        atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
}

// ---- launch helpers: single (K,S), no runtime Klo..Khi walk / no slice files yet ------------
// Dout is derived internally from <D,S> (dw1d_stride_dout is a pure function of D,S, not K) so
// callers never pass a separately-computed Dout that could drift out of sync.

template <int C, int D, int S, int K, int KC = 16>
static void launch_dW_f32_r_strided(const float *x, const float *v, float *dW, int N,
                                    cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    constexpr int Dout = dw1d_stride_dout(D, S);
    constexpr int RX = dw1d_stride_rxf(Dout); // occupancy-aware RX recommendation (dw_1d_stride.cuh)
    constexpr int CBF = dw1d_cbf(C);
    constexpr int DBF = dw1d_dbf(Dout, RX);
    constexpr int DB = DBF * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int KCcap = (KC < K ? KC : K);
    constexpr int KCc = (K > 121 && KCcap > 8) ? 8 : KCcap; // large K: KC=8 keeps 2 blocks/SM
    const int NLines = use_3d ? N * D * D : N * D;
    dim3 b(CBF, DBF);
    dim3 g(NLines, (Dout + DB - 1) / DB, C / CBF);
    const size_t smem = (size_t)(SW + DB + KCc) * CBF * sizeof(float);
    if (axis == Dw1dAxis::W)
    {
        cudaFuncSetAttribute(dw1d_dW_f32_r_strided<K, RX, CBF, DBF, KCc, S, Dw1dAxis::W>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_dW_f32_r_strided<K, RX, CBF, DBF, KCc, S, Dw1dAxis::W><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout);
    }
    else if (axis == Dw1dAxis::H)
    {
        cudaFuncSetAttribute(dw1d_dW_f32_r_strided<K, RX, CBF, DBF, KCc, S, Dw1dAxis::H>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_dW_f32_r_strided<K, RX, CBF, DBF, KCc, S, Dw1dAxis::H><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout);
    }
    else
    {
        cudaFuncSetAttribute(dw1d_dW_f32_r_strided<K, RX, CBF, DBF, KCc, S, Dw1dAxis::Z>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_dW_f32_r_strided<K, RX, CBF, DBF, KCc, S, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout);
    }
}

template <int C, int D, int S, int K>
static void launch_dX_f32_strided(const float *w, const float *v, float *dX, int N,
                                  cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    constexpr int Dout = dw1d_stride_dout(D, S);
    constexpr int RX = RXV; // dX tiles over D (unaffected by S), so keep the standard RX
    constexpr int CBF = dw1d_cbf(C);
    constexpr int DBF = dw1d_dbf(D, RX);
    constexpr int DB = DBF * RX;
    const int NLines = use_3d ? N * D * D : N * D;
    dim3 b(CBF, DBF);
    dim3 g(NLines, (D + DB - 1) / DB, C / CBF);
    if (axis == Dw1dAxis::W)
        dw1d_dX_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::W><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout);
    else if (axis == Dw1dAxis::H)
        dw1d_dX_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::H><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout);
    else
        dw1d_dX_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::Z><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout);
}

template <int C, int D, int S, int K>
static void launch_fused_back_f32_strided(const float *x, const float *w, const float *v,
                                          float *dW, float *dX, int N, cudaStream_t stream = 0,
                                          Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    constexpr int Dout = dw1d_stride_dout(D, S);
    constexpr int RX = RXV; // tiles by ipos (D-space), same as launch_dX_f32_strided
    constexpr int CBF = dw1d_cbf(C);
    constexpr int DBF = dw1d_dbf(D, RX);
    constexpr int DB = DBF * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    const int NLines = use_3d ? N * D * D : N * D;
    dim3 b(CBF, DBF);
    dim3 g(NLines, (D + DB - 1) / DB, C / CBF);
    const size_t smem = (size_t)(VW + K) * CBF * sizeof(float);
    if (axis == Dw1dAxis::W)
    {
        cudaFuncSetAttribute(dw1d_fused_back_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::W>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::W><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout);
    }
    else if (axis == Dw1dAxis::H)
    {
        cudaFuncSetAttribute(dw1d_fused_back_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::H>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::H><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout);
    }
    else
    {
        cudaFuncSetAttribute(dw1d_fused_back_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::Z>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_f32_strided<K, RX, CBF, DBF, S, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout);
    }
}

// ============================================================================
// FP16 (half2) backward -- strided, separate path. Mirrors the f32 section above (SW/XRLEN/
// VW/oposLo/JMAX formulas identical) combined with the h2 conventions from dw_1d_back.cuh
// (half2 I/O, float2 accumulate, SoA dwx/dwy partial planes to avoid the float2-partial bank
// conflict, __launch_bounds__ for 2-block occupancy on the register-tiled dW kernel). dW
// reduces into an fp32 scratch dW[K][C] (as dw_1d_back.cuh's h2 dW kernels do), NOT half --
// callers down-convert at the end (dw1d_cast_f32_to_h, already in dw_1d_back.cuh).
// ============================================================================

// ---- dW, register-tiled, strided, h2 ------------------------------------------------------
template <int K, int RX, int CB, int DBT, int KC, int S, Dw1dAxis Axis>
__launch_bounds__(CB *DBT, 2) // guarantee >=2 blocks/SM, as dw1d_dW_h2_r
    __global__ void dw1d_dW_h2_r_strided(const half *__restrict__ x, const half *__restrict__ v,
                                         float *__restrict__ dW, int C, int D, int Dout)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int XRLEN = (RX - 1) * S + KC; // see dw1d_dW_f32_r_strided for the derivation
    extern __shared__ float smd[];
    half2(*xw)[CB] = reinterpret_cast<half2(*)[CB]>(smd);            // [SW][CB]
    half2(*vc2)[CB] = reinterpret_cast<half2(*)[CB]>(smd + SW * CB); // [DB][CB]
    // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an 8-byte stride ->
    // 2-way bank conflicts; separate float planes are bank=ch, conflict-free.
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
    const int base = blockIdx.y * DB; // first opos (Dout-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *v2 = reinterpret_cast<const half2 *>(v);

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = base * S + s - r; // input (D-space) position
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = base + s; // output (Dout-space) position -- v lives in Dout-space, no *S
        vc2[s][ch] = (gcol < Dout) ? v2[((leadingIdx * Dout + gcol) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = __half22float2(vc2[oc0 + rx][ch]);

    for (int s = tx; s < KC; s += blockDim.y)
    {
        dwx[s][ch] = 0.f;
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    for (int kc0 = 0; kc0 < K; kc0 += KC)
    {
        float2 xr[XRLEN];
#pragma unroll
        for (int t = 0; t < XRLEN; ++t)
        {
            const int idx = oc0 * S + kc0 + t;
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
                    p.x = fmaf(vreg[rx].x, xr[rx * S + j].x, p.x);
                    p.y = fmaf(vreg[rx].y, xr[rx * S + j].y, p.y);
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

// ---- dX, strided gather, h2 (see dw1d_dX_f32_strided for the derivation) ------------------
template <int K, int RX, int CB, int DBT, int S, Dw1dAxis Axis>
__global__ void dw1d_dX_h2_strided(const half *__restrict__ w, const half *__restrict__ v,
                                   half *__restrict__ dX, int C, int D, int Dout)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    static_assert((long long)VW * CB * (long long)sizeof(half2) <= 48LL * 1024LL,
                  "dw1d_dX_h2_strided: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or switch to dynamic smem opt-in");
    __shared__ half2 sv[VW][CB];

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
    const int base = blockIdx.y * DB; // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    const half2 *v2 = reinterpret_cast<const half2 *>(v);
    half2 *dX2 = reinterpret_cast<half2 *>(dX);

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32_strided for the bounds proof
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v2[((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 acc[RX];
#pragma unroll
    for (int i = 0; i < RX; ++i)
        acc[i] = make_float2(0.f, 0.f);

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            const int kx = j;
            const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float2 vv = __half22float2(sv[opos - oposLo][ch]);
                acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
            }
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                const int rq = (ipos + r) % S;
                const int kx = rq + j * S;
                if (kx < K)
                {
                    const int opos0 = (ipos + r) / S;
                    const float2 vv = __half22float2(sv[opos0 - j - oposLo][ch]);
                    const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
                    acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                    acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                }
            }
        }
    }

    if (base + DB <= D)
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int ipos = base + oc0 + rx;
            if (ipos < D)
                dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
        }
    }
}

// ---- fused dX + dW, strided, h2 (see dw1d_fused_back_f32_strided for the derivation) ------
// Same v-window-only decomposition (no x-halo) as the f32 fused kernel, h2 I/O + float2 accum +
// SoA dwx/dwy planes as the rest of this file's h2 section.
template <int K, int RX, int CB, int DBT, int S, Dw1dAxis Axis>
__global__ void dw1d_fused_back_h2_strided(const half *__restrict__ x, const half *__restrict__ w,
                                           const half *__restrict__ v, float *__restrict__ dW,
                                           half *__restrict__ dX, int C, int D, int Dout)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    half2(*sv)[CB] = reinterpret_cast<half2(*)[CB]>(smf);                       // [VW][CB] v window (dX AND dW)
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB);          // [K][CB]
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]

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
    const int base = blockIdx.y * DB; // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    const half2 *v2 = reinterpret_cast<const half2 *>(v);
    half2 *dX2 = reinterpret_cast<half2 *>(dX);

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32_strided for the bounds proof
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v2[((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c] : __float2half2_rn(0.f);
    }
    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f;
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 acc[RX]; // dX accumulators (output-stationary, as dw1d_dX_h2_strided)
    float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed (see f32 header comment)
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = make_float2(0.f, 0.f);
        const int ipos = base + oc0 + rx;
        xq[rx] = (ipos < D) ? __half22float2(x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c]) : make_float2(0.f, 0.f);
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            const int kx = j;
            const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
            float2 dwsum = make_float2(0.f, 0.f); // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float2 vv = __half22float2(sv[opos - oposLo][ch]);
                acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                dwsum.x = fmaf(vv.x, xq[rx].x, dwsum.x);
                dwsum.y = fmaf(vv.y, xq[rx].y, dwsum.y);
            }
            atomicAdd(&dwx[kx][ch], dwsum.x);
            atomicAdd(&dwy[kx][ch], dwsum.y);
        }
        else
        {
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int ipos = base + oc0 + rx;
                const int rq = (ipos + r) % S;
                const int kx = rq + j * S;
                if (kx < K)
                {
                    const int opos0 = (ipos + r) / S;
                    const float2 vv = __half22float2(sv[opos0 - j - oposLo][ch]);
                    const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
                    acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                    acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                    atomicAdd(&dwx[kx][ch], vv.x * xq[rx].x); // no cross-rx kx sharing possible here
                    atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
                }
            }
        }
    }

    if (base + DB <= D)
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int ipos = base + oc0 + rx;
            if (ipos < D)
                dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
        }
    }
    __syncthreads(); // all threads' dwx/dwy atomicAdds above must land before the flush reads them
    for (int s = tx; s < K; s += blockDim.y)
    {
        atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]);
        atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
    }
}

// ---- launch helpers: single (K,S), h2, no runtime Klo..Khi walk / no slice files yet ------

template <int C, int D, int S, int K, int KC = 16>
static void launch_dW_h2_r_strided(const half *x, const half *v, float *dW, int N,
                                   cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    constexpr int Dout = dw1d_stride_dout(D, S);
    constexpr int RX = dw1d_stride_rxf(Dout);
    constexpr int CBH = dw1d_cbh(C);
    constexpr int DBF = dw1d_dbf(Dout, RX);
    constexpr int DB = DBF * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int KCcap = (KC < K ? KC : K);
    constexpr int KCc = (K > 121 && KCcap > 8) ? 8 : KCcap; // large K: KC=8 keeps 2 blocks/SM
    const int NLines = use_3d ? N * D * D : N * D;
    dim3 b(CBH, DBF);
    dim3 g(NLines, (Dout + DB - 1) / DB, (C / 2) / CBH);
    const size_t smem = (size_t)((SW + DB) * CBH) * sizeof(half2) + (size_t)(KCc * CBH) * sizeof(float2);
    if (axis == Dw1dAxis::W)
    {
        cudaFuncSetAttribute(dw1d_dW_h2_r_strided<K, RX, CBH, DBF, KCc, S, Dw1dAxis::W>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_dW_h2_r_strided<K, RX, CBH, DBF, KCc, S, Dw1dAxis::W><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout);
    }
    else if (axis == Dw1dAxis::H)
    {
        cudaFuncSetAttribute(dw1d_dW_h2_r_strided<K, RX, CBH, DBF, KCc, S, Dw1dAxis::H>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_dW_h2_r_strided<K, RX, CBH, DBF, KCc, S, Dw1dAxis::H><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout);
    }
    else
    {
        cudaFuncSetAttribute(dw1d_dW_h2_r_strided<K, RX, CBH, DBF, KCc, S, Dw1dAxis::Z>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_dW_h2_r_strided<K, RX, CBH, DBF, KCc, S, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout);
    }
}

template <int C, int D, int S, int K>
static void launch_dX_h2_strided(const half *w, const half *v, half *dX, int N,
                                 cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    constexpr int Dout = dw1d_stride_dout(D, S);
    constexpr int RX = RXV; // dX tiles over D (unaffected by S), so keep the standard RX
    constexpr int CBH = dw1d_cbh(C);
    constexpr int DBF = dw1d_dbf(D, RX);
    constexpr int DB = DBF * RX;
    const int NLines = use_3d ? N * D * D : N * D;
    dim3 b(CBH, DBF);
    dim3 g(NLines, (D + DB - 1) / DB, (C / 2) / CBH);
    if (axis == Dw1dAxis::W)
        dw1d_dX_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::W><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout);
    else if (axis == Dw1dAxis::H)
        dw1d_dX_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::H><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout);
    else
        dw1d_dX_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::Z><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout);
}

template <int C, int D, int S, int K>
static void launch_fused_back_h2_strided(const half *x, const half *w, const half *v,
                                         float *dW, half *dX, int N, cudaStream_t stream = 0,
                                         Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false)
{
    constexpr int Dout = dw1d_stride_dout(D, S);
    constexpr int RX = RXV; // tiles by ipos (D-space), same as launch_dX_h2_strided
    constexpr int CBH = dw1d_cbh(C);
    constexpr int DBF = dw1d_dbf(D, RX);
    constexpr int DB = DBF * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    const int NLines = use_3d ? N * D * D : N * D;
    dim3 b(CBH, DBF);
    dim3 g(NLines, (D + DB - 1) / DB, (C / 2) / CBH);
    const size_t smem = (size_t)(VW * CBH) * sizeof(half2) + (size_t)(K * CBH) * sizeof(float2);
    if (axis == Dw1dAxis::W)
    {
        cudaFuncSetAttribute(dw1d_fused_back_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::W>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::W><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout);
    }
    else if (axis == Dw1dAxis::H)
    {
        cudaFuncSetAttribute(dw1d_fused_back_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::H>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::H><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout);
    }
    else
    {
        cudaFuncSetAttribute(dw1d_fused_back_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::Z>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_h2_strided<K, RX, CBH, DBF, S, Dw1dAxis::Z><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout);
    }
}
