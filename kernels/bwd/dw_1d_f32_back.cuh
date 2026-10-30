#pragma once

#include "../common.cuh"

// Adaptive KC rule for dw1d_dW_f32_r, re-measured on A100/sm_80 (the sm_89-era rule was
// "KC16, dropping to KC8 only past K=121", driven by a ~100KB/SM smem cliff). On sm_80
// the x-window staging cost scales with the per-block span DB = DBF*RX: at DBF>=16
// (Dout >= 128 @ RX=8) the smaller KC=8 chunk wins at EVERY K (N64 256x256: +8..17% vs
// KC16 across K=31..127); small DBF (Dout < 128) keeps KC16 (deep-batch N256 64x64:
// KC16 ties/beats KC8 up to K=127). Keyed off DBF, which is a template param here.
#ifndef DW1D_DW_F32_KC_BIGDBF
#define DW1D_DW_F32_KC_BIGDBF 8
#endif
#ifndef DW1D_DW_F32_KC_SMALLDBF
#define DW1D_DW_F32_KC_SMALLDBF 16
#endif

// ---- A) fused dX + dW -------------------------------------------------------
// Every (opos,kx) pair maps to exactly ONE ipos=opos*S+kx-r, so this kernel tiles by ipos
// (D-space, like dX) and stages only a v WINDOW (no x-halo at all: x is read once per owned
// ipos as a plain register xq[rx]). For each valid tap it does dX += v*w AND dW[kx] += v*x --
// at S=1 (hardcoded here via the dispatcher below; the kernel stays generic over S), JMAX=K,
// rq=0 always, so the kx=j loop below is equivalent to the old halo-windowed v/x decomposition
// (same per-block dW atomic batching), just addressed through a single v-window instead of two
// halo windows.
//

// `spatial` is the x/dX extents in memory order; v lives in the Dout-space of `axis`.
// Guarded by DW1D_DTYPES_F32 (the DW1D_DTYPES build filter): the f32 slice routers this
// entry calls are generated only in f32-including builds; the extension TU registers the
// f32 ops under the same guard.
#if DW1D_DTYPES_F32
static inline void dispatch_back_f32(int c, const int *spatial, int rank, int k, const float *x,
                                     const float *w, float *dX, float *dW, const float *v, int N,
                                     cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W,
                                     bool zero = true, int s = 1,
                                     Dw1dActivation activation = Dw1dActivation::None, const float *preactivation = nullptr,
                                     float *dbias = nullptr)
{
    if (zero)
    {
        cudaMemsetAsync(dW, 0, (size_t)k * c * sizeof(float), stream);
        if (dbias)
            cudaMemsetAsync(dbias, 0, (size_t)c * sizeof(float), stream);
    }

    if (k <= DW1D_BACK_FUSED_KHI)
    {
        dispatch_fused_back_f32_mt(c, spatial, rank, k, x, w, v, dW, dX, N, stream, axis, s, activation, preactivation, dbias);
    }
    else
    {
        dispatch_dX_f32_mt(c, spatial, rank, k, w, v, dX, N, stream, axis, s, activation, preactivation);
        dispatch_dW_f32_r_mt(c, spatial, rank, k, x, v, dW, N, stream, axis, s, activation, preactivation, dbias);
    }
}
#endif // DW1D_DTYPES_F32

// ---- B3) register-tiled dW: the L1/smem pipe (not occupancy) caps (B). ncu @K=95: 248M
// shared LOADS dominate 45M shared ATOMICS -> the x-window re-reads (K*RX per thread) are the wall.
// Here each thread loads the x sub-window for a kx-chunk into REGISTERS once (RX+KC-1 values) and
// reuses it across the chunk's KC taps: shared loads drop from K*RX to (K/KC)*(RX+KC-1) (~3x @KC=8).
// The rolling [KC][CB] dwp keeps smem small (2 blocks/SM up to K=127). The register window is
// clamped to SW-1 so the trailing partial chunk never reads OOB (those lanes feed kx>=K, unused).
template <int K, int RX, int CB, int DBT, int KC, int S, bool TrivialT, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_dW_f32_r(const float *__restrict__ x, const float *__restrict__ v,
                              float *__restrict__ dW, int C, int D, int Dout, int Targ,
                              const float *__restrict__ preactivation = nullptr, float *__restrict__ dbias = nullptr)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int XRLEN = (RX - 1) * S + KC; // union of x taps needed for one thread's KC-chunk
    extern __shared__ float smd[];
    float (*xw)[CB] = reinterpret_cast<float (*)[CB]>(smd);                   // [SW][CB]
    float (*vc)[CB] = reinterpret_cast<float (*)[CB]>(smd + SW * CB);         // [DB][CB]
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB); // [KC][CB]
    float *biasPartials = smd + (SW + DB + KC) * CB;

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = dw1d_padding_left(K, Causal);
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
        vc[s][ch] = (gcol < Dout)
                        ? dw1d_load_grad<Activation>(v, preactivation, ((leadingIdx * Dout + gcol) * T + trailingIdx) * C + c)
                        : 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = vc[oc0 + rx][ch];

    if (dbias)
    {
        float partial = 0.f;
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            partial += vreg[rx];
        biasPartials[tx * CB + ch] = partial;
    }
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
    if (dbias && tx == 0)
    {
        float partial = 0.f;
#pragma unroll
        for (int tile = 0; tile < DBT; ++tile)
            partial += biasPartials[tile * CB + ch];
        atomicAdd(&dbias[c], partial);
    }
}

template <int C, int DBF, int S, int KC = 16, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dW_f32_r(int k, const float *x, const float *v, float *dW, Dw1dExtents e,
                              cudaStream_t stream = 0, const float *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = (DB - 1) * S + K;
            constexpr int KCcap = (KC < K ? KC : K); // never exceed K or the requested cap
            constexpr int KCbig = (DW1D_DW_F32_KC_BIGDBF < KCcap ? DW1D_DW_F32_KC_BIGDBF : KCcap);
            constexpr int KCc = (DBF >= 16) ? KCbig : (DW1D_DW_F32_KC_SMALLDBF < KCcap ? DW1D_DW_F32_KC_SMALLDBF : KCcap); // see the rule above the fused section
            const int D = e.dwork, Dout = e.dout;
            dim3 b(CBF, DBF);
            // blockIdx.y indexes Dout-space here (unlike the dX/fused kernels, whose base is an
            // ipos), so size grid.y from Dout -- from D it would launch S x the blocks needed and
            // the surplus still pays the per-chunk global atomicAdd of zeros into dW.
            dim3 g((unsigned)e.lines, (Dout + DB - 1) / DB, C / CBF);
            const size_t smem = (size_t)(SW + DB + KCc + (dbias ? DBF : 0)) * CBF * sizeof(float);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, true, Causal, Activation>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, true, Causal, Activation><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t, preactivation, dbias);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, false, Causal, Activation>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, false, Causal, Activation><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t, preactivation, dbias);
            }
        }
        else
            dispatch_dW_f32_r<C, DBF, S, KC, K + 1, Khi, Causal, Activation>(k, x, v, dW, e, stream, preactivation, dbias);
    }
}

// -- register-tiled split-K dW (the tuned dW half; adaptive KC baked into the K-walk) --
template <int C, int Klo, int Khi, int S, int KC = 16, int DBF = 1, int DBFhi = TX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dW_f32_r_c(int dbf, int k, const float *x, const float *v, float *dW, Dw1dExtents e,
                                cudaStream_t stream = 0, const float *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dW_f32_r<C, DBF, S, KC, Klo, Khi, Causal, Activation>(k, x, v, dW, e, stream, preactivation, dbias);
        else
            dispatch_dW_f32_r_c<C, Klo, Khi, S, KC, DBF + 1, DBFhi, Causal, Activation>(dbf, k, x, v, dW, e, stream, preactivation, dbias);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int KC, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dW_f32_r_cwalk(int c, int k, const float *x, const float *v, float *dW,
                                    Dw1dExtents e, cudaStream_t stream, const float *preactivation = nullptr, float *dbias = nullptr)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
        dispatch_dW_f32_r_c<3, Klo, Khi, S, KC, 1, TX, Causal, Activation>(dbf, k, x, v, dW, e, stream, preactivation, dbias);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_dW_f32_r_c<C, Klo, Khi, S, KC, 1, TX, Causal, Activation>(dbf, k, x, v, dW, e, stream, preactivation, dbias);
        }
        else
            dispatch_dW_f32_r_cwalk<Klo, Khi, S, KC, C + DW1D_C_STEP, Chi, Causal, Activation>(c, k, x, v, dW, e, stream, preactivation, dbias);
    }
}

// ---- dX, dedicated gather kernel (replaces the old "forward conv of v with reversed
// weights" trick) ------------------------------------------------------------
// Every (opos,kx) pair maps to exactly ONE ipos=opos*S+kx-r, a function not a relation, so dX
// can be gathered directly from a v window without ever touching x or a reversed-weight copy
// of w. At S=1 (hardcoded by the dispatcher below; the kernel stays generic over S) this
// collapses to the textbook sum_kx v[ipos-kx+r]*w[kx], addressed through the v window below.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_dX_f32(const float *__restrict__ w, const float *__restrict__ v,
                            float *__restrict__ dX, int C, int D, int Dout, int Targ,
                            const float *__restrict__ preactivation = nullptr)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;           // max taps contributing to any single ipos
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX; // safe (over-)estimate of the v window width
    static_assert((long long)VW * CB * (long long)sizeof(float) <= 48LL * 1024LL,
                  "dw1d_dX_f32: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or switch to dynamic smem opt-in");
    __shared__ float sv[VW][CB];

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = dw1d_padding_left(K, Causal);
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB; // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    // Anchor derived so every ipos in [base, base+DB) needs only opos in [oposLo, oposLo+VW)
    // (proven via floor((a+b)/S)-floor(a/S) <= ceil(b/S)).
    const int oposLo = (base + r) / S - (JMAX - 1);
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout)
                        ? dw1d_load_grad<Activation>(v, preactivation, ((leadingIdx * Dout + opos) * T + trailingIdx) * C + c)
                        : 0.f;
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
            // shared across RX (matches the old reversed-weight forward-reuse instruction count).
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

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dX_f32(int k, const float *w, const float *v, float *dX, Dw1dExtents e,
                            cudaStream_t stream = 0, const float *preactivation = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            const int D = e.dwork, Dout = e.dout;
            dim3 b(CBF, DBF);
            dim3 g((unsigned)e.lines, (D + DB - 1) / DB, C / CBF);
            if (e.t == 1)
                dw1d_dX_f32<K, RX, CBF, DBF, S, true, Causal, Activation><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t, preactivation);
            else
                dw1d_dX_f32<K, RX, CBF, DBF, S, false, Causal, Activation><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t, preactivation);
        }
        else
            dispatch_dX_f32<C, DBF, S, K + 1, Khi, Causal, Activation>(k, w, v, dX, e, stream, preactivation);
    }
}

template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dX_f32_c(int dbf, int k, const float *w, const float *v, float *dX, Dw1dExtents e,
                              cudaStream_t stream = 0, const float *preactivation = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dX_f32<C, DBF, S, Klo, Khi, Causal, Activation>(k, w, v, dX, e, stream, preactivation);
        else
            dispatch_dX_f32_c<C, Klo, Khi, S, DBF + 1, DBFhi, Causal, Activation>(dbf, k, w, v, dX, e, stream, preactivation);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dX_f32_cwalk(int c, int k, const float *w, const float *v, float *dX,
                                  Dw1dExtents e, cudaStream_t stream, const float *preactivation = nullptr)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
        dispatch_dX_f32_c<3, Klo, Khi, S, 1, TX, Causal, Activation>(dbf, k, w, v, dX, e, stream, preactivation);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            // dw1d_dX_f32 tiles blockIdx.y over the D (ipos) space, not Dout -- size DBF off
            // e.dwork so DB isn't ~S x too small under stride (was e.dout, inflating grid.y).
            // A100 policy: cap DBF at 8 for K <= DW1D_BACK_DBF8_KMAX (dw1d_back_dbf_for).
            const int dbf = dw1d_back_dbf_for(e.dwork, dw1d_rx_for_s(S), k);
            dispatch_dX_f32_c<C, Klo, Khi, S, 1, TX, Causal, Activation>(dbf, k, w, v, dX, e, stream, preactivation);
        }
        else
            dispatch_dX_f32_cwalk<Klo, Khi, S, C + DW1D_C_STEP, Chi, Causal, Activation>(c, k, w, v, dX, e, stream, preactivation);
    }
}
