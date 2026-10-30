#pragma once

#include "../common.cuh"

// Occupancy-adaptive KC knobs for dw1d_dW_h2_r's dispatcher (see the tuning notes at the
// dispatch site): SMEM_BUDGET is the per-block smem target for a 2-block SM (~ half the
// per-SM carveout minus reserve), KCREG the register-driven 2-block cap for the xr[]
// staging at RX=8. sm_89/L40S (~100KB smem/SM) measured 50176/10; re-measured on
// A100/sm_80 (164KB smem/SM): budget 81920 lets the large-K window + partial fit 2x
// under the carveout (KCc 5 -> 16 at K=127, dW +24%), and KCreg 16 wins at every
// measured K (5.77 -> 5.36 ms @K63; 11.74 -> 9.48 @K127 on N64 256x256). Macro-overridable
// (-D) so other SMs can re-derive them without editing code.
#ifndef DW1D_DW_H2_SMEM_BUDGET
#define DW1D_DW_H2_SMEM_BUDGET 81920
#endif
#ifndef DW1D_DW_H2_KCREG
#define DW1D_DW_H2_KCREG 16
#endif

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

// ---- B3) register-tiled dW (the winner) — h2 I/O, float2 accum -------------
// Same idea as dw1d_dW_f32_r: per kx-chunk, stage the x sub-window into REGISTERS once
// (as float2, converted from the half2 smem) and reuse across the chunk's KC taps, so
// shared LOADS drop from K*RX to (K/KC)*(RX+KC-1). The rolling [KC][CB] SoA partial (see below)
// keeps smem small; v stays register-cached; the window index is clamped to SW-1.
template <int K, int RX, int CB, int DBT, int KC, int S, bool TrivialT, typename E, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
__launch_bounds__(CB *DBT, 2) // guarantee >=2 blocks/SM (cap regs to 65536/(512*2)=64): the staged xr[]
    __global__ void dw1d_dW_h2_r(const E *__restrict__ x, const E *__restrict__ v,
                                 float *__restrict__ dW, int C, int D, int Dout, int Targ,
                                 const E *__restrict__ preactivation = nullptr, float *__restrict__ dbias = nullptr)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    constexpr int DB = DBT * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int XRLEN = (RX - 1) * S + KC; // see dw1d_dW_f32_r for the derivation
    extern __shared__ float smd[];
    P(*xw)
    [CB] = reinterpret_cast<P(*)[CB]>(smd); // [SW][CB]
    P(*vc2)
    [CB] = reinterpret_cast<P(*)[CB]>(smd + SW * CB); // [DB][CB]
    // dW partial as struct-of-arrays (two float planes) rather than float2: the interleaved float2
    // gives every flush read/atomic an 8-byte stride -> banks 2*ch -> 2-way conflicts; separate float
    // planes are bank=ch (conflict-free). Same byte footprint (2*KC*CB float == KC*CB float2).
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB);           // [KC][CB]
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB + KC * CB); // [KC][CB]
    float *biasX = smd + (SW + DB + 2 * KC) * CB;
    float *biasY = biasX + DBT * CB;

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = dw1d_padding_left(K, Causal);
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB; // first opos (Dout-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *v2 = reinterpret_cast<const P *>(v);

    for (int s = tx; s < SW; s += blockDim.y)
    {
        const int gcol = base * S + s - r; // input (D-space) position
        xw[s][ch] = (gcol >= 0 && gcol < D) ? x2[((leadingIdx * D + gcol) * T + trailingIdx) * Ch + c] : Tr::zero();
    }
    for (int s = tx; s < DB; s += blockDim.y)
    {
        const int gcol = base + s; // output (Dout-space) position -- v lives in Dout-space, no *S
        vc2[s][ch] = (gcol < Dout)
                         ? dw1d_load_grad_pair<Activation, E>(v2, preactivation, ((leadingIdx * Dout + gcol) * T + trailingIdx) * Ch + c)
                         : Tr::zero();
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = Tr::to_f2(vc2[oc0 + rx][ch]);

    if (dbias)
    {
        float2 partial = make_float2(0.f, 0.f);
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            partial.x += vreg[rx].x;
            partial.y += vreg[rx].y;
        }
        biasX[tx * CB + ch] = partial.x;
        biasY[tx * CB + ch] = partial.y;
    }
    for (int s = tx; s < KC; s += blockDim.y)
    {
        dwx[s][ch] = 0.f; // zeroed once; each chunk re-zeros its slots during the flush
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
            xr[t] = Tr::to_f2(xw[idx < SW ? idx : SW - 1][ch]); // clamp: trailing lanes feed unused kx>=K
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
    if (dbias && tx == 0)
    {
        float2 partial = make_float2(0.f, 0.f);
#pragma unroll
        for (int tile = 0; tile < DBT; ++tile)
        {
            partial.x += biasX[tile * CB + ch];
            partial.y += biasY[tile * CB + ch];
        }
        atomicAdd(&dbias[2 * c], partial.x);
        atomicAdd(&dbias[2 * c + 1], partial.y);
    }
}

template <int C, int DBF, int S, int KC = 16, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dW_h2_r(int k, const E *x, const E *v, float *dW, Dw1dExtents e,
                             cudaStream_t stream = 0, const E *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = (DB - 1) * S + K;
            // Occupancy-aware chunk size: pick the largest KC that still lets TWO blocks co-reside
            // per SM (66% occ on L4), which is what makes the staged reduction fast (profiled: the
            // dW reduction is shared-memory LATENCY bound, so occupancy beats cutting loads). Two
            // limits gate 2-block residency: shared memory (the x window + rolling [KC] partial must
            // fit ~2x under the ~100KB/SM) and registers (the float2 xr[] staging grows with KC; for
            // RX=8 on sm_89, KC>10 spills past the 64-reg/thread 2-block ceiling into 1 block). Take
            // the smaller cap; large K is smem-bound (KC shrinks), mid/small K is register-bound (KC=10).
            constexpr int winB = (int)((SW + DB) * CBH * sizeof(typename Dw1dPair<E>::P));
            constexpr int budget = DW1D_DW_H2_SMEM_BUDGET; // per-block smem target for a 2-block SM
            constexpr int KCsmem = (budget - winB) / (int)(CBH * sizeof(float2));
            constexpr int KCreg = DW1D_DW_H2_KCREG; // register-driven 2-block cap for xr[] (RX=8)
            constexpr int KClim = KCsmem < KCreg ? KCsmem : KCreg;
            constexpr int KCcap = (KC < K ? KC : K); // never exceed the requested cap or K
            constexpr int KCc = KClim < 1 ? 1 : (KClim < KCcap ? KClim : KCcap);
            const int D = e.dwork, Dout = e.dout;
            dim3 b(CBH, DBF);
            // grid.y from Dout, not D: blockIdx.y is a Dout-space index (see dw1d_dW_f32_r).
            dim3 g((unsigned)e.lines, (Dout + DB - 1) / DB, (C / 2) / CBH);
            const size_t smem = (size_t)((SW + DB) * CBH) * sizeof(typename Dw1dPair<E>::P) + (size_t)((KCc + (dbias ? DBF : 0)) * CBH) * sizeof(float2);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, true, E, Causal, Activation>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, true, E, Causal, Activation><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t, preactivation, dbias);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, false, E, Causal, Activation>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, false, E, Causal, Activation><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t, preactivation, dbias);
            }
        }
        else
            dispatch_dW_h2_r<C, DBF, S, KC, K + 1, Khi, Causal, E, Activation>(k, x, v, dW, e, stream, preactivation, dbias);
    }
}

// -- register-tiled split-K dW (adaptive KC baked into the K-walk) --
template <int C, int Klo, int Khi, int S, int KC = 16, int DBF = 1, int DBFhi = TX, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dW_h2_r_c(int dbf, int k, const E *x, const E *v, float *dW, Dw1dExtents e,
                               cudaStream_t stream = 0, const E *preactivation = nullptr, float *dbias = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dW_h2_r<C, DBF, S, KC, Klo, Khi, Causal, E, Activation>(k, x, v, dW, e, stream, preactivation, dbias);
        else
            dispatch_dW_h2_r_c<C, Klo, Khi, S, KC, DBF + 1, DBFhi, Causal, E, Activation>(dbf, k, x, v, dW, e, stream, preactivation, dbias);
    }
}

// Core runtime-shape h2 backward: writes the fp16 dX and ACCUMULATES the split-K dW partials into
// the caller-owned fp32 accumulator dWf (via atomicAdd; the caller must zero it first). Does NOT
// allocate/zero/cast dWf. Envelope by K (fused dX+dW for small K, else separate), as f32. Shared by
// the standalone wrapper dispatch_back_h2_mt (which owns dWf and casts it to fp16 dW) and the fused
// W->H backward (which owns per-tap-set fp32 accumulators across slabs and casts once at the end).
template <typename E>
static inline void dispatch_back_h2_accum(int c, const int *spatial, int rank, int k, const E *x,
                                          const E *w, E *dX, float *dWf, const E *v, int N,
                                          cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1,
                                          Dw1dActivation activation = Dw1dActivation::None, const E *preactivation = nullptr,
                                          float *dbias = nullptr)
{
    if (k <= DW1D_BACK_H2_FUSED_KHI)
    {
        dispatch_fused_back_h2_mt(c, spatial, rank, k, x, w, v, dWf, dX, N, stream, axis, s, activation, preactivation, dbias);
    }
    else
    {
        dispatch_dX_h2_mt(c, spatial, rank, k, w, v, dX, N, stream, axis, s, activation, preactivation);
        dispatch_dW_h2_r_mt(c, spatial, rank, k, x, v, dWf, N, stream, axis, s, activation, preactivation, dbias);
    }
}

// Runtime-shape combined h2 backward (mirrors dispatch_back_f32): BOTH grads (half dX, half
// dW) from half x, w and upstream grad v, taking only the runtime shape (c,d,k). Uses the
// slice routers above so the template tree is split across TUs. The dW split-K reduction runs
// into an fp32 scratch that is down-converted to fp16 at the end. Envelope by K, as f32.
template <typename E>
static inline void dispatch_back_h2_mt(int c, const int *spatial, int rank, int k, const E *x,
                                       const E *w, E *dX, E *dW, const E *v, int N,
                                       cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1,
                                       Dw1dActivation activation = Dw1dActivation::None, const E *preactivation = nullptr,
                                       E *dbias = nullptr)
{
    float *dWf = nullptr;
    const size_t count = (size_t)k * c + (dbias ? c : 0);
    cudaMallocAsync(&dWf, count * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, count * sizeof(float), stream);

    dispatch_back_h2_accum(c, spatial, rank, k, x, w, dX, dWf, v, N, stream, axis, s, activation, preactivation,
                           dbias ? dWf + (size_t)k * c : nullptr);

    const long long n = (long long)k * c;
    const int nthr2 = 256, nblk2 = (int)((n + nthr2 - 1) / nthr2);
    if (dbias)
        dw1d_cast_gradients<<<(count + nthr2 - 1) / nthr2, nthr2, 0, stream>>>(dWf, dW, n, dbias, c);
    else
        dw1d_cast_f32_to<<<nblk2, nthr2, 0, stream>>>(dWf, dW, n);
    cudaFreeAsync(dWf, stream);
}

// ---- dX, dedicated gather kernel, h2 (see dw1d_dX_f32 for the derivation) ---------------
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_dX_h2(const E *__restrict__ w, const E *__restrict__ v,
                           E *__restrict__ dX, int C, int D, int Dout, int Targ,
                           const E *__restrict__ preactivation = nullptr)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    static_assert((long long)VW * CB * (long long)sizeof(P) <= 48LL * 1024LL,
                  "dw1d_dX_h2: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or switch to dynamic smem opt-in");
    __shared__ P sv[VW][CB];

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = dw1d_padding_left(K, Causal);
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int tx = threadIdx.y;
    const int base = blockIdx.y * DB; // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;

    const P *w2 = reinterpret_cast<const P *>(w);
    const P *v2 = reinterpret_cast<const P *>(v);
    P *dX2 = reinterpret_cast<P *>(dX);

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32 for the bounds proof
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout)
                        ? dw1d_load_grad_pair<Activation, E>(v2, preactivation, ((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c)
                        : Tr::zero();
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
            const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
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
                    const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
                    const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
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
            dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
    }
    else
    {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int ipos = base + oc0 + rx;
            if (ipos < D)
                dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
        }
    }
}

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dX_h2(int k, const E *w, const E *v, E *dX, Dw1dExtents e,
                           cudaStream_t stream = 0, const E *preactivation = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX;
            const int D = e.dwork, Dout = e.dout;
            dim3 b(CBH, DBF);
            dim3 g((unsigned)e.lines, (D + DB - 1) / DB, (C / 2) / CBH);
            if (e.t == 1)
                dw1d_dX_h2<K, RX, CBH, DBF, S, true, E, Causal, Activation><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t, preactivation);
            else
                dw1d_dX_h2<K, RX, CBH, DBF, S, false, E, Causal, Activation><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t, preactivation);
        }
        else
            dispatch_dX_h2<C, DBF, S, K + 1, Khi, Causal, E, Activation>(k, w, v, dX, e, stream, preactivation);
    }
}

template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dX_h2_c(int dbf, int k, const E *w, const E *v, E *dX, Dw1dExtents e,
                             cudaStream_t stream = 0, const E *preactivation = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dX_h2<C, DBF, S, Klo, Khi, Causal, E, Activation>(k, w, v, dX, e, stream, preactivation);
        else
            dispatch_dX_h2_c<C, Klo, Khi, S, DBF + 1, DBFhi, Causal, E, Activation>(dbf, k, w, v, dX, e, stream, preactivation);
    }
}

template <int S, bool TrivialT, bool DoDX, bool DoDW, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_back_scalar_c3(const E *__restrict__ x, const E *__restrict__ w,
                                    const E *__restrict__ v, float *__restrict__ dW,
                                    E *__restrict__ dX, int K, int D, int Dout, int Targ,
                                    const E *__restrict__ preactivation = nullptr, float *__restrict__ dbias = nullptr)
{
    constexpr int RX = S <= 2 ? RXV : 4;
    extern __shared__ float dwp[];
    const int ch = threadIdx.x;
    const int base = blockIdx.y * blockDim.y * RX;
    const int pos0 = base + threadIdx.y * RX;
    const long long T = TrivialT ? 1 : Targ;
    const long long line = blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const long long xbase = (leadingIdx * (long long)D * T + trailingIdx) * 3 + ch;
    const long long vbase = (leadingIdx * (long long)Dout * T + trailingIdx) * 3 + ch;
    const long long pitch = T * 3;
    float biasSum = 0.f;

    if constexpr (DoDW)
    {
        for (int kx = threadIdx.y; kx < K; kx += blockDim.y)
            dwp[kx * 3 + ch] = 0.f;
        __syncthreads();
    }

#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        const int pos = pos0 + rx;
        if constexpr (DoDX)
        {
            if (pos < D)
            {
                float acc = 0.f;
                for (int kx = 0; kx < K; ++kx)
                {
                    const int source = pos + dw1d_padding_left(K, Causal) - kx;
                    if (source >= 0 && source % S == 0 && source / S < Dout)
                        acc = fmaf(Dw1dPair<E>::to_f(dw1d_load_grad<Activation>(v, preactivation, vbase + (long long)(source / S) * pitch)),
                                   Dw1dPair<E>::to_f(w[kx * 3 + ch]), acc);
                }
                dX[xbase + (long long)pos * pitch] = Dw1dPair<E>::from_f(acc);
            }
        }
        if constexpr (DoDW)
        {
            if (pos < Dout)
            {
                const float vv = Dw1dPair<E>::to_f(dw1d_load_grad<Activation>(v, preactivation, vbase + (long long)pos * pitch));
                if (dbias)
                    biasSum += vv;
                for (int kx = 0; kx < K; ++kx)
                {
                    const int source = pos * S + kx - dw1d_padding_left(K, Causal);
                    if (source >= 0 && source < D)
                        atomicAdd(&dwp[kx * 3 + ch], vv * Dw1dPair<E>::to_f(x[xbase + (long long)source * pitch]));
                }
            }
        }
    }

    if constexpr (DoDW)
    {
        if (dbias)
            dwp[(K + threadIdx.y) * 3 + ch] = biasSum;
        __syncthreads();
        for (int kx = threadIdx.y; kx < K; kx += blockDim.y)
            atomicAdd(&dW[kx * 3 + ch], dwp[kx * 3 + ch]);
        if (dbias && threadIdx.y == 0)
        {
            float partial = 0.f;
            for (int tile = 0; tile < blockDim.y; ++tile)
                partial += dwp[(K + tile) * 3 + ch];
            atomicAdd(&dbias[ch], partial);
        }
    }
}

template <int S, bool DoDX, bool DoDW, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_back_scalar_c3(int k, const E *x, const E *w, const E *v, float *dW,
                                    E *dX, Dw1dExtents e, cudaStream_t stream, const E *preactivation = nullptr,
                                    float *dbias = nullptr)
{
    constexpr int RX = dw1d_rx_for_s(S);
    const int extent = DoDX ? e.dwork : e.dout;
    const int dbf = dw1d_dbf(extent, RX);
    const int db = dbf * RX;
    dim3 grid((unsigned)e.lines, (extent + db - 1) / db);
    dim3 block(3, dbf);
    const size_t smem = DoDW ? (size_t)(k + (dbias ? dbf : 0)) * 3 * sizeof(float) : 0;
    if (e.t == 1)
        dw1d_back_scalar_c3<S, true, DoDX, DoDW, Causal, E, Activation><<<grid, block, smem, stream>>>(x, w, v, dW, dX, k, e.dwork, e.dout, e.t, preactivation, dbias);
    else
        dw1d_back_scalar_c3<S, false, DoDX, DoDW, Causal, E, Activation><<<grid, block, smem, stream>>>(x, w, v, dW, dX, k, e.dwork, e.dout, e.t, preactivation, dbias);
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int KC, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dW_h2_r_cwalk(int c, int k, const E *x, const E *v, float *dW,
                                   Dw1dExtents e, cudaStream_t stream, const E *preactivation = nullptr, float *dbias = nullptr)
{
    if (c == 3)
    {
        dispatch_back_scalar_c3<S, false, true, Causal, E, Activation>(k, x, v, v, dW, nullptr, e, stream, preactivation, dbias);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_dW_h2_r_c<C, Klo, Khi, S, KC, 1, TX, Causal, E, Activation>(dbf, k, x, v, dW, e, stream, preactivation, dbias);
        }
        else
            dispatch_dW_h2_r_cwalk<Klo, Khi, S, KC, C + DW1D_C_STEP, Chi, Causal, E, Activation>(c, k, x, v, dW, e, stream, preactivation, dbias);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_dX_h2_cwalk(int c, int k, const E *w, const E *v, E *dX,
                                 Dw1dExtents e, cudaStream_t stream, const E *preactivation = nullptr)
{
    if (c == 3)
    {
        dispatch_back_scalar_c3<S, true, false, Causal, E, Activation>(k, v, w, v, nullptr, dX, e, stream, preactivation);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            // see the f32 dispatch_dX_f32_cwalk_ext twin: size off e.dwork (D-space), not Dout.
            const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
            dispatch_dX_h2_c<C, Klo, Khi, S, 1, TX, Causal, E, Activation>(dbf, k, w, v, dX, e, stream, preactivation);
        }
        else
            dispatch_dX_h2_cwalk<Klo, Khi, S, C + DW1D_C_STEP, Chi, Causal, E, Activation>(c, k, w, v, dX, e, stream, preactivation);
    }
}
