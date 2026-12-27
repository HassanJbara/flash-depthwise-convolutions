#pragma once

#include "../common.cuh"

// ---- tiled smem, double-buffered cp.async pipeline ----------------------
// The plain tiled-width kernels above serialize DRAM (bulk load) and compute (bulk FMA)
// within a block; ncu shows they sit at ~89% of the DRAM roofline but de-saturate
// slightly at large K because the growing per-block compute phase is only overlapped
// across the 3 resident blocks/SM. This variant makes each block process G rows in a
// loop and prefetches row g+1 into a second smem buffer (via cp.async) WHILE computing
// row g from the first, so the DRAM engine stays busy through the compute phase.
// Cost: 2x smem/block (may drop occupancy at large K -> opt-in >48KB smem is required).
// (Only the h2 variant lives here — dw1d_smem_pipe_f32 is a reference-only kernel now in
// dw_1d_alt.cuh; the full K-sweep showed non-pipe f32 ties/beats it everywhere, so the
// simpler non-pipe kernel above stays the deployed f32 kernel. See dw_1d.md.)
// Generalized over the same compile-time stride S as dw1d_f32 above (S=1 today).

template <int K, int RX, int DBT, int S, bool TrivialT, typename E, bool Causal = false, bool Tail = false>
__device__ __forceinline__ void pipe_load_h2(typename Dw1dPair<E>::P *dst, const typename Dw1dPair<E>::P *__restrict__ x2,
                                             long long line, int Ch, int D, int Targ, int ch, int c, bool lineValid)
{
    using P = typename Dw1dPair<E>::P;
    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = dw1d_padding_left(K, Causal);
    const int SW = (DBT * RX - 1) * S + K;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int wstart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns
    const int ty = threadIdx.y;
    for (int s = ty; s < SW; s += blockDim.y)
    {
        const int workingIdx = wstart * S + s - r; // INPUT position
        if ((!Tail || c < Ch) && lineValid && workingIdx >= 0 && workingIdx < D)
            __pipeline_memcpy_async(&dst[s * CT + ch],
                                    &x2[((leadingIdx * (long long)D + workingIdx) * T + trailingIdx) * Ch + c], sizeof(P));
        else
            dst[s * CT + ch] = Dw1dPair<E>::zero();
    }
    __pipeline_commit();
}

template <int K, int RX, int G, int DBT, int S, bool TrivialT, typename E, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
__global__ void __launch_bounds__(CT * (128 / RX))
    dw1d_smem_pipe_h2(const E *__restrict__ x, const E *__restrict__ w,
                      E *__restrict__ out, int C, int D, int Dout, int NLines, int Targ,
                      E *__restrict__ preactivation = nullptr, const E *__restrict__ bias = nullptr)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    // P is a template-dependent type; extern smem must be declared with a fixed type then cast.
    extern __shared__ __align__(16) unsigned char sm_raw[]; // 2 * ((DBT*RX-1)*S + K) * CT pairs, opt-in dynamic smem
    P *sm2 = reinterpret_cast<P *>(sm_raw);
    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int SW = (DBT * RX - 1) * S + K;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * blockDim.x + ch;
    const bool cValid = !Tail || c < Ch;
    const int tx = threadIdx.y;
    const int oc0 = tx * RX;
    const int workingStart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns
    const int gx = workingStart + oc0;                // first OUTPUT position this thread owns
    const long long row0 = (long long)blockIdx.x * G; // first folded line this block owns; on grid.x
    P *buf[2] = {sm2, sm2 + SW * CT};

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *w2 = reinterpret_cast<const P *>(w);
    P *out2 = reinterpret_cast<P *>(out);

    pipe_load_h2<K, RX, DBT, S, TrivialT, E, Causal, Tail>(buf[0], x2, row0, Ch, D, Targ, ch, c, true);
#pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const long long line = row0 + g;
        P *cur = buf[g & 1];
        if (g + 1 < G)
            pipe_load_h2<K, RX, DBT, S, TrivialT, E, Causal, Tail>(buf[(g + 1) & 1], x2, row0 + g + 1, Ch, D, Targ, ch, c,
                                                                   row0 + g + 1 < NLines);
        __pipeline_wait_prior(g + 1 < G ? 1 : 0);
        __syncthreads();

        float2 acc[RX]; // accumulate in float for accuracy
#pragma unroll
        for (int i = 0; i < RX; ++i)
            acc[i] = make_float2(0.f, 0.f);

        // (oc0+rx)*S is loop-invariant w.r.t. kx -- same hoist as the f32 strided kernel.
        int base[RX];
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            base[rx] = (oc0 + rx) * S;

        // Bounded unroll: fully unrolling K (up to 127) while holding RX float2
        // accumulators live makes ptxas cache the whole smem window in registers and
        // spill gigabytes to local memory at large K. Capping the factor keeps live
        // registers bounded (smem reloads are cheap; we are DRAM-bound, not smem-bound).
        DW_UNROLL(KUNROLL)
        for (int kx = 0; kx < K; ++kx)
        {
            const float2 wv = cValid ? Tr::to_f2(w2[(long long)kx * Ch + c]) : make_float2(0.f, 0.f);
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const float2 xv = Tr::to_f2(cur[(base[rx] + kx) * CT + ch]);
                acc[rx].x = fmaf(xv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(xv.y, wv.y, acc[rx].y);
            }
        }
        if (bias && cValid)
        {
            const float2 biasValue = Tr::to_f2(reinterpret_cast<const P *>(bias)[c]);
#pragma unroll
            for (int output = 0; output < RX; ++output)
            {
                acc[output].x += biasValue.x;
                acc[output].y += biasValue.y;
            }
        }
        const long long leadingIdx = line / T;
        const long long trailingIdx = line % T;
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            const int workingIdx = gx + rx; // OUTPUT position
            // Skip lines past NLines (odd NLines vs G) and the partial trailing tile (Dout not a
            // multiple of DBT*RX); warp-uniform (workingIdx depends only on block/tile indices).
            if (cValid && line < NLines && workingIdx < Dout)
            {
                if constexpr (Activation == Dw1dActivation::None)
                    out2[((leadingIdx * (long long)Dout + workingIdx) * T + trailingIdx) * Ch + c] = Tr::from_f2(acc[rx]);
                else
                {
                    const long long index = ((leadingIdx * (long long)Dout + workingIdx) * T + trailingIdx) * Ch + c;
                    out2[index] = dw1d_activate_pair<Activation, E>(acc[rx], preactivation, index);
                }
            }
        }
        __syncthreads();
    }
}

template <int S, bool TrivialT, typename E, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_scalar_c3(const E *__restrict__ x, const E *__restrict__ w,
                               E *__restrict__ out, int K, int D, int Dout, int Targ,
                               E *__restrict__ preactivation = nullptr, const E *__restrict__ bias = nullptr)
{
    constexpr int RX = S <= 2 ? RXV : 4;
    extern __shared__ float sm[];
    const int DB = blockDim.y * RX;
    const int SW = (DB - 1) * S + K;
    const int ch = threadIdx.x;
    const int ty = threadIdx.y;
    const long long line = blockIdx.x;
    const long long T = TrivialT ? 1 : Targ;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int workingStart = blockIdx.y * DB;
    const long long baseIn = (leadingIdx * (long long)D * T + trailingIdx) * 3 + ch;
    const long long strideIn = T * 3;

    for (int i = ty; i < SW; i += blockDim.y)
    {
        const int workingIdx = workingStart * S + i - dw1d_padding_left(K, Causal);
        sm[i * 3 + ch] = (workingIdx >= 0 && workingIdx < D)
                             ? Dw1dPair<E>::to_f(x[baseIn + (long long)workingIdx * strideIn])
                             : 0.f;
    }
    __syncthreads();

    const int o0 = ty * RX;
    if (workingStart + o0 >= Dout)
        return;
    float acc[RX] = {};
    for (int kx = 0; kx < K; ++kx)
    {
        const float wv = Dw1dPair<E>::to_f(w[(long long)kx * 3 + ch]);
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            acc[rx] = fmaf(sm[((o0 + rx) * S + kx) * 3 + ch], wv, acc[rx]);
    }

    if (bias)
    {
        const float biasValue = Dw1dPair<E>::to_f(bias[ch]);
#pragma unroll
        for (int output = 0; output < RX; ++output)
            acc[output] += biasValue;
    }
    const long long baseOut = (leadingIdx * (long long)Dout * T + trailingIdx) * 3 + ch;
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        const int workingIdx = workingStart + o0 + rx;
        if (workingIdx < Dout)
        {
            if constexpr (Activation == Dw1dActivation::None)
                out[baseOut + (long long)workingIdx * strideIn] = Dw1dPair<E>::from_f(acc[rx]);
            else
            {
                const long long index = baseOut + (long long)workingIdx * strideIn;
                out[index] = dw1d_activate_scalar<Activation, E>(acc[rx], preactivation, index);
            }
        }
    }
}

// ---- launch dispatch -------------------------------------------------------
// grid.x carries the folded non-working-dim count (N*D*D can exceed the 65535 grid.y/z cap);
// grid.z carries the channel-group count.

template <int S, typename E, bool Causal = false, Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_smem_scalar_c3(int k, const E *x, const E *w, E *o, Dw1dExtents e,
                                    cudaStream_t stream, E *preactivation = nullptr, const E *bias = nullptr)
{
    constexpr int RX = dw1d_rx_for_s(S);
    const int dbf = dw1d_dbf(e.dout, RX);
    const int db = dbf * RX;
    const int sw = (db - 1) * S + k;
    dim3 grid((unsigned)e.lines, (e.dout + db - 1) / db);
    dim3 block(3, dbf);
    const size_t smem = (size_t)sw * 3 * sizeof(float);
    if (e.t == 1)
        dw1d_scalar_c3<S, true, E, Causal, Activation><<<grid, block, smem, stream>>>(x, w, o, k, e.dwork, e.dout, e.t, preactivation, bias);
    else
        dw1d_scalar_c3<S, false, E, Causal, Activation><<<grid, block, smem, stream>>>(x, w, o, k, e.dwork, e.dout, e.t, preactivation, bias);
}

template <int CBH, int DBF, int S, int G = GVAL, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
static void dispatch_smem_pipe_h2_dbf(int c, int k, const E *x, const E *w, E *o, Dw1dExtents e,
                                      cudaStream_t stream = 0, E *preactivation = nullptr, const E *bias = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int DB = DBF * RX; // columns per block along W dimension
            const int Ch = c / 2;
            dim3 b(CBH, DBF);
            dim3 g((unsigned)((e.lines + G - 1) / G), (e.dout + DB - 1) / DB, (Ch + CBH - 1) / CBH); // pipelined: G rows per block
            constexpr int SW = (DB - 1) * S + K;
            const size_t smem_ph = (size_t)2 * SW * CT * sizeof(typename Dw1dPair<E>::P);
            const int NLines = (int)e.lines;

            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, S, true, E, Causal, Activation, Tail>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, S, true, E, Causal, Activation, Tail><<<g, b, smem_ph, stream>>>(x, w, o, c, e.dwork, e.dout, NLines, e.t, preactivation, bias);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_smem_pipe_h2<K, RX, G, DBF, S, false, E, Causal, Activation, Tail>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_ph);
                dw1d_smem_pipe_h2<K, RX, G, DBF, S, false, E, Causal, Activation, Tail><<<g, b, smem_ph, stream>>>(x, w, o, c, e.dwork, e.dout, NLines, e.t, preactivation, bias);
            }
        }
        else
        {
            dispatch_smem_pipe_h2_dbf<CBH, DBF, S, G, K + 1, Khi, E, Causal, Activation, Tail>(c, k, x, w, o, e, stream, preactivation, bias);
        }
    }
}

template <int CBH, int Klo, int Khi, int S, int G = GVAL, int DBF = 1, int DBFhi = TX, typename E, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None, bool Tail = false>
static void dispatch_smem_pipe_h2_c(int c, int dbf, int k, const E *x, const E *w, E *o, Dw1dExtents e,
                                    cudaStream_t stream = 0, E *preactivation = nullptr, const E *bias = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
        {
            dispatch_smem_pipe_h2_dbf<CBH, DBF, S, G, Klo, Khi, E, Causal, Activation, Tail>(c, k, x, w, o, e, stream, preactivation, bias);
        }
        else
        {
            dispatch_smem_pipe_h2_c<CBH, Klo, Khi, S, G, DBF + 1, DBFhi, E, Causal, Activation, Tail>(c, dbf, k, x, w, o, e, stream, preactivation, bias);
        }
    }
}

// Select C=3, fast multiple-of-64/32 paths, or tail-guarded even C for a fixed (template) S.
template <int Klo, int Khi, int S, int G, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_smem_pipe_h2_cwalk(int c, int k, const E *x, const E *w, E *o,
                                        Dw1dExtents e, cudaStream_t stream, E *preactivation = nullptr, const E *bias = nullptr)
{
    if (c == 3)
    {
        dispatch_smem_scalar_c3<S, E, Causal, Activation>(k, x, w, o, e, stream, preactivation, bias);
        return;
    }
    const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
    if (c % (2 * CT) == 0)
        dispatch_smem_pipe_h2_c<CT, Klo, Khi, S, G, 1, TX, E, Causal, Activation, false>(c, dbf, k, x, w, o, e, stream, preactivation, bias);
    else if (c % CT == 0)
        dispatch_smem_pipe_h2_c<CT / 2, Klo, Khi, S, G, 1, TX, E, Causal, Activation, false>(c, dbf, k, x, w, o, e, stream, preactivation, bias);
    else
        dispatch_smem_pipe_h2_c<CT, Klo, Khi, S, G, 1, TX, E, Causal, Activation, true>(c, dbf, k, x, w, o, e, stream, preactivation, bias);
}
