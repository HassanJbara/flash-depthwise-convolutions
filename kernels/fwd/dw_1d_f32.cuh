#pragma once

#include "../common.cuh"

// ---- tiled-row shared-memory variant (unified across axes via the trailing factor T) -----
// One block owns CB channels and DB = DBT*RX positions along the WORKING axis of one folded
// line. The tile + its K-1 zero-padded halo is staged into smem ONCE, cooperatively, so every
// input element is read from DRAM once + halo overlap. The window lives in smem, not registers,
// so per-thread register use is O(RX) (only acc[RX]) and constant in K -> no spill/occupancy
// cliff as K grows. blockDim.y = DBT tiles and grid.y = Dout/(DBT*RX) cover the working axis, so
// it scales to any D. smem = ((DBT*RX-1)*S+K)*CB*sizeof(elem). DBT: working-axis tile count.
//
// The SAME body computes any single-axis 1D pass; only the trailing factor T changes:
//   addr = ((leadingIdx*D + workingIdx)*T + trailingIdx)*C + c   (NHWC),
//   leadingIdx = blockIdx.x / T, trailingIdx = blockIdx.x % T.
//   T = product of spatial extents AFTER the working axis, passed in as a runtime arg:
//     2D W-pass: T = 1      -> leadingIdx = folded (n,h), trailingIdx = 0
//     2D H-pass: T = W      -> leadingIdx = n,            trailingIdx = w
//     3D Z-pass: T = H*W
//   Only T=1 (the W pass) is compile-time, selected by the TrivialT template so /T,%T,*T fold away.
//   Nothing here requires H==W: T and D are independent, which is what lets a strided pass along
//   one axis ([N][H][W/S][C]) feed the next pass along another. See Dw1dExtents below.
//   grid.x = folded non-working dims (paired for C=3, S=2); grid.y = working tiles; grid.z = channels.
//
// Also generalized over a compile-time stride S: output extent along the working axis is
// Dout = floor((D-1)/S)+1, with left padding (K-1)/2 and total padding K-1.
// At S=1 this matches PyTorch same padding. Dout==D and this is bit-identical to the unstrided kernel it replaces
// (SW=(DBT*RX-1)*S+K == DBT*RX+K-1, sm[(o0+rx)*S+kx] == sm[o0+rx+kx]).
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, int ROWS = 1, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_f32(const float *__restrict__ x, const float *__restrict__ w,
                         float *__restrict__ out, int C, int D, int Dout, int Targ, long long NLines,
                         float *__restrict__ preactivation = nullptr, const float *__restrict__ bias = nullptr)
{
    constexpr int SW = (DBT * RX - 1) * S + K; // input positions needed for one block's output tile
    static_assert((long long)ROWS * SW * CB * (long long)sizeof(float) <= 48LL * 1024LL,
                  "dw1d_f32: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or add dynamic-smem opt-in");
    __shared__ float sm[ROWS][SW][CB];
    long long T;
    if constexpr (TrivialT)
        T = 1; // contiguous axis (the W pass): /T, %T, *T fold away
    else
        T = Targ; // trailing extent, which need not equal D once the tensor is non-square.
                  // Keep this an int: nvcc proves the sign-extended value fits 32 bits and
                  // strength-reduces line/T, %T to a 32-bit divide. A long long param here
                  // forces full 64-bit division and costs up to 18% on the H pass.
    constexpr int pad = dw1d_padding_left(K, Causal);
    const int ch = threadIdx.x;
    const int c = blockIdx.z * CB + ch;
    const int ty = threadIdx.y;
    const long long line = (long long)blockIdx.x * ROWS + threadIdx.z;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int workingStart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns

    const long long strideW = (long long)T * C;
    const long long baseIn = (leadingIdx * (long long)D * T + trailingIdx) * C + c;
    const long long step = (long long)blockDim.y * strideW;
    long long addr = baseIn + (long long)(workingStart * S + ty - pad) * strideW;

    for (int i = ty; i < SW; i += blockDim.y, addr += step)
    {
        const int workingIdx = workingStart * S + i - pad;
        if ((ROWS == 1 || line < NLines) && workingIdx >= 0 && workingIdx < D)
            sm[threadIdx.z][i][ch] = x[addr];
        else
            sm[threadIdx.z][i][ch] = 0.f; // halo padding
    }
    __syncthreads();

    const int o0 = ty * RX; // first output this thread owns (output-space, unscaled)
    // When DBT is chosen larger than the exact-fit dw1d_dbf(Dout,RX) (extra warps kept around
    // purely to add more parallelism to the cooperative halo load above, amortizing its loop
    // trip count over more warps when Dout/DBT is small), this whole warp's RX-block can be
    // entirely beyond Dout. The only block-wide barrier is above, so inactive lanes can exit
    // without skipping a later synchronization or doing RX*K FMAs for discarded results.
    if ((ROWS > 1 && line >= NLines) || workingStart + o0 >= Dout)
        return;

    float acc[RX];
#pragma unroll
    for (int i = 0; i < RX; ++i)
        acc[i] = 0.f;

    // (o0+rx)*S is loop-invariant w.r.t. kx -- hoist the multiply out of the K-iteration loop
    // so the hot loop only ever does a cheap add (base[rx]+kx), matching the S=1 addressing cost.
    int base[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        base[rx] = (o0 + rx) * S;

#pragma unroll
    for (int kx = 0; kx < K; ++kx)
    {
        const float wv = w[(long long)kx * C + c];
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            acc[rx] += sm[threadIdx.z][base[rx] + kx][ch] * wv;
    }

    if (bias)
    {
        const float biasValue = bias[c];
#pragma unroll
        for (int output = 0; output < RX; ++output)
            acc[output] += biasValue;
    }
    const long long baseOut = (leadingIdx * (long long)Dout * T + trailingIdx) * C + c;
    long long oaddr = baseOut + (long long)(workingStart + o0) * strideW;
#pragma unroll
    for (int j = 0; j < RX; j++, oaddr += strideW)
    {
        const int workingIdx = workingStart + o0 + j;
        if (workingIdx < Dout)
        {
            if constexpr (Activation == Dw1dActivation::None)
                out[oaddr] = acc[j];
            else
            {
                if (preactivation)
                    preactivation[oaddr] = acc[j];
                out[oaddr] = dw1d_activate<Activation>(acc[j]);
            }
        }
    }
}

// ---- forward f32 launch chain: full any-D>=3 coverage via a DBF walk (D stays runtime) ----------
// D is NOT a template parameter here (that would need ~126 instantiations); instead we walk the
// per-block tile count DBF = dw1d_dbf(Dout, RX) in [1, TX] (16 values) and pass D as a runtime arg.
// grid.y is ceil-divided so any D -- odd, non-power-of-2, or > TX*RX -- is fully covered, with the
// partial trailing tile handled by the in-kernel output guard. S is a template parameter here (RX = dw1d_rx_for_s(S), see above);
// dispatch_smem_f32_cwalk below selects S from a runtime value restricted to {1,2,3,4}.
// grid.x carries the folded non-working-dim count (N*D*D can exceed the 65535 grid.y/z cap);
// grid.z carries the channel-group count.

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_smem_f32_kwalk(int k, const float *x, const float *w, float *o, Dw1dExtents e,
                                    cudaStream_t stream = 0, float *preactivation = nullptr, const float *bias = nullptr)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX; // positions per block along the working axis
            constexpr int ROWS = C == 3 && S == 2 ? 2 : 1;
            dim3 g((unsigned)((e.lines + ROWS - 1) / ROWS), (e.dout + DB - 1) / DB, C / CBF);
            dim3 b(CBF, DBF, ROWS);

            if (e.t == 1)
                dw1d_f32<K, RX, CBF, DBF, S, true, ROWS, Causal, Activation><<<g, b, 0, stream>>>(x, w, o, C, e.dwork, e.dout, e.t, e.lines, preactivation, bias);
            else
                dw1d_f32<K, RX, CBF, DBF, S, false, ROWS, Causal, Activation><<<g, b, 0, stream>>>(x, w, o, C, e.dwork, e.dout, e.t, e.lines, preactivation, bias);
        }
        else
            dispatch_smem_f32_kwalk<C, DBF, S, K + 1, Khi, Causal, Activation>(k, x, w, o, e, stream, preactivation, bias);
    }
}

// Walk DBF in [1, TX]; the runtime dbf = dw1d_dbf(dout, dw1d_rx_for_s(S)) selects the specialization.
template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_smem_f32_dbfwalk(int dbf, int k, const float *x, const float *w, float *o, Dw1dExtents e,
                                      cudaStream_t stream = 0, float *preactivation = nullptr, const float *bias = nullptr)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_smem_f32_kwalk<C, DBF, S, Klo, Khi, Causal, Activation>(k, x, w, o, e, stream, preactivation, bias);
        else
            dispatch_smem_f32_dbfwalk<C, Klo, Khi, S, DBF + 1, DBFhi, Causal, Activation>(dbf, k, x, w, o, e, stream, preactivation, bias);
    }
}

// Select C=3 or walk C in 32-steps for a fixed (template) S.
template <int Klo, int Khi, int S, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX, bool Causal = false,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_smem_f32_cwalk(int c, int k, const float *x, const float *w, float *o,
                                    Dw1dExtents e, cudaStream_t stream, float *preactivation = nullptr, const float *bias = nullptr)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
        dispatch_smem_f32_dbfwalk<3, Klo, Khi, S, 1, TX, Causal, Activation>(dbf, k, x, w, o, e, stream, preactivation, bias);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_smem_f32_dbfwalk<C, Klo, Khi, S, 1, TX, Causal, Activation>(dbf, k, x, w, o, e, stream, preactivation, bias);
        }
        else
            dispatch_smem_f32_cwalk<Klo, Khi, S, C + DW1D_C_STEP, Chi, Causal, Activation>(c, k, x, w, o, e, stream, preactivation, bias);
    }
}
