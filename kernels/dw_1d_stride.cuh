// Strided variant of dw1d_f32 (see dw_1d.cuh / documentation/dw_1d.md): output extent along the
// working axis shrinks to Dout = floor((D-1)/S) + 1 (same-style padding, pad = K/2, matches
// PyTorch Conv1d stride semantics with padding=K//2). Kept as a SEPARATE kernel from dw1d_f32
// while the design is validated -- not yet wired into the production dispatch tree.
//
// Only the addressing/indexing relative to the unstrided kernel changes (see design discussion):
//   - tap formula:      in_idx = opos*S + kx - r   (was in_idx = opos + kx - r)
//   - smem tile width:  SW = (DBT*RX-1)*S + K      (was DBT*RX + K - 1)
//   - compute indexing: sm[(o0+rx)*S + kx]         (was sm[o0+rx+kx])
//   - TWO base offsets: base_in uses D (input working-axis extent), base_out uses Dout
//   - halo load loop is UNCHANGED in structure: consecutive smem slots i are still contiguous
//     INPUT positions, so per-iteration addr stepping (`step`) is identical to the unstrided
//     kernel -- S only shifts where the tile starts (workingStart*S), not how it's walked.
#pragma once

#include "dw_1d.cuh" // Dw1dAxis, dw1d_cbf, dw1d_dbf, dw1d_clampK

template <int K, int RX, int CB, int DBT, int S, Dw1dAxis Axis>
__global__ void dw1d_f32_strided(const float *__restrict__ x, const float *__restrict__ w,
                                 float *__restrict__ out, int C, int D, int Dout)
{
    constexpr int SW = (DBT * RX - 1) * S + K; // input positions needed for one block's output tile
    static_assert((long long)SW * CB * (long long)sizeof(float) <= 48LL * 1024LL,
                  "dw1d_f32_strided: static smem exceeds the 48KB default budget for this "
                  "(K,S,RX,DBT,C) combo -- reduce DBT/RX or add dynamic-smem opt-in");
    __shared__ float sm[SW][CB];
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
    const int ty = threadIdx.y;
    const long long line = (long long)blockIdx.x;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int workingStart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns

    const long long strideW = (long long)T * C;
    const long long baseIn = (leadingIdx * (long long)D * T + trailingIdx) * C + c;
    const long long step = (long long)blockDim.y * strideW;
    long long addr = baseIn + (long long)(workingStart * S + ty - r) * strideW;

    for (int i = ty; i < SW; i += blockDim.y, addr += step)
    {
        const int workingIdx = workingStart * S + i - r;
        if (workingIdx >= 0 && workingIdx < D)
            sm[i][ch] = x[addr];
        else
            sm[i][ch] = 0.f; // halo padding
    }
    __syncthreads();

    const int o0 = ty * RX; // first output this thread owns (output-space, unscaled)
    // When DBT is chosen larger than the exact-fit dw1d_dbf(Dout,RX) (extra warps kept around
    // purely to add more parallelism to the cooperative halo load above, amortizing its loop
    // trip count over more warps when Dout/DBT is small), this whole warp's RX-block can be
    // entirely beyond Dout. All 32 lanes in a warp share the same ty (blockDim.x==32==warpSize),
    // so this is a divergence-free, warp-uniform early exit -- skips the compute loop entirely
    // instead of wastefully computing RX*K FMAs per lane that the store guard below would discard.
    if (workingStart + o0 >= Dout)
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
            acc[rx] += sm[base[rx] + kx][ch] * wv;
    }

    const long long baseOut = (leadingIdx * (long long)Dout * T + trailingIdx) * C + c;
    long long oaddr = baseOut + (long long)(workingStart + o0) * strideW;
#pragma unroll
    for (int j = 0; j < RX; j++, oaddr += strideW)
    {
        const int workingIdx = workingStart + o0 + j;
        if (workingIdx < Dout)
            out[oaddr] = acc[j];
    }
}

// Output extent for same-style padding (pad = K/2), matching PyTorch Conv1d stride semantics.
constexpr int dw1d_stride_dout(int D, int S) { return (D - 1) / S + 1; }

// Recommended RX for a given Dout: fixing RX=8 regardless of S leaves high-S (small-Dout)
// configs with too few warps/block (DBT=dw1d_dbf(Dout,8) can fall well under 8), stranding
// occupancy far below what the shared-mem block budget actually allows (measured 33% vs 67%,
// ~10-13% wall-clock difference at S=3/S=4). Walk RX down from 8 and take the first value that
// gets DBT back up to >=8; falls back to RX=1 for Dout too small to reach that even there.
constexpr int dw1d_stride_rxf(int Dout)
{
    if (dw1d_dbf(Dout, 8) >= 8)
        return 8;
    if (dw1d_dbf(Dout, 4) >= 8)
        return 4;
    if (dw1d_dbf(Dout, 2) >= 8)
        return 2;
    return 1;
}

// ---- strided twin of dw1d_smem_pipe_h2 (see dw_1d.cuh) --------------------------------------
// Same double-buffered cp.async pipeline across G rows, fp32 accumulate via __half22float2/fmaf
// (mirrors dw1d_smem_pipe_h2 exactly on precision). Only the addressing changes, same deltas as
// dw1d_f32_strided above:
//   - halo load: workingIdx (INPUT position) = wstart*S + s - r   (was wstart + s - r)
//   - compute:   cur[(base[rx]+kx)*CT+ch], base[rx] = (oc0+rx)*S  (was cur[(oc0+rx+kx)*CT+ch])
//   - store uses Dout for the leading multiplier and the store guard (was D); T/leadingIdx/
//     trailingIdx/NLines are unaffected -- they fold N + the OTHER (unstrided) axis, both still
//     sized off D.
// NOTE: unlike dw1d_f32_strided, there is NO early-exit guard for over-provisioned DBT here --
// the G-loop calls __syncthreads()/__pipeline_wait_prior() every iteration, so an early `return`
// on some warps but not others would deadlock at the next barrier. Correctness for an
// over-provisioned DBT relies solely on the per-element store guard below (as the base unstrided
// pipe kernel already does), same as the smem_f32_strided kernel's steady-state guard.
template <int K, int RX, int DBT, int S, Dw1dAxis Axis>
__device__ __forceinline__ void pipe_load_h2_strided(half2 *dst, const half2 *__restrict__ x2,
                                                     long long line, int Ch, int D, int ch, int c, bool lineValid)
{
    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = (long long)D * D;
    const int r = K / 2;
    const int SW = (DBT * RX - 1) * S + K;
    const long long leadingIdx = line / T;
    const long long trailingIdx = line % T;
    const int wstart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns
    const int ty = threadIdx.y;
    for (int s = ty; s < SW; s += blockDim.y)
    {
        const int workingIdx = wstart * S + s - r; // INPUT position
        if (lineValid && workingIdx >= 0 && workingIdx < D)
            __pipeline_memcpy_async(&dst[s * CT + ch],
                                    &x2[((leadingIdx * (long long)D + workingIdx) * T + trailingIdx) * Ch + c], sizeof(half2));
        else
            dst[s * CT + ch] = __float2half2_rn(0.f);
    }
    __pipeline_commit();
}

template <int K, int RX, int G, int DBT, int S, Dw1dAxis Axis>
__global__ void __launch_bounds__(CT * (128 / RX))
    dw1d_smem_pipe_h2_strided(const half *__restrict__ x, const half *__restrict__ w,
                              half *__restrict__ out, int C, int D, int Dout, int NLines)
{
    extern __shared__ half2 sm2[]; // 2 * ((DBT*RX-1)*S + K) * CT, opt-in dynamic smem
    long long T;
    if constexpr (Axis == Dw1dAxis::W)
        T = 1;
    else if constexpr (Axis == Dw1dAxis::H)
        T = D;
    else
        T = (long long)D * D;
    const int SW = (DBT * RX - 1) * S + K;
    const int Ch = C / 2;
    const int ch = threadIdx.x;
    const int c = blockIdx.z * blockDim.x + ch;
    const int tx = threadIdx.y;
    const int oc0 = tx * RX;
    const int workingStart = blockIdx.y * (DBT * RX); // first OUTPUT position this block owns
    const int gx = workingStart + oc0;                // first OUTPUT position this thread owns
    const long long row0 = (long long)blockIdx.x * G; // first folded line this block owns; on grid.x
    half2 *buf[2] = {sm2, sm2 + SW * CT};

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    pipe_load_h2_strided<K, RX, DBT, S, Axis>(buf[0], x2, row0, Ch, D, ch, c, true);
#pragma unroll
    for (int g = 0; g < G; ++g)
    {
        const long long line = row0 + g;
        half2 *cur = buf[g & 1];
        if (g + 1 < G)
            pipe_load_h2_strided<K, RX, DBT, S, Axis>(buf[(g + 1) & 1], x2, row0 + g + 1, Ch, D, ch, c,
                                                      row0 + g + 1 < NLines);
        __pipeline_wait_prior(g + 1 < G ? 1 : 0);
        __syncthreads();

        float2 acc[RX];
#pragma unroll
        for (int i = 0; i < RX; ++i)
            acc[i] = make_float2(0.f, 0.f);

        // (oc0+rx)*S is loop-invariant w.r.t. kx -- same hoist as the f32 strided kernel.
        int base[RX];
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
            base[rx] = (oc0 + rx) * S;

        DW_UNROLL(KUNROLL)
        for (int kx = 0; kx < K; ++kx)
        {
            const float2 wv = __half22float2(w2[(long long)kx * Ch + c]);
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const float2 xv = __half22float2(cur[(base[rx] + kx) * CT + ch]);
                acc[rx].x = fmaf(xv.x, wv.x, acc[rx].x);
                acc[rx].y = fmaf(xv.y, wv.y, acc[rx].y);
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
            if (line < NLines && workingIdx < Dout)
                out2[((leadingIdx * (long long)Dout + workingIdx) * T + trailingIdx) * Ch + c] = __float22half2_rn(acc[rx]);
        }
        __syncthreads();
    }
}
