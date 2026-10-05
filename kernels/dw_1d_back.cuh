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
//  * dX is gathered directly from v and w by a dedicated kernel (dw1d_dX_f32/h2): every
//    (opos,kx) tap maps to exactly one input position, so no reversed-weight copy or reuse
//    of the forward kernel is needed (see dw1d_dX_f32's header comment for the derivation).
//  * dW is a reduction over the whole (n,row,col) domain into a tiny [K,C]. Each block owns a
//    slice of that domain, so it can only form a PARTIAL dW -> split-K: accumulate a per-block
//    partial in smem, then atomicAdd it into the global dW (alt: a 2nd-pass scratch reduction).
//
// Two implementations, selected by K (see dw_1d_back.md for the measured envelope):
//  A) dw1d_fused_back_f32  : ONE pass computes dX and dW, loading v ONCE (v shared by both
//     grads) -> ~3x data DRAM traffic. Pays smem for a v window + a dW partial (x is read as
//     a plain per-thread register, no halo).
//  B) separate: dw1d_dX_f32 (dedicated gather) + dw1d_dW_f32_r (register-tiled split-K) ->
//     v loaded TWICE (~4x data traffic). Simpler per-kernel.

#include <cuda_runtime.h> // cudaMallocAsync/cudaFreeAsync for the combined separate-path scratch
#include "dw_1d.cuh"      // CT, RXV, KUNROLL/DW_UNROLL, dw1d_cbf/cbh/dbf, forward kernels+dispatch
#include "dw_1d_config.gen.cuh"

// ---- A) fused dX + dW -------------------------------------------------------
// Every (opos,kx) pair maps to exactly ONE ipos=opos*S+kx-r, so this kernel tiles by ipos
// (D-space, like dX) and stages only a v WINDOW (no x-halo at all: x is read once per owned
// ipos as a plain register xq[rx]). For each valid tap it does dX += v*w AND dW[kx] += v*x --
// at S=1 (hardcoded here via the dispatcher below; the kernel stays generic over S), JMAX=K,
// rq=0 always, so the kx=j loop below is equivalent to the old halo-windowed v/x decomposition
// (same per-block dW atomic batching), just addressed through a single v-window instead of two
// halo windows.
//
// One line per block, unmodified -- bit-identical to the pre-coarsening kernel. KEPT alongside
// the coarsened variant below (not merged) because the coarsened kernel's g-loop + the
// __launch_bounds__ needed to keep it launchable regress large-K (>=25), S=2 codegen even at
// G==1 (measured up to 3x slower vs this kernel, see dw_1d_back.md) -- purely from the loop
// *shape*/register-cap change, unrelated to any actual coarsening benefit at G==1. The dispatcher
// only ever calls this variant when G==1 (dw1d_back_g_for(D)==1, i.e. D>32), which zero-risk
// guarantees no regression there: it is exactly the kernel that shipped before this work.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT>
__global__ void dw1d_fused_back_f32_single(const float *__restrict__ x, const float *__restrict__ w,
                                           const float *__restrict__ v, float *__restrict__ dW,
                                           float *__restrict__ dX, int C, int D, int Dout, int Targ)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    float (*sv)[CB] = reinterpret_cast<float (*)[CB]>(smf);            // [VW][CB] v window (dX AND dW)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB] partial dW

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = K / 2;
    const int ch = threadIdx.x;                   // channel within block
    const int c = blockIdx.z * CB + ch;           // global channel
    const int tx = threadIdx.y;                   // col-subtile within block
    const int base = blockIdx.y * DB;             // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x; // folded non-working dims (leading*T + trailing); on grid.x
    const long long leadingIdx = line / T;        // W (T=1): folded (n,row); H (T=D): n
    const long long trailingIdx = line % T;       // W (T=1): 0;              H (T=D): col

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v[((leadingIdx * Dout + opos) * T + trailingIdx) * C + c] : 0.f;
    }
    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f;
    __syncthreads();

    const int oc0 = tx * RX;
    float acc[RX]; // dX accumulators (output-stationary)
    float xq[RX];  // x centered at this thread's own ipos -- no halo needed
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

    // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store guard, the
    // common full-tile case) vs a guarded path for the trailing partial tile when D is not a
    // multiple of DB (ceil-div grid.y). `base + DB <= D` is warp-uniform, so no divergence.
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

// Coarsened (G>1) variant of the kernel above: folds G lines (folded leading/trailing dims, i.e.
// grid.x) per block. The per-line fixed cost here (v-window smem staging + a global atomicAdd
// flush of the [K][CB] partial into the tiny [K,C] dW) doesn't shrink with D, but at small D each
// block's real work (DB output cols x K taps) does -- so at small D that fixed cost, and above
// all the GLOBAL atomic contention on dW (every block's flush hits the same K*C floats),
// dominates and the block count itself is the problem. Folding G lines into one block divides the
// block count (and so the dW flush traffic/contention) by ~G while leaving the per-line
// v-window/tap-loop work unchanged; the dwp partial simply accumulates across all G lines before
// a single flush. Only ever launched for G>1 (D<=32, small blocks, see dw1d_back_g_for) -- G==1
// (D>32) uses dw1d_fused_back_f32_single above instead (see its comment for why).
//
// KNOWN PRE-EXISTING HANG (2026-09-22, out of scope here, see dw_1d_back.md): some large-D odd-K
// shapes (e.g. K=17/25/27/31/33/35, D>=200, various S) intermittently hang -- CONFIRMED present
// in the untouched pre-coarsening kernel too (bisected against git HEAD), so it predates and is
// unrelated to the G-coarsening work in this file. Does not reproduce under `compute-sanitizer
// --tool synccheck` or `cuda-gdb` (both change scheduling enough to avoid it -- the fingerprint
// of a race, not a deterministic logic bug). Left for a dedicated future debugging session. Also
// out of reach here since this kernel is never launched at the D>=128 shapes where it was seen
// (G==1 there routes to dw1d_fused_back_f32_single).
template <int K, int RX, int CB, int DBT, int S, bool TrivialT>
// Size-conditional minBlocksPerSM: strict (1) only for the large CB*DBT=512 (DBF=16) case where
// the g-loop's reg pressure can hit the SM's per-thread budget (e.g. K=27+,S=2 -> 128 regs ->
// silent cudaErrorLaunchOutOfResources); permissive (4) everywhere else -- a flat `,1` here was
// measured to regress large-K, S=2 codegen at smaller block sizes (e.g. K=37,D=48,S=2: 3x slower)
// even though no crash risk exists there. In practice G>1 only ever launches at D<=32 (small
// blocks, CB*DBT well under 256), so the strict branch is dead code today -- kept as a guard rail
// in case dw1d_back_g_for's bucket ever grows.
__launch_bounds__(CB *DBT, (CB * DBT > 256 ? 1 : 4))
    __global__ void dw1d_fused_back_f32(const float *__restrict__ x, const float *__restrict__ w,
                                        const float *__restrict__ v, float *__restrict__ dW,
                                        float *__restrict__ dX, int C, int D, int Dout, int Targ,
                                        long long NLines, int G)
{
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    float (*sv)[CB] = reinterpret_cast<float (*)[CB]>(smf);            // [VW][CB] v window (dX AND dW)
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB] partial dW (accumulated across this block's G lines)

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = K / 2;
    const int ch = threadIdx.x;                        // channel within block
    const int c = blockIdx.z * CB + ch;                // global channel
    const int tx = threadIdx.y;                        // col-subtile within block
    const int base = blockIdx.y * DB;                  // first ipos (D-space) this block owns
    const long long line0 = (long long)blockIdx.x * G; // first of this block's G lines, on grid.x
    const int oc0 = tx * RX;
    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation

    for (int s = tx; s < K; s += blockDim.y)
        dwp[s][ch] = 0.f; // zeroed once; every g below accumulates into it (no per-line flush)

    for (int g = 0; g < G; ++g)
    {
        const long long line = line0 + g;
        const bool lineValid = line < NLines; // last block may own fewer than G lines
        const long long leadingIdx = lineValid ? line / T : 0;
        const long long trailingIdx = lineValid ? line % T : 0;

        for (int s = tx; s < VW; s += blockDim.y)
        {
            const int opos = oposLo + s;
            sv[s][ch] = (lineValid && opos >= 0 && opos < Dout) ? v[((leadingIdx * Dout + opos) * T + trailingIdx) * C + c] : 0.f;
        }
        __syncthreads(); // RAW for sv (+ dwp zero on g==0); also the WAR barrier for the PREVIOUS g's sv reads

        float acc[RX]; // dX accumulators (output-stationary)
        float xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            acc[rx] = 0.f;
            const int ipos = base + oc0 + rx;
            xq[rx] = (lineValid && ipos < D) ? x[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] : 0.f;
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

        // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store guard, the
        // common full-tile case) vs a guarded path for the trailing partial tile when D is not a
        // multiple of DB (ceil-div grid.y). `base + DB <= D` is warp-uniform, so no divergence.
        if (lineValid)
        {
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
        __syncthreads(); // all reads of sv (+ dX writes) must finish before the next g overwrites sv;
                         // for the LAST g this is also the RAW barrier the flush below needs.
    }

    for (int s = tx; s < K; s += blockDim.y)
        atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
}

// Coarsening factor G for dw1d_fused_back_f32/h2: how many lines one block folds together (see
// the kernel's header comment). Tuned empirically (dw_1d_back.md): G=4 wins at D<=32 (G=8/16
// over-coarsen -- too few blocks left to fill the GPU, actually REGRESSING vs G=1 at small D);
// D>32 shows no benefit from any G (blocks are already plentiful / per-block work already large
// enough), so G=1 there is both safest and fastest -- identical to the original single-line
// kernel behavior.
// -DDW1D_BACK_G_OVERRIDE=N pins G to a fixed value for tuning sweeps (bypasses the D buckets).
#ifdef DW1D_BACK_G_OVERRIDE
constexpr int dw1d_back_g_for(int d)
{
    return DW1D_BACK_G_OVERRIDE;
}
#else
constexpr int dw1d_back_g_for(int d)
{
    return d <= 32 ? 4 : 1;
}
#endif

// ---- launch dispatch (templated on <C,D,RX>, runtime K walk; mirrors dw_1d.cuh) --------
template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX>
static void dispatch_fused_back_f32(int k, const float *x, const float *w, const float *v,
                                    float *dW, float *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                    Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            constexpr int JMAX = (K + S - 1) / S;
            constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
            const int D = e.dwork, Dout = e.dout;
            const int G = dw1d_back_g_for(D);
            dim3 b(CBF, DBF);
            const size_t smem = (size_t)(VW + K) * CBF * sizeof(float);
            // G==1 routes to the untouched single-line kernel (see its comment). Also route there
            // for K>=35 with S!=1 even when G>1 (D<=32): measured a SEPARATE large-K regression
            // inside the coarsened kernel itself at this (K,S) corner (e.g. K=35,D=21,S=2: 0.59x)
            // that the baseline kernel does not have -- a compile-time (K,S) check since both are
            // template params, so it costs nothing at other (K,S).
            if (G == 1 || (K >= 35 && S != 1))
            {
                dim3 gs((unsigned)e.lines, (D + DB - 1) / DB, C / CBF);
                if (e.t == 1)
                {
                    cudaFuncSetAttribute(dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, true><<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t);
                }
                else
                {
                    cudaFuncSetAttribute(dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, false><<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t);
                }
                return;
            }
            dim3 g((unsigned)((e.lines + G - 1) / G), (D + DB - 1) / DB, C / CBF);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, S, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, S, true><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines, G);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_fused_back_f32<K, RX, CBF, DBF, S, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_f32<K, RX, CBF, DBF, S, false><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines, G);
            }
        }
        else
            dispatch_fused_back_f32<C, DBF, S, K + 2, Khi>(k, x, w, v, dW, dX, e, stream, axis);
    }
}

// ---- B3) register-tiled dW: the L1/smem pipe (not occupancy) caps (B). ncu @K=95: 248M
// shared LOADS dominate 45M shared ATOMICS -> the x-window re-reads (K*RX per thread) are the wall.
// Here each thread loads the x sub-window for a kx-chunk into REGISTERS once (RX+KC-1 values) and
// reuses it across the chunk's KC taps: shared loads drop from K*RX to (K/KC)*(RX+KC-1) (~3x @KC=8).
// The rolling [KC][CB] dwp keeps smem small (2 blocks/SM up to K=127). The register window is
// clamped to SW-1 so the trailing partial chunk never reads OOB (those lanes feed kx>=K, unused).
template <int K, int RX, int CB, int DBT, int KC, int S, bool TrivialT, bool Causal = false>
__global__ void dw1d_dW_f32_r(const float *__restrict__ x, const float *__restrict__ v,
                              float *__restrict__ dW, int C, int D, int Dout, int Targ)
{
    constexpr int DB = DBT * RX;
    constexpr int SW = (DB - 1) * S + K;
    constexpr int XRLEN = (RX - 1) * S + KC; // union of x taps needed for one thread's KC-chunk
    extern __shared__ float smd[];
    float (*xw)[CB] = reinterpret_cast<float (*)[CB]>(smd);                   // [SW][CB]
    float (*vc)[CB] = reinterpret_cast<float (*)[CB]>(smd + SW * CB);         // [DB][CB]
    float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(smd + (SW + DB) * CB); // [KC][CB]

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = Causal ? K - 1 : K / 2;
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

template <int C, int DBF, int S, int KC = 16, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false>
static void dispatch_dW_f32_r(int k, const float *x, const float *v, float *dW, Dw1dExtents e, cudaStream_t stream = 0,
                              Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBF = dw1d_cbf(C);
            constexpr int DB = DBF * RX;
            constexpr int SW = (DB - 1) * S + K;
            constexpr int KCcap = (KC < K ? KC : K);                // never exceed K or the requested cap
            constexpr int KCc = (K > 121 && KCcap > 8) ? 8 : KCcap; // large K: KC=8 keeps 2 blocks/SM
            const int D = e.dwork, Dout = e.dout;
            dim3 b(CBF, DBF);
            // blockIdx.y indexes Dout-space here (unlike the dX/fused kernels, whose base is an
            // ipos), so size grid.y from Dout -- from D it would launch S x the blocks needed and
            // the surplus still pays the per-chunk global atomicAdd of zeros into dW.
            dim3 g((unsigned)e.lines, (Dout + DB - 1) / DB, C / CBF);
            const size_t smem = (size_t)(SW + DB + KCc) * CBF * sizeof(float);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, true, Causal>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, true, Causal><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, false, Causal>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_f32_r<K, RX, CBF, DBF, KCc, S, false, Causal><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t);
            }
        }
        else
            dispatch_dW_f32_r<C, DBF, S, KC, K + 2, Khi, Causal>(k, x, v, dW, e, stream, axis);
    }
}

// ---- dX, dedicated gather kernel (replaces the old "forward conv of v with reversed
// weights" trick) ------------------------------------------------------------
// Every (opos,kx) pair maps to exactly ONE ipos=opos*S+kx-r, a function not a relation, so dX
// can be gathered directly from a v window without ever touching x or a reversed-weight copy
// of w. At S=1 (hardcoded by the dispatcher below; the kernel stays generic over S) this
// collapses to the textbook sum_kx v[ipos-kx+r]*w[kx], addressed through the v window below.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, bool Causal = false>
__global__ void dw1d_dX_f32(const float *__restrict__ w, const float *__restrict__ v,
                            float *__restrict__ dX, int C, int D, int Dout, int Targ)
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
    constexpr int r = Causal ? K - 1 : K / 2;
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

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, bool Causal = false>
static void dispatch_dX_f32(int k, const float *w, const float *v, float *dX, Dw1dExtents e,
                            cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W)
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
                dw1d_dX_f32<K, RX, CBF, DBF, S, true, Causal><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t);
            else
                dw1d_dX_f32<K, RX, CBF, DBF, S, false, Causal><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t);
        }
        else
            dispatch_dX_f32<C, DBF, S, K + 2, Khi, Causal>(k, w, v, dX, e, stream, axis);
    }
}

template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, bool Causal = false>
static void dispatch_dX_f32_c(int dbf, int k, const float *w, const float *v, float *dX, Dw1dExtents e,
                              cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dX_f32<C, DBF, S, Klo, Khi, Causal>(k, w, v, dX, e, stream, axis);
        else
            dispatch_dX_f32_c<C, Klo, Khi, S, DBF + 1, DBFhi, Causal>(dbf, k, w, v, dX, e, stream, axis);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, bool Causal = false>
static void dispatch_dX_f32_cwalk_ext(int c, int k, const float *w, const float *v, float *dX,
                                      Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
        dispatch_dX_f32_c<3, Klo, Khi, S, 1, TX, Causal>(dbf, k, w, v, dX, e, stream, axis);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            // dw1d_dX_f32 tiles blockIdx.y over the D (ipos) space, not Dout -- size DBF off
            // e.dwork so DB isn't ~S x too small under stride (was e.dout, inflating grid.y).
            const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
            dispatch_dX_f32_c<C, Klo, Khi, S, 1, TX, Causal>(dbf, k, w, v, dX, e, stream, axis);
        }
        else
            dispatch_dX_f32_cwalk_ext<Klo, Khi, S, C + DW1D_C_STEP, Chi, Causal>(c, k, w, v, dX, e, stream, axis);
    }
}

template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_dX_f32_causal_cwalk_ext(int c, int k, const float *w, const float *v, float *dX,
                                             Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_dX_f32_cwalk_ext<Klo, Khi, S, C, Chi, true>(c, k, w, v, dX, e, stream, axis);
}

// Any-shape entry; spatial[] convention as in dispatch_smem_f32_ext (dw_1d.cuh).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_dX_f32_ext(int c, const int *spatial, int rank, int k, const float *w, const float *v,
                                float *dX, int N, cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_dX_f32_cwalk_ext<Klo, Khi, 1, C, Chi>(c, k, w, v, dX, e, stream, axis);
    else if (s == 2)
        dispatch_dX_f32_cwalk_ext<Klo, Khi, 2, C, Chi>(c, k, w, v, dX, e, stream, axis);
    else if (s == 3)
        dispatch_dX_f32_cwalk_ext<Klo, Khi, 3, C, Chi>(c, k, w, v, dX, e, stream, axis);
    else
        dispatch_dX_f32_cwalk_ext<Klo, Khi, 4, C, Chi>(c, k, w, v, dX, e, stream, axis);
}

// ---- runtime (c,d,k) dispatch walks (mirror dw_1d.cuh) ----------------------
// The dispatch_{fused_back_f32,dW_f32_r} above are the innermost K-walk (templated on
// <C,D,...>, like dw_1d.cuh's dispatch_smem_f32_cd). Wrap them in a D-walk then a C-walk
// so the caller passes only the runtime shape (c,d,k), exactly like dispatch_smem_f32.
// K is selected at runtime by the recursive compile-time walk over odd K in [Klo,Khi].

// -- fused (dX + dW in one pass) --
// D is NOT a template parameter (that would need ~126 instantiations); instead walk the
// per-block tile count DBF = dw1d_dbf(Dout, RX) in [1, TX] and pass D as a runtime arg, exactly
// like the forward dispatch_smem_f32_c. grid.y is ceil-divided so any D is covered.
template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX>
static void dispatch_fused_back_f32_c(int dbf, int k, const float *x, const float *w, const float *v,
                                      float *dW, float *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                      Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_fused_back_f32<C, DBF, S, Klo, Khi>(k, x, w, v, dW, dX, e, stream, axis);
        else
            dispatch_fused_back_f32_c<C, Klo, Khi, S, DBF + 1, DBFhi>(dbf, k, x, w, v, dW, dX, e, stream, axis);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_fused_back_f32_cwalk_ext(int c, int k, const float *x, const float *w, const float *v,
                                              float *dW, float *dX, Dw1dExtents e, cudaStream_t stream,
                                              Dw1dAxis axis)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
        dispatch_fused_back_f32_c<3, Klo, Khi, S>(dbf, k, x, w, v, dW, dX, e, stream, axis);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            // dw1d_fused_back_f32 tiles blockIdx.y over the D (ipos) space, not Dout -- size DBF
            // off e.dwork (was e.dout, which under stride inflated grid.y by ~S x).
            const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
            dispatch_fused_back_f32_c<C, Klo, Khi, S>(dbf, k, x, w, v, dW, dX, e, stream, axis);
        }
        else
            dispatch_fused_back_f32_cwalk_ext<Klo, Khi, S, C + DW1D_C_STEP, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    }
}

// Any-shape entry; spatial[] convention as in dispatch_smem_f32_ext (dw_1d.cuh).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_fused_back_f32_ext(int c, const int *spatial, int rank, int k, const float *x,
                                        const float *w, const float *v, float *dW, float *dX, int N,
                                        cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_fused_back_f32_cwalk_ext<Klo, Khi, 1, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    else if (s == 2)
        dispatch_fused_back_f32_cwalk_ext<Klo, Khi, 2, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    else if (s == 3)
        dispatch_fused_back_f32_cwalk_ext<Klo, Khi, 3, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    else
        dispatch_fused_back_f32_cwalk_ext<Klo, Khi, 4, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
}

// -- register-tiled split-K dW (the tuned dW half; adaptive KC baked into the K-walk) --
template <int C, int Klo, int Khi, int S, int KC = 16, int DBF = 1, int DBFhi = TX, bool Causal = false>
static void dispatch_dW_f32_r_c(int dbf, int k, const float *x, const float *v, float *dW, Dw1dExtents e,
                                cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dW_f32_r<C, DBF, S, KC, Klo, Khi, Causal>(k, x, v, dW, e, stream, axis);
        else
            dispatch_dW_f32_r_c<C, Klo, Khi, S, KC, DBF + 1, DBFhi, Causal>(dbf, k, x, v, dW, e, stream, axis);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int KC, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, bool Causal = false>
static void dispatch_dW_f32_r_cwalk_ext(int c, int k, const float *x, const float *v, float *dW,
                                        Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    if (c == 3)
    {
        const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
        dispatch_dW_f32_r_c<3, Klo, Khi, S, KC, 1, TX, Causal>(dbf, k, x, v, dW, e, stream, axis);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_dW_f32_r_c<C, Klo, Khi, S, KC, 1, TX, Causal>(dbf, k, x, v, dW, e, stream, axis);
        }
        else
            dispatch_dW_f32_r_cwalk_ext<Klo, Khi, S, KC, C + DW1D_C_STEP, Chi, Causal>(c, k, x, v, dW, e, stream, axis);
    }
}

template <int Klo, int Khi, int S, int KC, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_dW_f32_r_causal_cwalk_ext(int c, int k, const float *x, const float *v, float *dW,
                                               Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_dW_f32_r_cwalk_ext<Klo, Khi, S, KC, C, Chi, true>(c, k, x, v, dW, e, stream, axis);
}

// Any-shape entry; spatial[] convention as in dispatch_smem_f32_ext (dw_1d.cuh).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int KC = 16, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static void dispatch_dW_f32_r_ext(int c, const int *spatial, int rank, int k, const float *x, const float *v,
                                  float *dW, int N, cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_dW_f32_r_cwalk_ext<Klo, Khi, 1, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
    else if (s == 2)
        dispatch_dW_f32_r_cwalk_ext<Klo, Khi, 2, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
    else if (s == 3)
        dispatch_dW_f32_r_cwalk_ext<Klo, Khi, 3, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
    else
        dispatch_dW_f32_r_cwalk_ext<Klo, Khi, 4, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
}

// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination for each of the
// 3 f32 backward kernel families (fused/dW_r/dX), plus the extern decls and _mt routers
// below (needed by dispatch_back_f32 right below), all in one generated header.
#include "dw_1d_back_slices_f32.gen.cuh"

// ---- combined backward: pick the envelope winner by K (see dw_1d_back.md) ----------
// Analysis envelope: the FUSED path (dX + dW in one pass, v loaded once, ~3x traffic) wins
// K<=35; the SEPARATE path (dedicated dX gather kernel + register-tiled split-K dW, ~4x
// traffic) wins K>=39. Crossover ~37. dX no longer needs a reversed-weight preprocessing
// pass -- it gathers directly from v and w (see dw1d_dX_f32).

#ifndef DW1D_BACK_FUSED_KHI
#define DW1D_BACK_FUSED_KHI 37 // fused for K<=37, separate above (dw_1d_back.md envelope: fused<=35, sep>=39)
#endif

// One entry point that computes BOTH grads (dX, dW) from x, w and the upstream grad v, picking
// the right kernel by K. Argument order mirrors the forward routers: (c,d,k, ...tensors, N, stream).
// zero=true memsets dW first; callers that accumulate dW across several launches (e.g. the
// slab-blocked fused separable backward) zero it once themselves and pass zero=false. `s`
// (stride, restricted to {1,2,3,4}) defaults to 1 so existing callers keep compiling unchanged.
static inline void dispatch_back_f32(int c, int d, int k, const float *x, const float *w,
                                     float *dX, float *dW, const float *v, int N, cudaStream_t stream = 0,
                                     Dw1dAxis axis = Dw1dAxis::W, bool zero = true, bool use_3d = false, int s = 1)
{
    // Both dW paths (fused and register-tiled split-K) atomicAdd their per-block partials into dW, so dW must start at zero.
    if (zero)
        cudaMemsetAsync(dW, 0, (size_t)k * c * sizeof(float), stream);

    if (k <= DW1D_BACK_FUSED_KHI)
    {
        dispatch_fused_back_f32_mt(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d, s);
    }
    else
    {
        dispatch_dX_f32_mt(c, d, k, w, v, dX, N, stream, axis, use_3d, s); // dedicated gather kernel, no weight reversal needed
        dispatch_dW_f32_r_mt(c, d, k, x, v, dW, N, stream, axis, use_3d, s);
    }
}

// Any-shape twin of dispatch_back_f32, still on the SLICE routers (so it keeps the parallel-build
// split). `spatial` is the x/dX extents in memory order; v lives in the Dout-space of `axis`.
static inline void dispatch_back_f32_shaped(int c, const int *spatial, int rank, int k, const float *x,
                                            const float *w, float *dX, float *dW, const float *v, int N,
                                            cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W,
                                            bool zero = true, int s = 1)
{
    if (zero)
        cudaMemsetAsync(dW, 0, (size_t)k * c * sizeof(float), stream);

    if (k <= DW1D_BACK_FUSED_KHI)
    {
        dispatch_fused_back_f32_mt_ext(c, spatial, rank, k, x, w, v, dW, dX, N, stream, axis, s);
    }
    else
    {
        dispatch_dX_f32_mt_ext(c, spatial, rank, k, w, v, dX, N, stream, axis, s);
        dispatch_dW_f32_r_mt_ext(c, spatial, rank, k, x, v, dW, N, stream, axis, s);
    }
}

// Any-shape twin of dispatch_back_f32, on the header-only _ext entries (no slices), so a caller
// that needs non-square/strided passes can reach the same K envelope in a single TU.
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int Cc = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static inline void dispatch_back_f32_ext(int c, const int *spatial, int rank, int k, const float *x,
                                         const float *w, float *dX, float *dW, const float *v, int N,
                                         cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W,
                                         bool zero = true, int s = 1)
{
    if (zero)
        cudaMemsetAsync(dW, 0, (size_t)k * c * sizeof(float), stream);

    if (k <= DW1D_BACK_FUSED_KHI)
    {
        dispatch_fused_back_f32_ext<Klo, Khi, Cc, Chi>(c, spatial, rank, k, x, w, v, dW, dX, N, stream, axis, s);
    }
    else
    {
        dispatch_dX_f32_ext<Klo, Khi, Cc, Chi>(c, spatial, rank, k, w, v, dX, N, stream, axis, s);
        dispatch_dW_f32_r_ext<Klo, Khi, 16, Cc, Chi>(c, spatial, rank, k, x, v, dW, N, stream, axis, s);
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
// v-window-only decomposition (no x-halo, x read as a per-thread register), same as the f32
// fused kernel above -- generic over S (hardcoded to 1 by the dispatcher below).
//
// One line per block, unmodified -- bit-identical to the pre-coarsening kernel. KEPT alongside
// the coarsened variant below for the same reason as dw1d_fused_back_f32_single (see its
// comment): the coarsened kernel's loop+launch_bounds regress large-K, S=2 codegen even at G==1.
// The dispatcher only calls this variant when G==1.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E>
__global__ void dw1d_fused_back_h2_single(const E *__restrict__ x, const E *__restrict__ w,
                                          const E *__restrict__ v, float *__restrict__ dW,
                                          E *__restrict__ dX, int C, int D, int Dout, int Targ)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    P(*sv)
    [CB] = reinterpret_cast<P(*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
    // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an 8-byte stride -> 2-way
    // bank conflicts (2*ch); separate float planes are bank=ch, conflict-free. Same bytes as float2[K][CB].
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB);          // [K][CB]
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = K / 2;
    const int Ch = C / 2;                         // half2-channels
    const int ch = threadIdx.x;                   // half2-channel within block
    const int c = blockIdx.z * CB + ch;           // global half2-channel
    const int tx = threadIdx.y;                   // col-subtile within block
    const int base = blockIdx.y * DB;             // first ipos (D-space) this block owns
    const long long line = (long long)blockIdx.x; // folded non-working dims (leading*T + trailing); on grid.x
    const long long leadingIdx = line / T;        // W (T=1): folded (n,row); H (T=D): n
    const long long trailingIdx = line % T;       // W (T=1): 0;              H (T=D): col

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *w2 = reinterpret_cast<const P *>(w);
    const P *v2 = reinterpret_cast<const P *>(v);
    P *dX2 = reinterpret_cast<P *>(dX);

    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation
    for (int s = tx; s < VW; s += blockDim.y)
    {
        const int opos = oposLo + s;
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v2[((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c] : Tr::zero();
    }
    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f;
        dwy[s][ch] = 0.f;
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 acc[RX]; // dX accumulators (output-stationary)
    float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
    {
        acc[rx] = make_float2(0.f, 0.f);
        const int ipos = base + oc0 + rx;
        xq[rx] = (ipos < D) ? Tr::to_f2(x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c]) : make_float2(0.f, 0.f);
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j)
    {
        if constexpr (S == 1)
        {
            const int kx = j;
            const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
            float2 dwsum = make_float2(0.f, 0.f); // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
            for (int rx = 0; rx < RX; ++rx)
            {
                const int opos = base + oc0 + rx + r - kx;
                const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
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
                    const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
                    const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
                    acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                    acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                    atomicAdd(&dwx[kx][ch], vv.x * xq[rx].x); // no cross-rx kx sharing possible here
                    atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
                }
            }
        }
    }

    // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded trailing tile.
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
    __syncthreads(); // all threads' dwx/dwy atomicAdds above must land before the flush reads them
    for (int s = tx; s < K; s += blockDim.y)
    {
        atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]); // fp32 scratch, real channel 2*c
        atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
    }
}

// Coarsened (G>1) variant of the kernel above (see dw1d_fused_back_f32's coarsened-kernel comment
// for the rationale). Only ever launched for G>1 (D<=32); G==1 uses
// dw1d_fused_back_h2_single above instead (see its comment for why: avoids a measured large-K,
// S=2 regression from this kernel's loop+launch_bounds). Same size-conditional
// __launch_bounds__ reasoning as the f32 kernel applies (see its comment) -- strict cap only at
// the large CB*DBT=512 case, permissive elsewhere; in practice dead code today since G>1 only
// launches at small CB*DBT.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E>
__launch_bounds__(CB *DBT, (CB * DBT > 256 ? 1 : 4))
    __global__ void dw1d_fused_back_h2(const E *__restrict__ x, const E *__restrict__ w,
                                       const E *__restrict__ v, float *__restrict__ dW,
                                       E *__restrict__ dX, int C, int D, int Dout, int Targ,
                                       long long NLines, int G)
{
    using Tr = Dw1dPair<E>;
    using P = typename Tr::P;
    constexpr int DB = DBT * RX;
    constexpr int JMAX = (K + S - 1) / S;
    constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
    extern __shared__ float smf[];
    P(*sv)
    [CB] = reinterpret_cast<P(*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
    // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an 8-byte stride -> 2-way
    // bank conflicts (2*ch); separate float planes are bank=ch, conflict-free. Same bytes as float2[K][CB].
    float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB);          // [K][CB] (accumulated across this block's G lines)
    float (*dwy)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ; // int, not long long: see the divide-width note in dw1d_f32
    const int r = K / 2;
    const int Ch = C / 2;                              // half2-channels
    const int ch = threadIdx.x;                        // half2-channel within block
    const int c = blockIdx.z * CB + ch;                // global half2-channel
    const int tx = threadIdx.y;                        // col-subtile within block
    const int base = blockIdx.y * DB;                  // first ipos (D-space) this block owns
    const long long line0 = (long long)blockIdx.x * G; // first of this block's G lines, on grid.x
    const int oc0 = tx * RX;
    const int oposLo = (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation

    const P *x2 = reinterpret_cast<const P *>(x);
    const P *w2 = reinterpret_cast<const P *>(w);
    const P *v2 = reinterpret_cast<const P *>(v);
    P *dX2 = reinterpret_cast<P *>(dX);

    for (int s = tx; s < K; s += blockDim.y)
    {
        dwx[s][ch] = 0.f; // zeroed once; every g below accumulates into it (no per-line flush)
        dwy[s][ch] = 0.f;
    }

    for (int g = 0; g < G; ++g)
    {
        const long long line = line0 + g;
        const bool lineValid = line < NLines; // last block may own fewer than G lines
        const long long leadingIdx = lineValid ? line / T : 0;
        const long long trailingIdx = lineValid ? line % T : 0;

        for (int s = tx; s < VW; s += blockDim.y)
        {
            const int opos = oposLo + s;
            sv[s][ch] = (lineValid && opos >= 0 && opos < Dout) ? v2[((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c] : Tr::zero();
        }
        __syncthreads(); // RAW for sv (+ dwx/dwy zero on g==0); also the WAR barrier for the PREVIOUS g's sv reads

        float2 acc[RX]; // dX accumulators (output-stationary)
        float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
        {
            acc[rx] = make_float2(0.f, 0.f);
            const int ipos = base + oc0 + rx;
            xq[rx] = (lineValid && ipos < D) ? Tr::to_f2(x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c]) : make_float2(0.f, 0.f);
        }

#pragma unroll
        for (int j = 0; j < JMAX; ++j)
        {
            if constexpr (S == 1)
            {
                const int kx = j;
                const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
                float2 dwsum = make_float2(0.f, 0.f); // batch the RX contributions into one atomicAdd (rq=0 -> shared kx)
#pragma unroll
                for (int rx = 0; rx < RX; ++rx)
                {
                    const int opos = base + oc0 + rx + r - kx;
                    const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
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
                        const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
                        const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
                        acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
                        acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
                        atomicAdd(&dwx[kx][ch], vv.x * xq[rx].x); // no cross-rx kx sharing possible here
                        atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
                    }
                }
            }
        }

        // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded trailing tile.
        if (lineValid)
        {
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
        __syncthreads(); // all reads of sv (+ dX writes) must finish before the next g overwrites sv;
                         // for the LAST g this is also the RAW barrier the flush below needs.
    }

    for (int s = tx; s < K; s += blockDim.y)
    {
        atomicAdd(&dW[(long long)s * C + 2 * c], dwx[s][ch]); // fp32 scratch, real channel 2*c
        atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
    }
}

// ---- B3) register-tiled dW (the winner) — h2 I/O, float2 accum -------------
// Same idea as dw1d_dW_f32_r: per kx-chunk, stage the x sub-window into REGISTERS once
// (as float2, converted from the half2 smem) and reuse across the chunk's KC taps, so
// shared LOADS drop from K*RX to (K/KC)*(RX+KC-1). The rolling [KC][CB] SoA partial (see below)
// keeps smem small; v stays register-cached; the window index is clamped to SW-1.
template <int K, int RX, int CB, int DBT, int KC, int S, bool TrivialT, typename E, bool Causal = false>
__launch_bounds__(CB *DBT, 2) // guarantee >=2 blocks/SM (cap regs to 65536/(512*2)=64): the staged xr[]
    __global__ void dw1d_dW_h2_r(const E *__restrict__ x, const E *__restrict__ v,
                                 float *__restrict__ dW, int C, int D, int Dout, int Targ)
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

    long long T;
    if constexpr (TrivialT)
        T = 1;
    else
        T = Targ;
    constexpr int r = Causal ? K - 1 : K / 2;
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
        vc2[s][ch] = (gcol < Dout) ? v2[((leadingIdx * Dout + gcol) * T + trailingIdx) * Ch + c] : Tr::zero();
    }
    __syncthreads();

    const int oc0 = tx * RX;
    float2 vreg[RX];
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
        vreg[rx] = Tr::to_f2(vc2[oc0 + rx][ch]);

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
}

// ---- launch dispatch (templated on <C,D,RX[,KC]>, runtime K walk; mirrors the f32 side) --

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E>
static void dispatch_fused_back_h2(int k, const E *x, const E *w, const E *v,
                                   float *dW, E *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                   Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (K <= Khi)
    {
        if (k == K)
        {
            constexpr int RX = dw1d_rx_for_s(S);
            constexpr int CBH = dw1d_cbh(C);
            constexpr int DB = DBF * RX;
            constexpr int JMAX = (K + S - 1) / S;
            constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
            const int D = e.dwork, Dout = e.dout;
            const int G = dw1d_back_g_for(D);
            dim3 b(CBH, DBF);
            const size_t smem = (size_t)(VW * CBH) * sizeof(typename Dw1dPair<E>::P) + (size_t)(K * CBH) * sizeof(float2);
            // G==1 routes to the untouched single-line kernel; also for K>=35,S!=1 even at G>1 --
            // see the f32 dispatcher's twin comment (same measured regression corner).
            if (G == 1 || (K >= 35 && S != 1))
            {
                dim3 gs((unsigned)e.lines, (D + DB - 1) / DB, (C / 2) / CBH);
                if (e.t == 1)
                {
                    cudaFuncSetAttribute(dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, true, E>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, true, E><<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t);
                }
                else
                {
                    cudaFuncSetAttribute(dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, false, E>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, false, E><<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t);
                }
                return;
            }
            dim3 g((unsigned)((e.lines + G - 1) / G), (D + DB - 1) / DB, (C / 2) / CBH);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, S, true, E>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, S, true, E><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines, G);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_fused_back_h2<K, RX, CBH, DBF, S, false, E>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_fused_back_h2<K, RX, CBH, DBF, S, false, E><<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines, G);
            }
        }
        else
            dispatch_fused_back_h2<C, DBF, S, K + 2, Khi>(k, x, w, v, dW, dX, e, stream, axis);
    }
}

template <int C, int DBF, int S, int KC = 16, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E, bool Causal = false>
static void dispatch_dW_h2_r(int k, const E *x, const E *v, float *dW, Dw1dExtents e, cudaStream_t stream = 0,
                             Dw1dAxis axis = Dw1dAxis::W)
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
            constexpr int budget = 50176; // per-block smem target for a 2-block SM (~100KB minus reserve)
            constexpr int KCsmem = (budget - winB) / (int)(CBH * sizeof(float2));
            constexpr int KCreg = 10; // register-driven 2-block cap for xr[] (RX=8)
            constexpr int KClim = KCsmem < KCreg ? KCsmem : KCreg;
            constexpr int KCcap = (KC < K ? KC : K); // never exceed the requested cap or K
            constexpr int KCc = KClim < 1 ? 1 : (KClim < KCcap ? KClim : KCcap);
            const int D = e.dwork, Dout = e.dout;
            dim3 b(CBH, DBF);
            // grid.y from Dout, not D: blockIdx.y is a Dout-space index (see dw1d_dW_f32_r).
            dim3 g((unsigned)e.lines, (Dout + DB - 1) / DB, (C / 2) / CBH);
            const size_t smem = (size_t)((SW + DB) * CBH) * sizeof(typename Dw1dPair<E>::P) + (size_t)(KCc * CBH) * sizeof(float2);
            if (e.t == 1)
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, true, E, Causal>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, true, E, Causal><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t);
            }
            else
            {
                cudaFuncSetAttribute(dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, false, E, Causal>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                dw1d_dW_h2_r<K, RX, CBH, DBF, KCc, S, false, E, Causal><<<g, b, smem, stream>>>(x, v, dW, C, D, Dout, e.t);
            }
        }
        else
            dispatch_dW_h2_r<C, DBF, S, KC, K + 2, Khi, E, Causal>(k, x, v, dW, e, stream, axis);
    }
}

// ---- dX, dedicated gather kernel, h2 (see dw1d_dX_f32 for the derivation) ---------------
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E, bool Causal = false>
__global__ void dw1d_dX_h2(const E *__restrict__ w, const E *__restrict__ v,
                           E *__restrict__ dX, int C, int D, int Dout, int Targ)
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
    constexpr int r = Causal ? K - 1 : K / 2;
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
        sv[s][ch] = (opos >= 0 && opos < Dout) ? v2[((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c] : Tr::zero();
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

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX, typename E, bool Causal = false>
static void dispatch_dX_h2(int k, const E *w, const E *v, E *dX, Dw1dExtents e,
                           cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W)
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
                dw1d_dX_h2<K, RX, CBH, DBF, S, true, E, Causal><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t);
            else
                dw1d_dX_h2<K, RX, CBH, DBF, S, false, E, Causal><<<g, b, 0, stream>>>(w, v, dX, C, D, Dout, e.t);
        }
        else
            dispatch_dX_h2<C, DBF, S, K + 2, Khi, E, Causal>(k, w, v, dX, e, stream, axis);
    }
}

template <int S, bool TrivialT, bool DoDX, bool DoDW, typename E, bool Causal = false>
__global__ void dw1d_back_scalar_c3(const E *__restrict__ x, const E *__restrict__ w,
                                    const E *__restrict__ v, float *__restrict__ dW,
                                    E *__restrict__ dX, int K, int D, int Dout, int Targ)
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
                    const int source = pos + (Causal ? K - 1 : K / 2) - kx;
                    if (source >= 0 && source % S == 0 && source / S < Dout)
                        acc = fmaf(Dw1dPair<E>::to_f(v[vbase + (long long)(source / S) * pitch]),
                                   Dw1dPair<E>::to_f(w[kx * 3 + ch]), acc);
                }
                dX[xbase + (long long)pos * pitch] = Dw1dPair<E>::from_f(acc);
            }
        }
        if constexpr (DoDW)
        {
            if (pos < Dout)
            {
                const float vv = Dw1dPair<E>::to_f(v[vbase + (long long)pos * pitch]);
                for (int kx = 0; kx < K; ++kx)
                {
                    const int source = pos * S + kx - (Causal ? K - 1 : K / 2);
                    if (source >= 0 && source < D)
                        atomicAdd(&dwp[kx * 3 + ch], vv * Dw1dPair<E>::to_f(x[xbase + (long long)source * pitch]));
                }
            }
        }
    }

    if constexpr (DoDW)
    {
        __syncthreads();
        for (int kx = threadIdx.y; kx < K; kx += blockDim.y)
            atomicAdd(&dW[kx * 3 + ch], dwp[kx * 3 + ch]);
    }
}

template <int S, bool DoDX, bool DoDW, typename E, bool Causal = false>
static void dispatch_back_scalar_c3(int k, const E *x, const E *w, const E *v, float *dW,
                                    E *dX, Dw1dExtents e, cudaStream_t stream)
{
    constexpr int RX = dw1d_rx_for_s(S);
    const int extent = DoDX ? e.dwork : e.dout;
    const int dbf = dw1d_dbf(extent, RX);
    const int db = dbf * RX;
    dim3 grid((unsigned)e.lines, (extent + db - 1) / db);
    dim3 block(3, dbf);
    const size_t smem = DoDW ? (size_t)k * 3 * sizeof(float) : 0;
    if (e.t == 1)
        dw1d_back_scalar_c3<S, true, DoDX, DoDW, E, Causal><<<grid, block, smem, stream>>>(x, w, v, dW, dX, k, e.dwork, e.dout, e.t);
    else
        dw1d_back_scalar_c3<S, false, DoDX, DoDW, E, Causal><<<grid, block, smem, stream>>>(x, w, v, dW, dX, k, e.dwork, e.dout, e.t);
}

template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, typename E, bool Causal = false>
static void dispatch_dX_h2_c(int dbf, int k, const E *w, const E *v, E *dX, Dw1dExtents e,
                             cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dX_h2<C, DBF, S, Klo, Khi, E, Causal>(k, w, v, dX, e, stream, axis);
        else
            dispatch_dX_h2_c<C, Klo, Khi, S, DBF + 1, DBFhi, E, Causal>(dbf, k, w, v, dX, e, stream, axis);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E, bool Causal = false>
static void dispatch_dX_h2_cwalk_ext(int c, int k, const E *w, const E *v, E *dX,
                                     Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    if (c == 3)
    {
        dispatch_back_scalar_c3<S, true, false, E, Causal>(k, v, w, v, nullptr, dX, e, stream);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            // see the f32 dispatch_dX_f32_cwalk_ext twin: size off e.dwork (D-space), not Dout.
            const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
            dispatch_dX_h2_c<C, Klo, Khi, S, 1, TX, E, Causal>(dbf, k, w, v, dX, e, stream, axis);
        }
        else
            dispatch_dX_h2_cwalk_ext<Klo, Khi, S, C + DW1D_C_STEP, Chi, E, Causal>(c, k, w, v, dX, e, stream, axis);
    }
}

template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_dX_h2_causal_cwalk_ext(int c, int k, const E *w, const E *v, E *dX,
                                            Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_dX_h2_cwalk_ext<Klo, Khi, S, C, Chi, E, true>(c, k, w, v, dX, e, stream, axis);
}

// Any-shape entry; spatial[] convention as in dispatch_smem_f32_ext (dw_1d.cuh).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_dX_h2_ext(int c, const int *spatial, int rank, int k, const E *w, const E *v,
                               E *dX, int N, cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_dX_h2_cwalk_ext<Klo, Khi, 1, C, Chi>(c, k, w, v, dX, e, stream, axis);
    else if (s == 2)
        dispatch_dX_h2_cwalk_ext<Klo, Khi, 2, C, Chi>(c, k, w, v, dX, e, stream, axis);
    else if (s == 3)
        dispatch_dX_h2_cwalk_ext<Klo, Khi, 3, C, Chi>(c, k, w, v, dX, e, stream, axis);
    else
        dispatch_dX_h2_cwalk_ext<Klo, Khi, 4, C, Chi>(c, k, w, v, dX, e, stream, axis);
}

// ---- runtime (c,d,k) dispatch walks (mirror the f32 backward side) ----------
// dispatch_{fused_back_h2,dW_h2_r} above are the innermost K-walk (templated on <C,D,...>).
// Wrap them in a D-walk then a C-walk so the caller passes only the runtime shape (c,d,k),
// exactly like dispatch_{fused_back_f32,dW_f32_r}_rt on the f32 side.

// -- fused (dX + dW in one pass) -- (walk DBF, D runtime; mirrors the f32 backward side)
template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX, typename E>
static void dispatch_fused_back_h2_c(int dbf, int k, const E *x, const E *w, const E *v,
                                     float *dW, E *dX, Dw1dExtents e, cudaStream_t stream = 0,
                                     Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_fused_back_h2<C, DBF, S, Klo, Khi>(k, x, w, v, dW, dX, e, stream, axis);
        else
            dispatch_fused_back_h2_c<C, Klo, Khi, S, DBF + 1, DBFhi>(dbf, k, x, w, v, dW, dX, e, stream, axis);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_fused_back_h2_cwalk_ext(int c, int k, const E *x, const E *w, const E *v,
                                             float *dW, E *dX, Dw1dExtents e, cudaStream_t stream,
                                             Dw1dAxis axis)
{
    if (c == 3)
    {
        dispatch_back_scalar_c3<S, true, true>(k, x, w, v, dW, dX, e, stream);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            // see the f32 dispatch_fused_back_f32_cwalk_ext twin: size off e.dwork (D-space).
            const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
            dispatch_fused_back_h2_c<C, Klo, Khi, S>(dbf, k, x, w, v, dW, dX, e, stream, axis);
        }
        else
            dispatch_fused_back_h2_cwalk_ext<Klo, Khi, S, C + DW1D_C_STEP, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    }
}

// Any-shape entry; spatial[] convention as in dispatch_smem_f32_ext (dw_1d.cuh).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_fused_back_h2_ext(int c, const int *spatial, int rank, int k, const E *x,
                                       const E *w, const E *v, float *dW, E *dX, int N,
                                       cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_fused_back_h2_cwalk_ext<Klo, Khi, 1, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    else if (s == 2)
        dispatch_fused_back_h2_cwalk_ext<Klo, Khi, 2, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    else if (s == 3)
        dispatch_fused_back_h2_cwalk_ext<Klo, Khi, 3, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
    else
        dispatch_fused_back_h2_cwalk_ext<Klo, Khi, 4, C, Chi>(c, k, x, w, v, dW, dX, e, stream, axis);
}

// -- register-tiled split-K dW (adaptive KC baked into the K-walk) --
template <int C, int Klo, int Khi, int S, int KC = 16, int DBF = 1, int DBFhi = TX, typename E, bool Causal = false>
static void dispatch_dW_h2_r_c(int dbf, int k, const E *x, const E *v, float *dW, Dw1dExtents e, cudaStream_t stream = 0,
                               Dw1dAxis axis = Dw1dAxis::W)
{
    if constexpr (DBF <= DBFhi)
    {
        if (dbf == DBF)
            dispatch_dW_h2_r<C, DBF, S, KC, Klo, Khi, E, Causal>(k, x, v, dW, e, stream, axis);
        else
            dispatch_dW_h2_r_c<C, Klo, Khi, S, KC, DBF + 1, DBFhi, E, Causal>(dbf, k, x, v, dW, e, stream, axis);
    }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived RX and Dout.
template <int Klo, int Khi, int S, int KC, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E, bool Causal = false>
static void dispatch_dW_h2_r_cwalk_ext(int c, int k, const E *x, const E *v, float *dW,
                                       Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    if (c == 3)
    {
        dispatch_back_scalar_c3<S, false, true, E, Causal>(k, x, v, v, dW, nullptr, e, stream);
        return;
    }
    if constexpr (C <= Chi)
    {
        if (c == C)
        {
            const int dbf = dw1d_dbf(e.dout, dw1d_rx_for_s(S));
            dispatch_dW_h2_r_c<C, Klo, Khi, S, KC, 1, TX, E, Causal>(dbf, k, x, v, dW, e, stream, axis);
        }
        else
            dispatch_dW_h2_r_cwalk_ext<Klo, Khi, S, KC, C + DW1D_C_STEP, Chi, E, Causal>(c, k, x, v, dW, e, stream, axis);
    }
}

template <int Klo, int Khi, int S, int KC, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_dW_h2_r_causal_cwalk_ext(int c, int k, const E *x, const E *v, float *dW,
                                              Dw1dExtents e, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_dW_h2_r_cwalk_ext<Klo, Khi, S, KC, C, Chi, E, true>(c, k, x, v, dW, e, stream, axis);
}

// Any-shape entry; spatial[] convention as in dispatch_smem_f32_ext (dw_1d.cuh).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int KC = 16, int C = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static void dispatch_dW_h2_r_ext(int c, const int *spatial, int rank, int k, const E *x, const E *v,
                                 float *dW, int N, cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    const Dw1dExtents e = dw1d_extents(spatial, rank, (int)axis, s, N);
    if (s == 1)
        dispatch_dW_h2_r_cwalk_ext<Klo, Khi, 1, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
    else if (s == 2)
        dispatch_dW_h2_r_cwalk_ext<Klo, Khi, 2, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
    else if (s == 3)
        dispatch_dW_h2_r_cwalk_ext<Klo, Khi, 3, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
    else
        dispatch_dW_h2_r_cwalk_ext<Klo, Khi, 4, KC, C, Chi>(c, k, x, v, dW, e, stream, axis);
}

// ---- combined h2 backward: envelope by K, fp32-scratch dW then down-convert -------
template <typename E>
static __global__ void dw1d_cast_f32_to(const float *__restrict__ src, E *__restrict__ dst, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = Dw1dPair<E>::from_f(src[i]);
}

#ifndef DW1D_BACK_H2_FUSED_KHI
#define DW1D_BACK_H2_FUSED_KHI 31 // fused for K<=31, separate above (profiled on L4: crossover at K~33,
                                  // where the register-tiled dW + separate dX starts to win over fused)
#endif

// gen_slices.py generates one slice_*.cu per (K-bucket, stride) combination for each of the
// 6 backward kernel families (fused/dW_r/dX x f32/h2), plus the extern decls and _mt routers
// below, all in one generated header (see kernels/dw_1d.cuh's forward-side comment for why
// stride needs its own split, not just K).
#include "dw_1d_back_slices_h2.gen.cuh"

// Core runtime-shape h2 backward: writes the fp16 dX and ACCUMULATES the split-K dW partials into
// the caller-owned fp32 accumulator dWf (via atomicAdd; the caller must zero it first). Does NOT
// allocate/zero/cast dWf. Envelope by K (fused dX+dW for small K, else separate), as f32. Shared by
// the standalone wrapper dispatch_back_h2_mt (which owns dWf and casts it to fp16 dW) and the fused
// W->H backward (which owns per-tap-set fp32 accumulators across slabs and casts once at the end).
template <typename E>
static inline void dispatch_back_h2_accum(int c, int d, int k, const E *x, const E *w,
                                          E *dX, float *dWf, const E *v, int N, cudaStream_t stream = 0,
                                          Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false, int s = 1)
{
    if (k <= DW1D_BACK_H2_FUSED_KHI)
    {
        dispatch_fused_back_h2_mt(c, d, k, x, w, v, dWf, dX, N, stream, axis, use_3d, s);
    }
    else
    {
        dispatch_dX_h2_mt(c, d, k, w, v, dX, N, stream, axis, use_3d, s); // dedicated gather kernel, no weight reversal needed
        dispatch_dW_h2_r_mt(c, d, k, x, v, dWf, N, stream, axis, use_3d, s);
    }
}

// Any-shape twin of dispatch_back_h2_accum, still on the SLICE routers.
template <typename E>
static inline void dispatch_back_h2_accum_shaped(int c, const int *spatial, int rank, int k, const E *x,
                                                 const E *w, E *dX, float *dWf, const E *v, int N,
                                                 cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    if (k <= DW1D_BACK_H2_FUSED_KHI)
    {
        dispatch_fused_back_h2_mt_ext(c, spatial, rank, k, x, w, v, dWf, dX, N, stream, axis, s);
    }
    else
    {
        dispatch_dX_h2_mt_ext(c, spatial, rank, k, w, v, dX, N, stream, axis, s);
        dispatch_dW_h2_r_mt_ext(c, spatial, rank, k, x, v, dWf, N, stream, axis, s);
    }
}

// Any-shape twin of dispatch_back_h2_accum, on the header-only _ext entries (no slices).
template <int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int Cc = DW1D_C_STEP, int Chi = DW1D_C_MAX, typename E>
static inline void dispatch_back_h2_accum_ext(int c, const int *spatial, int rank, int k, const E *x,
                                              const E *w, E *dX, float *dWf, const E *v, int N,
                                              cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    if (k <= DW1D_BACK_H2_FUSED_KHI)
    {
        dispatch_fused_back_h2_ext<Klo, Khi, Cc, Chi>(c, spatial, rank, k, x, w, v, dWf, dX, N, stream, axis, s);
    }
    else
    {
        dispatch_dX_h2_ext<Klo, Khi, Cc, Chi>(c, spatial, rank, k, w, v, dX, N, stream, axis, s);
        dispatch_dW_h2_r_ext<Klo, Khi, 16, Cc, Chi>(c, spatial, rank, k, x, v, dWf, N, stream, axis, s);
    }
}

// Runtime-shape combined h2 backward (mirrors dispatch_back_f32): BOTH grads (half dX, half
// dW) from half x, w and upstream grad v, taking only the runtime shape (c,d,k). Uses the
// slice routers above so the template tree is split across TUs. The dW split-K reduction runs
// into an fp32 scratch that is down-converted to fp16 at the end. Envelope by K, as f32.
template <typename E>
static inline void dispatch_back_h2_mt(int c, int d, int k, const E *x, const E *w,
                                       E *dX, E *dW, const E *v, int N, cudaStream_t stream = 0,
                                       Dw1dAxis axis = Dw1dAxis::W, bool use_3d = false, int s = 1)
{
    float *dWf = nullptr; // fp32 scratch for the split-K reduction
    cudaMallocAsync(&dWf, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)k * c * sizeof(float), stream);

    dispatch_back_h2_accum(c, d, k, x, w, dX, dWf, v, N, stream, axis, use_3d, s);

    const long long n = (long long)k * c;
    const int nthr2 = 256, nblk2 = (int)((n + nthr2 - 1) / nthr2);
    dw1d_cast_f32_to<<<nblk2, nthr2, 0, stream>>>(dWf, dW, n);
    cudaFreeAsync(dWf, stream);
}

// Any-shape twin of dispatch_back_h2_mt (owns the fp32 dW scratch and the fp16 down-convert).
template <typename E>
static inline void dispatch_back_h2_mt_shaped(int c, const int *spatial, int rank, int k, const E *x,
                                              const E *w, E *dX, E *dW, const E *v, int N,
                                              cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W, int s = 1)
{
    float *dWf = nullptr;
    cudaMallocAsync(&dWf, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)k * c * sizeof(float), stream);

    dispatch_back_h2_accum_shaped(c, spatial, rank, k, x, w, dX, dWf, v, N, stream, axis, s);

    const long long n = (long long)k * c;
    const int nthr2 = 256, nblk2 = (int)((n + nthr2 - 1) / nthr2);
    dw1d_cast_f32_to<<<nblk2, nthr2, 0, stream>>>(dWf, dW, n);
    cudaFreeAsync(dWf, stream);
}
