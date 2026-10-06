#pragma once

#include "../dw_1d_back.cuh"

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

// `spatial` is the x/dX extents in memory order; v lives in the Dout-space of `axis`.
static inline void dispatch_back_f32(int c, const int *spatial, int rank, int k, const float *x,
                                     const float *w, float *dX, float *dW, const float *v, int N,
                                     cudaStream_t stream = 0, Dw1dAxis axis = Dw1dAxis::W,
                                     bool zero = true, int s = 1)
{
    if (zero)
        cudaMemsetAsync(dW, 0, (size_t)k * c * sizeof(float), stream);

    if (k <= DW1D_BACK_FUSED_KHI)
    {
        dispatch_fused_back_f32_mt(c, spatial, rank, k, x, w, v, dW, dX, N, stream, axis, s);
    }
    else
    {
        dispatch_dX_f32_mt(c, spatial, rank, k, w, v, dX, N, stream, axis, s);
        dispatch_dW_f32_r_mt(c, spatial, rank, k, x, v, dW, N, stream, axis, s);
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
static void dispatch_dW_f32_r_cwalk(int c, int k, const float *x, const float *v, float *dW,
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
            dispatch_dW_f32_r_cwalk<Klo, Khi, S, KC, C + DW1D_C_STEP, Chi, Causal>(c, k, x, v, dW, e, stream, axis);
    }
}
