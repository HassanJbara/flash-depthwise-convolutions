#pragma once

#include "../common.cuh"

// One line per block, unmodified -- bit-identical to the pre-coarsening kernel.
// KEPT alongside the coarsened variant below (not merged) because the coarsened
// kernel's g-loop + the
// __launch_bounds__ needed to keep it launchable regress large-K (>=25), S=2
// codegen even at G==1 (measured up to 3x slower vs this kernel, see
// dw_1d_back.md) -- purely from the loop *shape*/register-cap change, unrelated
// to any actual coarsening benefit at G==1. The dispatcher only ever calls this
// variant when G==1 (dw1d_back_g_for(D)==1, i.e. D>32), which zero-risk
// guarantees no regression there: it is exactly the kernel that shipped before
// this work.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void dw1d_fused_back_f32_single(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ v, float *__restrict__ dW, float *__restrict__ dX,
    int C, int D, int Dout, int Targ,
    const float *__restrict__ preactivation = nullptr,
    float *__restrict__ dbias = nullptr) {
  constexpr int DB = DBT * RX;
  constexpr int JMAX = (K + S - 1) / S;
  constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
  extern __shared__ float smf[];
  float (*sv)[CB] =
      reinterpret_cast<float (*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
  float (*dwp)[CB] =
      reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB] partial dW
  float *biasPartials = smf + (VW + K) * CB;

  long long T;
  if constexpr (TrivialT)
    T = 1;
  else
    T = Targ; // int, not long long: see the divide-width note in dw1d_f32
  const int r = dw1d_padding_left(K);
  const int ch = threadIdx.x;         // channel within block
  const int c = blockIdx.z * CB + ch; // global channel
  const int tx = threadIdx.y;         // col-subtile within block
  const int base = blockIdx.y * DB;   // first ipos (D-space) this block owns
  const long long line =
      (long long)blockIdx
          .x; // folded non-working dims (leading*T + trailing); on grid.x
  const long long leadingIdx = line / T; // W (T=1): folded (n,row); H (T=D): n
  const long long trailingIdx =
      line % T; // W (T=1): 0;              H (T=D): col

  const int oposLo =
      (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation
  float biasSum = 0.f;
  for (int s = tx; s < VW; s += blockDim.y) {
    const int opos = oposLo + s;
    sv[s][ch] =
        (opos >= 0 && opos < Dout)
            ? dw1d_load_grad<Activation>(
                  v, preactivation,
                  ((leadingIdx * Dout + opos) * T + trailingIdx) * C + c)
            : 0.f;
    if (dbias && opos >= 0 && opos < Dout && opos * S >= base &&
        opos * S < base + DB)
      biasSum += sv[s][ch];
  }
  if (dbias)
    biasPartials[tx * CB + ch] = biasSum;
  for (int s = tx; s < K; s += blockDim.y)
    dwp[s][ch] = 0.f;
  __syncthreads();

  const int oc0 = tx * RX;
  float acc[RX]; // dX accumulators (output-stationary)
  float xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
  for (int rx = 0; rx < RX; ++rx) {
    acc[rx] = 0.f;
    const int ipos = base + oc0 + rx;
    xq[rx] = (ipos < D) ? x[((leadingIdx * D + ipos) * T + trailingIdx) * C + c]
                        : 0.f;
  }

#pragma unroll
  for (int j = 0; j < JMAX; ++j) {
    if constexpr (S == 1) {
      const int kx = j;
      const float wv = w[(long long)kx * C + c];
      float dwsum = 0.f; // batch the RX contributions into one atomicAdd (rq=0
                         // -> shared kx)
#pragma unroll
      for (int rx = 0; rx < RX; ++rx) {
        const int opos = base + oc0 + rx + r - kx;
        const float vv = sv[opos - oposLo][ch];
        acc[rx] = fmaf(vv, wv, acc[rx]);
        dwsum = fmaf(vv, xq[rx], dwsum);
      }
      atomicAdd(&dwp[kx][ch], dwsum);
    } else {
#pragma unroll
      for (int rx = 0; rx < RX; ++rx) {
        const int ipos = base + oc0 + rx;
        const int rq = (ipos + r) % S;
        const int kx = rq + j * S;
        if (kx < K) {
          const int opos0 = (ipos + r) / S;
          const float vv = sv[opos0 - j - oposLo][ch];
          acc[rx] = fmaf(vv, w[(long long)kx * C + c], acc[rx]);
          atomicAdd(&dwp[kx][ch],
                    vv * xq[rx]); // no cross-rx kx sharing possible here
        }
      }
    }
  }

  // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store
  // guard, the common full-tile case) vs a guarded path for the trailing
  // partial tile when D is not a multiple of DB (ceil-div grid.y). `base + DB
  // <= D` is warp-uniform, so no divergence.
  if (base + DB <= D) {
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
      dX[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * C + c] =
          acc[rx];
  } else {
#pragma unroll
    for (int rx = 0; rx < RX; ++rx) {
      const int ipos = base + oc0 + rx;
      if (ipos < D)
        dX[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] = acc[rx];
    }
  }
  __syncthreads(); // all threads' dwp atomicAdds above must land before the
                   // flush reads them
  for (int s = tx; s < K; s += blockDim.y)
    atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
  if (dbias && tx == 0) {
    float partial = 0.f;
#pragma unroll
    for (int tile = 0; tile < DBT; ++tile)
      partial += biasPartials[tile * CB + ch];
    atomicAdd(&dbias[c], partial);
  }
}

// Coarsened (G>1) variant of the kernel above: folds G lines (folded
// leading/trailing dims, i.e. grid.x) per block. The per-line fixed cost here
// (v-window smem staging + a global atomicAdd flush of the [K][CB] partial into
// the tiny [K,C] dW) doesn't shrink with D, but at small D each block's real
// work (DB output cols x K taps) does -- so at small D that fixed cost, and
// above all the GLOBAL atomic contention on dW (every block's flush hits the
// same K*C floats), dominates and the block count itself is the problem.
// Folding G lines into one block divides the block count (and so the dW flush
// traffic/contention) by ~G while leaving the per-line v-window/tap-loop work
// unchanged; the dwp partial simply accumulates across all G lines before a
// single flush. Only ever launched for G>1 (D<=32, small blocks, see
// dw1d_back_g_for) -- G==1 (D>32) uses dw1d_fused_back_f32_single above instead
// (see its comment for why).
//
// KNOWN PRE-EXISTING HANG (2026-09-22, out of scope here, see dw_1d_back.md):
// some large-D odd-K shapes (e.g. K=17/25/27/31/33/35, D>=200, various S)
// intermittently hang -- CONFIRMED present in the untouched pre-coarsening
// kernel too (bisected against git HEAD), so it predates and is unrelated to
// the G-coarsening work in this file. Does not reproduce under
// `compute-sanitizer
// --tool synccheck` or `cuda-gdb` (both change scheduling enough to avoid it --
// the fingerprint of a race, not a deterministic logic bug). Left for a
// dedicated future debugging session. Also out of reach here since this kernel
// is never launched at the D>=128 shapes where it was seen (G==1 there routes
// to dw1d_fused_back_f32_single).
template <int K, int RX, int CB, int DBT, int S, bool TrivialT,
          Dw1dActivation Activation = Dw1dActivation::None>
// Size-conditional minBlocksPerSM: strict (1) only for the large CB*DBT=512
// (DBF=16) case where the g-loop's reg pressure can hit the SM's per-thread
// budget (e.g. K=27+,S=2 -> 128 regs -> silent cudaErrorLaunchOutOfResources);
// permissive (4) everywhere else -- a flat `,1` here was measured to regress
// large-K, S=2 codegen at smaller block sizes (e.g. K=37,D=48,S=2: 3x slower)
// even though no crash risk exists there. In practice G>1 only ever launches at
// D<=32 (small blocks, CB*DBT well under 256), so the strict branch is dead
// code today -- kept as a guard rail in case dw1d_back_g_for's bucket ever
// grows.
__launch_bounds__(CB *DBT, (CB * DBT > 256 ? 1 : 4)) __global__
    void dw1d_fused_back_f32(const float *__restrict__ x,
                             const float *__restrict__ w,
                             const float *__restrict__ v,
                             float *__restrict__ dW, float *__restrict__ dX,
                             int C, int D, int Dout, int Targ, long long NLines,
                             int G,
                             const float *__restrict__ preactivation = nullptr,
                             float *__restrict__ dbias = nullptr) {
  constexpr int DB = DBT * RX;
  constexpr int JMAX = (K + S - 1) / S;
  constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
  extern __shared__ float smf[];
  float (*sv)[CB] =
      reinterpret_cast<float (*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
  float (*dwp)[CB] = reinterpret_cast<float (*)[CB]>(
      smf +
      VW * CB); // [K][CB] partial dW (accumulated across this block's G lines)
  float *biasPartials = smf + (VW + K) * CB;

  long long T;
  if constexpr (TrivialT)
    T = 1;
  else
    T = Targ; // int, not long long: see the divide-width note in dw1d_f32
  const int r = dw1d_padding_left(K);
  const int ch = threadIdx.x;         // channel within block
  const int c = blockIdx.z * CB + ch; // global channel
  const int tx = threadIdx.y;         // col-subtile within block
  const int base = blockIdx.y * DB;   // first ipos (D-space) this block owns
  const long long line0 =
      (long long)blockIdx.x * G; // first of this block's G lines, on grid.x
  const int oc0 = tx * RX;
  const int oposLo =
      (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation

  for (int s = tx; s < K; s += blockDim.y)
    dwp[s][ch] = 0.f; // zeroed once; every g below accumulates into it (no
                      // per-line flush)
  if (dbias)
    biasPartials[tx * CB + ch] = 0.f;

  for (int g = 0; g < G; ++g) {
    const long long line = line0 + g;
    const bool lineValid =
        line < NLines; // last block may own fewer than G lines
    const long long leadingIdx = lineValid ? line / T : 0;
    const long long trailingIdx = lineValid ? line % T : 0;

    float biasSum = 0.f;
    for (int s = tx; s < VW; s += blockDim.y) {
      const int opos = oposLo + s;
      sv[s][ch] =
          (lineValid && opos >= 0 && opos < Dout)
              ? dw1d_load_grad<Activation>(
                    v, preactivation,
                    ((leadingIdx * Dout + opos) * T + trailingIdx) * C + c)
              : 0.f;
      if (dbias && opos >= 0 && opos < Dout && opos * S >= base &&
          opos * S < base + DB)
        biasSum += sv[s][ch];
    }
    if (dbias)
      biasPartials[tx * CB + ch] += biasSum;
    __syncthreads(); // RAW for sv (+ dwp zero on g==0); also the WAR barrier
                     // for the PREVIOUS g's sv reads

    float acc[RX]; // dX accumulators (output-stationary)
    float xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
    for (int rx = 0; rx < RX; ++rx) {
      acc[rx] = 0.f;
      const int ipos = base + oc0 + rx;
      xq[rx] = (lineValid && ipos < D)
                   ? x[((leadingIdx * D + ipos) * T + trailingIdx) * C + c]
                   : 0.f;
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j) {
      if constexpr (S == 1) {
        const int kx = j;
        const float wv = w[(long long)kx * C + c];
        float dwsum = 0.f; // batch the RX contributions into one atomicAdd
                           // (rq=0 -> shared kx)
#pragma unroll
        for (int rx = 0; rx < RX; ++rx) {
          const int opos = base + oc0 + rx + r - kx;
          const float vv = sv[opos - oposLo][ch];
          acc[rx] = fmaf(vv, wv, acc[rx]);
          dwsum = fmaf(vv, xq[rx], dwsum);
        }
        atomicAdd(&dwp[kx][ch], dwsum);
      } else {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx) {
          const int ipos = base + oc0 + rx;
          const int rq = (ipos + r) % S;
          const int kx = rq + j * S;
          if (kx < K) {
            const int opos0 = (ipos + r) / S;
            const float vv = sv[opos0 - j - oposLo][ch];
            acc[rx] = fmaf(vv, w[(long long)kx * C + c], acc[rx]);
            atomicAdd(&dwp[kx][ch],
                      vv * xq[rx]); // no cross-rx kx sharing possible here
          }
        }
      }
    }

    // dX store: block-uniform fast path (whole DB-tile inside D -> no per-store
    // guard, the common full-tile case) vs a guarded path for the trailing
    // partial tile when D is not a multiple of DB (ceil-div grid.y). `base + DB
    // <= D` is warp-uniform, so no divergence.
    if (lineValid) {
      if (base + DB <= D) {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
          dX[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * C + c] =
              acc[rx];
      } else {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx) {
          const int ipos = base + oc0 + rx;
          if (ipos < D)
            dX[((leadingIdx * D + ipos) * T + trailingIdx) * C + c] = acc[rx];
        }
      }
    }
    __syncthreads(); // all reads of sv (+ dX writes) must finish before the
                     // next g overwrites sv; for the LAST g this is also the
                     // RAW barrier the flush below needs.
  }

  for (int s = tx; s < K; s += blockDim.y)
    atomicAdd(&dW[(long long)s * C + c], dwp[s][ch]);
  if (dbias && tx == 0) {
    float partial = 0.f;
#pragma unroll
    for (int tile = 0; tile < DBT; ++tile)
      partial += biasPartials[tile * CB + ch];
    atomicAdd(&dbias[c], partial);
  }
}

// ---- launch dispatch (templated on <C,D,RX>, runtime K walk; mirrors
// dw_1d.cuh) --------
template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_f32(int k, const float *x, const float *w,
                                    const float *v, float *dW, float *dX,
                                    Dw1dExtents e, cudaStream_t stream = 0,
                                    const float *preactivation = nullptr,
                                    float *dbias = nullptr) {
  if constexpr (K <= Khi) {
    if (k == K) {
      constexpr int RX = dw1d_rx_for_s(S);
      constexpr int CBF = dw1d_cbf(C);
      constexpr int DB = DBF * RX;
      constexpr int JMAX = (K + S - 1) / S;
      constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
      const int D = e.dwork, Dout = e.dout;
      const int G = dw1d_back_g_for(D);
      dim3 b(CBF, DBF);
      const size_t smem =
          (size_t)(VW + K + (dbias ? DBF : 0)) * CBF * sizeof(float);
      // G==1 routes to the untouched single-line kernel (see its comment). Also
      // route there for K>=35 with S!=1 even when G>1 (D<=32): measured a
      // SEPARATE large-K regression inside the coarsened kernel itself at this
      // (K,S) corner (e.g. K=35,D=21,S=2: 0.59x) that the baseline kernel does
      // not have -- a compile-time (K,S) check since both are template params,
      // so it costs nothing at other (K,S).
      if (G == 1 || (K >= 35 && S != 1)) {
        dim3 gs((unsigned)e.lines, (D + DB - 1) / DB, C / CBF);
        if (e.t == 1) {
          cudaFuncSetAttribute(
              dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, true, Activation>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
          dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, true, Activation>
              <<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t,
                                        preactivation, dbias);
        } else {
          cudaFuncSetAttribute(
              dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, false, Activation>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
          dw1d_fused_back_f32_single<K, RX, CBF, DBF, S, false, Activation>
              <<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t,
                                        preactivation, dbias);
        }
        return;
      }
      dim3 g((unsigned)((e.lines + G - 1) / G), (D + DB - 1) / DB, C / CBF);
      if (e.t == 1) {
        cudaFuncSetAttribute(
            dw1d_fused_back_f32<K, RX, CBF, DBF, S, true, Activation>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_f32<K, RX, CBF, DBF, S, true, Activation>
            <<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines,
                                     G, preactivation, dbias);
      } else {
        cudaFuncSetAttribute(
            dw1d_fused_back_f32<K, RX, CBF, DBF, S, false, Activation>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_f32<K, RX, CBF, DBF, S, false, Activation>
            <<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines,
                                     G, preactivation, dbias);
      }
    } else
      dispatch_fused_back_f32<C, DBF, S, K + 1, Khi, Activation>(
          k, x, w, v, dW, dX, e, stream, preactivation, dbias);
  }
}

// -- fused (dX + dW in one pass) --
// D is NOT a template parameter (that would need ~126 instantiations); instead
// walk the per-block tile count DBF = dw1d_dbf(Dout, RX) in [1, TX] and pass D
// as a runtime arg, exactly like the forward dispatch_smem_f32_c. grid.y is
// ceil-divided so any D is covered.
template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_f32_c(int dbf, int k, const float *x,
                                      const float *w, const float *v, float *dW,
                                      float *dX, Dw1dExtents e,
                                      cudaStream_t stream = 0,
                                      const float *preactivation = nullptr,
                                      float *dbias = nullptr) {
  if constexpr (DBF <= DBFhi) {
    if (dbf == DBF)
      dispatch_fused_back_f32<C, DBF, S, Klo, Khi, Activation>(
          k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    else
      dispatch_fused_back_f32_c<C, Klo, Khi, S, DBF + 1, DBFhi, Activation>(
          dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
  }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived
// RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_f32_cwalk(int c, int k, const float *x,
                                          const float *w, const float *v,
                                          float *dW, float *dX, Dw1dExtents e,
                                          cudaStream_t stream,
                                          const float *preactivation = nullptr,
                                          float *dbias = nullptr) {
  if (c == 3) {
    const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
    dispatch_fused_back_f32_c<3, Klo, Khi, S, 1, TX, Activation>(
        dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    return;
  }
  if constexpr (C <= Chi) {
    if (c == C) {
      // dw1d_fused_back_f32 tiles blockIdx.y over the D (ipos) space, not Dout
      // -- size DBF off e.dwork (was e.dout, which under stride inflated grid.y
      // by ~S x). A100 policy: cap DBF at 8 for K <= DW1D_BACK_DBF8_KMAX
      // (dw1d_back_dbf_for).
      const int dbf = dw1d_back_dbf_for(e.dwork, dw1d_rx_for_s(S), k);
      dispatch_fused_back_f32_c<C, Klo, Khi, S, 1, TX, Activation>(
          dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    } else
      dispatch_fused_back_f32_cwalk<Klo, Khi, S, C + DW1D_C_STEP, Chi,
                                    Activation>(c, k, x, w, v, dW, dX, e,
                                                stream, preactivation, dbias);
  }
}
