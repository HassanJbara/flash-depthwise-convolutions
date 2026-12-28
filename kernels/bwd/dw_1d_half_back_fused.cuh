#pragma once

#include "../common.cuh"
#include "dw_1d_c3_back.cuh"

// ---- A) fused dX + dW (one pass, small K) — h2 I/O, float2 accum ------------
// v-window-only decomposition (no x-halo, x read as a per-thread register),
// same as the f32 fused kernel above -- generic over S (hardcoded to 1 by the
// dispatcher below).
//
// One line per block, unmodified -- bit-identical to the pre-coarsening kernel.
// KEPT alongside the coarsened variant below for the same reason as
// dw1d_fused_back_f32_single (see its comment): the coarsened kernel's
// loop+launch_bounds regress large-K, S=2 codegen even at G==1. The dispatcher
// only calls this variant when G==1.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
__global__ void
dw1d_fused_back_h2_single(const E *__restrict__ x, const E *__restrict__ w,
                          const E *__restrict__ v, float *__restrict__ dW,
                          E *__restrict__ dX, int C, int D, int Dout, int Targ,
                          const E *__restrict__ preactivation = nullptr,
                          float *__restrict__ dbias = nullptr) {
  using Tr = Dw1dPair<E>;
  using P = typename Tr::P;
  constexpr int DB = DBT * RX;
  constexpr int JMAX = (K + S - 1) / S;
  constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
  extern __shared__ float smf[];
  P(*sv)
  [CB] = reinterpret_cast<P(*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
  // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an
  // 8-byte stride -> 2-way bank conflicts (2*ch); separate float planes are
  // bank=ch, conflict-free. Same bytes as float2[K][CB].
  float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(smf + VW * CB); // [K][CB]
  float (*dwy)[CB] =
      reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]
  float *biasX = smf + (VW + 2 * K) * CB;
  float *biasY = biasX + DBT * CB;

  long long T;
  if constexpr (TrivialT)
    T = 1;
  else
    T = Targ; // int, not long long: see the divide-width note in dw1d_f32
  const int r = dw1d_padding_left(K);
  const int Ch = C / 2;               // half2-channels
  const int ch = threadIdx.x;         // half2-channel within block
  const int c = blockIdx.z * CB + ch; // global half2-channel
  const int tx = threadIdx.y;         // col-subtile within block
  const int base = blockIdx.y * DB;   // first ipos (D-space) this block owns
  const long long line =
      (long long)blockIdx
          .x; // folded non-working dims (leading*T + trailing); on grid.x
  const long long leadingIdx = line / T; // W (T=1): folded (n,row); H (T=D): n
  const long long trailingIdx =
      line % T; // W (T=1): 0;              H (T=D): col

  const P *x2 = reinterpret_cast<const P *>(x);
  const P *w2 = reinterpret_cast<const P *>(w);
  const P *v2 = reinterpret_cast<const P *>(v);
  P *dX2 = reinterpret_cast<P *>(dX);

  const int oposLo =
      (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation
  float2 biasSum = make_float2(0.f, 0.f);
  for (int s = tx; s < VW; s += blockDim.y) {
    const int opos = oposLo + s;
    sv[s][ch] =
        (opos >= 0 && opos < Dout)
            ? dw1d_load_grad_pair<Activation, E>(
                  v2, preactivation,
                  ((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c)
            : Tr::zero();
    if (dbias && opos >= 0 && opos < Dout && opos * S >= base &&
        opos * S < base + DB) {
      const float2 value = Tr::to_f2(sv[s][ch]);
      biasSum.x += value.x;
      biasSum.y += value.y;
    }
  }
  if (dbias) {
    biasX[tx * CB + ch] = biasSum.x;
    biasY[tx * CB + ch] = biasSum.y;
  }
  for (int s = tx; s < K; s += blockDim.y) {
    dwx[s][ch] = 0.f;
    dwy[s][ch] = 0.f;
  }
  __syncthreads();

  const int oc0 = tx * RX;
  float2 acc[RX]; // dX accumulators (output-stationary)
  float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
  for (int rx = 0; rx < RX; ++rx) {
    acc[rx] = make_float2(0.f, 0.f);
    const int ipos = base + oc0 + rx;
    xq[rx] = (ipos < D)
                 ? Tr::to_f2(
                       x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c])
                 : make_float2(0.f, 0.f);
  }

#pragma unroll
  for (int j = 0; j < JMAX; ++j) {
    if constexpr (S == 1) {
      const int kx = j;
      const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
      float2 dwsum = make_float2(0.f, 0.f); // batch the RX contributions into
                                            // one atomicAdd (rq=0 -> shared kx)
#pragma unroll
      for (int rx = 0; rx < RX; ++rx) {
        const int opos = base + oc0 + rx + r - kx;
        const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
        acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
        acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
        dwsum.x = fmaf(vv.x, xq[rx].x, dwsum.x);
        dwsum.y = fmaf(vv.y, xq[rx].y, dwsum.y);
      }
      atomicAdd(&dwx[kx][ch], dwsum.x);
      atomicAdd(&dwy[kx][ch], dwsum.y);
    } else {
#pragma unroll
      for (int rx = 0; rx < RX; ++rx) {
        const int ipos = base + oc0 + rx;
        const int rq = (ipos + r) % S;
        const int kx = rq + j * S;
        if (kx < K) {
          const int opos0 = (ipos + r) / S;
          const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
          const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
          acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
          acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
          atomicAdd(&dwx[kx][ch],
                    vv.x * xq[rx].x); // no cross-rx kx sharing possible here
          atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
        }
      }
    }
  }

  // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded
  // trailing tile.
  if (base + DB <= D) {
#pragma unroll
    for (int rx = 0; rx < RX; ++rx)
      dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch + c] =
          Tr::from_f2(acc[rx]);
  } else {
#pragma unroll
    for (int rx = 0; rx < RX; ++rx) {
      const int ipos = base + oc0 + rx;
      if (ipos < D)
        dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] =
            Tr::from_f2(acc[rx]);
    }
  }
  __syncthreads(); // all threads' dwx/dwy atomicAdds above must land before the
                   // flush reads them
  for (int s = tx; s < K; s += blockDim.y) {
    atomicAdd(&dW[(long long)s * C + 2 * c],
              dwx[s][ch]); // fp32 scratch, real channel 2*c
    atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
  }
  if (dbias && tx == 0) {
    float2 partial = make_float2(0.f, 0.f);
#pragma unroll
    for (int tile = 0; tile < DBT; ++tile) {
      partial.x += biasX[tile * CB + ch];
      partial.y += biasY[tile * CB + ch];
    }
    atomicAdd(&dbias[2 * c], partial.x);
    atomicAdd(&dbias[2 * c + 1], partial.y);
  }
}

// Coarsened (G>1) variant of the kernel above (see dw1d_fused_back_f32's
// coarsened-kernel comment for the rationale). Only ever launched for G>1
// (D<=32); G==1 uses dw1d_fused_back_h2_single above instead (see its comment
// for why: avoids a measured large-K, S=2 regression from this kernel's
// loop+launch_bounds). Same size-conditional
// __launch_bounds__ reasoning as the f32 kernel applies (see its comment) --
// strict cap only at the large CB*DBT=512 case, permissive elsewhere; in
// practice dead code today since G>1 only launches at small CB*DBT.
template <int K, int RX, int CB, int DBT, int S, bool TrivialT, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
__launch_bounds__(CB *DBT, (CB * DBT > 256 ? 1 : 4)) __global__
    void dw1d_fused_back_h2(const E *__restrict__ x, const E *__restrict__ w,
                            const E *__restrict__ v, float *__restrict__ dW,
                            E *__restrict__ dX, int C, int D, int Dout,
                            int Targ, long long NLines, int G,
                            const E *__restrict__ preactivation = nullptr,
                            float *__restrict__ dbias = nullptr) {
  using Tr = Dw1dPair<E>;
  using P = typename Tr::P;
  constexpr int DB = DBT * RX;
  constexpr int JMAX = (K + S - 1) / S;
  constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
  extern __shared__ float smf[];
  P(*sv)
  [CB] = reinterpret_cast<P(*)[CB]>(smf); // [VW][CB] v window (dX AND dW)
  // SoA partial (see dw1d_dW_h2_r): float2 would give the dW smem atomics an
  // 8-byte stride -> 2-way bank conflicts (2*ch); separate float planes are
  // bank=ch, conflict-free. Same bytes as float2[K][CB].
  float (*dwx)[CB] = reinterpret_cast<float (*)[CB]>(
      smf + VW * CB); // [K][CB] (accumulated across this block's G lines)
  float (*dwy)[CB] =
      reinterpret_cast<float (*)[CB]>(smf + VW * CB + K * CB); // [K][CB]
  float *biasX = smf + (VW + 2 * K) * CB;
  float *biasY = biasX + DBT * CB;

  long long T;
  if constexpr (TrivialT)
    T = 1;
  else
    T = Targ; // int, not long long: see the divide-width note in dw1d_f32
  const int r = dw1d_padding_left(K);
  const int Ch = C / 2;               // half2-channels
  const int ch = threadIdx.x;         // half2-channel within block
  const int c = blockIdx.z * CB + ch; // global half2-channel
  const int tx = threadIdx.y;         // col-subtile within block
  const int base = blockIdx.y * DB;   // first ipos (D-space) this block owns
  const long long line0 =
      (long long)blockIdx.x * G; // first of this block's G lines, on grid.x
  const int oc0 = tx * RX;
  const int oposLo =
      (base + r) / S - (JMAX - 1); // see dw1d_dX_f32's bounds derivation

  const P *x2 = reinterpret_cast<const P *>(x);
  const P *w2 = reinterpret_cast<const P *>(w);
  const P *v2 = reinterpret_cast<const P *>(v);
  P *dX2 = reinterpret_cast<P *>(dX);

  for (int s = tx; s < K; s += blockDim.y) {
    dwx[s][ch] = 0.f; // zeroed once; every g below accumulates into it (no
                      // per-line flush)
    dwy[s][ch] = 0.f;
  }
  if (dbias) {
    biasX[tx * CB + ch] = 0.f;
    biasY[tx * CB + ch] = 0.f;
  }

  for (int g = 0; g < G; ++g) {
    const long long line = line0 + g;
    const bool lineValid =
        line < NLines; // last block may own fewer than G lines
    const long long leadingIdx = lineValid ? line / T : 0;
    const long long trailingIdx = lineValid ? line % T : 0;

    float2 biasSum = make_float2(0.f, 0.f);
    for (int s = tx; s < VW; s += blockDim.y) {
      const int opos = oposLo + s;
      sv[s][ch] =
          (lineValid && opos >= 0 && opos < Dout)
              ? dw1d_load_grad_pair<Activation, E>(
                    v2, preactivation,
                    ((leadingIdx * Dout + opos) * T + trailingIdx) * Ch + c)
              : Tr::zero();
      if (dbias && opos >= 0 && opos < Dout && opos * S >= base &&
          opos * S < base + DB) {
        const float2 value = Tr::to_f2(sv[s][ch]);
        biasSum.x += value.x;
        biasSum.y += value.y;
      }
    }
    if (dbias) {
      biasX[tx * CB + ch] += biasSum.x;
      biasY[tx * CB + ch] += biasSum.y;
    }
    __syncthreads(); // RAW for sv (+ dwx/dwy zero on g==0); also the WAR
                     // barrier for the PREVIOUS g's sv reads

    float2 acc[RX]; // dX accumulators (output-stationary)
    float2 xq[RX];  // x centered at this thread's own ipos -- no halo needed
#pragma unroll
    for (int rx = 0; rx < RX; ++rx) {
      acc[rx] = make_float2(0.f, 0.f);
      const int ipos = base + oc0 + rx;
      xq[rx] =
          (lineValid && ipos < D)
              ? Tr::to_f2(
                    x2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c])
              : make_float2(0.f, 0.f);
    }

#pragma unroll
    for (int j = 0; j < JMAX; ++j) {
      if constexpr (S == 1) {
        const int kx = j;
        const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
        float2 dwsum =
            make_float2(0.f, 0.f); // batch the RX contributions into one
                                   // atomicAdd (rq=0 -> shared kx)
#pragma unroll
        for (int rx = 0; rx < RX; ++rx) {
          const int opos = base + oc0 + rx + r - kx;
          const float2 vv = Tr::to_f2(sv[opos - oposLo][ch]);
          acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
          acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
          dwsum.x = fmaf(vv.x, xq[rx].x, dwsum.x);
          dwsum.y = fmaf(vv.y, xq[rx].y, dwsum.y);
        }
        atomicAdd(&dwx[kx][ch], dwsum.x);
        atomicAdd(&dwy[kx][ch], dwsum.y);
      } else {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx) {
          const int ipos = base + oc0 + rx;
          const int rq = (ipos + r) % S;
          const int kx = rq + j * S;
          if (kx < K) {
            const int opos0 = (ipos + r) / S;
            const float2 vv = Tr::to_f2(sv[opos0 - j - oposLo][ch]);
            const float2 wv = Tr::to_f2(w2[(long long)kx * Ch + c]);
            acc[rx].x = fmaf(vv.x, wv.x, acc[rx].x);
            acc[rx].y = fmaf(vv.y, wv.y, acc[rx].y);
            atomicAdd(&dwx[kx][ch],
                      vv.x * xq[rx].x); // no cross-rx kx sharing possible here
            atomicAdd(&dwy[kx][ch], vv.y * xq[rx].y);
          }
        }
      }
    }

    // dX store: block-uniform fast path (whole DB-tile inside D) vs guarded
    // trailing tile.
    if (lineValid) {
      if (base + DB <= D) {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx)
          dX2[((leadingIdx * D + (base + oc0 + rx)) * T + trailingIdx) * Ch +
              c] = Tr::from_f2(acc[rx]);
      } else {
#pragma unroll
        for (int rx = 0; rx < RX; ++rx) {
          const int ipos = base + oc0 + rx;
          if (ipos < D)
            dX2[((leadingIdx * D + ipos) * T + trailingIdx) * Ch + c] =
                Tr::from_f2(acc[rx]);
        }
      }
    }
    __syncthreads(); // all reads of sv (+ dX writes) must finish before the
                     // next g overwrites sv; for the LAST g this is also the
                     // RAW barrier the flush below needs.
  }

  for (int s = tx; s < K; s += blockDim.y) {
    atomicAdd(&dW[(long long)s * C + 2 * c],
              dwx[s][ch]); // fp32 scratch, real channel 2*c
    atomicAdd(&dW[(long long)s * C + 2 * c + 1], dwy[s][ch]);
  }
  if (dbias && tx == 0) {
    float2 partial = make_float2(0.f, 0.f);
#pragma unroll
    for (int tile = 0; tile < DBT; ++tile) {
      partial.x += biasX[tile * CB + ch];
      partial.y += biasY[tile * CB + ch];
    }
    atomicAdd(&dbias[2 * c], partial.x);
    atomicAdd(&dbias[2 * c + 1], partial.y);
  }
}

template <int C, int DBF, int S, int K = DW1D_K_MIN, int Khi = DW1D_K_MAX,
          typename E, Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_h2_kwalk(int k, const E *x, const E *w,
                                         const E *v, float *dW, E *dX,
                                         Dw1dExtents e, cudaStream_t stream = 0,
                                         const E *preactivation = nullptr,
                                         float *dbias = nullptr) {
  if constexpr (K <= Khi) {
    if (k == K) {
      constexpr int RX = dw1d_rx_for_s(S);
      constexpr int CBH = dw1d_cbh(C);
      constexpr int DB = DBF * RX;
      constexpr int JMAX = (K + S - 1) / S;
      constexpr int VW = (DB - 1 + S - 1) / S + JMAX;
      const int D = e.dwork, Dout = e.dout;
      const int G = dw1d_back_g_for(D);
      dim3 b(CBH, DBF);
      const size_t smem =
          (size_t)(VW * CBH) * sizeof(typename Dw1dPair<E>::P) +
          (size_t)((K + (dbias ? DBF : 0)) * CBH) * sizeof(float2);
      // G==1 routes to the untouched single-line kernel; also for K>=35,S!=1
      // even at G>1 -- see the f32 dispatcher's twin comment (same measured
      // regression corner).
      if (G == 1 || (K >= 35 && S != 1)) {
        dim3 gs((unsigned)e.lines, (D + DB - 1) / DB, (C / 2) / CBH);
        if (e.t == 1) {
          cudaFuncSetAttribute(dw1d_fused_back_h2_single<K, RX, CBH, DBF, S,
                                                         true, E, Activation>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)smem);
          dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, true, E, Activation>
              <<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t,
                                        preactivation, dbias);
        } else {
          cudaFuncSetAttribute(dw1d_fused_back_h2_single<K, RX, CBH, DBF, S,
                                                         false, E, Activation>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)smem);
          dw1d_fused_back_h2_single<K, RX, CBH, DBF, S, false, E, Activation>
              <<<gs, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t,
                                        preactivation, dbias);
        }
        return;
      }
      dim3 g((unsigned)((e.lines + G - 1) / G), (D + DB - 1) / DB,
             (C / 2) / CBH);
      if (e.t == 1) {
        cudaFuncSetAttribute(
            dw1d_fused_back_h2<K, RX, CBH, DBF, S, true, E, Activation>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_h2<K, RX, CBH, DBF, S, true, E, Activation>
            <<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines,
                                     G, preactivation, dbias);
      } else {
        cudaFuncSetAttribute(
            dw1d_fused_back_h2<K, RX, CBH, DBF, S, false, E, Activation>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        dw1d_fused_back_h2<K, RX, CBH, DBF, S, false, E, Activation>
            <<<g, b, smem, stream>>>(x, w, v, dW, dX, C, D, Dout, e.t, e.lines,
                                     G, preactivation, dbias);
      }
    } else
      dispatch_fused_back_h2_kwalk<C, DBF, S, K + 1, Khi, E, Activation>(
          k, x, w, v, dW, dX, e, stream, preactivation, dbias);
  }
}

// -- fused (dX + dW in one pass) -- (walk DBF, D runtime; mirrors the f32
// backward side)
template <int C, int Klo, int Khi, int S, int DBF = 1, int DBFhi = TX,
          typename E, Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_h2_dbfwalk(int dbf, int k, const E *x,
                                           const E *w, const E *v, float *dW,
                                           E *dX, Dw1dExtents e,
                                           cudaStream_t stream = 0,
                                           const E *preactivation = nullptr,
                                           float *dbias = nullptr) {
  if constexpr (DBF <= DBFhi) {
    if (dbf == DBF)
      dispatch_fused_back_h2_kwalk<C, DBF, S, Klo, Khi, E, Activation>(
          k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    else
      dispatch_fused_back_h2_dbfwalk<C, Klo, Khi, S, DBF + 1, DBFhi, E,
                                     Activation>(dbf, k, x, w, v, dW, dX, e,
                                                 stream, preactivation, dbias);
  }
}

// Walk C in 32-steps for a fixed (template) S; computes dbf from the S-derived
// RX and Dout.
template <int Klo, int Khi, int S, int C = DW1D_C_MIN, int Chi = DW1D_C_MAX,
          typename E, Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_fused_back_h2_cwalk(int c, int k, const E *x, const E *w,
                                         const E *v, float *dW, E *dX,
                                         Dw1dExtents e, cudaStream_t stream,
                                         const E *preactivation = nullptr,
                                         float *dbias = nullptr) {
  if (c == 3) {
    dispatch_back_scalar_c3<S, true, true, false, E, Activation>(
        k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    return;
  }
  if constexpr (C <= Chi) {
    if (c == C) {
      const int dbf = dw1d_dbf(e.dwork, dw1d_rx_for_s(S));
      dispatch_fused_back_h2_dbfwalk<C, Klo, Khi, S, 1, TX, E, Activation>(
          dbf, k, x, w, v, dW, dX, e, stream, preactivation, dbias);
    } else
      dispatch_fused_back_h2_cwalk<Klo, Khi, S, C + DW1D_C_STEP, Chi, E,
                                   Activation>(c, k, x, w, v, dW, dX, e, stream,
                                               preactivation, dbias);
  }
}
