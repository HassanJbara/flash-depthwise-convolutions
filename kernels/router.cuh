#pragma once

// Host-side slice routers (included by the PyTorch extension, never by the
// per-slice kernel TUs under slices/).
//
// All routers are allocation-free: callers supply any scratch workspaces
// (slab intermediates `mid`/`dmid` and zeroed FP32 `dW`/`dbias` accumulators).
//
// The generated *.gen.cuh headers declare the compiled slice entrypoints and
// their runtime (stride, K-bucket) *_mt routers. Built on top of them:
//   - route_back<E>: single-axis backward accumulating dW/dbias into
//     caller-owned, pre-zeroed FP32 buffers (choosing fused dX+dW vs separate
//     dX + dW by K).
//   - route_fused_wh<E> / route_fused_wh_back<E>: separable W->H
//     convolution over L2-resident slabs of SB planes.

#include "common.cuh"
#include "dw_1d_back_slices_f32.gen.cuh"
#include "dw_1d_back_slices_h2.gen.cuh"
#include "dw_1d_slices.gen.cuh"

#include <type_traits>

// Envelope crossover between fused (dX + dW in one pass) and separate (dX + dW)
// backward. On A100/sm_80 (164 KB smem/SM), fused keeps 2 blocks/SM and beats
// separate across all K up to 128 (see documentation/dw_1d_back.md for the
// sm_89/L40S crossover history).
#ifndef DW1D_BACK_FUSED_KHI
#define DW1D_BACK_FUSED_KHI 128
#endif
#ifndef DW1D_BACK_H2_FUSED_KHI
#define DW1D_BACK_H2_FUSED_KHI 128
#endif

// Per-axis stride makes the three planes different sizes:
//   in  = H    * W    * C  (x, dx)
//   mid = H    * Wout * C  (W-pass output, dmid)
//   out = Hout * Wout * C
// 3D (N, Z, H, W, C) folds Z into the batch count (Neff = N * Z) so slabs stay
// at single-plane granularity.
struct Dw1dFusedPlanes {
  int H, W, Hout, Wout;
  long long Neff;      // folded image count = N * Z
  size_t in, mid, out; // elements per plane
};

static inline Dw1dFusedPlanes
dw1d_fused_planes(int c, const int *spatial, int rank, int sw, int sh, int N) {
  Dw1dFusedPlanes p;
  const int Z = (rank == 3) ? spatial[0] : 1;
  p.H = spatial[rank - 2];
  p.W = spatial[rank - 1];
  p.Wout = dw1d_stride_dout(p.W, sw);
  p.Hout = dw1d_stride_dout(p.H, sh);
  p.Neff = (long long)N * Z;
  p.in = (size_t)p.H * p.W * c;
  p.mid = (size_t)p.H * p.Wout * c;
  p.out = (size_t)p.Hout * p.Wout * c;
  return p;
}

// Single-axis backward: writes dX and accumulates dW (and optional dbias) into
// caller-owned, already-zeroed FP32 buffers via atomicAdd.
template <typename E>
static inline void
route_back(int c, const int *spatial, int rank, int k, const E *x, const E *w,
           E *dX, float *dW, const E *v, int N, cudaStream_t stream = 0,
           Dw1dAxis axis = Dw1dAxis::W, int s = 1,
           Dw1dActivation activation = Dw1dActivation::None,
           const E *preactivation = nullptr, float *dbias = nullptr) {
  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    if (k <= DW1D_BACK_FUSED_KHI) {
      dispatch_fused_back_f32_mt(c, spatial, rank, k, x, w, v, dW, dX, N,
                                 stream, axis, s, activation, preactivation,
                                 dbias);
    } else {
      dispatch_dX_f32_mt(c, spatial, rank, k, w, v, dX, N, stream, axis, s,
                         activation, preactivation);
      dispatch_dW_f32_r_mt(c, spatial, rank, k, x, v, dW, N, stream, axis, s,
                           activation, preactivation, dbias);
    }
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    if (k <= DW1D_BACK_H2_FUSED_KHI) {
      dispatch_fused_back_h2_mt(c, spatial, rank, k, x, w, v, dW, dX, N, stream,
                                axis, s, activation, preactivation, dbias);
    } else {
      dispatch_dX_h2_mt(c, spatial, rank, k, w, v, dX, N, stream, axis, s,
                        activation, preactivation);
      dispatch_dW_h2_r_mt(c, spatial, rank, k, x, v, dW, N, stream, axis, s,
                          activation, preactivation, dbias);
    }
#endif
  }
}

// Fused W->H forward over L2-resident slabs of SB planes.
// Caller provides `mid` with at least `min(p.Neff, SB) * p.mid` elements.
template <typename E>
static inline void
route_fused_wh(int c, const Dw1dFusedPlanes &p, int k, int sw, int sh,
               const E *x, const E *w_w, const E *w_h, E *out, E *mid,
               cudaStream_t stream = 0, int SB = 4,
               Dw1dActivation activation = Dw1dActivation::None,
               E *preactivation = nullptr, const E *bias_w = nullptr,
               const E *bias_h = nullptr) {
  const int spIn[2] = {p.H, p.W};
  const int spMid[2] = {p.H, p.Wout};

  for (long long s = 0; s < p.Neff; s += SB) {
    const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
    const E *xs = x + (size_t)s * p.in;
    E *outs = out + (size_t)s * p.out;
    E *saved = preactivation ? preactivation + (size_t)s * p.out : nullptr;
    if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
      dispatch_smem_f32_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W,
                           sw, Dw1dActivation::None, nullptr, bias_w);
      dispatch_smem_f32_mt(c, spMid, 2, k, mid, w_h, outs, nb, stream,
                           Dw1dAxis::H, sh, activation, saved, bias_h);
#endif
    } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
      dispatch_smem_pipe_h2_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream,
                               Dw1dAxis::W, sw, Dw1dActivation::None, nullptr,
                               bias_w);
      dispatch_smem_pipe_h2_mt(c, spMid, 2, k, mid, w_h, outs, nb, stream,
                               Dw1dAxis::H, sh, activation, saved, bias_h);
#endif
    }
  }
}

// Fused W->H backward over L2-resident slabs of SB planes.
// Recomputes mid = conv_W(x, w_w) per slab, runs H-backward into (dmid, dW_h),
// then W-backward into (dx, dW_w). Caller provides `mid`/`dmid` (each with at
// least `min(p.Neff, SB) * p.mid` elements) and pre-zeroed FP32 accumulators
// `dw_w`/`dw_h` (and optional `dbias_w`/`dbias_h`).
template <typename E>
static inline void
route_fused_wh_back(int c, const Dw1dFusedPlanes &p, int k, int sw, int sh,
                    const E *x, const E *w_w, const E *w_h, const E *dout,
                    E *dx, float *dw_w, float *dw_h, E *mid, E *dmid,
                    cudaStream_t stream = 0, int SB = 4,
                    Dw1dActivation activation = Dw1dActivation::None,
                    const E *preactivation = nullptr, const E *bias_w = nullptr,
                    float *dbias_w = nullptr, float *dbias_h = nullptr) {
  const int spIn[2] = {p.H, p.W};
  const int spMid[2] = {p.H, p.Wout};

  for (long long s = 0; s < p.Neff; s += SB) {
    const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
    const E *xs = x + (size_t)s * p.in;
    const E *douts = dout + (size_t)s * p.out;
    E *dxs = dx + (size_t)s * p.in;
    const E *saved =
        preactivation ? preactivation + (size_t)s * p.out : nullptr;
    if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
      dispatch_smem_f32_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W,
                           sw, Dw1dActivation::None, nullptr, bias_w);
#endif
    } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
      dispatch_smem_pipe_h2_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream,
                               Dw1dAxis::W, sw, Dw1dActivation::None, nullptr,
                               bias_w);
#endif
    }
    route_back<E>(c, spMid, 2, k, mid, w_h, dmid, dw_h, douts, nb, stream,
                  Dw1dAxis::H, sh, activation, saved, dbias_h);
    route_back<E>(c, spIn, 2, k, xs, w_w, dxs, dw_w, dmid, nb, stream,
                  Dw1dAxis::W, sw, Dw1dActivation::None, nullptr, dbias_w);
  }
}
