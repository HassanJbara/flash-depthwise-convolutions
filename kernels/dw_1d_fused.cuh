#pragma once

// Separable depthwise conv (NHWC), forward: convolve along W with one tap set,
// then along H with another -- out[N][D][D][C] = conv_H( conv_W(x, w_w), w_h ).
// Exposed as ONE call (dispatch_fused_wh) so callers never touch the two-pass
// split, the intermediate, or the tiling.
//
// Every entry is flat runtime (c, d, k) and delegates to the any-D single-axis
// dispatchers, so the whole file accepts ANY d >= 3 (not just multiples of 32).
//
// Why not a single kernel? True on-chip fusion (W then H without spilling the
// intermediate to DRAM) needs an O(K*TW) shared-memory ring buffer, which
// forces the width tile TW ~ 1/K and a QUADRATIC width re-read as K grows -- it
// only wins for small K (<=~16) and was removed. Instead we keep the flat-in-K
// single-axis kernel (dw1d_f32 from dw_1d.cuh, O(D) smem) and process the batch
// in slabs of SB images through a small REUSED scratch: each slab's W-pass
// output stays L2-resident for the immediately following H-pass and never
// round-trips DRAM, giving ~2x data traffic (like ideal fusion) that holds at
// ALL K. The slab loop is an internal launch strategy over the existing kernel
// -- not a new kernel.
//
// The backward (dispatch_fused_wh_back, at the bottom) follows the same
// principle: it reuses the unified backward entry dispatch_back_f32 (dX + dW
// for one axis) and the same SB-slab / L2-resident scratch idea to keep both
// backward intermediates off DRAM.
//
// An fp16 (half2) twin of both directions lives at the very bottom
// (dispatch_fused_wh_h2 / dispatch_fused_wh_back_h2). It is identical in
// structure but built on the SLICE ROUTERS (dispatch_smem_pipe_h2_mt for the
// forward pass, dispatch_back_h2_accum for the backward) rather than the
// compile-time template tree, so it lives entirely on the parallel-build slices
// and is exercised via the extension. The two dW reductions accumulate in FP32
// across slabs (fp16 accumulation drops small terms at large K) and are
// down-converted to fp16 once at the end.

#include "common.cuh"
#include <type_traits>

// Stream-ordered scratch allocator for the slab intermediates (mid/dmid, dW
// staging). Defaults to cudaMallocAsync; the PyTorch extension overrides it
// with the caching allocator, because the default async pool (release threshold
// 0) unmaps its memory at every sync, which made each fused call re-map up to
// SB planes of scratch (~1.5 ms for a 512 MB slab on A100).
#ifndef DW1D_SCRATCH_ALLOC
#define DW1D_SCRATCH_ALLOC(pp, bytes, stream)                                  \
  cudaMallocAsync((pp), (bytes), (stream))
#define DW1D_SCRATCH_FREE(p, stream) cudaFreeAsync((p), (stream))
#endif
#include "bwd/dw_1d_f32_back.cuh"
#include "bwd/dw_1d_half_back.cuh"

// Per-axis stride makes the three planes DIFFERENT sizes -- this is the whole
// reason the loops below could not simply reuse one imgsz. Single source of
// truth for that geometry, shared by the forward slab and the backward slab:
//   in   = H * W    * C   (x, and dx)
//   mid  = H * Wout * C   (the W pass shrinks W only; also dmid)
//   out  = Hout * Wout * C
// Neither pass ever indexes the leading Z axis as anything but a batch-like
// fold (see Dw1dAxis in dw_1d.cuh: T depends only on axes AFTER the working
// one), so a 3D (N,Z,H,W,C) call is bit-identical to a 2D (N*Z,H,W,C) call with
// Z folded into the batch count -- the reshape is free (same contiguous
// memory). That keeps the slab chunking at ONE-PLANE granularity instead of
// whole cubic volumes (d*d*d*c at D=128 is 256 MiB/image -- bigger than L2 by
// itself).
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

// Fused W->H forward over L2-resident slabs of SB planes.
// Runs W-conv into a reused slab buffer `mid`, then H-conv into `out`.
template <typename E>
static inline void
dispatch_fused_wh(int c, const int *spatial, int rank, int k, int sw, int sh,
                  const E *x, const E *w_w, const E *w_h, E *out, int N,
                  cudaStream_t stream = 0, int SB = 4,
                  Dw1dActivation activation = Dw1dActivation::None,
                  E *preactivation = nullptr, const E *bias_w = nullptr,
                  const E *bias_h = nullptr) {
  const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
  const int spIn[2] = {p.H, p.W};
  const int spMid[2] = {p.H, p.Wout};
  const int slab = p.Neff < SB ? (int)p.Neff : SB;

  E *mid = nullptr;
  DW1D_SCRATCH_ALLOC(&mid, (size_t)slab * p.mid * sizeof(E), stream);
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
  DW1D_SCRATCH_FREE(mid, stream);
}

// Fused W->H backward over L2-resident slabs of SB planes.
// Recomputes mid = conv_W(x, w_w) per slab, runs H-backward into (dmid, dW_h),
// then W-backward into (dx, dW_w). For 16-bit types, dW/dbias accumulate in
// FP32 across slabs and are cast to E once at the end.
template <typename E>
static inline void dispatch_fused_wh_back(
    int c, const int *spatial, int rank, int k, int sw, int sh, const E *x,
    const E *w_w, const E *w_h, const E *dout, E *dx, E *dw_w, E *dw_h, int N,
    cudaStream_t stream = 0, int SB = 4,
    Dw1dActivation activation = Dw1dActivation::None,
    const E *preactivation = nullptr, const E *bias_w = nullptr,
    E *dbias_w = nullptr, E *dbias_h = nullptr) {
  const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
  const int spIn[2] = {p.H, p.W};
  const int spMid[2] = {p.H, p.Wout};
  const int slab = p.Neff < SB ? (int)p.Neff : SB;
  E *mid = nullptr, *dmid = nullptr;
  DW1D_SCRATCH_ALLOC(&mid, (size_t)slab * p.mid * sizeof(E), stream);
  DW1D_SCRATCH_ALLOC(&dmid, (size_t)slab * p.mid * sizeof(E), stream);

  float *dWf_w = nullptr, *dWf_h = nullptr;
  const size_t weightCount = (size_t)k * c;
  const size_t count_w = weightCount + (dbias_w ? c : 0);
  const size_t count_h = weightCount + (dbias_h ? c : 0);

  if constexpr (std::is_same_v<E, float>) {
    cudaMemsetAsync(dw_w, 0, weightCount * sizeof(float), stream);
    cudaMemsetAsync(dw_h, 0, weightCount * sizeof(float), stream);
    if (dbias_w)
      cudaMemsetAsync(dbias_w, 0, (size_t)c * sizeof(float), stream);
    if (dbias_h)
      cudaMemsetAsync(dbias_h, 0, (size_t)c * sizeof(float), stream);
  } else {
    DW1D_SCRATCH_ALLOC(&dWf_w, count_w * sizeof(float), stream);
    DW1D_SCRATCH_ALLOC(&dWf_h, count_h * sizeof(float), stream);
    cudaMemsetAsync(dWf_w, 0, count_w * sizeof(float), stream);
    cudaMemsetAsync(dWf_h, 0, count_h * sizeof(float), stream);
  }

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
      dispatch_back_f32(c, spMid, 2, k, mid, w_h, dmid, dw_h, douts, nb, stream,
                        Dw1dAxis::H, false, sh, activation, saved, dbias_h);
      dispatch_back_f32(c, spIn, 2, k, xs, w_w, dxs, dw_w, dmid, nb, stream,
                        Dw1dAxis::W, false, sw, Dw1dActivation::None, nullptr,
                        dbias_w);
#endif
    } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
      dispatch_smem_pipe_h2_mt(c, spIn, 2, k, xs, w_w, mid, nb, stream,
                               Dw1dAxis::W, sw, Dw1dActivation::None, nullptr,
                               bias_w);
      dispatch_back_h2_accum(c, spMid, 2, k, mid, w_h, dmid, dWf_h, douts, nb,
                             stream, Dw1dAxis::H, sh, activation, saved,
                             dbias_h ? dWf_h + weightCount : nullptr);
      dispatch_back_h2_accum(c, spIn, 2, k, xs, w_w, dxs, dWf_w, dmid, nb,
                             stream, Dw1dAxis::W, sw, Dw1dActivation::None,
                             static_cast<const E *>(nullptr),
                             dbias_w ? dWf_w + weightCount : nullptr);
#endif
    }
  }

  if constexpr (!std::is_same_v<E, float>) {
    const long long n = (long long)weightCount;
    const int nthr = 256, nblk = (int)((n + nthr - 1) / nthr);
    if (dbias_w)
      dw1d_cast_gradients<<<(count_w + nthr - 1) / nthr, nthr, 0, stream>>>(
          dWf_w, dw_w, n, dbias_w, c);
    else
      dw1d_cast_f32_to<<<nblk, nthr, 0, stream>>>(dWf_w, dw_w, n);
    if (dbias_h)
      dw1d_cast_gradients<<<(count_h + nthr - 1) / nthr, nthr, 0, stream>>>(
          dWf_h, dw_h, n, dbias_h, c);
    else
      dw1d_cast_f32_to<<<nblk, nthr, 0, stream>>>(dWf_h, dw_h, n);
    DW1D_SCRATCH_FREE(dWf_w, stream);
    DW1D_SCRATCH_FREE(dWf_h, stream);
  }
  DW1D_SCRATCH_FREE(mid, stream);
  DW1D_SCRATCH_FREE(dmid, stream);
}
