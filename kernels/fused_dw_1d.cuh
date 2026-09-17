#pragma once

// Separable depthwise conv (NHWC), forward: convolve along W with one tap set, then along H with
// another -- out[N][D][D][C] = conv_H( conv_W(x, w_w), w_h ). Exposed as ONE call
// (dispatch_fused_wh) so callers never touch the two-pass split, the intermediate, or the tiling.
//
// Every entry is flat runtime (c, d, k) and delegates to the any-D single-axis dispatchers, so the
// whole file accepts ANY d >= 3 (not just multiples of 32).
//
// Why not a single kernel? True on-chip fusion (W then H without spilling the intermediate to
// DRAM) needs an O(K*TW) shared-memory ring buffer, which forces the width tile TW ~ 1/K and a
// QUADRATIC width re-read as K grows -- it only wins for small K (<=~16) and was removed. Instead
// we keep the flat-in-K single-axis kernel (dw1d_f32 from dw_1d.cuh, O(D) smem) and process the
// batch in slabs of SB images through a small REUSED scratch: each slab's W-pass output stays
// L2-resident for the immediately following H-pass and never round-trips DRAM, giving ~2x data
// traffic (like ideal fusion) that holds at ALL K. The slab loop is an internal launch strategy
// over the existing kernel -- not a new kernel.
//
// The backward (dispatch_fused_wh_back, at the bottom) follows the same principle: it reuses the
// unified backward entry dispatch_back_f32 (dX + dW for one axis) and the same SB-slab / L2-resident
// scratch idea to keep both backward intermediates off DRAM.
//
// An fp16 (half2) twin of both directions lives at the very bottom (dispatch_fused_wh_h2 /
// dispatch_fused_wh_back_h2). It is identical in structure but built on the SLICE ROUTERS
// (dispatch_smem_pipe_h2_mt for the forward pass, dispatch_back_h2_accum for the backward) rather
// than the compile-time template tree, so it lives entirely on the parallel-build slices and is
// exercised via the extension. The two dW reductions accumulate in FP32 across slabs (fp16
// accumulation drops small terms at large K) and are down-converted to fp16 once at the end.

#include "dw_1d.cuh"      // unified both-axis kernel dw1d_f32 + Dw1dAxis + dispatch_smem_f32_cd + h2 pipe router
#include "dw_1d_back.cuh" // unified backward entries dispatch_back_f32 / dispatch_back_h2_accum, reused per axis

// Per-axis stride makes the three planes DIFFERENT sizes -- this is the whole reason the loops
// below could not simply reuse one imgsz. Single source of truth for that geometry, shared by the
// forward slab and the backward slab:
//   in   = H * W    * C   (x, and dx)
//   mid  = H * Wout * C   (the W pass shrinks W only; also dmid)
//   out  = Hout * Wout * C
// Neither pass ever indexes the leading Z axis as anything but a batch-like fold (see Dw1dAxis in
// dw_1d.cuh: T depends only on axes AFTER the working one), so a 3D (N,Z,H,W,C) call is
// bit-identical to a 2D (N*Z,H,W,C) call with Z folded into the batch count -- the reshape is free
// (same contiguous memory). That keeps the slab chunking at ONE-PLANE granularity instead of whole
// cubic volumes (d*d*d*c at D=128 is 256 MiB/image -- bigger than L2 by itself).
struct Dw1dFusedPlanes
{
    int H, W, Hout, Wout;
    long long Neff;      // folded image count = N * Z
    size_t in, mid, out; // elements per plane
};

static inline Dw1dFusedPlanes dw1d_fused_planes(int c, const int *spatial, int rank, int sw, int sh, int N)
{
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

// ---- fused separable W->H, slab-blocked with an L2-resident intermediate ----------------------
// out = conv_H(conv_W(x, w_w, s_w), w_h, s_h) over the whole NHWC batch. The SB-image scratch is
// allocated internally on `stream` (cudaMallocAsync) so the caller supplies nothing beyond the
// input, the two tap sets, and the output. SB (default 2) sizes the L2-resident working set:
// SB*midPlane bytes must fit L2 (48 MB on L4) for the fusion to pay off; too large spills L2 and
// degrades to a plain whole-batch two-pass.
//
// The slab loop lives HERE, once, parameterized on how a single-axis pass is launched:
//   pass(spatial2, axis, stride, nb, src, wts, dst)
// The deployed entry passes a slice-router launcher; a single-TU harness passes a header-only one.
// Both drive the identical loop, so the strided/non-square plane arithmetic is what gets tested
// rather than a copy of it.
template <int SB, class E, class PassFn>
static inline void dw1d_fused_slab(int c, const int *spatial, int rank, int sw, int sh,
                                   const E *x, const E *w_w, const E *w_h, E *out, int N,
                                   cudaStream_t stream, PassFn &&pass)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};

    E *mid = nullptr; // reused SB-plane intermediate (stays L2-resident)
    cudaMallocAsync(&mid, (size_t)SB * p.mid * sizeof(E), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB); // last slab may be short
        pass(spIn, Dw1dAxis::W, sw, nb, x + (size_t)s * p.in, w_w, mid);
        pass(spMid, Dw1dAxis::H, sh, nb, (const E *)mid, w_h, out + (size_t)s * p.out);
    }
    cudaFreeAsync(mid, stream);
}

// Deployed f32 entry: drives the slab loop through the slice routers. `spatial`/`rank` carry the
// real extents and s_w/s_h the per-axis stride, so this is now the same generality as the _ext
// twin below -- that one just skips the slices (single-TU builds).
static inline void dispatch_fused_wh_shaped(int c, const int *spatial, int rank, int k, int sw, int sh,
                                            const float *x, const float *w_w, const float *w_h, float *out,
                                            int N, cudaStream_t stream = 0, int SBsel = 2)
{
    auto pass = [&](const int *s2, Dw1dAxis ax, int st, int nb, const float *src, const float *wts, float *dst)
    { dispatch_smem_f32_mt_ext(c, s2, 2, k, src, wts, dst, nb, stream, ax, st); };
    if (SBsel >= 32)
        dw1d_fused_slab<32>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 8)
        dw1d_fused_slab<8>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else
        dw1d_fused_slab<2>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
}

template <int SB = 2>
static inline void dispatch_fused_wh(int c, int d, int k, const float *x, const float *w_w,
                                     const float *w_h, float *out, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    const int sp[3] = {d, d, d};
    dw1d_fused_slab<SB>(c, sp, use_3d ? 3 : 2, 1, 1, x, w_w, w_h, out, N, stream,
                        [&](const int *s2, Dw1dAxis ax, int st, int nb, const float *src, const float *wts, float *dst)
                        { dispatch_smem_f32_mt_ext(c, s2, 2, k, src, wts, dst, nb, stream, ax, st); });
}

// Any-shape / per-axis-stride f32 entry: header-only single-axis dispatch, so it needs no slices
// and compiles in one TU when the <Klo,Khi,C,Chi> bounds are narrowed.
template <int SB = 2, int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int Cc = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static inline void dispatch_fused_wh_ext(int c, const int *spatial, int rank, int k, int sw, int sh,
                                         const float *x, const float *w_w, const float *w_h, float *out,
                                         int N, cudaStream_t stream = 0)
{
    dw1d_fused_slab<SB>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream,
                        [&](const int *s2, Dw1dAxis ax, int st, int nb, const float *src, const float *wts, float *dst)
                        { dispatch_smem_f32_ext<Klo, Khi, Cc, Chi>(c, s2, 2, k, src, wts, dst, nb, stream, ax, st); });
}

// ---- fused separable W->H BACKWARD, slab-blocked with L2-resident mid/dmid ---------------------
// Backward of the forward above: given the upstream gradient dout = dL/dout, produce dx, dw_w, dw_h
// for out = conv_H(conv_W(x, w_w), w_h). Backprop runs the two 1D-conv backwards in reverse order
// (H then W), each through the SAME unified backward entry dispatch_back_f32 (dX + dW for one axis)
// that the standalone backward uses -- exactly how the forward above reuses the unified forward
// kernel. It is flat/runtime (not a template chain like the forward) because dispatch_back_f32 is
// itself a flat runtime entry; there is no compile-time leaf to reach.
//
//   mid        = conv_W(x, w_w)            recomputed here (the forward W intermediate is not saved),
//                                          so backward is self-contained given x, w_w, w_h and dout.
//   dmid, dw_h = back_H(mid, w_h; dout)    dispatch_back_f32 axis=H -> dX=dmid, dW=dw_h
//   dx,   dw_w = back_W(x,   w_w; dmid)    dispatch_back_f32 axis=W -> dX=dx,   dW=dw_w
//
// Same slab concept as the forward: process SB images at a time through small REUSED mid/dmid
// scratches (allocated internally on `stream`) so both stay L2-resident across the three passes and
// never round-trip DRAM. dw_w/dw_h are split-K reductions over the WHOLE batch, so they are zeroed
// ONCE here and each slab ACCUMULATES into them -- dispatch_back_f32 is called with zero=false (it
// would otherwise memset dW per slab and drop earlier slabs). SB occupies the same template slot as
// the forward; override via dispatch_fused_wh_back<SB>(...).
template <int SB = 2>
static inline void dispatch_fused_wh_back(int c, int d, int k, const float *x, const float *w_w,
                                          const float *w_h, const float *dout, float *dx,
                                          float *dw_w, float *dw_h, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    // Z-fold trick (see dispatch_fused_wh above): 3D backward is bit-identical to 2D backward with
    // Z folded into the batch count, so the slab loop always chunks at one-plane granularity.
    const long long Neff = use_3d ? (long long)N * d : N;
    const size_t imgsz = (size_t)d * d * c;
    float *mid = nullptr, *dmid = nullptr; // reused SB-plane intermediates (stay L2-resident)
    cudaMallocAsync(&mid, (size_t)SB * imgsz * sizeof(float), stream);
    cudaMallocAsync(&dmid, (size_t)SB * imgsz * sizeof(float), stream);
    // dw_w/dw_h accumulate split-K partials across slabs -> zero once, then let each slab add in.
    cudaMemsetAsync(dw_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dw_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long s = 0; s < Neff; s += SB)
    {
        const int nb = (int)((Neff - s < SB) ? (Neff - s) : SB); // last slab may be short
        const float *xs = x + (size_t)s * imgsz;
        const float *douts = dout + (size_t)s * imgsz;
        float *dxs = dx + (size_t)s * imgsz;
        // recompute the forward W intermediate for this slab (stays L2-resident for the H backward)
        dispatch_smem_f32_mt(c, d, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, false);
        // back through H: (mid, w_h; dout) -> dmid (dX) + dw_h (dW, accumulated)
        dispatch_back_f32(c, d, k, mid, w_h, dmid, dw_h, douts, nb, stream, Dw1dAxis::H, false, false);
        // back through W: (x, w_w; dmid) -> dx (dX) + dw_w (dW, accumulated)
        dispatch_back_f32(c, d, k, xs, w_w, dxs, dw_w, dmid, nb, stream, Dw1dAxis::W, false, false);
    }
    cudaFreeAsync(mid, stream);
    cudaFreeAsync(dmid, stream);
}

// Deployed any-shape fused backward (slice-routed). Pass structure and extents per pass are
// identical to dispatch_fused_wh_back_ext below; only the launcher differs.
static inline void dispatch_fused_wh_back_shaped(int c, const int *spatial, int rank, int k, int sw, int sh,
                                                 const float *x, const float *w_w, const float *w_h,
                                                 const float *dout, float *dx, float *dw_w, float *dw_h,
                                                 int N, cudaStream_t stream = 0, int SB = 2)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};
    float *mid = nullptr, *dmid = nullptr;
    cudaMallocAsync(&mid, (size_t)SB * p.mid * sizeof(float), stream);
    cudaMallocAsync(&dmid, (size_t)SB * p.mid * sizeof(float), stream);
    cudaMemsetAsync(dw_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dw_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
        const float *xs = x + (size_t)s * p.in;
        const float *douts = dout + (size_t)s * p.out;
        float *dxs = dx + (size_t)s * p.in;
        dispatch_smem_f32_mt_ext(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, sw);
        dispatch_back_f32_shaped(c, spMid, 2, k, mid, w_h, dmid, dw_h, douts, nb, stream, Dw1dAxis::H, false, sh);
        dispatch_back_f32_shaped(c, spIn, 2, k, xs, w_w, dxs, dw_w, dmid, nb, stream, Dw1dAxis::W, false, sw);
    }
    cudaFreeAsync(mid, stream);
    cudaFreeAsync(dmid, stream);
}

// Deployed any-shape h2 fused backward; dW accumulates in FP32 and is down-converted once.
static inline void dispatch_fused_wh_back_h2_shaped(int c, const int *spatial, int rank, int k, int sw, int sh,
                                                    const half *x, const half *w_w, const half *w_h,
                                                    const half *dout, half *dx, half *dw_w, half *dw_h,
                                                    int N, cudaStream_t stream = 0, int SB = 4)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};
    half *mid = nullptr, *dmid = nullptr;
    cudaMallocAsync(&mid, (size_t)SB * p.mid * sizeof(half), stream);
    cudaMallocAsync(&dmid, (size_t)SB * p.mid * sizeof(half), stream);
    float *dWf_w = nullptr, *dWf_h = nullptr;
    cudaMallocAsync(&dWf_w, (size_t)k * c * sizeof(float), stream);
    cudaMallocAsync(&dWf_h, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
        const half *xs = x + (size_t)s * p.in;
        const half *douts = dout + (size_t)s * p.out;
        half *dxs = dx + (size_t)s * p.in;
        dispatch_smem_pipe_h2_mt_ext(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, sw);
        dispatch_back_h2_accum_shaped(c, spMid, 2, k, mid, w_h, dmid, dWf_h, douts, nb, stream, Dw1dAxis::H, sh);
        dispatch_back_h2_accum_shaped(c, spIn, 2, k, xs, w_w, dxs, dWf_w, dmid, nb, stream, Dw1dAxis::W, sw);
    }
    const long long n = (long long)k * c;
    const int nthr = 256, nblk = (int)((n + nthr - 1) / nthr);
    dw1d_cast_f32_to_h<<<nblk, nthr, 0, stream>>>(dWf_w, dw_w, n);
    dw1d_cast_f32_to_h<<<nblk, nthr, 0, stream>>>(dWf_h, dw_h, n);
    cudaFreeAsync(mid, stream);
    cudaFreeAsync(dmid, stream);
    cudaFreeAsync(dWf_w, stream);
    cudaFreeAsync(dWf_h, stream);
}

// Any-shape / per-axis-stride backward twin of dispatch_fused_wh_ext. Same three-pass structure as
// dispatch_fused_wh_back above, but every pass carries its OWN extents, which is what a strided
// separable op actually needs:
//   mid        = conv_W(x, w_w, s_w)          on {H, W}     -> [N][H][Wout][C]   (recomputed)
//   dmid, dw_h = back_H(mid, w_h; dout)       on {H, Wout}   -> dX is mid-shaped
//   dx,   dw_w = back_W(x,   w_w; dmid)       on {H, W}      -> dX is x-shaped
// Note the H backward runs on a NON-SQUARE {H, Wout} tensor whenever s_w > 1 -- that is exactly the
// case the extent refactor exists for, and why this path uses the header-only _ext entries rather
// than the square slice routers.
template <int SB = 2, int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int Cc = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static inline void dispatch_fused_wh_back_ext(int c, const int *spatial, int rank, int k, int sw, int sh,
                                              const float *x, const float *w_w, const float *w_h,
                                              const float *dout, float *dx, float *dw_w, float *dw_h,
                                              int N, cudaStream_t stream = 0)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};

    float *mid = nullptr, *dmid = nullptr; // both live in mid-space [H][Wout][C]
    cudaMallocAsync(&mid, (size_t)SB * p.mid * sizeof(float), stream);
    cudaMallocAsync(&dmid, (size_t)SB * p.mid * sizeof(float), stream);
    // dw_w/dw_h are split-K reductions over the WHOLE batch -> zero once, each slab accumulates.
    cudaMemsetAsync(dw_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dw_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
        const float *xs = x + (size_t)s * p.in;
        const float *douts = dout + (size_t)s * p.out;
        float *dxs = dx + (size_t)s * p.in;
        dispatch_smem_f32_ext<Klo, Khi, Cc, Chi>(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, sw);
        dispatch_back_f32_ext<Klo, Khi, Cc, Chi>(c, spMid, 2, k, mid, w_h, dmid, dw_h, douts, nb, stream, Dw1dAxis::H, false, sh);
        dispatch_back_f32_ext<Klo, Khi, Cc, Chi>(c, spIn, 2, k, xs, w_w, dxs, dw_w, dmid, nb, stream, Dw1dAxis::W, false, sw);
    }
    cudaFreeAsync(mid, stream);
    cudaFreeAsync(dmid, stream);
}

// ---- ADAPTIVE SB: pick the slab size by D (see the h2 twin below for the fp16 thresholds) -------
// SB=2 is only optimal around D~128+; small D is launch-overhead-bound so a bigger SB wins there.
// Measured directly (csrc/test_adaptive_sb.cu, D in {32,64}, N in {16..256}, K=9): the optimal SB
// per D bucket does NOT depend on batch size in the tested range -- SB=32 wins uniformly at D<=32
// (SB=64 is consistently WORSE, not better, so bigger is not always better) and SB=8 wins uniformly
// at D<=64. Keep this as flat per-D buckets, not a batch-size formula.
static inline void dispatch_fused_wh_adaptive(int c, int d, int k, const float *x, const float *w_w,
                                              const float *w_h, float *out, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    if (d <= 32)
        dispatch_fused_wh<32>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
    else if (d <= 64)
        dispatch_fused_wh<8>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
    else
        dispatch_fused_wh<2>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
}

static inline void dispatch_fused_wh_back_adaptive(int c, int d, int k, const float *x, const float *w_w,
                                                   const float *w_h, const float *dout, float *dx,
                                                   float *dw_w, float *dw_h, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    if (d <= 32)
        dispatch_fused_wh_back<32>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
    else if (d <= 64)
        dispatch_fused_wh_back<8>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
    else
        dispatch_fused_wh_back<2>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
}

// ---- fused separable W->H, half2 (fp16) forward -----------------------------------------------
// fp16 twin of dispatch_fused_wh. Same slab-blocked / L2-resident-intermediate design, but built on
// the deployed pipelined h2 forward (dispatch_smem_pipe_h2_mt -- the slice router the standalone
// p3d.dw_1d_half_pipe op uses) as the single-axis building block. Because the building block is a
// slice router (flat runtime, TUs linked at extension-build time), this path is flat runtime (c,d,k)
// and is exercised via the extension, not a single-TU harness -- exactly like the backward below.
//
// SB default is 4 (not the f32 side's 2): fp16 images are 2MB, so SB=4's 16MB working set still keeps
// mid L2-resident while giving 2x more blocks/launch than SB=2 -- measured ~1.07-1.20x over SB=2 for
// the h2 forward across K (the block-starved large-K passes benefit most). SB=2 stays optimal for f32
// because its 4MB images put SB=4 at 32MB, near the L2 edge.
// Deployed h2 entry; twin of dispatch_fused_wh_shaped.
static inline void dispatch_fused_wh_h2_shaped(int c, const int *spatial, int rank, int k, int sw, int sh,
                                               const half *x, const half *w_w, const half *w_h, half *out,
                                               int N, cudaStream_t stream = 0, int SBsel = 4)
{
    auto pass = [&](const int *s2, Dw1dAxis ax, int st, int nb, const half *src, const half *wts, half *dst)
    { dispatch_smem_pipe_h2_mt_ext(c, s2, 2, k, src, wts, dst, nb, stream, ax, st); };
    if (SBsel >= 32)
        dw1d_fused_slab<32>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 16)
        dw1d_fused_slab<16>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else if (SBsel >= 4)
        dw1d_fused_slab<4>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
    else
        dw1d_fused_slab<2>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream, pass);
}

template <int SB = 4>
static inline void dispatch_fused_wh_h2(int c, int d, int k, const half *x, const half *w_w,
                                        const half *w_h, half *out, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    const int sp[3] = {d, d, d};
    dw1d_fused_slab<SB>(c, sp, use_3d ? 3 : 2, 1, 1, x, w_w, w_h, out, N, stream,
                        [&](const int *s2, Dw1dAxis ax, int st, int nb, const half *src, const half *wts, half *dst)
                        { dispatch_smem_pipe_h2_mt_ext(c, s2, 2, k, src, wts, dst, nb, stream, ax, st); });
}

// Any-shape / per-axis-stride h2 twin of dispatch_fused_wh_ext.
template <int SB = 4, int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int G = GVAL, int Cc = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static inline void dispatch_fused_wh_h2_ext(int c, const int *spatial, int rank, int k, int sw, int sh,
                                            const half *x, const half *w_w, const half *w_h, half *out,
                                            int N, cudaStream_t stream = 0)
{
    dw1d_fused_slab<SB>(c, spatial, rank, sw, sh, x, w_w, w_h, out, N, stream,
                        [&](const int *s2, Dw1dAxis ax, int st, int nb, const half *src, const half *wts, half *dst)
                        { dispatch_smem_pipe_h2_ext<Klo, Khi, G, Cc, Chi>(c, s2, 2, k, src, wts, dst, nb, stream, ax, st); });
}

// ---- fused separable W->H, half2 (fp16) BACKWARD ----------------------------------------------
// fp16 twin of dispatch_fused_wh_back: recomputes the forward W intermediate mid=conv_W(x,w_w), then
// backprops H then W through dispatch_back_h2_accum (the fp16 dX + fp32-dW-accumulate core), keeping
// mid/dmid in an SB-image L2-resident scratch. The two dW split-K reductions accumulate over the
// WHOLE batch in FP32 (fp16 accumulation drops small terms at large K, as in the standalone h2
// backward): the fp32 accumulators dWf_w/dWf_h are zeroed once, each slab atomicAdds in, and both are
// down-converted to fp16 dw_w/dw_h once at the end. SB is the L2 knob (default 4, same as the h2
// forward and for the same reason -- measured ~1.04-1.10x over SB=2 across K).
template <int SB = 4>
static inline void dispatch_fused_wh_back_h2(int c, int d, int k, const half *x, const half *w_w,
                                             const half *w_h, const half *dout, half *dx,
                                             half *dw_w, half *dw_h, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    // Z-fold trick (see dispatch_fused_wh above): 3D backward is bit-identical to 2D backward with
    // Z folded into the batch count, so the slab loop always chunks at one-plane granularity.
    const long long Neff = use_3d ? (long long)N * d : N;
    const size_t imgsz = (size_t)d * d * c;
    half *mid = nullptr, *dmid = nullptr; // reused SB-plane intermediates (stay L2-resident)
    cudaMallocAsync(&mid, (size_t)SB * imgsz * sizeof(half), stream);
    cudaMallocAsync(&dmid, (size_t)SB * imgsz * sizeof(half), stream);
    // fp32 accumulators for the two split-K dW reductions; zeroed once, each slab atomicAdds in.
    float *dWf_w = nullptr, *dWf_h = nullptr;
    cudaMallocAsync(&dWf_w, (size_t)k * c * sizeof(float), stream);
    cudaMallocAsync(&dWf_h, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long s = 0; s < Neff; s += SB)
    {
        const int nb = (int)((Neff - s < SB) ? (Neff - s) : SB); // last slab may be short
        const half *xs = x + (size_t)s * imgsz;
        const half *douts = dout + (size_t)s * imgsz;
        half *dxs = dx + (size_t)s * imgsz;
        // recompute the forward W intermediate for this slab (stays L2-resident for the H backward)
        dispatch_smem_pipe_h2_mt(c, d, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, false);
        // back through H: (mid, w_h; dout) -> dmid (dX) + dWf_h (fp32 dW accumulator)
        dispatch_back_h2_accum(c, d, k, mid, w_h, dmid, dWf_h, douts, nb, stream, Dw1dAxis::H, false);
        // back through W: (x, w_w; dmid) -> dx (dX) + dWf_w (fp32 dW accumulator)
        dispatch_back_h2_accum(c, d, k, xs, w_w, dxs, dWf_w, dmid, nb, stream, Dw1dAxis::W, false);
    }
    // down-convert both fp32 dW accumulators to fp16 once
    const long long n = (long long)k * c;
    const int nthr = 256, nblk = (int)((n + nthr - 1) / nthr);
    dw1d_cast_f32_to_h<<<nblk, nthr, 0, stream>>>(dWf_w, dw_w, n);
    dw1d_cast_f32_to_h<<<nblk, nthr, 0, stream>>>(dWf_h, dw_h, n);
    cudaFreeAsync(mid, stream);
    cudaFreeAsync(dmid, stream);
    cudaFreeAsync(dWf_w, stream);
    cudaFreeAsync(dWf_h, stream);
}

// Any-shape / per-axis-stride h2 twin of dispatch_fused_wh_back_ext (see there for the pass
// structure). dW still accumulates in FP32 across slabs and is down-converted once at the end.
template <int SB = 4, int Klo = DW1D_K_MIN, int Khi = DW1D_K_MAX, int Cc = DW1D_C_STEP, int Chi = DW1D_C_MAX>
static inline void dispatch_fused_wh_back_h2_ext(int c, const int *spatial, int rank, int k, int sw, int sh,
                                                 const half *x, const half *w_w, const half *w_h,
                                                 const half *dout, half *dx, half *dw_w, half *dw_h,
                                                 int N, cudaStream_t stream = 0)
{
    const Dw1dFusedPlanes p = dw1d_fused_planes(c, spatial, rank, sw, sh, N);
    const int spIn[2] = {p.H, p.W};
    const int spMid[2] = {p.H, p.Wout};

    half *mid = nullptr, *dmid = nullptr;
    cudaMallocAsync(&mid, (size_t)SB * p.mid * sizeof(half), stream);
    cudaMallocAsync(&dmid, (size_t)SB * p.mid * sizeof(half), stream);
    float *dWf_w = nullptr, *dWf_h = nullptr;
    cudaMallocAsync(&dWf_w, (size_t)k * c * sizeof(float), stream);
    cudaMallocAsync(&dWf_h, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf_w, 0, (size_t)k * c * sizeof(float), stream);
    cudaMemsetAsync(dWf_h, 0, (size_t)k * c * sizeof(float), stream);
    for (long long s = 0; s < p.Neff; s += SB)
    {
        const int nb = (int)((p.Neff - s < SB) ? (p.Neff - s) : SB);
        const half *xs = x + (size_t)s * p.in;
        const half *douts = dout + (size_t)s * p.out;
        half *dxs = dx + (size_t)s * p.in;
        dispatch_smem_pipe_h2_ext<Klo, Khi, GVAL, Cc, Chi>(c, spIn, 2, k, xs, w_w, mid, nb, stream, Dw1dAxis::W, sw);
        dispatch_back_h2_accum_ext<Klo, Khi, Cc, Chi>(c, spMid, 2, k, mid, w_h, dmid, dWf_h, douts, nb, stream, Dw1dAxis::H, sh);
        dispatch_back_h2_accum_ext<Klo, Khi, Cc, Chi>(c, spIn, 2, k, xs, w_w, dxs, dWf_w, dmid, nb, stream, Dw1dAxis::W, sw);
    }
    const long long n = (long long)k * c;
    const int nthr = 256, nblk = (int)((n + nthr - 1) / nthr);
    dw1d_cast_f32_to_h<<<nblk, nthr, 0, stream>>>(dWf_w, dw_w, n);
    dw1d_cast_f32_to_h<<<nblk, nthr, 0, stream>>>(dWf_h, dw_h, n);
    cudaFreeAsync(mid, stream);
    cudaFreeAsync(dmid, stream);
    cudaFreeAsync(dWf_w, stream);
    cudaFreeAsync(dWf_h, stream);
}

// ---- ADAPTIVE SB (h2 twin) ----------------------------------------------------------------
// Validated directly (csrc/test_h2_sb.cu, D in {32,64,128,256}, N in {16,64}, K=9): SB=32 wins at
// D<=32, SB=16 at D<=64, SB=4 at D<=128 (matches the original doc-tuned flat default, which was
// benchmarked around D=128), SB=2 above that -- consistent at both N=16 and N=64, so no batch-size
// term needed here either (same finding as the f32 side).
static inline void dispatch_fused_wh_h2_adaptive(int c, int d, int k, const half *x, const half *w_w,
                                                 const half *w_h, half *out, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    if (d <= 32)
        dispatch_fused_wh_h2<32>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
    else if (d <= 64)
        dispatch_fused_wh_h2<16>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
    else if (d <= 128)
        dispatch_fused_wh_h2<4>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
    else
        dispatch_fused_wh_h2<2>(c, d, k, x, w_w, w_h, out, N, stream, use_3d);
}

static inline void dispatch_fused_wh_back_h2_adaptive(int c, int d, int k, const half *x, const half *w_w,
                                                      const half *w_h, const half *dout, half *dx,
                                                      half *dw_w, half *dw_h, int N, cudaStream_t stream = 0, bool use_3d = false)
{
    if (d <= 32)
        dispatch_fused_wh_back_h2<32>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
    else if (d <= 64)
        dispatch_fused_wh_back_h2<16>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
    else if (d <= 128)
        dispatch_fused_wh_back_h2<4>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
    else
        dispatch_fused_wh_back_h2<2>(c, d, k, x, w_w, w_h, dout, dx, dw_w, dw_h, N, stream, use_3d);
}
