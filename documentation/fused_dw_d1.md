# Separable depthwise W→H (`fused_dw_1d.cuh`) — design & findings

Op: a 1D depthwise along W then an independent one along H on NHWC, with per-axis stride:
`out = conv_H(conv_W(x, w_w, s_w), w_h, s_h)`. Goal: both passes at ~ideal traffic (read input
once, write output once = 2× data) while scaling gracefully to K=D.

The public fused op supports integer K in [2,128], with both weight sets having the
same K. Each pass uses left padding `(K-1)//2` and right padding `K-1-left`, so even
K preserves the same output extents as odd K. The slab strategy, intermediate sizes,
dtype precision, and backward crossover thresholds are unchanged.

## Independent per-axis bias

`dw_1d_fused(..., bias_w=None, bias_h=None)` computes
`conv_H(conv_W(x, w_w) + bias_w, w_h) + bias_h`, with either bias optional and
final-only activation. Each bias is `[C]`, matches input dtype/device, and is
forwarded to the same runtime single-axis epilogue. Bias vectors do not receive
spatial or slab offsets.

Backward recomputes W's intermediate with `bias_w`, even when that bias is frozen.
Otherwise H's weight gradient would be incorrect. H's bias gradient reduces its
activation-corrected incoming gradient; W's reduces dmid. Both accumulate across
all slabs, are zeroed once per operation, and use FP32 until the final low-precision
cast. A missing/unrequested bias gradient adds no accumulator or cast.

Raw fused backward returns `(dX, dW_w, dW_h, dbias_w, dbias_h)`, with optional
last entries. The W bias is also passed for recomputation, independently of whether
its gradient is requested. Module W/H/Z biases and state dictionaries agree between
fused, unfused, and checkpointed execution; activation remains final-axis only.
Use the `PROBE_SLAB` mode in `tests/bias_probe.cu` for current native checks.

## Optional final activation

Kernel-level `dw1d_fused_slab_activated<SB, Activation>` and
`dw1d_fused_back_slab_activated<SB, Activation>` accept caller-provided launch
callbacks, allowing pinned header-only callers without activated slice generation.
Activation is applied only after the final H pass: W's intermediate remains an
ordinary convolution output. Existing deployed slab dispatchers preserve their
allocation/reduction strategy and accept runtime activation through single-axis
routers.

For activated training, save H's pre-activation in a full-output buffer, not the
reused slab scratch. Forward offsets saved state by each slab's output-plane
offset; a null pointer selects inference. Activated backward requires that saved
buffer and applies the derivative only to H's incoming gradient. W backward uses
dmid without applying the derivative again. The W intermediate is recomputed as
before, and both weight gradients accumulate across every slab into caller-owned
FP32 buffers; any FP16/BF16 weight-gradient cast occurs after all slabs finish.
The low-precision rounding contract is the same as the standalone kernels.

Add `-DPROBE_SLAB` to the standalone activation probe to check final-only forward,
saved state, inference, dX, and both weight gradients. `PROBE_S` and `PROBE_SH`
select W/H strides; `PROBE_T>1` tests folded 3D planes. The probe includes a short
final slab and rectangular extents. The existing deployed slab dispatchers also
accept runtime activation and preactivation arguments, routing only H through an
activated single-axis pass. `dw_1d_fused(..., activation="relu" or "silu")` exposes
this final-only activation in PyTorch with saved-state autograd.

> **Recorded on an L4 (300 GB/s, 48 MB L2); the current box is an L40S (864 GB/s, 96 MB L2).**
> The SB tuning below is a direct function of L2 size and is therefore stale — SB=16 (64 MB) no
> longer exceeds L2. Re-measure before trusting the SB defaults.

Baseline: the naive two-pass (two kernels through a DRAM intermediate) moves **4×**
data — read input, write mid, read mid, write output — and is flat at ~108 GB/s logical
(`2·N·C·D²` bytes / time), i.e. ~217 GB/s actual, for all K.

## Fused single kernel (removed, do not retry)

A single kernel marching down H holding K W-conv intermediate rows in a smem **ring buffer**
(slot = `h % K`), so the intermediate never touched DRAM. It worked only for small K and could
not scale: the ring is `O(K·TW)` smem (TW = width tile), so holding occupancy forces `TW ~ B/K`
and the width halo re-read grows as `1 + K²/B` — **quadratic**. Measured fused/2pass (N=64):
1.95× @K=3, 1.04× @K=15, 0.71× @K=23; crossover ~K=16, hard smem ceiling K≤23 at TW=32. half2
does **not** move the wall (at CB=32 for coalescing the per-block smem in *elements* is
unchanged). A single-kernel serial two-pass is the same thing — the intermediate must live in
smem (this wall) or in L2/global (= the two-pass below).

## Scalable answer: L2-resident slab two-pass

Keep the two flat-in-K single-axis kernels (`dw1d_f32` / `dw1d_smem_pipe_h2`, `O(D)` smem) and
process the batch in **slabs of SB planes**, reusing one small `mid` so the W-pass output stays
**L2-resident** for the immediately following H-pass and never round-trips DRAM → ~2× traffic at
all K. It is a launch strategy over the existing dispatchers, correct by construction.

`dw1d_fused_slab` holds the loop **once**, parameterized on how a single-axis pass is launched
(`pass(spatial2, axis, stride, nb, src, wts, dst)`), so the deployed slice-router path and the
single-TU harness drive identical code. Z folds into the batch (`Neff = N*Z`) — only W and H are
convolved — which keeps chunking at one-plane granularity.

Per-axis stride makes the three planes different sizes, which is why the loop cannot reuse one
`imgsz`:

    in  = H * W    * C
    mid = H * Wout * C        Wout = (W-1)/s_w + 1
    out = Hout * Wout * C     Hout = (H-1)/s_h + 1

## Entry points

| entry | shape | stride | needs slices |
|---|---|---|---|
| `dispatch_fused_wh` / `_h2` (+ `_adaptive`) | square | 1 | yes |
| `dispatch_fused_wh_ext` / `_h2_ext` | any | per-axis | no (header-only) |

The deployed `_mt` path is square-only because the slice routers are, and the H pass of a strided
fused op reads a **non-square** intermediate `[N][H][W/s_w][C]`. Wiring production to per-axis
stride therefore needs an `_ext` slice family in `gen_slices.py`.

Harness (single TU, ~9 s): `nvcc -arch=sm_89 -O3 --use_fast_math -I. -DNVAL=8 -DKVAL=9 -DCVAL=64
csrc/main_fused_rect.cu -o /tmp/fusedrect`, run
`/tmp/fusedrect <check|chain|bench> H W Z s_w s_h iters warmup`. `chain` asserts the slab loop is
bit-identical to two standalone strided calls. (`csrc/main_fused.cu` is the older sliced bench and
must be linked against `slices/*.cu`; it is not a single-TU build.)

SB tuning (per-image intermediate = 4 MB; L4 L2 = 48 MB): **SB=2 (8 MB) optimal**. SB=16
(64 MB > L2) spills → collapses to ~1.0× (== whole-batch), proving the mechanism. Per-D defaults
are 32 for D≤32, 8 for D≤64, else 2 (h2: 32/16/4/2). **These key on `d` and assume a 48 MB L2;
under stride the resident set is the smaller `mid` plane, so they should be re-derived from
mid-plane bytes on the L40S.**

**Pipelined slab**: same slab loop, but both passes use the cp.async double-buffered kernels
(prefetch line g+1 while computing g — the best large-K scaling in the single-axis benchmark).

Results (L4-era, N=64, SB=2, speedup vs the 4×-traffic two-pass; GB/s logical):

| K | plain slab | pipe-slab |
|-----|------|------|
| 3   | 2.10× | **2.12×** (230) |
| 31  | 1.67× | **1.76×** (191) |
| 63  | 1.27× | **1.34×** (144) |
| 79  | 1.20× | **1.32×** (130) |
| 95  | 1.18× | **1.30×** (118) |
| 111 | 1.19× | **1.22×** (102) |
| 127 | **1.17×** (90) | 0.86× (66) |

Pipe-slab wins **+5–12% for K≤111** (peak ~+10–12% at K=79–95). At K=127 it **craters** — the
`__launch_bounds__(512)` 128-reg cap spills and drops to 1 block/SM (same K≈113 cliff as the
single-axis pipeline). The residual large-K sag of plain slab (2.10×→1.17×) is not eviction
(8 MB always fits L2) — the passes turn compute/latency-bound, so the saved DRAM is a smaller
share of runtime.

## Conclusion

- The **L2-slab two-pass is the graceful all-K path**: ~2.1× at small K (matches ideal
  fusion) down to a stable ~1.17× at K=D, always ≥ whole-batch, always correct, scales to K=D.
- **Best-of envelope**: pipe-slab for K≤111, plain slab for K≥113.
- Single-kernel fusion is a small-K-only technique (wins ≲K16, ceiling 23) — the `O(K·TW)`
  smem wall is architectural, so it was removed in favor of the slab approach.

## Per-axis stride (L40S, N=8, C=64, K=9, D=256, f32, `dispatch_fused_wh_ext`)

| s_w,s_h | 1,1 | 2,1 | 1,2 | 2,2 | 4,4 |
|---|---|---|---|---|---|
| ms | 0.481 | 0.353 | 0.388 | 0.312 | 0.271 |
| GB/s | 558 | 570 | 519 | 538 | 525 |

Wall time falls with stride while GB/s stays flat ⇒ still bandwidth-bound, and the stride saving
is real work reduction rather than a cache effect.
