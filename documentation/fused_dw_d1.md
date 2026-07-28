# Separable depthwise W→H (`fused_dw_d1.cuh`) — design & findings

Target: NVIDIA L4 (Ada, sm_89). Op: separable depthwise conv on NHWC `x[N][D][D][C]`
(N=64, C=64, D=128) — a 1D depthwise along W then an independent 1D depthwise along H
(`w_w[K][C]`, `w_h[K][C]`), zero-padded. Goal: do both passes at ~ideal traffic (read input
once, write output once = 2× data) while scaling gracefully to large K (up to K=D).

Build: `nvcc -arch=sm_89 -O3 --use_fast_math -I. -DNVAL=64 main_fused.cu -o /tmp/fusedbench64`
Run: `/tmp/fusedbench64 [K iters warmup]` (no args = K sweep 3..127). Always use `-DNVAL=64`
(the N=8 intermediate fits L2 and reports impossible >roofline GB/s — a caching artifact).

Baseline: the naive two-pass (two separate kernels through a DRAM intermediate) moves **4×**
data — read input, write mid, read mid, write output — and is flat at ~108 GB/s logical
(`2·N·C·D²` bytes / time), i.e. ~217 GB/s actual, for all K.

## Fused single kernel (removed)

A single kernel that marched down H holding K W-conv intermediate rows in a smem **ring
buffer** (slot = `h % K`), so the intermediate never touched DRAM. Height-segmented (a block
owns SH output rows; `grid.x = N·(D/SH)`) to keep occupancy up.

It **worked but only for small K, and could not scale** — removed. Why, fundamentally: the
ring is `O(K·TW)` smem (TW = width tile). To hold occupancy at large K, smem forces `TW ~ B/K`,
so the width halo re-read grows as `1 + K²/B` — **quadratic**. Measured (N=64):

| K | 3 | 11 | 15 | 19 | 23 |
|------|------|------|------|------|------|
| fused / 2pass | 1.95× | 1.21× | 1.04× | 0.83× | 0.71× |

Crossover ~K=16; hard smem ceiling K≤23 at TW=32 (`(K·TW+TW+K−1)·CB·4 ≤ 99 KB` opt-in). half2
does **not** move the wall (at CB=32 for coalescing, per-block smem in elements is unchanged;
half2 only halves *bytes* for fp16 data). A single-kernel serial two-pass is the same thing —
the intermediate must live in smem (this wall) or in L2/global (= the two-pass below).

## Scalable answer: L2-resident slab two-pass

Keep the two separate K=D-scaling single-axis kernels (`dw1d_dw_f32_w/h`, `O(D)` smem, flat in
K), but process images in **slabs of SB**, reusing one small `dmid` region so the W-pass output
stays **L2-resident** for the immediately following H-pass. The intermediate never round-trips
DRAM → ~2× traffic (like ideal fusion), at all K. It is a launch strategy over the existing
dispatchers (offset pointers), correct by construction (output == whole-batch two-pass).

SB tuning (per-image intermediate = 4 MB; L4 L2 = 48 MB): **SB=2 (8 MB) optimal**. SB=16
(64 MB > L2) spills → collapses to ~1.0× (== whole-batch), proving the mechanism.

**Pipelined slab** (`dw1d_dw_pipe_f32_w/h`): same slab loop, but W and H use cp.async
double-buffered kernels (prefetch line g+1 while computing g — the best large-K scaling in the
single-axis benchmark). The new `dw1d_dw_pipe_f32_h` convolves along H with a full-height
column per block (assumes `DBF·RX == D`, i.e. D=128).

Results (N=64, SB=2, speedup vs the 4×-traffic two-pass; GB/s logical):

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
