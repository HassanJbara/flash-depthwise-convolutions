# 1D depthwise conv BACKWARD (`dw_1d_back.cuh`) — design & findings

Backward of the 1D depthwise conv on NHWC `x/v[N][D][D][C]`, weights `w[K][C]`, zero-padded, integer K
in [2,128], stride S in {1,2,3,4}. `v = dL/dout` is the upstream gradient; we produce `dW[K][C]`
and `dX[N][D][D][C]`. Axis-generic (W/H/Z) via the same `Dw1dAxis` template as the forward.

The sliced standalone backward dispatchers accept independent spatial extents and per-axis stride
via `Dw1dExtents`, including non-square 2D and non-cubic 3D shapes.

## Optional bias gradient

Combined single-line/coarsened kernels, separate dW kernels, and scalar C=3
backward accept a trailing optional FP32 `dbias` accumulator after saved state.
It reduces activation-corrected upstream gradients over batch and all output
spatial positions. It is not derived from dW, and ordinary dX gather is unchanged.

Separate dW sums cached gradient values once, outside its KC loop. Combined
backward owns input tiles, so overlapping staged gradient halos are not reduced
indiscriminately: output `o` belongs to the tile containing `o*S`. Coarsened
blocks accumulate across their valid lines before one global flush. Packed
partials use separate float planes for adjacent real channels.

Bias scratch is added to dynamic shared memory only when requested. Existing
barriers are reused. FP16/BF16 accumulate into FP32 space appended to the existing
weight-gradient allocation and cast weights/bias once at the outer boundary.
No requested bias gradient means no extra allocation, zeroing, cast, or reduction.
Caller-owned accumulation helpers require initialized accumulators as before.

Raw ordinary/causal backward operators now return `(dX, dW, dbias)`; the final
value is `None` unless `bias_grad=True`. Public autograd supplies this flag only
for a trainable supplied bias. Frozen biases still participate in forward, and
bias-only activated training still saves the required preactivation. Fake
registrations and `torch.compile` follow the same optional-output contract.

On sampled L40S K=9 small coarsened workloads, requesting dbias added roughly
2-3 microseconds (about 7-8%), including its accumulator initialization. Sampled
large single-line/split cases were near baseline; one BF16 split case added about
1.3%. These focused results do not replace the historical tuning tables below.

## Optional activation backward

Combined dX+dW kernels (single-line and coarsened), separate dX/dW kernels, and
causal/scalar C=3 variants accept the compile-time `Dw1dActivation` policy used by
forward. For `Relu` or `Silu`, pass the matching saved pre-activation buffer as the
final argument. It must have the forward output's layout, size, and dtype and
remain valid until the backward work completes. Unlike inference forward,
activated backward requires a non-null saved-state pointer.

The derivative is applied when upstream gradients are loaded, before staging or
convolution accumulation, so both dX and dW consume the corrected gradient without
an extra pointwise launch. Padding positions do not read saved state. ReLU passes
the upstream gradient only for positive pre-activation values (zero has derivative
zero). SiLU uses `sigmoid(z) * (1 + z * (1 - sigmoid(z)))`.

FP16/BF16 ReLU masks the original scalar or packed upstream value directly: it
does not convert a gradient to FP32 and back merely to pass it through or zero it.
SiLU still uses FP32 arithmetic and rounds the result for compact gradient staging.
For sampled K=9/C=32/DBF=8 combined-backward kernels, the ReLU change removed one
packed conversion instruction without increasing register or shared-memory use;
matched event timings differed by less than 0.2%, so no meaningful speedup is claimed.

For FP16/BF16, derivative math uses FP32, but the corrected upstream gradient is
rounded back to the input dtype before entering the existing convolution backward
math. FP32 dW accumulation and its existing final cast are unchanged. `None`
retains the original gradient loads and never accesses saved state. Header helpers
retain their existing caller-owned dW initialization/accumulation contracts; adding
activation does not introduce a new zeroing or allocation step.

Use the focused probe described in `dw_1d.md`; family 3 directly checks separate
kernels even when the configured runtime crossover routes all K to combined
backward. Generated `_relu_mt` / `_silu_mt` routers are available when selected by
`DW1D_ACTIVATIONS`. Ordinary `_mt` routers perform runtime activation selection,
and the existing PyTorch backward operators receive saved preactivation from
registered autograd. `None` continues to use the original gradient path.

The fp32 and fp16/bf16 standalone backward and transposed operations support C=3 and any even
channel count >= 2 at runtime. Small K uses a fused dX+dW kernel; large K uses separate dX and dW
kernels. The scalar fp16/bf16 C=3 path accumulates dW in fp32 before casting, while even C uses
its packed channel-pair path (`Tail=false` for multiples of 32, `Tail=true` otherwise). Fused W->H
backward reuses these per-axis passes over slabs.
For a narrow check, build with `DW1D_K_MIN=9 DW1D_K_MAX=9` and
`DW1D_S_VALUES=2`; repeat at K=63 for the separate dX/dW path. See `dw_1d.md` for the
full incremental build command.

> Recorded on an L4 (300 GB/s, 48 MB L2); the current box is an L40S (864 GB/s, 96 MB L2), so the
> absolute GB/s and the L2-artifact warnings below have not been re-measured there.

Build: `nvcc -arch=sm_89 -O3 --use_fast_math -DNVAL=64 main_back.cu -o /tmp/dwback64`
Run: `/tmp/dwback64 [K iters warmup]` (no args = K sweep 3..127). Use `-DNVAL=64` for honest
DRAM numbers (smaller N fits L2 and reports >roofline GB/s — a caching artifact).

## Math (r = floor((K-1)/2))

Forward, dX, dW, and fused backward use the same left-padding offset for both
parities. Causal kernels instead use r=K-1. The following equations show stride 1:

$$dW[k,c] = \sum_{n,\text{row},\text{col}} v[n,\text{row},\text{col},c]\cdot x[n,\text{row},\text{col}+k-r,c]$$
$$dX[n,\text{row},\text{col}',c] = \sum_{k} v[n,\text{row},\text{col}'-k+r,c]\cdot w[k,c]$$

For stride S, input position is `ipos = opos*S + k - r`; dX gathers only taps for
which `ipos+r-k` is divisible by S and the resulting output index is in range.
The existing window bounds and partial KC chunks work for even K without a new algorithm.
Transposed convolution reuses this dX gather unchanged. Its even-K PyTorch reference
is `conv_transpose` with zero numeric padding followed by cropping r from the start
and K-1-r from the end of the working axis, rather than symmetric `padding=K//2`.
That crop is only a test reference; production padding remains implicit in CUDA indexing.

- **`dX` is gathered directly from `v` and `w`** by a dedicated kernel (`dw1d_dX_f32` / `dw1d_dX_h2`):
  every `(opos,kx)` tap maps to exactly one input position, so there is **no reversed-weight copy
  and no reuse of the forward kernel**. It is output-stationary and needs no atomics. (The older
  "forward conv of `v` with reversed `w`" formulation — sub $j=K-1-k$ gives identical offsets and
  padding — is why the reuse worked, but it cost a weight-reversal pass; `main_back.cu` still
  benchmarks it for comparison.) Under stride S>1 the gather adds a divisibility test: input
  position `ipos` only receives taps with `(ipos + r) % S == kx % S`.
- **`dW` is a reduction over the whole `(n,row,col)` domain into a tiny `[K,C]`.** Each block
  owns only a slice of that domain, so it forms a **partial** `dW` → split-K: accumulate a
  per-block `[K][CB]` partial in smem, then one `atomicAdd` per `(k,ch)` into global `dW`.

## Kernels (the two-kernel envelope)

Block folds `(n,row)` onto `grid.x`, owns CB=32 channels × DB=DBF·RX=128 cols; block
(32×16)=512 threads, each thread owns RX=8 output cols. Dynamic smem, opt-in via
`cudaFuncAttributeMaxDynamicSharedMemorySize`. Dispatch mirrors `dw_1d.cuh` (`<C,D,RX>`, K-walk).

- **`dw1d_fused_back_f32`** (small K): one pass computes `dX` **and** `dW`, loading `v` once
  (shared by both grads) → **3× data traffic**. Stages a `v` halo (dX + dW center) + an `x`
  halo (dW) + a `[K][CB]` partial. `dX` is output-stationary; `dW` does one smem
  `atomicAdd(dwp[k][ch])` per thread per k, flushed to global at the end.
- **separate** (large K) = dedicated `dX` gather **+** a standalone `dW`
  kernel → `v` loaded twice (**4× traffic**), but each half is lighter:
  - **`dw1d_dX_f32`**: output-stationary gather from a `v` window, no atomics.
  - **`dw1d_dW_f32`** (atomic, reference): `v`-center + `x`-halo, `[K][CB]` smem partial, atomic.
  - **`dw1d_dW_f32_r`** (**the winner**): register-tiles the `x` sub-window. See below.

## The `dW` tuning: register-tile the x-window

ncu on the atomic `dW` @K=95 showed **248 M shared LOADS** dominating 45 M shared atomics — the
`x`-window re-reads (`K·RX` loads per thread) are the wall, *not* the atomics (bank conflicts
< 0.1%) and *not* occupancy. Fix: per **kx-chunk** of KC taps, load the `x` sub-window
`xr[RX+KC-1]` into registers **once** and reuse it across all KC taps → shared loads drop from
`K·RX` to `(K/KC)·(RX+KC-1)` (**≈2.7×**, 248 M → 92 M). The partial becomes a rolling `[KC][CB]`
(keeps smem small → 2 blocks/SM), `v` stays register-cached, the window index is clamped to
`SW-1` (no pad → saves ~1 KB smem), and dwp is re-zeroed during the flush (2 syncs/chunk not 3).

**Adaptive KC** (baked into the dispatcher): KC=16 for K≤121, KC=8 for K≥123 — the cliff is
sharp (K=121 KC16 85 GB/s → K=123 KC16 64) where smem tips 2→1 block/SM.

## Profiling & why the envelope splits

- **fused wins small K:** @K=11 it is DRAM-bound (DRAM 91%, 2 blocks/SM). Loading `v` once
  (3× vs 4× traffic) is the win while both paths sit near the roofline.
- **fused loses large K:** @K=95 the *double* halo window + `[K][CB]` partial (~69 KB) force
  **1 block/SM** (33% occ, DRAM 31%, SM 85%) from ~K=47 on. The separate path keeps `dX` on
  the fast DRAM-bound forward kernel and runs a lighter `dW`, so it finishes sooner.
- **`dW` is not compute- or DRAM-bound** — ncu `dw1d_dW_f32_r` @K=127 (worst point):

  | FMA | ALU | issue | **l1tex (smem)** | DRAM | occ |
  |----:|----:|------:|-----------------:|-----:|----:|
  | 17% | 31% | 49% | **64%** | 40% | 66% |

  The ceiling is the **shared-memory pipe + latency**; FMA is 83% idle (~3 TFLOP/s ≈ 10% of
  the ~30 TFLOP/s f32 peak). `dW` runs at ~42% of its 2-tensor DRAM roofline (~1.8 ms ideal
  vs ~4.25 ms @K=95) — headroom is gated by smem traffic/latency, not flops.

**Tensor cores don't help.** They raise the FP ceiling (idle) and depthwise has no
cross-channel contraction: per channel `dW` is a GEMV ($M{=}1$), wasting ≥15/16 of every MMA
tile; the dense-im2col alternative computes the full $C{\times}C$ channel mix and discards the
off-diagonal (**64× wasted FLOPs**), and would force f16/tf32 that wrecks the `relW ~3e-5`
accuracy. The right lever was cutting smem traffic — done via register-tiling.

## Result (L4, N=64) — envelope: fused ≤ K35, separate ≥ K39

| K | fused ms (GB/s, 3×) | separate ms (GB/s, 4×) | best | sep/fused |
| ----: | --------------------: | -----------------------: | :----: | ----------: |
| 7 | **3.48** (231) | 4.50 (239) | fused | 0.77× |
| 15 | **3.41** (236) | 4.68 (230) | fused | 0.73× |
| 31 | **4.91** (164) | 5.15 (209) | fused | 0.95× |
| 47 | 7.60 (106) | **5.98** (180) | sep | 1.27× |
| 63 | 9.27 (87) | **6.63** (162) | sep | 1.40× |
| 95 | 12.61 (64) | **8.47** (127) | sep | 1.49× |
| 127 | 15.96 (50) | **11.01** (97) | sep | 1.45× |

`dW`-only, register-tiled vs atomic (GB/s, 2× traffic): K31 208/194, K63 163/146, K95 126/96,
K127 95/79 (1.05×→1.3×→1.2×). `dX` is already DRAM-bound (~194 GB/s @K95) and optimal.
All paths verified against a CPU reference (relW ~3e-5, relX ~1e-7).

## Dead ends (measured, removed)

- **register-tiled fused** (`dw1d_fused_back_f32_r`): tiles both halo windows. Improved fused
  at mid-K but never beat the separate path, and its two halo windows keep it at 1 block/SM
  regardless — at K=127 it was *worse* than plain fused. Register-tiling fixes loads, not occupancy.
- **chunked-only `dW`** (`dw1d_dW_f32_c`): rolling `[KC][CB]` partial alone. Reached 2 blocks/SM
  but l1tex rose 71%→90% — occupancy was never the limiter, the smem pipe is. Wash.
- **transposed `dW`** (`dw1d_dW_f32_t`): thread owns `(ch, kx-lane)`, reduces spatially in
  registers (no smem atomics). 0.75–0.9×: parallelizing k across lanes re-reads `v` from smem
  per lane (l1tex saturated at 97%), losing the `v`-register reuse.

## Recommendation

Ship **fused for K ≤ 35** and **separate (dedicated `dX` gather + register-tiled `dW`) for K ≥ 39**.
`dX` is optimal; `dW` is smem-pipe/latency-bound with ~2× roofline headroom that only a
lower-smem-traffic reformulation (e.g. warp-shuffle reduction) could reclaim — not tensor
cores, not cp.async. Left here as the point of diminishing returns.

---

# FP16 (`half2`) backward — design & tuning

Same math and envelope as the f32 side, in the `half2` section of `dw_1d_back.cuh`. Standalone
harness `main_back_h2.cu`:

Build: `nvcc -arch=sm_89 -O3 --use_fast_math -DNVAL=64 main_back_h2.cu -o /tmp/dwbackh2_64`
Run: `/tmp/dwbackh2_64 [K iters warmup]` (no args = K sweep). `-DNVAL=64` mandatory (at N=8 the
fp16 working set fits L2 and reports impossible >roofline GB/s).

## Design (mirrors the f32 trio)

- **`half2` I/O, `float2` accumulation.** Load/store `half2` for DRAM bandwidth but accumulate in
  `float2` (fp32) so the reduction keeps `relW ~4e-5`. Only intrinsics are used
  (`__half22float2`, `__float22half2_rn`, `__float2half2_rn`, `fmaf`) so the header also compiles
  under the PyTorch ext's `-D__CUDA_NO_HALF_*` flags.
- **`dW` reduces into an fp32 scratch** `dW[K][C]` (split-K, as f32), down-converted to `half` at
  the very end by `dw1d_cast_f32_to<E>`. `dX` is exact in `half`.
- **Kernels:** `dw1d_fused_back_h2` (dX+dW, small K), `dw1d_dW_h2` (atomic, reference),
  `dw1d_dW_h2_r` (register-tiled, **the winner**), `dw1d_dX_h2` (dedicated gather); combined entry
  `dispatch_back_h2`. `CBH = 32` half2-channels covers all 64 real channels (`grid.z = (C/2)/CBH = 1`).

## Why the `half2` `dW` needs *different* tuning than f32

The f32 `dW` was **smem-load bound** and register-tiling alone fixed it. In `half2` the loads are
already half the bytes, so cutting them further is not the wall — the `half2` `dW` is
**occupancy / smem-latency bound**. Both naive variants pin at **33 % occupancy (1 block/SM)** for
*different* reasons: the atomic kernel is **smem-limited** (full `[K][CB]` partial, ~24 KB), the
register-tiled kernel is **register-limited** (the `float2 xr[]` staging pushes it to 76 regs).
Two levers, cumulative **~1.5–1.6×** on `dW`:

1. **Occupancy-aware `KC` + `__launch_bounds__`.** The dispatcher picks the *largest* `KC` that
   still lets **two blocks co-reside** per SM (66 % occ): register-bound `KCreg = 10` for RX=8
   (K ≲ 100), smem-budget-bound for large K (`KC = 5` @K=127). `KC = 12` tips to 1 block/SM — a
   sharp cliff. `__launch_bounds__(CB·DBT = 512, 2)` then caps registers at 64 so 2-block
   residency is guaranteed rather than living on a zero-margin knife-edge.
2. **SoA smem partial (kills bank conflicts).** A `float2 [K][CB]` partial gives every smem
   `atomicAdd` an 8-byte stride → bank `2·ch` → **2-way conflicts** (31.7 M conflict loads @K=95).
   Splitting it into **two `float` planes** `dwx`/`dwy` makes the bank `= ch` (conflict-free) →
   **0.4 M** (76× fewer), a further **1.25×**. Same byte footprint; applied to all three h2 kernels.

## Profiling (ncu, `dw1d_dW_h2_r` SoA @K=95)

| SM (l1tex) | DRAM | smem-conflict loads | regs | occupancy |
|-----------:|-----:|--------------------:|-----:|----------:|
| 67.6 % | 36.7 % | 0.4 M (was 31.7 M) | 64 | 66 % |

`dW` has moved from smem-latency-bound toward DRAM-approaching; SM throughput is now the ceiling.

## Result (L4, N=64) — envelope: fused ≤ K31, separate ≥ K33

Crossover is at **K≈33** (K31 fused 3.02 vs sepR 3.07 ms — a tie; K35 sepR 3.15 vs fused 3.67 =
**1.17×**), so `DW1D_BACK_H2_FUSED_KHI = 31`. Best-of-envelope total (fused = 3-tensor traffic,
separate = 4-tensor):

| K | fused ms | separate ms | best | sep/fused |
| ----: | ---------: | ------------: | :----: | ----------: |
| 15 | **1.77** | 2.48 | fused | 0.71× |
| 31 | **3.02** | 3.07 | fused | 0.99× |
| 35 | 3.67 | **3.15** | sep | 1.17× |
| 47 | 4.50 | **3.45** | sep | 1.30× |
| 63 | 5.93 | **4.34** | sep | 1.37× |
| 95 | 8.37 | **5.70** | sep | 1.47× |
| 127 | 10.69 | **7.84** | sep | 1.36× |

`dW`-only, register-tiled vs atomic (ms): K31 1.92/1.93 (1.00×), K47 2.33/3.22 (**1.39×**), K63
2.90/3.87 (1.33×), K95 4.01/5.25 (1.31×), K127 5.56/6.62 (1.19×) — rtile wins for K ≥ 35 and ties
at small K (handled by the fused path anyway). **Cumulative `dW` speedup** (naive `float2`/KC16 →
tuned SoA): K63 4.60 → 2.90 (**1.59×**), K95 6.03 → 4.01 (**1.50×**), K127 8.28 → 5.56 (**1.49×**).
`dX` is already DRAM-bound and unchanged. All paths verified vs the
CPU reference: `relW ~4e-5`, `relX ~3–4e-4`, end-to-end `half` `dW` `relW ~3–4e-4`.

## Dead end (measured, removed)

- **chunked-only `dW`** (`dw1d_dW_h2_c`): rolling `[KC][CB]` partial + *direct* per-tap smem loads
  (no register staging) — low on both registers and smem, so it reached 2 blocks/SM. But without
  the staged reuse the extra smem loads made it strictly slower than the tuned register-tiled
  kernel everywhere (K95 chunk 5.95 vs rtile 3.80 ms). It was a stepping stone; removed.

## Recommendation

Ship **fused for K ≤ 31** and **separate (dedicated `dX` gather + register-tiled SoA `dW`) for
K ≥ 33**. The `half2` `dW` is now ~SM-throughput-bound (SM 68 % / DRAM 37 %); the remaining
headroom lives in the **16-way cross-col-tile smem-atomic reduction** — reclaiming it needs a
warp-shuffle / different-tiling reformulation, with diminishing returns from here.
