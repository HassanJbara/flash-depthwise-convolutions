# 1D depthwise conv (`dw_1d.cuh`) — design & findings

Target: NVIDIA L4 (Ada, sm_89). Op: 1D depthwise conv along a single spatial axis of an NHWC
tensor `x[N][H][W][C]` with `H=W=D` (N=64, C=64, D=128, weights `w[K][C]`). The forward f32
kernel is axis-agnostic: the SAME body runs the W-pass or the H-pass, selected by a
compile-time factor `T` (see **Layout & indexing**). Goal was flat scaling in K toward a
compute-bound regime.

Source is split for parallel builds: kernels + dispatchers live in the header `dw_1d.cuh`;
`main.cu` is the test/bench harness; `slices/slice_*.cu` each instantiate one K-range in its own
translation unit so `nvcc` compiles the instantiation tree across cores.

Build: `make` (harness -> `build/dwtest`), `make header` (type-check `dw_1d.cuh` on its own),
`make run ARGS="K TX iters warmup"`; override arch/size via `make ARCH=sm_89 NVAL=64`.
Run: `./build/dwtest [K TX iters warmup]` (no args = K sweep 31..D step 4).

## Kernel variants

- **register-only** (removed; formerly `dw1d_f32/h2` + `BENCH_REG=1`): each thread owned 1
  channel + RX=8 output columns and loaded a `win[RX+K-1]` register window once. Cratered at
  K≈50–60: the window array grows with K → register pressure/occupancy collapse + local-memory
  spills. Deleted — the `dw1d_f32` name is now **reused** for the tiled-smem kernel below.

- **tiled smem** (`dw1d_f32` for f32, `dw1d_smem_h2` for h2): one block owns CB≤CT=32 channels
  + `DB = DBT*RX` positions of one folded line along the working axis. Stage the tile + its K-1
  halo into smem once, `__syncthreads()`, then K smem loads/output. Register use is O(RX),
  constant in K → no spill cliff. Flat ~230 GB/s to K≈75, then declines. `dw1d_f32` is the
  unified W/H kernel (see **Layout & indexing**); `dw1d_smem_h2` is still W-only
  (`rowbase = blockIdx.x*D`).

- **~~smem + register sliding-window~~** (removed): chunked the K taps to cut smem loads.
  Correct but zero speedup — smem bandwidth was never the limiter (see profiling). Deleted.

- **double-buffered cp.async pipeline** (`dw1d_smem_pipe_f32/h2`): each block does G=2 rows,
  prefetches row g+1 into a 2nd smem buffer (cp.async) while computing row g, so DRAM stays
  busy through the compute phase. Needs `__launch_bounds__(CT*(128/RX))` (else h2 hits
  `cudaErrorLaunchOutOfResources` >128 regs at high K) and smem opt-in via
  `cudaFuncAttributeMaxDynamicSharedMemorySize` (2× footprint > 48 KB).

## Layout & indexing

The tensor is NHWC `x[N][H][W][C]` with `H=W=D`. A 1D depthwise pass convolves along ONE
spatial axis (the *working axis*); every other dim is just "some line to process". The `dw1d_f32`
kernel folds all non-working dims onto `grid.x` and processes `DB = DBT*RX` positions of the
working axis per block, so ONE body serves any axis. Each element address is

    addr = ((leadingIdx * D + workingIdx) * T + trailingIdx) * C + c

with, from the block/thread indices,

    leadingIdx  = blockIdx.x / T                   // dims BEFORE the working axis (folded)
    trailingIdx = blockIdx.x % T                   // dims AFTER  the working axis (folded)
    workingIdx  = blockIdx.y * (DBT*RX) + local    // position along the working axis
    c           = blockIdx.z * CB + threadIdx.x    // channel (contiguous => coalesced)

`T` is the product of the spatial extents that come AFTER the working axis in memory order
(the stride, in units of the working axis, between consecutive leading lines):

| pass | working axis | T   | leadingIdx    | trailingIdx |
|------|--------------|-----|---------------|-------------|
| W    | W (last)     | 1   | folded (n,h)  | 0           |
| H    | H            | D   | n             | w           |

(For a 3D cubic domain `x[N][D][D][D][C]` the depth-axis pass would use `T = D*D`.)

Grid: `grid.x = N*D` = the folded non-working count `leading*T + trailing` (can exceed the
65535 cap that limits `grid.y/z`); `grid.y = D/DB` = working-axis tiles; `grid.z = C/CB` =
channel groups.

Because `T` is a compile-time template constant, the index math is free:
- `T = 1` (W-pass): `/1`, `%1`, `*1` fold away — the addressing is bit-identical to the old
  W-only `rowbase = blockIdx.x*D` code, so unification costs nothing.
- `T = D = 128` (H-pass): a power of two, so `/T` and `%T` become a shift and a mask.

The kernel is DRAM-bound (~89% of roofline), so this per-block index arithmetic is fully
hidden. Only `dw1d_f32` is unified this way; the h2 (`dw1d_smem_h2`) and pipelined
(`dw1d_smem_pipe_f32/h2`) kernels are still W-only (`rowbase = blockIdx.x*D`).

## Profiling (ncu, needs `sudo /usr/local/cuda/bin/ncu ...`) — smem kernel @ K=111

- DRAM throughput **89.8%**; L1/TEX (smem) 68%; Compute(SM) 68%; achieved occupancy 98%.
- DRAM bytes ≈ **constant** in K (~600 MB total; ideal in+out = 536 MB, ~11% overhead from
  weights/partial sectors).

Conclusion: the kernel is **DRAM-bandwidth bound (~89% of roofline)**, not smem-bound. That
is why the sliding-window variant gave nothing. The mild decline at high K is imperfect
load/compute overlap: the bulk-load → sync → bulk-compute structure serializes DRAM and
compute per block, and with only 3 blocks/SM the growing compute phase (∝K) de-saturates DRAM.

## Pipeline result — crossover at K≈113

| K | smem_f32 GB/s | pipe_f32 GB/s |
|-----|------|------|
| 95  | 200  | **229** |
| 107 | 188  | **216** |
| 111 | 183  | **210** |
| 115 | 179  | **190** |
| 119 | **174** | 167 |
| 127 | **168** | 131 |

Pipeline holds ~230 GB/s flat and wins **~+15% for K≈75–111**. Past K≥115 the 2× smem drops
it to 1 block/SM *and* the 128-reg cap forces spills (ptxas: pipe_f32 K=127 = 128 regs +
160/248 B spill vs 8 B at K=111; plain smem = 40 regs, 0 spill) → it craters.

Net: **pipeline for K≤~111, plain smem for K≥115.** Both kept in the harness.

## Note on the goal

With D=128, K≤D is the only meaningful range (a kernel wider than the row is degenerate).
The compute-bound crossover needs K≈200 (AI past the ~100 ridge), which is unreachable here —
compute is still only 68% at K=127. So the op is fundamentally memory-bound for all valid K;
"flat scaling until compute-bound" is achieved on the flat side (~89% roofline) but never
crosses into compute-bound. No further tuning pursued.
