# 1D depthwise conv (`dw_1d.cuh`) — design & findings

Op: 1D depthwise conv along ONE spatial axis of an NHWC tensor (2D `x[N][H][W][C]` or 3D
`x[N][Z][H][W][C]`), weights `w[K][C]`, integer K in [2,128], zero padding with
`left = (K-1)//2`, `right = K-1-left`, stride
`S` in {1,2,3,4}. Spatial extents are independent — nothing requires `H==W`.

## Optional bias

Forward kernels and header launch helpers accept a trailing optional bias pointer,
after `preactivation`. Null means no bias. The public `dw_1d` and `dw_1d_causal`
functions expose keyword-only `bias=None`; the tensor must have shape `[C]` and
match input dtype/device. Packed FP16/BF16 and scalar C=3 paths are supported.

The original zero-initialized dot product is unchanged. Bias is loaded once per
thread/channel or channel pair and added in FP32 after the tap loop, before output
conversion and activation. Saved preactivation includes bias. Selection is runtime,
with a block-uniform pointer check; there are no separate biased slice families.

Modules default to `bias=True`. Use `bias=False` for legacy bias-free state dicts.
Under module autocast, parameters may remain FP32; bias is cast differentiably to
the computation dtype, following the existing weight path.

The bias work was measured on L40S/sm_89 with CUDA 13.2 against preserved original
binaries. Sampled K=9 FP32 forward timings were effectively neutral, and small
FP16/BF16 forward overhead was around 1-2%. A repeated K=127 packed W-axis sample
showed about 2% FP16 and 3.3% BF16 no-bias overhead. Runtime selection is therefore
not claimed to be free for every configuration; no major regression was observed
in the targeted probes. These are local comparisons, not updated roofline tables.

## Optional kernel activation

The forward kernels and header-only launch helpers accept a trailing compile-time
`Dw1dActivation` argument: `None` (default), `Relu`, or `Silu`. Ordinary and causal
passes support all three choices in FP32, FP16, and BF16, including packed channels
and the scalar C=3 path. Activation is fused into the output epilogue.

Activated launches accept an optional `preactivation` pointer before bias. For training,
provide a separate caller-owned buffer with the output's layout, size, and dtype;
forward stores the biased convolution result there before applying activation. Pass null
for inference. `None` performs no activation or saved-state accesses.

FP16/BF16 first round the FP32 convolution accumulator to the output dtype, then
evaluate activation in FP32 and round the activated output. The saved value is that
rounded convolution result, matching the intermediate dtype of separate PyTorch
convolution and activation operations rather than activating the unrounded accumulator.

An FP32-before-rounding forward experiment was measured with pinned K=9, C=32,
DBF=8, working extent 256, and 4096 folded lines on sm_89. Independent-process
CUDA-event comparisons in FP16/BF16 showed less than 0.3% inference difference;
state-saving FP16 runs could be about 2% slower. This did not justify changing the
precision contract, so forward rounding and compact saved/shared buffers remain.
These are narrow probe results, not a general performance claim.

Generated activation slices and routers are opt-in. The public functions accept
`activation=None`, `"relu"`, or `"silu"` in all three precisions; runtime activation
selection belongs to the generated dispatchers, not the extension. Transposed
activation is not included.

### PyTorch API

`dw_1d`, `dw_1d_causal`, and `dw_1d_fused` dispatch by input dtype. The fused W->H
function applies activation only after H. `DepthwiseConv1d` accepts the same
activation option. `SeparableDepthwiseConv(..., spatial_dims=2 or 3)` takes NCHW
or NCDHW input and applies activation only after its final axis (H or Z), with
identical semantics for fused/unfused and checkpointed execution. There are no
dimension-specific module classes.

```python
from flash_depthwise.modules import SeparableDepthwiseConv

conv = SeparableDepthwiseConv(32, 4, spatial_dims=2, fused=True, activation="silu")
```

The existing raw `torch.ops` forward operators return `(output, preactivation)`;
public Python functions return only output. Preactivation is optional and is saved
only for activated training. No activation or inference returns `None`, without
an auxiliary tensor allocation. Autograd passes saved state to the existing
backward operators, and fake registrations support `torch.compile`. Weight-gradient
buffer allocation and dtype conversion remain in the existing dispatch paths.

Build with `DW1D_ACTIVATIONS="relu silu"` to enable both modes. Narrow probe builds
support only their selected K/channel/stride range and are not performance-tuned.

### Activation slice generation

`gen_slices.py --activations relu silu` adds activation-specific translation units
for every enabled forward and backward family, including causal and BF16 twins.
`None` is always generated; the default remains the original 912 no-activation
slices. Enabling one or both activations doubles or triples that count without
combining their kernel instantiations into one translation unit.

Use narrow K/channel/stride selections while iterating:

```sh
python gen_slices.py --k-min 4 --k-max 4 --c-max 32 --s-values 1 --dtypes f32 --activations relu silu
```

The CLI also reads `DW1D_ACTIVATIONS` (default `none`); `setup.py` passes the same
build filter to generation. `make slices ACTIVATIONS="relu silu"` selects it through
Make. Regeneration replaces the generated source set, so restore the normal build
configuration before compiling workloads outside a narrow probe.

Specialized router names insert `_relu` or `_silu` before `_mt`, for example
`dispatch_smem_f32_relu_mt` and `dispatch_dX_h2_causal_silu_mt`. Their saved-state argument
is `preactivation`: mutable and optional in forward, const and required in backward.
Activated backward routers reject null saved state before launching kernels. The
no-activation kernels keep the same math. The ordinary `_mt` routers now accept
defaulted runtime `Dw1dActivation` and saved-state arguments, and select the
specialized routes before the K/stride walk. Disabled modes are rejected there.
`DW1D_ACTIVATIONS_RELU` / `DW1D_ACTIVATIONS_SILU` in the generated configuration
header identify the enabled families.

Generator tests stay CPU-only by default. Three opt-in end-to-end router probes
compile only K=4, C<=32, one stride, and one tile in isolated temporary trees:

```sh
DW1D_TEST_CUDA_SLICES=1 python -m pytest tests/test_gen_slices.py -q -k generated_slice_cuda
```

Set `DW1D_TEST_CUDA_ARCH` for a GPU other than `sm_89`. These probes check all
activation modes, saved-state and inference forward, and both gradients without
building or replacing the PyTorch extension.

The current standalone probe pins K, C, stride, tile size, dtype, activation, and
kernel family rather than compiling the complete dispatch tree. Older standalone
harnesses and the earlier activation-probe recipes below are historical.

```sh
nvcc -arch=sm_89 -O3 --use_fast_math -I. -DPROBE_K=4 -DPROBE_C=32 -DPROBE_S=3 -DPROBE_DBF=2 -DPROBE_ACTIVATION=2 tests/bias_probe.cu -o /tmp/dw_bias_probe
/tmp/dw_bias_probe check 19 21 3 1 0 1 1
```

CLI: `check|bench|dump extent lines trailing iterations fixture save bias [dbias]`.
`bias` is 0=absent, 1=nonzero, 2=zero. Fixtures are 0=random, 1=zero input,
2=zero weights, 3=all-one upstream gradients. `PROBE_DTYPE=0/1/2` selects
FP32/FP16/BF16. `PROBE_FAMILY=0/1/2/3` selects forward, single-line combined
backward, coarsened combined backward, or split dX/dW. `PROBE_HELPERS=1` checks
the pinned leaf helpers. The independent reference uses explicit asymmetric
padding, quantized inputs, and the existing per-pass rounding contract. CUDA
allocation/copy/launch/event errors are checked rather than inferred from output.

`PROBE_SLAB=1` instead takes `check|bench|backbench H W planes bias_mask iterations`;
mask bits select W/H bias independently. It compares slab execution with an
explicit full-batch chain, including dX and both weight/bias gradients. Activation
is final-only. Use isolated narrow generation for generated-router and API checks;
the native probe does not require rebuilding the extension.

Historical activation-only probe:

```sh
nvcc -arch=sm_89 -O3 --use_fast_math -I. -DPROBE_ACTIVATED -DPROBE_DTYPE=0 -DPROBE_FAMILY=3 tests/activation_probe.cu -o /tmp/dw_activation_probe
/tmp/dw_activation_probe 19
```

Use the actual GPU architecture in place of `sm_89`. `PROBE_DTYPE=0/1/2` selects
FP32/FP16/BF16; `PROBE_FAMILY=0/1/2/3` selects forward-only, single-line combined
backward, coarsened combined backward, or separate dX/dW. `PROBE_ACTIVATED` tests
`None`, ReLU, and SiLU, including saved-state and inference forward. `PROBE_K`,
`PROBE_C`, `PROBE_S`, `PROBE_T`, and `PROBE_CAUSAL` pin additional configuration.
`PROBE_LAUNCH_HELPERS` and `PROBE_BACK_HELPERS` exercise the header launch helpers.
Only execute a probe after its compile succeeds to avoid testing a stale binary.

With `PROBE_ACTIVATED`, the same binary supports
`/tmp/dw_activation_probe bench <activation> <save> <extent> <lines> <iterations>`.
Activation is 0=None, 1=ReLU, or 2=SiLU; `save=1` enables forward saved state.
Family 0 times forward; other families time backward with its required saved state
and existing dW zeroing. The probe warms up separately and reports the minimum of
five CUDA-event timing rounds. Compare matched configurations in independent
processes; always check the printed K, dtype, family, stride, and DBF.

## Native even K and padding

Even K uses the same CUDA kernels, not a weight-extension or PyTorch fallback.
The kernel reads `x[o*S + k - left]`, zero-filling out-of-range positions.
For K=4 the padding is `(left,right) = (1,2)`; odd K is unchanged.
Total padding is K-1, so `Dout = (D-1)//S + 1` for either parity.

At stride 1 this matches PyTorch `padding="same"`. PyTorch does not support that
string mode at stride >1: the reference is explicit `F.pad` on the working axis,
then grouped convolution with `padding=0, stride=S`. This fixed-padding convention
is decimation of the stride-1 result, not input-size-dependent SAME padding.
Numeric PyTorch `padding=K//2` is equivalent only for odd K; with even K it produces
`Dout = D//S + 1` and shifts the alignment relative to our convention.

## Causal 1D forward

Causal kernels are included by default. Set `DW1D_CAUSAL=0` when building to
skip all causal forward/backward slices and their activation variants:

```sh
DW1D_CAUSAL=0 pip install . --no-build-isolation
python gen_slices.py --no-causal
```

The generator also reads `DW1D_CAUSAL` (`0` or `1`); explicit `--causal` or
`--no-causal` overrides the environment. This filter combines with `DW1D_DTYPES`
and `DW1D_ACTIVATIONS`. Regeneration removes stale generated causal slices.
The generated `DW1D_CAUSAL` define gates causal operator registration, so causal
ops are unavailable in builds with this flag disabled, just like excluded dtypes.

`flash_depthwise.ops.dw_1d_causal(x, w)` takes contiguous `x[N,L,C]` and `w[K,C]` and returns
`[N,L,C]`. It inserts a zero-copy singleton height dimension internally and uses the existing
W-axis FP32 tiles. For output position `t`, tap `k` reads `x[t+k-(K-1)]`, with out-of-range
positions zero-filled. The weight order matches grouped `F.conv1d` with `padding=K-1` and
the output cropped to `L`.

FP32, FP16, and BF16 are supported with either parity in the compiled range, stride 1, and the existing
C=3 or multiple-of-32 channel counts. Backward computes both input and weight gradients using
separate causal dX/dW kernels. The 16-bit paths accumulate in FP32 and cast dW once after its
FP32 reduction. Optional `bias=` uses the same epilogue and gradient reduction as
ordinary convolution. There is no packed-sequence boundary handling; separate batch rows
cannot mix, but concatenated documents in a single row can.
Keep tokens in NLC order to avoid a layout copy; ordinary contiguous NCL input requires a real
transpose copy.

For reproducible matched-shape timings, run `bench_causal.py` once per `--impl torch|causal|raw`
and `--dtype float32|float16|bfloat16` in separate processes. The benchmark is bias-free;
the BF16, bias-enabled `C=756` example in `play.ipynb` remains a different workload because
this kernel does not support that channel count.

> **The tables below were recorded on an L4 (300 GB/s, 48 MB L2); the current box is an L40S
> (864 GB/s, 96 MB L2).** Absolute GB/s and the "% of roofline" conclusions have not been
> re-measured there. Ratios and crossovers should hold; the absolutes do not.

Kernels + dispatchers live in `dw_1d.cuh`; `slices/slice_*.cu` each instantiate one
(K-bucket, stride) in its own TU so nvcc compiles the tree across cores. Removed/reference-only
variants live in `dw_1d_alt.cuh`.

## Build / run

| | |
| --- | --- |
| single-TU harness (fastest loop, no slices) | `nvcc -arch=sm_89 -O3 --use_fast_math -I. -DNVAL=8 -DKVAL=9 -DCVAL=64 csrc/main_rect.cu -o /tmp/rect` (~10 s; `-DUSE_H2` fp16, `-DUSE_SQUARE` square wrapper) |
| run it | `/tmp/rect <check\|bench\|dump> H W Z axis S iters warmup` (Z=0 => 2D; axis 0=W 1=H 2=Z) |
| sliced harness | `make -j$(nproc)` -> `./build/dwtest [K D iters warmup]` (no args = K sweep 3..D step 4) |
| type-check only | `make header` |

Pinning both K bounds and both C bounds (`dispatch_smem_f32<K,K,C,C>`) collapses the instantiation
tree to a single point — that is what makes the single-TU harness compile in seconds.

## C=3 support and fast iteration

Standalone forward, backward, transposed, and fused W->H passes support C=3 for fp32, fp16,
and bf16 as a separate specialization alongside the existing C=32,64,... channel walk;
`DW1D_C_MIN=32` and `DW1D_C_STEP=32` are the defaults. The regular walk is
`C_MIN, C_MIN+C_STEP, ... <= C_MAX`; C=3 is always included separately, even if
the regular minimum is raised. Minimum and step must be positive multiples of 32.
Use `DW1D_C_MAX=3` for a C=3-only build. Package builds read `DW1D_C_MIN`, direct
generation accepts `--c-min`, and Make accepts `C_MIN`. The fp16/bf16 standalone passes use scalar C=3 paths rather than
interpreting adjacent channels as pairs. Backward accumulates dW in fp32 scratch before casting
to the input dtype. Fused W->H reuses the standalone passes over slabs, including in 3D mode.
The C=3, stride-2 forward specialization processes two folded lines per block; other strides
retain the one-line layout.

To build and test one K and one stride without compiling the full matrix:

```sh
DW1D_K_MIN=9 DW1D_K_MAX=9 DW1D_C_MAX=3 DW1D_S_VALUES=2 MAX_JOBS=4 python setup.py build_ext --inplace
python -m pytest tests/test_integration.py -q -k 'forward_c3 and s2'
```

`DW1D_S_VALUES` defaults to `1 2 3 4`; a reduced build rejects omitted strides. Slice
generation leaves unchanged outputs untouched, so rebuilding the same configuration reuses
objects. This probe extension only supports its compiled K, stride, and channel range; rebuild
with normal defaults before using other shapes.

For the native even-K public-API probe (including odd-K regression cases):

```sh
DW1D_K_MIN=2 DW1D_K_MAX=4 DW1D_C_MAX=32 DW1D_S_VALUES=1 MAX_JOBS=4 python setup.py build_ext --inplace
python -m pytest tests/test_integration.py -q -k even_k_probe
```

`DW1D_K_BUCKET_SIZE` (Makefile `K_BUCKET_SIZE`, generator `--k-bucket-size`) defaults
to eight actual K values per TU. The full [2,128] range uses 16 buckets and 912 slice
TUs; each stride remains separate. This keeps per-TU K cardinality comparable to the
old odd-only build, although total K-dependent compile work roughly doubles. Use
small K/channel/stride selections while iterating; no full compile is needed for
each kernel change. Regenerating sources alone does not rebuild the installed extension.

Further C=3 tuning can wait for a separate profiling pass. On the L40S with K=9/S=2,
CUDA Graph replay took about 7.4 us for `[16,128,128,3]` and 690 us for
`[128,256,256,3]` (151 MB of input plus output). `ncu` performance counters were unavailable
to the unprivileged process, so the large-shape bottleneck is not yet identified.

## Kernels

- **`dw1d_f32`** (deployed f32) and **`dw1d_smem_pipe_h2`** (deployed h2; cp.async
  double-buffered, G=2 lines/block, prefetches line g+1 while computing g). One block owns
  CB<=CT=32 channels x `DB = DBT*RX` positions of one folded line; the tile + its `K-1` halo is
  staged into smem once, then K smem loads per output. Registers are O(RX) and constant in K, so
  there is no spill cliff. Both are axis- and extent-generic. The pipe kernel needs
  `__launch_bounds__(CT*(128/RX))` (else >128 regs at high K) and smem opt-in via
  `cudaFuncAttributeMaxDynamicSharedMemorySize` (2x footprint > 48 KB).

- **Removed, do not retry** (kept in `dw_1d_alt.cuh` for reference): register-only windows — the
  `win[RX+K-1]` array grows with K and craters at K~50-60 (register pressure + local-memory
  spills); smem + register sliding window — correct but zero gain, smem bandwidth was never the
  limiter; `dw1d_smem_pipe_f32` — plain `dw1d_f32` ties or beats it everywhere.

## Layout & indexing

A pass convolves the *working axis*; every other dim is just "a line to process". All non-working
dims fold onto `grid.x`:

    addr = ((leadingIdx * Dwork + workingIdx) * T + trailingIdx) * C + c
    leadingIdx = blockIdx.x / T        trailingIdx = blockIdx.x % T
    workingIdx = blockIdx.y * (DBT*RX) + local
    c          = blockIdx.z * CB + threadIdx.x     // contiguous => coalesced

`Dw1dExtents` carries the four values a pass needs, built by
`dw1d_extents(spatial, rank, axis, S, N)`:

| pass | `dwork` | `dout` | `t` = extents AFTER the axis | `lines` |
| --- | --- | --- | --- | --- |
| 2D W | W | (W-1)/S+1 | 1 | N*H |
| 2D H | H | (H-1)/S+1 | W | N*W |
| 3D Z | Z | (Z-1)/S+1 | H*W | N*H*W |

`T` and `Dwork` are independent, which is exactly what lets a strided pass along one axis feed the
next pass along another (after a strided W pass the tensor is `[N][H][W/S][C]`).

Only `T == 1` (the W pass) is compile-time, folded away by the `Axis` template; H/Z take `T` as a
runtime argument. **It is an `int` deliberately**: as a `long long` nvcc cannot prove the divisor
fits 32 bits, emits a full 64-bit `line / T` and `% T`, and the H pass loses up to **18%**
(measured, K=111 D=256). The W pass is unaffected since its divide folds away.

Entries `dispatch_smem_f32_ext` / `dispatch_smem_pipe_h2_ext` take `(spatial, rank, ..., s)` and
build the extents themselves. The square-shaped entries (`dispatch_smem_f32`, `..._cwalk`) remain
as wrappers because the generated slices and the PyTorch extension call them.

## Stride

`Dout = (D-1)/S + 1`, with fixed total zero padding K-1 and left padding `(K-1)/2`.
Restricted to S in {1,2,3,4} to keep
a small closed dispatch set. `RX = dw1d_rx_for_s(S)` halves to 4 for S>=3, since Dout shrinks
faster than a fixed-RX tile count can compensate. Stride needs its **own** slice split, not just K:
instantiating all four S in one TU made each slice ~5x slower to compile (2 min -> 11 min). S=1 is
bit-identical to the unstrided kernel it replaced.

## Profiling (L4-era; ncu @K=111, needs `sudo /usr/local/cuda/bin/ncu ...`)

- DRAM throughput **89.8%**; L1/TEX (smem) 68%; Compute(SM) 68%; achieved occupancy 98%.
- DRAM bytes ≈ **constant** in K (~600 MB total; ideal in+out = 536 MB, ~11% overhead from
  weights/partial sectors).

So the kernel is **DRAM-bandwidth bound**, not smem-bound — which is why the sliding-window
variant gave nothing. The mild high-K decline is imperfect overlap: bulk-load -> sync ->
bulk-compute serializes DRAM and compute per block, and with only 3 blocks/SM the growing compute
phase (∝K) de-saturates DRAM.

## Pipeline crossover at K≈113 (L4-era, GB/s)

| K | smem_f32 GB/s | pipe_f32 GB/s |
| ----- | ------ | ------ |
| 95 | 200 | **229** |
| 107 | 188 | **216** |
| 111 | 183 | **210** |
| 115 | 179 | **190** |
| 119 | **174** | 167 |
| 127 | **168** | 131 |

Pipeline holds ~230 GB/s flat and wins **~+15% for K≈75–111**. Past K≥115 the 2× smem drops
it to 1 block/SM *and* the 128-reg cap forces spills (ptxas: pipe_f32 K=127 = 128 regs +
160/248 B spill vs 8 B at K=111; plain smem = 40 regs, 0 spill) → it craters.

Net: **pipeline for K≤~111, plain smem for K≥115.** Both kept in the harness.

## On the original goal

"Flat scaling in K until compute-bound" is achieved on the flat side (~89% roofline on L4) but
never crosses over: the crossover needs K≈200 (AI past the ~100 ridge), while K≤D and compute is
still only 68% at K=127. The op is memory-bound for every valid K.
