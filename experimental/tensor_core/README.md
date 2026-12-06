# Tensor-core depthwise kernels (experimental)

Standalone prototypes, not wired into the package. They were developed and tested on an A100-SXM4-40GB (sm_80) only.

Kernels (fp16/bf16 inputs, fp32 accumulation, S=1, odd K <= 128):
- `tc3.cuh`: forward pass as a Toeplitz matrix product on tensor cores (`mma.sync m16n8k16`). With `Flip=true` it computes dX (forward with flipped weights).
- `tcdw.cuh`: dW with pair tables in shared memory. B fragments come from warp shuffles for K >= 81.
- `v2.cuh`: FP32 CUDA-core forward.
- `tc.cuh`: shared helpers.
- Dead ends kept for reference: `tcbwd.cuh` (fused dX+dW backward, ~3 ms vs ~2 ms separate) and `tcdw2.cuh` (table-free dW, bank conflicts).

A100 results (ms per 1D pass, FP16, N=64, 256x256, C=64; HBM floor ~0.69 per tensor read):

| K | fwd W | fwd H | dW W | dW H |
|---:|---:|---:|---:|---:|
| 3 | 0.80 | 0.83 | 1.17 | 1.25 |
| 15 | 0.81 | 0.85 | 1.18 | 1.26 |
| 31 | 0.83 | 0.90 | 1.21 | 1.29 |
| 63 | 0.89 | 1.02 | 1.43 | 1.49 |
| 127 | 1.06 | 1.35 | 1.69 | 1.75 |

Accuracy matches the package kernels against an FP64 reference. The forward stays flat in K up to ~63 (the package kernels stop being flat at K 7-15). At K <= 7 the package's fused backward is ~4% faster than separate dX + dW.

## Build and run (from this directory)

```bash
NVCC="nvcc -O3 -std=c++17 -arch=sm_80 -I../.. -I."
$NVCC -Xcompiler -fPIC -shared -o libproto.so proto.cu   # ctypes library for acc.py / spd.py
python acc.py    # accuracy vs FP64 and vs the installed package
python spd.py    # speed vs the installed package
```

`h5.cu` (forward tuning), `h4f.cu` (dW) and `hb.cu` (fused backward) are tuning harnesses. Fill in the `CMPS` / `RUNS` placeholders with the configs to test, e.g. `run<3,64,8,1,0,32,8>(wa);` in `hb.cu`.

## Missing before these could replace the package kernels

Stride 2, bias/activation epilogue, causal mode, K > 128 for dW, C=3, an FP32 backward, per-(K, D) config tables, and testing on other GPUs.
