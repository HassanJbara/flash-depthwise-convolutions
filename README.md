# Flash Depthwise Convolutions

![2D FP16 latency comparison between Flash Depthwise and PyTorch](assets/comparison_fp16.png)

These are kernels for applying a 1D depthwise (causal) convolution on *any-D* tensor. In the 2D case it is equivalent to PyTorch's:

```py
import torch
import torch.nn as nn
from flash_depthwise.modules import DepthwiseConv1d

channels = 32
kernel = 3
stride = 1

dw = DepthwiseConv1d(channels=channels, kernel_size=kernel, stride=stride).cuda()

dw_torch = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=(1, kernel), stride=stride,
                     padding=(0, (kernel - 1) // 2), groups=channels, bias=True).cuda()

dw.load_state_dict(dw_torch.state_dict())

x = torch.randn(1, channels, 16, 16, device="cuda").to(memory_format=torch.channels_last)
out_mod2 = dw(x)
out_mod_torch = dw_torch(x)
print("Difference:", (out_mod2 - out_mod_torch).abs().max())
```

In the causal case this is equivalent to [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) but with support for larger kernels. The four functional ops are exported at the package root (`flash_depthwise` / `flash_depthwise.ops`): `dw_1d`, `dw_1d_fused`, `dw_1d_transposed`, and `dw_1d_causal`.

## Features

- Near-constant runtime scaling in kernel size up to large `K` (2 to 128), depending on GPU and precision.
- 2D (`NHWC`) and 3D (`NDHWC`) spatial inputs, plus 1D (`NLC`) for causal convolutions.
- Full forward and backward passes for training, with `torch.compile` support.
- PyTorch-compatible modules in `flash_depthwise.modules` (`DepthwiseConv1d`, `DepthwiseConvTranspose1d`, `SeparableDepthwiseConv`, `SeparableDepthwiseConvTranspose`) that accept standard `NCHW`/`NCDHW` tensors (zero-copy when `channels_last` / `channels_last_3d`) and load state dicts from equivalent `nn.Conv*d` modules.
- Optional per-channel bias, fused `"relu"` / `"silu"` epilogue activations, and weight-space binomial anti-aliasing (`antialias`).
- Dtypes: `float32`, `float16`, and `bfloat16` (with FP32 accumulation).
- Configurable builds via environment variables for smaller wheels and faster compilation.

## Bias

Functional operations are bias-free unless an optional `(C,)` tensor is supplied:

```python
y = dw_1d(x, weight, bias=bias)
y = dw_1d_causal(tokens, weight, bias=bias)
y = dw_1d_fused(x, weight_w, weight_h, bias_w=bias_w, bias_h=bias_h)
```

Bias must match the input device and dtype. It is added to the FP32 convolution accumulator before output rounding and optional activation. Fused passes have independent biases, with activation only after the final axis.

The module classes default to `bias=True`, matching PyTorch's `nn.Conv*d` modules (pass `bias=False` to disable). Module autocast casts bias differentiably alongside weights. The functional `dw_1d_transposed` op is bias-free; transposed modules apply bias after the kernel.

## Semantics & Limitations

- **Hardware:** Requires an NVIDIA Ampere or newer GPU (`sm_80+`). Performance is tuned for A100, so speedups on other GPUs may vary.
- **Memory layout:** Functional ops expect channels-last inputs (`NHWC`/`NDHWC`, or `NLC` for causal) and `(K, C)` weights. Modules expect standard `NCHW`/`NCDHW` tensors and are zero-copy when inputs use `channels_last` / `channels_last_3d`.
- **Shapes:** Depthwise only (`groups == C`). Supported channels are `C = 3` and multiples of 32 in the compiled range (default `32..256`). Kernel size `K` is in `[2, 128]`; strides are `1, 2, 3, 4` (`dw_1d_causal` uses stride `1`).
- **Padding:** Fixed zero padding `left = (K - 1) // 2`, `right = K - 1 - left`, with output extent `(D - 1) // S + 1`. At stride `1` this matches PyTorch `padding="same"` for both odd and even `K`. Causal convolutions use `left = K - 1`, `right = 0`.
- **Non-determinism:** Backward weight gradients (`dW`) accumulate across blocks with `atomicAdd`, so `dW` is not bit-reproducible across runs.

## Building and Installing

**Requirements:** Linux, NVIDIA Ampere+ GPU (`sm_80+`), Python 3.10+, and PyTorch 2.10+. Prebuilt wheels (built against PyTorch's Stable ABI + Python `abi3`, so one wheel per CUDA version covers Python 3.10+ and PyTorch 2.10+) may be available on the Releases page.

To build from source, you additionally need `ninja`, `setuptools`, `wheel` (and `build` for wheel builds), the CUDA toolkit, and a C++20-compatible compiler matching your PyTorch install:

```bash
TORCH_CUDA_ARCH_LIST="8.0" pip install --no-build-isolation -v .
# Or build a wheel into dist/:
TORCH_CUDA_ARCH_LIST="8.0" python -m build -v --wheel --no-isolation
```

`TORCH_CUDA_ARCH_LIST` sets the target GPU architectures (e.g. `"8.0"` for A100, `"9.0"` for H100). Before compiling, `setup.py` runs `gen_slices.py` to split template instantiations into parallel translation units and automatically caps `MAX_JOBS` to ~3 GB RAM per job (set `MAX_JOBS` explicitly to override).

### Build configuration flags

| Variable | Default | Description |
| --- | --- | --- |
| `DW1D_K_MIN`, `DW1D_K_MAX` | `2`, `128` | Inclusive kernel size range to compile. |
| `DW1D_K_VALUES` | *(unset)* | Space/comma-separated sparse list of `K` values (e.g. `"3 7 15 31"`), overriding `K_MIN`/`K_MAX`. |
| `DW1D_C_MIN`, `DW1D_C_STEP`, `DW1D_C_MAX` | `32`, `32`, `256` | Regular channel walk (multiples of 32). `C=3` is always included (`DW1D_C_MAX=3` builds `C=3` only). |
| `DW1D_S_VALUES` | `"1 2 3 4"` | Strides to compile. |
| `DW1D_DTYPES` | `"f32 fp16 bf16"` | Precisions to compile. |
| `DW1D_ACTIVATIONS` | `"none"` | Extra fused activations to compile (`relu`, `silu`). `none` is always included. |
| `DW1D_CAUSAL` | `1` | Set to `0` to skip causal kernels. |
| `MAX_JOBS` | *(auto)* | Parallel ninja compile jobs (defaults to `min(cpus, RAM // 3 GB)`). |

For a fast local/minimal build (e.g. testing or a specific model):

```bash
TORCH_CUDA_ARCH_LIST="8.0" DW1D_K_VALUES="3 9 31" DW1D_C_MAX=64 DW1D_S_VALUES="1 2" DW1D_CAUSAL=0 \
  pip install --no-build-isolation --no-deps -v .
```

## Performance

Measured on an **NVIDIA A100-SXM4-40GB** (PyTorch 2.15, CUDA 13.2) with L2 cache flush before every timed call. **Best PyTorch** is the fastest of `nn.Conv{2,3}d(groups=C)` across `NCHW`/`NCDHW`, `channels_last`, a transpose-to-W layout trick, and `torch.compile`. See [benchmarks/README.md](benchmarks/README.md) to reproduce or run on another GPU.

### 2D separable (`W → H`), Forward + Backward

**FP16** (`N=64, H=W=256, C=64`, stride 1)

| K | Best PyTorch (ms) | Separate (ms) | Speedup | Fused (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 30.76 | 5.00 | **6.15x** | 6.69 | 4.60x |
| 7 | 40.97 | 5.68 | **7.21x** | 7.85 | 5.22x |
| 15 | 58.24 | 7.13 | **8.17x** | 9.92 | 5.87x |
| 31 | 87.07 | 10.45 | **8.33x** | 14.77 | 5.89x |
| 63 | 147.77 | 17.67 | **8.36x** | 24.42 | 6.05x |
| 127 | 268.63 | 33.81 | **7.95x** | 44.56 | 6.03x |

*(BF16 is nearly identical: 6.23x–8.71x; Fused reduces peak extra memory from 1,536–2,048 MB to 1,056 MB.)*

**FP32** (`N=32, H=W=256, C=64`, stride 1)

| K | Best PyTorch (ms) | Separate (ms) | Speedup | Fused (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 15.66 | 4.50 | **3.48x** | 5.33 | 2.94x |
| 7 | 20.46 | 4.57 | **4.48x** | 5.41 | 3.78x |
| 15 | 29.24 | 5.38 | **5.44x** | 6.29 | 4.65x |
| 31 | 43.67 | 7.22 | **6.05x** | 8.58 | 5.09x |
| 63 | 75.54 | 11.29 | **6.69x** | 13.23 | 5.71x |
| 127 | 138.85 | 18.64 | **7.45x** | 21.21 | 6.55x |

### 3D separable (`W → H → Z`), Forward + Backward

**FP16** (`N=4, Z=H=W=128, C=64`, stride 1)

| K | Best PyTorch (ms) | Separate (ms) | Speedup | Fused W→H + Z (ms) | Speedup | Dense `Conv3d` (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 140.85 | 14.98 | **9.40x** | 19.59 | 7.19x | 79.44 |
| 7 | 179.29 | 16.84 | **10.64x** | 23.93 | 7.49x | 1,298.13 |
| 9 | 191.52 | 17.79 | **10.77x** | 25.37 | 7.55x | 2,597.00 |
| 15 | 263.74 | 21.23 | **12.43x** | 30.22 | 8.73x | — |
| 31 | 406.60 | 31.04 | **13.10x** | 45.50 | 8.94x | — |
| 63 | 689.84 | 52.62 | **13.11x** | 73.81 | 9.35x | — |
| 127 | 1,280.35 | 99.21 | **12.91x** | 136.08 | 9.41x | — |

*(Note: on lower-bandwidth GPUs such as L4, the L2-slab fused path is typically faster than separate; on A100's high HBM bandwidth, separate is faster while fused still cuts peak activation memory by ~1.5–2x.)*
