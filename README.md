# Flash Depthwise Convolutions

![comparison between ours and torch](assets/comparison.png)

These are kernels for applying a 1D depthwise (causal) convolution on *any-D* tensor. In the 2D case it is equivalent to PyTorch's:

```py
from flash_depthwise.modules import DepthwiseConv1d

channels = 32
kernel = 3
stride = 1

dw = DepthwiseConv1d(channels=channels,  kernel_size=kernel, stride=stride)

dw_torch = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=(1, kernel), stride=stride, 
                        padding=(0, (kernel - 1) // 2), groups=channels, bias=True,)

dw.load_state_dict(dw_torch.state_dict())

x = torch.randn(1, channels, 16, 16)
out_mod2 = dw(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) # kernels expect channels last only
out_mod_torch = dw_torch(x)
print("Difference:", (out_mod2 - out_mod_torch).abs().max())
```

In the causal case this is equivalent to [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) but with support for larger kernels. The standalone operations are available under `flash_depthwise.ops`: `dw_1d`, `dw_1d_causal`, `dw_1d_transposed` and others.

## Features

- Constant time scaling in kernel size up to a large K, depending on the GPU and precision (see later sections).
- Support for 1D, 2D, and 3D spatial inputs with easy extension to higher dimensions.
- Builds can be limited with environment variables for smaller and modular wheels and faster compilations.
- Causal and non-causal convolution support for language models or similar.
- PyTorch compatible modules: `DepthwiseConv1d` for the 1D convolution operation itself, `SeparableDepthwiseConv` for a composition of separable 1D convolutions on multiple axes.
- Loads state dictionaries from equivalent PyTorch depthwise convolution modules.
- Backward pass support for training.
- Optional per-channel bias in ordinary, causal, and fused convolutions, including bias gradients.
- Dtypes: `float32`, `float16`, and `bfloat16`.

## Bias

Functional operations remain bias-free unless an optional `[C]` tensor is supplied:

```python
y = dw_1d(x, weight, bias=bias)
y = dw_1d_causal(tokens, weight, bias=bias)
y = dw_1d_fused(x, weight_w, weight_h, bias_w=bias_w, bias_h=bias_h)
```

Bias must match the input device and dtype. It is added to the FP32 convolution
accumulator before output rounding and optional activation. Fused passes have
independent biases, with activation only after the final axis. Bias selection is
runtime; it does not multiply the generated kernel families.

`DepthwiseConv1d` and `SeparableDepthwiseConv` default to `bias=True`, matching
PyTorch convolution modules. Use `bias=False` for the previous behavior and for
strictly loading older bias-free state dictionaries. Module autocast casts bias
differentiably, just like weights. Transposed operations remain bias-free.

## Limitations

- Only supports channels-last memory format.
- Only supports depthwise convolutions (groups must equal the number of channels).
- Supported strides are 1, 2, 3, 4.
- Performance tuned for A100 specifically, so performance on other GPUs may vary.

## Building and Installing

Requirements for just using the kernels is PyTorch 2.10+ and Python 3.10+. Some prebuilt wheels may be available on the releases page. For building from source you additionally need:

- Ninja
- Pip's `build`, `setuptools` and `wheel`.
- CUDA toolkit
- C++ compiler compatible with your PyTorch installation

You can use the following command to build the wheels with the default flags:

```bash
TORCH_CUDA_ARCH_LIST="X.X" python -m build -v --wheel --no-isolation
```

Where `TORCH_CUDA_ARCH_LIST` specifies the CUDA architectures to build for, e.g., "8.0" for Ampere GPUs (not necessary but recommended). After building you can install the wheel produced in the `dist` directory. To control the build process there are multiple helpful flags:

- `DW1D_K_MIN` and `DW1D_K_MAX`: Minimum and maximum kernel size to be compiled.
- `DW1D_K_VALUES`: Optional sparse list of kernel sizes (e.g. `"3 7 15 31"`), compiled one per translation unit; overrides `DW1D_K_MIN`/`DW1D_K_MAX`. Other K values then raise an error at runtime. Useful for fast benchmark builds.
- `DW1D_C_MIN`, `DW1D_C_STEP`, and `DW1D_C_MAX`: Minimum, step, and maximum of the regular channel walk. The minimum and step must be positive multiples of 32; both default to 32. C=3 is a separate specialization and is always compiled, regardless of `DW1D_C_MIN`. For example, min 64, step 32, max 128 compiles C=3,64,96,128. `DW1D_C_MAX=3` selects only the C=3 specialization.
- `DW1D_S_VALUES`: Stride values to be supported as a list. Using values larger than 4 is untested.
- `DW1D_DTYPES`: Data types to be compiled as a list. Options: `f32`, `fp16`, `bf16`.
- `DW1D_ACTIVATIONS`: Activation functions to be compiled as a list. Options: `relu`, `silu`, `none`.
- `DW1D_CAUSAL`: Boolean flag to compile causal convolutions or not.

Before the compilation starts, the script `gen_slices.py` generates the necessary slices for a parallel compilation depending on the specified configuration. Note that compilation runs in parallel and uses a lot of RAM (~64-80 GB). It also takes a while to complete, depending on configuration and number of cores.

Set `DW1D_C_MIN=64` for package builds, pass `--c-min 64` directly to the generator,
or use `make slices C_MIN=64`. C=3 remains included in all three cases.

## Performance

Tests done on an L4 GPU, but should be comparable on an A100. Latencies are average forward + backward iteration times, converted from CUDA-event milliseconds to nanoseconds. The PyTorch column shows the faster of the tested PyTorch implementations; speedup is the PyTorch latency divided by ours.

### Batched 2D inputs

**Single precision (FP32)**

**N=8 (D=128, C=64, axis=0), forward + backward**

| K | Ours (ns) | Best PyTorch (ns) | Speedup | Max error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 658,400 | 260,600 | 0.40x | 0.00e+00 |
| 7 | 651,200 | 310,100 | 0.48x | 0.00e+00 |
| 15 | 489,300 | 485,900 | 0.99x | 0.00e+00 |
| 31 | 367,700 | 749,100 | 2.04x | 0.00e+00 |
| 63 | 398,500 | 1,345,200 | 3.38x | 0.00e+00 |
| 127 | 479,400 | 2,381,000 | 4.97x | 0.00e+00 |

**N=64 (D=128, C=64, axis=0), forward + backward**

| K | Ours (ns) | Best PyTorch (ns) | Speedup | Max error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2,101,100 | 2,568,200 | 1.22x | 0.00e+00 |
| 7 | 2,079,400 | 2,705,400 | 1.30x | 0.00e+00 |
| 15 | 2,095,300 | 3,985,400 | 1.90x | 0.00e+00 |
| 31 | 2,099,000 | 6,069,000 | 2.89x | 0.00e+00 |
| 63 | 2,723,600 | 10,962,100 | 4.02x | 0.00e+00 |
| 127 | 3,698,100 | 19,169,100 | 5.18x | 0.00e+00 |

**Half precision (FP16)**

**N=8 (D=128, C=64, axis=0), forward + backward**

| K | Ours (ns) | Best PyTorch (ns) | Speedup | Max error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 419,300 | 220,300 | 0.53x | 0.00e+00 |
| 7 | 405,000 | 294,400 | 0.73x | 0.00e+00 |
| 15 | 403,800 | 421,500 | 1.04x | 0.00e+00 |
| 31 | 409,000 | 686,700 | 1.68x | 0.00e+00 |
| 63 | 426,900 | 1,241,500 | 2.91x | 0.00e+00 |
| 127 | 442,400 | 2,265,100 | 5.12x | 0.00e+00 |

**N=64 (D=128, C=64, axis=0), forward + backward**

| K | Ours (ns) | Best PyTorch (ns) | Speedup | Max error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1,024,100 | 2,076,100 | 2.03x | 0.00e+00 |
| 7 | 1,023,400 | 2,559,900 | 2.50x | 0.00e+00 |
| 15 | 1,027,700 | 3,605,200 | 3.51x | 0.00e+00 |
| 31 | 1,125,000 | 6,008,800 | 5.34x | 0.00e+00 |
| 63 | 1,594,900 | 10,974,300 | 6.88x | 0.00e+00 |
| 127 | 2,933,800 | 18,092,300 | 6.17x | 0.00e+00 |

### Batched 3D inputs

**Half precision (FP16), N=8 (D=128, C=64), forward + backward**

**Axis 0**

| K | Ours (ns) | Best PyTorch (ns) | Speedup | Max error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 15,713,200 | 47,938,200 | 3.05x | 0.00e+00 |
| 7 | 15,793,100 | 56,158,400 | 3.56x | 0.00e+00 |
| 15 | 15,912,000 | 91,397,400 | 5.74x | 0.00e+00 |
| 31 | 18,983,600 | 143,226,600 | 7.54x | 0.00e+00 |
| 63 | 25,449,200 | 254,648,600 | 10.01x | 0.00e+00 |
| 127 | 45,158,800 | 501,029,400 | 11.09x | 0.00e+00 |

**Axis 1**

| K | Ours (ns) | Best PyTorch (ns) | Speedup | Max error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 16,905,300 | 66,947,200 | 3.96x | 0.00e+00 |
| 7 | 16,822,800 | 75,104,500 | 4.46x | 0.00e+00 |
| 15 | 17,185,300 | 110,392,200 | 6.42x | 0.00e+00 |
| 31 | 19,745,000 | 163,940,400 | 8.30x | 0.00e+00 |
| 63 | 26,561,400 | 273,506,800 | 10.30x | 0.00e+00 |
| 127 | 48,372,000 | 518,184,000 | 10.71x | 0.00e+00 |
