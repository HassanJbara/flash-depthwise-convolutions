from __future__ import annotations

import math
from typing import Literal

import torch
from torch.utils.checkpoint import checkpoint

from .ops import _activation_code, dw_1d, dw_1d_fused, dw_1d_transposed

__all__ = [
    "DepthwiseConv1d",
    "DepthwiseConvTranspose1d",
    "SeparableDepthwiseConv",
    "SeparableDepthwiseConvTranspose",
]


def _autocast_input(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        if dtype in (torch.float16, torch.bfloat16):
            return x.to(dtype)
    return x


def _to_nhwc(x: torch.Tensor) -> torch.Tensor:
    x = x.movedim(1, -1)
    if not x.is_contiguous():
        x = x.contiguous()
    return x


class DepthwiseConv1d(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        axis: Literal[0, 1, 2] = 0,
        stride: int = 1,
        antialias: int = 0,
        activation: Literal["relu", "silu"] | None = None,
        bias: bool = True,
    ):
        super().__init__()
        if kernel_size < 2:
            raise ValueError(f"kernel_size must be >= 2, got {kernel_size}")
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if stride not in (1, 2, 3, 4):
            raise ValueError("stride must be 1, 2, 3, or 4")
        self.channels = channels
        self.kernel_size = kernel_size
        self.axis: Literal[0, 1, 2] = axis
        self.stride = stride
        self.antialias = int(antialias) if antialias else 0
        _activation_code(activation)
        self.activation: Literal["relu", "silu"] | None = activation
        self.weight = torch.nn.Parameter(
            torch.empty(kernel_size, channels).t().unsqueeze(1)
        )
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(channels))
        else:
            self.register_parameter("bias", None)
        self._antialias_matrix: torch.Tensor | None
        if self.antialias:
            self.register_buffer(
                "_antialias_matrix",
                self._binomial_blur_matrix(dtype=torch.float32),
                persistent=False,
            )
        else:
            self._antialias_matrix = None
        self.reset_parameters()

    def _binomial_blur_matrix(self, *, dtype: torch.dtype) -> torch.Tensor:
        """(K+Kb-1, K) banded Toeplitz matrix s.t. `matrix @ w` == the full 1D conv of `w`
        (per-channel) with the binomial blur taps. Same op as F.conv1d(groups=C), expressed as
        one matmul shared across all channels instead of a per-channel grouped conv."""
        if self.antialias % 2 == 0:
            raise ValueError("anti-alias blur size must be odd")
        coeffs = torch.tensor(
            [math.comb(self.antialias - 1, i) for i in range(self.antialias)],
            dtype=dtype,
        )
        coeffs = coeffs / coeffs.sum()
        k_eff = self.kernel_size + self.antialias - 1
        matrix = torch.zeros(k_eff, self.kernel_size, dtype=dtype)
        for m in range(self.kernel_size):
            matrix[m : m + self.antialias, m] = coeffs
        return matrix

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.kernel_size)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def _as_conv1d_weight(self, w):
        if w.dim() == 3:
            return w
        spatial = w.shape[2:]
        k_dim = len(spatial) - 1 - self.axis
        if w.shape[1] != 1 or any(s != 1 for i, s in enumerate(spatial) if i != k_dim):
            raise ValueError(
                f"weight {tuple(w.shape)} is not a 1D kernel along axis {self.axis}"
            )
        return w.reshape(w.shape[0], 1, spatial[k_dim])

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "weight"
        if key in state_dict:
            weight = self._as_conv1d_weight(state_dict[key])
            state_dict[key] = (
                weight.reshape(self.channels, self.kernel_size)
                .t()
                .contiguous()
                .t()
                .unsqueeze(1)
            )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def taps(self, dtype: torch.dtype) -> torch.Tensor:
        """(K_eff, C) kernel layout expected by the functional ops."""
        w = self.weight.to(dtype).reshape(self.channels, self.kernel_size).t()
        if self._antialias_matrix is not None:
            w = self._antialias_matrix.to(dtype) @ w
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: NCHW or NCDHW, ideally channels_last or channels_last_3d."""
        if x.ndim not in (4, 5) or (self.axis == 2 and x.ndim != 5):
            raise ValueError(
                "Expected NCHW (4D) or NCDHW (5D) input with a valid spatial axis"
            )
        x = _autocast_input(_to_nhwc(x))
        out = dw_1d(
            x,
            self.taps(x.dtype),
            axis=self.axis,
            stride=self.stride,
            activation=self.activation,
            bias=self.bias.to(x.dtype) if self.bias is not None else None,
        )
        return out.movedim(-1, 1)


class DepthwiseConvTranspose1d(DepthwiseConv1d):
    """Transpose one spatial axis of an NCHW or NCDHW tensor.

    The axis extent becomes ``(D - 1) * stride + 1 + output_padding``. For odd
    kernels this matches PyTorch with ``padding=kernel_size//2``; even kernels
    follow the asymmetric-padding adjoint convention of ``dw_1d_transposed``.
    Bias is added after the bias-free kernel's output rounding.
    ``antialias`` convolves the learned taps with a normalized binomial blur
    (anti-imaging); for stride 2 and ``antialias=3`` every output phase has
    equal gain, so zero insertion cannot produce checkerboard artifacts.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        axis: Literal[0, 1, 2] = 0,
        stride: int = 1,
        output_padding: int = 0,
        bias: bool = True,
        antialias: int = 0,
    ):
        super().__init__(
            channels,
            kernel_size,
            axis=axis,
            stride=stride,
            antialias=antialias,
            bias=bias,
        )
        if not 0 <= output_padding < stride:
            raise ValueError(
                "output_padding must be nonnegative and smaller than stride"
            )
        self.output_padding = output_padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim not in (4, 5) or (self.axis == 2 and x.ndim != 5):
            raise ValueError(
                "Expected NCHW (4D) or NCDHW (5D) input with a valid spatial axis"
            )
        x = _autocast_input(_to_nhwc(x))
        output = dw_1d_transposed(
            x,
            self.taps(x.dtype),
            axis=self.axis,
            stride=self.stride,
            output_padding=self.output_padding,
        )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output.movedim(-1, 1)


class SeparableDepthwiseConvTranspose(torch.nn.Module):
    """Depthwise 2D/3D transposed convolution factorized in W-H-D order.

    Accepts NCHW/NCDHW tensors, preferably channels-last. Every spatial axis
    is transposed with the same stride and output_padding. Only the final
    axis has a bias, with no intermediate activation or normalization.
    ``antialias`` applies the binomial anti-imaging blur on every axis.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        stride: int = 1,
        output_padding: int = 0,
        checkpoint: bool = False,
        spatial_dims: Literal[2, 3] = 3,
        bias: bool = True,
        antialias: int = 0,
    ):
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 or 3")
        self.spatial_dims = spatial_dims
        self.checkpoint = checkpoint
        self.conv_w = DepthwiseConvTranspose1d(
            channels,
            kernel_size,
            0,
            stride,
            output_padding,
            bias=False,
            antialias=antialias,
        )
        self.conv_h = DepthwiseConvTranspose1d(
            channels,
            kernel_size,
            1,
            stride,
            output_padding,
            bias=bias if spatial_dims == 2 else False,
            antialias=antialias,
        )
        self.conv_d = (
            DepthwiseConvTranspose1d(
                channels,
                kernel_size,
                2,
                stride,
                output_padding,
                bias=bias,
                antialias=antialias,
            )
            if spatial_dims == 3
            else None
        )

    def _convolve(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_h(self.conv_w(x))
        if self.conv_d is not None:
            x = self.conv_d(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != self.spatial_dims + 2:
            raise ValueError(f"Expected {self.spatial_dims + 2}D input, got {x.ndim}D")
        x = _autocast_input(_to_nhwc(x)).movedim(-1, 1)
        if self.checkpoint:
            return checkpoint(
                self._convolve, x, use_reentrant=False, preserve_rng_state=False
            )
        return self._convolve(x)


class SeparableDepthwiseConv(torch.nn.Module):
    """Depthwise 2D/3D convolution factorized into axis-wise 1D convolutions.

    Accepts NCHW/NCDHW tensors, preferably channels-last. Activation follows the
    final axis. ``fused`` only selects the W+H slab kernel; parameters and state
    dict are identical between fused and unfused execution.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        fused: bool = False,
        stride: int = 1,
        antialias: int = 0,
        checkpoint: bool = False,
        activation: Literal["relu", "silu"] | None = None,
        spatial_dims: Literal[2, 3] = 3,
        bias: bool = True,
    ):
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 or 3")
        self.spatial_dims = spatial_dims
        self.fused = fused
        self.checkpoint = checkpoint
        self.activation: Literal["relu", "silu"] | None = activation
        self.conv_w = DepthwiseConv1d(
            channels, kernel_size, 0, stride, antialias, bias=bias
        )
        self.conv_h = DepthwiseConv1d(
            channels,
            kernel_size,
            1,
            stride,
            antialias,
            activation=activation if spatial_dims == 2 else None,
            bias=bias,
        )
        self.conv_d = (
            DepthwiseConv1d(
                channels,
                kernel_size,
                2,
                stride,
                antialias,
                activation=activation,
                bias=bias,
            )
            if spatial_dims == 3
            else None
        )

    def _forward_fused(self, x: torch.Tensor) -> torch.Tensor:
        out = dw_1d_fused(
            _to_nhwc(x),
            self.conv_w.taps(x.dtype),
            self.conv_h.taps(x.dtype),
            stride_w=self.conv_w.stride,
            stride_h=self.conv_h.stride,
            activation=self.activation if self.spatial_dims == 2 else None,
            bias_w=(
                self.conv_w.bias.to(x.dtype) if self.conv_w.bias is not None else None
            ),
            bias_h=(
                self.conv_h.bias.to(x.dtype) if self.conv_h.bias is not None else None
            ),
        ).movedim(-1, 1)
        if self.conv_d is not None:
            out = self.conv_d(out)
        return out

    def _forward_separate(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_h(self.conv_w(x))
        if self.conv_d is not None:
            out = self.conv_d(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != self.spatial_dims + 2:
            raise ValueError(f"Expected {self.spatial_dims + 2}D input, got {x.ndim}D")
        x = _autocast_input(_to_nhwc(x)).movedim(-1, 1)
        fn = self._forward_fused if self.fused else self._forward_separate
        if self.checkpoint:
            return checkpoint(fn, x, use_reentrant=False, preserve_rng_state=False)
        return fn(x)
