import math
from typing import Literal

import torch

from .ops import (
    dw_1d,
    dw_1d_bf16,
    dw_1d_fused,
    dw_1d_fused_bf16,
    dw_1d_fused_half,
    dw_1d_half_pipe,
)

# require x and w to share this exact dtype.
_FORWARD_FUNCS = {
    torch.float32: dw_1d,
    torch.float16: dw_1d_half_pipe,
    torch.bfloat16: dw_1d_bf16,
}
_FUSED_FORWARD_FUNCS = {
    torch.float32: dw_1d_fused,
    torch.float16: dw_1d_fused_half,
    torch.bfloat16: dw_1d_fused_bf16,
}


def _autocast_input(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        if dtype in (torch.float16, torch.bfloat16):
            return x.to(dtype)
    return x


def _lookup(table, dtype):
    fn = table.get(dtype)
    if fn is None:
        raise TypeError(
            f"Unsupported input dtype {dtype}; expected float32, float16 or bfloat16"
        )
    return fn


class DepthwiseConv1d(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        axis: Literal[0, 1, 2] = 0,
        stride: int = 1,
        antialias: int | bool = False,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.channels = channels
        self.kernel_size = kernel_size
        self.axis = axis
        self.stride = stride
        self.antialias = int(antialias) if antialias else 0
        self.weight = torch.nn.Parameter(torch.empty(channels, 1, kernel_size))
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
            state_dict[key] = self._as_conv1d_weight(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args)

    def taps(self, dtype: torch.dtype) -> torch.Tensor:
        """(K_eff, C) kernel layout expected by the ops."""
        w = self.weight.to(dtype).reshape(self.channels, self.kernel_size).t()
        if self.antialias:
            w = self._antialias_matrix.to(dtype) @ w
        return w

    def forward(self, x):
        "x: NHWC (2D) or NDHWC (3D)"
        x = _autocast_input(x)
        fn = _lookup(_FORWARD_FUNCS, x.dtype)
        return fn(x, self.taps(x.dtype), self.axis, x.dim() == 5, self.stride)


class SeparableDepthwiseConv3d(torch.nn.Module):
    """Depthwise 3D convolution factorized into three axis-wise 1D depthwise
    convolutions (k x 1 x 1, 1 x k x 1, 1 x 1 x k).

    `fused` only selects the W+H fused kernel; parameters and state dict are identical.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        fused: bool = False,
        stride: int = 1,
        antialias: int = 0,
        checkpoint: bool = False,
    ):
        super().__init__()
        self.fused = fused
        self.checkpoint = checkpoint
        self.conv_w, self.conv_h, self.conv_d = (
            DepthwiseConv1d(channels, kernel_size, axis, stride, antialias)
            for axis in range(3)
        )

    def forward(self, x):
        "x: NCDHW, ideally channels_last_3d (otherwise copied)"
        x = x.permute(0, 2, 3, 4, 1)
        if not x.is_contiguous():
            x = x.contiguous()
        x = _autocast_input(x)
        fn_hw = None
        if self.fused:
            fn_hw = lambda x: _lookup(_FUSED_FORWARD_FUNCS, x.dtype)(
                x,
                self.conv_w.taps(x.dtype),
                self.conv_h.taps(x.dtype),
                True,
                self.conv_w.stride,
                self.conv_h.stride,
            )
        else:
            fn_hw = lambda x: self.conv_h(self.conv_w(x))

        fn = lambda x: self.conv_d(fn_hw(x))
        if self.checkpoint:
            fn = torch.utils.checkpoint.checkpoint(
                use_reentrant=False,
                preserve_rng_state=False,
            )(fn)

        x = fn(x)
        return x.permute(0, 4, 1, 2, 3)
