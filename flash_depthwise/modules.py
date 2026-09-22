import math
from typing import Literal

import torch

from .ops import dw_1d, dw_1d_fused, dw_1d_fused_half, dw_1d_half_pipe

# require x and w to share this exact dtype.
_FORWARD_FUNCS = {
    torch.float32: dw_1d,
    torch.float16: dw_1d_half_pipe,
}
_FUSED_FORWARD_FUNCS = {
    torch.float32: dw_1d_fused,
    torch.float16: dw_1d_fused_half,
}


class DepthwiseConv1d(torch.nn.Module):
    def __init__(
        self,
        channels,
        kernel_size,
        axis: Literal[0, 1, 2] = 0,  # ignored in the fused case
        use_3d=False,
        fused=False,
        stride=1,
        pw: Literal["post", "pre"] | None = "post",
        antialias: int | bool = False,
        out_channels=None,
    ):
        super().__init__()
        c_in = channels
        c_out = out_channels if out_channels is not None else channels
        # "pre" changes the channel count before the depthwise, so it runs at c_out.
        dw_channels = c_out if pw == "pre" else c_in
        self.weight = torch.nn.Parameter(torch.empty(kernel_size, dw_channels))
        self.weight2 = None
        if fused:
            self.weight2 = torch.nn.Parameter(torch.empty(kernel_size, dw_channels))
            torch.nn.init.kaiming_uniform_(self.weight2)
        self.axis = axis
        self.use_3d = use_3d
        self.fused = fused
        self.pw = pw
        self.antialias = int(antialias) if antialias else 0
        self.kernel_size = kernel_size
        if self.antialias:
            # Precomputed once: folds blur-tap construction + per-channel conv into a single
            # matmul shared across channels, done once instead of every forward call.
            self.register_buffer(
                "_antialias_matrix",
                self._binomial_blur_matrix(dtype=torch.float32),
                persistent=False,
            )
        else:
            self._antialias_matrix = None
        # Fused runs W then H, so stride may be given per axis as (stride_w, stride_h).
        if fused:
            sw, sh = (stride, stride) if isinstance(stride, int) else tuple(stride)
            self.stride_w, self.stride_h = sw, sh
            self.stride = (sw, sh)
        else:
            self.stride = stride
        self.pointwise = None
        if pw is not None:
            self.pointwise = torch.nn.Linear(c_in, c_out)
        elif c_out != c_in:
            raise ValueError("out_channels requires a pointwise (pw='pre' or 'post')")
        torch.nn.init.kaiming_uniform_(self.weight)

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

    def _apply_antialias(self, w: torch.Tensor) -> torch.Tensor:
        mat = (
            self._antialias_matrix
            if self._antialias_matrix.dtype == w.dtype
            else self._antialias_matrix.to(w.dtype)
        )
        return mat @ w

    def forward(self, x):
        "x: input tensor of shape NHWC (2D) or NDHWC (3D)"
        if self.pw == "pre":
            x = self.pointwise(x)
        if self.fused:
            fn = _FUSED_FORWARD_FUNCS.get(x.dtype)
        else:
            fn = _FORWARD_FUNCS.get(x.dtype)
        if fn is None:
            raise TypeError(
                f"Unsupported input dtype {x.dtype}; expected float32 or float16"
            )
        w = (
            self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        )  # for autocast
        if self.fused and self.weight2 is not None:
            w2 = (
                self.weight2
                if self.weight2.dtype == x.dtype
                else self.weight2.to(x.dtype)
            )
            if self.antialias:
                w = self._apply_antialias(w)
                w2 = self._apply_antialias(w2)
            x = fn(x, w, w2, self.use_3d, self.stride_w, self.stride_h)
            return self.pointwise(x) if self.pw == "post" else x
        if self.antialias:
            w = self._apply_antialias(w)
        x = fn(x, w, self.axis, self.use_3d, self.stride)
        return self.pointwise(x) if self.pw == "post" else x
