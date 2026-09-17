import math
from typing import Literal

import torch
import torch.nn.functional as F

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


def _binomial_blur_taps(blur_size: int, *, dtype: torch.dtype, device: torch.device):
    if blur_size <= 0:
        return torch.empty(0, device=device, dtype=dtype)
    if blur_size % 2 == 0:
        raise ValueError("anti-alias blur size must be odd")
    coeffs = torch.tensor(
        [math.comb(blur_size - 1, i) for i in range(blur_size)],
        device=device,
        dtype=dtype,
    )
    return coeffs / coeffs.sum()


def _apply_antialias(w: torch.Tensor, antialias: int | bool) -> torch.Tensor:
    if not antialias:
        return w
    blur_size = int(antialias)
    if blur_size <= 0:
        return w
    if blur_size % 2 == 0:
        raise ValueError("anti-alias blur size must be odd")
    taps = _binomial_blur_taps(blur_size, dtype=w.dtype, device=w.device)
    channels = w.shape[1]
    padded = w.t().unsqueeze(0)  # [1, C, K]
    filt = taps.view(1, 1, -1).expand(channels, 1, -1)  # [C, 1, Kb]
    # full conv (pad Kb-1) so the effective support grows to K + Kb - 1
    out = F.conv1d(padded, filt, groups=channels, padding=blur_size - 1)
    return out.squeeze(0).t().contiguous()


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
                w = _apply_antialias(w, self.antialias)
                w2 = _apply_antialias(w2, self.antialias)
            x = fn(x, w, w2, self.use_3d, self.stride_w, self.stride_h)
            return self.pointwise(x) if self.pw == "post" else x
        if self.antialias:
            w = _apply_antialias(w, self.antialias)
        x = fn(x, w, self.axis, self.use_3d, self.stride)
        return self.pointwise(x) if self.pw == "post" else x
