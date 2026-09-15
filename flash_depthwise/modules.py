from typing import Literal

import torch

from .ops import dw_1d, dw_1d_fused, dw_1d_fused_half, dw_1d_half_pipe

# dw_1d/dw_1d_half_pipe each require x and w to share this exact dtype.
_FORWARD_FUNCS = {
    torch.float32: dw_1d,
    torch.float16: dw_1d_half_pipe,
}


class DepthwiseConv1d(torch.nn.Module):
    def __init__(
        self,
        channels,
        kernel_size,
        axis: Literal[0, 1, 2],
        use_3d=False,
        fused=False,
        stride=1,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(kernel_size, channels))
        self.axis = axis
        self.use_3d = use_3d
        self.fused = fused
        self.stride = stride
        torch.nn.init.kaiming_uniform_(self.weight)

    def forward(self, x):
        fn = _FORWARD_FUNCS.get(x.dtype)
        if fn is None:
            raise TypeError(
                f"Unsupported input dtype {x.dtype}; expected float32 or float16"
            )
        w = (
            self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        )  # for autocast
        return fn(x, w, self.axis, self.use_3d, self.stride)
