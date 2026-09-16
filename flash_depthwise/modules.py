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
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(kernel_size, channels))
        self.weight2 = None
        if fused:
            self.weight2 = torch.nn.Parameter(torch.empty(kernel_size, channels))
            torch.nn.init.kaiming_uniform_(self.weight2)
        self.axis = axis
        self.use_3d = use_3d
        self.fused = fused
        self.stride = stride
        torch.nn.init.kaiming_uniform_(self.weight)

    def forward(self, x):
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
            return fn(x, w, w2, self.use_3d)
        return fn(x, w, self.axis, self.use_3d, self.stride)
