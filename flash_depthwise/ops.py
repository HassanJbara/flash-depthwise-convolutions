from typing import Literal

import torch


def dw_1d(x: torch.Tensor, w: torch.Tensor, axis: Literal[0, 1] = 0) -> torch.Tensor:
    return torch.ops.p3d.dw_1d(x, w, axis)


def dw_1d_fused(x: torch.Tensor, w_w: torch.Tensor, w_h: torch.Tensor) -> torch.Tensor:
    return torch.ops.p3d.dw_1d_fused(x, w_w, w_h)
