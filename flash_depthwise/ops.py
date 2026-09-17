import pathlib
from typing import Literal

import torch

pkg_dir = pathlib.Path(__file__).resolve().parent
so_path = next(pkg_dir.glob("_C*.so"))
torch.ops.load_library(str(so_path))


def dw_1d(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d(x, w, axis, use_3d, stride)


def dw_1d_fused(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    use_3d: bool = False,
    stride_w: int = 1,
    stride_h: int = 1,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_fused(
        x, w_w, w_h, use_3d, stride_w, stride_h
    )


def dw_1d_half_pipe(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_half_pipe(x, w, axis, use_3d, stride)


def dw_1d_fused_half(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    use_3d: bool = False,
    stride_w: int = 1,
    stride_h: int = 1,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_fused_half(
        x, w_w, w_h, use_3d, stride_w, stride_h
    )
