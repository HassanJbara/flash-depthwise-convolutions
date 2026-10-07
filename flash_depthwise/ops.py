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


def dw_1d_causal(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Causal depthwise convolution on contiguous (N, L, C) input."""
    if x.ndim != 3:
        raise ValueError("Expected x to have shape (N, L, C)")
    if x.dtype == torch.float32:
        op = torch.ops.flash_depthwise.dw_1d_causal
    elif x.dtype == torch.float16:
        op = torch.ops.flash_depthwise.dw_1d_causal_half
    elif x.dtype == torch.bfloat16:
        op = torch.ops.flash_depthwise.dw_1d_causal_bf16
    else:
        raise TypeError(f"Unsupported causal input dtype {x.dtype}")
    return op(x.unsqueeze(1), w).squeeze(1)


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


def dw_1d_transposed(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
    output_padding: int = 0,
) -> torch.Tensor:
    """Transposed (upsampling) 1D depthwise conv along one spatial axis.

    Working-axis extent goes D -> (D - 1) * stride + 1 + output_padding, matching
    F.conv_transpose*d with padding = K // 2 for odd K. For even K it is the adjoint
    of forward's asymmetric zero padding, with left = (K - 1) // 2.
    output_padding must be in
    [0, stride): it selects among the `stride` extents that all decimate back to D.
    """
    return torch.ops.flash_depthwise.dw_1d_transposed(
        x, w, axis, use_3d, stride, output_padding
    )


def dw_1d_transposed_half(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
    output_padding: int = 0,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_transposed_half(
        x, w, axis, use_3d, stride, output_padding
    )


def dw_1d_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_bf16(x, w, axis, use_3d, stride)


def dw_1d_fused_bf16(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    use_3d: bool = False,
    stride_w: int = 1,
    stride_h: int = 1,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_fused_bf16(
        x, w_w, w_h, use_3d, stride_w, stride_h
    )


def dw_1d_transposed_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
    output_padding: int = 0,
) -> torch.Tensor:
    return torch.ops.flash_depthwise.dw_1d_transposed_bf16(
        x, w, axis, use_3d, stride, output_padding
    )
