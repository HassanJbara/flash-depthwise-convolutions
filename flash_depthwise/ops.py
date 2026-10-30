from __future__ import annotations

import pathlib
from typing import Literal

import torch

pkg_dir = pathlib.Path(__file__).resolve().parent
so_path = next(pkg_dir.glob("_C*.so"))
torch.ops.load_library(str(so_path))


def _activation_code(activation):
    if activation is None or activation == "none":
        return 0
    if activation == "relu":
        return 1
    if activation == "silu":
        return 2
    raise ValueError("activation must be None, 'relu', or 'silu'")


def _dtype_op(x, names):
    if x.dtype == torch.float32:
        name = names[0]
    elif x.dtype == torch.float16:
        name = names[1]
    elif x.dtype == torch.bfloat16:
        name = names[2]
    else:
        raise TypeError(f"Unsupported input dtype {x.dtype}")
    return getattr(torch.ops.flash_depthwise, name)


def _convolve(op, tensors, args, activation, biases=()):
    save = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (*tensors, *biases)
    )
    output, _ = op(*tensors, *args, activation, save, *biases)
    return output


def dw_1d(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    mode = _activation_code(activation)
    return _convolve(
        _dtype_op(x, ("dw_1d", "dw_1d_half_pipe", "dw_1d_bf16")),
        (x, w),
        (axis, use_3d, stride),
        mode,
        (bias,),
    )


def dw_1d_causal(
    x: torch.Tensor,
    w: torch.Tensor,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal depthwise convolution on contiguous (N, L, C) input."""
    if x.ndim != 3:
        raise ValueError("Expected x to have shape (N, L, C)")
    mode = _activation_code(activation)
    op = _dtype_op(x, ("dw_1d_causal", "dw_1d_causal_half", "dw_1d_causal_bf16"))
    return _convolve(op, (x.unsqueeze(1), w), (), mode, (bias,)).squeeze(1)


def dw_1d_fused(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    use_3d: bool = False,
    stride_w: int = 1,
    stride_h: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias_w: torch.Tensor | None = None,
    bias_h: torch.Tensor | None = None,
) -> torch.Tensor:
    mode = _activation_code(activation)
    return _convolve(
        _dtype_op(x, ("dw_1d_fused", "dw_1d_fused_half", "dw_1d_fused_bf16")),
        (x, w_w, w_h),
        (use_3d, stride_w, stride_h),
        mode,
        (bias_w, bias_h),
    )


def dw_1d_half_pipe(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    use_3d: bool = False,
    stride: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return dw_1d(x, w, axis, use_3d, stride, activation, bias=bias)


def dw_1d_fused_half(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    use_3d: bool = False,
    stride_w: int = 1,
    stride_h: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias_w: torch.Tensor | None = None,
    bias_h: torch.Tensor | None = None,
) -> torch.Tensor:
    return dw_1d_fused(
        x, w_w, w_h, use_3d, stride_w, stride_h, activation, bias_w=bias_w, bias_h=bias_h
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
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return dw_1d(x, w, axis, use_3d, stride, activation, bias=bias)


def dw_1d_fused_bf16(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    use_3d: bool = False,
    stride_w: int = 1,
    stride_h: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias_w: torch.Tensor | None = None,
    bias_h: torch.Tensor | None = None,
) -> torch.Tensor:
    return dw_1d_fused(
        x, w_w, w_h, use_3d, stride_w, stride_h, activation, bias_w=bias_w, bias_h=bias_h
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
