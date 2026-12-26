from __future__ import annotations

from typing import Literal

import torch

from ._registration import ensure_registered

ensure_registered()


def _activation_code(activation: Literal["relu", "silu", "none"] | None) -> int:
    if activation is None or activation == "none":
        return 0
    if activation == "relu":
        return 1
    if activation == "silu":
        return 2
    raise ValueError("activation must be None, 'relu', or 'silu'")


def _check_spatial_ndim(x: torch.Tensor) -> None:
    if x.ndim not in (4, 5):
        raise ValueError(
            f"Expected 4D (N, H, W, C) or 5D (N, D, H, W, C) tensor, got {x.ndim}D"
        )


def _dtype_op(x: torch.Tensor, names: tuple[str, str, str]):
    if x.dtype == torch.float32:
        name = names[0]
    elif x.dtype == torch.float16:
        name = names[1]
    elif x.dtype == torch.bfloat16:
        name = names[2]
    else:
        raise TypeError(f"Unsupported input dtype {x.dtype}")
    if not hasattr(torch.ops.flash_depthwise, name):
        raise RuntimeError(
            f"Operation '{name}' for dtype {x.dtype} is not included in this build"
        )
    return getattr(torch.ops.flash_depthwise, name)


def _convolve(op, tensors, args, activation: int, biases=()):
    save = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (*tensors, *biases)
    )
    output, _ = op(*tensors, *args, activation, save, *biases)
    return output


def dw_1d(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    stride: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """`x`: NHWC or NDHWC, `w`: (K, C), `axis`: 0=W, 1=H, 2=D."""
    _check_spatial_ndim(x)
    mode = _activation_code(activation)
    return _convolve(
        _dtype_op(x, ("dw_1d", "dw_1d_half_pipe", "dw_1d_bf16")),
        (x, w),
        (axis, stride),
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
    """`x`: (N, L, C), `w`: (K, C)."""
    if x.ndim != 3:
        raise ValueError(f"Expected x to have shape (N, L, C), got {x.ndim}D")
    mode = _activation_code(activation)
    op = _dtype_op(x, ("dw_1d_causal", "dw_1d_causal_half", "dw_1d_causal_bf16"))
    return _convolve(op, (x.unsqueeze(1), w), (), mode, (bias,)).squeeze(1)


def dw_1d_fused(
    x: torch.Tensor,
    w_w: torch.Tensor,
    w_h: torch.Tensor,
    stride_w: int = 1,
    stride_h: int = 1,
    activation: Literal["relu", "silu"] | None = None,
    *,
    bias_w: torch.Tensor | None = None,
    bias_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused W-then-H pass on NHWC/NDHWC; activation applies after H only."""
    _check_spatial_ndim(x)
    mode = _activation_code(activation)
    return _convolve(
        _dtype_op(x, ("dw_1d_fused", "dw_1d_fused_half", "dw_1d_fused_bf16")),
        (x, w_w, w_h),
        (stride_w, stride_h),
        mode,
        (bias_w, bias_h),
    )


def dw_1d_transposed(
    x: torch.Tensor,
    w: torch.Tensor,
    axis: Literal[0, 1, 2] = 0,
    stride: int = 1,
    output_padding: int = 0,
) -> torch.Tensor:
    """Working-axis extent goes D -> (D - 1) * stride + 1 + output_padding (output_padding in [0, stride)).
    Matches F.conv_transpose*d with padding=K//2 for odd K; adjoint of left=(K-1)//2 for even K.
    """
    _check_spatial_ndim(x)
    op = _dtype_op(
        x, ("dw_1d_transposed", "dw_1d_transposed_half", "dw_1d_transposed_bf16")
    )
    return op(x, w, axis, stride, output_padding)
