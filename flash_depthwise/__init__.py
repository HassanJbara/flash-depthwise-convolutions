import torch

from .ops import (
    dw_1d,
    dw_1d_bf16,
    dw_1d_causal,
    dw_1d_fused,
    dw_1d_fused_bf16,
    dw_1d_fused_half,
    dw_1d_half_pipe,
    dw_1d_transposed,
    dw_1d_transposed_bf16,
    dw_1d_transposed_half,
)

__all__ = [
    "dw_1d",
    "dw_1d_bf16",
    "dw_1d_causal",
    "dw_1d_fused",
    "dw_1d_fused_bf16",
    "dw_1d_fused_half",
    "dw_1d_half_pipe",
    "dw_1d_transposed",
    "dw_1d_transposed_bf16",
    "dw_1d_transposed_half",
]
__version__ = "0.1.0"

_SENTINEL = "_flash_depthwise_registrations_done"


def _dw1d_out_shape(x, axis, use_3d, stride):
    # Mirrors csrc/dw_1d_ext.cu: working_dim is the tensor dim whose extent shrinks to
    # Dout=(D-1)//stride+1 at stride>1 (same-style padding, pad=K//2).
    working_dim = (3 - axis) if use_3d else (2 - axis)
    D = x.shape[working_dim]
    dout = (D - 1) // stride + 1
    shape = list(x.shape)
    shape[working_dim] = dout
    return shape


def _dw1d_fused_out_shape(x, use_3d, stride_w, stride_h):
    # Fused convolves W then H; in memory order H is dim rank-1 and W is dim rank
    # (2D NHWC -> dims 1,2; 3D NZHWC -> dims 2,3). Z folds into the batch, untouched.
    rank = 3 if use_3d else 2
    shape = list(x.shape)
    shape[rank] = (shape[rank] - 1) // stride_w + 1
    shape[rank - 1] = (shape[rank - 1] - 1) // stride_h + 1
    return shape


def _dw1d_working_dim(axis, use_3d):
    return (3 - axis) if use_3d else (2 - axis)


def _dw1d_transposed_out_shape(x, axis, use_3d, stride, output_padding):
    # Inverse of _dw1d_out_shape. (D-1)//stride+1 is not injective, so the caller picks
    # among the `stride` valid extents via output_padding (see csrc/dw_1d_ext.cu).
    working_dim = _dw1d_working_dim(axis, use_3d)
    shape = list(x.shape)
    shape[working_dim] = (shape[working_dim] - 1) * stride + 1 + output_padding
    return shape


if not getattr(torch.ops.flash_depthwise, _SENTINEL, False):

    def _causal_fake(x, w, dtype):
        torch._check(x.dim() == 4 and x.shape[1] == 1)
        torch._check(x.dtype == dtype and w.dtype == dtype)
        torch._check(x.device == w.device)
        torch._check(w.dim() == 2 and w.shape[1] == x.shape[3])
        return x.new_empty(x.shape)

    def _causal_back_fake(grad, x, w, dtype):
        torch._check(grad.shape == x.shape)
        torch._check(grad.dtype == x.dtype == w.dtype == dtype)
        torch._check(grad.device == x.device == w.device)
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_causal")
    def _(x, w):
        return _causal_fake(x, w, torch.float32)

    @torch.library.register_fake("flash_depthwise::dw_1d_causal_back")
    def _(grad, x, w):
        return _causal_back_fake(grad, x, w, torch.float32)

    @torch.library.register_fake("flash_depthwise::dw_1d_causal_half")
    def _(x, w):
        return _causal_fake(x, w, torch.float16)

    @torch.library.register_fake("flash_depthwise::dw_1d_causal_back_half")
    def _(grad, x, w):
        return _causal_back_fake(grad, x, w, torch.float16)

    @torch.library.register_fake("flash_depthwise::dw_1d_causal_bf16")
    def _(x, w):
        return _causal_fake(x, w, torch.bfloat16)

    @torch.library.register_fake("flash_depthwise::dw_1d_causal_back_bf16")
    def _(grad, x, w):
        return _causal_back_fake(grad, x, w, torch.bfloat16)

    @torch.library.register_fake("flash_depthwise::dw_1d")
    def _(x, w, axis, use_3d, stride=1):
        torch._check(x.dtype == torch.float)
        torch._check(w.dtype == torch.float)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return x.new_empty(_dw1d_out_shape(x, axis, use_3d, stride))

    @torch.library.register_fake("flash_depthwise::dw_1d_half_pipe")
    def _(x, w, axis, use_3d, stride=1):
        torch._check(x.dtype == torch.float16)
        torch._check(w.dtype == torch.float16)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return x.new_empty(_dw1d_out_shape(x, axis, use_3d, stride))

    @torch.library.register_fake("flash_depthwise::dw_1d_fused")
    def _(x, w_w, w_h, use_3d, stride_w=1, stride_h=1):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(x.dtype == torch.float)
        torch._check(w_w.dtype == torch.float)
        torch._check(w_h.dtype == torch.float)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return x.new_empty(_dw1d_fused_out_shape(x, use_3d, stride_w, stride_h))

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_half")
    def _(x, w_w, w_h, use_3d, stride_w=1, stride_h=1):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(x.dtype == torch.float16)
        torch._check(w_w.dtype == torch.float16)
        torch._check(w_h.dtype == torch.float16)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return x.new_empty(_dw1d_fused_out_shape(x, use_3d, stride_w, stride_h))

    @torch.library.register_fake("flash_depthwise::dw_1d_back")
    def _(grad, x, w, axis, use_3d, stride=1):
        torch._check(grad.dtype == torch.float)
        torch._check(x.dtype == torch.float)
        torch._check(w.dtype == torch.float)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_back_half")
    def _(grad, x, w, axis, use_3d, stride=1):
        torch._check(grad.dtype == torch.float16)
        torch._check(x.dtype == torch.float16)
        torch._check(w.dtype == torch.float16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_back")
    def _(grad, x, w_w, w_h, use_3d, stride_w=1, stride_h=1):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(grad.dtype == torch.float)
        torch._check(x.dtype == torch.float)
        torch._check(w_w.dtype == torch.float)
        torch._check(w_h.dtype == torch.float)
        torch._check(grad.device == x.device)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return torch.empty_like(x), torch.empty_like(w_w), torch.empty_like(w_h)

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_back_half")
    def _(grad, x, w_w, w_h, use_3d, stride_w=1, stride_h=1):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(grad.dtype == torch.float16)
        torch._check(x.dtype == torch.float16)
        torch._check(w_w.dtype == torch.float16)
        torch._check(w_h.dtype == torch.float16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return torch.empty_like(x), torch.empty_like(w_w), torch.empty_like(w_h)

    def _backward_f32(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_back(
            grad, x, w, ctx.axis, ctx.use_3d, ctx.stride
        )
        # dw_1d has four inputs (x, w, axis, use_3d, stride) -> return five grads; only x/w are differentiable.
        return grad_x, grad_w, None, None, None

    def _backward_causal(ctx, grad):
        x, w = ctx.saved_tensors
        return torch.ops.flash_depthwise.dw_1d_causal_back(grad, x, w)

    def _backward_causal_half(ctx, grad):
        x, w = ctx.saved_tensors
        return torch.ops.flash_depthwise.dw_1d_causal_back_half(grad, x, w)

    def _backward_causal_bf16(ctx, grad):
        x, w = ctx.saved_tensors
        return torch.ops.flash_depthwise.dw_1d_causal_back_bf16(grad, x, w)

    def _setup_context_causal(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _backward_half(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_back_half(
            grad, x, w, ctx.axis, ctx.use_3d, ctx.stride
        )
        # dw_1d has four inputs (x, w, axis, use_3d, stride) -> return five grads; only x/w are differentiable.
        return grad_x, grad_w, None, None, None

    def _backward_fused(ctx, grad):
        x, w_w, w_h = ctx.saved_tensors
        grad_x, grad_w_w, grad_w_h = torch.ops.flash_depthwise.dw_1d_fused_back(
            grad, x, w_w, w_h, ctx.use_3d, ctx.stride_w, ctx.stride_h
        )
        # inputs are (x, w_w, w_h, use_3d, stride_w, stride_h) -> six grads.
        return grad_x, grad_w_w, grad_w_h, None, None, None

    def _backward_fused_half(ctx, grad):
        x, w_w, w_h = ctx.saved_tensors
        grad_x, grad_w_w, grad_w_h = torch.ops.flash_depthwise.dw_1d_fused_back_half(
            grad, x, w_w, w_h, ctx.use_3d, ctx.stride_w, ctx.stride_h
        )
        return grad_x, grad_w_w, grad_w_h, None, None, None

    def _setup_context(ctx, inputs, output):
        x, w, axis, use_3d, stride = inputs
        # save_for_backward only accepts tensors; the rest are stashed on ctx directly.
        ctx.axis = axis
        ctx.use_3d = use_3d
        ctx.stride = stride
        # The backward kernel always computes BOTH grads: dX needs w, dW needs x.
        ctx.save_for_backward(x, w)

    def _setup_context_fused(ctx, inputs, output):
        x, w_w, w_h, use_3d, stride_w, stride_h = inputs
        ctx.use_3d = use_3d
        ctx.stride_w = stride_w
        ctx.stride_h = stride_h
        ctx.save_for_backward(x, w_w, w_h)

    @torch.library.register_fake("flash_depthwise::dw_1d_transposed")
    def _(x, w, axis, use_3d, stride=1, output_padding=0):
        torch._check(x.dtype == torch.float)
        torch._check(w.dtype == torch.float)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        torch._check(0 <= output_padding < stride)
        return x.new_empty(
            _dw1d_transposed_out_shape(x, axis, use_3d, stride, output_padding)
        )

    @torch.library.register_fake("flash_depthwise::dw_1d_transposed_half")
    def _(x, w, axis, use_3d, stride=1, output_padding=0):
        torch._check(x.dtype == torch.float16)
        torch._check(w.dtype == torch.float16)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        torch._check(0 <= output_padding < stride)
        return x.new_empty(
            _dw1d_transposed_out_shape(x, axis, use_3d, stride, output_padding)
        )

    @torch.library.register_fake("flash_depthwise::dw_1d_transposed_back")
    def _(grad, x, w, axis, use_3d, stride=1):
        torch._check(grad.dtype == torch.float)
        torch._check(x.dtype == torch.float)
        torch._check(w.dtype == torch.float)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_transposed_back_half")
    def _(grad, x, w, axis, use_3d, stride=1):
        torch._check(grad.dtype == torch.float16)
        torch._check(x.dtype == torch.float16)
        torch._check(w.dtype == torch.float16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    def _backward_transposed(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_transposed_back(
            grad, x, w, ctx.axis, ctx.use_3d, ctx.stride
        )
        # inputs are (x, w, axis, use_3d, stride, output_padding) -> six grads.
        return grad_x, grad_w, None, None, None, None

    def _backward_transposed_half(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_transposed_back_half(
            grad, x, w, ctx.axis, ctx.use_3d, ctx.stride
        )
        return grad_x, grad_w, None, None, None, None

    def _setup_context_transposed(ctx, inputs, output):
        x, w, axis, use_3d, stride, output_padding = inputs
        ctx.axis = axis
        ctx.use_3d = use_3d
        ctx.stride = stride
        ctx.save_for_backward(x, w)

    # ---- bf16 (same kernels as fp16, templated on the 16-bit element type) ----
    @torch.library.register_fake("flash_depthwise::dw_1d_bf16")
    def _(x, w, axis, use_3d, stride=1):
        torch._check(x.dtype == torch.bfloat16)
        torch._check(w.dtype == torch.bfloat16)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return x.new_empty(_dw1d_out_shape(x, axis, use_3d, stride))

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_bf16")
    def _(x, w_w, w_h, use_3d, stride_w=1, stride_h=1):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(x.dtype == torch.bfloat16)
        torch._check(w_w.dtype == torch.bfloat16)
        torch._check(w_h.dtype == torch.bfloat16)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return x.new_empty(_dw1d_fused_out_shape(x, use_3d, stride_w, stride_h))

    @torch.library.register_fake("flash_depthwise::dw_1d_back_bf16")
    def _(grad, x, w, axis, use_3d, stride=1):
        torch._check(grad.dtype == torch.bfloat16)
        torch._check(x.dtype == torch.bfloat16)
        torch._check(w.dtype == torch.bfloat16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_back_bf16")
    def _(grad, x, w_w, w_h, use_3d, stride_w=1, stride_h=1):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(grad.dtype == torch.bfloat16)
        torch._check(x.dtype == torch.bfloat16)
        torch._check(w_w.dtype == torch.bfloat16)
        torch._check(w_h.dtype == torch.bfloat16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return torch.empty_like(x), torch.empty_like(w_w), torch.empty_like(w_h)

    @torch.library.register_fake("flash_depthwise::dw_1d_transposed_bf16")
    def _(x, w, axis, use_3d, stride=1, output_padding=0):
        torch._check(x.dtype == torch.bfloat16)
        torch._check(w.dtype == torch.bfloat16)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        torch._check(0 <= output_padding < stride)
        return x.new_empty(
            _dw1d_transposed_out_shape(x, axis, use_3d, stride, output_padding)
        )

    @torch.library.register_fake("flash_depthwise::dw_1d_transposed_back_bf16")
    def _(grad, x, w, axis, use_3d, stride=1):
        torch._check(grad.dtype == torch.bfloat16)
        torch._check(x.dtype == torch.bfloat16)
        torch._check(w.dtype == torch.bfloat16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    def _backward_bf16(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_back_bf16(
            grad, x, w, ctx.axis, ctx.use_3d, ctx.stride
        )
        return grad_x, grad_w, None, None, None

    def _backward_fused_bf16(ctx, grad):
        x, w_w, w_h = ctx.saved_tensors
        grad_x, grad_w_w, grad_w_h = torch.ops.flash_depthwise.dw_1d_fused_back_bf16(
            grad, x, w_w, w_h, ctx.use_3d, ctx.stride_w, ctx.stride_h
        )
        return grad_x, grad_w_w, grad_w_h, None, None, None

    def _backward_transposed_bf16(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_transposed_back_bf16(
            grad, x, w, ctx.axis, ctx.use_3d, ctx.stride
        )
        return grad_x, grad_w, None, None, None, None

    torch.library.register_autograd(
        "flash_depthwise::dw_1d", _backward_f32, setup_context=_setup_context
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_causal", _backward_causal, setup_context=_setup_context_causal
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_causal_half", _backward_causal_half, setup_context=_setup_context_causal
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_causal_bf16", _backward_causal_bf16, setup_context=_setup_context_causal
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_half_pipe", _backward_half, setup_context=_setup_context
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_fused",
        _backward_fused,
        setup_context=_setup_context_fused,
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_fused_half",
        _backward_fused_half,
        setup_context=_setup_context_fused,
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_transposed",
        _backward_transposed,
        setup_context=_setup_context_transposed,
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_transposed_half",
        _backward_transposed_half,
        setup_context=_setup_context_transposed,
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_bf16", _backward_bf16, setup_context=_setup_context
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_fused_bf16",
        _backward_fused_bf16,
        setup_context=_setup_context_fused,
    )
    torch.library.register_autograd(
        "flash_depthwise::dw_1d_transposed_bf16",
        _backward_transposed_bf16,
        setup_context=_setup_context_transposed,
    )
    setattr(torch.ops.flash_depthwise, _SENTINEL, True)
