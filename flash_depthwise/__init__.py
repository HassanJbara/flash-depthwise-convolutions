import torch

from .ops import dw_1d, dw_1d_fused, dw_1d_fused_half, dw_1d_half_pipe

__all__ = ["dw_1d", "dw_1d_fused", "dw_1d_fused_half", "dw_1d_half_pipe"]
__version__ = "0.1.0"

_SENTINEL = "_flash_depthwise_registrations_done"

if not getattr(torch.ops.flash_depthwise, _SENTINEL, False):

    @torch.library.register_fake("flash_depthwise::dw_1d")
    def _(x, w, axis, use_3d):
        torch._check(x.dtype == torch.float)
        torch._check(w.dtype == torch.float)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x)

    @torch.library.register_fake("flash_depthwise::dw_1d_half_pipe")
    def _(x, w, axis, use_3d):
        torch._check(x.dtype == torch.float16)
        torch._check(w.dtype == torch.float16)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x)

    @torch.library.register_fake("flash_depthwise::dw_1d_fused")
    def _(x, w_w, w_h, use_3d):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(x.dtype == torch.float)
        torch._check(w_w.dtype == torch.float)
        torch._check(w_h.dtype == torch.float)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return torch.empty_like(x)

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_half")
    def _(x, w_w, w_h, use_3d):
        torch._check(w_w.shape[1] == w_h.shape[1])  # channels match
        torch._check(x.dtype == torch.float16)
        torch._check(w_w.dtype == torch.float16)
        torch._check(w_h.dtype == torch.float16)
        torch._check(x.device == w_w.device)
        torch._check(x.device == w_h.device)
        return torch.empty_like(x)

    @torch.library.register_fake("flash_depthwise::dw_1d_back")
    def _(grad, x, w, axis, use_3d):
        torch._check(grad.dtype == torch.float)
        torch._check(x.dtype == torch.float)
        torch._check(w.dtype == torch.float)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_back_half")
    def _(grad, x, w, axis, use_3d):
        torch._check(grad.dtype == torch.float16)
        torch._check(x.dtype == torch.float16)
        torch._check(w.dtype == torch.float16)
        torch._check(grad.device == x.device)
        torch._check(x.device == w.device)
        torch._check(axis in (0, 1, 2))
        return torch.empty_like(x), torch.empty_like(w)

    @torch.library.register_fake("flash_depthwise::dw_1d_fused_back")
    def _(grad, x, w_w, w_h, use_3d):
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
    def _(grad, x, w_w, w_h, use_3d):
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
            grad, x, w, ctx.axis, ctx.use_3d
        )
        # dw_1d has three inputs (x, w, axis) -> return three grads; axis is non-differentiable.
        return grad_x, grad_w, None, None

    def _backward_half(ctx, grad):
        x, w = ctx.saved_tensors
        grad_x, grad_w = torch.ops.flash_depthwise.dw_1d_back_half(
            grad, x, w, ctx.axis, ctx.use_3d
        )
        # dw_1d has three inputs (x, w, axis) -> return three grads; axis is non-differentiable.
        return grad_x, grad_w, None, None

    def _backward_fused(ctx, grad):
        x, w_w, w_h = ctx.saved_tensors
        grad_x, grad_w_w, grad_w_h = torch.ops.flash_depthwise.dw_1d_fused_back(
            grad, x, w_w, w_h, ctx.use_3d
        )
        return grad_x, grad_w_w, grad_w_h, None

    def _backward_fused_half(ctx, grad):
        x, w_w, w_h = ctx.saved_tensors
        grad_x, grad_w_w, grad_w_h = torch.ops.flash_depthwise.dw_1d_fused_back_half(
            grad, x, w_w, w_h, ctx.use_3d
        )
        return grad_x, grad_w_w, grad_w_h, None

    def _setup_context(ctx, inputs, output):
        x, w, axis, use_3d = inputs
        # save_for_backward only accepts tensors; axis is an int, so stash it on ctx directly.
        ctx.axis = axis
        ctx.use_3d = use_3d
        # The backward kernel always computes BOTH grads: dX needs w, dW needs x.
        ctx.save_for_backward(x, w)

    def _setup_context_fused(ctx, inputs, output):
        x, w_w, w_h, use_3d = inputs
        ctx.use_3d = use_3d
        ctx.save_for_backward(x, w_w, w_h)

    torch.library.register_autograd(
        "flash_depthwise::dw_1d", _backward_f32, setup_context=_setup_context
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
    setattr(torch.ops.flash_depthwise, _SENTINEL, True)
