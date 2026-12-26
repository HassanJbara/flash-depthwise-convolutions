from __future__ import annotations

import pathlib

import torch

_SENTINEL = "_flash_depthwise_registrations_done"


def _load_extension() -> None:
    pkg_dir = pathlib.Path(__file__).resolve().parent
    so_path = next(pkg_dir.glob("_C*.so"), None)
    if so_path is None:
        raise ImportError(
            f"Could not find compiled CUDA extension '_C*.so' in {pkg_dir}. "
            "Build and install `flash-depthwise` before importing it, and avoid "
            "importing from the unbuilt source tree."
        )
    torch.ops.load_library(str(so_path))


def _dw1d_out_shape(x, axis, stride):
    torch._check(x.dim() in (4, 5))
    rank = x.dim() - 2
    torch._check(0 <= axis < rank)
    torch._check(1 <= stride <= 4)
    shape = list(x.shape)
    working_dim = rank - axis
    shape[working_dim] = (shape[working_dim] - 1) // stride + 1
    return shape


def _dw1d_fused_out_shape(x, stride_w, stride_h):
    shape = _dw1d_out_shape(x, 0, stride_w)
    torch._check(1 <= stride_h <= 4)
    rank = x.dim() - 2
    shape[rank - 1] = (shape[rank - 1] - 1) // stride_h + 1
    return shape


def _check_tensors(x, weights, dtype):
    torch._check(x.dtype == dtype)
    torch._check(x.device.type == "cuda")
    for weight in weights:
        torch._check(weight.dtype == dtype and weight.device == x.device)
        torch._check(weight.dim() == 2 and weight.shape[1] == x.shape[-1])


def _check_biases(x, biases):
    for bias in biases:
        if bias is not None:
            torch._check(bias.dim() == 1 and bias.shape[0] == x.shape[-1])
            torch._check(bias.dtype == x.dtype and bias.device == x.device)


def _forward_fake(x, weights, shape, dtype, activation, save, biases=()):
    _check_tensors(x, weights, dtype)
    _check_biases(x, biases)
    torch._check(activation in (0, 1, 2))
    return x.new_empty(shape), x.new_empty(shape) if activation and save else None


def _back_fake(grad, x, weights, shape, dtype, activation, preactivation):
    _check_tensors(x, weights, dtype)
    torch._check(grad.shape == tuple(shape))
    torch._check(grad.dtype == dtype and grad.device == x.device)
    torch._check(activation in (0, 1, 2))
    if activation:
        torch._check(preactivation is not None)
        torch._check(preactivation.shape == grad.shape)
        torch._check(preactivation.dtype == dtype and preactivation.device == x.device)
    return (
        x.new_empty(x.shape),
        *(weight.new_empty(weight.shape) for weight in weights),
    )


def _register_conv(name, back_name, dtype, kind):
    if not hasattr(torch.ops.flash_depthwise, name):
        return
    if kind == "single":

        def forward_fake(
            x, w, axis, stride=1, activation=0, save=False, bias=None
        ):
            return _forward_fake(
                x,
                (w,),
                _dw1d_out_shape(x, axis, stride),
                dtype,
                activation,
                save,
                (bias,),
            )

        def backward_fake(
            grad,
            x,
            w,
            axis,
            stride=1,
            activation=0,
            preactivation=None,
            bias_grad=False,
        ):
            gradients = _back_fake(
                grad,
                x,
                (w,),
                _dw1d_out_shape(x, axis, stride),
                dtype,
                activation,
                preactivation,
            )
            return (*gradients, x.new_empty((x.shape[-1],)) if bias_grad else None)

    elif kind == "fused":

        def forward_fake(
            x,
            w_w,
            w_h,
            stride_w=1,
            stride_h=1,
            activation=0,
            save=False,
            bias_w=None,
            bias_h=None,
        ):
            torch._check(w_w.shape == w_h.shape)
            return _forward_fake(
                x,
                (w_w, w_h),
                _dw1d_fused_out_shape(x, stride_w, stride_h),
                dtype,
                activation,
                save,
                (bias_w, bias_h),
            )

        def backward_fake(
            grad,
            x,
            w_w,
            w_h,
            stride_w=1,
            stride_h=1,
            activation=0,
            preactivation=None,
            bias_w=None,
            bias_grad_w=False,
            bias_grad_h=False,
        ):
            _check_biases(x, (bias_w,))
            gradients = _back_fake(
                grad,
                x,
                (w_w, w_h),
                _dw1d_fused_out_shape(x, stride_w, stride_h),
                dtype,
                activation,
                preactivation,
            )
            return (
                *gradients,
                x.new_empty((x.shape[-1],)) if bias_grad_w else None,
                x.new_empty((x.shape[-1],)) if bias_grad_h else None,
            )

    else:

        def forward_fake(x, w, activation=0, save=False, bias=None):
            torch._check(x.dim() == 4 and x.shape[1] == 1)
            return _forward_fake(x, (w,), x.shape, dtype, activation, save, (bias,))

        def backward_fake(grad, x, w, activation=0, preactivation=None, bias_grad=False):
            gradients = _back_fake(
                grad, x, (w,), x.shape, dtype, activation, preactivation
            )
            return (*gradients, x.new_empty((x.shape[-1],)) if bias_grad else None)

    def setup(ctx, inputs, output):
        ctx.tensor_count = 3 if kind == "fused" else 2
        ctx.bias_count = 2 if kind == "fused" else 1
        ctx.input_count = len(inputs)
        biases = inputs[-ctx.bias_count :]
        ctx.bias_present = tuple(bias is not None for bias in biases)
        ctx.params = inputs[ctx.tensor_count : -ctx.bias_count - 1]
        ctx.has_state = output[1] is not None
        ctx.save_for_backward(
            *inputs[: ctx.tensor_count],
            *(bias for bias in biases if bias is not None),
            *((output[1],) if ctx.has_state else ()),
        )
        if ctx.has_state:
            ctx.mark_non_differentiable(output[1])
        ctx.set_materialize_grads(False)

    def backward(ctx, grad, grad_state):
        if grad is None:
            return (None,) * ctx.input_count
        saved = ctx.saved_tensors
        tensors = saved[: ctx.tensor_count]
        state = saved[-1] if ctx.has_state else None
        offset = ctx.tensor_count
        biases = []
        for present in ctx.bias_present:
            biases.append(saved[offset] if present else None)
            offset += present
        requested = tuple(
            present
            and ctx.input_count - ctx.bias_count + index < len(ctx.needs_input_grad)
            and ctx.needs_input_grad[ctx.input_count - ctx.bias_count + index]
            for index, present in enumerate(ctx.bias_present)
        )
        bias_args = (biases[0], *requested) if kind == "fused" else requested
        gradients = getattr(torch.ops.flash_depthwise, back_name)(
            grad, *tensors, *ctx.params, state, *bias_args
        )
        return (
            *gradients[: ctx.tensor_count],
            *((None,) * (len(ctx.params) + 1)),
            *gradients[ctx.tensor_count :],
        )

    torch.library.register_fake("flash_depthwise::" + name, forward_fake)
    torch.library.register_fake("flash_depthwise::" + back_name, backward_fake)
    torch.library.register_autograd(
        "flash_depthwise::" + name, backward, setup_context=setup
    )


def _register_transposed(name, back_name, dtype):
    if not hasattr(torch.ops.flash_depthwise, name):
        return

    def forward_fake(x, w, axis, stride=1, output_padding=0):
        _check_tensors(x, (w,), dtype)
        _dw1d_out_shape(x, axis, stride)
        torch._check(0 <= output_padding < stride)
        shape = list(x.shape)
        working_dim = (x.dim() - 2) - axis
        shape[working_dim] = (shape[working_dim] - 1) * stride + 1 + output_padding
        return x.new_empty(shape)

    def backward_fake(grad, x, w, axis, stride=1):
        _check_tensors(x, (w,), dtype)
        torch._check(grad.dtype == dtype and grad.device == x.device)
        return x.new_empty(x.shape), w.new_empty(w.shape)

    def setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:2])
        ctx.params = inputs[2:4]

    def backward(ctx, grad):
        gradients = getattr(torch.ops.flash_depthwise, back_name)(
            grad, *ctx.saved_tensors, *ctx.params
        )
        return (*gradients, None, None, None)

    torch.library.register_fake("flash_depthwise::" + name, forward_fake)
    torch.library.register_fake("flash_depthwise::" + back_name, backward_fake)
    torch.library.register_autograd(
        "flash_depthwise::" + name, backward, setup_context=setup
    )


def ensure_registered() -> None:
    if getattr(torch.ops.flash_depthwise, _SENTINEL, False):
        return
    _load_extension()
    for dtype, suffix, single in (
        (torch.float32, "", "dw_1d"),
        (torch.float16, "_half", "dw_1d_half_pipe"),
        (torch.bfloat16, "_bf16", "dw_1d_bf16"),
    ):
        _register_conv(single, "dw_1d_back" + suffix, dtype, "single")
        _register_conv(
            "dw_1d_causal" + suffix, "dw_1d_causal_back" + suffix, dtype, "causal"
        )
        _register_conv(
            "dw_1d_fused" + suffix, "dw_1d_fused_back" + suffix, dtype, "fused"
        )
        _register_transposed(
            "dw_1d_transposed" + suffix, "dw_1d_transposed_back" + suffix, dtype
        )
    setattr(torch.ops.flash_depthwise, _SENTINEL, True)
