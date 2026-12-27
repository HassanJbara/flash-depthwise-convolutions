"""Integration tests for the non-square / per-axis-stride kernels.

Run after building the extension:
    pytest tests/test_integration.py -q

The reference uses grouped PyTorch convolution with explicit zero padding:
left=(K-1)//2, right=K-1-left. This matches padding="same" at stride 1
for odd and even K, and keeps the same fixed padding when striding.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from flash_depthwise.modules import (
    DepthwiseConv1d,
    DepthwiseConvTranspose1d,
    SeparableDepthwiseConv,
    SeparableDepthwiseConvTranspose,
)
from flash_depthwise.ops import (
    dw_1d,
    dw_1d_causal,
    dw_1d_fused,
    dw_1d_transposed,
)

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

DEV = "cuda"


@pytest.mark.parametrize("channels", [32, 64, 160, 256])
@pytest.mark.parametrize("kernel_size", [7, 11, 21, 31])
def test_module_packed_weight_storage(channels, kernel_size):
    module = DepthwiseConv1d(channels, kernel_size)
    assert module.weight.shape == (channels, 1, kernel_size)
    assert module.taps(torch.float32).is_contiguous()
    assert module.taps(torch.float32).data_ptr() == module.weight.data_ptr()
    weight = torch.randn(channels, 1, kernel_size)
    bias = torch.randn(channels)
    for assign in (False, True):
        module.load_state_dict({"weight": weight, "bias": bias}, assign=assign)
        torch.testing.assert_close(module.weight, weight)
        assert module.taps(torch.float32).is_contiguous()
        assert module.taps(torch.float32).data_ptr() == module.weight.data_ptr()
    for dtype in (torch.float16, torch.float32):
        module.to(dtype=dtype)
        assert module.taps(dtype).is_contiguous()
        assert module.taps(dtype).data_ptr() == module.weight.data_ptr()
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.01)
    module.taps(torch.float32).square().sum().backward()
    torch.testing.assert_close(module.weight.grad, 2 * module.weight)
    optimizer.step()
    assert module.taps(torch.float32).is_contiguous()
    restored = DepthwiseConv1d(channels, kernel_size)
    restored.load_state_dict(module.state_dict())
    torch.testing.assert_close(restored.weight, module.weight)
    assert restored.taps(torch.float32).is_contiguous()


@pytest.mark.parametrize("axis", [0, 1])
def test_module_packed_cuda_backward(axis):
    module = DepthwiseConv1d(64, 11, axis=axis).to(device=DEV, dtype=torch.float16)
    input_tensor = (
        torch.randn(1, 64, 64, 64, device=DEV, dtype=torch.float16)
        .contiguous(memory_format=torch.channels_last)
        .requires_grad_()
    )
    reference_input = input_tensor.detach().clone().requires_grad_()
    reference_weight = module.weight.detach().clone().requires_grad_()
    reference_bias = module.bias.detach().clone().requires_grad_()
    output = module(input_tensor)
    assert output.is_contiguous(memory_format=torch.channels_last)
    expected = ref_dw1d(
        reference_input.movedim(1, -1).contiguous(),
        reference_weight.reshape(64, 11).t(),
        axis,
        1,
        bias=reference_bias,
    ).movedim(-1, 1)
    torch.testing.assert_close(output, expected, atol=0.01, rtol=0.01)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    for actual, reference in (
        (input_tensor, reference_input),
        (module.weight, reference_weight),
        (module.bias, reference_bias),
    ):
        torch.testing.assert_close(actual.grad, reference.grad, atol=0.03, rtol=0.01)
    assert module.taps(torch.float16).is_contiguous()


def ref_dw1d(x_nhwc, w_kc, axis, stride, bias=None):
    """Reference along one spatial axis of an NHWC or NZHWC tensor."""
    rank = x_nhwc.ndim - 2
    c = x_nhwc.shape[-1]
    k = w_kc.shape[0]
    x = x_nhwc.movedim(-1, 1).contiguous()
    support = [1] * rank
    support[-1 - axis] = k
    weight = w_kc.t().contiguous().reshape(c, 1, *support)
    padding = [0] * (2 * rank)
    padding[2 * axis] = (k - 1) // 2
    padding[2 * axis + 1] = k - 1 - padding[2 * axis]
    strides = [1] * rank
    strides[-1 - axis] = stride
    conv = F.conv3d if rank == 3 else F.conv2d
    out = conv(F.pad(x, padding), weight, bias=bias, stride=strides, groups=c)
    return out.movedim(1, -1).contiguous()


def ref_dw1d_causal(x_nlc, w_kc, bias=None):
    n, length, channels = x_nlc.shape
    k = w_kc.shape[0]
    out = F.conv1d(
        x_nlc.transpose(1, 2).contiguous(),
        w_kc.t().contiguous().unsqueeze(1),
        bias=bias,
        padding=k - 1,
        groups=channels,
    )[..., :length]
    return out.transpose(1, 2)


def ref_dw1d_transposed(x_nhwc, w_kc, axis, stride, output_padding=0):
    """Adjoint of the explicitly padded forward; no weight flip is needed."""
    rank = x_nhwc.ndim - 2
    c = x_nhwc.shape[-1]
    k = w_kc.shape[0]
    support = [1] * rank
    support[-1 - axis] = k
    weight = w_kc.t().contiguous().reshape(c, 1, *support)
    strides = [1] * rank
    strides[-1 - axis] = stride
    extra = [0] * rank
    extra[-1 - axis] = output_padding
    conv = F.conv_transpose3d if rank == 3 else F.conv_transpose2d
    out = conv(
        x_nhwc.movedim(-1, 1).contiguous(),
        weight,
        stride=strides,
        output_padding=extra,
        groups=c,
    )
    left = (k - 1) // 2
    right = k - 1 - left
    working_dim = out.ndim - 1 - axis
    crop = [slice(None)] * out.ndim
    crop[working_dim] = slice(left, out.shape[working_dim] - right)
    return out[tuple(crop)].movedim(1, -1).contiguous()


def test_transposed_module_configuration():
    for kwargs in (
        {"stride": 0},
        {"stride": 5},
        {"stride": 2, "output_padding": 2},
        {"output_padding": -1},
        {"axis": 3},
    ):
        with pytest.raises(ValueError):
            DepthwiseConvTranspose1d(32, 5, **kwargs)
    with pytest.raises(ValueError):
        SeparableDepthwiseConvTranspose(32, 5, spatial_dims=1)
    module = DepthwiseConvTranspose1d(32, 5)
    assert module.taps(torch.float32).is_contiguous()
    assert module.taps(torch.float32).data_ptr() == module.weight.data_ptr()
    state = {"weight": torch.randn(32, 1, 1, 1, 5), "bias": torch.randn(32)}
    module.load_state_dict(state)
    assert module.taps(torch.float32).is_contiguous()
    torch.testing.assert_close(module.weight, state["weight"].reshape(32, 1, 5))


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["f32", "fp16", "bf16"]
)
@pytest.mark.parametrize("kernel_size", [5, 6])
@pytest.mark.parametrize("spatial_dims,axis", [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
@pytest.mark.parametrize("stride,output_padding", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("bias", [False, True])
def test_transposed_module_single(
    dtype, kernel_size, spatial_dims, axis, stride, output_padding, bias
):
    torch.manual_seed(47)
    module = DepthwiseConvTranspose1d(
        32, kernel_size, axis, stride, output_padding, bias=bias
    ).to(device=DEV, dtype=dtype)
    spatial = (3, 5) if spatial_dims == 2 else (3, 4, 5)
    memory_format = torch.channels_last if spatial_dims == 2 else torch.channels_last_3d
    inputs = (
        torch.randn(1, 32, *spatial, device=DEV, dtype=dtype)
        .contiguous(memory_format=memory_format)
        .requires_grad_()
    )
    reference_input = inputs.detach().clone().requires_grad_()
    reference_weight = module.weight.detach().clone().requires_grad_()
    reference_bias = module.bias.detach().clone().requires_grad_() if bias else None
    expected = ref_dw1d_transposed(
        reference_input.movedim(1, -1).contiguous(),
        reference_weight.reshape(32, kernel_size).t(),
        axis,
        stride,
        output_padding,
    )
    if reference_bias is not None:
        expected = expected + reference_bias
    expected = expected.movedim(-1, 1)
    actual = module(inputs)
    assert actual.is_contiguous(memory_format=memory_format)
    tolerance = (
        0.05 if dtype == torch.bfloat16 else 0.01 if dtype == torch.float16 else 1e-4
    )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    gradient = torch.randn_like(actual) * 0.01
    actual.backward(gradient)
    expected.backward(gradient)
    pairs = [(inputs, reference_input), (module.weight, reference_weight)]
    if bias:
        pairs.append((module.bias, reference_bias))
    for left, right in pairs:
        torch.testing.assert_close(
            left.grad, right.grad, atol=tolerance, rtol=tolerance
        )


@pytest.mark.parametrize("spatial_dims", [2, 3])
@pytest.mark.parametrize("output_padding", [0, 1])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_transposed_module_separable_fp16(
    spatial_dims, output_padding, bias, use_checkpoint
):
    torch.manual_seed(53)
    module = SeparableDepthwiseConvTranspose(
        32,
        5,
        stride=2,
        output_padding=output_padding,
        checkpoint=use_checkpoint,
        spatial_dims=spatial_dims,
        bias=bias,
    ).cuda()
    assert module.conv_w.bias is None
    assert (module.conv_h.bias is not None) == (bias and spatial_dims == 2)
    spatial = (3, 5) if spatial_dims == 2 else (3, 4, 5)
    memory_format = torch.channels_last if spatial_dims == 2 else torch.channels_last_3d
    inputs = (
        torch.randn(1, 32, *spatial, device=DEV)
        .contiguous(memory_format=memory_format)
        .requires_grad_()
    )
    reference_input = inputs.detach().clone().requires_grad_()
    layers = [module.conv_w, module.conv_h] + (
        [module.conv_d] if spatial_dims == 3 else []
    )
    weights = [layer.weight.detach().clone().requires_grad_() for layer in layers]
    final_bias = layers[-1].bias.detach().clone().requires_grad_() if bias else None
    with torch.autocast("cuda", dtype=torch.float16):
        actual = module(inputs)
        expected = reference_input.movedim(1, -1).contiguous().to(torch.float16)
        for axis, weight in enumerate(weights):
            expected = ref_dw1d_transposed(
                expected,
                weight.reshape(32, 5).t().to(torch.float16),
                axis,
                2,
                output_padding,
            )
        if final_bias is not None:
            expected = expected + final_bias.to(torch.float16)
        expected = expected.movedim(-1, 1)
    assert actual.shape == (
        1,
        32,
        *[(size - 1) * 2 + 1 + output_padding for size in spatial],
    )
    assert actual.is_contiguous(memory_format=memory_format)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
    gradient = torch.randn_like(actual) * 0.01
    actual.backward(gradient)
    expected.backward(gradient)
    for left, right in [
        (inputs, reference_input),
        *zip([layer.weight for layer in layers], weights),
    ]:
        torch.testing.assert_close(left.grad, right.grad, atol=0.01, rtol=0.02)
    if bias:
        torch.testing.assert_close(
            layers[-1].bias.grad, final_bias.grad, atol=0.01, rtol=0.02
        )
    restored = SeparableDepthwiseConvTranspose(
        32,
        5,
        stride=2,
        output_padding=output_padding,
        spatial_dims=spatial_dims,
        bias=bias,
    ).cuda()
    restored.load_state_dict(module.state_dict())
    with torch.autocast("cuda", dtype=torch.float16):
        torch.testing.assert_close(
            restored(inputs.detach()), actual.detach(), atol=0, rtol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["f32", "fp16"])
@pytest.mark.parametrize("kernel_size", [5, 6])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("output_padding", [0, 1])
def test_transposed_module_antialias(dtype, kernel_size, axis, output_padding):
    torch.manual_seed(59)
    module = DepthwiseConvTranspose1d(
        32, kernel_size, axis, 2, output_padding, antialias=3
    ).to(device=DEV, dtype=dtype)
    inputs = (
        torch.randn(1, 32, 3, 4, 5, device=DEV, dtype=dtype)
        .contiguous(memory_format=torch.channels_last_3d)
        .requires_grad_()
    )
    reference_input = inputs.detach().clone().requires_grad_()
    reference_weight = module.weight.detach().clone().requires_grad_()
    blurred = blur_weight_reference(reference_weight.reshape(32, kernel_size).t(), 3)
    expected = (
        ref_dw1d_transposed(
            reference_input.movedim(1, -1).contiguous(),
            blurred,
            axis,
            2,
            output_padding,
        )
        + module.bias.detach()
    ).movedim(-1, 1)
    actual = module(inputs)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    tolerance = 0.01 if dtype == torch.float16 else 1e-4
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    gradient = torch.randn_like(actual) * 0.01
    actual.backward(gradient)
    expected.backward(gradient)
    for left, right in [(inputs, reference_input), (module.weight, reference_weight)]:
        torch.testing.assert_close(
            left.grad, right.grad, atol=tolerance, rtol=tolerance
        )


def test_transposed_antialias_phase_balance():
    # A constant input must upsample to a constant interior for any learned taps.
    torch.manual_seed(61)
    module = SeparableDepthwiseConvTranspose(
        32, 5, stride=2, antialias=3, bias=False
    ).to(DEV)
    plain = SeparableDepthwiseConvTranspose(32, 5, stride=2, bias=False).to(DEV)
    inputs = torch.ones(1, 32, 8, 8, 8, device=DEV).contiguous(
        memory_format=torch.channels_last_3d
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        interior = module(inputs)[:, :, 3:-3, 3:-3, 3:-3].float()
        plain_interior = plain(inputs)[:, :, 3:-3, 3:-3, 3:-3].float()
    spread = interior.amax(dim=(2, 3, 4)) - interior.amin(dim=(2, 3, 4))
    assert spread.abs().max() < 5e-3 * interior.abs().max()
    assert (
        plain_interior.amax(dim=(2, 3, 4)) - plain_interior.amin(dim=(2, 3, 4))
    ).min() > 1e-3


def rand_nhwc(n, h, w, c, dtype=torch.float32):
    return torch.randn(n, h, w, c, device=DEV, dtype=dtype)


def blur_weight_reference(w, antialias):
    if antialias in (0, False):
        return w
    k = int(antialias)
    if k % 2 == 0:
        raise ValueError("antialias kernel size must be odd")
    coeffs = torch.tensor(
        [math.comb(k - 1, i) for i in range(k)],
        device=w.device,
        dtype=w.dtype,
    )
    coeffs = coeffs / coeffs.sum()
    filt = coeffs.view(1, 1, -1).repeat(w.shape[1], 1, 1)
    # full conv: effective support is K + Kb - 1, matching the module's convention
    out = F.conv1d(w.t().unsqueeze(0), filt, groups=w.shape[1], padding=k - 1)
    return out.squeeze(0).t().contiguous()


SHAPES = [(2, 64, 64), (2, 64, 32), (2, 32, 64), (2, 128, 7), (2, 7, 128), (2, 40, 72)]
EVEN_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def check_even_result(got, expected, tensors, references):
    tolerance = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 5e-2}[
        got.dtype
    ]
    torch.testing.assert_close(got.float(), expected, rtol=tolerance, atol=tolerance)
    grad = torch.randn_like(got)
    got.backward(grad)
    expected.backward(grad.float())
    for tensor, reference in zip(tensors, references):
        torch.testing.assert_close(
            tensor.grad.float(),
            reference.grad,
            rtol=max(1e-3, tolerance),
            atol=max(1e-3, tolerance),
        )


def activation_reference(value, dtype, activation):
    value = value.to(dtype)
    if activation == "relu":
        value = F.relu(value)
    elif activation == "silu":
        value = F.silu(value)
    return value.float()


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("activation", [None, "relu", "silu"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
@pytest.mark.parametrize(
    "kind,spatial,axis",
    [
        ("single", (3, 7), 0),
        ("single", (2, 3, 7), 2),
        ("causal", (7,), 0),
        ("fused", (3, 7), 0),
        ("fused", (2, 3, 7), 0),
    ],
)
def test_bias_forward_backward(
    dtype, activation, channels, kind, spatial, axis, stride
):
    if kind == "causal" and stride != 1:
        pytest.skip("causal convolution uses stride 1")
    torch.manual_seed(17)
    batch = 17 if kind == "fused" else 1
    x = (
        torch.randn(batch, *spatial, channels, device=DEV, dtype=dtype) * 0.25
    ).requires_grad_()
    weight = (torch.randn(4, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    bias = torch.randn(channels, device=DEV, dtype=dtype, requires_grad=True)
    tensors = [x, weight, bias]
    references = [tensor.detach().float().requires_grad_() for tensor in tensors]
    ref_x, ref_weight, ref_bias = references
    if kind == "causal":
        got = dw_1d_causal(x, weight, activation=activation, bias=bias)
        expected = ref_dw1d_causal(ref_x, ref_weight, ref_bias)
    elif kind == "fused":
        weight_h = torch.randn_like(weight, requires_grad=True)
        bias_h = torch.randn_like(bias, requires_grad=True)
        ref_h = weight_h.detach().float().requires_grad_()
        ref_bias_h = bias_h.detach().float().requires_grad_()
        tensors.extend([weight_h, bias_h])
        references.extend([ref_h, ref_bias_h])
        stride_h = 1 if stride in (2, 4) else stride
        got = dw_1d_fused(
            x,
            weight,
            weight_h,
            stride,
            stride_h,
            activation=activation,
            bias_w=bias,
            bias_h=bias_h,
        )
        mid = ref_dw1d(ref_x, ref_weight, 0, stride, ref_bias).to(dtype).float()
        expected = ref_dw1d(mid, ref_h, 1, stride_h, ref_bias_h)
    else:
        got = dw_1d(x, weight, axis, stride, activation=activation, bias=bias)
        expected = ref_dw1d(ref_x, ref_weight, axis, stride, ref_bias)
    check_even_result(
        got, activation_reference(expected, dtype, activation), tensors, references
    )


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("mask", [0, 1, 2, 3])
@pytest.mark.parametrize("compiled", [False, True])
def test_bias_fused_optional_axes(dtype, mask, compiled):
    torch.manual_seed(19)
    x = torch.randn(17, 3, 7, 3, device=DEV, dtype=dtype, requires_grad=True)
    weight_w = torch.randn(4, 3, device=DEV, dtype=dtype, requires_grad=True)
    weight_h = torch.randn_like(weight_w, requires_grad=True)
    bias_w = (
        torch.randn(3, device=DEV, dtype=dtype, requires_grad=True)
        if mask & 1
        else None
    )
    bias_h = (
        torch.randn(3, device=DEV, dtype=dtype, requires_grad=True)
        if mask & 2
        else None
    )
    tensors = [
        tensor
        for tensor in (x, weight_w, weight_h, bias_w, bias_h)
        if tensor is not None
    ]
    cloned = [tensor.detach().clone().requires_grad_() for tensor in tensors]
    ref_x, ref_w, ref_h = cloned[:3]
    ref_bw = cloned[3] if mask & 1 else None
    ref_bh = cloned[-1] if mask & 2 else None
    if compiled:
        torch.compiler.reset()
    operation = (
        torch.compile(dw_1d_fused, backend="aot_eager", fullgraph=True)
        if compiled
        else dw_1d_fused
    )
    got = operation(
        x, weight_w, weight_h, activation="silu", bias_w=bias_w, bias_h=bias_h
    )
    expected = dw_1d(
        dw_1d(ref_x, ref_w, bias=ref_bw), ref_h, axis=1, activation="silu", bias=ref_bh
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    gradient = torch.randn_like(got)
    actual_gradients = torch.autograd.grad(got, tensors, gradient)
    expected_gradients = torch.autograd.grad(expected, cloned, gradient)
    tolerance = 1e-4 if dtype == torch.float32 else 3e-2
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
def test_bias_frozen_w_recomputation(dtype):
    x = torch.zeros(1, 3, 7, 3, device=DEV, dtype=dtype)
    weight_w = torch.randn(4, 3, device=DEV, dtype=dtype)
    weight_h = torch.randn_like(weight_w, requires_grad=True)
    bias_w = torch.tensor([1.0, -2.0, 3.0], device=DEV, dtype=dtype)
    got = dw_1d_fused(x, weight_w, weight_h, bias_w=bias_w)
    ref_h = weight_h.detach().float().requires_grad_()
    mid = ref_dw1d(x.float(), weight_w.float(), 0, 1, bias_w.float()).to(dtype).float()
    expected = ref_dw1d(mid, ref_h, 1, 1)
    check_even_result(got, expected, [weight_h], [ref_h])
    assert bias_w.grad is None


@pytest.mark.parametrize("activation", [None, "relu", "silu"])
def test_bias_only_compile(activation):
    x = torch.zeros(1, 3, 7, 3, device=DEV)
    weight = torch.randn(4, 3, device=DEV)
    bias = torch.tensor([-1.0, 0.5, 2.0], device=DEV, requires_grad=True)
    function = lambda input, taps, offset: dw_1d(
        input, taps, activation=activation, bias=offset
    )
    expected = function(x, weight, bias)
    expected_gradient = torch.autograd.grad(expected.sum(), bias)[0]
    compiled = torch.compile(function, backend="aot_eager", fullgraph=True)
    got = compiled(x, weight, bias)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), bias)[0], expected_gradient
    )


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
def test_bias_module_autocast_antialias(dtype):
    module = DepthwiseConv1d(3, 2, antialias=3, activation="silu").to(DEV)
    assert module.bias is not None and module.bias.shape == (3,)
    assert DepthwiseConv1d(3, 4, bias=False).bias is None
    x = torch.randn(1, 3, 3, 7, device=DEV).contiguous(
        memory_format=torch.channels_last
    )
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        got = module(x)
    assert got.is_contiguous(memory_format=torch.channels_last)
    expected = dw_1d(
        x.movedim(1, -1).to(dtype),
        module.taps(dtype),
        activation="silu",
        bias=module.bias.to(dtype),
    ).movedim(-1, 1)
    torch.testing.assert_close(got, expected)
    gradients = torch.autograd.grad(got.sum(), tuple(module.parameters()))
    assert all(gradient.dtype == torch.float32 for gradient in gradients)


@pytest.mark.parametrize("case", ["shape", "channels", "dtype", "device"])
def test_bias_invalid_input(case):
    x = torch.zeros(1, 3, 7, 3, device=DEV)
    weight = torch.randn(4, 3, device=DEV)
    biases = {
        "shape": torch.zeros(1, 3, device=DEV),
        "channels": torch.zeros(4, device=DEV),
        "dtype": torch.zeros(3, device=DEV, dtype=torch.float16),
        "device": torch.zeros(3),
    }
    with pytest.raises(RuntimeError, match="bias"):
        dw_1d(x, weight, bias=biases[case])


def test_bias_noncontiguous_view():
    x = torch.zeros(1, 3, 7, 3, device=DEV)
    weight = torch.randn(4, 3, device=DEV)
    storage = torch.randn(6, device=DEV, requires_grad=True)
    bias = storage[::2]
    assert not bias.is_contiguous()
    output = dw_1d(x, weight, bias=bias)
    torch.testing.assert_close(output, bias.expand_as(output))
    output.sum().backward()
    expected = torch.tensor([21.0, 0.0, 21.0, 0.0, 21.0, 0.0], device=DEV)
    torch.testing.assert_close(storage.grad, expected)


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "activation", [None, "relu", "silu"], ids=["none", "relu", "silu"]
)
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize(
    "kind,spatial,axis",
    [
        ("single", (1, 7), 0),
        ("single", (3, 7), 1),
        ("single", (2, 3, 7), 2),
        ("causal", (7,), 0),
        ("fused", (3, 7), 0),
        ("fused", (2, 3, 7), 0),
    ],
)
def test_activation_forward_backward(dtype, activation, channels, kind, spatial, axis):
    torch.manual_seed(42)
    batch = 17 if kind == "fused" and len(spatial) == 3 else 1
    x = (
        torch.randn(batch, *spatial, channels, device=DEV, dtype=dtype) * 0.25
    ).requires_grad_()
    weight = (torch.randn(4, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    ref_x = x.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    tensors, references = [x, weight], [ref_x, ref_weight]
    if kind == "causal":
        got = dw_1d_causal(x, weight, activation=activation)
        expected = ref_dw1d_causal(ref_x, ref_weight)
    elif kind == "fused":
        weight_h = torch.randn_like(weight, requires_grad=True)
        ref_h = weight_h.detach().float().requires_grad_()
        tensors.append(weight_h)
        references.append(ref_h)
        got = dw_1d_fused(x, weight, weight_h, activation=activation)
        mid = ref_dw1d(ref_x, ref_weight, 0, 1).to(dtype).float()
        expected = ref_dw1d(mid, ref_h, 1, 1)
    else:
        got = dw_1d(x, weight, axis, activation=activation)
        expected = ref_dw1d(ref_x, ref_weight, axis, 1)
    check_even_result(
        got, activation_reference(expected, dtype, activation), tensors, references
    )


@pytest.mark.parametrize("activation", [0, 1, 2])
def test_activation_saved_state(activation):
    x = torch.randn(1, 3, 7, 3, device=DEV, requires_grad=True)
    weight = torch.randn(4, 3, device=DEV, requires_grad=True)
    output, state = torch.ops.flash_depthwise.dw_1d(x, weight, 0, 1, activation, True)
    assert (state is None) == (activation == 0)
    if state is not None:
        assert not state.requires_grad
        torch.testing.assert_close(state, ref_dw1d(x.detach(), weight.detach(), 0, 1))
    output.sum().backward()
    with torch.no_grad():
        _, state = torch.ops.flash_depthwise.dw_1d(x, weight, 0, 1, activation, False)
        assert state is None


@pytest.mark.parametrize("activation", ["relu", "silu"])
def test_activation_compile(activation):
    x = torch.randn(1, 3, 7, 3, device=DEV, requires_grad=True)
    weight = torch.randn(4, 3, device=DEV, requires_grad=True)
    function = lambda input, taps: dw_1d(input, taps, activation=activation)
    expected = function(x, weight)
    expected_grad = torch.autograd.grad(expected.sum(), (x, weight))
    compiled = torch.compile(function, backend="aot_eager", fullgraph=True)
    got = compiled(x, weight)
    gradients = torch.autograd.grad(got.sum(), (x, weight))
    torch.testing.assert_close(got, expected)
    for got_grad, expected_grad in zip(gradients, expected_grad):
        torch.testing.assert_close(got_grad, expected_grad)


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("spatial_dims", [2, 3])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_activation_separable_module(dtype, spatial_dims, checkpoint):
    normal = SeparableDepthwiseConv(
        3, 4, activation="silu", checkpoint=checkpoint, spatial_dims=spatial_dims
    ).to(device=DEV, dtype=dtype)
    fused = SeparableDepthwiseConv(
        3,
        4,
        fused=True,
        activation="silu",
        checkpoint=checkpoint,
        spatial_dims=spatial_dims,
    ).to(device=DEV, dtype=dtype)
    fused.load_state_dict(normal.state_dict())
    spatial = (3, 7) if spatial_dims == 2 else (2, 3, 7)
    volume = torch.randn(1, 3, *spatial, device=DEV, dtype=dtype, requires_grad=True)
    expected = normal(volume)
    got = fused(volume)
    torch.testing.assert_close(got, expected)
    expected_grad = torch.autograd.grad(expected.sum(), (volume, *normal.parameters()))
    got_grad = torch.autograd.grad(got.sum(), (volume, *fused.parameters()))
    for actual, reference in zip(got_grad, expected_grad):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("k", [2, 3, 4], ids=["k2", "k3", "k4"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("spatial,axis", [((1, 7), 0), ((3, 7), 1), ((5, 3, 7), 2)])
def test_even_k_probe_forward_backward(k, channels, dtype, spatial, axis):
    x = torch.randn(1, *spatial, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    got = dw_1d(x, weight, axis, 1)
    expected = ref_dw1d(ref_x, ref_weight, axis, 1)
    check_even_result(got, expected, [x, weight], [ref_x, ref_weight])


@pytest.mark.parametrize("k", [2, 3, 4], ids=["k2", "k3", "k4"])
@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("length", [1, 7])
def test_even_k_probe_causal(k, dtype, channels, length):
    x = torch.randn(1, length, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    check_even_result(
        dw_1d_causal(x, weight),
        ref_dw1d_causal(ref_x, ref_weight),
        [x, weight],
        [ref_x, ref_weight],
    )


@pytest.mark.parametrize("k", [2, 3, 4], ids=["k2", "k3", "k4"])
@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("use_3d", [False, True])
def test_even_k_probe_transposed(k, dtype, channels, use_3d):
    spatial = (3, 5, 7) if use_3d else (3, 7)
    axis = 2 if use_3d else 0
    x = torch.randn(1, *spatial, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    got = dw_1d_transposed(x, weight, axis, 1, 0)
    expected = ref_dw1d_transposed(ref_x, ref_weight, axis, 1)
    check_even_result(got, expected, [x, weight], [ref_x, ref_weight])


@pytest.mark.parametrize("k", [2, 3, 4], ids=["k2", "k3", "k4"])
@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("use_3d", [False, True])
def test_even_k_probe_fused(k, dtype, channels, use_3d):
    spatial = (3, 5, 7) if use_3d else (5, 7)
    x = torch.randn(3, *spatial, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight_w = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight_h = torch.randn_like(weight_w, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    ref_w = weight_w.detach().float().requires_grad_()
    ref_h = weight_h.detach().float().requires_grad_()
    got = dw_1d_fused(x, weight_w, weight_h, 1, 1)
    mid = ref_dw1d(ref_x, ref_w, 0, 1)
    expected = ref_dw1d(mid.to(dtype).float(), ref_h, 1, 1)
    check_even_result(got, expected, [x, weight_w, weight_h], [ref_x, ref_w, ref_h])


def test_even_k_probe_alignment():
    x = torch.zeros(1, 1, 5, 3, device=DEV)
    x[:, :, 2, :] = 1
    weight = torch.arange(1, 5, device=DEV, dtype=x.dtype)[:, None].expand(4, 3)
    got = dw_1d(x, weight)
    expected = torch.tensor([4, 3, 2, 1, 0], device=DEV, dtype=x.dtype)
    torch.testing.assert_close(got, expected[None, None, :, None].expand_as(got))
    same = F.conv2d(
        x.movedim(-1, 1), weight.t().reshape(3, 1, 1, 4), padding="same", groups=3
    ).movedim(1, -1)
    torch.testing.assert_close(ref_dw1d(x, weight, 0, 1), same)


@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
def test_even_k_probe_module(dtype):
    x = torch.randn(1, 3, 3, 7, device=DEV, dtype=dtype).contiguous(
        memory_format=torch.channels_last
    )
    module = DepthwiseConv1d(3, 2, antialias=3, bias=False).to(device=DEV, dtype=dtype)
    torch.testing.assert_close(
        module(x), dw_1d(x.movedim(1, -1), module.taps(dtype)).movedim(-1, 1)
    )


@pytest.mark.parametrize("k", [2, 4], ids=["k2", "k4"])
@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("stride", [2, 3, 4], ids=["s2", "s3", "s4"])
@pytest.mark.parametrize("spatial,axis", [((3, 7), 0), ((3, 7), 1), ((3, 5, 7), 2)])
def test_even_k_strided(k, dtype, channels, stride, spatial, axis):
    x = torch.randn(1, *spatial, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    ref_weight = weight.detach().float().requires_grad_()
    got = dw_1d(x, weight, axis, stride)
    expected = ref_dw1d(ref_x, ref_weight, axis, stride)
    check_even_result(got, expected, [x, weight], [ref_x, ref_weight])
    for output_padding in range(stride):
        small = torch.randn_like(got, requires_grad=True)
        taps = weight.detach().clone().requires_grad_()
        ref_small = small.detach().float().requires_grad_()
        ref_taps = taps.detach().float().requires_grad_()
        up = dw_1d_transposed(small, taps, axis, stride, output_padding)
        ref_up = ref_dw1d_transposed(ref_small, ref_taps, axis, stride, output_padding)
        check_even_result(up, ref_up, [small, taps], [ref_small, ref_taps])
        if dtype == torch.float32 and up.shape == x.shape:
            torch.testing.assert_close(
                (got.detach() * small.detach()).sum(),
                (x.detach() * up.detach()).sum(),
                rtol=1e-4,
                atol=1e-3,
            )


@pytest.mark.parametrize("k", [2, 4], ids=["k2", "k4"])
@pytest.mark.parametrize("dtype", EVEN_DTYPES, ids=["f32", "fp16", "bf16"])
@pytest.mark.parametrize("channels", [3, 32], ids=["c3", "c32"])
@pytest.mark.parametrize("stride", [2, 3, 4], ids=["s2", "s3", "s4"])
@pytest.mark.parametrize("use_3d", [False, True])
def test_even_k_strided_fused(k, dtype, channels, stride, use_3d):
    spatial = (3, 5, 7) if use_3d else (5, 7)
    x = torch.randn(3, *spatial, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight_w = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    weight_h = torch.randn_like(weight_w, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    ref_w = weight_w.detach().float().requires_grad_()
    ref_h = weight_h.detach().float().requires_grad_()
    got = dw_1d_fused(x, weight_w, weight_h, stride, stride)
    mid = ref_dw1d(ref_x, ref_w, 0, stride)
    expected = ref_dw1d(mid.to(dtype).float(), ref_h, 1, stride)
    check_even_result(got, expected, [x, weight_w, weight_h], [ref_x, ref_w, ref_h])


@pytest.mark.parametrize("k", [3, 9, 63, 127], ids=["k3", "k9", "k63", "k127"])
@pytest.mark.parametrize("channels", [3, 32, 64])
@pytest.mark.parametrize("length", [1, 7, 63, 127, 128, 129, 257])
def test_causal_forward(length, channels, k):
    x = torch.randn(2, length, channels, device=DEV)
    w = torch.randn(k, channels, device=DEV)
    got = dw_1d_causal(x, w)
    expected = ref_dw1d_causal(x, w)
    assert got.shape == x.shape
    assert torch.allclose(got, expected, rtol=1e-4, atol=1e-4), (
        (got - expected).abs().max()
    )


def test_causal_large_channels():
    x = torch.randn(1, 129, 256, device=DEV)
    w = torch.randn(127, 256, device=DEV)
    assert torch.allclose(
        dw_1d_causal(x, w), ref_dw1d_causal(x, w), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("k", [3, 9, 63, 127], ids=["k3", "k9", "k63", "k127"])
@pytest.mark.parametrize("channels", [3, 32, 64])
@pytest.mark.parametrize("length", [1, 7, 129])
def test_causal_backward(length, channels, k):
    x = torch.randn(2, length, channels, device=DEV, requires_grad=True)
    w = torch.randn(k, channels, device=DEV, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    grad = torch.randn_like(x)

    dw_1d_causal(x, w).backward(grad)
    ref_dw1d_causal(x_ref, w_ref).backward(grad)
    assert torch.allclose(x.grad, x_ref.grad, rtol=1e-4, atol=1e-4), (
        (x.grad - x_ref.grad).abs().max()
    )
    assert torch.allclose(w.grad, w_ref.grad, rtol=1e-3, atol=1e-3), (
        (w.grad - w_ref.grad).abs().max()
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("k", [3, 9, 63, 127], ids=["k3", "k9", "k63", "k127"])
@pytest.mark.parametrize("channels", [3, 32, 64])
@pytest.mark.parametrize("length", [1, 7, 129])
def test_causal_16bit(length, channels, k, dtype):
    x = torch.randn(
        1 if length == 1 else 2,
        length,
        channels,
        device=DEV,
        dtype=dtype,
        requires_grad=True,
    )
    w = torch.randn(k, channels, device=DEV, dtype=dtype, requires_grad=True)
    x_ref = x.detach().float().requires_grad_()
    w_ref = w.detach().float().requires_grad_()
    grad = torch.randn_like(x)

    got = dw_1d_causal(x, w)
    expected = ref_dw1d_causal(x_ref, w_ref)
    assert got.shape == x.shape and got.dtype == dtype
    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    assert (got.float() - expected).abs().max() / expected.abs().max().clamp_min(
        1
    ) < tolerance

    got.backward(grad)
    expected.backward(grad.float())
    x_grad, ref_x_grad = x.grad, x_ref.grad
    w_grad, ref_w_grad = w.grad, w_ref.grad
    assert x_grad is not None and ref_x_grad is not None
    assert w_grad is not None and ref_w_grad is not None
    assert (x_grad.float() - ref_x_grad).abs().max() / ref_x_grad.abs().max().clamp_min(
        1
    ) < tolerance
    assert (w_grad.float() - ref_w_grad).abs().max() / ref_w_grad.abs().max().clamp_min(
        1
    ) < tolerance


def test_causal_no_future_leak():
    x = torch.randn(2, 129, 64, device=DEV)
    w = torch.randn(9, 64, device=DEV)
    modified = x.clone()
    modified[:, 65:] += 10
    assert torch.equal(dw_1d_causal(x, w)[:, :65], dw_1d_causal(modified, w)[:, :65])


def test_causal_invalid_input():
    x = torch.randn(2, 7, 32, device=DEV)
    with pytest.raises(ValueError, match="shape"):
        dw_1d_causal(x.unsqueeze(1), torch.randn(9, 32, device=DEV))
    with pytest.raises(RuntimeError, match="C must be 3 or an even integer"):
        dw_1d_causal(x[..., :5], torch.randn(9, 5, device=DEV))
    with pytest.raises(RuntimeError, match="K must be"):
        dw_1d_causal(x, torch.randn(1, 32, device=DEV))


@pytest.mark.parametrize("stride", [2, 3])
def test_depthwise_antialias_matches_blur_reference(stride):
    n, h, w, c, k = 2, 32, 64, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)

    mod = DepthwiseConv1d(c, k, axis=0, stride=stride, antialias=3, bias=False).to(DEV)
    mod.weight.data.copy_(wt.t().unsqueeze(1))
    got = mod(x.movedim(-1, 1))

    exp = dw_1d(x, blur_weight_reference(wt, 3), 0, stride).movedim(-1, 1)
    assert got.shape == exp.shape
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_forward_nonsquare_strided(shape, axis, stride):
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    got = dw_1d(x, wt, axis, stride)
    exp = ref_dw1d(x, wt, axis, stride)
    assert got.shape == exp.shape, f"{got.shape} vs {exp.shape}"
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("shape", [(1, 5, 7), (2, 31, 35)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
def test_forward_c3(shape, axis, stride):
    n, h, w = shape
    x = rand_nhwc(n, h, w, 3)
    wt = torch.randn(9, 3, device=DEV)
    got = dw_1d(x, wt, axis, stride)
    exp = ref_dw1d(x, wt, axis, stride)
    assert got.shape == exp.shape
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
def test_forward_c3_depth(stride):
    x = torch.randn(1, 7, 5, 9, 3, device=DEV)
    wt = torch.randn(9, 3, device=DEV)
    got = dw_1d(x, wt, 2, stride)
    exp = (
        F.conv3d(
            x.permute(0, 4, 1, 2, 3).contiguous(),
            wt.t().reshape(3, 1, 9, 1, 1),
            stride=(stride, 1, 1),
            padding=(4, 0, 0),
            groups=3,
        )
        .permute(0, 2, 3, 4, 1)
        .contiguous()
    )
    assert got.shape == exp.shape
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


def test_forward_c32_regression():
    x = rand_nhwc(2, 31, 35, 32)
    wt = torch.randn(9, 32, device=DEV)
    got = dw_1d(x, wt, 0, 2)
    exp = ref_dw1d(x, wt, 0, 2)
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("channels", [1, 5, 7, 33])
def test_forward_rejects_unsupported_channels(channels):
    x = rand_nhwc(1, 5, 7, channels)
    wt = torch.randn(9, channels, device=DEV)
    with pytest.raises(RuntimeError, match="C must be 3 or an even integer"):
        dw_1d(x, wt)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize("channels", [2, 4, 40, 80, 300])
def test_arbitrary_even_channels_forward_backward(dtype, channels):
    torch.manual_seed(100 + channels)
    x = (torch.randn(2, 11, 13, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    w_w = (torch.randn(7, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    w_h = (torch.randn(7, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    bias = (torch.randn(channels, device=DEV, dtype=dtype) * 0.1).requires_grad_()

    xr = x.detach().float().requires_grad_()
    wwr = w_w.detach().float().requires_grad_()
    whr = w_h.detach().float().requires_grad_()
    br = bias.detach().float().requires_grad_()

    got = dw_1d_fused(x, w_w, w_h, bias_h=bias)
    exp = ref_dw1d(ref_dw1d(xr, wwr, 0, 1).to(dtype).float(), whr, 1, 1, bias=br)
    grad = torch.randn_like(got) * 0.25
    got.backward(grad)
    exp.backward(grad.float())

    tol = 1e-3 if dtype == torch.float32 else 5e-2
    assert _rel(got, exp) < tol
    assert _rel(x.grad, xr.grad) < tol
    assert _rel(w_w.grad, wwr.grad) < tol
    assert _rel(w_h.grad, whr.grad) < tol
    assert _rel(bias.grad, br.grad) < tol

    got_up = dw_1d_transposed(x.detach(), w_w.detach(), 0, 2, 1)
    exp_up = ref_dw1d_transposed(xr.detach(), wwr.detach(), 0, 2, 1)
    assert _rel(got_up, exp_up) < tol

    x_c = (torch.randn(2, 17, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    w_c = (torch.randn(5, channels, device=DEV, dtype=dtype) * 0.25).requires_grad_()
    xr_c = x_c.detach().float().requires_grad_()
    wr_c = w_c.detach().float().requires_grad_()
    yc = dw_1d_causal(x_c, w_c)
    ycr = ref_dw1d_causal(xr_c, wr_c)
    gc = torch.randn_like(yc) * 0.25
    yc.backward(gc)
    ycr.backward(gc.float())
    assert _rel(yc, ycr) < tol
    assert _rel(x_c.grad, xr_c.grad) < tol
    assert _rel(w_c.grad, wr_c.grad) < tol


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 128, 7)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2])
def test_forward_half_nonsquare(shape, axis, stride):
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c, torch.float16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.float16)
    got = dw_1d(x, wt, axis, stride).float()
    exp = ref_dw1d(x.float(), wt.float(), axis, stride)
    assert got.shape == exp.shape
    assert (got - exp).abs().max() / exp.abs().max() < 5e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
@pytest.mark.parametrize("axis", [0, 1])
def test_forward_c3_16bit(dtype, k, stride, axis):
    x = rand_nhwc(2, 21, 15, 3, dtype)
    wt = torch.randn(k, 3, device=DEV, dtype=dtype)
    got = dw_1d(x, wt, axis, stride)
    exp = ref_dw1d(x.float(), wt.float(), axis, stride)
    assert got.shape == exp.shape and got.dtype == dtype
    assert (got.float() - exp).abs().max() / exp.abs().max() < 5e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_forward_c3_16bit_depth(dtype):
    x = torch.randn(1, 7, 5, 9, 3, device=DEV, dtype=dtype)
    wt = torch.randn(63, 3, device=DEV, dtype=dtype)
    got = dw_1d(x, wt, 2, 2)
    exp = (
        F.conv3d(
            x.float().permute(0, 4, 1, 2, 3).contiguous(),
            wt.float().t().reshape(3, 1, 63, 1, 1),
            stride=(2, 1, 1),
            padding=(31, 0, 0),
            groups=3,
        )
        .permute(0, 2, 3, 4, 1)
        .contiguous()
    )
    assert got.shape == exp.shape and got.dtype == dtype
    assert (got.float() - exp).abs().max() / exp.abs().max() < 5e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_forward_c32_16bit_regression(dtype):
    x = rand_nhwc(2, 21, 15, 32, dtype)
    wt = torch.randn(63, 32, device=DEV, dtype=dtype)
    got = dw_1d(x, wt, 1, 2)
    exp = ref_dw1d(x.float(), wt.float(), 1, 2)
    assert got.shape == exp.shape and got.dtype == dtype
    assert (got.float() - exp).abs().max() / exp.abs().max() < 5e-2


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2)])
@pytest.mark.parametrize("shape", [(2, 64, 64), (2, 64, 32), (2, 40, 72)])
def test_fused_matches_chained(shape, sw, sh):
    """Fused W->H must equal composing the two standalone strided passes."""
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c)
    w_w = torch.randn(k, c, device=DEV)
    w_h = torch.randn(k, c, device=DEV)
    got = dw_1d_fused(x, w_w, w_h, sw, sh)
    mid = dw_1d(x, w_w, 0, sw)
    exp = dw_1d(mid, w_h, 1, sh)
    assert got.shape == exp.shape, f"{got.shape} vs {exp.shape}"
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 2), (2, 1)])
def test_fused_shape(sw, sh):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c)
    w_w = torch.randn(k, c, device=DEV)
    w_h = torch.randn(k, c, device=DEV)
    out = dw_1d_fused(x, w_w, w_h, sw, sh)
    assert out.shape == (n, (h - 1) // sh + 1, (w - 1) // sw + 1, c)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
def test_separable_3d_fused_matches_unfused(dtype):
    fused = SeparableDepthwiseConv(32, 5, fused=True, stride=2, spatial_dims=3).to(
        device=DEV, dtype=dtype
    )
    unfused = SeparableDepthwiseConv(32, 5, fused=False, stride=2, spatial_dims=3).to(
        device=DEV, dtype=dtype
    )
    unfused.load_state_dict(fused.state_dict())
    x = torch.randn(2, 32, 9, 13, 11, device=DEV, dtype=dtype)
    xa = x.clone().requires_grad_()
    xb = x.clone().requires_grad_()

    got = fused(xa)
    expected = unfused(xb)
    assert got.shape == expected.shape == (2, 32, 5, 7, 6)
    tolerance = 1e-3 if dtype == torch.float32 else BF16_TOL
    assert _rel(got, expected) < tolerance

    grad = torch.randn_like(got)
    got.backward(grad)
    expected.backward(grad)
    assert _rel(xa.grad, xb.grad) < tolerance
    for name, param in fused.named_parameters():
        assert _rel(param.grad, unfused.get_parameter(name).grad) < tolerance, name


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
@pytest.mark.parametrize(
    "sw,sh",
    [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (4, 3)],
    ids=["s1_s1", "s2_s1", "s1_s2", "s2_s2", "s3_s2", "s4_s3"],
)
@pytest.mark.parametrize("use_3d", [False, True], ids=["2d", "3d"])
def test_fused_c3(dtype, k, sw, sh, use_3d):
    x = torch.randn(
        (2, 3, 21, 15, 3) if use_3d else (2, 21, 15, 3), device=DEV, dtype=dtype
    )
    w_w = torch.randn(k, 3, device=DEV, dtype=dtype)
    w_h = torch.randn(k, 3, device=DEV, dtype=dtype)

    xa, wwa, wha = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    got = dw_1d_fused(xa, wwa, wha, sw, sh)
    grad = torch.randn_like(got)
    got.backward(grad)

    xb, wwb, whb = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    exp = dw_1d(dw_1d(xb, wwb, 0, sw), whb, 1, sh)
    exp.backward(grad)
    tol = 1e-3 if dtype == torch.float32 else 5e-2
    assert got.shape == exp.shape and got.dtype == dtype
    assert _rel(got, exp) < tol
    for result, expected in (
        (xa.grad, xb.grad),
        (wwa.grad, wwb.grad),
        (wha.grad, whb.grad),
    ):
        assert result is not None and expected is not None
        assert _rel(result, expected) < tol


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
def test_fused_c3_slab_tail(dtype):
    x = rand_nhwc(35, 5, 7, 3, dtype)
    w_w = torch.randn(9, 3, device=DEV, dtype=dtype)
    w_h = torch.randn(9, 3, device=DEV, dtype=dtype)

    xa, wwa, wha = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    got = dw_1d_fused(xa, wwa, wha, 2, 2)
    grad = torch.randn_like(got)
    got.backward(grad)
    xb, wwb, whb = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    exp = dw_1d(dw_1d(xb, wwb, 0, 2), whb, 1, 2)
    exp.backward(grad)

    tol = 1e-3 if dtype == torch.float32 else 5e-2
    assert _rel(got, exp) < tol
    for result, expected in (
        (xa.grad, xb.grad),
        (wwa.grad, wwb.grad),
        (wha.grad, whb.grad),
    ):
        assert result is not None and expected is not None
        assert _rel(result, expected) < tol


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize("channels", [1, 5, 7, 33])
def test_unsupported_odd_channels(dtype, channels):
    x = rand_nhwc(1, 5, 7, channels, dtype)
    wt = torch.randn(9, channels, device=DEV, dtype=dtype)
    with pytest.raises(RuntimeError, match="C must be 3 or an even integer"):
        dw_1d(x, wt, 0, 2)
    with pytest.raises(RuntimeError, match="C must be 3 or an even integer"):
        dw_1d_fused(x, wt, wt, 2, 2)


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 40, 72)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2])
def test_backward_nonsquare(shape, axis, stride):
    """dX and dW against autograd through the torch reference."""
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)

    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    dw_1d(xa, wa, axis, stride).sum().backward()

    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    ref_dw1d(xb, wb, axis, stride).sum().backward()

    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3), (
        (xa.grad - xb.grad).abs().max()
    )
    # dW is an atomic reduction -> compare with a looser relative tolerance.
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
@pytest.mark.parametrize("axis", [0, 1])
def test_backward_c3(k, stride, axis):
    x = rand_nhwc(2, 21, 15, 3)
    wt = torch.randn(k, 3, device=DEV)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out = dw_1d(xa, wa, axis, stride)
    grad = torch.randn_like(out)
    out.backward(grad)

    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    ref_dw1d(xb, wb, axis, stride).backward(grad)
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3)
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
def test_backward_c3_depth(k):
    x = torch.randn(1, 7, 5, 9, 3, device=DEV)
    wt = torch.randn(k, 3, device=DEV)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out = dw_1d(xa, wa, 2, 2)
    grad = torch.randn_like(out)
    out.backward(grad)

    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    ref = (
        F.conv3d(
            xb.permute(0, 4, 1, 2, 3).contiguous(),
            wb.t().reshape(3, 1, k, 1, 1),
            stride=(2, 1, 1),
            padding=(k // 2, 0, 0),
            groups=3,
        )
        .permute(0, 2, 3, 4, 1)
        .contiguous()
    )
    ref.backward(grad)
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3)
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


def test_backward_transposed_c32_regression():
    x = rand_nhwc(2, 21, 15, 32)
    wt = torch.randn(9, 32, device=DEV)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    dw_1d(xa, wa, 1, 2).sum().backward()
    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    ref_dw1d(xb, wb, 1, 2).sum().backward()
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3)
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3

    got = dw_1d_transposed(x, wt, 0, 2, 1)
    with torch.backends.cudnn.flags(enabled=False):
        exp = ref_dw1d_transposed(x, wt, 0, 2, 1)
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 2), (2, 1)])
def test_fused_backward_matches_chained(sw, sh):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c)
    w_w = torch.randn(k, c, device=DEV)
    w_h = torch.randn(k, c, device=DEV)

    xa, wwa, wha = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    dw_1d_fused(xa, wwa, wha, sw, sh).sum().backward()

    xb, wwb, whb = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    dw_1d(dw_1d(xb, wwb, 0, sw), whb, 1, sh).sum().backward()

    for got, exp, name in (
        (xa.grad, xb.grad, "dx"),
        (wwa.grad, wwb.grad, "dw_w"),
        (wha.grad, whb.grad, "dw_h"),
    ):
        assert (got - exp).abs().max() / exp.abs().max() < 1e-3, name


def test_3d_noncubic():
    n, z, h, w, c, k = 2, 16, 32, 8, 64, 9
    x = torch.randn(n, z, h, w, c, device=DEV)
    wt = torch.randn(k, c, device=DEV)
    for axis, dim in ((0, 3), (1, 2), (2, 1)):
        for stride in (1, 2):
            out = dw_1d(x, wt, axis, stride)
            expect = list(x.shape)
            expect[dim] = (expect[dim] - 1) // stride + 1
            assert list(out.shape) == expect, (axis, stride, out.shape, expect)


def test_composed_strided_stack_shape():
    """The whole point: chain strided passes on every axis and keep shrinking."""
    n, h, w, c, k = 2, 64, 64, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    y = dw_1d(x, wt, 0, 2)  # W: 64 -> 32   (tensor is now non-square)
    assert y.shape == (n, 64, 32, c)
    y = dw_1d(y, wt, 1, 2)  # H: 64 -> 32
    assert y.shape == (n, 32, 32, c)


# ---- transposed / upsampling op ------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_transposed_matches_conv_transpose(shape, axis, stride):
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    for output_padding in range(stride):
        got = dw_1d_transposed(x, wt, axis, stride, output_padding)
        exp = ref_dw1d_transposed(x, wt, axis, stride, output_padding)
        assert got.shape == exp.shape, f"{got.shape} vs {exp.shape}"
        assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (
            output_padding,
            (got - exp).abs().max(),
        )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3, 4])
def test_transposed_shape(axis, stride):
    n, h, w, c, k = 2, 40, 72, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    working_dim = 2 - axis
    for output_padding in range(stride):
        out = dw_1d_transposed(x, wt, axis, stride, output_padding)
        expect = list(x.shape)
        expect[working_dim] = (expect[working_dim] - 1) * stride + 1 + output_padding
        assert list(out.shape) == expect


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2])
def test_transposed_half(axis, stride):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c, torch.float16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.float16)
    got = dw_1d_transposed(x, wt, axis, stride).float()
    exp = ref_dw1d_transposed(x.float(), wt.float(), axis, stride)
    assert got.shape == exp.shape
    assert (got - exp).abs().max() / exp.abs().max() < 5e-2


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 40, 72)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_transposed_backward(shape, axis, stride):
    """grad_x (plain forward conv) and grad_w against autograd through the reference."""
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    output_padding = stride - 1

    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out_a = dw_1d_transposed(xa, wa, axis, stride, output_padding)
    # A random upstream grad, not ones: a constant grad hides sign/offset errors in dW.
    g = torch.randn_like(out_a)
    (out_a * g).sum().backward()

    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out_b = ref_dw1d_transposed(xb, wb, axis, stride, output_padding)
    (out_b * g).sum().backward()

    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3), (
        (xa.grad - xb.grad).abs().max()
    )
    # dW is a cross-block atomic reduction -> non-deterministic, compare relatively.
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
@pytest.mark.parametrize("axis", [0, 1])
def test_transposed_c3(k, stride, axis):
    x = rand_nhwc(2, 11, 13, 3)
    wt = torch.randn(k, 3, device=DEV)
    for output_padding in range(stride):
        xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
        got = dw_1d_transposed(xa, wa, axis, stride, output_padding)
        grad = torch.randn_like(got)
        got.backward(grad)

        xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
        with torch.backends.cudnn.flags(enabled=False):
            exp = ref_dw1d_transposed(xb, wb, axis, stride, output_padding)
            exp.backward(grad)
        assert xa.grad is not None and xb.grad is not None
        assert wa.grad is not None and wb.grad is not None
        assert got.shape == exp.shape
        assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4)
        assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3)
        assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
def test_transposed_c3_depth(k):
    x = torch.randn(1, 5, 7, 9, 3, device=DEV)
    wt = torch.randn(k, 3, device=DEV)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    got = dw_1d_transposed(xa, wa, 2, 2, 1)
    grad = torch.randn_like(got)
    got.backward(grad)

    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    with torch.backends.cudnn.flags(enabled=False):
        exp = (
            F.conv_transpose3d(
                xb.permute(0, 4, 1, 2, 3).contiguous(),
                wb.t().reshape(3, 1, k, 1, 1),
                stride=(2, 1, 1),
                padding=(k // 2, 0, 0),
                output_padding=(1, 0, 0),
                groups=3,
            )
            .permute(0, 2, 3, 4, 1)
            .contiguous()
        )
        exp.backward(grad)
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert got.shape == exp.shape
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4)
    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3)
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


@pytest.mark.parametrize("stride", [2, 3, 4])
@pytest.mark.parametrize("axis", [0, 1])
def test_transposed_inverts_strided_forward_shape(stride, axis):
    """A strided pass then a transposed pass restores the original extent.

    (D-1)//s+1 is not injective, so recovering D needs the right output_padding; every
    value in [0, stride) is reachable and exactly one restores D.
    """
    n, h, w, c, k = 2, 40, 72, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    working_dim = 2 - axis
    d = x.shape[working_dim]

    down = dw_1d(x, wt, axis, stride)
    d_small = down.shape[working_dim]
    output_padding = d - ((d_small - 1) * stride + 1)
    assert 0 <= output_padding < stride

    up = dw_1d_transposed(down, wt, axis, stride, output_padding)
    assert up.shape == x.shape


def test_transposed_rejects_output_padding_ge_stride():
    n, h, w, c, k = 2, 32, 32, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    with pytest.raises(Exception):
        dw_1d_transposed(x, wt, 0, 2, 2)


def test_transposed_3d_noncubic():
    n, z, h, w, c, k = 2, 16, 32, 8, 64, 9
    x = torch.randn(n, z, h, w, c, device=DEV)
    wt = torch.randn(k, c, device=DEV)
    for axis, dim in ((0, 3), (1, 2), (2, 1)):
        for stride in (1, 2):
            out = dw_1d_transposed(x, wt, axis, stride)
            expect = list(x.shape)
            expect[dim] = (expect[dim] - 1) * stride + 1
            assert list(out.shape) == expect, (axis, stride, out.shape, expect)


# ---- bf16 ----------------------------------------------------------------------------
# bf16 keeps 8 mantissa bits (vs fp16's 11); the kernels still accumulate in fp32, so the
# error is dominated by input/output rounding (~4e-3 relative in the C++ harness).
BF16_TOL = 5e-2


def _rel(got, exp):
    return ((got.float() - exp.float()).abs().max() / exp.float().abs().max()).item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
@pytest.mark.parametrize("axis", [0, 1])
def test_backward_c3_16bit(dtype, k, stride, axis):
    x = rand_nhwc(2, 21, 15, 3, dtype)
    wt = torch.randn(k, 3, device=DEV, dtype=dtype)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out = dw_1d(xa, wa, axis, stride)
    grad = torch.randn_like(out)
    out.backward(grad)

    xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
    with torch.backends.cudnn.flags(enabled=False):
        ref_dw1d(xb, wb, axis, stride).backward(grad.float())
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert _rel(xa.grad, xb.grad) < BF16_TOL
    assert _rel(wa.grad, wb.grad) < BF16_TOL


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_backward_c3_16bit_depth(dtype):
    x = torch.randn(1, 7, 5, 9, 3, device=DEV, dtype=dtype)
    wt = torch.randn(63, 3, device=DEV, dtype=dtype)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out = dw_1d(xa, wa, 2, 2)
    grad = torch.randn_like(out)
    out.backward(grad)

    xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
    with torch.backends.cudnn.flags(enabled=False):
        ref = (
            F.conv3d(
                xb.permute(0, 4, 1, 2, 3).contiguous(),
                wb.t().reshape(3, 1, 63, 1, 1),
                stride=(2, 1, 1),
                padding=(31, 0, 0),
                groups=3,
            )
            .permute(0, 2, 3, 4, 1)
            .contiguous()
        )
        ref.backward(grad.float())
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert _rel(xa.grad, xb.grad) < BF16_TOL
    assert _rel(wa.grad, wb.grad) < BF16_TOL


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("k", [9, 63], ids=["k9", "k63"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4], ids=["s1", "s2", "s3", "s4"])
@pytest.mark.parametrize("axis", [0, 1])
def test_transposed_c3_16bit(dtype, k, stride, axis):
    x = rand_nhwc(2, 11, 13, 3, dtype)
    wt = torch.randn(k, 3, device=DEV, dtype=dtype)
    for output_padding in range(stride):
        xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
        got = dw_1d_transposed(xa, wa, axis, stride, output_padding)
        grad = torch.randn_like(got)
        got.backward(grad)

        xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
        with torch.backends.cudnn.flags(enabled=False):
            exp = ref_dw1d_transposed(xb, wb, axis, stride, output_padding)
            exp.backward(grad.float())
        assert xa.grad is not None and xb.grad is not None
        assert wa.grad is not None and wb.grad is not None
        assert got.shape == exp.shape and got.dtype == dtype
        assert _rel(got, exp) < BF16_TOL
        assert _rel(xa.grad, xb.grad) < BF16_TOL
        assert _rel(wa.grad, wb.grad) < BF16_TOL


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_transposed_c3_16bit_depth(dtype):
    x = torch.randn(1, 5, 7, 9, 3, device=DEV, dtype=dtype)
    wt = torch.randn(63, 3, device=DEV, dtype=dtype)
    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    got = dw_1d_transposed(xa, wa, 2, 2, 1)
    grad = torch.randn_like(got)
    got.backward(grad)

    xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
    with torch.backends.cudnn.flags(enabled=False):
        exp = (
            F.conv_transpose3d(
                xb.permute(0, 4, 1, 2, 3).contiguous(),
                wb.t().reshape(3, 1, 63, 1, 1),
                stride=(2, 1, 1),
                padding=(31, 0, 0),
                output_padding=(1, 0, 0),
                groups=3,
            )
            .permute(0, 2, 3, 4, 1)
            .contiguous()
        )
        exp.backward(grad.float())
    assert xa.grad is not None and xb.grad is not None
    assert wa.grad is not None and wb.grad is not None
    assert got.shape == exp.shape and got.dtype == dtype
    assert _rel(got, exp) < BF16_TOL
    assert _rel(xa.grad, xb.grad) < BF16_TOL
    assert _rel(wa.grad, wb.grad) < BF16_TOL


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_backward_transposed_c32_16bit_regression(dtype):
    x = rand_nhwc(2, 11, 13, 32, dtype)
    wt = torch.randn(63, 32, device=DEV, dtype=dtype)
    for op, ref_op in (
        (
            lambda input, weight: dw_1d(input, weight, 1, 2),
            lambda input, weight: ref_dw1d(input, weight, 1, 2),
        ),
        (
            lambda input, weight: dw_1d_transposed(input, weight, 0, 2, 1),
            lambda input, weight: ref_dw1d_transposed(input, weight, 0, 2, 1),
        ),
    ):
        xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
        out = op(xa, wa)
        grad = torch.randn_like(out)
        out.backward(grad)
        xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
        with torch.backends.cudnn.flags(enabled=False):
            exp = ref_op(xb, wb)
            exp.backward(grad.float())
        assert xa.grad is not None and xb.grad is not None
        assert wa.grad is not None and wb.grad is not None
        assert _rel(out, exp) < BF16_TOL
        assert _rel(xa.grad, xb.grad) < BF16_TOL
        assert _rel(wa.grad, wb.grad) < BF16_TOL


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 128, 7), (2, 40, 72)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("k", [9, 63])
def test_forward_bf16_nonsquare(shape, axis, stride, k):
    n, h, w = shape
    c = 64
    x = rand_nhwc(n, h, w, c, torch.bfloat16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)
    got = dw_1d(x, wt, axis, stride)
    assert got.dtype == torch.bfloat16
    exp = ref_dw1d(x.float(), wt.float(), axis, stride)
    assert got.shape == exp.shape
    assert _rel(got, exp) < BF16_TOL


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 40, 72)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("k", [9, 63])  # K=63 takes the separate dX + dW path
def test_backward_bf16(shape, axis, stride, k):
    n, h, w = shape
    c = 64
    x = rand_nhwc(n, h, w, c, torch.bfloat16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)

    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out = dw_1d(xa, wa, axis, stride)
    g = torch.randn_like(out)
    (out * g).sum().backward()

    xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
    (ref_dw1d(xb, wb, axis, stride) * g.float()).sum().backward()

    assert xa.grad.dtype == torch.bfloat16 and wa.grad.dtype == torch.bfloat16
    assert _rel(xa.grad, xb.grad) < BF16_TOL
    assert _rel(wa.grad, wb.grad) < BF16_TOL


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("shape", [(2, 64, 64), (2, 40, 72)])
def test_fused_bf16_matches_chained(shape, sw, sh):
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c, torch.bfloat16)
    w_w = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)
    w_h = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)
    got = dw_1d_fused(x, w_w, w_h, sw, sh)
    exp = dw_1d(dw_1d(x, w_w, 0, sw), w_h, 1, sh)
    assert got.shape == exp.shape
    # same two kernels through a bf16 intermediate -> identical
    assert torch.equal(got, exp)


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 2), (2, 1)])
def test_fused_backward_bf16(sw, sh):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c, torch.bfloat16)
    w_w = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)
    w_h = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)

    xa, wwa, wha = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    out = dw_1d_fused(xa, wwa, wha, sw, sh)
    g = torch.randn_like(out)
    (out * g).sum().backward()

    xb, wwb, whb = (t.float().requires_grad_() for t in (x, w_w, w_h))
    exp = ref_dw1d(ref_dw1d(xb, wwb, 0, sw), whb, 1, sh)
    (exp * g.float()).sum().backward()

    for got, ref, name in (
        (xa.grad, xb.grad, "dx"),
        (wwa.grad, wwb.grad, "dw_w"),
        (wha.grad, whb.grad, "dw_h"),
    ):
        assert got.dtype == torch.bfloat16, name
        assert _rel(got, ref) < BF16_TOL, name


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_transposed_bf16(axis, stride):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c, torch.bfloat16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)
    output_padding = stride - 1

    xa, wa = x.clone().requires_grad_(), wt.clone().requires_grad_()
    out = dw_1d_transposed(xa, wa, axis, stride, output_padding)
    g = torch.randn_like(out)
    (out * g).sum().backward()

    xb, wb = x.float().requires_grad_(), wt.float().requires_grad_()
    exp = ref_dw1d_transposed(xb, wb, axis, stride, output_padding)
    (exp * g.float()).sum().backward()

    assert out.shape == exp.shape
    assert _rel(out, exp) < BF16_TOL
    assert _rel(xa.grad, xb.grad) < BF16_TOL
    assert _rel(wa.grad, wb.grad) < BF16_TOL


def test_module_autocast_bf16():
    n, h, w, c, k = 2, 32, 64, 64, 9
    mod = DepthwiseConv1d(c, k, axis=0, bias=False).to(DEV)
    x = rand_nhwc(n, h, w, c)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = mod(x.movedim(-1, 1))
    assert got.dtype == torch.bfloat16
    assert got.is_contiguous(memory_format=torch.channels_last)
    exp = dw_1d(x, mod.taps(torch.float32), 0, 1).movedim(-1, 1)
    assert _rel(got, exp) < BF16_TOL
