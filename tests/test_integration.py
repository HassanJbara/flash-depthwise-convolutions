"""Integration tests for the non-square / per-axis-stride kernels.

Run after building the extension:
    pytest tests/test_integration.py -q

The reference is torch's own grouped conv2d. Our padding convention (pad = K//2, output
extent floor((D-1)/S)+1) matches F.conv2d with padding=K//2 exactly for odd K, so the
comparison is exact rather than approximate.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from flash_depthwise.modules import DepthwiseConv1d
from flash_depthwise.ops import (
    dw_1d,
    dw_1d_bf16,
    dw_1d_fused,
    dw_1d_fused_bf16,
    dw_1d_half_pipe,
    dw_1d_transposed,
    dw_1d_transposed_bf16,
    dw_1d_transposed_half,
)

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

DEV = "cuda"


def ref_dw1d(x_nhwc, w_kc, axis, stride):
    """Reference 1D depthwise along one spatial axis of an NHWC tensor."""
    n, h, wdt, c = x_nhwc.shape
    k = w_kc.shape[0]
    x = x_nhwc.permute(0, 3, 1, 2).contiguous()  # NCHW
    wt = w_kc.t().contiguous()  # (C, K)
    if axis == 0:  # W is the last spatial dim
        weight = wt.reshape(c, 1, 1, k)
        out = F.conv2d(x, weight, stride=(1, stride), padding=(0, k // 2), groups=c)
    else:  # axis == 1 -> H
        weight = wt.reshape(c, 1, k, 1)
        out = F.conv2d(x, weight, stride=(stride, 1), padding=(k // 2, 0), groups=c)
    return out.permute(0, 2, 3, 1).contiguous()


def ref_dw1d_transposed(x_nhwc, w_kc, axis, stride, output_padding=0):
    """Reference transposed 1D depthwise.

    Our transposed op is the gradient of our forward conv w.r.t. its input, and
    F.conv_transpose2d is defined as exactly that for the SAME weight -- so no weight
    flip is involved and the comparison is exact for odd K.
    """
    c = x_nhwc.shape[3]
    k = w_kc.shape[0]
    x = x_nhwc.permute(0, 3, 1, 2).contiguous()  # NCHW
    wt = w_kc.t().contiguous()  # (C, K)
    if axis == 0:  # W
        weight = wt.reshape(c, 1, 1, k)
        out = F.conv_transpose2d(
            x,
            weight,
            stride=(1, stride),
            padding=(0, k // 2),
            output_padding=(0, output_padding),
            groups=c,
        )
    else:  # H
        weight = wt.reshape(c, 1, k, 1)
        out = F.conv_transpose2d(
            x,
            weight,
            stride=(stride, 1),
            padding=(k // 2, 0),
            output_padding=(output_padding, 0),
            groups=c,
        )
    return out.permute(0, 2, 3, 1).contiguous()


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


@pytest.mark.parametrize("stride", [2, 3])
def test_depthwise_antialias_matches_blur_reference(stride):
    n, h, w, c, k = 2, 32, 64, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)

    mod = DepthwiseConv1d(c, k, axis=0, stride=stride, antialias=3, pw=None).to(DEV)
    mod.weight.data.copy_(wt)
    got = mod(x)

    exp = dw_1d(x, blur_weight_reference(wt, 3), 0, False, stride)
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
    got = dw_1d(x, wt, axis, False, stride)
    exp = ref_dw1d(x, wt, axis, stride)
    assert got.shape == exp.shape, f"{got.shape} vs {exp.shape}"
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 128, 7)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2])
def test_forward_half_nonsquare(shape, axis, stride):
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c, torch.float16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.float16)
    got = dw_1d_half_pipe(x, wt, axis, False, stride).float()
    exp = ref_dw1d(x.float(), wt.float(), axis, stride)
    assert got.shape == exp.shape
    assert (got - exp).abs().max() / exp.abs().max() < 5e-2


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2)])
@pytest.mark.parametrize("shape", [(2, 64, 64), (2, 64, 32), (2, 40, 72)])
def test_fused_matches_chained(shape, sw, sh):
    """Fused W->H must equal composing the two standalone strided passes."""
    n, h, w = shape
    c, k = 64, 9
    x = rand_nhwc(n, h, w, c)
    w_w = torch.randn(k, c, device=DEV)
    w_h = torch.randn(k, c, device=DEV)
    got = dw_1d_fused(x, w_w, w_h, False, sw, sh)
    mid = dw_1d(x, w_w, 0, False, sw)
    exp = dw_1d(mid, w_h, 1, False, sh)
    assert got.shape == exp.shape, f"{got.shape} vs {exp.shape}"
    assert torch.allclose(got, exp, rtol=1e-4, atol=1e-4), (got - exp).abs().max()


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 2), (2, 1)])
def test_fused_shape(sw, sh):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c)
    w_w = torch.randn(k, c, device=DEV)
    w_h = torch.randn(k, c, device=DEV)
    out = dw_1d_fused(x, w_w, w_h, False, sw, sh)
    assert out.shape == (n, (h - 1) // sh + 1, (w - 1) // sw + 1, c)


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
    dw_1d(xa, wa, axis, False, stride).sum().backward()

    xb, wb = x.clone().requires_grad_(), wt.clone().requires_grad_()
    ref_dw1d(xb, wb, axis, stride).sum().backward()

    assert torch.allclose(xa.grad, xb.grad, rtol=1e-3, atol=1e-3), (
        (xa.grad - xb.grad).abs().max()
    )
    # dW is an atomic reduction -> compare with a looser relative tolerance.
    assert (wa.grad - wb.grad).abs().max() / wb.grad.abs().max() < 1e-3


@pytest.mark.parametrize("sw,sh", [(1, 1), (2, 2), (2, 1)])
def test_fused_backward_matches_chained(sw, sh):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c)
    w_w = torch.randn(k, c, device=DEV)
    w_h = torch.randn(k, c, device=DEV)

    xa, wwa, wha = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    dw_1d_fused(xa, wwa, wha, False, sw, sh).sum().backward()

    xb, wwb, whb = (t.clone().requires_grad_() for t in (x, w_w, w_h))
    dw_1d(dw_1d(xb, wwb, 0, False, sw), whb, 1, False, sh).sum().backward()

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
            out = dw_1d(x, wt, axis, True, stride)
            expect = list(x.shape)
            expect[dim] = (expect[dim] - 1) // stride + 1
            assert list(out.shape) == expect, (axis, stride, out.shape, expect)


def test_composed_strided_stack_shape():
    """The whole point: chain strided passes on every axis and keep shrinking."""
    n, h, w, c, k = 2, 64, 64, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    y = dw_1d(x, wt, 0, False, 2)  # W: 64 -> 32   (tensor is now non-square)
    assert y.shape == (n, 64, 32, c)
    y = dw_1d(y, wt, 1, False, 2)  # H: 64 -> 32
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
        got = dw_1d_transposed(x, wt, axis, False, stride, output_padding)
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
        out = dw_1d_transposed(x, wt, axis, False, stride, output_padding)
        expect = list(x.shape)
        expect[working_dim] = (expect[working_dim] - 1) * stride + 1 + output_padding
        assert list(out.shape) == expect


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2])
def test_transposed_half(axis, stride):
    n, h, w, c, k = 2, 64, 32, 64, 9
    x = rand_nhwc(n, h, w, c, torch.float16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.float16)
    got = dw_1d_transposed_half(x, wt, axis, False, stride).float()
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
    out_a = dw_1d_transposed(xa, wa, axis, False, stride, output_padding)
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

    down = dw_1d(x, wt, axis, False, stride)
    d_small = down.shape[working_dim]
    output_padding = d - ((d_small - 1) * stride + 1)
    assert 0 <= output_padding < stride

    up = dw_1d_transposed(down, wt, axis, False, stride, output_padding)
    assert up.shape == x.shape


def test_transposed_rejects_output_padding_ge_stride():
    n, h, w, c, k = 2, 32, 32, 64, 9
    x = rand_nhwc(n, h, w, c)
    wt = torch.randn(k, c, device=DEV)
    with pytest.raises(Exception):
        dw_1d_transposed(x, wt, 0, False, 2, 2)


def test_transposed_3d_noncubic():
    n, z, h, w, c, k = 2, 16, 32, 8, 64, 9
    x = torch.randn(n, z, h, w, c, device=DEV)
    wt = torch.randn(k, c, device=DEV)
    for axis, dim in ((0, 3), (1, 2), (2, 1)):
        for stride in (1, 2):
            out = dw_1d_transposed(x, wt, axis, True, stride)
            expect = list(x.shape)
            expect[dim] = (expect[dim] - 1) * stride + 1
            assert list(out.shape) == expect, (axis, stride, out.shape, expect)


# ---- bf16 ----------------------------------------------------------------------------
# bf16 keeps 8 mantissa bits (vs fp16's 11); the kernels still accumulate in fp32, so the
# error is dominated by input/output rounding (~4e-3 relative in the C++ harness).
BF16_TOL = 5e-2


def _rel(got, exp):
    return ((got.float() - exp.float()).abs().max() / exp.float().abs().max()).item()


@pytest.mark.parametrize("shape", [(2, 64, 32), (2, 128, 7), (2, 40, 72)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("k", [9, 63])
def test_forward_bf16_nonsquare(shape, axis, stride, k):
    n, h, w = shape
    c = 64
    x = rand_nhwc(n, h, w, c, torch.bfloat16)
    wt = torch.randn(k, c, device=DEV, dtype=torch.bfloat16)
    got = dw_1d_bf16(x, wt, axis, False, stride)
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
    out = dw_1d_bf16(xa, wa, axis, False, stride)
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
    got = dw_1d_fused_bf16(x, w_w, w_h, False, sw, sh)
    exp = dw_1d_bf16(dw_1d_bf16(x, w_w, 0, False, sw), w_h, 1, False, sh)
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
    out = dw_1d_fused_bf16(xa, wwa, wha, False, sw, sh)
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
    out = dw_1d_transposed_bf16(xa, wa, axis, False, stride, output_padding)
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
    mod = DepthwiseConv1d(c, k, axis=0).to(DEV)
    x = rand_nhwc(n, h, w, c)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = mod(x)
    assert got.dtype == torch.bfloat16
    exp = dw_1d(x, mod.taps(torch.float32), 0, False, 1)
    assert _rel(got, exp) < BF16_TOL
