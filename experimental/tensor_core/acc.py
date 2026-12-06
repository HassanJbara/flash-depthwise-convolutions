import os, torch, ctypes, sys, torch.nn.functional as F
import flash_depthwise.ops as ops
L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libproto.so'))
P = lambda t: ctypes.c_void_p(t.data_ptr())
def geom(x, axis):
    N, H, W, C = x.shape
    return (W, 1, N * H) if axis == 0 else (H, W, N * W)   # D, T, lines
def tc_fwd(x, w, axis, flip=False):
    D, T, lines = geom(x, axis); o = torch.empty_like(x)
    r = L.tc_fwd(int(x.dtype == torch.bfloat16), int(flip), w.shape[0], P(x), P(w), P(o), x.shape[3], D, ctypes.c_longlong(lines), T); assert r == 0, r
    return o
def tc_dw(x, v, K, axis):
    D, T, lines = geom(x, axis); dw = torch.zeros(K, x.shape[3], device='cuda', dtype=torch.float32)
    r = L.tc_dw(int(x.dtype == torch.bfloat16), K, P(x), P(v), P(dw), x.shape[3], D, ctypes.c_longlong(lines), T); assert r == 0, r
    return dw
def ref(x, w, axis, v):
    # fp64 reference fwd, dX, dW
    x = x.double().requires_grad_(); w = w.double().requires_grad_()
    N, H, W, C = x.shape; K = w.shape[0]
    xx = x.permute(0, 1, 3, 2).reshape(N * H, C, W) if axis == 0 else x.permute(0, 2, 3, 1).reshape(N * W, C, H)
    y = F.conv1d(xx, w.t().unsqueeze(1), padding=(K - 1) // 2, groups=C)
    y = y.reshape(N, H, C, W).permute(0, 1, 3, 2) if axis == 0 else y.reshape(N, W, C, H).permute(0, 3, 1, 2)
    y.backward(v.double())
    return y.detach(), x.grad, w.grad
def rel(a, b): return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()
torch.manual_seed(0)
shapes = [(8, 256, 256, 64), (3, 5, 100, 64), (2, 77, 130, 64), (4, 300, 40, 64)]
dts = [torch.float16, torch.bfloat16]
print(f"{'dtype':5} {'shape':18} ax  K  | fwd old/new | dX old/new | dW old/new")
for dt in dts:
    for sh in shapes:
        for axis in (0, 1):
            for K in (3, 7, 15, 31, 63, 127):
                x = torch.randn(sh, device='cuda', dtype=dt); w = (torch.randn(K, sh[3], device='cuda') / K ** .5).to(dt); v = torch.randn(sh, device='cuda', dtype=dt)
                yr, dxr, dwr = ref(x, w, axis, v)
                xo = x.clone().requires_grad_(); wo = w.clone().requires_grad_()
                yo = ops.dw_1d(xo, wo, axis); yo.backward(v)
                yn = tc_fwd(x, w, axis); dxn = tc_fwd(v, w, axis, flip=True); dwn = tc_dw(x, v, K, axis)
                print(f"{str(dt)[6:]:5} {str(sh):18} {axis}  {K:3}| {rel(yo, yr):.1e} {rel(yn, yr):.1e} | {rel(xo.grad, dxr):.1e} {rel(dxn, dxr):.1e} | {rel(wo.grad, dwr):.1e} {rel(dwn.to(dt), dwr):.1e}", flush=True)
