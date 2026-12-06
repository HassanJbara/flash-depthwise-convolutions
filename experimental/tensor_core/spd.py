import os, torch, sys
sys.argv = ['x']; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'acc.py')).read().split('torch.manual_seed')[0])
flush = torch.empty(128 << 20, dtype=torch.uint8, device='cuda')
def t(f, it=30):
    for _ in range(5): f()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(2 * it)]
    for i in range(it):
        flush.zero_(); s[2 * i].record(); f(); s[2 * i + 1].record()
    torch.cuda.synchronize()
    v = sorted(s[2 * i].elapsed_time(s[2 * i + 1]) for i in range(it)); return v[it // 2]
shapes = [(64, 256, 256, 64), (8, 64, 64, 64), (1, 512, 512, 64), (32, 32, 32, 64), (256, 16, 16, 64), (2, 1024, 1024, 64)]
dt = {'f16': torch.float16, 'bf16': torch.bfloat16}[sys.argv_[1]] if False else torch.float16
for sh in shapes:
    for axis in (0, 1):
        for K in (3, 7, 15, 31, 63, 127):
            x = torch.randn(sh, device='cuda', dtype=dt); w = torch.randn(K, 64, device='cuda', dtype=dt); v = torch.randn(sh, device='cuda', dtype=dt)
            xo = x.clone().requires_grad_(); wo = w.clone().requires_grad_()
            fo = t(lambda: ops.dw_1d(x, w, axis))
            def fb():
                y = ops.dw_1d(xo, wo, axis); torch.autograd.grad(y, (xo, wo), v)
            fbo = t(fb)
            fn = t(lambda: tc_fwd(x, w, axis))
            bn = t(lambda: (tc_fwd(v, w, axis, True), tc_dw(x, v, K, axis).to(dt)))
            print(f"{str(sh):18} ax{axis} K={K:3} fwd old {fo:7.3f} new {fn:7.3f} ({fo/fn:4.2f}x) | bwd old {fbo-fo:7.3f} new {bn:7.3f} ({(fbo-fo)/bn:4.2f}x)", flush=True)
