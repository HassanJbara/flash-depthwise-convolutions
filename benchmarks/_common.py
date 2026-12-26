from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def import_flash_depthwise():
    """Import `flash_depthwise`, supporting both in-place builds and installed wheels."""
    repo_abs = os.path.abspath(REPO_ROOT)
    if any((REPO_ROOT / "flash_depthwise").glob("_C*.so")):
        if repo_abs not in (os.path.abspath(p or os.getcwd()) for p in sys.path):
            sys.path.insert(0, repo_abs)
    else:
        sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != repo_abs]
    from flash_depthwise import dw_1d, dw_1d_fused

    return dw_1d, dw_1d_fused


def make_flush_buffer(mb: int = 128):
    import torch

    return torch.empty(mb * 2**20, dtype=torch.uint8, device="cuda")


def bench_cuda(fn, flush, warmup: int = 20, iters: int = 100, slow_ms: float = 150.0) -> dict:
    """Mean/median/std ms per call with an L2 flush before every call."""
    import torch

    for i in range(warmup):
        flush.zero_()
        if i == 1:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        fn()
        if i == 1:
            torch.cuda.synchronize()
            if (time.perf_counter() - t0) * 1e3 > slow_ms:
                iters = min(iters, 50)
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        flush.zero_()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in events)
    mean = sum(times) / len(times)
    std = math.sqrt(sum((t - mean) ** 2 for t in times) / len(times))
    return {"mean_ms": mean, "median_ms": times[len(times) // 2], "std_ms": std, "iters": iters}


def peak_mem_mb(fn) -> float:
    """Extra memory (MB) allocated at peak during one call, above what was resident before."""
    import torch

    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def make_fns(fwd, leaves) -> dict:
    """{'fwd': inference forward, 'fwdbwd': forward + grads of all leaves}."""
    import torch

    go = []

    def fwd_only():
        with torch.no_grad():
            return fwd()

    def step():
        if not go:  # upstream gradient, built once outside any timed call
            go.append(torch.randn_like(fwd_only()))
        torch.autograd.grad(fwd(), leaves, grad_outputs=go[0])

    return {"fwd": fwd_only, "fwdbwd": step}


def fd_chain(dw_1d, dw_1d_fused, dims: int, x, ws: list, fused: bool, stride: int = 1):
    if dims == 2:
        if fused:
            return dw_1d_fused(x, ws[0], ws[1], stride, stride)
        return dw_1d(dw_1d(x, ws[0], 0, stride), ws[1], 1, stride)
    if fused:
        return dw_1d(dw_1d_fused(x, ws[0], ws[1], stride, stride), ws[2], 2, stride)
    return dw_1d(dw_1d(dw_1d(x, ws[0], 0, stride), ws[1], 1, stride), ws[2], 2, stride)


def make_torch_convs(dims: int, C: int, K: int, S: int, taps: list, dtype, memory_format=None):
    """Axis-wise depthwise nn.Conv{2,3}d list (W, H[, Z]) holding `taps` [(K, C), ...]."""
    import torch
    import torch.nn as nn

    Conv = nn.Conv2d if dims == 2 else nn.Conv3d
    convs = []
    for axis, w in enumerate(taps):
        ks, st, pad = [1] * dims, [1] * dims, [0] * dims
        ks[dims - 1 - axis], st[dims - 1 - axis], pad[dims - 1 - axis] = K, S, K // 2
        conv = Conv(C, C, tuple(ks), stride=tuple(st), padding=tuple(pad), groups=C, bias=False)
        conv = conv.to(device="cuda", dtype=dtype)
        with torch.no_grad():
            conv.weight.copy_(w.t().reshape(conv.weight.shape))
        if memory_format is not None:
            conv = conv.to(memory_format=memory_format)
        convs.append(conv)
    return convs


def transpose_trick(dims: int, C: int, K: int, S: int, taps: list):
    """Run every axis as a 1xK conv along contiguous W, moving the axis there and back."""
    import torch.nn.functional as F

    ws = [
        t.t().reshape(C, 1, *([1] * (dims - 1)), K).detach().contiguous().requires_grad_(True)
        for t in taps
    ]
    conv = F.conv2d if dims == 2 else F.conv3d
    st = (1,) * (dims - 1) + (S,)
    pad = (0,) * (dims - 1) + (K // 2,)

    def fwd(x):
        for axis, w in enumerate(ws):
            d = x.dim() - 1 - axis  # spatial dim of this axis (W is last)
            if axis:
                x = x.transpose(d, -1)
            x = conv(x, w, stride=st, padding=pad, groups=C)
            if axis:
                x = x.transpose(d, -1)
        return x

    return fwd, ws


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
