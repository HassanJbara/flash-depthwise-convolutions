"""Paper benchmark protocol: FlashDepthwise vs. the best PyTorch depthwise variant.

Protocol
  * >= 20 warm-up calls, then 50-100 timed calls, each bracketed by its own CUDA events
    (100 by default, 50 when a single call takes > 150 ms).
  * The L2 cache is flushed (128 MB buffer zeroed) before every warm-up and timed call,
    outside the timed region, so no implementation benefits from warm-cache hits.
  * "Best PyTorch" = fastest of nn.Conv{2,3}d(groups=C) in NC(D)HW, channels_last(_3d),
    the transpose-to-W trick from kernels.ipynb, and torch.compile of the first two.
    2D: every variant gets the full protocol. 3D (PyTorch Conv3d is very slow): every
    baseline is screened (1 warm-up + 2 flushed calls) and only the fastest PyTorch
    variant / dense layout per metric gets the full protocol (disable with --no-screen).
  * Fwd+Bwd computes gradients w.r.t. the input and every weight. The peak of
    torch.cuda.max_memory_allocated() above the resident inputs is logged per call.
  * No bias anywhere (bias=False in PyTorch, bias=None in FlashDepthwise).

Sweeps (`--sweep`):
  2d_fp16 (banner / Fig. 2), 2d_fp16_s2 (stride check), 2d_fp32, 2d_bf16,
  3d_fp16, 3d_fp32 (incl. dense depthwise nn.Conv3d for K in {3,5,7,9}).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch._dynamo
import torch.nn as nn

# Import the installed wheel, not the uncompiled source tree next to this script.
_REPO = str(Path(__file__).resolve().parents[1])
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _REPO]
from flash_depthwise import dw_1d, dw_1d_fused  # noqa: E402

torch.backends.cudnn.benchmark = True
torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_cache_size_limit = 4096

KS = (3, 7, 15, 31, 63, 127)
DTYPES = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}
FLUSH: torch.Tensor


def bench(fn, warmup=20, iters=100, slow_ms=150.0):
    """Mean/median/std ms per call with an L2 flush before every call."""
    for i in range(warmup):
        FLUSH.zero_()
        if i == 1:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        fn()
        if i == 1:
            torch.cuda.synchronize()
            if (time.perf_counter() - t0) * 1e3 > slow_ms:
                iters = min(iters, 50)
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iters)]
    for start, end in events:
        FLUSH.zero_()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in events)
    mean = sum(times) / len(times)
    std = math.sqrt(sum((t - mean) ** 2 for t in times) / len(times))
    return {"mean_ms": mean, "median_ms": times[len(times) // 2], "std_ms": std, "iters": iters}


def peak_mem_mb(fn):
    """Extra memory (MB) allocated at peak during one call, above what was resident before."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def make_fns(fwd, leaves):
    """{'fwd': inference forward, 'fwdbwd': forward + grads of all leaves}."""
    go = []

    def fwd_only():
        with torch.no_grad():
            return fwd()

    def step():
        if not go:  # upstream gradient, built once outside any timed call
            go.append(torch.randn_like(fwd_only()))
        torch.autograd.grad(fwd(), leaves, grad_outputs=go[0])

    return {"fwd": fwd_only, "fwdbwd": step}


def quick(fn, calls=2):
    """Screening estimate (ms): one warm-up (incl. compilation) + `calls` flushed calls."""
    FLUSH.zero_()
    fn()
    t = 0.0
    for _ in range(calls):
        FLUSH.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        t += start.elapsed_time(end)
    return t / calls


def make_torch_convs(dims, C, K, S, taps, dtype, memory_format=None):
    """Axis-wise depthwise nn.Conv{2,3}d list (W, H[, Z]) holding `taps` [(K, C), ...]."""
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


def transpose_trick(dims, C, K, S, taps):
    """Every axis run as a 1xK conv along contiguous W, moving the axis there and back
    (the transposes are inside the timed region, as in kernels.ipynb)."""
    ws = [t.t().reshape(C, 1, *([1] * (dims - 1)), K).detach().contiguous().requires_grad_(True)
          for t in taps]
    conv = nn.functional.conv2d if dims == 2 else nn.functional.conv3d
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


def build_variants(dims, x, taps, K, S, dtype, compile_pt, dense):
    """{name: (forward closure, grad leaves, group)}; x is N,[Z],H,W,C contiguous.
    Every variant owns a leaf in its native layout (layout conversion is untimed)."""
    C = x.shape[-1]
    perm = (0, 3, 1, 2) if dims == 2 else (0, 4, 1, 2, 3)
    mf = torch.channels_last if dims == 2 else torch.channels_last_3d
    x_nc = x.permute(*perm).contiguous().requires_grad_(True)
    x_cl = x.permute(*perm).detach().requires_grad_(True)  # == channels_last(_3d) storage
    assert x_cl.is_contiguous(memory_format=mf)
    variants = {}

    for tag, xin, fmt in (("nchw", x_nc, None), ("channels_last", x_cl, mf)):
        convs = make_torch_convs(dims, C, K, S, taps, dtype, fmt)
        seq = nn.Sequential(*convs)
        params = [c.weight for c in convs]
        variants[f"pt_{tag}"] = (lambda seq=seq, xin=xin: seq(xin), [xin, *params], "pytorch")
        if compile_pt:
            comp = torch.compile(seq)
            variants[f"pt_{tag}_compile"] = (lambda c=comp, xin=xin: c(xin), [xin, *params], "pytorch")
    fwd_t, ws_t = transpose_trick(dims, C, K, S, taps)
    variants["pt_nchw_transpose"] = (lambda: fwd_t(x_nc), [x_nc, *ws_t], "pytorch")

    xo = x.detach().requires_grad_(True)
    wo = [t.detach().clone().requires_grad_(True) for t in taps]
    if dims == 2:
        variants["fd_separate"] = (
            lambda: dw_1d(dw_1d(xo, wo[0], 0, False, S), wo[1], 1, False, S), [xo, *wo], "ours")
        variants["fd_fused"] = (lambda: dw_1d_fused(xo, wo[0], wo[1], False, S, S), [xo, *wo], "ours")
    else:
        variants["fd_separate"] = (
            lambda: dw_1d(dw_1d(dw_1d(xo, wo[0], 0, True, S), wo[1], 1, True, S), wo[2], 2, True, S),
            [xo, *wo], "ours")
        variants["fd_fused"] = (
            lambda: dw_1d(dw_1d_fused(xo, wo[0], wo[1], True, S, S), wo[2], 2, True, S),
            [xo, *wo], "ours")

    if dense:  # non-separable K^3 depthwise nn.Conv3d (crossover baseline)
        for tag, xin, fmt in (("nchw", x_nc, None), ("channels_last", x_cl, mf)):
            conv = nn.Conv3d(C, C, K, stride=S, padding=K // 2, groups=C, bias=False)
            conv = conv.to(device="cuda", dtype=dtype)
            if fmt is not None:
                conv = conv.to(memory_format=fmt)
            variants[f"dense_{tag}"] = (lambda conv=conv, xin=xin: conv(xin), [xin, conv.weight], "dense")
    return variants


def rel_err(y, ref):
    return ((y.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()


def run_sweep(name, dims, shape, dtype, Ks, S, args, dense_Ks=()):
    print(f"\n===== {name}: N,[Z],H,W,C={shape} dtype={dtype} S={S} =====", flush=True)
    rows = []
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    C = shape[-1]
    for K in sorted(set(Ks) | set(dense_Ks)):
        g = torch.Generator(device="cuda").manual_seed(K)
        taps = [torch.randn(K, C, device="cuda", dtype=dtype, generator=g) / math.sqrt(K)
                for _ in range(dims)]
        variants = build_variants(dims, x, taps, K, S, dtype, args.compile, K in dense_Ks)

        with torch.no_grad():  # forward check vs eager NC(D)HW PyTorch
            ref = variants["pt_nchw"][0]().movedim(1, -1).float()
            err = rel_err(variants["fd_fused"][0](), ref)
            err_sep = rel_err(variants["fd_separate"][0](), ref)
            del ref

        base = {"sweep": name, "K": K, "S": S, "dtype": str(dtype).split(".")[-1],
                "shape": "x".join(map(str, shape)), "rel_err_fused": err, "rel_err_separate": err_sep}
        recs, fns = {}, {}
        for vname, (fwd, leaves, group) in variants.items():
            recs[vname] = {**base, "variant": vname, "group": group}
            fns[vname] = make_fns(fwd, leaves)

        # Screening (3D): 1 warm-up + 2 flushed calls per baseline variant; only the fastest
        # PyTorch variant / dense layout per metric then gets the full protocol.
        full = {v: {"fwd", "fwdbwd"} if not args.only or v in args.only else set() for v in variants}
        if args.screen and dims == 3 and not args.only:
            for vname, (_, _, group) in variants.items():
                if group == "ours":
                    continue
                full[vname] = set()
                for metric in ("fwd", "fwdbwd"):
                    try:
                        recs[vname][f"{metric}_screen_ms"] = quick(fns[vname][metric])
                    except Exception as e:
                        recs[vname]["error"] = f"screen {type(e).__name__}: {str(e)[:200]}"
                    print(f"  K={K:>3} screen {vname:<26} {metric:<6} "
                          f"{recs[vname].get(f'{metric}_screen_ms', float('nan')):10.2f} ms", flush=True)
                torch.cuda.empty_cache()
            for group in ("pytorch", "dense"):
                for metric in ("fwd", "fwdbwd"):
                    cands = [(r[f"{metric}_screen_ms"], v) for v, r in recs.items()
                             if r["group"] == group and f"{metric}_screen_ms" in r]
                    if cands:
                        full[min(cands)[1]].add(metric)

        for vname, rec in recs.items():
            if args.only and vname not in args.only:
                continue
            try:
                for metric in ("fwd", "fwdbwd"):
                    if metric in full[vname]:
                        fn = fns[vname][metric]
                        rec.update({f"{metric}_{k}": v
                                    for k, v in bench(fn, args.warmup, args.iters).items()})
                        rec[f"{metric}_peak_mb"] = peak_mem_mb(fn)
            except torch.OutOfMemoryError:
                rec["error"] = "OOM"
            except Exception as e:  # keep the sweep going; record why a variant failed
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            torch.cuda.empty_cache()
            rows.append(rec)
            if full[vname]:
                nan = float("nan")
                print(f"  K={K:>3} {vname:<26} fwd={rec.get('fwd_mean_ms', nan):9.3f} ms "
                      f"fwd+bwd={rec.get('fwdbwd_mean_ms', nan):9.3f} ms "
                      f"peak={rec.get('fwdbwd_peak_mb', nan):8.0f} MB {rec.get('error', '')}", flush=True)
        del fns
        print(f"  K={K:>3} rel. max err: fused={err:.2e} separate={err_sep:.2e}", flush=True)
        del variants
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    return rows


SWEEPS = {  # name: (dims, shape N,[Z],H,W,C, dtype, stride, dense-conv Ks)
    "2d_fp16": (2, (64, 256, 256, 64), "fp16", 1, ()),
    "2d_fp16_s2": (2, (64, 256, 256, 64), "fp16", 2, ()),
    "2d_fp32": (2, (32, 256, 256, 64), "fp32", 1, ()),
    "2d_bf16": (2, (64, 256, 256, 64), "bf16", 1, ()),
    "3d_fp16": (3, (4, 128, 128, 128, 64), "fp16", 1, (3, 5, 7, 9)),
    "3d_fp32": (3, (2, 128, 128, 128, 64), "fp32", 1, (3, 5, 7, 9)),
}


def main():
    global FLUSH
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sweep", nargs="+", default=list(SWEEPS), choices=list(SWEEPS))
    p.add_argument("--ks", type=int, nargs="+", default=list(KS))
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--no-screen", dest="screen", action="store_false",
                   help="3D: fully benchmark every PyTorch variant instead of screening")
    p.add_argument("--only", nargs="+", default=None,
                   help="benchmark only these variants and merge them into the existing CSVs")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    if args.warmup < 20 or not 50 <= args.iters <= 100:
        p.error("protocol requires --warmup >= 20 and 50 <= --iters <= 100")

    FLUSH = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "l2_flush_mb": 128, "warmup": args.warmup, "iters": args.iters,
            "compile": args.compile, "screen_3d": args.screen}
    print(meta)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    for name in args.sweep:
        dims, shape, dt, S, dense = SWEEPS[name]
        rows = run_sweep(name, dims, shape, DTYPES[dt], args.ks, S, args, dense)
        path = args.out / f"{name}.csv"
        if args.only and path.exists():  # replace only the re-run (K, variant) rows
            with open(path, newline="") as f:
                old = list(csv.DictReader(f))
            fresh = {(str(r["K"]), r["variant"]) for r in rows}
            rows = [r for r in old if (r["K"], r["variant"]) not in fresh] + rows
            rows.sort(key=lambda r: int(r["K"]))
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
