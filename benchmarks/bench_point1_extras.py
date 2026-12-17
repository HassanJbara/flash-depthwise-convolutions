"""Extra benchmarks and roofline calculations for ICML review Point 1.

Modes:
  * roofline  : CPU-only parser of L4 & A100 RESULTS markdowns; computes ideal HBM
                traffic, HBM floor (ms), achieved GB/s, and % of peak HBM bandwidth.
  * crossover : Empirically validates dense nn.Conv vs. FlashDepthwise (+ 1x1 pointwise)
                across C and K in 2D and 3D (Eq. 6 validation).
  * shapes    : Sweeps spatial grid D and channel count C for FlashDepthwise vs. PyTorch.
  * external  : Benchmarks optional external custom kernels (RepLKNet implicit GEMM,
                FlashFFTConv) if installed in the environment.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_L4_MD = REPO_ROOT / "RESULTS.markdown"
DEFAULT_A100_MD = (
    REPO_ROOT.parent
    / "flash-depthwise-convolutions"
    / "benchmarks"
    / "results"
    / "a100"
    / "RESULTS.md"
)

DTYPE_BYTES = {
    "float16": 2,
    "fp16": 2,
    "bfloat16": 2,
    "bf16": 2,
    "float32": 4,
    "fp32": 4,
}


# ---------------------------------------------------------------------------
# Mode 1: Roofline bandwidth utilization (CPU-only)
# ---------------------------------------------------------------------------

def _parse_md_num(cell: str) -> float:
    cell = cell.strip()
    if not cell or cell == "-":
        return float("nan")
    m = re.match(r"^([0-9,]+(?:\.[0-9]+)?)", cell)
    return float(m.group(1).replace(",", "")) if m else float("nan")


def _parse_results_md(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"^##\s+", text, flags=re.MULTILINE)[1:]
    parsed = []
    hdr_re = re.compile(
        r"^(\S+)\s+—\s+shape\s+\([^)]+\)\s*=\s*([0-9x]+),\s*(\w+),\s*stride\s+(\d+)"
    )
    for sec in sections:
        lines = sec.splitlines()
        m = hdr_re.match(lines[0].strip())
        if not m:
            continue
        sweep_name = m.group(1)
        shape = tuple(int(x) for x in m.group(2).split("x"))
        dtype = m.group(3)
        stride = int(m.group(4))
        subsecs = re.split(r"^###\s+", sec, flags=re.MULTILINE)[1:]
        fwd_rows = []
        for sub in subsecs:
            sub_lines = [ln.strip() for ln in sub.splitlines() if ln.strip()]
            if not sub_lines or sub_lines[0] != "Forward":
                continue
            tbl = [ln for ln in sub_lines if ln.startswith("|")]
            if len(tbl) < 3:
                continue
            headers = [h.strip() for h in tbl[0].strip("|").split("|")]
            for rline in tbl[2:]:
                cells = [c.strip() for c in rline.strip("|").split("|")]
                fwd_rows.append(dict(zip(headers, cells)))
        parsed.append(
            {
                "sweep": sweep_name,
                "shape": shape,
                "dtype": dtype,
                "stride": stride,
                "fwd_rows": fwd_rows,
            }
        )
    return parsed


def _ideal_fwd_bytes(shape: tuple[int, ...], dtype: str, stride: int) -> tuple[int, int]:
    """Return (separate_bytes, fused_bytes) for one forward multi-axis call."""
    elem_bytes = DTYPE_BYTES[dtype]
    if len(shape) == 4:
        n, h, w, c = shape
        w_out = (w - 1) // stride + 1
        h_out = (h - 1) // stride + 1
        b_in = n * h * w * c * elem_bytes
        b_mid = n * h * w_out * c * elem_bytes
        b_out = n * h_out * w_out * c * elem_bytes
        sep_bytes = b_in + 2 * b_mid + b_out
        fus_bytes = b_in + b_out
    elif len(shape) == 5:
        n, z, h, w, c = shape
        w_out = (w - 1) // stride + 1
        h_out = (h - 1) // stride + 1
        z_out = (z - 1) // stride + 1
        b_in = n * z * h * w * c * elem_bytes
        b_mid1 = n * z * h * w_out * c * elem_bytes
        b_mid2 = n * z * h_out * w_out * c * elem_bytes
        b_out = n * z_out * h_out * w_out * c * elem_bytes
        sep_bytes = b_in + 2 * b_mid1 + 2 * b_mid2 + b_out
        fus_bytes = b_in + 2 * b_mid2 + b_out
    else:
        raise ValueError(f"Unsupported shape rank: {shape}")
    return sep_bytes, fus_bytes


def run_roofline(l4_md: Path, a100_md: Path, out_csv: Path | None) -> None:
    gpus = [
        ("NVIDIA L4", 300.0, l4_md),
        ("NVIDIA A100-40GB", 1555.0, a100_md),
    ]
    all_rows = []
    for gpu_name, peak_gbs, md_path in gpus:
        if not md_path.exists():
            print(f"[skip] {gpu_name}: markdown not found at {md_path}")
            continue
        print(f"\n=== {gpu_name} (Peak HBM BW = {peak_gbs:.0f} GB/s) [{md_path.name}] ===")
        sweeps = _parse_results_md(md_path)
        for sw in sweeps:
            sep_bytes, fus_bytes = _ideal_fwd_bytes(sw["shape"], sw["dtype"], sw["stride"])
            sep_floor_ms = (sep_bytes / (peak_gbs * 1e9)) * 1e3
            fus_floor_ms = (fus_bytes / (peak_gbs * 1e9)) * 1e3
            is3d = len(sw["shape"]) == 5
            sep_col = (
                "FlashDepthwise (Separate W,H,Z) (ms)"
                if is3d
                else "FlashDepthwise (Separate) (ms)"
            )
            fus_col = (
                "FlashDepthwise (Fused W→H + Z) (ms)"
                if is3d
                else "FlashDepthwise (L2-Slab Fused) (ms)"
            )
            print(
                f"\n-- {sw['sweep']} (shape={'x'.join(map(str, sw['shape']))}, "
                f"{sw['dtype']}, S={sw['stride']}) | "
                f"HBM floor: Sep={sep_floor_ms:.3f} ms, Fused={fus_floor_ms:.3f} ms --"
            )
            print(
                "|   K | Sep (ms) | Sep GB/s (% Peak) | Fused (ms) | Fused GB/s (% Peak) |"
            )
            print(
                "|----:|---------:|------------------:|-----------:|--------------------:|"
            )
            for row in sw["fwd_rows"]:
                k = int(row["K"])
                sep_ms = _parse_md_num(row[sep_col])
                fus_ms = _parse_md_num(row[fus_col])
                sep_gbs = (sep_bytes / (sep_ms * 1e-3)) / 1e9
                fus_gbs = (fus_bytes / (fus_ms * 1e-3)) / 1e9
                sep_pct = 100.0 * sep_gbs / peak_gbs
                fus_pct = 100.0 * fus_gbs / peak_gbs
                print(
                    f"| {k:>3} | {sep_ms:8.3f} | {sep_gbs:7.1f} ({sep_pct:5.1f}%) | "
                    f"{fus_ms:10.3f} | {fus_gbs:7.1f} ({fus_pct:5.1f}%) |"
                )
                all_rows.append(
                    {
                        "gpu": gpu_name,
                        "peak_hbm_gbs": peak_gbs,
                        "sweep": sw["sweep"],
                        "shape": "x".join(map(str, sw["shape"])),
                        "dtype": sw["dtype"],
                        "stride": sw["stride"],
                        "K": k,
                        "sep_ideal_bytes": sep_bytes,
                        "sep_floor_ms": round(sep_floor_ms, 4),
                        "sep_ms": sep_ms,
                        "sep_achieved_gbs": round(sep_gbs, 2),
                        "sep_pct_peak": round(sep_pct, 2),
                        "fused_ideal_bytes": fus_bytes,
                        "fused_floor_ms": round(fus_floor_ms, 4),
                        "fused_ms": fus_ms,
                        "fused_logical_gbs": round(fus_gbs, 2),
                        "fused_pct_peak": round(fus_pct, 2),
                    }
                )
    if out_csv and all_rows:
        out_path = out_csv if out_csv.suffix == ".csv" else out_csv / "roofline_summary.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nWrote {out_path}")


# ---------------------------------------------------------------------------
# Shared CUDA benchmark helpers (matching protocol_bench.py)
# ---------------------------------------------------------------------------

def _import_cuda_deps():
    import torch
    import torch.nn as nn

    # Avoid shadowing installed wheel if invoked inside flash-depthwise source tree.
    fd_src = str((REPO_ROOT.parent / "flash-depthwise-convolutions").resolve())
    sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != fd_src]
    from flash_depthwise import dw_1d, dw_1d_fused

    torch.backends.cudnn.benchmark = True
    return torch, nn, dw_1d, dw_1d_fused


def _bench_cuda(torch, flush, fn, warmup=20, iters=100, slow_ms=150.0):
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
    return {
        "mean_ms": mean,
        "median_ms": times[len(times) // 2],
        "std_ms": std,
        "iters": iters,
    }


def _peak_mem_mb(torch, fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def _make_fns(torch, fwd, leaves):
    go = []

    def fwd_only():
        with torch.no_grad():
            return fwd()

    def step():
        if not go:
            go.append(torch.randn_like(fwd_only()))
        torch.autograd.grad(fwd(), leaves, grad_outputs=go[0])

    return fwd_only, step


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def _fd_chain(dw_1d, dw_1d_fused, dims: int, x, ws: list, fused: bool, stride: int = 1):
    if dims == 2:
        if fused:
            return dw_1d_fused(x, ws[0], ws[1], False, stride, stride)
        return dw_1d(dw_1d(x, ws[0], 0, False, stride), ws[1], 1, False, stride)
    if fused:
        return dw_1d(dw_1d_fused(x, ws[0], ws[1], True, stride, stride), ws[2], 2, True, stride)
    return dw_1d(
        dw_1d(dw_1d(x, ws[0], 0, True, stride), ws[1], 1, True, stride),
        ws[2],
        2,
        True,
        stride,
    )


def _pytorch_variants(torch, nn, dims: int, x_nhwc, taps: list, K: int, stride: int = 1):
    C = x_nhwc.shape[-1]
    dtype = x_nhwc.dtype
    perm = (0, 3, 1, 2) if dims == 2 else (0, 4, 1, 2, 3)
    mf = torch.channels_last if dims == 2 else torch.channels_last_3d
    x_nc = x_nhwc.permute(*perm).contiguous().requires_grad_(True)
    x_cl = x_nhwc.permute(*perm).detach().requires_grad_(True)
    Conv = nn.Conv2d if dims == 2 else nn.Conv3d
    f_conv = nn.functional.conv2d if dims == 2 else nn.functional.conv3d

    variants = {}
    for tag, xin, fmt in (("pt_nchw", x_nc, None), ("pt_channels_last", x_cl, mf)):
        convs = []
        for axis, w in enumerate(taps):
            ks, st, pad = [1] * dims, [1] * dims, [0] * dims
            ks[dims - 1 - axis], st[dims - 1 - axis], pad[dims - 1 - axis] = K, stride, K // 2
            conv = Conv(C, C, tuple(ks), stride=tuple(st), padding=tuple(pad), groups=C, bias=False)
            conv = conv.to(device="cuda", dtype=dtype)
            with torch.no_grad():
                conv.weight.copy_(w.t().reshape(conv.weight.shape))
            if fmt is not None:
                conv = conv.to(memory_format=fmt)
            convs.append(conv)
        seq = nn.Sequential(*convs)
        params = [c.weight for c in convs]
        variants[tag] = (lambda s=seq, x=xin: s(x), [xin, *params])

    ws_t = [
        t.t().reshape(C, 1, *([1] * (dims - 1)), K).detach().contiguous().requires_grad_(True)
        for t in taps
    ]
    st_w = (1,) * (dims - 1) + (stride,)
    pad_w = (0,) * (dims - 1) + (K // 2,)

    def fwd_t(x=x_nc):
        for axis, w in enumerate(ws_t):
            d = x.dim() - 1 - axis
            if axis:
                x = x.transpose(d, -1)
            x = f_conv(x, w, stride=st_w, padding=pad_w, groups=C)
            if axis:
                x = x.transpose(d, -1)
        return x

    variants["pt_nchw_transpose"] = (fwd_t, [x_nc, *ws_t])
    return variants


# ---------------------------------------------------------------------------
# Mode 2: Dense vs. Separable (+ 1x1 pointwise) crossover (Eq. 6 validation)
# ---------------------------------------------------------------------------

def run_crossover(args) -> None:
    torch, nn, dw_1d, dw_1d_fused = _import_cuda_deps()
    flush = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    dtype = torch.float16
    out_dir = args.out or (REPO_ROOT / "results_extras")

    for dims in args.dims:
        shape_base = (32, 256, 256) if dims == 2 else (2, 128, 128, 128)
        Conv = nn.Conv2d if dims == 2 else nn.Conv3d
        perm = (0, 3, 1, 2) if dims == 2 else (0, 4, 1, 2, 3)
        mf = torch.channels_last if dims == 2 else torch.channels_last_3d
        rows = []
        print(f"\n===== Crossover {dims}D (shape={shape_base}, FP16) =====", flush=True)

        for C in args.cs:
            shape = (*shape_base, C)
            x = torch.randn(*shape, device="cuda", dtype=dtype)
            x_nc = x.permute(*perm).contiguous().requires_grad_(True)
            x_cl = x.permute(*perm).detach().requires_grad_(True)

            for K in args.ks:
                taps = [
                    (torch.randn(K, C, device="cuda", dtype=dtype) / math.sqrt(K)).requires_grad_(True)
                    for _ in range(dims)
                ]
                xo = x.detach().requires_grad_(True)
                pw = nn.Linear(C, C, bias=False).to(device="cuda", dtype=dtype)

                candidates = {
                    "fd_sep": (
                        lambda xo=xo, taps=taps: _fd_chain(dw_1d, dw_1d_fused, dims, xo, taps, False),
                        [xo, *taps],
                    ),
                    "fd_sep_pw": (
                        lambda xo=xo, taps=taps, pw=pw: pw(
                            _fd_chain(dw_1d, dw_1d_fused, dims, xo, taps, False)
                        ),
                        [xo, *taps, pw.weight],
                    ),
                    "fd_fused": (
                        lambda xo=xo, taps=taps: _fd_chain(dw_1d, dw_1d_fused, dims, xo, taps, True),
                        [xo, *taps],
                    ),
                    "fd_fused_pw": (
                        lambda xo=xo, taps=taps, pw=pw: pw(
                            _fd_chain(dw_1d, dw_1d_fused, dims, xo, taps, True)
                        ),
                        [xo, *taps, pw.weight],
                    ),
                }
                for tag, xin, fmt in (("dense_nchw", x_nc, None), ("dense_cl", x_cl, mf)):
                    conv = Conv(C, C, K, padding=K // 2, bias=False).to(device="cuda", dtype=dtype)
                    if fmt is not None:
                        conv = conv.to(memory_format=fmt)
                    candidates[tag] = (lambda c=conv, xi=xin: c(xi), [xi, conv.weight])

                for vname, (fwd, leaves) in candidates.items():
                    rec = {
                        "dims": dims,
                        "shape": "x".join(map(str, shape)),
                        "C": C,
                        "K": K,
                        "variant": vname,
                    }
                    try:
                        fwd_only, step = _make_fns(torch, fwd, leaves)
                        f_res = _bench_cuda(torch, flush, fwd_only, args.warmup, args.iters)
                        b_res = _bench_cuda(torch, flush, step, args.warmup, args.iters)
                        rec["fwd_ms"] = round(f_res["mean_ms"], 4)
                        rec["fwdbwd_ms"] = round(b_res["mean_ms"], 4)
                        rec["peak_mb"] = round(_peak_mem_mb(torch, step), 1)
                    except torch.OutOfMemoryError:
                        rec["error"] = "OOM"
                    except Exception as e:
                        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    rows.append(rec)
                    print(
                        f"  C={C:>3} K={K:>2} {vname:<14} "
                        f"fwd={rec.get('fwd_ms', float('nan')):8.3f} ms  "
                        f"fwdbwd={rec.get('fwdbwd_ms', float('nan')):8.3f} ms  "
                        f"{rec.get('error', '')}",
                        flush=True,
                    )
                    torch.cuda.empty_cache()

        _write_csv(out_dir / f"crossover_{dims}d.csv", rows)


# ---------------------------------------------------------------------------
# Mode 3: Spatial extent (D) and channel (C) sweep
# ---------------------------------------------------------------------------

def _pick_batch_for_min_bytes(spatial_elems: int, C: int, elem_bytes: int, min_mb: int = 128) -> int:
    plane_bytes = spatial_elems * C * elem_bytes
    return max(1, math.ceil((min_mb * 2**20) / plane_bytes))


def run_shapes(args) -> None:
    torch, nn, dw_1d, dw_1d_fused = _import_cuda_deps()
    flush = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    dtype = torch.float16
    out_dir = args.out or (REPO_ROOT / "results_extras")

    for dims in args.dims:
        d_list = (64, 128, 256) if dims == 2 else (32, 64, 128)
        rows = []
        print(f"\n===== Shape/Channel Sweep {dims}D (FP16) =====", flush=True)

        for D in d_list:
            for C in args.cs:
                N = _pick_batch_for_min_bytes(D**dims, C, 2, min_mb=128)
                shape = (N, D, D, C) if dims == 2 else (N, D, D, D, C)
                x = torch.randn(*shape, device="cuda", dtype=dtype)

                for K in args.ks:
                    taps = [
                        (torch.randn(K, C, device="cuda", dtype=dtype) / math.sqrt(K)).requires_grad_(True)
                        for _ in range(dims)
                    ]
                    xo = x.detach().requires_grad_(True)
                    variants = {
                        "fd_sep": (
                            lambda xo=xo, taps=taps: _fd_chain(dw_1d, dw_1d_fused, dims, xo, taps, False),
                            [xo, *taps],
                        ),
                        "fd_fused": (
                            lambda xo=xo, taps=taps: _fd_chain(dw_1d, dw_1d_fused, dims, xo, taps, True),
                            [xo, *taps],
                        ),
                    }
                    variants.update(_pytorch_variants(torch, nn, dims, x, taps, K))

                    for vname, (fwd, leaves) in variants.items():
                        rec = {
                            "dims": dims,
                            "N": N,
                            "D": D,
                            "C": C,
                            "K": K,
                            "shape": "x".join(map(str, shape)),
                            "variant": vname,
                        }
                        try:
                            fwd_only, step = _make_fns(torch, fwd, leaves)
                            f_res = _bench_cuda(torch, flush, fwd_only, args.warmup, args.iters)
                            b_res = _bench_cuda(torch, flush, step, args.warmup, args.iters)
                            rec["fwd_ms"] = round(f_res["mean_ms"], 4)
                            rec["fwdbwd_ms"] = round(b_res["mean_ms"], 4)
                            rec["peak_mb"] = round(_peak_mem_mb(torch, step), 1)
                        except torch.OutOfMemoryError:
                            rec["error"] = "OOM"
                        except Exception as e:
                            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                        rows.append(rec)
                        print(
                            f"  D={D:>3} C={C:>3} N={N:>3} K={K:>2} {vname:<18} "
                            f"fwd={rec.get('fwd_ms', float('nan')):8.3f} ms  "
                            f"fwdbwd={rec.get('fwdbwd_ms', float('nan')):8.3f} ms  "
                            f"{rec.get('error', '')}",
                            flush=True,
                        )
                        torch.cuda.empty_cache()

        _write_csv(out_dir / f"shapes_{dims}d.csv", rows)


# ---------------------------------------------------------------------------
# Mode 4: Optional external custom large-kernel baselines (2D FP16)
# ---------------------------------------------------------------------------

def run_external(args) -> None:
    torch, nn, dw_1d, dw_1d_fused = _import_cuda_deps()
    out_dir = args.out or (REPO_ROOT / "results_extras")

    has_replk = False
    try:
        from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM  # type: ignore

        has_replk = True
    except ImportError:
        DepthWiseConv2dImplicitGEMM = None

    has_fft = False
    try:
        from flashfftconv import FlashFFTConv  # type: ignore

        has_fft = True
    except ImportError:
        FlashFFTConv = None

    if not has_replk and not has_fft:
        print(
            "No external custom large-kernel package detected.\n"
            "Optional installs (not required):\n"
            "  * RepLKNet iGEMM: https://github.com/MegEngine/RepLKNet (depthwise_conv2d_implicit_gemm)\n"
            "  * FlashFFTConv  : pip install flashfftconv\n"
            "Re-run --mode external once installed."
        )
        return

    flush = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    shape = (64, 256, 256, 64)
    dtype = torch.float16
    C = shape[-1]
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    x_nc = x.permute(0, 3, 1, 2).contiguous().requires_grad_(True)
    rows = []

    for K in args.ks:
        taps = [
            (torch.randn(K, C, device="cuda", dtype=dtype) / math.sqrt(K)).requires_grad_(True)
            for _ in range(2)
        ]
        xo = x.detach().requires_grad_(True)
        variants = {
            "fd_sep": (
                lambda xo=xo, taps=taps: _fd_chain(dw_1d, dw_1d_fused, 2, xo, taps, False),
                [xo, *taps],
            ),
            "fd_fused": (
                lambda xo=xo, taps=taps: _fd_chain(dw_1d, dw_1d_fused, 2, xo, taps, True),
                [xo, *taps],
            ),
        }
        if has_replk and K <= 31:
            mod = DepthWiseConv2dImplicitGEMM(C, K, bias=False).to(device="cuda", dtype=dtype)
            variants["replk_igemm_2d"] = (lambda m=mod, xi=x_nc: m(xi), [x_nc, mod.weight])
        if has_fft:
            # 2D causal/circular FFT baseline placeholder over flattened HW or supported API
            print(f"[info] FlashFFTConv detected (K={K}); running 1D-axis FFT benchmark")
            fft_mod = FlashFFTConv(256, dtype=dtype).to("cuda")
            k_w = torch.randn(C, K, device="cuda", dtype=torch.float32, requires_grad=True)
            x_flat = x.reshape(-1, C, 256).contiguous().requires_grad_(True)
            variants["flashfftconv_w_only"] = (
                lambda m=fft_mod, xf=x_flat, kw=k_w: m(xf, kw),
                [x_flat, k_w],
            )

        for vname, (fwd, leaves) in variants.items():
            rec = {"K": K, "shape": "x".join(map(str, shape)), "variant": vname}
            try:
                fwd_only, step = _make_fns(torch, fwd, leaves)
                rec["fwd_ms"] = round(_bench_cuda(torch, flush, fwd_only, args.warmup, args.iters)["mean_ms"], 4)
                rec["fwdbwd_ms"] = round(_bench_cuda(torch, flush, step, args.warmup, args.iters)["mean_ms"], 4)
                rec["peak_mb"] = round(_peak_mem_mb(torch, step), 1)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            rows.append(rec)
            print(
                f"  K={K:>3} {vname:<22} fwd={rec.get('fwd_ms', float('nan')):8.3f} ms  "
                f"fwdbwd={rec.get('fwdbwd_ms', float('nan')):8.3f} ms  {rec.get('error', '')}",
                flush=True,
            )
            torch.cuda.empty_cache()

    _write_csv(out_dir / "external_2d_fp16.csv", rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--mode",
        required=True,
        choices=("roofline", "crossover", "shapes", "external"),
    )
    p.add_argument("--l4-md", type=Path, default=DEFAULT_L4_MD)
    p.add_argument("--a100-md", type=Path, default=DEFAULT_A100_MD)
    p.add_argument("--dims", type=int, nargs="+", default=[2, 3], choices=(2, 3))
    p.add_argument("--cs", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--ks", type=int, nargs="+", default=None)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.mode == "roofline":
        run_roofline(args.l4_md, args.a100_md, args.out)
        return
    if args.mode == "crossover":
        args.ks = args.ks or [3, 5, 7, 9, 15, 31]
        run_crossover(args)
    elif args.mode == "shapes":
        args.ks = args.ks or [7, 31]
        run_shapes(args)
    elif args.mode == "external":
        args.ks = args.ks or [7, 15, 31, 63, 127]
        run_external(args)


if __name__ == "__main__":
    main()
