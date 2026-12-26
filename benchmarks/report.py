"""Summarize protocol_bench.py CSVs into Markdown tables and plots.

Best PyTorch is the fastest `pytorch`-group variant at each K, chosen separately for
Fwd and Fwd+Bwd. Speedup = best PyTorch time / FlashDepthwise time.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS = {"fd_separate": "FlashDepthwise (Separate)", "fd_fused": "FlashDepthwise (L2-Slab Fused)"}
OURS_3D = {"fd_separate": "FlashDepthwise (Separate W,H,Z)", "fd_fused": "FlashDepthwise (Fused W→H + Z)"}


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    by_k = defaultdict(dict)
    for r in rows:
        for key in list(r):
            try:
                r[key] = float(r[key]) if key.endswith(("_ms", "_mb")) or key.startswith("rel_err") else r[key]
            except ValueError:
                r[key] = float("nan")
        by_k[int(r["K"])][r["variant"]] = r
    return rows, dict(sorted(by_k.items()))


def best(variants, group, metric):
    cands = [(v[metric], name) for name, v in variants.items()
             if v["group"] == group and isinstance(v.get(metric), float) and v[metric] == v[metric]]
    return min(cands) if cands else (float("nan"), "-")


def fmt(x, nd=3):
    return "-" if x != x else f"{x:,.{nd}f}"


def table(name, by_k, metric, is3d):
    labels = OURS_3D if is3d else OURS
    has_dense = any(v["group"] == "dense" for vs in by_k.values() for v in vs.values())
    head = ["K", "Best PyTorch (ms)", "PyTorch variant"]
    for lab in labels.values():
        head += [f"{lab} (ms)", "Speedup"]
    if has_dense:
        head += ["Dense nn.Conv3d (ms)", "Fused vs dense"]
    lines = [f"| {' | '.join(head)} |", "|" + "---:|" * len(head)]
    for K, vs in by_k.items():
        pt, pt_name = best(vs, "pytorch", metric)
        cells = [str(K), fmt(pt), f"`{pt_name}`"]
        for key in labels:
            t = vs.get(key, {}).get(metric, float("nan"))
            cells += [fmt(t), f"{pt / t:.2f}x" if t == t and pt == pt else "-"]
        if has_dense:
            d, _ = best(vs, "dense", metric)
            t = vs.get("fd_fused", {}).get(metric, float("nan"))
            cells += [fmt(d), f"{d / t:.2f}x" if d == d else "-"]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def mem_table(by_k, is3d):
    labels = OURS_3D if is3d else OURS
    head = ["K", "Best-PyTorch variant peak (MB)"] + [f"{lab} peak (MB)" for lab in labels] + ["Fused saving"]
    lines = [f"| {' | '.join(head)} |", "|" + "---:|" * len(head)]
    for K, vs in by_k.items():
        _, pt_name = best(vs, "pytorch", "fwdbwd_mean_ms")
        pt_mem = vs[pt_name]["fwdbwd_peak_mb"] if pt_name in vs else float("nan")
        mems = [vs.get(k, {}).get("fwdbwd_peak_mb", float("nan")) for k in labels]
        lines.append(f"| {K} | {fmt(pt_mem, 0)} (`{pt_name}`) | "
                     + " | ".join(fmt(m, 0) for m in mems)
                     + f" | {pt_mem / mems[-1]:.2f}x |")
    return "\n".join(lines)


def plot(name, by_k, out, is3d):
    labels = OURS_3D if is3d else OURS
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in zip(axes, ("fwd_mean_ms", "fwdbwd_mean_ms"), ("Forward", "Forward + Backward")):
        ks = list(by_k)
        ax.plot(ks, [best(by_k[k], "pytorch", metric)[0] for k in ks], "o-", label="Best PyTorch")
        for key, lab in labels.items():
            ax.plot(ks, [by_k[k].get(key, {}).get(metric, float("nan")) for k in ks], "s-", label=lab)
        dense = [(k, best(by_k[k], "dense", metric)[0]) for k in ks]
        dense = [(k, t) for k, t in dense if t == t]
        if dense:
            ax.plot(*zip(*dense), "^--", label="Dense depthwise nn.Conv3d (best layout)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Kernel size K")
        ax.set_ylabel("Time (ms, log)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    r = next(iter(next(iter(by_k.values())).values()))
    fig.suptitle(f"{name}: shape {r['shape']} ({r['dtype']}, S={r['S']})")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def plot_mem(name, by_k, out, is3d):
    labels = OURS_3D if is3d else OURS
    ks = list(by_k)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    pt = []
    for k in ks:
        _, v = best(by_k[k], "pytorch", "fwdbwd_mean_ms")
        pt.append(by_k[k].get(v, {}).get("fwdbwd_peak_mb", float("nan")))
    ax.plot(ks, pt, "o-", label="Best PyTorch (fastest variant)")
    for key, lab in labels.items():
        ax.plot(ks, [by_k[k].get(key, {}).get("fwdbwd_peak_mb", float("nan")) for k in ks], "s-", label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Kernel size K")
    ax.set_ylabel("Peak extra memory, Fwd+Bwd (MB)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    r = next(iter(next(iter(by_k.values())).values()))
    ax.set_title(f"{name}: shape {r['shape']} ({r['dtype']})")
    fig.tight_layout()
    fig.savefig(out / f"{name}_mem.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    md = ["# FlashDepthwise benchmark results\n"]
    meta = args.results / "meta.json"
    if meta.exists():
        md.append(f"Environment: `{meta.read_text().strip()}`\n")
    order = ["2d_fp16", "2d_fp16_s2", "2d_fp32", "2d_bf16", "3d_fp16", "3d_fp32"]
    for csv_path in sorted((p for p in args.results.glob("*.csv") if p.stem in order),
                           key=lambda p: order.index(p.stem)):
        name = csv_path.stem
        rows, by_k = load(csv_path)
        is3d = name.startswith("3d")
        r = rows[0]
        md.append(f"## {name} — shape (N,[Z],H,W,C) = {r['shape']}, {r['dtype']}, stride {r['S']}\n")
        md.append(f"![{name}]({name}.png)\n")
        for metric, title in (("fwd_mean_ms", "Forward"), ("fwdbwd_mean_ms", "Forward + Backward")):
            md.append(f"### {title}\n\n{table(name, by_k, metric, is3d)}\n")
        md.append(f"### Peak extra memory during Forward + Backward\n\n![{name} memory]({name}_mem.png)\n\n"
                  f"{mem_table(by_k, is3d)}\n")
        errs = [(k, vs["fd_fused"]["rel_err_fused"], vs["fd_fused"]["rel_err_separate"])
                for k, vs in by_k.items() if "fd_fused" in vs]
        md.append("Forward max relative error vs PyTorch (fused / separate): "
                  + ", ".join(f"K={k}: {a:.1e} / {b:.1e}" for k, a, b in errs) + "\n")
        failed = [f"{r['variant']}@K={r['K']}: {r['error']}" for r in rows if r.get("error")]
        if failed:
            md.append("Failed variants: " + "; ".join(failed) + "\n")
        plot(name, by_k, args.results, is3d)
        plot_mem(name, by_k, args.results, is3d)
    (args.results / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
