"""Slab-size (SB) sweep for the fused W->H path vs the separate W-then-H path.

Each SB runs in a fresh subprocess because DW1D_FUSED_SB is read once per process.
Usage: python benchmarks/sb_sweep.py [--out benchmarks/results/sb_sweep.csv]
"""
import argparse, csv, os, subprocess, sys, json

SBS = [0, 1, 2, 4, 8, 16, 32]  # 0 = built-in heuristic
CONFIGS = [  # (dtype, N, D, C); N chosen to keep the tensor ~0.5 GB
    ("float32", 32, 256, 64),
    ("float32", 128, 128, 64),
    ("float16", 64, 256, 64),
    ("float16", 256, 128, 64),
]
KS = [3, 15, 63, 127]


def worker(sb, warmup, iters):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != repo]
    import torch
    import flash_depthwise.ops as ops

    flush = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")

    def bench(fn):
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(iters):
            flush.zero_()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record(); fn(); b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        ts.sort()
        return ts[len(ts) // 2]

    rows = []
    for dt, N, D, C in CONFIGS:
        dtype = getattr(torch, dt)
        x = torch.randn(N, D, D, C, device="cuda", dtype=dtype, requires_grad=True)
        for K in KS:
            ww = torch.randn(K, C, device="cuda", dtype=dtype, requires_grad=True)
            wh = torch.randn(K, C, device="cuda", dtype=dtype, requires_grad=True)
            g = torch.randn_like(x)
            fns = {
                "fused": lambda: ops.dw_1d_fused(x, ww, wh, False, 1, 1),
                "separate": lambda: ops.dw_1d(ops.dw_1d(x, ww, 0, False, 1), wh, 1, False, 1),
            }
            if sb != 0:
                fns.pop("separate")
            for name, f in fns.items():
                def fwd():
                    with torch.no_grad():
                        f()
                def fb():
                    torch.autograd.grad(f(), (x, ww, wh), g)
                torch.cuda.reset_peak_memory_stats()
                rows.append(dict(dtype=dt, N=N, D=D, K=K, variant=name, sb=sb,
                                 fwd_ms=bench(fwd), fwdbwd_ms=bench(fb)))
                print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
            del ww, wh, g
        del x
        torch.cuda.empty_cache()
    print(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/sb_sweep.csv")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--worker", type=int, default=None)
    a = ap.parse_args()
    if a.worker is not None:
        return worker(a.worker, a.warmup, a.iters)
    rows = []
    for sb in SBS:
        env = dict(os.environ)
        env.pop("DW1D_FUSED_SB", None)
        if sb:
            env["DW1D_FUSED_SB"] = str(sb)
        r = subprocess.run([sys.executable, __file__, "--worker", str(sb), "--warmup", str(a.warmup),
                            "--iters", str(a.iters)], env=env, stdout=subprocess.PIPE, check=True, text=True)
        rows += json.loads(r.stdout.strip().splitlines()[-1])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    # pivot: best SB per (dtype, D, K) vs separate
    print(f"{'dtype':8} {'D':>4} {'K':>4} | {'sep fwd':>8} {'sep f+b':>8} | {'heur fwd':>8} {'heur f+b':>8} | best fwd (SB)     best f+b (SB)")
    key = lambda r: (r["dtype"], r["D"], r["K"])
    for k in sorted({key(r) for r in rows}):
        rs = [r for r in rows if key(r) == k]
        sep = next(r for r in rs if r["variant"] == "separate")
        fu = [r for r in rs if r["variant"] == "fused"]
        heur = next(r for r in fu if r["sb"] == 0)
        bf = min(fu, key=lambda r: r["fwd_ms"]); bb = min(fu, key=lambda r: r["fwdbwd_ms"])
        print(f"{k[0]:8} {k[1]:4} {k[2]:4} | {sep['fwd_ms']:8.2f} {sep['fwdbwd_ms']:8.2f} | "
              f"{heur['fwd_ms']:8.2f} {heur['fwdbwd_ms']:8.2f} | {bf['fwd_ms']:7.2f} ({bf['sb']:>2})    "
              f"{bb['fwdbwd_ms']:7.2f} ({bb['sb']:>2})")


if __name__ == "__main__":
    main()
