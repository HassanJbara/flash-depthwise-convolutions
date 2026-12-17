"""Single-invocation target for NVIDIA Nsight Compute (`ncu`) profiling on L4."""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
FD_SRC = str((REPO_ROOT.parent / "flash-depthwise-convolutions").resolve())
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != FD_SRC]

from flash_depthwise import dw_1d, dw_1d_fused  # noqa: E402

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dims", type=int, default=2, choices=(2, 3))
    p.add_argument("--dtype", default="fp16", choices=tuple(DTYPES))
    p.add_argument("--mode", default="separate", choices=("separate", "fused"))
    p.add_argument("--direction", default="fwd", choices=("fwd", "fwdbwd"))
    p.add_argument("--k", type=int, default=31)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--shape", type=int, nargs="+", default=None)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()

    shape = tuple(args.shape) if args.shape else (
        (64, 256, 256, 64) if args.dims == 2 else (4, 128, 128, 128, 64)
    )
    dtype = DTYPES[args.dtype]
    C = shape[-1]
    flush = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")

    x = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=(args.direction == "fwdbwd"))
    ws = [
        (torch.randn(args.k, C, device="cuda", dtype=dtype) / math.sqrt(args.k)).requires_grad_(
            args.direction == "fwdbwd"
        )
        for _ in range(args.dims)
    ]

    def run_once():
        if args.dims == 2:
            if args.mode == "fused":
                return dw_1d_fused(x, ws[0], ws[1], False, args.stride, args.stride)
            return dw_1d(dw_1d(x, ws[0], 0, False, args.stride), ws[1], 1, False, args.stride)
        if args.mode == "fused":
            return dw_1d(
                dw_1d_fused(x, ws[0], ws[1], True, args.stride, args.stride),
                ws[2],
                2,
                True,
                args.stride,
            )
        return dw_1d(
            dw_1d(dw_1d(x, ws[0], 0, True, args.stride), ws[1], 1, True, args.stride),
            ws[2],
            2,
            True,
            args.stride,
        )

    go = torch.randn_like(run_once().detach()) if args.direction == "fwdbwd" else None

    def step():
        if args.direction == "fwd":
            with torch.no_grad():
                return run_once()
        return torch.autograd.grad(run_once(), [x, *ws], grad_outputs=go)

    for _ in range(args.warmup):
        flush.zero_()
        step()
    torch.cuda.synchronize()

    flush.zero_()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push("flash_dw_profile")
    step()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
