"""Single-invocation target for NVIDIA Nsight Compute (`ncu`) profiling."""
from __future__ import annotations

import argparse
import math

import torch

from _common import fd_chain, import_flash_depthwise, make_flush_buffer

dw_1d, dw_1d_fused = import_flash_depthwise()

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
    flush = make_flush_buffer(128)

    x = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=(args.direction == "fwdbwd"))
    ws = [
        (torch.randn(args.k, C, device="cuda", dtype=dtype) / math.sqrt(args.k)).requires_grad_(
            args.direction == "fwdbwd"
        )
        for _ in range(args.dims)
    ]

    def run_once():
        return fd_chain(dw_1d, dw_1d_fused, args.dims, x, ws, args.mode == "fused", args.stride)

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
