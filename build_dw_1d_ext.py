from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths, load

ROOT = Path(__file__).resolve().parent
DEFAULT_BUILD_DIR = ROOT / ".torch_build" / "flash_depthwise_ext"
DEFAULT_OUTPUT = DEFAULT_BUILD_DIR / "flash_depthwise_ext.so"
DEFAULT_CUDA_FLAGS = [
    "-O3",
    "--use_fast_math",
    "-arch=sm_89",
    "-DUSE_CUDA",
    "--threads",
    "0",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the flash_depthwise CUDA extension with PyTorch's extension loader."
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="Directory where Ninja files and object files are written.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete the build directory before compiling.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Override Ninja parallelism via MAX_JOBS.",
    )
    parser.add_argument(
        "--k-min",
        type=int,
        default=3,
        help="Minimum K (odd).",
    )
    parser.add_argument(
        "--k-max",
        type=int,
        default=127,
        help="Maximum K (odd).",
    )
    parser.add_argument(
        "--c-step",
        type=int,
        default=32,
        help="Channel step (multiple of 32).",
    )
    parser.add_argument(
        "--c-max",
        type=int,
        default=128,
        help="Maximum channels (multiple of 32).",
    )
    parser.add_argument(
        "--s-values",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4],
        help="Stride values to support.",
    )
    parser.add_argument(
        "--show-env",
        action="store_true",
        help="Print the active torch/CUDA build environment before compiling.",
    )
    parser.add_argument(
        "--print-output",
        action="store_true",
        help="Print the expected shared-library path before compiling.",
    )
    return parser.parse_args()


def show_env(build_dir: Path) -> None:
    print(f"python: {os.sys.executable}")
    print(f"torch: {torch.__version__}")
    print(f"torch cuda: {torch.version.cuda}")
    print(f"build dir: {build_dir}")
    print("include paths:")
    for path in include_paths():
        print(f"  {path}")
    print("library paths:")
    for path in library_paths():
        print(f"  {path}")
    print("cuda flags:")
    for flag in DEFAULT_CUDA_FLAGS:
        print(f"  {flag}")


def main() -> None:
    args = parse_args()
    build_dir = args.build_dir.resolve()

    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)

    build_dir.mkdir(parents=True, exist_ok=True)

    if args.max_jobs is not None:
        os.environ["MAX_JOBS"] = str(args.max_jobs)

    if args.show_env:
        show_env(build_dir)

    if args.print_output:
        print(f"output: {build_dir / 'flash_depthwise_ext.so'}")

    import importlib.util
    import sys

    _gen_slices_spec = importlib.util.spec_from_file_location(
        "gen_slices", ROOT / "gen_slices.py"
    )
    gen_slices = importlib.util.module_from_spec(_gen_slices_spec)
    sys.modules["gen_slices"] = (
        gen_slices  # dataclass() needs sys.modules[cls.__module__]
    )
    _gen_slices_spec.loader.exec_module(gen_slices)
    gen_slices.main(
        k_min=args.k_min,
        k_max=args.k_max,
        c_step=args.c_step,
        c_max=args.c_max,
        s_values=args.s_values,
    )

    sources = [str(ROOT / "csrc" / "dw_1d_ext.cu")]
    sources += sorted(str(p) for p in (ROOT / "slices").glob("slice_*.cu"))

    load(
        name="flash_depthwise_ext",
        sources=sources,
        extra_cuda_cflags=DEFAULT_CUDA_FLAGS,
        build_directory=str(build_dir),
        verbose=True,
        is_python_module=False,
        keep_intermediates=True,
    )


if __name__ == "__main__":
    main()
