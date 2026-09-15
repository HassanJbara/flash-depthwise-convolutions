import importlib.util
import sys
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
torch_version = torch.__version__.replace(".", "").split("+")[0]
cuda_version = torch.version.cuda.replace(".", "")

# setup.py's cwd isn't guaranteed to be on sys.path when pip execs it as a build-backend
# string (not `python setup.py ...`), so a plain `import gen_slices` fails there; load it
# by explicit file path instead.
_gen_slices_spec = importlib.util.spec_from_file_location(
    "gen_slices", ROOT / "gen_slices.py"
)
gen_slices = importlib.util.module_from_spec(_gen_slices_spec)
sys.modules["gen_slices"] = gen_slices  # dataclass() needs sys.modules[cls.__module__]
_gen_slices_spec.loader.exec_module(gen_slices)
gen_slices.main()  # regenerate slices/slice_*.cu + kernels/*_slices.gen.cuh before every build

sources = ["csrc/dw_1d_ext.cu"] + sorted(
    str(p.relative_to(ROOT)) for p in (ROOT / "slices").glob("slice_*.cu")
)

ext_modules = [
    CUDAExtension(
        name="flash_depthwise._C",
        version=f"0.1.0+torch{torch_version}+cu{cuda_version}",
        sources=sources,
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": [
                "-O3",
                "--use_fast_math",
                # Let TORCH_CUDA_ARCH_LIST control architectures at build time.
            ],
        },
    )
]

setup(
    name="flash-depthwise",
    version="0.1.0",
    packages=["flash_depthwise"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    zip_safe=False,
)
