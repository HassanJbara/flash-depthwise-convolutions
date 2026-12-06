import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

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

k_min = int(os.environ.get("DW1D_K_MIN", 2))
k_max = int(os.environ.get("DW1D_K_MAX", 128))
k_bucket_size = int(os.environ.get("DW1D_K_BUCKET_SIZE", 8))
c_min = int(os.environ.get("DW1D_C_MIN", 32))
c_step = int(os.environ.get("DW1D_C_STEP", 32))
c_max = int(os.environ.get("DW1D_C_MAX", 256))
s_values = [
    int(s) for s in os.environ.get("DW1D_S_VALUES", "1 2 3 4").replace(",", " ").split()
]
dtypes = [
    t for t in os.environ.get("DW1D_DTYPES", "f32 fp16 bf16").replace(",", " ").split()
]
activations = [
    t for t in os.environ.get("DW1D_ACTIVATIONS", "none").replace(",", " ").split()
]
k_values = gen_slices._parse_k_values(os.environ.get("DW1D_K_VALUES", ""))
causal = gen_slices._parse_causal(os.environ.get("DW1D_CAUSAL", "1"))
gen_slices.main(
    k_min=k_min,
    k_max=k_max,
    c_step=c_step,
    c_max=c_max,
    c_min=c_min,
    s_values=s_values,
    k_bucket_size=k_bucket_size,
    dtypes=dtypes,
    activations=activations,
    causal=causal,
    k_values=k_values,
)

sources = ["csrc/dw_1d_ext.cu"] + sorted(
    str(p.relative_to(ROOT)) for p in (ROOT / "slices").glob("slice_*.cu")
)


class DW1DBuildExtension(BuildExtension):
    def build_extensions(self):
        if sys.platform.startswith("linux"):
            if CUDA_HOME is None:
                raise RuntimeError(
                    "CUDA toolkit not found; set CUDA_HOME to its installation directory"
                )
            script = Path(self.build_temp).resolve() / "cuda_link.ld"
            script.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    str(Path(CUDA_HOME) / "bin" / "nvcc"),
                    "-shared",
                    "--host-linker-script=gen-lcs",
                    "-o",
                    str(script),
                ],
                check=True,
            )
            for extension in self.extensions:
                link_args = list(extension.extra_link_args or [])
                script_arg = f"-Wl,-T,{script}"
                if script_arg in link_args:
                    link_args.remove(script_arg)
                extension.extra_link_args = [*link_args, script_arg]
        super().build_extensions()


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
    cmdclass={"build_ext": DW1DBuildExtension.with_options(use_ninja=True)},
    zip_safe=False,
)
