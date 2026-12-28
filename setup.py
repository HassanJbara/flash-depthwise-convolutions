import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent

def _pack_torch_version(major: int, minor: int, patch: int = 0) -> str:
    """Pack (major, minor, patch) into PyTorch's uint64 TORCH_TARGET_VERSION format:
    [major:8][minor:8][patch:8][abi_tag:40] (see torch/headeronly/version.h).
    """
    packed = (major << 56) | (minor << 48) | (patch << 40)
    return f"{packed:#018x}ULL"


# Target PyTorch 2.10+ Stable ABI (paired with py_limited_api=True for Python 3.10+).
TORCH_TARGET_VERSION = _pack_torch_version(2, 10)

# setup.py's cwd isn't guaranteed to be on sys.path under pep517 isolated builds.
_gen_slices_spec = importlib.util.spec_from_file_location(
    "gen_slices", ROOT / "gen_slices.py"
)
gen_slices = importlib.util.module_from_spec(_gen_slices_spec)
sys.modules["gen_slices"] = gen_slices
_gen_slices_spec.loader.exec_module(gen_slices)


def _configure_max_jobs() -> None:
    """Cap ninja parallelism by RAM (~3 GB/TU) unless MAX_JOBS is already set."""
    if "MAX_JOBS" in os.environ:
        return
    cpus = os.cpu_count() or 1
    try:
        mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        ram_jobs = max(1, int(mem_bytes // (3 * 1024**3)))
        os.environ["MAX_JOBS"] = str(min(cpus, ram_jobs))
    except (AttributeError, ValueError, OSError):
        pass


def _generate_slices() -> list[str]:
    k_min = int(os.environ.get("DW1D_K_MIN", 2))
    k_max = int(os.environ.get("DW1D_K_MAX", 128))
    k_bucket_size = int(os.environ.get("DW1D_K_BUCKET_SIZE", 8))
    c_min = int(os.environ.get("DW1D_C_MIN", 32))
    c_step = int(os.environ.get("DW1D_C_STEP", 32))
    c_max = int(os.environ.get("DW1D_C_MAX", 256))
    s_values = [
        int(s)
        for s in os.environ.get("DW1D_S_VALUES", "1 2 3 4").replace(",", " ").split()
    ]
    dtypes = gen_slices._parse_dtypes(
        os.environ.get("DW1D_DTYPES", "f32 fp16 bf16")
    )
    activations = gen_slices._parse_activations(
        os.environ.get("DW1D_ACTIVATIONS", "none")
    )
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
    return ["csrc/dw_1d_ext.cu"] + sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "slices").glob("slice_*.cu")
    )


class DW1DBuildExtension(BuildExtension):
    def build_extensions(self):
        _configure_max_jobs()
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


sources = _generate_slices()

ext_modules = [
    CUDAExtension(
        name="flash_depthwise._C",
        sources=sources,
        py_limited_api=True,
        extra_compile_args={
            "cxx": ["-O3", f"-DTORCH_TARGET_VERSION={TORCH_TARGET_VERSION}"],
            "nvcc": [
                "-O3",
                "--use_fast_math",
                f"-DTORCH_TARGET_VERSION={TORCH_TARGET_VERSION}",
            ],
        },
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": DW1DBuildExtension.with_options(use_ninja=True)},
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
    zip_safe=False,
)
