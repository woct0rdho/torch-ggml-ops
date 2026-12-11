import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from torch.utils import cpp_extension

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
PACKAGE_KERNEL_DIR = ROOT / "torch_ggml_ops" / "kernels" / "gfx1151"
SOURCES = [
    "csrc/bundle.cpp",
    "csrc/bundle_loader.cpp",
    "csrc/extension.cu",
]
HEADER_DEPENDENCIES = [
    path.relative_to(ROOT).as_posix()
    for pattern in ("*.h", "*.cuh")
    for path in sorted(CSRC.rglob(pattern))
    if not path.name.endswith("_hip.cuh")
]
CUDAExtension = cpp_extension.CUDAExtension


def _enable_ccache() -> None:
    ccache = shutil.which("ccache")
    hipcc = shutil.which("hipcc")
    if ccache is None or hipcc is None:
        return

    os.environ.setdefault(
        "PYTORCH_NVCC",
        f"{shlex.quote(ccache)} {shlex.quote(hipcc)}",
    )
    if "CXX" not in os.environ:
        for candidate in (Path("/usr/lib/ccache/c++"), Path("/usr/lib64/ccache/c++")):
            if candidate.is_file():
                os.environ["CXX"] = str(candidate)
                break


_enable_ccache()


class BuildExtension(cpp_extension.BuildExtension):
    def run(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "tools.build_kernels", "--target", "public"],
            cwd=ROOT,
            check=True,
        )
        super().run()
        built_kernel_dir = (
            Path(self.build_lib) / "torch_ggml_ops" / "kernels" / "gfx1151"
        )
        built_kernel_dir.mkdir(parents=True, exist_ok=True)
        package_files = list(PACKAGE_KERNEL_DIR.glob("*.hsaco"))
        expected = {path.name for path in package_files}
        for artifact in list(built_kernel_dir.iterdir()):
            if artifact.is_file() and artifact.name not in expected:
                artifact.unlink()
            elif artifact.is_dir():
                shutil.rmtree(artifact, ignore_errors=True)
        for artifact in package_files:
            shutil.copy2(artifact, built_kernel_dir / artifact.name)


stable_defines = [
    "-DTORCH_TARGET_VERSION=0x020A000000000000",
    "-DTORCH_STABLE_ONLY",
]

setup(
    # `package_dir` maps the root package to the repository root, which makes the layout
    # "simple" in setuptools' terms: an editable install then extends `sys.path` with a plain
    # path instead of installing an import hook that static analysis tools cannot follow. The
    # mapping must be `.`, because an empty string is taken as the egg base by `egg_info`.
    package_dir={"": "."},
    packages=["torch_ggml_ops"],
    ext_modules=[
        CUDAExtension(
            name="torch_ggml_ops._C",
            sources=SOURCES,
            include_dirs=[str(CSRC)],
            depends=HEADER_DEPENDENCIES,
            extra_compile_args={
                "cxx": ["-O3", *stable_defines],
                "nvcc": ["-O3", *stable_defines],
            },
            extra_link_args=["-ldl"],
            py_limited_api=True,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    package_data={
        "torch_ggml_ops": [
            "_C.pyi",
            "kernels/gfx1151/*.hsaco",
        ]
    },
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
