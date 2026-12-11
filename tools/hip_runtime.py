"""HIP module lifetime, dynamic LDS opt-in, and unified code-object lookup."""

import ctypes
import ctypes.util
import os
import sysconfig
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from types import TracebackType
from typing import Self

import torch  # noqa: F401 Ensure HIP runtime context is initialized.

from tools.abi import PackedKernelArguments

DEFAULT_DYNAMIC_SHARED_BYTES = 48 * 1024
_HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE = 8
ARCH = "gfx1151"


class HIPRuntimeError(RuntimeError):
    """A HIP code object lookup, module load, or kernel launch failed."""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def package_kernel_dir() -> Path:
    """Return the public package kernel directory bundled into wheels."""

    return repo_root() / "torch_ggml_ops" / "kernels" / ARCH


def build_kernel_dir() -> Path:
    """Return the unified content-addressed build directory for all catalog kernels."""

    return repo_root() / "build" / "kernels" / ARCH


def kernel_roots(root: Path | None = None) -> tuple[Path, ...]:
    """Return ordered directories searched for `.hsaco` code objects."""

    roots: list[Path] = []
    if root is not None:
        roots.extend((root, root / ARCH))
    configured = os.environ.get("TORCH_GGML_OPS_KERNEL_ROOT")
    if configured:
        path = Path(configured)
        roots.extend((path, path / ARCH))
    roots.append(build_kernel_dir())
    roots.append(package_kernel_dir())
    purelib = Path(sysconfig.get_paths()["purelib"])
    roots.append(purelib / "torch_ggml_ops" / "kernels" / ARCH)
    return tuple(dict.fromkeys(roots))


def locate_kernel(symbol: str, root: Path | None = None) -> Path | None:
    """Locate `<symbol>.hsaco` under `root` (file or dir) or default search roots."""

    if root is not None:
        if root.is_file():
            return root
        if root.is_dir():
            for directory in (root, root / ARCH):
                candidate = directory / f"{symbol}.hsaco"
                if candidate.is_file():
                    return candidate
        return None
    for directory in kernel_roots():
        candidate = directory / f"{symbol}.hsaco"
        if candidate.is_file():
            return candidate
    return None


def find_kernel(symbol: str, root: Path | None = None) -> Path:
    """Locate `<symbol>.hsaco` or raise `HIPRuntimeError`."""

    located = locate_kernel(symbol, root)
    if located is not None:
        return located
    if root is not None:
        raise HIPRuntimeError(f"cannot find {symbol}.hsaco under {root}")
    raise HIPRuntimeError(
        f"cannot find {symbol}.hsaco. Run `python -m tools.build_kernels --target all` "
        "or set TORCH_GGML_OPS_KERNEL_ROOT"
    )


def find_hip_library() -> Path:
    """Return the HIP runtime shared library path."""

    override = os.environ.get("TORCH_GGML_OPS_HIP_LIBRARY")
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return candidate
        raise HIPRuntimeError(f"TORCH_GGML_OPS_HIP_LIBRARY does not exist: {candidate}")
    found = ctypes.util.find_library("amdhip64")
    if found:
        return Path(found)
    purelib = Path(sysconfig.get_paths()["purelib"])
    for package in ("_rocm_sdk_core", "_rocm_sdk_devel"):
        candidate = purelib / package / "lib" / "libamdhip64.so"
        if candidate.is_file():
            return candidate
    raise HIPRuntimeError("cannot find libamdhip64.so. Set TORCH_GGML_OPS_HIP_LIBRARY")


@lru_cache(maxsize=4)
def _configured_hip_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    lib.hipModuleLoad.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
    ]
    lib.hipModuleLoad.restype = ctypes.c_int
    lib.hipModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.hipModuleGetFunction.restype = ctypes.c_int
    lib.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    lib.hipModuleLaunchKernel.restype = ctypes.c_int
    lib.hipModuleUnload.argtypes = [ctypes.c_void_p]
    lib.hipModuleUnload.restype = ctypes.c_int
    lib.hipFuncSetAttribute.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.hipFuncSetAttribute.restype = ctypes.c_int
    return lib


class HIPModule:
    """One loaded HIP `.hsaco` module and function handle."""

    def __init__(
        self,
        code_object: Path,
        symbol: str,
        *,
        hip_library: Path | None = None,
    ) -> None:
        resolved = find_kernel(symbol, code_object)
        self.code_object = resolved
        self.symbol = symbol
        self._lib = _configured_hip_library(hip_library or find_hip_library())
        self._module = ctypes.c_void_p()
        self._function = ctypes.c_void_p()
        self._configured_shared_bytes = DEFAULT_DYNAMIC_SHARED_BYTES
        self._check(
            self._lib.hipModuleLoad(ctypes.byref(self._module), str(resolved).encode()),
            "hipModuleLoad",
        )
        loaded = False
        try:
            self._check(
                self._lib.hipModuleGetFunction(
                    ctypes.byref(self._function),
                    self._module,
                    symbol.encode(),
                ),
                "hipModuleGetFunction",
            )
            loaded = True
        finally:
            if not loaded:
                self.close()

    def close(self) -> None:
        if self._module:
            self._check(self._lib.hipModuleUnload(self._module), "hipModuleUnload")
            self._module = ctypes.c_void_p()
            self._function = ctypes.c_void_p()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _check(self, status: int, operation: str) -> None:
        if status:
            message = self._lib.hipGetErrorString(status).decode()
            raise HIPRuntimeError(f"{operation} failed ({status}): {message}")

    def ensure_dynamic_shared_bytes(self, shared_bytes: int) -> None:
        """Raise per-function max dynamic LDS when a kernel exceeds the 48 KiB default."""

        if shared_bytes <= self._configured_shared_bytes:
            return
        self._check(
            self._lib.hipFuncSetAttribute(
                self._function,
                _HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                shared_bytes,
            ),
            "hipFuncSetAttribute",
        )
        self._configured_shared_bytes = shared_bytes

    def make_launcher(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared_bytes: int,
        packed_arguments: PackedKernelArguments,
        stream: int,
        *,
        keepalive: object = None,
    ) -> Callable[[], None]:
        """Return a zero-allocation launch closure bound to fixed grid/kernargs/stream."""

        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        self.ensure_dynamic_shared_bytes(shared_bytes)
        launch_fn = self._lib.hipModuleLaunchKernel
        func = self._function
        gx, gy, gz = grid
        bx, by, bz = block
        stream_ptr = ctypes.c_void_p(stream)
        params = packed_arguments.parameters
        check = self._check
        # Retain kernargs and any caller-owned device buffers so raw data_ptr()
        # arguments stay alive for the full lifetime of the returned closure.
        retained = (packed_arguments, keepalive)

        def launch() -> None:
            _ = retained
            status = launch_fn(
                func, gx, gy, gz, bx, by, bz, shared_bytes, stream_ptr, params, None
            )
            if status:
                check(status, "hipModuleLaunchKernel")

        return launch

    def launch_kernel(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared_bytes: int,
        packed_arguments: PackedKernelArguments,
        stream: int,
    ) -> None:
        """Launch the loaded function on `stream` with packed arguments."""

        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        self.ensure_dynamic_shared_bytes(shared_bytes)
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                *grid,
                *block,
                shared_bytes,
                ctypes.c_void_p(stream),
                packed_arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )
