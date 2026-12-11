"""HIP module lifetime, kernarg packing, and artifact lookup for the tooling.

The repository's direct launchers - the ones `bench/` and the screens run, for
both MMQ and the prepacked family - load a bare code object and launch it with
the runtime API. This module is that tier: the library, a loaded module and its
function, the positional kernarg buffer, and the roots an artifact is looked up
in. The public API does not use it. Its launch is a native operator instead.
"""

import ctypes
import ctypes.util
import os
import sysconfig
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import torch  # noqa: F401 Imported so the HIP context exists before a launch.


class HIPRuntimeError(RuntimeError):
    """A HIP artifact, module, or launch failed."""


# The kernel artifacts the wheel installs, relative to the installation root.
_PACKAGE_KERNELS = (
    "torch_ggml_ops/kernels/gfx1151",
    "torch_ggml_ops/kernels/gfx1151/hip_kernels",
)

# The checkout the package is imported from, when it is imported from one, and
# the HIP kernel build directory inside it. A wheel has neither, which is why the
# lookup falls through to the packaged directory.
_IN_REPO = ("build/mmq_hip_kernels/gfx1151", *_PACKAGE_KERNELS)

# `GGTENSILE_HIP_KERNEL_ROOT` names one directory and is tried as itself and as
# a root that holds the architecture directory or the artifact directory.
_ROOT_LAYOUTS = ("", "gfx1151", "hip_kernels", "gfx1151/hip_kernels")


def package_kernel_dir() -> Path:
    """Return the directory the wheel installs its kernel artifacts into."""

    return Path(__file__).resolve().parent / "kernels" / "gfx1151"


def kernel_roots() -> tuple[Path, ...]:
    """Return every directory that may hold kernel artifacts, in priority order."""

    roots: list[Path] = []
    configured = os.environ.get("GGTENSILE_HIP_KERNEL_ROOT")
    if configured:
        path = Path(configured)
        roots.extend(path / layout for layout in _ROOT_LAYOUTS)
    repo_root = Path(__file__).resolve().parents[1]
    purelib = Path(sysconfig.get_paths()["purelib"])
    roots.extend(repo_root / relative for relative in _IN_REPO)
    roots.extend(purelib / relative for relative in _PACKAGE_KERNELS)
    roots.extend(package_kernel_dir() / layout for layout in ("", "hip_kernels"))
    # One directory can arrive by more than one route - the package directory is
    # also the wheel's site-packages path - and a repeated root would only make
    # the search try the same file twice.
    return tuple(dict.fromkeys(roots))


def kernel_root() -> Path | None:
    """Return the first existing kernel root, or None when none is installed."""

    for root in kernel_roots():
        if root.is_dir():
            return root
    return None


def locate_kernel(symbol: str, code_object: Path | None = None) -> Path | None:
    """Return the artifact path of one kernel, or None when it is absent.

    A supplied path may be the artifact itself or one of the kernel
    directories. The accepted layouts mirror `kernel_roots`.
    """

    if code_object is not None:
        if code_object.is_file():
            return code_object
        if code_object.is_dir():
            for directory in (
                code_object,
                code_object / "hip_kernels",
                code_object / "gfx1151",
                code_object / "gfx1151" / "hip_kernels",
            ):
                candidate = directory / f"{symbol}.hsaco"
                if candidate.is_file():
                    return candidate
        return None
    for root in kernel_roots():
        candidate = root / f"{symbol}.hsaco"
        if candidate.is_file():
            return candidate
    return None


def resolve_code_object(code_object: Path, symbol: str) -> Path:
    """Return the artifact of one symbol, failing closed."""

    located = locate_kernel(symbol, code_object)
    if located is not None:
        return located
    if code_object.is_dir():
        raise HIPRuntimeError(
            f"code object directory does not contain {symbol}.hsaco: {code_object}"
        )
    raise HIPRuntimeError(f"code object does not exist: {code_object}")


def find_kernel(symbol: str, code_object: Path | None = None) -> Path:
    """Return the artifact path of one installed kernel, failing closed.

    An explicit `code_object` may be the artifact itself or a kernel
    directory. Otherwise the shared kernel roots are searched.
    """

    if code_object is not None:
        return resolve_code_object(code_object, symbol)
    located = locate_kernel(symbol)
    if located is None:
        raise HIPRuntimeError(
            f"cannot find HIP kernel {symbol}. Pass --hip-code-object or set "
            "GGTENSILE_HIP_KERNEL_ROOT"
        )
    return located


def find_hip_library() -> Path:
    """Return the HIP runtime library, from the environment or the ROCm SDK."""

    override = os.environ.get("GGTENSILE_HIP_LIBRARY")
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return candidate
        raise HIPRuntimeError(f"GGTENSILE_HIP_LIBRARY does not exist: {candidate}")
    found = ctypes.util.find_library("amdhip64")
    if found:
        return Path(found)
    purelib = Path(sysconfig.get_paths()["purelib"])
    for package in ("_rocm_sdk_core", "_rocm_sdk_devel"):
        candidate = purelib / package / "lib" / "libamdhip64.so"
        if candidate.is_file():
            return candidate
    raise HIPRuntimeError("cannot find libamdhip64.so. Set GGTENSILE_HIP_LIBRARY")


class KernelArgumentKind(Enum):
    GlobalBuffer = "global_buffer"
    ByValue = "by_value"


class KernelValueType(Enum):
    Struct = "struct"
    BFloat16 = "bf16"
    Int32 = "i32"
    Int64 = "i64"
    UInt32 = "u32"
    UInt64 = "u64"


@dataclass(frozen=True)
class KernelArgument:
    name: str
    kind: KernelArgumentKind
    value_type: KernelValueType

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("kernel argument name must not be empty")
        if self.kind is KernelArgumentKind.ByValue and self.value_type not in {
            KernelValueType.Int32,
            KernelValueType.Int64,
            KernelValueType.UInt32,
            KernelValueType.UInt64,
        }:
            raise ValueError("by-value kernel arguments require an integer type")

    @property
    def size(self) -> int:
        if self.kind is KernelArgumentKind.GlobalBuffer:
            return 8
        return {
            KernelValueType.Int32: 4,
            KernelValueType.Int64: 8,
            KernelValueType.UInt32: 4,
            KernelValueType.UInt64: 8,
        }[self.value_type]

    @property
    def alignment(self) -> int:
        return self.size


@dataclass(frozen=True)
class KernelArgumentLayout:
    argument: KernelArgument
    offset: int

    @property
    def metadata_tuple(self) -> tuple[str, int, int, str, str]:
        return (
            self.argument.name,
            self.offset,
            self.argument.size,
            self.argument.kind.value,
            self.argument.value_type.value,
        )


@dataclass(frozen=True)
class PackedKernelArguments:
    """One packed kernarg segment and the pointer array the driver reads."""

    arguments: tuple[Any, ...]
    parameters: Any


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _ctype_value(argument: KernelArgument, value: int) -> Any:
    if argument.kind is KernelArgumentKind.GlobalBuffer:
        return ctypes.c_uint64(value)
    constructor = {
        KernelValueType.Int32: ctypes.c_int32,
        KernelValueType.Int64: ctypes.c_int64,
        KernelValueType.UInt32: ctypes.c_uint32,
        KernelValueType.UInt64: ctypes.c_uint64,
    }[argument.value_type]
    return constructor(value)


def pointer_argument(name: str, value_type: KernelValueType) -> KernelArgument:
    """Return a global-buffer argument, which occupies one pointer slot."""

    return KernelArgument(name, KernelArgumentKind.GlobalBuffer, value_type)


def value_argument(name: str, value_type: KernelValueType) -> KernelArgument:
    """Return a by-value integer argument."""

    return KernelArgument(name, KernelArgumentKind.ByValue, value_type)


@dataclass(frozen=True)
class KernelAbi:
    """The positional kernarg layout of one kernel signature."""

    arguments: tuple[KernelArgument, ...]
    segment_alignment: int = 8

    def __post_init__(self) -> None:
        if not self.arguments:
            raise ValueError("kernel ABI requires at least one argument")
        names = tuple(argument.name for argument in self.arguments)
        if len(names) != len(set(names)):
            raise ValueError("kernel ABI argument names must be unique")
        if self.segment_alignment <= 0:
            raise ValueError("kernel ABI segment alignment must be positive")
        if any(
            argument.alignment > self.segment_alignment for argument in self.arguments
        ):
            raise ValueError("kernel argument alignment exceeds segment alignment")

    @property
    def layout(self) -> tuple[KernelArgumentLayout, ...]:
        offset = 0
        result: list[KernelArgumentLayout] = []
        for argument in self.arguments:
            offset = _align(offset, argument.alignment)
            result.append(KernelArgumentLayout(argument, offset))
            offset += argument.size
        return tuple(result)

    @property
    def segment_size(self) -> int:
        final = self.layout[-1]
        return _align(
            final.offset + final.argument.size,
            self.segment_alignment,
        )

    @property
    def metadata_arguments(self) -> tuple[tuple[str, int, int, str, str], ...]:
        return tuple(item.metadata_tuple for item in self.layout)

    def argument(self, name: str) -> KernelArgumentLayout:
        for item in self.layout:
            if item.argument.name == name:
                return item
        raise KeyError(name)

    def offset(self, name: str) -> int:
        return self.argument(name).offset

    def pack(self, values: Mapping[str, int]) -> PackedKernelArguments:
        """Return the kernarg segment of one launch, in declaration order."""

        expected = {argument.name for argument in self.arguments}
        actual = set(values)
        if actual != expected:
            missing = sorted(expected - actual)
            unknown = sorted(actual - expected)
            raise ValueError(
                f"kernel ABI values do not match: missing={missing}, unknown={unknown}"
            )
        arguments = tuple(
            _ctype_value(argument, values[argument.name]) for argument in self.arguments
        )
        parameters = (ctypes.c_void_p * len(arguments))(
            *(
                ctypes.cast(ctypes.byref(argument), ctypes.c_void_p)
                for argument in arguments
            )
        )
        return PackedKernelArguments(arguments, parameters)


# HIP defaults the dynamic LDS of a function to 48 KiB, and a tile above that has
# to ask for the space it uses (`hipFuncAttributeMaxDynamicSharedMemorySize` is
# attribute 8 in the HIP runtime API).
DEFAULT_DYNAMIC_SHARED_BYTES = 48 * 1024
_HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE = 8


class HIPModule:
    """One loaded code object and the runtime it is launched through."""

    def __init__(
        self,
        code_object: Path,
        hip_library: Path | None,
        kernel_name: str,
    ) -> None:
        code_object = resolve_code_object(code_object, kernel_name)
        self.code_object = code_object
        self._lib = ctypes.CDLL(str(hip_library or find_hip_library()))
        self._configure_api()
        self._module = ctypes.c_void_p()
        self._function = ctypes.c_void_p()
        self._check(
            self._lib.hipModuleLoad(
                ctypes.byref(self._module), str(code_object).encode()
            ),
            "hipModuleLoad",
        )
        function_loaded = False
        try:
            self._check(
                self._lib.hipModuleGetFunction(
                    ctypes.byref(self._function),
                    self._module,
                    kernel_name.encode(),
                ),
                "hipModuleGetFunction",
            )
            function_loaded = True
        finally:
            if not function_loaded:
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

    def _set_dynamic_shared_bytes(self, shared_bytes: int) -> None:
        """Raise the per-function dynamic LDS limit above the 48 KiB default.

        A kernel whose tile needs more than the default must opt in before it
        can be launched, and a tile of that size also fixes the occupancy at one
        workgroup per compute unit.
        """

        if shared_bytes <= DEFAULT_DYNAMIC_SHARED_BYTES:
            return
        self._check(
            self._lib.hipFuncSetAttribute(
                self._function,
                _HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                shared_bytes,
            ),
            "hipFuncSetAttribute",
        )

    def launch_kernel(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared_bytes: int,
        packed_arguments: PackedKernelArguments,
        stream: int,
    ) -> None:
        """Launch the loaded function on one stream with packed arguments.

        The name is not `_launch`: a repository module that predates it already
        gives its own `_launch` a different signature, and a launch helper of the
        base class must not silently sit in front of it.
        """

        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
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

    def _configure_api(self) -> None:
        self._lib.hipGetErrorString.argtypes = [ctypes.c_int]
        self._lib.hipGetErrorString.restype = ctypes.c_char_p
        self._lib.hipModuleLoad.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
        ]
        self._lib.hipModuleLoad.restype = ctypes.c_int
        self._lib.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._lib.hipModuleGetFunction.restype = ctypes.c_int
        self._lib.hipModuleLaunchKernel.argtypes = [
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
        self._lib.hipModuleLaunchKernel.restype = ctypes.c_int
        self._lib.hipModuleUnload.argtypes = [ctypes.c_void_p]
        self._lib.hipModuleUnload.restype = ctypes.c_int
        self._lib.hipFuncSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.hipFuncSetAttribute.restype = ctypes.c_int
