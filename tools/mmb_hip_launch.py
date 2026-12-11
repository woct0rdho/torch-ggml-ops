"""Launch one installed prepacked kernel by symbol, for the screens and `bench/`.

The public API launches the prepacked family through the extension: the native
operator resolves the deployment record, validates the contract, fills the task
bank and multiplies. This module is the repository's direct tier instead - the
one `bench/` times, and what the screens use to run a candidate artifact from a
build directory that no bundle record names - so it loads a bare code object and
launches it over a caller-owned task bank.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from tools.hip_module import HIPModule, HIPRuntimeError, find_kernel
from tools.mmb_kernels import MmbKernel
from tools.mmq_abi import (
    GROUPED_MMB_ABI,
    GROUPED_MMB_PAIR_BACKWARD_ABI,
    GROUPED_MMB_PAIR_FORWARD_ABI,
)
from tools.mmq_hip_row_task import RowTaskWorkspace
from torch_ggml_ops.mmb_prepack import prepacked_bytes

# One written-axis tile, and the smallest row-task span any body is built for.
COLUMN_VALUES = 16


@dataclass(frozen=True)
class MmbLaunch:
    """The grid and shared-memory request of one MMB launch."""

    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_bytes: int


def launch_plan(kernel: MmbKernel, tasks: int) -> MmbLaunch:
    """Return the launch geometry of one MMB kernel for one route bank."""

    # `GroupedForwardPair` ends with "Pair", so the direction is a substring
    # test rather than a suffix one.
    written = kernel.out_features if kernel.forward else kernel.in_features
    column_tile = kernel.n_tiles * COLUMN_VALUES
    if written % column_tile:
        raise HIPRuntimeError(
            f"{kernel.symbol}: the written axis {written} does not divide the "
            f"{column_tile}-column tile"
        )
    # A paired forward puts the bank in the low bit of the fastest axis so the
    # two banks are co-scheduled tile by tile, which doubles the grid.
    banks = 2 if kernel.operation == "GroupedForwardPair" else 1
    return MmbLaunch(
        grid=(banks * written // column_tile, tasks, 1),
        block=(kernel.threads, 1, 1),
        shared_bytes=0,
    )


def _validate_banks(*banks: torch.Tensor, kernel: MmbKernel) -> int:
    """Check a prepacked bank set against one catalog row, and return its stride."""

    experts = int(banks[0].shape[0])
    expected = prepacked_bytes(
        experts, kernel.out_features, kernel.in_features, kernel.quant_type
    )
    for bank in banks:
        if not bank.is_cuda or not bank.is_contiguous():
            raise HIPRuntimeError("an MMB launch requires contiguous HIP tensors")
        if bank.dtype != torch.uint8:
            raise HIPRuntimeError("a prepacked bank is uint8")
        if bank.dim() != 2 or bank.shape[0] != experts:
            raise HIPRuntimeError(
                "a prepacked bank is [experts, bytes_per_expert], which is what "
                "torch_ggml_ops.prepack_mmb_weight returns"
            )
        if bank.numel() != expected:
            raise HIPRuntimeError(
                f"{kernel.symbol}: prepacked bank is {bank.numel()} bytes, "
                f"expected {expected}"
            )
    return expected // experts


class InstalledMmbKernel(HIPModule):
    """One loaded prepacked kernel, launched over a caller-owned task bank."""

    def __init__(
        self,
        kernel: MmbKernel,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        self.kernel = kernel
        super().__init__(
            code_object or find_kernel(kernel.symbol),
            hip_library,
            kernel.symbol,
        )

    @property
    def row_tile(self) -> int:
        return self.kernel.row_tile

    def launch(
        self,
        activations: torch.Tensor,
        prepacked: torch.Tensor,
        output: torch.Tensor,
        tasks: RowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        plan = launch_plan(self.kernel, int(tasks.capacity))
        arguments = GROUPED_MMB_ABI.pack(
            {
                "activations": activations.data_ptr(),
                "prepacked": prepacked.data_ptr(),
                "dst": output.data_ptr(),
                "task_count": tasks.task_count.data_ptr(),
                "task_experts": tasks.task_experts.data_ptr(),
                "task_row_starts": tasks.task_row_starts.data_ptr(),
                "task_row_ends": tasks.task_row_ends.data_ptr(),
                "bytes_per_expert": _validate_banks(prepacked, kernel=self.kernel),
            }
        )
        self.launch_kernel(plan.grid, plan.block, plan.shared_bytes, arguments, stream)


class InstalledMmbPairKernel(HIPModule):
    """One loaded paired prepacked kernel, launched over a caller-owned task bank."""

    def __init__(
        self,
        kernel: MmbKernel,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        self.kernel = kernel
        super().__init__(
            code_object or find_kernel(kernel.symbol),
            hip_library,
            kernel.symbol,
        )

    @property
    def row_tile(self) -> int:
        return self.kernel.row_tile

    def launch_forward(
        self,
        activations: torch.Tensor,
        first_prepacked: torch.Tensor,
        second_prepacked: torch.Tensor,
        first_output: torch.Tensor,
        second_output: torch.Tensor,
        tasks: RowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        plan = launch_plan(self.kernel, int(tasks.capacity))
        arguments = GROUPED_MMB_PAIR_FORWARD_ABI.pack(
            {
                "first_prepacked": first_prepacked.data_ptr(),
                "second_prepacked": second_prepacked.data_ptr(),
                "activations": activations.data_ptr(),
                "first_dst": first_output.data_ptr(),
                "second_dst": second_output.data_ptr(),
                "task_count": tasks.task_count.data_ptr(),
                "task_experts": tasks.task_experts.data_ptr(),
                "task_row_starts": tasks.task_row_starts.data_ptr(),
                "task_row_ends": tasks.task_row_ends.data_ptr(),
                "bytes_per_expert": _validate_banks(
                    first_prepacked, second_prepacked, kernel=self.kernel
                ),
            }
        )
        self.launch_kernel(plan.grid, plan.block, plan.shared_bytes, arguments, stream)

    def launch_backward(
        self,
        first_grad_output: torch.Tensor,
        second_grad_output: torch.Tensor,
        first_prepacked: torch.Tensor,
        second_prepacked: torch.Tensor,
        output: torch.Tensor,
        tasks: RowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        plan = launch_plan(self.kernel, int(tasks.capacity))
        arguments = GROUPED_MMB_PAIR_BACKWARD_ABI.pack(
            {
                "first_grad_output": first_grad_output.data_ptr(),
                "second_grad_output": second_grad_output.data_ptr(),
                "first_prepacked": first_prepacked.data_ptr(),
                "second_prepacked": second_prepacked.data_ptr(),
                "dst": output.data_ptr(),
                "task_count": tasks.task_count.data_ptr(),
                "task_experts": tasks.task_experts.data_ptr(),
                "task_row_starts": tasks.task_row_starts.data_ptr(),
                "task_row_ends": tasks.task_row_ends.data_ptr(),
                "bytes_per_expert": _validate_banks(
                    first_prepacked, second_prepacked, kernel=self.kernel
                ),
            }
        )
        self.launch_kernel(plan.grid, plan.block, plan.shared_bytes, arguments, stream)


_MODULES: dict[tuple[int, str, str], HIPModule] = {}


def installed_kernel(
    kernel: MmbKernel, code_object: Path | None = None
) -> InstalledMmbKernel:
    """Return the loaded single-projection module of one catalog row."""

    module = _module(kernel, code_object)
    if not isinstance(module, InstalledMmbKernel):
        raise HIPRuntimeError(
            f"{kernel.symbol} fuses a pair: launch it with the paired entry"
        )
    return module


def installed_pair_kernel(
    kernel: MmbKernel, code_object: Path | None = None
) -> InstalledMmbPairKernel:
    """Return the loaded paired module of one catalog row."""

    module = _module(kernel, code_object)
    if not isinstance(module, InstalledMmbPairKernel):
        raise HIPRuntimeError(
            f"{kernel.symbol} projects one bank: launch it with the unpaired entry"
        )
    return module


def _module(kernel: MmbKernel, code_object: Path | None) -> HIPModule:
    """Return the loaded module of one catalog row, for the current device."""

    key = (
        torch.cuda.current_device(),
        kernel.symbol,
        "" if code_object is None else str(code_object),
    )
    module = _MODULES.get(key)
    if module is None:
        module = (InstalledMmbPairKernel if kernel.pair else InstalledMmbKernel)(
            kernel, code_object
        )
        _MODULES[key] = module
    return module


def clear_kernel_cache() -> None:
    """Drop the loaded modules, which is what a test that moves a file wants."""

    for module in _MODULES.values():
        module.close()
    _MODULES.clear()
