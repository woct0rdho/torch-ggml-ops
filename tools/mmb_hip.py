"""Launch one installed MMB prepacked kernel.

The category (`tools/mmb_kernels.py`) names the body, `tools.mmb_prepack` owns
the weight layout, and this module launches one HIP module per symbol over the
device row-task bank the MMQ bodies already use. The prepacked bank is the
caller's to build and is never part of a timed region.
"""

import ctypes
from dataclasses import dataclass

import torch

from tools.mmb_kernels import MmbKernel, select_mmb_kernel
from tools.mmb_prepack import prepacked_bytes
from tools.mmq_abi import (
    GROUPED_MMB_ABI,
    GROUPED_MMB_PAIR_BACKWARD_ABI,
    GROUPED_MMB_PAIR_FORWARD_ABI,
)
from tools.mmq_hip_row_task import RowTaskWorkspace
from tools.mmq_runtime import HIPRuntimeError, _find_installed_kernel, _HIPModule

# One written-axis tile, and the smallest row-task span any body is built for.
COLUMN_VALUES = 16
ROW_TASK_ROWS = 128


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


class InstalledMmbKernel(_HIPModule):
    """One loaded MMB kernel, launched over a device row-task bank."""

    def __init__(
        self,
        spec: MmbKernel,
        code_object=None,
        hip_library=None,
    ) -> None:
        self.spec = spec
        super().__init__(
            code_object or _find_installed_kernel(spec.symbol),
            hip_library,
            spec.symbol,
        )

    @property
    def row_tile(self) -> int:
        return self.spec.row_tile

    def launch(
        self,
        activations: torch.Tensor,
        prepacked: torch.Tensor,
        output: torch.Tensor,
        tasks: RowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        tensors = (activations, prepacked, output, tasks.storage)
        if any(not tensor.is_cuda or not tensor.is_contiguous() for tensor in tensors):
            raise HIPRuntimeError("an MMB launch requires contiguous HIP tensors")
        expected = prepacked_bytes(
            int(prepacked.shape[0]),
            self.spec.out_features,
            self.spec.in_features,
            self.spec.quant_type,
        )
        if prepacked.numel() != expected:
            raise HIPRuntimeError(
                f"{self.spec.symbol}: prepacked bank is {prepacked.numel()} bytes, "
                f"expected {expected}"
            )
        plan = launch_plan(self.spec, int(tasks.capacity))
        arguments = GROUPED_MMB_ABI.pack(
            {
                "activations": activations.data_ptr(),
                "prepacked": prepacked.data_ptr(),
                "dst": output.data_ptr(),
                "task_count": tasks.task_count.data_ptr(),
                "task_experts": tasks.task_experts.data_ptr(),
                "task_row_starts": tasks.task_row_starts.data_ptr(),
                "task_row_ends": tasks.task_row_ends.data_ptr(),
                "bytes_per_expert": expected // int(prepacked.shape[0]),
            }
        )
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                *plan.grid,
                *plan.block,
                plan.shared_bytes,
                ctypes.c_void_p(stream),
                arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )


def mmb_kernel(operation: str, quant_type: str, out_features: int, in_features: int):
    """Return the deployed MMB kernel of one key."""

    return select_mmb_kernel(operation, quant_type, out_features, in_features)


class InstalledMmbPairKernel(_HIPModule):
    """One loaded paired MMB kernel, launched over a device row-task bank."""

    def __init__(
        self,
        spec: MmbKernel,
        code_object=None,
        hip_library=None,
    ) -> None:
        self.spec = spec
        super().__init__(
            code_object or _find_installed_kernel(spec.symbol),
            hip_library,
            spec.symbol,
        )

    @property
    def row_tile(self) -> int:
        return self.spec.row_tile

    def _expected(self, bank: torch.Tensor) -> int:
        return prepacked_bytes(
            int(bank.shape[0]),
            self.spec.out_features,
            self.spec.in_features,
            self.spec.quant_type,
        )

    def _validate(self, *banks: torch.Tensor) -> int:
        expected = self._expected(banks[0])
        for bank in banks:
            if not bank.is_cuda or not bank.is_contiguous():
                raise HIPRuntimeError("an MMB launch requires contiguous HIP tensors")
            if bank.numel() != expected:
                raise HIPRuntimeError(
                    f"{self.spec.symbol}: prepacked bank is {bank.numel()} bytes, "
                    f"expected {expected}"
                )
        return expected // int(banks[0].shape[0])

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
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        bytes_per_expert = self._validate(first_prepacked, second_prepacked)
        plan = launch_plan(self.spec, int(tasks.capacity))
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
                "bytes_per_expert": bytes_per_expert,
            }
        )
        self._launch(plan, arguments, stream)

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
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        bytes_per_expert = self._validate(first_prepacked, second_prepacked)
        plan = launch_plan(self.spec, int(tasks.capacity))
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
                "bytes_per_expert": bytes_per_expert,
            }
        )
        self._launch(plan, arguments, stream)

    def _launch(self, plan: MmbLaunch, arguments, stream: int) -> None:
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                *plan.grid,
                *plan.block,
                plan.shared_bytes,
                ctypes.c_void_p(stream),
                arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )
