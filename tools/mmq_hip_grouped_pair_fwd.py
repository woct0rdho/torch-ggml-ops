"""Launchers for the deployed paired grouped-forward HIP kernels.

Every body is chosen by `tools.mmq_hip_deployment`, which owns the routed rule
tables for all problem types. This module only binds a symbol to its launch
geometry and validation.
"""

import ctypes
from pathlib import Path

import torch

from tools.hip_module import HIPModule, HIPRuntimeError
from tools.mmq_abi import (
    GROUPED_FORWARD_PAIR_ABI,
    GROUPED_FORWARD_PAIR_BANK_ROW_TASK_ABI,
)
from tools.mmq_bundle_wrapper_source import ForwardConfig, ForwardKind
from tools.mmq_hip_deployment import GroupedForwardKernel, kernel_inventory
from tools.mmq_hip_row_task import GroupedForwardPairRowTaskWorkspace
from tools.mmq_runtime import find_installed_kernel
from torch_ggml_ops.runtime_contract import QUANT_WORKSPACE_BLOCK_BYTES


def paired_forward_rows(activations: torch.Tensor) -> int:
    """Return the routed row count of a paired-forward activation workspace.

    Every forward quantizer produces `(K / 128, rows, block_bytes)` uint8
    workspace, so the routed row count is its middle axis. Kernels derive the
    value here instead of taking it from the caller, and validate their output
    against it.
    """

    if activations.ndim != 3 or activations.dtype != torch.uint8:
        raise HIPRuntimeError("paired-forward activation workspace must be 3-D uint8")
    if activations.shape[2] != QUANT_WORKSPACE_BLOCK_BYTES:
        raise HIPRuntimeError(
            "paired-forward activation workspace block size is invalid"
        )
    return int(activations.shape[1])


class _InstalledGroupedForwardPairKernel(HIPModule):
    """Launch one fused paired grouped-forward body.

    The body takes both packed banks and both outputs and reads its bank from
    `blockIdx.z`, so one launch issues the work the per-projection kernels
    issue in two. Geometry, dynamic LDS and the launch bounds come from the
    catalog kernel itself, so a new shape needs a catalog entry rather than a
    new Python class.
    """

    def __init__(
        self,
        symbol: str,
        out_features: int,
        in_features: int,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        spec = kernel_inventory()[symbol]
        config = spec.config
        if not isinstance(config, ForwardConfig) or not config.pair_bank:
            raise HIPRuntimeError(f"{symbol} is not catalogued as a paired bank body")
        self.kernel = GroupedForwardKernel(symbol, spec)
        self.config = config
        self.row_task = config.kind is ForwardKind.GROUPED_ROW_TASK
        self.out_features = out_features
        self.in_features = in_features
        self.dynamic_lds_bytes = self.kernel.lds_bytes
        super().__init__(
            code_object or find_installed_kernel(symbol),
            hip_library,
            symbol,
        )
        self._set_dynamic_shared_bytes(self.dynamic_lds_bytes)

    def _launch_packed(
        self,
        first_packed_weight: torch.Tensor,
        second_packed_weight: torch.Tensor,
        activations: torch.Tensor,
        first_output: torch.Tensor,
        second_output: torch.Tensor,
        *,
        expert_indices: torch.Tensor | None = None,
        expert_offsets: torch.Tensor | None = None,
        tasks: GroupedForwardPairRowTaskWorkspace | None = None,
        stream: int,
    ) -> None:
        """Launch one fused paired row from a route bank or a task bank.

        The two forms are private because they are two call shapes: one shared
        entry point with optional arguments let a task bank slide into the route
        slot once already. `InstalledGroupedForwardPairBankKernel` is the route
        form and `InstalledGroupedForwardPairRowTaskKernel` the task form, which
        is the split the paired backward already uses.
        """
        if first_packed_weight.dtype != torch.uint8:
            raise HIPRuntimeError("fused paired launch needs uint8 packed banks")
        if tuple(first_packed_weight.shape) != tuple(second_packed_weight.shape):
            raise HIPRuntimeError("fused paired banks have different shapes")
        aggregate_rows = paired_forward_rows(activations)
        if tuple(first_output.shape) != (aggregate_rows, self.out_features):
            raise HIPRuntimeError("fused paired output shape is invalid")
        if tuple(second_output.shape) != tuple(first_output.shape):
            raise HIPRuntimeError("fused paired outputs have different shapes")
        if (
            second_output.dtype != torch.bfloat16
            or first_output.dtype != torch.bfloat16
        ):
            raise HIPRuntimeError("fused paired outputs must be bfloat16")
        blocks_per_weight_row = self.config.blocks_per_weight_row
        bytes_per_expert = first_packed_weight.stride(0)
        if self.row_task:
            if tasks is None:
                raise HIPRuntimeError("a fused row-task pair needs a task bank")
            grid, block, _ = self.kernel.launch_configuration(
                self.out_features, tasks.capacity
            )
            packed_arguments = GROUPED_FORWARD_PAIR_BANK_ROW_TASK_ABI.pack(
                {
                    "weights_first": first_packed_weight.data_ptr(),
                    "weights_second": second_packed_weight.data_ptr(),
                    "activations": activations.data_ptr(),
                    "dst_first": first_output.data_ptr(),
                    "dst_second": second_output.data_ptr(),
                    "task_count": tasks.task_count.data_ptr(),
                    "task_experts": tasks.task_experts.data_ptr(),
                    "task_row_starts": tasks.task_row_starts.data_ptr(),
                    "task_row_ends": tasks.task_row_ends.data_ptr(),
                    "nrows_activation": aggregate_rows,
                    "bytes_per_expert": bytes_per_expert,
                }
            )
        else:
            if expert_indices is None or expert_offsets is None:
                raise HIPRuntimeError("a fused serial pair needs the route bank")
            grid, block, _ = self.kernel.launch_configuration(
                self.out_features, int(expert_indices.numel())
            )
            packed_arguments = GROUPED_FORWARD_PAIR_ABI.pack(
                {
                    "weights_first": first_packed_weight.data_ptr(),
                    "weights_second": second_packed_weight.data_ptr(),
                    "activations": activations.data_ptr(),
                    "dst_first": first_output.data_ptr(),
                    "dst_second": second_output.data_ptr(),
                    "expert_indices": expert_indices.data_ptr(),
                    "expert_offsets": expert_offsets.data_ptr(),
                    "num_experts": int(expert_offsets.numel()),
                    "nrows_weight": self.out_features,
                    "nrows_activation": aggregate_rows,
                    "blocks_per_weight_row": blocks_per_weight_row,
                    "bytes_per_expert": bytes_per_expert,
                }
            )
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                *grid,
                *block,
                self.dynamic_lds_bytes,
                ctypes.c_void_p(stream),
                packed_arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )


class InstalledGroupedForwardPairBankKernel(_InstalledGroupedForwardPairKernel):
    """Route-bank form: one launch walks the whole route for both banks."""

    def launch(
        self,
        first_packed_weight: torch.Tensor,
        second_packed_weight: torch.Tensor,
        activations: torch.Tensor,
        first_output: torch.Tensor,
        second_output: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        if self.row_task:
            raise HIPRuntimeError(
                "this body is a row-task paired forward: launch it with a task bank"
            )
        self._launch_packed(
            first_packed_weight,
            second_packed_weight,
            activations,
            first_output,
            second_output,
            expert_indices=expert_indices,
            expert_offsets=expert_offsets,
            stream=stream,
        )


class InstalledGroupedForwardPairRowTaskKernel(_InstalledGroupedForwardPairKernel):
    """Device-row-task form: one launch walks a task bank of one expert's rows."""

    def launch(
        self,
        first_packed_weight: torch.Tensor,
        second_packed_weight: torch.Tensor,
        activations: torch.Tensor,
        first_output: torch.Tensor,
        second_output: torch.Tensor,
        tasks: GroupedForwardPairRowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        if not self.row_task:
            raise HIPRuntimeError(
                "this body is a route-bank paired forward: launch it with the "
                "route bank"
            )
        self._launch_packed(
            first_packed_weight,
            second_packed_weight,
            activations,
            first_output,
            second_output,
            tasks=tasks,
            stream=stream,
        )
