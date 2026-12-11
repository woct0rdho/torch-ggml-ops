"""HIP launch modules driven by a deployment plan instead of a GGTensile spec.

Each class here binds one argument contract to one plan: it validates the
tensors the caller hands it against the plan's geometry, packs the arguments and
launches with the planned grid, block and shared-memory request. Nothing in this
module knows whether a GGTensile catalog also carries the key, which is what
makes a HIP-only problem first class.

The launch signatures match the GGTensile modules of the same operation, so a
caller selects an implementation without branching on the argument shape.
"""

import ctypes
from pathlib import Path

import torch

from tools.hip_module import HIPModule, HIPRuntimeError, PackedKernelArguments
from tools.mmq_abi import (
    DENSE_BACKWARD_SPLIT_K_ABI,
    FIXED_GROUPED_BACKWARD_ABI,
    FIXED_GROUPED_FORWARD_ABI,
    GROUPED_FORWARD_ABI,
    GROUPED_FORWARD_ROW_TASK_ABI,
    ORDINARY_BACKWARD_ABI,
    ORDINARY_FORWARD_ABI,
    SPLIT_K_REDUCE_ABI,
)
from tools.mmq_hip_deployment import SPLIT_K_REDUCE_SYMBOL, split_k_reduce_configuration
from tools.mmq_hip_row_task import GroupedForwardPairRowTaskWorkspace
from tools.mmq_launch_plan import CaseGeometry, LaunchPlan
from tools.mmq_ownership import Ownership
from tools.mmq_runtime import find_installed_kernel


class _PlannedModule(HIPModule):
    """Base of every plan-driven module: tensor checks, packing and one launch."""

    def __init__(
        self,
        plan: LaunchPlan,
        geometry: CaseGeometry,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        self.plan = plan
        self.geometry = geometry
        super().__init__(
            code_object or find_installed_kernel(plan.symbol),
            hip_library,
            plan.symbol,
        )
        if plan.dynamic_shared_bytes:
            self._set_dynamic_shared_bytes(plan.dynamic_shared_bytes)

    def _check_map(self, tensors: tuple[torch.Tensor, ...]) -> None:
        """Check the properties every kernel argument map shares."""

        if any(not tensor.is_cuda for tensor in tensors):
            raise HIPRuntimeError("all launch tensors must be on a HIP device")
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise HIPRuntimeError("all launch tensors must be contiguous")
        if len({tensor.device for tensor in tensors}) != 1:
            raise HIPRuntimeError("all launch tensors must be on the same device")

    def _check_packed(self, packed_weight: torch.Tensor) -> None:
        """Check the packed bank every operation shares."""

        if packed_weight.dtype != torch.uint8:
            raise HIPRuntimeError("packed_weight must be uint8")
        if packed_weight.numel() != self.geometry.packed_weight_bytes:
            raise HIPRuntimeError("packed_weight size does not match the plan")

    def _check_grouped_packed(self, packed_weight: torch.Tensor, groups: int) -> None:
        """Check a bank that stacks `groups` views of one projection."""

        if packed_weight.dtype != torch.uint8:
            raise HIPRuntimeError("packed_weight must be uint8")
        if packed_weight.numel() != self.geometry.packed_weight_bytes * groups:
            raise HIPRuntimeError("packed_weight size does not match the group stack")

    def _check_activations(self, activations: torch.Tensor) -> None:
        if activations.dtype != torch.uint8:
            raise HIPRuntimeError("activations must be the uint8 Q8_1 workspace")

    def _check_bfloat16(
        self, tensor: torch.Tensor, shape: tuple[int, ...], name: str
    ) -> None:
        if tensor.dtype != torch.bfloat16:
            raise HIPRuntimeError(f"{name} must be BF16")
        if tuple(tensor.shape) != shape:
            raise HIPRuntimeError(f"{name} shape does not match the plan")

    def _launch(
        self,
        arguments: PackedKernelArguments,
        *,
        stream: int,
        grid_y: int | None = None,
    ) -> None:
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        grid = self.plan.grid(grid_y)
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                *grid,
                *self.plan.block,
                self.plan.dynamic_shared_bytes,
                ctypes.c_void_p(stream),
                arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )


class HipOrdinaryForwardModule(_PlannedModule):
    """One dense forward body launched from its plan."""

    def launch(
        self,
        packed_weight: torch.Tensor,
        activations: torch.Tensor,
        output: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        geometry = self.geometry
        self._check_map((packed_weight, activations, output))
        self._check_packed(packed_weight)
        self._check_activations(activations)
        self._check_bfloat16(output, (geometry.rows, geometry.out_features), "output")
        self._launch(
            ORDINARY_FORWARD_ABI.pack(
                {
                    "packed_weight": packed_weight.data_ptr(),
                    "activations": activations.data_ptr(),
                    "output": output.data_ptr(),
                    "nrows_weight": geometry.out_features,
                    "nrows_activation": geometry.rows,
                    "nrows_activation_padded": geometry.rows,
                    "blocks_per_weight_row": geometry.blocks_per_weight_row,
                }
            ),
            stream=stream,
        )


class HipOrdinaryBackwardModule(_PlannedModule):
    """One dense backward body launched from its plan."""

    def launch(
        self,
        grad_output: torch.Tensor,
        packed_weight: torch.Tensor,
        grad_input: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        geometry = self.geometry
        self._check_map((grad_output, packed_weight, grad_input))
        self._check_packed(packed_weight)
        self._check_bfloat16(
            grad_output, (geometry.rows, geometry.out_features), "grad_output"
        )
        self._check_bfloat16(
            grad_input, (geometry.rows, geometry.in_features), "grad_input"
        )
        self._launch(
            ORDINARY_BACKWARD_ABI.pack(
                {
                    "grad_output": grad_output.data_ptr(),
                    "packed_weight": packed_weight.data_ptr(),
                    "grad_input": grad_input.data_ptr(),
                    "rows": geometry.rows,
                    "out_features": geometry.out_features,
                    "in_features": geometry.in_features,
                    "blocks_per_weight_row": geometry.blocks_per_weight_row,
                }
            ),
            stream=stream,
        )


class HipOrdinaryBackwardSplitKModule(_PlannedModule):
    """One split-contraction dense backward body and its partial workspace."""

    def __init__(
        self,
        plan: LaunchPlan,
        geometry: CaseGeometry,
        split_chunk: int,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        self.split_chunk = split_chunk
        super().__init__(plan, geometry, code_object, hip_library)

    def allocate(self, device: torch.device) -> torch.Tensor:
        """Return the FP32 partial tiles one launch writes."""

        geometry = self.geometry
        return torch.empty(
            (self.plan.split_slices, geometry.rows, geometry.in_features),
            dtype=torch.float32,
            device=device,
        )

    def launch(
        self,
        grad_output: torch.Tensor,
        packed_weight: torch.Tensor,
        partials: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        geometry = self.geometry
        self._check_map((grad_output, packed_weight, partials))
        self._launch(
            DENSE_BACKWARD_SPLIT_K_ABI.pack(
                {
                    "grad_output": grad_output.data_ptr(),
                    "packed_weight": packed_weight.data_ptr(),
                    "partials": partials.data_ptr(),
                    "rows": geometry.rows,
                    "out_features": geometry.out_features,
                    "in_features": geometry.in_features,
                    "blocks_per_weight_row": geometry.blocks_per_weight_row,
                    "split_chunk": self.split_chunk,
                }
            ),
            stream=stream,
        )


class HipGroupedForwardModule(_PlannedModule):
    """One routed single-bank forward body, serial or device row task."""

    def launch(
        self,
        packed_weight: torch.Tensor,
        activations: torch.Tensor,
        output: torch.Tensor,
        expert_indices: torch.Tensor | None = None,
        expert_offsets: torch.Tensor | None = None,
        tasks: GroupedForwardPairRowTaskWorkspace | None = None,
        *,
        stream: int,
    ) -> None:
        geometry = self.geometry
        if geometry.physical_experts <= 0:
            raise HIPRuntimeError("a routed launch needs the physical expert count")
        self._check_map((packed_weight, activations, output))
        self._check_activations(activations)
        self._check_bfloat16(output, (geometry.rows, geometry.out_features), "output")
        shared = {
            "activations": activations.data_ptr(),
            "nrows_activation": geometry.rows,
            "bytes_per_expert": geometry.bytes_per_expert,
        }
        if self.plan.ownership is Ownership.DEVICE_ROW_TASKS:
            if tasks is None:
                raise HIPRuntimeError("a device row-task body needs its task bank")
            self._launch(
                GROUPED_FORWARD_ROW_TASK_ABI.pack(
                    {
                        "weights": packed_weight.data_ptr(),
                        "dst": output.data_ptr(),
                        "task_count": tasks.task_count.data_ptr(),
                        "task_experts": tasks.task_experts.data_ptr(),
                        "task_row_starts": tasks.task_row_starts.data_ptr(),
                        "task_row_ends": tasks.task_row_ends.data_ptr(),
                        **shared,
                    }
                ),
                stream=stream,
                grid_y=int(tasks.capacity),
            )
            return
        if expert_indices is None or expert_offsets is None:
            raise HIPRuntimeError("a serial routed body needs the route bank")
        self._launch(
            GROUPED_FORWARD_ABI.pack(
                {
                    "weights": packed_weight.data_ptr(),
                    "dst": output.data_ptr(),
                    "expert_indices": expert_indices.data_ptr(),
                    "expert_offsets": expert_offsets.data_ptr(),
                    "num_experts": geometry.physical_experts,
                    "nrows_weight": geometry.out_features,
                    "blocks_per_weight_row": geometry.blocks_per_weight_row,
                    **shared,
                }
            ),
            stream=stream,
            grid_y=int(expert_indices.numel()),
        )


class HipFixedGroupedForwardModule(_PlannedModule):
    """One fixed-group forward body launched from its plan."""

    def launch(
        self,
        packed_weight: torch.Tensor,
        activations: torch.Tensor,
        output: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        geometry = self.geometry
        groups = int(packed_weight.shape[0])
        self._check_map((packed_weight, activations, output))
        self._check_grouped_packed(packed_weight, groups)
        self._check_activations(activations)
        self._check_bfloat16(
            output, (geometry.rows, groups, geometry.out_features), "output"
        )
        self._launch(
            FIXED_GROUPED_FORWARD_ABI.pack(
                {
                    "packed_weight": packed_weight.data_ptr(),
                    "activations": activations.data_ptr(),
                    "output": output.data_ptr(),
                    "tokens": geometry.rows,
                    "out_features": geometry.out_features,
                    "bytes_per_group": geometry.bytes_per_expert,
                }
            ),
            stream=stream,
        )


class HipFixedGroupedBackwardModule(_PlannedModule):
    """One fixed-group backward body launched from its plan."""

    def launch(
        self,
        grad_output: torch.Tensor,
        packed_weight: torch.Tensor,
        grad_input: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        geometry = self.geometry
        groups = int(packed_weight.shape[0])
        self._check_map((grad_output, packed_weight, grad_input))
        self._check_grouped_packed(packed_weight, groups)
        self._check_bfloat16(
            grad_output, (geometry.rows, groups, geometry.out_features), "grad_output"
        )
        self._check_bfloat16(
            grad_input, (geometry.rows, groups, geometry.in_features), "grad_input"
        )
        self._launch(
            FIXED_GROUPED_BACKWARD_ABI.pack(
                {
                    "grad_output": grad_output.data_ptr(),
                    "packed_weight": packed_weight.data_ptr(),
                    "grad_input": grad_input.data_ptr(),
                    "tokens": geometry.rows,
                    "out_features": geometry.out_features,
                    "bytes_per_group": geometry.bytes_per_expert,
                }
            ),
            stream=stream,
        )


class InstalledSplitKReduceModule(HIPModule):
    """Sum split-contraction partial tiles in ascending slice order."""

    def __init__(
        self,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        selected = code_object or find_installed_kernel(SPLIT_K_REDUCE_SYMBOL)
        super().__init__(selected, hip_library, SPLIT_K_REDUCE_SYMBOL)

    def launch(
        self,
        partials: torch.Tensor,
        grad_input: torch.Tensor,
        rows: int,
        in_features: int,
        slices: int,
        *,
        stream: int,
    ) -> None:
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        packed_arguments = SPLIT_K_REDUCE_ABI.pack(
            {
                "partials": partials.data_ptr(),
                "grad_input": grad_input.data_ptr(),
                "rows": rows,
                "in_features": in_features,
                "splits": slices,
            }
        )
        grid, block, shared_memory = split_k_reduce_configuration(rows, in_features)
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                *grid,
                *block,
                shared_memory,
                ctypes.c_void_p(stream),
                packed_arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )
