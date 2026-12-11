"""The device route-task bank: its layout, its setup kernel, and the bench builder.

A routed body reads one descriptor per tile of one expert's rows, so a route has
to be turned into that bank on the device before the multiply. The direct
launchers that `bench/` and the screens run fill it from here. The public API has
its native launch run the same setup kernel from C++.
"""

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch

from tools.hip_module import HIPModule, HIPRuntimeError, find_kernel
from tools.mmq_abi import ROW_TASK_SETUP_ABI
from torch_ggml_ops.runtime_contract import paired_row_task_capacity

ROW_TASK_MAX_ROUTE_ENTRIES = 512
ROW_TASK_MAX_ROWS = 256


@dataclass(frozen=True)
class RowTaskWorkspace:
    """One row-task descriptor bank in the production caller's contract."""

    storage: torch.Tensor
    task_count: torch.Tensor
    task_experts: torch.Tensor
    task_row_starts: torch.Tensor
    task_row_ends: torch.Tensor
    capacity: int
    route_entries: int
    row_task_rows: int
    aggregate_rows: int
    # The physical expert count of the deployed weight bank. The setup kernel
    # drops any group whose id is at or above it, and the two Python launch
    # paths that build task banks used to pass the group count here instead,
    # which silently dropped every group named above it.
    expert_bound: int

    @classmethod
    def allocate(
        cls,
        reference: torch.Tensor,
        *,
        route_entries: int,
        expert_bound: int,
        row_tile: int = 64,
    ) -> Self:
        """Size a task bank for the routed rows of `reference`.

        The reference is the routed activation or gradient tensor, so its row
        count is the aggregate row count the consumer bodies and the setup
        kernel both report. `expert_bound` is the deployed weight bank's expert
        count, which is the bound the setup kernel validates group ids against.
        It is not the group count and the two differ on any route that names a
        subset of the bank.
        """

        aggregate_rows = int(reference.shape[0])
        if route_entries <= 0 or route_entries > ROW_TASK_MAX_ROUTE_ENTRIES:
            raise HIPRuntimeError("row-task route entry count is outside the contract")
        if expert_bound <= 0 or expert_bound < route_entries:
            raise HIPRuntimeError("row-task expert bound is outside the contract")
        if aggregate_rows <= 0 or not 0 < row_tile <= ROW_TASK_MAX_ROWS:
            raise HIPRuntimeError(
                "row-task workspace requires positive rows and at most M256 tiles"
            )
        # One task per tile of each active group plus one per active group.
        capacity = paired_row_task_capacity(aggregate_rows, route_entries, row_tile)
        storage = torch.empty(
            1 + 3 * capacity,
            device=reference.device,
            dtype=torch.int32,
        )
        return cls(
            storage,
            storage[:1],
            storage[1 : 1 + capacity],
            storage[1 + capacity : 1 + 2 * capacity],
            storage[1 + 2 * capacity :],
            capacity,
            route_entries,
            row_tile,
            aggregate_rows,
            expert_bound,
        )


def check_expert_bound(expert_indices: torch.Tensor, experts: int) -> None:
    """Fail if a route names an expert at or above the bank's expert count.

    The setup kernel drops every group whose id is at or above the bound, so a
    route that exceeds it would lose rows silently rather than go wrong loudly.
    The check reads the route back to the host, which is why it is the caller's
    decision and not part of a launch: once per route, before a timed region, it
    costs a synchronisation. Once per call in a training loop it would drain the
    stream on every layer.
    """

    if not expert_indices.numel():
        return
    highest = int(expert_indices.max())
    if highest >= experts:
        raise HIPRuntimeError(
            f"row-task route names expert {highest} but the bank holds {experts}"
        )


class RowTaskSetup(HIPModule):
    """The installed device-only cumulative-route task builder."""

    SYMBOL = "grouped_row_task_setup"

    def __init__(
        self,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        super().__init__(
            code_object or find_kernel(self.SYMBOL),
            hip_library,
            self.SYMBOL,
        )

    def launch(
        self,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        workspace: RowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        tensors = (
            expert_indices,
            expert_offsets,
            workspace.storage,
            workspace.task_count,
            workspace.task_experts,
            workspace.task_row_starts,
            workspace.task_row_ends,
        )
        if any(not tensor.is_cuda or not tensor.is_contiguous() for tensor in tensors):
            raise HIPRuntimeError("row-task setup requires contiguous HIP tensors")
        if expert_indices.dtype != torch.int64 or expert_offsets.dtype != torch.int32:
            raise HIPRuntimeError("row-task setup route dtypes are invalid")
        if workspace.storage.dtype != torch.int32:
            raise HIPRuntimeError("row-task workspace must be int32")
        route_entries = int(expert_indices.numel())
        if route_entries != workspace.route_entries:
            raise HIPRuntimeError("row-task workspace route count does not match")
        if int(expert_offsets.numel()) != route_entries:
            raise HIPRuntimeError("row-task route metadata lengths must match")
        expected_capacity = paired_row_task_capacity(
            workspace.aggregate_rows, route_entries, workspace.row_task_rows
        )
        if workspace.capacity != expected_capacity:
            raise HIPRuntimeError("row-task workspace capacity does not match")
        if len({tensor.device for tensor in tensors}) != 1:
            raise HIPRuntimeError("row-task setup tensors must share one device")
        packed_arguments = ROW_TASK_SETUP_ABI.pack(
            {
                "expert_indices": expert_indices.data_ptr(),
                "expert_offsets": expert_offsets.data_ptr(),
                "task_count": workspace.task_count.data_ptr(),
                "task_experts": workspace.task_experts.data_ptr(),
                "task_row_starts": workspace.task_row_starts.data_ptr(),
                "task_row_ends": workspace.task_row_ends.data_ptr(),
                "num_experts": workspace.expert_bound,
                "num_groups": route_entries,
                "nrows_activation": workspace.aggregate_rows,
                "row_tile": workspace.row_task_rows,
            }
        )
        self.launch_kernel((1, 1, 1), (256, 1, 1), 0, packed_arguments, stream)


def build_task_bank(
    reference: torch.Tensor,
    route: Any,
    *,
    expert_bound: int,
    row_tile: int,
    workspace_type: type[RowTaskWorkspace],
    stack: contextlib.ExitStack,
) -> RowTaskWorkspace:
    """Return the device row-task bank for one route, in the caller's stack.

    Every family that reads a task bank - the HIP bodies and the prepacked ones -
    allocates it here, so the expert bound and the row tile cannot drift between
    them. The bound is the deployed bank's expert count, not the route's group
    count: the setup kernel drops every group whose id is at or above it, and a
    route names a subset of the bank. `workspace_type` stays the caller's choice
    because a paired kernel caps its tile lower than the general one.
    """

    setup = stack.enter_context(RowTaskSetup())
    # Once per route, outside every timed region, the route is checked against
    # the bank: the setup kernel would drop an out-of-range group instead.
    check_expert_bound(route.expert_indices, expert_bound)
    tasks = workspace_type.allocate(
        reference,
        route_entries=int(route.expert_indices.numel()),
        expert_bound=expert_bound,
        row_tile=row_tile,
    )
    setup.launch(
        route.expert_indices,
        route.expert_offsets,
        tasks,
        stream=torch.cuda.current_stream().cuda_stream,
    )
    return tasks


class GroupedForwardPairRowTaskWorkspace(RowTaskWorkspace):
    """Row-task workspace for the paired kernels, which use J64 tiles."""

    @classmethod
    def allocate(
        cls,
        reference: torch.Tensor,
        *,
        route_entries: int,
        expert_bound: int,
        row_tile: int = 64,
    ) -> Self:
        if not 0 < row_tile <= 64:
            raise HIPRuntimeError(
                "paired row-task workspace requires positive rows and at most J64"
            )
        return super().allocate(
            reference,
            route_entries=route_entries,
            expert_bound=expert_bound,
            row_tile=row_tile,
        )
