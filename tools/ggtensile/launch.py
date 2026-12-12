"""Launch facts derived from exact problems and canonical physical plans."""

from dataclasses import dataclass
from enum import Enum

from tools.work_group_mapping import mapped_grid_extent

from .batched_mmq_bwd_spec import (
    BatchedBackwardKernelSpec,
    DerivedBatchedBackwardState,
)
from .batched_mmq_fwd_spec import (
    BatchedForwardKernelSpec,
    DerivedBatchedForwardState,
)
from .grouped_mmq_bwd_pair_model import GroupedBackwardPairProblem
from .grouped_mmq_bwd_pair_physical import derive_grouped_backward_pair_physical_plan
from .grouped_mmq_bwd_pair_spec import (
    DerivedGroupedBackwardPairState,
    GroupedBackwardPairKernelSpec,
)
from .grouped_mmq_bwd_physical import derive_grouped_backward_physical_plan
from .grouped_mmq_bwd_spec import (
    DerivedGroupedBackwardState,
    GroupedBackwardKernelSpec,
)
from .grouped_mmq_fwd_model import GroupedForwardProblem
from .grouped_mmq_fwd_pair_model import GroupedForwardPairProblem
from .grouped_mmq_fwd_pair_spec import (
    DerivedGroupedForwardPairState,
    GroupedForwardPairKernelSpec,
)
from .grouped_mmq_fwd_spec import DerivedGroupedForwardState, GroupedForwardKernelSpec
from .mmq_bwd_physical import derive_backward_physical_plan
from .mmq_bwd_spec import BackwardKernelSpec, DerivedBackwardState
from .mmq_fwd_spec import DerivedForwardState, ForwardKernelSpec
from .model import (
    BatchedBackwardProblem,
    BatchedForwardProblem,
    GroupedBackwardProblem,
    ProblemSize,
)


class KernelAbiName(str, Enum):
    OrdinaryForward = "OrdinaryForward"
    OrdinaryBackward = "OrdinaryBackward"
    GroupedForward = "GroupedForward"
    GroupedBackward = "GroupedBackward"
    GroupedBackwardRowTask = "GroupedBackwardRowTask"
    GroupedForwardPair = "GroupedForwardPair"
    GroupedForwardPairRowTask = "GroupedForwardPairRowTask"
    GroupedBackwardPair = "GroupedBackwardPair"
    GroupedBackwardPairRowTask = "GroupedBackwardPairRowTask"
    BatchedForward = "BatchedForward"
    BatchedBackward = "BatchedBackward"


@dataclass(frozen=True)
class LaunchMetadata:
    abi: KernelAbiName
    work_group: tuple[int, int, int]
    grid: tuple[int, int, int]
    static_group_segment_bytes: int
    ownership: str
    row_task_rows: int | None = None
    row_task_capacity: int | None = None
    route_split_factor: int = 1


def ordinary_forward_launch(
    problem: ProblemSize,
    quant_type: str,
    spec: ForwardKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedForwardState.from_problem_spec(problem, quant_type, spec)
    return LaunchMetadata(
        abi,
        spec.geometry.work_group,
        state.grid,
        state.resources.lds_bytes,
        "Dense",
    )


def ordinary_backward_launch(
    problem: ProblemSize,
    quant_type: str,
    spec: BackwardKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedBackwardState.from_problem_spec(problem, quant_type, spec)
    physical = derive_backward_physical_plan(state)
    geometry = spec.geometry
    # Launch as (wgm, k_tiles, m_tiles // wgm) so k_tiles sweeps fastest within
    # each wgm-wide M-strip, keeping the M-strip of grad_output hot in MALL.
    m_tiles = problem.m // geometry.macro_tile0
    k_tiles = problem.k // geometry.macro_tile1
    wgm = geometry.work_group_mapping
    return LaunchMetadata(
        abi,
        geometry.work_group,
        (mapped_grid_extent(1, wgm), k_tiles, m_tiles // wgm),
        physical.resources.lds_bytes,
        "Dense",
    )


def grouped_forward_launch(
    problem: GroupedForwardProblem,
    spec: GroupedForwardKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedGroupedForwardState.from_problem_spec(problem, spec)
    return LaunchMetadata(
        abi,
        state.kernel_spec.geometry.work_group,
        state.grid(problem.max_route_entries),
        state.physical_plan.resources.lds_bytes,
        "SerialRoutes",
    )


def grouped_backward_launch(
    problem: GroupedBackwardProblem,
    spec: GroupedBackwardKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedGroupedBackwardState.from_problem_spec(problem, spec)
    physical = derive_grouped_backward_physical_plan(state)
    geometry = state.spec.compute.geometry
    if state.spec.ownership.is_row_tasks:
        rows = state.spec.ownership.row_task_rows
        capacity = state.row_task_capacity()
        return LaunchMetadata(
            abi,
            geometry.work_group,
            (state.contract.problem_size.k // geometry.macro_tile1, capacity, 1),
            physical.primary.resources.lds_bytes,
            "DeviceRowTasks",
            rows,
            capacity,
        )
    split = state.spec.ownership.split_factor
    return LaunchMetadata(
        abi,
        geometry.work_group,
        (
            mapped_grid_extent(
                state.contract.problem_size.k // geometry.macro_tile1,
                geometry.work_group_mapping,
            ),
            state.contract.max_route_entries,
            split,
        ),
        physical.primary.resources.lds_bytes,
        (
            "SerialRoutes"
            if state.spec.ownership.kind == "Serial"
            else f"SplitRoutes{split}"
        ),
        route_split_factor=split,
    )


def grouped_forward_pair_launch(
    problem: GroupedForwardPairProblem,
    spec: GroupedForwardPairKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedGroupedForwardPairState.from_problem_spec(problem, spec)
    rows = state.kernel_spec.row_task_rows
    if rows is None:
        return LaunchMetadata(
            abi,
            state.kernel_spec.geometry.work_group,
            state.grid(problem.max_route_entries),
            state.physical_plan.resources.lds_bytes,
            "SerialRoutes",
        )
    capacity = state.row_task_capacity(problem.max_route_entries)
    return LaunchMetadata(
        abi,
        state.kernel_spec.geometry.work_group,
        state.row_task_grid(problem.max_route_entries),
        state.physical_plan.resources.lds_bytes,
        "DeviceRowTasks",
        rows,
        capacity,
    )


def grouped_backward_pair_launch(
    problem: GroupedBackwardPairProblem,
    spec: GroupedBackwardPairKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedGroupedBackwardPairState.from_problem_spec(problem, spec)
    physical = derive_grouped_backward_pair_physical_plan(state)
    geometry = state.kernel_spec.compute.geometry
    if state.kernel_spec.route_ownership.is_row_tasks:
        rows = state.kernel_spec.route_ownership.row_task_rows
        capacity = state.row_task_capacity()
        return LaunchMetadata(
            abi,
            geometry.work_group,
            (problem.in_features // geometry.macro_tile1, capacity, 1),
            physical.ordinary.resources.lds_bytes,
            "DeviceRowTasks",
            rows,
            capacity,
        )
    split = state.kernel_spec.route_ownership.split_factor
    return LaunchMetadata(
        abi,
        geometry.work_group,
        (
            mapped_grid_extent(
                problem.in_features // geometry.macro_tile1,
                geometry.work_group_mapping,
            ),
            problem.max_route_entries * split,
            1,
        ),
        physical.ordinary.resources.lds_bytes,
        ("SerialRoutes" if split == 1 else f"PackedSplitRoutes{split}"),
        route_split_factor=split,
    )


def batched_forward_launch(
    problem: BatchedForwardProblem,
    spec: BatchedForwardKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedBatchedForwardState.from_problem_spec(problem, spec)
    return LaunchMetadata(
        abi,
        state.ordinary.kernel_spec.geometry.work_group,
        state.grid,
        state.physical.resources.lds_bytes,
        "BatchedGroupZ",
    )


def batched_backward_launch(
    problem: BatchedBackwardProblem,
    spec: BatchedBackwardKernelSpec,
    abi: KernelAbiName,
) -> LaunchMetadata:
    state = DerivedBatchedBackwardState.from_problem_spec(problem, spec)
    return LaunchMetadata(
        abi,
        state.spec.compute.geometry.work_group,
        state.grid,
        state.physical.resources.lds_bytes,
        "BatchedGroupZ",
    )
