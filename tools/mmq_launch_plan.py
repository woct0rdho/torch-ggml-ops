"""One launch plan per deployed problem, whichever implementation serves it.

`bench/`, the public launcher and the tests all need the same three things for a
HIP kernel: which code object, which argument contract, and which geometry to
launch it with. The deployment already records all three. This module turns a
deployment case into them without asking the GGTensile side for anything, which
is what lets a HIP-only problem be launched by the same code path as a problem
that a GGTensile key also covers.

The plan is deliberately per case rather than per symbol: two keys can select the
same body and still differ in the grid, because a dense grid depends on the row
count and a routed grid on the route bank. `grid_y_source` says whether the
recorded Y is the launch's or belongs to the call.
"""

from dataclasses import dataclass
from enum import Enum

from tools.mmq_bundle_wrapper_source import (
    DenseBackwardConfig,
    ForwardConfig,
    ForwardKind,
)
from tools.mmq_hip_deployment import (
    GroupedForwardControl,
    control_inventory,
    select_hip_control,
)
from tools.mmq_ownership import Ownership
from tools.mmq_quant_formats import packed_blocks_per_row, packed_row_bytes
from tools.workload_prior import LEARNED_PRIOR_FOR_FAMILY, expert_prior_experts


class GridY(str, Enum):
    """What supplies a plan's middle grid extent."""

    STATIC = "static"
    ROUTE_ENTRIES = "route_entries"
    TASK_CAPACITY = "task_capacity"


@dataclass(frozen=True)
class CaseGeometry:
    """The problem itself, as the kernel arguments describe it.

    These are pure functions of the quantization format and the problem shape, so
    a launch plan can be built before any tensor exists and the same values serve
    the bench, the public entry point and a test.
    """

    quant_type: str
    rows: int
    out_features: int
    in_features: int
    packed_row_bytes: int
    blocks_per_weight_row: int
    bytes_per_expert: int
    physical_experts: int

    @property
    def packed_weight_bytes(self) -> int:
        return self.out_features * self.packed_row_bytes


def case_geometry(
    quant_type: str,
    rows: int,
    out_features: int,
    in_features: int,
    *,
    family: str,
) -> CaseGeometry:
    """Return the kernel-argument geometry of one deployed problem."""

    row_bytes = packed_row_bytes(quant_type, in_features)
    return CaseGeometry(
        quant_type=quant_type,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        packed_row_bytes=row_bytes,
        blocks_per_weight_row=packed_blocks_per_row(quant_type, in_features),
        bytes_per_expert=out_features * row_bytes,
        physical_experts=expert_prior_experts(LEARNED_PRIOR_FOR_FAMILY[family]),
    )


@dataclass(frozen=True)
class LaunchPlan:
    """One HIP launch: the body, its grid and its shared-memory request."""

    operation: str
    symbol: str
    ownership: Ownership
    grid_x: int
    grid_y: int
    grid_y_source: GridY
    grid_z: int
    block: tuple[int, int, int]
    dynamic_shared_bytes: int
    row_task_rows: int = 0
    split_slices: int = 0

    def grid(self, grid_y: int | None = None) -> tuple[int, int, int]:
        """Return the grid, substituting the extent the call owns."""

        if self.grid_y_source is GridY.STATIC:
            return (self.grid_x, self.grid_y, self.grid_z)
        if grid_y is None:
            raise ValueError(
                f"{self.symbol} takes its grid Y from the {self.grid_y_source.value}"
            )
        return (self.grid_x, grid_y, self.grid_z)


def hip_plan(
    operation: str,
    quant_type: str,
    rows: int,
    out_features: int,
    in_features: int,
    *,
    route_entries: int,
) -> LaunchPlan:
    """Return the plan of the body HIP would serve this key with.

    The public resolution may hand the key to GGTensile. A caller that asks for
    the HIP implementation still needs a plan, and the body it gets is the one
    the HIP catalog selects for the key - not the symbol the public table
    carries, which would be the GGTensile one.
    """

    if operation in {"OrdinaryForward", "OrdinaryBackward"} or operation.startswith(
        "Fixed"
    ):
        control = select_hip_control(
            operation, quant_type, rows, out_features, in_features
        )
        symbol = control.symbol
    elif operation in {"GroupedForward", "GroupedForwardPair"} or operation in {
        "GroupedBackward",
        "GroupedBackwardPair",
    }:
        from tools.mmq_hip_deployment import select_routed_control

        symbol = select_routed_control(
            operation, quant_type, out_features, in_features, rows, route_entries
        ).symbol
    else:
        raise ValueError(f"{operation} has no HIP launch plan")
    return launch_plan(operation, quant_type, rows, out_features, in_features, symbol)


def launch_plan(
    operation: str,
    quant_type: str,
    rows: int,
    out_features: int,
    in_features: int,
    symbol: str,
) -> LaunchPlan:
    """Return the HIP launch plan of one deployed problem.

    Every branch reads the geometry from the control that serves the key - the
    same accessor the deployment generator uses - so the plan and the generated
    record cannot drift apart. The arguments are the key's fields rather than a
    case object, because the deployment case is built from this module's caller
    and must not be imported back into it.
    """

    if operation in {"OrdinaryForward", "OrdinaryBackward"}:
        control = select_hip_control(
            operation, quant_type, rows, out_features, in_features
        )
        grid, block, shared = control.launch_configuration(
            rows, out_features, in_features
        )
        config = control_inventory()[control.symbol].config
        split_slices = (
            int(config.split_k) if isinstance(config, DenseBackwardConfig) else 0
        )
        return LaunchPlan(
            operation=operation,
            symbol=control.symbol,
            ownership=Ownership.SERIAL,
            grid_x=grid[0],
            grid_y=grid[1],
            grid_y_source=GridY.STATIC,
            grid_z=grid[2],
            block=block,
            dynamic_shared_bytes=shared,
            split_slices=split_slices,
        )
    if operation in {"FixedGroupedForward", "FixedGroupedBackward"}:
        control = select_hip_control(
            operation, quant_type, rows, out_features, in_features
        )
        grid, block, shared = control.launch_configuration(
            rows, out_features, in_features
        )
        return LaunchPlan(
            operation=operation,
            symbol=control.symbol,
            ownership=Ownership.SERIAL,
            grid_x=grid[0],
            grid_y=grid[1],
            grid_y_source=GridY.STATIC,
            grid_z=grid[2],
            block=block,
            dynamic_shared_bytes=shared,
        )
    if operation in {"GroupedForward", "GroupedForwardPair"}:
        config = control_inventory()[symbol].config
        if not isinstance(config, ForwardConfig) or config.kind not in {
            ForwardKind.GROUPED_SERIAL,
            ForwardKind.GROUPED_ROW_TASK,
        }:
            raise ValueError(f"{symbol} is not a routed grouped-forward body")
        grouped = GroupedForwardControl(symbol, control_inventory()[symbol])
        grid, block, shared = grouped.launch_configuration(out_features, 1)
        device_row_tasks = config.kind is ForwardKind.GROUPED_ROW_TASK
        return LaunchPlan(
            operation=operation,
            symbol=symbol,
            ownership=(
                Ownership.DEVICE_ROW_TASKS if device_row_tasks else Ownership.SERIAL
            ),
            grid_x=grid[0],
            grid_y=0,
            grid_y_source=(
                GridY.TASK_CAPACITY if device_row_tasks else GridY.ROUTE_ENTRIES
            ),
            grid_z=grid[2],
            block=block,
            dynamic_shared_bytes=shared,
            row_task_rows=config.j if device_row_tasks else 0,
        )
    if operation in {"GroupedBackward", "GroupedBackwardPair"}:
        from tools.mmq_hip_grouped_bwd import InstalledGroupedBackwardRowTaskControl
        from tools.mmq_hip_grouped_pair_bwd import (
            InstalledGroupedBackwardPairRowTaskControl,
        )

        control_type = (
            InstalledGroupedBackwardPairRowTaskControl
            if operation == "GroupedBackwardPair"
            else InstalledGroupedBackwardRowTaskControl
        )
        grid, block, shared, row_task_rows = control_type.record_geometry(
            symbol, out_features, in_features
        )
        return LaunchPlan(
            operation=operation,
            symbol=symbol,
            ownership=Ownership.DEVICE_ROW_TASKS,
            grid_x=grid[0],
            grid_y=0,
            grid_y_source=GridY.TASK_CAPACITY,
            grid_z=grid[2],
            block=block,
            dynamic_shared_bytes=shared,
            row_task_rows=row_task_rows,
        )
    raise ValueError(f"{operation} has no HIP launch plan")
