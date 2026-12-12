"""Unified kernel launch geometry for HIP MMQ, GGTensile MMQ, and HIP MMB.

Both `bundle_codegen` (C++ deployment tables) and `direct_launcher` (tests and
benchmarks) derive grid, workgroup, dynamic LDS, row-task tile, and split-K
geometry through this module so generated records and direct launches cannot
drift apart.
"""

import math
from dataclasses import dataclass

from tools.hip_wrapper_codegen import (
    DenseBackwardConfig,
    ForwardConfig,
    ForwardKind,
    GroupedBackwardConfig,
    GroupedBackwardKind,
    KernelConfig,
    MmbConfig,
    split_k_chunk,
    split_k_step,
)
from tools.schema import (
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Category,
    GridY,
    Operation,
)

SPLIT_K_REDUCE_SYMBOL = "dense_bwd_split_k_reduce"
ROW_TASK_SETUP_SYMBOL = "grouped_row_task_setup"


@dataclass(frozen=True)
class LaunchPlan:
    """Complete launch geometry for one kernel on one problem shape."""

    operation: Operation
    category: Category
    symbol: str
    grid_x: int
    grid_y: int
    grid_y_source: GridY
    grid_z: int
    block: tuple[int, int, int]
    dynamic_shared_bytes: int
    grid_y_scale: int = 1
    row_task_rows: int = 0
    row_task_capacity: int = 0
    split_slices: int = 0
    split_chunk: int = 0

    @property
    def uses_row_tasks(self) -> bool:
        return self.row_task_rows > 0

    def grid(self, dynamic_extent: int | None = None) -> tuple[int, int, int]:
        """Return `(grid_x, grid_y, grid_z)`, substituting dynamic extent when needed."""

        if self.grid_y_source is GridY.STATIC:
            return (self.grid_x, self.grid_y, self.grid_z)
        if dynamic_extent is None:
            raise ValueError(
                f"{self.symbol} requires dynamic grid Y from {self.grid_y_source.value}"
            )
        return (self.grid_x, dynamic_extent * self.grid_y_scale, self.grid_z)


MAX_GRID_YZ = 65535
MAX_DYNAMIC_SHARED_BYTES = 65536


def _validate_launch_plan(plan: LaunchPlan) -> LaunchPlan:
    if plan.grid_y_source is GridY.STATIC and plan.grid_y > MAX_GRID_YZ:
        raise ValueError(
            f"{plan.symbol} grid_y={plan.grid_y} exceeds HIP limit {MAX_GRID_YZ}"
        )
    if plan.grid_z > MAX_GRID_YZ:
        raise ValueError(
            f"{plan.symbol} grid_z={plan.grid_z} exceeds HIP limit {MAX_GRID_YZ}"
        )
    if plan.dynamic_shared_bytes > MAX_DYNAMIC_SHARED_BYTES:
        raise ValueError(
            f"{plan.symbol} dynamic_shared_bytes={plan.dynamic_shared_bytes} "
            f"exceeds gfx1151 LDS limit {MAX_DYNAMIC_SHARED_BYTES}"
        )
    return plan


def split_k_reduce_configuration(
    rows: int, in_features: int
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """Return `(grid, block, shared_bytes)` for the split-K partial reduction."""

    count = rows * in_features
    blocks = min(1024, max(1, math.ceil(count / 256)))
    return ((blocks, 1, 1), (256, 1, 1), 0)


def plan_for_hip_config(
    operation: Operation,
    symbol: str,
    config: KernelConfig,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    groups: int = 1,
) -> LaunchPlan:
    """Derive a LaunchPlan directly from a HIP kernel build configuration."""

    if isinstance(config, MmbConfig):
        if operation.is_forward != config.forward or operation.is_pair != config.pair:
            raise ValueError(
                f"MMB config for {symbol!r} disagrees with operation {operation.value}"
            )
        if (out_features, in_features) != (config.out_features, config.in_features):
            raise ValueError(
                f"MMB kernel {symbol!r} is built for "
                f"({config.out_features}, {config.in_features}), "
                f"not ({out_features}, {in_features})"
            )
        written = out_features if config.forward else in_features
        if written % config.column_tile:
            raise ValueError(
                f"MMB kernel {symbol!r} requires written extent ({written}) "
                f"divisible by column_tile ({config.column_tile})"
            )
        banks = 2 if operation is Operation.GROUPED_PAIR_FWD else 1
        return _validate_launch_plan(
            LaunchPlan(
                operation=operation,
                category=MMB_HIP,
                symbol=symbol,
                grid_x=banks * written // config.column_tile,
                grid_y=0,
                grid_y_source=GridY.TASK_CAPACITY,
                grid_z=1,
                block=config.block,
                dynamic_shared_bytes=0,
                row_task_rows=config.row_tile,
            )
        )

    if isinstance(config, ForwardConfig):
        if config.kind is ForwardKind.DENSE:
            if out_features % config.tile_i:
                raise ValueError(
                    f"{symbol} requires out_features ({out_features}) divisible by "
                    f"{config.tile_i}"
                )
            return _validate_launch_plan(
                LaunchPlan(
                    operation=operation,
                    category=MMQ_HIP,
                    symbol=symbol,
                    grid_x=out_features // config.tile_i,
                    grid_y=math.ceil(rows / config.j),
                    grid_y_source=GridY.STATIC,
                    grid_z=1,
                    block=config.block,
                    dynamic_shared_bytes=config.dynamic_shared_bytes,
                )
            )

        if config.kind is ForwardKind.BATCHED:
            if config.groups <= 0 or config.groups != groups:
                raise ValueError(
                    f"{symbol} is built for groups={config.groups}, not {groups}"
                )
            if out_features % config.tile_i:
                raise ValueError(
                    f"{symbol} requires out_features ({out_features}) divisible by "
                    f"{config.tile_i}"
                )
            return _validate_launch_plan(
                LaunchPlan(
                    operation=operation,
                    category=MMQ_HIP,
                    symbol=symbol,
                    grid_x=out_features // config.tile_i,
                    grid_y=math.ceil(rows / config.j),
                    grid_y_source=GridY.STATIC,
                    grid_z=config.groups,
                    block=config.block,
                    dynamic_shared_bytes=config.dynamic_shared_bytes,
                )
            )

        if config.kind in (ForwardKind.GROUPED_SERIAL, ForwardKind.GROUPED_ROW_TASK):
            if out_features % config.tile_i:
                raise ValueError(
                    f"{symbol} requires out_features ({out_features}) divisible by "
                    f"{config.tile_i}"
                )
            tile_count = (2 if config.pair_bank else 1) * (
                out_features // config.tile_i
            )
            device_row_tasks = config.kind is ForwardKind.GROUPED_ROW_TASK
            return _validate_launch_plan(
                LaunchPlan(
                    operation=operation,
                    category=MMQ_HIP,
                    symbol=symbol,
                    grid_x=tile_count,
                    grid_y=0,
                    grid_y_source=(
                        GridY.TASK_CAPACITY if device_row_tasks else GridY.ROUTE_ENTRIES
                    ),
                    grid_z=1,
                    block=config.block,
                    dynamic_shared_bytes=config.dynamic_shared_bytes,
                    row_task_rows=config.j if device_row_tasks else 0,
                )
            )

        raise ValueError(f"{symbol} has non-compute forward kind {config.kind}")

    if isinstance(config, DenseBackwardConfig):
        if config.m_tiles_per_wave < 1:
            raise ValueError(f"{symbol} requires positive m_tiles_per_wave")
        if config.exact_out_features and config.exact_out_features != out_features:
            raise ValueError(
                f"{symbol} is built for out_features={config.exact_out_features}, "
                f"not {out_features}"
            )
        if config.exact_in_features and config.exact_in_features != in_features:
            raise ValueError(
                f"{symbol} is built for in_features={config.exact_in_features}, "
                f"not {in_features}"
            )
        m_per_block = 16 * config.m_tiles_per_wave * config.active_waves
        n_per_block = 16 * config.n_tiles
        m_blocks = math.ceil(rows / m_per_block)
        n_blocks = math.ceil(in_features / n_per_block)
        if config.full_tiles and (
            rows % m_per_block
            or in_features % n_per_block
            or out_features % config.k_iteration
        ):
            raise ValueError(
                f"{symbol} stages whole tiles only: rows ({rows}) % {m_per_block}, "
                f"in_features ({in_features}) % {n_per_block}, "
                f"out_features ({out_features}) % {config.k_iteration} must be zero"
            )
        if config.split_k:
            if config.group_m:
                raise ValueError(f"{symbol}: split-K kernels cannot group in M")
            step = split_k_step(config.k_iteration)
            if config.exact_out_features % step:
                raise ValueError(
                    f"{symbol}: exact_out_features must be divisible by {step}"
                )
            return _validate_launch_plan(
                LaunchPlan(
                    operation=operation,
                    category=MMQ_HIP,
                    symbol=symbol,
                    grid_x=m_blocks,
                    grid_y=n_blocks,
                    grid_y_source=GridY.STATIC,
                    grid_z=config.split_k,
                    block=(128, 1, 1),
                    dynamic_shared_bytes=0,
                    split_slices=config.split_k,
                    split_chunk=split_k_chunk(
                        config.exact_out_features, config.split_k, config.k_iteration
                    ),
                )
            )
        if config.group_m:
            if config.full_tiles and m_blocks % config.group_m:
                raise ValueError(
                    f"{symbol} has full_tiles=True and group_m={config.group_m}, "
                    f"which must divide m_blocks={m_blocks}"
                )
            grid_x = config.group_m
            grid_y = n_blocks
            grid_z = math.ceil(m_blocks / config.group_m)
        else:
            grid_x = m_blocks
            grid_y = n_blocks
            grid_z = 1
        return _validate_launch_plan(
            LaunchPlan(
                operation=operation,
                category=MMQ_HIP,
                symbol=symbol,
                grid_x=grid_x,
                grid_y=grid_y,
                grid_y_source=GridY.STATIC,
                grid_z=grid_z,
                block=(128, 1, 1),
                dynamic_shared_bytes=0,
            )
        )

    if isinstance(config, GroupedBackwardConfig):
        if (out_features, in_features) != (config.out_features, config.in_features):
            raise ValueError(
                f"{symbol} is built for ({config.out_features}, {config.in_features}), "
                f"not ({out_features}, {in_features})"
            )
        if config.kind is GroupedBackwardKind.BATCHED_Q8_0:
            if config.groups != groups:
                raise ValueError(
                    f"{symbol} is built for groups={config.groups}, not {groups}"
                )
            if in_features % config.column_tile:
                raise ValueError(
                    f"{symbol} requires in_features ({in_features}) divisible by "
                    f"{config.column_tile}"
                )
            return _validate_launch_plan(
                LaunchPlan(
                    operation=operation,
                    category=MMQ_HIP,
                    symbol=symbol,
                    grid_x=in_features // config.column_tile,
                    grid_y=math.ceil(rows / config.row_tile),
                    grid_y_source=GridY.STATIC,
                    grid_z=config.groups,
                    block=config.block,
                    dynamic_shared_bytes=0,
                )
            )
        if in_features % config.column_tile:
            raise ValueError(
                f"{symbol} requires in_features ({in_features}) divisible by "
                f"{config.column_tile}"
            )
        return _validate_launch_plan(
            LaunchPlan(
                operation=operation,
                category=MMQ_HIP,
                symbol=symbol,
                grid_x=in_features // config.column_tile,
                grid_y=0,
                grid_y_source=GridY.TASK_CAPACITY,
                grid_z=1,
                block=config.block,
                dynamic_shared_bytes=0,
                row_task_rows=config.row_tile,
            )
        )

    raise TypeError(f"cannot derive launch plan for {type(config).__name__}")


def plan_for_ggtensile_instance(operation: Operation, instance) -> LaunchPlan:
    """Derive a LaunchPlan directly from a GGTensile KernelInstance."""

    from tools.ggtensile.family_registry import instance_name, launch_for_instance

    launch = launch_for_instance(instance)
    symbol = instance_name(instance)
    device_row_tasks = launch.ownership == "DeviceRowTasks"
    if operation.is_dense or operation.is_batched:
        grid_y_source = GridY.STATIC
        grid_y = launch.grid[1]
        grid_y_scale = 1
    elif device_row_tasks:
        grid_y_source = GridY.TASK_CAPACITY
        grid_y = 0
        grid_y_scale = 1
    else:
        grid_y_source = GridY.ROUTE_ENTRIES
        grid_y = 0
        # GroupedBackward puts route_split_factor into grid_z. GroupedBackwardPair
        # multiplies grid_y by route_split_factor.
        grid_y_scale = (
            launch.route_split_factor if operation is Operation.GROUPED_PAIR_BWD else 1
        )
    return _validate_launch_plan(
        LaunchPlan(
            operation=operation,
            category=MMQ_GGTENSILE,
            symbol=symbol,
            grid_x=launch.grid[0],
            grid_y=grid_y,
            grid_y_source=grid_y_source,
            grid_z=launch.grid[2],
            block=launch.work_group,
            dynamic_shared_bytes=0,
            grid_y_scale=grid_y_scale,
            row_task_rows=launch.row_task_rows or 0,
            row_task_capacity=0,
        )
    )
