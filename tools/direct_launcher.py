"""Unified direct `.hsaco` launcher for `mmq:hip`, `mmq:ggtensile`, and `mmb:hip`.

Replaces all per-family and per-implementation runtime modules with a single
`LaunchPlan` + `KernelAbi` driver so tests and benchmarks launch every
category identically through one code path.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch

from tools.abi import (
    BATCHED_BWD_ABI,
    BATCHED_FWD_ABI,
    DENSE_BWD_ABI,
    DENSE_BWD_SPLIT_K_ABI,
    DENSE_FWD_ABI,
    GROUPED_BWD_ABI,
    GROUPED_BWD_ROW_TASK_ABI,
    GROUPED_FWD_ABI,
    GROUPED_FWD_ROW_TASK_ABI,
    GROUPED_MMB_ABI,
    GROUPED_MMB_PAIR_BWD_ABI,
    GROUPED_MMB_PAIR_FWD_ABI,
    GROUPED_PAIR_BWD_ABI,
    GROUPED_PAIR_BWD_ROW_TASK_ABI,
    GROUPED_PAIR_FWD_ABI,
    GROUPED_PAIR_FWD_ROW_TASK_ABI,
    Q8_1_QUANTIZER_ABI,
    ROW_TASK_SETUP_ABI,
    SPLIT_K_REDUCE_ABI,
    KernelAbi,
)
from tools.catalogs import select_kernel
from tools.hip_runtime import HIPModule, find_kernel
from tools.launch_plan import (
    MAX_GRID_YZ,
    ROW_TASK_SETUP_SYMBOL,
    SPLIT_K_REDUCE_SYMBOL,
    LaunchPlan,
    split_k_reduce_configuration,
)
from tools.quant_formats import (
    activation_producer_symbol,
    packed_blocks_per_row,
    quant_type_id,
)
from tools.schema import (
    Algorithm,
    Category,
    Implementation,
    Operation,
    ProblemKey,
)
from torch_ggml_ops._contract import (
    grouped_quant_workspace_elements,
    quant_workspace_elements,
    row_task_capacity,
)
from torch_ggml_ops.prepack import prepack_mmb_weight

Outputs = tuple[torch.Tensor, ...]


def _current_stream() -> int:
    return int(torch.cuda.current_stream().cuda_stream)


@dataclass(frozen=True)
class RowTaskWorkspace:
    """Device task descriptors populated by `grouped_row_task_setup`."""

    storage: torch.Tensor
    task_count: torch.Tensor
    task_experts: torch.Tensor
    task_row_starts: torch.Tensor
    task_row_ends: torch.Tensor
    capacity: int
    row_task_rows: int

    @classmethod
    def allocate(
        cls,
        aggregate_rows: int,
        route_entries: int,
        row_task_rows: int,
        device: torch.device,
    ) -> Self:
        if aggregate_rows <= 0 or route_entries <= 0 or row_task_rows <= 0:
            raise ValueError(
                "row-task workspace requires positive aggregate_rows, route_entries, "
                "and row_task_rows"
            )
        capacity = row_task_capacity(aggregate_rows, route_entries, row_task_rows)
        storage = torch.empty(1 + 3 * capacity, device=device, dtype=torch.int32)
        return cls(
            storage=storage,
            task_count=storage[:1],
            task_experts=storage[1 : 1 + capacity],
            task_row_starts=storage[1 + capacity : 1 + 2 * capacity],
            task_row_ends=storage[1 + 2 * capacity :],
            capacity=capacity,
            row_task_rows=row_task_rows,
        )


class RowTaskSetup(HIPModule):
    """Build device row-task descriptors from `(expert_indices, expert_offsets)`."""

    def __init__(self, *, root: Path | None = None) -> None:
        super().__init__(
            find_kernel(ROW_TASK_SETUP_SYMBOL, root), ROW_TASK_SETUP_SYMBOL
        )

    def build(
        self,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        *,
        num_experts: int,
        aggregate_rows: int,
        workspace: RowTaskWorkspace,
        stream: int,
    ) -> None:
        packed = ROW_TASK_SETUP_ABI.pack(
            {
                "expert_indices": expert_indices.data_ptr(),
                "expert_offsets": expert_offsets.data_ptr(),
                "task_count": workspace.task_count.data_ptr(),
                "task_experts": workspace.task_experts.data_ptr(),
                "task_row_starts": workspace.task_row_starts.data_ptr(),
                "task_row_ends": workspace.task_row_ends.data_ptr(),
                "num_experts": num_experts,
                "num_groups": int(expert_indices.numel()),
                "nrows_activation": aggregate_rows,
                "row_tile": workspace.row_task_rows,
                "task_capacity": workspace.capacity,
            }
        )
        self.launch_kernel((1, 1, 1), (256, 1, 1), 0, packed, stream)


class QuantizerKernel(HIPModule):
    """Quantize BF16 activations into the Q8_1 MMQ workspace."""

    def __init__(self, quant_type: str, *, root: Path | None = None) -> None:
        symbol = activation_producer_symbol(quant_type)
        super().__init__(find_kernel(symbol, root), symbol)

    def quantize(
        self,
        input_tensor: torch.Tensor,
        workspace: torch.Tensor,
        *,
        rows: int,
        in_features: int,
        stream: int,
    ) -> None:
        packed = Q8_1_QUANTIZER_ABI.pack(
            {
                "input": input_tensor.data_ptr(),
                "output": workspace.data_ptr(),
                "rows": rows,
                "rows_padded": rows,
                "k": in_features,
            }
        )
        threads_needed = ((in_features // 4) + 31) // 32 * 32
        block_x = max(32, min(512, threads_needed))
        self.launch_kernel((rows, 1, 1), (block_x, 1, 1), 0, packed, stream)


class SplitKReduceKernel(HIPModule):
    """Reduce split-K FP32 partials into BF16 `grad_input`."""

    def __init__(self, *, root: Path | None = None) -> None:
        super().__init__(
            find_kernel(SPLIT_K_REDUCE_SYMBOL, root), SPLIT_K_REDUCE_SYMBOL
        )

    def make_reduce_launcher(
        self,
        partials: torch.Tensor,
        grad_input: torch.Tensor,
        *,
        rows: int,
        in_features: int,
        slices: int,
        stream: int,
    ) -> Callable[[], None]:
        packed = SPLIT_K_REDUCE_ABI.pack(
            {
                "partials": partials.data_ptr(),
                "grad_input": grad_input.data_ptr(),
                "rows": rows,
                "in_features": in_features,
                "splits": slices,
            }
        )
        grid, block, shared = split_k_reduce_configuration(rows, in_features)
        return self.make_launcher(
            grid, block, shared, packed, stream, keepalive=(partials, grad_input)
        )

    def reduce(
        self,
        partials: torch.Tensor,
        grad_input: torch.Tensor,
        *,
        rows: int,
        in_features: int,
        slices: int,
        stream: int,
    ) -> None:
        self.make_reduce_launcher(
            partials,
            grad_input,
            rows=rows,
            in_features=in_features,
            slices=slices,
            stream=stream,
        )()


def quantize_activations(
    key: ProblemKey,
    input_tensor: torch.Tensor,
    *,
    stack: contextlib.ExitStack,
    root: Path | None = None,
) -> torch.Tensor:
    """Allocate and populate the Q8_1 activation workspace for an MMQ forward case."""

    if not key.operation.is_forward:
        raise ValueError(f"{key.operation.value} does not quantize activations")
    total_rows = key.rows * key.groups if key.operation.is_batched else key.rows
    elements = (
        grouped_quant_workspace_elements(input_tensor.numel())
        if key.operation.is_routed
        else quant_workspace_elements(input_tensor.numel())
    )
    workspace = torch.empty(elements, dtype=torch.uint8, device=input_tensor.device)
    quantizer = stack.enter_context(QuantizerKernel(key.quant_type, root=root))
    quantizer.quantize(
        input_tensor,
        workspace,
        rows=total_rows,
        in_features=key.in_features,
        stream=_current_stream(),
    )
    return workspace


def allocate_outputs(key: ProblemKey, device: torch.device) -> Outputs:
    """Allocate BF16 output tensor(s) matching `key`."""

    op = key.operation
    width = key.out_features if op.is_forward else key.in_features
    if op.is_batched:
        shape: tuple[int, ...] = (key.rows, key.groups, width)
    else:
        shape = (key.rows, width)
    count = 2 if op is Operation.GROUPED_PAIR_FWD else 1
    return tuple(
        torch.empty(shape, dtype=torch.bfloat16, device=device) for _ in range(count)
    )


_MMQ_ABIS: dict[tuple[Operation, bool, bool], KernelAbi] = {
    (Operation.DENSE_FWD, False, False): DENSE_FWD_ABI,
    (Operation.DENSE_BWD, False, False): DENSE_BWD_ABI,
    (Operation.DENSE_BWD, False, True): DENSE_BWD_SPLIT_K_ABI,
    (Operation.BATCHED_FWD, False, False): BATCHED_FWD_ABI,
    (Operation.BATCHED_BWD, False, False): BATCHED_BWD_ABI,
    (Operation.GROUPED_FWD, False, False): GROUPED_FWD_ABI,
    (Operation.GROUPED_FWD, True, False): GROUPED_FWD_ROW_TASK_ABI,
    (Operation.GROUPED_BWD, False, False): GROUPED_BWD_ABI,
    (Operation.GROUPED_BWD, True, False): GROUPED_BWD_ROW_TASK_ABI,
    (Operation.GROUPED_PAIR_FWD, False, False): GROUPED_PAIR_FWD_ABI,
    (Operation.GROUPED_PAIR_FWD, True, False): GROUPED_PAIR_FWD_ROW_TASK_ABI,
    (Operation.GROUPED_PAIR_BWD, False, False): GROUPED_PAIR_BWD_ABI,
    (Operation.GROUPED_PAIR_BWD, True, False): GROUPED_PAIR_BWD_ROW_TASK_ABI,
}
_MMB_ABIS: dict[Operation, KernelAbi] = {
    Operation.GROUPED_FWD: GROUPED_MMB_ABI,
    Operation.GROUPED_BWD: GROUPED_MMB_ABI,
    Operation.GROUPED_PAIR_FWD: GROUPED_MMB_PAIR_FWD_ABI,
    Operation.GROUPED_PAIR_BWD: GROUPED_MMB_PAIR_BWD_ABI,
}


def _abi_for(plan: LaunchPlan) -> KernelAbi:
    if plan.category.algorithm is Algorithm.MMB:
        return _MMB_ABIS[plan.operation]
    return _MMQ_ABIS[(plan.operation, plan.uses_row_tasks, bool(plan.split_slices))]


def _task_ptrs(tasks: RowTaskWorkspace | None) -> dict[str, int]:
    assert tasks is not None
    return {
        "task_count": tasks.task_count.data_ptr(),
        "task_experts": tasks.task_experts.data_ptr(),
        "task_row_starts": tasks.task_row_starts.data_ptr(),
        "task_row_ends": tasks.task_row_ends.data_ptr(),
    }


def _route_ptrs(route: Any | None) -> dict[str, int]:
    assert route is not None
    return {
        "expert_indices": route.expert_indices.data_ptr(),
        "expert_offsets": route.expert_offsets.data_ptr(),
    }


def _pack_args(
    key: ProblemKey,
    plan: LaunchPlan,
    abi: KernelAbi,
    *,
    weights: tuple[torch.Tensor, ...],
    activations: torch.Tensor | None,
    grad_outputs: tuple[torch.Tensor, ...],
    outputs: Outputs,
    route: Any | None,
    tasks: RowTaskWorkspace | None,
    partials: torch.Tensor | None,
):
    op = key.operation
    if plan.category.algorithm is Algorithm.MMB:
        tail = {**_task_ptrs(tasks), "bytes_per_expert": int(weights[0].stride(0))}
        if op is Operation.GROUPED_PAIR_FWD:
            assert activations is not None
            return abi.pack(
                {
                    "first_prepacked": weights[0].data_ptr(),
                    "second_prepacked": weights[1].data_ptr(),
                    "activations": activations.data_ptr(),
                    "first_dst": outputs[0].data_ptr(),
                    "second_dst": outputs[1].data_ptr(),
                    **tail,
                }
            )
        if op is Operation.GROUPED_PAIR_BWD:
            return abi.pack(
                {
                    "first_grad_output": grad_outputs[0].data_ptr(),
                    "second_grad_output": grad_outputs[1].data_ptr(),
                    "first_prepacked": weights[0].data_ptr(),
                    "second_prepacked": weights[1].data_ptr(),
                    "dst": outputs[0].data_ptr(),
                    **tail,
                }
            )
        lhs = activations if op.is_forward else grad_outputs[0]
        assert lhs is not None
        return abi.pack(
            {
                "activations": lhs.data_ptr(),
                "prepacked": weights[0].data_ptr(),
                "dst": outputs[0].data_ptr(),
                **tail,
            }
        )

    if op is Operation.DENSE_FWD:
        assert activations is not None
        return abi.pack(
            {
                "packed_weight": weights[0].data_ptr(),
                "activations": activations.data_ptr(),
                "output": outputs[0].data_ptr(),
                "nrows_weight": key.out_features,
                "nrows_activation": key.rows,
                "nrows_activation_padded": key.rows,
                "blocks_per_weight_row": key.in_features // 256,
            }
        )

    if op is Operation.DENSE_BWD:
        common = {
            "grad_output": grad_outputs[0].data_ptr(),
            "packed_weight": weights[0].data_ptr(),
            "rows": key.rows,
            "out_features": key.out_features,
            "in_features": key.in_features,
            "blocks_per_weight_row": packed_blocks_per_row(
                key.quant_type, key.in_features
            ),
        }
        if plan.split_slices:
            assert partials is not None
            return abi.pack(
                {
                    **common,
                    "partials": partials.data_ptr(),
                    "split_chunk": plan.split_chunk,
                }
            )
        return abi.pack({**common, "grad_input": outputs[0].data_ptr()})

    if op is Operation.BATCHED_FWD:
        assert activations is not None
        return abi.pack(
            {
                "packed_weight": weights[0].data_ptr(),
                "activations": activations.data_ptr(),
                "output": outputs[0].data_ptr(),
                "tokens": key.rows,
                "out_features": key.out_features,
                "bytes_per_group": int(weights[0].stride(0)),
            }
        )

    if op is Operation.BATCHED_BWD:
        return abi.pack(
            {
                "grad_output": grad_outputs[0].data_ptr(),
                "packed_weight": weights[0].data_ptr(),
                "grad_input": outputs[0].data_ptr(),
                "tokens": key.rows,
                "out_features": key.out_features,
                "bytes_per_group": int(weights[0].stride(0)),
            }
        )

    num_experts = int(weights[0].shape[0])
    bytes_per_expert = int(weights[0].stride(0))
    routing = _task_ptrs(tasks) if plan.uses_row_tasks else _route_ptrs(route)

    blocks_per_weight_row = (
        packed_blocks_per_row(key.quant_type, key.in_features)
        if plan.category.implementation is Implementation.GGTENSILE
        else key.in_features // 256
    )

    if op is Operation.GROUPED_FWD:
        assert activations is not None
        base = {
            "weights": weights[0].data_ptr(),
            "activations": activations.data_ptr(),
            "dst": outputs[0].data_ptr(),
            **routing,
            "nrows_activation": key.rows,
            "bytes_per_expert": bytes_per_expert,
        }
        if plan.uses_row_tasks:
            return abi.pack(base)
        return abi.pack(
            {
                **base,
                "num_experts": num_experts,
                "nrows_weight": key.out_features,
                "blocks_per_weight_row": blocks_per_weight_row,
            }
        )

    if op is Operation.GROUPED_BWD:
        base = {
            "grad_output": grad_outputs[0].data_ptr(),
            "packed_weight": weights[0].data_ptr(),
            "grad_input": outputs[0].data_ptr(),
            **routing,
            "bytes_per_expert": bytes_per_expert,
        }
        if plan.uses_row_tasks:
            return abi.pack(base)
        return abi.pack({**base, "num_experts": num_experts, "rows": key.rows})

    if op is Operation.GROUPED_PAIR_FWD:
        assert activations is not None
        base = {
            "weights_first": weights[0].data_ptr(),
            "weights_second": weights[1].data_ptr(),
            "activations": activations.data_ptr(),
            "dst_first": outputs[0].data_ptr(),
            "dst_second": outputs[1].data_ptr(),
            **routing,
            "nrows_activation": key.rows,
            "bytes_per_expert": bytes_per_expert,
        }
        if plan.uses_row_tasks:
            return abi.pack(base)
        return abi.pack(
            {
                **base,
                "num_experts": num_experts,
                "nrows_weight": key.out_features,
                "blocks_per_weight_row": blocks_per_weight_row,
            }
        )

    if op is Operation.GROUPED_PAIR_BWD:
        return abi.pack(
            {
                "first_grad_output": grad_outputs[0].data_ptr(),
                "second_grad_output": grad_outputs[1].data_ptr(),
                "first_packed_weight": weights[0].data_ptr(),
                "second_packed_weight": weights[1].data_ptr(),
                "grad_input": outputs[0].data_ptr(),
                **routing,
                "num_experts": num_experts,
                "rows": key.rows,
                "bytes_per_expert": bytes_per_expert,
            }
        )

    raise ValueError(f"unsupported operation {op}")


@dataclass(frozen=True)
class PreparedLaunch:
    """One prepared route-bound launch closure ready for timing or correctness."""

    plan: LaunchPlan
    artifact: Path
    call: Callable[[Outputs], None]
    bind: Callable[[Outputs], Callable[[], None]]


class DirectLauncher:
    """Prepared direct `.hsaco` launcher for one `(ProblemKey, Category)`."""

    def __init__(
        self,
        key: ProblemKey,
        plan: LaunchPlan,
        module: HIPModule,
        *,
        weights: tuple[torch.Tensor, ...],
        activations: torch.Tensor | None,
        grad_outputs: tuple[torch.Tensor, ...],
        root: Path | None,
        reduce_kernel: SplitKReduceKernel | None = None,
        partials: torch.Tensor | None = None,
    ) -> None:
        self.key = key
        self.plan = plan
        self.module = module
        self.abi = _abi_for(plan)
        self.weights = weights
        self.activations = activations
        self.grad_outputs = grad_outputs
        self.root = root
        self.reduce_kernel = reduce_kernel
        self.partials = partials
        self.device = weights[0].device
        self._row_task_setup: RowTaskSetup | None = None

    @property
    def symbol(self) -> str:
        return self.plan.symbol

    @property
    def all_symbols(self) -> tuple[str, ...]:
        if self.reduce_kernel is not None:
            return (self.plan.symbol, SPLIT_K_REDUCE_SYMBOL)
        return (self.plan.symbol,)

    @property
    def artifact(self) -> Path:
        return self.module.code_object

    @property
    def all_artifacts(self) -> tuple[Path, ...]:
        if self.reduce_kernel is not None:
            return (self.module.code_object, self.reduce_kernel.code_object)
        return (self.module.code_object,)

    def prepare_route(
        self,
        route: Any | None,
        stack: contextlib.ExitStack,
    ) -> PreparedLaunch:
        tasks: RowTaskWorkspace | None = None
        dynamic_extent: int | None = None
        if self.plan.uses_row_tasks:
            if route is None:
                raise ValueError(f"{self.symbol} requires a route to build row tasks")
            tasks = RowTaskWorkspace.allocate(
                self.key.rows,
                int(route.expert_indices.numel()),
                self.plan.row_task_rows,
                self.device,
            )
            if self._row_task_setup is None:
                self._row_task_setup = stack.enter_context(RowTaskSetup(root=self.root))
            self._row_task_setup.build(
                route.expert_indices,
                route.expert_offsets,
                num_experts=int(self.weights[0].shape[0]),
                aggregate_rows=self.key.rows,
                workspace=tasks,
                stream=_current_stream(),
            )
            dynamic_extent = tasks.capacity
        elif self.key.operation.is_routed:
            if route is None:
                raise ValueError(f"{self.symbol} requires a route")
            dynamic_extent = int(route.expert_indices.numel())

        grid = self.plan.grid(dynamic_extent)
        if grid[1] > MAX_GRID_YZ or grid[2] > MAX_GRID_YZ:
            raise ValueError(
                f"{self.symbol} launch grid {grid} exceeds HIP grid Y/Z limit {MAX_GRID_YZ}"
            )
        block = self.plan.block
        shared = self.plan.dynamic_shared_bytes

        def bind(outputs: Outputs) -> Callable[[], None]:
            stream = _current_stream()
            packed = _pack_args(
                self.key,
                self.plan,
                self.abi,
                weights=self.weights,
                activations=self.activations,
                grad_outputs=self.grad_outputs,
                outputs=outputs,
                route=route,
                tasks=tasks,
                partials=self.partials,
            )
            main_launch = self.module.make_launcher(
                grid,
                block,
                shared,
                packed,
                stream,
                keepalive=(self, outputs, route, tasks),
            )
            if self.reduce_kernel is None:
                return main_launch
            assert self.partials is not None
            reduce_launch = self.reduce_kernel.make_reduce_launcher(
                self.partials,
                outputs[0],
                rows=self.key.rows,
                in_features=self.key.in_features,
                slices=self.plan.split_slices,
                stream=stream,
            )

            def launch_with_reduce() -> None:
                main_launch()
                reduce_launch()

            return launch_with_reduce

        def call(outputs: Outputs) -> None:
            bind(outputs)()

        return PreparedLaunch(
            plan=self.plan, artifact=self.artifact, call=call, bind=bind
        )


def build_direct_launcher(
    key: ProblemKey,
    category: Category,
    *,
    packed_weights: tuple[torch.Tensor, ...],
    input_tensor: torch.Tensor | None = None,
    grad_outputs: tuple[torch.Tensor, ...] = (),
    workspace: torch.Tensor | None = None,
    route_entries: int | None = None,
    stack: contextlib.ExitStack,
    root: Path | None = None,
    prepacked_weights: tuple[torch.Tensor, ...] | None = None,
) -> DirectLauncher:
    """Resolve and load a `DirectLauncher` for `(key, category)`."""

    resolved = select_kernel(key, category, route_entries=route_entries)
    plan = resolved.plan
    code_object = find_kernel(plan.symbol, root)
    module = stack.enter_context(HIPModule(code_object, plan.symbol))

    if category.algorithm is Algorithm.MMB:
        if prepacked_weights is not None:
            weights = prepacked_weights
        else:
            q_id = quant_type_id(key.quant_type)
            weights = tuple(prepack_mmb_weight(w, q_id) for w in packed_weights)
        activations = input_tensor if key.operation.is_forward else None
    else:
        weights = packed_weights
        if key.operation.is_forward:
            if workspace is not None:
                activations = workspace
            else:
                if input_tensor is None:
                    raise ValueError(
                        "forward MMQ launch requires input_tensor or workspace"
                    )
                activations = quantize_activations(
                    key, input_tensor, stack=stack, root=root
                )
        else:
            activations = None

    reduce_kernel: SplitKReduceKernel | None = None
    partials: torch.Tensor | None = None
    if plan.split_slices:
        partials = torch.empty(
            (plan.split_slices, key.rows, key.in_features),
            dtype=torch.float32,
            device=weights[0].device,
        )
        reduce_kernel = stack.enter_context(SplitKReduceKernel(root=root))

    return DirectLauncher(
        key,
        plan,
        module,
        weights=weights,
        activations=activations,
        grad_outputs=grad_outputs,
        root=root,
        reduce_kernel=reduce_kernel,
        partials=partials,
    )
