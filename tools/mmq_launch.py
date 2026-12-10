"""Deployed-case launch plans.

One module answers, per operation and implementation: which module to build,
which auxiliary inputs a launch needs (a quantized activation workspace, a
device row-task bank), how large the caller-owned outputs are, and how to
launch. `bench.benchmark_kernels` and `tools.mmq_deployment_runner` both consume
it, so a new kernel, workspace or task bank is wired once instead of once per
caller.

A launcher is case-scoped: modules, workspaces and route-independent state are
built once, and `prepare_route` returns the launch for a single route bank for
callers that time route vectors individually.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tools.ggtensile.fixed_grouped_mmq_bwd_model import FixedBackwardProblem
from tools.ggtensile.fixed_grouped_mmq_bwd_spec import FixedBackwardKernelSpec
from tools.ggtensile.fixed_grouped_mmq_fwd_model import FixedForwardProblem
from tools.ggtensile.fixed_grouped_mmq_fwd_spec import FixedForwardKernelSpec
from tools.ggtensile.grouped_mmq_bwd_pair_model import GroupedBackwardPairProblem
from tools.ggtensile.grouped_mmq_bwd_pair_spec import GroupedBackwardPairKernelSpec
from tools.ggtensile.grouped_mmq_bwd_spec import GroupedBackwardKernelSpec
from tools.ggtensile.grouped_mmq_fwd_model import GroupedForwardProblem
from tools.ggtensile.grouped_mmq_fwd_pair_model import (
    GroupedForwardPairProblem,
    GroupedPairRouteOwnership,
)
from tools.ggtensile.grouped_mmq_fwd_pair_spec import (
    GroupedForwardPairKernelSpec,
)
from tools.ggtensile.grouped_mmq_fwd_spec import GroupedForwardKernelSpec
from tools.ggtensile.mmq_bwd_spec import BackwardKernelSpec
from tools.ggtensile.mmq_fwd_spec import ForwardKernelSpec
from tools.ggtensile.model import ProblemSize
from tools.mmq_bundle_wrapper_source import DenseBackwardConfig
from tools.mmq_deployment_cases import DeploymentCase
from tools.mmq_hip_deployment import (
    kernel_inventory,
    split_k_chunk,
)
from tools.mmq_hip_launchers import (
    build_backward_kernel,
    build_backward_pair_kernel,
    build_forward_pair_kernel,
    quantizer_module,
)
from tools.mmq_hip_plan import (
    HipFixedGroupedBackwardModule,
    HipFixedGroupedForwardModule,
    HipGroupedForwardModule,
    HipOrdinaryBackwardModule,
    HipOrdinaryBackwardSplitKModule,
    HipOrdinaryForwardModule,
    InstalledSplitKReduceModule,
)
from tools.mmq_hip_row_task import (
    GroupedForwardPairRowTaskWorkspace,
    InstalledGroupedRowTaskSetup,
    RowTaskWorkspace,
)
from tools.mmq_launch_plan import case_geometry, hip_plan
from tools.mmq_ownership import Ownership
from tools.mmq_pair_runtime import (
    GroupedBackwardPairModule,
    GroupedForwardPairModule,
    GroupedForwardPairRowTaskModule,
)
from tools.mmq_runtime import (
    BackwardModule,
    FixedGroupedQ8BackwardModule,
    FixedGroupedQ8ForwardModule,
    ForwardModule,
    GroupedBackwardModule,
    GroupedForwardModule,
)

Outputs = tuple[torch.Tensor, ...]

# Operations whose launch takes neither a route bank nor a task bank.
ROUTE_FREE_OPERATIONS = frozenset(
    {
        "OrdinaryForward",
        "OrdinaryBackward",
        "FixedGroupedForward",
        "FixedGroupedBackward",
    }
)
FORWARD_OPERATIONS = frozenset(
    {
        "OrdinaryForward",
        "GroupedForward",
        "GroupedForwardPair",
        "FixedGroupedForward",
    }
)
# Operations whose launch consumes a route bank or a device task bank.
ROUTE_OPERATIONS = frozenset(
    {
        "GroupedForward",
        "GroupedBackward",
        "GroupedForwardPair",
        "GroupedBackwardPair",
    }
)
# Every operation the shared plan can launch. The deployment inventory must
# select from this set, so a new family cannot bypass the plan.
SUPPORTED_OPERATIONS = ROUTE_FREE_OPERATIONS | ROUTE_OPERATIONS


@dataclass(frozen=True)
class Launch:
    """One prepared launch for a case, an implementation and a route bank."""

    call: Callable[[Outputs], None]
    tasks: Any = None


@dataclass(frozen=True)
class Launcher:
    """Case-scoped launch plan for one implementation.

    Modules are already entered in the caller's stack and stay alive for
    metadata and teardown. `workspace` is the activation workspace a forward
    launch consumes. `row_tile` is the device task tile when the selected body
    reads a task bank instead of the route bank, and `tasks_factory` is the
    workspace type that matches that body.
    """

    operation: str
    implementation: str
    modules: tuple[Any, ...]
    inputs: tuple[torch.Tensor, ...]
    weights: tuple[torch.Tensor, ...]
    workspace: torch.Tensor | None
    row_tile: int | None
    tasks_factory: Any
    reference: torch.Tensor
    device: torch.device
    partials: torch.Tensor | None = None
    reduce_modules: tuple[Any, ...] = ()
    split_k_shape: tuple[int, int, int] | None = None

    @property
    def symbols(self) -> tuple[str, ...]:
        """Return the code objects' kernel symbols, one per module."""

        return tuple(
            str(module.symbol)
            for module in self.modules
            if getattr(module, "symbol", None)
        )

    @property
    def needs_route(self) -> bool:
        """Return whether the launch consumes route metadata."""

        return self.operation in ROUTE_OPERATIONS

    @property
    def code_objects(self) -> tuple[Path, ...]:
        """Return the code objects behind the modules, for reporting."""

        return tuple(
            module.code_object
            for module in self.modules
            if getattr(module, "code_object", None) is not None
        )

    def prepare_route(self, route: Any, stack: contextlib.ExitStack) -> Launch:
        """Return the launch for one route bank, building its task bank."""

        if not self.needs_route:
            return Launch(self._call(None, None))
        if self.row_tile is None:
            return Launch(self._call(route, None))
        setup = stack.enter_context(InstalledGroupedRowTaskSetup())
        tasks = self.tasks_factory.allocate(
            self.reference,
            route_entries=int(route.expert_indices.numel()),
            # The bound is the deployed bank's expert count, not the route's
            # group count: the setup kernel rejects every group id at or above
            # it, and a route names a subset of the bank.
            expert_bound=int(self.weights[0].shape[0]),
            row_tile=self.row_tile,
        )
        setup.launch(
            route.expert_indices,
            route.expert_offsets,
            tasks,
            stream=torch.cuda.current_stream().cuda_stream,
        )
        return Launch(self._call(route, tasks), tasks)

    def _call(self, route: Any, tasks: Any) -> Callable[[Outputs], None]:
        """Return the launch that fills caller-owned outputs."""

        stream = torch.cuda.current_stream().cuda_stream
        hip = self.implementation == "hip"
        modules = self.modules
        weights = self.weights
        inputs = self.inputs
        workspace = self.workspace
        partials = self.partials
        reduce_modules = self.reduce_modules
        operation = self.operation
        rows, in_features, slices = self.split_k_shape or (0, 0, 0)

        def dense_forward(outputs: Outputs) -> None:
            modules[0].launch(weights[0], workspace, outputs[0], stream=stream)

        def dense_backward(outputs: Outputs) -> None:
            if partials is None:
                modules[0].launch(inputs[0], weights[0], outputs[0], stream=stream)
                return
            modules[0].launch(inputs[0], weights[0], partials, stream=stream)
            reduce_modules[0].launch(
                partials, outputs[0], rows, in_features, slices, stream=stream
            )

        def grouped_forward(outputs: Outputs) -> None:
            modules[0].launch(
                weights[0],
                workspace,
                outputs[0],
                route.expert_indices,
                route.expert_offsets,
                stream=stream,
            )

        def grouped_backward(outputs: Outputs) -> None:
            if tasks is None:
                modules[0].launch(
                    inputs[0],
                    weights[0],
                    outputs[0],
                    route.expert_indices,
                    route.expert_offsets,
                    stream=stream,
                )
            else:
                modules[0].launch(
                    inputs[0], weights[0], outputs[0], tasks=tasks, stream=stream
                )

        # The standalone kernels launch one projection each. The exact
        # bundled module launches both projections in one call. Both derive the
        # routed row count themselves.

        def grouped_forward_pair(outputs: Outputs) -> None:
            if not hip or len(modules) == 1:  # one fused module, both banks
                if tasks is None:
                    modules[0].launch(
                        weights[0],
                        weights[1],
                        workspace,
                        outputs[0],
                        outputs[1],
                        route.expert_indices,
                        route.expert_offsets,
                        stream=stream,
                    )
                else:
                    modules[0].launch(
                        weights[0],
                        weights[1],
                        workspace,
                        outputs[0],
                        outputs[1],
                        tasks=tasks,
                        stream=stream,
                    )
                return
            for module, weight, output in zip(modules, weights, outputs, strict=True):
                if tasks is None:
                    module.launch(
                        weight,
                        workspace,
                        output,
                        route.expert_indices,
                        route.expert_offsets,
                        stream=stream,
                    )
                else:
                    module.launch(weight, workspace, output, tasks=tasks, stream=stream)

        def grouped_backward_pair(outputs: Outputs) -> None:
            if tasks is None:
                modules[0].launch(
                    inputs[0],
                    inputs[1],
                    weights[0],
                    weights[1],
                    outputs[0],
                    route.expert_indices,
                    route.expert_offsets,
                    stream=stream,
                )
            else:
                modules[0].launch(
                    inputs[0],
                    inputs[1],
                    weights[0],
                    weights[1],
                    outputs[0],
                    tasks=tasks,
                    stream=stream,
                )

        if operation in {"OrdinaryForward", "FixedGroupedForward"}:
            return dense_forward
        if operation in {"OrdinaryBackward", "FixedGroupedBackward"}:
            return dense_backward
        if operation == "GroupedForward":
            return grouped_forward
        if operation == "GroupedBackward":
            return grouped_backward
        if operation == "GroupedForwardPair":
            return grouped_forward_pair
        if operation == "GroupedBackwardPair":
            return grouped_backward_pair
        raise ValueError(f"unsupported launch operation {operation!r}")


def output_tensors(case: DeploymentCase, device: torch.device) -> Outputs:
    """Allocate the caller-owned outputs of one deployed case."""

    if case.operation == "GroupedForwardPair":
        first = torch.empty(
            case.rows, case.out_features, device=device, dtype=torch.bfloat16
        )
        return (first, torch.empty_like(first))
    if case.operation == "FixedGroupedForward":
        return (
            torch.empty(
                case.rows, 8, case.out_features, device=device, dtype=torch.bfloat16
            ),
        )
    if case.operation == "FixedGroupedBackward":
        return (
            torch.empty(
                case.rows, 8, case.in_features, device=device, dtype=torch.bfloat16
            ),
        )
    if case.operation in FORWARD_OPERATIONS:
        return (
            torch.empty(
                case.rows, case.out_features, device=device, dtype=torch.bfloat16
            ),
        )
    return (
        torch.empty(case.rows, case.in_features, device=device, dtype=torch.bfloat16),
    )


def activation_workspace(
    case: DeploymentCase,
    prepared: Any,
    stack: contextlib.ExitStack,
) -> torch.Tensor:
    """Quantize the prepared forward input and return its activation workspace."""

    if prepared.input is None:
        raise ValueError("forward input is missing")
    source = prepared.input
    if case.operation.startswith("Fixed"):
        source = source.view(case.rows * 8, case.in_features)
    quantizer = stack.enter_context(quantizer_module(case.operation, case.quant_type)())
    workspace = quantizer.allocate(source)
    quantizer.launch(source, workspace, stream=torch.cuda.current_stream().cuda_stream)
    return workspace


def _forward_pair_tasks(spec: GroupedForwardPairKernelSpec) -> tuple[int, Any]:
    """Return the task row tile and workspace of a routed pair forward."""

    row_tile = spec.row_task_rows
    if row_tile is None:
        raise ValueError("row-task specification is missing its task row count")
    return row_tile, GroupedForwardPairRowTaskWorkspace


def build_launcher(
    case: DeploymentCase,
    prepared: Any,
    implementation: str,
    *,
    stack: contextlib.ExitStack,
    root: Path | None = None,
    artifact: Path | None = None,
    instance: str | None = None,
    route_entries: int | None = None,
    workspace: torch.Tensor | None = None,
) -> Launcher:
    """Build the case-scoped launch plan for one implementation.

    `route_entries` must cover the widest route bank the caller will launch and
    is required for route-consuming operations. Forward operations must pass the
    quantized activation `workspace`, because callers own its lifetime.
    """

    operation = case.operation
    hip = implementation == "hip"
    if hip and root is None:
        raise ValueError("HIP root is missing")
    if not hip:
        if artifact is None:
            raise ValueError("GGTensile artifact is missing")
        if instance is None:
            raise ValueError("GGTensile launch needs the instance name")
    if operation in FORWARD_OPERATIONS and workspace is None:
        raise ValueError("forward launcher requires an activation workspace")
    entries: int | None = route_entries
    if operation not in ROUTE_FREE_OPERATIONS and entries is None:
        entries = max(int(route.expert_indices.numel()) for route in prepared.routes)
    modules: list[Any] = []
    inputs: tuple[torch.Tensor, ...] = ()
    row_tile: int | None = None
    tasks_factory: Any = RowTaskWorkspace
    # Split-contraction state: a partial workspace, the reduction module and
    # the shape the reduction needs. Only the dense backward branch fills them.
    partials: torch.Tensor | None = None
    reduce_modules: list[Any] = []
    split_slices = 0
    split_k_shape: tuple[int, int, int] | None = None
    plan = case.plan if hip else None
    geometry = None
    problem = case.instance.problem if case.instance is not None else None
    spec = case.instance.kernel_spec if case.instance is not None else None
    if hip:
        if plan is None:
            plan = hip_plan(
                case.operation,
                case.quant_type,
                case.rows,
                case.out_features,
                case.in_features,
                route_entries=entries or 0,
            )
        # The physical expert count is the measured family's, so it comes from
        # the preparation that named that family rather than from the key.
        geometry = case_geometry(
            case.quant_type,
            case.rows,
            case.out_features,
            case.in_features,
            family=prepared.family,
        )
    # A HIP launch is plan driven, a GGTensile launch instance driven.
    assert not hip or (plan is not None and geometry is not None)
    assert hip or (problem is not None and spec is not None)
    # The routed tensor carries the aggregate row count on axis 0: forward
    # families pass the unquantized activations, backward families the routed
    # gradient. Task banks are sized from it and every launch validates the
    # other tensors against its own derivation.
    if operation in FORWARD_OPERATIONS:
        if prepared.input is None:
            raise ValueError("forward case is missing its input tensor")
        reference = prepared.input
    else:
        reference = prepared.grad_outputs[0]
    device = reference.device

    if operation == "OrdinaryForward":
        if hip:
            assert plan is not None and geometry is not None
            modules.append(
                stack.enter_context(HipOrdinaryForwardModule(plan, geometry, root))
            )
        else:
            assert isinstance(problem, ProblemSize)
            assert isinstance(spec, ForwardKernelSpec)
            modules.append(
                stack.enter_context(
                    ForwardModule(
                        problem,
                        case.quant_type,
                        spec,
                        _artifact(artifact),
                        _instance(instance),
                    )
                )
            )
    elif operation == "OrdinaryBackward":
        inputs = (prepared.grad_outputs[0],)
        reduce_modules = []
        partials = None
        split_slices = 0
        split_k_shape = None
        if hip:
            assert plan is not None and geometry is not None
            split_slices = plan.split_slices
            if split_slices:
                split_config = kernel_inventory()[plan.symbol].config
                assert isinstance(split_config, DenseBackwardConfig)
                split_module = stack.enter_context(
                    HipOrdinaryBackwardSplitKModule(
                        plan,
                        geometry,
                        split_k_chunk(
                            split_config.exact_out_features,
                            split_slices,
                            split_config.k_iteration,
                        ),
                        root,
                    )
                )
                modules.append(split_module)
                partials = split_module.allocate(device)
                split_k_shape = (
                    case.rows,
                    case.in_features,
                    split_slices,
                )
                reduce_modules.append(
                    stack.enter_context(InstalledSplitKReduceModule(root))
                )
            else:
                modules.append(
                    stack.enter_context(HipOrdinaryBackwardModule(plan, geometry, root))
                )
        else:
            assert isinstance(problem, ProblemSize)
            assert isinstance(spec, BackwardKernelSpec)
            modules.append(
                stack.enter_context(
                    BackwardModule(
                        problem,
                        case.quant_type,
                        spec,
                        _artifact(artifact),
                        _instance(instance),
                    )
                )
            )
    elif operation == "GroupedForward":
        if hip:
            assert plan is not None and geometry is not None
            modules.append(
                stack.enter_context(HipGroupedForwardModule(plan, geometry, root))
            )
            assert plan is not None
            if plan.ownership is Ownership.DEVICE_ROW_TASKS:
                row_tile = plan.row_task_rows
        else:
            assert isinstance(problem, GroupedForwardProblem)
            assert isinstance(spec, GroupedForwardKernelSpec)
            modules.append(
                stack.enter_context(
                    GroupedForwardModule(
                        problem, spec, _artifact(artifact), _instance(instance)
                    )
                )
            )
    elif operation in {"GroupedBackward", "GroupedBackwardPair"}:
        pair = operation == "GroupedBackwardPair"
        if pair:
            inputs = (prepared.grad_outputs[0], prepared.grad_outputs[1])
            if hip:
                assert plan is not None
                modules.append(
                    stack.enter_context(
                        build_backward_pair_kernel(
                            plan.symbol,
                            case.quant_type,
                            plan.ownership is Ownership.DEVICE_ROW_TASKS,
                            root,
                        )
                    )
                )
                if plan.ownership is Ownership.DEVICE_ROW_TASKS:
                    row_tile = plan.row_task_rows
            else:
                assert isinstance(problem, GroupedBackwardPairProblem)
                assert isinstance(spec, GroupedBackwardPairKernelSpec)
                modules.append(
                    stack.enter_context(
                        GroupedBackwardPairModule(
                            problem, spec, _artifact(artifact), _instance(instance)
                        )
                    )
                )
        else:
            inputs = (prepared.grad_outputs[0],)
            if hip:
                assert plan is not None
                modules.append(
                    stack.enter_context(
                        build_backward_kernel(
                            plan.symbol,
                            plan.ownership is Ownership.DEVICE_ROW_TASKS,
                            root,
                        )
                    )
                )
                if plan.ownership is Ownership.DEVICE_ROW_TASKS:
                    row_tile = plan.row_task_rows
            else:
                assert isinstance(problem, ProblemSize)
                assert isinstance(spec, GroupedBackwardKernelSpec)
                modules.append(
                    stack.enter_context(
                        GroupedBackwardModule(
                            problem,
                            case.quant_type,
                            spec,
                            _artifact(artifact),
                            _instance(instance),
                        )
                    )
                )
    elif operation == "GroupedForwardPair":
        if hip:
            assert plan is not None
            device_row_tasks = plan.ownership is Ownership.DEVICE_ROW_TASKS
            modules.append(
                stack.enter_context(
                    build_forward_pair_kernel(
                        plan.symbol,
                        case.out_features,
                        case.in_features,
                        device_row_tasks,
                        root,
                    )
                )
            )
            if device_row_tasks:
                row_tile, tasks_factory = (
                    plan.row_task_rows,
                    GroupedForwardPairRowTaskWorkspace,
                )
        else:
            assert isinstance(problem, GroupedForwardPairProblem)
            assert isinstance(spec, GroupedForwardPairKernelSpec)
            device_row_tasks = (
                spec.route_ownership is GroupedPairRouteOwnership.DeviceRowTasks
            )
            module_type = (
                GroupedForwardPairRowTaskModule
                if device_row_tasks
                else GroupedForwardPairModule
            )
            modules.append(
                stack.enter_context(
                    module_type(problem, spec, _artifact(artifact), _instance(instance))
                )
            )
            if device_row_tasks:
                row_tile, tasks_factory = _forward_pair_tasks(spec)
    elif operation == "FixedGroupedForward":
        if hip:
            assert plan is not None and geometry is not None
            modules.append(
                stack.enter_context(HipFixedGroupedForwardModule(plan, geometry, root))
            )
        else:
            assert isinstance(problem, FixedForwardProblem)
            assert isinstance(spec, FixedForwardKernelSpec)
            modules.append(
                stack.enter_context(
                    FixedGroupedQ8ForwardModule(
                        problem, spec, _artifact(artifact), _instance(instance)
                    )
                )
            )
    elif operation == "FixedGroupedBackward":
        inputs = (prepared.grad_outputs[0],)
        if hip:
            assert plan is not None and geometry is not None
            modules.append(
                stack.enter_context(HipFixedGroupedBackwardModule(plan, geometry, root))
            )
        else:
            assert isinstance(problem, FixedBackwardProblem)
            assert isinstance(spec, FixedBackwardKernelSpec)
            modules.append(
                stack.enter_context(
                    FixedGroupedQ8BackwardModule(
                        problem, spec, _artifact(artifact), _instance(instance)
                    )
                )
            )
    else:
        raise ValueError(f"unsupported launch operation {operation!r}")

    return Launcher(
        operation=operation,
        implementation=implementation,
        modules=tuple(modules),
        inputs=inputs,
        weights=tuple(prepared.packed_weights),
        workspace=workspace,
        row_tile=row_tile,
        tasks_factory=tasks_factory,
        reference=reference,
        device=device,
        partials=partials,
        reduce_modules=tuple(reduce_modules),
        split_k_shape=split_k_shape,
    )


def _entries(route_entries: int | None) -> int:
    """Return the route bank width, failing loudly when it is missing."""

    if route_entries is None:
        raise ValueError("route-consuming launch needs a route bank width")
    return route_entries


def _artifact(artifact: Path | None) -> Path:
    """Return the GGTensile artifact path, failing loudly when it is missing."""

    if artifact is None:
        raise ValueError("GGTensile artifact is missing")
    return artifact


def _instance(instance: str | None) -> str:
    """Return the GGTensile instance name, failing loudly when it is missing."""

    if instance is None:
        raise ValueError("GGTensile launch needs the instance name")
    return instance
