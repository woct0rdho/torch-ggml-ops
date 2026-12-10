"""Prepare direct HIP and GGTensile kernel implementations.

Both routes are built from `tools.mmq_launch`, which owns the per-operation
knowledge of which module to build, which auxiliary inputs a launch needs
(activation workspace, device row-task bank), how large the outputs are and how
to launch. This module only wires those prepared launches into benchmark
`Implementation` objects and their report metadata.
"""

import contextlib
from pathlib import Path
from typing import Any

import torch

from bench.benchmark_common import Implementation
from bench.benchmark_data import RouteSelection
from tools.ggtensile.family_registry import instance_name
from tools.mmb_launch import build_mmb_launcher
from tools.mmq_correctness import PreparedCase
from tools.mmq_deployment_cases import DeploymentCase, public_artifact_path
from tools.mmq_launch import (
    FORWARD_OPERATIONS,
    ROUTE_FREE_OPERATIONS,
    Launcher,
    activation_workspace,
    build_launcher,
    output_tensors,
)


def _metadata(
    case: DeploymentCase,
    *,
    artifact: Path | None = None,
    launcher: Launcher | None = None,
) -> dict[str, object]:
    """Report which artifact was timed: one GGTensile instance or the HIP set."""

    if artifact is not None:
        return {"artifact": str(artifact), "symbol": case.symbol}
    assert launcher is not None
    return {"artifacts": [str(path) for path in launcher.code_objects]}


def _distinct_entry_counts(selection: RouteSelection) -> tuple[int, ...]:
    return tuple(
        sorted({int(route.expert_indices.numel()) for route in selection.routes})
    )


def _prepare_case(
    stack: contextlib.ExitStack,
    case: DeploymentCase,
    prepared: PreparedCase,
    selection: RouteSelection,
    names: tuple[str, ...],
    artifact: Path | None,
    hip_root: Path | None,
) -> dict[str, Implementation]:
    """Prepare one implementation per direct name, sharing case-level state.

    Three steps, in order, for every requested implementation: build its
    launches (one per distinct route-bank width, because the deployed body is
    selected from that width), wrap each route vector in a prepared call, and
    hand back a single callable that the timing loop invokes. The activation
    workspace is quantized once per case, before any of this, so it stays out of
    the timed window.
    """

    workspace = (
        activation_workspace(case, prepared, stack)
        if case.operation in FORWARD_OPERATIONS
        else None
    )
    device = (
        prepared.input.device
        if case.operation in FORWARD_OPERATIONS and prepared.input is not None
        else prepared.grad_outputs[0].device
    )
    entry_counts = (
        (None,)
        if case.operation in ROUTE_FREE_OPERATIONS
        else _distinct_entry_counts(selection)
    )
    implementations: dict[str, Implementation] = {}
    for name in names:
        if name == "ggtensile" and case.instance is None:
            raise ValueError(
                f"{case.operation} {case.quant_type} M={case.rows} "
                f"N={case.out_features} K={case.in_features} has no GGTensile "
                "artifact: ask for --implementation hip or mmb"
            )

        def build(count: int | None, name: str = name):
            """Build one launcher, from the family that serves the case.

            `name` is bound as a default because this closure is created inside
            the loop over implementations.
            """

            if name == "mmb":
                return build_mmb_launcher(
                    case,
                    prepared,
                    stack=stack,
                    root=hip_root,
                    route_entries=count,
                    workspace=workspace,
                )
            return build_launcher(
                case,
                prepared,
                name,
                stack=stack,
                root=hip_root,
                artifact=artifact,
                instance=(
                    instance_name(case.instance) if case.instance is not None else None
                ),
                route_entries=count,
                workspace=workspace,
            )

        by_entries = {count: build(count) for count in entry_counts}
        if case.operation in ROUTE_FREE_OPERATIONS:
            # Route-free families prepare one launch and reuse it for every
            # measured route slot.
            routes = [next(iter(by_entries.values())).prepare_route(None, stack)]
        else:
            routes = [
                by_entries[int(route.expert_indices.numel())].prepare_route(
                    route, stack
                )
                for route in selection.routes
            ]
        outputs = output_tensors(case, device)
        launcher = next(iter(by_entries.values()))

        def launch(
            routes: list[Any] = routes,
            outputs: tuple[torch.Tensor, ...] = outputs,
            selection: RouteSelection = selection,
        ) -> Any:
            routes[selection.index].call(outputs)
            return outputs[0] if len(outputs) == 1 else outputs

        implementations[name] = Implementation(
            name,
            launch,
            _metadata(case, artifact=artifact, launcher=launcher),
        )
    return implementations


def prepare_direct_implementations(
    stack: contextlib.ExitStack,
    case: DeploymentCase,
    prepared: PreparedCase,
    selection: RouteSelection,
    names: tuple[str, ...],
    *,
    ggtensile_root: Path | None,
    hip_root: Path | None,
) -> dict[str, Implementation]:
    direct_names = tuple(name for name in names if name != "baseline")
    if not direct_names:
        raise ValueError("at least one direct implementation is required")
    artifact = (
        public_artifact_path(case, ggtensile_root)
        if "ggtensile" in direct_names
        else None
    )
    if artifact is not None and not artifact.is_file():
        raise FileNotFoundError(f"deployed GGTensile artifact not found: {artifact}")
    return _prepare_case(
        stack, case, prepared, selection, direct_names, artifact, hip_root
    )
