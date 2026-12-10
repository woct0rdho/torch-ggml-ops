"""The MMB implementation as a case-scoped launcher, beside HIP and GGTensile.

MMB is the prepacked family: it reads a byte permutation of the quantized weights
and runs bf16 WMMA in both directions, so it consumes raw bf16 activations and
ignores the Q8_1 workspace the MMQ bodies need. Everything else it shares with the
MMQ launch path - the device row-task bank, the caller-owned outputs, the case's
route selection - so this module gives it the same launcher surface and `bench/`
times it with one protocol.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tools.mmb_hip import InstalledMmbKernel, InstalledMmbPairKernel
from tools.mmb_kernels import MmbKernel, mmb_catalog, select_mmb_kernel
from tools.mmb_prepack import prepack_experts
from tools.mmq_hip_row_task import RowTaskWorkspace, build_task_bank
from tools.mmq_runtime import HIPRuntimeError, _resolve_code_object


@dataclass(frozen=True)
class MmbLaunch:
    """One prepared MMB launch for a case and a route bank."""

    call: Callable[[tuple], None]
    tasks: Any = None


@dataclass(frozen=True)
class MmbLauncher:
    """Case-scoped launch plan for the MMB implementation.

    The prepacked banks are built here, once per case and never inside a timed
    region. `spec` is the catalog row that serves the case. `activations` are the
    operands the body reads, one per bank for the gradient and one shared by both
    banks for the forward.
    """

    case: Any
    spec: MmbKernel
    module: Any
    banks: tuple
    activations: tuple
    reference: Any
    device: Any
    # The task workspace the launch allocates, beside the HIP family's choice of
    # the same field. Every deployed MMB body reads one route's task bank, so the
    # prepacked family always uses the general workspace.
    workspace_type: type[RowTaskWorkspace]
    workspace: Any

    @property
    def operation(self) -> str:
        return str(self.case.operation)

    implementation = "mmb"

    @property
    def symbols(self) -> tuple[str, ...]:
        return (self.spec.symbol,)

    @property
    def code_objects(self) -> tuple[Path, ...]:
        return (self.module.code_object,)

    @property
    def row_tile(self) -> int:
        """Rows one workgroup owns: the body's waves times its rows per wave."""

        return self.spec.row_tile

    def prepare_route(self, route: Any, stack: contextlib.ExitStack) -> MmbLaunch:
        """Return the launch for one route bank, building its task bank."""

        tasks = build_task_bank(
            self.reference,
            route,
            expert_bound=int(self.banks[0].shape[0]),
            row_tile=self.row_tile,
            workspace_type=self.workspace_type,
            stack=stack,
        )
        return MmbLaunch(self._call(tasks), tasks)

    def _stream(self) -> int:
        return torch.cuda.current_stream().cuda_stream

    def _call(self, tasks: RowTaskWorkspace) -> Callable[[tuple], None]:
        """Return the launch that fills caller-owned outputs."""

        stream = self._stream()
        module = self.module
        if self.spec.pair and self.spec.forward:

            def call(outputs: tuple) -> None:
                module.launch_forward(
                    self.activations[0],
                    self.banks[0],
                    self.banks[1],
                    outputs[0],
                    outputs[1],
                    tasks,
                    stream=stream,
                )

        elif self.spec.pair:

            def call(outputs: tuple) -> None:
                module.launch_backward(
                    self.activations[0],
                    self.activations[1],
                    self.banks[0],
                    self.banks[1],
                    outputs[0],
                    tasks,
                    stream=stream,
                )

        else:

            def call(outputs: tuple) -> None:
                module.launch(
                    self.activations[0],
                    self.banks[0],
                    outputs[0],
                    tasks,
                    stream=stream,
                )

        return call


def build_mmb_launcher(
    case: Any,
    prepared: Any,
    *,
    stack: contextlib.ExitStack,
    root: Path | None = None,
    route_entries: int | None = None,
    workspace: Any = None,
) -> MmbLauncher:
    """Build the case-scoped launch plan for the MMB implementation.

    `route_entries` is accepted for signature compatibility with the HIP builder
    and unused: the MMB row is selected by the shape key and the case's row count,
    because a key can split its batch range across two bodies, and the task bank
    is sized per route in `prepare_route`.
    """

    try:
        spec = select_mmb_kernel(
            case.operation,
            case.quant_type,
            case.out_features,
            case.in_features,
            case.rows,
        )
    except ValueError as error:
        served = ", ".join(
            f"{row.operation} {row.quant_type} N={row.out_features} K={row.in_features}"
            for row in mmb_catalog()
        )
        raise HIPRuntimeError(
            f"MMB does not serve {case.operation} {case.quant_type} "
            f"M={case.rows} N={case.out_features} K={case.in_features}. "
            f"Its rows are {served}"
        ) from error
    code_object = _resolve_code_object(root, spec.symbol) if root is not None else None
    module_type = InstalledMmbPairKernel if spec.pair else InstalledMmbKernel
    module = stack.enter_context(module_type(spec, code_object))
    banks = tuple(
        prepack_experts(weight, case.out_features, case.in_features, case.quant_type)
        for weight in prepared.packed_weights
    )
    activations = (prepared.input,) if spec.forward else tuple(prepared.grad_outputs)
    reference = prepared.input if spec.forward else prepared.grad_outputs[0]
    return MmbLauncher(
        case=case,
        spec=spec,
        module=module,
        banks=banks,
        activations=activations,
        reference=reference,
        device=reference.device,
        workspace_type=RowTaskWorkspace,
        workspace=workspace,
    )
