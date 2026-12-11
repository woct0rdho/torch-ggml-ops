"""Run a `PreparedCase` through either the public PyTorch API or a direct `.hsaco` launcher."""

import contextlib
from pathlib import Path
from typing import Any

import torch

import torch_ggml_ops
from tools.case_data import PreparedCase
from tools.cases import Case
from tools.direct_launcher import (
    allocate_outputs,
    build_direct_launcher,
    quantize_activations,
)
from tools.schema import Algorithm, Category, Operation


def _detach_result(result: Any) -> Any:
    if isinstance(result, tuple):
        return tuple(value.detach().contiguous() for value in result)
    return result.detach().contiguous()


def run_public(
    case: Case,
    prepared: PreparedCase,
    algorithm: Algorithm = Algorithm.MMQ,
    *,
    prepacked_weights: tuple[torch.Tensor, ...] | None = None,
) -> Any:
    """Execute `case` through the public `torch_ggml_ops` PyTorch API."""

    op = case.operation
    quant = int(prepared.tensor_types[0])

    if algorithm is Algorithm.MMB:
        if not op.is_routed:
            raise ValueError(f"public MMB API only supports routed ops, got {op.value}")
        assert prepared.route is not None
        weights = (
            prepacked_weights
            if prepacked_weights is not None
            else tuple(
                torch_ggml_ops.prepack_mmb_weight(w, quant)
                for w in prepared.packed_weights
            )
        )
        if op is Operation.GROUPED_FWD:
            assert prepared.input is not None
            return _detach_result(
                torch_ggml_ops.grouped_mmb_prepacked(
                    prepared.input,
                    weights[0],
                    prepared.route.expert_indices,
                    prepared.route.expert_offsets,
                    quant,
                    case.out_features,
                )
            )
        if op is Operation.GROUPED_PAIR_FWD:
            assert prepared.input is not None
            return _detach_result(
                torch_ggml_ops.grouped_mmb_prepacked_pair(
                    prepared.input,
                    weights[0],
                    weights[1],
                    prepared.route.expert_indices,
                    prepared.route.expert_offsets,
                    quant,
                    case.out_features,
                )
            )
        input_tensor = torch.zeros(
            case.rows,
            case.in_features,
            device=prepared.grad_outputs[0].device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        if op is Operation.GROUPED_BWD:
            out = torch_ggml_ops.grouped_mmb_prepacked(
                input_tensor,
                weights[0],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
            return _detach_result(
                torch.autograd.grad(out, input_tensor, prepared.grad_outputs[0])[0]
            )
        if op is Operation.GROUPED_PAIR_BWD:
            first, second = torch_ggml_ops.grouped_mmb_prepacked_pair(
                input_tensor,
                weights[0],
                weights[1],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
            return _detach_result(
                torch.autograd.grad(
                    (first, second),
                    input_tensor,
                    (prepared.grad_outputs[0], prepared.grad_outputs[1]),
                )[0]
            )
        raise ValueError(f"unsupported public MMB operation {op.value}")

    if algorithm is not Algorithm.MMQ:
        raise ValueError(f"unsupported algorithm {algorithm}")

    if op is Operation.DENSE_FWD:
        assert prepared.input is not None
        return _detach_result(
            torch_ggml_ops.mmq(
                prepared.input, prepared.packed_weights[0], quant, case.out_features
            )
        )
    if op is Operation.DENSE_BWD:
        input_tensor = torch.zeros(
            case.rows,
            case.in_features,
            device=prepared.grad_outputs[0].device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        out = torch_ggml_ops.mmq(
            input_tensor, prepared.packed_weights[0], quant, case.out_features
        )
        return _detach_result(
            torch.autograd.grad(out, input_tensor, prepared.grad_outputs[0])[0]
        )
    if op is Operation.BATCHED_FWD:
        assert prepared.input is not None
        return _detach_result(
            torch_ggml_ops.batched_mmq(
                prepared.input, prepared.packed_weights[0], quant, case.out_features
            )
        )
    if op is Operation.BATCHED_BWD:
        input_tensor = torch.zeros(
            case.rows,
            case.groups,
            case.in_features,
            device=prepared.grad_outputs[0].device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        out = torch_ggml_ops.batched_mmq(
            input_tensor, prepared.packed_weights[0], quant, case.out_features
        )
        return _detach_result(
            torch.autograd.grad(out, input_tensor, prepared.grad_outputs[0])[0]
        )
    assert prepared.route is not None
    if op is Operation.GROUPED_FWD:
        assert prepared.input is not None
        return _detach_result(
            torch_ggml_ops.grouped_mmq(
                prepared.input,
                prepared.packed_weights[0],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
        )
    if op is Operation.GROUPED_PAIR_FWD:
        assert prepared.input is not None
        return _detach_result(
            torch_ggml_ops.grouped_mmq_pair(
                prepared.input,
                prepared.packed_weights[0],
                prepared.packed_weights[1],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
        )
    input_tensor = torch.zeros(
        case.rows,
        case.in_features,
        device=prepared.grad_outputs[0].device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    if op is Operation.GROUPED_BWD:
        out = torch_ggml_ops.grouped_mmq(
            input_tensor,
            prepared.packed_weights[0],
            prepared.route.expert_indices,
            prepared.route.expert_offsets,
            quant,
            case.out_features,
        )
        return _detach_result(
            torch.autograd.grad(out, input_tensor, prepared.grad_outputs[0])[0]
        )
    if op is Operation.GROUPED_PAIR_BWD:
        first, second = torch_ggml_ops.grouped_mmq_pair(
            input_tensor,
            prepared.packed_weights[0],
            prepared.packed_weights[1],
            prepared.route.expert_indices,
            prepared.route.expert_offsets,
            quant,
            case.out_features,
        )
        return _detach_result(
            torch.autograd.grad(
                (first, second),
                input_tensor,
                (prepared.grad_outputs[0], prepared.grad_outputs[1]),
            )[0]
        )
    raise ValueError(f"unsupported operation {op.value}")


def run_direct(
    case: Case,
    prepared: PreparedCase,
    category: Category,
    *,
    root: Path | None = None,
    prepacked_weights: tuple[torch.Tensor, ...] | None = None,
) -> Any:
    """Execute `case` directly against the `.hsaco` selected for `category`."""

    with contextlib.ExitStack() as stack:
        workspace = (
            quantize_activations(case.key, prepared.input, stack=stack, root=root)
            if category.algorithm is Algorithm.MMQ
            and case.operation.is_forward
            and prepared.input is not None
            else None
        )
        route = prepared.route
        launcher = build_direct_launcher(
            case.key,
            category,
            packed_weights=prepared.packed_weights,
            input_tensor=prepared.input,
            grad_outputs=prepared.grad_outputs,
            workspace=workspace,
            route_entries=(
                int(route.expert_indices.numel()) if route is not None else None
            ),
            stack=stack,
            root=root,
            prepacked_weights=prepacked_weights,
        )
        outputs = allocate_outputs(case.key, launcher.device)
        launch = launcher.prepare_route(
            route if case.operation.is_routed else None, stack
        )
        launch.call(outputs)
        torch.cuda.synchronize()
    result = (
        outputs[0].clone() if len(outputs) == 1 else tuple(v.clone() for v in outputs)
    )
    return _detach_result(result)
