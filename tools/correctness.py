"""External numerical oracle and error metrics for MMQ and MMB tests."""

import math

import torch
from aiter.ops.triton.gemm.grouped.gmm import gmm

from tools.aiter_gmm_heuristics import gmm_config
from tools.case_data import PreparedCase, RouteData
from tools.schema import Operation

CONTROL_NRMSE_LIMIT = 5e-4
REFERENCE_NRMSE_LIMIT = 0.04
CONTROL_MAX_ABSOLUTE_ERROR = 0.015625

_METRIC_CHUNK_VALUES = 1 << 22


def error_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    count_different_elements: bool = False,
) -> dict[str, object]:
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape mismatch: actual={tuple(actual.shape)} "
            f"expected={tuple(expected.shape)}"
        )
    actual_flat = actual.detach().reshape(-1)
    expected_flat = expected.detach().reshape(-1)
    elements = actual_flat.numel()
    finite = True
    expected_square_sum = 0.0
    error_square_sum = 0.0
    max_absolute_error = 0.0
    different_bf16_elements = 0 if count_different_elements else None
    for start in range(0, elements, _METRIC_CHUNK_VALUES):
        stop = min(start + _METRIC_CHUNK_VALUES, elements)
        actual_value = actual_flat[start:stop].float()
        expected_value = expected_flat[start:stop].float()
        difference = actual_value - expected_value
        if finite and not bool(
            torch.isfinite(actual_value).all() and torch.isfinite(expected_value).all()
        ):
            finite = False
        if finite:
            max_absolute_error = max(max_absolute_error, float(difference.abs().max()))
        expected_square_sum += float(expected_value.square().sum())
        error_square_sum += float(difference.square().sum())
        if different_bf16_elements is not None:
            different_bf16_elements += int(
                torch.count_nonzero(
                    actual_flat[start:stop] != expected_flat[start:stop]
                )
            )
    reference_rms = (
        math.sqrt(expected_square_sum / elements) if elements else float("nan")
    )
    error_rms = math.sqrt(error_square_sum / elements) if finite and elements else None
    normalized = None
    if error_rms is not None:
        normalized = (
            0.0
            if reference_rms == 0.0 and error_rms == 0.0
            else (error_rms / reference_rms if reference_rms else float("inf"))
        )
    return {
        "different_bf16_elements": different_bf16_elements,
        "elements": elements,
        "finite": finite,
        "max_absolute_error": max_absolute_error if finite else None,
        "error_rms": error_rms,
        "reference_rms": reference_rms,
        "normalized_rmse": normalized,
    }


def assert_external_reference(
    actual: torch.Tensor,
    expected: torch.Tensor,
    label: str,
    *,
    maximum: float = REFERENCE_NRMSE_LIMIT,
) -> dict[str, object]:
    metrics = error_metrics(actual, expected)
    normalized = metrics["normalized_rmse"]
    if metrics["finite"] is not True or not isinstance(normalized, float):
        raise AssertionError(f"{label}: non-finite output: {metrics}")
    if normalized > maximum:
        raise AssertionError(
            f"{label}: external-reference NRMSE {normalized:.6e} exceeds "
            f"{maximum:.6e}: {metrics}"
        )
    return metrics


def _gmm(
    lhs: torch.Tensor, rhs: torch.Tensor, groups: torch.Tensor, config: dict[str, int]
) -> torch.Tensor:
    return gmm(
        lhs,
        rhs,
        groups,
        preferred_element_type=lhs.dtype,
        config=config,
    ).contiguous()


def bf16_forward_reference(
    input_tensor: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return torch.mm(input_tensor, logical_weight.transpose(0, 1)).contiguous()


def bf16_backward_reference(
    grad_output: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return torch.mm(grad_output, logical_weight).contiguous()


def _select_active(
    logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    *,
    active_subset: bool,
) -> torch.Tensor:
    return (
        logical_weight
        if active_subset
        else logical_weight.index_select(0, expert_indices)
    )


def routed_forward_reference(
    input_tensor: torch.Tensor,
    logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    expert_prior: str,
    active_subset: bool = False,
) -> torch.Tensor:
    selected = _select_active(
        logical_weight, expert_indices, active_subset=active_subset
    ).transpose(1, 2)
    config = gmm_config(
        input_tensor.shape[0],
        input_tensor.shape[1],
        selected.shape[-1],
        selected.stride(1) == 1,
        expert_prior,
    )
    return _gmm(input_tensor, selected, group_sizes, config)


def routed_backward_reference(
    grad_output: torch.Tensor,
    logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    expert_prior: str,
    active_subset: bool = False,
) -> torch.Tensor:
    selected = _select_active(
        logical_weight, expert_indices, active_subset=active_subset
    ).contiguous()
    config = gmm_config(
        grad_output.shape[0],
        grad_output.shape[1],
        selected.shape[-1],
        selected.stride(1) == 1,
        expert_prior,
    )
    return _gmm(grad_output, selected, group_sizes, config)


def routed_backward_pair_reference(
    first_grad_output: torch.Tensor,
    second_grad_output: torch.Tensor,
    first_logical_weight: torch.Tensor,
    second_logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    expert_prior: str,
    active_subset: bool = False,
) -> torch.Tensor:
    first = routed_backward_reference(
        first_grad_output,
        first_logical_weight,
        expert_indices,
        group_sizes,
        expert_prior=expert_prior,
        active_subset=active_subset,
    )
    second = routed_backward_reference(
        second_grad_output,
        second_logical_weight,
        expert_indices,
        group_sizes,
        expert_prior=expert_prior,
        active_subset=active_subset,
    )
    return torch.add(first, second).contiguous()


def batched_forward_reference(
    input_tensor: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return (
        torch.bmm(input_tensor.permute(1, 0, 2), logical_weight.transpose(1, 2))
        .permute(1, 0, 2)
        .contiguous()
    )


def batched_backward_reference(
    grad_output: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return (
        torch.bmm(grad_output.permute(1, 0, 2), logical_weight)
        .permute(1, 0, 2)
        .contiguous()
    )


def _routed_forward(
    input_tensor: torch.Tensor,
    logical: torch.Tensor,
    route: RouteData,
    expert_prior: str,
    *,
    active_subset: bool,
) -> torch.Tensor:
    return routed_forward_reference(
        input_tensor,
        logical,
        route.expert_indices,
        route.group_sizes,
        expert_prior=expert_prior,
        active_subset=active_subset,
    )


def external_reference(
    prepared: PreparedCase,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Compute the external BF16 reference output(s) for `prepared`."""

    op = prepared.case.operation
    active_subset = prepared.logical_weights_are_active_subset
    if op is Operation.DENSE_FWD:
        assert prepared.input is not None
        return bf16_forward_reference(prepared.input, prepared.logical_weights[0])
    if op is Operation.DENSE_BWD:
        return bf16_backward_reference(
            prepared.grad_outputs[0], prepared.logical_weights[0]
        )
    if op is Operation.BATCHED_FWD:
        assert prepared.input is not None
        return batched_forward_reference(prepared.input, prepared.logical_weights[0])
    if op is Operation.BATCHED_BWD:
        return batched_backward_reference(
            prepared.grad_outputs[0], prepared.logical_weights[0]
        )
    assert prepared.route is not None and prepared.expert_prior is not None
    if op in {Operation.GROUPED_FWD, Operation.GROUPED_PAIR_FWD}:
        assert prepared.input is not None
        values = tuple(
            _routed_forward(
                prepared.input,
                weight,
                prepared.route,
                prepared.expert_prior,
                active_subset=active_subset,
            )
            for weight in prepared.logical_weights
        )
        return values[0] if len(values) == 1 else values
    if op is Operation.GROUPED_BWD:
        return routed_backward_reference(
            prepared.grad_outputs[0],
            prepared.logical_weights[0],
            prepared.route.expert_indices,
            prepared.route.group_sizes,
            expert_prior=prepared.expert_prior,
            active_subset=active_subset,
        )
    if op is Operation.GROUPED_PAIR_BWD:
        return routed_backward_pair_reference(
            prepared.grad_outputs[0],
            prepared.grad_outputs[1],
            prepared.logical_weights[0],
            prepared.logical_weights[1],
            prepared.route.expert_indices,
            prepared.route.group_sizes,
            expert_prior=prepared.expert_prior,
            active_subset=active_subset,
        )
    raise ValueError(f"unsupported operation {op}")
