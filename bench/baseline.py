"""Prepared BF16 baseline targets (`torch.mm`, `torch.bmm`, AITER `gmm`)."""

import torch
from aiter.ops.triton.gemm.grouped.gmm import gmm

from bench.timing import Target
from tools.aiter_gmm_heuristics import gmm_config
from tools.case_data import PreparedCase, RouteSelection
from tools.schema import Operation

_BASELINE_LABELS: dict[Operation, str] = {
    Operation.DENSE_FWD: "torch.mm",
    Operation.DENSE_BWD: "torch.mm",
    Operation.GROUPED_FWD: "aiter.gmm",
    Operation.GROUPED_BWD: "aiter.gmm",
    Operation.GROUPED_PAIR_FWD: "2x aiter.gmm",
    Operation.GROUPED_PAIR_BWD: "2x aiter.gmm + add",
    Operation.BATCHED_FWD: "torch.bmm",
    Operation.BATCHED_BWD: "torch.bmm",
}


def _gmm_config(prepared: PreparedCase) -> dict[str, int]:
    case = prepared.case
    forward = case.operation.is_forward
    prior = prepared.expert_prior
    assert prior is not None
    return gmm_config(
        case.rows,
        case.in_features if forward else case.out_features,
        case.out_features if forward else case.in_features,
        forward,
        prior,
    )


def prepare_baseline(
    prepared: PreparedCase,
    selection: RouteSelection,
) -> Target:
    case = prepared.case
    op = case.operation
    input_tensor = prepared.input
    if not prepared.logical_weights:
        raise ValueError("baseline requires materialized BF16 weights")
    if op.is_forward and input_tensor is None:
        raise ValueError("baseline forward input is missing")

    if op is Operation.DENSE_FWD:
        assert input_tensor is not None
        rhs = prepared.logical_weights[0].transpose(0, 1)
        output = torch.empty(
            case.rows, case.out_features, device="cuda", dtype=torch.bfloat16
        )

        def launch() -> torch.Tensor:
            return torch.mm(input_tensor, rhs, out=output)

    elif op is Operation.DENSE_BWD:
        rhs = prepared.logical_weights[0]
        grad_output = prepared.grad_outputs[0]
        output = torch.empty(
            case.rows, case.in_features, device="cuda", dtype=torch.bfloat16
        )

        def launch() -> torch.Tensor:
            return torch.mm(grad_output, rhs, out=output)

    elif op in {Operation.GROUPED_FWD, Operation.GROUPED_BWD}:
        forward = op.is_forward
        config = _gmm_config(prepared)
        lhs = input_tensor if forward else prepared.grad_outputs[0]
        assert lhs is not None
        weight = prepared.logical_weights[0]
        rhs = weight.transpose(1, 2) if forward else weight
        output = torch.empty(
            case.rows,
            case.out_features if forward else case.in_features,
            device="cuda",
            dtype=torch.bfloat16,
        )

        def launch() -> torch.Tensor:
            return gmm(
                lhs,
                rhs,
                selection.current.group_sizes,
                preferred_element_type=lhs.dtype,
                existing_out=output,
                config=config,
            )

    elif op is Operation.GROUPED_PAIR_FWD:
        assert input_tensor is not None
        lhs_pair: torch.Tensor = input_tensor
        config = _gmm_config(prepared)
        rhs_values = tuple(w.transpose(1, 2) for w in prepared.logical_weights)
        outputs = tuple(
            torch.empty(
                case.rows, case.out_features, device="cuda", dtype=torch.bfloat16
            )
            for _ in prepared.logical_weights
        )

        def launch(lhs_t: torch.Tensor = lhs_pair) -> tuple[torch.Tensor, ...]:
            return tuple(
                gmm(
                    lhs_t,
                    rhs,
                    selection.current.group_sizes,
                    preferred_element_type=lhs_t.dtype,
                    existing_out=out,
                    config=config,
                )
                for rhs, out in zip(rhs_values, outputs, strict=True)
            )

    elif op is Operation.GROUPED_PAIR_BWD:
        config = _gmm_config(prepared)
        rhs_values = tuple(prepared.logical_weights)
        outputs = tuple(
            torch.empty(
                case.rows, case.in_features, device="cuda", dtype=torch.bfloat16
            )
            for _ in prepared.logical_weights
        )
        result = torch.empty_like(outputs[0])

        def launch() -> torch.Tensor:
            values = tuple(
                gmm(
                    grad_output,
                    rhs,
                    selection.current.group_sizes,
                    preferred_element_type=grad_output.dtype,
                    existing_out=out,
                    config=config,
                )
                for grad_output, rhs, out in zip(
                    prepared.grad_outputs, rhs_values, outputs, strict=True
                )
            )
            return torch.add(values[0], values[1], out=result)

    elif op.is_batched:
        if op.is_forward:
            assert input_tensor is not None
            lhs = input_tensor.permute(1, 0, 2).contiguous()
            rhs = prepared.logical_weights[0].transpose(1, 2)
            width = case.out_features
        else:
            lhs = prepared.grad_outputs[0].permute(1, 0, 2).contiguous()
            rhs = prepared.logical_weights[0]
            width = case.in_features
        output = torch.empty(
            case.groups, case.rows, width, device="cuda", dtype=torch.bfloat16
        )

        def launch() -> torch.Tensor:
            return torch.bmm(lhs, rhs, out=output)

    else:
        raise ValueError(f"unsupported operation {op}")

    return Target(
        name="baseline",
        launch=launch,
        metadata={
            "label": _BASELINE_LABELS[op],
            "prepared": "BF16",
            "activation_format": "BF16",
            "weight_format": "BF16",
        },
    )
