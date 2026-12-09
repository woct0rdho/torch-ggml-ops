"""Public-API contract checks on representative deployment keys.

Kernel correctness for every deployed key is covered by
`test_public_deployment_correctness.py`. This module checks the semantics of the
registered operator itself, on one representative key per operation family:
determinism, dependence on every operand, and the autograd edge.
"""

import pytest
import torch

import torch_ggml_ops
from tools.mmq_correctness import (
    assert_external_reference,
    external_reference,
    prepare_case,
)
from tools.mmq_deployment_cases import case_for_key

# One key per operation family, at its smallest row count.
_KEYS = (
    ("OrdinaryForward", "Q4_K", 2048, 512, 2048),
    ("OrdinaryBackward", "Q4_K", 2048, 512, 2048),
    ("GroupedForward", "Q4_K", 16384, 2048, 512),
    ("GroupedForwardPair", "Q3_K", 16384, 512, 2048),
)


@pytest.fixture(scope="module", params=_KEYS, ids=lambda key: f"{key[0]}-{key[1]}")
def case(request):
    operation, quant_type, rows, n, k = request.param
    case = case_for_key(operation, quant_type, rows, n, k)
    # Every key below is asked by one workload family. The case names it rather
    # than letting the preparation rank a shared key's families.
    return prepare_case(case, device=torch.device("cuda"), family=case.sole_family)


def _run(prepared):
    case = prepared.case
    quant = int(prepared.tensor_types[0])
    if case.operation == "OrdinaryForward":
        return torch_ggml_ops.mmq(
            prepared.input, prepared.packed_weights[0], quant, case.out_features
        )
    if case.operation == "OrdinaryBackward":
        input_tensor = torch.zeros(
            case.rows,
            case.in_features,
            device=prepared.grad_outputs[0].device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        output = torch_ggml_ops.mmq(
            input_tensor, prepared.packed_weights[0], quant, case.out_features
        )
        return torch.autograd.grad(output, input_tensor, prepared.grad_outputs[0])[0]
    if case.operation == "GroupedForward":
        return torch_ggml_ops.grouped_mmq(
            prepared.input,
            prepared.packed_weights[0],
            prepared.route.expert_indices,
            prepared.route.expert_offsets,
            quant,
            case.out_features,
        )
    return torch_ggml_ops.grouped_mmq_pair(
        prepared.input,
        prepared.packed_weights[0],
        prepared.packed_weights[1],
        prepared.route.expert_indices,
        prepared.route.expert_offsets,
        quant,
        case.out_features,
    )


def _flat(value):
    return value if isinstance(value, tuple) else (value,)


def test_repeated_launch_is_bitwise_identical(case) -> None:
    first = _flat(_run(case))
    second = _flat(_run(case))
    for index, (left, right) in enumerate(zip(first, second, strict=True)):
        assert torch.equal(left, right), index


def test_output_depends_on_every_operand(case) -> None:
    prepared = case
    baseline = _flat(_run(prepared))
    if prepared.input is not None:
        saved = prepared.input
        prepared.input = saved.clone()
        prepared.input[0].neg_()
        mutated = _flat(_run(prepared))
        prepared.input = saved
    else:
        saved = prepared.grad_outputs
        changed = list(saved)
        changed[0] = changed[0].clone()
        changed[0][0].neg_()
        prepared.grad_outputs = tuple(changed)
        mutated = _flat(_run(prepared))
        prepared.grad_outputs = saved
    for index, (before, after) in enumerate(zip(baseline, mutated, strict=True)):
        assert int(torch.count_nonzero(before != after)), index


def test_dense_forward_autograd_matches_the_reference() -> None:
    prepared = prepare_case(
        case_for_key("OrdinaryForward", "Q4_K", 2048, 512, 2048),
        device=torch.device("cuda"),
    )
    case = prepared.case
    quant = int(prepared.tensor_types[0])
    assert prepared.input is not None
    input_tensor = prepared.input.detach().clone().requires_grad_(True)
    output = torch_ggml_ops.mmq(
        input_tensor, prepared.packed_weights[0], quant, case.out_features
    )
    reference = external_reference(prepared)
    assert isinstance(reference, torch.Tensor)
    assert_external_reference(output.detach(), reference, "autograd/forward")
    grad_output = torch.randn(
        case.rows, case.out_features, device=input_tensor.device, dtype=torch.bfloat16
    )
    (grad_input,) = torch.autograd.grad(output, input_tensor, grad_output)
    expected = torch.mm(grad_output, prepared.logical_weights[0]).to(torch.bfloat16)
    error = (grad_input.float() - expected.float()).square().mean().sqrt()
    scale = expected.float().square().mean().sqrt()
    assert (error / scale).item() < 0.04


def test_unknown_key_fails_closed() -> None:
    prepared = prepare_case(
        case_for_key("OrdinaryForward", "Q4_K", 2048, 512, 2048),
        device=torch.device("cuda"),
    )
    assert prepared.input is not None
    with pytest.raises(RuntimeError, match="unsupported exact deployment key"):
        torch_ggml_ops.mmq(
            prepared.input[:129],
            prepared.packed_weights[0],
            int(prepared.tensor_types[0]),
            prepared.case.out_features,
        )
