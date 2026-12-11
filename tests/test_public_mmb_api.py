"""The public prepacked API: the prepack, both projections, and autograd.

`tests/test_mmb_kernels.py` covers every deployed row through the case-scoped
launcher `bench/` times. This module covers the public surface on top of it -
one representative key per direction and per bank count - because the public path
allocates its own outputs and route bank, selects its own catalog row and installs
its own autograd edge, and none of those are exercised by a prepared launch.

The quantization types are the ones this checkpoint routes, and the reference is
the float32 product of the same route's dequantized weights.
"""

from typing import cast

import numpy as np
import pytest
import torch

import torch_ggml_ops
from tools.gguf_dequant_compat import dequantize_gguf_tensor
from tools.mmq_correctness import synthetic_block
from torch_ggml_ops.mmb_prepack import prepack_mmb_weight, unpack_mmb_weight

# (quantization type id, name, packed block bytes)
_QUANT_TYPES = (
    (16, "IQ2_XXS", 66),
    (17, "IQ2_XS", 74),
    (18, "IQ3_XXS", 98),
    (22, "IQ2_S", 82),
)

# The types this checkpoint routes as one projection. IQ2_XXS is deployed as a
# pair only, so it has no single-projection row to ask for.
_SINGLE = (_QUANT_TYPES[2], _QUANT_TYPES[3])

_ROWS = 4096
_EXPERTS = 8
_ROUTED = 4


def _weight_bank(
    quant_type: str, block_bytes: int, out_features: int, in_features: int
) -> torch.Tensor:
    """Return a synthetic bank of canonical quantized blocks."""

    block = torch.from_numpy(
        np.ascontiguousarray(synthetic_block(quant_type, np.random.default_rng(0)))
    )
    row = in_features // 256 * block_bytes
    return (
        block.repeat(_EXPERTS * out_features * in_features // 256, 1)
        .reshape(_EXPERTS, out_features, row)
        .contiguous()
    )


def _route(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one route bank: expert ids and their cumulative ends."""

    indices = torch.arange(_ROUTED, dtype=torch.int64, device=device)
    counts = torch.tensor(
        [_ROWS // _ROUTED] * _ROUTED, dtype=torch.int64, device=device
    )
    return indices, torch.cumsum(counts, 0).to(torch.int32)


def _bounds(offsets: torch.Tensor) -> list[tuple[int, int]]:
    """Return each route's half-open row range from its cumulative ends."""

    begin = 0
    result = []
    for end in offsets.tolist():
        result.append((begin, end))
        begin = end
    return result


def _nrmse(value: torch.Tensor, reference: torch.Tensor) -> float:
    error = (value.float() - reference).square().mean().sqrt()
    return float(error / reference.square().mean().sqrt())


def _prepared(quant_type: int, name: str, block_bytes: int, n: int, k: int):
    """Return the weights, prepacked bank and dequantized oracle of one key."""

    bank = _weight_bank(name, block_bytes, n, k)
    prepacked = prepack_mmb_weight(bank, quant_type).to("cuda")
    weights = dequantize_gguf_tensor(bank.reshape(_EXPERTS, -1), quant_type)
    return prepacked, weights.reshape(_EXPERTS, n, k).to("cuda")


@pytest.mark.parametrize(("identifier", "name", "block_bytes"), _QUANT_TYPES)
def test_the_prepack_dispatches_on_the_quant_type_and_round_trips(
    identifier: int, name: str, block_bytes: int
) -> None:
    n, k = 512, 512
    bank = _weight_bank(name, block_bytes, n, k)
    prepacked = prepack_mmb_weight(bank, identifier)
    # A prepack is a permutation of the canonical bytes and nothing else, so its
    # byte count is the canonical one and the inverse is exact.
    assert prepacked.numel() == bank.numel()
    assert torch.equal(unpack_mmb_weight(prepacked, identifier, n, k), bank)
    assert tuple(prepacked.shape) == (_EXPERTS, bank.numel() // _EXPERTS)


def test_an_unknown_quant_type_fails_closed() -> None:
    bank = _weight_bank("IQ2_S", 82, 512, 512)
    with pytest.raises(ValueError, match="has no prepacked layout"):
        prepack_mmb_weight(bank, 11)
    # The id is what the MMQ surface takes too, so a name is a miss in the
    # table rather than a coercion. The cast states the wrong type on purpose.
    with pytest.raises(ValueError, match="has no prepacked layout"):
        prepack_mmb_weight(bank, cast(int, "IQ2_S"))


@pytest.mark.parametrize(("identifier", "name", "block_bytes"), _SINGLE)
def test_the_forward_matches_the_dequantized_product(
    identifier: int, name: str, block_bytes: int
) -> None:
    n, k = 2048, 512
    prepacked, weights = _prepared(identifier, name, block_bytes, n, k)
    indices, offsets = _route(prepacked.device)
    input_tensor = torch.randn(_ROWS, k, device="cuda", dtype=torch.bfloat16)
    output = torch_ggml_ops.grouped_mmb_prepacked(
        input_tensor, prepacked, indices, offsets, identifier, n
    )
    reference = torch.zeros(_ROWS, n, device="cuda", dtype=torch.float32)
    for expert, (start, stop) in enumerate(_bounds(offsets)):
        reference[start:stop] = (
            input_tensor[start:stop].float() @ weights[expert].float().T
        )
    assert _nrmse(output, reference) < 2.5e-3
    # A prepacked launch resolves one catalog row and one code object, and the
    # same call twice must produce the same bytes.
    again = torch_ggml_ops.grouped_mmb_prepacked(
        input_tensor, prepacked, indices, offsets, identifier, n
    )
    assert torch.equal(output, again)


@pytest.mark.parametrize(("identifier", "name", "block_bytes"), _SINGLE)
def test_the_gradient_matches_the_dequantized_product(
    identifier: int, name: str, block_bytes: int
) -> None:
    n, k = 2048, 512
    prepacked, weights = _prepared(identifier, name, block_bytes, n, k)
    indices, offsets = _route(prepacked.device)
    input_tensor = torch.randn(
        _ROWS, k, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    grad_output = torch.randn(_ROWS, n, device="cuda", dtype=torch.bfloat16)
    (grad_input,) = torch.autograd.grad(
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor, prepacked, indices, offsets, identifier, n
        ),
        input_tensor,
        grad_output,
    )
    reference = torch.zeros(_ROWS, k, device="cuda", dtype=torch.float32)
    for expert, (start, stop) in enumerate(_bounds(offsets)):
        reference[start:stop] = (
            grad_output[start:stop].float() @ weights[expert].float()
        )
    assert _nrmse(grad_input, reference) < 2.5e-3


def test_the_paired_projection_matches_both_products() -> None:
    identifier, name, block_bytes = 16, "IQ2_XXS", 66
    n, k = 512, 2048
    first_prepacked, first_weights = _prepared(identifier, name, block_bytes, n, k)
    second_prepacked, second_weights = _prepared(identifier, name, block_bytes, n, k)
    indices, offsets = _route(first_prepacked.device)
    input_tensor = torch.randn(_ROWS, k, device="cuda", dtype=torch.bfloat16)
    first, second = torch_ggml_ops.grouped_mmb_prepacked_pair(
        input_tensor,
        first_prepacked,
        second_prepacked,
        indices,
        offsets,
        identifier,
        n,
    )
    for output, weights in ((first, first_weights), (second, second_weights)):
        reference = torch.zeros(_ROWS, n, device="cuda", dtype=torch.float32)
        for expert, (start, stop) in enumerate(_bounds(offsets)):
            reference[start:stop] = (
                input_tensor[start:stop].float() @ weights[expert].float().T
            )
        assert _nrmse(output, reference) < 3.0e-3


def test_the_paired_gradient_sums_both_projections() -> None:
    identifier, name, block_bytes = 16, "IQ2_XXS", 66
    n, k = 512, 2048
    first_prepacked, first_weights = _prepared(identifier, name, block_bytes, n, k)
    second_prepacked, second_weights = _prepared(identifier, name, block_bytes, n, k)
    indices, offsets = _route(first_prepacked.device)
    input_tensor = torch.randn(
        _ROWS, k, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    grads = [
        torch.randn(_ROWS, n, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    (grad_input,) = torch.autograd.grad(
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            input_tensor,
            first_prepacked,
            second_prepacked,
            indices,
            offsets,
            identifier,
            n,
        ),
        input_tensor,
        grads,
    )
    reference = torch.zeros(_ROWS, k, device="cuda", dtype=torch.float32)
    for expert, (start, stop) in enumerate(_bounds(offsets)):
        reference[start:stop] = (
            grads[0][start:stop].float() @ first_weights[expert].float()
            + grads[1][start:stop].float() @ second_weights[expert].float()
        )
    assert _nrmse(grad_input, reference) < 3.0e-3
    # One cotangent is enough: the pair is one fused launch, so a missing
    # cotangent is an explicit zero rather than a second pass.
    (only_first,) = torch.autograd.grad(
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            input_tensor,
            first_prepacked,
            second_prepacked,
            indices,
            offsets,
            identifier,
            n,
        )[0],
        input_tensor,
        grads[0],
    )
    reference = torch.zeros(_ROWS, k, device="cuda", dtype=torch.float32)
    for expert, (start, stop) in enumerate(_bounds(offsets)):
        reference[start:stop] = (
            grads[0][start:stop].float() @ first_weights[expert].float()
        )
    assert _nrmse(only_first, reference) < 3.0e-3


def test_an_unsupported_key_fails_closed() -> None:
    identifier, name, block_bytes = 22, "IQ2_S", 82
    prepacked, _ = _prepared(identifier, name, block_bytes, 2048, 512)
    indices, offsets = _route(prepacked.device)
    input_tensor = torch.randn(_ROWS, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="unsupported prepacked deployment key"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor, prepacked, indices, offsets, identifier, 1024
        )
    # A contiguous bank of the wrong size is the record's stride that catches it,
    # and a canonical bank of the right size is caught by its rank.
    with pytest.raises(RuntimeError, match="bytes per expert"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor,
            prepacked[:, :-16].contiguous(),
            indices,
            offsets,
            identifier,
            2048,
        )
    with pytest.raises(RuntimeError, match="must be contiguous"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor, prepacked[:, :-16], indices, offsets, identifier, 2048
        )
    # A strided batch is the same deployed key, so the native contiguity check is
    # what fires. A strided feature axis would be a different key, and the key
    # error is the one that names it.
    with pytest.raises(RuntimeError, match="must be contiguous"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor.repeat(2, 1)[::2],
            prepacked,
            indices,
            offsets,
            identifier,
            2048,
        )
    with pytest.raises(RuntimeError, match="dtype torch.bfloat16"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor.float(), prepacked, indices, offsets, identifier, 2048
        )
    with pytest.raises(RuntimeError, match="what torch_ggml_ops.prepack_mmb_weight"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor,
            prepacked.reshape(_EXPERTS, 2048, -1),
            indices,
            offsets,
            identifier,
            2048,
        )
    with pytest.raises(RuntimeError, match="one-dimensional"):
        torch_ggml_ops.grouped_mmb_prepacked(
            input_tensor, prepacked, indices.reshape(1, -1), offsets, identifier, 2048
        )


def test_the_public_launch_compiles() -> None:
    """The prepacked launch is a native operator, so it traces like MMQ's.

    A direct ctypes launch could not be captured by `torch.compile`. This is what
    the operator exists for, and it is the property that keeps the two families
    on one footing.
    """

    identifier, name, block_bytes = 16, "IQ2_XXS", 66
    n, k = 512, 2048
    first, _ = _prepared(identifier, name, block_bytes, n, k)
    second, _ = _prepared(identifier, name, block_bytes, n, k)
    indices, offsets = _route(first.device)
    input_tensor = torch.randn(_ROWS, k, device="cuda", dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def compiled(
        input: torch.Tensor,
        first_bank: torch.Tensor,
        second_bank: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch_ggml_ops.grouped_mmb_prepacked_pair(
            input,
            first_bank,
            second_bank,
            expert_indices,
            expert_offsets,
            identifier,
            n,
        )

    expected = torch_ggml_ops.grouped_mmb_prepacked_pair(
        input_tensor, first, second, indices, offsets, identifier, n
    )
    actual = compiled(input_tensor, first, second, indices, offsets)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
