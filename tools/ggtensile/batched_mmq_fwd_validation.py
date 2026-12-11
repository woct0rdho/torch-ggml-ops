"""Validation gates for the batched Q8_0 forward experiment."""

from .batched_mmq_fwd_model import BatchedForwardProblem
from .batched_mmq_fwd_physical import batched_q8_forward_physical_plan
from .batched_mmq_fwd_spec import (
    BatchedForwardKernelSpec,
    BatchedForwardProblemContract,
)
from .physical_resources import GFX1151_RESOURCE_CAPACITY


def validate_batched_forward_solution(
    problem: BatchedForwardProblem,
    spec: BatchedForwardKernelSpec,
) -> None:
    contract = BatchedForwardProblemContract.for_problem(problem)
    assert spec.macro_tile_tokens == 64
    assert spec.macro_tile_features == 64
    batched_q8_forward_physical_plan(
        spec.forward_kernel_spec(contract), spec.batched_address_hoist
    ).resources.admit(GFX1151_RESOURCE_CAPACITY)
