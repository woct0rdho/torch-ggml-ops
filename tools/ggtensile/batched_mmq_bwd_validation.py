"""Validation gates for batched Q8_0 backward."""

from tools.work_group_mapping import mapped_grid_extent, mapped_m_tile_count

from .batched_mmq_bwd_model import BatchedBackwardProblem
from .batched_mmq_bwd_physical import derive_batched_backward_physical_plan
from .batched_mmq_bwd_spec import (
    BatchedBackwardKernelSpec,
    BatchedBackwardProblemContract,
    validate_batched_backward_problem,
)
from .mmq_bwd_physical import derive_backward_physical_plan
from .mmq_bwd_spec import DerivedBackwardState
from .model import ProblemSize, ProblemType
from .physical_resources import GFX1151_RESOURCE_CAPACITY
from .validation import validate_backward_spec_record


def validate_batched_backward_solution(
    problem: BatchedBackwardProblem,
    spec: BatchedBackwardKernelSpec,
) -> None:
    validate_batched_backward_problem(problem)
    compute = spec.compute
    assert spec.work_group_order in ("MMajor", "NMajor")
    assert spec.store_schedule in ("ElementSerial", "ClausePairs")
    assert spec.group_axis == "WorkGroupZ"
    assert spec.row_layout == "TokenMajorGroupInterleaved"
    assert spec.packed_weight_layout == "GroupMajorRows"
    validate_backward_spec_record(
        ProblemType.mmq_backward("Q8_0"),
        ProblemSize(
            problem.tokens,
            problem.out_features,
            problem.in_features,
        ),
        compute,
    )
    assert problem.tokens % compute.geometry.macro_tile0 == 0
    assert problem.in_features % compute.geometry.macro_tile1 == 0
    m_tiles = problem.tokens // compute.geometry.macro_tile0
    # The written-dimension tile count, the instruction pair's `n_tiles`.
    n_tiles = problem.in_features // compute.geometry.macro_tile1
    mapping = compute.geometry.work_group_mapping
    mapped_m_tile_count(m_tiles, mapping)
    mapped_grid_extent(n_tiles, mapping)
    contract = BatchedBackwardProblemContract.for_problem(problem)
    ordinary = DerivedBackwardState.from_contract_spec(
        contract.ordinary(problem.tokens), compute
    )
    derive_batched_backward_physical_plan(
        derive_backward_physical_plan(ordinary)
    ).resources.admit(GFX1151_RESOURCE_CAPACITY)
