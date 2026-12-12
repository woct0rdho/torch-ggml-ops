"""Validation gates for all GGTensile kernel families."""

from tools.quant_formats import GGTENSILE_FORWARD_FORMATS, GGTENSILE_GROUPED_FORMATS
from tools.work_group_mapping import (
    mapped_grid_extent,
    mapped_m_tile_count,
    mapped_route_stride,
)

from .batched_mmq_bwd_spec import (
    BatchedBackwardKernelSpec,
    BatchedBackwardProblemContract,
    derive_batched_backward_physical_plan,
    validate_batched_backward_problem,
)
from .batched_mmq_fwd_spec import (
    BatchedForwardKernelSpec,
    BatchedForwardProblemContract,
    batched_q8_forward_physical_plan,
)
from .grouped_mmq_bwd_pair_model import GroupedBackwardPairProblem
from .grouped_mmq_bwd_pair_spec import (
    GroupedBackwardPairKernelSpec,
    validate_grouped_backward_pair_capability,
    validate_grouped_backward_pair_problem,
)
from .grouped_mmq_bwd_spec import (
    DerivedGroupedBackwardState,
    GroupedBackwardKernelSpec,
    GroupedBackwardProblemContract,
)
from .grouped_mmq_fwd_model import GroupedForwardProblem
from .grouped_mmq_fwd_pair_model import GroupedForwardPairProblem
from .grouped_mmq_fwd_pair_spec import (
    GroupedForwardPairKernelSpec,
    validate_grouped_forward_pair_capability,
    validate_grouped_forward_pair_problem,
)
from .grouped_mmq_fwd_spec import (
    GroupedForwardKernelSpec,
    validate_grouped_forward_capability,
    validate_grouped_forward_problem,
)
from .mmq_bwd_physical import derive_backward_physical_plan
from .mmq_bwd_spec import (
    BackwardKernelSpec,
    BackwardProblemContract,
    DerivedBackwardState,
    backward_mechanism_contract,
)
from .mmq_fwd_spec import (
    ForwardKernelSpec,
    ForwardProblemContract,
    validate_forward_kernel_spec_record,
)
from .model import (
    BatchedBackwardProblem,
    BatchedForwardProblem,
    GroupedBackwardProblem,
    KernelInstance,
    ProblemSize,
    ProblemType,
)
from .physical_resources import GFX1151_RESOURCE_CAPACITY
from .schema import require


def validate_forward_solution(
    problem_size: ProblemSize,
    quant_type: str,
    spec: ForwardKernelSpec,
) -> None:
    problem_type = ProblemType.mmq_forward(quant_type)
    require(
        problem_type.quant_data_type in GGTENSILE_FORWARD_FORMATS,
        "failed requirement: problem_type.quant_data_type in GGTENSILE_FORWARD_FORMATS",
    )
    validate_forward_kernel_spec_record(
        problem_size,
        ForwardProblemContract.for_quant_type(quant_type),
        spec,
    )


def validate_backward_spec_record(
    quant_type: str,
    problem_size: ProblemSize,
    spec: BackwardKernelSpec,
    *,
    require_row_tiles: bool = True,
    require_mapping_tiles: bool = True,
) -> BackwardKernelSpec:
    require(
        quant_type in GGTENSILE_GROUPED_FORMATS,
        "failed requirement: quant_type in GGTENSILE_GROUPED_FORMATS",
    )
    contract = BackwardProblemContract(
        problem_size,
        quant_type,
        GGTENSILE_GROUPED_FORMATS[quant_type],
        backward_mechanism_contract(quant_type),
    )
    spec.validate(contract)
    for value in (problem_size.m, problem_size.n, problem_size.k):
        require(0 < value <= 0xFFFFFFFF, "failed requirement: 0 < value <= 0xFFFFFFFF")
    require(
        problem_size.k % contract.quant_format.block_values == 0,
        "failed requirement: problem_size.k % contract.quant_format.block_values == 0",
    )
    packed_row_bytes = (
        problem_size.k
        // contract.quant_format.block_values
        * contract.quant_format.block_bytes
    )
    require(
        problem_size.n * packed_row_bytes <= 0xFFFFFFFF,
        "failed requirement: problem_size.n * packed_row_bytes <= 0xFFFFFFFF",
    )
    require(
        problem_size.m * problem_size.n * 2 <= 0xFFFFFFFF,
        "failed requirement: problem_size.m * problem_size.n * 2 <= 0xFFFFFFFF",
    )
    require(
        problem_size.m * problem_size.k * 2 <= 0xFFFFFFFF,
        "failed requirement: problem_size.m * problem_size.k * 2 <= 0xFFFFFFFF",
    )
    if quant_type == "Q8_0":
        require(
            spec.geometry.macro_tile1 % contract.quant_format.block_values == 0,
            "failed requirement: spec.geometry.macro_tile1 % contract.quant_format.block_values == 0",
        )
    else:
        require(
            contract.quant_format.block_values % spec.geometry.macro_tile1 == 0,
            "failed requirement: contract.quant_format.block_values % spec.geometry.macro_tile1 == 0",
        )
    if require_row_tiles:
        require(
            problem_size.m % spec.geometry.macro_tile0 == 0,
            "failed requirement: problem_size.m % spec.geometry.macro_tile0 == 0",
        )
    require(
        problem_size.k % spec.geometry.macro_tile1 == 0,
        "failed requirement: problem_size.k % spec.geometry.macro_tile1 == 0",
    )
    require(
        problem_size.n % spec.geometry.depth_u == 0,
        "failed requirement: problem_size.n % spec.geometry.depth_u == 0",
    )
    decoder_threads = min(spec.geometry.num_threads, 128)
    require(
        (
            spec.geometry.depth_u
            * spec.geometry.macro_tile1
            // (decoder_threads * spec.decode.decoder_width)
        )
        > 0,
        "failed requirement: ( spec.geometry.depth_u * spec.geometry.macro_tile1 // (decoder_threads * spec.decode.decoder_width) ) > 0",
    )
    if require_mapping_tiles:
        mapped_m_tile_count(
            problem_size.m // spec.geometry.macro_tile0,
            spec.geometry.work_group_mapping,
        )
    return spec


def _validate_backward_physical_state(state: DerivedBackwardState) -> None:
    physical = derive_backward_physical_plan(state)
    physical.resources.admit(GFX1151_RESOURCE_CAPACITY)


def validate_backward_solution(
    problem_size: ProblemSize,
    quant_type: str,
    spec: BackwardKernelSpec,
) -> None:
    ProblemType.mmq_backward(quant_type)
    validate_backward_spec_record(quant_type, problem_size, spec)
    state = DerivedBackwardState.from_problem_spec(problem_size, quant_type, spec)
    _validate_backward_physical_state(state)


def validate_grouped_forward_solution(
    problem: GroupedForwardProblem,
    spec: GroupedForwardKernelSpec,
) -> None:
    validate_grouped_forward_problem(problem)
    validate_grouped_forward_capability(problem, spec)


def validate_grouped_backward_solution(
    problem: GroupedBackwardProblem,
    spec: GroupedBackwardKernelSpec,
) -> None:
    GroupedBackwardProblemContract.for_problem(problem)
    quant_type = problem.quant_data_type
    problem_size = problem.problem_size
    compute = spec.compute
    m_tile = compute.geometry.macro_tile0
    require(m_tile > 0, "failed requirement: m_tile > 0")
    padded_m = (problem_size.m + m_tile - 1) // m_tile * m_tile
    validate_backward_spec_record(
        quant_type,
        ProblemSize(padded_m, problem_size.n, problem_size.k),
        compute,
        require_mapping_tiles=False,
    )
    state = DerivedGroupedBackwardState.from_problem_spec(problem, spec)
    _validate_backward_physical_state(state.primary)
    split_factor = state.spec.ownership.split_factor
    mapping = compute.geometry.work_group_mapping
    if state.spec.ownership.is_row_tasks:
        require(mapping == 1, "failed requirement: mapping == 1")
        require(split_factor == 1, "failed requirement: split_factor == 1")
        require(
            not state.spec.row_tail.is_secondary,
            "failed requirement: not state.spec.row_tail.is_secondary",
        )
        rows = state.spec.ownership.row_task_rows
        if rows is None:
            raise ValueError("failed requirement: rows is not None")
        require(
            0 < rows <= compute.geometry.macro_tile0,
            "failed requirement: 0 < rows <= compute.geometry.macro_tile0",
        )
        require(
            state.row_task_capacity() <= 65535,
            "failed requirement: state.row_task_capacity() <= 65535",
        )
    mapped_grid_extent(problem_size.k // compute.geometry.macro_tile1, mapping)
    effective_split = mapped_route_stride(split_factor, mapping)
    require(
        effective_split * compute.geometry.macro_tile0 <= 0xFFFFFFFF,
        "failed requirement: effective_split * compute.geometry.macro_tile0 <= 0xFFFFFFFF",
    )
    if state.spec.row_tail.is_secondary:
        # The secondary emitter has no decomposed M-task traversal yet.
        require(mapping == 1, "failed requirement: mapping == 1")
        require(split_factor == 1, "failed requirement: split_factor == 1")
        if state.secondary is None:
            raise ValueError("failed requirement: state.secondary is not None")
        secondary_tile = state.secondary.spec.geometry.macro_tile0
        require(
            secondary_tile <= compute.geometry.macro_tile0,
            "failed requirement: secondary_tile <= compute.geometry.macro_tile0",
        )
        padded_secondary_m = (
            (problem_size.m + secondary_tile - 1) // secondary_tile * secondary_tile
        )
        validate_backward_spec_record(
            quant_type,
            ProblemSize(
                padded_secondary_m,
                state.contract.problem_size.n,
                state.contract.problem_size.k,
            ),
            state.secondary.spec,
        )
        _validate_backward_physical_state(state.secondary)


def validate_grouped_forward_pair_solution(
    problem: GroupedForwardPairProblem,
    spec: GroupedForwardPairKernelSpec,
) -> None:
    validate_grouped_forward_pair_problem(problem)
    validate_grouped_forward_pair_capability(problem, spec)


def validate_grouped_backward_pair_solution(
    problem: GroupedBackwardPairProblem,
    spec: GroupedBackwardPairKernelSpec,
) -> None:
    validate_grouped_backward_pair_problem(problem)
    validate_grouped_backward_pair_capability(problem, spec)


def validate_batched_forward_solution(
    problem: BatchedForwardProblem,
    spec: BatchedForwardKernelSpec,
) -> None:
    contract = BatchedForwardProblemContract.for_problem(problem)
    require(
        spec.macro_tile_tokens == 64, "failed requirement: spec.macro_tile_tokens == 64"
    )
    require(
        spec.macro_tile_features == 64,
        "failed requirement: spec.macro_tile_features == 64",
    )
    batched_q8_forward_physical_plan(
        spec.forward_kernel_spec(contract)
    ).resources.admit(GFX1151_RESOURCE_CAPACITY)


def validate_batched_backward_solution(
    problem: BatchedBackwardProblem,
    spec: BatchedBackwardKernelSpec,
) -> None:
    validate_batched_backward_problem(problem)
    compute = spec.compute
    require(
        spec.work_group_order in ("MMajor", "NMajor"),
        'failed requirement: spec.work_group_order in ("MMajor", "NMajor")',
    )
    require(
        spec.store_schedule in ("ElementSerial", "ClausePairs"),
        'failed requirement: spec.store_schedule in ("ElementSerial", "ClausePairs")',
    )
    validate_backward_spec_record(
        "Q8_0",
        ProblemSize(problem.tokens, problem.out_features, problem.in_features),
        compute,
    )
    require(
        problem.tokens % compute.geometry.macro_tile0 == 0,
        "failed requirement: problem.tokens % compute.geometry.macro_tile0 == 0",
    )
    require(
        problem.in_features % compute.geometry.macro_tile1 == 0,
        "failed requirement: problem.in_features % compute.geometry.macro_tile1 == 0",
    )
    m_tiles = problem.tokens // compute.geometry.macro_tile0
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


def validate_instance(instance: KernelInstance) -> None:
    from .family_registry import descriptor_for

    descriptor_for(instance.family).validate(instance)
