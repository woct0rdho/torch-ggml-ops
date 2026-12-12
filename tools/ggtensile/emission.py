"""Assembly emission-plan builders for every GGTensile kernel family."""

from tools.abi import (
    BATCHED_BWD_ABI,
    BATCHED_FWD_ABI,
    DENSE_BWD_ABI,
    DENSE_FWD_ABI,
    GROUPED_BWD_ABI,
    GROUPED_BWD_ROW_TASK_ABI,
    GROUPED_FWD_ABI,
    GROUPED_PAIR_BWD_ABI,
    GROUPED_PAIR_BWD_ROW_TASK_ABI,
    GROUPED_PAIR_FWD_ABI,
    GROUPED_PAIR_FWD_ROW_TASK_ABI,
)

from .batched_mmq_bwd_lowering import BatchedQ8BackwardLowering
from .batched_mmq_bwd_spec import (
    BatchedBackwardKernelSpec,
    DerivedBatchedBackwardState,
)
from .batched_mmq_fwd_lowering import (
    BatchedForwardLoweringContext,
    BatchedQ8ForwardLowering,
)
from .batched_mmq_fwd_spec import (
    BatchedForwardKernelSpec,
    DerivedBatchedForwardState,
)
from .grouped_mmq_bwd_lowering import GroupedBackwardKernelLowering
from .grouped_mmq_bwd_pair_lowering import GroupedBackwardPairKernelLowering
from .grouped_mmq_bwd_pair_model import GroupedBackwardPairProblem
from .grouped_mmq_bwd_pair_physical import derive_grouped_backward_pair_physical_plan
from .grouped_mmq_bwd_pair_spec import (
    DerivedGroupedBackwardPairState,
    GroupedBackwardPairKernelSpec,
)
from .grouped_mmq_bwd_physical import derive_grouped_backward_physical_plan
from .grouped_mmq_bwd_spec import (
    DerivedGroupedBackwardState,
    GroupedBackwardKernelSpec,
)
from .grouped_mmq_fwd_lowering_decoded_lds import grouped_decoded_lowering
from .grouped_mmq_fwd_lowering_iq2_s import GroupedIQ2SFullWeightLdsLowering
from .grouped_mmq_fwd_lowering_q2_k import grouped_q2_decoded_lowering
from .grouped_mmq_fwd_model import (
    GroupedForwardProblem,
    GroupedWeightStaging,
)
from .grouped_mmq_fwd_pair_lowering_common import GroupedForwardPairLoweringContext
from .grouped_mmq_fwd_pair_lowering_iq2_s import GroupedIQ2SPairedK128Lowering
from .grouped_mmq_fwd_pair_lowering_iq2_xxs import GroupedIQ2XXSPairedK128Lowering
from .grouped_mmq_fwd_pair_lowering_q3_k import GroupedQ3KPairedK128Lowering
from .grouped_mmq_fwd_pair_model import (
    GroupedForwardPairProblem,
    GroupedPairRouteOwnership,
)
from .grouped_mmq_fwd_pair_spec import (
    DerivedGroupedForwardPairState,
    GroupedForwardPairKernelSpec,
)
from .grouped_mmq_fwd_spec import (
    DerivedGroupedForwardState,
    GroupedForwardKernelSpec,
    GroupedForwardLoweringContext,
)
from .kernel_writer_assembly import KernelEmissionPlan, LoweringResult
from .mmq_bwd_lowering import BackwardTileComputeEmitter
from .mmq_bwd_physical import derive_backward_physical_plan
from .mmq_bwd_spec import BackwardKernelSpec, DerivedBackwardState
from .mmq_fwd_lowering_common import ForwardKernelWriterError, ForwardLoweringContext
from .mmq_fwd_lowering_decoded_lds import DecodedWeightLdsLowering
from .mmq_fwd_lowering_q3_full import FullWeightQ3TiledLdsLowering
from .mmq_fwd_lowering_q6 import Q6StructuredLowering
from .mmq_fwd_lowering_signed_i8 import SignedInt8ForwardLowering
from .mmq_fwd_spec import (
    DerivedForwardState,
    ForwardKernelSpec,
    forward_mechanism_contract,
)
from .model import (
    BatchedBackwardProblem,
    BatchedForwardProblem,
    GroupedBackwardProblem,
    ProblemSize,
)
from .schema import require
from .validation import (
    validate_backward_solution,
    validate_batched_backward_solution,
    validate_batched_forward_solution,
    validate_forward_solution,
    validate_grouped_backward_pair_solution,
    validate_grouped_backward_solution,
    validate_grouped_forward_pair_solution,
    validate_grouped_forward_solution,
)


def ordinary_forward_plan(
    problem: ProblemSize,
    quant_type: str,
    spec: ForwardKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_forward_solution(problem, quant_type, spec)
    state = DerivedForwardState.from_problem_spec(problem, quant_type, spec)
    context = ForwardLoweringContext(kernel_name, state)
    mechanism = forward_mechanism_contract(spec.global_memory.weight_staging)
    lowering_types = {
        "StructuredQ6": Q6StructuredLowering,
        "Packed3BitFullWeightTiledLds": FullWeightQ3TiledLdsLowering,
        "DecodedWeightLds": DecodedWeightLdsLowering,
        "SignedInt8": SignedInt8ForwardLowering,
    }
    require(
        mechanism.lowering in lowering_types,
        "failed requirement: mechanism.lowering in lowering_types",
    )
    body = lowering_types[mechanism.lowering](context).body()
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=state.contract.isa,
        wavefront_size=state.contract.wavefront_size,
        code_object_version=5,
        group_segment_size=state.resources.lds_bytes,
        sgpr_work_group=(1, 1, 0),
        vgpr_work_item=int(mechanism.uses_workitem_id),
        flat_workgroup_size=state.num_threads,
        total_vgprs=state.resources.vgprs,
        total_sgprs=state.resources.sgprs,
        abi=DENSE_FWD_ABI,
        description=(
            f"GGTensile {state.contract.quant_type} MMQ forward, fixed "
            f"Q8_1 {state.contract.activation_layout} producer"
        ),
        lowering=LoweringResult(body),
    )


def ordinary_backward_plan(
    problem: ProblemSize,
    quant_type: str,
    spec: BackwardKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_backward_solution(problem, quant_type, spec)
    state = DerivedBackwardState.from_problem_spec(problem, quant_type, spec)
    physical = derive_backward_physical_plan(state)
    emission = BackwardTileComputeEmitter(state, physical).ordinary_emission(
        kernel_name
    )
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=state.spec.geometry.isa,
        wavefront_size=state.spec.geometry.wavefront_size,
        code_object_version=state.contract.code_object_version,
        group_segment_size=physical.resources.lds_bytes,
        sgpr_work_group=(1, 1, 1),
        vgpr_work_item=1,
        flat_workgroup_size=state.spec.geometry.num_threads,
        total_vgprs=physical.resources.vgprs,
        total_sgprs=physical.resources.sgprs,
        abi=DENSE_BWD_ABI,
        description=f"GGTensile {state.contract.quant_type} MMQ backward",
        lowering=emission,
    )


def grouped_forward_plan(
    problem: GroupedForwardProblem,
    spec: GroupedForwardKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_grouped_forward_solution(problem, spec)
    state = DerivedGroupedForwardState.from_problem_spec(problem, spec)
    context = GroupedForwardLoweringContext(kernel_name, problem, state)
    contract = state.contract
    resources = state.physical_plan.resources
    if spec.weight_staging is GroupedWeightStaging.GroupedDecodedWeightLds:
        if problem.quant_data_type == "Q2_K":
            emission = grouped_q2_decoded_lowering(context).emission()
        else:
            emission = grouped_decoded_lowering(context).emission()
    elif spec.weight_staging is GroupedWeightStaging.GroupedIQ2SFullWeightLds:
        emission = GroupedIQ2SFullWeightLdsLowering(context).emission()
    else:
        raise TypeError(f"unsupported grouped weight staging {spec.weight_staging!r}")
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=contract.isa,
        wavefront_size=contract.wavefront_size,
        code_object_version=5,
        group_segment_size=resources.lds_bytes,
        sgpr_work_group=(1, 1, 0),
        vgpr_work_item=1,
        flat_workgroup_size=(
            spec.geometry.work_group[0]
            * spec.geometry.work_group[1]
            * spec.geometry.work_group[2]
        ),
        total_vgprs=resources.vgprs,
        total_sgprs=resources.sgprs,
        abi=GROUPED_FWD_ABI,
        description=(
            f"GGTensile grouped {problem.quant_data_type} MMQ forward, serial GEMM "
            f"ownership, fixed Q8_1 {contract.activation_layout} producer"
        ),
        lowering=emission,
    )


def grouped_backward_plan(
    problem: GroupedBackwardProblem,
    spec: GroupedBackwardKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_grouped_backward_solution(problem, spec)
    state = DerivedGroupedBackwardState.from_problem_spec(problem, spec)
    physical = derive_grouped_backward_physical_plan(state)
    emission = GroupedBackwardKernelLowering(kernel_name, state, physical).emission()
    compute = state.spec.compute
    resources = physical.resources
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=compute.geometry.isa,
        wavefront_size=compute.geometry.wavefront_size,
        code_object_version=state.contract.code_object_version,
        group_segment_size=resources.lds_bytes,
        sgpr_work_group=(1, 1, int(state.spec.ownership.split_factor > 1)),
        vgpr_work_item=1,
        flat_workgroup_size=compute.geometry.num_threads,
        total_vgprs=resources.vgprs,
        total_sgprs=resources.sgprs,
        abi=(
            GROUPED_BWD_ROW_TASK_ABI
            if state.spec.ownership.is_row_tasks
            else GROUPED_BWD_ABI
        ),
        description=f"GGTensile {state.contract.quant_type} grouped MMQ backward",
        lowering=emission,
    )


def grouped_forward_pair_plan(
    problem: GroupedForwardPairProblem,
    spec: GroupedForwardPairKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_grouped_forward_pair_solution(problem, spec)
    state = DerivedGroupedForwardPairState.from_problem_spec(problem, spec)
    context = GroupedForwardPairLoweringContext(kernel_name, problem, state)
    contract = state.contract
    resources = state.physical_plan.resources
    row_tasks = spec.route_ownership is GroupedPairRouteOwnership.DeviceRowTasks
    ownership = (
        f"device {spec.row_task_rows}-row task ownership"
        if row_tasks
        else "serial GEMM ownership"
    )
    if problem.quant_data_type == "IQ2_S":
        emission = GroupedIQ2SPairedK128Lowering(context).emission()
    elif problem.quant_data_type == "IQ2_XXS":
        emission = GroupedIQ2XXSPairedK128Lowering(context).emission()
    elif problem.quant_data_type == "Q3_K":
        emission = GroupedQ3KPairedK128Lowering(context).emission()
    else:
        raise ForwardKernelWriterError(
            f"paired lowering is unavailable for {problem.quant_data_type!r}"
        )
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=contract.isa,
        wavefront_size=contract.wavefront_size,
        code_object_version=5,
        group_segment_size=resources.lds_bytes,
        sgpr_work_group=(1, 1, 0),
        vgpr_work_item=1,
        flat_workgroup_size=(
            spec.geometry.work_group[0]
            * spec.geometry.work_group[1]
            * spec.geometry.work_group[2]
        ),
        total_vgprs=resources.vgprs,
        total_sgprs=resources.sgprs,
        abi=(GROUPED_PAIR_FWD_ROW_TASK_ABI if row_tasks else GROUPED_PAIR_FWD_ABI),
        description=(
            f"GGTensile paired grouped {problem.quant_data_type} MMQ forward, K128 "
            f"interleaved {ownership}, one fixed Q8_1 F32_D4 workspace"
        ),
        lowering=emission,
    )


def grouped_backward_pair_plan(
    problem: GroupedBackwardPairProblem,
    spec: GroupedBackwardPairKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_grouped_backward_pair_solution(problem, spec)
    state = DerivedGroupedBackwardPairState.from_problem_spec(problem, spec)
    physical = derive_grouped_backward_pair_physical_plan(state)
    emission = GroupedBackwardPairKernelLowering(
        kernel_name, state, physical
    ).emission()
    compute = state.kernel_spec.compute
    resources = physical.ordinary.resources
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=compute.geometry.isa,
        wavefront_size=compute.geometry.wavefront_size,
        code_object_version=5,
        group_segment_size=resources.lds_bytes,
        sgpr_work_group=(1, 1, 0),
        vgpr_work_item=1,
        flat_workgroup_size=compute.geometry.num_threads,
        total_vgprs=resources.vgprs,
        total_sgprs=resources.sgprs,
        abi=(
            GROUPED_PAIR_BWD_ROW_TASK_ABI
            if state.kernel_spec.route_ownership.is_row_tasks
            else GROUPED_PAIR_BWD_ABI
        ),
        description=(
            f"GGTensile fused grouped {state.contract.quant_type} "
            "MMQ backward pair, "
            f"M{compute.geometry.macro_tile0}/N{compute.geometry.macro_tile1}/K32"
        ),
        lowering=emission,
    )


def batched_forward_plan(
    problem: BatchedForwardProblem,
    spec: BatchedForwardKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_batched_forward_solution(problem, spec)
    state = DerivedBatchedForwardState.from_problem_spec(problem, spec)
    context = BatchedForwardLoweringContext(kernel_name, state)
    resources = state.physical.resources
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=state.contract.isa,
        wavefront_size=state.contract.wavefront_size,
        code_object_version=5,
        group_segment_size=resources.lds_bytes,
        sgpr_work_group=(1, 1, 1),
        vgpr_work_item=1,
        flat_workgroup_size=state.ordinary.num_threads,
        total_vgprs=resources.vgprs,
        total_sgprs=resources.sgprs,
        abi=BATCHED_FWD_ABI,
        description="GGTensile batched Q8_0 forward, Q8_1 F32_D4 activations",
        lowering=LoweringResult(BatchedQ8ForwardLowering(context).body()),
    )


def batched_backward_plan(
    problem: BatchedBackwardProblem,
    spec: BatchedBackwardKernelSpec,
    kernel_name: str,
) -> KernelEmissionPlan:
    validate_batched_backward_solution(problem, spec)
    state = DerivedBatchedBackwardState.from_problem_spec(problem, spec)
    resources = state.physical.resources
    geometry = state.spec.compute.geometry
    emission = BatchedQ8BackwardLowering(kernel_name, state).emission()
    return KernelEmissionPlan(
        kernel_name=kernel_name,
        isa=geometry.isa,
        wavefront_size=geometry.wavefront_size,
        code_object_version=5,
        group_segment_size=resources.lds_bytes,
        sgpr_work_group=(1, 1, 1),
        vgpr_work_item=1,
        flat_workgroup_size=geometry.num_threads,
        total_vgprs=resources.vgprs,
        total_sgprs=resources.sgprs,
        abi=BATCHED_BWD_ABI,
        description="GGTensile batched Q8_0 backward",
        lowering=emission,
    )
