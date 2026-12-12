"""Declarative family registry for passive GGTensile kernel instances."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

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
    KernelAbi,
)

from .batched_mmq_bwd_spec import BatchedBackwardKernelSpec
from .batched_mmq_fwd_spec import BatchedForwardKernelSpec
from .emission import (
    batched_backward_plan,
    batched_forward_plan,
    grouped_backward_pair_plan,
    grouped_backward_plan,
    grouped_forward_pair_plan,
    grouped_forward_plan,
    ordinary_backward_plan,
    ordinary_forward_plan,
)
from .grouped_mmq_bwd_pair_model import GroupedBackwardPairProblem
from .grouped_mmq_bwd_pair_spec import (
    GroupedBackwardPairContract,
    GroupedBackwardPairKernelSpec,
)
from .grouped_mmq_bwd_spec import GroupedBackwardKernelSpec
from .grouped_mmq_fwd_model import GroupedForwardProblem
from .grouped_mmq_fwd_pair_model import (
    GroupedForwardPairProblem,
    GroupedPairRouteOwnership,
)
from .grouped_mmq_fwd_pair_spec import (
    GroupedForwardPairContract,
    GroupedForwardPairKernelSpec,
)
from .grouped_mmq_fwd_spec import (
    GroupedForwardKernelSpec,
    GroupedForwardProblemContract,
)
from .identity import (
    KernelFamily,
    KernelTarget,
    exact_key_hash,
    problem_type_mapping,
    quant_type_from_problem_type,
)
from .kernel_writer_assembly import KernelEmissionPlan
from .launch import (
    KernelAbiName,
    LaunchMetadata,
    batched_backward_launch,
    batched_forward_launch,
    grouped_backward_launch,
    grouped_backward_pair_launch,
    grouped_forward_launch,
    grouped_forward_pair_launch,
    ordinary_backward_launch,
    ordinary_forward_launch,
)
from .mmq_bwd_spec import BackwardKernelSpec
from .mmq_fwd_spec import ForwardKernelSpec
from .model import (
    BatchedBackwardProblem,
    BatchedForwardProblem,
    GroupedBackwardProblem,
    KernelInstance,
    ProblemSize,
    ProblemType,
)
from .schema import SchemaError, enum_value, integer, strict_mapping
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


@dataclass(frozen=True)
class FamilyDescriptor:
    family: KernelFamily
    identity_prefix: str
    name_prefix: str
    row_tag: str
    problem_type: type
    spec_type: type
    parse_problem: Callable[[object, str], Any]
    parse_spec: Callable[[object, Any, str], Any]
    problem_to_mapping: Callable[[Any], dict[str, object]]
    spec_to_mapping: Callable[[Any, Any, str], dict[str, object]]
    problem_size: Callable[[Any], ProblemSize]
    abi: Callable[[KernelInstance], tuple[KernelAbiName, KernelAbi]]
    validate: Callable[[KernelInstance], None]
    launch: Callable[[KernelInstance, KernelAbiName], LaunchMetadata]
    emission_plan: Callable[[KernelInstance, str], KernelEmissionPlan]


def _parse_grouped_problem(
    cls: type, name: str, raw_value: object, quant_type: str
) -> Any:
    raw = strict_mapping(
        raw_value,
        name,
        frozenset({"M", "N", "K", "PhysicalExpertCount", "MaxRouteEntries"}),
    )
    return cls(
        quant_type,
        integer(raw, "M"),
        integer(raw, "N"),
        integer(raw, "K"),
        integer(raw, "PhysicalExpertCount"),
        integer(raw, "MaxRouteEntries"),
    )


def _parse_grouped_pair_problem(
    cls: type, name: str, raw_value: object, quant_type: str
) -> Any:
    raw = strict_mapping(
        raw_value,
        name,
        frozenset(
            {
                "M",
                "N",
                "K",
                "PhysicalExpertCount",
                "MaxRouteEntries",
                "ProjectionCount",
            }
        ),
    )
    return cls(
        quant_type,
        integer(raw, "M"),
        integer(raw, "N"),
        integer(raw, "K"),
        integer(raw, "PhysicalExpertCount"),
        integer(raw, "MaxRouteEntries"),
        integer(raw, "ProjectionCount"),
    )


def _parse_batched_problem(
    cls: type, name: str, raw_value: object, quant_type: str
) -> Any:
    raw = strict_mapping(
        raw_value,
        name,
        frozenset({"M", "N", "K", "GroupCount"}),
    )
    return cls(
        quant_type,
        integer(raw, "M"),
        integer(raw, "N"),
        integer(raw, "K"),
        integer(raw, "GroupCount"),
    )


def _grouped_problem_mapping(problem: Any) -> dict[str, object]:
    return {
        "M": problem.aggregate_rows,
        "N": problem.out_features,
        "K": problem.in_features,
        "PhysicalExpertCount": problem.physical_experts,
        "MaxRouteEntries": problem.max_route_entries,
    }


def _grouped_pair_problem_mapping(problem: Any) -> dict[str, object]:
    return {
        **_grouped_problem_mapping(problem),
        "ProjectionCount": problem.projection_count,
    }


def _batched_problem_mapping(problem: Any) -> dict[str, object]:
    return {
        "M": problem.tokens,
        "N": problem.out_features,
        "K": problem.in_features,
        "GroupCount": problem.groups,
    }


def _fixed_abi(
    name: KernelAbiName, abi: KernelAbi
) -> Callable[[KernelInstance], tuple[KernelAbiName, KernelAbi]]:
    return lambda _instance: (name, abi)


def _grouped_bwd_abi(instance: KernelInstance) -> tuple[KernelAbiName, KernelAbi]:
    spec = instance.kernel_spec
    if isinstance(spec, GroupedBackwardKernelSpec) and spec.ownership.is_row_tasks:
        return (KernelAbiName.GroupedBackwardRowTask, GROUPED_BWD_ROW_TASK_ABI)
    return (KernelAbiName.GroupedBackward, GROUPED_BWD_ABI)


def _grouped_fwd_pair_abi(instance: KernelInstance) -> tuple[KernelAbiName, KernelAbi]:
    spec = instance.kernel_spec
    if (
        isinstance(spec, GroupedForwardPairKernelSpec)
        and spec.route_ownership is GroupedPairRouteOwnership.DeviceRowTasks
    ):
        return (KernelAbiName.GroupedForwardPairRowTask, GROUPED_PAIR_FWD_ROW_TASK_ABI)
    return (KernelAbiName.GroupedForwardPair, GROUPED_PAIR_FWD_ABI)


def _grouped_bwd_pair_abi(instance: KernelInstance) -> tuple[KernelAbiName, KernelAbi]:
    spec = instance.kernel_spec
    if (
        isinstance(spec, GroupedBackwardPairKernelSpec)
        and spec.route_ownership.is_row_tasks
    ):
        return (KernelAbiName.GroupedBackwardPairRowTask, GROUPED_PAIR_BWD_ROW_TASK_ABI)
    return (KernelAbiName.GroupedBackwardPair, GROUPED_PAIR_BWD_ABI)


def _typed(instance: KernelInstance, p_type: type, s_type: type) -> tuple[Any, Any]:
    if not isinstance(instance.problem, p_type) or not isinstance(
        instance.kernel_spec, s_type
    ):
        raise TypeError(
            f"{instance.family.value} expects ({p_type.__name__}, {s_type.__name__})"
        )
    return instance.problem, instance.kernel_spec


_DESCRIPTORS: dict[KernelFamily, FamilyDescriptor] = {
    KernelFamily.OrdinaryForward: FamilyDescriptor(
        family=KernelFamily.OrdinaryForward,
        identity_prefix="ggsol",
        name_prefix="mmq_fwd",
        row_tag="m",
        problem_type=ProblemSize,
        spec_type=ForwardKernelSpec,
        parse_problem=lambda raw, _q: ProblemSize.from_mapping(raw),
        parse_spec=lambda raw, _p, _q: ForwardKernelSpec.from_mapping(raw),
        problem_to_mapping=lambda p: dict(p.to_mapping()),
        spec_to_mapping=lambda s, _p, _q: s.to_mapping(),
        problem_size=lambda p: p,
        abi=_fixed_abi(KernelAbiName.OrdinaryForward, DENSE_FWD_ABI),
        validate=lambda inst: validate_forward_solution(
            _typed(inst, ProblemSize, ForwardKernelSpec)[0],
            inst.problem_type.quant_data_type,
            _typed(inst, ProblemSize, ForwardKernelSpec)[1],
        ),
        launch=lambda inst, abi: ordinary_forward_launch(
            _typed(inst, ProblemSize, ForwardKernelSpec)[0],
            inst.problem_type.quant_data_type,
            _typed(inst, ProblemSize, ForwardKernelSpec)[1],
            abi,
        ),
        emission_plan=lambda inst, name: ordinary_forward_plan(
            _typed(inst, ProblemSize, ForwardKernelSpec)[0],
            inst.problem_type.quant_data_type,
            _typed(inst, ProblemSize, ForwardKernelSpec)[1],
            name,
        ),
    ),
    KernelFamily.OrdinaryBackward: FamilyDescriptor(
        family=KernelFamily.OrdinaryBackward,
        identity_prefix="ggsol",
        name_prefix="mmq_bwd",
        row_tag="m",
        problem_type=ProblemSize,
        spec_type=BackwardKernelSpec,
        parse_problem=lambda raw, _q: ProblemSize.from_mapping(raw),
        parse_spec=lambda raw, _p, q: BackwardKernelSpec.from_mapping(raw, q),
        problem_to_mapping=lambda p: dict(p.to_mapping()),
        spec_to_mapping=lambda s, _p, q: s.to_mapping(q),
        problem_size=lambda p: p,
        abi=_fixed_abi(KernelAbiName.OrdinaryBackward, DENSE_BWD_ABI),
        validate=lambda inst: validate_backward_solution(
            _typed(inst, ProblemSize, BackwardKernelSpec)[0],
            inst.problem_type.quant_data_type,
            _typed(inst, ProblemSize, BackwardKernelSpec)[1],
        ),
        launch=lambda inst, abi: ordinary_backward_launch(
            _typed(inst, ProblemSize, BackwardKernelSpec)[0],
            inst.problem_type.quant_data_type,
            _typed(inst, ProblemSize, BackwardKernelSpec)[1],
            abi,
        ),
        emission_plan=lambda inst, name: ordinary_backward_plan(
            _typed(inst, ProblemSize, BackwardKernelSpec)[0],
            inst.problem_type.quant_data_type,
            _typed(inst, ProblemSize, BackwardKernelSpec)[1],
            name,
        ),
    ),
    KernelFamily.GroupedForward: FamilyDescriptor(
        family=KernelFamily.GroupedForward,
        identity_prefix="ggsol",
        name_prefix="grouped_mmq_fwd",
        row_tag="r",
        problem_type=GroupedForwardProblem,
        spec_type=GroupedForwardKernelSpec,
        parse_problem=lambda raw, q: _parse_grouped_problem(
            GroupedForwardProblem, "GroupedForwardProblem", raw, q
        ),
        parse_spec=lambda raw, p, _q: GroupedForwardKernelSpec.from_mapping(
            raw, GroupedForwardProblemContract.for_problem(p)
        ),
        problem_to_mapping=_grouped_problem_mapping,
        spec_to_mapping=lambda s, _p, _q: s.to_mapping(),
        problem_size=lambda p: ProblemSize(
            p.aggregate_rows, p.out_features, p.in_features
        ),
        abi=_fixed_abi(KernelAbiName.GroupedForward, GROUPED_FWD_ABI),
        validate=lambda inst: validate_grouped_forward_solution(
            *_typed(inst, GroupedForwardProblem, GroupedForwardKernelSpec)
        ),
        launch=lambda inst, abi: grouped_forward_launch(
            *_typed(inst, GroupedForwardProblem, GroupedForwardKernelSpec), abi
        ),
        emission_plan=lambda inst, name: grouped_forward_plan(
            *_typed(inst, GroupedForwardProblem, GroupedForwardKernelSpec), name
        ),
    ),
    KernelFamily.GroupedBackward: FamilyDescriptor(
        family=KernelFamily.GroupedBackward,
        identity_prefix="ggsol",
        name_prefix="grouped_mmq_bwd",
        row_tag="r",
        problem_type=GroupedBackwardProblem,
        spec_type=GroupedBackwardKernelSpec,
        parse_problem=lambda raw, q: _parse_grouped_problem(
            GroupedBackwardProblem, "GroupedBackwardProblem", raw, q
        ),
        parse_spec=lambda raw, _p, q: GroupedBackwardKernelSpec.from_mapping(raw, q),
        problem_to_mapping=_grouped_problem_mapping,
        spec_to_mapping=lambda s, _p, q: s.to_mapping(q),
        problem_size=lambda p: p.problem_size,
        abi=_grouped_bwd_abi,
        validate=lambda inst: validate_grouped_backward_solution(
            *_typed(inst, GroupedBackwardProblem, GroupedBackwardKernelSpec)
        ),
        launch=lambda inst, abi: grouped_backward_launch(
            *_typed(inst, GroupedBackwardProblem, GroupedBackwardKernelSpec), abi
        ),
        emission_plan=lambda inst, name: grouped_backward_plan(
            *_typed(inst, GroupedBackwardProblem, GroupedBackwardKernelSpec), name
        ),
    ),
    KernelFamily.GroupedForwardPair: FamilyDescriptor(
        family=KernelFamily.GroupedForwardPair,
        identity_prefix="ggpair",
        name_prefix="grouped_mmq_fwd_pair",
        row_tag="r",
        problem_type=GroupedForwardPairProblem,
        spec_type=GroupedForwardPairKernelSpec,
        parse_problem=lambda raw, q: _parse_grouped_pair_problem(
            GroupedForwardPairProblem, "GroupedForwardPairProblem", raw, q
        ),
        parse_spec=lambda raw, p, _q: GroupedForwardPairKernelSpec.from_mapping(
            raw, GroupedForwardPairContract.for_problem(p)
        ),
        problem_to_mapping=_grouped_pair_problem_mapping,
        spec_to_mapping=lambda s, _p, _q: s.to_mapping(),
        problem_size=lambda p: ProblemSize(
            p.aggregate_rows, p.out_features, p.in_features
        ),
        abi=_grouped_fwd_pair_abi,
        validate=lambda inst: validate_grouped_forward_pair_solution(
            *_typed(inst, GroupedForwardPairProblem, GroupedForwardPairKernelSpec)
        ),
        launch=lambda inst, abi: grouped_forward_pair_launch(
            *_typed(inst, GroupedForwardPairProblem, GroupedForwardPairKernelSpec),
            abi,
        ),
        emission_plan=lambda inst, name: grouped_forward_pair_plan(
            *_typed(inst, GroupedForwardPairProblem, GroupedForwardPairKernelSpec),
            name,
        ),
    ),
    KernelFamily.GroupedBackwardPair: FamilyDescriptor(
        family=KernelFamily.GroupedBackwardPair,
        identity_prefix="ggbpair",
        name_prefix="grouped_mmq_bwd_pair",
        row_tag="r",
        problem_type=GroupedBackwardPairProblem,
        spec_type=GroupedBackwardPairKernelSpec,
        parse_problem=lambda raw, q: _parse_grouped_pair_problem(
            GroupedBackwardPairProblem, "GroupedBackwardPairProblem", raw, q
        ),
        parse_spec=lambda raw, p, _q: GroupedBackwardPairKernelSpec.from_mapping(
            raw, GroupedBackwardPairContract.for_problem(p)
        ),
        problem_to_mapping=_grouped_pair_problem_mapping,
        spec_to_mapping=lambda s, p, _q: s.to_mapping(
            GroupedBackwardPairContract.for_problem(p)
        ),
        problem_size=lambda p: ProblemSize(
            p.aggregate_rows, p.out_features, p.in_features
        ),
        abi=_grouped_bwd_pair_abi,
        validate=lambda inst: validate_grouped_backward_pair_solution(
            *_typed(inst, GroupedBackwardPairProblem, GroupedBackwardPairKernelSpec)
        ),
        launch=lambda inst, abi: grouped_backward_pair_launch(
            *_typed(inst, GroupedBackwardPairProblem, GroupedBackwardPairKernelSpec),
            abi,
        ),
        emission_plan=lambda inst, name: grouped_backward_pair_plan(
            *_typed(inst, GroupedBackwardPairProblem, GroupedBackwardPairKernelSpec),
            name,
        ),
    ),
    KernelFamily.BatchedForward: FamilyDescriptor(
        family=KernelFamily.BatchedForward,
        identity_prefix="ggsol",
        name_prefix="batched_mmq_fwd",
        row_tag="t",
        problem_type=BatchedForwardProblem,
        spec_type=BatchedForwardKernelSpec,
        parse_problem=lambda raw, q: _parse_batched_problem(
            BatchedForwardProblem, "BatchedForwardProblem", raw, q
        ),
        parse_spec=lambda raw, _p, _q: BatchedForwardKernelSpec.from_mapping(raw),
        problem_to_mapping=_batched_problem_mapping,
        spec_to_mapping=lambda s, _p, _q: s.to_mapping(),
        problem_size=lambda p: ProblemSize(p.tokens, p.out_features, p.in_features),
        abi=_fixed_abi(KernelAbiName.BatchedForward, BATCHED_FWD_ABI),
        validate=lambda inst: validate_batched_forward_solution(
            *_typed(inst, BatchedForwardProblem, BatchedForwardKernelSpec)
        ),
        launch=lambda inst, abi: batched_forward_launch(
            *_typed(inst, BatchedForwardProblem, BatchedForwardKernelSpec), abi
        ),
        emission_plan=lambda inst, name: batched_forward_plan(
            *_typed(inst, BatchedForwardProblem, BatchedForwardKernelSpec), name
        ),
    ),
    KernelFamily.BatchedBackward: FamilyDescriptor(
        family=KernelFamily.BatchedBackward,
        identity_prefix="ggsol",
        name_prefix="batched_mmq_bwd",
        row_tag="t",
        problem_type=BatchedBackwardProblem,
        spec_type=BatchedBackwardKernelSpec,
        parse_problem=lambda raw, q: _parse_batched_problem(
            BatchedBackwardProblem, "BatchedBackwardProblem", raw, q
        ),
        parse_spec=lambda raw, _p, _q: BatchedBackwardKernelSpec.from_mapping(raw),
        problem_to_mapping=_batched_problem_mapping,
        spec_to_mapping=lambda s, _p, _q: s.to_mapping(),
        problem_size=lambda p: ProblemSize(p.tokens, p.out_features, p.in_features),
        abi=_fixed_abi(KernelAbiName.BatchedBackward, BATCHED_BWD_ABI),
        validate=lambda inst: validate_batched_backward_solution(
            *_typed(inst, BatchedBackwardProblem, BatchedBackwardKernelSpec)
        ),
        launch=lambda inst, abi: batched_backward_launch(
            *_typed(inst, BatchedBackwardProblem, BatchedBackwardKernelSpec), abi
        ),
        emission_plan=lambda inst, name: batched_backward_plan(
            *_typed(inst, BatchedBackwardProblem, BatchedBackwardKernelSpec), name
        ),
    ),
}


def descriptor_for(family: KernelFamily) -> FamilyDescriptor:
    descriptor = _DESCRIPTORS.get(family)
    if descriptor is None:
        raise TypeError(f"unsupported kernel family {family!r}")
    return descriptor


def problem_type_for_family(family: KernelFamily, quant_type: str) -> ProblemType:
    return ProblemType.for_family(family, quant_type)


def parse_instance(value: object) -> KernelInstance:
    if not isinstance(value, Mapping):
        raise SchemaError("kernel instance must be a mapping")
    family = enum_value(value, "KernelFamily", KernelFamily)
    item = strict_mapping(
        value,
        f"{family.value} kernel instance",
        frozenset({"KernelFamily", "Target", "ProblemType", "Problem", "KernelSpec"}),
    )
    target = KernelTarget.from_mapping(item["Target"])
    quant_type = quant_type_from_problem_type(item["ProblemType"], family)
    descriptor = descriptor_for(family)
    problem = descriptor.parse_problem(item["Problem"], quant_type)
    spec = descriptor.parse_spec(item["KernelSpec"], problem, quant_type)
    instance = KernelInstance(
        family,
        target,
        problem_type_for_family(family, quant_type),
        problem,
        spec,
    )
    descriptor.validate(instance)
    return instance


def family_for_instance(instance: KernelInstance) -> KernelFamily:
    return instance.family


def mapping_for_instance(instance: KernelInstance) -> dict[str, object]:
    descriptor = descriptor_for(instance.family)
    problem, spec = _typed(instance, descriptor.problem_type, descriptor.spec_type)
    quant_type = instance.problem_type.quant_data_type
    return {
        "KernelFamily": instance.family.value,
        "Target": instance.target.to_mapping(),
        "ProblemType": problem_type_mapping(instance.family, quant_type),
        "Problem": descriptor.problem_to_mapping(problem),
        "KernelSpec": descriptor.spec_to_mapping(spec, problem, quant_type),
    }


def instance_hash(instance: KernelInstance) -> str:
    descriptor = descriptor_for(instance.family)
    return exact_key_hash(
        mapping_for_instance(instance), prefix=descriptor.identity_prefix
    )


def problem_size_for_instance(instance: KernelInstance) -> ProblemSize:
    descriptor = descriptor_for(instance.family)
    problem, _ = _typed(instance, descriptor.problem_type, descriptor.spec_type)
    return descriptor.problem_size(problem)


def instance_name(instance: KernelInstance) -> str:
    descriptor = descriptor_for(instance.family)
    quant = instance.problem_type.quant_data_type.lower()
    suffix = instance_hash(instance).split("_", 1)[1]
    size = problem_size_for_instance(instance)
    return (
        f"{descriptor.name_prefix}_{quant}_"
        f"{descriptor.row_tag}{size.m}_n{size.n}_k{size.k}_{suffix}"
    )


def abi_for_instance(instance: KernelInstance) -> tuple[KernelAbiName, KernelAbi]:
    return descriptor_for(instance.family).abi(instance)


def launch_for_instance(instance: KernelInstance) -> LaunchMetadata:
    descriptor = descriptor_for(instance.family)
    abi_name, _ = descriptor.abi(instance)
    return descriptor.launch(instance, abi_name)


def emission_plan_for_instance(instance: KernelInstance) -> KernelEmissionPlan:
    return descriptor_for(instance.family).emission_plan(
        instance, instance_name(instance)
    )
