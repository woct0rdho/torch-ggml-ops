"""Physical ownership for batched Q8_0 backward."""

from dataclasses import dataclass, replace

from .mmq_bwd_physical import BackwardPhysicalPlan
from .physical_resources import PhysicalResourceUsage


@dataclass(frozen=True)
class BatchedBackwardScalarPlan:
    group_byte_offset: int


@dataclass(frozen=True)
class BatchedBackwardPhysicalPlan:
    ordinary: BackwardPhysicalPlan
    resources: PhysicalResourceUsage
    scalar: BatchedBackwardScalarPlan


def derive_batched_backward_physical_plan(
    ordinary: BackwardPhysicalPlan,
) -> BatchedBackwardPhysicalPlan:
    group_byte_offset = ordinary.registers.total_sgprs
    total_sgprs = group_byte_offset + 1
    assert total_sgprs <= 64
    registers = replace(ordinary.registers, total_sgprs=total_sgprs)
    resources = replace(ordinary.resources, sgprs=total_sgprs)
    batched_ordinary = replace(ordinary, registers=registers, resources=resources)
    return BatchedBackwardPhysicalPlan(
        ordinary=batched_ordinary,
        resources=resources,
        scalar=BatchedBackwardScalarPlan(group_byte_offset),
    )
