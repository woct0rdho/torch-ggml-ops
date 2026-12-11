"""Physical ownership for the batched Q8_0 forward experiment."""

from dataclasses import dataclass

from .mmq_fwd_physical import (
    SignedInt8SmallMTiledLdsPhysicalPlan,
    derive_forward_physical_plan,
)
from .mmq_fwd_spec import ForwardKernelSpec
from .physical_resources import PhysicalResourceUsage


@dataclass(frozen=True)
class BatchedQ8ForwardPhysicalPlan:
    """Batched ABI wrapper around the compatible Q8 small-M plan."""

    ordinary: SignedInt8SmallMTiledLdsPhysicalPlan
    resources: PhysicalResourceUsage
    paired_weight_scale_address_vgpr: int | None
    activation_plane_stride_sgpr: int | None
    weight_lane_offset_vgpr: int | None
    weight_payload_lds_address_vgpr: int | None
    weight_scale_lds_address_vgpr: int | None


def batched_q8_forward_physical_plan(
    kernel_spec: ForwardKernelSpec,
    batched_address_hoist: str,
) -> BatchedQ8ForwardPhysicalPlan:
    """Derive batched resources from the ordinary Q8 physical authority."""
    ordinary = derive_forward_physical_plan(kernel_spec)
    assert isinstance(ordinary, SignedInt8SmallMTiledLdsPhysicalPlan)
    if batched_address_hoist == "None":
        paired_scale_address = None
        activation_stride_sgpr = None
        weight_lane_offset = None
        weight_payload_address = None
        weight_scale_address = None
    elif batched_address_hoist in (
        "ReductionLoop",
        "ReductionLoopAndWeightStage",
    ):
        assert kernel_spec.lds.address_hoist == "CompactDepth32WeightRows"
        paired_scale_address = ordinary.registers.register_count
        assert paired_scale_address < ordinary.registers.declared_vgprs
        activation_stride_sgpr = 15
        if batched_address_hoist == "ReductionLoopAndWeightStage":
            weight_lane_offset = paired_scale_address + 1
            weight_payload_address = paired_scale_address + 2
            weight_scale_address = paired_scale_address + 3
            assert weight_scale_address < ordinary.registers.declared_vgprs
        else:
            weight_lane_offset = None
            weight_payload_address = None
            weight_scale_address = None
    else:
        raise AssertionError
    return BatchedQ8ForwardPhysicalPlan(
        ordinary,
        ordinary.resources,
        paired_scale_address,
        activation_stride_sgpr,
        weight_lane_offset,
        weight_payload_address,
        weight_scale_address,
    )
