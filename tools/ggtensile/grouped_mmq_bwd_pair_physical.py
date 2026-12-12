"""Deterministic physical state for paired grouped backward kernels."""

from dataclasses import dataclass, replace

from .codebooks import IQ2_S_GRID_BYTES, IQ2_XXS_PERM_GRID_BYTES
from .grouped_mmq_bwd_pair_spec import DerivedGroupedBackwardPairState
from .grouped_mmq_bwd_physical import (
    GroupedBackwardScalarPlan,
    allocate_grouped_backward_scalars,
)
from .mmq_bwd_physical import BackwardPhysicalPlan, derive_backward_physical_plan


@dataclass(frozen=True)
class GroupedBackwardPairScalarPlan(GroupedBackwardScalarPlan):
    second_grad_output: int = -1
    second_packed_weight: int = -1
    second_grad_output_srd: int = -1


@dataclass(frozen=True)
class GroupedBackwardPairPhysicalPlan:
    ordinary: BackwardPhysicalPlan
    second_projection: BackwardPhysicalPlan | None
    scalar: GroupedBackwardPairScalarPlan


def derive_grouped_backward_pair_physical_plan(
    state: DerivedGroupedBackwardPairState,
) -> GroupedBackwardPairPhysicalPlan:
    policy = state.kernel_spec.projection_policy
    codebook_in_lds = not policy.uses_global_codebook
    ordinary = derive_backward_physical_plan(
        state.ordinary, codebook_in_lds=codebook_in_lds
    )
    row_task = state.kernel_spec.route_ownership.is_row_tasks
    include_codebook = state.contract.quant_type in ("IQ2_S", "IQ2_XXS")
    plan = allocate_grouped_backward_scalars(
        include_codebook=include_codebook,
        paired=True,
        include_lds_buffer_delta=ordinary.registers.lds_buffer_delta is not None,
        row_task=row_task,
    )

    by_name = {item.role.name: item.first_register for item in plan.assignments}

    def first(name: str) -> int:
        return by_name[name]

    def optional(name: str) -> int:
        return by_name.get(name, -1)

    registers = replace(
        ordinary.registers,
        kernarg=first("kernarg"),
        loop_counter=first("loop_counter"),
        block_offset=first("block_offset"),
        input_half=first("input_half"),
        scalar_temporary=first("scalar_temporary"),
        codebook_base=(
            first("codebook_base")
            if include_codebook
            else ordinary.registers.codebook_base
        ),
        lds_buffer_delta=(
            first("lds_buffer_delta")
            if ordinary.registers.lds_buffer_delta is not None
            else None
        ),
        total_sgprs=plan.register_count,
    )
    resources = replace(ordinary.resources, sgprs=plan.register_count)
    ordinary = replace(ordinary, registers=registers, resources=resources)
    scalar = GroupedBackwardPairScalarPlan(
        expert_indices=optional("expert_indices"),
        expert_offsets=optional("expert_offsets"),
        num_experts=first("num_experts"),
        rows=first("rows"),
        bytes_per_expert=first("bytes_per_expert"),
        gemm_index=first("gemm_index"),
        row_begin=first("row_begin"),
        row_end=first("row_end"),
        expert=first("expert"),
        route_rows=first("route_rows"),
        route_output_bytes=first("route_output_bytes"),
        pointer_temporary=first("pointer_temporary"),
        tile_end=first("tile_end"),
        grad_output_srd=first("grad_output_srd"),
        grad_input_srd=first("grad_input_srd"),
        task_count=optional("task_count"),
        task_experts=optional("task_experts"),
        task_row_starts=optional("task_row_starts"),
        task_row_ends=optional("task_row_ends"),
        second_grad_output=first("second_grad_output"),
        second_packed_weight=first("second_packed_weight"),
        second_grad_output_srd=first("second_grad_output_srd"),
    )
    second_projection = None
    if policy.dual_lds:
        decoded_bytes = ordinary.lds.num_bytes
        codebook_offset = 2 * decoded_bytes
        codebook_bytes = {
            "Q3_K": 0,
            "IQ2_S": IQ2_S_GRID_BYTES,
            "IQ2_XXS": IQ2_XXS_PERM_GRID_BYTES,
        }[state.contract.quant_type]
        resources = replace(
            ordinary.resources,
            lds_bytes=(
                codebook_offset + codebook_bytes if codebook_in_lds else codebook_offset
            ),
        )
        first_lds = replace(
            ordinary.lds,
            base_offset=0,
            codebook_offset=codebook_offset,
            codebook_in_lds=codebook_in_lds,
        )
        ordinary = replace(ordinary, lds=first_lds, resources=resources)
        second_projection = replace(
            ordinary,
            lds=replace(first_lds, base_offset=decoded_bytes),
        )
        if policy.direct_second_pointers and not policy.concurrent_reads:
            second_projection = replace(
                second_projection,
                registers=replace(
                    second_projection.registers,
                    kernarg=scalar.second_grad_output,
                ),
            )
        if policy.concurrent_reads:
            rows = ordinary.decoder.rows
            payload_regs = ordinary.decoder.payload_register_count * rows
            quant_shape = (
                state.ordinary.contract.mechanism.quant_register_shape.for_decode(
                    state.kernel_spec.compute.decode
                )
            )
            dm_regs = quant_shape.dm_registers_per_row * rows
            scale_regs = quant_shape.scale_registers_per_row * rows
            second_payload = (ordinary.registers.total_vgprs + 3) // 4 * 4
            second_dm = second_payload + payload_regs
            second_scale = (
                second_dm + quant_shape.scale_alias_offset
                if quant_shape.scale_alias_offset is not None
                else second_dm + dm_regs
            )
            second_total = (
                second_dm
                + dm_regs
                + (0 if quant_shape.scale_alias_offset is not None else scale_regs)
            )
            second_registers = replace(
                second_projection.registers,
                kernarg=(
                    scalar.second_grad_output
                    if policy.direct_second_pointers
                    else second_projection.registers.kernarg
                ),
                global_read_b=second_payload,
                quant_dm=second_dm,
                quant_scale=second_scale,
                total_vgprs=second_total,
            )
            resources = replace(resources, vgprs=second_total)
            ordinary = replace(
                ordinary,
                registers=replace(
                    ordinary.registers,
                    total_vgprs=second_total,
                ),
                resources=resources,
            )
            second_projection = replace(
                second_projection,
                registers=second_registers,
                resources=resources,
            )
    return GroupedBackwardPairPhysicalPlan(ordinary, second_projection, scalar)
