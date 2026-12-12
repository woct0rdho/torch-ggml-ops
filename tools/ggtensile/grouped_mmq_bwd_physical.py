"""Deterministic route and reusable compute resources for grouped backward."""

from dataclasses import dataclass, replace

from .grouped_mmq_bwd_spec import DerivedGroupedBackwardState
from .kernel_writer_assembly import (
    DeterministicRegisterPlan,
    RegisterLifetime,
    RegisterRole,
)
from .mmq_bwd_physical import (
    BackwardPhysicalPlan,
    derive_backward_physical_plan,
)
from .physical_resources import GFX1151_RESOURCE_CAPACITY, PhysicalResourceUsage


def allocate_grouped_backward_scalars(
    *,
    include_codebook: bool,
    paired: bool = False,
    include_lds_buffer_delta: bool = False,
    row_task: bool = False,
) -> DeterministicRegisterPlan:
    """Allocate the shared grouped-backward scalar register plan with staged lifetimes.

    Stages:
      0: Kernarg loads, exact-shape guards, route/task loads & guards.
      1: Pointer rebasing (expert weights & row-indexed grad pointers).
      2: MUBUF SRD setup, codebook address setup, static coordinates.
      3: Compute K-loop and epilogue.
    """
    prologue = RegisterLifetime(0, 0)
    rebase = RegisterLifetime(0, 1)
    rebase_only = RegisterLifetime(1, 1)
    compute = RegisterLifetime(2, 3)
    full = RegisterLifetime(0, 3)

    # Pack full-lifetime roles contiguously first, then 4-aligned compute SRDs,
    # then remaining compute roles, then prologue/rebase roles so prologue SGPRs
    # reuse the exact SRD + compute slots with zero alignment fragmentation.
    specs: list[tuple[str, int, RegisterLifetime, int]] = [
        ("kernarg", 6, full, 2),
        ("input_half", 1, full, 1),
        ("gemm_index", 1, full, 1),
        ("route_rows", 1, full, 1),
        ("route_output_bytes", 1, full, 1),
        ("tile_end", 1, full, 1),
    ]
    if paired:
        specs.extend(
            [
                ("second_grad_output", 2, full, 2),
                ("second_packed_weight", 2, full, 2),
                ("pointer_temporary", 2, RegisterLifetime(1, 3), 2),
            ]
        )
    specs.extend(
        [
            ("grad_output_srd", 4, compute, 4),
            ("grad_input_srd", 4, compute, 4),
        ]
    )
    if paired:
        specs.append(("second_grad_output_srd", 4, compute, 4))
    specs.extend(
        [
            ("scalar_temporary", 2, compute, 2),
            ("loop_counter", 1, compute, 1),
            ("block_offset", 1, compute, 1),
        ]
    )
    if include_codebook:
        specs.append(("codebook_base", 2, compute, 2))
    if include_lds_buffer_delta:
        specs.append(("lds_buffer_delta", 1, compute, 1))
    if row_task:
        specs.extend(
            [
                ("task_count", 2, prologue, 2),
                ("task_experts", 2, prologue, 2),
                ("task_row_starts", 2, prologue, 2),
                ("task_row_ends", 2, prologue, 2),
            ]
        )
        if paired:
            specs.extend([("num_experts", 1, prologue, 1), ("rows", 1, prologue, 1)])
    else:
        specs.extend(
            [
                ("expert_indices", 2, prologue, 2),
                ("expert_offsets", 2, prologue, 2),
                ("num_experts", 1, prologue, 1),
                ("rows", 1, prologue, 1),
            ]
        )
    specs.extend(
        [
            ("bytes_per_expert", 2, rebase, 2),
            ("expert", 1 if row_task else 2, rebase, 1 if row_task else 2),
            ("row_begin", 1, rebase, 1),
            ("row_end", 1, prologue, 1),
        ]
    )
    if not paired:
        specs.append(("pointer_temporary", 2, rebase_only, 2))

    order = tuple(name for name, _, _, _ in specs)
    roles = {
        name: RegisterRole(
            name,
            width,
            lifetime,
            alignment=alignment,
            minimum_register=5,
        )
        for name, width, lifetime, alignment in specs
    }
    return DeterministicRegisterPlan.allocate(
        roles,
        order,
        max_registers=GFX1151_RESOURCE_CAPACITY.max_sgprs,
    )


@dataclass(frozen=True)
class GroupedBackwardScalarPlan:
    expert_indices: int
    expert_offsets: int
    num_experts: int
    rows: int
    bytes_per_expert: int
    gemm_index: int
    row_begin: int
    row_end: int
    expert: int
    route_rows: int
    route_output_bytes: int
    pointer_temporary: int
    tile_end: int
    grad_output_srd: int
    grad_input_srd: int
    task_count: int = -1
    task_experts: int = -1
    task_row_starts: int = -1
    task_row_ends: int = -1


@dataclass(frozen=True)
class GroupedBackwardPhysicalPlan:
    primary: BackwardPhysicalPlan
    secondary: BackwardPhysicalPlan | None
    route: GroupedBackwardScalarPlan

    @property
    def resources(self) -> PhysicalResourceUsage:
        if self.secondary is None:
            return self.primary.resources
        p = self.primary.resources
        s = self.secondary.resources
        return PhysicalResourceUsage(
            vgprs=max(p.vgprs, s.vgprs),
            sgprs=max(p.sgprs, s.sgprs),
            lds_bytes=max(p.lds_bytes, s.lds_bytes),
        )


def derive_grouped_backward_physical_plan(
    state: DerivedGroupedBackwardState,
) -> GroupedBackwardPhysicalPlan:
    primary = derive_backward_physical_plan(state.primary)
    secondary = (
        derive_backward_physical_plan(state.secondary)
        if state.secondary is not None
        else None
    )
    include_codebook = state.contract.quant_type in ("IQ2_S", "IQ2_XXS")
    include_lds_buffer_delta = primary.registers.lds_buffer_delta is not None or (
        secondary is not None and secondary.registers.lds_buffer_delta is not None
    )
    row_task = state.spec.ownership.is_row_tasks
    scalar = allocate_grouped_backward_scalars(
        include_codebook=include_codebook,
        paired=False,
        include_lds_buffer_delta=include_lds_buffer_delta,
        row_task=row_task,
    )

    by_name = {item.role.name: item.first_register for item in scalar.assignments}

    def first(name: str) -> int:
        return by_name[name]

    def optional(name: str) -> int:
        return by_name.get(name, -1)

    def grouped_compute(ordinary: BackwardPhysicalPlan) -> BackwardPhysicalPlan:
        ordinary_registers = ordinary.registers
        registers = replace(
            ordinary_registers,
            kernarg=first("kernarg"),
            loop_counter=first("loop_counter"),
            block_offset=first("block_offset"),
            input_half=first("input_half"),
            scalar_temporary=first("scalar_temporary"),
            codebook_base=(
                first("codebook_base")
                if include_codebook
                else ordinary_registers.codebook_base
            ),
            lds_buffer_delta=(
                first("lds_buffer_delta")
                if ordinary_registers.lds_buffer_delta is not None
                else None
            ),
            total_sgprs=scalar.register_count,
        )
        resources = replace(ordinary.resources, sgprs=scalar.register_count)
        return replace(ordinary, registers=registers, resources=resources)

    primary = grouped_compute(primary)
    secondary = grouped_compute(secondary) if secondary is not None else None
    route = GroupedBackwardScalarPlan(
        expert_indices=optional("expert_indices"),
        expert_offsets=optional("expert_offsets"),
        num_experts=optional("num_experts"),
        rows=optional("rows"),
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
    )
    return GroupedBackwardPhysicalPlan(
        primary=primary,
        secondary=secondary,
        route=route,
    )
