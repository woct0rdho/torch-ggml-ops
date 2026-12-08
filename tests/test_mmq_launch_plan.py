"""The launch plan a case carries is the record the deployment bundle emits.

A case is launched through its plan, and the same plan is what the public table
resolves to, so the two must agree field for field: the code object, the grid,
the block, the shared-memory request, the ownership and the row-task geometry.
The test compares the plan against `deployments()`, which is the function the
generated header is written from, so a change on either side surfaces here
rather than as a mis-launch.
"""

import importlib

import pytest

from tools.mmq_deployment_cases import public_deployment_cases
from tools.mmq_deployment_spec import deployments, kernels
from tools.mmq_hip_deployment import control_inventory
from tools.mmq_launch_plan import GridY, Ownership, hip_plan

ENTRIES = {
    (entry.operation, entry.quant_type, entry.m, entry.n, entry.k): entry
    for entry in deployments(kernels())
}
HIP_CASES = tuple(case for case in public_deployment_cases() if case.plan is not None)
GT_CASES = tuple(case for case in public_deployment_cases() if case.plan is None)
OWNERSHIP = {
    "Serial": Ownership.SERIAL,
    "DeviceRowTasks": Ownership.DEVICE_ROW_TASKS,
}


def case_id(case) -> str:
    return f"{case.operation}-{case.quant_type}-M{case.rows}-N{case.out_features}-K{case.in_features}"


def test_every_served_implementation_carries_what_its_launch_needs() -> None:
    """A case is launched by its plan or by its instance, never by neither."""

    assert HIP_CASES and GT_CASES
    assert all(case.implementation == "hip" for case in HIP_CASES)
    assert all(case.implementation == "ggtensile" for case in GT_CASES)
    assert all(case.instance is not None for case in GT_CASES)


@pytest.mark.parametrize("case", HIP_CASES, ids=case_id)
def test_hip_case_plan_matches_the_deployment_record(case) -> None:
    entry = ENTRIES[
        (
            case.operation,
            case.quant_type,
            case.rows,
            case.out_features,
            case.in_features,
        )
    ]
    plan = case.plan
    assert plan is not None
    assert plan.symbol == case.symbol
    assert plan.block == entry.work_group
    assert plan.dynamic_shared_bytes == entry.dynamic_shared_bytes
    assert plan.split_slices == entry.split_slices
    assert plan.row_task_rows == entry.row_task_rows
    assert plan.ownership is OWNERSHIP[entry.ownership]
    if plan.grid_y_source is GridY.STATIC:
        assert (plan.grid_x, plan.grid_y, plan.grid_z) == entry.grid
    else:
        # A routed record leaves the middle extent to the call, because it is
        # the route bank's width or the task bank's capacity.
        assert (plan.grid_x, plan.grid_z) == (entry.grid[0], entry.grid[2])
        assert entry.grid[1] == 0


@pytest.mark.parametrize("case", GT_CASES, ids=case_id)
def test_a_ggtensile_case_still_plans_a_hip_launch(case) -> None:
    """Asking for the HIP implementation on a GGTensile key resolves a HIP body.

    The plan names the body HIP serves the key with, which is not the symbol the
    public table carries - that one is the GGTensile artifact.
    """

    plan = hip_plan(
        case.operation,
        case.quant_type,
        case.rows,
        case.out_features,
        case.in_features,
        route_entries=256,
    )
    config = control_inventory()[plan.symbol].config
    assert plan.operation == case.operation
    # A fixed-group body carries its quantization in its name rather than in its
    # config, so the type is compared only where the config declares one.
    declared = getattr(config, "quant_type", None)
    if declared is not None:
        assert declared.name == case.quant_type


@pytest.mark.parametrize(
    "operation,state_type",
    (
        ("FixedGroupedForward", "DerivedFixedForwardState"),
        ("FixedGroupedBackward", "DerivedFixedBackwardState"),
    ),
)
def test_fixed_group_plan_matches_the_kernel_specification(
    operation: str, state_type: str
) -> None:
    """The fixed-group plan is derived on the HIP side, so cross-check it.

    The installed launchers used to take their grid from the GGTensile kernel
    specification. The plan derives the same grid from the catalog control, and
    this compares the two derivations for every deployed token count.
    """

    module = importlib.import_module(
        "tools.ggtensile.fixed_grouped_mmq_fwd_spec"
        if operation == "FixedGroupedForward"
        else "tools.ggtensile.fixed_grouped_mmq_bwd_spec"
    )
    state_of = getattr(module, state_type)
    for case in GT_CASES:
        if case.operation != operation:
            continue
        instance = case.instance
        assert instance is not None
        state = state_of.from_problem_spec(instance.problem, instance.kernel_spec)
        block = (
            state.ordinary.kernel_spec.geometry.work_group
            if operation == "FixedGroupedForward"
            else state.spec.compute.geometry.work_group
        )
        plan = hip_plan(
            case.operation,
            case.quant_type,
            case.rows,
            case.out_features,
            case.in_features,
            route_entries=256,
        )
        assert (plan.grid_x, plan.grid_y, plan.grid_z) == state.grid
        assert plan.block == block
        assert plan.dynamic_shared_bytes == (
            28_928 if operation == "FixedGroupedForward" else 0
        )
