"""The public route serves HIP-only problems with the selected HIP kernel.

The public bundle resolves one kernel per exact problem: GGTensile whenever a
catalog carries the key, the deployed HIP kernel otherwise. These tests pin
that resolution and check the HIP-selected routes against the external oracle.
"""

import hashlib

import pytest
import torch

from tools.mmq_correctness import (
    assert_external_reference,
    external_reference,
    prepare_case,
)
from tools.mmq_deployment_cases import DeploymentCase, grouped_workload
from tools.mmq_deployment_runner import run_implementation
from tools.mmq_deployment_spec import (
    IMPLEMENTATION_GGTENSILE,
    IMPLEMENTATION_HIP,
    _routed_hip_deployments,
    deployments,
    hip_only_keys,
    kernels,
)
from tools.mmq_hip_deployment import select_hip_kernel
from tools.workload_prior import LEARNED_PRIOR_FOR_FAMILY

ITEMS = kernels()
ENTRIES = deployments(ITEMS)
HIP_ENTRIES = tuple(
    entry for entry in ENTRIES if entry.implementation == IMPLEMENTATION_HIP
)
MATRIX_KEYS = sorted({(entry.operation, entry.quant_type) for entry in HIP_ENTRIES})
# Every key of one matrix resolves to the same kernel family, so one
# representative per matrix covers the arithmetic of the whole family.
REPRESENTATIVES = tuple(
    next(
        entry for entry in HIP_ENTRIES if (entry.operation, entry.quant_type) == matrix
    )
    for matrix in MATRIX_KEYS
)
PAIR_OPERATIONS = {"GroupedForwardPair", "GroupedBackwardPair"}
# Operations the public route may serve with a HIP kernel: ordinary dense
# problems, plus the routed families that declare their own row counts in the
# deployment catalog.
HIP_SERVED_OPERATIONS = {
    "OrdinaryForward",
    "OrdinaryBackward",
    "GroupedForward",
    "GroupedForwardPair",
    "GroupedBackward",
    "GroupedBackwardPair",
}


def _case_id(entry) -> str:
    return f"{entry.operation}-{entry.quant_type}-M{entry.m}"


def _case(entry) -> DeploymentCase:
    identity = hashlib.sha256(
        f"{entry.operation}|{entry.quant_type}|{entry.m}|{entry.n}|{entry.k}".encode()
    ).hexdigest()[:16]
    routed = entry.operation not in {"OrdinaryForward", "OrdinaryBackward"}
    workload = (
        grouped_workload(entry.operation, entry.quant_type, entry.n, entry.k)
        if routed
        else "synthetic"
    )
    return DeploymentCase(
        operation=entry.operation,
        identity=identity,
        symbol=ITEMS[entry.kernel_index].symbol,
        quant_type=entry.quant_type,
        rows=entry.m,
        out_features=entry.n,
        in_features=entry.k,
        # A routed case declares its workload family, because the reference and
        # the kernel share the same sampled routes.
        family=workload,
        instance=None,
    )


def test_resolution_prefers_ggtensile_and_falls_back_to_hip() -> None:
    """The resolved table is exactly the GGTensile keys plus the HIP-only keys."""

    ggtensile = [
        entry for entry in ENTRIES if entry.implementation == IMPLEMENTATION_GGTENSILE
    ]
    assert ggtensile
    assert HIP_ENTRIES
    # The two inventories resolve the same key set by construction, so their
    # sizes agree without pinning either one.
    assert len(HIP_ENTRIES) == len(hip_only_keys())
    covered = {
        (entry.operation, entry.quant_type, entry.m, entry.n, entry.k)
        for entry in ggtensile
    }
    assert covered.isdisjoint(
        {
            (entry.operation, entry.quant_type, entry.m, entry.n, entry.k)
            for entry in HIP_ENTRIES
        }
    )
    assert all(entry.operation in HIP_SERVED_OPERATIONS for entry in HIP_ENTRIES)
    assert all(
        entry.operation in {"OrdinaryForward", "OrdinaryBackward"}
        for entry in HIP_ENTRIES
        if not entry.operation.startswith("Grouped")
    )


def test_every_hip_artifact_is_a_selected_kernel() -> None:
    """Each HIP-selected record names the kernel the deployment table selects."""

    routed = {
        (entry.operation, entry.quant_type, entry.m, entry.n, entry.k): entry.symbol
        for entry in _routed_hip_deployments()
    }
    for entry in HIP_ENTRIES:
        key = (entry.operation, entry.quant_type, entry.m, entry.n, entry.k)
        if key in routed:
            assert ITEMS[entry.kernel_index].symbol == routed[key]
            continue
        kernel = select_hip_kernel(*key)
        assert ITEMS[entry.kernel_index].symbol == kernel.symbol
        # A split-contraction record carries its slice count and the reduction
        # kernel. A single-launch record carries neither.
        split = int(getattr(kernel.spec.config, "split_k", 0) or 0)
        assert entry.split_slices == split
        assert bool(entry.reduce_kernel) == bool(split)


@pytest.mark.parametrize("entry", REPRESENTATIVES, ids=_case_id)
def test_hip_selected_public_route_matches_the_external_oracle(entry) -> None:
    case = _case(entry)
    prepared = prepare_case(
        case,
        device=torch.device("cuda"),
        expert_prior=(
            None
            if case.family == "synthetic"
            else LEARNED_PRIOR_FOR_FAMILY[case.family]
        ),
    )
    try:
        expected = external_reference(prepared)
    except ValueError as error:
        # The routed reference is a tuned AITER GMM call, and the synthetic
        # Qwen4 row count has no tuned config for these projections yet.
        if "No tuned gfx1151 AITER GMM config" not in str(error):
            raise
        pytest.skip(f"routed reference is unavailable: {error}")
    actual = run_implementation(case, prepared, "public", hip_root=None)
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            assert_external_reference(
                got, want, f"{case.operation} {case.quant_type} #{index}"
            )
    else:
        assert_external_reference(
            actual, expected, f"{case.operation} {case.quant_type}"
        )
