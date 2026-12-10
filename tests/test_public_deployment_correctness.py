"""External-oracle numerical coverage for every selected public route."""

import gc
from collections.abc import Iterator

import pytest
import torch

from tools.mmq_correctness import (
    PreparedCase,
    assert_external_reference,
    external_reference,
    prepare_case,
)
from tools.mmq_deployment_cases import (
    DeploymentCase,
    mmq_cases,
    operation_counts,
)
from tools.mmq_deployment_runner import run_implementation
from tools.mmq_hip_paths import kernel_root

CASES = mmq_cases()
CASE_IDS = tuple(
    f"{case.operation}-{case.identity}-{case.quant_type}-M{case.rows}" for case in CASES
)
# This module checks kernel correctness only, for the cases an MMQ artifact
# serves: the registered operator resolves the deployment table to the selected
# artifact or kernel, and its result is compared with the external oracle. The
# prepacked family's rows are checked by `test_mmb_kernels.py`, which reads the
# same oracle over every deployed prepacked row. Determinism, operand dependence, autograd
# and validation are public-API contracts and live in `test_public_api.py`.
_REFERENCE = torch.Tensor | tuple[torch.Tensor, ...]
_CASE_STATE: dict[tuple[str, str], tuple[PreparedCase, _REFERENCE]] = {}
# A key two families ask is exercised under each of them: the law shapes the
# synthetic route bank, so both are real workloads of the same kernel.
CASE_FAMILIES = tuple((case, family) for case in CASES for family in case.families)
CASE_FAMILY_IDS = tuple(f"{case.identity}-{family}" for case, family in CASE_FAMILIES)


@pytest.fixture(scope="module", autouse=True)
def release_deployment_cuda_memory() -> Iterator[None]:
    yield
    _CASE_STATE.clear()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _case_state(case: DeploymentCase, family: str) -> tuple[PreparedCase, _REFERENCE]:
    """Prepare one case and its external reference, shared by every route.

    The route items are collected case-major, so only the case in flight is
    kept. The previous case is released when the next one is prepared.
    """

    key = (case.identity, family)
    state = _CASE_STATE.get(key)
    if state is None:
        _CASE_STATE.clear()
        torch.cuda.empty_cache()
        prepared = prepare_case(case, device=torch.device("cuda"), family=family)
        state = (prepared, external_reference(prepared))
        _CASE_STATE[key] = state
    return state


def _assert_reference(actual, expected, label: str) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for index, (item, reference) in enumerate(zip(actual, expected, strict=True)):
            assert_external_reference(item, reference, f"{label}[{index}]")
    else:
        assert not isinstance(actual, tuple)
        assert_external_reference(actual, expected, label)


def _run(case: DeploymentCase, implementation: str, prepared: PreparedCase):
    return run_implementation(
        case,
        prepared,
        implementation,
        hip_root=kernel_root(),
    )


def test_public_inventory_has_the_complete_numerical_matrix() -> None:
    counts = operation_counts()
    assert CASES
    # Every catalogued operation family is represented, and the counts describe
    # the same inventory.
    assert set(counts) == {
        "FixedGroupedBackward",
        "FixedGroupedForward",
        "GroupedBackward",
        "GroupedBackwardPair",
        "GroupedForward",
        "GroupedForwardPair",
        "OrdinaryBackward",
        "OrdinaryForward",
    }
    assert all(count > 0 for count in counts.values())
    # Every deployed key resolves to exactly one case, and every case names the
    # implementation the public launch selects for it.
    assert {case.implementation for case in CASES} <= {"ggtensile", "hip"}
    assert all(case.symbol for case in CASES)


# The standalone HIP bodies are reached through the shared launch plan, which is
# not the registered operator's path: `bench/` and `mmq_deployment_runner` build
# a `Launcher` and call `prepare_route(...).call(outputs)` instead. One key per
# routed operation keeps the coverage without repeating the whole matrix.
_ROUTED_HIP_CASES = tuple(
    (case, case.families[0])
    for case in CASES
    if case.operation
    in {
        "GroupedForward",
        "GroupedBackward",
        "GroupedForwardPair",
        "GroupedBackwardPair",
    }
    and case.quant_type == "IQ2_S"
    and case.rows == 16384
)


@pytest.mark.parametrize(
    ("case", "family"),
    _ROUTED_HIP_CASES,
    ids=tuple(f"{case.operation}-{case.identity}" for case, _ in _ROUTED_HIP_CASES),
)
def test_the_standalone_hip_launch_matches_the_oracle(
    case: DeploymentCase, family: str
) -> None:
    """The shared launch plan launches every routed form correctly.

    A launcher hands each body its operands in a fixed order and its task bank by
    name. The paired forward used to take the bank in a slot its module read as
    the route indices, so the row-task form of that operation never launched
    through this path. It is now one class per form, and this runs all four.
    """

    prepared, expected = _case_state(case, family)
    actual = _run(case, "hip", prepared)
    _assert_reference(actual, expected, f"hip/{case.identity}")


@pytest.mark.parametrize(("case", "family"), CASE_FAMILIES, ids=CASE_FAMILY_IDS)
def test_deployed_kernel_matches_external_oracle(
    case: DeploymentCase, family: str
) -> None:
    """The kernel the deployment selects reproduces the external oracle."""

    prepared, expected = _case_state(case, family)
    actual = _run(case, "public", prepared)
    _assert_reference(actual, expected, f"public/{case.identity}")
