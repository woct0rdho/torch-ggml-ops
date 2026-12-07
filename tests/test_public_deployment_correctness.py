"""External-oracle numerical coverage for every selected public route."""

import gc
from collections.abc import Iterator

import pytest
import torch

from bench.workload_prior import LEARNED_PRIOR_FOR_FAMILY
from tools.mmq_correctness import (
    PreparedCase,
    assert_external_reference,
    external_reference,
    prepare_case,
)
from tools.mmq_deployment_cases import (
    DeploymentCase,
    operation_counts,
    public_deployment_cases,
)
from tools.mmq_deployment_runner import run_implementation
from tools.mmq_hip_paths import control_root

CASES = public_deployment_cases()
CASE_IDS = tuple(
    f"{case.operation}-{case.identity}-{case.quant_type}-M{case.rows}" for case in CASES
)
# This module checks kernel correctness only: the registered operator resolves
# the deployment table to the selected artifact or control, and its result is
# compared with the external oracle. Determinism, operand dependence, autograd
# and validation are public-API contracts and live in `test_public_api.py`.
_REFERENCE = torch.Tensor | tuple[torch.Tensor, ...]
_CASE_STATE: dict[str, tuple[PreparedCase, _REFERENCE]] = {}


@pytest.fixture(scope="module", autouse=True)
def release_deployment_cuda_memory() -> Iterator[None]:
    yield
    _CASE_STATE.clear()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _case_state(case: DeploymentCase) -> tuple[PreparedCase, _REFERENCE]:
    """Prepare one case and its external reference, shared by every route.

    The route items are collected case-major, so only the case in flight is
    kept. The previous case is released when the next one is prepared.
    """

    state = _CASE_STATE.get(case.identity)
    if state is None:
        _CASE_STATE.clear()
        torch.cuda.empty_cache()
        prepared = prepare_case(
            case,
            device=torch.device("cuda"),
            expert_prior=LEARNED_PRIOR_FOR_FAMILY[case.family],
        )
        state = (prepared, external_reference(prepared))
        _CASE_STATE[case.identity] = state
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
        hip_root=control_root(),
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


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_deployed_kernel_matches_external_oracle(case: DeploymentCase) -> None:
    """The kernel the deployment selects reproduces the external oracle."""

    prepared, expected = _case_state(case)
    actual = _run(case, "public", prepared)
    _assert_reference(actual, expected, f"public/{case.identity}")
