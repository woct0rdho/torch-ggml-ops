"""The workload registry: operations, routed families and case selection.

`bench/` is a driver over this registry and the correctness tests read it, so it
lives here rather than in either of them. A registered operation with no cases, a
family with no law, or a deployed case no family reaches is a workload nobody can
time, and that is a property of this data rather than of a benchmark run.
"""

from dataclasses import dataclass

from tools.mmq_deployment_cases import DeploymentCase, public_deployment_cases
from tools.workload_prior import PRIOR_FAMILIES


@dataclass(frozen=True)
class OperationSpec:
    operation: str
    projections: int
    routed: bool
    baseline: str


OPERATIONS = {
    "OrdinaryForward": OperationSpec("OrdinaryForward", 1, False, "torch.mm"),
    "OrdinaryBackward": OperationSpec("OrdinaryBackward", 1, False, "torch.mm"),
    "GroupedForward": OperationSpec("GroupedForward", 1, True, "AITER gmm"),
    "GroupedBackward": OperationSpec("GroupedBackward", 1, True, "AITER gmm"),
    "GroupedForwardPair": OperationSpec(
        "GroupedForwardPair", 2, True, "two AITER gmm calls"
    ),
    "GroupedBackwardPair": OperationSpec(
        "GroupedBackwardPair", 2, True, "two AITER gmm calls plus add"
    ),
    "FixedGroupedForward": OperationSpec("FixedGroupedForward", 8, False, "torch.bmm"),
    "FixedGroupedBackward": OperationSpec(
        "FixedGroupedBackward", 8, False, "torch.bmm"
    ),
}
# The routed workload families, in the order the registry declares their laws.
MODEL_FAMILIES = tuple(dict.fromkeys(PRIOR_FAMILIES.values()))


def select_cases(
    operation: str, family: str, selectors: list[str]
) -> tuple[DeploymentCase, ...]:
    """Return the deployed cases of one family.

    Every case here carries what a launch needs: a HIP case carries its launch
    plan, a GGTensile case its kernel instance. Which of them the requested
    implementations can serve is decided where the launcher is built, so a
    HIP-only key is not filtered out of the run.
    """

    cases = tuple(
        case
        for case in public_deployment_cases()
        if case.operation == operation and family in case.families
    )
    if not selectors:
        return cases
    selected: list[DeploymentCase] = []
    for selector in selectors:
        matches = [case for case in cases if case.identity.startswith(selector)]
        if len(matches) != 1:
            raise ValueError(
                f"case selector {selector!r} matched {len(matches)} {operation} cases"
            )
        selected.append(matches[0])
    return tuple(selected)
