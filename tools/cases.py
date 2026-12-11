"""Problem case enumeration and model-family / expert-prior resolution.

A `Case` represents a problem shape `(ProblemKey, families)` independent of
which algorithm or implementation serves it. Both `bench/` and `tests/` use
this module so they never depend on each other.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

from tools.catalogs import (
    mmb_hip_catalog,
    mmq_ggtensile_catalog,
    mmq_hip_all_keys,
    select_kernel,
    workload_for,
)
from tools.schema import (
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Category,
    Operation,
    ProblemKey,
)
from tools.workload_prior import (
    LEARNED_PRIOR_FOR_FAMILY,
    PRIOR_FAMILIES,
    parse_expert_prior,
)

MODEL_FAMILIES: tuple[str, ...] = tuple(dict.fromkeys(PRIOR_FAMILIES.values()))


@dataclass(frozen=True)
class Case:
    """One problem key paired with the model families that request it."""

    key: ProblemKey
    families: tuple[str, ...]

    @property
    def operation(self) -> Operation:
        return self.key.operation

    @property
    def quant_type(self) -> str:
        return self.key.quant_type

    @property
    def rows(self) -> int:
        return self.key.rows

    @property
    def out_features(self) -> int:
        return self.key.out_features

    @property
    def in_features(self) -> int:
        return self.key.in_features

    @property
    def groups(self) -> int:
        return self.key.groups

    @property
    def identity(self) -> str:
        return self.key.identity

    @property
    def sole_family(self) -> str:
        if len(self.families) != 1:
            raise ValueError(
                f"{self.identity} serves {list(self.families)}. Specify the workload "
                "family explicitly"
            )
        return self.families[0]

    def to_mapping(self) -> dict[str, object]:
        return {
            "Operation": self.operation.value,
            "IdentityHash": self.identity,
            "QuantDataType": self.quant_type,
            "Groups": self.groups,
            "M": self.rows,
            "N": self.out_features,
            "K": self.in_features,
            "ModelFamilies": list(self.families),
        }


@cache
def all_cases() -> tuple[Case, ...]:
    """Return every problem key covered by any catalog (`mmq:ggtensile`, `mmq:hip`, `mmb:hip`)."""

    keys: set[ProblemKey] = set(mmq_ggtensile_catalog().keys())
    keys.update(mmq_hip_all_keys())

    # Materialize MMB shapes at their workload batch sizes.
    seen_mmb_shapes: set[tuple[Operation, str, int, int]] = set()
    for entry in mmb_hip_catalog():
        if entry.shape_key in seen_mmb_shapes:
            continue
        seen_mmb_shapes.add(entry.shape_key)
        wl = workload_for(
            entry.operation, entry.quant_type, entry.out_features, entry.in_features
        )
        for rows in wl.rows:
            keys.add(
                ProblemKey(
                    operation=entry.operation,
                    quant_type=entry.quant_type,
                    rows=rows,
                    out_features=entry.out_features,
                    in_features=entry.in_features,
                )
            )

    sorted_keys = sorted(
        keys,
        key=lambda k: (
            k.operation.cpp_index,
            k.quant_type,
            k.groups,
            k.out_features,
            k.in_features,
            k.rows,
        ),
    )
    return tuple(
        Case(
            key=key,
            families=workload_for(
                key.operation, key.quant_type, key.out_features, key.in_features
            ).families,
        )
        for key in sorted_keys
    )


def category_supports(key: ProblemKey, category: Category) -> bool:
    """Return whether `category` has a catalogued kernel for `key`."""

    try:
        select_kernel(key, category)
        return True
    except ValueError:
        return False


def cases_for_category(category: Category) -> tuple[Case, ...]:
    """Return all cases served by `category`."""

    if category == MMQ_GGTENSILE:
        supported = set(mmq_ggtensile_catalog().keys())
        return tuple(case for case in all_cases() if case.key in supported)
    if category == MMQ_HIP:
        supported = set(mmq_hip_all_keys())
        return tuple(case for case in all_cases() if case.key in supported)
    if category == MMB_HIP:
        return tuple(
            case for case in all_cases() if category_supports(case.key, MMB_HIP)
        )
    raise ValueError(f"unsupported category {category}")


def case_for_key(key: ProblemKey) -> Case:
    for case in all_cases():
        if case.key == key:
            return case
    raise ValueError(f"no catalogued case for {key}")


def select_cases(
    operation: Operation,
    family: str,
    selectors: Sequence[str] = (),
    *,
    categories: Sequence[Category] = (),
) -> tuple[Case, ...]:
    """Select cases for `(operation, family)`, optionally filtered by selectors and categories."""

    cases = tuple(
        case
        for case in all_cases()
        if case.operation is operation
        and family in case.families
        and all(category_supports(case.key, cat) for cat in categories)
    )
    if not selectors:
        return cases
    selected: list[Case] = []
    for selector in selectors:
        matches = [case for case in cases if case.identity.startswith(selector)]
        if len(matches) != 1:
            raise ValueError(
                f"case selector {selector!r} matched {len(matches)} "
                f"{operation.value} cases for {family}"
            )
        selected.append(matches[0])
    return tuple(selected)


def resolve_family(case: Case, family: str | None) -> str:
    if family is None:
        return case.sole_family
    if family not in case.families:
        raise ValueError(
            f"{case.identity} is not asked by workload family {family!r}. "
            f"It serves {list(case.families)}"
        )
    return family


def resolve_prior(
    case: Case,
    family: str | None,
    expert_prior: str | None,
) -> tuple[str, str]:
    """Return `(resolved_family, prior_name)` for a routed case."""

    chosen = resolve_family(case, family)
    if expert_prior is None:
        return chosen, LEARNED_PRIOR_FOR_FAMILY[chosen]
    law_family = PRIOR_FAMILIES[parse_expert_prior(expert_prior)]
    if law_family not in case.families:
        raise ValueError(
            f"{case.identity} is not asked by workload family {law_family!r}. "
            f"It serves {list(case.families)}"
        )
    if law_family != chosen:
        raise ValueError(
            f"{case.identity} was asked for family {chosen!r} with the law of "
            f"{law_family!r}"
        )
    return chosen, expert_prior
