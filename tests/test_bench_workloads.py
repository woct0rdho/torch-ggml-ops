"""Every deployed workload is reachable from `bench/` under its own law.

`bench/` selects a case by workload family, draws its route bank from that
family's fitted law and quantizes by the case's own quantization type. Each of
those three is a registry lookup, and a registry entry that no bench path can
reach is a workload nobody can time - which is how the Qwen4 keys once ended up
with rows measured on a side harness. These checks are data-only: they read the
deployment and the registries and never touch the device.
"""

import gguf

from bench.benchmark_common import (
    EXPERT_PRIOR_NAMES,
    MODEL_FAMILIES,
    OPERATIONS,
    select_cases,
)
from tools.mmq_deployment_cases import public_deployment_cases
from tools.workload_prior import PRIOR_FAMILIES, parse_expert_prior, routed_prior


def test_every_family_of_a_case_is_a_bench_family() -> None:
    families = {
        family for case in public_deployment_cases() for family in case.families
    }
    assert families <= set(MODEL_FAMILIES)


def test_every_operation_of_a_case_is_a_bench_operation() -> None:
    operations = {case.operation for case in public_deployment_cases()}
    assert operations <= set(OPERATIONS)


def test_every_case_is_reachable_by_each_of_its_families() -> None:
    for case in public_deployment_cases():
        for family in case.families:
            assert case in select_cases(case.operation, family, []), (
                f"{case.operation} {case.quant_type} M={case.rows} is not "
                f"reachable as {family}"
            )


def test_every_family_has_a_law_bench_can_apply() -> None:
    for family in MODEL_FAMILIES:
        assert routed_prior(family).value in EXPERT_PRIOR_NAMES


def test_every_law_names_a_family() -> None:
    """A law no family selects could never be applied to a routed case."""

    for prior in map(parse_expert_prior, EXPERT_PRIOR_NAMES):
        assert PRIOR_FAMILIES[prior] in MODEL_FAMILIES


def test_every_declared_quantization_type_is_known() -> None:
    """`bench/` looks the type up by name, so an unknown name cannot be timed."""

    known = set(gguf.GGMLQuantizationType.__members__)
    for case in public_deployment_cases():
        assert case.quant_type in known
