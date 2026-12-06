"""The AITER inventory is exact-key and explicit-prior, and every routed family has its learned law.

There is no inference from a quantization type or a matrix shape any more: two routed families share the
same expert geometry, the same routed row counts and even the same quantization types (`qwen` and
`qwen4-35b`), so the prior is a declared property of the workload and every consumer passes it. These
tests pin the two things that replaces inference with: one learned law per routed family, and a table that
answers every key the deployed routed cases ask for.
"""

import re

import pytest

from bench.workload_prior import LEARNED_PRIOR_FOR_FAMILY
from tests.model_test_cases import DEEPSEEK_MODEL
from tests.model_test_support import model_reader
from tools.aiter_gmm_heuristics import gmm_config, ptgmm_config
from tools.mmq_deployment_cases import public_deployment_cases

ROUTED_CASES = tuple(
    case for case in public_deployment_cases() if case.operation.startswith("Grouped")
)
BLOCK = re.compile(r"blk\.(\d+)\.")


def _gmm_key(case) -> tuple[int, int, int, bool]:
    """AITER's `(m, k, n)` of the computed GEMM, with the backward letters swapped."""

    forward = "Forward" in case.operation
    return (
        case.rows,
        case.in_features if forward else case.out_features,
        case.out_features if forward else case.in_features,
        forward,
    )


def _case_id(case) -> str:
    return f"{case.operation}-{case.quant_type}-M{case.rows}"


def test_every_routed_family_has_one_learned_law():
    families = {case.tensor_source.model_family for case in ROUTED_CASES}
    assert families
    for family in families:
        assert LEARNED_PRIOR_FOR_FAMILY[family] == f"{family}-learned"
    assert LEARNED_PRIOR_FOR_FAMILY["qwen4-35b"] == "qwen4-35b-learned"
    assert set(LEARNED_PRIOR_FOR_FAMILY) == {"qwen", "qwen3.8", "qwen4-35b", "deepseek"}


def test_an_unknown_family_is_rejected():
    with pytest.raises(KeyError):
        LEARNED_PRIOR_FOR_FAMILY["qwen9"]


@pytest.mark.parametrize("case", ROUTED_CASES, ids=_case_id)
def test_every_routed_case_has_its_family_entry(case):
    prior = LEARNED_PRIOR_FOR_FAMILY[case.tensor_source.model_family]
    rows, k, n, transposed = _gmm_key(case)
    config = gmm_config(rows, k, n, transposed, prior)
    assert set(config) == {
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_K",
        "BLOCK_SIZE_N",
        "GROUP_SIZE",
        "GRID_DIM",
        "num_warps",
        "num_stages",
    }


def test_a_prior_without_entries_is_rejected():
    with pytest.raises(ValueError, match="No tuned gfx1151 AITER GMM config"):
        gmm_config(16384, 2048, 4, True, "qwen9-learned")
    with pytest.raises(ValueError, match="No tuned gfx1151 AITER PTGMM config"):
        ptgmm_config(16384, 2048, 4, "qwen9-learned")


def test_deepseek_routed_cases_sample_learned_layers():
    reader = model_reader(DEEPSEEK_MODEL)
    field = reader.fields.get("deepseek4.hash_layer_count")
    if field is None:
        pytest.skip("the model does not declare hash layers")
    hash_layers = int(field.contents())
    deepseek_cases = [
        case for case in ROUTED_CASES if case.tensor_source.model_family == "deepseek"
    ]
    assert deepseek_cases, "no DeepSeek routed cases are registered"
    for case in deepseek_cases:
        for name in case.tensor_source.names:
            match = BLOCK.match(name)
            assert match is not None, name
            assert int(match.group(1)) >= hash_layers, (
                f"{case.operation} {case.quant_type} samples hash layer {name}"
            )
