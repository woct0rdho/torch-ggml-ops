"""The AITER inventory is exact-key and explicit-prior, and every routed family has its learned law.

There is no inference from a quantization type or a matrix shape any more: two routed families share the
same expert geometry, the same routed row counts and even the same quantization types (`qwen` and
`qwen4-35b`), so the prior is a declared property of the workload and every consumer passes it. These
tests pin the three things that replaces inference with: one learned law per routed family, a routed
inventory that follows from each family's expert geometry and that law's top-k, and a table that answers
every key the inventory asks for and nothing else.

Every family is treated the same way. A shape is not listed per family: it is a function of the family's
hidden size, its expert intermediate size and the rank-4 LoRA factor, and the three routed row counts are
`top_k * physical_batch * sequence_length` of the family's own law.
"""

import re
from collections.abc import Iterator

import pytest

from bench.workload_prior import (
    LEARNED_PRIOR_FOR_FAMILY,
    expert_prior_top_k,
    profile_for_routed_rows,
)
from tests.model_test_cases import DEEPSEEK_MODEL
from tests.model_test_support import model_reader
from tools.aiter_gmm_heuristics import (
    _GMM_CONFIGS,
    _PTGMM_CONFIGS,
    gmm_config,
    ptgmm_config,
)
from tools.mmq_deployment_cases import public_deployment_cases

# Expert GEMM geometry of each routed family: hidden size and expert intermediate size. Every routed
# shape follows from these two numbers, so a new family needs one line here and nothing else.
FAMILY_GEOMETRY = {
    "qwen": (2048, 512),
    "qwen3.8": (2560, 640),
    "qwen4-35b": (2048, 512),
    "deepseek": (4096, 2048),
}
# The fitted laws' only size input is the token count `T = physical_batch * sequence_length`, and the
# routed row total is `top_k * T`. These are the protocol's values, not the table's.
PHYSICAL_BATCHES = (1, 4, 16)
SEQUENCE_LENGTH = 2048
LORA_RANK = 4
CONFIG_FIELDS = frozenset(
    {
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_K",
        "BLOCK_SIZE_N",
        "GROUP_SIZE",
        "GRID_DIM",
        "num_warps",
        "num_stages",
    }
)
ROUTED_CASES = tuple(
    case for case in public_deployment_cases() if case.operation.startswith("Grouped")
)
BLOCK = re.compile(r"blk\.(\d+)\.")


def gmm_shapes(hidden: int, inter: int) -> tuple[tuple[int, int, bool], ...]:
    """`(K, N, transposed_rhs)` of every GMM target of one family, in a stable order.

    The four base shapes are the gate/up and down projections in both layouts, because a weight view and
    an input-gradient view of the same projection transpose the same letters. The eight LoRA shapes are
    the two factor orientations of the rank-4 adapters around those projections, including the fused
    gate-up factor whose output width is `2 * inter`.
    """

    return tuple(
        sorted(
            {
                (hidden, inter, True),
                (inter, hidden, True),
                (inter, hidden, False),
                (hidden, inter, False),
                (hidden, LORA_RANK, True),
                (inter, LORA_RANK, True),
                (LORA_RANK, 2 * inter, True),
                (LORA_RANK, hidden, True),
                (LORA_RANK, hidden, False),
                (LORA_RANK, inter, False),
                (2 * inter, LORA_RANK, False),
                (hidden, LORA_RANK, False),
            }
        )
    )


def ptgmm_shapes(hidden: int, inter: int) -> tuple[tuple[int, int], ...]:
    """`(K, N)` of every PTGMM target of one family, in a stable order."""

    return tuple(
        sorted(
            {
                (hidden, inter),
                (inter, hidden),
                (hidden, LORA_RANK),
                (inter, LORA_RANK),
                (LORA_RANK, 2 * inter),
                (LORA_RANK, hidden),
            }
        )
    )


def routed_rows(family: str, batch: int) -> int:
    """The family's routed row total at a physical batch, from its law and the sequence length."""

    return (
        expert_prior_top_k(LEARNED_PRIOR_FOR_FAMILY[family]) * batch * SEQUENCE_LENGTH
    )


def gmm_keys(family: str, batch: int) -> Iterator[tuple[int, int, int, bool]]:
    """Every `(rows, K, N, transposed)` GMM key the family's routed path is measured at."""

    hidden, inter = FAMILY_GEOMETRY[family]
    rows = routed_rows(family, batch)
    for k, n, transposed in gmm_shapes(hidden, inter):
        yield rows, k, n, transposed


def ptgmm_keys(family: str, batch: int) -> Iterator[tuple[int, int, int]]:
    """Every `(rows, K, N)` PTGMM key the family's routed path is measured at."""

    rows = routed_rows(family, batch)
    for k, n in ptgmm_shapes(*FAMILY_GEOMETRY[family]):
        yield rows, k, n


def installed(
    prior: str,
) -> tuple[set[tuple[int, int, int, bool]], set[tuple[int, int, int]]]:
    """The `(rows, K, N, transposed)` and `(rows, K, N)` keys the table holds for one prior."""

    gmm = {(key[1], key[2], key[3], key[4]) for key in _GMM_CONFIGS if key[0] == prior}
    ptgmm = {(key[1], key[2], key[3]) for key in _PTGMM_CONFIGS if key[0] == prior}
    return gmm, ptgmm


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
    assert set(FAMILY_GEOMETRY) == set(LEARNED_PRIOR_FOR_FAMILY)
    for family in FAMILY_GEOMETRY:
        assert LEARNED_PRIOR_FOR_FAMILY[family] == f"{family}-learned"


def test_an_unknown_family_is_rejected():
    with pytest.raises(KeyError):
        LEARNED_PRIOR_FOR_FAMILY["qwen9"]


@pytest.mark.parametrize("family", sorted(FAMILY_GEOMETRY))
@pytest.mark.parametrize("batch", PHYSICAL_BATCHES)
def test_routed_rows_follow_the_fitted_law(family, batch):
    prior = LEARNED_PRIOR_FOR_FAMILY[family]
    rows = routed_rows(family, batch)
    assert rows == expert_prior_top_k(prior) * batch * SEQUENCE_LENGTH
    # The law itself rejects a row total that is not a whole number of routed tokens.
    profile = profile_for_routed_rows(prior, rows)
    assert profile.tokens == batch * SEQUENCE_LENGTH


@pytest.mark.parametrize("family", sorted(FAMILY_GEOMETRY))
@pytest.mark.parametrize("batch", PHYSICAL_BATCHES)
def test_every_routed_key_has_a_config(family, batch):
    prior = LEARNED_PRIOR_FOR_FAMILY[family]
    configs = [
        gmm_config(rows, k, n, transposed, prior)
        for rows, k, n, transposed in gmm_keys(family, batch)
    ]
    configs += [
        ptgmm_config(rows, k, n, prior) for rows, k, n in ptgmm_keys(family, batch)
    ]
    assert configs
    for config in configs:
        assert set(config) == CONFIG_FIELDS, (family, batch, config)
        assert all(value >= 1 for value in config.values()), (family, batch, config)


@pytest.mark.parametrize("family", sorted(FAMILY_GEOMETRY))
def test_the_table_holds_exactly_the_routed_inventory(family):
    prior = LEARNED_PRIOR_FOR_FAMILY[family]
    expected_gmm = {
        key for batch in PHYSICAL_BATCHES for key in gmm_keys(family, batch)
    }
    expected_ptgmm = {
        key for batch in PHYSICAL_BATCHES for key in ptgmm_keys(family, batch)
    }
    gmm, ptgmm = installed(prior)
    assert gmm == expected_gmm, sorted(gmm ^ expected_gmm)
    assert ptgmm == expected_ptgmm, sorted(ptgmm ^ expected_ptgmm)


@pytest.mark.parametrize("case", ROUTED_CASES, ids=_case_id)
def test_every_routed_deployment_case_is_in_the_inventory(case):
    """The deployment inventory is a subset of the routed inventory, for every family.

    A routed deployment case is a real tensor of a real checkpoint, so it cannot ask for a key the table
    has never seen. The reverse does not hold and is not asserted: the table also carries the base shapes
    and the LoRA factors that the packed path does not yet call, which is what
    `test_the_table_holds_exactly_the_routed_inventory` pins instead.
    """

    family = case.tensor_source.model_family
    rows, k, n, transposed = _gmm_key(case)
    assert rows in {routed_rows(family, batch) for batch in PHYSICAL_BATCHES}
    gmm, _ = installed(LEARNED_PRIOR_FOR_FAMILY[family])
    assert (rows, k, n, transposed) in gmm, (family, rows, k, n, transposed)


def test_families_with_the_same_geometry_are_measured_separately():
    """Two families with one geometry must not be a copy of each other's table.

    `qwen` and `qwen4-35b` share their expert geometry exactly, so their keys are identical. The table is
    keyed by prior precisely so those keys can carry different measured configurations, and a table whose
    entries are all identical means the second family was never measured.
    """

    families = sorted(FAMILY_GEOMETRY)
    for index, first in enumerate(families):
        for second in families[index + 1 :]:
            if FAMILY_GEOMETRY[first] != FAMILY_GEOMETRY[second]:
                continue
            first_gmm, first_ptgmm = installed(LEARNED_PRIOR_FOR_FAMILY[first])
            second_gmm, second_ptgmm = installed(LEARNED_PRIOR_FOR_FAMILY[second])
            assert first_gmm == second_gmm
            assert first_ptgmm == second_ptgmm
            first_prior = LEARNED_PRIOR_FOR_FAMILY[first]
            second_prior = LEARNED_PRIOR_FOR_FAMILY[second]
            differing = 0
            for rows, k, n, transposed in sorted(first_gmm):
                if gmm_config(rows, k, n, transposed, first_prior) != gmm_config(
                    rows, k, n, transposed, second_prior
                ):
                    differing += 1
            for rows, k, n in sorted(first_ptgmm):
                if ptgmm_config(rows, k, n, first_prior) != ptgmm_config(
                    rows, k, n, second_prior
                ):
                    differing += 1
            assert differing, f"{first} and {second} carry identical configurations"


def test_a_prior_without_entries_is_rejected():
    hidden, inter = FAMILY_GEOMETRY["qwen"]
    shape = gmm_shapes(hidden, inter)[0]
    with pytest.raises(ValueError, match="No tuned gfx1151 AITER GMM config"):
        gmm_config(routed_rows("qwen", 1), *shape, "qwen9-learned")
    with pytest.raises(ValueError, match="No tuned gfx1151 AITER PTGMM config"):
        ptgmm_config(
            routed_rows("qwen", 1), *ptgmm_shapes(hidden, inter)[0], "qwen9-learned"
        )


def test_every_table_value_is_a_config():
    for key, values in (*_GMM_CONFIGS.items(), *_PTGMM_CONFIGS.items()):
        assert isinstance(values, tuple), key
        assert len(values) == len(CONFIG_FIELDS), key
        assert all(isinstance(value, int) and value >= 1 for value in values), key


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
