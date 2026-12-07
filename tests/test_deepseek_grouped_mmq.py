import pytest
import torch

import torch_ggml_ops
from tests.mmq_test_support import random_bf16, synthetic_packed_weight

_TOKENS = 2048
_GROUPS = 8
_OUT_FEATURES = 1024
_IN_FEATURES = 4096


@pytest.fixture(scope="module")
def fixed_q8() -> torch.Tensor:
    weight = synthetic_packed_weight("Q8_0", _OUT_FEATURES, _IN_FEATURES)
    return weight.repeat(_GROUPS, 1, 1).contiguous()


def test_exact_fixed_q8_compiles(
    fixed_q8: torch.Tensor,
) -> None:
    packed = fixed_q8
    input = random_bf16(_TOKENS, _GROUPS, _IN_FEATURES, seed=30003)

    @torch.compile(fullgraph=True)
    def compiled(input: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return torch_ggml_ops.fixed_grouped_mmq(input, packed)

    expected = torch_ggml_ops.fixed_grouped_mmq(input, packed)
    actual = compiled(input, packed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unsupported_fixed_token_count_fails_at_launch(
    fixed_q8: torch.Tensor,
) -> None:
    packed = fixed_q8
    input = random_bf16(2, _GROUPS, _IN_FEATURES, seed=30004)
    with pytest.raises(RuntimeError, match="unsupported exact deployment key"):
        torch_ggml_ops.fixed_grouped_mmq(input, packed)
