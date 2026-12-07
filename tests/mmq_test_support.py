"""Shared helpers for the kernel tests.

Weights are derived from the case identity, so the tests do not read a
checkpoint: the packed bytes and the reference come from the same generator, and
the decoded tensor has the magnitude of a real checkpoint.
"""

import torch

from tools.mmq_correctness import synthetic_packed


def synthetic_packed_weight(
    quant_type: str,
    out_features: int,
    in_features: int,
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Packed weights for one dense deployment shape."""

    return (
        torch.from_numpy(
            synthetic_packed(quant_type, out_features, in_features, seed=seed)
        )
        .to("cuda")
        .contiguous()
    )


def synthetic_packed_bank(
    quant_type: str,
    experts: int,
    out_features: int,
    in_features: int,
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Packed weights for a routed bank of `experts` experts."""

    return (
        torch.from_numpy(
            synthetic_packed(
                quant_type,
                out_features,
                in_features,
                planes=experts,
                seed=seed,
            )
        )
        .to("cuda")
        .contiguous()
    )


def random_bf16(
    *shape: int,
    seed: int,
    requires_grad: bool = False,
) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(
        *shape,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=requires_grad,
    )


def assert_normalized_rmse(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    maximum: float = 0.04,
) -> None:
    error_rms = (actual.float() - expected.float()).square().mean().sqrt()
    reference_rms = expected.float().square().mean().sqrt()
    assert torch.isfinite(actual).all()
    assert (error_rms / reference_rms).item() < maximum
