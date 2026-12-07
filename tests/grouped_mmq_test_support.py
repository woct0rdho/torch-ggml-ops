"""Synthetic routed banks and references for the grouped kernel tests."""

import gguf
import torch

from tests.mmq_test_support import synthetic_packed_bank
from tools.gguf_dequant_compat import dequantize_logical


def load_expert_weight(
    quant_type: str,
    *,
    experts: int,
    out_features: int,
    in_features: int,
    seed: int = 0,
) -> tuple[torch.Tensor, gguf.GGMLQuantizationType, int]:
    packed = synthetic_packed_bank(
        quant_type, experts, out_features, in_features, seed=seed
    )
    return packed, gguf.GGMLQuantizationType[quant_type], in_features


def dequantize_experts(
    packed: torch.Tensor,
    experts: torch.Tensor,
    quant_type: gguf.GGMLQuantizationType,
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return dequantize_logical(
        packed.index_select(0, experts),
        quant_type,
        (experts.numel(), out_features, in_features),
        dtype=dtype,
        device=packed.device,
    )
