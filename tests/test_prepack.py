"""Byte-permutation, round-trip, and tile-layout invariants for MMB prepacking."""

from typing import cast

import pytest
import torch

from tools.prepack_inspect import (
    TILE_BYTES,
    TILE_ROW_BYTES,
    d_plane_bytes,
    prepacked_bytes,
    tile,
    tile_rows,
)
from tools.quant_formats import ALL_QUANT_FORMATS, packed_row_bytes, quant_type_id
from torch_ggml_ops.prepack import prepack_mmb_weight, unpack_mmb_weight

_MMB_FORMATS = tuple(
    (quant_type_id(name), name)
    for name in sorted(TILE_ROW_BYTES)
    if ALL_QUANT_FORMATS[name].supports_mmb_prepack
)


def _random_bank(
    experts: int, out_features: int, in_features: int, quant_type: str
) -> torch.Tensor:
    row_bytes = packed_row_bytes(quant_type, in_features)
    return torch.randint(0, 256, (experts, out_features, row_bytes), dtype=torch.uint8)


@pytest.mark.parametrize(("quant_id", "quant_name"), _MMB_FORMATS)
@pytest.mark.parametrize(("out_features", "in_features"), ((2048, 512), (512, 2048)))
def test_prepack_is_exact_byte_permutation_per_expert(
    quant_id: int,
    quant_name: str,
    out_features: int,
    in_features: int,
) -> None:
    bank = _random_bank(3, out_features, in_features, quant_name)
    prepacked = prepack_mmb_weight(bank, quant_id)
    assert tuple(prepacked.shape) == (
        3,
        prepacked_bytes(1, out_features, in_features, quant_name),
    )
    assert prepacked.numel() == bank.numel()
    assert not torch.equal(prepacked[0], prepacked[1])
    restored = unpack_mmb_weight(prepacked, quant_id, out_features, in_features)
    assert torch.equal(restored, bank)


def test_tile_is_one_contiguous_span_shared_by_both_directions() -> None:
    out_features, in_features = 2048, 512
    bank = _random_bank(1, out_features, in_features, "IQ2_S")
    prepacked = prepack_mmb_weight(bank, quant_type_id("IQ2_S"))[0]
    span = tile(prepacked, out_features, in_features, 16, 32, "IQ2_S")
    assert span.numel() == TILE_BYTES["IQ2_S"] == 160
    rows = tile_rows(prepacked, out_features, in_features, 16, 32, "IQ2_S")
    assert tuple(rows.shape) == (16, 10)
    offset = span.data_ptr() - prepacked.data_ptr()
    tile_index = (16 // 16) * (in_features // 32) + (32 // 32)
    assert offset == d_plane_bytes(out_features, in_features) + tile_index * 160


@pytest.mark.parametrize(("out_features", "in_features"), ((2040, 512), (2048, 480)))
def test_non_tiling_shapes_fail_closed(out_features: int, in_features: int) -> None:
    bank = torch.zeros(1, out_features, 256, dtype=torch.uint8)
    with pytest.raises(ValueError):
        prepack_mmb_weight(bank, quant_type_id("IQ2_S"))


def test_unknown_quant_type_fails_closed() -> None:
    bank = _random_bank(2, 512, 512, "IQ2_S")
    with pytest.raises(ValueError, match="no MMB prepacked layout"):
        prepack_mmb_weight(bank, 11)
    with pytest.raises(ValueError, match="no MMB prepacked layout"):
        prepack_mmb_weight(bank, cast(int, "IQ2_S"))
