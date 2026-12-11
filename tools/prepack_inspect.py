"""Non-wheel inspection helpers for MMB prepacked tile layouts (tests only)."""

import torch

from tools.quant_formats import ALL_QUANT_FORMATS

MMB_TILE_ROWS = 16
MMB_TILE_VALUES = 32
_D_BYTES = 2

TILE_ROW_BYTES: dict[str, int] = {
    "IQ2_S": 10,
    "IQ2_XXS": 8,
    "IQ2_XS": 9,
    "IQ3_XXS": 12,
}
TILE_BYTES: dict[str, int] = {
    name: MMB_TILE_ROWS * row_bytes for name, row_bytes in TILE_ROW_BYTES.items()
}


def d_plane_bytes(out_features: int, in_features: int) -> int:
    return out_features * (in_features // 256) * _D_BYTES


def prepacked_bytes(
    experts: int, out_features: int, in_features: int, quant_type: str
) -> int:
    fmt = ALL_QUANT_FORMATS[quant_type]
    return experts * out_features * (in_features // fmt.block_values) * fmt.block_bytes


def tile(
    prepacked: torch.Tensor,
    out_features: int,
    in_features: int,
    n0: int,
    k0: int,
    quant_type: str,
) -> torch.Tensor:
    row_bytes = TILE_ROW_BYTES[quant_type]
    d_bytes = d_plane_bytes(out_features, in_features)
    q_plane = prepacked.reshape(-1)[d_bytes:]
    groups = in_features // MMB_TILE_VALUES
    index = (n0 // MMB_TILE_ROWS) * groups + (k0 // MMB_TILE_VALUES)
    tile_bytes = MMB_TILE_ROWS * row_bytes
    return q_plane[index * tile_bytes : (index + 1) * tile_bytes]


def tile_rows(
    prepacked: torch.Tensor,
    out_features: int,
    in_features: int,
    n0: int,
    k0: int,
    quant_type: str,
) -> torch.Tensor:
    return tile(prepacked, out_features, in_features, n0, k0, quant_type).reshape(
        MMB_TILE_ROWS, TILE_ROW_BYTES[quant_type]
    )
