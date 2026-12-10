"""The MMB prepacked weight formats, and the functions that build them.

A prepack is a byte permutation of the canonical quantized blocks: every
canonical byte appears once, nothing is requantized, and a kernel decodes the
same values it would decode from the canonical layout. Only the neighbours
change, so one copy serves both directions. The IQ2_S layout and its
measurements are `docs/experiment_hip/grouped_mmb_iq2_s.md`, and the IQ2_XXS one
is `docs/experiment_hip/grouped_mmb_pair_iq2_xxs.md`.

Both IQ2 formats share the tile and differ only in what a thirty-two value group
costs: IQ2_S spreads a group over three fields of its block and needs ten bytes a
row, while IQ2_XXS keeps a group in eight contiguous bytes.
"""

import torch

# One IQ2_S block is 256 values in 82 bytes and one IQ2_XXS block is 256 values
# in 66 bytes.
QK_IQ2_S = 256
IQ2_S_BLOCK_BYTES = 82
QK_IQ2_XXS = 256
IQ2_XXS_BLOCK_BYTES = 66
_D_BYTES = 2
_QS_BYTES = QK_IQ2_S // 4
_QH_BYTES = QK_IQ2_S // 32
_SCALES_BYTES = QK_IQ2_S // 32
_XXS_QS_BYTES = QK_IQ2_XXS // 4

# A tile is 16 rows by 32 values: one thirty-two value group of each row.
MMB_TILE_ROWS = 16
MMB_TILE_VALUES = 32
# The tile's row width in bytes, per quantization type.
MMB_TILE_ROW_BYTES = MMB_TILE_VALUES // 4 + 2
IQ2_XXS_TILE_ROW_BYTES = MMB_TILE_VALUES // 4
MMB_TILE_BYTES = MMB_TILE_ROWS * MMB_TILE_ROW_BYTES
IQ2_XXS_TILE_BYTES = MMB_TILE_ROWS * IQ2_XXS_TILE_ROW_BYTES

# The formats the prepack knows, by the name a catalog row declares.
BLOCK_BYTES = {"IQ2_S": IQ2_S_BLOCK_BYTES, "IQ2_XXS": IQ2_XXS_BLOCK_BYTES}
TILE_ROW_BYTES = {"IQ2_S": MMB_TILE_ROW_BYTES, "IQ2_XXS": IQ2_XXS_TILE_ROW_BYTES}


def _check_extents(out_features: int, in_features: int, quant_type: str) -> None:
    if out_features % MMB_TILE_ROWS:
        raise ValueError(
            f"the prepack tiles sixteen rows, so out_features {out_features} "
            "must divide by 16"
        )
    if in_features % 256:
        raise ValueError(
            f"a {quant_type} row is a whole number of 256-value blocks, so "
            f"in_features {in_features} must divide by 256"
        )
    if quant_type not in BLOCK_BYTES:
        raise ValueError(
            f"{quant_type} has no prepacked layout "
            f"({sorted(BLOCK_BYTES)} are the ones this module builds)"
        )


def prepacked_bytes(
    experts: int, out_features: int, in_features: int, quant_type: str
) -> int:
    """Return the byte count of a prepacked bank, which is the canonical one."""

    _check_extents(out_features, in_features, quant_type)
    return experts * out_features * (in_features // 256) * BLOCK_BYTES[quant_type]


def iq2_s_prepacked_shape(
    out_features: int, in_features: int
) -> tuple[int, int, int, int]:
    """Return the `(n/16, k/32, 16, 10)` shape of one expert's `q_plane`."""

    return (
        out_features // MMB_TILE_ROWS,
        in_features // MMB_TILE_VALUES,
        MMB_TILE_ROWS,
        MMB_TILE_ROW_BYTES,
    )


def d_plane_bytes(out_features: int, in_features: int) -> int:
    """Return the byte count of one expert's `d_plane`."""

    return out_features * (in_features // QK_IQ2_S) * _D_BYTES


def prepack_iq2_s(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return one expert's `d_plane | q_plane` permutation of its IQ2_S blocks."""

    _check_extents(out_features, in_features, "IQ2_S")
    blocks_per_row = in_features // QK_IQ2_S
    expected = out_features * blocks_per_row * IQ2_S_BLOCK_BYTES
    flat = packed.reshape(-1).to(torch.uint8)
    if flat.numel() != expected:
        raise ValueError(
            f"packed bank is {flat.numel()} bytes, expected {expected} for "
            f"({out_features}, {in_features})"
        )
    blocks = flat.reshape(out_features, blocks_per_row, IQ2_S_BLOCK_BYTES)
    d_plane = blocks[:, :, :_D_BYTES]
    offset = _D_BYTES
    qs = blocks[:, :, offset : offset + _QS_BYTES]
    offset += _QS_BYTES
    qh = blocks[:, :, offset : offset + _QH_BYTES]
    offset += _QH_BYTES
    scales = blocks[:, :, offset : offset + _SCALES_BYTES]

    groups = in_features // MMB_TILE_VALUES
    blocks = in_features // QK_IQ2_S
    rows = out_features // MMB_TILE_ROWS
    # A block's 64 `qs` bytes are thirty-two grid indices then thirty-two sign
    # bytes: a 32-value group takes four of each from the two halves.
    halves = qs.reshape(out_features, blocks, 2, groups // blocks, 4)
    indices = halves[:, :, 0]
    signs = halves[:, :, 1]
    packed_qs = torch.cat([indices, signs], dim=-1).reshape(out_features, groups, 8)
    rows_of = lambda values: values.reshape(rows, MMB_TILE_ROWS, groups, 1)
    tile = torch.cat(
        [
            packed_qs.reshape(rows, MMB_TILE_ROWS, groups, 8),
            rows_of(qh),
            rows_of(scales),
        ],
        dim=-1,
    )  # [n/16, 16, k32, 10]
    q_plane = tile.permute(0, 2, 1, 3).contiguous()
    assert q_plane.shape == iq2_s_prepacked_shape(out_features, in_features)
    assert d_plane.numel() + q_plane.numel() == flat.numel(), (
        "the prepack must preserve the byte count"
    )
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def unpack_iq2_s(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return the canonical IQ2_S block array of one prepacked expert."""

    _check_extents(out_features, in_features, "IQ2_S")
    blocks_per_row = in_features // QK_IQ2_S
    total = out_features * blocks_per_row * IQ2_S_BLOCK_BYTES
    flat = prepacked.reshape(-1).to(torch.uint8)
    if flat.numel() != total:
        raise ValueError(
            f"prepack is {flat.numel()} bytes, expected {total} for "
            f"({out_features}, {in_features})"
        )
    split = d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(out_features, blocks_per_row, _D_BYTES)
    q_plane = flat[split:].reshape(iq2_s_prepacked_shape(out_features, in_features))
    groups = in_features // MMB_TILE_VALUES
    tile = q_plane.permute(0, 2, 1, 3)  # [n/16, 16, k32, 10]
    blocks = in_features // QK_IQ2_S
    halves = tile[..., :8].reshape(out_features, blocks, groups // blocks, 2, 4)
    indices = halves[..., 0, :].reshape(out_features, blocks, 32)
    signs = halves[..., 1, :].reshape(out_features, blocks, 32)
    qs = torch.cat([indices, signs], dim=-1)
    qh = tile[..., 8:9].reshape(out_features, blocks_per_row, _QH_BYTES)
    scales = tile[..., 9:10].reshape(out_features, blocks_per_row, _SCALES_BYTES)
    blocks = torch.cat([d_plane, qs, qh, scales], dim=-1)
    return blocks.reshape(-1).contiguous()


def iq2_xxs_prepacked_shape(
    out_features: int, in_features: int
) -> tuple[int, int, int, int]:
    """Return the `(n/16, k/32, 16, 8)` shape of one expert's `q_plane`."""

    return (
        out_features // MMB_TILE_ROWS,
        in_features // MMB_TILE_VALUES,
        MMB_TILE_ROWS,
        IQ2_XXS_TILE_ROW_BYTES,
    )


def prepack_iq2_xxs(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return one expert's `d_plane | q_plane` permutation of its IQ2_XXS blocks.

    An IQ2_XXS group is thirty-two values in eight contiguous bytes - four grid
    indices and one word of four seven-bit sign codes plus the scale nibble - so
    this permutation gathers whole groups and never splits one.
    """

    _check_extents(out_features, in_features, "IQ2_XXS")
    blocks_per_row = in_features // QK_IQ2_XXS
    expected = out_features * blocks_per_row * IQ2_XXS_BLOCK_BYTES
    flat = packed.reshape(-1).to(torch.uint8)
    if flat.numel() != expected:
        raise ValueError(
            f"packed bank is {flat.numel()} bytes, expected {expected} for "
            f"({out_features}, {in_features})"
        )
    blocks = flat.reshape(out_features, blocks_per_row, IQ2_XXS_BLOCK_BYTES)
    d_plane = blocks[:, :, :_D_BYTES]
    qs = blocks[:, :, _D_BYTES:]
    groups = in_features // MMB_TILE_VALUES
    rows = out_features // MMB_TILE_ROWS
    # One block holds eight whole groups, so only the row and group axes move.
    by_group = qs.reshape(out_features, groups, IQ2_XXS_TILE_ROW_BYTES)
    tile = by_group.reshape(rows, MMB_TILE_ROWS, groups, IQ2_XXS_TILE_ROW_BYTES)
    q_plane = tile.permute(0, 2, 1, 3).contiguous()
    assert q_plane.shape == iq2_xxs_prepacked_shape(out_features, in_features)
    assert d_plane.numel() + q_plane.numel() == flat.numel(), (
        "the prepack must preserve the byte count"
    )
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def unpack_iq2_xxs(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return the canonical IQ2_XXS block array of one prepacked expert."""

    _check_extents(out_features, in_features, "IQ2_XXS")
    blocks_per_row = in_features // QK_IQ2_XXS
    total = out_features * blocks_per_row * IQ2_XXS_BLOCK_BYTES
    flat = prepacked.reshape(-1).to(torch.uint8)
    if flat.numel() != total:
        raise ValueError(
            f"prepack is {flat.numel()} bytes, expected {total} for "
            f"({out_features}, {in_features})"
        )
    split = d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(out_features, blocks_per_row, _D_BYTES)
    q_plane = flat[split:].reshape(iq2_xxs_prepacked_shape(out_features, in_features))
    tile = q_plane.permute(0, 2, 1, 3)  # [n/16, 16, k32, 8]
    qs = tile.reshape(out_features, blocks_per_row, _XXS_QS_BYTES)
    blocks = torch.cat([d_plane, qs], dim=-1)
    return blocks.reshape(-1).contiguous()


PREPACKS = {"IQ2_S": prepack_iq2_s, "IQ2_XXS": prepack_iq2_xxs}
UNPACKS = {"IQ2_S": unpack_iq2_s, "IQ2_XXS": unpack_iq2_xxs}


def prepack_experts(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    quant_type: str,
) -> torch.Tensor:
    """Return the stacked `[experts, bytes]` permutation of a weight bank."""

    if packed.dim() < 2:
        raise ValueError("a routed prepack takes a stacked expert bank")
    build = PREPACKS.get(quant_type)
    if build is None:
        raise ValueError(
            f"{quant_type} has no prepacked layout ({sorted(PREPACKS)} have one)"
        )
    return torch.stack(
        [
            build(packed[expert], out_features, in_features)
            for expert in range(int(packed.shape[0]))
        ]
    )


def tile(
    prepacked: torch.Tensor,
    out_features: int,
    in_features: int,
    n0: int,
    k0: int,
    quant_type: str,
) -> torch.Tensor:
    """Return the `q_plane` tile at `(n0, k0)`.

    The two helpers below are the same bytes under each direction's lane
    mapping, stated once so the kernel, the tests and the record cannot drift.
    """

    row_bytes = TILE_ROW_BYTES.get(quant_type)
    if row_bytes is None:
        raise ValueError(f"{quant_type} has no prepacked layout")
    d_bytes = d_plane_bytes(out_features, in_features)
    q_plane = prepacked.reshape(-1)[d_bytes:]
    groups = in_features // MMB_TILE_VALUES
    index = (n0 // MMB_TILE_ROWS) * groups + (k0 // MMB_TILE_VALUES)
    tile_bytes = MMB_TILE_ROWS * row_bytes
    return q_plane[index * tile_bytes : (index + 1) * tile_bytes]


def backward_rows(
    prepacked: torch.Tensor,
    out_features: int,
    in_features: int,
    n0: int,
    k0: int,
    quant_type: str,
) -> torch.Tensor:
    """Return a tile as `[16 rows][row bytes]`, the gradient's view."""

    return tile(prepacked, out_features, in_features, n0, k0, quant_type).reshape(
        MMB_TILE_ROWS, TILE_ROW_BYTES[quant_type]
    )


def forward_rows(
    prepacked: torch.Tensor,
    out_features: int,
    in_features: int,
    n0: int,
    k0: int,
    quant_type: str,
) -> torch.Tensor:
    """Return a tile as `[16 rows][row bytes]`, the forward's view of the same
    bytes."""

    return backward_rows(prepacked, out_features, in_features, n0, k0, quant_type)
