"""The MMB prepacked weight formats, and the functions that build them.

A prepack is a byte permutation of the canonical quantized blocks: every
canonical byte appears once, nothing is requantized, and a kernel decodes the
same values it would decode from the canonical layout. Only the neighbours
change, so one copy serves both directions. The IQ2_S layout and its
measurements are `docs/experiment_hip/grouped_mmb_iq2_s.md`, and the IQ2_XXS one
is `docs/experiment_hip/grouped_mmb_pair_iq2_xxs.md`.

`prepack_mmb_weight` is the public entry point: it takes a weight bank in the
canonical block layout and returns the bank `grouped_mmb_prepacked` reads, with
the format chosen by the quantization type. The tile is sixteen weight rows by
thirty-two values, which is what every MMB body decodes in one step.

Both IQ2 formats share the tile and differ only in what a thirty-two value group
costs: IQ2_S spreads a group over three fields of its block and needs ten bytes a
row, while IQ2_XXS keeps a group in eight contiguous bytes.
"""

import torch

# One IQ2_S block is 256 values in 82 bytes, one IQ2_XXS block is 256 values in
# 66 bytes and one IQ2_XS block is 256 values in 74.
QK_IQ2_S = 256
IQ2_S_BLOCK_BYTES = 82
QK_IQ2_XXS = 256
IQ2_XXS_BLOCK_BYTES = 66
QK_IQ2_XS = 256
IQ2_XS_BLOCK_BYTES = 74
QK_IQ3_XXS = 256
IQ3_XXS_BLOCK_BYTES = 98
_D_BYTES = 2
_QS_BYTES = QK_IQ2_S // 4
_QH_BYTES = QK_IQ2_S // 32
_SCALES_BYTES = QK_IQ2_S // 32
_XXS_QS_BYTES = QK_IQ2_XXS // 4
# IQ3_XXS keeps its sixty-four index bytes first and the sign and scale words
# behind them, so a group's twelve bytes come from two places in the block.
_IQ3XXS_INDEX_BYTES = QK_IQ3_XXS // 4
_IQ3XXS_SIGN_BYTES = QK_IQ3_XXS // 8

# A tile is 16 rows by 32 values: one thirty-two value group of each row. What a
# group costs differs by format, and so does the tile.
MMB_TILE_ROWS = 16
MMB_TILE_VALUES = 32
# The tile's row width in bytes, per quantization type.
MMB_TILE_ROW_BYTES = MMB_TILE_VALUES // 4 + 2  # IQ2_S: 10
IQ2_XXS_TILE_ROW_BYTES = MMB_TILE_VALUES // 4  # IQ2_XXS: 8
IQ2_XS_TILE_ROW_BYTES = 8 + 1  # IQ2_XS: four words and a scale byte
# IQ3_XXS: eight grid indices and one word of sign codes and the scale. Twelve is
# a multiple of four, so this row needs no split for alignment.
IQ3_XXS_TILE_ROW_BYTES = 8 + 4
MMB_TILE_BYTES = MMB_TILE_ROWS * MMB_TILE_ROW_BYTES
IQ2_XXS_TILE_BYTES = MMB_TILE_ROWS * IQ2_XXS_TILE_ROW_BYTES
# IQ2_XS keeps a group's words and its scale byte apart - the block holds the
# scale eight bytes away from the group - so the tile is a strip of sixteen rows
# of words and, behind it, a strip of sixteen scale bytes. The count of bytes is
# still nine a row: 128 + 16 = 144 = 16 x 9.
IQ2_XS_QS_BYTES = MMB_TILE_ROWS * 8
IQ2_XS_TILE_BYTES = IQ2_XS_QS_BYTES + MMB_TILE_ROWS
IQ3_XXS_TILE_BYTES = MMB_TILE_ROWS * IQ3_XXS_TILE_ROW_BYTES

# The formats the prepack knows, by the name a catalog row declares.
BLOCK_BYTES = {
    "IQ2_S": IQ2_S_BLOCK_BYTES,
    "IQ2_XXS": IQ2_XXS_BLOCK_BYTES,
    "IQ2_XS": IQ2_XS_BLOCK_BYTES,
    "IQ3_XXS": IQ3_XXS_BLOCK_BYTES,
}
TILE_ROW_BYTES = {
    "IQ2_S": MMB_TILE_ROW_BYTES,
    "IQ2_XXS": IQ2_XXS_TILE_ROW_BYTES,
    "IQ2_XS": IQ2_XS_TILE_ROW_BYTES,
    "IQ3_XXS": IQ3_XXS_TILE_ROW_BYTES,
}
TILE_BYTES = {
    name: MMB_TILE_ROWS * row_bytes for name, row_bytes in TILE_ROW_BYTES.items()
}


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
    # An unknown type is the `BLOCK_BYTES` lookup at the call site, which names
    # the type it could not find.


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
    flat = packed.reshape(-1).to(torch.uint8)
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
    flat = prepacked.reshape(-1).to(torch.uint8)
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
    flat = packed.reshape(-1).to(torch.uint8)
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
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(out_features, blocks_per_row, _D_BYTES)
    q_plane = flat[split:].reshape(iq2_xxs_prepacked_shape(out_features, in_features))
    tile = q_plane.permute(0, 2, 1, 3)  # [n/16, 16, k32, 8]
    qs = tile.reshape(out_features, blocks_per_row, _XXS_QS_BYTES)
    blocks = torch.cat([d_plane, qs], dim=-1)
    return blocks.reshape(-1).contiguous()


def iq2_xs_prepacked_shape(out_features: int, in_features: int) -> tuple[int, int, int]:
    """Return the `(n/16, k/32, 144)` shape of one expert's `q_plane`.

    Unlike the other two formats this is not `(n/16, k/32, 16, row_bytes)`: the
    tile keeps its sixteen rows of words in one strip and its sixteen scale bytes
    in another, so a tile is one contiguous span of 144 bytes rather than sixteen
    rows the decode addresses one at a time.
    """

    return (
        out_features // MMB_TILE_ROWS,
        in_features // MMB_TILE_VALUES,
        IQ2_XS_TILE_BYTES,
    )


def prepack_iq2_xs(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return one expert's `d_plane | q_plane` permutation of its IQ2_XS blocks.

    A thirty-two value group of an IQ2_XS block is four sixteen-bit words - nine
    grid-index bits and a seven-bit sign code each - and one scale byte that the
    block keeps at its end. The tile gathers the words of sixteen rows and puts
    their scale bytes behind them, which is the same nine bytes per row and the
    same count of them, arranged so that both strips are naturally aligned.
    """

    _check_extents(out_features, in_features, "IQ2_XS")
    blocks_per_row = in_features // QK_IQ2_XS
    flat = packed.reshape(-1).to(torch.uint8)
    blocks = flat.reshape(out_features, blocks_per_row, IQ2_XS_BLOCK_BYTES)
    d_plane = blocks[:, :, :_D_BYTES]
    qs = blocks[:, :, _D_BYTES : _D_BYTES + _XXS_QS_BYTES]
    scales = blocks[:, :, _D_BYTES + _XXS_QS_BYTES :]
    groups = in_features // MMB_TILE_VALUES
    rows = out_features // MMB_TILE_ROWS
    # Eight four-word groups per block: one group of words per tile row, and one
    # scale byte per tile row in a strip of its own.
    by_group = qs.reshape(out_features, groups, 8)
    tile = by_group.reshape(rows, MMB_TILE_ROWS, groups, 8)
    words = tile.permute(0, 2, 1, 3).reshape(rows, groups, IQ2_XS_QS_BYTES)
    strip = scales.reshape(rows, MMB_TILE_ROWS, groups, 1)
    strip = strip.permute(0, 2, 1, 3).reshape(rows, groups, MMB_TILE_ROWS)
    q_plane = torch.cat([words, strip], dim=-1).contiguous()
    assert q_plane.shape == iq2_xs_prepacked_shape(out_features, in_features)
    assert d_plane.numel() + q_plane.numel() == flat.numel(), (
        "the prepack must preserve the byte count"
    )
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def unpack_iq2_xs(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return the canonical IQ2_XS block array of one prepacked expert."""

    _check_extents(out_features, in_features, "IQ2_XS")
    blocks_per_row = in_features // QK_IQ2_XS
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(out_features, blocks_per_row, _D_BYTES)
    q_plane = flat[split:].reshape(iq2_xs_prepacked_shape(out_features, in_features))
    groups = in_features // MMB_TILE_VALUES
    rows = out_features // MMB_TILE_ROWS
    words = (
        q_plane[..., :IQ2_XS_QS_BYTES]
        .reshape(rows, groups, MMB_TILE_ROWS, 8)
        .permute(0, 2, 1, 3)
        .reshape(out_features, groups, 8)
    )
    # One scale byte per thirty-two value group, and eight such groups per block.
    strip = (
        q_plane[..., IQ2_XS_QS_BYTES:]
        .reshape(rows, groups, MMB_TILE_ROWS, 1)
        .permute(0, 2, 1, 3)
        .reshape(out_features, groups, 1)
    )
    blocks = torch.cat(
        [
            d_plane,
            words.reshape(out_features, blocks_per_row, _XXS_QS_BYTES),
            strip.reshape(out_features, blocks_per_row, 256 // MMB_TILE_VALUES),
        ],
        dim=-1,
    )
    return blocks.reshape(-1).contiguous()


def iq3_xxs_prepacked_shape(
    out_features: int, in_features: int
) -> tuple[int, int, int, int]:
    """Return the `(n/16, k/32, 16, 12)` shape of one expert's `q_plane`."""

    return (
        out_features // MMB_TILE_ROWS,
        in_features // MMB_TILE_VALUES,
        MMB_TILE_ROWS,
        IQ3_XXS_TILE_ROW_BYTES,
    )


def prepack_iq3_xxs(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return one expert's `d_plane | q_plane` permutation of its IQ3_XXS blocks.

    A thirty-two value group is eight grid-index bytes and, sixty-four bytes
    later in the same block, one word of four seven-bit sign codes and the scale
    nibble. The tile brings the two together: twelve bytes a row, eight of
    indices and four of signs, which is the canonical count and already aligned.
    """

    _check_extents(out_features, in_features, "IQ3_XXS")
    blocks_per_row = in_features // QK_IQ3_XXS
    flat = packed.reshape(-1).to(torch.uint8)
    blocks = flat.reshape(out_features, blocks_per_row, IQ3_XXS_BLOCK_BYTES)
    d_plane = blocks[:, :, :_D_BYTES]
    indices = blocks[:, :, _D_BYTES : _D_BYTES + _IQ3XXS_INDEX_BYTES]
    signs = blocks[:, :, _D_BYTES + _IQ3XXS_INDEX_BYTES :]
    groups = in_features // MMB_TILE_VALUES
    rows = out_features // MMB_TILE_ROWS
    by_group = torch.cat(
        [
            indices.reshape(out_features, groups, 8),
            signs.reshape(out_features, groups, 4),
        ],
        dim=-1,
    )
    tile = by_group.reshape(rows, MMB_TILE_ROWS, groups, IQ3_XXS_TILE_ROW_BYTES)
    q_plane = tile.permute(0, 2, 1, 3).contiguous()
    assert q_plane.shape == iq3_xxs_prepacked_shape(out_features, in_features)
    assert d_plane.numel() + q_plane.numel() == flat.numel(), (
        "the prepack must preserve the byte count"
    )
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def unpack_iq3_xxs(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Return the canonical IQ3_XXS block array of one prepacked expert."""

    _check_extents(out_features, in_features, "IQ3_XXS")
    blocks_per_row = in_features // QK_IQ3_XXS
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(out_features, blocks_per_row, _D_BYTES)
    q_plane = flat[split:].reshape(iq3_xxs_prepacked_shape(out_features, in_features))
    tile = q_plane.permute(0, 2, 1, 3)  # [n/16, 16, k32, 12]
    groups = in_features // MMB_TILE_VALUES
    by_group = tile.reshape(out_features, groups, IQ3_XXS_TILE_ROW_BYTES)
    blocks = torch.cat(
        [
            d_plane,
            by_group[..., :8].reshape(
                out_features, blocks_per_row, _IQ3XXS_INDEX_BYTES
            ),
            by_group[..., 8:].reshape(out_features, blocks_per_row, _IQ3XXS_SIGN_BYTES),
        ],
        dim=-1,
    )
    return blocks.reshape(-1).contiguous()


def prepacked_shape(
    out_features: int, in_features: int, quant_type: str = "IQ2_S"
) -> tuple[int, ...]:
    """Return the shape of one expert's `q_plane` for one format."""

    return SHAPES[quant_type](out_features, in_features)


SHAPES = {
    "IQ2_S": iq2_s_prepacked_shape,
    "IQ2_XXS": iq2_xxs_prepacked_shape,
    "IQ2_XS": iq2_xs_prepacked_shape,
    "IQ3_XXS": iq3_xxs_prepacked_shape,
}
PREPACKS = {
    "IQ2_S": prepack_iq2_s,
    "IQ2_XXS": prepack_iq2_xxs,
    "IQ2_XS": prepack_iq2_xs,
    "IQ3_XXS": prepack_iq3_xxs,
}
UNPACKS = {
    "IQ2_S": unpack_iq2_s,
    "IQ2_XXS": unpack_iq2_xxs,
    "IQ2_XS": unpack_iq2_xs,
    "IQ3_XXS": unpack_iq3_xxs,
}


def prepack_experts(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    quant_type: str,
) -> torch.Tensor:
    """Return the stacked `[experts, bytes]` permutation of a weight bank."""

    build = PREPACKS[quant_type]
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

    row_bytes = TILE_ROW_BYTES[quant_type]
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


# The GGML quantization-type ids the prepack serves, spelled the way the GGML
# enum and the generated host table spell them.
QUANT_TYPE_NAMES = {
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    22: "IQ2_S",
}


def quant_type_name(quant_type: int) -> str:
    """Return the catalog's name for one GGML quantization-type id."""

    name = QUANT_TYPE_NAMES.get(quant_type)
    if name is None:
        raise ValueError(
            f"quant type {quant_type!r} has no prepacked layout "
            f"({sorted(QUANT_TYPE_NAMES.values())} do)"
        )
    return name


def prepack_mmb_weight(packed_weight: torch.Tensor, quant_type: int) -> torch.Tensor:
    """Return the prepacked bank of one weight tensor, dispatching on its type.

    `packed_weight` is a bank of canonical quantized blocks, `[..., out, row]`
    with `row` the packed bytes of one weight row, on any device. The result is
    `[..., bytes_per_expert]` of the same dtype and device: the `d` values of
    every block first, then the tiles, so every canonical byte appears exactly
    once and no value changes. Prepacking is a load-time step. The launch reads
    the result and never the canonical blocks.
    """

    name = quant_type_name(quant_type)
    out_features = int(packed_weight.shape[-2])
    row_bytes = int(packed_weight.shape[-1])
    block_bytes = BLOCK_BYTES[name]
    if row_bytes % block_bytes:
        raise ValueError(
            f"a {name} weight row is {block_bytes} bytes per 256 values, so the "
            f"packed row {row_bytes} must divide by it"
        )
    in_features = row_bytes // block_bytes * 256
    build = PREPACKS[name]
    leading = tuple(packed_weight.shape[:-2])
    flat = packed_weight.reshape(-1, out_features, row_bytes)
    packed = torch.stack(
        [
            build(flat[expert], out_features, in_features)
            for expert in range(int(flat.shape[0]))
        ]
    )
    return packed.reshape(*leading, -1).contiguous()


def packed_weight_row_bytes(quant_type: int) -> int:
    """Return the canonical packed bytes of one 256-value block."""

    return BLOCK_BYTES[quant_type_name(quant_type)]


def unpack_mmb_weight(
    prepacked_weight: torch.Tensor,
    quant_type: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Return the canonical blocks of one prepacked bank, the inverse above.

    `prepacked_weight` is `[..., bytes_per_expert]`, and the result is
    `[..., out_features, packed_row]` in the canonical layout, byte-identical to
    what was prepacked. The expert's two extents are the caller's because a
    prepacked bank does not carry them: its bytes are a permutation of the
    canonical blocks, not a description of them.
    """

    name = quant_type_name(quant_type)
    backward = UNPACKS[name]
    block_bytes = BLOCK_BYTES[name]
    row = in_features // 256 * block_bytes
    expected = out_features * row
    leading = tuple(prepacked_weight.shape[:-1])
    flat = prepacked_weight.reshape(-1, expected)
    canonical = torch.stack(
        [
            backward(flat[expert], out_features, in_features)
            for expert in range(int(flat.shape[0]))
        ]
    )
    return canonical.reshape(*leading, out_features, row).contiguous()
