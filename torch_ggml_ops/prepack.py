"""Prepack and unpack MMB weight banks (byte permutations of canonical GGML blocks)."""

import torch

_QK = 256
_D_BYTES = 2
_TILE_ROWS = 16
_TILE_VALUES = 32

_QUANT_TYPE_NAMES: dict[int, str] = {
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    22: "IQ2_S",
}

_BLOCK_BYTES: dict[str, int] = {
    "IQ2_XXS": 66,
    "IQ2_XS": 74,
    "IQ3_XXS": 98,
    "IQ2_S": 82,
}


def _check_extents(out_features: int, in_features: int, quant_name: str) -> None:
    if out_features % _TILE_ROWS:
        raise ValueError(
            f"out_features ({out_features}) must be a multiple of {_TILE_ROWS}"
        )
    if in_features % _QK:
        raise ValueError(
            f"{quant_name} requires in_features ({in_features}) to be a multiple of {_QK}"
        )


def _d_plane_bytes(out_features: int, in_features: int) -> int:
    return out_features * (in_features // _QK) * _D_BYTES


def _prepack_iq2_s(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ2_S")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = packed.reshape(-1).to(torch.uint8)
    blocks = flat.reshape(out_features, blocks_per_row, 82)
    d_plane = blocks[:, :, :2].permute(1, 0, 2).contiguous()
    qs = blocks[:, :, 2:66]
    qh = blocks[:, :, 66:74]
    scales = blocks[:, :, 74:82]
    halves = qs.reshape(out_features, blocks_per_row, 2, groups // blocks_per_row, 4)
    # Pair each 16-value half's 2 grid-index bytes with its 2 sign bytes:
    # [q0, q1, s0, s1, q2, q3, s2, s3], then split into an 8B-aligned [16][8]
    # payload strip (128 B) followed by a 2B-aligned [16][2] [qh, scales] strip.
    packed_qs = torch.cat(
        [
            halves[:, :, 0, :, 0:2],
            halves[:, :, 1, :, 0:2],
            halves[:, :, 0, :, 2:4],
            halves[:, :, 1, :, 2:4],
        ],
        dim=-1,
    ).reshape(out_features, groups, 8)
    words = (
        packed_qs.reshape(rows, _TILE_ROWS, groups, 8)
        .permute(0, 2, 1, 3)
        .reshape(rows, groups, _TILE_ROWS * 8)
    )
    meta = (
        torch.cat(
            [
                qh.reshape(rows, _TILE_ROWS, groups, 1),
                scales.reshape(rows, _TILE_ROWS, groups, 1),
            ],
            dim=-1,
        )
        .permute(0, 2, 1, 3)
        .reshape(rows, groups, _TILE_ROWS * 2)
    )
    q_plane = torch.cat([words, meta], dim=-1).contiguous()
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def _unpack_iq2_s(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ2_S")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = _d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(blocks_per_row, out_features, 2).permute(1, 0, 2)
    q_plane = flat[split:].reshape(rows, groups, _TILE_ROWS * 10)
    qs_bytes = _TILE_ROWS * 8
    words = (
        q_plane[..., :qs_bytes]
        .reshape(rows, groups, _TILE_ROWS, 8)
        .permute(0, 2, 1, 3)
        .reshape(out_features, blocks_per_row, groups // blocks_per_row, 8)
    )
    q_part = torch.cat([words[..., 0:2], words[..., 4:6]], dim=-1).reshape(
        out_features, blocks_per_row, 32
    )
    s_part = torch.cat([words[..., 2:4], words[..., 6:8]], dim=-1).reshape(
        out_features, blocks_per_row, 32
    )
    qs = torch.cat([q_part, s_part], dim=-1)
    meta = (
        q_plane[..., qs_bytes:].reshape(rows, groups, _TILE_ROWS, 2).permute(0, 2, 1, 3)
    )
    qh = meta[..., 0:1].reshape(out_features, blocks_per_row, 8)
    scales = meta[..., 1:2].reshape(out_features, blocks_per_row, 8)
    return torch.cat([d_plane, qs, qh, scales], dim=-1).reshape(-1).contiguous()


def _prepack_iq2_xxs(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ2_XXS")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = packed.reshape(-1).to(torch.uint8)
    blocks = flat.reshape(out_features, blocks_per_row, 66)
    d_plane = blocks[:, :, :2].permute(1, 0, 2).contiguous()
    qs = blocks[:, :, 2:]
    tiled = qs.reshape(rows, _TILE_ROWS, groups, 8)
    q_plane = tiled.permute(0, 2, 1, 3).contiguous()
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def _unpack_iq2_xxs(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ2_XXS")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = _d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(blocks_per_row, out_features, 2).permute(1, 0, 2)
    q_plane = flat[split:].reshape(out_features // _TILE_ROWS, groups, _TILE_ROWS, 8)
    qs = q_plane.permute(0, 2, 1, 3).reshape(out_features, blocks_per_row, 64)
    return torch.cat([d_plane, qs], dim=-1).reshape(-1).contiguous()


def _prepack_iq2_xs(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ2_XS")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = packed.reshape(-1).to(torch.uint8)
    blocks = flat.reshape(out_features, blocks_per_row, 74)
    d_plane = blocks[:, :, :2].permute(1, 0, 2).contiguous()
    qs = blocks[:, :, 2:66]
    scales = blocks[:, :, 66:]
    words = (
        qs.reshape(rows, _TILE_ROWS, groups, 8)
        .permute(0, 2, 1, 3)
        .reshape(rows, groups, _TILE_ROWS * 8)
    )
    strip = (
        scales.reshape(rows, _TILE_ROWS, groups, 1)
        .permute(0, 2, 1, 3)
        .reshape(rows, groups, _TILE_ROWS)
    )
    q_plane = torch.cat([words, strip], dim=-1).contiguous()
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def _unpack_iq2_xs(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ2_XS")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = _d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(blocks_per_row, out_features, 2).permute(1, 0, 2)
    q_plane = flat[split:].reshape(rows, groups, _TILE_ROWS * 9)
    qs_bytes = _TILE_ROWS * 8
    words = (
        q_plane[..., :qs_bytes]
        .reshape(rows, groups, _TILE_ROWS, 8)
        .permute(0, 2, 1, 3)
        .reshape(out_features, blocks_per_row, 64)
    )
    strip = (
        q_plane[..., qs_bytes:]
        .reshape(rows, groups, _TILE_ROWS, 1)
        .permute(0, 2, 1, 3)
        .reshape(out_features, blocks_per_row, 8)
    )
    return torch.cat([d_plane, words, strip], dim=-1).reshape(-1).contiguous()


def _prepack_iq3_xxs(
    packed: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ3_XXS")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = packed.reshape(-1).to(torch.uint8)
    blocks = flat.reshape(out_features, blocks_per_row, 98)
    d_plane = blocks[:, :, :2].permute(1, 0, 2).contiguous()
    indices = blocks[:, :, 2:66]
    signs = blocks[:, :, 66:]
    # Split into an 8B-aligned [16][8] index strip (128 B) followed by a
    # 4B-aligned [16][4] sign-and-scale strip (64 B).
    idx_strip = (
        indices.reshape(rows, _TILE_ROWS, groups, 8)
        .permute(0, 2, 1, 3)
        .reshape(rows, groups, _TILE_ROWS * 8)
    )
    sign_strip = (
        signs.reshape(rows, _TILE_ROWS, groups, 4)
        .permute(0, 2, 1, 3)
        .reshape(rows, groups, _TILE_ROWS * 4)
    )
    q_plane = torch.cat([idx_strip, sign_strip], dim=-1).contiguous()
    return torch.cat([d_plane.reshape(-1), q_plane.reshape(-1)])


def _unpack_iq3_xxs(
    prepacked: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    _check_extents(out_features, in_features, "IQ3_XXS")
    blocks_per_row = in_features // _QK
    groups = in_features // _TILE_VALUES
    rows = out_features // _TILE_ROWS
    flat = prepacked.reshape(-1).to(torch.uint8)
    split = _d_plane_bytes(out_features, in_features)
    d_plane = flat[:split].reshape(blocks_per_row, out_features, 2).permute(1, 0, 2)
    q_plane = flat[split:].reshape(rows, groups, _TILE_ROWS * 12)
    idx_bytes = _TILE_ROWS * 8
    indices = (
        q_plane[..., :idx_bytes]
        .reshape(rows, groups, _TILE_ROWS, 8)
        .permute(0, 2, 1, 3)
        .reshape(out_features, blocks_per_row, 64)
    )
    signs = (
        q_plane[..., idx_bytes:]
        .reshape(rows, groups, _TILE_ROWS, 4)
        .permute(0, 2, 1, 3)
        .reshape(out_features, blocks_per_row, 32)
    )
    return torch.cat([d_plane, indices, signs], dim=-1).reshape(-1).contiguous()


_PREPACKS = {
    "IQ2_S": _prepack_iq2_s,
    "IQ2_XXS": _prepack_iq2_xxs,
    "IQ2_XS": _prepack_iq2_xs,
    "IQ3_XXS": _prepack_iq3_xxs,
}
_UNPACKS = {
    "IQ2_S": _unpack_iq2_s,
    "IQ2_XXS": _unpack_iq2_xxs,
    "IQ2_XS": _unpack_iq2_xs,
    "IQ3_XXS": _unpack_iq3_xxs,
}


def _quant_name(quant_type: int) -> str:
    name = _QUANT_TYPE_NAMES.get(quant_type)
    if name is None:
        raise ValueError(
            f"quant_type {quant_type!r} has no MMB prepacked layout "
            f"(supported: {sorted(_QUANT_TYPE_NAMES.values())})"
        )
    return name


def prepack_mmb_weight(packed_weight: torch.Tensor, quant_type: int) -> torch.Tensor:
    """Permute canonical GGML weight bank `[..., out_features, row_bytes]` to MMB layout `[..., bytes_per_expert]`."""

    name = _quant_name(quant_type)
    out_features = int(packed_weight.shape[-2])
    row_bytes = int(packed_weight.shape[-1])
    block_bytes = _BLOCK_BYTES[name]
    if row_bytes % block_bytes:
        raise ValueError(
            f"{name} weight row is {block_bytes} bytes per {_QK} values. "
            f"Got row_bytes={row_bytes}"
        )
    in_features = row_bytes // block_bytes * _QK
    build = _PREPACKS[name]
    leading = tuple(packed_weight.shape[:-2])
    flat = packed_weight.reshape(-1, out_features, row_bytes)
    packed = torch.stack(
        [
            build(flat[idx], out_features, in_features)
            for idx in range(int(flat.shape[0]))
        ]
    )
    return packed.reshape(*leading, -1).contiguous()


def unpack_mmb_weight(
    prepacked_weight: torch.Tensor,
    quant_type: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Invert `prepack_mmb_weight` from `[..., bytes_per_expert]` back to `[..., out_features, row_bytes]`."""

    name = _quant_name(quant_type)
    unpack = _UNPACKS[name]
    row_bytes = in_features // _QK * _BLOCK_BYTES[name]
    expected = out_features * row_bytes
    leading = tuple(prepacked_weight.shape[:-1])
    flat = prepacked_weight.reshape(-1, expected)
    canonical = torch.stack(
        [
            unpack(flat[idx], out_features, in_features)
            for idx in range(int(flat.shape[0]))
        ]
    )
    return canonical.reshape(*leading, out_features, row_bytes).contiguous()
