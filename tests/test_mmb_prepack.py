"""The MMB prepack is a byte permutation: no extra bytes and no extra error.

Every format the category deploys is checked the same way: the same bytes, the
exact inverse, and one contiguous tile span per direction.
"""

import torch

from tools.mmb_kernels import mmb_catalog, select_mmb_kernel
from tools.mmb_prepack import (
    IQ2_S_BLOCK_BYTES,
    IQ2_XS_BLOCK_BYTES,
    IQ2_XS_TILE_BYTES,
    IQ2_XS_TILE_ROW_BYTES,
    IQ2_XXS_BLOCK_BYTES,
    IQ2_XXS_TILE_ROW_BYTES,
    IQ3_XXS_BLOCK_BYTES,
    IQ3_XXS_TILE_BYTES,
    IQ3_XXS_TILE_ROW_BYTES,
    MMB_TILE_BYTES,
    QK_IQ2_S,
    QK_IQ3_XXS,
    backward_rows,
    d_plane_bytes,
    forward_rows,
    iq2_s_prepacked_shape,
    prepack_experts,
    prepack_iq2_s,
    prepack_iq2_xs,
    prepack_iq2_xxs,
    prepack_iq3_xxs,
    prepacked_bytes,
    tile,
    unpack_iq2_s,
    unpack_iq2_xs,
    unpack_iq2_xxs,
    unpack_iq3_xxs,
)
from tools.mmq_bundle_wrapper_source import render_wrapper
from tools.mmq_hip_kernel_spec import mmb_config


def _random_blocks(experts: int, out_features: int, in_features: int) -> torch.Tensor:
    blocks = out_features * in_features // QK_IQ2_S
    return torch.randint(
        0,
        256,
        (experts, blocks * IQ2_S_BLOCK_BYTES),
        dtype=torch.uint8,
    )


def test_prepack_preserves_every_byte() -> None:
    out_features, in_features = 2048, 512
    canonical = _random_blocks(1, out_features, in_features)[0]
    packed = prepack_iq2_s(canonical, out_features, in_features)
    assert packed.numel() == canonical.numel()
    assert packed.numel() == prepacked_bytes(1, out_features, in_features, "IQ2_S")
    assert not torch.equal(packed, canonical)


def test_prepack_round_trips_exactly() -> None:
    out_features, in_features = 2048, 512
    canonical = _random_blocks(1, out_features, in_features)[0]
    packed = prepack_iq2_s(canonical, out_features, in_features)
    restored = unpack_iq2_s(packed, out_features, in_features)
    assert torch.equal(restored, canonical)


def test_prepack_is_its_own_permutation_per_expert() -> None:
    out_features, in_features = 2048, 512
    bank = _random_blocks(4, out_features, in_features)
    packed = prepack_experts(bank, out_features, in_features, "IQ2_S")
    assert tuple(packed.shape) == (
        4,
        prepacked_bytes(1, out_features, in_features, "IQ2_S"),
    )
    for expert in range(4):
        assert torch.equal(
            unpack_iq2_s(packed[expert], out_features, in_features), bank[expert]
        )
    assert not torch.equal(packed[0], packed[1])


def _random_xxs_blocks(experts: int, out_features: int, in_features: int):
    blocks = out_features * in_features // QK_IQ2_S
    return torch.randint(
        0, 256, (experts, blocks * IQ2_XXS_BLOCK_BYTES), dtype=torch.uint8
    )


def test_the_iq2_xxs_prepack_preserves_every_byte_and_round_trips() -> None:
    out_features, in_features = 512, 2048
    canonical = _random_xxs_blocks(1, out_features, in_features)[0]
    packed = prepack_iq2_xxs(canonical, out_features, in_features)
    assert packed.numel() == canonical.numel()
    assert packed.numel() == prepacked_bytes(1, out_features, in_features, "IQ2_XXS")
    assert torch.equal(unpack_iq2_xxs(packed, out_features, in_features), canonical)
    # A group of thirty-two values is eight contiguous bytes in this format, so
    # the tile row is a copy of one and the prepack is smaller than IQ2_S's.
    assert IQ2_XXS_TILE_ROW_BYTES == 8
    assert prepacked_bytes(1, out_features, in_features, "IQ2_XXS") < (
        prepacked_bytes(1, out_features, in_features, "IQ2_S")
    )


def test_the_prepack_dispatches_on_the_quantization_type() -> None:
    out_features, in_features = 512, 2048
    for quant_type, restore in (
        ("IQ2_S", unpack_iq2_s),
        ("IQ2_XXS", unpack_iq2_xxs),
    ):
        block_bytes = (
            IQ2_S_BLOCK_BYTES if quant_type == "IQ2_S" else IQ2_XXS_BLOCK_BYTES
        )
        bank = torch.randint(
            0,
            256,
            (3, out_features * in_features // QK_IQ2_S * block_bytes),
            dtype=torch.uint8,
        )
        packed = prepack_experts(bank, out_features, in_features, quant_type)
        assert tuple(packed.shape) == (
            3,
            prepacked_bytes(1, out_features, in_features, quant_type),
        )
        for expert in range(3):
            assert torch.equal(
                restore(packed[expert], out_features, in_features), bank[expert]
            )


def test_the_iq3_xxs_prepack_preserves_every_byte_and_round_trips() -> None:
    for out_features, in_features in ((2048, 512), (512, 2048)):
        _check_iq3_xxs_round_trip(out_features, in_features)


def _check_iq3_xxs_round_trip(out_features: int, in_features: int) -> None:
    blocks = out_features * in_features // QK_IQ3_XXS
    canonical = torch.randint(
        0, 256, (blocks * IQ3_XXS_BLOCK_BYTES,), dtype=torch.uint8
    )
    packed = prepack_iq3_xxs(canonical, out_features, in_features)
    assert packed.numel() == canonical.numel()
    assert torch.equal(unpack_iq3_xxs(packed, out_features, in_features), canonical)
    # The group's indices and its sign-and-scale word are gathered from two
    # places in the block, and twelve bytes a row is a multiple of four, so the
    # row needs no split: the tile is one contiguous span.
    assert IQ3_XXS_TILE_ROW_BYTES == 12
    span = tile(packed, out_features, in_features, 16, 32, "IQ3_XXS")
    assert span.numel() == IQ3_XXS_TILE_BYTES == 192


def test_the_iq2_xs_prepack_preserves_every_byte_and_round_trips() -> None:
    for out_features, in_features in ((2048, 512), (512, 2048)):
        _check_iq2_xs_round_trip(out_features, in_features)


def _check_iq2_xs_round_trip(out_features: int, in_features: int) -> None:
    blocks = out_features * in_features // QK_IQ2_S
    canonical = torch.randint(0, 256, (blocks * IQ2_XS_BLOCK_BYTES,), dtype=torch.uint8)
    packed = prepack_iq2_xs(canonical, out_features, in_features)
    assert packed.numel() == canonical.numel()
    assert torch.equal(unpack_iq2_xs(packed, out_features, in_features), canonical)
    # The group's words and its scale byte are gathered from two places in the
    # block, and the tile keeps them apart: sixteen rows of eight, then sixteen
    # scale bytes. That is nine bytes a row, the same count as the block's.
    assert IQ2_XS_TILE_ROW_BYTES == 9
    span = tile(packed, out_features, in_features, 16, 32, "IQ2_XS")
    assert span.numel() == IQ2_XS_TILE_BYTES == 144


def test_a_key_splits_its_batch_range_between_two_rows() -> None:
    """A forward's narrow tile serves the small batch and the wide one the rest."""

    for quant_type in ("IQ2_XXS", "IQ2_XS"):
        small = select_mmb_kernel("GroupedForwardPair", quant_type, 512, 2048, 16384)
        large = select_mmb_kernel("GroupedForwardPair", quant_type, 512, 2048, 65536)
        widest = select_mmb_kernel("GroupedForwardPair", quant_type, 512, 2048, 262144)
        shape_wide = select_mmb_kernel("GroupedForwardPair", quant_type, 512, 2048)
        assert small.row_tile == 64
        assert (large.symbol, widest.symbol) == (
            shape_wide.symbol,
            shape_wide.symbol,
        )
        assert shape_wide.shape_wide
        assert not small.serves(65536)


def test_tile_is_one_contiguous_span_for_both_directions() -> None:
    out_features, in_features = 2048, 512
    canonical = _random_blocks(1, out_features, in_features)[0]
    packed = prepack_iq2_s(canonical, out_features, in_features)
    assert tuple(iq2_s_prepacked_shape(out_features, in_features)) == (
        out_features // 16,
        in_features // 32,
        16,
        10,
    )
    span = tile(packed, out_features, in_features, 16, 32, "IQ2_S")
    assert span.numel() == MMB_TILE_BYTES == 160
    # Both directions read the same bytes.
    assert torch.equal(
        forward_rows(packed, out_features, in_features, 16, 32, "IQ2_S"),
        backward_rows(packed, out_features, in_features, 16, 32, "IQ2_S"),
    )
    # The span is adjacent in the buffer, not gathered.
    offset = span.data_ptr() - packed.data_ptr()
    tile_index = (16 // 16) * (in_features // 32) + (32 // 32)
    assert offset == d_plane_bytes(out_features, in_features) + (
        tile_index * MMB_TILE_BYTES
    )


def test_a_shape_that_does_not_tile_fails_closed() -> None:
    for out_features, in_features in ((2040, 512), (2048, 480)):
        try:
            prepacked_bytes(1, out_features, in_features, "IQ2_S")
        except ValueError:
            continue
        raise AssertionError(f"({out_features}, {in_features}) should not tile")


def test_the_category_names_the_deployed_bodies() -> None:
    catalog = {kernel.symbol: kernel for kernel in mmb_catalog()}
    assert set(catalog) == {
        "grouped_mmb_forward_iq2_s_n2048_k512",
        "grouped_mmb_backward_iq2_s_n2048_k512",
        "grouped_mmb_pair_forward_iq2_s_n512_k2048",
        "grouped_mmb_pair_backward_iq2_s_n512_k2048",
        "grouped_mmb_pair_forward_iq2_xxs_n512_k2048",
        "grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1",
        "grouped_mmb_pair_backward_iq2_xxs_n512_k2048",
        "grouped_mmb_forward_iq2_xs_n2048_k512",
        "grouped_mmb_backward_iq2_xs_n2048_k512",
        "grouped_mmb_pair_forward_iq2_xs_n512_k2048",
        "grouped_mmb_pair_forward_iq2_xs_n512_k2048_mt1",
        "grouped_mmb_pair_backward_iq2_xs_n512_k2048",
        "grouped_mmb_forward_iq3_xxs_n2048_k512",
        "grouped_mmb_backward_iq3_xxs_n2048_k512",
    }
    # Every format the category deploys carries both directions of the shape it
    # serves, at that shape only.
    for quant_type, out_features, in_features in (
        ("IQ2_S", 2048, 512),
        ("IQ2_XS", 2048, 512),
        ("IQ3_XXS", 2048, 512),
    ):
        for operation in ("GroupedForward", "GroupedBackward"):
            selected = select_mmb_kernel(
                operation, quant_type, out_features, in_features
            )
            assert selected.operation == operation
            assert selected.quant_type == quant_type
            # Every deployed row's shape must tile by the prepack's grid.
            assert selected.covers(out_features, in_features)
    for quant_type in ("IQ2_S", "IQ2_XXS", "IQ2_XS"):
        for operation in ("GroupedForwardPair", "GroupedBackwardPair"):
            selected = select_mmb_kernel(operation, quant_type, 512, 2048)
            assert selected.pair
            assert selected.covers(512, 2048)


def test_the_category_fails_closed_off_the_shape() -> None:
    try:
        select_mmb_kernel("GroupedForward", "IQ2_S", 512, 2048)
    except ValueError as error:
        assert "no deployed MMB kernel" in str(error)
        return
    raise AssertionError("an unpacksupported key must fail closed")


def test_the_catalog_layout_reaches_the_rendered_kernel() -> None:
    """A layout knob that is parsed but never rendered is a knob that lies."""

    kernel = select_mmb_kernel("GroupedBackward", "IQ2_S", 2048, 512)
    rendered = render_wrapper(kernel.symbol, mmb_config(kernel))
    # The body's template parameters are positional: the two shaped extents,
    # then the geometry. The last is the A-fragment residency flag, a C++ bool.
    arguments = rendered.split(kernel.body + "<", 1)[1].split(">", 1)[0]
    values = [value.strip() for value in arguments.split(",") if value.strip()]
    assert [int(value) for value in values[:-1]] == [
        kernel.out_features,
        kernel.in_features,
        kernel.stages,
        kernel.k_stage,
        kernel.n_tiles,
        kernel.threads,
        kernel.padding,
        kernel.m_tiles_per_wave,
        kernel.swizzle,
        kernel.grain,
    ]
    assert values[-1] == ("true" if kernel.a_all_k else "false")


def test_the_deployed_rows_carry_the_measured_layout() -> None:
    """The deployed rows carry the geometry and layout their screens chose."""

    forward = select_mmb_kernel("GroupedForward", "IQ2_S", 2048, 512)
    backward = select_mmb_kernel("GroupedBackward", "IQ2_S", 2048, 512)
    assert (forward.stages, forward.k_stage) == (2, 64)
    # Grain 4 is the store width the packed conversion writes: four bytes a
    # store, so the row hash that matches it wins where grain 3 used to.
    assert (forward.swizzle, forward.grain, forward.padding) == (8, 4, 0)
    assert (forward.a_all_k, forward.waves_per_eu) == (True, 2)
    assert (backward.stages, backward.k_stage) == (3, 32)
    assert (backward.swizzle, backward.grain, backward.padding) == (8, 4, 0)
    assert (backward.a_all_k, backward.waves_per_eu) == (True, 2)
    pair_forward = select_mmb_kernel("GroupedForwardPair", "IQ2_S", 512, 2048)
    pair_backward = select_mmb_kernel("GroupedBackwardPair", "IQ2_S", 512, 2048)
    assert (pair_forward.stages, pair_forward.k_stage) == (3, 32)
    assert (pair_forward.swizzle, pair_forward.grain) == (8, 2)
    assert (pair_backward.stages, pair_backward.k_stage) == (2, 32)
    assert (pair_backward.swizzle, pair_backward.grain) == (8, 4)
    # The pair's gradient decodes a whole slot per thread, which the workgroup
    # covers only because it stages two banks: sixty-four slots of each.
    assert pair_backward.row_tile == 128
