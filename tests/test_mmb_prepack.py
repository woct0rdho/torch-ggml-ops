"""The MMB prepack is a byte permutation: no extra bytes and no extra error."""

import torch

from tools.mmb_kernels import mmb_catalog, select_mmb_kernel
from tools.mmb_prepack import (
    IQ2_S_BLOCK_BYTES,
    MMB_TILE_BYTES,
    QK_IQ2_S,
    backward_rows,
    d_plane_bytes,
    forward_rows,
    prepack_experts,
    prepack_iq2_s,
    prepacked_bytes,
    prepacked_shape,
    tile,
    unpack_iq2_s,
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
    assert packed.numel() == prepacked_bytes(1, out_features, in_features)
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
    packed = prepack_experts(bank, out_features, in_features)
    assert tuple(packed.shape) == (4, prepacked_bytes(1, out_features, in_features))
    for expert in range(4):
        assert torch.equal(
            unpack_iq2_s(packed[expert], out_features, in_features), bank[expert]
        )
    assert not torch.equal(packed[0], packed[1])


def test_tile_is_one_contiguous_span_for_both_directions() -> None:
    out_features, in_features = 2048, 512
    canonical = _random_blocks(1, out_features, in_features)[0]
    packed = prepack_iq2_s(canonical, out_features, in_features)
    assert tuple(prepacked_shape(out_features, in_features)) == (
        out_features // 16,
        in_features // 32,
        16,
        10,
    )
    span = tile(packed, out_features, in_features, 16, 32)
    assert span.numel() == MMB_TILE_BYTES == 160
    # Both directions read the same bytes.
    assert torch.equal(
        forward_rows(packed, out_features, in_features, 16, 32),
        backward_rows(packed, out_features, in_features, 16, 32),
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
            prepacked_bytes(1, out_features, in_features)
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
    }
    for operation, out_features, in_features in (
        ("GroupedForward", 2048, 512),
        ("GroupedBackward", 2048, 512),
        ("GroupedForwardPair", 512, 2048),
        ("GroupedBackwardPair", 512, 2048),
    ):
        selected = select_mmb_kernel(operation, "IQ2_S", out_features, in_features)
        assert selected.operation == operation
        assert selected.pair == operation.endswith("Pair")
        # Every deployed row's shape must tile by the prepack's micro-grid.
        assert selected.covers(out_features, in_features)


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
    assert (forward.swizzle, forward.grain, forward.padding) == (16, 3, 0)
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
