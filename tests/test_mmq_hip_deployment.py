"""The HIP deployment catalog is the single source of truth for selection."""

from dataclasses import replace

import pytest

from tools.mmq_bundle_wrapper_source import (
    DenseBackwardConfig,
    ForwardConfig,
    ForwardKind,
    GroupedBackwardConfig,
    GroupedBackwardKind,
    QuantType,
)
from tools.mmq_deployment_cases import public_deployment_cases
from tools.mmq_hip_deployment import (
    SPLIT_K_REDUCE_SYMBOL,
    GroupedForwardKernel,
    HipKernel,
    RoutedKernel,
    deployment_table,
    kernel_inventory,
    routed_table,
    select_grouped_forward_kernel,
    select_hip_kernel,
    select_routed_kernel,
)
from tools.mmq_hip_kernel_spec import hip_kernel_specs, retained_symbols

_CATALOGUED_OPERATIONS = (
    "OrdinaryForward",
    "OrdinaryBackward",
    "FixedGroupedForward",
    "FixedGroupedBackward",
)

_ROUTED_OPERATIONS = (
    "GroupedForward",
    "GroupedForwardPair",
    "GroupedBackward",
    "GroupedBackwardPair",
)


def test_every_deployed_key_derives_a_launch_configuration() -> None:
    """Every deployed key must satisfy its body's tiling contract.

    A full-tile body writes whole result tiles, so a key whose row count,
    result width or contraction does not divide by the body's tiles faults
    instead of clipping. The launch configuration derives the grid and is
    where that is rejected (`m_tiles_per_wave = 3` was such a geometry).
    """

    for (operation, quant_type, m, n, k), symbol in deployment_table().items():
        if operation not in ("OrdinaryBackward", "OrdinaryForward"):
            continue
        kernel = select_hip_kernel(operation, quant_type, m, n, k)
        assert kernel.symbol == symbol
        try:
            kernel.launch_configuration(m, n, k)
        except ValueError as error:  # pragma: no cover - failure path
            raise AssertionError(
                f"{symbol} cannot launch key {operation} {quant_type} "
                f"M={m}, N={n}, K={k}: {error}"
            ) from error


_ROUTED_SYMBOL_PREFIXES = {
    "GroupedForward": "grouped_fwd_",
    "GroupedForwardPair": "grouped_fwd_",
    "GroupedBackward": "grouped_bwd_",
    "GroupedBackwardPair": "grouped_bwd_",
}


def _routed_cases() -> list:
    return [
        case
        for case in public_deployment_cases()
        if case.operation in _ROUTED_OPERATIONS
    ]


def _public_keys() -> set[tuple[str, str, int, int, int]]:
    keys = set()
    for case in public_deployment_cases():
        if case.operation not in _CATALOGUED_OPERATIONS:
            continue
        keys.add(
            (
                case.operation,
                case.quant_type,
                case.rows,
                case.out_features,
                case.in_features,
            )
        )
    return keys


def test_catalog_keys_cover_the_public_keys() -> None:
    missing = _public_keys() - set(deployment_table())
    assert not missing, f"public keys without a deployed kernel: {sorted(missing)}"


def _hip_only_keys() -> set[tuple[str, str, int, int, int]]:
    """Return deployment keys whose shapes have no GGTensile problem key yet.

    The Qwen4-Exp and GatedDeltaNet shapes get HIP kernels first, so they are
    selectable before any GGTensile kernel covers them. Every other deployment
    key must be a public key, and a HIP-only key must still select a built
    kernel for a whole number of 64-row tiles, in either direction.
    """

    return set(deployment_table()) - _public_keys()


def test_extra_catalog_keys_are_hip_only_shapes() -> None:
    inventory = {spec.symbol for spec in hip_kernel_specs()}
    for operation, quant_type, m, n, k in sorted(_hip_only_keys()):
        assert operation in {"OrdinaryForward", "OrdinaryBackward"}
        assert quant_type in {
            "IQ4_NL",
            "IQ4_XS",
            "Q2_0",
            "Q3_K",
            "Q4_0",
            "Q4_K",
            "Q5_0",
            "Q5_K",
            "Q6_K",
            "Q8_0",
        }
        kernel = select_hip_kernel(operation, quant_type, m, n, k)
        assert kernel.symbol in inventory
        assert n % 64 == 0


def test_every_catalogued_symbol_is_a_built_kernel() -> None:
    inventory = {spec.symbol for spec in hip_kernel_specs()}
    for key, symbol in sorted(deployment_table().items()):
        assert symbol in inventory, f"{key} selects unbuilt kernel {symbol}"


def test_every_public_key_selects_a_built_kernel() -> None:
    inventory = {spec.symbol for spec in hip_kernel_specs()}
    for operation, quant_type, m, n, k in sorted(_public_keys()):
        kernel = select_hip_kernel(operation, quant_type, m, n, k)
        assert kernel.symbol in inventory


def test_every_ordinary_key_selects_a_body_of_its_own_direction() -> None:
    """A key may only deploy a body built for its operation and quant type.

    The deployment table is edited by campaigns that touch many keys at once, and
    a forward key carrying a backward symbol (or the other way round) still
    derives a launch configuration, so nothing downstream rejects it. This pins
    the pairing that a crossed edit breaks.
    """

    directions = {"OrdinaryBackward": "_bwd_", "OrdinaryForward": "_fwd_"}
    inventory = kernel_inventory()
    crossed = []
    for key, symbol in deployment_table().items():
        operation, quant_type = key[0], key[1]
        if operation not in directions:
            continue
        spec = inventory.get(symbol)
        if spec is None:
            crossed.append((key, symbol, "not built"))
            continue
        config = spec.config
        if operation == "OrdinaryForward" and not isinstance(config, ForwardConfig):
            crossed.append((key, symbol, type(config).__name__))
            continue
        if operation == "OrdinaryBackward" and not isinstance(
            config, DenseBackwardConfig
        ):
            crossed.append((key, symbol, type(config).__name__))
            continue
        if not isinstance(config, ForwardConfig | DenseBackwardConfig):
            crossed.append((key, symbol, type(config).__name__))
            continue
        deployed_quant = config.quant_type
        if deployed_quant is None or deployed_quant.name != quant_type:
            crossed.append((key, symbol, f"quant {deployed_quant}"))
        if directions[operation] not in symbol:
            crossed.append((key, symbol, "direction"))
    assert not crossed


def test_unknown_key_fails_closed() -> None:
    with pytest.raises(ValueError, match="no deployed HIP kernel"):
        select_hip_kernel("OrdinaryForward", "Q4_K", 7, 512, 2048)


def test_dense_forward_launch_geometry_follows_the_kernel_config() -> None:
    kernel = select_hip_kernel("OrdinaryForward", "Q4_K", 2048, 512, 2048)
    grid, block, shared = kernel.launch_configuration(2048, 512, 2048)
    assert grid == (8, 16, 1)
    assert block == (32, 4, 1)
    assert shared == 38_400

    small = select_hip_kernel("OrdinaryForward", "Q8_0", 32, 129280, 4096)
    assert small.symbol.endswith("j64_bounded")
    grid, block, shared = small.launch_configuration(32, 129280, 4096)
    assert grid == (2020, 1, 1)
    assert block == (32, 4, 1)
    assert shared == 28_928


def test_fixed_grouped_selection_uses_the_narrow_row_tile() -> None:
    backward = select_hip_kernel("FixedGroupedBackward", "Q8_0", 2048, 1024, 4096)
    assert backward.fixed_m_tile() == 192


def test_the_fixed_group_family_derives_its_geometry() -> None:
    """The fixed-group launch is the last one that used a kernel specification.

    Its grid used to come from the GGTensile spec of the deployed instance, and
    the values here are the ones that spec derives: a J64 tile across the written
    features and the tokens, one grid plane per group, and the four-wave
    workgroup.
    """

    forward = select_hip_kernel("FixedGroupedForward", "Q8_0", 2048, 1024, 4096)
    grid, block, shared = forward.launch_configuration(2048, 1024, 4096)
    assert grid == (16, 32, 8)
    assert block == (32, 4, 1)
    assert shared == 28_928

    backward = select_hip_kernel("FixedGroupedBackward", "Q8_0", 2048, 1024, 4096)
    grid, block, shared = backward.launch_configuration(2048, 1024, 4096)
    assert grid == (32, 16, 8)
    assert block == (32, 4, 1)
    assert shared == 0


def test_launch_configuration_rejects_a_non_launch_kernel() -> None:
    """The reduction helper and the task setup are not launchable problems."""

    inventory = kernel_inventory()
    with pytest.raises(ValueError, match="no derived launch configuration"):
        HipKernel(
            SPLIT_K_REDUCE_SYMBOL, inventory[SPLIT_K_REDUCE_SYMBOL]
        ).launch_configuration(2048, 1024, 4096)


def test_grouped_forward_rules_select_only_built_kernels() -> None:
    inventory = kernel_inventory()
    families: dict[tuple[str, int, int], list[tuple[int, str]]] = {}
    for kernel in routed_table():
        if kernel.operation != "GroupedForward":
            continue
        assert kernel.symbol in inventory, (
            f"{kernel.quant_type} selects unbuilt kernel {kernel.symbol}"
        )
        families.setdefault(
            (kernel.quant_type, kernel.out_features, kernel.in_features), []
        ).append((kernel.value or 0, kernel.symbol))
    for key, rules in families.items():
        assert rules[-1][0] == 0, f"{key} has no unconditional default rule"
        defaults = {symbol for value, symbol in rules if value == 0}
        assert len(defaults) == 1
        assert defaults.isdisjoint({symbol for value, symbol in rules if value != 0}), (
            f"{key} reuses its default body in a conditional rule"
        )


def test_the_catalog_holds_exactly_the_deployed_bodies() -> None:
    """The catalog is the deployment's build table, not an evidence archive.

    A body enters the catalog when a screen needs it and leaves again once its
    measurement is written down: the record keeps the symbol and the numbers,
    and the catalog keeps only bodies a deployment references. Equality here is
    what makes `hip_deployment.json` the single source of truth for which
    kernels exist - while a screen is running it is expected to fail with the
    candidate named, and that candidate is dropped before the change lands.
    """

    catalog = {spec.symbol for spec in hip_kernel_specs()}
    retained = set(retained_symbols())
    extra = sorted(catalog - retained)
    missing = sorted(retained - catalog)
    assert not missing, (
        f"the deployment names bodies the catalog does not build: {missing}"
    )
    assert not extra, (
        "the catalog holds bodies no deployment references. A screened-out "
        f"candidate belongs in its experiment record, not the catalog: {extra}"
    )


def test_paired_forward_rules_deploy_only_fused_bank_bodies() -> None:
    """A routed paired forward names one fused body, never a single projection.

    The operation used to be two launches of a single-projection kernel, and a
    rule that names such a kernel resolves a kernel that computes one bank.
    The deployment refuses it now. This pins the catalogued rules to the fused
    form so the failure is caught at the rule rather than at generation.
    """

    rules = [c for c in routed_table() if c.operation == "GroupedForwardPair"]
    assert rules
    inventory = kernel_inventory()
    for kernel in rules:
        config = inventory[kernel.symbol].config
        assert isinstance(config, ForwardConfig)
        assert config.pair_bank, (
            f"{kernel.quant_type} paired forward deploys {kernel.symbol}, "
            "which is not catalogued as a fused paired bank body"
        )


def test_every_routed_symbol_is_a_built_kernel() -> None:
    inventory = {spec.symbol for spec in hip_kernel_specs()}
    for kernel in routed_table():
        assert kernel.symbol in inventory, (
            f"{kernel.key} selects unbuilt kernel {kernel.symbol}"
        )


def test_routed_families_cover_the_public_routed_keys() -> None:
    """Every public routed key is catalogued, and every extra family declares rows.

    The routed table started as a mirror of the GGTensile-only public route set.
    A HIP-only routed family (the Qwen3.8 Q2_0 experts) is catalogued as well.
    It is admissible exactly when it declares the aggregate row counts it is
    deployed for, because those rows are the records the resolution materializes.
    """

    catalogued = {kernel.key for kernel in routed_table()}
    public = {
        (case.operation, case.quant_type, case.out_features, case.in_features)
        for case in _routed_cases()
    }
    assert public <= catalogued
    for kernel in routed_table():
        if kernel.key in public:
            continue
        assert kernel.rows, f"HIP-only routed family {kernel.key} must declare its rows"


def test_routed_rules_shape_and_defaults_are_consistent() -> None:
    families: dict[tuple[str, str, int, int], list[RoutedKernel]] = {}
    for kernel in routed_table():
        families.setdefault(kernel.key, []).append(kernel)
    for key, rules in families.items():
        assert rules, key
        for rule in rules:
            assert rule.symbol.startswith(_ROUTED_SYMBOL_PREFIXES[key[0]]), rule
            if rule.when == "always":
                assert rule.value is None, rule
            else:
                assert rule.value is not None and rule.value > 0, rule
        if all(rule.when == "rows_eq" for rule in rules):
            assert len({rule.value for rule in rules}) == len(rules), key
        assert [rule.when for rule in rules].count("always") <= 1, key


def test_every_public_routed_case_selects_a_built_kernel() -> None:
    inventory = {spec.symbol for spec in hip_kernel_specs()}
    for case in _routed_cases():
        choice = select_routed_kernel(
            case.operation,
            case.quant_type,
            case.out_features,
            case.in_features,
            case.rows,
            256,
        )
        assert choice.symbol in inventory, (
            f"{case.name} selects unbuilt kernel {choice.symbol}"
        )


def test_paired_kernels_carry_their_tile() -> None:
    for kernel in routed_table():
        if kernel.operation == "GroupedBackwardPair":
            # The task tile a paired backward rule was tuned with: 64- and
            # 128-row bodies are the four-wave shapes, 256 the eight-wave one.
            assert kernel.tile in {64, 128, 256}, kernel
        if kernel.operation == "GroupedForwardPair" and kernel.quant_type == "IQ2_XXS":
            assert kernel.tile in {64, 80}, kernel


def test_backward_stage_handoff_knobs_are_wired_only_where_they_were_screened() -> None:
    """Both barrier-free bodies were measured and lost, so they stay guarded.

    A wave-private stage decodes four times the tile, and a column-private wave
    reads the whole task row range for one column tile: the first cost the
    decode, the second the activation traffic, and both came out slower than
    the barrier they remove.
    """

    generic = GroupedBackwardConfig(
        kind=GroupedBackwardKind.GENERIC_ROW_TASK,
        decoder="q4_k_g4",
        n_tiles=4,
        stages=2,
        k_stage=32,
        m_tiles=2,
        skip_inactive=True,
        lds_padding=8,
        threads=128,
    )
    assert generic.private_tiles is False
    with pytest.raises(ValueError, match="private stage has no barrier"):
        replace(generic, private_tiles=True, a_before_barrier=True)
    with pytest.raises(ValueError, match="two buffers"):
        replace(generic, private_tiles=True, stages=3)
    with pytest.raises(ValueError, match="single body"):
        replace(
            generic,
            kind=GroupedBackwardKind.GENERIC_PAIR_TASK,
            private_tiles=True,
        )
    with pytest.raises(ValueError, match="four waves, eight row tiles"):
        replace(generic, column_private=True)
    assert replace(generic, m_tiles=8, column_private=True).column_private


def test_forward_knobs_that_are_only_wired_for_one_kind_are_refused() -> None:
    """The hoisted targets for the sixteen-value layouts read the metadata.

    A fragment-activation workspace keeps only the four scales of each token on
    the LDS strip, so pairing the two silently decodes the wrong scales: the
    screened kernel reported an error of one against the dequantized product.
    The config refuses the combination instead.
    """

    for quant_type in ("IQ2_S", "IQ2_XXS", "Q3_K", "Q6_K"):
        with pytest.raises(ValueError, match="fragment-activation"):
            kind = ForwardKind.GROUPED_SERIAL
            ForwardConfig(
                kind=kind,
                quant_type=QuantType[quant_type],
                j=64,
                nrows_weight=2048,
                blocks_per_weight_row=2,
                hoisted_epilogue=True,
                fragment_activation=True,
            )
    with pytest.raises(ValueError, match="SRAM stride pad"):
        ForwardConfig(
            kind=ForwardKind.GROUPED_SERIAL,
            quant_type=QuantType.IQ2_S,
            j=64,
            nrows_weight=2048,
            blocks_per_weight_row=2,
            sram_pad=8,
        )
    # The one-byte and K-quant hoisted targets take the metadata strip as an
    # argument, so the combination stays available where it is correct.
    config = ForwardConfig(
        kind=ForwardKind.GROUPED_SERIAL,
        quant_type=QuantType.Q4_K,
        j=64,
        nrows_weight=2048,
        blocks_per_weight_row=2,
        hoisted_epilogue=True,
        fragment_activation=True,
    )
    assert config.hoisted_epilogue and config.fragment_activation


def test_grouped_forward_policy_fails_closed() -> None:
    with pytest.raises(ValueError, match="no deployed HIP routed kernel"):
        select_grouped_forward_kernel("Q6_K", 2048, 512, 16_384, 256)
    with pytest.raises(ValueError, match="no deployed HIP routed kernel"):
        select_grouped_forward_kernel("Q4_K", 1024, 512, 16_384, 256)
    with pytest.raises(ValueError, match="at least one route entry"):
        select_grouped_forward_kernel("Q4_K", 2048, 512, 16_384, 0)
    kernel = select_grouped_forward_kernel("Q4_K", 2048, 512, 16_384, 256)
    with pytest.raises(ValueError, match="at least one route entry"):
        kernel.launch_configuration(2048, 0)


def test_grouped_forward_lds_tracks_the_deployed_tile_shape() -> None:
    """The dynamic request follows the compact, fragment and tail layouts.

    A request that does not track the tile's own layout silently costs
    workgroups: the compact Q2_K tile halved its stride while the helper kept
    pricing the full row, which left the body four workgroups where its
    registers allow six.
    """

    inventory = kernel_inventory()
    expected = {
        "grouped_fwd_serial_q2_k_n4096_k2048_j32": 14_976,
        "grouped_fwd_serial_q2_k_n4096_k2048_j32_j16": 14_976,
        "grouped_fwd_serial_iq2_s_n2048_k512_j64_j32_frag": 22_784,
        "grouped_fwd_serial_q2_0_n2560_k640_j64_j32_j16_frag": 20_736,
    }
    for symbol, lds_bytes in expected.items():
        kernel = GroupedForwardKernel(symbol, inventory[symbol])
        assert kernel.lds_bytes == lds_bytes, symbol
