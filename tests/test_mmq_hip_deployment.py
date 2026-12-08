"""The HIP deployment catalog is the single source of truth for selection."""

import pytest

from tools.mmq_bundle_wrapper_source import DenseBackwardConfig, ForwardConfig
from tools.mmq_deployment_cases import public_deployment_cases
from tools.mmq_hip_control_spec import hip_control_specs, retained_symbols
from tools.mmq_hip_deployment import (
    SPLIT_K_REDUCE_SYMBOL,
    GroupedForwardControl,
    HipControl,
    RoutedControl,
    control_inventory,
    deployment_table,
    routed_table,
    select_grouped_forward_control,
    select_hip_control,
    select_routed_control,
)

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
        control = select_hip_control(operation, quant_type, m, n, k)
        assert control.symbol == symbol
        try:
            control.launch_configuration(m, n, k)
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
    assert not missing, f"public keys without a deployed control: {sorted(missing)}"


def _hip_only_keys() -> set[tuple[str, str, int, int, int]]:
    """Return deployment keys whose shapes have no GGTensile problem key yet.

    The Qwen4-Exp and GatedDeltaNet shapes get HIP controls first, so they are
    selectable before any GGTensile kernel covers them. Every other deployment
    key must be a public key, and a HIP-only key must still select a built
    control for a whole number of 64-row tiles, in either direction.
    """

    return set(deployment_table()) - _public_keys()


def test_extra_catalog_keys_are_hip_only_shapes() -> None:
    inventory = {spec.symbol for spec in hip_control_specs()}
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
        control = select_hip_control(operation, quant_type, m, n, k)
        assert control.symbol in inventory
        assert n % 64 == 0


def test_every_catalogued_symbol_is_a_built_control() -> None:
    inventory = {spec.symbol for spec in hip_control_specs()}
    for key, symbol in sorted(deployment_table().items()):
        assert symbol in inventory, f"{key} selects unbuilt control {symbol}"


def test_every_public_key_selects_a_built_control() -> None:
    inventory = {spec.symbol for spec in hip_control_specs()}
    for operation, quant_type, m, n, k in sorted(_public_keys()):
        control = select_hip_control(operation, quant_type, m, n, k)
        assert control.symbol in inventory


def test_every_ordinary_key_selects_a_body_of_its_own_direction() -> None:
    """A key may only deploy a body built for its operation and quant type.

    The deployment table is edited by campaigns that touch many keys at once, and
    a forward key carrying a backward symbol (or the other way round) still
    derives a launch configuration, so nothing downstream rejects it. This pins
    the pairing that a crossed edit breaks.
    """

    directions = {"OrdinaryBackward": "_bwd_", "OrdinaryForward": "_fwd_"}
    inventory = control_inventory()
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
    with pytest.raises(ValueError, match="no deployed HIP control"):
        select_hip_control("OrdinaryForward", "Q4_K", 7, 512, 2048)


def test_dense_forward_launch_geometry_follows_the_control_config() -> None:
    control = select_hip_control("OrdinaryForward", "Q4_K", 2048, 512, 2048)
    grid, block, shared = control.launch_configuration(2048, 512, 2048)
    assert grid == (8, 16, 1)
    assert block == (32, 4, 1)
    assert shared == 38_400

    small = select_hip_control("OrdinaryForward", "Q8_0", 32, 129280, 4096)
    assert small.symbol.endswith("j64_bounded")
    grid, block, shared = small.launch_configuration(32, 129280, 4096)
    assert grid == (2020, 1, 1)
    assert block == (32, 4, 1)
    assert shared == 28_928


def test_fixed_grouped_selection_uses_the_narrow_row_tile() -> None:
    backward = select_hip_control("FixedGroupedBackward", "Q8_0", 2048, 1024, 4096)
    assert backward.fixed_m_tile() == 192


def test_the_fixed_group_family_derives_its_geometry() -> None:
    """The fixed-group launch is the last one that used a kernel specification.

    Its grid used to come from the GGTensile spec of the deployed instance, and
    the values here are the ones that spec derives: a J64 tile across the written
    features and the tokens, one grid plane per group, and the four-wave
    workgroup.
    """

    forward = select_hip_control("FixedGroupedForward", "Q8_0", 2048, 1024, 4096)
    grid, block, shared = forward.launch_configuration(2048, 1024, 4096)
    assert grid == (16, 32, 8)
    assert block == (32, 4, 1)
    assert shared == 28_928

    backward = select_hip_control("FixedGroupedBackward", "Q8_0", 2048, 1024, 4096)
    grid, block, shared = backward.launch_configuration(2048, 1024, 4096)
    assert grid == (32, 16, 8)
    assert block == (32, 4, 1)
    assert shared == 0


def test_launch_configuration_rejects_a_non_launch_control() -> None:
    """The reduction helper and the task setup are not launchable problems."""

    inventory = control_inventory()
    with pytest.raises(ValueError, match="no derived launch configuration"):
        HipControl(
            SPLIT_K_REDUCE_SYMBOL, inventory[SPLIT_K_REDUCE_SYMBOL]
        ).launch_configuration(2048, 1024, 4096)


def test_grouped_forward_rules_select_only_built_controls() -> None:
    inventory = control_inventory()
    families: dict[tuple[str, int, int], list[tuple[int, str]]] = {}
    for control in routed_table():
        if control.operation != "GroupedForward":
            continue
        assert control.symbol in inventory, (
            f"{control.quant_type} selects unbuilt control {control.symbol}"
        )
        families.setdefault(
            (control.quant_type, control.out_features, control.in_features), []
        ).append((control.value or 0, control.symbol))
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

    catalog = {spec.symbol for spec in hip_control_specs()}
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

    The operation used to be two launches of a single-projection control, and a
    rule that names such a control resolves a kernel that computes one bank.
    The deployment refuses it now. This pins the catalogued rules to the fused
    form so the failure is caught at the rule rather than at generation.
    """

    rules = [c for c in routed_table() if c.operation == "GroupedForwardPair"]
    assert rules
    inventory = control_inventory()
    for control in rules:
        config = inventory[control.symbol].config
        assert isinstance(config, ForwardConfig)
        assert config.pair_bank, (
            f"{control.quant_type} paired forward deploys {control.symbol}, "
            "which is not catalogued as a fused paired bank body"
        )


def test_every_routed_symbol_is_a_built_control() -> None:
    inventory = {spec.symbol for spec in hip_control_specs()}
    for control in routed_table():
        assert control.symbol in inventory, (
            f"{control.key} selects unbuilt control {control.symbol}"
        )


def test_routed_families_cover_the_public_routed_keys() -> None:
    """Every public routed key is catalogued, and every extra family declares rows.

    The routed table started as a mirror of the GGTensile-only public route set.
    A HIP-only routed family (the Qwen3.8 Q2_0 experts) is catalogued as well.
    It is admissible exactly when it declares the aggregate row counts it is
    deployed for, because those rows are the records the resolution materializes.
    """

    catalogued = {control.key for control in routed_table()}
    public = {
        (case.operation, case.quant_type, case.out_features, case.in_features)
        for case in _routed_cases()
    }
    assert public <= catalogued
    for control in routed_table():
        if control.key in public:
            continue
        assert control.rows, (
            f"HIP-only routed family {control.key} must declare its rows"
        )


def test_routed_rules_shape_and_defaults_are_consistent() -> None:
    families: dict[tuple[str, str, int, int], list[RoutedControl]] = {}
    for control in routed_table():
        families.setdefault(control.key, []).append(control)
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


def test_every_public_routed_case_selects_a_built_control() -> None:
    inventory = {spec.symbol for spec in hip_control_specs()}
    for case in _routed_cases():
        choice = select_routed_control(
            case.operation,
            case.quant_type,
            case.out_features,
            case.in_features,
            case.rows,
            256,
        )
        assert choice.symbol in inventory, (
            f"{case.name} selects unbuilt control {choice.symbol}"
        )


def test_paired_controls_carry_their_tile() -> None:
    for control in routed_table():
        if control.operation == "GroupedBackwardPair":
            # The task tile a paired backward rule was tuned with: 64- and
            # 128-row bodies are the four-wave shapes, 256 the eight-wave one.
            assert control.tile in {64, 128, 256}, control
        if (
            control.operation == "GroupedForwardPair"
            and control.quant_type == "IQ2_XXS"
        ):
            assert control.tile in {64, 80}, control


def test_grouped_forward_policy_fails_closed() -> None:
    with pytest.raises(ValueError, match="no deployed HIP routed control"):
        select_grouped_forward_control("Q6_K", 2048, 512, 16_384, 256)
    with pytest.raises(ValueError, match="no deployed HIP routed control"):
        select_grouped_forward_control("Q4_K", 1024, 512, 16_384, 256)
    with pytest.raises(ValueError, match="at least one route entry"):
        select_grouped_forward_control("Q4_K", 2048, 512, 16_384, 0)
    control = select_grouped_forward_control("Q4_K", 2048, 512, 16_384, 256)
    with pytest.raises(ValueError, match="at least one route entry"):
        control.launch_configuration(2048, 0)


def test_grouped_forward_lds_tracks_the_deployed_tile_shape() -> None:
    """The dynamic request follows the compact, fragment and tail layouts.

    A request that does not track the tile's own layout silently costs
    workgroups: the compact Q2_K tile halved its stride while the helper kept
    pricing the full row, which left the body four workgroups where its
    registers allow six.
    """

    inventory = control_inventory()
    expected = {
        "grouped_fwd_serial_q2_k_n4096_k2048_j32": 14_976,
        "grouped_fwd_serial_q2_k_n4096_k2048_j32_j16": 14_976,
        "grouped_fwd_serial_iq2_s_n2048_k512_j64_j32_frag": 22_784,
        "grouped_fwd_serial_q2_0_n2560_k640_j64_j32_j16_frag": 20_736,
    }
    for symbol, lds_bytes in expected.items():
        control = GroupedForwardControl(symbol, inventory[symbol])
        assert control.lds_bytes == lds_bytes, symbol
