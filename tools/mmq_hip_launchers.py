"""Construct deployed HIP controls from catalog choices.

`tools.mmq_hip_deployment` owns which body serves a problem. This module owns
how one named body is constructed, so the benchmark, the deployment runner,
and the tests share one construction path for every problem type.
"""

from pathlib import Path

from tools.mmq_hip_grouped_bwd import (
    InstalledGroupedBackwardControl,
    InstalledGroupedBackwardRowTaskControl,
)
from tools.mmq_hip_grouped_pair_bwd import (
    InstalledGroupedBackwardPairIQ2SControl,
    InstalledGroupedBackwardPairIQ2XXSControl,
    InstalledGroupedBackwardPairQ3KControl,
)
from tools.mmq_hip_grouped_pair_fwd import InstalledGroupedForwardPairBankControl
from tools.mmq_runtime import (
    FixedQ81F16D2S6QuantizerModule,
    FixedQ81F16D4S4QuantizerModule,
    FixedQ81F32D4QuantizerModule,
)

_PAIR_BACKWARD_CONTROLS = {
    "Q3_K": InstalledGroupedBackwardPairQ3KControl,
    "IQ2_S": InstalledGroupedBackwardPairIQ2SControl,
    "IQ2_XXS": InstalledGroupedBackwardPairIQ2XXSControl,
}


def quantizer_module(operation: str, quant_type: str):
    """Return the installed quantizer module that feeds one deployed case."""

    if quant_type == "Q2_K":
        return FixedQ81F16D2S6QuantizerModule
    if quant_type in {"Q4_K", "Q5_K"} and operation in {
        "OrdinaryForward",
        "GroupedForward",
    }:
        return FixedQ81F16D4S4QuantizerModule
    return FixedQ81F32D4QuantizerModule


def build_forward_pair_control(
    symbol: str, out_features: int, in_features: int, root: Path | None
):
    """Build the fused paired grouped-forward control of one deployed symbol."""

    return InstalledGroupedForwardPairBankControl(
        symbol, out_features, in_features, code_object=root
    )


def build_backward_control(symbol: str, device_row_tasks: bool, root: Path | None):
    """Build the routed single-projection grouped-backward control."""

    if device_row_tasks:
        return InstalledGroupedBackwardRowTaskControl(symbol, root)
    return InstalledGroupedBackwardControl(symbol, root)


def build_backward_pair_control(
    symbol: str, quant_type: str, device_row_tasks: bool, root: Path | None
):
    """Build the paired grouped-backward control of one deployed symbol."""

    if device_row_tasks:
        from tools.mmq_hip_grouped_pair_bwd import (
            InstalledGroupedBackwardPairRowTaskControl,
        )

        return InstalledGroupedBackwardPairRowTaskControl(symbol, root)
    control = _PAIR_BACKWARD_CONTROLS.get(quant_type)
    if control is None:
        raise ValueError(f"no paired grouped-backward HIP control for {quant_type}")
    return control(symbol, root)
