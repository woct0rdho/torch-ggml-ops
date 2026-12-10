"""Construct deployed HIP kernels from catalog choices.

`tools.mmq_hip_deployment` owns which body serves a problem. This module owns
how one named body is constructed, so the benchmark, the deployment runner,
and the tests share one construction path for every problem type.
"""

from pathlib import Path

from tools.mmq_hip_grouped_bwd import (
    InstalledGroupedBackwardKernel,
    InstalledGroupedBackwardRowTaskKernel,
)
from tools.mmq_hip_grouped_pair_bwd import (
    InstalledGroupedBackwardPairIQ2SKernel,
    InstalledGroupedBackwardPairIQ2XXSKernel,
    InstalledGroupedBackwardPairQ3KKernel,
)
from tools.mmq_hip_grouped_pair_fwd import (
    InstalledGroupedForwardPairBankKernel,
    InstalledGroupedForwardPairRowTaskKernel,
)
from tools.mmq_runtime import (
    FixedQ81F16D2S6QuantizerModule,
    FixedQ81F16D4S4QuantizerModule,
    FixedQ81F32D4QuantizerModule,
)

_PAIR_BACKWARD_KERNELS = {
    "Q3_K": InstalledGroupedBackwardPairQ3KKernel,
    "IQ2_S": InstalledGroupedBackwardPairIQ2SKernel,
    "IQ2_XXS": InstalledGroupedBackwardPairIQ2XXSKernel,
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


def build_forward_pair_kernel(
    symbol: str,
    out_features: int,
    in_features: int,
    device_row_tasks: bool,
    root: Path | None,
):
    """Build the fused paired grouped-forward kernel of one deployed symbol.

    The ownership selects the class, exactly as it does for the paired backward:
    the route form and the row-task form are two call shapes, not one method with
    two optional banks.
    """

    kernel = (
        InstalledGroupedForwardPairRowTaskKernel
        if device_row_tasks
        else InstalledGroupedForwardPairBankKernel
    )
    return kernel(symbol, out_features, in_features, code_object=root)


def build_backward_kernel(symbol: str, device_row_tasks: bool, root: Path | None):
    """Build the routed single-projection grouped-backward kernel."""

    if device_row_tasks:
        return InstalledGroupedBackwardRowTaskKernel(symbol, root)
    return InstalledGroupedBackwardKernel(symbol, root)


def build_backward_pair_kernel(
    symbol: str, quant_type: str, device_row_tasks: bool, root: Path | None
):
    """Build the paired grouped-backward kernel of one deployed symbol."""

    if device_row_tasks:
        from tools.mmq_hip_grouped_pair_bwd import (
            InstalledGroupedBackwardPairRowTaskKernel,
        )

        return InstalledGroupedBackwardPairRowTaskKernel(symbol, root)
    kernel = _PAIR_BACKWARD_KERNELS.get(quant_type)
    if kernel is None:
        raise ValueError(f"no paired grouped-backward HIP kernel for {quant_type}")
    return kernel(symbol, root)
