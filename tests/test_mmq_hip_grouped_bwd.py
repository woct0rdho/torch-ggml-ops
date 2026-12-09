import re
from pathlib import Path

import pytest
import torch

from tools.mmq_bundle_wrapper_source import render_wrapper
from tools.mmq_hip_deployment import routed_table, select_routed_kernel
from tools.mmq_hip_grouped_bwd import (
    _SYMBOL_SPECS,
    InstalledGroupedBackwardKernel,
    InstalledGroupedBackwardRowTaskKernel,
)
from tools.mmq_hip_grouped_pair_bwd import InstalledGroupedBackwardPairRowTaskKernel
from tools.mmq_hip_kernel_spec import hip_kernel_specs
from tools.mmq_launch_plan import hip_plan
from tools.mmq_ownership import Ownership
from tools.mmq_runtime import HIPRuntimeError, _resolve_code_object, find_kernel


@pytest.mark.parametrize(
    ("quant_type", "out_features", "in_features", "rows", "route_entries", "symbol"),
    (
        (
            "Q2_K",
            4096,
            2048,
            12_288,
            256,
            "grouped_bwd_row_task_q2_k_n4096_k2048_mt128_nt64_s2_q2_k_g4_abar_pad8_skip",
        ),
        (
            "Q4_K",
            2048,
            512,
            16_384,
            8,
            "grouped_bwd_row_task_q4_k_n2048_k512_mt128_nt64_s2_q4_k_g4_abar_pad8_skip",
        ),
        (
            "Q5_K",
            2048,
            512,
            16_384,
            8,
            "grouped_bwd_row_task_q5_k_n2048_k512_mt128_nt64_s2_q5_k_g4_abar_pad8_skip",
        ),
        (
            "IQ2_S",
            2048,
            512,
            16_384,
            8,
            "grouped_bwd_row_task_iq2_s_n2048_k512_mt128_nt64_s2_iq2_s_abar_pad8_skip",
        ),
    ),
)
def test_standalone_backward_kernel_follows_the_deployed_rules(
    quant_type: str,
    out_features: int,
    in_features: int,
    rows: int,
    route_entries: int,
    symbol: str,
) -> None:
    choice = select_routed_kernel(
        "GroupedBackward",
        quant_type,
        out_features,
        in_features,
        rows,
        route_entries,
    )
    assert choice.symbol == symbol
    plan = hip_plan(
        "GroupedBackward",
        quant_type,
        rows,
        out_features,
        in_features,
        route_entries=route_entries,
    )
    assert plan.symbol == symbol
    if plan.ownership is Ownership.DEVICE_ROW_TASKS:
        kernel = InstalledGroupedBackwardRowTaskKernel(symbol)
        assert kernel.spec.symbol == symbol
        assert (kernel.spec.out_features, kernel.spec.in_features) == (
            out_features,
            in_features,
        )
        return
    spec = _SYMBOL_SPECS[symbol]
    assert (spec.out_features, spec.in_features) == (out_features, in_features)
    assert spec.packed_row_bytes > 0


@pytest.mark.parametrize(
    ("quant_type", "out_features", "in_features", "rows"),
    (
        ("Q6_K", 2048, 512, 16_384),
        ("Q4_K", 1024, 512, 16_384),
    ),
)
def test_standalone_backward_kernel_rejects_invalid_dispatch(
    quant_type: str, out_features: int, in_features: int, rows: int
) -> None:
    with pytest.raises(ValueError, match="no deployed HIP routed kernel"):
        select_routed_kernel(
            "GroupedBackward", quant_type, out_features, in_features, rows, 256
        )
    with pytest.raises(HIPRuntimeError, match="no standalone grouped-backward kernel"):
        InstalledGroupedBackwardKernel("not_a_kernel_symbol")


def test_standalone_backward_kernel_resolves_directory_and_file(
    tmp_path: Path,
) -> None:
    symbol = "kernel_symbol"
    artifact = tmp_path / "hip_kernels" / f"{symbol}.hsaco"
    artifact.parent.mkdir()
    artifact.write_bytes(b"test")

    assert find_kernel(symbol, tmp_path) == artifact
    assert find_kernel(symbol, artifact) == artifact
    assert _resolve_code_object(tmp_path, symbol) == artifact

    with pytest.raises(HIPRuntimeError, match="does not contain"):
        _resolve_code_object(tmp_path, "missing_symbol")


def test_hip_kernel_spec_is_separate_and_complete() -> None:
    specs = hip_kernel_specs()
    assert len({spec.symbol for spec in specs}) == len(specs)


def test_standalone_backward_kernel_rejects_cpu_launch() -> None:
    kernel = InstalledGroupedBackwardKernel.__new__(InstalledGroupedBackwardKernel)
    kernel.spec = _SYMBOL_SPECS["grouped_bwd_single_q4_k_n2048_k512_mt64_nt64"]
    tensors = [
        torch.empty((16, kernel.spec.out_features), dtype=torch.bfloat16),
        torch.empty(
            (256, kernel.spec.out_features, kernel.spec.packed_row_bytes),
            dtype=torch.uint8,
        ),
        torch.empty((16, kernel.spec.in_features), dtype=torch.bfloat16),
        torch.empty(8, dtype=torch.int64),
        torch.empty(8, dtype=torch.int32),
    ]

    with pytest.raises(HIPRuntimeError, match="contiguous HIP"):
        kernel.launch(*tensors, stream=0)


def _body_definitions() -> dict[str, set[str]]:
    root = Path(__file__).resolve().parents[1] / "csrc"
    headers = [*(root / "ck").glob("*.cuh"), root / "mmq_core.cuh"]
    return {
        header.name: set(re.findall(r"\b(\w+)\s*[(<]", header.read_text()))
        for header in sorted(headers)
    }


def test_generated_kernels_include_the_header_that_defines_their_body() -> None:
    definitions = _body_definitions()
    for spec in hip_kernel_specs():
        source = render_wrapper(spec.symbol, spec.config)
        headers = re.findall(r'#include "([^"]+)"', source)
        if not headers:
            continue
        bodies = set(
            re.findall(
                r"(?:torch_ggml_ops::ck::)?"
                r"((?:grouped_mmq_|fixed_grouped_|dense_mmq_|quantize_)\w*_body)\s*[(<]",
                source,
            )
        )
        assert bodies, spec.symbol
        assert len(headers) == 1, (spec.symbol, headers)
        header = Path(headers[0]).name
        assert header in definitions, (spec.symbol, header)
        assert bodies <= definitions[header], (
            spec.symbol,
            header,
            bodies - definitions[header],
        )


def test_row_task_column_tiles_cover_their_deployed_width() -> None:
    """Every declared column tile must divide the width it is launched over.

    The width comes from the routed deployment rather than from a class
    constant: one quant type can be deployed at two geometries (IQ2_XXS is a
    2048x4096 DeepSeek pair and a 512x2048 Qwen pair), and the grid is
    `in_features / column_tile` at launch time.
    """

    widths = {
        rule.symbol: rule.in_features
        for rule in routed_table()
        if rule.operation == "GroupedBackwardPair"
    }
    for symbol, tile in InstalledGroupedBackwardPairRowTaskKernel.COLUMN_TILES.items():
        assert symbol in widths, f"{symbol} is not a deployed paired-backward body"
        assert tile > 0, symbol
        assert widths[symbol] % tile == 0, (symbol, tile, widths[symbol])

    single_widths = {
        rule.symbol: rule.in_features
        for rule in routed_table()
        if rule.operation == "GroupedBackward"
    }
    single_tiles = getattr(InstalledGroupedBackwardRowTaskKernel, "COLUMN_TILES", {})
    for symbol, tile in single_tiles.items():
        assert tile > 0, symbol
        if symbol in single_widths:
            assert single_widths[symbol] % tile == 0, (symbol, tile)
