"""The deployed MMB bodies agree with the arithmetic they replace.

Each row is prepared through the case-scoped launcher `bench/` times - the same
catalog selection, the same prepack, the same row-task bank and the same argument
order - and compared with the float32 product of the same route's dequantized
weights, which is the oracle the MMQ records use. A test that hand-rolled the
launch would agree with itself rather than with the shipped path, which is where
an operand order can go wrong.

The rows cover both directions of both quantization types: the single-projection
pair and the fused pair, because the pair's two directions are structurally
different - the forward serves one projection per workgroup and writes two
outputs, the gradient accumulates both projections into one.
"""

import contextlib
import subprocess
from pathlib import Path

import pytest
import torch

from tools.mmb_deployment import deployed_rows
from tools.mmb_hip_launch import launch_plan
from tools.mmb_kernels import mmb_catalog, select_mmb_kernel
from tools.mmb_launch import build_mmb_launcher
from tools.mmq_deployment_cases import DeploymentCase, key_identity
from tools.mmq_launch import output_tensors
from tools.workload_data import RouteSelection, prepare_input
from tools.workload_prior import PRIOR_FAMILIES, parse_expert_prior
from torch_ggml_ops import deployment_records

ROWS = 4096

# (operation, out_features, in_features, quantization type, route law)
ROWS_UNDER_TEST = (
    ("GroupedForward", 2048, 512, "IQ2_S", "qwen-learned"),
    ("GroupedBackward", 2048, 512, "IQ2_S", "qwen-learned"),
    ("GroupedForwardPair", 512, 2048, "IQ2_S", "qwen-learned"),
    ("GroupedBackwardPair", 512, 2048, "IQ2_S", "qwen-learned"),
    ("GroupedForwardPair", 512, 2048, "IQ2_XXS", "qwen4-35b-learned"),
    ("GroupedBackwardPair", 512, 2048, "IQ2_XXS", "qwen4-35b-learned"),
    ("GroupedForward", 2048, 512, "IQ2_XS", "qwen4-35b-learned"),
    ("GroupedBackward", 2048, 512, "IQ2_XS", "qwen4-35b-learned"),
    ("GroupedForward", 2048, 512, "IQ3_XXS", "qwen4-35b-learned"),
    ("GroupedBackward", 2048, 512, "IQ3_XXS", "qwen4-35b-learned"),
    ("GroupedForwardPair", 512, 2048, "IQ2_XS", "qwen4-35b-learned"),
    ("GroupedBackwardPair", 512, 2048, "IQ2_XS", "qwen4-35b-learned"),
)


def _case(
    operation: str,
    out_features: int,
    in_features: int,
    quant_type: str,
    families: tuple[str, ...],
) -> DeploymentCase:
    return DeploymentCase(
        operation=operation,
        identity=key_identity(operation, quant_type, ROWS, out_features, in_features),
        symbol="",
        quant_type=quant_type,
        rows=ROWS,
        out_features=out_features,
        in_features=in_features,
        families=families,
        instance=None,
        plan=None,
        implementation="hip",
    )


def _reference(prepared, route, operation: str) -> list[torch.Tensor]:
    """Return the float32 product of one route's dequantized weights."""

    offsets = route.expert_offsets.tolist()
    weights = prepared.logical_weights
    forward = "Forward" in operation
    activations = [prepared.input] if forward else list(prepared.grad_outputs)
    width = weights[0].shape[1] if forward else weights[0].shape[2]
    outputs = [
        torch.zeros(
            (int(prepared.input.shape[0]), width),
            device=prepared.input.device,
            dtype=torch.float32,
        )
        for _ in weights
    ]
    begin = 0
    for expert, end in enumerate(offsets):
        if end > begin:
            for index, weight in enumerate(weights):
                left = activations[0 if forward else index][begin:end].float()
                product = (
                    left @ weight[expert].float().transpose(0, 1)
                    if forward
                    else left @ weight[expert].float()
                )
                outputs[index][begin:end] += product
        begin = end
    # The paired gradient accumulates both projections into one output.
    return outputs if forward else [sum(outputs[1:], outputs[0])]


@pytest.mark.parametrize(
    ("operation", "out_features", "in_features", "quant_type", "prior"),
    ROWS_UNDER_TEST,
)
def test_every_deployed_row_matches_the_float_product(
    operation: str,
    out_features: int,
    in_features: int,
    quant_type: str,
    prior: str,
) -> None:
    families = (PRIOR_FAMILIES[parse_expert_prior(prior)],)
    case = _case(operation, out_features, in_features, quant_type, families)
    prepared_input = prepare_input(
        case,
        family=families[0],
        expert_prior=prior,
        seed=0,
        route_vectors=1,
        materialize_baseline=True,
    )
    prepared = prepared_input.prepared
    route_bank = prepared_input.route_bank
    assert route_bank is not None
    route = RouteSelection(route_bank).routes[0]
    with contextlib.ExitStack() as stack:
        launcher = build_mmb_launcher(case, prepared, stack=stack)
        launch = launcher.prepare_route(route, stack)
        outputs = output_tensors(case, launcher.device)
        launch.call(outputs)
        torch.cuda.synchronize()
    references = _reference(prepared, route, operation)
    assert len(outputs) == len(references)
    for output, reference in zip(outputs, references, strict=True):
        error = (output.float() - reference).abs()
        nrmse = float(error.pow(2).mean().sqrt() / reference.pow(2).mean().sqrt())
        assert nrmse < 2.5e-3, f"{operation} {quant_type} nrmse {nrmse:.3e}"


def test_the_launch_plan_doubles_only_the_paired_forward() -> None:
    """The paired forward's bank is the low bit of the fastest grid axis."""

    single = select_mmb_kernel("GroupedForward", "IQ2_S", 2048, 512)
    pair = select_mmb_kernel("GroupedForwardPair", "IQ2_S", 512, 2048)
    gradient = select_mmb_kernel("GroupedBackwardPair", "IQ2_S", 512, 2048)
    assert launch_plan(single, 7).grid == (2048 // (single.n_tiles * 16), 7, 1)
    assert launch_plan(pair, 7).grid == (2 * 512 // (pair.n_tiles * 16), 7, 1)
    assert launch_plan(gradient, 7).grid == (2048 // (gradient.n_tiles * 16), 7, 1)


def test_the_category_carries_both_rows_of_both_directions() -> None:
    keys = {
        (kernel.operation, kernel.quant_type)
        for kernel in mmb_catalog()
        if kernel.deployed
    }
    assert ("GroupedForward", "IQ2_S") in keys
    assert ("GroupedBackward", "IQ2_S") in keys
    assert ("GroupedForwardPair", "IQ2_S") in keys
    assert ("GroupedBackwardPair", "IQ2_S") in keys
    assert ("GroupedForwardPair", "IQ2_XXS") in keys
    assert ("GroupedBackwardPair", "IQ2_XXS") in keys


def test_the_small_batch_row_is_the_narrow_tile() -> None:
    """A batch narrow enough to leave a wide tile's waves idle takes the narrow one."""

    small = select_mmb_kernel("GroupedForwardPair", "IQ2_XXS", 512, 2048, 16384)
    large = select_mmb_kernel("GroupedForwardPair", "IQ2_XXS", 512, 2048, 262144)
    assert small.m_tiles_per_wave == 1
    assert small.row_tile == 64
    assert large.m_tiles_per_wave == 2
    assert large.row_tile == 128
    # Two rows for one key are only legal when their batch ranges do not meet.
    assert small.symbol != large.symbol
    assert not small.serves(262144)


def test_the_generated_tables_are_a_fresh_render_of_the_catalog() -> None:
    """Both sides of the deployment come from the catalog file, unedited."""

    from tools.mmq_deployment_bundle import kernels
    from tools.mmq_deployment_spec import header_text, python_contract_text

    items = kernels()
    rows = [item.mmb for item in items if item.mmb is not None]
    assert [row.symbol for row in rows] == [row.symbol for row in deployed_rows()]
    header = header_text(items)
    contract = python_contract_text(items)
    # The native records and the Python task tiles are one resolution, so a
    # checked-in copy that is not a fresh render is a stale build.
    assert (
        Path("csrc/generated/mmq_bundle_table.cuh").read_text(encoding="utf-8")
        == header
    )
    assert Path(deployment_records.__file__).read_text(encoding="utf-8") == contract
    # A generated table has to survive the formatter untouched, or every build
    # would leave the tree changed.
    for generated in (header, contract):
        formatted = subprocess.run(
            ["ruff", "format", "--check", "--quiet", "-"],
            input=generated,
            text=True,
            capture_output=True,
            check=False,
        )
        if generated is contract:
            assert formatted.returncode == 0, "the generated table is not formatted"
