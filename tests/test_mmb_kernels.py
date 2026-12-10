"""The installed MMB bodies agree with the arithmetic they replace.

These are device tests: each one launches the deployed kernel over a real route
bank and compares it with the float32 product of the same route's dequantized
weights, which is the oracle the MMQ records use. They cover both directions of
the single-projection row and both directions of the paired row, because the
pair's two directions are structurally different - the forward serves one
projection per workgroup and writes two outputs, the gradient accumulates both
projections into one.
"""

import torch

from bench.benchmark_data import RouteSelection, prepare_input
from tools.mmb_hip import InstalledMmbKernel, InstalledMmbPairKernel, launch_plan
from tools.mmb_kernels import mmb_catalog, select_mmb_kernel
from tools.mmb_prepack import prepack_experts
from tools.mmq_deployment_cases import DeploymentCase
from tools.mmq_deployment_cases import _key_identity as key_identity
from tools.mmq_hip_row_task import InstalledGroupedRowTaskSetup, RowTaskWorkspace

ROWS = 4096


def _case(operation: str, symbol: str, out_features: int, in_features: int):
    return DeploymentCase(
        operation=operation,
        identity=key_identity(operation, "IQ2_S", ROWS, out_features, in_features),
        symbol=symbol,
        quant_type="IQ2_S",
        rows=ROWS,
        out_features=out_features,
        in_features=in_features,
        families=("qwen",),
        instance=None,
        plan=None,
        implementation="hip",
    )


def _prepare(operation: str, out_features: int, in_features: int):
    spec = select_mmb_kernel(operation, "IQ2_S", out_features, in_features)
    prepared_input = prepare_input(
        _case(operation, spec.symbol, out_features, in_features),
        family="qwen",
        expert_prior="qwen-learned",
        seed=20260824,
        route_vectors=1,
        materialize_baseline=True,
    )
    route_bank = prepared_input.route_bank
    assert route_bank is not None
    return spec, prepared_input.prepared, RouteSelection(route_bank)


def _reference(prepared, route, operation: str) -> list[torch.Tensor]:
    offsets = route.expert_offsets.tolist()
    weights = prepared.logical_weights
    forward = "Forward" in operation
    activations = [prepared.input] if forward else list(prepared.grad_outputs)
    outputs = [
        torch.zeros(
            (
                int(activations[0].shape[0]),
                weights[0].shape[1] if forward else weights[0].shape[2],
            ),
            device=activations[0].device,
            dtype=torch.float32,
        )
        for _ in weights
    ]
    begin = 0
    for expert, end in enumerate(offsets):
        if end > begin:
            for index, weight in enumerate(weights):
                lhs = activations[0 if forward else index].float()[begin:end]
                product = (
                    lhs @ weight[expert].float().transpose(0, 1)
                    if forward
                    else lhs @ weight[expert].float()
                )
                outputs[index][begin:end] += product
        begin = end
    return outputs if forward else [sum(outputs[1:], outputs[0])]


def _nrmse(output: torch.Tensor, reference: torch.Tensor) -> float:
    difference = (output.float() - reference).abs()
    return float(difference.pow(2).mean().sqrt() / reference.pow(2).mean().sqrt())


def _tasks(prepared, route, row_tile: int):
    tasks = RowTaskWorkspace.allocate(
        prepared.input,
        route_entries=int(route.expert_indices.numel()),
        expert_bound=int(prepared.packed_weights[0].shape[0]),
        row_tile=row_tile,
    )
    InstalledGroupedRowTaskSetup().launch(
        route.expert_indices,
        route.expert_offsets,
        tasks,
        stream=torch.cuda.current_stream().cuda_stream,
    )
    return tasks


def _single(operation: str, out_features: int, in_features: int) -> float:
    spec, prepared, selection = _prepare(operation, out_features, in_features)
    forward = "Forward" in operation
    stream = torch.cuda.current_stream().cuda_stream
    bank = prepack_experts(prepared.packed_weights[0], out_features, in_features)
    output = torch.empty(
        ROWS,
        out_features if forward else in_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    with InstalledMmbKernel(spec) as kernel:
        tasks = _tasks(prepared, selection.routes[0], kernel.row_tile)
        kernel.launch(
            prepared.input if forward else prepared.grad_outputs[0],
            bank,
            output,
            tasks,
            stream=stream,
        )
    torch.cuda.synchronize()
    return _nrmse(output, _reference(prepared, selection.routes[0], operation)[0])


def _pair(operation: str, out_features: int, in_features: int) -> list[float]:
    spec, prepared, selection = _prepare(operation, out_features, in_features)
    forward = "Forward" in operation
    stream = torch.cuda.current_stream().cuda_stream
    banks = [
        prepack_experts(weight, out_features, in_features)
        for weight in prepared.packed_weights
    ]
    outputs = (
        [
            torch.empty(ROWS, out_features, device="cuda", dtype=torch.bfloat16)
            for _ in banks
        ]
        if forward
        else [torch.empty(ROWS, in_features, device="cuda", dtype=torch.bfloat16)]
    )
    with InstalledMmbPairKernel(spec) as kernel:
        tasks = _tasks(prepared, selection.routes[0], kernel.row_tile)
        if forward:
            kernel.launch_forward(
                prepared.input,
                banks[0],
                banks[1],
                outputs[0],
                outputs[1],
                tasks,
                stream=stream,
            )
        else:
            kernel.launch_backward(
                prepared.grad_outputs[0],
                prepared.grad_outputs[1],
                banks[0],
                banks[1],
                outputs[0],
                tasks,
                stream=stream,
            )
    torch.cuda.synchronize()
    references = _reference(prepared, selection.routes[0], operation)
    return [
        _nrmse(output, reference)
        for output, reference in zip(outputs, references, strict=True)
    ]


def test_the_forward_row_matches_the_float_product() -> None:
    assert _single("GroupedForward", 2048, 512) < 2.5e-3


def test_the_gradient_row_matches_the_float_product() -> None:
    assert _single("GroupedBackward", 2048, 512) < 2.5e-3


def test_the_paired_forward_writes_both_projections() -> None:
    for error in _pair("GroupedForwardPair", 512, 2048):
        assert error < 2.5e-3


def test_the_paired_gradient_accumulates_both_projections() -> None:
    assert _pair("GroupedBackwardPair", 512, 2048)[0] < 2.5e-3


def test_the_launch_plan_doubles_only_the_paired_forward() -> None:
    """The paired forward's bank is the low bit of the fastest grid axis."""

    single = select_mmb_kernel("GroupedForward", "IQ2_S", 2048, 512)
    pair = select_mmb_kernel("GroupedForwardPair", "IQ2_S", 512, 2048)
    gradient = select_mmb_kernel("GroupedBackwardPair", "IQ2_S", 512, 2048)
    assert launch_plan(single, 7).grid == (2048 // (single.n_tiles * 16), 7, 1)
    assert launch_plan(pair, 7).grid == (2 * 512 // (pair.n_tiles * 16), 7, 1)
    # A fused gradient serves both banks from one workgroup, so its grid is the
    # plain written-axis panel count.
    assert launch_plan(gradient, 7).grid == (2048 // (gradient.n_tiles * 16), 7, 1)


def test_the_category_carries_both_rows_of_both_directions() -> None:
    keys = {
        (kernel.operation, kernel.out_features, kernel.in_features)
        for kernel in mmb_catalog()
    }
    assert keys == {
        ("GroupedForward", 2048, 512),
        ("GroupedBackward", 2048, 512),
        ("GroupedForwardPair", 512, 2048),
        ("GroupedBackwardPair", 512, 2048),
    }
    for kernel in mmb_catalog():
        assert kernel.covers(kernel.out_features, kernel.in_features)
        assert kernel.pair == kernel.operation.endswith("Pair")


def test_the_bench_carries_mmb_as_a_first_class_implementation() -> None:
    """`bench/` times MMB with the same protocol it times HIP with."""

    from bench.benchmark_common import IMPLEMENTATIONS
    from tools.mmb_launch import MmbLauncher, mmb_serves

    assert "mmb" in IMPLEMENTATIONS
    for operation, out_features, in_features in (
        ("GroupedForward", 2048, 512),
        ("GroupedBackward", 2048, 512),
        ("GroupedForwardPair", 512, 2048),
        ("GroupedBackwardPair", 512, 2048),
    ):
        assert mmb_serves(operation, "IQ2_S", out_features, in_features)
    # A key the category does not carry fails closed rather than falling back.
    assert not mmb_serves("GroupedForward", "Q4_K", 2048, 512)
    assert not mmb_serves("GroupedForwardPair", "IQ2_S", 2048, 512)
    assert MmbLauncher.implementation == "mmb"


def test_the_bench_launcher_prepacks_both_pair_banks() -> None:
    """The pair's banks are the two projections, packed once per case."""

    import contextlib

    from tools.mmb_launch import build_mmb_launcher

    spec, prepared, selection = _prepare("GroupedForwardPair", 512, 2048)
    with contextlib.ExitStack() as stack:
        launcher = build_mmb_launcher(
            _case("GroupedForwardPair", spec.symbol, 512, 2048),
            prepared,
            stack=stack,
            route_entries=int(selection.routes[0].expert_indices.numel()),
        )
        assert launcher.symbols == (spec.symbol,)
        assert launcher.row_tile == spec.row_tile
        assert spec.row_tile == spec.threads // 32 * spec.m_tiles_per_wave * 16
        assert len(launcher.banks) == 2
        assert launcher.banks[0].numel() == launcher.banks[1].numel()
        assert launcher.activations[0] is prepared.input
        launch = launcher.prepare_route(selection.routes[0], stack)
        assert launch.tasks is not None
