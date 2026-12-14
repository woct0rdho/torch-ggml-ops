"""GPU and CLI invariant tests for generalized GGTensile contracts and lowerings."""

import contextlib
import copy
import itertools
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from tools.case_data import RouteData, prepare_correctness_case
from tools.cases import Case
from tools.correctness import assert_external_reference, external_reference
from tools.direct_launcher import (
    DirectLauncher,
    HIPModule,
    allocate_outputs,
    quantize_activations,
)
from tools.ggtensile.campaign import load_catalog
from tools.ggtensile.family_registry import (
    emission_plan_for_instance,
    instance_name,
    mapping_for_instance,
    parse_instance,
)
from tools.ggtensile.toolchain import Toolchain
from tools.launch_plan import plan_for_ggtensile_instance
from tools.schema import Operation, ProblemKey

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "tools/ggtensile/configs"


def _clone_mapping(instance: Any) -> dict[str, Any]:
    return copy.deepcopy(mapping_for_instance(instance))


def _build_and_run_gpu(
    tmp_path: Path,
    operation: Operation,
    instance,
    case: Case,
    *,
    experts: int | None = None,
    route_sizes: tuple[int, ...] | None = None,
    repeats: int = 1,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | tuple[torch.Tensor, ...]]:
    device = torch.device("cuda")
    symbol = instance_name(instance)
    plan = emission_plan_for_instance(instance)
    s_path = tmp_path / f"{symbol}.s"
    o_path = tmp_path / f"{symbol}.o"
    hsaco = tmp_path / f"{symbol}.hsaco"
    s_path.write_text(plan.render(), encoding="utf-8")
    toolchain = Toolchain.discover()
    toolchain.assemble(s_path, o_path)
    toolchain.link(o_path, hsaco)

    launch_plan = plan_for_ggtensile_instance(operation, instance)
    prepared = prepare_correctness_case(case, device=device, family=case.families[0])
    if experts is not None and prepared.route is not None:
        packed_weights = tuple(
            w[:experts].contiguous() for w in prepared.packed_weights
        )
        # Keep only route entries with expert index < experts (re-distributing all rows).
        if route_sizes is not None:
            assert sum(route_sizes) == case.rows
            entries = len(route_sizes)
            chosen = tuple(range(entries))
            sizes = route_sizes
        else:
            entries = min(experts, 8)
            chosen = tuple(range(entries))
            base, rem = divmod(case.rows, entries)
            sizes = tuple(base + (i < rem) for i in range(entries))
        indices = torch.tensor(chosen, device=device, dtype=torch.int64).contiguous()
        group_sizes = torch.tensor(sizes, device=device, dtype=torch.int32).contiguous()
        offsets = group_sizes.cumsum(0).to(dtype=torch.int32).contiguous()
        route = RouteData(indices, offsets, group_sizes, chosen, sizes)
        from tools.case_data import dequantize_logical

        logical_shape = (entries, case.out_features, case.in_features)
        logical_weights = tuple(
            dequantize_logical(
                w.index_select(0, route.expert_indices),
                ggml_type,
                logical_shape,
                device=device,
            )
            for w, ggml_type in zip(packed_weights, prepared.tensor_types, strict=True)
        )
        prepared = replace(
            prepared,
            packed_weights=packed_weights,
            logical_weights=logical_weights,
            route=route,
            logical_weights_are_active_subset=True,
        )
        expected = _torch_routed_reference(prepared)
    else:
        expected = external_reference(prepared)
    with contextlib.ExitStack() as stack:
        activations = (
            quantize_activations(case.key, prepared.input, stack=stack)
            if operation.is_forward and prepared.input is not None
            else None
        )
        module = stack.enter_context(HIPModule(hsaco, symbol))
        launcher = DirectLauncher(
            case.key,
            launch_plan,
            module,
            weights=prepared.packed_weights,
            activations=activations,
            grad_outputs=prepared.grad_outputs,
            root=None,
        )
        outputs = allocate_outputs(case.key, device)
        bound = launcher.prepare_route(prepared.route, stack).bind(outputs)
        for _ in range(repeats):
            bound()
        torch.cuda.synchronize()
    return outputs, expected


def _torch_routed_reference(prepared) -> torch.Tensor | tuple[torch.Tensor, ...]:
    op = prepared.case.operation
    route = prepared.route
    assert route is not None
    offsets = (0, *route.expert_offsets.cpu().tolist())
    if op.is_forward:
        assert prepared.input is not None
        x = prepared.input.to(torch.float32)
        results = []
        for weight in prepared.logical_weights:
            out = torch.zeros(
                (prepared.case.rows, prepared.case.out_features),
                dtype=torch.float32,
                device=x.device,
            )
            for idx, (start, end) in enumerate(itertools.pairwise(offsets)):
                out[start:end] = x[start:end] @ weight[idx].to(torch.float32).T
            results.append(out.to(torch.bfloat16))
        return tuple(results) if len(results) > 1 else results[0]
    out = torch.zeros(
        (prepared.case.rows, prepared.case.in_features),
        dtype=torch.float32,
        device=prepared.grad_outputs[0].device,
    )
    for grad, weight in zip(
        prepared.grad_outputs, prepared.logical_weights, strict=True
    ):
        g = grad.to(torch.float32)
        for idx, (start, end) in enumerate(itertools.pairwise(offsets)):
            out[start:end] += g[start:end] @ weight[idx].to(torch.float32)
    return out.to(torch.bfloat16)


def _assert_matches(
    outputs: tuple[torch.Tensor, ...],
    expected: torch.Tensor | tuple[torch.Tensor, ...],
    label: str,
) -> None:
    if isinstance(expected, tuple):
        assert len(outputs) == len(expected)
        for idx, (actual, ref) in enumerate(zip(outputs, expected, strict=True)):
            assert_external_reference(actual, ref, f"{label}[{idx}]")
    else:
        assert_external_reference(outputs[0], expected, label)


def test_python_optimize_still_enforces_ggtensile_validation() -> None:
    script = """
import copy
from pathlib import Path
from tools.ggtensile.campaign import load_catalog
from tools.ggtensile.family_registry import mapping_for_instance, parse_instance

cat = load_catalog(Path("tools/ggtensile/configs/mmq_batched_bwd_q8_0_catalog.json"))
bad = copy.deepcopy(mapping_for_instance(cat.entries[0].instance))
bad["Problem"]["GroupCount"] = 0
try:
    parse_instance(bad)
except ValueError:
    raise SystemExit(0)
raise SystemExit(1)
"""
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_batched_forward_and_backward_generalized_groups_gpu(tmp_path: Path) -> None:
    for catalog_name, op in (
        ("mmq_batched_fwd_q8_0_catalog.json", Operation.BATCHED_FWD),
        ("mmq_batched_bwd_q8_0_catalog.json", Operation.BATCHED_BWD),
    ):
        cat = load_catalog(_CONFIGS / catalog_name)
        mapping = _clone_mapping(cat.entries[0].instance)
        mapping["Problem"]["M"] = 256
        mapping["Problem"]["GroupCount"] = 4
        inst = parse_instance(mapping)
        case = Case(
            ProblemKey(op, "Q8_0", 256, 1024, 4096, 4),
            ("deepseek",),
        )
        outputs, expected = _build_and_run_gpu(tmp_path, op, inst, case)
        _assert_matches(outputs, expected, f"{op.value}-g4")


def test_grouped_non_256_experts_gpu(tmp_path: Path) -> None:
    for catalog_name, op in (
        ("mmq_grouped_fwd_q4_k_catalog.json", Operation.GROUPED_FWD),
        ("mmq_grouped_bwd_q4_k_catalog.json", Operation.GROUPED_BWD),
    ):
        cat = load_catalog(_CONFIGS / catalog_name)
        mapping = _clone_mapping(cat.entries[0].instance)
        mapping["Problem"]["M"] = 512
        mapping["Problem"]["PhysicalExpertCount"] = 64
        mapping["Problem"]["MaxRouteEntries"] = 64
        inst = parse_instance(mapping)
        case = Case(
            ProblemKey(op, "Q4_K", 512, 2048, 512, 1),
            ("qwen",),
        )
        outputs, expected = _build_and_run_gpu(tmp_path, op, inst, case, experts=64)
        _assert_matches(outputs, expected, f"{op.value}-e64")


@pytest.mark.parametrize(
    ("catalog_name", "op", "quant_type", "n", "k", "family", "patch_fn"),
    (
        (
            "mmq_grouped_fwd_pair_iq2_xxs_catalog.json",
            Operation.GROUPED_PAIR_FWD,
            "IQ2_XXS",
            2048,
            4096,
            "deepseek",
            lambda m: m["KernelSpec"]["Lowering"].update(
                {"RouteOwnership": "DeviceRowTasks", "RowTaskRows": 64}
            ),
        ),
        (
            "mmq_grouped_bwd_q4_k_catalog.json",
            Operation.GROUPED_BWD,
            "Q4_K",
            2048,
            512,
            "qwen",
            lambda m: (
                m["KernelSpec"]["Ownership"].clear(),
                m["KernelSpec"]["Ownership"].update(
                    {
                        "Kind": "DeviceRowTasks",
                        "EmptyTilePolicy": "Suppress",
                        "RowTaskRows": 128,
                    }
                ),
                m["KernelSpec"]["RowTail"].clear(),
                m["KernelSpec"]["RowTail"].update({"Kind": "Masked"}),
                m["KernelSpec"]["Compute"]["Geometry"].update({"WorkGroupMapping": 1}),
            ),
        ),
        (
            "mmq_grouped_bwd_pair_iq2_xxs_catalog.json",
            Operation.GROUPED_PAIR_BWD,
            "IQ2_XXS",
            2048,
            4096,
            "deepseek",
            lambda m: (
                m["KernelSpec"]["Ownership"].clear(),
                m["KernelSpec"]["Ownership"].update(
                    {"Kind": "DeviceRowTasks", "RowTaskRows": 64}
                ),
                m["KernelSpec"]["Compute"]["Geometry"].update({"WorkGroupMapping": 1}),
            ),
        ),
    ),
)
def test_grouped_device_row_tasks_generalizations_gpu(
    tmp_path: Path,
    catalog_name: str,
    op: Operation,
    quant_type: str,
    n: int,
    k: int,
    family: str,
    patch_fn,
) -> None:
    cat = load_catalog(_CONFIGS / catalog_name)
    mapping = _clone_mapping(cat.entries[0].instance)
    mapping["Problem"]["M"] = 512
    mapping["Problem"]["PhysicalExpertCount"] = 32
    mapping["Problem"]["MaxRouteEntries"] = 32
    patch_fn(mapping)
    inst = parse_instance(mapping)
    case = Case(ProblemKey(op, quant_type, 512, n, k, 1), (family,))
    outputs, expected = _build_and_run_gpu(tmp_path, op, inst, case, experts=32)
    _assert_matches(outputs, expected, f"{op.value}-{quant_type}-row-tasks")


@pytest.mark.parametrize(
    ("lds_layout", "label"),
    (
        ({"Kind": "Swizzled", "LdsSwizzleChunkB": 4}, "double-swizzle4"),
        ({"Kind": "Swizzled", "LdsSwizzleChunkB": 8}, "double-swizzle8"),
        ({"Kind": "Padded", "LdsPadB": 8}, "double-pad8-nonpow2-delta"),
    ),
)
def test_ordinary_backward_double_buffering_layouts_gpu(
    tmp_path: Path, lds_layout: dict[str, object], label: str
) -> None:
    cat = load_catalog(_CONFIGS / "mmq_bwd_q8_0_catalog.json")
    mapping = _clone_mapping(cat.entries[0].instance)
    mapping["Problem"]["M"] = 256
    mapping["Problem"]["N"] = 512
    mapping["Problem"]["K"] = 1024
    geom = mapping["KernelSpec"]["Geometry"]
    geom["WorkGroup"] = [32, 4, 1]
    geom["MIWaveTile"] = [2, 8]
    geom["DepthU"] = 32
    geom["WorkGroupMapping"] = 1
    mapping["KernelSpec"]["Memory"]["LdsLayout"] = lds_layout
    pipe = mapping["KernelSpec"]["Pipeline"]
    pipe["PrefetchGlobalRead"] = 2
    pipe["PrefetchLocalRead"] = 1
    pipe["LdsBuffering"] = "Double"
    pipe["PrefetchActivation"] = True
    pipe["InterleaveWmmaWaits"] = False
    pipe["PrefetchNextPackedWeight"] = False
    inst = parse_instance(mapping)
    case = Case(
        ProblemKey(Operation.DENSE_BWD, "Q8_0", 256, 512, 1024, 1),
        ("deepseek",),
    )
    outputs, expected = _build_and_run_gpu(tmp_path, Operation.DENSE_BWD, inst, case)
    _assert_matches(outputs, expected, label)


def test_grouped_backward_pair_swapped_nonprefetch_srd_gpu(tmp_path: Path) -> None:
    cat = load_catalog(_CONFIGS / "mmq_grouped_bwd_pair_iq2_xxs_catalog.json")
    mapping = _clone_mapping(cat.entries[0].instance)
    mapping["Problem"]["M"] = 256
    mapping["Problem"]["PhysicalExpertCount"] = 32
    mapping["Problem"]["MaxRouteEntries"] = 32
    mapping["KernelSpec"]["Compute"]["Geometry"]["MIWaveTile"] = [2, 4]
    mapping["KernelSpec"]["Compute"]["Pipeline"].update(
        {
            "PrefetchGlobalRead": 1,
            "PrefetchLocalRead": 1,
            "LdsBuffering": "Single",
            "PrefetchActivation": False,
            "InterleaveWmmaWaits": False,
            "PrefetchNextPackedWeight": False,
        }
    )
    mapping["KernelSpec"]["Projection"].update(
        {
            "DualLds": False,
            "SplitFullTiles": False,
            "PointerMode": "Swapped",
            "ReadConcurrency": "Serial",
            "PipelineK": False,
        }
    )
    inst = parse_instance(mapping)
    case = Case(
        ProblemKey(Operation.GROUPED_PAIR_BWD, "IQ2_XXS", 256, 2048, 4096, 1),
        ("deepseek",),
    )
    outputs, expected = _build_and_run_gpu(
        tmp_path, Operation.GROUPED_PAIR_BWD, inst, case, experts=32
    )
    _assert_matches(outputs, expected, "grouped_pair_bwd-IQ2_XXS-swapped-srd")


@pytest.mark.parametrize(
    ("catalog_file", "quant_type", "rows", "out_f", "in_f", "route_sizes", "family"),
    (
        (
            "mmq_grouped_bwd_pair_iq2_s_catalog.json",
            "IQ2_S",
            4096,
            512,
            2048,
            (3395, 19, 128, 37, 256, 13, 191, 57),
            "qwen",
        ),
        (
            "mmq_grouped_bwd_pair_iq2_xxs_catalog.json",
            "IQ2_XXS",
            1024,
            2048,
            4096,
            (603, 17, 64, 191, 29, 120),
            "deepseek",
        ),
    ),
)
def test_grouped_backward_pair_pipeline_k_multitile_skewed_gpu(
    tmp_path: Path,
    catalog_file: str,
    quant_type: str,
    rows: int,
    out_f: int,
    in_f: int,
    route_sizes: tuple[int, ...],
    family: str,
) -> None:
    """Stress inter-tile LDS retirement on PipelineK multi-tile full+tail routes."""
    cat = load_catalog(_CONFIGS / catalog_file)
    mapping = _clone_mapping(cat.entries[0].instance)
    mapping["Problem"]["M"] = rows
    mapping["Problem"]["PhysicalExpertCount"] = 16
    mapping["Problem"]["MaxRouteEntries"] = 16
    inst = parse_instance(mapping)
    case = Case(
        ProblemKey(Operation.GROUPED_PAIR_BWD, quant_type, rows, out_f, in_f, 1),
        (family,),
    )
    outputs, expected = _build_and_run_gpu(
        tmp_path,
        Operation.GROUPED_PAIR_BWD,
        inst,
        case,
        experts=16,
        route_sizes=route_sizes,
        repeats=8,
    )
    _assert_matches(
        outputs, expected, f"grouped_pair_bwd-{quant_type}-skewed-multitile"
    )


@pytest.mark.parametrize(
    ("label", "n_size", "pipe_patch", "geom_patch"),
    (
        (
            "double-odd-k-wide-wg",
            96,
            {
                "LdsBuffering": "Double",
                "PrefetchLocalRead": 1,
                "PrefetchNextPackedWeight": False,
            },
            {"WorkGroup": [32, 8, 1], "MIWaveTile": [1, 4]},
        ),
        (
            "prefetch-next-packed-serial",
            512,
            {"LdsBuffering": "Single", "PrefetchNextPackedWeight": True},
            None,
        ),
    ),
)
def test_grouped_backward_pipelined_multitile_gpu(
    tmp_path: Path,
    label: str,
    n_size: int,
    pipe_patch: dict[str, object],
    geom_patch: dict[str, object] | None,
) -> None:
    """Stress inter-tile LDS retirement and unique decode labels on GroupedBackward."""
    cat = load_catalog(_CONFIGS / "mmq_grouped_bwd_q4_k_catalog.json")
    mapping = _clone_mapping(cat.entries[0].instance)
    mapping["Problem"]["M"] = 1024
    mapping["Problem"]["N"] = n_size
    mapping["Problem"]["PhysicalExpertCount"] = 16
    mapping["Problem"]["MaxRouteEntries"] = 16
    mapping["KernelSpec"]["RowTail"] = {"Kind": "Masked"}
    mapping["KernelSpec"]["Compute"]["Pipeline"].update(pipe_patch)
    if geom_patch is not None:
        mapping["KernelSpec"]["Compute"]["Geometry"].update(geom_patch)
    inst = parse_instance(mapping)
    case = Case(
        ProblemKey(Operation.GROUPED_BWD, "Q4_K", 1024, n_size, 512, 1),
        ("qwen",),
    )
    outputs, expected = _build_and_run_gpu(
        tmp_path,
        Operation.GROUPED_BWD,
        inst,
        case,
        experts=16,
        route_sizes=(603, 17, 128, 191, 29, 56),
        repeats=8,
    )
    _assert_matches(outputs, expected, f"grouped_bwd-Q4_K-{label}")


def test_grouped_backward_pair_concurrent_with_prefetch_next_packed_gpu(
    tmp_path: Path,
) -> None:
    """Regression test: PipelineK=False with PrefetchNextPackedWeight=True must wait for A."""
    cat = load_catalog(_CONFIGS / "mmq_grouped_bwd_pair_iq2_xxs_catalog.json")
    mapping = _clone_mapping(cat.entries[0].instance)
    mapping["Problem"]["M"] = 256
    mapping["Problem"]["PhysicalExpertCount"] = 16
    mapping["Problem"]["MaxRouteEntries"] = 16
    mapping["KernelSpec"]["Projection"].update(
        {
            "DualLds": True,
            "PipelineK": False,
            "ReadConcurrency": "Concurrent",
            "PointerMode": "Direct",
        }
    )
    mapping["KernelSpec"]["Compute"]["Pipeline"]["PrefetchNextPackedWeight"] = True
    inst = parse_instance(mapping)
    case = Case(
        ProblemKey(Operation.GROUPED_PAIR_BWD, "IQ2_XXS", 256, 2048, 4096, 1),
        ("deepseek",),
    )
    outputs, expected = _build_and_run_gpu(
        tmp_path, Operation.GROUPED_PAIR_BWD, inst, case, experts=16
    )
    _assert_matches(
        outputs, expected, "grouped_pair_bwd-IQ2_XXS-concurrent-prefetch-next-packed"
    )
