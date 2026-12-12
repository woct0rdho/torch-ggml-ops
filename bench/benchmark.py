"""Benchmark any two prepared targets (`baseline`, `mmq:hip`, `mmq:ggtensile`, `mmb:hip`)."""

import argparse
import contextlib
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch

from bench.baseline import prepare_baseline
from bench.timing import (
    Target,
    device_info,
    logical_flops,
    measure,
    paired_ratio_summary,
    release_cuda,
    stability_warnings,
    write_report,
)
from tools.case_data import (
    BenchmarkWeights,
    PreparedCase,
    RouteSelection,
    benchmark_weight_geometry_key,
    input_mapping,
    prepare_benchmark_input,
    prepare_benchmark_weights,
)
from tools.cases import MODEL_FAMILIES, Case, resolve_prior, select_cases
from tools.direct_launcher import (
    allocate_outputs,
    build_direct_launcher,
    quantize_activations,
)
from tools.schema import (
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Algorithm,
    Category,
    Operation,
)
from tools.workload_prior import (
    EXPERT_PRIOR_NAMES,
    expert_prior_experts,
    parse_expert_prior,
)

TARGET_CHOICES: tuple[str, ...] = (
    "baseline",
    str(MMQ_HIP),
    str(MMQ_GGTENSILE),
    str(MMB_HIP),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark two prepared targets for one operation."
    )
    parser.add_argument(
        "--operation",
        choices=tuple(op.value for op in Operation),
        required=True,
    )
    parser.add_argument(
        "--target",
        dest="targets",
        action="append",
        choices=TARGET_CHOICES,
        required=True,
        help="repeat twice with distinct targets to compare",
    )
    parser.add_argument(
        "--model-family",
        choices=MODEL_FAMILIES,
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--expert-prior", choices=EXPERT_PRIOR_NAMES)
    parser.add_argument(
        "--kernel-root",
        type=Path,
        default=None,
        help="optional directory containing built .hsaco kernels",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--warmup-seconds", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument(
        "--launches-per-sample",
        type=int,
        default=0,
        help="kernel launches per timed window (0 = auto target >= 2 ms, max 20)",
    )
    parser.add_argument(
        "--flush-cache",
        action="store_true",
        help="evict MALL with a 64 MiB read-only sweep before each timed window",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if len(args.targets) != 2 or len(set(args.targets)) != 2:
        parser.error("--target must be given exactly twice with distinct values")
    if args.warmup < 0 or args.warmup_seconds < 0 or args.launches_per_sample < 0:
        parser.error(
            "--warmup, --warmup-seconds, and --launches-per-sample must be non-negative"
        )
    if args.repeats < 2 or args.repeats % 2:
        parser.error("--repeats must be an even count of at least 2")
    if args.blocks <= 0:
        parser.error("--blocks must be positive")
    return args


def _target_formats(op: Operation, category: Category) -> tuple[str, str]:
    if category.algorithm is Algorithm.MMB:
        return "BF16", "prepacked"
    return ("Q8_1" if op.is_forward else "BF16"), "packed"


def prepare_direct_targets(
    stack: contextlib.ExitStack,
    case: Case,
    prepared: PreparedCase,
    selection: RouteSelection,
    categories: tuple[Category, ...],
    *,
    kernel_root: Path | None = None,
    prepacked_weights: tuple[torch.Tensor, ...] = (),
) -> dict[str, Target]:
    op = case.operation
    needs_q8_1 = op.is_forward and any(
        cat.algorithm is Algorithm.MMQ for cat in categories
    )
    workspace: torch.Tensor | None = None
    if needs_q8_1:
        assert prepared.input is not None
        workspace = quantize_activations(
            case.key, prepared.input, stack=stack, root=kernel_root
        )

    device = (
        prepared.input.device
        if op.is_forward and prepared.input is not None
        else prepared.grad_outputs[0].device
    )
    entry_counts: tuple[int | None, ...] = (
        tuple(sorted({int(route.expert_indices.numel()) for route in selection.routes}))
        if op.is_routed
        else (None,)
    )

    targets: dict[str, Target] = {}
    for category in categories:
        by_entries = {
            count: build_direct_launcher(
                case.key,
                category,
                packed_weights=prepared.packed_weights,
                input_tensor=prepared.input,
                grad_outputs=prepared.grad_outputs,
                workspace=workspace if category.algorithm is Algorithm.MMQ else None,
                route_entries=count,
                stack=stack,
                root=kernel_root,
                prepacked_weights=(
                    prepacked_weights
                    if category.algorithm is Algorithm.MMB and prepacked_weights
                    else None
                ),
            )
            for count in entry_counts
        }
        outputs = allocate_outputs(case.key, device)
        if op.is_routed:
            bound_routes: list[Callable[[], None]] = [
                by_entries[int(route.expert_indices.numel())]
                .prepare_route(route, stack)
                .bind(outputs)
                for route in selection.routes
            ]

            def launch(
                bound: list[Callable[[], None]] = bound_routes,
                sel: RouteSelection = selection,
            ) -> None:
                bound[sel.index]()
        else:
            bound_single = (
                next(iter(by_entries.values())).prepare_route(None, stack).bind(outputs)
            )
            launch = bound_single

        symbols = sorted(
            {sym for launcher in by_entries.values() for sym in launcher.all_symbols}
        )
        artifacts = sorted(
            {
                str(art)
                for launcher in by_entries.values()
                for art in launcher.all_artifacts
            }
        )
        act_fmt, weight_fmt = _target_formats(op, category)
        targets[str(category)] = Target(
            name=str(category),
            launch=launch,
            metadata={
                "category": str(category),
                "symbols": symbols,
                "artifacts": artifacts,
                "activation_format": act_fmt,
                "weight_format": weight_fmt,
            },
        )
    return targets


def experts_for_case(
    case: Case, family: str, expert_prior: str | None = None
) -> int | None:
    if not case.operation.is_routed:
        return None
    _, law = resolve_prior(case, family, expert_prior)
    return expert_prior_experts(parse_expert_prior(law))


def run() -> None:
    args = parse_args()
    operation = Operation.parse(args.operation)
    names = tuple(args.targets)
    direct_categories = tuple(
        Category.parse(name) for name in names if name != "baseline"
    )
    cases = select_cases(
        operation,
        args.model_family,
        args.case,
        categories=direct_categories,
    )
    if not cases:
        raise ValueError(
            f"no {operation.value} cases for {args.model_family} match targets {list(names)}"
        )

    # Order cases by weight geometry so packed/BF16/prepacked weight banks are
    # built once and reused across all row counts M of the same shape.
    ordered_cases = sorted(
        cases,
        key=lambda c: (
            c.quant_type,
            c.groups,
            c.out_features,
            c.in_features,
            c.rows,
        ),
    )

    route_vectors = args.repeats if operation.is_routed else 1
    materialize_baseline = "baseline" in names
    materialize_prepacked = any(
        cat.algorithm is Algorithm.MMB for cat in direct_categories
    )
    report: dict[str, Any] = {
        "comparison": {"first": names[0], "second": names[1]},
        "operation": operation.value,
        "device": device_info(),
        "model_family": args.model_family,
        "targets": list(names),
        "configuration": {
            "expert_prior": args.expert_prior,
            "case_selectors": args.case,
            "seed": args.seed,
            "warmup": args.warmup,
            "warmup_seconds": args.warmup_seconds,
            "repeats": args.repeats,
            "blocks": args.blocks,
            "route_vectors": route_vectors,
            "launches_per_sample": args.launches_per_sample,
            "flush_cache": args.flush_cache,
            "kernel_root": str(args.kernel_root) if args.kernel_root else None,
        },
        "results": [],
    }
    write_report(args.output, report)

    device = torch.device("cuda")
    cached_weights: BenchmarkWeights | None = None
    with torch.inference_mode():
        for case in ordered_cases:
            experts = experts_for_case(case, args.model_family, args.expert_prior)
            geom_key = benchmark_weight_geometry_key(case, experts=experts)
            if cached_weights is None or cached_weights.geometry_key != geom_key:
                cached_weights = None
                release_cuda()
                cached_weights = prepare_benchmark_weights(
                    case,
                    experts=experts,
                    seed=args.seed,
                    device=device,
                    materialize_baseline=materialize_baseline,
                    materialize_prepacked=materialize_prepacked,
                )

            benchmark_input = prepare_benchmark_input(
                case,
                expert_prior=args.expert_prior,
                family=args.model_family,
                seed=args.seed,
                route_vectors=route_vectors,
                materialize_baseline=materialize_baseline,
                materialize_prepacked=materialize_prepacked,
                cached_weights=cached_weights,
            )
            prepared = benchmark_input.prepared
            selection = RouteSelection(benchmark_input.route_bank or ())
            with contextlib.ExitStack() as stack:
                targets: dict[str, Target] = {}
                if materialize_baseline:
                    targets["baseline"] = prepare_baseline(prepared, selection)
                if direct_categories:
                    targets.update(
                        prepare_direct_targets(
                            stack,
                            case,
                            prepared,
                            selection,
                            direct_categories,
                            kernel_root=args.kernel_root,
                            prepacked_weights=benchmark_input.prepacked_weights,
                        )
                    )
                torch.cuda.synchronize()
                timing, timing_protocol = measure(
                    {name: targets[name].launch for name in names},
                    warmup=args.warmup,
                    warmup_seconds=args.warmup_seconds,
                    repeats=args.repeats,
                    launches=args.launches_per_sample,
                    flops=logical_flops(case),
                    blocks=args.blocks,
                    flush_cache=args.flush_cache,
                    select_sample=selection.select if operation.is_routed else None,
                )

            first, second = names
            ratio = cast(float, timing[second]["median_tflops"]) / cast(
                float, timing[first]["median_tflops"]
            )
            first_samples = cast(list[float], timing[first]["samples_ms"])
            second_samples = cast(list[float], timing[second]["samples_ms"])
            paired = paired_ratio_summary(first_samples, second_samples)
            block_medians = cast(
                list[dict[str, object]], timing_protocol["block_medians"]
            )
            block_ratios = [
                cast(dict[str, float], block["median_ms"])[first]
                / cast(dict[str, float], block["median_ms"])[second]
                for block in block_medians
            ]
            block_spread_pct = (
                (max(block_ratios) - min(block_ratios))
                / statistics.median(block_ratios)
                * 100.0
                if len(block_ratios) > 1
                else None
            )
            first_meta = targets[first].metadata
            second_meta = targets[second].metadata
            same_timed_inputs = (
                first_meta["activation_format"] == second_meta["activation_format"]
                and first_meta["weight_format"] == second_meta["weight_format"]
            )
            result = {
                **case.to_mapping(),
                "problem": {
                    "rows": case.rows,
                    "out_features": case.out_features,
                    "in_features": case.in_features,
                    "groups": case.groups,
                    "projections": case.operation.weight_count,
                    "logical_flops": logical_flops(case),
                },
                "inputs": input_mapping(benchmark_input),
                "protocol": {
                    "surface": "prepared_kernel",
                    "weight_dequantization_in_timing": False,
                    "weight_prepacking_in_timing": False,
                    "activation_quantization_in_timing": False,
                    "route_selection_in_timing": False,
                    "row_task_setup_in_timing": False,
                    "output_allocation_in_timing": False,
                    "correctness_in_benchmark": False,
                    "same_timed_inputs": same_timed_inputs,
                    **timing_protocol,
                },
                "stability": {
                    "paired_ratio": paired["median"],
                    "paired_ci_95": [paired["ci_95_low"], paired["ci_95_high"]],
                    "paired_ci_95_half_width_pct": paired["ci_95_half_width_pct"],
                    "paired_se_pct": paired["se_pct"],
                    "block_ratios": block_ratios,
                    "block_spread_pct": block_spread_pct,
                    "position_gap_pct": timing_protocol["position_gap_pct"],
                    "position_counts": timing_protocol["position_counts"],
                    "host_launch_us": timing_protocol["host_launch_us"],
                    "device_over_host_ratio": timing_protocol["device_over_host_ratio"],
                    "host_bound": timing_protocol["host_bound"],
                },
                "targets": {name: targets[name].metadata for name in names},
                "timing": timing,
                "throughput_ratio": {
                    "numerator": second,
                    "denominator": first,
                    "value": ratio,
                    "paired": paired["median"],
                    "paired_ci_95": [paired["ci_95_low"], paired["ci_95_high"]],
                    "same_timed_inputs": same_timed_inputs,
                },
                "speedup": ratio,
            }
            for warning in stability_warnings(names, timing_protocol, block_spread_pct):
                print(
                    f"WARNING {case.identity}: {warning}", file=sys.stderr, flush=True
                )
            report["results"].append(result)
            print(
                f"{case.quant_type:<8} M={case.rows:>7} "
                f"N={case.out_features:>6} K={case.in_features:>5} "
                f"{first}={timing[first]['median_ms']:.3f} ms "
                f"{second}={timing[second]['median_ms']:.3f} ms "
                f"{second}/{first}={ratio:.3f}x "
                f"[{paired['ci_95_low']:.3f}, {paired['ci_95_high']:.3f}] "
                f"(L={timing_protocol['launches_per_sample']})",
                flush=True,
            )
            write_report(args.output, report)
            del targets, prepared, benchmark_input
        cached_weights = None
        release_cuda()
    print(f"report={args.output}", flush=True)


if __name__ == "__main__":
    run()
