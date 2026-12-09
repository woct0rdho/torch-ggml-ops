"""Materialize packed inputs and optional BF16 baseline weights."""

from dataclasses import dataclass

import gguf
import torch

from bench.benchmark_routes import (
    fitted_prior_distributions_for_rows,
    make_route_tensors,
)
from tools.gguf_dequant_compat import dequantize_logical
from tools.mmq_correctness import PreparedCase, RouteData, synthetic_packed
from tools.mmq_deployment_cases import DeploymentCase, resolve_prior
from tools.mmq_quant_formats import packed_row_bytes
from tools.workload_prior import expert_prior_experts, parse_expert_prior


@dataclass
class BenchmarkInput:
    prepared: PreparedCase
    tensor_shapes: tuple[tuple[int, ...], ...]
    route_metadata: dict[str, object] | None
    case_seed: int
    route_bank: tuple[RouteData, ...] | None = None


@dataclass
class RouteSelection:
    routes: tuple[RouteData, ...]
    index: int = 0

    def select(self, index: int) -> None:
        if not 0 <= index < len(self.routes):
            raise IndexError(f"route vector index {index} is outside the route bank")
        self.index = index

    @property
    def current(self) -> RouteData:
        if not self.routes:
            raise RuntimeError("route selection is empty")
        return self.routes[self.index]


def _packed_shape(case: DeploymentCase, experts: int | None = None) -> tuple[int, ...]:
    """Return the physical packed shape of one case's weight bank.

    A routed bank carries one plane per physical expert, and the expert count is
    a property of the fitted law: the Qwen and DeepSeek laws describe 256
    experts and the Qwen3.8 law 512. It is therefore an argument and never a
    default - a bank built at the wrong width makes every route entry past it
    read out of bounds - and a routed case that reaches here without one fails
    instead of guessing.
    """

    row_bytes = packed_row_bytes(case.quant_type, case.in_features)
    if case.operation.startswith("Ordinary"):
        return case.out_features, row_bytes
    if case.operation.startswith("Fixed"):
        return 8, case.out_features, row_bytes
    if experts is None:
        raise ValueError(
            f"{case.operation} {case.quant_type} is a routed case: its packed "
            "bank needs the physical expert count of its fitted law"
        )
    return experts, case.out_features, row_bytes


def _random_bf16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)


def _route_metadata(distributions) -> dict[str, object]:
    def offsets_for(distribution) -> list[int]:
        total = 0
        offsets = []
        for rows in distribution.group_sizes_cpu:
            total += rows
            offsets.append(total)
        return offsets

    first = distributions[0]
    return {
        "vector_count": len(distributions),
        "bank_seed": first.profile.seed,
        "seed_stride": 1,
        "vectors": [
            {
                "profile": distribution.profile.to_mapping(),
                "active_experts": len(distribution.active_expert_indices_cpu),
                "active_expert_indices": list(distribution.active_expert_indices_cpu),
                "group_sizes": list(distribution.group_sizes_cpu),
                "expert_offsets": offsets_for(distribution),
            }
            for distribution in distributions
        ],
        "generated_from_fitted_prior": True,
        "captured_or_synthetic_timing_profiles": False,
    }


def prepare_input(
    case: DeploymentCase,
    *,
    expert_prior: str | None,
    family: str | None = None,
    seed: int,
    route_vectors: int = 1,
    materialize_baseline: bool = False,
) -> BenchmarkInput:
    # One stable seed per case derives both the input tensors and the route bank,
    # so cases never share a random stream. The two consumers draw from different
    # generators (torch CUDA for inputs, numpy for routes).
    case_seed = (seed ^ int(case.identity[-8:], 16)) & 0xFFFFFFFF

    prior = None
    if case.operation.startswith("Grouped"):
        _, law = resolve_prior(case, family, expert_prior)
        prior = parse_expert_prior(law)
    expected_shape = _packed_shape(
        case, None if prior is None else expert_prior_experts(prior)
    )
    count = 2 if case.operation.endswith("Pair") else 1
    planes = expected_shape[0] if len(expected_shape) == 3 else 1
    packed_weights = [
        torch.from_numpy(
            synthetic_packed(
                case.quant_type,
                case.out_features,
                case.in_features,
                planes=planes,
                seed=case_seed + index,
            ).reshape(expected_shape)
        )
        .to("cuda")
        .contiguous()
        for index in range(count)
    ]
    tensor_types = [gguf.GGMLQuantizationType[case.quant_type]] * count
    tensor_shapes = [expected_shape] * count

    route = None
    route_bank = None
    route_metadata = None
    if case.operation.startswith("Grouped"):
        assert prior is not None
        distributions = fitted_prior_distributions_for_rows(
            prior, case.rows, route_vectors, seed=case_seed
        )
        route_bank = tuple(
            RouteData(
                *make_route_tensors(distribution),
                # CPU tuples are report provenance: the active support and the
                # complete production group sizes.
                distribution.active_expert_indices_cpu,
                distribution.group_sizes_cpu,
            )
            for distribution in distributions
        )
        route = route_bank[0]
        route_metadata = _route_metadata(distributions)

    logical_weights = []
    if materialize_baseline:
        for packed, tensor_type in zip(packed_weights, tensor_types, strict=True):
            if route is not None:
                assert prior is not None
                logical_shape = (
                    expert_prior_experts(prior),
                    case.out_features,
                    case.in_features,
                )
            elif case.operation.startswith("Fixed"):
                logical_shape = (8, case.out_features, case.in_features)
            else:
                logical_shape = (case.out_features, case.in_features)
            logical_weights.append(
                dequantize_logical(packed, tensor_type, logical_shape)
            )

    input_shape = (
        (case.rows, 8, case.in_features)
        if case.operation.startswith("Fixed")
        else (case.rows, case.in_features)
    )
    input_tensor = _random_bf16(input_shape, case_seed)
    if case.operation == "OrdinaryBackward":
        grad_shapes = ((case.rows, case.out_features),)
    elif case.operation in {"GroupedBackward", "GroupedBackwardPair"}:
        grad_shapes = tuple((case.rows, case.out_features) for _ in packed_weights)
    elif case.operation == "FixedGroupedBackward":
        grad_shapes = ((case.rows, 8, case.out_features),)
    else:
        grad_shapes = ()
    grad_outputs = tuple(
        _random_bf16(shape, case_seed + index + 1)
        for index, shape in enumerate(grad_shapes)
    )
    prepared = PreparedCase(
        case,
        tuple(packed_weights),
        tuple(logical_weights),
        tuple(tensor_types),
        input_tensor,
        grad_outputs,
        route,
        family if case.operation.startswith("Grouped") else case.sole_family,
        None if prior is None else prior.value,
    )
    return BenchmarkInput(
        prepared, tuple(tensor_shapes), route_metadata, case_seed, route_bank
    )


def input_mapping(value: BenchmarkInput) -> dict[str, object]:
    prepared = value.prepared
    return {
        "weights": "synthetic",
        "physical_tensor_shapes": [list(shape) for shape in value.tensor_shapes],
        "case_seed": value.case_seed,
        "input_shape": list(prepared.input.shape)
        if prepared.input is not None
        else None,
        "grad_output_shapes": [list(item.shape) for item in prepared.grad_outputs],
        "route": value.route_metadata,
        "baseline_weights_materialized": bool(prepared.logical_weights),
        "input_dtype": str(torch.bfloat16),
        "packed_dtype": str(torch.uint8),
    }
