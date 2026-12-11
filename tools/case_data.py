"""Deterministic synthetic weights, inputs, and route banks for tests and benchmarks."""

import statistics
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import gguf
import numpy as np
import torch

from tools.cases import Case, resolve_prior
from tools.gguf_dequant_compat import dequantize_gguf_tensor, dequantize_logical
from tools.quant_formats import ALL_QUANT_FORMATS, packed_row_bytes, quant_type_id
from tools.workload_prior import (
    ExpertPrior,
    expert_prior_experts,
    expert_prior_top_k,
    parse_expert_prior,
    routed_prior,
)
from tools.workload_routes import (
    fitted_prior_distributions_for_rows,
    make_route_tensors,
)
from torch_ggml_ops.prepack import prepack_mmb_weight

# Neutral synthetic bank width used by correctness tests so routing exercises
# indexed addressing without allocating full 512-expert checkpoints on every case.
SYNTHETIC_EXPERTS = 256
_SYNTHETIC_RMS = 0.02

_SCALE_OFFSETS: dict[str, tuple[int, int | None]] = {
    "Q8_0": (0, None),
    "Q2_K": (80, 82),
    "Q3_K": (108, None),
    "Q4_K": (0, 2),
    "Q5_K": (0, 2),
    "Q6_K": (208, None),
    "IQ2_XXS": (0, None),
    "IQ2_XS": (0, None),
    "IQ3_XXS": (0, None),
    "IQ2_S": (0, None),
    "Q2_0": (0, None),
    "Q4_0": (0, None),
    "Q5_0": (0, None),
    "IQ4_NL": (0, None),
    "IQ4_XS": (0, None),
}


@dataclass(frozen=True)
class RouteData:
    expert_indices: torch.Tensor
    expert_offsets: torch.Tensor
    group_sizes: torch.Tensor
    expert_indices_cpu: tuple[int, ...]
    group_sizes_cpu: tuple[int, ...]


@dataclass
class PreparedCase:
    case: Case
    packed_weights: tuple[torch.Tensor, ...]
    logical_weights: tuple[torch.Tensor, ...]
    tensor_types: tuple[gguf.GGMLQuantizationType, ...]
    input: torch.Tensor | None
    grad_outputs: tuple[torch.Tensor, ...]
    route: RouteData | None
    family: str
    expert_prior: str | None
    # Explicit flag stating whether `logical_weights` already contains only the
    # active routed experts (True) or the full bank indexed by `expert_indices` (False).
    logical_weights_are_active_subset: bool = False


@dataclass
class BenchmarkWeights:
    geometry_key: tuple[str, int, int, int, int]
    packed_weights: tuple[torch.Tensor, ...]
    logical_weights: tuple[torch.Tensor, ...]
    prepacked_weights: tuple[torch.Tensor, ...]
    tensor_types: tuple[gguf.GGMLQuantizationType, ...]
    tensor_shapes: tuple[tuple[int, ...], ...]


@dataclass
class BenchmarkInput:
    prepared: PreparedCase
    tensor_shapes: tuple[tuple[int, ...], ...]
    route_metadata: dict[str, object] | None
    case_seed: int
    route_bank: tuple[RouteData, ...] | None = None
    prepacked_weights: tuple[torch.Tensor, ...] = ()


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


def _write_half(block: bytearray, offset: int, value: float) -> None:
    block[offset : offset + 2] = struct.pack("<e", value)


def _block_rms(quant_type: str, block: bytes) -> float:
    packed = np.frombuffer(block, dtype=np.uint8).reshape(1, -1)
    values = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType[quant_type])
    return float(np.sqrt(np.mean(np.square(values.astype(np.float64)))))


def synthetic_block(
    quant_type: str, rng: np.random.Generator, target_rms: float = _SYNTHETIC_RMS
) -> np.ndarray:
    """Build one valid GGML block normalized to realistic checkpoint RMS."""

    def payload(count: int) -> bytes:
        return rng.integers(0, 256, count, dtype=np.uint8).tobytes()

    if quant_type == "Q8_0":
        block = bytearray(34)
        block[2:] = payload(32)
    elif quant_type == "Q2_K":
        block = bytearray(84)
        block[:16] = payload(16)
        block[16:80] = payload(64)
    elif quant_type == "Q3_K":
        block = bytearray(110)
        block[:32] = payload(32)
        block[32:96] = payload(64)
        block[96:108] = payload(12)
    elif quant_type in {"Q4_K", "Q5_K"}:
        block = bytearray(144 if quant_type == "Q4_K" else 176)
        block[4:16] = payload(12)
        if quant_type == "Q4_K":
            block[16:] = payload(128)
        else:
            block[16:48] = payload(32)
            block[48:] = payload(128)
    elif quant_type == "Q6_K":
        block = bytearray(210)
        block[:128] = payload(128)
        block[128:192] = payload(64)
        block[192:208] = payload(16)
    elif quant_type == "IQ2_XXS":
        block = bytearray(66)
        block[2:] = payload(64)
    elif quant_type == "IQ2_S":
        block = bytearray(82)
        block[2:66] = payload(64)
        block[66:74] = payload(8)
    elif quant_type == "IQ2_XS":
        block = bytearray(74)
        block[2:66] = payload(64)
        block[66:74] = payload(8)
    elif quant_type == "IQ3_XXS":
        block = bytearray(98)
        block[2:] = payload(96)
    elif quant_type in {"Q2_0", "Q4_0", "IQ4_NL"}:
        block = bytearray(18)
        block[2:] = payload(16)
    elif quant_type == "Q5_0":
        block = bytearray(22)
        block[2:6] = payload(4)
        block[6:] = payload(16)
    elif quant_type == "IQ4_XS":
        block = bytearray(136)
        block[2:4] = payload(2)
        block[4:8] = payload(4)
        block[8:40] = payload(32)
        block[40:] = payload(96)
    else:
        raise ValueError(f"unsupported synthetic quantization type: {quant_type}")

    scale_offset, minimum_offset = _SCALE_OFFSETS[quant_type]
    _write_half(block, scale_offset, 1.0)
    if minimum_offset is not None:
        _write_half(block, minimum_offset, 0.5)
    block_rms = _block_rms(quant_type, bytes(block))
    if not np.isfinite(block_rms) or block_rms <= 0.0:
        raise ValueError(f"synthetic block for {quant_type} decoded to degenerate RMS")
    factor = target_rms / block_rms * float(np.exp(rng.normal(0.0, 0.25)))
    _write_half(block, scale_offset, factor)
    if minimum_offset is not None:
        _write_half(block, minimum_offset, 0.5 * factor)
    return np.frombuffer(bytes(block), dtype=np.uint8)


def _tile_pattern_rows(pattern_rows: torch.Tensor, total_rows: int) -> torch.Tensor:
    count = int(pattern_rows.shape[0])
    repeats = (total_rows + count - 1) // count
    tiled = pattern_rows.repeat(repeats, 1)
    if tiled.shape[0] == total_rows:
        return tiled.contiguous()
    return tiled[:total_rows].contiguous()


def synthetic_packed_and_logical(
    quant_type: str,
    out_features: int,
    in_features: int,
    *,
    planes: int = 1,
    seed: int = 0,
    device: torch.device,
    decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build synthetic packed (and optional BF16 decoded) weights on `device`.

    Generates 8 unique GGML blocks on CPU, transfers them once (<2 KB), and
    tiles them directly on `device`. Decoding only the 8 unique blocks produces
    bitwise-identical BF16 weights to full-tensor `dequantize_logical`.
    """

    fmt = ALL_QUANT_FORMATS[quant_type]
    row_bytes = packed_row_bytes(quant_type, in_features)
    blocks_per_row = row_bytes // fmt.block_bytes
    rng = np.random.default_rng(seed & 0x7FFFFFFF)
    unique_blocks = np.stack(
        [synthetic_block(quant_type, rng) for _ in range(8)], axis=0
    )
    blocks_gpu = torch.from_numpy(unique_blocks).to(device=device)

    total_rows = planes * out_features
    packed_pattern_rows = (
        blocks_gpu.unsqueeze(1)
        .expand(8, blocks_per_row, fmt.block_bytes)
        .reshape(8, row_bytes)
    )
    packed_shape = (
        (out_features, row_bytes) if planes == 1 else (planes, out_features, row_bytes)
    )
    packed = _tile_pattern_rows(packed_pattern_rows, total_rows).reshape(packed_shape)

    if not decode:
        return packed, None

    ggml_type = gguf.GGMLQuantizationType[quant_type]
    decoded_blocks = dequantize_gguf_tensor(
        blocks_gpu, ggml_type, dtype=torch.bfloat16, device=device
    ).reshape(8, fmt.block_values)
    logical_pattern_rows = (
        decoded_blocks.unsqueeze(1)
        .expand(8, blocks_per_row, fmt.block_values)
        .reshape(8, in_features)
    )
    logical_shape = (
        (out_features, in_features)
        if planes == 1
        else (planes, out_features, in_features)
    )
    logical = _tile_pattern_rows(logical_pattern_rows, total_rows).reshape(
        logical_shape
    )
    return packed, logical


def synthetic_packed(
    quant_type: str,
    out_features: int,
    in_features: int,
    *,
    planes: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic packed GGML weight tensor for one matrix or bank."""

    fmt = ALL_QUANT_FORMATS[quant_type]
    row_bytes = packed_row_bytes(quant_type, in_features)
    blocks_per_row = row_bytes // fmt.block_bytes
    rng = np.random.default_rng(seed & 0x7FFFFFFF)
    patterns = [
        np.tile(synthetic_block(quant_type, rng), blocks_per_row) for _ in range(8)
    ]
    rows = np.empty((planes * out_features, row_bytes), dtype=np.uint8)
    for index, pattern in enumerate(patterns):
        rows[index :: len(patterns)] = pattern
    if planes == 1:
        return rows.reshape(out_features, row_bytes)
    return rows.reshape(planes, out_features, row_bytes)


def _packed_shape(case: Case, *, experts: int | None = None) -> tuple[int, ...]:
    row_bytes = packed_row_bytes(case.quant_type, case.in_features)
    if case.operation.is_dense:
        return (case.out_features, row_bytes)
    if case.operation.is_batched:
        return (case.groups, case.out_features, row_bytes)
    if experts is None:
        raise ValueError(f"routed case {case.key} requires physical expert count")
    return (experts, case.out_features, row_bytes)


def _random_bf16(shape: Sequence[int], seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed & 0x7FFFFFFF)
    return torch.randn(
        *shape, device=device, dtype=torch.bfloat16, generator=generator
    ).contiguous()


def _geometry_seed(
    quant_type: str, out_features: int, in_features: int, planes: int
) -> int:
    return (
        zlib.crc32(f"{quant_type}|{out_features}|{in_features}|{planes}".encode())
        & 0x7FFFFFFF
    )


@lru_cache(maxsize=4)
def _cached_packed_weights(
    quant_type: str,
    out_features: int,
    in_features: int,
    planes: int,
    count: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    base_seed = _geometry_seed(quant_type, out_features, in_features, planes)
    return tuple(
        synthetic_packed_and_logical(
            quant_type,
            out_features,
            in_features,
            planes=planes,
            seed=base_seed + index * 1009,
            device=device,
            decode=False,
        )[0]
        for index in range(count)
    )


@lru_cache(maxsize=4)
def _cached_logical_weights(
    quant_type: str,
    out_features: int,
    in_features: int,
    planes: int,
    count: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    base_seed = _geometry_seed(quant_type, out_features, in_features, planes)
    result: list[torch.Tensor] = []
    for index in range(count):
        _, logical = synthetic_packed_and_logical(
            quant_type,
            out_features,
            in_features,
            planes=planes,
            seed=base_seed + index * 1009,
            device=device,
            decode=True,
        )
        assert logical is not None
        result.append(logical)
    return tuple(result)


def _neutral_route(case: Case, device: torch.device, prior: ExpertPrior) -> RouteData:
    entries = expert_prior_top_k(prior)
    preferred = (0, 2, 5, 7, 11, 13, 17, 19)
    experts = (
        tuple(preferred[:entries])
        + tuple(e for e in range(SYNTHETIC_EXPERTS) if e not in preferred)
    )[:entries]
    base, remainder = divmod(case.rows, entries)
    sizes = tuple(base + (idx < remainder) for idx in range(entries))
    indices = torch.tensor(experts, device=device, dtype=torch.int64).contiguous()
    group_sizes = torch.tensor(sizes, device=device, dtype=torch.int32).contiguous()
    offsets = group_sizes.cumsum(0).to(dtype=torch.int32).contiguous()
    return RouteData(indices, offsets, group_sizes, experts, sizes)


def prepare_correctness_case(
    case: Case,
    *,
    device: torch.device,
    expert_prior: str | ExpertPrior | None = None,
    family: str | None = None,
) -> PreparedCase:
    """Materialize deterministic packed weights, active decoded reference, and inputs."""

    op = case.operation
    count = op.weight_count
    planes = (
        SYNTHETIC_EXPERTS if op.is_routed else (case.groups if op.is_batched else 1)
    )
    packed = _cached_packed_weights(
        case.quant_type, case.out_features, case.in_features, planes, count, device
    )
    types = tuple(gguf.GGMLQuantizationType[case.quant_type] for _ in packed)

    prior: ExpertPrior | None = None
    route: RouteData | None = None
    active_subset = False
    if op.is_routed:
        resolved_family, law = resolve_prior(
            case, family, None if expert_prior is None else str(expert_prior)
        )
        prior = routed_prior(resolved_family, law)
        route = _neutral_route(case, device, prior)
        logical_shape = (
            len(route.expert_indices_cpu),
            case.out_features,
            case.in_features,
        )
        logical = tuple(
            dequantize_logical(
                w.index_select(0, route.expert_indices),
                ggml_type,
                logical_shape,
                device=device,
            )
            for w, ggml_type in zip(packed, types, strict=True)
        )
        active_subset = True
    else:
        resolved_family = case.sole_family if family is None else family
        logical = _cached_logical_weights(
            case.quant_type, case.out_features, case.in_features, planes, count, device
        )

    seed = int(case.identity[-8:], 16) & 0x7FFFFFFF
    input_tensor: torch.Tensor | None = None
    if op.is_forward:
        input_shape = (
            (case.rows, case.groups, case.in_features)
            if op.is_batched
            else (case.rows, case.in_features)
        )
        input_tensor = _random_bf16(input_shape, seed, device)

    grad_outputs: tuple[torch.Tensor, ...] = ()
    if op.is_backward:
        grad_shape = (
            (case.rows, case.groups, case.out_features)
            if op.is_batched
            else (case.rows, case.out_features)
        )
        grad_outputs = tuple(
            _random_bf16(grad_shape, seed + idx + 1, device) for idx in range(count)
        )

    return PreparedCase(
        case=case,
        packed_weights=packed,
        logical_weights=logical,
        tensor_types=types,
        input=input_tensor,
        grad_outputs=grad_outputs,
        route=route,
        family=resolved_family,
        expert_prior=None if prior is None else prior.value,
        logical_weights_are_active_subset=active_subset,
    )


def _route_metadata(distributions) -> dict[str, object]:
    first = distributions[0]
    summaries = []
    for dist in distributions:
        active_sizes = [rows for rows in dist.group_sizes_cpu if rows > 0]
        summaries.append(
            {
                "profile": dist.profile.to_mapping(),
                "active_experts": len(dist.active_expert_indices_cpu),
                "min_active_rows": min(active_sizes) if active_sizes else 0,
                "median_active_rows": float(statistics.median(active_sizes))
                if active_sizes
                else 0.0,
                "max_active_rows": max(active_sizes) if active_sizes else 0,
            }
        )
    return {
        "vector_count": len(distributions),
        "bank_seed": first.profile.seed,
        "seed_stride": 1,
        "vectors": summaries,
        "generated_from_fitted_prior": True,
    }


def benchmark_weight_geometry_key(
    case: Case, *, experts: int | None
) -> tuple[str, int, int, int, int]:
    expected_shape = _packed_shape(case, experts=experts)
    planes = expected_shape[0] if len(expected_shape) == 3 else 1
    return (
        case.quant_type,
        case.out_features,
        case.in_features,
        planes,
        case.operation.weight_count,
    )


def prepare_benchmark_weights(
    case: Case,
    *,
    experts: int | None,
    seed: int,
    device: torch.device,
    materialize_baseline: bool = False,
    materialize_prepacked: bool = False,
) -> BenchmarkWeights:
    """Materialize reusable GPU weight tensors keyed by weight geometry only."""

    expected_shape = _packed_shape(case, experts=experts)
    count = case.operation.weight_count
    planes = expected_shape[0] if len(expected_shape) == 3 else 1
    geom_key = (case.quant_type, case.out_features, case.in_features, planes, count)
    weight_seed = (
        seed
        ^ _geometry_seed(case.quant_type, case.out_features, case.in_features, planes)
    ) & 0x7FFFFFFF

    packed_list: list[torch.Tensor] = []
    logical_list: list[torch.Tensor] = []
    for idx in range(count):
        packed, logical = synthetic_packed_and_logical(
            case.quant_type,
            case.out_features,
            case.in_features,
            planes=planes,
            seed=weight_seed + idx,
            device=device,
            decode=materialize_baseline,
        )
        packed_list.append(packed)
        if logical is not None:
            logical_list.append(logical)

    prepacked_list: tuple[torch.Tensor, ...] = ()
    if materialize_prepacked:
        q_id = quant_type_id(case.quant_type)
        prepacked_list = tuple(prepack_mmb_weight(w, q_id) for w in packed_list)

    tensor_types = tuple(
        gguf.GGMLQuantizationType[case.quant_type] for _ in range(count)
    )
    tensor_shapes = tuple(expected_shape for _ in range(count))
    return BenchmarkWeights(
        geometry_key=geom_key,
        packed_weights=tuple(packed_list),
        logical_weights=tuple(logical_list),
        prepacked_weights=prepacked_list,
        tensor_types=tensor_types,
        tensor_shapes=tensor_shapes,
    )


def prepare_benchmark_input(
    case: Case,
    *,
    expert_prior: str | None,
    family: str | None,
    seed: int,
    route_vectors: int = 1,
    materialize_baseline: bool = False,
    materialize_prepacked: bool = False,
    cached_weights: BenchmarkWeights | None = None,
) -> BenchmarkInput:
    """Materialize full-bank benchmark tensors and fitted-prior route bank."""

    op = case.operation
    device = torch.device("cuda")
    case_seed = (seed ^ int(case.identity[-8:], 16)) & 0x7FFFFFFF

    prior: ExpertPrior | None = None
    if op.is_routed:
        resolved_family, law = resolve_prior(case, family, expert_prior)
        prior = parse_expert_prior(law)
    else:
        resolved_family = case.sole_family if family is None else family

    experts = None if prior is None else expert_prior_experts(prior)
    weights = (
        cached_weights
        if cached_weights is not None
        else prepare_benchmark_weights(
            case,
            experts=experts,
            seed=seed,
            device=device,
            materialize_baseline=materialize_baseline,
            materialize_prepacked=materialize_prepacked,
        )
    )

    route: RouteData | None = None
    route_bank: tuple[RouteData, ...] | None = None
    route_metadata: dict[str, object] | None = None
    if op.is_routed:
        assert prior is not None
        distributions = fitted_prior_distributions_for_rows(
            prior, case.rows, route_vectors, seed=case_seed
        )
        route_bank = tuple(
            RouteData(
                *make_route_tensors(dist),
                dist.active_expert_indices_cpu,
                dist.group_sizes_cpu,
            )
            for dist in distributions
        )
        route = route_bank[0]
        route_metadata = _route_metadata(distributions)

    input_tensor: torch.Tensor | None = None
    if op.is_forward:
        input_shape = (
            (case.rows, case.groups, case.in_features)
            if op.is_batched
            else (case.rows, case.in_features)
        )
        input_tensor = _random_bf16(input_shape, case_seed, device)

    grad_outputs: tuple[torch.Tensor, ...] = ()
    if op.is_backward:
        grad_shape = (
            (case.rows, case.groups, case.out_features)
            if op.is_batched
            else (case.rows, case.out_features)
        )
        grad_outputs = tuple(
            _random_bf16(grad_shape, case_seed + idx + 1, device)
            for idx in range(op.weight_count)
        )

    prepared = PreparedCase(
        case=case,
        packed_weights=weights.packed_weights,
        logical_weights=weights.logical_weights,
        tensor_types=weights.tensor_types,
        input=input_tensor,
        grad_outputs=grad_outputs,
        route=route,
        family=resolved_family,
        expert_prior=None if prior is None else prior.value,
        logical_weights_are_active_subset=False,
    )
    return BenchmarkInput(
        prepared=prepared,
        tensor_shapes=weights.tensor_shapes,
        route_metadata=route_metadata,
        case_seed=case_seed,
        route_bank=route_bank,
        prepacked_weights=weights.prepacked_weights,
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
