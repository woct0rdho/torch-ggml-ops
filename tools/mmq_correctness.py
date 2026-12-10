"""Shared numerical correctness primitives for MMQ tests and benchmarks."""

import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import gguf
import numpy as np
import torch
from aiter.ops.triton.gemm.grouped.gmm import gmm

from tools.aiter_gmm_heuristics import gmm_config
from tools.ggtensile.grouped_mmq_bwd_pair_spec import GroupedBackwardPairKernelSpec
from tools.gguf_dequant_compat import dequantize_logical
from tools.mmq_deployment_cases import DeploymentCase, resolve_prior
from tools.mmq_quant_formats import BACKWARD_QUANT_FORMATS, packed_row_bytes
from tools.workload_prior import ExpertPrior, expert_prior_top_k, routed_prior

CONTROL_NRMSE_LIMIT = 5e-4
REFERENCE_NRMSE_LIMIT = 0.04
CONTROL_MAX_ABSOLUTE_ERROR = 0.015625

_QUANT_TYPES = {
    "Q2_0": gguf.GGMLQuantizationType.Q2_0,
    "Q4_0": gguf.GGMLQuantizationType.Q4_0,
    "Q5_0": gguf.GGMLQuantizationType.Q5_0,
    "Q2_K": gguf.GGMLQuantizationType.Q2_K,
    "Q3_K": gguf.GGMLQuantizationType.Q3_K,
    "Q4_K": gguf.GGMLQuantizationType.Q4_K,
    "Q5_K": gguf.GGMLQuantizationType.Q5_K,
    "Q6_K": gguf.GGMLQuantizationType.Q6_K,
    "Q8_0": gguf.GGMLQuantizationType.Q8_0,
    "IQ2_XXS": gguf.GGMLQuantizationType.IQ2_XXS,
    "IQ2_XS": gguf.GGMLQuantizationType.IQ2_XS,
    "IQ3_XXS": gguf.GGMLQuantizationType.IQ3_XXS,
    "IQ2_S": gguf.GGMLQuantizationType.IQ2_S,
    "IQ4_NL": gguf.GGMLQuantizationType.IQ4_NL,
    "IQ4_XS": gguf.GGMLQuantizationType.IQ4_XS,
}


class CorrectnessPrerequisite(RuntimeError):
    """Raised when a numerical case cannot be materialized in this environment."""


@dataclass(frozen=True)
class RouteData:
    expert_indices: torch.Tensor
    expert_offsets: torch.Tensor
    group_sizes: torch.Tensor
    expert_indices_cpu: tuple[int, ...]
    group_sizes_cpu: tuple[int, ...]


@dataclass
class PreparedCase:
    case: DeploymentCase
    packed_weights: tuple[torch.Tensor, ...]
    logical_weights: tuple[torch.Tensor, ...]
    tensor_types: tuple[gguf.GGMLQuantizationType, ...]
    input: torch.Tensor | None
    grad_outputs: tuple[torch.Tensor, ...]
    route: RouteData | None
    # The workload family and the routed law this case is measured under. A
    # shared key serves several families, so both are declared by the caller or
    # resolved from a single-family key. Neither is inferred from the shape.
    family: str | None
    expert_prior: str | None


_METRIC_CHUNK_VALUES = 1 << 22


def error_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    count_different_elements: bool = False,
) -> dict[str, object]:
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape mismatch: actual={tuple(actual.shape)} "
            f"expected={tuple(expected.shape)}"
        )
    actual_flat = actual.detach().reshape(-1)
    expected_flat = expected.detach().reshape(-1)
    elements = actual_flat.numel()
    finite = True
    expected_square_sum = 0.0
    error_square_sum = 0.0
    max_absolute_error = 0.0
    different_bf16_elements = 0 if count_different_elements else None
    # Reduce in bounded chunks: materializing fp32 copies of the whole output
    # peaks at several times its size for the largest deployment cases.
    for start in range(0, elements, _METRIC_CHUNK_VALUES):
        stop = min(start + _METRIC_CHUNK_VALUES, elements)
        actual_value = actual_flat[start:stop].float()
        expected_value = expected_flat[start:stop].float()
        difference = actual_value - expected_value
        if finite and not bool(
            torch.isfinite(actual_value).all() and torch.isfinite(expected_value).all()
        ):
            finite = False
        if finite:
            max_absolute_error = max(max_absolute_error, float(difference.abs().max()))
        expected_square_sum += float(expected_value.square().sum())
        error_square_sum += float(difference.square().sum())
        if different_bf16_elements is not None:
            different_bf16_elements += int(
                torch.count_nonzero(
                    actual_flat[start:stop] != expected_flat[start:stop]
                )
            )
    reference_rms = (
        math.sqrt(expected_square_sum / elements) if elements else float("nan")
    )
    error_rms = math.sqrt(error_square_sum / elements) if finite and elements else None
    normalized = None
    if error_rms is not None:
        normalized = (
            0.0
            if reference_rms == 0.0 and error_rms == 0.0
            else (error_rms / reference_rms if reference_rms else float("inf"))
        )
    return {
        "different_bf16_elements": different_bf16_elements,
        "elements": elements,
        "finite": finite,
        "max_absolute_error": max_absolute_error if finite else None,
        "error_rms": error_rms,
        "reference_rms": reference_rms,
        "normalized_rmse": normalized,
    }


def assert_external_reference(
    actual: torch.Tensor,
    expected: torch.Tensor,
    label: str,
    *,
    maximum: float = REFERENCE_NRMSE_LIMIT,
) -> dict[str, object]:
    metrics = error_metrics(actual, expected)
    normalized = metrics["normalized_rmse"]
    if metrics["finite"] is not True or not isinstance(normalized, float):
        raise AssertionError(f"{label}: non-finite output: {metrics}")
    if normalized > maximum:
        raise AssertionError(
            f"{label}: external-reference NRMSE {normalized:.6e} exceeds "
            f"{maximum:.6e}: {metrics}"
        )
    return metrics


# Routed correctness cases draw their own route bank over a small synthetic
# weight bank: a handful of route entries over this many planes exercises the
# same addressing as a checkpoint bank twice as wide without allocating it. The
# number belongs to this harness, not to a fitted law, so it is named once here
# and every synthetic-bank decision in this module reads it.
SYNTHETIC_EXPERTS = 256


def _packed_shape(case: DeploymentCase) -> tuple[int, ...]:
    # Backward/grouped deployment tables include the IQ2 physical layouts.
    # Using the superset here keeps packed-shape derivation independent of the
    # operation family.
    row_bytes = packed_row_bytes(case.quant_type, case.in_features)
    if case.operation in {"OrdinaryForward", "OrdinaryBackward"}:
        return case.out_features, row_bytes
    if case.operation.startswith("Fixed"):
        return 8, case.out_features, row_bytes
    return SYNTHETIC_EXPERTS, case.out_features, row_bytes


def _half_bytes(value: float) -> bytes:
    return struct.pack("<e", value)


# Byte offsets of the fp16 global scale (and the K-quant minimum scale) inside
# one packed block. Used only to normalise synthetic blocks to a realistic
# magnitude. The kernel itself reads the same bytes as from a checkpoint.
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

# Root-mean-square of a real checkpoint's decoded weights, per type. The value
# only sets the magnitude of the synthetic tensor. The shape of the distribution
# comes from the packed codes and the per-block scales.
_SYNTHETIC_RMS = 0.02


def _write_half(block: bytearray, offset: int, value: float) -> None:
    block[offset : offset + 2] = _half_bytes(value)


def _synthetic_block(
    quant_type: str, rng: np.random.Generator, target_rms: float = _SYNTHETIC_RMS
) -> np.ndarray:
    """Build one valid packed block with a varied, non-degenerate bit pattern.

    The payload bytes are drawn uniformly, the block scale is then normalised so
    the decoded weights have the root-mean-square of a real checkpoint, and the
    residual scale variation across blocks stays log-normal. The kernel's speed
    does not depend on these values. The reference is the decoded form of the
    same bytes.
    """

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
        raise ValueError(
            f"synthetic block for {quant_type} decodes to a degenerate tensor"
        )
    factor = target_rms / block_rms * float(np.exp(rng.normal(0.0, 0.25)))
    _write_half(block, scale_offset, factor)
    if minimum_offset is not None:
        _write_half(block, minimum_offset, 0.5 * factor)
    return np.frombuffer(bytes(block), dtype=np.uint8)


def _block_rms(quant_type: str, block: bytes) -> float:
    """Decode one packed block and return its root-mean-square."""

    packed = np.frombuffer(block, dtype=np.uint8).reshape(1, -1)
    values = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType[quant_type])
    return float(np.sqrt(np.mean(np.square(values.astype(np.float64)))))


def _identity_seed(case: DeploymentCase, salt) -> int:
    """Identity-derived seed, kept inside int32.

    pytest-xdist serializes every test report through execnet, which encodes
    integers with a signed 32-bit format. A seed above 2**31 therefore kills the
    reporting worker instead of failing the test, so mask the value here.
    """

    return (int(case.identity[-8:], 16) ^ salt) & 0x7FFFFFFF


def synthetic_packed(
    quant_type: str,
    out_features: int,
    in_features: int,
    *,
    planes: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic packed weights for one matrix geometry.

    The bytes are a pure function of the seed and the quantization format, so a
    run is reproducible and independent of any file on disk. `planes` selects a
    routed bank (`(planes, out_features, row_bytes)`) or a fixed group count. The
    default is one dense matrix.

    The kernel's speed does not depend on the values, and the reference is the
    decoded form of the same bytes, so the oracle and the kernel always describe
    the same tensor.
    """

    fmt = BACKWARD_QUANT_FORMATS[quant_type]
    row_bytes = in_features // fmt.block_values * fmt.block_bytes
    blocks_per_row = row_bytes // fmt.block_bytes
    rng = np.random.default_rng(seed & 0x7FFFFFFF)
    patterns = [
        np.tile(_synthetic_block(quant_type, rng), blocks_per_row) for _ in range(8)
    ]
    rows = np.empty((planes * out_features, row_bytes), dtype=np.uint8)
    for index, pattern in enumerate(patterns):
        rows[index :: len(patterns)] = pattern
    if planes == 1:
        return rows.reshape(out_features, row_bytes)
    return rows.reshape(planes, out_features, row_bytes)


def _geometry_seed(
    quant_type: str, out_features: int, in_features: int, planes: int
) -> int:
    return (
        zlib.crc32(f"{quant_type}|{out_features}|{in_features}|{planes}".encode())
        & 0x7FFFFFFF
    )


@lru_cache(maxsize=4)
def _cached_weights(
    quant_type: str,
    out_features: int,
    in_features: int,
    planes: int,
    count: int,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Packed and decoded weights for one geometry, shared by every row count.

    The decoded reference is the expensive part of preparing a case, and it does
    not depend on the row count, so the three row counts of one deployment key
    decode once. `_identity_seed` no longer varies with the row count, which is
    what makes the key stable.
    """

    shape = (
        out_features,
        in_features
        // BACKWARD_QUANT_FORMATS[quant_type].block_values
        * BACKWARD_QUANT_FORMATS[quant_type].block_bytes,
    )
    if planes != 1:
        shape = (planes, *shape)
    case_shape = shape
    arrays = []
    for index in range(count):
        name = f"synthetic{index}" if count > 1 else "synthetic"
        arrays.append(
            synthetic_packed(
                quant_type,
                out_features,
                in_features,
                planes=planes,
                seed=_geometry_seed(quant_type, out_features, in_features, planes)
                + sum(map(ord, name)),
            ).reshape(case_shape)
        )
    packed = tuple(
        torch.from_numpy(array).to(device=device).contiguous() for array in arrays
    )
    tensor_type = _QUANT_TYPES[quant_type]
    logical_shape = (out_features, in_features)
    if planes != 1:
        logical_shape = (planes, out_features, in_features)
    logical = tuple(
        dequantize_logical(weight, tensor_type, logical_shape, device=device)
        for weight in packed
    )
    return packed, logical


def load_case_weights(
    case: DeploymentCase,
    *,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Return the packed and decoded weights for one case.

    No checkpoint is read: the bytes are a function of the deployment geometry
    and the quantization format, and the decoded form of those same bytes is the
    reference. Both are cached per geometry, so the three row counts of a key
    share one decode.
    """

    shape = _packed_shape(case)
    planes = shape[0] if len(shape) == 3 else 1
    count = 2 if case.operation.endswith("Pair") else 1
    return _cached_weights(
        case.quant_type, case.out_features, case.in_features, planes, count, device
    )


def _route(
    case: DeploymentCase, device: torch.device, prior: ExpertPrior | None
) -> RouteData | None:
    if not case.operation.startswith("Grouped"):
        return None
    assert prior is not None
    # The law carries how many experts one token routes to, so the synthetic
    # bank follows the law rather than a family name.
    entries = expert_prior_top_k(prior)
    # The installed paired-backward Q3 kernel dispatches M64 only when the
    # aggregate rows are below 128 rows per active route. Keep the neutral
    # route large enough to exercise that exact selected kernel.
    if case.operation == "GroupedBackwardPair" and case.instance is not None:
        # HIP-only paired kernels carry no GGTensile instance. Their route
        # shape follows the same neutral construction as the other families.
        spec = case.instance.kernel_spec
        assert isinstance(spec, GroupedBackwardPairKernelSpec)
        macro_tile = spec.compute.geometry.macro_tile0
        if macro_tile == 64:
            entries = min(256, case.rows // 128 + 1)
    preferred = (0, 2, 5, 7, 11, 13, 17, 19)
    experts = tuple(preferred[:entries]) + tuple(
        expert for expert in range(SYNTHETIC_EXPERTS) if expert not in preferred
    )
    experts = experts[:entries]
    base, remainder = divmod(case.rows, entries)
    sizes = tuple(base + (index < remainder) for index in range(entries))
    indices = torch.tensor(experts, device=device, dtype=torch.int64).contiguous()
    group_sizes = torch.tensor(sizes, device=device, dtype=torch.int32).contiguous()
    offsets = group_sizes.cumsum(0).to(dtype=torch.int32).contiguous()
    return RouteData(indices, offsets, group_sizes, experts, sizes)


def _random_bf16(shape: Sequence[int], seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        *shape, device=device, dtype=torch.bfloat16, generator=generator
    ).contiguous()


def prepare_case(
    case: DeploymentCase,
    *,
    device: torch.device,
    expert_prior: str | ExpertPrior | None = None,
    family: str | None = None,
) -> PreparedCase:
    packed, cached_logical = load_case_weights(case, device=device)
    types = tuple(_QUANT_TYPES[case.quant_type] for _ in packed)
    grouped = case.operation.startswith("Grouped")
    # A routed case is measured under one of the families that ask it. Naming it
    # is the caller's job when the key is shared, and the law follows from that
    # family or is named alongside it.
    prior = None
    # A dense key serves exactly one family. A routed key is resolved from the
    # caller's choice below, because it can serve several.
    resolved_family = None if grouped else case.sole_family
    if grouped:
        resolved_family, law = resolve_prior(
            case, family, None if expert_prior is None else str(expert_prior)
        )
        prior = routed_prior(resolved_family, law)
    route = _route(case, device, prior)
    if grouped:
        # Routed references only consume active banks, so only those experts are
        # decoded. The cached decode covers the whole bank for the other families.
        assert route is not None
        logical_shape = (
            len(route.expert_indices_cpu),
            case.out_features,
            case.in_features,
        )
        logical = tuple(
            dequantize_logical(
                weight.index_select(0, route.expert_indices),
                tensor_type,
                logical_shape,
                device=device,
            )
            for weight, tensor_type in zip(packed, types, strict=True)
        )
    else:
        logical = cached_logical
    seed = _identity_seed(case, 0)
    if case.operation in {
        "OrdinaryForward",
        "GroupedForward",
        "GroupedForwardPair",
        "FixedGroupedForward",
    }:
        shape = (
            (case.rows, case.in_features)
            if case.operation != "FixedGroupedForward"
            else (case.rows, 8, case.in_features)
        )
        input_tensor = _random_bf16(shape, seed, device)
    else:
        input_tensor = None
    if case.operation == "OrdinaryBackward":
        grad_shapes = ((case.rows, case.out_features),)
    elif case.operation in {"GroupedBackward", "GroupedBackwardPair"}:
        grad_shapes = tuple((case.rows, case.out_features) for _ in packed)
    elif case.operation == "FixedGroupedBackward":
        grad_shapes = ((case.rows, 8, case.out_features),)
    else:
        grad_shapes = ()
    grads = tuple(
        _random_bf16(shape, seed + index + 1, device)
        for index, shape in enumerate(grad_shapes)
    )
    return PreparedCase(
        case,
        packed,
        logical,
        types,
        input_tensor,
        grads,
        route,
        resolved_family,
        None if prior is None else prior.value,
    )


def _gmm(
    lhs: torch.Tensor, rhs: torch.Tensor, groups: torch.Tensor, config: dict[str, int]
) -> torch.Tensor:
    return gmm(
        lhs,
        rhs,
        groups,
        preferred_element_type=lhs.dtype,
        config=config,
    ).contiguous()


def bf16_forward_reference(
    input_tensor: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return torch.mm(input_tensor, logical_weight.transpose(0, 1)).contiguous()


def bf16_backward_reference(
    grad_output: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return torch.mm(grad_output, logical_weight).contiguous()


def _active_routed_weight(
    logical_weight: torch.Tensor, expert_indices: torch.Tensor
) -> torch.Tensor:
    # Callers may provide the whole synthetic bank or the already-selected
    # active banks. Both forms occur in focused tests and deployment
    # preparation: a bank wider than the synthetic width that matches the route
    # count is already selected, and anything else is indexed by the route.
    if (
        logical_weight.shape[0] != SYNTHETIC_EXPERTS
        and logical_weight.shape[0] == expert_indices.numel()
    ):
        return logical_weight
    return logical_weight.index_select(0, expert_indices)


def routed_forward_reference(
    input_tensor: torch.Tensor,
    logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    expert_prior: str,
) -> torch.Tensor:
    selected = _active_routed_weight(logical_weight, expert_indices).transpose(1, 2)
    config = gmm_config(
        input_tensor.shape[0],
        input_tensor.shape[1],
        selected.shape[-1],
        selected.stride(1) == 1,
        expert_prior,
    )
    return _gmm(input_tensor, selected, group_sizes, config)


def routed_backward_reference(
    grad_output: torch.Tensor,
    logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    expert_prior: str,
) -> torch.Tensor:
    selected = _active_routed_weight(logical_weight, expert_indices).contiguous()
    config = gmm_config(
        grad_output.shape[0],
        grad_output.shape[1],
        selected.shape[-1],
        selected.stride(1) == 1,
        expert_prior,
    )
    return _gmm(grad_output, selected, group_sizes, config)


def routed_backward_pair_reference(
    first_grad_output: torch.Tensor,
    second_grad_output: torch.Tensor,
    first_logical_weight: torch.Tensor,
    second_logical_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    expert_prior: str,
) -> torch.Tensor:
    first = routed_backward_reference(
        first_grad_output,
        first_logical_weight,
        expert_indices,
        group_sizes,
        expert_prior=expert_prior,
    )
    second = routed_backward_reference(
        second_grad_output,
        second_logical_weight,
        expert_indices,
        group_sizes,
        expert_prior=expert_prior,
    )
    return torch.add(first, second).contiguous()


def fixed_forward_reference(
    input_tensor: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return (
        torch.bmm(input_tensor.permute(1, 0, 2), logical_weight.transpose(1, 2))
        .permute(1, 0, 2)
        .contiguous()
    )


def fixed_backward_reference(
    grad_output: torch.Tensor, logical_weight: torch.Tensor
) -> torch.Tensor:
    return (
        torch.bmm(grad_output.permute(1, 0, 2), logical_weight)
        .permute(1, 0, 2)
        .contiguous()
    )


def _routed_forward_reference(
    input_tensor: torch.Tensor,
    logical: torch.Tensor,
    route: RouteData,
    expert_prior: str,
) -> torch.Tensor:
    return routed_forward_reference(
        input_tensor,
        logical,
        route.expert_indices,
        route.group_sizes,
        expert_prior=expert_prior,
    )


def _routed_backward_reference(
    grad_outputs: tuple[torch.Tensor, ...],
    logical: tuple[torch.Tensor, ...],
    route: RouteData,
    expert_prior: str,
) -> torch.Tensor:
    if len(logical) == 1:
        return routed_backward_reference(
            grad_outputs[0],
            logical[0],
            route.expert_indices,
            route.group_sizes,
            expert_prior=expert_prior,
        )
    return routed_backward_pair_reference(
        grad_outputs[0],
        grad_outputs[1],
        logical[0],
        logical[1],
        route.expert_indices,
        route.group_sizes,
        expert_prior=expert_prior,
    )


def external_reference(
    prepared: PreparedCase,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    case = prepared.case
    if case.operation == "OrdinaryForward":
        assert prepared.input is not None
        return bf16_forward_reference(prepared.input, prepared.logical_weights[0])
    if case.operation == "OrdinaryBackward":
        return bf16_backward_reference(
            prepared.grad_outputs[0], prepared.logical_weights[0]
        )
    if case.operation in {"GroupedForward", "GroupedForwardPair"}:
        assert prepared.input is not None and prepared.route is not None
        prior = prepared.expert_prior
        assert prior is not None
        values = tuple(
            _routed_forward_reference(prepared.input, weight, prepared.route, prior)
            for weight in prepared.logical_weights
        )
        return values[0] if len(values) == 1 else values
    if case.operation == "GroupedBackward" or case.operation == "GroupedBackwardPair":
        assert prepared.route is not None
        prior = prepared.expert_prior
        assert prior is not None
        return _routed_backward_reference(
            prepared.grad_outputs, prepared.logical_weights, prepared.route, prior
        )
    logical = prepared.logical_weights[0]
    if case.operation == "FixedGroupedForward":
        assert prepared.input is not None
        return fixed_forward_reference(prepared.input, logical)
    return fixed_backward_reference(prepared.grad_outputs[0], logical)
