"""Render concrete HIP C++ entry points compiled into standalone code objects."""

from dataclasses import dataclass
from enum import Enum

from tools.quant_formats import QuantType

WAVE_SIZE = 32
SPLIT_K_STEP = 32

_FORWARD_SRAM_STRIDE = {
    "Q2_K": 100,
    "Q3_K": 84,
    "IQ2_S": 84,
    "Q6_K": 76,
    "Q8_0": 76,
    "Q2_0": 76,
    "Q4_0": 76,
    "Q5_0": 76,
    "IQ2_XXS": 76,
    "IQ4_NL": 76,
    "IQ4_XS": 76,
    "Q4_K": 76,
    "Q5_K": 76,
}
_FORWARD_COMPACT_STRIDE = {"Q2_K": 40}
_FORWARD_TILE_Y_K = 36
_FORWARD_META_STRIDE = 4
_FORWARD_TABLE_BYTES = 1024


class ForwardKind(str, Enum):
    QUANTIZE = "quantize"
    DENSE = "dense"
    GROUPED_SERIAL = "grouped_serial"
    GROUPED_ROW_TASK = "grouped_row_task"
    BATCHED = "batched"
    ROW_TASK_SETUP = "row_task_setup"


class GroupedBackwardKind(str, Enum):
    ROW_TASK = "row_task"
    PAIR_TASK = "pair_task"
    BATCHED_Q8_0 = "batched_q8_0"


@dataclass(frozen=True)
class ForwardConfig:
    kind: ForwardKind
    quant_type: QuantType | None = None
    j: int = 0
    nrows_weight: int = 0
    blocks_per_weight_row: int = 0
    groups: int = 0
    mixed_j32_tails: bool = False
    mixed_j16_tails: bool = False
    mixed_q2_k: bool = False
    mixed_j32_rows: tuple[int, int] = (0, 0)
    full_i: bool = False
    full_j: bool = False
    prefetch_activation: bool = False
    compact_tile: bool = False
    hoisted_epilogue: bool = False
    staged_epilogue: bool = False
    fragment_activation: bool = False
    tail_values: int = 0
    table_decode: bool = False
    pair_bank: bool = False

    def __post_init__(self) -> None:
        rows_a, rows_b = self.mixed_j32_rows
        if self.pair_bank and self.kind not in {
            ForwardKind.GROUPED_SERIAL,
            ForwardKind.GROUPED_ROW_TASK,
        }:
            raise ValueError(
                "a paired bank body only exists for the routed grouped shapes"
            )
        if self.compact_tile and self.quant_type is not QuantType.Q2_K:
            raise ValueError("compact_tile is supported for Q2_K only")
        if self.mixed_j16_tails and not self.mixed_j32_tails:
            raise ValueError("a J16 tail needs the J32 tail it hangs off")
        if self.mixed_j16_tails and self.quant_type not in (
            QuantType.Q2_0,
            QuantType.IQ2_S,
            QuantType.Q4_K,
            QuantType.Q5_K,
        ):
            raise ValueError("the J16 tail needs a qualified routed K/IQ shape")
        if self.mixed_j32_tails:
            if self.kind != ForwardKind.GROUPED_SERIAL or self.j != 64:
                raise ValueError("mixed J32 tails require the grouped J64 shape")
            qualified_shapes = {
                QuantType.IQ2_S: ((2048, 2),),
                QuantType.Q2_0: ((2560, 3), (640, 10)),
                QuantType.Q4_K: ((2048, 2),),
                QuantType.Q5_K: ((2048, 2),),
            }
            if (
                self.quant_type not in qualified_shapes
                or (self.nrows_weight, self.blocks_per_weight_row)
                not in qualified_shapes[self.quant_type]
            ):
                raise ValueError("mixed J32 tails require a qualified grouped shape")
            if (rows_a == 0) != (rows_b == 0):
                raise ValueError("mixed J32 row bounds must both be zero or positive")
            if rows_a < 0 or rows_b < 0 or (rows_a > 0 and rows_a >= rows_b):
                raise ValueError("mixed J32 row bounds must be ordered distinct values")
            if self.quant_type != QuantType.Q4_K and self.mixed_j32_rows != (0, 0):
                raise ValueError(
                    "this type's mixed J32 tails do not accept aggregate bounds"
                )
        elif self.mixed_j32_rows != (0, 0):
            raise ValueError("mixed J32 row bounds require mixed J32 tails")
        if self.table_decode and (
            self.kind not in (ForwardKind.DENSE, ForwardKind.GROUPED_SERIAL)
            or self.quant_type not in {QuantType.Q2_0, QuantType.Q5_0}
        ):
            raise ValueError("the level table is a Q2_0 or Q5_0 mechanism")
        if (
            self.table_decode
            and self.kind == ForwardKind.GROUPED_SERIAL
            and self.quant_type != QuantType.Q2_0
        ):
            raise ValueError("the grouped level table serves the routed Q2_0 shape")
        if self.tail_values:
            if self.kind not in (ForwardKind.DENSE, ForwardKind.GROUPED_SERIAL):
                raise ValueError(
                    "a tail stage requires the dense or routed serial shape"
                )
            if self.tail_values != 128:
                raise ValueError("a tail stage holds one 128-value vector dot call")
            if self.quant_type not in {
                QuantType.IQ4_NL,
                QuantType.Q2_0,
                QuantType.Q4_0,
                QuantType.Q5_0,
                QuantType.Q8_0,
            }:
                raise ValueError(
                    "a tail stage needs a loader that can address a half stage"
                )

    @property
    def tile_i(self) -> int:
        return 64

    @property
    def block(self) -> tuple[int, int, int]:
        return (WAVE_SIZE, 4, 1)

    @property
    def threads(self) -> int:
        return self.block[0] * self.block[1]

    @property
    def dynamic_shared_bytes(self) -> int:
        if self.kind in (ForwardKind.QUANTIZE, ForwardKind.ROW_TASK_SETUP):
            return 0
        if self.quant_type is None:
            raise ValueError("forward dynamic LDS calculation requires a quant type")
        quant_name = self.quant_type.name
        stride = _FORWARD_SRAM_STRIDE.get(quant_name)
        if stride is None:
            raise ValueError(f"no forward LDS stride is known for {quant_name}")
        if self.compact_tile:
            stride = _FORWARD_COMPACT_STRIDE.get(quant_name, stride)
        if self.fragment_activation:
            tile_y = self.j * _FORWARD_META_STRIDE
        else:
            tile_y = -(-(self.j * _FORWARD_TILE_Y_K) // self.threads) * self.threads
        table_bytes = _FORWARD_TABLE_BYTES if self.table_decode else 0
        return 4 * (tile_y + self.tile_i * stride) + table_bytes


_DENSE_BWD_QUANT_TYPES = (
    QuantType.Q2_0,
    QuantType.Q4_0,
    QuantType.Q5_0,
    QuantType.IQ4_NL,
    QuantType.IQ4_XS,
    QuantType.Q8_0,
    QuantType.Q3_K,
    QuantType.Q4_K,
    QuantType.Q5_K,
    QuantType.Q6_K,
)


@dataclass(frozen=True)
class DenseBackwardConfig:
    """Deployed dense-backward tile configuration."""

    quant_type: QuantType
    n_tiles: int
    k_iteration: int
    group_m: int
    m_tiles_per_wave: int
    prefetch_local: bool
    full_tiles: bool
    prefetch_packed: bool
    lds_padding: int
    vector_local_load: bool
    lds_swizzle_chunk: int
    pack_q5_quant_bytes: bool
    pack_q6_quant_bytes: bool
    exact_out_features: int = 0
    exact_in_features: int = 0
    active_waves: int = 4
    split_k: int = 0
    stages: int = 1
    prefetch_a_fragments: bool = False
    min_waves: int = 2

    def __post_init__(self) -> None:
        if self.quant_type not in _DENSE_BWD_QUANT_TYPES:
            raise ValueError(
                f"dense backward does not support quant_type={self.quant_type.name}"
            )
        if not 1 <= self.stages <= 4:
            raise ValueError("dense backward stages must be between 1 and 4")
        if self.prefetch_a_fragments and not self.prefetch_local:
            raise ValueError("activation prefetch needs the local prefetch schedule")


@dataclass(frozen=True)
class GroupedBackwardConfig:
    """Deployed grouped or batched backward tile configuration."""

    kind: GroupedBackwardKind
    quant_type: QuantType
    out_features: int
    in_features: int
    threads: int
    n_tiles: int
    m_tiles: int
    min_waves: int = 2
    stages: int = 2
    k_stage: int = 32
    lds_padding: int = 0
    lds_swizzle: int = 0
    lds_swizzle_grain: int = 0
    skip_inactive: bool = False
    groups: int = 0

    def __post_init__(self) -> None:
        if self.threads <= 0 or self.threads % WAVE_SIZE:
            raise ValueError(
                "grouped backward threads must be a positive wave multiple"
            )
        if self.n_tiles <= 0 or self.n_tiles % 2 or self.m_tiles <= 0:
            raise ValueError(
                "grouped backward requires positive even n_tiles and positive m_tiles"
            )
        if self.out_features <= 0 or self.in_features <= 0:
            raise ValueError("grouped backward requires positive out/in features")
        if self.lds_padding < 0 or self.lds_padding % 8:
            raise ValueError("LDS padding must be a non-negative multiple of 8")
        if self.kind is GroupedBackwardKind.BATCHED_Q8_0:
            if self.quant_type is not QuantType.Q8_0 or self.groups <= 0:
                raise ValueError("batched_q8_0 requires Q8_0 and positive groups")
            return
        if self.stages < 2 or self.k_stage <= 0 or self.k_stage % 16:
            raise ValueError(
                "row-task grouped backward requires stages >= 2 and k_stage % 16 == 0"
            )

    @property
    def column_tile(self) -> int:
        return self.n_tiles * 16

    @property
    def row_tile(self) -> int:
        return (self.threads // WAVE_SIZE) * self.m_tiles * 16

    @property
    def block(self) -> tuple[int, int, int]:
        return (self.threads, 1, 1)


@dataclass(frozen=True)
class SplitKReduceConfig:
    """Deterministic reduction over split-contraction partial tiles."""


@dataclass(frozen=True)
class MmbConfig:
    """One MMB prepacked kernel build configuration (all geometry required)."""

    quant_type: QuantType
    pair: bool
    forward: bool
    out_features: int
    in_features: int
    threads: int
    n_tiles: int
    k_stage: int
    stages: int
    m_tiles_per_wave: int
    swizzle: int
    grain: int
    padding: int
    a_all_k: bool
    min_waves: int

    def __post_init__(self) -> None:
        if self.threads <= 0 or self.threads % WAVE_SIZE:
            raise ValueError("MMB threads must be a positive multiple of 32")
        if self.stages < 2:
            raise ValueError("MMB requires at least two LDS stages")
        if self.out_features % 16 or self.in_features % 256:
            raise ValueError(
                "MMB prepack requires out_features % 16 == 0 and in_features % 256 == 0"
            )
        written = self.out_features if self.forward else self.in_features
        if written % self.column_tile:
            raise ValueError(
                f"written axis {written} is not divisible by column tile "
                f"{self.column_tile}"
            )

    @property
    def body_name(self) -> str:
        prefix = "grouped_mmb_pair_" if self.pair else "grouped_mmb_"
        return prefix + ("forward_body" if self.forward else "backward_body")

    @property
    def column_tile(self) -> int:
        return self.n_tiles * 16

    @property
    def row_tile(self) -> int:
        return (self.threads // WAVE_SIZE) * self.m_tiles_per_wave * 16

    @property
    def block(self) -> tuple[int, int, int]:
        return (self.threads, 1, 1)


KernelConfig = (
    ForwardConfig
    | DenseBackwardConfig
    | GroupedBackwardConfig
    | SplitKReduceConfig
    | MmbConfig
)


def split_k_step(k_iteration: int) -> int:
    """Return the split-K slice quantum: the stage width, at least the decode step."""

    return max(SPLIT_K_STEP, k_iteration)


def split_k_chunk(out_features: int, slices: int, k_iteration: int = 0) -> int:
    """Return the split-K slice width, rounded up to the contraction step."""

    step = split_k_step(k_iteration)
    chunk = -(-out_features // slices)
    return -(-chunk // step) * step


_PREAMBLE = """// Generated by tools/build_kernels.py. Do not edit directly.
#ifdef __HIP_NO_HALF_OPERATORS__
#undef __HIP_NO_HALF_OPERATORS__
#endif
#ifdef __HIP_NO_HALF_CONVERSIONS__
#undef __HIP_NO_HALF_CONVERSIONS__
#endif

"""


def _cpp_bool(value: bool) -> str:
    return "true" if value else "false"


def _cpp_quant(quant_type: QuantType | None) -> str:
    if quant_type is None:
        raise ValueError("this kernel kind requires a quant type")
    return f"torch_ggml_ops::common::GGML_TYPE_{quant_type.name}"


def _cpp_forward_policy(config: ForwardConfig) -> str:
    return (
        "torch_ggml_ops::mmq::MmqForwardPolicy<"
        f"{_cpp_bool(config.compact_tile)}, "
        f"{_cpp_bool(config.fragment_activation)}, "
        f"{_cpp_bool(config.prefetch_activation)}, "
        f"{_cpp_bool(config.hoisted_epilogue)}, "
        f"{_cpp_bool(config.staged_epilogue)}>"
    )


_SINGLE_FWD_SIGNATURE = (
    "        const char * __restrict__ weights,\n"
    "        const int * __restrict__ activations,\n"
    "        __hip_bfloat16 * __restrict__ dst,"
)
_PAIR_FWD_SIGNATURE = (
    "        const char * __restrict__ weights_first,\n"
    "        const char * __restrict__ weights_second,\n"
    "        const int * __restrict__ activations,\n"
    "        __hip_bfloat16 * __restrict__ dst_first,\n"
    "        __hip_bfloat16 * __restrict__ dst_second,"
)


def _render_forward(symbol: str, config: ForwardConfig) -> str:
    if config.kind is ForwardKind.QUANTIZE:
        quant_type = _cpp_quant(config.quant_type)
        return (
            _PREAMBLE
            + f"""#include "mmq/quantize.cuh"

extern "C" __launch_bounds__(512, 1) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ input,
        torch_ggml_ops::mmq::block_q8_1_mmq * __restrict__ output,
        int64_t rows,
        int64_t rows_padded,
        int64_t k) {{
    torch_ggml_ops::mmq::quantize_bf16_mmq_q8_1_body<{quant_type}>(
        input, output, rows, rows_padded, k);
}}
"""
        )

    if config.kind is ForwardKind.ROW_TASK_SETUP:
        return (
            _PREAMBLE
            + f"""#include "common/row_tasks.cuh"

extern "C" __launch_bounds__(256, 1) __global__
void {symbol}(
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int32_t * __restrict__ task_count,
        int32_t * __restrict__ task_experts,
        int32_t * __restrict__ task_row_starts,
        int32_t * __restrict__ task_row_ends,
        int num_experts,
        int num_groups,
        int nrows_activation,
        int row_tile,
        int task_capacity) {{
    torch_ggml_ops::common::grouped_mmq_build_row_tasks_body(
        expert_indices,
        expert_offsets,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        num_experts,
        num_groups,
        nrows_activation,
        row_tile,
        task_capacity);
}}
"""
        )

    prefix = _PREAMBLE + '#include "mmq/forward.cuh"\n\n'
    policy = _cpp_forward_policy(config)

    if config.kind is ForwardKind.DENSE:
        quant_type = _cpp_quant(config.quant_type)
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::mmq::MMQ_NTHREADS, 2) __global__
void {symbol}(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int nrows_weight,
        int nrows_activation,
        int nrows_activation_padded,
        int blocks_per_weight_row) {{
    torch_ggml_ops::mmq::dense_mmq_bf16_body<
        {quant_type},
        {config.j},
        {config.blocks_per_weight_row},
        {_cpp_bool(config.full_i)},
        {_cpp_bool(config.full_j)},
        {config.tail_values},
        {_cpp_bool(config.table_decode)},
        {policy}>(
        weights,
        activations,
        dst,
        nrows_weight,
        nrows_activation,
        nrows_activation_padded,
        blocks_per_weight_row);
}}
"""
        )

    if config.kind is ForwardKind.GROUPED_SERIAL:
        quant_type = _cpp_quant(config.quant_type)
        rows_a, rows_b = config.mixed_j32_rows
        grouped_signature = (
            _PAIR_FWD_SIGNATURE if config.pair_bank else _SINGLE_FWD_SIGNATURE
        )
        grouped_body = (
            "torch_ggml_ops::mmq::grouped_mmq_pair_bank_bf16_body"
            if config.pair_bank
            else "torch_ggml_ops::mmq::grouped_mmq_bf16_body"
        )
        grouped_arguments = (
            "weights_first,\n            weights_second,\n            activations,\n"
            "            dst_first,\n            dst_second,"
            if config.pair_bank
            else "weights,\n            activations,\n            dst,"
        )
        pair_arg = "" if config.pair_bank else "\n        false,"
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::mmq::MMQ_NTHREADS, 2) __global__
void {symbol}(
{grouped_signature}
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {{
    {grouped_body}<
        {quant_type},
        {config.j},
        {config.nrows_weight},
        {config.blocks_per_weight_row},
        {_cpp_bool(config.mixed_j32_tails)},
        {_cpp_bool(config.mixed_q2_k)},
        {rows_a},
        {rows_b},
        {config.tail_values},
        {_cpp_bool(config.mixed_j16_tails)},
        {_cpp_bool(config.table_decode)},{pair_arg}
        {policy}>(
            {grouped_arguments}
            expert_indices,
            expert_offsets,
            num_experts,
            nrows_weight,
            nrows_activation,
            blocks_per_weight_row,
            bytes_per_expert);
}}
"""
        )

    if config.kind is ForwardKind.GROUPED_ROW_TASK:
        quant_type = _cpp_quant(config.quant_type)
        if config.pair_bank:
            return (
                prefix
                + f"""extern "C" __launch_bounds__(torch_ggml_ops::mmq::MMQ_NTHREADS, 2) __global__
void {symbol}(
{_PAIR_FWD_SIGNATURE}
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int num_experts,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {{
    (void) num_experts;
    (void) nrows_weight;
    (void) blocks_per_weight_row;
    torch_ggml_ops::mmq::grouped_mmq_pair_bank_row_task_body<
        {quant_type},
        {config.j},
        {config.nrows_weight},
        {config.blocks_per_weight_row},
        {policy}>(
            weights_first,
            weights_second,
            activations,
            dst_first,
            dst_second,
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            nrows_activation,
            bytes_per_expert);
}}
"""
            )
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::mmq::MMQ_NTHREADS, 2) __global__
void {symbol}(
{_SINGLE_FWD_SIGNATURE}
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int nrows_activation,
        int64_t bytes_per_expert) {{
    torch_ggml_ops::mmq::grouped_mmq_row_task_body<
        {quant_type},
        {config.j},
        {config.nrows_weight},
        {config.blocks_per_weight_row},
        false,
        {policy}>(
            weights,
            activations,
            dst,
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            nrows_activation,
            bytes_per_expert);
}}
"""
        )

    if config.kind is ForwardKind.BATCHED:
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::mmq::MMQ_NTHREADS, 2) __global__
void {symbol}(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int tokens,
        int nrows_weight,
        int64_t bytes_per_group) {{
    torch_ggml_ops::mmq::batched_mmq_q8_0_bf16_body<
        {config.j},
        {config.groups},
        {config.blocks_per_weight_row}>(
            weights,
            activations,
            dst,
            tokens,
            nrows_weight,
            bytes_per_group);
}}
"""
        )

    raise ValueError(f"unsupported forward kind {config.kind}")


def _render_split_k_reduce(symbol: str) -> str:
    return (
        _PREAMBLE
        + f"""#include "mmq/backward_dense.cuh"

extern "C" __launch_bounds__(256, 4) __global__
void {symbol}(
        const float * __restrict__ partials,
        __hip_bfloat16 * __restrict__ grad_input,
        int rows,
        int in_features,
        int splits) {{
    torch_ggml_ops::mmq::dense_mmq_grad_input_splitk_reduce_body(
        partials, grad_input, rows, in_features, splits);
}}
"""
    )


def _render_dense_backward(symbol: str, config: DenseBackwardConfig) -> str:
    if config.split_k:
        return (
            _PREAMBLE
            + f"""#include "mmq/backward_dense.cuh"

extern "C" __launch_bounds__(torch_ggml_ops::mmq::BACKWARD_THREADS, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        float * __restrict__ partials,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int split_chunk) {{
    torch_ggml_ops::mmq::dense_mmq_grad_input_splitk_body<
        {_cpp_quant(config.quant_type)},
        {config.exact_out_features},
        {config.exact_in_features},
        {config.n_tiles},
        {config.k_iteration},
        {config.m_tiles_per_wave},
        {config.active_waves},
        {config.lds_swizzle_chunk},
        {_cpp_bool(config.prefetch_local)},
        {_cpp_bool(config.vector_local_load)},
        {config.stages},
        {_cpp_bool(config.prefetch_packed)},
        {_cpp_bool(config.pack_q5_quant_bytes)},
        {_cpp_bool(config.pack_q6_quant_bytes)}>(
            grad_output,
            packed_weight,
            partials,
            rows,
            out_features,
            in_features,
            blocks_per_weight_row,
            split_chunk);
}}
"""
        )
    return (
        _PREAMBLE
        + f"""#include "mmq/backward_dense.cuh"

extern "C" __launch_bounds__(torch_ggml_ops::mmq::BACKWARD_THREADS, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row) {{
    torch_ggml_ops::mmq::dense_mmq_grad_input_body<
        {_cpp_quant(config.quant_type)},
        {config.exact_out_features},
        {config.exact_in_features},
        {config.n_tiles},
        {config.k_iteration},
        {config.group_m},
        {config.m_tiles_per_wave},
        {config.active_waves},
        {config.lds_padding},
        {config.lds_swizzle_chunk},
        {_cpp_bool(config.full_tiles)},
        {_cpp_bool(config.prefetch_local)},
        {_cpp_bool(config.vector_local_load)},
        {_cpp_bool(config.prefetch_a_fragments)},
        {config.stages},
        {_cpp_bool(config.prefetch_packed)},
        {_cpp_bool(config.pack_q5_quant_bytes)},
        {_cpp_bool(config.pack_q6_quant_bytes)},
        false>(
            grad_output,
            packed_weight,
            grad_input,
            nullptr,
            rows,
            out_features,
            in_features,
            blocks_per_weight_row,
            0,
            0);
}}
"""
    )


_ROW_TASK_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert"""

_ROW_TASK_VALUES = """        grad_output,
        packed_weight,
        grad_input,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        bytes_per_expert"""

_PAIR_ROW_TASK_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_packed_weight,
        const char * __restrict__ second_packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int num_experts,
        int rows,
        int64_t bytes_per_expert"""

_PAIR_ROW_TASK_VALUES = """        first_grad_output,
        second_grad_output,
        first_packed_weight,
        second_packed_weight,
        grad_input,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        num_experts,
        rows,
        bytes_per_expert"""


def _render_grouped_backward(symbol: str, config: GroupedBackwardConfig) -> str:
    if config.kind is GroupedBackwardKind.BATCHED_Q8_0:
        return (
            _PREAMBLE
            + '#include "mmq/backward_batched.cuh"\n\n'
            + f"""extern "C" __launch_bounds__({config.threads}, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int tokens,
        int out_features,
        int64_t bytes_per_group) {{
    (void) out_features;
    torch_ggml_ops::mmq::batched_mmq_q8_0_grad_input_body<
        {config.groups},
        {config.out_features},
        {config.in_features},
        {config.n_tiles},
        {config.m_tiles},
        {config.threads},
        {config.k_stage},
        {config.stages},
        {config.lds_swizzle},
        {config.lds_swizzle_grain},
        {config.lds_padding}>(
        grad_output,
        packed_weight,
        grad_input,
        tokens,
        bytes_per_group);
}}
"""
        )

    prefix = _PREAMBLE + '#include "mmq/backward_grouped.cuh"\n\n'
    template_args = (
        f"{_cpp_quant(config.quant_type)}, "
        f"{config.out_features}, {config.in_features}, "
        f"{config.stages}, {config.k_stage}, {config.n_tiles}, {config.m_tiles}, "
        f"{config.threads}, {config.lds_padding}, {config.lds_swizzle}, "
        f"{config.lds_swizzle_grain}, {_cpp_bool(config.skip_inactive)}"
    )

    if config.kind is GroupedBackwardKind.ROW_TASK:
        return (
            prefix
            + f"""extern "C" __launch_bounds__({config.threads}, {config.min_waves}) __global__
void {symbol}(
{_ROW_TASK_ARGUMENTS}) {{
    torch_ggml_ops::mmq::grouped_mmq_row_task_grad_input_body<{template_args}>(
{_ROW_TASK_VALUES});
}}
"""
        )

    if config.kind is GroupedBackwardKind.PAIR_TASK:
        return (
            prefix
            + f"""extern "C" __launch_bounds__({config.threads}, {config.min_waves}) __global__
void {symbol}(
{_PAIR_ROW_TASK_ARGUMENTS}) {{
    torch_ggml_ops::mmq::grouped_mmq_pair_row_task_grad_input_body<{template_args}>(
{_PAIR_ROW_TASK_VALUES});
}}
"""
        )

    raise ValueError(f"unsupported grouped backward kind {config.kind}")


def _render_mmb(symbol: str, config: MmbConfig) -> str:
    parameters = f"""{_cpp_quant(config.quant_type)},
        {config.out_features},
        {config.in_features},
        {config.stages},
        {config.k_stage},
        {config.n_tiles},
        {config.threads},
        {config.padding},
        {config.m_tiles_per_wave},
        {config.swizzle},
        {config.grain},
        {_cpp_bool(config.a_all_k)}"""
    task_arguments = """        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert"""
    task_values = """            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            bytes_per_expert);"""
    if config.pair and config.forward:
        signature = f"""        const char * __restrict__ first_prepacked,
        const char * __restrict__ second_prepacked,
        const __hip_bfloat16 * __restrict__ activations,
        __hip_bfloat16 * __restrict__ first_output,
        __hip_bfloat16 * __restrict__ second_output,
{task_arguments}"""
        values = f"""            first_prepacked,
            second_prepacked,
            activations,
            first_output,
            second_output,
{task_values}"""
    elif config.pair:
        signature = f"""        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_prepacked,
        const char * __restrict__ second_prepacked,
        __hip_bfloat16 * __restrict__ output,
{task_arguments}"""
        values = f"""            first_grad_output,
            second_grad_output,
            first_prepacked,
            second_prepacked,
            output,
{task_values}"""
    else:
        signature = f"""        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
{task_arguments}"""
        values = f"""            activations,
            prepacked,
            output,
{task_values}"""
    return f"""{_PREAMBLE}#include "mmb/grouped_mmb.cuh"

extern "C" __launch_bounds__({config.threads}, {config.min_waves}) __global__
void {symbol}(
{signature}) {{
    torch_ggml_ops::mmb::{config.body_name}<
        {parameters}>(
{values}
}}
"""


def render_wrapper(symbol: str, config: KernelConfig) -> str:
    """Return one concrete HIP C++ translation unit with no build-selector macros."""

    if isinstance(config, MmbConfig):
        return _render_mmb(symbol, config)
    if isinstance(config, ForwardConfig):
        return _render_forward(symbol, config)
    if isinstance(config, SplitKReduceConfig):
        return _render_split_k_reduce(symbol)
    if isinstance(config, DenseBackwardConfig):
        return _render_dense_backward(symbol, config)
    if isinstance(config, GroupedBackwardConfig):
        return _render_grouped_backward(symbol, config)
    raise TypeError(f"unsupported HIP kernel config {type(config).__name__}")
