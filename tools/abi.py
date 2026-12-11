"""Typed kernel argument layouts (ABIs) shared by codegen, launch, and tests."""

import ctypes
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


class KernelArgumentKind(Enum):
    GlobalBuffer = "global_buffer"
    ByValue = "by_value"


class KernelValueType(Enum):
    Struct = "struct"
    BFloat16 = "bf16"
    Int32 = "i32"
    Int64 = "i64"
    UInt32 = "u32"
    UInt64 = "u64"


@dataclass(frozen=True)
class KernelArgument:
    name: str
    kind: KernelArgumentKind
    value_type: KernelValueType

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("kernel argument name must not be empty")
        if self.kind is KernelArgumentKind.ByValue and self.value_type not in {
            KernelValueType.Int32,
            KernelValueType.Int64,
            KernelValueType.UInt32,
            KernelValueType.UInt64,
        }:
            raise ValueError("by-value kernel arguments require an integer type")

    @property
    def size(self) -> int:
        if self.kind is KernelArgumentKind.GlobalBuffer:
            return 8
        return {
            KernelValueType.Int32: 4,
            KernelValueType.Int64: 8,
            KernelValueType.UInt32: 4,
            KernelValueType.UInt64: 8,
        }[self.value_type]

    @property
    def alignment(self) -> int:
        return self.size


@dataclass(frozen=True)
class KernelArgumentLayout:
    argument: KernelArgument
    offset: int

    @property
    def metadata_tuple(self) -> tuple[str, int, int, str, str]:
        return (
            self.argument.name,
            self.offset,
            self.argument.size,
            self.argument.kind.value,
            self.argument.value_type.value,
        )


@dataclass(frozen=True)
class PackedKernelArguments:
    """One packed kernarg segment and the pointer array passed to hipModuleLaunchKernel."""

    arguments: tuple[Any, ...]
    parameters: Any


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _ctype_value(argument: KernelArgument, value: int) -> Any:
    if argument.kind is KernelArgumentKind.GlobalBuffer:
        return ctypes.c_uint64(value)
    constructor = {
        KernelValueType.Int32: ctypes.c_int32,
        KernelValueType.Int64: ctypes.c_int64,
        KernelValueType.UInt32: ctypes.c_uint32,
        KernelValueType.UInt64: ctypes.c_uint64,
    }[argument.value_type]
    return constructor(value)


def pointer_argument(name: str, value_type: KernelValueType) -> KernelArgument:
    return KernelArgument(name, KernelArgumentKind.GlobalBuffer, value_type)


def value_argument(name: str, value_type: KernelValueType) -> KernelArgument:
    return KernelArgument(name, KernelArgumentKind.ByValue, value_type)


@dataclass(frozen=True)
class KernelAbi:
    """Positional kernarg layout for one kernel signature."""

    arguments: tuple[KernelArgument, ...]
    segment_alignment: int = 8

    def __post_init__(self) -> None:
        if not self.arguments:
            raise ValueError("kernel ABI requires at least one argument")
        names = tuple(argument.name for argument in self.arguments)
        if len(names) != len(set(names)):
            raise ValueError("kernel ABI argument names must be unique")
        if self.segment_alignment <= 0:
            raise ValueError("kernel ABI segment alignment must be positive")
        if any(
            argument.alignment > self.segment_alignment for argument in self.arguments
        ):
            raise ValueError("kernel argument alignment exceeds segment alignment")

    @property
    def layout(self) -> tuple[KernelArgumentLayout, ...]:
        offset = 0
        result: list[KernelArgumentLayout] = []
        for argument in self.arguments:
            offset = _align(offset, argument.alignment)
            result.append(KernelArgumentLayout(argument, offset))
            offset += argument.size
        return tuple(result)

    @property
    def segment_size(self) -> int:
        final = self.layout[-1]
        return _align(
            final.offset + final.argument.size,
            self.segment_alignment,
        )

    @property
    def metadata_arguments(self) -> tuple[tuple[str, int, int, str, str], ...]:
        return tuple(item.metadata_tuple for item in self.layout)

    def argument(self, name: str) -> KernelArgumentLayout:
        for item in self.layout:
            if item.argument.name == name:
                return item
        raise KeyError(name)

    def offset(self, name: str) -> int:
        return self.argument(name).offset

    def pack(self, values: Mapping[str, int]) -> PackedKernelArguments:
        expected = {argument.name for argument in self.arguments}
        actual = set(values)
        if actual != expected:
            missing = sorted(expected - actual)
            unknown = sorted(actual - expected)
            raise ValueError(
                f"kernel ABI values do not match: missing={missing}, unknown={unknown}"
            )
        arguments = tuple(
            _ctype_value(argument, values[argument.name]) for argument in self.arguments
        )
        parameters = (ctypes.c_void_p * len(arguments))(
            *(
                ctypes.cast(ctypes.byref(argument), ctypes.c_void_p)
                for argument in arguments
            )
        )
        return PackedKernelArguments(arguments, parameters)


DENSE_FWD_ABI = KernelAbi(
    (
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("output", KernelValueType.BFloat16),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("nrows_activation_padded", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
    )
)

DENSE_BWD_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        value_argument("rows", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("in_features", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
    )
)

DENSE_BWD_SPLIT_K_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("partials", KernelValueType.Struct),
        value_argument("rows", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("in_features", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("split_chunk", KernelValueType.UInt32),
    )
)

SPLIT_K_REDUCE_ABI = KernelAbi(
    (
        pointer_argument("partials", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        value_argument("rows", KernelValueType.Int32),
        value_argument("in_features", KernelValueType.Int32),
        value_argument("splits", KernelValueType.Int32),
    )
)

BATCHED_FWD_ABI = KernelAbi(
    (
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("output", KernelValueType.BFloat16),
        value_argument("tokens", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("bytes_per_group", KernelValueType.UInt64),
    )
)

BATCHED_BWD_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        value_argument("tokens", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("bytes_per_group", KernelValueType.UInt64),
    )
)

GROUPED_FWD_ABI = KernelAbi(
    (
        pointer_argument("weights", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.UInt32),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_FWD_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("weights", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("nrows_activation", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_BWD_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("rows", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_BWD_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_PAIR_FWD_ABI = KernelAbi(
    (
        pointer_argument("weights_first", KernelValueType.Struct),
        pointer_argument("weights_second", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst_first", KernelValueType.BFloat16),
        pointer_argument("dst_second", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.UInt32),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_PAIR_FWD_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("weights_first", KernelValueType.Struct),
        pointer_argument("weights_second", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst_first", KernelValueType.BFloat16),
        pointer_argument("dst_second", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.UInt32),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_PAIR_BWD_ABI = KernelAbi(
    (
        pointer_argument("first_grad_output", KernelValueType.BFloat16),
        pointer_argument("second_grad_output", KernelValueType.BFloat16),
        pointer_argument("first_packed_weight", KernelValueType.Struct),
        pointer_argument("second_packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("rows", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_PAIR_BWD_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("first_grad_output", KernelValueType.BFloat16),
        pointer_argument("second_grad_output", KernelValueType.BFloat16),
        pointer_argument("first_packed_weight", KernelValueType.Struct),
        pointer_argument("second_packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("rows", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_MMB_ABI = KernelAbi(
    (
        pointer_argument("activations", KernelValueType.BFloat16),
        pointer_argument("prepacked", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_MMB_PAIR_FWD_ABI = KernelAbi(
    (
        pointer_argument("first_prepacked", KernelValueType.Struct),
        pointer_argument("second_prepacked", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.BFloat16),
        pointer_argument("first_dst", KernelValueType.BFloat16),
        pointer_argument("second_dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_MMB_PAIR_BWD_ABI = KernelAbi(
    (
        pointer_argument("first_grad_output", KernelValueType.BFloat16),
        pointer_argument("second_grad_output", KernelValueType.BFloat16),
        pointer_argument("first_prepacked", KernelValueType.Struct),
        pointer_argument("second_prepacked", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

ROW_TASK_SETUP_ABI = KernelAbi(
    (
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("num_groups", KernelValueType.Int32),
        value_argument("nrows_activation", KernelValueType.Int32),
        value_argument("row_tile", KernelValueType.Int32),
        value_argument("task_capacity", KernelValueType.Int32),
    )
)

Q8_1_QUANTIZER_ABI = KernelAbi(
    (
        pointer_argument("input", KernelValueType.BFloat16),
        pointer_argument("output", KernelValueType.Struct),
        value_argument("rows", KernelValueType.Int64),
        value_argument("rows_padded", KernelValueType.Int64),
        value_argument("k", KernelValueType.Int64),
    )
)

ALL_ABIS: Mapping[str, KernelAbi] = {
    "dense_fwd": DENSE_FWD_ABI,
    "dense_bwd": DENSE_BWD_ABI,
    "dense_bwd_split_k": DENSE_BWD_SPLIT_K_ABI,
    "split_k_reduce": SPLIT_K_REDUCE_ABI,
    "batched_fwd": BATCHED_FWD_ABI,
    "batched_bwd": BATCHED_BWD_ABI,
    "grouped_fwd": GROUPED_FWD_ABI,
    "grouped_fwd_row_task": GROUPED_FWD_ROW_TASK_ABI,
    "grouped_bwd": GROUPED_BWD_ABI,
    "grouped_bwd_row_task": GROUPED_BWD_ROW_TASK_ABI,
    "grouped_pair_fwd": GROUPED_PAIR_FWD_ABI,
    "grouped_pair_fwd_row_task": GROUPED_PAIR_FWD_ROW_TASK_ABI,
    "grouped_pair_bwd": GROUPED_PAIR_BWD_ABI,
    "grouped_pair_bwd_row_task": GROUPED_PAIR_BWD_ROW_TASK_ABI,
    "grouped_mmb": GROUPED_MMB_ABI,
    "grouped_mmb_pair_fwd": GROUPED_MMB_PAIR_FWD_ABI,
    "grouped_mmb_pair_bwd": GROUPED_MMB_PAIR_BWD_ABI,
    "row_task_setup": ROW_TASK_SETUP_ABI,
    "q8_1_quantizer": Q8_1_QUANTIZER_ABI,
}
