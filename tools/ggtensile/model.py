"""Passive problem types, problem sizes, and kernel instances."""

from dataclasses import dataclass
from typing import Self, cast

from tools.quant_formats import ALL_QUANT_FORMATS

from .identity import (
    GFX1151_TARGET,
    KernelFamily,
    KernelTarget,
    problem_type_mapping,
)
from .schema import SchemaError, integer, require, strict_mapping


@dataclass(frozen=True)
class ProblemType:
    operation_type: str
    quant_data_type: str
    data_type_a: str
    data_type_b: str
    dest_data_type: str
    compute_data_type: str
    transpose_a: bool
    transpose_b: bool

    @classmethod
    def for_family(cls, family: KernelFamily, quant_data_type: str) -> Self:
        mapping = problem_type_mapping(family, quant_data_type)
        return cls(
            operation_type=family.value,
            quant_data_type=quant_data_type,
            data_type_a=cast(str, mapping["DataTypeA"]),
            data_type_b=cast(str, mapping["DataTypeB"]),
            dest_data_type=cast(str, mapping["DestinationDataType"]),
            compute_data_type=cast(str, mapping["ComputeDataType"]),
            transpose_a=cast(bool, mapping["TransposeA"]),
            transpose_b=cast(bool, mapping["TransposeB"]),
        )

    @classmethod
    def mmq_forward(cls, quant_data_type: str) -> Self:
        return cls.for_family(KernelFamily.OrdinaryForward, quant_data_type)

    @classmethod
    def mmq_backward(cls, quant_data_type: str) -> Self:
        return cls.for_family(KernelFamily.OrdinaryBackward, quant_data_type)

    @classmethod
    def grouped_mmq_backward(cls, quant_data_type: str) -> Self:
        return cls.for_family(KernelFamily.GroupedBackward, quant_data_type)


@dataclass(frozen=True)
class ProblemSize:
    """Exact problem coordinates interpreted by the selected ProblemType.

    `m` is the row count (routed rows for the grouped families, tokens for the
    batched family), `n` is the weight's `out_features` (its packed rows) and `k`
    is its `in_features` (the values per packed row), for backward families as
    well. A forward kernel writes `n` and reduces over `k`. A backward kernel
    writes `k` and reduces over `n`.
    """

    m: int
    n: int
    k: int

    def to_mapping(self) -> dict[str, int]:
        return {"M": self.m, "N": self.n, "K": self.k}

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        item = strict_mapping(
            value,
            name="Problem",
            keys=frozenset({"M", "N", "K"}),
        )
        problem_size = cls(
            m=integer(item, "M"),
            n=integer(item, "N"),
            k=integer(item, "K"),
        )
        if min(problem_size.m, problem_size.n, problem_size.k) <= 0:
            raise SchemaError("Problem dimensions must be positive")
        return problem_size


@dataclass(frozen=True)
class GroupedBackwardProblem:
    """One aggregate routed backward problem over the packed expert bank."""

    quant_data_type: str
    aggregate_rows: int
    out_features: int
    in_features: int
    physical_experts: int = 256
    max_route_entries: int = 256

    @property
    def problem_size(self) -> ProblemSize:
        return ProblemSize(self.aggregate_rows, self.out_features, self.in_features)


@dataclass(frozen=True)
class BatchedForwardProblem:
    """One exact batched forward problem, including its non-routed group axis."""

    quant_data_type: str
    tokens: int
    out_features: int
    in_features: int
    groups: int

    @property
    def packed_row_bytes(self) -> int:
        quant = ALL_QUANT_FORMATS[self.quant_data_type]
        require(
            self.in_features % quant.block_values == 0,
            "failed requirement: self.in_features % quant.block_values == 0",
        )
        return self.in_features // quant.block_values * quant.block_bytes

    @property
    def bytes_per_group(self) -> int:
        return self.out_features * self.packed_row_bytes

    @property
    def total_activation_rows(self) -> int:
        return self.tokens * self.groups


@dataclass(frozen=True)
class BatchedBackwardProblem:
    """One exact batched backward problem, including its non-routed group axis."""

    quant_data_type: str
    tokens: int
    out_features: int
    in_features: int
    groups: int

    @property
    def packed_row_bytes(self) -> int:
        quant = ALL_QUANT_FORMATS[self.quant_data_type]
        require(
            self.in_features % quant.block_values == 0,
            "failed requirement: self.in_features % quant.block_values == 0",
        )
        return self.in_features // quant.block_values * quant.block_bytes

    @property
    def bytes_per_group(self) -> int:
        return self.out_features * self.packed_row_bytes


@dataclass(frozen=True)
class KernelInstance:
    """A family, exact problem, and complete kernel specification.

    This record is intentionally passive. Parsing, validation, identity, launch
    derivation, and emission are owned by the family registry and consumers.
    """

    family: KernelFamily
    target: KernelTarget
    problem_type: ProblemType
    problem: object
    kernel_spec: object

    @classmethod
    def for_gfx1151(
        cls,
        family: KernelFamily,
        problem_type: ProblemType,
        problem: object,
        kernel_spec: object,
    ) -> Self:
        return cls(family, GFX1151_TARGET, problem_type, problem, kernel_spec)
