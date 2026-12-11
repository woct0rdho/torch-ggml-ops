"""Canonical domain schema for problem types, algorithms, implementations, and keys.

Every layer of the infrastructure (catalogs, build, codegen, direct launch,
benchmarks, tests, and documentation audits) speaks these enums instead of
raw strings or duplicated lookup tables.
"""

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Self


class ProblemType(str, Enum):
    DENSE = "dense"
    GROUPED = "grouped"
    GROUPED_PAIR = "grouped_pair"
    BATCHED = "batched"


class Direction(str, Enum):
    FWD = "fwd"
    BWD = "bwd"


class Operation(str, Enum):
    DENSE_FWD = "dense_fwd"
    DENSE_BWD = "dense_bwd"
    GROUPED_FWD = "grouped_fwd"
    GROUPED_BWD = "grouped_bwd"
    GROUPED_PAIR_FWD = "grouped_pair_fwd"
    GROUPED_PAIR_BWD = "grouped_pair_bwd"
    BATCHED_FWD = "batched_fwd"
    BATCHED_BWD = "batched_bwd"

    @classmethod
    def from_parts(cls, problem_type: ProblemType, direction: Direction) -> Self:
        return cls(f"{problem_type.value}_{direction.value}")

    @classmethod
    def parse(cls, value: str | Self) -> Self:
        return value if isinstance(value, cls) else cls(value)

    @property
    def problem_type(self) -> ProblemType:
        return _OPERATION_PARTS[self][0]

    @property
    def direction(self) -> Direction:
        return _OPERATION_PARTS[self][1]

    @property
    def is_forward(self) -> bool:
        return self.direction is Direction.FWD

    @property
    def is_backward(self) -> bool:
        return self.direction is Direction.BWD

    @property
    def is_dense(self) -> bool:
        return self.problem_type is ProblemType.DENSE

    @property
    def is_batched(self) -> bool:
        return self.problem_type is ProblemType.BATCHED

    @property
    def is_routed(self) -> bool:
        return self.problem_type in (ProblemType.GROUPED, ProblemType.GROUPED_PAIR)

    @property
    def is_pair(self) -> bool:
        return self.problem_type is ProblemType.GROUPED_PAIR

    @property
    def weight_count(self) -> int:
        return 2 if self.is_pair else 1

    @property
    def cpp_index(self) -> int:
        return _OPERATION_INDEX[self]

    @property
    def cpp_constant(self) -> str:
        return _OPERATION_CPP_CONSTANT[self]

    @property
    def baseline_name(self) -> str:
        return _OPERATION_BASELINE[self]


_OPERATION_PARTS: dict[Operation, tuple[ProblemType, Direction]] = {
    Operation.DENSE_FWD: (ProblemType.DENSE, Direction.FWD),
    Operation.DENSE_BWD: (ProblemType.DENSE, Direction.BWD),
    Operation.GROUPED_FWD: (ProblemType.GROUPED, Direction.FWD),
    Operation.GROUPED_BWD: (ProblemType.GROUPED, Direction.BWD),
    Operation.GROUPED_PAIR_FWD: (ProblemType.GROUPED_PAIR, Direction.FWD),
    Operation.GROUPED_PAIR_BWD: (ProblemType.GROUPED_PAIR, Direction.BWD),
    Operation.BATCHED_FWD: (ProblemType.BATCHED, Direction.FWD),
    Operation.BATCHED_BWD: (ProblemType.BATCHED, Direction.BWD),
}

_OPERATION_INDEX: dict[Operation, int] = {
    op: index for index, op in enumerate(Operation)
}

_OPERATION_CPP_CONSTANT: dict[Operation, str] = {
    Operation.DENSE_FWD: "kDenseFwd",
    Operation.DENSE_BWD: "kDenseBwd",
    Operation.GROUPED_FWD: "kGroupedFwd",
    Operation.GROUPED_BWD: "kGroupedBwd",
    Operation.GROUPED_PAIR_FWD: "kGroupedPairFwd",
    Operation.GROUPED_PAIR_BWD: "kGroupedPairBwd",
    Operation.BATCHED_FWD: "kBatchedFwd",
    Operation.BATCHED_BWD: "kBatchedBwd",
}

_OPERATION_BASELINE: dict[Operation, str] = {
    Operation.DENSE_FWD: "torch.mm",
    Operation.DENSE_BWD: "torch.mm",
    Operation.GROUPED_FWD: "AITER gmm",
    Operation.GROUPED_BWD: "AITER gmm",
    Operation.GROUPED_PAIR_FWD: "two AITER gmm calls",
    Operation.GROUPED_PAIR_BWD: "two AITER gmm calls plus add",
    Operation.BATCHED_FWD: "torch.bmm",
    Operation.BATCHED_BWD: "torch.bmm",
}


class Algorithm(str, Enum):
    MMQ = "mmq"
    MMB = "mmb"


class Implementation(str, Enum):
    HIP = "hip"
    GGTENSILE = "ggtensile"


@dataclass(frozen=True)
class Category:
    """One `(algorithm, implementation)` kernel category."""

    algorithm: Algorithm
    implementation: Implementation

    @property
    def label(self) -> str:
        return f"{self.algorithm.value}:{self.implementation.value}"

    def __str__(self) -> str:
        return self.label

    @classmethod
    def parse(cls, value: str | Self) -> Self:
        if not isinstance(value, str):
            return value
        parts = value.split(":", 1)
        if len(parts) != 2:
            raise ValueError(
                f"invalid category {value!r}. Expected '<algorithm>:<implementation>'"
            )
        return cls(Algorithm(parts[0]), Implementation(parts[1]))


MMQ_HIP = Category(Algorithm.MMQ, Implementation.HIP)
MMQ_GGTENSILE = Category(Algorithm.MMQ, Implementation.GGTENSILE)
MMB_HIP = Category(Algorithm.MMB, Implementation.HIP)
ALL_CATEGORIES: tuple[Category, ...] = (MMQ_HIP, MMQ_GGTENSILE, MMB_HIP)


class GridY(str, Enum):
    """What supplies a launch plan's middle grid extent."""

    STATIC = "static"
    ROUTE_ENTRIES = "route_entries"
    TASK_CAPACITY = "task_capacity"


@dataclass(frozen=True)
class ProblemKey:
    """Exact problem shape key for catalog selection, caching, and reporting."""

    operation: Operation
    quant_type: str
    rows: int
    out_features: int
    in_features: int
    groups: int = 1

    @property
    def identity(self) -> str:
        text = (
            f"{self.operation.value}|{self.quant_type}|{self.rows}|"
            f"{self.out_features}|{self.in_features}"
        )
        if self.operation.is_batched:
            text = f"{text}|{self.groups}"
        return hashlib.sha256(text.encode()).hexdigest()[:16]
