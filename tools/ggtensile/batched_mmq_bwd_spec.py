"""Typed contract and derived state for batched Q8_0 backward."""

from dataclasses import dataclass, replace

from tools.quant_formats import GGTENSILE_GROUPED_FORMATS
from tools.work_group_mapping import (
    mapped_grid_extent,
    mapped_m_tile_count,
)

from .mmq_bwd_physical import BackwardPhysicalPlan, derive_backward_physical_plan
from .mmq_bwd_spec import (
    BackwardKernelSpec,
    BackwardProblemContract,
    DerivedBackwardState,
    backward_mechanism_contract,
)
from .model import BatchedBackwardProblem, ProblemSize
from .physical_resources import GFX1151_RESOURCE_CAPACITY, PhysicalResourceUsage
from .schema import require, strict_mapping, string


@dataclass(frozen=True)
class BatchedBackwardScalarPlan:
    group_byte_offset: int


@dataclass(frozen=True)
class BatchedBackwardPhysicalPlan:
    ordinary: BackwardPhysicalPlan
    resources: PhysicalResourceUsage
    scalar: BatchedBackwardScalarPlan


def derive_batched_backward_physical_plan(
    ordinary: BackwardPhysicalPlan,
) -> BatchedBackwardPhysicalPlan:
    group_byte_offset = (ordinary.registers.total_sgprs + 1) // 2 * 2
    total_sgprs = group_byte_offset + 2
    require(
        total_sgprs <= GFX1151_RESOURCE_CAPACITY.max_sgprs,
        "failed requirement: total_sgprs <= GFX1151_RESOURCE_CAPACITY.max_sgprs",
    )
    registers = replace(ordinary.registers, total_sgprs=total_sgprs)
    resources = replace(ordinary.resources, sgprs=total_sgprs)
    batched_ordinary = replace(ordinary, registers=registers, resources=resources)
    return BatchedBackwardPhysicalPlan(
        ordinary=batched_ordinary,
        resources=resources,
        scalar=BatchedBackwardScalarPlan(group_byte_offset),
    )


_U32_MAX = 0xFFFFFFFF


def validate_batched_backward_problem(problem: BatchedBackwardProblem) -> None:
    require(
        problem.quant_data_type == "Q8_0",
        'failed requirement: problem.quant_data_type == "Q8_0"',
    )
    for value in (
        problem.tokens,
        problem.out_features,
        problem.in_features,
    ):
        require(0 < value <= _U32_MAX, "failed requirement: 0 < value <= _U32_MAX")
    require(
        1 <= problem.groups <= 65535,
        "failed requirement: 1 <= problem.groups <= 65535",
    )
    quant = GGTENSILE_GROUPED_FORMATS["Q8_0"]
    require(
        problem.in_features % quant.block_values == 0,
        "failed requirement: problem.in_features % quant.block_values == 0",
    )
    require(
        problem.out_features % 16 == 0,
        "failed requirement: problem.out_features % 16 == 0",
    )
    byte_counts = (
        problem.bytes_per_group,
        problem.tokens * problem.groups * problem.out_features * 2,
        problem.tokens * problem.groups * problem.in_features * 2,
    )
    require(
        all(value <= _U32_MAX for value in byte_counts),
        "failed requirement: all(value <= _U32_MAX for value in byte_counts)",
    )


@dataclass(frozen=True)
class BatchedBackwardProblemContract:
    quant_type: str = "Q8_0"
    out_features: int = 1024
    in_features: int = 4096
    groups: int = 8

    @classmethod
    def for_problem(
        cls, problem: BatchedBackwardProblem
    ) -> "BatchedBackwardProblemContract":
        validate_batched_backward_problem(problem)
        return cls(
            problem.quant_data_type,
            problem.out_features,
            problem.in_features,
            problem.groups,
        )

    def problem(self, tokens: int) -> BatchedBackwardProblem:
        return BatchedBackwardProblem(
            self.quant_type,
            tokens,
            self.out_features,
            self.in_features,
            self.groups,
        )

    def ordinary(self, tokens: int) -> BackwardProblemContract:
        quant = GGTENSILE_GROUPED_FORMATS[self.quant_type]
        return BackwardProblemContract(
            ProblemSize(tokens, self.out_features, self.in_features),
            self.quant_type,
            quant,
            backward_mechanism_contract(self.quant_type),
        )


@dataclass(frozen=True)
class BatchedBackwardKernelSpec:
    compute: BackwardKernelSpec
    work_group_order: str
    store_schedule: str

    @classmethod
    def from_mapping(cls, value: object):
        item = strict_mapping(
            value,
            "BatchedBackwardKernelSpec",
            frozenset({"Compute", "Addressing", "Epilogue"}),
        )
        addressing = strict_mapping(
            item["Addressing"],
            "Addressing",
            frozenset({"WorkGroupOrder"}),
        )
        epilogue = strict_mapping(
            item["Epilogue"], "Epilogue", frozenset({"StoreSchedule"})
        )
        return cls(
            BackwardKernelSpec.from_mapping(item["Compute"], "Q8_0"),
            string(addressing, "WorkGroupOrder"),
            string(epilogue, "StoreSchedule"),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "Compute": self.compute.to_mapping("Q8_0"),
            "Epilogue": {"StoreSchedule": self.store_schedule},
            "Addressing": {"WorkGroupOrder": self.work_group_order},
        }


@dataclass(frozen=True)
class DerivedBatchedBackwardState:
    problem: BatchedBackwardProblem
    contract: BatchedBackwardProblemContract
    spec: BatchedBackwardKernelSpec
    ordinary: DerivedBackwardState
    physical: BatchedBackwardPhysicalPlan

    @classmethod
    def from_problem_spec(
        cls,
        problem: BatchedBackwardProblem,
        spec: BatchedBackwardKernelSpec,
    ) -> "DerivedBatchedBackwardState":
        # Local import: validation imports this spec module at module scope.
        from .validation import validate_batched_backward_solution

        validate_batched_backward_solution(problem, spec)
        contract = BatchedBackwardProblemContract.for_problem(problem)
        ordinary = DerivedBackwardState.from_contract_spec(
            contract.ordinary(problem.tokens), spec.compute
        )
        physical = derive_batched_backward_physical_plan(
            derive_backward_physical_plan(ordinary)
        )
        return cls(problem, contract, spec, ordinary, physical)

    @property
    def grid(self) -> tuple[int, int, int]:
        geometry = self.spec.compute.geometry
        m_tiles = self.problem.tokens // geometry.macro_tile0
        # `n_tiles` counts the written-dimension columns, which are
        # `in_features` for a backward family, in `macro_tile1`-element tiles.
        # It is the instruction pair's `n_tiles` and the `nt` body tag.
        n_tiles = self.problem.in_features // geometry.macro_tile1
        mapping = geometry.work_group_mapping
        m_groups = mapped_m_tile_count(m_tiles, mapping)
        if self.spec.work_group_order == "NMajor":
            if mapping == 1:
                return (n_tiles, m_tiles, self.problem.groups)
            return (
                mapped_grid_extent(n_tiles, mapping),
                m_groups,
                self.problem.groups,
            )
        if mapping == 1:
            return (
                m_tiles,
                n_tiles,
                self.problem.groups,
            )
        return (
            m_groups,
            mapped_grid_extent(n_tiles, mapping),
            self.problem.groups,
        )

    @property
    def expected_grad_output_shape(self) -> tuple[int, int, int]:
        return (self.problem.tokens, self.problem.groups, self.problem.out_features)

    @property
    def expected_packed_weight_shape(self) -> tuple[int, int, int]:
        return (
            self.problem.groups,
            self.problem.out_features,
            self.problem.packed_row_bytes,
        )

    @property
    def expected_grad_input_shape(self) -> tuple[int, int, int]:
        return (self.problem.tokens, self.problem.groups, self.problem.in_features)
