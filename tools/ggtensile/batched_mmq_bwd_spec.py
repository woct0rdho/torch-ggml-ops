"""Typed contract and derived state for batched Q8_0 backward."""

from dataclasses import dataclass

from tools.quant_formats import GGTENSILE_GROUPED_FORMATS
from tools.work_group_mapping import (
    mapped_grid_extent,
    mapped_m_tile_count,
)

from .batched_mmq_bwd_model import BatchedBackwardProblem
from .batched_mmq_bwd_physical import (
    BatchedBackwardPhysicalPlan,
    derive_batched_backward_physical_plan,
)
from .mmq_bwd_physical import derive_backward_physical_plan
from .mmq_bwd_spec import (
    BackwardKernelSpec,
    BackwardProblemContract,
    DerivedBackwardState,
    backward_mechanism_contract,
)
from .model import ProblemSize
from .schema import strict_mapping, string

_U32_MAX = 0xFFFFFFFF


def validate_batched_backward_problem(problem: BatchedBackwardProblem) -> None:
    assert problem.quant_data_type == "Q8_0"
    for value in (
        problem.tokens,
        problem.out_features,
        problem.in_features,
    ):
        assert 0 < value <= _U32_MAX
    assert problem.groups == 8
    quant = GGTENSILE_GROUPED_FORMATS["Q8_0"]
    assert problem.in_features % quant.block_values == 0
    assert problem.out_features % 16 == 0
    byte_counts = (
        problem.bytes_per_group,
        problem.tokens * problem.groups * problem.out_features * 2,
        problem.tokens * problem.groups * problem.in_features * 2,
    )
    assert all(value <= _U32_MAX for value in byte_counts)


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
    group_axis: str
    row_layout: str
    packed_weight_layout: str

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
            frozenset(
                {
                    "WorkGroupOrder",
                    "GroupAxis",
                    "RowLayout",
                    "PackedWeightLayout",
                }
            ),
        )
        epilogue = strict_mapping(
            item["Epilogue"], "Epilogue", frozenset({"StoreSchedule"})
        )
        return cls(
            BackwardKernelSpec.from_mapping(item["Compute"], "Q8_0"),
            string(addressing, "WorkGroupOrder"),
            string(epilogue, "StoreSchedule"),
            string(addressing, "GroupAxis"),
            string(addressing, "RowLayout"),
            string(addressing, "PackedWeightLayout"),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "Compute": self.compute.to_mapping("Q8_0"),
            "Epilogue": {"StoreSchedule": self.store_schedule},
            "Addressing": {
                "WorkGroupOrder": self.work_group_order,
                "GroupAxis": self.group_axis,
                "RowLayout": self.row_layout,
                "PackedWeightLayout": self.packed_weight_layout,
            },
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
        # Local import: it imports this spec module at module scope.
        from .batched_mmq_bwd_validation import validate_batched_backward_solution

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
