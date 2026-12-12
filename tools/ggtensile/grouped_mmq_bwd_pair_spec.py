"""Derived authorities for paired grouped backward kernels."""

from dataclasses import dataclass

from tools.quant_formats import GGTENSILE_GROUPED_FORMATS
from tools.work_group_mapping import (
    mapped_grid_extent,
    mapped_route_stride,
)
from torch_ggml_ops._contract import row_task_capacity as contract_row_task_capacity

from .grouped_mmq_bwd_pair_model import (
    GroupedBackwardPairProblem,
    GroupedBackwardPairProjectionPolicy,
    GroupedBackwardPairRouteOwnership,
    PairCodebookStorage,
    PairPointerMode,
    PairReadConcurrency,
)
from .mmq_bwd_spec import (
    BackwardKernelSpec,
    BackwardProblemContract,
    DerivedBackwardState,
    backward_mechanism_contract,
)
from .model import ProblemSize
from .physical_resources import GFX1151_RESOURCE_CAPACITY
from .schema import (
    SchemaError,
    boolean,
    enum_value,
    integer,
    require,
    strict_mapping,
    strict_mapping_optional,
    string,
)

_U32_MAX = 0xFFFFFFFF


@dataclass(frozen=True)
class GroupedBackwardPairContract:
    quant_type: str
    out_features: int
    in_features: int
    physical_experts: int
    max_route_entries: int
    block_values: int
    packed_weight_block_bytes: int
    kernel_language: str
    isa: tuple[int, int, int]
    wavefront_size: int
    projection_count: int
    arithmetic_contract: str
    destination_type: str
    bf16_rounding: str
    abi_family: str

    @classmethod
    def for_problem(
        cls, problem: GroupedBackwardPairProblem
    ) -> "GroupedBackwardPairContract":
        quant_format = GGTENSILE_GROUPED_FORMATS.get(problem.quant_data_type)
        require(
            problem.quant_data_type in {"Q3_K", "IQ2_S", "IQ2_XXS"},
            'failed requirement: problem.quant_data_type in {"Q3_K", "IQ2_S", "IQ2_XXS"}',
        )
        if quant_format is None:
            raise ValueError("failed requirement: quant_format is not None")
        validate_grouped_backward_pair_problem(problem)
        return cls(
            quant_type=problem.quant_data_type,
            out_features=problem.out_features,
            in_features=problem.in_features,
            physical_experts=problem.physical_experts,
            max_route_entries=problem.max_route_entries,
            block_values=quant_format.block_values,
            packed_weight_block_bytes=quant_format.block_bytes,
            kernel_language="Assembly",
            isa=(11, 5, 1),
            wavefront_size=32,
            projection_count=problem.projection_count,
            arithmetic_contract="InterleavedPairFP32Accumulator",
            destination_type="BFloat16",
            bf16_rounding="RNE",
            abi_family="GroupedBackwardPairV1",
        )

    def problem(self, aggregate_rows: int) -> GroupedBackwardPairProblem:
        return GroupedBackwardPairProblem(
            self.quant_type,
            aggregate_rows,
            self.out_features,
            self.in_features,
            self.physical_experts,
            self.max_route_entries,
            self.projection_count,
        )

    def ordinary(self, aggregate_rows: int) -> BackwardProblemContract:
        problem_size = ProblemSize(aggregate_rows, self.out_features, self.in_features)
        quant_format = GGTENSILE_GROUPED_FORMATS[self.quant_type]
        return BackwardProblemContract(
            problem_size,
            self.quant_type,
            quant_format,
            backward_mechanism_contract(self.quant_type),
        )


def _projection_policy_from_mapping(
    value: object,
) -> GroupedBackwardPairProjectionPolicy:
    item = strict_mapping(
        value,
        "GroupedBackwardPairKernelSpec.Projection",
        frozenset(
            {
                "DualLds",
                "CodebookStorage",
                "SplitFullTiles",
                "PointerMode",
                "ReadConcurrency",
                "PipelineK",
            }
        ),
    )
    return GroupedBackwardPairProjectionPolicy(
        boolean(item, "DualLds"),
        enum_value(item, "CodebookStorage", PairCodebookStorage),
        boolean(item, "SplitFullTiles"),
        enum_value(item, "PointerMode", PairPointerMode),
        enum_value(item, "ReadConcurrency", PairReadConcurrency),
        boolean(item, "PipelineK"),
    )


def _projection_policy_to_mapping(
    policy: GroupedBackwardPairProjectionPolicy,
) -> dict[str, object]:
    return {
        "DualLds": policy.dual_lds,
        "CodebookStorage": policy.codebook_storage.value,
        "SplitFullTiles": policy.split_full_tiles,
        "PointerMode": policy.pointer_mode.value,
        "ReadConcurrency": policy.read_concurrency.value,
        "PipelineK": policy.pipeline_k,
    }


def _route_ownership_from_mapping(
    value: object,
) -> GroupedBackwardPairRouteOwnership:
    item = strict_mapping_optional(
        value,
        "GroupedBackwardPairKernelSpec.Ownership",
        frozenset({"Kind"}),
        frozenset({"RouteSplitFactor", "RowTaskRows"}),
    )
    kind = string(item, "Kind")
    if kind == "Serial":
        if any(k in item for k in ("RouteSplitFactor", "RowTaskRows")):
            raise SchemaError(
                "serial paired ownership has no route split factor or RowTaskRows"
            )
        return GroupedBackwardPairRouteOwnership.serial()
    if kind == "DeviceRowTasks":
        if "RouteSplitFactor" in item or "RowTaskRows" not in item:
            raise SchemaError(
                "device row-task ownership requires RowTaskRows without RouteSplitFactor"
            )
        rows = integer(item, "RowTaskRows")
        if rows <= 0 or rows > _U32_MAX:
            raise SchemaError("RowTaskRows must fit in a positive u32")
        return GroupedBackwardPairRouteOwnership.device_row_tasks(rows)
    if kind != "PackedSplit" or "RouteSplitFactor" not in item or "RowTaskRows" in item:
        raise SchemaError("packed-split ownership requires RouteSplitFactor")
    factor = integer(item, "RouteSplitFactor")
    if factor <= 1 or factor & (factor - 1):
        raise SchemaError("paired route split factor must be a power of two")
    return GroupedBackwardPairRouteOwnership.packed_split(factor)


def _route_ownership_to_mapping(
    ownership: GroupedBackwardPairRouteOwnership,
) -> dict[str, object]:
    result: dict[str, object] = {"Kind": ownership.kind}
    if ownership.kind == "PackedSplit":
        result["RouteSplitFactor"] = ownership.split_factor
    elif ownership.kind == "DeviceRowTasks":
        result["RowTaskRows"] = ownership.row_task_rows
    return result


@dataclass(frozen=True)
class GroupedBackwardPairKernelSpec:
    compute: BackwardKernelSpec
    projection_policy: GroupedBackwardPairProjectionPolicy
    route_ownership: GroupedBackwardPairRouteOwnership

    @classmethod
    def from_mapping(
        cls, value: object, contract: GroupedBackwardPairContract
    ) -> "GroupedBackwardPairKernelSpec":
        item = strict_mapping(
            value,
            "GroupedBackwardPairKernelSpec",
            frozenset({"Compute", "Projection", "Ownership"}),
        )
        return cls(
            BackwardKernelSpec.from_mapping(item["Compute"], contract.quant_type),
            _projection_policy_from_mapping(item["Projection"]),
            _route_ownership_from_mapping(item["Ownership"]),
        )

    def to_mapping(self, contract: GroupedBackwardPairContract) -> dict[str, object]:
        return {
            "Compute": self.compute.to_mapping(contract.quant_type),
            "Projection": _projection_policy_to_mapping(self.projection_policy),
            "Ownership": _route_ownership_to_mapping(self.route_ownership),
        }


def validate_grouped_backward_pair_problem(problem: GroupedBackwardPairProblem) -> None:
    require(
        problem.quant_data_type in {"Q3_K", "IQ2_S", "IQ2_XXS"},
        'failed requirement: problem.quant_data_type in {"Q3_K", "IQ2_S", "IQ2_XXS"}',
    )
    if not (1 <= problem.physical_experts <= 4096):
        raise ValueError(
            f"grouped pair backward physical_experts must be in 1..4096, got {problem.physical_experts}"
        )
    if not (1 <= problem.max_route_entries <= 65535):
        raise ValueError(
            f"grouped pair backward max_route_entries must be in 1..65535, got {problem.max_route_entries}"
        )
    require(
        problem.projection_count == 2,
        "failed requirement: problem.projection_count == 2",
    )
    for value in (
        problem.aggregate_rows,
        problem.out_features,
        problem.in_features,
    ):
        require(0 < value <= _U32_MAX, "failed requirement: 0 < value <= _U32_MAX")
    quant_format = GGTENSILE_GROUPED_FORMATS[problem.quant_data_type]
    require(
        problem.in_features % quant_format.block_values == 0,
        "failed requirement: problem.in_features % quant_format.block_values == 0",
    )
    require(
        problem.out_features % 16 == 0,
        "failed requirement: problem.out_features % 16 == 0",
    )
    packed_row_bytes = (
        problem.in_features // quant_format.block_values * quant_format.block_bytes
    )
    bytes_per_expert = problem.out_features * packed_row_bytes
    require(
        bytes_per_expert <= _U32_MAX, "failed requirement: bytes_per_expert <= _U32_MAX"
    )
    require(
        problem.aggregate_rows * problem.out_features * 2 <= _U32_MAX,
        "failed requirement: problem.aggregate_rows * problem.out_features * 2 <= _U32_MAX",
    )
    require(
        problem.aggregate_rows * problem.in_features * 2 <= _U32_MAX,
        "failed requirement: problem.aggregate_rows * problem.in_features * 2 <= _U32_MAX",
    )


def validate_grouped_backward_pair_capability(
    problem: GroupedBackwardPairProblem,
    kernel_spec: GroupedBackwardPairKernelSpec,
) -> None:
    # Local import: it imports this spec module at module scope.
    from .grouped_mmq_bwd_pair_physical import (
        derive_grouped_backward_pair_physical_plan,
    )

    contract = GroupedBackwardPairContract.for_problem(problem)
    compute = kernel_spec.compute
    ordinary_contract = contract.ordinary(problem.aggregate_rows)

    require(
        problem.projection_count == 2,
        "failed requirement: problem.projection_count == 2",
    )
    compute.validate(ordinary_contract)
    require(
        problem.in_features % compute.geometry.macro_tile1 == 0,
        "failed requirement: problem.in_features % compute.geometry.macro_tile1 == 0",
    )
    require(
        problem.out_features % compute.geometry.depth_u == 0,
        "failed requirement: problem.out_features % compute.geometry.depth_u == 0",
    )
    kernel_spec.projection_policy.validate(problem.quant_data_type, compute)
    kernel_spec.route_ownership.validate(compute.geometry.macro_tile0)
    mapping = compute.geometry.work_group_mapping
    if kernel_spec.route_ownership.is_row_tasks:
        require(mapping == 1, "failed requirement: mapping == 1")
        rows = kernel_spec.route_ownership.row_task_rows
        if rows is None:
            raise ValueError("failed requirement: rows is not None")
        capacity = contract_row_task_capacity(
            problem.aggregate_rows, problem.max_route_entries, rows
        )
        require(capacity <= 65535, "failed requirement: capacity <= 65535")
    mapped_grid_extent(problem.in_features // compute.geometry.macro_tile1, mapping)
    effective_split = mapped_route_stride(
        kernel_spec.route_ownership.split_factor,
        mapping,
    )
    require(
        effective_split * compute.geometry.macro_tile0 <= _U32_MAX,
        "failed requirement: effective_split * compute.geometry.macro_tile0 <= _U32_MAX",
    )

    state = DerivedGroupedBackwardPairState.from_problem_spec(problem, kernel_spec)
    physical = derive_grouped_backward_pair_physical_plan(state)
    for plan in (physical.ordinary, physical.second_projection):
        if plan is not None:
            plan.resources.admit(GFX1151_RESOURCE_CAPACITY)


@dataclass(frozen=True)
class DerivedGroupedBackwardPairState:
    contract: GroupedBackwardPairContract
    kernel_spec: GroupedBackwardPairKernelSpec
    ordinary: DerivedBackwardState

    @classmethod
    def from_problem_spec(
        cls,
        problem: GroupedBackwardPairProblem,
        kernel_spec: GroupedBackwardPairKernelSpec,
    ) -> "DerivedGroupedBackwardPairState":
        contract = GroupedBackwardPairContract.for_problem(problem)
        ordinary_contract = contract.ordinary(problem.aggregate_rows)
        ordinary = DerivedBackwardState.from_contract_spec(
            ordinary_contract, kernel_spec.compute
        )
        return cls(contract, kernel_spec, ordinary)

    @property
    def packed_row_bytes(self) -> int:
        return (
            self.contract.in_features
            // self.contract.block_values
            * self.contract.packed_weight_block_bytes
        )

    @property
    def bytes_per_expert(self) -> int:
        return self.contract.out_features * self.packed_row_bytes

    @property
    def expected_packed_weight_shape(self) -> tuple[int, int, int]:
        return (
            self.contract.physical_experts,
            self.contract.out_features,
            self.packed_row_bytes,
        )

    def row_task_capacity(self) -> int:
        rows = self.kernel_spec.route_ownership.row_task_rows
        if rows is None:
            raise ValueError("row_task_rows is required for DeviceRowTasks")
        return contract_row_task_capacity(
            self.contract.problem(self.ordinary.contract.problem_size.m).aggregate_rows,
            self.contract.max_route_entries,
            rows,
        )
