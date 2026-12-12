"""Strict problem and solution state for routed MMQ backward kernels."""

from dataclasses import dataclass, replace
from enum import Enum

from tools.quant_formats import GGTENSILE_GROUPED_FORMATS, QuantFormat
from torch_ggml_ops._contract import row_task_capacity as contract_row_task_capacity

from .mmq_bwd_spec import (
    BackwardKernelSpec,
    BackwardProblemContract,
    DerivedBackwardState,
    backward_mechanism_contract,
)
from .model import GroupedBackwardProblem, ProblemSize
from .schema import (
    SchemaError,
    enum_value,
    integer,
    require,
    strict_mapping,
    strict_mapping_optional,
    string,
)

_U32_MAX = 0xFFFFFFFF


class GroupedBackwardEmptyTilePolicy(str, Enum):
    Suppress = "Suppress"
    Execute = "Execute"


@dataclass(frozen=True)
class GroupedBackwardOwnership:
    kind: str
    split_factor: int
    empty_tile_policy: GroupedBackwardEmptyTilePolicy
    row_task_rows: int | None = None

    @property
    def is_row_tasks(self) -> bool:
        return self.kind == "DeviceRowTasks"

    @classmethod
    def from_mapping(cls, value: object) -> "GroupedBackwardOwnership":
        item = strict_mapping_optional(
            value,
            name="GroupedBackwardKernelSpec.Ownership",
            required=frozenset({"Kind", "EmptyTilePolicy"}),
            optional=frozenset({"RouteSplitFactor", "RowTaskRows"}),
        )
        kind = string(item, "Kind")
        policy = enum_value(
            item,
            "EmptyTilePolicy",
            GroupedBackwardEmptyTilePolicy,
        )
        if kind == "Serial":
            if any(k in item for k in ("RouteSplitFactor", "RowTaskRows")):
                raise SchemaError(
                    "serial ownership has no RouteSplitFactor or RowTaskRows"
                )
            return cls(kind, 1, policy)
        if kind == "DeviceRowTasks":
            if "RouteSplitFactor" in item or "RowTaskRows" not in item:
                raise SchemaError(
                    "device row-task ownership requires RowTaskRows without RouteSplitFactor"
                )
            rows = integer(item, "RowTaskRows")
            if rows <= 0 or rows > _U32_MAX:
                raise SchemaError("RowTaskRows must fit in a positive u32")
            return cls(kind, 1, policy, row_task_rows=rows)
        if (
            kind != "RouteSplit"
            or "RouteSplitFactor" not in item
            or "RowTaskRows" in item
        ):
            raise SchemaError("route split ownership requires RouteSplitFactor")
        factor = integer(item, "RouteSplitFactor")
        if factor <= 1 or factor & (factor - 1):
            raise SchemaError("ownership split factor must be a power of two above one")
        return cls(kind, factor, policy)

    def to_mapping(self) -> dict[str, object]:
        result: dict[str, object] = {
            "Kind": self.kind,
            "EmptyTilePolicy": self.empty_tile_policy.value,
        }
        if self.kind == "RouteSplit":
            result["RouteSplitFactor"] = self.split_factor
        elif self.kind == "DeviceRowTasks":
            result["RowTaskRows"] = self.row_task_rows
        return result


@dataclass(frozen=True)
class GroupedBackwardRowTail:
    kind: str
    threshold_rows: int | None = None
    tile_rows: int | None = None

    @classmethod
    def from_mapping(cls, value: object) -> "GroupedBackwardRowTail":
        item = strict_mapping_optional(
            value,
            name="GroupedBackwardKernelSpec.RowTail",
            required=frozenset({"Kind"}),
            optional=frozenset({"ThresholdRows", "TileRows"}),
        )
        kind = string(item, "Kind")
        if kind == "Masked":
            if any(name in item for name in ("ThresholdRows", "TileRows")):
                raise SchemaError("masked row tail has no secondary tile parameters")
            return cls(kind)
        if kind != "SecondaryTile":
            raise SchemaError(f"unsupported RowTail.Kind {kind!r}")
        threshold = integer(item.get("ThresholdRows"), "RowTail.ThresholdRows")
        tile_rows = integer(item.get("TileRows"), "RowTail.TileRows")
        if threshold <= 0 or tile_rows <= 0:
            raise SchemaError("row-tail dimensions must be positive")
        if threshold > _U32_MAX or tile_rows > _U32_MAX:
            raise SchemaError("row-tail dimensions must fit in a u32")
        if threshold > tile_rows:
            raise SchemaError("row-tail threshold cannot exceed tile rows")
        if tile_rows % 16:
            raise SchemaError("row-tail tile rows must be a multiple of 16")
        return cls(kind, threshold, tile_rows)

    @property
    def is_secondary(self) -> bool:
        return self.kind == "SecondaryTile"

    def to_mapping(self) -> dict[str, object]:
        if not self.is_secondary:
            return {"Kind": self.kind}
        return {
            "Kind": self.kind,
            "ThresholdRows": self.threshold_rows,
            "TileRows": self.tile_rows,
        }


@dataclass(frozen=True)
class GroupedBackwardProblemContract:
    problem_size: ProblemSize
    quant_type: str
    quant_format: QuantFormat
    physical_experts: int = 256
    max_route_entries: int = 256
    code_object_version: int = 5

    @classmethod
    def for_problem(
        cls, problem: GroupedBackwardProblem
    ) -> "GroupedBackwardProblemContract":
        cls._validate_problem(problem)
        return cls(
            problem_size=problem.problem_size,
            quant_type=problem.quant_data_type,
            quant_format=GGTENSILE_GROUPED_FORMATS[problem.quant_data_type],
            physical_experts=problem.physical_experts,
            max_route_entries=problem.max_route_entries,
        )

    @staticmethod
    def _validate_problem(problem: GroupedBackwardProblem) -> None:
        quant_type = problem.quant_data_type
        problem_size = problem.problem_size
        if quant_type not in {"Q2_K", "Q4_K", "Q5_K", "IQ2_S"}:
            raise SchemaError(f"unsupported grouped backward quant type {quant_type!r}")
        if not (1 <= problem.physical_experts <= 4096):
            raise SchemaError(
                f"grouped backward physical_experts must be in 1..4096, got {problem.physical_experts}"
            )
        if not (1 <= problem.max_route_entries <= 65535):
            raise SchemaError(
                f"grouped backward max_route_entries must be in 1..65535, got {problem.max_route_entries}"
            )
        for name, value in (
            ("M", problem_size.m),
            ("N", problem_size.n),
            ("K", problem_size.k),
        ):
            if not 0 < value <= _U32_MAX:
                raise SchemaError(f"grouped backward {name} must fit in a positive u32")

        quant_format = GGTENSILE_GROUPED_FORMATS[quant_type]
        if problem_size.k % quant_format.block_values:
            raise SchemaError(
                "grouped backward K must contain complete packed-weight quant blocks"
            )
        if problem_size.n % 32:
            raise SchemaError("grouped backward N must contain complete DepthU32 tiles")

        packed_row_bytes = (
            problem_size.k // quant_format.block_values * quant_format.block_bytes
        )
        if problem_size.n * packed_row_bytes > _U32_MAX:
            raise SchemaError(
                "grouped backward packed bytes per expert must fit in a u32 offset"
            )
        if problem_size.m * problem_size.n * 2 > _U32_MAX:
            raise SchemaError(
                "grouped backward grad-output workspace must fit in a u32 offset"
            )
        if problem_size.m * problem_size.k * 2 > _U32_MAX:
            raise SchemaError(
                "grouped backward grad-input workspace must fit in a u32 offset"
            )

    def ordinary(self) -> BackwardProblemContract:
        return BackwardProblemContract(
            problem_size=self.problem_size,
            quant_type=self.quant_type,
            quant_format=self.quant_format,
            mechanism=backward_mechanism_contract(self.quant_type),
        )


@dataclass(frozen=True)
class GroupedBackwardKernelSpec:
    compute: BackwardKernelSpec
    ownership: GroupedBackwardOwnership
    row_tail: GroupedBackwardRowTail

    @classmethod
    def from_mapping(cls, value: object, quant_type: str):
        item = strict_mapping(
            value,
            name="GroupedBackwardKernelSpec",
            keys=frozenset({"Compute", "Ownership", "RowTail"}),
        )
        return cls(
            BackwardKernelSpec.from_mapping(item["Compute"], quant_type),
            GroupedBackwardOwnership.from_mapping(item["Ownership"]),
            GroupedBackwardRowTail.from_mapping(item["RowTail"]),
        )

    def to_mapping(self, quant_type: str) -> dict[str, object]:
        return {
            "Compute": self.compute.to_mapping(quant_type),
            "Ownership": self.ownership.to_mapping(),
            "RowTail": self.row_tail.to_mapping(),
        }

    def secondary_compute_spec(self) -> BackwardKernelSpec | None:
        if not self.row_tail.is_secondary:
            return None
        if self.row_tail.threshold_rows is None:
            raise ValueError(
                "failed requirement: self.row_tail.threshold_rows is not None"
            )
        if self.row_tail.tile_rows is None:
            raise ValueError("failed requirement: self.row_tail.tile_rows is not None")
        require(
            0 < self.row_tail.threshold_rows <= _U32_MAX,
            "failed requirement: 0 < self.row_tail.threshold_rows <= _U32_MAX",
        )
        require(
            0 < self.row_tail.tile_rows <= _U32_MAX,
            "failed requirement: 0 < self.row_tail.tile_rows <= _U32_MAX",
        )
        require(
            self.row_tail.threshold_rows <= self.row_tail.tile_rows,
            "failed requirement: self.row_tail.threshold_rows <= self.row_tail.tile_rows",
        )
        geometry = self.compute.geometry
        wave_rows = 16 * geometry.matrix_instruction[7]
        require(
            self.row_tail.tile_rows % wave_rows == 0,
            "failed requirement: self.row_tail.tile_rows % wave_rows == 0",
        )
        require(
            self.row_tail.tile_rows <= geometry.macro_tile0,
            "failed requirement: self.row_tail.tile_rows <= geometry.macro_tile0",
        )
        matrix_instruction = (
            geometry.matrix_instruction[:5]
            + (self.row_tail.tile_rows // wave_rows,)
            + geometry.matrix_instruction[6:]
        )
        return replace(
            self.compute,
            geometry=replace(
                geometry,
                matrix_instruction=matrix_instruction,
                macro_tile0=self.row_tail.tile_rows,
            ),
        )


@dataclass(frozen=True)
class DerivedGroupedBackwardState:
    contract: GroupedBackwardProblemContract
    spec: GroupedBackwardKernelSpec
    primary: DerivedBackwardState
    secondary: DerivedBackwardState | None

    @classmethod
    def from_problem_spec(
        cls,
        problem: GroupedBackwardProblem,
        spec: GroupedBackwardKernelSpec,
    ) -> "DerivedGroupedBackwardState":
        contract = GroupedBackwardProblemContract.for_problem(problem)
        return cls.from_contract_spec(contract, spec)

    @classmethod
    def from_contract_spec(
        cls,
        contract: GroupedBackwardProblemContract,
        spec: GroupedBackwardKernelSpec,
    ) -> "DerivedGroupedBackwardState":
        ordinary_contract = contract.ordinary()
        secondary_spec = spec.secondary_compute_spec()
        return cls(
            contract=contract,
            spec=spec,
            primary=DerivedBackwardState.from_contract_spec(
                ordinary_contract, spec.compute
            ),
            secondary=(
                DerivedBackwardState.from_contract_spec(
                    ordinary_contract, secondary_spec
                )
                if secondary_spec is not None
                else None
            ),
        )

    def row_task_capacity(self) -> int:
        rows = self.spec.ownership.row_task_rows
        if rows is None:
            raise ValueError("row_task_rows is required for DeviceRowTasks")
        return contract_row_task_capacity(
            self.contract.problem_size.m,
            self.contract.max_route_entries,
            rows,
        )
