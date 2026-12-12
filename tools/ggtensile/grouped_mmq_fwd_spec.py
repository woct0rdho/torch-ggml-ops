"""Derived state for isolated grouped MMQ forward kernels."""

from dataclasses import dataclass
from typing import cast

from tools.quant_formats import GGTENSILE_GROUPED_FORMATS, Q8_1_D4_BLOCK_VALUES

from .grouped_mmq_fwd_model import (
    GroupedActivationStaging,
    GroupedForwardProblem,
    GroupedWeightStaging,
)
from .grouped_mmq_fwd_physical import (
    GroupedActivationStagingPlan,
    GroupedDecodedPhysicalPlan,
    GroupedIQ2SFullWeightPhysicalPlan,
    grouped_decoded_physical_plan,
    grouped_iq2_s_full_weight_physical_plan,
)
from .mmq_fwd_spec import DecodeSpec
from .model import ProblemSize
from .physical_resources import GFX1151_RESOURCE_CAPACITY
from .quant_semantics import QuantForwardSemantics
from .schema import (
    SchemaError,
    enum_value,
    integer,
    integer_tuple,
    require,
    strict_mapping,
    string,
)

_U32_MAX = 0xFFFFFFFF


def validate_grouped_forward_problem(problem: GroupedForwardProblem) -> None:
    quant_format = GGTENSILE_GROUPED_FORMATS.get(problem.quant_data_type)
    if quant_format is None:
        raise ValueError("failed requirement: quant_format is not None")
    for value in (
        problem.aggregate_rows,
        problem.out_features,
        problem.in_features,
    ):
        require(0 < value <= _U32_MAX, "failed requirement: 0 < value <= _U32_MAX")
    if not (1 <= problem.physical_experts <= 4096):
        raise ValueError(
            f"grouped forward physical_experts must be in 1..4096, got {problem.physical_experts}"
        )
    if not (1 <= problem.max_route_entries <= 65535):
        raise ValueError(
            f"grouped forward max_route_entries must be in 1..65535, got {problem.max_route_entries}"
        )
    require(
        problem.out_features % 16 == 0,
        "failed requirement: problem.out_features % 16 == 0",
    )
    require(
        problem.in_features % quant_format.block_values == 0,
        "failed requirement: problem.in_features % quant_format.block_values == 0",
    )
    require(
        problem.in_features % Q8_1_D4_BLOCK_VALUES == 0,
        "failed requirement: problem.in_features % Q8_1_D4_BLOCK_VALUES == 0",
    )

    blocks_per_weight_row = problem.in_features // quant_format.block_values
    packed_weight_row_bytes = blocks_per_weight_row * quant_format.block_bytes
    bytes_per_expert = problem.out_features * packed_weight_row_bytes
    activation_blocks = problem.in_features // Q8_1_D4_BLOCK_VALUES
    activation_bytes = (
        activation_blocks * problem.aggregate_rows * quant_format.activation_block_bytes
    )
    output_bytes = problem.aggregate_rows * problem.out_features * 2
    require(
        bytes_per_expert <= _U32_MAX, "failed requirement: bytes_per_expert <= _U32_MAX"
    )
    require(
        activation_bytes <= _U32_MAX, "failed requirement: activation_bytes <= _U32_MAX"
    )
    require(output_bytes <= _U32_MAX, "failed requirement: output_bytes <= _U32_MAX")


@dataclass(frozen=True)
class GroupedForwardProblemContract:
    """Non-tunable grouped data, arithmetic, ISA, and destination contract."""

    quant_type: str
    out_features: int
    in_features: int
    physical_experts: int
    max_route_entries: int
    block_values: int
    activation_layout: str
    activation_block_bytes: int
    packed_weight_block_bytes: int
    kernel_language: str
    isa: tuple[int, int, int]
    wavefront_size: int
    signed_weight: bool
    signed_activation: bool
    wmma_clamp: bool
    weight_decode: str
    scale_arithmetic: str
    arithmetic_contract: str
    destination_type: str = "BFloat16"
    bf16_rounding: str = "RNE"
    abi: str = "GroupedSerialRoutesV1"

    @classmethod
    def for_problem(
        cls, problem: GroupedForwardProblem
    ) -> "GroupedForwardProblemContract":
        quant_format = GGTENSILE_GROUPED_FORMATS.get(problem.quant_data_type)
        if quant_format is None:
            raise ValueError("failed requirement: quant_format is not None")
        validate_grouped_forward_problem(problem)
        return cls(
            quant_type=problem.quant_data_type,
            out_features=problem.out_features,
            in_features=problem.in_features,
            physical_experts=problem.physical_experts,
            max_route_entries=problem.max_route_entries,
            block_values=quant_format.block_values,
            activation_layout=quant_format.activation_layout,
            activation_block_bytes=quant_format.activation_block_bytes,
            packed_weight_block_bytes=quant_format.block_bytes,
            kernel_language="Assembly",
            isa=(11, 5, 1),
            wavefront_size=32,
            signed_weight=True,
            signed_activation=True,
            wmma_clamp=quant_format.wmma_clamp,
            weight_decode=quant_format.weight_decode,
            scale_arithmetic=quant_format.scale_arithmetic,
            arithmetic_contract=quant_format.arithmetic_contract,
        )

    def problem(self, aggregate_rows: int) -> GroupedForwardProblem:
        return GroupedForwardProblem(
            self.quant_type,
            aggregate_rows,
            self.out_features,
            self.in_features,
            self.physical_experts,
            self.max_route_entries,
        )


@dataclass(frozen=True)
class GroupedActivationPolicy:
    staging: GroupedActivationStaging
    block_bytes: int


@dataclass(frozen=True)
class GroupedRowTileDispatchPolicy:
    body_rows: tuple[int, ...]

    @classmethod
    def from_geometry(
        cls,
        macro_tile0: int,
        tail_macro_tile0: int,
    ) -> "GroupedRowTileDispatchPolicy":
        require(
            not (
                macro_tile0 < tail_macro_tile0
                or macro_tile0 % 16
                or tail_macro_tile0 % 16
            ),
            "failed requirement: not ( macro_tile0 < tail_macro_tile0 or macro_tile0 % 16 or tail_macro_tile0 % 16 )",
        )
        body_rows: list[int] = []
        rows = macro_tile0
        while rows > tail_macro_tile0:
            body_rows.append(rows)
            if rows % 2:
                break
            rows //= 2
        require(
            rows == tail_macro_tile0, "failed requirement: rows == tail_macro_tile0"
        )
        body_rows.append(rows)
        return cls(tuple(body_rows))

    @property
    def body_row_tiles(self) -> tuple[int, ...]:
        return tuple(rows // 16 for rows in self.body_rows)


def _mapping_for_grouped_decode(
    value: object,
    quant_type: str,
) -> DecodeSpec:
    if quant_type not in {"Q2_K", "Q4_K", "Q5_K", "IQ2_S"}:
        raise SchemaError(f"unsupported grouped forward quant type {quant_type!r}")
    item = strict_mapping(
        value,
        "GroupedForwardKernelSpec.Decode",
        frozenset({"MetadataConversion"}),
    )
    return DecodeSpec(metadata_conversion=string(item, "MetadataConversion"))


@dataclass(frozen=True)
class GroupedEpiloguePolicy:
    tiles_ahead: int
    dependency_width: int
    priority: int

    @classmethod
    def from_parameters(
        cls,
        tiles_ahead: int,
        dependency_width: int,
        priority: int,
    ) -> "GroupedEpiloguePolicy":
        return cls(
            tiles_ahead=tiles_ahead,
            dependency_width=dependency_width,
            priority=priority,
        )

    def scheduled_for(self, row_tiles: int) -> bool:
        return (
            self.tiles_ahead < row_tiles
            or self.dependency_width != 1
            or self.priority != 0
        )


@dataclass(frozen=True)
class GroupedGeometrySpec:
    work_group: tuple[int, int, int]
    matrix_instruction: tuple[int, int, int, int]
    macro_tile: tuple[int, int]
    tail_macro_tile0: int
    depth_u: int


@dataclass(frozen=True)
class GroupedForwardKernelSpec:
    geometry: GroupedGeometrySpec
    weight_staging: GroupedWeightStaging
    activation: GroupedActivationPolicy
    decode: DecodeSpec
    epilogue: GroupedEpiloguePolicy

    @property
    def row_dispatch(self) -> GroupedRowTileDispatchPolicy:
        return GroupedRowTileDispatchPolicy.from_geometry(
            self.geometry.macro_tile[0], self.geometry.tail_macro_tile0
        )

    @classmethod
    def from_mapping(
        cls,
        value: object,
        contract: GroupedForwardProblemContract,
    ) -> "GroupedForwardKernelSpec":
        item = strict_mapping(
            value,
            "GroupedForwardKernelSpec",
            frozenset({"Geometry", "Lowering", "Decode", "Epilogue"}),
        )
        geometry_item = strict_mapping(
            item["Geometry"],
            "GroupedForwardKernelSpec.Geometry",
            frozenset(
                {
                    "WorkGroup",
                    "MatrixInstruction",
                    "MacroTile",
                    "TailMacroTileM",
                    "DepthU",
                }
            ),
        )
        macro_tile = integer_tuple(geometry_item, "MacroTile", 2)
        geometry = GroupedGeometrySpec(
            work_group=integer_tuple(geometry_item, "WorkGroup", 3),
            matrix_instruction=cast(
                tuple[int, int, int, int],
                integer_tuple(geometry_item, "MatrixInstruction", 4),
            ),
            macro_tile=(macro_tile[0], macro_tile[1]),
            tail_macro_tile0=integer(geometry_item, "TailMacroTileM"),
            depth_u=integer(geometry_item, "DepthU"),
        )
        lowering = strict_mapping(
            item["Lowering"],
            "GroupedForwardKernelSpec.Lowering",
            frozenset({"WeightStaging", "ActivationStaging"}),
        )
        decode_item = _mapping_for_grouped_decode(item["Decode"], contract.quant_type)
        epilogue_item = strict_mapping(
            item["Epilogue"],
            "GroupedForwardKernelSpec.Epilogue",
            frozenset({"TilesAhead", "DependencyWidth", "Priority"}),
        )
        return cls(
            geometry=geometry,
            weight_staging=enum_value(lowering, "WeightStaging", GroupedWeightStaging),
            activation=GroupedActivationPolicy(
                enum_value(
                    lowering,
                    "ActivationStaging",
                    GroupedActivationStaging,
                ),
                contract.activation_block_bytes,
            ),
            decode=decode_item,
            epilogue=GroupedEpiloguePolicy.from_parameters(
                integer(epilogue_item, "TilesAhead"),
                integer(epilogue_item, "DependencyWidth"),
                integer(epilogue_item, "Priority"),
            ),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "Geometry": {
                "WorkGroup": list(self.geometry.work_group),
                "MatrixInstruction": list(self.geometry.matrix_instruction),
                "MacroTile": list(self.geometry.macro_tile),
                "TailMacroTileM": self.geometry.tail_macro_tile0,
                "DepthU": self.geometry.depth_u,
            },
            "Lowering": {
                "WeightStaging": self.weight_staging.value,
                "ActivationStaging": self.activation.staging.value,
            },
            "Decode": {"MetadataConversion": self.decode.metadata_conversion},
            "Epilogue": {
                "TilesAhead": self.epilogue.tiles_ahead,
                "DependencyWidth": self.epilogue.dependency_width,
                "Priority": self.epilogue.priority,
            },
        }


def validate_grouped_forward_capability(
    problem: GroupedForwardProblem,
    kernel_spec: GroupedForwardKernelSpec,
) -> None:
    GroupedForwardProblemContract.for_problem(problem)
    geometry = kernel_spec.geometry
    activation = kernel_spec.activation
    epilogue = kernel_spec.epilogue
    require(geometry.depth_u == 32, "failed requirement: geometry.depth_u == 32")
    require(
        geometry.macro_tile[1] > 0, "failed requirement: geometry.macro_tile[1] > 0"
    )
    require(
        problem.out_features % geometry.macro_tile[1] == 0,
        "failed requirement: problem.out_features % geometry.macro_tile[1] == 0",
    )

    source = kernel_spec.weight_staging
    decode = kernel_spec.decode
    supported_sources = {
        "Q2_K": {GroupedWeightStaging.GroupedDecodedWeightLds},
        "Q4_K": {GroupedWeightStaging.GroupedDecodedWeightLds},
        "Q5_K": {GroupedWeightStaging.GroupedDecodedWeightLds},
        "IQ2_S": {GroupedWeightStaging.GroupedIQ2SFullWeightLds},
    }.get(problem.quant_data_type, set())
    require(
        source in supported_sources, "failed requirement: source in supported_sources"
    )

    if source is GroupedWeightStaging.GroupedIQ2SFullWeightLds:
        require(
            geometry.work_group == (128, 1, 1),
            "failed requirement: geometry.work_group == (128, 1, 1)",
        )
        require(
            geometry.matrix_instruction == (16, 16, 16, 1),
            "failed requirement: geometry.matrix_instruction == (16, 16, 16, 1)",
        )
        require(
            (
                geometry.macro_tile[0],
                geometry.tail_macro_tile0,
                geometry.macro_tile[1],
            )
            == (64, 64, 64),
            "failed requirement: ( geometry.macro_tile[0], geometry.tail_macro_tile0, geometry.macro_tile[1], ) == (64, 64, 64)",
        )
        require(
            activation.staging is GroupedActivationStaging.AggregateRowsTiledLinear,
            "failed requirement: activation.staging is GroupedActivationStaging.AggregateRowsTiledLinear",
        )
        require(
            decode.metadata_conversion == "Float16DUnsignedNibbleScaleToFloat32",
            'failed requirement: decode.metadata_conversion == "Float16DUnsignedNibbleScaleToFloat32"',
        )
        require(
            (
                epilogue.tiles_ahead,
                epilogue.dependency_width,
                epilogue.priority,
            )
            == (4, 1, 0),
            "failed requirement: ( epilogue.tiles_ahead, epilogue.dependency_width, epilogue.priority, ) == (4, 1, 0)",
        )
        grouped_iq2_s_full_weight_physical_plan().resources.admit(
            GFX1151_RESOURCE_CAPACITY
        )
        return

    require(
        source is GroupedWeightStaging.GroupedDecodedWeightLds,
        "failed requirement: source is GroupedWeightStaging.GroupedDecodedWeightLds",
    )
    row_tiles = geometry.macro_tile[0] // 16
    require(
        geometry.work_group == (128, 1, 1),
        "failed requirement: geometry.work_group == (128, 1, 1)",
    )
    require(
        geometry.matrix_instruction == (16, 16, 16, 1),
        "failed requirement: geometry.matrix_instruction == (16, 16, 16, 1)",
    )
    require(
        geometry.macro_tile[1] == 64, "failed requirement: geometry.macro_tile[1] == 64"
    )
    require(
        activation.staging is GroupedActivationStaging.AggregateRowsTiled,
        "failed requirement: activation.staging is GroupedActivationStaging.AggregateRowsTiled",
    )
    require(
        decode.metadata_conversion
        == (
            "DirectQ2Float16NibblePairs"
            if problem.quant_data_type == "Q2_K"
            else "DirectFloat16Unsigned16"
        ),
        'failed requirement: decode.metadata_conversion == ( "DirectQ2Float16NibblePairs" if problem.quant_data_type == "Q2_K" else "DirectFloat16Unsigned16" )',
    )
    require(
        epilogue.tiles_ahead in {1, row_tiles},
        "failed requirement: epilogue.tiles_ahead in {1, row_tiles}",
    )
    require(
        epilogue.dependency_width in {1, 2, 4},
        "failed requirement: epilogue.dependency_width in {1, 2, 4}",
    )
    require(
        epilogue.dependency_width <= row_tiles,
        "failed requirement: epilogue.dependency_width <= row_tiles",
    )
    require(
        epilogue.priority in {0, 2}, "failed requirement: epilogue.priority in {0, 2}"
    )

    if problem.quant_data_type == "Q2_K":
        require(
            geometry.macro_tile[0] in {32, 64},
            "failed requirement: geometry.macro_tile[0] in {32, 64}",
        )
    else:
        require(
            geometry.macro_tile[0] in {64, 128},
            "failed requirement: geometry.macro_tile[0] in {64, 128}",
        )

    activation_staging = GroupedActivationStagingPlan(
        staging=kernel_spec.activation.staging,
        block_bytes=kernel_spec.activation.block_bytes,
        participating_threads=(
            geometry.work_group[0] * geometry.work_group[1] * geometry.work_group[2]
        ),
    )
    physical = grouped_decoded_physical_plan(
        activation.block_bytes,
        geometry.macro_tile[0],
        problem.quant_data_type,
        activation_staging,
    )
    physical.resources.admit(GFX1151_RESOURCE_CAPACITY)


@dataclass(frozen=True)
class GroupedRouteState:
    physical_experts: int
    out_features: int
    aggregate_rows: int
    blocks_per_weight_row: int
    bytes_per_expert: int


@dataclass(frozen=True)
class DerivedGroupedForwardState:
    problem: GroupedForwardProblem
    semantics: QuantForwardSemantics
    physical_plan: GroupedDecodedPhysicalPlan | GroupedIQ2SFullWeightPhysicalPlan
    contract: GroupedForwardProblemContract
    kernel_spec: GroupedForwardKernelSpec
    route: GroupedRouteState
    problem_size: ProblemSize
    blocks_per_weight_row: int
    activation_blocks_per_row: int
    packed_weight_row_bytes: int
    bytes_per_expert: int
    activation_plane_stride_bytes: int
    activation_weight_block_stride_bytes: int
    output_column_tiles: int

    @classmethod
    def from_problem_spec(
        cls,
        problem: GroupedForwardProblem,
        kernel_spec: GroupedForwardKernelSpec,
    ) -> "DerivedGroupedForwardState":
        semantics = QuantForwardSemantics.for_quant_type(problem.quant_data_type)
        contract = GroupedForwardProblemContract.for_problem(problem)
        blocks_per_weight_row = problem.in_features // contract.block_values
        activation_blocks_per_row = problem.in_features // Q8_1_D4_BLOCK_VALUES
        packed_weight_row_bytes = (
            blocks_per_weight_row * contract.packed_weight_block_bytes
        )
        activation_plane_stride_bytes = (
            problem.aggregate_rows * kernel_spec.activation.block_bytes
        )
        if kernel_spec.weight_staging is GroupedWeightStaging.GroupedDecodedWeightLds:
            activation_staging = GroupedActivationStagingPlan(
                staging=kernel_spec.activation.staging,
                block_bytes=kernel_spec.activation.block_bytes,
                participating_threads=(
                    kernel_spec.geometry.work_group[0]
                    * kernel_spec.geometry.work_group[1]
                    * kernel_spec.geometry.work_group[2]
                ),
            )
            physical_plan: (
                GroupedDecodedPhysicalPlan | GroupedIQ2SFullWeightPhysicalPlan
            ) = grouped_decoded_physical_plan(
                kernel_spec.activation.block_bytes,
                kernel_spec.geometry.macro_tile[0],
                problem.quant_data_type,
                activation_staging,
            )
        elif (
            kernel_spec.weight_staging is GroupedWeightStaging.GroupedIQ2SFullWeightLds
        ):
            physical_plan = grouped_iq2_s_full_weight_physical_plan()
        else:
            raise ValueError(
                f"unsupported grouped weight staging {kernel_spec.weight_staging!r}"
            )
        return cls(
            problem=problem,
            semantics=semantics,
            physical_plan=physical_plan,
            contract=contract,
            kernel_spec=kernel_spec,
            route=GroupedRouteState(
                physical_experts=problem.physical_experts,
                out_features=problem.out_features,
                aggregate_rows=problem.aggregate_rows,
                blocks_per_weight_row=blocks_per_weight_row,
                bytes_per_expert=problem.out_features * packed_weight_row_bytes,
            ),
            problem_size=ProblemSize(
                problem.aggregate_rows,
                problem.out_features,
                problem.in_features,
            ),
            blocks_per_weight_row=blocks_per_weight_row,
            activation_blocks_per_row=activation_blocks_per_row,
            packed_weight_row_bytes=packed_weight_row_bytes,
            bytes_per_expert=problem.out_features * packed_weight_row_bytes,
            activation_plane_stride_bytes=activation_plane_stride_bytes,
            activation_weight_block_stride_bytes=2 * activation_plane_stride_bytes,
            output_column_tiles=problem.out_features
            // kernel_spec.geometry.macro_tile[1],
        )

    @property
    def expected_packed_weight_shape(self) -> tuple[int, int, int]:
        problem = self.problem
        return (
            problem.physical_experts,
            problem.out_features,
            self.packed_weight_row_bytes,
        )

    @property
    def expected_activation_shape(self) -> tuple[int, int, int]:
        return (
            self.activation_blocks_per_row,
            self.problem.aggregate_rows,
            self.kernel_spec.activation.block_bytes,
        )

    @property
    def expected_output_shape(self) -> tuple[int, int]:
        problem = self.problem
        return (problem.aggregate_rows, problem.out_features)

    def grid(self, route_entries: int) -> tuple[int, int, int]:
        require(
            not (route_entries <= 0 or route_entries > self.problem.max_route_entries),
            "failed requirement: not ( route_entries <= 0 or route_entries > self.problem.max_route_entries )",
        )
        return (self.output_column_tiles, route_entries, 1)


@dataclass(frozen=True)
class GroupedForwardLoweringContext:
    kernel_name: str
    problem: GroupedForwardProblem
    state: DerivedGroupedForwardState
