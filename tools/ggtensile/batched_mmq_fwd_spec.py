"""Typed contract and derived state for batched Q8_0 forward."""

from dataclasses import dataclass
from typing import cast

from tools.quant_formats import GGTENSILE_FORWARD_FORMATS, Q8_1_D4_BLOCK_VALUES

from .batched_mmq_fwd_model import BatchedForwardProblem
from .batched_mmq_fwd_physical import (
    BatchedQ8ForwardPhysicalPlan,
    batched_q8_forward_physical_plan,
)
from .mmq_fwd_spec import (
    DecodeSpec,
    DerivedForwardState,
    EpilogueSpec,
    FixedForwardDecodePolicy,
    ForwardActivationStaging,
    ForwardDataMovementPolicy,
    ForwardKernelSpec,
    ForwardPipelinePolicy,
    ForwardProblemContract,
    ForwardWeightStaging,
    GeometrySpec,
    GlobalMemorySpec,
    InstructionPolicy,
    LdsSpec,
    OwnershipSpec,
    SemanticSchedulePolicy,
    forward_mechanism_contract,
)
from .model import ProblemSize
from .schema import enum_value, integer, integer_tuple, strict_mapping, string

_U32_MAX = 0xFFFFFFFF


def validate_batched_forward_problem(problem: BatchedForwardProblem) -> None:
    quant = GGTENSILE_FORWARD_FORMATS.get(problem.quant_data_type)
    assert quant is not None
    assert problem.quant_data_type == "Q8_0"
    for value in (
        problem.tokens,
        problem.out_features,
        problem.in_features,
    ):
        assert 0 < value <= _U32_MAX
    assert problem.groups == 8
    assert problem.tokens % 64 == 0
    assert problem.out_features % 64 == 0
    assert problem.in_features % quant.block_values == 0
    assert problem.in_features % Q8_1_D4_BLOCK_VALUES == 0

    activation_blocks = problem.in_features // Q8_1_D4_BLOCK_VALUES
    activation_bytes = (
        activation_blocks * problem.total_activation_rows * quant.activation_block_bytes
    )
    output_bytes = problem.tokens * problem.groups * problem.out_features * 2
    assert problem.bytes_per_group <= _U32_MAX
    assert activation_bytes <= _U32_MAX
    assert output_bytes <= _U32_MAX


@dataclass(frozen=True)
class BatchedForwardProblemContract:
    """Non-tunable batched data, arithmetic, and ABI contract."""

    quant_type: str
    out_features: int
    in_features: int
    groups: int
    block_values: int
    packed_weight_block_bytes: int
    activation_layout: str
    activation_block_bytes: int
    arithmetic_contract: str
    kernel_language: str
    isa: tuple[int, int, int]
    wavefront_size: int
    weight_decode: str
    activation_staging: ForwardActivationStaging
    scale_arithmetic: str
    signed_weight: bool
    signed_activation: bool
    wmma_clamp: bool
    destination_type: str = "BFloat16"
    bf16_rounding: str = "RNEPreserveNaN"
    abi: str = "BatchedQ8OutputV1"

    @classmethod
    def for_problem(
        cls, problem: BatchedForwardProblem
    ) -> "BatchedForwardProblemContract":
        quant = GGTENSILE_FORWARD_FORMATS.get(problem.quant_data_type)
        assert quant is not None
        validate_batched_forward_problem(problem)
        return cls(
            quant_type=problem.quant_data_type,
            out_features=problem.out_features,
            in_features=problem.in_features,
            groups=problem.groups,
            block_values=quant.block_values,
            packed_weight_block_bytes=quant.block_bytes,
            activation_layout=quant.activation_layout,
            activation_block_bytes=quant.activation_block_bytes,
            arithmetic_contract=quant.arithmetic_contract,
            kernel_language="Assembly",
            isa=(11, 5, 1),
            wavefront_size=32,
            weight_decode="DirectSignedInt8",
            activation_staging=ForwardActivationStaging.BatchedGroupRows,
            scale_arithmetic="Int32ScaleF32",
            signed_weight=True,
            signed_activation=True,
            wmma_clamp=False,
        )

    def problem(self, tokens: int) -> BatchedForwardProblem:
        return BatchedForwardProblem(
            self.quant_type,
            tokens,
            self.out_features,
            self.in_features,
            self.groups,
        )

    def ordinary(self) -> ForwardProblemContract:
        return ForwardProblemContract(
            quant_type=self.quant_type,
            block_values=self.block_values,
            packed_weight_block_bytes=self.packed_weight_block_bytes,
            activation_layout=self.activation_layout,
            activation_block_bytes=self.activation_block_bytes,
            kernel_language=self.kernel_language,
            isa=self.isa,
            wavefront_size=self.wavefront_size,
            signed_weight=self.signed_weight,
            signed_activation=self.signed_activation,
            wmma_clamp=self.wmma_clamp,
            weight_decode=self.weight_decode,
            scale_arithmetic=self.scale_arithmetic,
            arithmetic_contract=self.arithmetic_contract,
            destination_type=self.destination_type,
            bf16_rounding=self.bf16_rounding,
        )


@dataclass(frozen=True)
class BatchedForwardKernelSpec:
    work_group: tuple[int, int, int]
    matrix_instruction: tuple[int, ...]
    macro_tile_tokens: int
    macro_tile_features: int
    depth_u: int
    weight_staging: ForwardWeightStaging
    lds_address_hoist: str
    batched_address_hoist: str

    @classmethod
    def from_mapping(cls, value: object) -> "BatchedForwardKernelSpec":
        item = strict_mapping(
            value,
            "BatchedForwardKernelSpec",
            frozenset({"Geometry", "Lowering"}),
        )
        geometry = strict_mapping(
            item["Geometry"],
            "BatchedForwardKernelSpec.Geometry",
            frozenset(
                {
                    "WorkGroup",
                    "MatrixInstruction",
                    "MacroTileTokens",
                    "MacroTileFeatures",
                    "DepthU",
                }
            ),
        )
        lowering = strict_mapping(
            item["Lowering"],
            "BatchedForwardKernelSpec.Lowering",
            frozenset({"WeightStaging", "LdsAddressHoist", "BatchedAddressHoist"}),
        )
        return cls(
            work_group=integer_tuple(geometry, "WorkGroup", 3),
            matrix_instruction=integer_tuple(geometry, "MatrixInstruction", 9),
            macro_tile_tokens=integer(geometry, "MacroTileTokens"),
            macro_tile_features=integer(geometry, "MacroTileFeatures"),
            depth_u=integer(geometry, "DepthU"),
            weight_staging=enum_value(
                lowering,
                "WeightStaging",
                ForwardWeightStaging,
            ),
            lds_address_hoist=string(lowering, "LdsAddressHoist"),
            batched_address_hoist=string(lowering, "BatchedAddressHoist"),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "Geometry": {
                "WorkGroup": list(self.work_group),
                "MatrixInstruction": list(self.matrix_instruction),
                "MacroTileTokens": self.macro_tile_tokens,
                "MacroTileFeatures": self.macro_tile_features,
                "DepthU": self.depth_u,
            },
            "Lowering": {
                "WeightStaging": self.weight_staging.value,
                "LdsAddressHoist": self.lds_address_hoist,
                "BatchedAddressHoist": self.batched_address_hoist,
            },
        }

    def forward_kernel_spec(
        self, contract: BatchedForwardProblemContract
    ) -> ForwardKernelSpec:
        mechanism = forward_mechanism_contract(self.weight_staging)
        assert mechanism.physical_plan == "SignedInt8SmallMTiledLds"
        matrix_instruction = cast(
            tuple[int, int, int, int], self.matrix_instruction[:4]
        )
        threads = self.work_group[0] * self.work_group[1] * self.work_group[2]
        assert threads > 0 and threads % 32 == 0
        waves = threads // 32
        mi_wave_group = (1, waves) if mechanism.ownership == "WaveN" else (waves, 1)
        tile_m, tile_n, _, _ = matrix_instruction
        divisors = (tile_m * mi_wave_group[0], tile_n * mi_wave_group[1])
        assert not (
            self.macro_tile_tokens % divisors[0]
            or self.macro_tile_features % divisors[1]
        )
        return ForwardKernelSpec(
            geometry=GeometrySpec(self.work_group, matrix_instruction, self.depth_u),
            ownership=OwnershipSpec(
                mi_wave_group,
                (
                    self.macro_tile_tokens // divisors[0],
                    self.macro_tile_features // divisors[1],
                ),
            ),
            global_memory=GlobalMemorySpec(
                self.weight_staging,
                contract.activation_staging,
                None,
            ),
            lds=LdsSpec(self.lds_address_hoist),
            decode=DecodeSpec(
                mechanism.dataflow.metadata_conversion,
                FixedForwardDecodePolicy(),
            ),
            epilogue=EpilogueSpec(None),
            instruction_policy=InstructionPolicy(None, None, None),
            semantic_schedule=SemanticSchedulePolicy(),
            pipeline=ForwardPipelinePolicy.canonical(),
            data_movement=ForwardDataMovementPolicy(
                16,
                2,
                16,
                4,
                None,
            ),
        )


@dataclass(frozen=True)
class DerivedBatchedForwardState:
    """All batched values consumed by validation, lowering, and runtime."""

    problem: BatchedForwardProblem
    contract: BatchedForwardProblemContract
    spec: BatchedForwardKernelSpec
    ordinary: DerivedForwardState
    physical: BatchedQ8ForwardPhysicalPlan
    grid: tuple[int, int, int]

    @classmethod
    def from_problem_spec(
        cls,
        problem: BatchedForwardProblem,
        batched_spec: BatchedForwardKernelSpec,
    ) -> "DerivedBatchedForwardState":
        contract = BatchedForwardProblemContract.for_problem(problem)
        kernel_spec = batched_spec.forward_kernel_spec(contract)
        ordinary_state = DerivedForwardState.from_contract_spec(
            ProblemSize(
                problem.tokens,
                problem.out_features,
                problem.in_features,
            ),
            contract.ordinary(),
            kernel_spec,
            activation_rows=problem.total_activation_rows,
        )
        batched_plan = batched_q8_forward_physical_plan(
            kernel_spec, batched_spec.batched_address_hoist
        )
        for name, value, divisor in (
            ("tokens", problem.tokens, batched_spec.macro_tile_tokens),
            (
                "output features",
                problem.out_features,
                batched_spec.macro_tile_features,
            ),
            ("input features", problem.in_features, 4 * 32),
        ):
            assert not (value <= 0 or divisor <= 0 or value % divisor)
        return cls(
            problem=problem,
            contract=contract,
            spec=batched_spec,
            ordinary=ordinary_state,
            physical=batched_plan,
            grid=(
                problem.out_features // batched_spec.macro_tile_features,
                problem.tokens // batched_spec.macro_tile_tokens,
                problem.groups,
            ),
        )

    @property
    def expected_packed_weight_shape(self) -> tuple[int, int, int]:
        return (
            self.problem.groups,
            self.problem.out_features,
            self.problem.packed_row_bytes,
        )

    @property
    def expected_activation_shape(self) -> tuple[int, int, int]:
        return (
            self.ordinary.activation_blocks_per_row,
            self.problem.total_activation_rows,
            self.contract.activation_block_bytes,
        )

    @property
    def expected_output_shape(self) -> tuple[int, int, int]:
        return (self.problem.tokens, self.problem.groups, self.problem.out_features)
