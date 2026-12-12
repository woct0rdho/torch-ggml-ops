"""Typed problem contracts, kernel specifications, and derived MMQ forward state."""

from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

from tools.quant_formats import (
    GGTENSILE_FORWARD_FORMATS,
    Q8_1_D4_BLOCK_VALUES,
    Q8_1_F16_D4S4_BLOCK_BYTES,
    Q8_1_F32_D4_BLOCK_BYTES,
)

from .identity import (
    GFX1151_TARGET,
    KernelFamily,
    KernelTarget,
    problem_type_mapping,
    quant_type_from_problem_type,
)
from .model import ProblemSize
from .physical_resources import (
    GFX1151_RESOURCE_CAPACITY,
    PhysicalResourceUsage,
)
from .quant_semantics import QuantForwardSemantics
from .schema import (
    SchemaError,
    enum_value,
    integer,
    integer_tuple,
    require,
    strict_mapping,
    strict_mapping_optional,
    string,
)
from .tuning_policy import (
    LdsLayout,
    PipelineStage,
)

if TYPE_CHECKING:
    from .mmq_fwd_physical import ForwardPhysicalPlan


@dataclass(frozen=True)
class ForwardProblemContract:
    """Non-tunable format, arithmetic, ISA, destination, and ABI contract."""

    quant_type: str
    block_values: int
    packed_weight_block_bytes: int
    activation_layout: str
    activation_block_bytes: int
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
    abi: str = "PackedWeightQ81OutputV1"

    @classmethod
    def for_quant_type(cls, quant_type: str) -> "ForwardProblemContract":
        traits = GGTENSILE_FORWARD_FORMATS.get(quant_type)
        if traits is None:
            raise ValueError("failed requirement: traits is not None")
        return cls(
            quant_type=quant_type,
            block_values=traits.block_values,
            packed_weight_block_bytes=traits.block_bytes,
            activation_layout=traits.activation_layout,
            activation_block_bytes=traits.activation_block_bytes,
            kernel_language="Assembly",
            isa=(11, 5, 1),
            wavefront_size=32,
            signed_weight=True,
            signed_activation=True,
            wmma_clamp=traits.wmma_clamp,
            weight_decode=traits.weight_decode,
            scale_arithmetic=traits.scale_arithmetic,
            arithmetic_contract=traits.arithmetic_contract,
        )


@dataclass(frozen=True)
class GeometrySpec:
    """Explicit launch and matrix-instruction geometry parameters."""

    work_group: tuple[int, int, int]
    matrix_instruction: tuple[int, int, int, int]
    depth_u: int


@dataclass(frozen=True)
class OwnershipSpec:
    """Explicit wave-group and per-wave output ownership."""

    mi_wave_group: tuple[int, int]
    mi_wave_tile: tuple[int, int]


class ForwardWeightStaging(str, Enum):
    DecodedWeightLdsBatch8 = "DecodedWeightLdsBatch8"
    Q6StructuredDecoded = "Q6StructuredDecoded"
    Q3FullWeightTiledLds = "Q3FullWeightTiledLds"
    Q8HipTiledLds = "Q8HipTiledLds"
    Q8SmallMTiledLds = "Q8SmallMTiledLds"


class ForwardActivationStaging(str, Enum):
    MadU24 = "MadU24"
    MultiplyAdd = "MultiplyAdd"
    ScalarPlaneBase = "ScalarPlaneBase"
    BatchedGroupRows = "BatchedGroupRows"


@dataclass(frozen=True)
class ForwardPipelinePolicy:
    """Staged-loop prefetch policy shared by ordinary staged forward paths."""

    prefetch_global_read: PipelineStage

    @classmethod
    def canonical(cls) -> "ForwardPipelinePolicy":
        return cls(PipelineStage.SingleStage)

    def validate(self) -> None:
        if self.prefetch_global_read not in {
            PipelineStage.SingleStage,
            PipelineStage.DoubleStage,
        }:
            raise ValueError(
                f"unsupported prefetch_global_read: {self.prefetch_global_read!r}"
            )


@dataclass(frozen=True)
class ForwardDataMovementPolicy:
    """Physical byte widths and decode ownership for quantized staging."""

    payload_global_read_vector_width: int
    metadata_load_vector_width: int
    payload_lds_write_vector_width: int
    metadata_lds_write_vector_width: int
    decode_producer_count: int | None

    @classmethod
    def canonical(
        cls, *, decode_producer_count: int | None = 2
    ) -> "ForwardDataMovementPolicy":
        return cls(16, 16, 16, 4, decode_producer_count)

    def validate(self) -> None:
        require(
            self.payload_global_read_vector_width in (4, 8, 16),
            "failed requirement: self.payload_global_read_vector_width in (4, 8, 16)",
        )
        require(
            self.metadata_load_vector_width in (2, 4, 8, 16),
            "failed requirement: self.metadata_load_vector_width in (2, 4, 8, 16)",
        )
        require(
            self.payload_lds_write_vector_width in (4, 8, 16),
            "failed requirement: self.payload_lds_write_vector_width in (4, 8, 16)",
        )
        require(
            self.metadata_lds_write_vector_width in (4, 8, 16),
            "failed requirement: self.metadata_lds_write_vector_width in (4, 8, 16)",
        )
        require(
            self.decode_producer_count is None
            or self.decode_producer_count
            in (
                1,
                2,
                4,
            ),
            "failed requirement: self.decode_producer_count is None or self.decode_producer_count in ( 1, 2, 4, )",
        )

    def validate_for_mechanism(
        self,
        *,
        physical_plan: str,
        pipeline: ForwardPipelinePolicy,
    ) -> None:
        """Refine generic byte domains at the emitter contract boundary."""
        self.validate()
        canonical_pipeline = ForwardPipelinePolicy.canonical()
        if physical_plan in {"SignedInt8WaveNTiledLds", "SignedInt8SmallMTiledLds"}:
            # The signed-int8 tiled emitters have one complete, qualified loop.
            require(
                pipeline == canonical_pipeline,
                "failed requirement: pipeline == canonical_pipeline",
            )
            if self.decode_producer_count is not None:
                raise ValueError(
                    "failed requirement: self.decode_producer_count is None"
                )
            require(
                self.metadata_load_vector_width == 2,
                "failed requirement: self.metadata_load_vector_width == 2",
            )
            require(
                self.metadata_lds_write_vector_width == 4,
                "failed requirement: self.metadata_lds_write_vector_width == 4",
            )
            return
        if physical_plan == "DecodedWeightLds":
            # Decoded staging has no complete ping-pong or local-read pipeline yet.
            require(
                pipeline == canonical_pipeline,
                "failed requirement: pipeline == canonical_pipeline",
            )
            require(
                self.metadata_load_vector_width in (4, 8, 16),
                "failed requirement: self.metadata_load_vector_width in (4, 8, 16)",
            )
            return
        if physical_plan == "Packed3BitFullWeightTiledLds":
            if self.decode_producer_count is not None:
                raise ValueError(
                    "failed requirement: self.decode_producer_count is None"
                )
            require(
                self.metadata_load_vector_width in (4, 8, 16),
                "failed requirement: self.metadata_load_vector_width in (4, 8, 16)",
            )
            require(
                self.metadata_lds_write_vector_width == 4,
                "failed requirement: self.metadata_lds_write_vector_width == 4",
            )
            return
        raise ValueError(f"staged policy is not supported by {physical_plan}")


@dataclass(frozen=True)
class ForwardDecodeProducerPlan:
    """Validated wave ownership for ordinary decoded-weight producers."""

    producer_count: int
    wave_count: int
    producer_wave_ids: tuple[int, ...]
    metadata_wave_count: int

    @classmethod
    def for_mechanism(
        cls,
        *,
        physical_plan: str,
        work_group: tuple[int, int, int],
        producer_count: int | None,
    ) -> "ForwardDecodeProducerPlan":
        require(
            physical_plan == "DecodedWeightLds",
            'failed requirement: physical_plan == "DecodedWeightLds"',
        )
        require(
            producer_count in (1, 2, 4),
            "failed requirement: producer_count in (1, 2, 4)",
        )
        wave_count = work_group[0] * work_group[1] * work_group[2] // 32
        require(wave_count == 4, "failed requirement: wave_count == 4")
        # The current row ownership and metadata footprint are qualified for
        # two producer waves. Other counts need a different register/LDS plan.
        if producer_count != 2:
            raise ValueError("producer_count must be 2")
        return cls(
            producer_count=producer_count,
            wave_count=wave_count,
            producer_wave_ids=tuple(range(producer_count)),
            metadata_wave_count=producer_count,
        )

    @classmethod
    def canonical(cls) -> "ForwardDecodeProducerPlan":
        return cls(2, 4, (0, 1), 2)


@dataclass(frozen=True)
class GlobalMemorySpec:
    """Global operand dataflow and address/cache policies."""

    weight_staging: ForwardWeightStaging
    activation_staging: ForwardActivationStaging
    global_read_cache_policy: str | None


@dataclass(frozen=True)
class LdsSpec:
    """LDS representation, padding, and address policy for one family."""

    address_hoist: str
    layout: LdsLayout = LdsLayout.Canonical
    pad_a: int = 0
    pad_b: int = 0

    def __post_init__(self) -> None:
        require(
            self.layout in {LdsLayout.Canonical, LdsLayout.PaddedRows},
            "failed requirement: self.layout in {LdsLayout.Canonical, LdsLayout.PaddedRows}",
        )
        require(
            self.pad_a in (0, 4, 8, 16),
            "failed requirement: self.pad_a in (0, 4, 8, 16)",
        )
        require(
            self.pad_b in (0, 4, 8, 16),
            "failed requirement: self.pad_b in (0, 4, 8, 16)",
        )
        if self.layout is LdsLayout.Canonical:
            require(
                self.pad_a == 0 and self.pad_b == 0,
                "failed requirement: self.pad_a == 0 and self.pad_b == 0",
            )

    @property
    def has_padding(self) -> bool:
        return self.layout is LdsLayout.PaddedRows

    @property
    def row_padding_b(self) -> int:
        return self.pad_b

    @property
    def row_padding_a(self) -> int:
        return self.pad_a


@dataclass(frozen=True)
class DecodeSpec:
    """Candidate-selectable metadata lowering policy."""

    metadata_conversion: str


@dataclass(frozen=True)
class EpiloguePipelineSpec:
    """Only the active epilogue scheduling parameters for one family."""

    tiles_ahead: int | None
    dependency_width: int
    priority: int | None
    scope: str | None


@dataclass(frozen=True)
class EpilogueSpec:
    """Active pipelined-store policy for mechanisms that expose one."""

    pipeline: EpiloguePipelineSpec | None


def derive_forward_resource_usage(spec: "ForwardKernelSpec") -> PhysicalResourceUsage:
    # Local import: .mmq_fwd_physical imports this spec module at module scope.
    from .mmq_fwd_physical import derive_forward_physical_plan

    return derive_forward_physical_plan(spec).resources


@dataclass(frozen=True)
class InstructionPolicy:
    """Active instruction-ordering policies."""

    accumulator_initialization: str | None
    dependency_delay_mode: str | None


@dataclass(frozen=True)
class ForwardDataflowContract:
    """Addressing and conversion choices owned by one mechanism."""

    activation_staging: ForwardActivationStaging
    lds_address_hoists: tuple[str, ...]
    metadata_conversion: str

    def validate(
        self,
        *,
        activation_staging: ForwardActivationStaging,
        lds_address_hoist: str,
        metadata_conversion: str,
    ) -> None:
        require(
            activation_staging == self.activation_staging,
            "failed requirement: activation_staging == self.activation_staging",
        )
        self.validate_physical(lds_address_hoist)
        require(
            metadata_conversion == self.metadata_conversion,
            "failed requirement: metadata_conversion == self.metadata_conversion",
        )

    def validate_physical(self, lds_address_hoist: str) -> None:
        require(
            lds_address_hoist in self.lds_address_hoists,
            "failed requirement: lds_address_hoist in self.lds_address_hoists",
        )


@dataclass(frozen=True)
class ForwardMechanismContract:
    """Data-contract capabilities implemented by one lowering mechanism."""

    lowering: Literal[
        "DecodedWeightLds",
        "StructuredQ6",
        "Packed3BitFullWeightTiledLds",
        "SignedInt8",
    ]
    activation_layout: str
    activation_block_bytes: int
    weight_block_values: int
    reduction_values: int
    wmma_clamp: bool
    weight_decodes: tuple[str, ...]
    scale_arithmetic: str
    arithmetic_contracts: tuple[str, ...]
    dataflow: ForwardDataflowContract
    physical_plan: Literal[
        "DecodedWeightLds",
        "StructuredQ6",
        "Packed3BitFullWeightTiledLds",
        "SignedInt8WaveNTiledLds",
        "SignedInt8SmallMTiledLds",
    ]
    ownership: Literal["WaveM", "WaveN"] = "WaveM"
    uses_workitem_id: bool = False

    def validate(self, contract: ForwardProblemContract) -> None:
        require(
            contract.activation_layout == self.activation_layout,
            "failed requirement: contract.activation_layout == self.activation_layout",
        )
        require(
            contract.activation_block_bytes == self.activation_block_bytes,
            "failed requirement: contract.activation_block_bytes == self.activation_block_bytes",
        )
        require(
            contract.block_values == self.weight_block_values,
            "failed requirement: contract.block_values == self.weight_block_values",
        )
        require(
            contract.wmma_clamp == self.wmma_clamp,
            "failed requirement: contract.wmma_clamp == self.wmma_clamp",
        )
        require(
            contract.weight_decode in self.weight_decodes,
            "failed requirement: contract.weight_decode in self.weight_decodes",
        )
        require(
            contract.scale_arithmetic == self.scale_arithmetic,
            "failed requirement: contract.scale_arithmetic == self.scale_arithmetic",
        )
        require(
            contract.arithmetic_contract in self.arithmetic_contracts,
            "failed requirement: contract.arithmetic_contract in self.arithmetic_contracts",
        )


_PACKED_SCALE_MINIMUM_CONTRACT = ForwardMechanismContract(
    lowering="DecodedWeightLds",
    activation_layout="F16_D4S4",
    activation_block_bytes=Q8_1_F16_D4S4_BLOCK_BYTES,
    weight_block_values=256,
    reduction_values=2 * Q8_1_D4_BLOCK_VALUES,
    wmma_clamp=True,
    weight_decodes=("DirectNibble", "DirectNibbleHighBit"),
    scale_arithmetic="FP16",
    arithmetic_contracts=("SignedKQuantIntegerWmmaFP16ScaleMinimumCorrection",),
    dataflow=ForwardDataflowContract(
        activation_staging=ForwardActivationStaging.MadU24,
        lds_address_hoists=("WeightMetadata",),
        metadata_conversion="DirectFloat16Unsigned16",
    ),
    physical_plan="DecodedWeightLds",
    ownership="WaveN",
)
_SIGNED_INT8_CONTRACT = ForwardMechanismContract(
    lowering="SignedInt8",
    activation_layout="F32_D4",
    activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
    weight_block_values=32,
    reduction_values=Q8_1_D4_BLOCK_VALUES,
    wmma_clamp=False,
    weight_decodes=("DirectSignedInt8",),
    scale_arithmetic="Int32ScaleF32",
    arithmetic_contracts=("SignedQ8Int8ScaleIntegerWmmaF32Correction",),
    dataflow=ForwardDataflowContract(
        activation_staging=ForwardActivationStaging.MadU24,
        lds_address_hoists=("HipTile", "CompactDepth32WeightRows"),
        metadata_conversion="Float16DToFloat32",
    ),
    physical_plan="SignedInt8WaveNTiledLds",
    ownership="WaveN",
    uses_workitem_id=True,
)
_FORWARD_MECHANISM_CONTRACTS = MappingProxyType(
    {
        ForwardWeightStaging.DecodedWeightLdsBatch8: _PACKED_SCALE_MINIMUM_CONTRACT,
        ForwardWeightStaging.Q6StructuredDecoded: ForwardMechanismContract(
            lowering="StructuredQ6",
            activation_layout="F32_D4",
            activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
            weight_block_values=256,
            reduction_values=2 * Q8_1_D4_BLOCK_VALUES,
            wmma_clamp=False,
            weight_decodes=("DirectQ6Signed",),
            scale_arithmetic="Int32ScaleF32",
            arithmetic_contracts=("SignedQ6Int8ScaleIntegerWmmaF32Correction",),
            dataflow=ForwardDataflowContract(
                activation_staging=ForwardActivationStaging.MadU24,
                lds_address_hoists=("StructuredDecodeDot",),
                metadata_conversion="Float16DToFloat32Signed8Scale",
            ),
            physical_plan="StructuredQ6",
            uses_workitem_id=True,
        ),
        ForwardWeightStaging.Q3FullWeightTiledLds: ForwardMechanismContract(
            lowering="Packed3BitFullWeightTiledLds",
            activation_layout="F32_D4",
            activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
            weight_block_values=256,
            reduction_values=2 * Q8_1_D4_BLOCK_VALUES,
            wmma_clamp=False,
            weight_decodes=("DirectQ3Signed",),
            scale_arithmetic="Int32ScaleF32",
            arithmetic_contracts=("SignedQ3Int8ScaleIntegerWmmaF32Correction",),
            dataflow=ForwardDataflowContract(
                activation_staging=ForwardActivationStaging.ScalarPlaneBase,
                lds_address_hoists=("Q3FullTile336",),
                metadata_conversion="Float16DToFloat32Signed6ScaleShared",
            ),
            physical_plan="Packed3BitFullWeightTiledLds",
            ownership="WaveN",
            uses_workitem_id=True,
        ),
        ForwardWeightStaging.Q8HipTiledLds: _SIGNED_INT8_CONTRACT,
        ForwardWeightStaging.Q8SmallMTiledLds: replace(
            _SIGNED_INT8_CONTRACT,
            dataflow=ForwardDataflowContract(
                activation_staging=ForwardActivationStaging.MadU24,
                lds_address_hoists=("SmallMTile", "CompactDepth32WeightRows"),
                metadata_conversion="Float16DToFloat32",
            ),
            physical_plan="SignedInt8SmallMTiledLds",
        ),
    }
)

_FORWARD_ROW_LDS_PLANS = frozenset(
    {
        "DecodedWeightLds",
        "Packed3BitFullWeightTiledLds",
        "SignedInt8WaveNTiledLds",
        "SignedInt8SmallMTiledLds",
    }
)
_FORWARD_DECODE_PRODUCER_LOWERINGS = frozenset({"DecodedWeightLds"})


def forward_mechanism_contract(
    weight_staging: ForwardWeightStaging,
) -> ForwardMechanismContract:
    """Return the explicit data-contract domain implemented by a mechanism."""
    mechanism = _FORWARD_MECHANISM_CONTRACTS.get(weight_staging)
    if mechanism is None:
        raise ValueError("failed requirement: mechanism is not None")
    return mechanism


@dataclass(frozen=True)
class ForwardKernelSpec:
    """Complete parameter-only kernel candidate after fixed contracts are removed."""

    geometry: GeometrySpec
    ownership: OwnershipSpec
    global_memory: GlobalMemorySpec
    lds: LdsSpec
    decode: DecodeSpec
    epilogue: EpilogueSpec
    instruction_policy: InstructionPolicy
    pipeline: ForwardPipelinePolicy | None = None
    data_movement: ForwardDataMovementPolicy | None = None

    @classmethod
    def from_mapping(cls, value: object) -> "ForwardKernelSpec":
        item = strict_mapping_optional(
            value,
            name="ForwardKernelSpec",
            required=frozenset(
                {
                    "Geometry",
                    "Ownership",
                    "GlobalMemory",
                    "Lds",
                    "Decode",
                }
            ),
            optional=frozenset(
                {
                    "Epilogue",
                    "InstructionPolicy",
                    "Staging",
                    "DataMovement",
                }
            ),
        )
        geometry = strict_mapping(
            item["Geometry"],
            name="ForwardKernelSpec.Geometry",
            keys=frozenset({"WorkGroup", "MatrixInstruction", "DepthU"}),
        )
        ownership = strict_mapping(
            item["Ownership"],
            name="ForwardKernelSpec.Ownership",
            keys=frozenset({"MIWaveGroup", "MIWaveTile"}),
        )
        global_memory = strict_mapping_optional(
            item["GlobalMemory"],
            name="ForwardKernelSpec.GlobalMemory",
            required=frozenset({"WeightStaging", "ActivationStaging"}),
            optional=frozenset({"GlobalReadCachePolicy"}),
        )
        lds = strict_mapping_optional(
            item["Lds"],
            name="ForwardKernelSpec.Lds",
            required=frozenset({"AddressHoist"}),
            optional=frozenset({"LdsLayout", "LdsPadA", "LdsPadB"}),
        )
        weight_staging = enum_value(
            global_memory, "WeightStaging", ForwardWeightStaging
        )
        mechanism = forward_mechanism_contract(weight_staging)
        structured_q6 = mechanism.lowering == "StructuredQ6"
        cache_present = "GlobalReadCachePolicy" in global_memory
        if structured_q6 != cache_present:
            raise SchemaError(
                "GlobalReadCachePolicy presence does not match the selected lowering"
            )
        instruction_keys = (
            {"AccumulatorInitialization"}
            if mechanism.lowering == "DecodedWeightLds"
            else ({"DependencyDelayMode"} if structured_q6 else set())
        )
        instruction_present = "InstructionPolicy" in item
        if bool(instruction_keys) != instruction_present:
            raise SchemaError(
                "InstructionPolicy presence does not match the selected lowering"
            )
        if instruction_present:
            instruction = strict_mapping(
                item["InstructionPolicy"],
                name="ForwardKernelSpec.InstructionPolicy",
                keys=frozenset(instruction_keys),
            )
        else:
            instruction = {}
        row_lds = mechanism.physical_plan in _FORWARD_ROW_LDS_PLANS
        layout_keys = {"LdsLayout", "LdsPadA", "LdsPadB"}
        present_layout_keys = layout_keys & set(lds)
        if row_lds:
            if present_layout_keys != layout_keys:
                raise SchemaError(
                    "row-LDS mechanisms require the complete LdsLayout policy"
                )
            lds_layout = enum_value(lds, "LdsLayout", LdsLayout)
            lds_pad_a = integer(lds, "LdsPadA")
            lds_pad_b = integer(lds, "LdsPadB")
        else:
            if present_layout_keys:
                raise SchemaError("LdsLayout policy is not applicable to this lowering")
            lds_layout = LdsLayout.Canonical
            lds_pad_a = 0
            lds_pad_b = 0
        staged_policy_requested = "Staging" in item or "DataMovement" in item
        if row_lds != staged_policy_requested:
            raise SchemaError(
                "row-LDS mechanisms require Staging and DataMovement. "
                "Other mechanisms reject them"
            )
        if staged_policy_requested:
            if {"Staging", "DataMovement"} - set(item):
                raise SchemaError(
                    "ForwardKernelSpec.Staging and DataMovement require each other"
                )
            pipeline_item = strict_mapping(
                item["Staging"],
                name="ForwardKernelSpec.Staging",
                keys=frozenset({"PrefetchGlobalRead"}),
            )
            forward_pipeline = ForwardPipelinePolicy(
                enum_value(pipeline_item, "PrefetchGlobalRead", PipelineStage),
            )
            movement_item = strict_mapping_optional(
                item["DataMovement"],
                name="ForwardKernelSpec.DataMovement",
                required=frozenset(
                    {
                        "PayloadGlobalReadVectorWidth",
                        "MetadataLoadVectorWidth",
                        "PayloadLdsWriteVectorWidth",
                        "MetadataLdsWriteVectorWidth",
                    }
                ),
                optional=frozenset({"DecodeProducerCount"}),
            )
            has_decode_ownership = (
                mechanism.lowering in _FORWARD_DECODE_PRODUCER_LOWERINGS
            )
            if has_decode_ownership != ("DecodeProducerCount" in movement_item):
                raise SchemaError(
                    "DataMovement.DecodeProducerCount presence does not match "
                    "the selected lowering"
                )
            forward_data_movement = ForwardDataMovementPolicy(
                integer(movement_item, "PayloadGlobalReadVectorWidth"),
                integer(movement_item, "MetadataLoadVectorWidth"),
                integer(movement_item, "PayloadLdsWriteVectorWidth"),
                integer(movement_item, "MetadataLdsWriteVectorWidth"),
                (
                    integer(movement_item, "DecodeProducerCount")
                    if "DecodeProducerCount" in movement_item
                    else None
                ),
            )
        else:
            forward_pipeline = None
            forward_data_movement = None
        decode = strict_mapping(
            item["Decode"],
            name="ForwardKernelSpec.Decode",
            keys=frozenset({"MetadataConversion"}),
        )
        has_epilogue_policy = mechanism.lowering in {
            "DecodedWeightLds",
            "StructuredQ6",
        }
        if has_epilogue_policy != ("Epilogue" in item):
            raise SchemaError(
                "ForwardKernelSpec.Epilogue presence does not match the lowering family"
            )
        epilogue = (
            strict_mapping(
                item["Epilogue"],
                name="ForwardKernelSpec.Epilogue",
                keys=frozenset({"Pipeline"}),
            )
            if has_epilogue_policy
            else None
        )
        epilogue_pipeline = None
        if epilogue is not None:
            epilogue_keys = (
                {"TilesAhead", "DependencyWidth", "Priority"}
                if mechanism.lowering == "DecodedWeightLds"
                else {"DependencyWidth", "Scope"}
            )
            pipeline_item = strict_mapping(
                epilogue["Pipeline"],
                name="ForwardKernelSpec.Epilogue.Pipeline",
                keys=frozenset(epilogue_keys),
            )
            epilogue_pipeline = EpiloguePipelineSpec(
                tiles_ahead=(
                    integer(pipeline_item, "TilesAhead")
                    if "TilesAhead" in pipeline_item
                    else None
                ),
                dependency_width=integer(pipeline_item, "DependencyWidth"),
                priority=(
                    integer(pipeline_item, "Priority")
                    if "Priority" in pipeline_item
                    else None
                ),
                scope=(
                    string(pipeline_item, "Scope") if "Scope" in pipeline_item else None
                ),
            )
        return cls(
            geometry=GeometrySpec(
                work_group=integer_tuple(geometry, "WorkGroup", 3),
                matrix_instruction=cast(
                    tuple[int, int, int, int],
                    integer_tuple(geometry, "MatrixInstruction", 4),
                ),
                depth_u=integer(geometry, "DepthU"),
            ),
            ownership=OwnershipSpec(
                mi_wave_group=cast(
                    tuple[int, int],
                    integer_tuple(ownership, "MIWaveGroup", 2),
                ),
                mi_wave_tile=cast(
                    tuple[int, int],
                    integer_tuple(ownership, "MIWaveTile", 2),
                ),
            ),
            global_memory=GlobalMemorySpec(
                weight_staging=weight_staging,
                activation_staging=enum_value(
                    global_memory,
                    "ActivationStaging",
                    ForwardActivationStaging,
                ),
                global_read_cache_policy=(
                    string(
                        global_memory,
                        "GlobalReadCachePolicy",
                    )
                    if "GlobalReadCachePolicy" in global_memory
                    else None
                ),
            ),
            lds=LdsSpec(
                address_hoist=string(lds, "AddressHoist"),
                layout=lds_layout,
                pad_a=lds_pad_a,
                pad_b=lds_pad_b,
            ),
            decode=DecodeSpec(
                metadata_conversion=string(decode, "MetadataConversion"),
            ),
            epilogue=EpilogueSpec(pipeline=epilogue_pipeline),
            instruction_policy=InstructionPolicy(
                accumulator_initialization=(
                    string(
                        instruction,
                        "AccumulatorInitialization",
                    )
                    if "AccumulatorInitialization" in instruction
                    else None
                ),
                dependency_delay_mode=(
                    string(
                        instruction,
                        "DependencyDelayMode",
                    )
                    if "DependencyDelayMode" in instruction
                    else None
                ),
            ),
            pipeline=forward_pipeline,
            data_movement=forward_data_movement,
        )

    def validate(self, contract: ForwardProblemContract) -> None:
        mechanism = forward_mechanism_contract(self.global_memory.weight_staging)
        mechanism.validate(contract)
        mechanism.dataflow.validate(
            activation_staging=self.global_memory.activation_staging,
            lds_address_hoist=self.lds.address_hoist,
            metadata_conversion=self.decode.metadata_conversion,
        )
        row_lds_plans = _FORWARD_ROW_LDS_PLANS
        if mechanism.physical_plan in row_lds_plans:
            if not (self.pipeline is not None and self.data_movement is not None):
                raise ValueError(
                    "failed requirement: self.pipeline is not None and self.data_movement is not None"
                )
            self.pipeline.validate()
            self.data_movement.validate_for_mechanism(
                physical_plan=mechanism.physical_plan,
                pipeline=self.pipeline,
            )
            if mechanism.lowering in _FORWARD_DECODE_PRODUCER_LOWERINGS:
                ForwardDecodeProducerPlan.for_mechanism(
                    physical_plan=mechanism.physical_plan,
                    work_group=self.geometry.work_group,
                    producer_count=self.data_movement.decode_producer_count,
                )
        else:
            if not (self.pipeline is None and self.data_movement is None):
                raise ValueError(
                    "failed requirement: self.pipeline is None and self.data_movement is None"
                )
        if self.lds.layout is LdsLayout.PaddedRows:
            require(
                mechanism.physical_plan in row_lds_plans,
                "failed requirement: mechanism.physical_plan in row_lds_plans",
            )
            require(
                self.lds.pad_a > 0 or self.lds.pad_b > 0,
                "failed requirement: self.lds.pad_a > 0 or self.lds.pad_b > 0",
            )
            # Decoded Q4/Q5 uses fixed-width B128 LDS transactions whose
            # cooperative address transform has no padding-safe form yet.
            require(
                mechanism.physical_plan != "DecodedWeightLds",
                'failed requirement: mechanism.physical_plan != "DecodedWeightLds"',
            )
        else:
            require(
                self.lds.pad_a == 0 and self.lds.pad_b == 0,
                "failed requirement: self.lds.pad_a == 0 and self.lds.pad_b == 0",
            )
        work_group = self.geometry.work_group
        require(len(work_group) == 3, "failed requirement: len(work_group) == 3")
        require(min(work_group) > 0, "failed requirement: min(work_group) > 0")
        require(work_group[2] == 1, "failed requirement: work_group[2] == 1")
        tile_m, tile_n, tile_k, blocks = self.geometry.matrix_instruction
        require(
            min(tile_m, tile_n, tile_k, blocks) > 0,
            "failed requirement: min(tile_m, tile_n, tile_k, blocks) > 0",
        )
        threads = work_group[0] * work_group[1] * work_group[2]
        require(
            threads % contract.wavefront_size == 0,
            "failed requirement: threads % contract.wavefront_size == 0",
        )
        wave_count = threads // contract.wavefront_size
        expected_group = (
            (1, wave_count) if mechanism.ownership == "WaveN" else (wave_count, 1)
        )
        require(
            self.ownership.mi_wave_group == expected_group,
            "failed requirement: self.ownership.mi_wave_group == expected_group",
        )
        require(
            min(self.ownership.mi_wave_tile) > 0,
            "failed requirement: min(self.ownership.mi_wave_tile) > 0",
        )
        require(
            self.macro_tile[0] % (tile_m * expected_group[0]) == 0,
            "failed requirement: self.macro_tile[0] % (tile_m * expected_group[0]) == 0",
        )
        require(
            self.macro_tile[1] % (tile_n * expected_group[1]) == 0,
            "failed requirement: self.macro_tile[1] % (tile_n * expected_group[1]) == 0",
        )
        require(
            self.geometry.depth_u % tile_k == 0,
            "failed requirement: self.geometry.depth_u % tile_k == 0",
        )
        structured_q6 = mechanism.lowering == "StructuredQ6"
        decoded_staged = mechanism.lowering == "DecodedWeightLds"
        pipeline = self.epilogue.pipeline
        if structured_q6:
            if pipeline is None:
                raise ValueError("failed requirement: pipeline is not None")
            if pipeline.tiles_ahead is not None:
                raise ValueError("failed requirement: pipeline.tiles_ahead is None")
            if pipeline.priority is not None:
                raise ValueError("failed requirement: pipeline.priority is None")
            require(
                pipeline.scope in {"StoreBatch", "FullTile"},
                'failed requirement: pipeline.scope in {"StoreBatch", "FullTile"}',
            )
            if self.instruction_policy.accumulator_initialization is not None:
                raise ValueError(
                    "failed requirement: self.instruction_policy.accumulator_initialization is None"
                )
            require(
                self.instruction_policy.dependency_delay_mode in {"None", "Explicit"},
                'failed requirement: self.instruction_policy.dependency_delay_mode in {"None", "Explicit"}',
            )
            require(
                self.global_memory.global_read_cache_policy
                in {
                    "Default",
                    "InvalidateL0",
                },
                'failed requirement: self.global_memory.global_read_cache_policy in { "Default", "InvalidateL0", }',
            )
        elif decoded_staged:
            if pipeline is None:
                raise ValueError("failed requirement: pipeline is not None")
            if pipeline.tiles_ahead is None:
                raise ValueError("failed requirement: pipeline.tiles_ahead is not None")
            require(
                1 <= pipeline.tiles_ahead <= 8,
                "failed requirement: 1 <= pipeline.tiles_ahead <= 8",
            )
            require(
                1 <= pipeline.dependency_width <= 32,
                "failed requirement: 1 <= pipeline.dependency_width <= 32",
            )
            if pipeline.priority is None:
                raise ValueError("failed requirement: pipeline.priority is not None")
            require(
                0 <= pipeline.priority <= 3,
                "failed requirement: 0 <= pipeline.priority <= 3",
            )
            if pipeline.scope is not None:
                raise ValueError("failed requirement: pipeline.scope is None")
            require(
                self.instruction_policy.accumulator_initialization
                in {
                    "ScalarCopy",
                    "VopdPair",
                },
                'failed requirement: self.instruction_policy.accumulator_initialization in { "ScalarCopy", "VopdPair", }',
            )
            if self.instruction_policy.dependency_delay_mode is not None:
                raise ValueError(
                    "failed requirement: self.instruction_policy.dependency_delay_mode is None"
                )
            if self.global_memory.global_read_cache_policy is not None:
                raise ValueError(
                    "failed requirement: self.global_memory.global_read_cache_policy is None"
                )
        else:
            require(
                self.instruction_policy == InstructionPolicy(None, None),
                "failed requirement: self.instruction_policy == InstructionPolicy(None, None)",
            )
            if self.global_memory.global_read_cache_policy is not None:
                raise ValueError(
                    "failed requirement: self.global_memory.global_read_cache_policy is None"
                )
        if mechanism.physical_plan == "SignedInt8WaveNTiledLds":
            require(
                self.geometry.depth_u in (32, 64),
                "failed requirement: self.geometry.depth_u in (32, 64)",
            )
        if self.lds.address_hoist == "CompactDepth32WeightRows":
            require(
                self.geometry.depth_u == 32,
                "failed requirement: self.geometry.depth_u == 32",
            )
            require(
                work_group == (32, 4, 1), "failed requirement: work_group == (32, 4, 1)"
            )
            require(
                self.macro_tile[0] in (32, 64, 128),
                "failed requirement: self.macro_tile[0] in (32, 64, 128)",
            )
            require(
                self.macro_tile[1] == 64, "failed requirement: self.macro_tile[1] == 64"
            )
            # Paired compact weight-scale reads use an 8-bit LDS offset.
            # Positive B padding moves the second scale beyond that encoding.
            require(self.lds.pad_b == 0, "failed requirement: self.lds.pad_b == 0")

    @property
    def macro_tile(self) -> tuple[int, int]:
        tile_m, tile_n, _, _ = self.geometry.matrix_instruction
        return (
            tile_m * self.ownership.mi_wave_group[0] * self.ownership.mi_wave_tile[0],
            tile_n * self.ownership.mi_wave_group[1] * self.ownership.mi_wave_tile[1],
        )

    def to_mapping(self) -> dict[str, object]:
        global_memory: dict[str, object] = {
            "WeightStaging": self.global_memory.weight_staging.value,
            "ActivationStaging": self.global_memory.activation_staging.value,
        }
        if self.global_memory.global_read_cache_policy is not None:
            global_memory["GlobalReadCachePolicy"] = (
                self.global_memory.global_read_cache_policy
            )
        decode: dict[str, object] = {
            "MetadataConversion": self.decode.metadata_conversion
        }
        epilogue: dict[str, object] | None = None
        if self.epilogue.pipeline is not None:
            policy = self.epilogue.pipeline
            pipeline: dict[str, object] = {"DependencyWidth": policy.dependency_width}
            if policy.tiles_ahead is not None:
                pipeline["TilesAhead"] = policy.tiles_ahead
            if policy.priority is not None:
                pipeline["Priority"] = policy.priority
            if policy.scope is not None:
                pipeline["Scope"] = policy.scope
            epilogue = {"Pipeline": pipeline}
        mapping: dict[str, object] = {
            "Geometry": {
                "WorkGroup": list(self.geometry.work_group),
                "MatrixInstruction": list(self.geometry.matrix_instruction),
                "DepthU": self.geometry.depth_u,
            },
            "Ownership": {
                "MIWaveGroup": list(self.ownership.mi_wave_group),
                "MIWaveTile": list(self.ownership.mi_wave_tile),
            },
            "GlobalMemory": global_memory,
            "Lds": {"AddressHoist": self.lds.address_hoist},
            "Decode": decode,
        }
        mechanism = forward_mechanism_contract(self.global_memory.weight_staging)
        if mechanism.physical_plan in _FORWARD_ROW_LDS_PLANS:
            mapping["Lds"] = {
                "AddressHoist": self.lds.address_hoist,
                "LdsLayout": self.lds.layout.value,
                "LdsPadA": self.lds.pad_a,
                "LdsPadB": self.lds.pad_b,
            }
        if self.pipeline is not None:
            mapping["Staging"] = {
                "PrefetchGlobalRead": self.pipeline.prefetch_global_read.value,
            }
        if self.data_movement is not None:
            mapping["DataMovement"] = {
                "PayloadGlobalReadVectorWidth": self.data_movement.payload_global_read_vector_width,
                "MetadataLoadVectorWidth": self.data_movement.metadata_load_vector_width,
                "PayloadLdsWriteVectorWidth": self.data_movement.payload_lds_write_vector_width,
                "MetadataLdsWriteVectorWidth": self.data_movement.metadata_lds_write_vector_width,
            }
            if self.data_movement.decode_producer_count is not None:
                mapping["DataMovement"]["DecodeProducerCount"] = (
                    self.data_movement.decode_producer_count
                )
        if epilogue is not None:
            mapping["Epilogue"] = epilogue
        instruction: dict[str, object] = {}
        if self.instruction_policy.accumulator_initialization is not None:
            instruction["AccumulatorInitialization"] = (
                self.instruction_policy.accumulator_initialization
            )
        if self.instruction_policy.dependency_delay_mode is not None:
            instruction["DependencyDelayMode"] = (
                self.instruction_policy.dependency_delay_mode
            )
        if instruction:
            mapping["InstructionPolicy"] = instruction
        return mapping


@dataclass(frozen=True)
class Q6DotPhase:
    """One derived K phase in a structured Q6 lowering."""

    schedule: "Q6ForwardSchedule"
    phase: int

    @property
    def register_shift(self) -> int:
        return self.schedule.dot_register_shifts[self.phase]


@dataclass(frozen=True)
class Q6ForwardSchedule:
    """Complete parameter-only state for one structured Q6 lowering."""

    matrix_instruction: tuple[int, int, int, int]
    mi_wave_group: tuple[int, int]
    mi_wave_tile: tuple[int, int]
    epilogue_dependency_width: int
    epilogue_pipeline_scope: Literal["StoreBatch", "FullTile"]
    dot_register_shifts: tuple[int, ...]
    dependency_delay_mode: Literal["None", "Explicit"]
    global_read_cache_policy: Literal["Default", "InvalidateL0"]

    def __post_init__(self) -> None:
        _, _, _, blocks = self.matrix_instruction
        require(blocks == 1, "failed requirement: blocks == 1")
        require(
            self.dot_register_shifts, "failed requirement: self.dot_register_shifts"
        )
        require(
            not (
                self.epilogue_dependency_width not in (1, 2, 4, 8)
                or self.store_vector_width % self.epilogue_dependency_width
            ),
            "failed requirement: not ( self.epilogue_dependency_width not in (1, 2, 4, 8) or self.store_vector_width % self.epilogue_dependency_width )",
        )
        require(
            self.epilogue_pipeline_scope in {"StoreBatch", "FullTile"},
            'failed requirement: self.epilogue_pipeline_scope in {"StoreBatch", "FullTile"}',
        )
        require(
            self.dependency_delay_mode in ("None", "Explicit"),
            'failed requirement: self.dependency_delay_mode in ("None", "Explicit")',
        )
        require(
            self.global_read_cache_policy in ("Default", "InvalidateL0"),
            'failed requirement: self.global_read_cache_policy in ("Default", "InvalidateL0")',
        )

    @property
    def macro_tile(self) -> tuple[int, int]:
        tile_m, tile_n, _, _ = self.matrix_instruction
        return (
            tile_m * self.mi_wave_group[0] * self.mi_wave_tile[0],
            tile_n * self.mi_wave_group[1] * self.mi_wave_tile[1],
        )

    @property
    def macro_tile0(self) -> int:
        return self.macro_tile[0]

    @property
    def work_group(self) -> tuple[int, int, int]:
        return (32, self.mi_wave_group[0] * self.mi_wave_group[1], 1)

    @property
    def depth_u(self) -> int:
        return self.matrix_instruction[2] * len(self.dot_register_shifts)

    @property
    def local_read_vector_width(self) -> int:
        return 2

    @property
    def store_vector_width(self) -> int:
        return 8

    @property
    def wmma_opcode(self) -> str:
        tile_m, tile_n, tile_k, _ = self.matrix_instruction
        return f"v_wmma_i32_{tile_m}x{tile_n}x{tile_k}_iu8"

    @property
    def resource_usage(self) -> PhysicalResourceUsage:
        # Local import: .mmq_fwd_physical imports this spec module at module scope.
        from .mmq_fwd_physical_q6 import q6_structured_physical_plan

        return q6_structured_physical_plan(
            self.mi_wave_tile[0], self.mi_wave_group[0]
        ).resources

    def phase(self, phase: int) -> Q6DotPhase:
        require(
            phase in range(len(self.dot_register_shifts)),
            "failed requirement: phase in range(len(self.dot_register_shifts))",
        )
        return Q6DotPhase(self, phase)


def validate_forward_kernel_spec_record(
    problem_size: ProblemSize,
    contract: ForwardProblemContract,
    spec: ForwardKernelSpec,
) -> None:
    spec.validate(contract)
    DerivedForwardState.from_contract_spec(problem_size, contract, spec)


def q6_schedule_from_kernel_spec(spec: ForwardKernelSpec) -> Q6ForwardSchedule:
    """Derive structured Q6 lowering state from one canonical kernel spec."""
    require(
        spec.global_memory.weight_staging is ForwardWeightStaging.Q6StructuredDecoded,
        "failed requirement: spec.global_memory.weight_staging is ForwardWeightStaging.Q6StructuredDecoded",
    )
    require(
        spec.geometry.work_group[0] == 32,
        "failed requirement: spec.geometry.work_group[0] == 32",
    )
    require(
        spec.geometry.work_group[2] == 1,
        "failed requirement: spec.geometry.work_group[2] == 1",
    )
    require(
        spec.ownership.mi_wave_group[0] * spec.ownership.mi_wave_group[1] > 0,
        "failed requirement: spec.ownership.mi_wave_group[0] * spec.ownership.mi_wave_group[1] > 0",
    )
    pipeline = spec.epilogue.pipeline
    if pipeline is None:
        raise ValueError("failed requirement: pipeline is not None")
    if pipeline.scope is None:
        raise ValueError("failed requirement: pipeline.scope is not None")
    delay_mode = spec.instruction_policy.dependency_delay_mode
    cache_policy = spec.global_memory.global_read_cache_policy
    if delay_mode is None:
        raise ValueError("failed requirement: delay_mode is not None")
    if cache_policy is None:
        raise ValueError("failed requirement: cache_policy is not None")
    _, _, tile_k, _ = spec.geometry.matrix_instruction
    return Q6ForwardSchedule(
        matrix_instruction=spec.geometry.matrix_instruction,
        mi_wave_group=spec.ownership.mi_wave_group,
        mi_wave_tile=spec.ownership.mi_wave_tile,
        epilogue_dependency_width=pipeline.dependency_width,
        epilogue_pipeline_scope=cast(Literal["StoreBatch", "FullTile"], pipeline.scope),
        dot_register_shifts=tuple(range(spec.geometry.depth_u // tile_k)),
        dependency_delay_mode=cast(Literal["None", "Explicit"], delay_mode),
        global_read_cache_policy=cast(Literal["Default", "InvalidateL0"], cache_policy),
    )


@dataclass(frozen=True)
class ForwardKernelCandidate:
    """Canonical complete candidate independent of any exact problem shape."""

    problem_contract: ForwardProblemContract
    kernel_spec: ForwardKernelSpec

    @classmethod
    def from_mapping(cls, value: object) -> "ForwardKernelCandidate":
        item = strict_mapping(
            value,
            name="ForwardKernelCandidate",
            keys=frozenset({"KernelFamily", "Target", "ProblemType", "KernelSpec"}),
        )
        family = KernelFamily.OrdinaryForward
        if item["KernelFamily"] != family.value:
            raise SchemaError("forward candidate has the wrong KernelFamily")
        KernelTarget.from_mapping(item["Target"])
        quant_type = quant_type_from_problem_type(item["ProblemType"], family)
        contract = ForwardProblemContract.for_quant_type(quant_type)
        spec = ForwardKernelSpec.from_mapping(item["KernelSpec"])
        mechanism = forward_mechanism_contract(spec.global_memory.weight_staging)
        sample_k = (
            2048
            if mechanism.lowering == "StructuredQ6"
            else (
                256
                if mechanism.physical_plan == "SignedInt8WaveNTiledLds"
                and spec.geometry.depth_u == 64
                else mechanism.reduction_values
            )
        )
        validate_forward_kernel_spec_record(
            ProblemSize(spec.macro_tile[0], spec.macro_tile[1], sample_k),
            contract,
            spec,
        )
        return cls(problem_contract=contract, kernel_spec=spec)

    def to_mapping(self) -> dict[str, object]:
        family = KernelFamily.OrdinaryForward
        return {
            "KernelFamily": family.value,
            "Target": GFX1151_TARGET.to_mapping(),
            "ProblemType": problem_type_mapping(
                family, self.problem_contract.quant_type
            ),
            "KernelSpec": self.kernel_spec.to_mapping(),
        }


@dataclass(frozen=True)
class DerivedForwardState:
    """All formula-derived values consumed by forward lowering and runtime."""

    problem_size: ProblemSize
    contract: ForwardProblemContract
    semantics: QuantForwardSemantics
    kernel_spec: ForwardKernelSpec
    physical_plan: "ForwardPhysicalPlan"
    num_threads: int
    waves_per_workgroup: int
    mi_wave_group: tuple[int, int]
    mi_wave_tile: tuple[int, int]
    accumulator_count: int
    k_phases_per_iteration: int
    resources: PhysicalResourceUsage
    blocks_per_weight_row: int
    activation_blocks_per_row: int
    packed_weight_row_bytes: int
    activation_plane_stride_bytes: int
    activation_weight_block_stride_bytes: int
    grid: tuple[int, int, int]

    @classmethod
    def from_problem_spec(
        cls,
        size: ProblemSize,
        quant_type: str,
        spec: ForwardKernelSpec,
    ) -> "DerivedForwardState":
        contract = ForwardProblemContract.for_quant_type(quant_type)
        return cls.from_contract_spec(size, contract, spec)

    @classmethod
    def from_contract_spec(
        cls,
        size: ProblemSize,
        contract: ForwardProblemContract,
        kernel_spec: ForwardKernelSpec,
        *,
        activation_rows: int | None = None,
    ) -> "DerivedForwardState":
        # Local import: .mmq_fwd_physical imports this spec module at module scope.
        from .mmq_fwd_physical import derive_forward_physical_plan

        semantics = QuantForwardSemantics.for_quant_type(contract.quant_type)
        payload_bytes = max(
            plane.byte_offset + plane.byte_count for plane in semantics.payload_planes
        )
        require(
            payload_bytes == contract.packed_weight_block_bytes,
            "failed requirement: payload_bytes == contract.packed_weight_block_bytes",
        )
        mechanism = forward_mechanism_contract(kernel_spec.global_memory.weight_staging)
        mechanism.validate(contract)

        physical_plan = derive_forward_physical_plan(kernel_spec)
        resources = physical_plan.resources
        resources.admit(GFX1151_RESOURCE_CAPACITY)
        geometry = kernel_spec.geometry
        macro_tile_m, macro_tile_n = kernel_spec.macro_tile
        num_threads = (
            geometry.work_group[0] * geometry.work_group[1] * geometry.work_group[2]
        )
        waves_per_workgroup = num_threads // contract.wavefront_size
        _, _, tile_k, _ = geometry.matrix_instruction
        mi_wave_group = kernel_spec.ownership.mi_wave_group
        mi_wave_tile = kernel_spec.ownership.mi_wave_tile
        for value, divisor in (
            (size.m, macro_tile_m),
            (size.n, macro_tile_n),
            (size.k, mechanism.reduction_values),
        ):
            require(value > 0, "failed requirement: value > 0")
            require(divisor > 0, "failed requirement: divisor > 0")
            require(value % divisor == 0, "failed requirement: value % divisor == 0")
        if (
            mechanism.physical_plan == "SignedInt8WaveNTiledLds"
            and geometry.depth_u == 64
        ):
            require(size.k % 256 == 0, "failed requirement: size.k % 256 == 0")
        if mechanism.lowering == "StructuredQ6":
            require(size.k == 2048, "failed requirement: size.k == 2048")
            require(
                size.m * size.n <= 0x7FFFFFFF,
                "failed requirement: size.m * size.n <= 0x7FFFFFFF",
            )
        blocks_per_weight_row = size.k // contract.block_values
        activation_blocks_per_row = size.k // Q8_1_D4_BLOCK_VALUES
        packed_weight_row_bytes = (
            blocks_per_weight_row * contract.packed_weight_block_bytes
        )
        activation_plane_stride = (
            size.m if activation_rows is None else activation_rows
        ) * contract.activation_block_bytes
        if mechanism.lowering != "StructuredQ6":
            require(
                size.n * packed_weight_row_bytes <= 0xFFFFFFFF,
                "failed requirement: size.n * packed_weight_row_bytes <= 0xFFFFFFFF",
            )
            require(
                activation_blocks_per_row * activation_plane_stride <= 0xFFFFFFFF,
                "failed requirement: activation_blocks_per_row * activation_plane_stride <= 0xFFFFFFFF",
            )
            require(
                size.m * size.n * 2 <= 0xFFFFFFFF,
                "failed requirement: size.m * size.n * 2 <= 0xFFFFFFFF",
            )
        return cls(
            problem_size=size,
            contract=contract,
            semantics=semantics,
            kernel_spec=kernel_spec,
            physical_plan=physical_plan,
            num_threads=num_threads,
            waves_per_workgroup=waves_per_workgroup,
            mi_wave_group=mi_wave_group,
            mi_wave_tile=mi_wave_tile,
            accumulator_count=8 * mi_wave_tile[0] * mi_wave_tile[1],
            k_phases_per_iteration=geometry.depth_u // tile_k,
            resources=resources,
            blocks_per_weight_row=blocks_per_weight_row,
            activation_blocks_per_row=activation_blocks_per_row,
            packed_weight_row_bytes=packed_weight_row_bytes,
            activation_plane_stride_bytes=activation_plane_stride,
            activation_weight_block_stride_bytes=2 * activation_plane_stride,
            grid=(size.n // macro_tile_n, size.m // macro_tile_m, 1),
        )

    @property
    def expected_activation_shape(self) -> tuple[int, int, int]:
        return (
            self.activation_blocks_per_row,
            self.problem_size.m,
            self.contract.activation_block_bytes,
        )

    @property
    def expected_output_shape(self) -> tuple[int, int]:
        return (self.problem_size.m, self.problem_size.n)
