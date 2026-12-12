"""Typed problem and solution state for MMQ backward assembly lowering."""

from dataclasses import dataclass
from enum import Enum

from tools.quant_formats import GGTENSILE_GROUPED_FORMATS, QuantFormat
from tools.work_group_mapping import work_group_mapping_shift

from .model import ProblemSize
from .schema import (
    SchemaError,
    boolean,
    enum_value,
    integer,
    integer_tuple,
    require,
    strict_mapping,
    strict_mapping_optional,
    string,
)
from .tuning_policy import LdsBuffering


class BackwardPairing(str, Enum):
    Partial = "Partial"
    Full = "Full"


class BackwardExtraction(str, Enum):
    Packed = "Packed"
    PackedVopd = "PackedVopd"
    Scalar = "Scalar"


@dataclass(frozen=True)
class BackwardIterationPolicy:
    prefetch_activation: bool
    interleave_wmma_waits: bool

    @property
    def uses_prefetch_activation_waits(self) -> bool:
        return self.prefetch_activation and not self.interleave_wmma_waits

    def supports_global_read_prefetch(self, count: int) -> bool:
        return count == 1 or (count == 2 and self.prefetch_activation)

    def supports_local_read_prefetch(self, count: int) -> bool:
        return count == 1 or (count == 2 and self.interleave_wmma_waits)


class BackwardBitfieldShiftPlacement(str, Enum):
    Inline = "Inline"
    Hoisted = "Hoisted"


class BackwardMetadataLoad(str, Enum):
    Scalar = "Scalar"
    Vector = "Vector"


class PackedLoadGrouping(str, Enum):
    PerLane = "PerLane"
    LanePair = "LanePair"

    @property
    def lane_share(self) -> int:
        return 1 if self is PackedLoadGrouping.PerLane else 2


class BackwardStorePriority(str, Enum):
    Normal = "Normal"
    Raised = "Raised"


class BackwardPackedRowAddress(str, Enum):
    Block32 = "Block32"
    SuperBlock256 = "SuperBlock256"


@dataclass(frozen=True)
class BackwardDecoderCapability:
    payload_register_count: int
    packed_loads_per_row: int
    scalar_packed_loads_per_row: int | None
    vector_metadata_packed_loads_per_row: int | None
    packed_pairing_temporary_count: int | None
    packed_vopd_temporary_base: int | None
    row_address: BackwardPackedRowAddress

    def packed_load_count(self, decode, rows: int) -> int:
        per_row = self.packed_loads_per_row
        if (
            self.row_address is BackwardPackedRowAddress.Block32
            and self.scalar_packed_loads_per_row is not None
            and decode.extraction is BackwardExtraction.Scalar
        ):
            per_row = self.scalar_packed_loads_per_row
        elif (
            self.vector_metadata_packed_loads_per_row is not None
            and decode.uses_vector_metadata_load
        ):
            per_row = self.vector_metadata_packed_loads_per_row
        return per_row * rows

    def temporary_register_count(self, decode, rows: int) -> int:
        candidates = [7, 3 + 2 * rows]
        if (
            self.packed_pairing_temporary_count is not None
            and decode.extraction is BackwardExtraction.Packed
        ):
            candidates.append(self.packed_pairing_temporary_count)
        if (
            self.packed_vopd_temporary_base is not None
            and decode.extraction is BackwardExtraction.PackedVopd
        ):
            candidates.append(self.packed_vopd_temporary_base + 2 * rows)
        return max(candidates)


@dataclass(frozen=True)
class BackwardAddressCapability:
    extended_quant_address_register_count: int

    def uses_extended_a(self, iteration: BackwardIterationPolicy, m_tiles: int) -> bool:
        return iteration.prefetch_activation and m_tiles > 2

    def register_count(self, iteration: BackwardIterationPolicy, m_tiles: int) -> int:
        if not self.uses_extended_a(iteration, m_tiles):
            return 8
        return 6 + m_tiles + self.extended_quant_address_register_count


@dataclass(frozen=True)
class BackwardQuantRegisterShape:
    dm_registers_per_row: int
    scale_registers_per_row: int
    scale_alias_offset: int | None
    vector_metadata_shape: "BackwardQuantRegisterShape | None" = None

    def for_decode(self, decode):
        if decode.uses_vector_metadata_load and self.vector_metadata_shape is not None:
            return self.vector_metadata_shape
        return self


@dataclass(frozen=True)
class BackwardMechanismContract:
    packed_load_grouping_values: frozenset[PackedLoadGrouping]
    pipeline_n_values: frozenset[int]
    pipeline_depth_values: frozenset[int]
    next_packed_depth_values: frozenset[int]
    decoder: BackwardDecoderCapability
    address: BackwardAddressCapability
    quant_register_shape: BackwardQuantRegisterShape

    def supports_pipeline_n(self, macro_tile1: int) -> bool:
        # `pipeline_n_values` are widths of the written dimension in elements,
        # i.e. `in_features` elements for the backward families.
        return macro_tile1 in self.pipeline_n_values

    def supports_pipeline_depth(self, depth: int) -> bool:
        return depth in self.pipeline_depth_values

    def supports_next_packed_depth(self, depth: int) -> bool:
        return depth in self.next_packed_depth_values

    @property
    def extended_quant_address_state(self) -> bool:
        return self.address.extended_quant_address_register_count > 0


def backward_mechanism_contract(quant_type: str) -> BackwardMechanismContract:
    require(
        quant_type in GGTENSILE_GROUPED_FORMATS,
        "failed requirement: quant_type in GGTENSILE_GROUPED_FORMATS",
    )
    return BackwardMechanismContract(
        packed_load_grouping_values=(
            frozenset({PackedLoadGrouping.PerLane, PackedLoadGrouping.LanePair})
            if quant_type in ("Q4_K", "Q5_K", "Q6_K")
            else frozenset({PackedLoadGrouping.PerLane})
        ),
        pipeline_n_values=frozenset({32, 64, 128}),
        pipeline_depth_values=frozenset({32, 64}),
        next_packed_depth_values=frozenset({32, 64}),
        decoder=BackwardDecoderCapability(
            payload_register_count=(
                4 if quant_type in ("Q2_K", "Q4_K", "Q8_0", "IQ2_S", "IQ2_XXS") else 8
            ),
            packed_loads_per_row=(
                3
                if quant_type == "Q2_K"
                else 5
                if quant_type in ("Q3_K", "Q4_K")
                else 4
                if quant_type == "Q6_K"
                else 2
                if quant_type == "Q8_0"
                else 5
                if quant_type == "IQ2_S"
                else 2
                if quant_type == "IQ2_XXS"
                else 6
            ),
            scalar_packed_loads_per_row=5 if quant_type == "Q8_0" else None,
            vector_metadata_packed_loads_per_row=3 if quant_type == "Q5_K" else None,
            packed_pairing_temporary_count=11 if quant_type == "Q3_K" else None,
            packed_vopd_temporary_base=(
                7 if quant_type == "Q6_K" else 5 if quant_type == "Q8_0" else None
            ),
            row_address=(
                BackwardPackedRowAddress.Block32
                if quant_type == "Q8_0"
                else BackwardPackedRowAddress.SuperBlock256
            ),
        ),
        address=BackwardAddressCapability(
            extended_quant_address_register_count=(
                2 if quant_type in ("Q3_K", "Q6_K") else 0
            )
        ),
        quant_register_shape=(
            BackwardQuantRegisterShape(1, 2, None)
            if quant_type == "Q2_K"
            else BackwardQuantRegisterShape(1, 2, None)
            if quant_type == "Q3_K"
            else BackwardQuantRegisterShape(1, 3, None)
            if quant_type == "Q4_K"
            else BackwardQuantRegisterShape(
                1,
                3,
                None,
                vector_metadata_shape=BackwardQuantRegisterShape(4, 0, 1),
            )
            if quant_type == "Q5_K"
            else BackwardQuantRegisterShape(1, 1, None)
            if quant_type == "Q6_K"
            else BackwardQuantRegisterShape(1, 4, None)
            if quant_type == "IQ2_S"
            else BackwardQuantRegisterShape(1, 2, None)
            if quant_type == "IQ2_XXS"
            else BackwardQuantRegisterShape(1, 0, 0)
        ),
    )


@dataclass(frozen=True)
class BackwardProblemContract:
    problem_size: ProblemSize
    quant_type: str
    quant_format: QuantFormat
    mechanism: BackwardMechanismContract
    kernel_language: str = "Assembly"
    isa: tuple[int, int, int] = (11, 5, 1)
    wavefront_size: int = 32
    code_object_version: int = 5

    @classmethod
    def for_problem_spec(
        cls, problem_size: ProblemSize, quant_type: str
    ) -> "BackwardProblemContract":
        return cls(
            problem_size=problem_size,
            quant_type=quant_type,
            quant_format=GGTENSILE_GROUPED_FORMATS[quant_type],
            mechanism=backward_mechanism_contract(quant_type),
        )


@dataclass(frozen=True)
class BackwardGeometrySpec:
    """Workgroup and tile geometry of one backward kernel.

    `macro_tile0` spans the rows and `macro_tile1` the written dimension, which
    is `in_features` for every backward family. `matrix_instruction[5]` and
    `matrix_instruction[6]` are the per-wave tile counts along those two
    dimensions, `m_tiles` and `n_tiles` in the code. `n_tiles` follows the
    instruction shorthand, not the problem's `N` (`out_features`).
    """

    isa: tuple[int, int, int]
    wavefront_size: int
    work_group: tuple[int, int, int]
    matrix_instruction: tuple[int, ...]
    macro_tile0: int
    macro_tile1: int
    depth_u: int
    work_group_mapping: int

    @property
    def num_threads(self) -> int:
        return self.work_group[0] * self.work_group[1] * self.work_group[2]

    def validate(self, contract: BackwardProblemContract) -> None:
        require(
            self.isa == contract.isa, "failed requirement: self.isa == contract.isa"
        )
        require(
            self.wavefront_size == contract.wavefront_size,
            "failed requirement: self.wavefront_size == contract.wavefront_size",
        )
        require(
            len(self.work_group) == 3, "failed requirement: len(self.work_group) == 3"
        )
        require(
            min(self.work_group) > 0, "failed requirement: min(self.work_group) > 0"
        )
        require(
            self.work_group[0] == self.wavefront_size,
            "failed requirement: self.work_group[0] == self.wavefront_size",
        )
        require(self.work_group[2] == 1, "failed requirement: self.work_group[2] == 1")
        require(
            len(self.matrix_instruction) == 9,
            "failed requirement: len(self.matrix_instruction) == 9",
        )
        require(
            self.matrix_instruction[:5] == (16, 16, 16, 1, 1),
            "failed requirement: self.matrix_instruction[:5] == (16, 16, 16, 1, 1)",
        )
        m_tiles, n_tiles, wave_count, k_groups = self.matrix_instruction[5:]
        require(m_tiles > 0, "failed requirement: m_tiles > 0")
        require(
            n_tiles >= 2 and not (n_tiles & (n_tiles - 1)),
            "failed requirement: n_tiles >= 2 and not (n_tiles & (n_tiles - 1))",
        )
        require(n_tiles % 2 == 0, "failed requirement: n_tiles % 2 == 0")
        require(
            min(wave_count, k_groups) > 0,
            "failed requirement: min(wave_count, k_groups) > 0",
        )
        require(
            self.num_threads == self.wavefront_size * wave_count,
            "failed requirement: self.num_threads == self.wavefront_size * wave_count",
        )
        require(
            self.work_group[1] == wave_count,
            "failed requirement: self.work_group[1] == wave_count",
        )
        require(k_groups == 1, "failed requirement: k_groups == 1")
        require(
            self.macro_tile0 == 16 * m_tiles * wave_count,
            "failed requirement: self.macro_tile0 == 16 * m_tiles * wave_count",
        )
        require(
            self.macro_tile1 == 16 * n_tiles,
            "failed requirement: self.macro_tile1 == 16 * n_tiles",
        )
        require(
            self.depth_u > 0 and self.depth_u % 32 == 0,
            "failed requirement: self.depth_u > 0 and self.depth_u % 32 == 0",
        )
        work_group_mapping_shift(self.work_group_mapping)


@dataclass(frozen=True)
class BackwardMemorySpec:
    lds_pad_b: int
    lds_swizzle_chunk_b: int

    def validate(self) -> None:
        require(
            self.lds_pad_b >= 0 and self.lds_pad_b % 8 == 0,
            "failed requirement: self.lds_pad_b >= 0 and self.lds_pad_b % 8 == 0",
        )
        require(
            self.lds_swizzle_chunk_b in (0, 4, 8, 16),
            "failed requirement: self.lds_swizzle_chunk_b in (0, 4, 8, 16)",
        )
        require(
            not (self.lds_pad_b and self.lds_swizzle_chunk_b),
            "failed requirement: not (self.lds_pad_b and self.lds_swizzle_chunk_b)",
        )


@dataclass(frozen=True)
class BackwardPipelineSpec:
    global_read_prefetch: int
    local_read_prefetch: int
    lds_buffering: LdsBuffering
    iteration: BackwardIterationPolicy
    prefetch_next_packed_weight: bool
    packed_load_grouping: PackedLoadGrouping

    @property
    def decoded_b_pipeline(self) -> bool:
        return self.lds_buffering is LdsBuffering.Double

    @property
    def prefetches_next_packed_tile(self) -> bool:
        return self.prefetch_next_packed_weight

    @property
    def uses_prefetched_local_read(self) -> bool:
        return self.local_read_prefetch == 2

    @property
    def uses_two_global_reads(self) -> bool:
        return self.global_read_prefetch == 2

    def validate(
        self,
        mechanism: BackwardMechanismContract,
        geometry: BackwardGeometrySpec,
    ) -> None:
        require(
            self.global_read_prefetch in (1, 2),
            "failed requirement: self.global_read_prefetch in (1, 2)",
        )
        require(
            self.local_read_prefetch in (1, 2),
            "failed requirement: self.local_read_prefetch in (1, 2)",
        )
        require(
            self.iteration.supports_global_read_prefetch(self.global_read_prefetch),
            "failed requirement: self.iteration.supports_global_read_prefetch(self.global_read_prefetch)",
        )
        require(
            self.iteration.supports_local_read_prefetch(self.local_read_prefetch),
            "failed requirement: self.iteration.supports_local_read_prefetch(self.local_read_prefetch)",
        )
        require(
            self.packed_load_grouping in mechanism.packed_load_grouping_values,
            "failed requirement: self.packed_load_grouping in mechanism.packed_load_grouping_values",
        )
        if self.packed_load_grouping is PackedLoadGrouping.LanePair:
            require(
                geometry.matrix_instruction[6] >= 4,
                "failed requirement: geometry.matrix_instruction[6] >= 4",
            )
        if self.lds_buffering is LdsBuffering.Double:
            require(
                geometry.num_threads >= 128,
                "failed requirement: geometry.num_threads >= 128",
            )
            require(
                self.iteration.prefetch_activation,
                "failed requirement: self.iteration.prefetch_activation",
            )
            require(
                self.global_read_prefetch == 2,
                "failed requirement: self.global_read_prefetch == 2",
            )
            require(
                self.local_read_prefetch == 1,
                "failed requirement: self.local_read_prefetch == 1",
            )
            require(
                mechanism.supports_pipeline_n(geometry.macro_tile1),
                "failed requirement: mechanism.supports_pipeline_n(geometry.macro_tile1)",
            )
            require(
                mechanism.supports_pipeline_depth(geometry.depth_u),
                "failed requirement: mechanism.supports_pipeline_depth(geometry.depth_u)",
            )
        if self.prefetch_next_packed_weight:
            require(
                mechanism.supports_next_packed_depth(geometry.depth_u),
                "failed requirement: mechanism.supports_next_packed_depth(geometry.depth_u)",
            )


@dataclass(frozen=True)
class BackwardDecodeSpec:
    decoder_width: int
    dependency_width: int = 1
    extraction: BackwardExtraction | None = None
    pairing: BackwardPairing | None = None
    bitfield_shift_placement: BackwardBitfieldShiftPlacement | None = None
    metadata_load: BackwardMetadataLoad | None = None

    @property
    def hoists_bitfield_shift(self) -> bool:
        return self.bitfield_shift_placement is BackwardBitfieldShiftPlacement.Hoisted

    @property
    def uses_vector_metadata_load(self) -> bool:
        return self.metadata_load is BackwardMetadataLoad.Vector

    def validate(
        self,
        quant_type: str,
        geometry: BackwardGeometrySpec,
    ) -> None:
        require(
            self.decoder_width == 16, "failed requirement: self.decoder_width == 16"
        )
        require(
            self.dependency_width > 0, "failed requirement: self.dependency_width > 0"
        )
        inactive = (
            self.extraction,
            self.pairing,
            self.bitfield_shift_placement,
            self.metadata_load,
        )
        if quant_type in {"Q2_K", "Q4_K"}:
            if quant_type == "Q4_K":
                require(
                    geometry.macro_tile1 <= 128,
                    "failed requirement: geometry.macro_tile1 <= 128",
                )
            require(
                self.dependency_width in (1, 4),
                "failed requirement: self.dependency_width in (1, 4)",
            )
            require(
                not any(value is not None for value in inactive[0:]),
                "failed requirement: not any(value is not None for value in inactive[0:])",
            )
            return
        require(
            self.dependency_width == 1, "failed requirement: self.dependency_width == 1"
        )
        if quant_type == "Q3_K":
            require(
                self.extraction
                in {
                    BackwardExtraction.Packed,
                    BackwardExtraction.Scalar,
                },
                "failed requirement: self.extraction in { BackwardExtraction.Packed, BackwardExtraction.Scalar, }",
            )
            if self.extraction is BackwardExtraction.Packed:
                require(
                    self.pairing
                    in {
                        BackwardPairing.Partial,
                        BackwardPairing.Full,
                    },
                    "failed requirement: self.pairing in { BackwardPairing.Partial, BackwardPairing.Full, }",
                )
            else:
                if self.pairing is not None:
                    raise ValueError("failed requirement: self.pairing is None")
            if self.bitfield_shift_placement is not None:
                raise ValueError(
                    "failed requirement: self.bitfield_shift_placement is None"
                )
            if self.metadata_load is not None:
                raise ValueError("failed requirement: self.metadata_load is None")
            if self.pairing is BackwardPairing.Full:
                rows = (
                    geometry.depth_u
                    * geometry.macro_tile1
                    // (min(geometry.num_threads, 128) * self.decoder_width)
                )
                require(rows <= 2, "failed requirement: rows <= 2")
            return
        if quant_type == "Q5_K":
            require(
                geometry.macro_tile1 <= 128,
                "failed requirement: geometry.macro_tile1 <= 128",
            )
            require(
                self.extraction
                in {
                    BackwardExtraction.Packed,
                    BackwardExtraction.Scalar,
                },
                "failed requirement: self.extraction in { BackwardExtraction.Packed, BackwardExtraction.Scalar, }",
            )
            if self.pairing is not None:
                raise ValueError("failed requirement: self.pairing is None")
            if self.bitfield_shift_placement is None:
                raise ValueError(
                    "failed requirement: self.bitfield_shift_placement is not None"
                )
            if self.metadata_load is None:
                raise ValueError("failed requirement: self.metadata_load is not None")
            return
        if quant_type in {"Q6_K", "Q8_0"}:
            if self.extraction is None:
                raise ValueError("failed requirement: self.extraction is not None")
            if self.pairing is not None:
                raise ValueError("failed requirement: self.pairing is None")
            if self.bitfield_shift_placement is not None:
                raise ValueError(
                    "failed requirement: self.bitfield_shift_placement is None"
                )
            if self.metadata_load is not None:
                raise ValueError("failed requirement: self.metadata_load is None")
            return
        require(
            not any(value is not None for value in inactive),
            "failed requirement: not any(value is not None for value in inactive)",
        )


@dataclass(frozen=True)
class BackwardStoreSpec:
    priority: BackwardStorePriority

    @property
    def raises_priority(self) -> bool:
        return self.priority is BackwardStorePriority.Raised


@dataclass(frozen=True)
class BackwardKernelSpec:
    geometry: BackwardGeometrySpec
    memory: BackwardMemorySpec
    pipeline: BackwardPipelineSpec
    decode: BackwardDecodeSpec
    store: BackwardStoreSpec

    @property
    def mi_wave_tile(self) -> tuple[int, int]:
        """Per-wave tile counts along the rows and the written dimension."""
        return (
            self.geometry.matrix_instruction[5],
            self.geometry.matrix_instruction[6],
        )

    def to_mapping(self, quant_type: str) -> dict[str, object]:
        memory = self.memory
        if memory.lds_pad_b > 0 and memory.lds_swizzle_chunk_b == 0:
            lds_layout: dict[str, object] = {
                "Kind": "Padded",
                "LdsPadB": memory.lds_pad_b,
            }
        elif memory.lds_pad_b == 0 and memory.lds_swizzle_chunk_b > 0:
            lds_layout = {
                "Kind": "Swizzled",
                "LdsSwizzleChunkB": memory.lds_swizzle_chunk_b,
            }
        elif memory.lds_pad_b == 0 and memory.lds_swizzle_chunk_b == 0:
            lds_layout = {"Kind": "Linear"}
        else:
            raise ValueError("unsupported backward LDS layout combination")
        mapping: dict[str, object] = {
            "Geometry": {
                "WorkGroup": list(self.geometry.work_group),
                "MIWaveTile": list(self.mi_wave_tile),
                "DepthU": self.geometry.depth_u,
                "WorkGroupMapping": self.geometry.work_group_mapping,
            },
            "Memory": {"LdsLayout": lds_layout},
            "Pipeline": {
                "PrefetchGlobalRead": self.pipeline.global_read_prefetch,
                "PrefetchLocalRead": self.pipeline.local_read_prefetch,
                "LdsBuffering": self.pipeline.lds_buffering.value,
                "PrefetchActivation": self.pipeline.iteration.prefetch_activation,
                "InterleaveWmmaWaits": (self.pipeline.iteration.interleave_wmma_waits),
                "PrefetchNextPackedWeight": (self.pipeline.prefetch_next_packed_weight),
                "PackedLoadGrouping": self.pipeline.packed_load_grouping.value,
            },
            "Store": {"Priority": self.store.priority.value},
        }
        if quant_type in {"Q2_K", "Q4_K"}:
            if self.decode.dependency_width != 1:
                mapping["Decode"] = {
                    "DecodeDependencyWidth": self.decode.dependency_width
                }
        elif quant_type == "Q3_K":
            extraction = self.decode.extraction
            pairing = self.decode.pairing
            if extraction is BackwardExtraction.Packed:
                if pairing is None:
                    raise ValueError("failed requirement: pairing is not None")
                mapping["Decode"] = {
                    "PayloadExtraction": extraction.value,
                    "Pairing": pairing.value,
                }
            elif extraction is BackwardExtraction.Scalar:
                if pairing is not None:
                    raise ValueError("failed requirement: pairing is None")
                mapping["Decode"] = {"PayloadExtraction": extraction.value}
            else:
                raise ValueError(f"unsupported Q3_K extraction {extraction!r}")
        elif quant_type == "Q5_K":
            if self.decode.extraction is None:
                raise ValueError(
                    "failed requirement: self.decode.extraction is not None"
                )
            if self.decode.bitfield_shift_placement is None:
                raise ValueError(
                    "failed requirement: self.decode.bitfield_shift_placement is not None"
                )
            if self.decode.metadata_load is None:
                raise ValueError(
                    "failed requirement: self.decode.metadata_load is not None"
                )
            mapping["Decode"] = {
                "PayloadExtraction": self.decode.extraction.value,
                "BitfieldShiftPlacement": self.decode.bitfield_shift_placement.value,
                "MetadataLoad": self.decode.metadata_load.value,
            }
        elif quant_type in {"Q6_K", "Q8_0"}:
            if self.decode.extraction is None:
                raise ValueError(
                    "failed requirement: self.decode.extraction is not None"
                )
            mapping["Decode"] = {"PayloadExtraction": self.decode.extraction.value}
        elif quant_type in {"IQ2_S", "IQ2_XXS"}:
            pass
        else:
            raise ValueError(f"unsupported backward quant type {quant_type!r}")
        return mapping

    @classmethod
    def from_mapping(cls, value: object, quant_type: str):
        decode_required = quant_type not in (
            "Q2_K",
            "Q4_K",
            "IQ2_S",
            "IQ2_XXS",
        )
        decode_optional = quant_type in ("Q2_K", "Q4_K")
        item = strict_mapping_optional(
            value,
            name="BackwardKernelSpec",
            required=frozenset(
                {"Geometry", "Memory", "Pipeline", "Store"}
                | ({"Decode"} if decode_required else set())
            ),
            optional=frozenset({"Decode"}) if decode_optional else frozenset(),
        )
        geometry = strict_mapping(
            item["Geometry"],
            name="BackwardKernelSpec.Geometry",
            keys=frozenset({"WorkGroup", "MIWaveTile", "DepthU", "WorkGroupMapping"}),
        )
        work_group = integer_tuple(geometry, "WorkGroup", 3)
        mi_wave_tile = integer_tuple(geometry, "MIWaveTile", 2)
        if min(*work_group, *mi_wave_tile) <= 0:
            raise SchemaError("backward workgroup and wave tile must be positive")
        thread_count = work_group[0] * work_group[1] * work_group[2]
        if thread_count % 32:
            raise SchemaError("backward workgroup must contain whole wave32 waves")
        wave_count = thread_count // 32
        matrix_instruction = (
            16,
            16,
            16,
            1,
            1,
            mi_wave_tile[0],
            mi_wave_tile[1],
            wave_count,
            1,
        )
        memory_item = strict_mapping(
            item["Memory"],
            name="BackwardKernelSpec.Memory",
            keys=frozenset({"LdsLayout"}),
        )
        lds_layout_value = memory_item["LdsLayout"]
        if not isinstance(lds_layout_value, dict):
            raise SchemaError("BackwardKernelSpec.Memory.LdsLayout must be a mapping")
        kind = string(lds_layout_value.get("Kind"), "LdsLayout.Kind")
        if kind == "Padded":
            layout_item = strict_mapping(
                lds_layout_value,
                name="BackwardKernelSpec.Memory.LdsLayout",
                keys=frozenset({"Kind", "LdsPadB"}),
            )
            lds_pad_b = integer(layout_item, "LdsPadB")
            lds_swizzle_chunk_b = 0
        elif kind == "Swizzled":
            layout_item = strict_mapping(
                lds_layout_value,
                name="BackwardKernelSpec.Memory.LdsLayout",
                keys=frozenset({"Kind", "LdsSwizzleChunkB"}),
            )
            lds_pad_b = 0
            lds_swizzle_chunk_b = integer(layout_item, "LdsSwizzleChunkB")
        elif kind == "Linear":
            strict_mapping(
                lds_layout_value,
                name="BackwardKernelSpec.Memory.LdsLayout",
                keys=frozenset({"Kind"}),
            )
            lds_pad_b = 0
            lds_swizzle_chunk_b = 0
        else:
            raise SchemaError(f"invalid backward LDS layout kind {kind!r}")
        pipeline_item = strict_mapping(
            item["Pipeline"],
            name="BackwardKernelSpec.Pipeline",
            keys=frozenset(
                {
                    "PrefetchGlobalRead",
                    "PrefetchLocalRead",
                    "LdsBuffering",
                    "PrefetchActivation",
                    "InterleaveWmmaWaits",
                    "PrefetchNextPackedWeight",
                    "PackedLoadGrouping",
                }
            ),
        )
        pipeline = BackwardPipelineSpec(
            global_read_prefetch=integer(pipeline_item, "PrefetchGlobalRead"),
            local_read_prefetch=integer(pipeline_item, "PrefetchLocalRead"),
            lds_buffering=enum_value(
                pipeline_item["LdsBuffering"],
                "Pipeline.LdsBuffering",
                LdsBuffering,
            ),
            iteration=BackwardIterationPolicy(
                prefetch_activation=boolean(pipeline_item, "PrefetchActivation"),
                interleave_wmma_waits=boolean(pipeline_item, "InterleaveWmmaWaits"),
            ),
            prefetch_next_packed_weight=boolean(
                pipeline_item, "PrefetchNextPackedWeight"
            ),
            packed_load_grouping=enum_value(
                pipeline_item["PackedLoadGrouping"],
                "Pipeline.PackedLoadGrouping",
                PackedLoadGrouping,
            ),
        )
        decode = BackwardDecodeSpec(decoder_width=16)
        if quant_type in {"Q2_K", "Q4_K"} and "Decode" in item:
            decode_item = strict_mapping(
                item["Decode"],
                name="BackwardKernelSpec.Decode",
                keys=frozenset({"DecodeDependencyWidth"}),
            )
            dependency_width = integer(decode_item, "DecodeDependencyWidth")
            if dependency_width != 4:
                raise SchemaError("decode dependency width must be 4 when specified")
            decode = BackwardDecodeSpec(16, dependency_width=dependency_width)
        elif decode_required:
            if quant_type == "Q3_K":
                decode_item = strict_mapping_optional(
                    item["Decode"],
                    name="BackwardKernelSpec.Decode",
                    required=frozenset({"PayloadExtraction"}),
                    optional=frozenset({"Pairing"}),
                )
                extraction = enum_value(
                    decode_item["PayloadExtraction"],
                    "Decode.PayloadExtraction",
                    BackwardExtraction,
                )
                if extraction is BackwardExtraction.Packed:
                    if "Pairing" not in decode_item:
                        raise SchemaError("packed Q3 extraction requires Pairing")
                    pairing = enum_value(
                        decode_item["Pairing"],
                        "Decode.Pairing",
                        BackwardPairing,
                    )
                elif extraction is BackwardExtraction.Scalar:
                    if "Pairing" in decode_item:
                        raise SchemaError(
                            "scalar Q3 extraction does not accept Pairing"
                        )
                    pairing = None
                else:
                    raise SchemaError("Q3 decode requires Packed or Scalar extraction")
                decode = BackwardDecodeSpec(
                    16,
                    extraction=extraction,
                    pairing=pairing,
                )
            elif quant_type == "Q5_K":
                decode_item = strict_mapping(
                    item["Decode"],
                    name="BackwardKernelSpec.Decode",
                    keys=frozenset(
                        {
                            "PayloadExtraction",
                            "BitfieldShiftPlacement",
                            "MetadataLoad",
                        }
                    ),
                )
                decode = BackwardDecodeSpec(
                    16,
                    extraction=enum_value(
                        decode_item["PayloadExtraction"],
                        "Decode.PayloadExtraction",
                        BackwardExtraction,
                    ),
                    bitfield_shift_placement=enum_value(
                        decode_item["BitfieldShiftPlacement"],
                        "Decode.BitfieldShiftPlacement",
                        BackwardBitfieldShiftPlacement,
                    ),
                    metadata_load=enum_value(
                        decode_item["MetadataLoad"],
                        "Decode.MetadataLoad",
                        BackwardMetadataLoad,
                    ),
                )
            elif quant_type in {"Q6_K", "Q8_0"}:
                decode_item = strict_mapping(
                    item["Decode"],
                    name="BackwardKernelSpec.Decode",
                    keys=frozenset({"PayloadExtraction"}),
                )
                decode = BackwardDecodeSpec(
                    16,
                    extraction=enum_value(
                        decode_item["PayloadExtraction"],
                        "Decode.PayloadExtraction",
                        BackwardExtraction,
                    ),
                )
            else:
                raise SchemaError(f"unsupported backward quant type {quant_type!r}")
        store_item = strict_mapping(
            item["Store"],
            name="BackwardKernelSpec.Store",
            keys=frozenset({"Priority"}),
        )
        return cls(
            geometry=BackwardGeometrySpec(
                isa=(11, 5, 1),
                wavefront_size=32,
                work_group=work_group,
                matrix_instruction=matrix_instruction,
                macro_tile0=16 * wave_count * mi_wave_tile[0],
                macro_tile1=16 * mi_wave_tile[1],
                depth_u=integer(geometry, "DepthU"),
                work_group_mapping=integer(geometry, "WorkGroupMapping"),
            ),
            memory=BackwardMemorySpec(lds_pad_b, lds_swizzle_chunk_b),
            pipeline=pipeline,
            decode=decode,
            store=BackwardStoreSpec(
                priority=enum_value(
                    store_item["Priority"], "Store.Priority", BackwardStorePriority
                )
            ),
        )

    def validate(self, contract: BackwardProblemContract) -> None:
        self.geometry.validate(contract)
        self.memory.validate()
        self.pipeline.validate(contract.mechanism, self.geometry)
        self.decode.validate(contract.quant_type, self.geometry)


@dataclass(frozen=True)
class DerivedBackwardState:
    contract: BackwardProblemContract
    spec: BackwardKernelSpec

    @classmethod
    def from_problem_spec(
        cls,
        problem_size: ProblemSize,
        quant_type: str,
        spec: BackwardKernelSpec,
    ) -> "DerivedBackwardState":
        return cls.from_contract_spec(
            BackwardProblemContract.for_problem_spec(problem_size, quant_type), spec
        )

    @classmethod
    def from_contract_spec(
        cls, contract: BackwardProblemContract, spec: BackwardKernelSpec
    ):
        return cls(contract=contract, spec=spec)
