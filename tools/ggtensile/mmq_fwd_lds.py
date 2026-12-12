"""Formula-derived LDS plane layouts for MMQ forward lowerings."""

from dataclasses import dataclass
from typing import ClassVar

from tools.quant_formats import Q8_1_F32_D4_BLOCK_BYTES

from .schema import require
from .tuning_policy import LdsLayout


@dataclass(frozen=True)
class F16D2S6ActivationMetadata:
    """Physical metadata for Q2_K's two-scale, six-sum workspace."""

    block_bytes: int

    GROUP_COUNT: ClassVar[int] = 8
    PAYLOAD_BASE: ClassVar[int] = 16
    GROUP_PAYLOAD_BYTES: ClassVar[int] = 16
    PAYLOAD_VECTOR_BYTES: ClassVar[int] = 16

    def __post_init__(self) -> None:
        require(self.block_bytes > 0, "failed requirement: self.block_bytes > 0")

    def payload_offset(self, group: int) -> int:
        require(
            group in range(self.GROUP_COUNT),
            "failed requirement: group in range(self.GROUP_COUNT)",
        )
        return self.PAYLOAD_BASE + self.GROUP_PAYLOAD_BYTES * group

    def scale_offset(self, group: int) -> int:
        require(
            group in range(self.GROUP_COUNT),
            "failed requirement: group in range(self.GROUP_COUNT)",
        )
        return 2 * (group // 4)

    def sum_offset(self, group: int) -> int | None:
        require(
            group in range(self.GROUP_COUNT),
            "failed requirement: group in range(self.GROUP_COUNT)",
        )
        return 4 + 2 * group if group < 6 else None


@dataclass(frozen=True)
class F16D4S4ActivationGroupRole:
    """One 32-value MMA group in the two-plane F16_D4S4 workspace."""

    index: int
    plane: int
    payload_offset: int
    payload_high_offset: int
    scale_sum_offset: int


@dataclass(frozen=True)
class F16D4S4ActivationMetadata:
    """Physical metadata for packed scale/minimum activation operands."""

    block_bytes: int

    GROUP_COUNT: ClassVar[int] = 8
    GROUPS_PER_PLANE: ClassVar[int] = 4
    PAYLOAD_BASE: ClassVar[int] = 16
    PAYLOAD_VECTOR_BYTES: ClassVar[int] = 16
    GROUP_PAYLOAD_BYTES: ClassVar[int] = 32
    GROUP_SCALE_SUM_BYTES: ClassVar[int] = 4

    def __post_init__(self) -> None:
        require(self.block_bytes > 0, "failed requirement: self.block_bytes > 0")

    def group(self, index: int) -> F16D4S4ActivationGroupRole:
        require(
            index in range(self.GROUP_COUNT),
            "failed requirement: index in range(self.GROUP_COUNT)",
        )
        local_group = index % self.GROUPS_PER_PLANE
        payload_offset = self.PAYLOAD_BASE + self.GROUP_PAYLOAD_BYTES * local_group
        return F16D4S4ActivationGroupRole(
            index=index,
            plane=index // self.GROUPS_PER_PLANE,
            payload_offset=payload_offset,
            payload_high_offset=payload_offset + self.PAYLOAD_VECTOR_BYTES,
            scale_sum_offset=self.GROUP_SCALE_SUM_BYTES * local_group,
        )


@dataclass(frozen=True)
class DecodedLdsLayout:
    """Derived shared LDS planes for the retained Q4/Q5 decoded path."""

    activation_metadata: F16D2S6ActivationMetadata | F16D4S4ActivationMetadata
    activation_base: int
    weight_data_base: int
    weight_metadata_base: int
    weight_row_stride: int
    activation_lane_stride: int
    activation_tile_stride: int
    layout: LdsLayout = LdsLayout.Canonical
    pad_a: int = 0
    pad_b: int = 0

    @classmethod
    def for_activation_block_bytes(
        cls,
        activation_block_bytes: int,
        activation_rows: int = 128,
        *,
        layout: LdsLayout = LdsLayout.Canonical,
        pad_a: int = 0,
        pad_b: int = 0,
    ) -> "DecodedLdsLayout":
        require(
            activation_block_bytes > 0, "failed requirement: activation_block_bytes > 0"
        )
        require(
            activation_rows in (64, 128),
            "failed requirement: activation_rows in (64, 128)",
        )
        require(
            layout is LdsLayout.Canonical or pad_a > 0 or pad_b > 0,
            "failed requirement: layout is LdsLayout.Canonical or pad_a > 0 or pad_b > 0",
        )
        if layout is LdsLayout.Canonical:
            require(
                pad_a == 0 and pad_b == 0,
                "failed requirement: pad_a == 0 and pad_b == 0",
            )
        activation_metadata = F16D4S4ActivationMetadata(activation_block_bytes)
        weight_row_stride = 2 * activation_block_bytes + 16 + pad_b
        activation_base = 0
        activation_tile_stride = 16 * activation_block_bytes + pad_a
        weight_data_base = (
            activation_base + (activation_rows // 16) * activation_tile_stride
        )
        return cls(
            activation_metadata=activation_metadata,
            activation_base=activation_base,
            weight_data_base=weight_data_base,
            weight_metadata_base=weight_data_base + 256,
            weight_row_stride=weight_row_stride,
            activation_lane_stride=512,
            activation_tile_stride=activation_tile_stride,
            layout=layout,
            pad_a=pad_a,
            pad_b=pad_b,
        )

    @classmethod
    def for_q2_activation_block_bytes(
        cls,
        activation_block_bytes: int,
        activation_rows: int = 32,
    ) -> "DecodedLdsLayout":
        require(
            activation_block_bytes > 0, "failed requirement: activation_block_bytes > 0"
        )
        require(
            activation_rows in (32, 64, 128),
            "failed requirement: activation_rows in (32, 64, 128)",
        )
        activation_metadata = F16D2S6ActivationMetadata(activation_block_bytes)
        weight_row_stride = 320
        activation_base = 0
        weight_data_base = activation_base + activation_rows * activation_block_bytes
        return cls(
            activation_metadata=activation_metadata,
            activation_base=activation_base,
            weight_data_base=weight_data_base,
            weight_metadata_base=weight_data_base + 256,
            weight_row_stride=weight_row_stride,
            activation_lane_stride=512,
            activation_tile_stride=16 * activation_block_bytes,
        )

    @property
    def metadata_row_stride(self) -> int:
        return self.weight_row_stride

    @property
    def metadata_group_stride(self) -> int:
        return 4 * self.metadata_row_stride

    @property
    def total_bytes(self) -> int:
        return self.weight_data_base + 64 * self.weight_row_stride


@dataclass(frozen=True)
class Q3FullWeightTiledLdsLayout:
    """Formula-derived LDS planes for the full 256-value Q3_K tile."""

    activation_row_padding: int = 0
    weight_row_padding: int = 0

    def __post_init__(self) -> None:
        require(
            self.activation_row_padding >= 0,
            "failed requirement: self.activation_row_padding >= 0",
        )
        require(
            self.weight_row_padding >= 0,
            "failed requirement: self.weight_row_padding >= 0",
        )
        # The current Q3 full-tile ownership has no padding-aware swizzle/map.
        # Keep unqualified padded rows out of code generation until that map is
        # implemented and independently correctness-qualified.
        require(
            self.activation_row_padding == 0,
            "failed requirement: self.activation_row_padding == 0",
        )
        require(
            self.weight_row_padding == 0,
            "failed requirement: self.weight_row_padding == 0",
        )

    @property
    def activation_rows(self) -> int:
        return 128

    @property
    def weight_rows(self) -> int:
        return 64

    @property
    def activation_row_stride(self) -> int:
        return Q8_1_F32_D4_BLOCK_BYTES + self.activation_row_padding

    @property
    def half_payload_bytes(self) -> int:
        return 128

    @property
    def half_payload_stride(self) -> int:
        return 160

    @property
    def weight_scale_offset(self) -> int:
        return 128

    @property
    def weight_scale_bytes(self) -> int:
        return 32

    @property
    def weight_row_stride(self) -> int:
        return 336 + self.weight_row_padding

    @property
    def activation_bytes(self) -> int:
        return self.activation_rows * self.activation_row_stride

    @property
    def weight_base(self) -> int:
        return self.activation_bytes

    @property
    def weight_payload_bytes(self) -> int:
        return 2 * self.half_payload_bytes

    @property
    def weight_scale_total_bytes(self) -> int:
        return 2 * self.weight_scale_bytes

    @property
    def weight_padding_bytes(self) -> int:
        return self.weight_row_stride - 2 * self.half_payload_stride

    @property
    def weight_bytes(self) -> int:
        return self.weight_rows * self.weight_row_stride

    @property
    def total_bytes(self) -> int:
        return self.activation_bytes + self.weight_bytes


@dataclass(frozen=True)
class _SignedInt8TiledLdsLayoutBase:
    """Shared formula-derived LDS plane geometry for signed-int8 tiled paths."""

    activation_rows: int
    activation_row_padding: int = 0
    weight_row_padding: int = 0

    WEIGHT_BASE_ROW_STRIDE: ClassVar[int] = 304
    WEIGHT_SCALE_OFFSET: ClassVar[int] = 256
    ALLOCATION_PADDING_BYTES: ClassVar[int] = 0

    def _validate_padding(self) -> None:
        require(
            self.activation_row_padding >= 0,
            "failed requirement: self.activation_row_padding >= 0",
        )
        require(
            self.weight_row_padding >= 0,
            "failed requirement: self.weight_row_padding >= 0",
        )

    @property
    def weight_rows(self) -> int:
        return 64

    @property
    def activation_row_stride(self) -> int:
        return Q8_1_F32_D4_BLOCK_BYTES + self.activation_row_padding

    @property
    def weight_row_stride(self) -> int:
        return self.WEIGHT_BASE_ROW_STRIDE + self.weight_row_padding

    @property
    def weight_scale_offset(self) -> int:
        return self.WEIGHT_SCALE_OFFSET

    @property
    def activation_bytes(self) -> int:
        return self.activation_rows * self.activation_row_stride

    @property
    def weight_base(self) -> int:
        return self.activation_bytes

    @property
    def weight_bytes(self) -> int:
        return self.weight_rows * self.weight_row_stride

    @property
    def weight_scale_element_stride(self) -> int:
        return 2 * self.weight_row_stride

    @property
    def weight_scale_pair_base_delta(self) -> int | None:
        return None

    @property
    def total_bytes(self) -> int:
        return self.activation_bytes + self.weight_bytes + self.ALLOCATION_PADDING_BYTES


@dataclass(frozen=True)
class SignedInt8SmallMTiledLdsLayout(_SignedInt8TiledLdsLayoutBase):
    """Formula-derived LDS planes for an exact M32 or M64 signed-int8 tile."""

    def __post_init__(self) -> None:
        self._validate_padding()
        require(
            self.activation_rows in (32, 64),
            "failed requirement: self.activation_rows in (32, 64)",
        )


@dataclass(frozen=True)
class SignedInt8CompactDepth32TiledLdsLayout(_SignedInt8TiledLdsLayoutBase):
    """Formula-derived compact signed-int8 LDS planes for depth-32 tiles."""

    WEIGHT_BASE_ROW_STRIDE: ClassVar[int] = 144
    WEIGHT_SCALE_OFFSET: ClassVar[int] = 128

    def __post_init__(self) -> None:
        self._validate_padding()
        require(
            self.activation_rows in (32, 64, 128),
            "failed requirement: self.activation_rows in (32, 64, 128)",
        )

    @property
    def weight_scale_pair_base_delta(self) -> int:
        return 4 * self.weight_scale_element_stride


@dataclass(frozen=True)
class SignedInt8WaveNTiledLdsLayout(_SignedInt8TiledLdsLayoutBase):
    """Formula-derived ordinary signed-int8 wave-N LDS planes."""

    activation_rows: int = 128
    activation_row_padding: int = 0
    weight_row_padding: int = 0

    ALLOCATION_PADDING_BYTES: ClassVar[int] = 512

    def __post_init__(self) -> None:
        self._validate_padding()
        require(
            self.activation_rows == 128,
            "failed requirement: self.activation_rows == 128",
        )


@dataclass(frozen=True)
class Q6LdsPairRole:
    """One formula-derived LDS pair."""

    name: str
    pair: int
    offset0: int
    offset1: int

    def __post_init__(self) -> None:
        require(
            not (not self.name or self.pair < 0 or min(self.offset0, self.offset1) < 0),
            "failed requirement: not ( not self.name or self.pair < 0 or min(self.offset0, self.offset1) < 0 )",
        )


@dataclass(frozen=True)
class Q6LdsLayout:
    """Formula-derived Q6 LDS planes and stage offsets."""

    output_rows_per_wave: int

    def __post_init__(self) -> None:
        require(
            self.output_rows_per_wave > 0,
            "failed requirement: self.output_rows_per_wave > 0",
        )

    @property
    def stage_stride_bytes(self) -> int:
        return 9_472 * self.output_rows_per_wave

    @property
    def total_bytes(self) -> int:
        return 19_456 + self.stage_stride_bytes

    @property
    def decoded_plane_base(self) -> int:
        return self.stage_stride_bytes + 256

    @property
    def scale_read_base(self) -> int:
        return self.stage_stride_bytes + 260

    @property
    def first_address_offset(self) -> int:
        return 2_320 + 256 * self.output_rows_per_wave

    @property
    def direct_read_offset(self) -> int:
        return 32 * self.output_rows_per_wave + 2

    @property
    def first_stage_write_offset(self) -> int:
        return 37 * self.output_rows_per_wave - 4

    @property
    def stage_read_offsets(self) -> tuple[int, ...]:
        return (
            64 * (self.output_rows_per_wave - 1),
            48,
            160 - 64 * self.output_rows_per_wave,
            64 * self.output_rows_per_wave - 48,
        )

    @property
    def read_pair_plane_stride(self) -> int:
        return 152

    @property
    def stage_read_roles(self) -> tuple[Q6LdsPairRole, ...]:
        return tuple(
            Q6LdsPairRole(
                name=f"stage_read.{index}",
                pair=index,
                offset0=offset,
                offset1=offset + self.read_pair_plane_stride,
            )
            for index, offset in enumerate(self.stage_read_offsets)
        )

    def cooperative_write_role(self, pair: int) -> Q6LdsPairRole:
        require(pair >= 0, "failed requirement: pair >= 0")
        first = self.output_rows_per_wave + 4 * pair
        return Q6LdsPairRole(
            name=f"cooperative_write.{pair}",
            pair=pair,
            offset0=first,
            offset1=first + 2,
        )

    def factor_role(self, pair: int) -> Q6LdsPairRole:
        require(pair >= 0, "failed requirement: pair >= 0")
        return Q6LdsPairRole(
            name=f"factor.{pair}",
            pair=pair,
            offset0=self.output_rows_per_wave + 18 * pair,
            offset1=self.output_rows_per_wave + 9 + 18 * pair,
        )
