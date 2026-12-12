"""Forward quantization payload layout and bit-exact decode semantics."""

from dataclasses import dataclass
from typing import Literal

from .schema import require


@dataclass(frozen=True)
class PayloadPlaneSpec:
    """One semantic field in a packed 256-value weight block."""

    name: str
    byte_offset: int
    byte_count: int
    encoding: str


@dataclass(frozen=True)
class PackedFieldPart:
    """One source slice contributing bits to an unpacked metadata field."""

    metadata_word: int
    bit_offset: int
    bit_count: int
    destination_shift: int = 0


@dataclass(frozen=True)
class PackedScaleMinimumFields:
    """Packed metadata slices for one 32-value scale/minimum group."""

    scale: tuple[PackedFieldPart, ...]
    minimum: tuple[PackedFieldPart, ...]


@dataclass(frozen=True)
class HighBitReconstructionSpec:
    """Optional Q5 high-bit plane reconstruction semantics."""

    plane_name: str
    address_lane_mask: int
    address_lane_stride: int
    lane_shift_mask: int
    nibble_shift: int
    nibble_mask: int
    low_mask: int
    low_destination_shift: int
    high_mask: int
    high_destination_shift: int


@dataclass(frozen=True)
class Q6SignedDecodeSpec:
    """Bit-exact Q6 low/high merge and packed signed-byte normalization."""

    low_nibble_mask: int
    high_bits_mask: int
    high_bits_shift: int
    signed_add: int
    signed_xor: int

    def __post_init__(self) -> None:
        require(
            not (
                self.low_nibble_mask != 252645135
                or self.high_bits_mask != 808464432
                or self.high_bits_shift != 4
                or (self.signed_add != 1616928864)
                or (self.signed_xor != 2155905152)
            ),
            "failed requirement: not ( self.low_nibble_mask != 252645135 or self.high_bits_mask != 808464432 or self.high_bits_shift != 4 or (self.signed_add != 1616928864) or (self.signed_xor != 2155905152) )",
        )


@dataclass(frozen=True)
class Q3PackedFieldPart:
    """One byte-local field contributing to a signed Q3_K group scale."""

    source_byte: int
    bit_offset: int
    bit_count: int
    destination_shift: int = 0


@dataclass(frozen=True)
class Q3PayloadGroupSpec:
    """Packed payload and activation offsets for one 16-value Q3_K group."""

    group: int
    half: int
    low_payload_offset: int
    low_shift: int
    high_payload_offset: int
    high_shift: int
    activation_payload_offset: int
    activation_scale_offset: int


@dataclass(frozen=True)
class Q3SignedDecodeSpec:
    """Bit-exact packed Q3_K byte reconstruction and signed normalization."""

    low_mask: int
    high_mask: int
    high_destination_shift: int
    signed_add: int
    signed_xor: int

    def __post_init__(self) -> None:
        require(
            not (
                self.low_mask != 50529027
                or self.high_mask != 16843009
                or self.high_destination_shift != 2
                or (self.signed_add != 2088533116)
                or (self.signed_xor != 2155905152)
            ),
            "failed requirement: not ( self.low_mask != 50529027 or self.high_mask != 16843009 or self.high_destination_shift != 2 or (self.signed_add != 2088533116) or (self.signed_xor != 2155905152) )",
        )


@dataclass(frozen=True)
class QuantForwardSemantics:
    """Project-owned packed payload and post-WMMA arithmetic semantics."""

    quant_type: str
    weight_bits: int
    payload_planes: tuple[PayloadPlaneSpec, ...]
    post_wmma_correction: str

    @classmethod
    def for_quant_type(cls, quant_type: str) -> "QuantForwardSemantics":
        if quant_type == "IQ2_XXS":
            return cls(
                quant_type=quant_type,
                weight_bits=2,
                payload_planes=(
                    PayloadPlaneSpec("d", 0, 2, "Float16"),
                    PayloadPlaneSpec(
                        "grid_indices_and_signs",
                        2,
                        64,
                        "FourGridBytesThenParitySignsAndScale",
                    ),
                ),
                post_wmma_correction="IQ2XXSGroupScaleTimesActivationScale",
            )
        if quant_type == "IQ2_S":
            return cls(
                quant_type=quant_type,
                weight_bits=2,
                payload_planes=(
                    PayloadPlaneSpec("d", 0, 2, "Float16"),
                    PayloadPlaneSpec("grid_indices", 2, 32, "UnsignedInt8"),
                    PayloadPlaneSpec("signs", 34, 32, "SignBitMask"),
                    PayloadPlaneSpec("qh", 66, 8, "PackedTwoBitHigh"),
                    PayloadPlaneSpec("scales", 74, 8, "PackedUnsigned4"),
                ),
                post_wmma_correction="IQ2SGroupScaleTimesBlockFactors",
            )
        if quant_type == "Q2_K":
            return cls(
                quant_type=quant_type,
                weight_bits=2,
                payload_planes=(
                    PayloadPlaneSpec("scales", 0, 16, "PackedScaleMinimum4"),
                    PayloadPlaneSpec("qs", 16, 64, "UnsignedTwoBit"),
                    PayloadPlaneSpec("dm", 80, 4, "Float16Pair"),
                ),
                post_wmma_correction="Q2ScaleAndMinimum",
            )
        if quant_type == "Q3_K":
            return cls(
                quant_type=quant_type,
                weight_bits=3,
                payload_planes=(
                    PayloadPlaneSpec("hmask", 0, 32, "HighBitMask"),
                    PayloadPlaneSpec("qs", 32, 64, "UnsignedTwoBit"),
                    PayloadPlaneSpec("scales", 96, 12, "PackedSigned6"),
                    PayloadPlaneSpec("d", 108, 2, "Float16"),
                ),
                post_wmma_correction="SignedGroupScaleTimesBlockFactors",
            )
        if quant_type == "Q4_K":
            return cls(
                quant_type=quant_type,
                weight_bits=4,
                payload_planes=(
                    PayloadPlaneSpec("dm", 0, 4, "Float16Pair"),
                    PayloadPlaneSpec("scales", 4, 12, "PackedScaleMinimum6"),
                    PayloadPlaneSpec("ql", 16, 128, "UnsignedNibble"),
                ),
                post_wmma_correction="ScaleAndMinimum",
            )
        if quant_type == "Q5_K":
            return cls(
                quant_type=quant_type,
                weight_bits=5,
                payload_planes=(
                    PayloadPlaneSpec("dm", 0, 4, "Float16Pair"),
                    PayloadPlaneSpec("scales", 4, 12, "PackedScaleMinimum6"),
                    PayloadPlaneSpec("qh", 16, 32, "HighBitMask"),
                    PayloadPlaneSpec("ql", 48, 128, "UnsignedNibble"),
                ),
                post_wmma_correction="ScaleAndMinimum",
            )
        if quant_type == "Q6_K":
            return cls(
                quant_type=quant_type,
                weight_bits=6,
                payload_planes=(
                    PayloadPlaneSpec("ql", 0, 128, "UnsignedNibble"),
                    PayloadPlaneSpec("qh", 128, 64, "UnsignedTwoBit"),
                    PayloadPlaneSpec("scales", 192, 16, "SignedInt8"),
                    PayloadPlaneSpec("d", 208, 2, "Float16"),
                ),
                post_wmma_correction="SignedScaleTimesBlockFactors",
            )
        if quant_type == "Q8_0":
            return cls(
                quant_type=quant_type,
                weight_bits=8,
                payload_planes=(
                    PayloadPlaneSpec("d", 0, 2, "Float16"),
                    PayloadPlaneSpec("qs", 2, 32, "SignedInt8"),
                ),
                post_wmma_correction="SignedScaleTimesActivationScale",
            )
        raise ValueError(f"unsupported quant type {quant_type!r}")

    def q3_payload_group(self, group: int) -> Q3PayloadGroupSpec:
        require(
            self.quant_type == "Q3_K", 'failed requirement: self.quant_type == "Q3_K"'
        )
        require(group in range(16), "failed requirement: group in range(16)")
        half = group // 8
        local_group = group % 8
        return Q3PayloadGroupSpec(
            group=group,
            half=half,
            low_payload_offset=(
                self.payload_plane("qs").byte_offset
                + 32 * half
                + 16 * (local_group % 2)
            ),
            low_shift=2 * (local_group // 2),
            high_payload_offset=(
                self.payload_plane("hmask").byte_offset + 16 * (local_group % 2)
            ),
            high_shift=group // 2,
            activation_payload_offset=16 + 16 * local_group,
            activation_scale_offset=4 * (local_group // 2),
        )

    def q3_scale_fields(
        self,
        group: int,
    ) -> tuple[Q3PackedFieldPart, Q3PackedFieldPart]:
        require(
            self.quant_type == "Q3_K", 'failed requirement: self.quant_type == "Q3_K"'
        )
        require(group in range(16), "failed requirement: group in range(16)")
        return (
            Q3PackedFieldPart(group % 8, 4 * (group // 8), 4),
            Q3PackedFieldPart(8 + group % 4, 2 * (group // 4), 2, 4),
        )

    def q3_signed_decode(self) -> Q3SignedDecodeSpec:
        require(
            self.quant_type == "Q3_K", 'failed requirement: self.quant_type == "Q3_K"'
        )
        return Q3SignedDecodeSpec(
            low_mask=0x03030303,
            high_mask=0x01010101,
            high_destination_shift=2,
            signed_add=0x7C7C7C7C,
            signed_xor=0x80808080,
        )

    def low_payload_group_offsets(self, group: int) -> tuple[int, int]:
        """Return the two 128-bit QL vectors consumed by one direct group."""
        require(group in range(8), "failed requirement: group in range(8)")
        low = self.payload_plane("ql")
        return (
            low.byte_offset + 32 * (group // 2),
            low.byte_offset + 32 * (group // 2) + 16,
        )

    def packed_scale_minimum_fields(self, group: int) -> PackedScaleMinimumFields:
        require(group in range(8), "failed requirement: group in range(8)")
        require(
            self.post_wmma_correction == "ScaleAndMinimum",
            'failed requirement: self.post_wmma_correction == "ScaleAndMinimum"',
        )
        if group < 4:
            bit = 8 * group
            return PackedScaleMinimumFields(
                scale=(PackedFieldPart(1, bit, 6),),
                minimum=(PackedFieldPart(2, bit, 6),),
            )
        bit = 8 * (group - 4)
        return PackedScaleMinimumFields(
            scale=(
                PackedFieldPart(3, bit, 4),
                PackedFieldPart(1, bit + 6, 2, 4),
            ),
            minimum=(
                PackedFieldPart(3, bit + 4, 4),
                PackedFieldPart(2, bit + 6, 2, 4),
            ),
        )

    def high_bit_reconstruction(self) -> HighBitReconstructionSpec | None:
        if self.weight_bits != 5:
            return None
        return HighBitReconstructionSpec(
            plane_name="qh",
            address_lane_mask=1,
            address_lane_stride=16,
            lane_shift_mask=6,
            nibble_shift=4,
            nibble_mask=0x0F0F0F0F,
            low_mask=0x01010101,
            low_destination_shift=4,
            high_mask=0x02020202,
            high_destination_shift=3,
        )

    def q6_packed_payload_offset(
        self,
        atom: int,
        plane: Literal["ql", "qh"],
    ) -> int:
        require(
            self.quant_type == "Q6_K", 'failed requirement: self.quant_type == "Q6_K"'
        )
        require(atom in range(16), "failed requirement: atom in range(16)")
        require(plane in ("ql", "qh"), 'failed requirement: plane in ("ql", "qh")')
        lane = atom % 8
        low_offset = 512 * ((5 * lane + atom // 8) % 8) + 64 * lane
        return low_offset if plane == "ql" else (low_offset + 128) % 4096

    def q6_signed_decode(self) -> Q6SignedDecodeSpec:
        require(
            self.quant_type == "Q6_K", 'failed requirement: self.quant_type == "Q6_K"'
        )
        return Q6SignedDecodeSpec(
            low_nibble_mask=0x0F0F0F0F,
            high_bits_mask=0x30303030,
            high_bits_shift=4,
            signed_add=0x60606060,
            signed_xor=0x80808080,
        )

    def payload_plane(self, name: str) -> PayloadPlaneSpec:
        for plane in self.payload_planes:
            if plane.name == name:
                return plane
        raise ValueError(f"unknown payload plane {name!r} for {self.quant_type}")
