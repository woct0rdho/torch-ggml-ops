"""Single source of truth for GGML quantization formats across all categories."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType

Q8_1_F16_D2S6_BLOCK_BYTES = 144
Q8_1_F16_D4S4_BLOCK_BYTES = 144
Q8_1_F32_D4_BLOCK_BYTES = 144
Q8_1_D4_BLOCK_VALUES = 128

ACTIVATION_PRODUCER_BY_LAYOUT: Mapping[str, str] = MappingProxyType(
    {
        "F32_D4": "quantize_bf16_q8_1_f32_d4",
        "F16_D4S4": "quantize_bf16_q8_1_f16_d4s4",
        "F16_D2S6": "quantize_bf16_q8_1_f16_d2s6",
    }
)


class QuantType(IntEnum):
    """Canonical GGML quantization type IDs."""

    Q4_0 = 2
    Q5_0 = 6
    Q8_0 = 8
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ4_NL = 20
    IQ2_S = 22
    IQ4_XS = 23
    Q2_0 = 42


@dataclass(frozen=True)
class QuantFormat:
    name: str
    ggml_id: int
    block_values: int
    block_bytes: int
    activation_layout: str
    activation_block_bytes: int
    supports_mmb_prepack: bool
    wmma_clamp: bool
    weight_decode: str
    scale_arithmetic: str
    arithmetic_contract: str

    @property
    def activation_producer(self) -> str:
        return ACTIVATION_PRODUCER_BY_LAYOUT[self.activation_layout]


_FORMATS: tuple[QuantFormat, ...] = (
    QuantFormat(
        name="Q4_0",
        ggml_id=int(QuantType.Q4_0),
        block_values=32,
        block_bytes=18,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="DirectNibblePlanePairLevelMinusEight",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedQ4Int8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="Q5_0",
        ggml_id=int(QuantType.Q5_0),
        block_values=32,
        block_bytes=22,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="DirectNibblePlanePairFifthBitLevelMinusSixteen",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedQ5Int8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="Q8_0",
        ggml_id=int(QuantType.Q8_0),
        block_values=32,
        block_bytes=34,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="DirectSignedInt8",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedQ8Int8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="Q2_K",
        ggml_id=int(QuantType.Q2_K),
        block_values=256,
        block_bytes=84,
        activation_layout="F16_D2S6",
        activation_block_bytes=Q8_1_F16_D2S6_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=True,
        weight_decode="DirectTwoBitNibbleScaleMinimum",
        scale_arithmetic="FP16",
        arithmetic_contract="UnsignedQ2IntegerWmmaFP16ScaleMinimumCorrection",
    ),
    QuantFormat(
        name="Q3_K",
        ggml_id=int(QuantType.Q3_K),
        block_values=256,
        block_bytes=110,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="DirectQ3Signed",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedQ3Int8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="Q4_K",
        ggml_id=int(QuantType.Q4_K),
        block_values=256,
        block_bytes=144,
        activation_layout="F16_D4S4",
        activation_block_bytes=Q8_1_F16_D4S4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=True,
        weight_decode="DirectNibble",
        scale_arithmetic="FP16",
        arithmetic_contract="SignedKQuantIntegerWmmaFP16ScaleMinimumCorrection",
    ),
    QuantFormat(
        name="Q5_K",
        ggml_id=int(QuantType.Q5_K),
        block_values=256,
        block_bytes=176,
        activation_layout="F16_D4S4",
        activation_block_bytes=Q8_1_F16_D4S4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=True,
        weight_decode="DirectNibbleHighBit",
        scale_arithmetic="FP16",
        arithmetic_contract="SignedKQuantIntegerWmmaFP16ScaleMinimumCorrection",
    ),
    QuantFormat(
        name="Q6_K",
        ggml_id=int(QuantType.Q6_K),
        block_values=256,
        block_bytes=210,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="DirectQ6Signed",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedQ6Int8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="IQ2_XXS",
        ggml_id=int(QuantType.IQ2_XXS),
        block_values=256,
        block_bytes=66,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=True,
        wmma_clamp=False,
        weight_decode="DirectIQ2XXSGridSigned",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedIQ2XXSInt8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="IQ2_XS",
        ggml_id=int(QuantType.IQ2_XS),
        block_values=256,
        block_bytes=74,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=True,
        wmma_clamp=False,
        weight_decode="DirectIQ2XSGridSigned",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedIQ2XSInt8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="IQ3_XXS",
        ggml_id=int(QuantType.IQ3_XXS),
        block_values=256,
        block_bytes=98,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=True,
        wmma_clamp=False,
        weight_decode="DirectIQ3XXSGridSigned",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedIQ3XXSInt8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="IQ4_NL",
        ggml_id=int(QuantType.IQ4_NL),
        block_values=32,
        block_bytes=18,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="NonlinearFourBitCodebook",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedCodebookInt8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="IQ2_S",
        ggml_id=int(QuantType.IQ2_S),
        block_values=256,
        block_bytes=82,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=True,
        wmma_clamp=False,
        weight_decode="DirectIQ2SGridSigned",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedIQ2SInt8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="IQ4_XS",
        ggml_id=int(QuantType.IQ4_XS),
        block_values=256,
        block_bytes=136,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="NonlinearFourBitCodebookSixBitSubblockScales",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedCodebookInt8ScaleIntegerWmmaF32Correction",
    ),
    QuantFormat(
        name="Q2_0",
        ggml_id=int(QuantType.Q2_0),
        block_values=64,
        block_bytes=18,
        activation_layout="F32_D4",
        activation_block_bytes=Q8_1_F32_D4_BLOCK_BYTES,
        supports_mmb_prepack=False,
        wmma_clamp=False,
        weight_decode="DirectTwoBitConsecutiveLevelMinusOne",
        scale_arithmetic="Int32ScaleF32",
        arithmetic_contract="SignedQ2Int8ScaleIntegerWmmaF32Correction",
    ),
)

ALL_QUANT_FORMATS: Mapping[str, QuantFormat] = MappingProxyType(
    {fmt.name: fmt for fmt in _FORMATS}
)

_QUANT_FORMATS_BY_ID: Mapping[int, QuantFormat] = MappingProxyType(
    {fmt.ggml_id: fmt for fmt in _FORMATS}
)

# Subset tables for the GGTensile codegen backend.
GGTENSILE_FORWARD_FORMATS: Mapping[str, QuantFormat] = MappingProxyType(
    {name: ALL_QUANT_FORMATS[name] for name in ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")}
)

GGTENSILE_GROUPED_FORMATS: Mapping[str, QuantFormat] = MappingProxyType(
    {
        name: ALL_QUANT_FORMATS[name]
        for name in (
            "Q3_K",
            "Q4_K",
            "Q5_K",
            "Q6_K",
            "Q8_0",
            "Q2_K",
            "IQ2_S",
            "IQ2_XXS",
        )
    }
)


def quant_format(quant_type: str | int | QuantType) -> QuantFormat:
    """Return the canonical QuantFormat by name or GGML integer ID."""

    if isinstance(quant_type, int):
        fmt = _QUANT_FORMATS_BY_ID.get(int(quant_type))
        if fmt is None:
            raise ValueError(f"unknown GGML quant type id {quant_type!r}")
        return fmt
    fmt = ALL_QUANT_FORMATS.get(quant_type)
    if fmt is None:
        raise ValueError(f"unknown GGML quant type {quant_type!r}")
    return fmt


def quant_type_id(name: str) -> int:
    return quant_format(name).ggml_id


def packed_row_bytes(quant_type: str | int, in_features: int) -> int:
    """Return the canonical packed byte width of one weight row."""

    fmt = quant_format(quant_type)
    if in_features % fmt.block_values:
        raise ValueError(
            f"{fmt.name} requires in_features ({in_features}) to be a multiple of "
            f"{fmt.block_values}"
        )
    return in_features // fmt.block_values * fmt.block_bytes


def packed_blocks_per_row(quant_type: str | int, in_features: int) -> int:
    """Return how many quantization blocks one weight row holds."""

    fmt = quant_format(quant_type)
    if in_features % fmt.block_values:
        raise ValueError(
            f"{fmt.name} requires in_features ({in_features}) to be a multiple of "
            f"{fmt.block_values}"
        )
    return in_features // fmt.block_values


def activation_producer_symbol(quant_type: str | int) -> str:
    """Return the Q8_1 quantizer symbol matching a weight quant type's layout."""

    return quant_format(quant_type).activation_producer
