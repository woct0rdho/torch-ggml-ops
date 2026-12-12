"""Shared forward lowering context, WMMA, and packed-metadata helpers."""

from dataclasses import dataclass

from .kernel_writer_assembly import Assembly
from .mmq_fwd_spec import DerivedForwardState
from .quant_semantics import Q3PackedFieldPart, QuantForwardSemantics


class ForwardKernelWriterError(RuntimeError):
    """A validated forward key cannot be lowered by its selected mechanism."""


@dataclass(frozen=True)
class ForwardLoweringContext:
    """One validated key and its single authoritative derived state."""

    kernel_name: str
    state: DerivedForwardState


def emit_signed_i8_wmma(
    asm: Assembly,
    *,
    destination: int,
    weight: int,
    activation: int,
    accumulator: int,
    clamp: bool,
) -> None:
    """Emit one signed int8 16x16x16 WMMA without changing ownership."""
    clamp_suffix = " clamp" if clamp else ""
    asm.inst(
        f"v_wmma_i32_16x16x16_iu8 v[{destination}:{destination + 7}], "
        f"v[{weight}:{weight + 3}], "
        f"v[{activation}:{activation + 3}], "
        f"v[{accumulator}:{accumulator + 7}] neg_lo:[1,1,0]{clamp_suffix}"
    )


def emit_chunked_global_load(
    asm: Assembly,
    base_register: int,
    address_register: int,
    pointer_sgpr: int,
    *,
    byte_offset: int,
    total_bytes: int,
    vector_width: int,
    explicit_zero_offset: bool = False,
) -> None:
    """Emit chunked global loads covering `total_bytes` at `vector_width` bytes."""
    for chunk in range(0, total_bytes, vector_width):
        first = base_register + chunk // 4
        last = first + vector_width // 4 - 1
        offset = byte_offset + chunk
        offset_text = f" offset:{offset}" if offset or explicit_zero_offset else ""
        asm.inst(
            f"global_load_b{vector_width * 8} v[{first}:{last}], v{address_register}, "
            f"s[{pointer_sgpr}:{pointer_sgpr + 1}]{offset_text}"
        )


def emit_chunked_lds_write(
    asm: Assembly,
    lds_address: int,
    base_register: int,
    *,
    byte_offset: int,
    total_bytes: int,
    vector_width: int,
    explicit_zero_offset: bool = False,
) -> None:
    """Emit chunked ds_write instructions covering `total_bytes`."""
    for chunk in range(0, total_bytes, vector_width):
        first = base_register + chunk // 4
        last = first + vector_width // 4 - 1
        offset = byte_offset + chunk
        offset_text = f" offset:{offset}" if offset or explicit_zero_offset else ""
        asm.inst(
            f"ds_write_b{vector_width * 8} v{lds_address}, "
            f"v[{first}:{last}]{offset_text}"
        )


def emit_q3_k_payload_decode_ready_frontier(
    asm: Assembly,
    *,
    low_base: int,
    high_base: int,
    decoded_base: int,
    high_tmp_base: int,
    low_shift: int,
    high_shift: int,
) -> None:
    """Decode four Q3_K payload dwords in 4-wide ready-frontier order."""
    for item in range(4):
        asm.inst(
            f"v_lshrrev_b32 v{decoded_base + item}, {low_shift}, v{low_base + item}"
        )
    operation = "v_lshlrev_b32" if high_shift >= 6 else "v_lshrrev_b32"
    shift = 8 - high_shift if high_shift >= 6 else high_shift
    for item in range(4):
        asm.inst(f"{operation} v{high_tmp_base + item}, {shift}, v{high_base + item}")
    for item in range(4):
        asm.inst(
            f"v_and_b32 v{decoded_base + item}, 0x03030303, v{decoded_base + item}"
        )
    for item in range(4):
        asm.inst(
            f"v_and_or_b32 v{decoded_base + item}, v{high_tmp_base + item}, "
            f"0x04040404, v{decoded_base + item}"
        )
    for item in range(4):
        asm.inst(
            f"v_add_nc_u32 v{decoded_base + item}, 0x7c7c7c7c, v{decoded_base + item}"
        )
    for item in range(4):
        asm.inst(
            f"v_xor_b32 v{decoded_base + item}, 0x80808080, v{decoded_base + item}"
        )


def emit_q3_k_scale_decode_ready_frontier(
    asm: Assembly,
    semantics: QuantForwardSemantics,
    *,
    half: int,
    metadata_base: int,
    half_shift_reg: int,
    decode_d_reg: int,
    scales_base: int,
    auxiliary_base: int,
    lds_address: int,
    weight_scale_offset: int,
) -> None:
    """Decode four Q3_K 6-bit scales in 4-wide ready-frontier order and write LDS."""
    metadata_load_offset = semantics.payload_plane("scales").byte_offset - 2
    scale_plane_offset = semantics.payload_plane("scales").byte_offset
    fields: list[tuple[Q3PackedFieldPart, Q3PackedFieldPart, int, int, int, int]] = []
    for local_group in range(4):
        low_field, high_field = semantics.q3_scale_fields(8 * half + 2 * local_group)
        low_byte = scale_plane_offset - metadata_load_offset + low_field.source_byte
        high_byte = scale_plane_offset - metadata_load_offset + high_field.source_byte
        fields.append(
            (
                low_field,
                high_field,
                low_byte // 4,
                high_byte // 4,
                8 * (low_byte % 4) + low_field.bit_offset,
                8 * (high_byte % 4) + high_field.bit_offset,
            )
        )
    for item, (*_, low_bit, _high_bit) in enumerate(fields):
        asm.inst(f"v_add_nc_u32 v{auxiliary_base + item}, {low_bit}, v{half_shift_reg}")
    for item, (low_field, _high, low_word, *_rest) in enumerate(fields):
        asm.inst(
            f"v_bfe_u32 v{scales_base + item}, v{metadata_base + low_word}, "
            f"v{auxiliary_base + item}, {low_field.bit_count}"
        )
    for item, (*_, high_bit) in enumerate(fields):
        asm.inst(
            f"v_add_nc_u32 v{auxiliary_base + item}, {high_bit}, v{half_shift_reg}"
        )
    for item, (_low, high_field, _low_word, high_word, *_rest) in enumerate(fields):
        asm.inst(
            f"v_bfe_u32 v{auxiliary_base + item}, v{metadata_base + high_word}, "
            f"v{auxiliary_base + item}, {high_field.bit_count}"
        )
    for item, (_low, high_field, *_rest) in enumerate(fields):
        asm.inst(
            f"v_lshl_or_b32 v{scales_base + item}, v{auxiliary_base + item}, "
            f"{high_field.destination_shift}, v{scales_base + item}"
        )
    for item in range(4):
        asm.inst(f"v_sub_nc_u32 v{scales_base + item}, v{scales_base + item}, 32")
    for item in range(4):
        asm.inst(f"v_cvt_f32_i32 v{scales_base + item}, v{scales_base + item}")
    for item in range(4):
        asm.inst(
            f"v_mul_f32 v{scales_base + item}, v{decode_d_reg}, v{scales_base + item}"
        )
    for item in range(4):
        asm.inst(
            f"ds_write_b32 v{lds_address}, v{scales_base + item} "
            f"offset:{weight_scale_offset + 8 * item}"
        )
