"""Authoritative IQ2 codebook extraction and `.rodata` assembly emission."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol


class _AsmSink(Protocol):
    def comment(self, text: str) -> None: ...
    def inst(self, text: str) -> None: ...


IQ2_S_GRID_COUNT = 1024
IQ2_S_GRID_BYTES = 8 * IQ2_S_GRID_COUNT
IQ2_S_PERM_GRID_BYTES = 16 * IQ2_S_GRID_COUNT
IQ2_XXS_GRID_COUNT = 256
IQ2_XXS_GRID_BYTES = 8 * IQ2_XXS_GRID_COUNT
IQ2_XXS_PERM_GRID_BYTES = 16 * IQ2_XXS_GRID_COUNT

_GRID_VALUE = re.compile(r"0x([0-9a-fA-F]{16})")
_PERM_VALUE = re.compile(r"0x([0-9a-fA-F]{8})u")
_CSRC_ROOT = Path(__file__).resolve().parents[2] / "csrc"
_COMMON_CSRC = _CSRC_ROOT / "common"
_MMB_CSRC = _CSRC_ROOT / "mmb"


@lru_cache(maxsize=4)
def _load_grid_values(header_name: str, symbol: str, count: int) -> tuple[int, ...]:
    text = (_COMMON_CSRC / header_name).read_text(encoding="utf-8")
    pattern = re.compile(
        rf"static const __device__ uint64_t {re.escape(symbol)}\[{count}\] = \{{(?P<body>.*?)\}};",
        re.DOTALL,
    )
    declaration = pattern.search(text)
    if declaration is None:
        raise ValueError(f"cannot find the authoritative {symbol} declaration")
    values = tuple(
        int(value, 16) for value in _GRID_VALUE.findall(declaration.group("body"))
    )
    if len(values) != count:
        raise ValueError(
            f"authoritative {symbol} has {len(values)} entries, expected {count}"
        )
    return values


def _render_rodata(
    symbol: str,
    values: tuple[int, ...],
    *,
    align_pow2: int,
    directive: str,
    entry_bytes: int,
    hex_digits: int,
    label: str,
) -> str:
    if not symbol.startswith(".L"):
        raise ValueError(f"{label} codebook symbol must be assembly-local")
    lines = [
        '.section .rodata,"a",@progbits',
        f".p2align {align_pow2}",
        f".type {symbol},@object",
        f"{symbol}:",
    ]
    for start in range(0, len(values), 4):
        entries = ", ".join(
            f"0x{value:0{hex_digits}x}" for value in values[start : start + 4]
        )
        lines.append(f"{directive} {entries}")
    lines.append(f".size {symbol}, {entry_bytes * len(values)}")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=4)
def _load_perm_grid_values(symbol: str, count: int) -> tuple[int, ...]:
    text = (_MMB_CSRC / "mmb_perm_grids.cuh").read_text(encoding="utf-8")
    pattern = re.compile(
        rf"static const __device__ uint4 {re.escape(symbol)}\[{count}\] = \{{(?P<body>.*?)\}};",
        re.DOTALL,
    )
    declaration = pattern.search(text)
    if declaration is None:
        raise ValueError(f"cannot find the authoritative {symbol} declaration")
    words = tuple(
        int(value, 16) for value in _PERM_VALUE.findall(declaration.group("body"))
    )
    if len(words) != 4 * count:
        raise ValueError(
            f"authoritative {symbol} has {len(words)} dwords, expected {4 * count}"
        )
    return words


def iq2_s_grid_values() -> tuple[int, ...]:
    return _load_grid_values("iq2_s_grid.cuh", "iq2s_grid", IQ2_S_GRID_COUNT)


def iq2_s_grid_rodata(symbol: str) -> str:
    return _render_rodata(
        symbol,
        iq2_s_grid_values(),
        align_pow2=3,
        directive=".quad",
        entry_bytes=8,
        hex_digits=16,
        label="IQ2_S",
    )


def iq2_s_perm_grid_rodata(symbol: str) -> str:
    return _render_rodata(
        symbol,
        _load_perm_grid_values("iq2s_perm_grid", IQ2_S_GRID_COUNT),
        align_pow2=4,
        directive=".long",
        entry_bytes=4,
        hex_digits=8,
        label="IQ2_S perm",
    )


def iq2_xxs_grid_values() -> tuple[int, ...]:
    return _load_grid_values("iq2_xxs_grid.cuh", "iq2xxs_grid", IQ2_XXS_GRID_COUNT)


def iq2_xxs_grid_rodata(symbol: str) -> str:
    return _render_rodata(
        symbol,
        iq2_xxs_grid_values(),
        align_pow2=3,
        directive=".quad",
        entry_bytes=8,
        hex_digits=16,
        label="IQ2_XXS",
    )


def iq2_xxs_perm_grid_rodata(symbol: str) -> str:
    return _render_rodata(
        symbol,
        _load_perm_grid_values("iq2xxs_perm_grid", IQ2_XXS_GRID_COUNT),
        align_pow2=4,
        directive=".long",
        entry_bytes=4,
        hex_digits=8,
        label="IQ2_XXS perm",
    )


def emit_codebook_address(
    asm: _AsmSink,
    base_sgpr: int,
    symbol: str,
    comment: str,
) -> None:
    """Materialize a PC-relative local .rodata codebook pointer in two SGPRs."""
    asm.comment(comment)
    asm.inst(f"s_getpc_b64 s[{base_sgpr}:{base_sgpr + 1}]")
    asm.inst(f"s_add_u32 s{base_sgpr}, s{base_sgpr}, {symbol}@rel32@lo+4")
    asm.inst(f"s_addc_u32 s{base_sgpr + 1}, s{base_sgpr + 1}, {symbol}@rel32@hi+12")
