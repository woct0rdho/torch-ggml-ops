"""The MMB implementation category: one table, one selector.

MMB is the third solution category beside HIP MMQ and GGTensile MMQ and is
shaped like them: a JSON table names every deployed kernel by operation, quant
type, shape and body, and every consumer reads that table. A row selects a
kernel and the prepack of its weights, because the prepacked layout is part of
the arithmetic contract.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from tools.mmb_prepack import MMB_TILE_ROWS, MMB_TILE_VALUES

CATALOG_PATH = Path(__file__).resolve().parent / "configs" / "mmb_catalog.json"

# A new problem type adds its name here and one row in the table.
OPERATIONS = ("GroupedForward", "GroupedBackward")


@dataclass(frozen=True)
class MmbKernel:
    """One deployed MMB kernel: a body, a prepack geometry and a shape key."""

    operation: str
    quant_type: str
    out_features: int
    in_features: int
    symbol: str
    body: str
    # The prepacked tile the body consumes, in (rows, values) of one tile.
    tile_rows: int = MMB_TILE_ROWS
    tile_values: int = MMB_TILE_VALUES
    # The geometry the body was built with. The launcher needs the written-axis
    # tile to build its grid.
    n_tiles: int = 4
    k_stage: int = 32
    stages: int = 2
    m_tiles_per_wave: int = 2
    threads: int = 128
    swizzle: int = 4
    grain: int = 0
    padding: int = 0
    a_all_k: bool = True
    waves_per_eu: int = 2

    @property
    def key(self) -> tuple[str, str, int, int]:
        return (self.operation, self.quant_type, self.out_features, self.in_features)

    def covers(self, out_features: int, in_features: int) -> bool:
        """Return whether the shape divides by this row's prepack geometry."""

        return (
            out_features % self.tile_rows == 0
            and in_features % self.tile_values == 0
            and (out_features, in_features) == (self.out_features, self.in_features)
        )


def mmb_catalog() -> tuple[MmbKernel, ...]:
    """Return every catalogued MMB kernel."""

    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise TypeError(f"{CATALOG_PATH.name} carries no entries list")
    kernels = []
    for entry in entries:
        operation = entry["operation"]
        if operation not in OPERATIONS:
            raise ValueError(
                f"{entry['symbol']}: {operation!r} is not an MMB operation "
                f"({list(OPERATIONS)})"
            )
        kernels.append(
            MmbKernel(
                operation=operation,
                quant_type=entry["quant_type"],
                out_features=int(entry["out_features"]),
                in_features=int(entry["in_features"]),
                symbol=entry["symbol"],
                body=entry["body"],
                tile_rows=int(entry.get("tile_rows", MMB_TILE_ROWS)),
                tile_values=int(entry.get("tile_values", MMB_TILE_VALUES)),
                n_tiles=int(entry.get("n_tiles", 4)),
                k_stage=int(entry.get("k_stage", 32)),
                stages=int(entry.get("stages", 2)),
                m_tiles_per_wave=int(entry.get("m_tiles_per_wave", 2)),
                threads=int(entry.get("threads", 128)),
                swizzle=int(entry.get("swizzle", 4)),
                grain=int(entry.get("grain", 0)),
                padding=int(entry.get("padding", 0)),
                a_all_k=bool(entry.get("a_all_k", True)),
                waves_per_eu=int(entry.get("waves_per_eu", 2)),
            )
        )
    symbols = [kernel.symbol for kernel in kernels]
    if len(set(symbols)) != len(symbols):
        raise ValueError("two MMB rows name the same symbol")
    return tuple(kernels)


def mmb_table() -> Mapping[tuple[str, str, int, int], MmbKernel]:
    """Return the catalog indexed by its shape key."""

    table = {}
    for kernel in mmb_catalog():
        if kernel.key in table:
            raise ValueError(f"two MMB rows share the key {kernel.key}")
        table[kernel.key] = kernel
    return MappingProxyType(table)


def select_mmb_kernel(
    operation: str, quant_type: str, out_features: int, in_features: int
) -> MmbKernel:
    """Return the deployed MMB kernel for one key, or fail closed."""

    table = mmb_table()
    kernel = table.get((operation, quant_type, out_features, in_features))
    if kernel is None:
        known = ", ".join(f"{op} {quant} {n}x{k}" for op, quant, n, k in sorted(table))
        raise ValueError(
            f"no deployed MMB kernel for {operation} {quant_type} "
            f"N={out_features} K={in_features}. The category carries "
            f"{known or 'nothing yet'}"
        )
    return kernel
