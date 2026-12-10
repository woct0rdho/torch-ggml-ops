"""The MMB implementation category: one table, one selector.

MMB is the third solution category beside HIP MMQ and GGTensile MMQ and is
shaped like them: a JSON table names every deployed kernel by operation, quant
type, shape and body, and every consumer reads that table. A row selects a
kernel and the prepack of its weights, because the prepacked layout is part of
the arithmetic contract.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from tools.mmb_prepack import MMB_TILE_ROWS, MMB_TILE_VALUES

# One wave of the body is this many threads: `BACKWARD_WAVE_SIZE`.
WAVE_SIZE = 32

CATALOG_PATH = Path(__file__).resolve().parent / "configs" / "mmb_catalog.json"

# A tuning pass builds candidate rows without touching the deployed table: the
# build and the screens read this file on top of the catalog, and the selector
# never sees it, so a candidate cannot be deployed by accident.
EXTRA_CATALOG_ENV = "MMB_EXTRA_CATALOG"

# A new problem type adds its name here and one row in the table.
OPERATIONS = (
    "GroupedForward",
    "GroupedBackward",
    "GroupedForwardPair",
    "GroupedBackwardPair",
)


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
    # A paired row fuses two banks: the forward writes two outputs with the bank
    # in the fastest grid axis, the backward accumulates both into one.
    pair: bool = False
    # A candidate row is built and timed but cannot be selected.
    deployed: bool = True

    @property
    def key(self) -> tuple[str, str, int, int]:
        return (self.operation, self.quant_type, self.out_features, self.in_features)

    @property
    def row_tile(self) -> int:
        """The rows one workgroup covers.

        Every wave owns `m_tiles_per_wave` sixteen-row tiles, so a wider
        workgroup covers more rows with the same accumulators per wave and
        decodes one weight tile for all of them.
        """

        return self.threads // WAVE_SIZE * self.m_tiles_per_wave * 16

    def covers(self, out_features: int, in_features: int) -> bool:
        """Return whether the shape divides by this row's prepack geometry."""

        return (
            out_features % self.tile_rows == 0
            and in_features % self.tile_values == 0
            and (out_features, in_features) == (self.out_features, self.in_features)
        )


def _entries(path: Path) -> list[dict]:
    """Return one table file's entry list."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise TypeError(f"{path.name} carries no entries list")
    return entries


def _candidate_paths() -> tuple[Path, ...]:
    """Return the screening tables layered on top of the deployed one."""

    extra = os.environ.get(EXTRA_CATALOG_ENV)
    return (Path(extra),) if extra else ()


def _kernel(entry: dict, deployed: bool) -> MmbKernel:
    """Return one table row as a kernel, or raise on an unknown operation."""

    operation = entry["operation"]
    if operation not in OPERATIONS:
        raise ValueError(
            f"{entry['symbol']}: {operation!r} is not an MMB operation "
            f"({list(OPERATIONS)})"
        )
    return MmbKernel(
        operation=operation,
        pair=operation.endswith("Pair"),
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
        deployed=deployed,
    )


def mmb_catalog() -> tuple[MmbKernel, ...]:
    """Return every catalogued MMB kernel, the deployed rows first."""

    kernels = [_kernel(entry, deployed=True) for entry in _entries(CATALOG_PATH)] + [
        _kernel(entry, deployed=False)
        for path in _candidate_paths()
        for entry in _entries(path)
    ]
    symbols = [kernel.symbol for kernel in kernels]
    if len(set(symbols)) != len(symbols):
        raise ValueError("two MMB rows name the same symbol")
    return tuple(kernels)


def mmb_table() -> Mapping[tuple[str, str, int, int], MmbKernel]:
    """Return the deployed catalog indexed by its shape key."""

    table = {}
    for kernel in mmb_catalog():
        if not kernel.deployed:
            continue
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
