"""The MMB implementation category: one table, one selector.

MMB is the third solution category beside HIP MMQ and GGTensile MMQ and is
shaped like them: a JSON table names every deployed kernel by operation, quant
type, shape and body, and every consumer reads that table. A row selects a
kernel and the prepack of its weights, because the prepacked layout is part of
the arithmetic contract.
"""

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from torch_ggml_ops.mmb_prepack import MMB_TILE_ROWS, MMB_TILE_VALUES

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
    # Whether the row may be selected. A candidate row is built and timed but is
    # only reachable through the screening table, so the flag is required: a row
    # should never become selectable by forgetting to say what it is.
    deployed: bool
    # The geometry the body was built with. Every one of these changes the code
    # object, so none of them is defaulted: a row that forgets a knob would build
    # a different kernel than the one it documents.
    n_tiles: int
    k_stage: int
    stages: int
    m_tiles_per_wave: int
    threads: int
    swizzle: int
    grain: int
    padding: int
    a_all_k: bool
    waves_per_eu: int
    # A row may serve part of the batch range, exactly as the routed MMQ rules
    # select a body per row count: the smallest and largest batch it serves, with
    # `None` open at that end. Serving every batch is the normal case, so the
    # range defaults to open, and the row that serves every batch of its shape is
    # the one a key falls back to.
    rows_min: int = 0
    rows_max: int | None = None
    # The batch sizes this key is deployed at, for a key that no MMQ record
    # serves. The MMQ deployment declares the same thing in its routed rules. A
    # key both families serve takes its row counts from there and leaves this
    # empty, so one key is never enumerated twice.
    deployed_rows: tuple[int, ...] = ()

    @property
    def key(self) -> tuple[str, str, int, int]:
        return (self.operation, self.quant_type, self.out_features, self.in_features)

    @property
    def pair(self) -> bool:
        """Return whether this row fuses two banks.

        A paired row is one whose operation is a pair: the forward writes two
        outputs with the bank in the fastest grid axis, the gradient accumulates
        both into one. It is derived so a row cannot disagree with its own name -
        `"GroupedForwardPair".endswith("Forward")` is false, which is the mistake
        that once broke both the launcher and a harness.
        """

        return self.operation.endswith("Pair")

    @property
    def forward(self) -> bool:
        """Return whether this row projects forward, which a pair suffix hides."""

        return "Forward" in self.operation

    @property
    def shape_wide(self) -> bool:
        """Return whether this row serves every batch its shape is asked at."""

        return self.rows_min == 0 and self.rows_max is None

    @property
    def reach(self) -> int:
        """Return the top of this row's batch range, for the specificity order."""

        return self.rows_max if self.rows_max is not None else 1 << 62

    def overlaps(self, other: "MmbKernel") -> bool:
        """Return whether two rows of one key can both serve one batch."""

        low = max(self.rows_min, other.rows_min)
        return low <= min(self.reach, other.reach)

    def serves(self, rows: int | None) -> bool:
        """Return whether this row serves a batch, or a whole shape if None."""

        if rows is None:
            return self.shape_wide
        if rows < self.rows_min:
            return False
        return self.rows_max is None or rows <= self.rows_max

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
            out_features % MMB_TILE_ROWS == 0
            and in_features % MMB_TILE_VALUES == 0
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


def _kernel(entry: Mapping[str, Any], deployed: bool) -> MmbKernel:
    """Return one table row as a kernel, or raise on an unknown operation."""

    operation = entry["operation"]
    if operation not in OPERATIONS:
        raise ValueError(
            f"{entry['symbol']}: {operation!r} is not an MMB operation "
            f"({list(OPERATIONS)})"
        )
    # The prepacked layout is part of the arithmetic contract, so the body the
    # row names has to decode the bytes the row's quant type is prepacked into.
    suffix = entry["quant_type"].lower()
    if suffix not in entry["body"]:
        raise ValueError(
            f"{entry['symbol']}: body {entry['body']!r} is not a {suffix} body"
        )
    return MmbKernel(
        operation=operation,
        quant_type=entry["quant_type"],
        out_features=int(entry["out_features"]),
        in_features=int(entry["in_features"]),
        symbol=entry["symbol"],
        body=entry["body"],
        deployed=deployed,
        n_tiles=int(entry["n_tiles"]),
        k_stage=int(entry["k_stage"]),
        stages=int(entry["stages"]),
        m_tiles_per_wave=int(entry["m_tiles_per_wave"]),
        threads=int(entry["threads"]),
        swizzle=int(entry["swizzle"]),
        grain=int(entry["grain"]),
        padding=int(entry["padding"]),
        a_all_k=bool(entry["a_all_k"]),
        waves_per_eu=int(entry["waves_per_eu"]),
        rows_min=int(entry.get("rows_min", 0)),
        rows_max=(None if entry.get("rows_max") is None else int(entry["rows_max"])),
        deployed_rows=tuple(int(rows) for rows in entry.get("rows", ())),
    )


def rows_from_entries(
    entries: Iterable[Mapping[str, object]], *, deployed: bool
) -> tuple[MmbKernel, ...]:
    """Return table entries as rows, failing closed on an unknown operation."""

    return tuple(_kernel(entry, deployed) for entry in entries)


def mmb_catalog() -> tuple[MmbKernel, ...]:
    """Return every catalogued MMB kernel, the deployed rows first."""

    kernels = list(rows_from_entries(_entries(CATALOG_PATH), deployed=True)) + list(
        rows_from_entries(
            [entry for path in _candidate_paths() for entry in _entries(path)],
            deployed=False,
        )
    )
    symbols = [kernel.symbol for kernel in kernels]
    if len(set(symbols)) != len(symbols):
        raise ValueError("two MMB rows name the same symbol")
    return tuple(kernels)


def mmb_table() -> Mapping[tuple[str, str, int, int], MmbKernel]:
    """Return the deployed catalog indexed by its shape key.

    A key carries several rows only when they serve disjoint batch ranges, and
    the table then holds the row that serves every batch of the shape.
    """

    kernels = [kernel for kernel in mmb_catalog() if kernel.deployed]
    table = {}
    for kernel in kernels:
        if not kernel.shape_wide:
            continue
        if kernel.key in table:
            raise ValueError(f"two MMB rows serve every batch of the key {kernel.key}")
        table[kernel.key] = kernel
    for kernel in kernels:
        if kernel.shape_wide:
            continue
        if kernel.key not in table:
            raise ValueError(
                f"{kernel.symbol} serves part of {kernel.key} only, and that key "
                "has no row for the rest of its batches"
            )
    # A partial row is by definition narrower than the shape-wide one it refines,
    # so only two partial rows can be ambiguous.
    partial = [kernel for kernel in kernels if not kernel.shape_wide]
    for index, left in enumerate(partial):
        for right in partial[index + 1 :]:
            if left.key == right.key and left.overlaps(right):
                raise ValueError(
                    f"{left.symbol} and {right.symbol} both serve batches of {left.key}"
                )
    return MappingProxyType(table)


def select_mmb_kernel(
    operation: str,
    quant_type: str,
    out_features: int,
    in_features: int,
    rows: int | None = None,
) -> MmbKernel:
    """Return the deployed MMB kernel for one key and batch, or fail closed.

    A key whose rows split the batch range resolves to the most specific row that
    serves `rows`, and without a row count it resolves to the row that serves
    every batch of the shape.
    """

    table = mmb_table()
    key = (operation, quant_type, out_features, in_features)
    if key not in table:
        known = ", ".join(f"{op} {quant} {n}x{k}" for op, quant, n, k in sorted(table))
        raise ValueError(
            f"no deployed MMB kernel for {operation} {quant_type} "
            f"N={out_features} K={in_features}. The category carries "
            f"{known or 'nothing yet'}"
        )
    if rows is None:
        return table[key]
    covering = [
        kernel
        for kernel in mmb_catalog()
        if kernel.deployed and kernel.key == key and kernel.serves(rows)
    ]
    if not covering:
        raise ValueError(
            f"no deployed MMB kernel for {operation} {quant_type} "
            f"N={out_features} K={in_features} at {rows} rows, though the shape "
            "is served at other batch sizes"
        )
    return min(covering, key=lambda kernel: (-kernel.rows_min, kernel.reach))
