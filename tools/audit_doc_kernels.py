"""Audit the kernel column of every experiment record against the catalogs.

Each `docs/experiment_hip/*.md` record carries a results table whose `Kernel`
column names the body that produced each row. The audit re-resolves every row
through the canonical catalogs (`mmq:hip` and `mmb:hip`) and reports any
disagreement.
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from tools.catalogs import (
    mmq_hip_all_keys,
    select_mmb_hip_entry,
    select_mmq_hip_symbol,
    workload_for,
)
from tools.schema import MMB_HIP, MMQ_HIP, Category, Operation

DOCS = Path(__file__).resolve().parents[1] / "docs/experiment_hip"

OPERATIONS: dict[str, Operation] = {
    "grouped_mmq_fwd_fixed": Operation.BATCHED_FWD,
    "grouped_mmq_bwd_fixed": Operation.BATCHED_BWD,
    "grouped_mmq_fwd_pair": Operation.GROUPED_PAIR_FWD,
    "grouped_mmq_bwd_pair": Operation.GROUPED_PAIR_BWD,
    "grouped_mmq_fwd": Operation.GROUPED_FWD,
    "grouped_mmq_bwd": Operation.GROUPED_BWD,
    "mmq_fwd": Operation.DENSE_FWD,
    "mmq_bwd": Operation.DENSE_BWD,
}
MMB_OPERATIONS: dict[str, dict[str, Operation]] = {
    "grouped_mmb": {
        "forward": Operation.GROUPED_FWD,
        "input gradient": Operation.GROUPED_BWD,
    },
    "grouped_mmb_pair": {
        "forward": Operation.GROUPED_PAIR_FWD,
        "input gradient": Operation.GROUPED_PAIR_BWD,
    },
}
DIRECTION_HEADER = "direction"
QUANT_RE = re.compile(r"_(q\d+_\w+|iq\d+_\w+)$")


@dataclass(frozen=True)
class DocumentedRow:
    """One row of a record's results table."""

    kernel: str | None
    numbers: tuple[int, ...]
    operation: Operation | None


@dataclass(frozen=True)
class Disagreement:
    """One documented claim the catalog does not reproduce."""

    record: str
    numbers: tuple[int, ...]
    documented: str | None
    deployed: str | None

    def __str__(self) -> str:
        if self.deployed is None:
            return f"   {self.numbers}: no catalogued kernel"
        if self.documented is None:
            return f"   {self.numbers}: no documented kernel"
        return f"   {self.numbers}: doc={self.documented} catalog={self.deployed}"


@dataclass(frozen=True)
class Audit:
    """The audit of every record, as data."""

    records: tuple[str, ...]
    same: int
    problems: tuple[Disagreement, ...]


def record_family(name: str) -> tuple[str, str]:
    """Return the record's family stem and its quant type."""

    stem = name[: -len(".md")]
    quant = QUANT_RE.search(stem)
    if quant is None:
        raise ValueError(f"{name} does not end in a quant type")
    return stem[: quant.start()], quant.group(1).upper()


def record_identity(name: str) -> tuple[Category, Operation | None, str]:
    """Return the category, operation and quant type a record file covers."""

    family, quant_type = record_family(name)
    if family in MMB_OPERATIONS:
        return MMB_HIP, None, quant_type
    operation = OPERATIONS.get(family)
    if operation is None:
        raise ValueError(f"{name} has no known operation")
    return MMQ_HIP, operation, quant_type


def _shape(cells: list[str]) -> tuple[int, ...] | None:
    for cell in cells:
        if re.search(r"\(\s*\d", cell):
            return tuple(
                int(value) for value in re.findall(r"\d+", cell.split("(", 1)[1])
            )
    return None


def result_rows(path: Path) -> list[DocumentedRow]:
    """Return one entry per row of the record's results table."""

    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(
        (
            index
            for index, line in enumerate(lines)
            if line.startswith("|") and "TFLOPS" in line
        ),
        None,
    )
    if header is None:
        return []
    columns = [
        column.strip().lower() for column in lines[header].strip().strip("|").split("|")
    ]
    has_kernel = any("kernel" in column for column in columns)
    direction_column = next(
        (index for index, column in enumerate(columns) if DIRECTION_HEADER in column),
        None,
    )
    operations = MMB_OPERATIONS.get(record_family(path.name)[0], {})
    rows = []
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        numbers = _shape(cells)
        if numbers is None:
            continue
        kernel = cells[-1].strip("`").strip() if has_kernel else None
        operation = None
        if direction_column is not None:
            operation = operations.get(cells[direction_column].lower())
        rows.append(DocumentedRow(kernel, numbers, operation))
    return rows


def catalog_symbol(
    category: Category,
    operation: Operation | None,
    quant: str,
    numbers: tuple[int, ...],
) -> str | None:
    """Return the kernel the catalog selects for one documented row."""

    if operation is None:
        return None
    if category == MMB_HIP:
        rows, out_features, in_features = numbers[-3:]
        try:
            return select_mmb_hip_entry(
                operation, quant, out_features, in_features, rows
            ).symbol
        except ValueError:
            return None
    if operation.is_routed:
        rows, out_features, in_features = numbers[-3:]
        candidates = [
            key
            for key in mmq_hip_all_keys()
            if key.operation is operation
            and key.quant_type == quant
            and key.rows == rows
            and {key.out_features, key.in_features} == {out_features, in_features}
        ]
        matches = [
            key
            for key in candidates
            if (key.out_features, key.in_features) == (out_features, in_features)
        ] or candidates
        if len(matches) != 1:
            return None
        key = matches[0]
        experts = workload_for(
            operation, quant, key.out_features, key.in_features
        ).experts
        return select_mmq_hip_symbol(
            operation,
            quant,
            key.rows,
            key.out_features,
            key.in_features,
            route_entries=experts,
        )
    rows, out_features, in_features = numbers[-3:]
    groups = (
        workload_for(operation, quant, out_features, in_features).groups
        if operation.is_batched
        else 1
    )
    try:
        return select_mmq_hip_symbol(
            operation, quant, rows, out_features, in_features, groups=groups
        )
    except ValueError:
        return None


def audit() -> Audit:
    """Return the audited records, the agreements and the disagreements."""

    records = []
    problems = []
    same = 0
    for path in sorted(DOCS.glob("*.md")):
        category, operation, quant = record_identity(path.name)
        rows = result_rows(path)
        if not rows:
            continue
        records.append(path.name)
        for row in rows:
            if len(row.numbers) < 3:
                continue
            symbol = catalog_symbol(
                category, row.operation or operation, quant, row.numbers
            )
            if symbol is not None and row.kernel is not None and row.kernel == symbol:
                same += 1
            else:
                problems.append(
                    Disagreement(path.name, row.numbers, row.kernel, symbol)
                )
    return Audit(tuple(records), same, tuple(problems))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when a documented kernel is not the catalogued one",
    )
    args = parser.parse_args()

    result = audit()
    for record in sorted({problem.record for problem in result.problems}):
        print(f"== {record}")
        for problem in result.problems:
            if problem.record == record:
                print(problem)
    print(
        f"records={len(result.records)} same={result.same} problems={len(result.problems)}"
    )
    if args.strict and result.problems:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
