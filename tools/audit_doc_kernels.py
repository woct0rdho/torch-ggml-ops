"""Audit the kernel column of every experiment record against the deployment.

Each `docs/experiment_hip/*.md` record carries a results table whose `Kernel`
column names the body that produced each row. That symbol is a claim: the record
says this problem is served by this kernel. The audit re-resolves every row
through the deployment - the exact key for the dense and fixed-grouped families,
the ordered routed rules for the grouped ones, and the MMB category for the
prepacked records - and reports where the claim and the deployment disagree.

A record also names an operation, and one record can cover several: the MMB
record carries both directions in one table and a `MMB direction` column says
which, so the row's direction cell picks the operation.

A record is written while its campaign runs, so a disagreement is not
automatically a defect: a row can be measured before the deployment is
re-pointed. The audit exists to make the difference visible in one run, and
`--strict` turns it into a failing check for a post-campaign pass. The pytest
wrapper is `tests/test_doc_kernels.py`.
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from tools.mmb_kernels import select_mmb_kernel
from tools.mmq_deployment_cases import public_deployment_cases
from tools.mmq_hip_deployment import select_hip_kernel, select_routed_kernel

DOCS = Path(__file__).resolve().parents[1] / "docs/experiment_hip"

# Record stem -> operation. The routed families carry the projection count in
# their table shape cell, so they are resolved from the routed rules.
OPERATIONS = {
    "grouped_mmq_fwd_fixed": "FixedGroupedForward",
    "grouped_mmq_bwd_fixed": "FixedGroupedBackward",
    "grouped_mmq_fwd_pair": "GroupedForwardPair",
    "grouped_mmq_bwd_pair": "GroupedBackwardPair",
    "grouped_mmq_fwd": "GroupedForward",
    "grouped_mmq_bwd": "GroupedBackward",
    "mmq_fwd": "OrdinaryForward",
    "mmq_bwd": "OrdinaryBackward",
}
ROUTED = {
    "GroupedForward",
    "GroupedForwardPair",
    "GroupedBackward",
    "GroupedBackwardPair",
}
# The MMB records cover both directions in one table, and the paired record's
# table names the paired operations.
MMB_OPERATIONS = {
    "grouped_mmb": {
        "forward": "GroupedForward",
        "input gradient": "GroupedBackward",
    },
    "grouped_mmb_pair": {
        "forward": "GroupedForwardPair",
        "input gradient": "GroupedBackwardPair",
    },
}
DIRECTION_HEADER = "direction"
QUANT_RE = re.compile(r"_(q\d+_\w+|iq\d+_\w+)$")


@dataclass(frozen=True)
class DocumentedRow:
    """One row of a record's results table."""

    kernel: str | None
    numbers: tuple[int, ...]
    operation: str | None


@dataclass(frozen=True)
class Audit:
    """The audit of every record, as data."""

    records: tuple[str, ...]
    same: int
    problems: tuple["Disagreement", ...]


@dataclass(frozen=True)
class Disagreement:
    """One documented claim the deployment does not reproduce."""

    record: str
    numbers: tuple[int, ...]
    documented: str | None
    deployed: str | None

    def __str__(self) -> str:
        if self.deployed is None:
            return f"   {self.numbers}: no deployed kernel"
        if self.documented is None:
            return f"   {self.numbers}: no documented kernel"
        return f"   {self.numbers}: doc={self.documented} deployed={self.deployed}"


def record_family(name: str) -> tuple[str, str]:
    """Return the record's family and its quant type."""

    stem = name[: -len(".md")]
    quant = QUANT_RE.search(stem)
    if quant is None:
        raise ValueError(f"{name} does not end in a quant type")
    return stem[: quant.start()], quant.group(1).upper()


def record_identity(name: str) -> tuple[str, str | None, str]:
    """Return the category, operation and quant type a record file covers.

    The operation is `None` when the record's table names it per row.
    """

    family, quant_type = record_family(name)
    if family in MMB_OPERATIONS:
        return "mmb", None, quant_type
    operation = OPERATIONS.get(family)
    if operation is None:
        raise ValueError(f"{name} has no known operation")
    return "hip", operation, quant_type


def _shape(cells: list[str]) -> tuple[int, ...] | None:
    # A row label can carry parentheses of its own ("q_proj (output gate
    # fused)"), so the shape cell is the one whose parenthesis opens on a digit.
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


def deployed_symbol(
    category: str, operation: str | None, quant: str, numbers: tuple[int, ...]
) -> str | None:
    """Return the kernel the deployment selects for one documented row."""

    if operation is None:
        return None
    if category == "mmb":
        rows, out_features, in_features = numbers[-3:]
        try:
            # The MMB category splits a key's batch range across rows, so the
            # documented row count picks the row exactly as the launch does.
            return select_mmb_kernel(
                operation, quant, out_features, in_features, rows
            ).symbol
        except ValueError:
            return None
    if operation in ROUTED:
        rows, out_features, in_features = numbers[-3:]
        candidates = [
            case
            for case in public_deployment_cases()
            if case.operation == operation
            and case.quant_type == quant
            and case.rows == rows
            and {case.out_features, case.in_features} == {out_features, in_features}
        ]
        # A family can carry both orientations of the same shapes (the Q2_0 gate
        # and down projections are transposes of each other), so the documented
        # orientation wins and the tolerant match is only a fallback.
        matches = [
            case
            for case in candidates
            if (case.out_features, case.in_features) == (out_features, in_features)
        ] or candidates
        if len(matches) != 1:
            return None
        case = matches[0]
        return select_routed_kernel(
            operation, quant, case.out_features, case.in_features, case.rows, 256
        ).symbol
    try:
        return select_hip_kernel(operation, quant, *numbers[-3:]).symbol
    except ValueError:
        return None


def audit() -> Audit:
    """Return the audited records, the agreements and the disagreements."""

    records = []
    problems = []
    same = 0
    for path in sorted(DOCS.glob("*.md")):
        try:
            category, operation, quant = record_identity(path.name)
        except ValueError:
            continue
        rows = result_rows(path)
        if not rows:
            continue
        records.append(path.name)
        for row in rows:
            if len(row.numbers) < 3:
                continue
            symbol = deployed_symbol(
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
        help="exit non-zero when a documented kernel is not the deployed one",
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
