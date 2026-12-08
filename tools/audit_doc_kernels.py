"""Audit the kernel column of every experiment record against the deployment.

Each `docs/experiment_hip/*.md` record ends with a results table whose `Kernel`
column names the body that produced each row. That symbol is a claim: the
record says this problem is served by this kernel. The audit re-resolves every
row through the deployment - exact key for the dense and fixed-grouped
families, the ordered routed rules for the grouped ones - and reports where the
claim and the deployment disagree.

A record is written while its campaign runs, so a disagreement is not
automatically a defect: a row can be measured before the deployment is
re-pointed. The audit exists to make the difference visible in one run, and
`--strict` turns it into a failing check for a post-campaign pass.
"""

import argparse
import re
from pathlib import Path

from tools.mmq_deployment_cases import public_deployment_cases
from tools.mmq_hip_deployment import select_hip_control, select_routed_control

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
QUANT_RE = re.compile(r"_(q\d+_\w+|iq\d+_\w+)$")
ROW_RE = re.compile(r"^\| ([^|]*)\| ([^|]*)\| ([\d.]+) \|")


def record_identity(name: str) -> tuple[str, str]:
    """Return the operation and quant type a record file covers."""

    stem = name[: -len(".md")]
    quant = QUANT_RE.search(stem)
    if quant is None:
        raise ValueError(f"{name} does not end in a quant type")
    operation = OPERATIONS.get(stem[: quant.start()])
    if operation is None:
        raise ValueError(f"{name} has no known operation")
    return operation, quant.group(1).upper()


def result_rows(path: Path) -> list[tuple[str | None, tuple[int, ...]]]:
    """Return `(kernel, numbers)` for every row of the results table."""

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
    kernel_column = "Kernel" in lines[header]
    rows = []
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        # A row label can carry parentheses of its own ("q_proj (output gate
        # fused)"), so the shape cell is the one whose parenthesis opens on a
        # digit.
        shape = next((cell for cell in cells if re.search(r"\(\s*\d", cell)), None)
        if shape is None:
            continue
        numbers = tuple(
            int(value) for value in re.findall(r"\d+", shape.split("(", 1)[1])
        )
        kernel = None
        if kernel_column:
            kernel = cells[-1].strip("`").strip()
        rows.append((kernel, numbers))
    return rows


def deployed_symbol(operation: str, quant: str, numbers: tuple[int, ...]) -> str | None:
    """Return the HIP body the deployment selects for one documented row."""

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
        return select_routed_control(
            operation, quant, case.out_features, case.in_features, case.rows, 256
        ).symbol
    try:
        return select_hip_control(operation, quant, *numbers[-3:]).symbol
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when a documented kernel is not the deployed one",
    )
    args = parser.parse_args()
    same = different = unknown = skipped = 0
    for path in sorted(DOCS.glob("*.md")):
        try:
            operation, quant = record_identity(path.name)
        except ValueError:
            continue
        problems = []
        for kernel, numbers in result_rows(path):
            if len(numbers) < 3:
                skipped += 1
                continue
            symbol = deployed_symbol(operation, quant, numbers)
            if symbol is None:
                problems.append(f"   {numbers}: no deployed control")
                unknown += 1
            elif kernel is None:
                problems.append(f"   {numbers}: no documented kernel")
                unknown += 1
            elif kernel == symbol:
                same += 1
            else:
                problems.append(f"   {numbers}: doc={kernel} deployed={symbol}")
                different += 1
        if problems:
            print(f"== {path.name} ({operation} {quant})")
            print("\n".join(problems))
    print(f"same={same} different={different} unknown={unknown} skipped={skipped}")
    if args.strict and (different or unknown):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
