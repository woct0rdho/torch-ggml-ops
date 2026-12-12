import json
from pathlib import Path

from tools.ggtensile.campaign import catalog_instances
from tools.ggtensile.equivalence import capture_structural_evidence

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = (
    ROOT / "tests" / "ggtensile" / "data" / "canonical_structural_evidence.json"
)


def _jsonable(value: object) -> dict[str, object]:
    return json.loads(json.dumps(value))


def test_catalogs_preserve_canonical_structural_evidence() -> None:
    expected: list[dict[str, object]] = json.loads(
        EVIDENCE_PATH.read_text(encoding="utf-8")
    )
    assert type(expected) is list

    actual = [
        _jsonable(capture_structural_evidence(instance).to_mapping())
        for instance in catalog_instances()
    ]

    assert actual
    assert len(actual) == len(expected)
    unmatched = []
    for record in expected:
        matches = [
            candidate
            for candidate in actual
            if candidate["KernelFamily"] == record["KernelFamily"]
            and candidate["QuantDataType"] == record["QuantDataType"]
            and candidate["Problem"] == record["Problem"]
            and candidate["ExactHash"] == record["ExactHash"]
        ]
        if len(matches) != 1:
            unmatched.append((record["KernelFamily"], record["Problem"], len(matches)))
            continue
        assert matches[0] == record

    assert not unmatched
