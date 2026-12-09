"""A record's kernel column is a claim the deployment has to reproduce.

The audit resolves every results-table row through the deployment - exact key,
routed rules, or the MMB category - so a record that names a body the
deployment no longer selects fails here instead of going unnoticed.
"""

from tools.audit_doc_kernels import DOCS, audit, result_rows


def test_every_documented_kernel_is_the_deployed_one() -> None:
    result = audit()
    assert result.records, "the audit read no records at all"
    assert result.same, "the audit matched no row"
    assert result.problems == (), "\n".join(str(problem) for problem in result.problems)


def test_every_record_with_a_direction_column_is_audited() -> None:
    """A record whose family the audit does not know is skipped in silence."""

    recorded = set(audit().records)
    with_directions = {
        path.name
        for path in sorted(DOCS.glob("*.md"))
        if any(row.operation for row in result_rows(path))
    }
    assert with_directions <= recorded
