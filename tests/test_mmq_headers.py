"""Every header under `csrc/` is self-contained and guarded.

The compile half of this is `tools.check_mmq_headers.compile_problems`, which
the documented `python -m tools.check_mmq_headers` command also drives. The pure
half is cheap enough to run on every session.
"""

import os
import shutil
from pathlib import Path

import pytest

from tools.check_mmq_headers import (
    CONFIGURATION_FRAGMENTS,
    compile_problems,
    missing_include_guard,
    relative,
    sources,
    unresolved_includes,
)


def test_every_header_is_guarded() -> None:
    assert missing_include_guard() == []


def test_every_quoted_include_resolves() -> None:
    assert unresolved_includes() == []


def test_the_configuration_fragments_are_the_vendored_mmq_templates() -> None:
    names = {relative(path) for path in sources()}
    assert set(CONFIGURATION_FRAGMENTS) <= names


@pytest.mark.skipif(shutil.which("hipcc") is None, reason="hipcc is required")
def test_every_source_is_a_self_contained_translation_unit() -> None:
    hipcc = Path(shutil.which("hipcc") or "")
    assert compile_problems(hipcc.resolve(), jobs=os.cpu_count() or 1) == []
