"""Every header under `csrc/` is self-contained and guarded."""

import os
import shutil
from pathlib import Path

from tools.check_headers import (
    compile_problems,
    missing_include_guard,
    unresolved_includes,
)


def test_every_header_is_guarded() -> None:
    assert missing_include_guard() == []


def test_every_quoted_include_resolves() -> None:
    assert unresolved_includes() == []


def test_every_source_is_a_self_contained_translation_unit() -> None:
    hipcc = Path(shutil.which("hipcc") or "")
    assert compile_problems(hipcc.resolve(), jobs=os.cpu_count() or 1) == []
