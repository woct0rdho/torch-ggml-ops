"""Every header under `csrc/` is self-contained and guarded."""

import os
import shutil
from pathlib import Path

from tools.check_headers import (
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


def test_configuration_fragments_exist() -> None:
    names = {relative(path) for path in sources()}
    assert set(CONFIGURATION_FRAGMENTS) <= names


def test_every_source_is_a_self_contained_translation_unit() -> None:
    hipcc = Path(shutil.which("hipcc") or "")
    assert compile_problems(hipcc.resolve(), jobs=os.cpu_count() or 1) == []
