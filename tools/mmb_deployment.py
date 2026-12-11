"""The deployed prepacked rows, read from the catalog file.

`tools/configs/mmb_catalog.json` is the source of truth for the category. The
bundle generator turns its rows into the native deployment records, the build
turns them into artifacts, and `tests/test_mmb_kernels.py` checks that the
generated tables are a fresh render of this file.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

from tools.mmb_kernels import rows_from_entries

if TYPE_CHECKING:  # The category imports nothing from here, so it stays lazy.
    from tools.mmb_kernels import MmbKernel

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "tools/configs/mmb_catalog.json"


def catalog_entries(path: Path = CATALOG_PATH) -> tuple[dict, ...]:
    """Return one catalog file's deployed entries, in file order."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise TypeError(f"{path.name} carries no entries list")
    return tuple(entries)


def deployed_rows(path: Path = CATALOG_PATH) -> tuple["MmbKernel", ...]:
    """Return the catalog's deployed rows as the category's own objects."""

    return rows_from_entries(catalog_entries(path), deployed=True)
