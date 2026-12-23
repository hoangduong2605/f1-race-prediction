"""Tests that read the local data (data/processed, data/features) are skipped where it
is absent, e.g. on GitHub Actions: the raw caches are not in the repository."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HAS_DATA = (ROOT / "data" / "processed" / "sessions.parquet").exists() and not os.environ.get("F1PRED_NO_DATA")
NO_DATA_NEEDED = {"test_models_units.py", "test_app.py"}


def pytest_collection_modifyitems(config, items):
    if HAS_DATA:
        return
    skip = pytest.mark.skip(reason="needs the local data in data/processed (not in the repository)")
    for item in items:
        if Path(str(item.fspath)).name not in NO_DATA_NEEDED:
            item.add_marker(skip)
