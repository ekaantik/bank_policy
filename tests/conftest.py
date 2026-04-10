"""Pytest workspace-local temp and cache setup for Windows-friendly runs."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
_TMP_ROOT = _ROOT / "tests" / ".pytest_sandbox"
_TMP_DIR = _TMP_ROOT / "tmp"
_CACHE_DIR = _TMP_ROOT / "cache"


def pytest_configure(config):
    """Keep pytest scratch paths inside the workspace."""
    _TMP_DIR.mkdir(parents=True, exist_ok=True)
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    os.environ["TMP"] = str(_TMP_DIR)
    os.environ["TEMP"] = str(_TMP_DIR)
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(_TMP_DIR))
    tempfile.tempdir = str(_TMP_DIR)
