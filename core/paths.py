"""Where Peter keeps its runtime data.

Everything Peter writes at runtime (memory stores, events, journals, snapshots, caches,
audit logs) lives under one data root: ``PETER_DATA_DIR`` if set, else ``./data``.
The test suite points it at a temporary folder so tests never touch real user data.
"""
from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("PETER_DATA_DIR") or "data")


def data_path(*parts: str) -> Path:
    return data_dir().joinpath(*parts)
