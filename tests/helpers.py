"""Shared helpers for the tests."""
from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path

import config


def temp_paths(tmp: Path, *, virtual: bool = True) -> config.DataPaths:
    """DataPaths pointing into a temporary folder (so tests never touch real data)."""
    src = "virtual" if virtual else "arduino"
    return config.DataPaths(src, tmp / "data" / "data.csv", tmp / "data" / "events.csv", tmp / "res" / "pred.csv",
                            tmp / "res" / "models", tmp / "res" / "graphs", False)


def wait_for(predicate, timeout: float = 6.0, step: float = 0.02) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


_MISSING = object()


@contextlib.contextmanager
def fake_modules(mapping: dict):
    """Temporarily put fake modules into sys.modules - touching ONLY those names.
    (mock.patch.dict(sys.modules, ...) would also delete anything imported meanwhile, e.g. numpy parts.)"""
    saved = {name: sys.modules.get(name, _MISSING) for name in mapping}
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for name, old in saved.items():
            if old is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
