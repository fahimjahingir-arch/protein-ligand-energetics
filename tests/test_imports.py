"""Every package module must import under the declared dependencies alone.

This exists because of a real CI failure: `plenergetics.curate` imported pandas while
pyproject declared it only as an optional extra, so a fresh install collected
`tests/test_curate.py` and died on `import pandas` - an error that points at a test file rather
than at the packaging mistake behind it. Importing every module in one place turns that into a
single, obvious failure.
"""
from __future__ import annotations

import importlib
import pkgutil

import pytest

import plenergetics

MODULES = sorted(
    m.name for m in pkgutil.iter_modules(plenergetics.__path__)
    if not m.ispkg and not m.name.startswith("_")
)


def test_the_package_has_modules_to_check():
    """Guard the guard: a glob that silently matches nothing proves nothing."""
    assert len(MODULES) >= 5, MODULES


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"plenergetics.{name}")
