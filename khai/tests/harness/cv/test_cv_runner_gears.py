# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's gear packages: builders match the core catalog's gears and gears stay separated."""

import ast
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError
from khai.harness.cv.runner import gears


def _packages():
    """Every rules package, common first, then the gears."""
    return [pkg for packages in gears.gears_by_name().values() for pkg in packages]



def test_a_gear_package_never_imports_another_gear_package():
    names = {pkg.__name__.rsplit(".", 1)[-1] for pkg in _packages()}
    for package in _packages():
        root = Path(package.__file__).parent
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                imported = getattr(node, "module", "") or ""
                allowed = {package.__name__.rsplit(".", 1)[-1], "common"}
                others = {
                    name
                    for name in names - allowed
                    if f"gears.{name}" in imported
                    or any(
                        f"gears.{name}" in alias.name
                        for alias in getattr(node, "names", [])
                    )
                }
                assert not others, f"{path.name} imports {sorted(others)}"



def test_merge_rejects_a_key_given_by_two_packages(monkeypatch):
    first, second = SimpleNamespace(STEPS={"x": 1}), SimpleNamespace(STEPS={"x": 2})
    first.__name__, second.__name__ = "pkg_a", "pkg_b"
    monkeypatch.setattr(gears, "packages", lambda: (first, second))
    gears._merged.cache_clear()
    with pytest.raises(ImportError, match="x"):
        gears.steps()
    gears._merged.cache_clear()



def _fails_not_implemented(fn):
    try:
        fn(SimpleNamespace(slots={}), "i", {})
    except KhaiError as e:
        return e.code == ErrorCode.NOT_IMPLEMENTED
    except Exception:
        return False
    return False


def test_gear_packages_only_import_the_allowed_harness_and_stdlib():
    allowed = {
        "khai.harness.cv.documents", "khai.harness.cv.errors",
        "khai.harness.cv.runner.engine", "khai.harness.cv.runner.engine.components",
        "khai.harness.cv.registries.packaged", "khai.harness.cv.runner.gears.common",
    }
    banned_roots = {"numpy", "torch", "PIL", "scipy", "cv2"}
    for package in gears.packages():
        if package.GEAR is None:
            continue
        root = Path(package.__file__).parent
        for path in root.rglob("*.py"):
            extra = set()
            # data gear may read mining params (until the gear sessions are generic, RF3)
            if package.GEAR.value == "data_gear" and path.name in {"steps.py", "iteration.py"}:
                extra = {"khai.harness.cv.runner.mining"}
            for node in ast.walk(ast.parse(path.read_text())):
                names = set()
                if isinstance(node, ast.Import):
                    names = {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    names = {node.module or ""}
                for name in names:
                    top = name.split(".")[0]
                    assert top not in banned_roots, f"{path.name} imports {name}"
                    is_op = name == "khai.op" or name.startswith("khai.op.")
                    assert not is_op, f"{path.name} imports {name}"
                    if name.startswith("khai.harness"):
                        ok = name in extra or any(
                            name == a or name.startswith(a + ".") for a in allowed
                        ) or name.startswith(package.__name__)
                        assert ok, f"{path.name} imports {name}"


def test_nothing_outside_gears_names_a_gear_package():
    root = Path(gears.__file__).parents[2]
    for path in root.rglob("*.py"):
        if "gears" in path.parts:
            continue
        text = path.read_text()
        gear_path = re.search(r"\bkhai[\w.]*\.gear\b", text)
        assert ".rules" not in text and not gear_path and "gears.data_gear" not in text, path


def test_importing_a_rules_package_first_never_cycles():
    """A ``khai.gears`` package imported before ``gears`` must not re-enter its own entry-point load
    (the gears tables are built on first use, not at import)."""
    for entry in importlib.metadata.entry_points(group=gears.ENTRY_POINT_GROUP):
        code = (
            f"import {entry.value}\n"
            "from khai.harness.cv.runner import gears\n"
            f"assert any(p.__name__ == {entry.value!r} for p in gears.packages())\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_the_runner_loads_no_rules_package():
    """``import khai.harness.cv.runner`` alone imports no ``khai.gears`` module."""
    code = (
        "import sys\n"
        "import khai.harness.cv.runner\n"
        "import importlib.metadata\n"
        "for e in importlib.metadata.entry_points(group='khai.gears'):\n"
        "    assert e.value not in sys.modules, e.value\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_installed_adds_a_rules_package_for_the_block():
    package = SimpleNamespace(
        __name__="fake_rules",
        GEAR=SimpleNamespace(name="fake_gear"),
        STEPS={"fake_step": object()},
        PREPARE={},
        DEFAULTS={},
        register=lambda registry: None,
    )
    with gears.installed(package):
        assert "fake_step" in gears.steps()
        assert package in gears.packages()
    assert "fake_step" not in gears.steps()
    assert package not in gears.packages()
