# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's gear packages: the built-in ones load without any gear repository, builders match the
core catalog's gears and gears stay separated."""

import ast
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.core.cv.vocab import ErrorCode
from khai.core.cv.workflows.steps import steps as catalog_steps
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
        # DEFT's fixed rules, which the steps of the workflow engine use as well
        "khai.harness.cv.deft.best", "khai.harness.cv.deft.routing", "khai.harness.cv.deft.rows",
        # the draws of the search for training settings: the same
        "khai.harness.cv.hpo.sampler",
    }
    # the host needs no numeric, model or GPU library (the deployment steps never name TensorRT/pycuda)
    banned_roots = {"numpy", "torch", "PIL", "scipy", "cv2", "tensorrt", "pycuda"}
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


def test_the_built_in_gear_packages_load_after_common():
    assert [package.__name__ for package in gears.packages()] == [
        "khai.harness.cv.runner.gears.common",
        *(f"khai.harness.cv.runner.gears.{name}" for name in gears.BUILT_IN),
    ]
    assert gears.BUILT_IN == ("data_gear", "hpo_gear", "model_gear")


def test_an_installed_khai_gears_entry_point_is_not_read(tmp_path, monkeypatch):
    """A distribution that publishes a ``khai.gears`` entry point (the gear repositories did) adds
    no rules package: its target is never loaded and the tables stay the built-in ones."""
    dist = tmp_path / "other_gear-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: other-gear\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text("[khai.gears]\ndata_gear = no_such_module.gear\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert [entry.name for entry in importlib.metadata.entry_points(group="khai.gears")] == ["data_gear"]
    gears.reset()
    try:
        assert [package.__name__.rsplit(".", 1)[-1] for package in gears.packages()] == [
            "common", *gears.BUILT_IN
        ]
        assert "mine" in gears.steps()
    finally:
        gears.reset()


def test_importing_a_rules_package_first_never_cycles():
    """A gear package imported before ``gears`` must not re-enter the package load (the gears
    tables are built on first use, not at import)."""
    for name in gears.BUILT_IN:
        module = f"khai.harness.cv.runner.gears.{name}"
        code = (
            f"import {module}\n"
            "from khai.harness.cv.runner import gears\n"
            f"assert any(p.__name__ == {module!r} for p in gears.packages())\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_the_runner_loads_no_rules_package():
    """``import khai.harness.cv.runner`` alone imports no gear rules package."""
    code = (
        "import sys\n"
        "import khai.harness.cv.runner\n"
        "from khai.harness.cv.runner import gears\n"
        "for name in gears.BUILT_IN:\n"
        "    module = 'khai.harness.cv.runner.gears.' + name\n"
        "    assert module not in sys.modules, module\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_each_packages_steps_are_the_core_step_types_of_that_gear():
    catalog = catalog_steps()
    for gear_name, packages in gears.gears_by_name().items():
        expected = {
            name
            for name, step_type in catalog.items()
            if (str(step_type.gear) if step_type.gear else None)
            == (gear_name.value if gear_name else None)
        }
        assert {name for pkg in packages for name in pkg.STEPS} == expected, gear_name
    assert set(catalog) == set(gears.steps())


def test_a_step_type_without_a_builder_is_not_built(monkeypatch):
    monkeypatch.delitem(gears.steps(), "mine")
    with pytest.raises(KhaiError) as raised:
        gears.builder("mine")(object(), "i1_mine", {})
    assert raised.value.code == ErrorCode.NOT_IMPLEMENTED
    assert "mine" in str(raised.value)


def test_every_catalog_step_type_has_a_builder_in_at_most_one_package():
    seen = {}
    for pkg in gears.packages():
        for name in pkg.STEPS:
            assert name not in seen, f"{name} in {seen[name]} and {pkg.__name__}"
            seen[name] = pkg.__name__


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
