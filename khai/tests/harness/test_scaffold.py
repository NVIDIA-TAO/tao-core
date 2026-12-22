# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks source/package boundaries, not feature completeness."""

import ast
import importlib
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # khai/: the project root and the `khai` package
PACKAGE = ROOT / "harness"
# `khai` is the root package: it holds only the distribution version.
ALLOWED = {"khai", "khai.harness", "khai.core"}


def imported_names(node):
    """The absolute module names an import statement names; ``from khai import x`` names ``khai.x``."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        if node.module == "khai":
            return [f"khai.{alias.name}" for alias in node.names]
        return [node.module or ""]
    return []


def khai_package(name):
    """The khai package (``khai.core``, ...) a module name belongs to; None outside the distribution.

    The root's ``khai.__version__`` (the distribution version) belongs to the root, ``khai``.
    """
    parts = name.split(".")
    if parts[0] != "khai":
        return None
    if len(parts) == 1 or parts[1] == "__version__":
        return "khai"
    return ".".join(parts[:2])


class ScaffoldTests(unittest.TestCase):
    def test_generic_execution_imports_without_loading_cv(self):
        # Check transitive imports in a fresh interpreter, independent of test collection order.
        source = """
import sys
from khai.harness.agents import definitions
from khai.harness.context import builder
from khai.harness import skills
from khai.harness.tools import dispatcher, loop, registry, sandbox
loaded = [name for name in sys.modules if name.startswith(("khai.core.cv", "khai.harness.cv"))]
if loaded:
    raise AssertionError(loaded)
"""
        subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT.parent, check=True)

    def test_import_boundaries(self):
        for path in PACKAGE.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                for name in imported_names(node):
                    package = khai_package(name)
                    if package is not None:
                        self.assertIn(package, ALLOWED, f"{path} imports forbidden package {name}")
                    self.assertNotIn(
                        name.split(".")[0], {"torch", "tensorflow"},
                        f"Host/core code imports GPU runtime: {path}",
                    )

    def test_scaffold_modules_import_without_optional_providers(self):
        for path in PACKAGE.rglob("*.py"):
            parts = ["khai", *path.relative_to(ROOT).with_suffix("").parts]
            if parts[-1] == "__init__":
                parts.pop()
            importlib.import_module(".".join(parts))


if __name__ == "__main__":
    unittest.main()
