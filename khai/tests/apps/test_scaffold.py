# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks source/package boundaries, not feature completeness."""

import ast
import importlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # khai/: the project root and the `khai` package
PACKAGE = ROOT / "apps"
# khai.cv is deliberately absent: GPU operations run in the worker image and the host reads
# only the shared contracts in khai.core. `khai` is the root package: it holds only the distribution version.
ALLOWED = {'khai', 'khai.apps', 'khai.core', 'khai.harness', 'khai.integrations'}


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

    def test_the_worker_listener_transport_is_a_declared_dependency(self):
        """The gateway binds the worker listener at startup, so this cannot be an extra to add later.

        Without it `gateway serve` fails with `missing_compute_dependency` instead of serving, so
        both halves matter: the manifest must request it and the environment must actually have it.
        """
        manifest = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertRegex(manifest, r'(?m)^apps = \[.*"khai\[[^\]]*\bcompute\b')
        self.assertRegex(manifest, r'(?m)^compute = \[.*"websockets')  # the transport is in that extra
        importlib.import_module("websockets")

    def test_the_storage_check_sdk_is_a_declared_dependency(self):
        """`khai storage check` builds an S3 client, so boto3 must come with the application."""
        manifest = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertRegex(manifest, r'(?m)^apps = \[.*"khai\[[^\]]*\bs3\b')
        importlib.import_module("boto3")

    def test_the_openshell_sdk_is_optional_and_of_one_version(self):
        """Who installs it decides that agents run scripts on the host, so nothing else brings it along
        (`uv sync` installs the dev group). Their sandboxes are made of types that are private to the SDK, so
        another version may not have them."""
        manifest = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertRegex(manifest, r'(?m)^sandbox = \["openshell==[0-9.]+; ')
        self.assertNotRegex(manifest, r"(?m)^[\w-]+ = \[.*khai\[[^\]]*\bsandbox\b")

    def test_compaction_does_not_require_a_tokenizer_extra(self):
        """Approximate context counting must remain available in the base gateway install."""
        manifest = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertNotRegex(manifest, r"(?m)^compaction\s*=")
        self.assertNotRegex(manifest, r"(?m)^apps = \[.*\btokenizer\b")


if __name__ == "__main__":
    unittest.main()
