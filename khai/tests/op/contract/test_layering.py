# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import boundaries, checked on source (KHAI-232: khai.op is the standalone GPU-operation package).

* The packs never import the host or the composing packages (khai.harness, khai_integrations, khai_apps): they
  read every shared shape from khai.core.cv, and the host reaches them only as Jobs in the operation container.
* There is no in-process route from a host into the packs: the operation container is the only one.
* The heavy GPU libraries are lazy outside the model stack: ``torch``, ``pytorch_lightning``, ``transformers``,
  ``onnx``, ``tensorrt`` and ``onnxruntime`` are imported inside functions, never at module level (the import
  contracts in ``pyproject.toml`` cover the same rule for the whole dependency graph).
* No file names a forbidden package in a string literal: module-name strings are another way to import.
"""
import ast
import re
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[3]
ROOT = SRC / "op"
OUTSIDE = ("khai.harness", "khai.integrations", "khai.apps")
HEAVY = ("torch", "pytorch_lightning", "transformers", "onnx", "tensorrt", "onnxruntime")
GEAR_PACKAGES = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")   # forbidden names at word boundaries


def imports(path):
    parts = ["khai", *path.relative_to(SRC).with_suffix("").parts]
    package = parts[:-1]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - node.level + 1]
                yield ".".join(base + ([node.module] if node.module else []))
            else:
                yield node.module


def matches(module, prefixes):
    return bool(module) and any(module == p or module.startswith(p + ".") for p in prefixes)


def _string_literals(path):
    """Every string constant that is not a docstring (module, class or function)."""
    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and \
           isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and \
           isinstance(node.body[0].value.value, str):
            docstrings.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.value


def _forbidden_names(path):
    """The package names a runtime file must not use in a string literal (the import rule's forbidden
    names plus the gear packages — the runtime never names a stack)."""
    return set(OUTSIDE) | set(HEAVY) | set(GEAR_PACKAGES)


class LayeringTests(unittest.TestCase):
    def test_the_packs_import_no_host_or_composing_package(self):
        offenders = [f"{p.relative_to(SRC)}: {m}" for p in sorted(ROOT.rglob("*.py")) for m in imports(p) if matches(m, OUTSIDE)]
        self.assertEqual(offenders, [])

    def test_src_holds_only_the_operation_package(self):
        """``khai/op`` is the ``khai.op`` package; no other distribution lives inside it."""
        self.assertTrue((ROOT / "__init__.py").is_file())
        self.assertFalse(any(p.name.endswith((".dist-info", ".egg-info")) for p in ROOT.rglob("*")))

    def test_there_is_no_in_process_service(self):
        self.assertFalse((ROOT / "service").exists())

    def test_heavy_imports_stay_inside_functions_outside_the_model_stack(self):
        """``import torch`` and friends appear only inside a function (indented): only the model stack
        imports them at module level."""
        offenders = []
        for path in sorted(ROOT.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, (ast.Import, ast.ImportFrom)) and node.col_offset == 0:
                    module = node.names[0].name if isinstance(node, ast.Import) else node.module
                    if matches(module, HEAVY):
                        offenders.append(f"{path.relative_to(SRC)}: {module}")
        self.assertEqual(offenders, [])

    def test_no_string_literal_names_a_forbidden_package(self):
        offenders = []
        for path in sorted(ROOT.rglob("*.py")):
            for literal in _string_literals(path):
                for name in _forbidden_names(path):
                    # a package name at a word boundary, not preceded by a dot (a ``.onnx`` file
                    # extension is a filename, not the ``onnx`` package)
                    if re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", literal):
                        offenders.append(f"{path.relative_to(SRC)}: {name!r} in {literal[:60]!r}")

    def test_the_runtime_core_names_no_stack_by_path_or_dotted_name(self):
        """No string in a runtime file names a gear package — the word boundaries keep
        ``_job_data``-style identifiers out."""
        offenders = []
        pattern = re.compile(r"(?<![\w])(" + "|".join(GEAR_PACKAGES) + r")(?![\w])")
        for path in sorted(ROOT.rglob("*.py")):
            for literal in _string_literals(path):
                if pattern.search(literal):
                    offenders.append(f"{path.relative_to(SRC)}: {literal[:80]!r}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
