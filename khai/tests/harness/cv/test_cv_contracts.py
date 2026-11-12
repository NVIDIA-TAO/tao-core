# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundaries of the host-side CV (``khai.harness.cv``: planner, runner, registries), checked on
source.

* They never import the khai.cv operation package (``khai.cv``) or numpy, torch, PIL, scipy or
  OpenCV: they read numbers and metadata and decide; every operation on data or a model is a Job.
* The runner never imports the planner; the planner never imports the runner and holds no Job handle
  (the execution port, ``khai.core.cv.container``); the registries and the context import neither.
* Every default of the host's sections of ``khai/core/cv/defaults.yaml`` is read somewhere in
  ``khai.harness.cv`` or ``khai.core.cv`` (no dead configuration); the worker's sections are checked in
  khai.cv.
* No module compares a value against a string literal that is a vocabulary member.
"""

import ast
import unittest
from enum import Enum
from pathlib import Path

import khai.core.cv as core_cv
import khai.harness.cv as cv
from khai.core.cv import vocab
from khai.core.cv.defaults import load

ROOT = Path(cv.__file__).resolve().parent
PACKAGE = "khai.harness.cv"
# Every part of khai.harness.cv.
PARTS = (
    "planner",
    "runner",
    "registries",
    "__init__.py",
    "context.py",
    "errors.py",
    "ids.py",
    "documents.py",
)
COMPUTE = ("numpy", "torch", "PIL", "scipy", "cv2", "khai.cv")
# part -> the modules it never imports
RULES = {
    **{part: COMPUTE for part in PARTS},
    "runner": (*COMPUTE, f"{PACKAGE}.planner"),
    "planner": (*COMPUTE, f"{PACKAGE}.runner", "khai.core.cv.container"),
    "registries": (*COMPUTE, f"{PACKAGE}.runner", f"{PACKAGE}.planner"),
    "context.py": (*COMPUTE, f"{PACKAGE}.runner", f"{PACKAGE}.planner"),
}
# runner.environment keys only the worker reads (its own probes); the host reads the rest.
WORKER_READ = {"probe_timeout_s", "selfcheck_timeout_s", "error_tail_chars"}
# Limits the CV agent's stage outcome (KHAI-243) reads once it takes them from the defaults.
EXTRACT_READS = {"report_error_chars", "report_metrics"}
VOCABULARY = {
    member.value
    for value in vars(vocab).values()
    if isinstance(value, type) and issubclass(value, Enum) and value is not vocab.Name
    for member in value
}


def modules(part):
    """Every module of one part (a package folder or a module file)."""
    path = ROOT / part
    return sorted(path.rglob("*.py")) if path.is_dir() else [path]


def imports(path):
    parts = [
        PACKAGE.split(".")[0],
        *PACKAGE.split(".")[1:],
        *path.relative_to(ROOT).with_suffix("").parts,
    ]
    package = parts[:-1]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                yield ".".join(base + ([node.module] if node.module else []))
            else:
                yield node.module


def matches(module, prefixes):
    return bool(module) and any(module == p or module.startswith(p + ".") for p in prefixes)


def leaves(value, path=()):
    for key, item in value.items():
        if isinstance(item, dict) and key not in {
            "budget_splits",
            "requirements",
            "distributions",
            "area_ranges",
        }:
            yield from leaves(item, (*path, key))
        else:
            yield (*path, key)


def host_defaults(defaults):
    """The host's sections of the CV defaults (``packs`` and ``methods`` are the worker's)."""
    host = {
        key: value
        for key, value in defaults.items()
        if key not in {"schema_version", "packs", "methods"}
    }
    runner = dict(host["runner"])
    runner["environment"] = {k: v for k, v in runner["environment"].items() if k not in WORKER_READ}
    limits = {k: v for k, v in host["limits"].items() if k not in EXTRACT_READS}
    return {**host, "runner": runner, "limits": limits}


class ContractTests(unittest.TestCase):
    def test_import_boundaries(self):
        violations = []
        for part, forbidden in RULES.items():
            for path in modules(part):
                violations += [
                    f"{path.relative_to(ROOT)} imports {m}"
                    for m in imports(path)
                    if matches(m, forbidden)
                ]
        self.assertEqual(violations, [])

    def test_every_host_default_is_read(self):
        readers = [*ROOT.rglob("*.py"), *Path(core_cv.__file__).parent.rglob("*.py")]
        strings = {
            node.value
            for path in readers
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        unused = ["/".join(leaf) for leaf in leaves(host_defaults(load())) if leaf[-1] not in strings]
        self.assertEqual(
            unused, [], "a default nobody reads: remove it from khai/core/cv/defaults.yaml or use it"
        )

    def test_project_id_is_only_the_execution_container(self):
        """The planning-level project id is gone: ``project_id`` survives only in
        ``runner/operations.py``, where it names the Job's compute container (``execution_project_id``).
        """
        found = [
            str(path.relative_to(ROOT))
            for part in PARTS
            for path in modules(part)
            if "project_id" in path.read_text()
        ]
        self.assertEqual(found, ["runner/operations.py"])

    def test_comparisons_use_vocabulary_members_not_strings(self):
        found = []
        for path in (path for part in PARTS for path in modules(part)):
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.Compare):
                    continue
                if isinstance(node.ops[0], (ast.In, ast.NotIn)) and isinstance(node.left, ast.Constant):
                    continue  # ``"field" in value``: a field-presence check
                for operand in (node.left, *node.comparators):
                    if isinstance(operand, ast.Constant) and operand.value in VOCABULARY:
                        found.append(f"{path.relative_to(ROOT)}:{node.lineno} {operand.value!r}")
        self.assertEqual(found, [], "compare against khai.core.cv.vocab members")


if __name__ == "__main__":
    unittest.main()


def test_only_composition_roots_load_the_cv_defaults():
    """Every tunable the CV code reads comes from the injected document; only the composition roots
    may load it.
    """
    allowed = {
        "context.py",  # CvContext's default_factory
        "compose.py",  # the runner composition root
        "local.py",  # the local dev backend (dev composition root)
    }
    offenders = []
    for path in ROOT.rglob("*.py"):
        if path.name in allowed or "__pycache__" in path.parts:
            continue
        text = path.read_text()
        for number, line in enumerate(text.splitlines(), 1):
            if "load_defaults(" in line or "defaults.load(" in line:
                offenders.append(f"{path.relative_to(ROOT.parents[1])}:{number}")
    assert not offenders, f"load_defaults() outside composition roots: {offenders}"
