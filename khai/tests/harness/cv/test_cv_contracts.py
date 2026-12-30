# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Boundaries of the host-side CV (``khai.harness.cv``), checked on source.

* It never imports the khai.op operation package (``khai.op``) or numpy, torch, PIL, scipy or OpenCV: it
  reads numbers and metadata and decides; every operation on data or a model is a Job. The same holds for
  what the skills know of their gears (``gear.py``), which the gateway loads.
* The planner holds no Job; the registries and the context do not import the planner.
* Every default of the host's sections of ``khai.core/cv/defaults.yaml`` is read somewhere in
  ``khai.harness.cv``, ``khai.core.cv`` or the gears of the skills (no dead configuration); the worker's
  sections are checked in khai.op.
* No module of ``CLOSED_WORDS`` compares a value against a string literal that is a vocabulary member.
"""

import ast
import unittest
from enum import Enum
from pathlib import Path

import khai.core.cv as core_cv
import khai.harness.cv as cv
from khai.core.cv import vocab
from khai.core.cv.defaults import load
from khai.harness.skills import SKILLS_ROOT

ROOT = Path(cv.__file__).resolve().parent
GEARS = sorted(SKILLS_ROOT.glob("*/*.py"))
PACKAGE = "khai.harness.cv"
COMPUTE = ("numpy", "torch", "PIL", "scipy", "cv2", "khai.op")
# part -> the modules it never imports
RULES = {
    "": COMPUTE,  # all of khai.harness.cv
    "planner": (f"{PACKAGE}.jobs", "khai.core.cv.container"),
    "registries": (f"{PACKAGE}.planner",),
    "context.py": (f"{PACKAGE}.planner",),
}
# The parts that have worked with the closed vocabularies (``khai.core.cv.vocab``) from the start
CLOSED_WORDS = ("planner", "registries", "__init__.py", "context.py", "errors.py", "documents.py")
# runner.environment keys only the worker reads (its own probes); the host reads the rest.
WORKER_READ = {"probe_timeout_s", "selfcheck_timeout_s", "error_tail_chars"}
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
        key: value for key, value in defaults.items() if key not in {"schema_version", "packs", "methods"}
    }
    runner = dict(host["runner"])
    runner["environment"] = {k: v for k, v in runner["environment"].items() if k not in WORKER_READ}
    return {**host, "runner": runner}


class ContractTests(unittest.TestCase):
    def test_import_boundaries(self):
        violations = []
        for part, forbidden in RULES.items():
            for path in modules(part):
                violations += [
                    f"{path.relative_to(ROOT)} imports {m}" for m in imports(path) if matches(m, forbidden)
                ]
        self.assertEqual(violations, [])

    def test_the_gears_of_the_skills_compute_nothing_in_the_gateway(self):
        self.assertIn("gear.py", {path.name for path in GEARS})
        nodes = [(path, node) for path in GEARS for node in ast.walk(ast.parse(path.read_text()))]
        names = [
            (path, name)
            for path, node in nodes
            for name in (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
                if isinstance(node, ast.ImportFrom) and not node.level
                else []
            )
        ]
        found = [f"{path.parent.name}/{path.name} imports {name}" for path, name in names]
        self.assertEqual([one for one, (_, name) in zip(found, names) if matches(name, COMPUTE)], [])

    def test_every_host_default_is_read(self):
        core = Path(core_cv.__file__).parent
        readers = [
            *GEARS,
            *ROOT.rglob("*.py"),
            *(path for path in core.rglob("*.py") if path.name != "defaults.py"),
        ]
        strings = {
            node.value
            for path in readers
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        unused = ["/".join(leaf) for leaf in leaves(host_defaults(load())) if leaf[-1] not in strings]
        self.assertEqual(
            unused, [], "a default nobody reads: remove it from khai.core/cv/defaults.yaml or use it"
        )

    def test_project_id_is_only_the_execution_container(self):
        """There is no project id of a plan: ``project_id`` is only in ``jobs.py``, where it names the
        container of a Job (``execution_project_id``)."""
        found = [str(path.relative_to(ROOT)) for path in modules("") if "project_id" in path.read_text()]
        self.assertEqual(found, ["jobs.py"])

    def test_comparisons_use_vocabulary_members_not_strings(self):
        found = []
        for path in (path for part in CLOSED_WORDS for path in modules(part)):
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
    }
    offenders = []
    for path in ROOT.rglob("*.py"):
        if path.name in allowed or "__pycache__" in path.parts:
            continue
        text = path.read_text()
        for number, line in enumerate(text.splitlines(), 1):
            if "load_defaults(" in line or "defaults.load(" in line:
                offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert not offenders, f"load_defaults() outside composition roots: {offenders}"
