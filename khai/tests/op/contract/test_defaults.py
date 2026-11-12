# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No hard-coded values in khai.op: every tunable value is a khai.core default, every closed name a khai.core
vocabulary member, and nothing that moved to khai.core is kept twice.

* every key of ``khai.core/cv/defaults.py`` the worker owns (``packs``, ``methods``, ``runner.environment``) is
  read somewhere (no dead configuration); the host's sections are checked where the host code lives (khai.harness);
* no module compares a value against a string literal that is a vocabulary member (write ``Role.PROXY``, not "proxy");
* no module defines a constant that moved to khai.core.
"""
import ast
import unittest
from enum import Enum
from pathlib import Path

import khai.core.cv as core_cv
from khai.core.cv import vocab
from khai.core.cv.defaults import load

ROOT = Path(__file__).resolve().parents[3] / "op"
# khai.op's code; model families' internals (packs/models/<family>) and task profiles own their own vocabulary.
CODE = [path for path in ROOT.rglob("*.py") if "models" not in path.relative_to(ROOT).parts
        and "tasks" not in path.relative_to(ROOT).parts]
READERS = [*ROOT.rglob("*.py"), *Path(core_cv.__file__).parent.rglob("*.py")]   # task scorers read defaults too
VOCABULARY = {member.value for value in vars(vocab).values() if isinstance(value, type) and issubclass(value, Enum)
              and value is not vocab.Name for member in value}
MOVED = {"DEFAULT_SPLITS", "MAX_DIRECT_BYTES", "MIN_FREE_BYTES", "PROJECT_FIELDS", "STATUS_EXIT", "DEFINITION_V1",
         "REQUEST_V2", "GRAPH_SCHEMA", "TERMINAL", "ENGINE_TO_STATUS", "KPI_MET_REASONS", "OPERATIONS", "SCHEMAS",
         "SELECTOR_ID", "REUSE_GATE_ID", "CHECKPOINT_SELECTOR_ID", "POLICY", "SELECTION", "EVALUATION", "IMPLEMENTED_FLOWS",
         # Oct 13 sweep: tools contract, request version, worker files / argv / values, report identity, scoring constants
         "TOOLS", "PORT_NAMES", "ITEM_KIND", "ACTIONS", "FIELDS", "REQUEST_SCHEMA_VERSION", "DISTRIBUTIONS",
         "CUDA_SMOKE_ELEMENTS", "SERVE_UNAVAILABLE_EXIT", "MODULE_DIGEST_CHARS", "REPORT_KIND", "FAILURE_ID_HEX_CHARS",
         "METRIC_RELATIVE_TOLERANCE", "METRIC_ABSOLUTE_TOLERANCE", "ONE_GPU", "NATIVE_OUTPUT", "ENVIRONMENT_FILE",
         "OPERATION_LOG", "LABEL_MAP", "CITYSCAPES_DIRECTORIES", "ENTRY_POINTS", "BUILTIN_PACKAGES"}


def leaves(value, path=()):
    for key, item in value.items():
        # ``methods``: method params are read generically (``defaults.method_params``) and validated against their
        # khai.core model, which rejects unknown keys, so none can be dead. ``distributions`` / ``area_ranges`` are
        # tables read whole.
        if isinstance(item, dict) and key not in {"budget_splits", "requirements", "methods", "distributions", "area_ranges"}:
            yield from leaves(item, (*path, key))
        else:
            yield (*path, key)


def literals(node):
    """String constants a comparison operand holds: one literal, or a literal collection made only of vocabulary
    members (a set of field names such as ``{"samples", "failures"}`` is not a vocabulary use)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        values = [item.value for item in node.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)]
        return values if values and all(value in VOCABULARY for value in values) else []
    return []


def worker_defaults(defaults):
    """The sections of the CV defaults the worker owns; the host's sections are checked in khai.harness.
    ``runner.environment`` is shared: the worker reads its probe timeouts, the host its free-space floor."""
    environment = {key: value for key, value in defaults["runner"]["environment"].items() if key not in HOST_READ}
    return {"packs": defaults["packs"], "methods": defaults["methods"], "runner": {"environment": environment}}


HOST_READ = {"min_free_bytes"}   # runner.environment keys only the host's preflight reads


class NoHardCodedValuesTests(unittest.TestCase):
    def test_every_default_is_read(self):
        strings = {node.value for path in READERS for node in ast.walk(ast.parse(path.read_text()))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        unused = ["/".join(leaf) for leaf in leaves(worker_defaults(load())) if leaf[-1] not in strings]
        self.assertEqual(unused, [], "a default nobody reads: remove it from khai.core/cv/defaults.py or use it")

    def test_comparisons_use_vocabulary_members_not_strings(self):
        found = []
        for path in CODE:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Compare):
                    if isinstance(node.ops[0], (ast.In, ast.NotIn)) and isinstance(node.left, ast.Constant):
                        continue      # ``"field" in value``: a field-presence check, not a vocabulary comparison
                    for operand in (node.left, *node.comparators):
                        found += [f"{path.relative_to(ROOT)}:{node.lineno} {value!r}" for value in literals(operand)
                                  if value in VOCABULARY]
        self.assertEqual(found, [], "compare against khai.core.cv.vocab members")

    def test_no_module_keeps_a_copy_of_what_moved_to_the_core(self):
        found = [f"{path.relative_to(ROOT)}: {target.id}" for path in CODE for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name) and target.id in MOVED]
        self.assertEqual(found, [])

    def test_task_and_model_values_are_core_data(self):
        """Task profiles and built-in model manifests (recipes included) are composed from khai.core catalog/config data, not worker-local defaults."""
        packs = ROOT
        self.assertEqual(sorted(packs.glob("tasks/*/*/profile.py")), [])
        self.assertEqual(sorted(p.parent.name for p in packs.glob("*/manifest.json") if not p.parent.name.startswith("_")), [])
        recipes = {"MEAN", "STD", "LOSS_WEIGHTS", "DEFAULT_AUGMENTATION", "DEFAULT_IGNORE_INDEX", "RANGE_OPTIONS"}
        found = [f"{path.relative_to(ROOT)}: {target.id}" for path in packs.rglob("*.py") for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name) and target.id in recipes]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
