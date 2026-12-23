# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai.core.cv.vocab.Operation`` keeps only the engine's own Jobs, and no file under
``khai/core`` or ``khai/harness`` names a removed member (``Operation.TRAIN`` and friends): every
other operation is a stack's own name, spelled as text where the harness needs one and owned by
the gear that publishes it."""
import ast
from pathlib import Path

import pytest

from khai.core.cv.vocab import Operation

ROOT = Path(__file__).resolve().parents[3]
TREES = (ROOT / "khai" / "core", ROOT / "khai" / "harness", ROOT / "khai" / "op")

ENGINE_JOBS = {"decide", "probe", "snapshot", "check_disjoint", "check_embeddings", "run_code",
               "read_source", "evaluate_predictions"}


def test_operation_holds_only_the_engines_own_jobs():
    assert set(Operation.values()) == ENGINE_JOBS


def _operation_attribute_uses(path: Path) -> list[str]:
    """The ``Operation.<MEMBER>`` attribute names a source file reads."""
    return [
        node.attr
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute) and node.attr.isupper()
        and isinstance(node.value, ast.Name) and node.value.id == "Operation"
    ]


def test_no_source_names_a_removed_operation_member():
    offenders = []
    for tree in TREES:
        for path in sorted(tree.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for name in _operation_attribute_uses(path):
                if name not in Operation.__members__:
                    offenders.append(f"{path.relative_to(ROOT)}: Operation.{name}")
    assert offenders == []


@pytest.mark.parametrize("member", sorted(Operation.__members__))
def test_every_member_is_an_engine_job(member):
    assert member in {name.upper() for name in ENGINE_JOBS}
