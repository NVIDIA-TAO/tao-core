# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint policy: keep a candidate only if it is better under the KPI (a decision on numbers).

The next branch after an evaluation is the KPI & Config checker's (``checker``). The pool check that
reads label files is khai.op's (``core/runtime/pool.py``).
"""

from copy import deepcopy

from khai.core.cv import kpi as M
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.schema.components import COMPARABLE_PROVENANCE
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, ComponentKind, ErrorCode
from khai.core.errors import ValidationError
from khai.harness.cv.documents import SCHEMA_VERSION


def choose_checkpoint(request):
    """Keep the candidate only if it is strictly better under the KPI (more objectives met, then the
    first one): ``{accepted, checkpoint, evaluation}`` of the kept one. The two evaluations must be
    comparable, the same data, role and binding (``COMPARABLE_PROVENANCE``) under the same protocol;
    ``ValueError`` otherwise.
    """
    previous, candidate = request["previous"], request["candidate"]
    for key in COMPARABLE_PROVENANCE:
        if previous["provenance"][key] != candidate["provenance"][key]:
            raise ValueError(f"Checkpoint comparison requires matching {key}")
    if previous["protocol"] != candidate["protocol"]:
        raise ValueError("Checkpoint comparison requires the same evaluation protocol")
    scorers = {previous["provenance"].get("scorer"), candidate["provenance"].get("scorer")} - {None}
    if len(scorers) > 1:
        raise ValidationError(
            ErrorCode.SCORER_DIGEST_MISMATCH.value,
            "Checkpoint comparison requires the same scorer bundle "
            f"({previous['provenance'].get('scorer')} vs {candidate['provenance'].get('scorer')})",
        )
    task = request["kpi"]["objectives"][0]["task"]
    accepted = M.better({task: candidate["metrics"]}, {task: previous["metrics"]}, request["kpi"])
    selected = candidate if accepted else previous
    return {
        "schema_version": SCHEMA_VERSION,
        "accepted": accepted,
        "checkpoint": deepcopy(selected["provenance"]["checkpoint"]),
        "evaluation": deepcopy(selected),
    }


def register_checkpoint_selector(registry):
    """Register keep-best (``select.checkpoint.best``)."""
    registry.register_function(
        ComponentDescriptor(
            id=ComponentId.CHECKPOINT_SELECTOR,
            version=COMPONENT_VERSION,
            kind=ComponentKind.CHECKPOINT_SELECTOR,
            description="Improved model checkpoint: retain the best evaluation so far.",
        ),
        choose_checkpoint,
    )
