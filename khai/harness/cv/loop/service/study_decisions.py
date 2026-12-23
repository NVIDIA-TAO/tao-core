# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared decision vocabulary of the study modules (``experiments`` deciding state,
``study_sessions`` turn decisions): the answer schemas a parked decision publishes, the
bounds they enforce, and the provenance, rejection and scope-digest guards both apply to a
``decision-answer`` the same way."""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.validation import digest
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.loop.store import StoredStudy

MAX_SOURCE = 12000
MAX_REASON = 2000
MAX_ISSUE = 512
MAX_TRIALS = 16


def _action(name: str, **fields: dict) -> dict:
    """One answer shape of a decision's schema: ``name``'s action plus ``reason`` and the
    extra fields it requires."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["action", "reason", *fields],
        "properties": {
            "action": {"const": name},
            "reason": {"type": "string", "minLength": 1},
            **fields,
        },
    }


_SOURCE = {"type": "string", "minLength": 1, "maxLength": MAX_SOURCE}
_SETTINGS = {"type": "object"}

# The deciding-state answers of a plain study and of a session study (a ``run`` then also
# carries the first turn's ``settings``) — ``stop`` is always the only fallback.
STUDY_ANSWER_SCHEMA = {"oneOf": [_action("run", source=_SOURCE), _action("stop")]}
SESSION_RUN_ANSWER_SCHEMA = {
    "oneOf": [_action("run", source=_SOURCE, settings=_SETTINGS), _action("stop")],
}
TURN_ANSWER_SCHEMA = {
    "oneOf": [_action("next", settings=_SETTINGS), _action("close"), _action("stop")],
}


def check_provenance(decision: Mapping[str, Any]) -> None:
    """Refuse ``invalid_decision`` when the answer's recorded provenance contradicts who
    answered it: an ``agent`` answer is ``llm``, anything else is ``default``."""
    provenance = decision.get("provenance")
    if provenance is not None and provenance["source"] != (
        "llm" if decision["answered_by"] == "agent" else "default"
    ):
        raise ValidationError(
            "invalid_decision", "Answer source contradicts its provenance"
        )


def rejection(decision: Mapping[str, Any], reasons: list, now: float) -> dict:
    """The rejection record of ``decision``: its step, who answered, its provenance when it
    carries one, the bounded reasons and when."""
    return {
        "step": decision["step"],
        "answered_by": decision["answered_by"],
        **({"provenance": decision["provenance"]} if "provenance" in decision else {}),
        "reasons": [str(reason)[:MAX_ISSUE] for reason in reasons],
        "at": now,
    }


def verify_scope(study: StoredStudy) -> None:
    """Refuse ``study_scope_stale`` when the stored scope is not what Intake approved — the
    digest is recomputed, never trusted."""
    payload = study.payload or {}
    if (
        digest({"study_id": study.study_id, "scope": payload.get("scope")})
        != payload.get("digest")
    ):
        raise ConflictError(
            "study_scope_stale", "Stored study scope differs from approval"
        )


__all__ = [
    "MAX_ISSUE",
    "MAX_REASON",
    "MAX_SOURCE",
    "MAX_TRIALS",
    "SESSION_RUN_ANSWER_SCHEMA",
    "STUDY_ANSWER_SCHEMA",
    "TURN_ANSWER_SCHEMA",
    "check_provenance",
    "rejection",
    "verify_scope",
]
