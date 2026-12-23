# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded stage evidence: the failure groups a gap analysis round finds.

A round's ``root_causes.failures`` is every failure group its analyzer reports — hundreds per
round. When a stage's outcome is recorded (``StageLifecycle._end_stage``), ``bound_outcome``
writes each round's full list to the plan folder (``evidence/a<attempt>-<gear>-r<round
index>-failures.json``, readable by the owner's ``read-file`` action) and keeps
``summarize_causes`` plus a ``failures_ref`` ({uri, sha256, schema}) in its place, so every
consumer — the agents' results, ``status``, ``report``, the plan index, the stored
``stage.outcome`` — is bounded at once, as AGENTS.md asks: verified references, not payloads.
``round_failures`` gives readers that need the full list (the run record's cause table) the
verified file. Outcomes recorded before bounding keep their inline list, which the client views
summarize again (``outcome_view``), so nothing needs a migration.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.errors import ValidationError

EVIDENCE_DIR = "evidence"
FAILURES_SCHEMA = "khai.cv.failures.v1"
# A kept group's ``examples`` are cut to this many; the full list keeps all of them.
EXAMPLES_KEPT = 2


def summarize_causes(failures: Sequence[Mapping[str, Any]], top: int) -> dict[str, Any]:
    """The bounded ``root_causes`` summary of a round's ``failures``: its top ``top`` groups
    (``failing`` descending, then ``group``; each ``{ref: F01…, group, kind, failing, of,
    group_map, examples}`` — the group's sha ``id`` stays out), the full count and a count by
    kind."""
    ranked = sorted(
        (failure for failure in failures if isinstance(failure, Mapping)),
        key=lambda failure: (-(failure.get("failing") or 0), str(failure.get("group"))),
    )
    by_kind: dict[str, int] = {}
    for failure in ranked:
        kind = str(failure.get("kind"))
        by_kind[kind] = by_kind.get(kind, 0) + 1
    return {
        "top_failures": [
            {
                "ref": f"F{index + 1:02d}",
                "group": failure.get("group"),
                "kind": failure.get("kind"),
                "failing": failure.get("failing"),
                "of": failure.get("of"),
                "group_map": failure.get("group_map"),
                "examples": (failure.get("examples") or [])[:EXAMPLES_KEPT],
            }
            for index, failure in enumerate(ranked[:top])
        ],
        "failure_count": len(failures),
        "failures_by_kind": by_kind,
    }


def bound_outcome(
    outcome: Mapping[str, Any], plan_dir: Path, attempt: int, gear: str, top: int
) -> dict[str, Any]:
    """``outcome`` with every ``signals.rounds[i].root_causes.failures`` replaced by
    ``summarize_causes`` and a ``failures_ref`` to the full list, written once to
    ``plan_dir/evidence/`` (``uri`` is the file's absolute path, so ``read-file`` resolves it).
    Other ``root_causes`` keys and rounds without a list pass through."""
    signals = outcome.get("signals")
    rounds = signals.get("rounds") if isinstance(signals, Mapping) else None
    if not isinstance(rounds, list):
        return dict(outcome)
    bounded = []
    changed = False
    for index, record in enumerate(rounds, start=1):
        causes = record.get("root_causes") if isinstance(record, Mapping) else None
        failures = causes.get("failures") if isinstance(causes, Mapping) else None
        if not isinstance(failures, list):
            bounded.append(record)
            continue
        path = plan_dir / EVIDENCE_DIR / f"a{attempt}-{gear}-r{index}-failures.json"
        payload = json.dumps(failures, sort_keys=True, indent=1) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
        bounded.append(
            {
                **record,
                "root_causes": {
                    **{key: value for key, value in causes.items() if key != "failures"},
                    **summarize_causes(failures, top),
                    "failures_ref": {
                        "uri": str(path),
                        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                        "schema": FAILURES_SCHEMA,
                    },
                },
            }
        )
        changed = True
    if not changed:
        return dict(outcome)
    return {**outcome, "signals": {**signals, "rounds": bounded}}


def round_failures(record: Mapping[str, Any], plan_dir: Path) -> list[Any]:
    """A round record's full failure-group list: the file its ``failures_ref`` names,
    sha256-verified (a mismatched file raises ``ValidationError``); an old outcome's inline
    ``failures``. ``plan_dir`` resolves a relative ``uri``."""
    causes = record.get("root_causes") or {}
    ref = causes.get("failures_ref")
    if not isinstance(ref, Mapping):
        return list(causes.get("failures") or [])
    uri = ref.get("uri")
    path = Path(str(uri)) if uri else None
    if path is None:
        raise ValidationError("evidence_missing", "A failures_ref without a uri has no list")
    if not path.is_absolute():
        path = plan_dir / path
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref.get("sha256"):
        raise ValidationError(
            "evidence_corrupt",
            f"The failures evidence {path} does not match its recorded sha256",
        )
    return json.loads(payload)


def outcome_view(outcome: Any, top: int) -> Any:
    """``outcome`` as a client view shows it: an old outcome's inline
    ``signals.rounds[].root_causes.failures`` run through ``summarize_causes`` (a bounded outcome
    carries no ``failures`` and passes through)."""
    if not isinstance(outcome, Mapping):
        return outcome
    signals = outcome.get("signals")
    rounds = signals.get("rounds") if isinstance(signals, Mapping) else None
    if not isinstance(rounds, list) or not any(
        isinstance(_causes_of(record).get("failures"), list) for record in rounds
    ):
        return outcome
    return {
        **outcome,
        "signals": {
            **signals,
            "rounds": [_bounded_round(record, top) for record in rounds],
        },
    }


def _causes_of(record: Any) -> Mapping[str, Any]:
    causes = record.get("root_causes") if isinstance(record, Mapping) else None
    return causes if isinstance(causes, Mapping) else {}


def _bounded_round(record: Any, top: int) -> Any:
    causes = _causes_of(record)
    failures = causes.get("failures")
    if not isinstance(failures, list):
        return record
    return {
        **record,
        "root_causes": {
            **{key: value for key, value in causes.items() if key != "failures"},
            **summarize_causes(failures, top),
        },
    }
