# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose a workflow config from a user's intent.

Intake does not write step lists. It answers a few closed questions (the intent), and ``compose`` turns them
into a workflow config (``khai.cv.workflow.v1``) made of the catalog's steps, so the same ask always gives the
same workflow and the planner checks it like any other config. A request gives the intent as
``workflow: {intent: {...}}``; the site defaults replace it with the composed config before anything else
reads the request (``defaults.SiteDefaults.complete``).

Improving a model to a KPI by mining is not composed: the request names the predefined ``deft_mining``.

The intent (``INTENT_SCHEMA``):

=====================  ==============================================================================
``evaluate``           score the start checkpoint on the proxy set first
``analyze``            gap analysis of that evaluation (it needs ``evaluate``; it is implied)
``train``              ``training``: train on the request's training set; ``none`` (default): no training
``evaluate_after_train``  score the trained checkpoint on the proxy set
``keep``               ``better``: keep the trained checkpoint only if it is strictly better under the KPI
                       (it needs ``evaluate``, implied); ``trained`` (default): keep it as it is
``epochs``             training epochs (the model's default when left out)
=====================  ==============================================================================

Without training, ``evaluate_after_train`` and ``keep`` may only be at the value that asks for nothing
(``UNTRAINED``: false, ``trained``); ``epochs`` is refused.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.validation import digest
from khai.core.cv.vocab import Slot
from khai.core.errors import ValidationError
from khai.harness.cv.schema import schema_issues

INTENT_FIELD = "intent"
COMPOSED_PREFIX = "user_"
ID_DIGEST_CHARS = 8
TRAINING = "training"
KEEP_BETTER = "better"
KEEP_TRAINED = "trained"

# Training fields at the value that asks for nothing: an intent without training may give them so
UNTRAINED = {"evaluate_after_train": False, "keep": KEEP_TRAINED}
_ASKS = object()  # a field without such a value (``epochs``) asks for training whatever it is

INTENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "evaluate": {"type": "boolean"},
        "analyze": {"type": "boolean"},
        "train": {"enum": ["none", TRAINING]},
        "evaluate_after_train": {"type": "boolean"},
        "keep": {"enum": [KEEP_TRAINED, KEEP_BETTER]},
        "epochs": {"type": "integer", "minimum": 1, "maximum": 1000},
    },
}


def is_intent(workflow: Any) -> bool:
    """Whether a request's ``workflow`` is an intent to compose (``{intent: {...}}``)."""
    return isinstance(workflow, Mapping) and set(workflow) == {INTENT_FIELD}


def compose(intent: Mapping[str, Any]) -> dict[str, Any]:
    """The workflow config for ``intent``; ``invalid_intent`` naming every problem when it asks for nothing
    or breaks ``INTENT_SCHEMA``. Its id is ``user_<sha8>`` of the rest, never a predefined id.
    """
    issues = [f"workflow/intent/{issue}" for issue in schema_issues(INTENT_SCHEMA, intent)]
    trains = intent.get("train") == TRAINING if not issues else False
    for field in ("evaluate_after_train", "keep", "epochs"):
        asks = field in intent and intent[field] != UNTRAINED.get(field, _ASKS)
        if not issues and asks and not trains:
            issues.append(f"workflow/intent/{field}: only with train: {TRAINING}")
    if not issues and not (intent.get("evaluate") or intent.get("analyze") or trains):
        issues.append("workflow/intent: asks for no step (evaluate, analyze or train)")
    if issues:
        raise ValidationError("invalid_intent", "The workflow intent cannot be composed", {"issues": issues})
    better = intent.get("keep") == KEEP_BETTER
    baseline, round_, final = [], [], []
    if intent.get("evaluate") or intent.get("analyze") or better:
        baseline.append({"step": "evaluate", "id": "baseline", "role": "proxy", "stop_at_kpi": False})
    if trains:
        train = {"step": "train", "data": TRAINING, "validate_on": "proxy"}
        if "epochs" in intent:
            train["epochs"] = intent["epochs"]
        round_.append(train)
        if intent.get("evaluate_after_train") or better:
            round_.append({"step": "evaluate", "of": "candidate", "role": "proxy", "stop_at_kpi": False})
        if better:
            round_.append({"step": "keep_best", "id": "best"})
    if intent.get("analyze"):
        final.append({"step": "analyze", "id": "gap"})
    body = {
        "version": 1,
        "title": _title(intent),
        "description": _description(baseline, round_, final),
        "baseline": baseline,
        "round": round_,
        "rounds": 1 if round_ else 0,
        "final": final,
        "stops": ["max_rounds"],
    }
    return {"id": f"{COMPOSED_PREFIX}{digest(body)[:ID_DIGEST_CHARS]}", **body}


def _title(intent: Mapping[str, Any]) -> str:
    """A short name for the composed workflow."""
    parts = []
    if intent.get("evaluate") or intent.get("analyze"):
        parts.append("gap analysis" if intent.get("analyze") else "evaluation")
    if intent.get("train") == TRAINING:
        parts.append("training")
    return " and ".join(parts).capitalize() + " (composed)"


def _description(*sections: list[Mapping[str, Any]]) -> str:
    """The composed steps in order, as the plan proposal shows them."""
    names = ("Baseline", "Round", "Final")
    lines = [
        f"{name}: {', '.join(_step_text(step) for step in steps)}"
        for name, steps in zip(names, sections)
        if steps
    ]
    return "; ".join(lines) + "."


_STEP_TEXT = {
    "train": "train on training, validating on proxy",
    "keep_best": "keep the better checkpoint",
    "analyze": "gap analysis of the baseline evaluation",
}


def _step_text(step: Mapping[str, Any]) -> str:
    """One step as text: its type and what it reads."""
    if step["step"] not in _STEP_TEXT:  # an evaluation: of the start or of the trained checkpoint
        trained = step.get("of") == Slot.CANDIDATE
        return f"evaluate the {'trained' if trained else 'start'} checkpoint on proxy"
    return _STEP_TEXT[step["step"]]
