# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose a workflow config from a user's intent.

Intake does not write step lists. It answers a few closed questions (the intent), and ``compose`` turns them
into a workflow config (``khai.cv.workflow.v1``) made of the catalog's steps, so the same ask always gives the
same workflow and the planner checks it like any other config. A request gives the intent as
``workflow: {intent: {...}}``; the site defaults replace it with the composed config before anything else
reads the request (``defaults.SiteDefaults.complete``).

Improving a model to a KPI by mining is not composed: the request names the predefined ``deft_mining``.
Mining without training is: ``mine`` selects the mining pool's samples near the failures the plan's own gap
analysis finds, and the plan delivers them.

The intent (``INTENT_SCHEMA``):

=====================  ==============================================================================
``evaluate``           score the start checkpoint on the proxy set first
``analyze``            gap analysis of that evaluation (it needs ``evaluate``; it is implied)
``train``              ``training``: train on the request's training set; ``none`` (default): no training
``evaluate_after_train``  score the trained checkpoint on the proxy set
``keep``               ``better``: keep the trained checkpoint only if it is strictly better under the KPI
                       (it needs ``evaluate``, implied); ``trained`` (default): keep it as it is
``epochs``             training epochs (the model's default when left out)
``mine``               select mining-pool samples near the failures the gap analysis finds (it needs
                       ``analyze``; it is implied); never with training: that is ``deft_mining``
``mine_kinds``         only with ``mine``: the failure kinds to mine for; failures of other kinds are left
                       out (default: every kind the task reports)
``generate``           make synthetic images for these groups (``attribute=value``); never with another field:
                       it reads no model and no evaluation
=====================  ==============================================================================

Without training, ``evaluate_after_train`` and ``keep`` may only be at the value that asks for nothing
(``UNTRAINED``: false, ``trained``); ``epochs`` is refused.

Mining runs as one round after the baseline evaluation: ``analyze`` (the gap report), ``route`` (each failure
kind to mining; with ``mine_kinds``, only those kinds) and ``mine`` (the pool's samples nearest to the routed
failures). A benchmark the request gives is accepted and kept apart from the pool by the session's staging (no
two roles share a sample), so the mine step names no held-out role.

Making images is one round with the step ``make_images``. Which groups a model's method can make, and whether
the site has the services for it, is checked with the request (``khai.harness.cv.plan.image_groups``). How
many images it tries is a setting of that method (``methods.synthetic``).
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.validation import digest
from khai.core.cv.vocab import Slot
from khai.core.errors import ValidationError
from khai.harness.cv.registries.workflows import MAKE_IMAGES
from khai.harness.cv.schema import schema_issues

INTENT_FIELD = "intent"
COMPOSED_PREFIX = "user_"
ID_DIGEST_CHARS = 8
TRAINING = "training"
GENERATE = "generate"
KEEP_BETTER = "better"
KEEP_TRAINED = "trained"
MINING_POOL = "mining_pool"
BENCHMARK = "benchmark"

# Training fields at the value that asks for nothing: an intent without training may give them so
UNTRAINED = {"evaluate_after_train": False, "keep": KEEP_TRAINED}
_NOTHING = (False, "none", KEEP_TRAINED)  # what a field says that asks for nothing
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
        "mine": {"type": "boolean"},
        "mine_kinds": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "uniqueItems": True,
        },
        GENERATE: {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "uniqueItems": True,
        },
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
    mines = intent.get("mine") is True if not issues else False
    for field in ("evaluate_after_train", "keep", "epochs"):
        asks = field in intent and intent[field] != UNTRAINED.get(field, _ASKS)
        if not issues and asks and not trains:
            issues.append(f"workflow/intent/{field}: only with train: {TRAINING}")
    if not issues and "mine_kinds" in intent and not mines:
        issues.append("workflow/intent/mine_kinds: only with mine: true")
    if not issues and mines and trains:
        issues.append(
            "workflow/intent/mine: mining to train on is the DEFT loop: give the predefined deft_mining "
            "workflow, not an intent"
        )
    makes = GENERATE in intent
    others = [name for name in intent if name != GENERATE and intent[name] not in _NOTHING]
    if not issues and makes and others:
        issues.append(
            f"workflow/intent/generate: not together with {', '.join(others)}: images are made on their own,"
            " or in the rounds of the DEFT loop (the predefined deft_mining workflow)"
        )
    if not issues and not (intent.get("evaluate") or intent.get("analyze") or trains or mines or makes):
        issues.append("workflow/intent: asks for no step (evaluate, analyze, train, mine or generate)")
    if issues:
        raise ValidationError("invalid_intent", "The workflow intent cannot be composed", {"issues": issues})
    better = intent.get("keep") == KEEP_BETTER
    baseline, round_, final = [], [], []
    if intent.get("evaluate") or intent.get("analyze") or better or mines:
        baseline.append({"step": "evaluate", "id": "baseline", "role": "proxy", "stop_at_kpi": False})
    if mines:
        round_.extend(_mining(intent.get("mine_kinds")))
    if makes:
        round_.append({"step": MAKE_IMAGES, "id": "images", "groups": list(intent[GENERATE])})
    if trains:
        train = {"step": "train", "data": TRAINING, "validate_on": "proxy"}
        if "epochs" in intent:
            train["epochs"] = intent["epochs"]
        round_.append(train)
        if intent.get("evaluate_after_train") or better:
            round_.append({"step": "evaluate", "of": "candidate", "role": "proxy", "stop_at_kpi": False})
        if better:
            round_.append({"step": "keep_best", "id": "best"})
    if intent.get("analyze") and not mines:  # mining analyzes in its round, before it routes
        final.append({"step": "analyze", "id": "gap"})
    body = {
        "version": 1,
        "title": _title(intent),
        "description": _description(baseline, round_, final),
        **({"optional_roles": [BENCHMARK]} if mines else {}),
        "baseline": baseline,
        "round": round_,
        "rounds": 1 if round_ else 0,
        "final": final,
        # mining ends when its round ran, or earlier with nothing to mine: no failure of the routed kinds,
        # no unused pool sample left, or a failure kind that needs a routing review
        "stops": ["max_rounds", "no_gain", "no_data_left", "needs_review"] if mines else ["max_rounds"],
    }
    return {"id": f"{COMPOSED_PREFIX}{digest(body)[:ID_DIGEST_CHARS]}", **body}


def _mining(kinds: list[str] | None) -> list[dict[str, Any]]:
    """The mining round: the gap analysis of the baseline evaluation, each failure kind routed to mining
    (only ``kinds`` when given: the others are left out) and the pool's samples nearest to the routed
    failures (no held-out role: staging keeps any benchmark apart from the pool)."""
    route: dict[str, Any] = {"step": "route", "id": "route"}
    if kinds is not None:
        route["routed_kinds"] = list(kinds)
        route["only_kinds"] = list(kinds)
    mine = {"step": "mine", "id": "select", "pool": MINING_POOL, "query": "proxy", "heldout": []}
    return [{"step": "analyze", "id": "gap"}, route, mine]


def _title(intent: Mapping[str, Any]) -> str:
    """A short name for the composed workflow."""
    parts = []
    if intent.get("evaluate") or intent.get("analyze") or intent.get("mine"):
        parts.append("gap analysis" if intent.get("analyze") or intent.get("mine") else "evaluation")
    if intent.get("train") == TRAINING:
        parts.append("training")
    if intent.get("mine"):
        parts.append("mining")
    if intent.get(GENERATE):
        parts.append("image generation")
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
    "mine": "mine the mining_pool samples nearest to the routed failures",
}


def _step_text(step: Mapping[str, Any]) -> str:
    """One step as text: its type and what it reads."""
    if step["step"] == MAKE_IMAGES:
        return f"make synthetic images of {', '.join(step['groups'])}"
    if step["step"] == "route":
        kinds = step.get("only_kinds")
        return f"route the {', '.join(kinds)} failures to mining" if kinds else "route every failure kind"
    if step["step"] not in _STEP_TEXT:  # an evaluation: of the start or of the trained checkpoint
        trained = step.get("of") == Slot.CANDIDATE
        return f"evaluate the {'trained' if trained else 'start'} checkpoint on proxy"
    return _STEP_TEXT[step["step"]]
