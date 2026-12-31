# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The review of a round (the skill ``data-gear/review``): before the round mines, an agent looks at the
failures and may limit how many rows the round takes.

The user has to know that an agent decides something. So a plan has a review only when the limits that the
user approved say so, under ``rounds``:

    "mined_rows": {"limited_by": "agent", "min": 500, "max": 20000}

They do not say so

- when the user has given a number of rows, or has said that there is no limit: then the agent has no say
- on a site where the scripts of agents cannot run
- when the plan goes on from another loop, or takes its place, and that one had no review. With other rows,
  none of its finished rounds could be used
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.core.workflow.files import parse_lock
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import WorkflowStore

REVIEW_SKILL, REVIEW_STEP = "data-gear/review", "review"  # its step card too, and its step in the ready file
MAX_ROWS, REVIEW_NOTE = "max_samples", "note"  # what it says: a setting of the mining, and why
_MINING_CARD = "data-gear/mine"
_LIMITED_BY = {"limited_by": "agent"}


def shown(rows: Mapping[str, int]) -> dict[str, Any]:
    """The review in the limits of a plan. ``rows``: between which numbers it may limit the rows, as ``min``
    and ``max``."""
    return {**_LIMITED_BY, **rows}


def is_open(methods: Mapping[str, Any], settings: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether the user has not said how many rows a round may mine. ``methods``: those of the plan, with the
    params that the plan itself says; no limit (null) is an answer too. ``settings``: what the user has agreed
    to since the approval, by step card."""
    said = (methods.get(Module.MINING.value) or {}).get("params") or {}
    return MAX_ROWS not in said and MAX_ROWS not in (settings.get(_MINING_CARD) or {})


def has_review(work: PlannedWork, methods: Mapping[str, Any], settings: Mapping[str, Any]) -> bool:
    """Whether the rounds of an approved plan have a review: the user knows of it, and has given no number
    since."""
    return work.mined_rows is not None and is_open(methods, settings)


def may_follow(store: WorkflowStore, before: PlanFacts, work: PlannedWork) -> bool:
    """Whether a plan that comes after the plan ``before`` may have a review: the rounds of that one had one,
    or it had no rounds. ``work``: what it did."""
    if not work.is_loop:
        return True
    if not is_open({}, before.plan.settings):
        return False
    for run in before.runs:
        used = {step.uses for step in parse_lock(store.lock_document(run.run_id)).every_step}
        if _MINING_CARD in used:  # the first one with such rounds
            return REVIEW_SKILL in used
    return work.mined_rows is not None


__all__ = [
    "MAX_ROWS",
    "REVIEW_NOTE",
    "REVIEW_SKILL",
    "REVIEW_STEP",
    "has_review",
    "is_open",
    "may_follow",
    "shown",
]
