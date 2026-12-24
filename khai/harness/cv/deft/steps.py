# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEFT's ``code`` steps: what a step card gets when it names ``deft.route``, ``deft.accumulate``,
``deft.check_target`` or ``deft.keep_best``."""

from collections.abc import Mapping
from functools import partial
from typing import Any

from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId
from khai.harness.cv.deft.best import is_better, meets_target
from khai.harness.cv.deft.routing import check_routing, route_by_kind, with_advice
from khai.harness.cv.deft.rows import empty_selection, joined_selection, row_count
from khai.harness.cv.documents import plain
from khai.harness.workflow.objects import ObjectStore, bare
from khai.harness.workflow.steps.code import Rule, RuleCall

ROUTE, ACCUMULATE = "deft.route", "deft.accumulate"
CHECK_TARGET, KEEP_BEST = "deft.check_target", "deft.keep_best"


def deft_rules(store: ObjectStore) -> dict[str, Rule]:
    """The rules, by the name that a step card uses. ``store``: where the steps' files are."""
    return {
        ROUTE: partial(route, store),
        ACCUMULATE: partial(accumulate, store),
        CHECK_TARGET: check_target,
        KEEP_BEST: keep_best,
    }


def route(store: ObjectStore, call: RuleCall) -> dict[str, Any]:
    """Send each failure of the report (``gaps``) to mining, or to generation when the ledger advises it.
    ``to_mine`` and ``to_generate`` are the routing, and empty when it sends nothing there.

    ``request.miner``: the component that mines for the model. Settings: ``kinds``, the kinds of failure that
    may be mined for; ``only_kinds``, the kinds that the plan is about, so that all others are left out (none:
    it is about every kind); ``generate``, whether the file has a step that generates; ``groups``, the failure
    groups that it can generate for."""
    report, miner = call.inputs["gaps"], _component(call.request["miner"])
    rules = {kind: miner for kind in call.settings["kinds"]}
    check_routing(report, rules)
    routing = route_by_kind(report, rules, call.settings.get("only_kinds"))
    generator = _component(ComponentId.GENERATOR.value) if call.settings["generate"] else None
    if generator:
        ledger = (report.get("provenance") or {}).get("ledger")
        known = None if ledger is None else store.read_json(bare(ledger))
        routing = with_advice(routing, report, known, call.settings["groups"], generator)
    routing = plain(routing)
    sent = {
        decision["component"]["component_id"] for decision in routing["decisions"] if decision["component"]
    }
    return {
        "to_mine": routing if miner["component_id"] in sent else None,
        "to_generate": routing if generator and generator["component_id"] in sent else None,
        "status": routing["status"],
    }


def _component(id: str) -> dict[str, Any]:
    """Where a failure goes. Its settings are the step's own, so none are named here."""
    return {"component_id": id, "version": COMPONENT_VERSION, "configuration": {}}


def accumulate(store: ObjectStore, call: RuleCall) -> dict[str, Any]:
    """Add the rows ``mined`` and ``generated`` in this round to those of the rounds ``before``. ``added``:
    how many are new. ``rows`` is empty when there is no row at all, so nothing trains on nothing."""
    before, pool = call.inputs["before"] or {}, bare(call.inputs["pool"])
    mined, generated = call.inputs["mined"], call.inputs["generated"]
    selection = before.get("selection")
    if mined is not None:
        call.folder.mkdir(parents=True, exist_ok=True)
        selection = joined_selection(selection, bare(mined), store, call.folder)
    sets = list(before.get("generated") or [])
    if generated is not None and generated["count"]:
        sets.append(generated)
    added = (mined or {}).get("count", 0) + (generated or {}).get("count", 0)
    if not sets and not (selection or {}).get("count"):
        return {"rows": None, "added": added}
    selection = selection or empty_selection(pool, store)
    used = min(1.0, selection["count"] / max(1, row_count(pool, store)))
    return {"rows": {"selection": selection, "generated": sets or None, "pool_used": used}, "added": added}


def check_target(call: RuleCall) -> dict[str, Any]:
    """Whether the evaluation reaches the approved target (``request.target``)."""
    return {"target_met": meets_target(call.inputs["evaluation"], call.request["target"])}


def keep_best(call: RuleCall) -> dict[str, Any]:
    """The better one of the evaluations ``best`` and ``candidate`` under the approved target
    (``request.target``), with its model. ``accepted``: it is the candidate."""
    best, candidate, target = call.inputs["best"], call.inputs["candidate"], call.request["target"]
    accepted = is_better(best, candidate, target)
    kept: Mapping[str, Any] = candidate if accepted else best
    return {"best": dict(kept), "accepted": accepted, "target_met": meets_target(kept, target)}


__all__ = [
    "ACCUMULATE",
    "CHECK_TARGET",
    "KEEP_BEST",
    "ROUTE",
    "accumulate",
    "check_target",
    "deft_rules",
    "keep_best",
    "route",
]
