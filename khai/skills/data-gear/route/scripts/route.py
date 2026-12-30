# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rule of the step ``data-gear/route``: where each failure of a round goes."""

from typing import Any

from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId
from khai.harness.cv.documents import plain
from khai.harness.cv.rules import OWN_STEP
from khai.harness.workflow.objects import bare
from khai.harness.workflow.steps.code import RuleCall

from .routing import check_routing, route_by_kind, split_own, with_advice, with_own


def route(call: RuleCall) -> dict[str, Any]:
    """Send each failure of the report (``gaps``) to the step of the site when it is for this group, else to
    generation when the ledger advises it, else to mining. ``to_mine``, ``to_generate`` and ``to_own`` are the
    routing, and empty when it sends nothing there.

    ``request.miner``: the component that mines for the model. Settings: ``kinds``, the kinds of failure that
    may be mined for; ``only_kinds``, the kinds that the plan is about, so that all others are left out (none:
    it is about every kind); ``generate``, whether the file has a step that generates; ``groups``, the failure
    groups that it can generate for; ``own_groups``, those for the step of the site."""
    report, miner = call.inputs["gaps"], _component(call.request["miner"])
    rules = {kind: miner for kind in call.settings["kinds"]}
    check_routing(report, rules)
    routing = route_by_kind(report, rules, call.settings.get("only_kinds"))
    own_groups = set(call.settings.get("own_groups") or ())
    routing, others, own = split_own(routing, report, own_groups, _component(OWN_STEP))
    generator = _component(ComponentId.GENERATOR.value) if call.settings["generate"] else None
    if generator and (others["failures"] or not own):
        ledger = (report.get("provenance") or {}).get("ledger")
        known = None if ledger is None else call.objects.read_json(bare(ledger))
        routing = with_advice(routing, others, known, call.settings["groups"], generator)
    routing = plain(with_own(routing, own))
    sent = {
        decision["component"]["component_id"] for decision in routing["decisions"] if decision["component"]
    }
    return {
        "to_mine": routing if miner["component_id"] in sent else None,
        "to_generate": routing if generator and generator["component_id"] in sent else None,
        "to_own": routing if own else None,
        "status": routing["status"],
    }


def _component(id: str) -> dict[str, Any]:
    """Where a failure goes. Its settings are the step's own, so none are named here."""
    return {"component_id": id, "version": COMPONENT_VERSION, "configuration": {}}


__all__ = ["route"]
