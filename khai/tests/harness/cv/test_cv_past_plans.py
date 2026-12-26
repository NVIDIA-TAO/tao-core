# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The search over past plans, on a gateway that runs its plans as workflows. (``test_plan_history`` has the
tests of the search itself.)"""

import pytest
from plan_support import ANNA, BEN

from khai.core.errors import ValidationError

SCORE = {"workflow": {"intent": {"evaluate": True}}}  # the quickest plan: it only scores the start model
MANY = "SELECT plan_id, status, record_state, started_at, ended_at, this_conversation FROM plans"


def rows(gateway, sql, owner=ANNA):
    """What a conversation finds."""
    return gateway.plans.past_plans.search(owner, sql)["rows"]


def test_every_conversation_finds_the_plans_of_all(cv_gateway):
    gateway = cv_gateway()
    waits = gateway.approve(BEN, **SCORE)
    [queued] = rows(gateway, MANY)
    assert (queued["plan_id"], queued["status"], queued["record_state"]) == (waits, "queued", "running")
    assert (queued["started_at"], queued["ended_at"], queued["this_conversation"]) == (None, None, 0)

    over = gateway.start(**SCORE)
    assert {one["plan_id"]: one["status"] for one in rows(gateway, MANY)}[over] == "awaiting_decision"
    gateway.finish(over)
    found = {one["plan_id"]: one for one in rows(gateway, MANY)}
    assert set(found) == {waits, over}
    assert (found[over]["status"], found[over]["record_state"]) == ("completed", "final")
    assert found[over]["started_at"] <= found[over]["ended_at"]
    assert (found[over]["this_conversation"], found[waits]["this_conversation"]) == (1, 0)
    assert {one["plan_id"]: one["this_conversation"] for one in rows(gateway, MANY, BEN)} == {
        waits: 1,
        over: 0,
    }

    gateway.restart()  # the index is a file beside the plans
    assert {one["plan_id"]: one for one in rows(gateway, MANY)} == found


def test_a_plan_is_found_by_what_it_ran_with(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**SCORE)
    [row] = rows(
        gateway,
        "SELECT plan_id, teacher, kpi_metric, kpi_target, gpu_hours_budget, peft_method,"
        " json_extract(datasets, '$.proxy.uri') AS proxy FROM plans WHERE workflow_kind = 'single_workflow'",
    )
    assert row.pop("proxy").endswith("/data/proxy")
    assert row == {
        "plan_id": plan_id,
        "teacher": "siglip2-pas",
        "kpi_metric": "retrieval_map",
        "kpi_target": 0.85,
        "gpu_hours_budget": 5.0,
        "peft_method": "lora",
    }
    assert rows(gateway, "SELECT plan_id FROM plans WHERE workflow_kind = 'deft_loop'") == []


def test_the_facts_of_a_plan_say_whether_its_results_are_final(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**SCORE)
    facts = gateway.plans.past_plans.facts

    [runs, unknown] = facts([plan_id, "plan-unknown"])["plans"]
    assert unknown == {"plan_id": "plan-unknown", "found": False, "facts": None}
    assert (runs["found"], runs["facts"]["status"]) == (True, "awaiting_decision")
    assert (runs["facts"]["results"]["record_state"], runs["facts"]["kpi"]["baseline"]) == ("running", None)

    gateway.finish(plan_id)
    [over] = facts([plan_id])["plans"]
    assert over["facts"]["results"]["record_state"] == "final"
    assert over["facts"]["results"]["outcome"]["evaluation"]["metrics"]["retrieval_map"] == 0.5
    assert over["facts"]["kpi"]["baseline"] == 0.5

    (gateway.parts.folder(plan_id) / "delivery" / "report.json").unlink()
    assert facts([plan_id])["plans"][0]["found"] is False  # it has ended, so its results are lost
    with pytest.raises(ValidationError):
        facts([plan_id, plan_id])  # one plan once
