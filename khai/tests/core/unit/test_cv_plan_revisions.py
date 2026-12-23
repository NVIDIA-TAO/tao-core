# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan revisions: the base revision, the change chain and the merged agreement."""

import pytest

from khai.core.cv.container import Stage, execution_project_id
from khai.core.cv.schema import Agreement, AgreementChanges, PlanRevision, RunSpec, agreement_at

REQUEST = {"schema_version": 1, "workflow": "deft", "task": "t.v1", "data": {"proxy": "/v"}}
AGREEMENT = {
    "workflow": "deft",
    "gear": "data_gear",
    "model": {"binding": "segformer"},
    "candidates": ["segformer"],
    "kpi": {"objectives": [{"metric": "miou", "target": 0.4}, {"metric": "acc", "target": 0.9}]},
    "budget": {"gpu_hours": 4},
}
BASE = {
    "schema_version": 1,
    "plan_id": "plan-1",
    "revision": 1,
    "created_at": "2026-01-01T00:00:00Z",
    "goal": {"request": REQUEST, "task_digest": "a" * 64},
    "agreement": AGREEMENT,
}


def later(revision, changes, **extra):
    """A decision-and-changes revision after the base."""
    return {
        "schema_version": 1,
        "plan_id": "plan-1",
        "revision": revision,
        "created_at": f"2026-01-0{revision + 1}T00:00:00Z",
        "decision": {"by": "supervisor", "command": "continue", "reason": "next"},
        "changes": changes,
        **extra,
    }


def test_agreement_at_revision_1_returns_the_base():
    assert agreement_at([BASE, later(2, {"budget": {"gpu_hours": 2}})], 1) == AGREEMENT


def test_agreement_at_applies_changes_in_order_and_the_latest_wins():
    revisions = [
        BASE,
        later(2, {"budget": {"gpu_hours": 2}, "settings": {"iterations": 1}}),
        later(3, {"workflow": "compress"}),
        later(4, {"budget": {"gpu_hours": 1}}),
    ]
    merged = agreement_at(revisions, 4)
    assert merged == {**AGREEMENT, "workflow": "compress", "settings": {"iterations": 1},
                      "budget": {"gpu_hours": 1}}
    assert agreement_at(revisions, 2)["budget"] == {"gpu_hours": 2}


def test_a_revision_may_change_the_gear():
    merged = agreement_at([BASE, later(2, {"gear": "model_gear"})], 2)
    assert merged["gear"] == "model_gear"


def test_agreement_at_a_changed_field_replaces_the_whole_field():
    one_objective = {"objectives": [{"metric": "miou", "target": 0.5}]}
    merged = agreement_at([BASE, later(2, {"kpi": one_objective})], 2)
    assert merged["kpi"] == one_objective


def test_agreement_at_rejects_gaps_other_plans_and_out_of_range_revisions():
    second, third = later(2, {"budget": {"gpu_hours": 2}}), later(3, {"workflow": "compress"})
    for bad in (
        [BASE, third],
        [second, BASE],
        [BASE, {**second, "plan_id": "plan-2"}],
        [BASE, {**second, "revision": 3}],
    ):
        with pytest.raises(ValueError):
            agreement_at(bad, 1)
    for out_of_range in (0, 3):
        with pytest.raises(ValueError):
            agreement_at([BASE, second], out_of_range)
    with pytest.raises(ValueError, match="at least its revision 1"):
        agreement_at([], 1)


def test_agreement_at_checks_every_revision_and_the_merge():
    with pytest.raises(ValueError):
        agreement_at([BASE, {**later(2, {}), "changes": {}}], 2)
    with pytest.raises(ValueError):
        agreement_at([BASE, later(2, {"kpi": {"objectives": []}})], 2)


def test_revision_1_carries_the_base_and_nothing_else():
    PlanRevision.check(BASE)
    with pytest.raises(ValueError):
        PlanRevision.check({**BASE, "goal": None})
    with pytest.raises(ValueError):
        PlanRevision.check({**BASE, "decision": later(2, {})["decision"]})
    with pytest.raises(ValueError):
        PlanRevision.check({**BASE, "changes": {"budget": {"gpu_hours": 1}}})


def test_a_later_revision_carries_only_decision_and_changes():
    PlanRevision.check(later(2, {"budget": {"gpu_hours": 2}}))
    for bad in (
        {**later(2, {"budget": {"gpu_hours": 2}}), "goal": BASE["goal"]},
        {**later(2, {"budget": {"gpu_hours": 2}}), "agreement": AGREEMENT},
        {**later(2, {"budget": {"gpu_hours": 2}}), "parent_plan_id": "plan-0",
         "replan_reason": "stale"},
        {**later(2, {"budget": {"gpu_hours": 2}}), "decision": None},
        later(2, {}),
    ):
        with pytest.raises(ValueError):
            PlanRevision.check(bad)


def test_the_replan_link_is_complete_or_absent():
    replanned = {**BASE, "parent_plan_id": "plan-0", "replan_reason": "request changed"}
    PlanRevision.check(replanned)
    for bad in (
        {**BASE, "parent_plan_id": "plan-0"},
        {**BASE, "replan_reason": "request changed"},
    ):
        with pytest.raises(ValueError):
            PlanRevision.check(bad)


def test_agreement_changes_need_at_least_one_whole_field():
    AgreementChanges.check({"budget": {"gpu_hours": 2}})
    with pytest.raises(ValueError):
        AgreementChanges.check({})
    with pytest.raises(ValueError):
        AgreementChanges.check({"budget": None})


def test_agreement_changes_have_exactly_the_agreement_fields_and_no_goal_ones():
    assert set(AgreementChanges.model_fields) == set(Agreement.model_fields)
    for unknown in ("request", "data", "task"):
        with pytest.raises(ValueError):
            AgreementChanges.check({unknown: {}})


def test_a_run_spec_names_its_plan_and_revision_optionally():
    spec = {
        "workflow": "deft",
        "workflow_version": 1,
        "settings": {},
        "binding": "segformer",
        "checkpoint": {"uri": "file:///c", "sha256": "b" * 64, "schema": "model-checkpoint"},
        "datasets": {},
    }
    RunSpec.check(spec)
    RunSpec.check({**spec, "plan_id": "plan-1", "revision": 2})
    RunSpec.check({**spec, "skipped_datasets": {"benchmark": "s3://root/benchmark"}})
    with pytest.raises(ValueError):
        RunSpec.check({**spec, "revision": 0})


def test_a_run_spec_is_stamped_with_any_gears_name():
    """The gear is a name, not one of a closed list: a gear tao-khai has no code for stamps its run."""
    spec = {
        "workflow": "toy_flow",
        "workflow_version": 1,
        "settings": {},
        "binding": "segformer",
        "checkpoint": {"uri": "file:///c", "sha256": "b" * 64, "schema": "model-checkpoint"},
        "datasets": {},
    }
    for gear in ("data_gear", "toy_gear"):
        assert RunSpec.parse({**spec, "gear": gear}).gear == gear
    with pytest.raises(ValueError, match="gear"):
        RunSpec.check({**spec, "gear": ""})


def test_execution_project_id_is_one_container_per_revision_plus_the_sealed_one():
    assert execution_project_id(3, Stage.RUN) == "r3"
    assert execution_project_id(3, Stage.PLANNING) == "r3"
    assert execution_project_id(3, Stage.FINAL_BENCHMARK) == "r3-final_benchmark"
