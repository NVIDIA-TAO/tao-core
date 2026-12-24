# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a CV plan stands with the results of its gears: numbers decide, and nobody else."""

from dataclasses import replace

import pytest
from cv_plan_support import MODEL
from cv_request_support import ran

from khai.core.workflow.names import PlanStatus, RunState
from khai.harness.cv.deft.best import is_better
from khai.harness.cv.plan.results import (
    best_result,
    gear_result,
    judged_targets,
    missed,
    target_text,
    verdict,
)
from khai.harness.cv.targets import own_kpi, targets

KPI = {"objectives": [{"task": "embedding.retrieval.v1", "metric": "retrieval_map", "target": 0.85}]}
GOAL = {"kpi": {"metric": "retrieval_map", "target": 0.85, "direction": "maximize"}}
SPEED = {"latency": {"metric": "latency_ms", "target": 40, "direction": "minimize"}}
NO_GOAL = {"kpi": {"metric": "retrieval_map", "target": None, "direction": "maximize"}}
NO_IMAGE = {"step": "baseline", "round": 0, "cause": "program_error", "message": "no image was found"}


def scored(value, *, model="a", data="proxy", protocol="p1", settings="s1"):
    """An evaluation of a model on the proxy set."""
    return {
        "metrics": {"retrieval_map": value, "recall_at_1": value},
        "protocol": protocol,
        "checkpoint": weights(model),
        "provenance": {"dataset": {"sha256": data}, "dataset_role": "proxy", "binding_digest": settings},
    }


def weights(model):
    """The file of a model."""
    return {"uri": f"file:///{model}", "sha256": model * 64, "schema": "model-checkpoint"}


def made(value, gear="data", number=1, **more):
    """A gear that delivers a model with this score."""
    return ran(gear, number, delivered={"best": scored(value, **more)})


class NoSteps:
    """A store for gears whose result is in what they deliver."""

    def tries(self, run_id):
        """None: nobody asks a gear that has a best model."""
        raise AssertionError(f"the steps of {run_id} were read")


# ---- the best of all gears ---------------------------------------------------------------------------------
def test_the_best_model_wins_whichever_gear_made_it():
    first, second = made(0.8, model="a"), made(0.7, "data-2", 2, model="b", settings="s2")
    assert best_result(NoSteps(), [first, second], KPI).model == weights("a")
    better = made(0.9, "data-2", 2, model="b", settings="s2")
    best = best_result(NoSteps(), [first, better], KPI)
    assert (best.run.gear, best.model, best.metrics["retrieval_map"]) == ("data-2", weights("b"), 0.9)


def test_with_the_same_score_the_first_model_stays():
    runs = [made(0.8, model="a"), made(0.8, "data-2", 2, model="b")]
    assert best_result(NoSteps(), runs, KPI).model == weights("a")


@pytest.mark.parametrize("other", [{"data": "another set"}, {"protocol": "p2"}])
def test_a_score_from_other_data_or_another_protocol_takes_no_place(other):
    runs = [made(0.6), made(0.9, "data-2", 2, model="b", **other)]
    assert best_result(NoSteps(), runs, KPI).run.gear == "data"


def test_a_model_with_a_score_comes_before_one_without():
    unscored = ran(delivered={"best": weights("a")})
    result = gear_result(NoSteps(), unscored)
    assert (result.model, result.evaluation, result.metrics) == (weights("a"), None, {})
    runs = [unscored, made(0.1, "data-2", 2, model="b")]
    assert best_result(NoSteps(), runs, KPI).model == weights("b")
    assert best_result(NoSteps(), runs[::-1], KPI).model == weights("b")
    assert best_result(NoSteps(), [], KPI) is None


def test_two_gears_may_have_other_settings_but_one_loop_may_not():
    old, new = scored(0.5), scored(0.6, settings="s2")
    assert is_better(old, new, KPI, across_models=True)
    with pytest.raises(ValueError, match="binding_digest"):
        is_better(old, new, KPI)
    with pytest.raises(ValueError, match="matching dataset"):
        is_better(old, scored(0.6, data="another set"), KPI, across_models=True)


# ---- against the targets -----------------------------------------------------------------------------------
def test_each_target_has_its_measured_value():
    judged = judged_targets({**GOAL, **SPEED}, gear_result(NoSteps(), made(0.9)))
    assert (judged["kpi"]["value"], judged["kpi"]["met"]) == (0.9, True)
    assert (judged["latency"]["value"], judged["latency"]["met"]) == (None, False)
    unjudged = judged_targets(NO_GOAL, gear_result(NoSteps(), made(0.9)))
    assert (unjudged["kpi"]["value"], unjudged["kpi"]["met"]) == (0.9, None)


def test_targets_in_words():
    judged = judged_targets({**GOAL, **SPEED}, gear_result(NoSteps(), made(0.8)))
    assert target_text(judged["kpi"]) == "retrieval_map is 0.800, and the target is 0.85 or more"
    assert target_text(judged["latency"]) == "latency_ms was not measured, and the target is 40 or less"


def test_another_model_is_only_tried_for_what_it_could_change():
    assert missed(GOAL, None)
    assert missed(GOAL, gear_result(NoSteps(), made(0.8)))
    assert not missed(GOAL, gear_result(NoSteps(), made(0.85)))
    # nobody measures the speed here, whichever model it is
    assert not missed({**GOAL, **SPEED}, gear_result(NoSteps(), made(0.9)))
    assert not missed(NO_GOAL, gear_result(NoSteps(), made(0.1)))


# ---- how the plan stands -----------------------------------------------------------------------------------
def test_a_plan_has_met_its_target_only_when_all_of_them_are_measured_and_reached(desk):
    work = desk.work()
    run = made(0.9)
    met = verdict(work, [run], gear_result(NoSteps(), run))
    assert (met.status, met.run_id) == (PlanStatus.CANDIDATE_FOUND, run.run_id)
    assert met.reason == "retrieval_map is 0.900, and the target is 0.85 or more"
    assert met.result["model"] == weights("a")

    guard = {"task": "system", "metric": "latency_ms", "max": 40}
    both = desk.work(kpi={"guards": [guard]})
    unknown = verdict(both, [run], gear_result(NoSteps(), run))
    assert unknown.status is PlanStatus.EXHAUSTED
    assert unknown.reason == "latency_ms was not measured, and the target is 40 or less"


def test_a_plan_without_a_target_is_complete(desk):
    work = desk.work()
    objective = {"metric": "retrieval_map", "direction": "maximize"}
    work = replace(work, gears={**work.gears, "kpi": {"objectives": [objective]}})
    run = made(0.1)
    assert verdict(work, [run], gear_result(NoSteps(), run)).status is PlanStatus.COMPLETED


@pytest.mark.parametrize(
    ("runs", "status", "why"),
    [
        ([], PlanStatus.EXHAUSTED, "no gear has run"),
        ([ran()], PlanStatus.EXHAUSTED, "the gear data has made nothing"),
        (
            [ran(state=RunState.ATTENTION, reason=None, detail={"failures": [NO_IMAGE]})],
            PlanStatus.FAILED,
            "the gear data has failed before it made anything: baseline: no image was found (program_error)",
        ),
    ],
)
def test_a_plan_that_has_made_nothing_says_so(desk, runs, status, why):
    found = verdict(desk.work(), runs, None)
    assert (found.status, found.reason, found.run_id) == (status, why, None)


@pytest.mark.parametrize(
    ("reason", "status", "why"),
    [
        ("completed", PlanStatus.COMPLETED, "every step has run"),
        ("no_failures", PlanStatus.COMPLETED, "every step has run"),
        ("budget", PlanStatus.EXHAUSTED, "the work is not complete: the GPU budget was used up first"),
        ("supervisor", PlanStatus.EXHAUSTED, "the work is not complete: the plan supervisor ended it"),
        (None, PlanStatus.EXHAUSTED, "the work is not complete: a step of it has failed"),
    ],
)
def test_work_that_nobody_judges_is_done_when_its_steps_have_run(desk, reason, status, why):
    work = desk.work(workflow={"intent": {"analyze": True}})
    state = RunState.ENDED if reason else RunState.ATTENTION
    run = ran(state=state, reason=reason, delivered={"best": scored(0.4)})
    found = verdict(work, [run], gear_result(NoSteps(), run))
    assert (found.status, found.reason) == (status, why)


# ---- the targets themselves --------------------------------------------------------------------------------
def test_a_limit_with_two_sides_gives_two_targets():
    speed = {"metric": "latency_ms", "min": 5, "max": 40}
    found = targets({"kpi": {**KPI, "guards": [speed]}})
    assert found["latency"] == {"metric": "latency_ms", "target": 40, "direction": "minimize"}
    assert found["latency_min"] == {"metric": "latency_ms", "target": 5, "direction": "maximize"}


def test_a_loop_is_judged_by_what_an_evaluation_of_its_model_measures(desk):
    binding = desk.context.host(MODEL).binding
    speed = {"task": "system", "metric": "latency_ms", "max": 40}
    recall = {"metric": "recall_at_1", "min": 0.6}
    own = own_kpi(binding, {**KPI, "guards": [speed, recall]})
    assert [one["metric"] for one in own["objectives"]] == ["retrieval_map"]
    assert own["objectives"][0]["direction"] == "maximize"
    assert own["guards"] == [{**recall, "task": binding.profile}]
    assert "guards" not in own_kpi(binding, {**KPI, "guards": [speed]})


@pytest.mark.parametrize(
    ("objective", "why"),
    [
        ({"metric": "miou"}, "is not reported"),
        ({"metric": "retrieval_map", "direction": "minimize"}, "is maximized by the task profile"),
        ({"metric": "retrieval_map", "target": 1.5}, "must be a number within the metric bounds"),
        ({"metric": "retrieval_map", "target": True}, "must be a number within the metric bounds"),
        ({"task": "detection.v1", "metric": "retrieval_map"}, "is evaluated on embedding.retrieval.v1"),
    ],
)
def test_a_target_that_the_model_cannot_be_judged_by_is_refused(desk, objective, why):
    with pytest.raises(ValueError, match=why):
        own_kpi(desk.context.host(MODEL).binding, {"objectives": [objective]})
