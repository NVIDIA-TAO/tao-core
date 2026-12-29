# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a CV plan stands with the results of its gears: numbers decide, and nobody else."""

from dataclasses import replace

import pytest
from cv_plan_support import MODEL
from cv_request_support import NoSteps, copied, made, ran, scored, small, weights

from khai.core.cv.comparison import is_better
from khai.core.workflow.names import PlanStatus, RunState
from khai.harness.cv.plan.results import (
    best_result,
    copies_run,
    gear_result,
    judged_targets,
    missed,
    misses_text,
    number_text,
    target_text,
    tried_copies,
    verdict,
)
from khai.harness.cv.targets import own_kpi, targets

KPI = {"objectives": [{"task": "embedding.retrieval.v1", "metric": "retrieval_map", "target": 0.85}]}
GOAL = {"kpi": {"metric": "retrieval_map", "target": 0.85, "direction": "maximize"}}
SPEED = {"latency": {"metric": "latency_ms", "target": 40, "direction": "minimize"}}
NO_GOAL = {"kpi": {"metric": "retrieval_map", "target": None, "direction": "maximize"}}
NO_IMAGE = {"step": "baseline", "round": 0, "cause": "program_error", "message": "no image was found"}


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


@pytest.mark.parametrize(
    ("reason", "status"), [("max_rounds", PlanStatus.COMPLETED), ("budget", PlanStatus.EXHAUSTED)]
)
def test_a_plan_without_a_target_is_complete_when_nothing_has_cut_it_short(desk, reason, status):
    work = desk.work()
    objective = {"metric": "retrieval_map", "direction": "maximize"}
    work = replace(work, gears={**work.gears, "kpi": {"objectives": [objective]}})
    run = replace(made(0.1), reason=reason)
    assert verdict(work, [run], gear_result(NoSteps(), run)).status is status


def test_a_plan_that_trains_once_is_judged_when_it_goes_on_with_a_search(desk):
    """Its own steps compare no models, but the trials of a search do."""
    intent = {"train": "training", "evaluate_after_train": True}
    once = {"workflow": {"intent": intent}, "roles": ("proxy", "training")}
    run = made(0.6)
    alone = verdict(desk.work(**once), [run], gear_result(NoSteps(), run))
    assert (alone.status, alone.reason) == (PlanStatus.COMPLETED, "every step has run")
    judged = verdict(desk.work(**once, gears={"hpo": {}}), [run], gear_result(NoSteps(), run))
    assert judged.status is PlanStatus.EXHAUSTED
    assert judged.reason == "retrieval_map is 0.600, and the target is 0.85 or more"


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
    ],
)
def test_work_that_nobody_judges_is_done_when_its_steps_have_run(desk, reason, status, why):
    work = desk.work(workflow={"intent": {"analyze": True}})
    run = ran(reason=reason, delivered={"best": scored(0.4)})
    found = verdict(work, [run], gear_result(NoSteps(), run))
    assert (found.status, found.reason) == (status, why)


@pytest.mark.parametrize("reason", [None, "supervisor"], ids=["it waits", "the supervisor has ended it"])
def test_a_failed_step_is_the_reason_why_work_that_nobody_judges_is_not_complete(desk, reason):
    """Also after somebody has ended the run because of it."""
    state = RunState.ENDED if reason else RunState.ATTENTION
    failed = ran(state=state, reason=reason, detail={"failures": [NO_IMAGE]}, delivered={"best": scored(0.4)})
    found = verdict(
        desk.work(workflow={"intent": {"analyze": True}}), [failed], gear_result(NoSteps(), failed)
    )
    assert found.status is PlanStatus.EXHAUSTED
    assert found.reason == "the work is not complete: baseline: no image was found (program_error)"


# ---- small copies of the best model ------------------------------------------------------------------------
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
FAST = {
    "kpi": {"guards": [{"task": "system", "metric": "latency_ms", "max": 5}]},
    "deployment": HERE,
}
SLOW = small("fp16", 0.89, "latency_ms", latency_ms=8.0, memory_mb=900.0)
FITS = small("int8", 0.87, latency_ms=4.0, memory_mb=500.0)


def test_a_small_copy_that_fits_takes_the_place_of_a_more_accurate_model():
    runs = [made(0.9), copied(SLOW, FITS)]
    best = best_result(NoSteps(), runs, KPI)
    assert (best.run.gear, best.model, best.copy["precision"]) == ("model", weights("8"), "int8")
    assert best.metrics == {"retrieval_map": 0.87, "recall_at_1": 0.87, "latency_ms": 4.0, "memory_mb": 500.0}
    # and keeps it: nobody has measured how fast a later model is
    assert best_result(NoSteps(), [*runs, made(0.99, "data-2", 3)], KPI) == best


def test_a_model_gear_without_a_copy_that_fits_has_made_nothing():
    assert gear_result(NoSteps(), copied(SLOW)) is None
    assert best_result(NoSteps(), [made(0.9), copied(SLOW)], KPI).model == weights("a")


def test_the_copies_of_the_best_model_are_those_that_came_after_it():
    first, copies = made(0.6), copied(SLOW)
    better, more = made(0.9, "data-2", 3, model="b"), copied(SLOW, FITS, gear="model-2", number=4)

    def found(*runs):
        return copies_run(runs, best_result(NoSteps(), runs, KPI))

    assert found(first) is None and found() is None
    assert found(first, copies) == copies
    assert found(first, copies, better) is None  # they are copies of an earlier model
    assert found(first, copies, better, more) == more
    assert tried_copies(None) == tried_copies(ran("model", 2)) == []
    assert tried_copies(more) == [SLOW, FITS]


def test_a_plan_whose_copy_fits_has_met_every_target(desk):
    runs = [made(0.9), copied(SLOW, FITS)]
    found = verdict(desk.work(**FAST), runs, best_result(NoSteps(), runs, KPI))
    assert (found.status, found.run_id) == (PlanStatus.CANDIDATE_FOUND, runs[1].run_id)
    assert found.reason == (
        "retrieval_map is 0.870, and the target is 0.85 or more; latency_ms is 4.000, and the target is 5 or"
        " less"
    )
    assert (found.result["precision"], found.result["model"]) == ("int8", weights("8"))


def test_a_plan_whose_copies_all_miss_says_what_each_one_misses(desk):
    inaccurate = small("int8", 0.8, "retrieval_map", latency_ms=4.0)
    two_misses = small("int8", 0.8, "retrieval_map", "latency_ms", latency_ms=6.0)
    why = "no small copy meets every target: at fp16, latency_ms is 8.000 (target: 5 or less)"
    for last, said in (
        (inaccurate, "at int8, retrieval_map is 0.800 (target: 0.85 or more)"),
        (
            two_misses,
            "at int8, retrieval_map is 0.800 (target: 0.85 or more) and latency_ms is 6.000 (target: 5 or"
            " less)",
        ),
    ):
        runs = [made(0.9), copied(SLOW, last)]
        found = verdict(desk.work(**FAST), runs, best_result(NoSteps(), runs, KPI))
        assert (found.status, found.reason) == (PlanStatus.EXHAUSTED, f"{why}; {said}")
        assert "precision" not in found.result and found.result["model"] == weights("a")

    # when the model itself misses its target too, that comes first
    runs = [made(0.7), copied(small("fp16", 0.69, "retrieval_map", "latency_ms", latency_ms=8.0))]
    reason = verdict(desk.work(**FAST), runs, best_result(NoSteps(), runs, KPI)).reason
    assert reason.startswith("retrieval_map is 0.700, and the target is 0.85 or more; no small copy meets")


def test_a_limit_that_nobody_could_measure_is_missed_too():
    unknown = small("fp16", 0.9, "latency_ms")
    assert (
        misses_text(unknown, {**GOAL, **SPEED}) == "at fp16, latency_ms was not measured (target: 40 or less)"
    )


def test_a_plan_without_a_target_still_owes_the_user_the_small_copy(desk):
    work = desk.work(
        workflow={"intent": {"train": "training", "evaluate_after_train": True}},
        roles=("proxy", "training"),
        kpi={"objectives": [{"metric": "retrieval_map"}]},
        gears={"model": {}},
        deployment=HERE,
    )
    runs = [made(0.6), ran("model", 2, reason="no_fit", delivered={"tried": {"copies": []}})]
    found = verdict(work, runs, best_result(NoSteps(), runs, KPI))
    assert (found.status, found.reason) == (PlanStatus.EXHAUSTED, "no small copy of the model was made")

    runs = [made(0.6), copied(small("fp16", 0.599, latency_ms=8.0), reason="target_met")]
    found = verdict(work, runs, best_result(NoSteps(), runs, KPI))
    assert (found.status, found.reason) == (PlanStatus.COMPLETED, "every step has run")
    assert found.result["precision"] == "fp16"


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.5314, "0.531"), (8, "8.000"), (99.9994, "99.999"), (1240.4, "1,240"), (-250, "-250")],
)
def test_a_large_number_needs_no_decimals(value, text):
    assert number_text(value) == text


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
