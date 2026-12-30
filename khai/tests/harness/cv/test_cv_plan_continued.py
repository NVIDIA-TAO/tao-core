# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user is told about a new CV plan that goes on from one that has ended."""

from dataclasses import replace

import pytest
from cv_request_support import NoSteps, copied, made, small

from khai.core.workflow.names import PlanStatus
from khai.harness.cv.plan.continued import Continuation, kept_settings
from khai.harness.cv.plan.offers import Offers
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.workflow.store import DONE, OPEN, STOPPED_ROUND, RoundRecord

LATENCY = {"task": "system", "metric": "latency_ms", "max": 10}
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
FIVE = {"deft_mining": {"iterations": 5}}
SEARCH = {"gears": {"hpo": {"trials": 6}}}


class Ended(NoSteps):
    """The store of a plan that has ended: how many rounds each gear has run (``rounds``, by gear)."""

    def __init__(self, runs, rounds):
        self._rounds = {run.run_id: self._of(run, rounds.get(run.gear, 0)) for run in runs}

    @staticmethod
    def _of(run, number):
        """The last round is the one in which the loop has stopped, unless every round has run. It is still
        open when a step of it has failed (no ``reason``)."""
        made = [RoundRecord(one, DONE, {}, {}, None, 1_000.0, 2_000.0) for one in range(1, number + 1)]
        if made and run.reason is None:
            made[-1] = replace(made[-1], state=OPEN)
        elif made and run.reason != "max_rounds":
            own = None if run.reason in ("budget", "wall_clock", "user", "supervisor") else "rounds.keep"
            stop = {"reason": run.reason, "step": own}
            made[-1] = replace(made[-1], state=STOPPED_ROUND, stop=stop)
        return made

    def rounds(self, run_id):
        """The rounds of a gear."""
        return self._rounds[run_id]


def goes_on(desk, change, *runs, rounds=None, status=PlanStatus.EXHAUSTED, **before):
    """The plan of the request ``before``, which has ended after these ``runs``, and beside it the new one,
    with ``change`` in its request."""
    plan, workflows = desk.plan(**before), desk.context.workflows
    asked = {"task": plan.spec["source_task"], "defaults_applied": plan.spec["defaults_applied"]}
    draft = desk.requests.draft(desk.requests.changed(asked, change))
    store = Ended(runs, {"data": 2, "hpo": 6} if rounds is None else rounds)
    offers = Offers(desk.context, store, desk.requests.models, desk.requests.gears)
    old, new = PlannedWork.of_plan(plan.spec, workflows), PlannedWork.of_draft(draft, workflows)
    return Continuation(offers, desk.facts(plan, *runs, status=status), old, new)


def needs(desk, change, *runs, **more):
    """What the new plan would need to get further, by gear; None when it does."""
    found = {one["code"]: one for one in goes_on(desk, change, *runs, **more).warnings()}
    return found["nothing_new"]["details"]["needs"] if "nothing_new" in found else None


def best(value, reason="max_rounds", gear="data", number=1, **more):
    """A gear that has made a model with this score, and why it has ended."""
    return replace(made(value, gear, number, rows=True, **more), reason=reason)


def rounds(number):
    """A change to this many rounds."""
    return {"deft_mining": {"iterations": number}}


def target(value):
    """A change to this target."""
    return {"kpi": {"objectives": [{"target": value}]}}


PATIENT = {"decisions": {"no_gain_patience": 2}}
SMALLER_BATCH = {"model": {"id": "siglip2-pas", "config": {"dataset": {"train": {"batch_size": 8}}}}}


# ---- the rounds --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("reason", "before", "change", "wanted"),
    [
        ("max_rounds", {}, {}, ["more than 2 rounds"]),
        ("max_rounds", {}, rounds(1), ["more than 2 rounds"]),
        ("max_rounds", {}, rounds(3), None),
        ("no_gain", {}, {}, ["more than 2 rounds", "decisions.no_gain_patience above 1"]),
        ("no_gain", FIVE, rounds(8), ["decisions.no_gain_patience above 1"]),
        ("no_gain", {}, PATIENT, ["more than 2 rounds"]),
        ("no_gain", FIVE, PATIENT, None),
        ("no_data_left", FIVE, rounds(8), ["other images in the data pool"]),
        ("budget", {}, {}, None),
        ("budget", {}, rounds(1), ["more than 1 round"]),
        ("user", {}, {}, None),
        ("supervisor", {}, {}, None),
        (None, {}, {}, None),
    ],
)
def test_a_loop_gets_further_only_when_nothing_stops_it_there_again(desk, reason, before, change, wanted):
    found = needs(desk, change, best(0.6, reason), **before)
    assert found == (None if wanted is None else {"data": wanted})


@pytest.mark.parametrize(
    ("change", "wanted"),
    [({}, ["a harder target"]), (target(0.86), ["a harder target"]), (target(0.9), None)],
    ids=["the same target", "one that is met too", "one that is missed"],
)
def test_a_target_that_is_met_stops_the_new_plan_too(desk, change, wanted):
    found = needs(desk, change, best(0.87, "target_met"), status=PlanStatus.CANDIDATE_FOUND, **FIVE)
    assert found == (None if wanted is None else {"data": wanted})


@pytest.mark.parametrize(
    "change",
    [
        {"deft_mining": {"epochs": 1}},
        {"methods": {"gap_analysis": {"name": "task_metrics"}}},
        SMALLER_BATCH,
    ],
    ids=["epochs", "method", "training settings"],
)
def test_other_steps_are_always_something_new(desk, change):
    assert needs(desk, change, best(0.6)) is None


def test_what_the_earlier_plan_has_not_finished_is_something_new(desk):
    assert needs(desk, {}, best(0.6), status=PlanStatus.FAILED) is None
    unscored = replace(best(0.6), detail={"final": {"halted": "budget"}})
    assert needs(desk, {}, unscored) is None
    assert needs(desk, {}, rounds={}, status=PlanStatus.STOPPED) is None  # nothing has run


def test_work_that_is_done_once_is_done(desk):
    analyze = {"workflow": {"intent": {"analyze": True}}}
    found = needs(desk, {}, best(0.6, "completed"), rounds={}, **analyze)
    assert found == {"data": ["other work, data or settings"]}


# ---- a search for better training settings -----------------------------------------------------------------
def test_a_search_is_something_new_only_when_the_target_is_missed(desk):
    assert needs(desk, SEARCH, best(0.6)) is None
    met = best(0.87, "target_met")
    assert needs(desk, SEARCH, met, **FIVE) == {"data": ["a harder target"]}


@pytest.mark.parametrize(
    ("change", "more"),
    [
        ({}, {"hpo": ["more than 6 trials"]}),
        ({"gears": {"hpo": None}}, {}),
        ({"gears": {"hpo": {"trials": 9}}}, None),
        ({"gears": {"hpo": {"seed": 7}}}, None),
    ],
    ids=["the same", "no search", "more trials", "other trials"],
)
def test_a_search_gets_further_with_more_trials_or_others(desk, change, more):
    runs = best(0.6), best(0.7, gear="hpo", number=2, model="b")
    found = needs(desk, change, *runs, **SEARCH)
    assert found == (None if more is None else {"data": ["more than 2 rounds"], **more})


# ---- small copies of the model -----------------------------------------------------------------------------
COPIES = {
    "kpi": {"objectives": [{"target": 0.85}], "guards": [LATENCY]},
    "deployment": HERE,
    "gears": {"model": {"precisions": ["fp16"]}},
}
BOTH = {"gears": {"model": {"precisions": ["fp16", "int8"]}}}
MET = best(0.9, "target_met")


def limit(value):
    """A change to this limit of the latency."""
    return {"kpi": {"guards": [{**LATENCY, "max": value}]}}


@pytest.mark.parametrize(
    ("change", "gets_further"),
    [({}, False), (BOTH, False), (limit(6), False), ({**BOTH, **limit(6)}, True), (limit(9), False)],
    ids=["the same", "another copy", "faster", "faster, with another copy", "a limit that it keeps too"],
)
def test_a_copy_that_meets_every_target_is_the_last_one(desk, change, gets_further):
    copy = copied(small("fp16", 0.88, latency_ms=8.0), reason="target_met")
    found = needs(desk, change, MET, copy, rounds={"data": 2, "model": 1}, **COPIES)
    wanted = {"data": ["more than 2 rounds", "a harder target"]}
    assert found == (None if gets_further else {**wanted, "model": ["other targets, or another precision"]})


@pytest.mark.parametrize(
    ("score", "change", "gets_further"),
    [
        (0.88, {}, False),
        (0.88, BOTH, True),
        (0.88, limit(20), True),
        (0.88, limit(11), False),
        (0.8, BOTH, False),
    ],
    ids=["the same", "another copy", "slower", "not slow enough", "too inaccurate for another one"],
)
def test_copies_that_all_miss_something_need_another_one_or_other_targets(desk, score, change, gets_further):
    misses = ["latency_ms"] if score > 0.85 else ["retrieval_map", "latency_ms"]
    copy = copied(small("fp16", score, *misses, latency_ms=12.0), reason="no_fit")
    found = needs(desk, change, MET, copy, rounds={"data": 2, "model": 1}, **COPIES)
    assert (found is None) is gets_further
    if not gets_further:
        assert found["model"] == ["other targets, or another precision"]


def test_small_copies_of_a_model_that_is_good_enough_are_something_new(desk):
    more = {"gears": {"model": {}}}
    assert needs(desk, more, MET, deployment=HERE, **FIVE) is None


# ---- the steps of the site's own skills --------------------------------------------------------------------
CHECK = """
name: label-check
description: Remove mined rows whose caption does not fit the image.
task: {type: docker, image: tools, command: [check, "${inputs.rows}", "${with.min_score}", "${with.words}"]}
requirements: {gpu: 1}
inputs: {rows: {format: khai.selection}}
params:
  min_score: {type: number, default: 0.25}
  words: {type: string, required: false}
outputs: {rows: {format: khai.selection, path: rows.json}}
"""


def own(**settings):
    """What a request says about that step."""
    step = {"uses": "label-check", "purpose": "Check the captions"}
    return {"extra_steps": [{**step, **({"settings": settings} if settings else {})}]}


@pytest.mark.parametrize(
    ("before", "change", "something_new"),
    [
        ({}, own(), True),
        (own(), {"extra_steps": None}, True),
        (own(), own(min_score=0.5), True),
        (own(min_score=0.5), {}, False),
    ],
    ids=["one more", "without it", "another setting", "the same"],
)
def test_other_steps_of_the_site_are_something_new(desk, before, change, something_new):
    desk.own_skills(CHECK)
    found = needs(desk, change, best(0.6), **before)
    assert found == (None if something_new else {"data": ["more than 2 rounds"]})


@pytest.mark.parametrize(
    ("change", "stays"),
    [
        (rounds(4), True),
        (SMALLER_BATCH, True),
        (own(min_score=0.5), False),
        ({"extra_steps": None}, False),
    ],
    ids=["more rounds", "the model", "another setting", "without the step"],
)
def test_an_agreed_setting_of_such_a_step_holds_while_the_request_says_the_same_about_it(desk, change, stays):
    desk.own_skills(CHECK)
    found = goes_on(desk, change, best(0.6), **own())
    agreed = {"label-check": {"words": "hats"}}
    assert kept_settings(agreed, found.old, found.new, desk.requests.gears) == (agreed if stays else {})


# ---- what the user is told ---------------------------------------------------------------------------------
def test_the_facts_say_how_far_the_earlier_plan_came_and_what_is_different(desk):
    runs = best(0.6, "no_gain"), best(0.7, gear="hpo", number=2, model="b")
    found = goes_on(desk, {**rounds(4), **target(0.8), "budget": {"gpu_hours": 3}}, *runs, **SEARCH).facts()
    assert found == {
        "gears": [
            {
                "gear": "data",
                "rounds": 2,
                "reason": "no_gain",
                "why": "the last round brought no better model",
            },
            {"gear": "hpo", "rounds": 6, "reason": "max_rounds", "why": "every trial has run"},
        ],
        "best": {"retrieval_map": 0.7},
        "different": [
            "the GPU budget goes from 5 to 3 GPU-hours",
            "the number of rounds goes from 2 to 4",
            "the target for retrieval_map goes from 0.85 to 0.8",
        ],
    }


def test_a_round_that_was_cut_off_does_not_count(desk):
    [gear] = goes_on(desk, {}, best(0.6, "budget")).facts()["gears"]
    assert (gear["rounds"], gear["why"]) == (1, "the GPU budget is used up")
    [gear] = goes_on(desk, {}, best(0.6, None)).facts()["gears"]
    assert gear == {"gear": "data", "rounds": 1, "reason": None, "why": "a step of it has failed"}


def test_the_warning_says_what_would_get_the_plan_further(desk):
    runs = best(0.6, "no_gain"), best(0.7, gear="hpo", number=2, model="b")
    found = goes_on(desk, {}, *runs, **SEARCH)
    plan_id = found.before.plan.plan_id
    [warning] = found.warnings()
    assert warning["message"] == (
        f"The new plan would stop where {plan_id} has stopped, without anything new, unless the files in its"
        " data folders have changed. To get further, it needs: in the gear data, more than 2 rounds and"
        " decisions.no_gain_patience above 1; in the gear hpo, more than 6 trials."
    )


def test_another_number_of_gpus_makes_the_finished_steps_useless(desk):
    found = list(goes_on(desk, {"gpu_count": 2}, best(0.6), gpu_count=1).warnings())
    assert [one["code"] for one in found] == ["gpu_count_changed"]
    assert "had 1 GPU, and a step of the new plan gets 2 GPUs" in found[0]["message"]
    assert "with gpu_count 1" in found[0]["message"]
    nothing_ran = goes_on(desk, {"gpu_count": 2}, rounds={}, gpu_count=1)
    assert list(nothing_ran.warnings()) == []


# ---- what the user has agreed to ---------------------------------------------------------------------------
BATCH = {"dataset.train.batch_size": 16}
AGREED = {
    "data-gear/train/train": {"epochs": 2, "hyperparameters": BATCH},
    "data-gear/mine": {"max_samples": 500},
    "model-gear/quantize": {"calibration_samples": 100},
}
TRAINING, MINING, COPYING = AGREED


@pytest.mark.parametrize(
    ("change", "kept"),
    [
        (rounds(4), AGREED),
        ({"deft_mining": {"epochs": 3}}, {**AGREED, TRAINING: {"hyperparameters": BATCH}}),
        (SMALLER_BATCH, {}),
        ({"methods": {"mining": {"name": "knn_embedding"}}}, {TRAINING: AGREED[TRAINING]}),
        ({"gears": {"model": None}}, {TRAINING: AGREED[TRAINING], MINING: AGREED[MINING]}),
        ({"deployment": {"batch": 4}}, {TRAINING: AGREED[TRAINING], MINING: AGREED[MINING]}),
    ],
    ids=["more rounds", "epochs", "the model", "a method", "no copies", "the deployment"],
)
def test_an_agreed_setting_holds_until_the_request_says_something_else_about_it(desk, change, kept):
    before = {"deployment": HERE, "gears": {"model": {}}}
    found = goes_on(desk, change, best(0.6), **before)
    assert kept_settings(AGREED, found.old, found.new, desk.requests.gears) == kept
