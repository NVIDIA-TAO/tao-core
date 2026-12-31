# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user reads in the chat about a round, a trial, a gear and the end of a CV plan."""

import pytest

from khai.core.workflow.names import PlanStatus
from khai.harness.cv.plan.texts import ended_text, limits_text, why

GOAL = {"metric": "retrieval_map", "target": 0.85, "direction": "maximize"}
SPEED = {"metric": "latency_ms", "target": 40, "direction": "minimize"}
ANALYZE = {"workflow": {"intent": {"analyze": True}}}
TRAIN = {"workflow": {"intent": {"train": "training"}}, "roles": ("proxy", "training", "benchmark")}
TRAIN_AND_KEEP = {**TRAIN, "workflow": {"intent": {"train": "training", "keep": "better"}}}
MINE = {"workflow": {"intent": {"mine": True}}}
SEARCH = {"gears": {"hpo": {"trials": 6}}}
RATE = {"train.optim.vision_lr": 0.000123456, "train.optim.scheduler": "linear"}
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker


def judged(value, goal=GOAL):
    """A target with its measured value."""
    met = None if goal["target"] is None else value is not None and value >= goal["target"]
    return {**goal, "value": value, "met": met}


def round_(before=0.5, after=0.61, rows=12, cause=None, settings=None, failed=None):
    """The record of the second round, or of the second trial with its ``settings``."""
    return {
        "iteration": 2,
        "action": {"trained_rows": rows, "settings": settings},
        "effect": {
            "metric_before": {} if before is None else {"retrieval_map": before},
            "metric_after": {} if after is None else {"retrieval_map": after},
            "failed": failed,
            "check": {"cause": cause, "reasons": []},
        },
    }


def delivery(**changes):
    """The delivery of a loop that has missed its target after two rounds."""
    return {
        "directory": "/work/plan-1/delivery",
        "model": "/work/plan-1/delivery/siglip2-pas.model",
        "model_size": {"bytes": 1_200_000_000, "text": "1.2 GB"},
        "files": ["siglip2-pas.model", "gap_report.json"],
        "stop": "max_rounds",
        "round": "r2",
        "targets": {"kpi": judged(0.61)},
        "kpi_change": {"baseline": 0.5},
        "test": {"test_set": "0.600 on the benchmark", "score": SCORED},
        "gpu_hours": {"used": 3.456, "budget": 5, "test_set": 0.25},
        "outcome": None,
        "next": ["allow more rounds"],
        "can_continue": True,
        "rounds": [
            {"round": "start"},
            {"round": "r1", "choice": ["mine"], "kept": True},
            {"round": "r2", "choice": ["mine"], "kept": True},
        ],
        **changes,
    }


SCORED = {"metric": "retrieval_map", "winner": 0.6, "baseline": 0.49}


def ended(desk, *, status=PlanStatus.EXHAUSTED, request=None, **changes):
    """The two paragraphs about a plan that has ended."""
    facts = desk.facts(desk.plan(**(request or {})), status=status, delivery=delivery(**changes))
    return ended_text(facts.plan, desk.work(**(request or {})), desk.requests.gears).split("\n\n")


def round_text(desk, gear, *args):
    """What a round of a gear has brought."""
    return desk.requests.gears.of(gear).round_text(*args)


def gear_text(desk, work, gear, stop, judged, better=True):
    """What a gear has brought."""
    gears = desk.requests.gears
    return gears.of(gear).ended_text(work, "siglip2-pas", why(stop, work, gears), judged, better)


# ---- the limits --------------------------------------------------------------------------------------------
def test_a_proposal_says_in_plain_words_what_the_plan_may_use(desk):
    assert desk.draft()["summary"]["execution_disclosure"] == (
        "The plan may use at most 5 GPU-hours (hours x GPUs; a step on a GPU gets 2 GPUs), 100 hours from its"
        " start and 2 rounds. When a limit is reached, KHAI stops what runs. That takes a moment, so it can"
        " use a little more. It ends earlier when the target is met or when more rounds would bring nothing."
        " The score on the test set comes last, and may use 1 GPU-hour on top of that. The plan keeps your"
        " deployment target (orin, trt), but makes no file for it."
    )


@pytest.mark.parametrize(
    ("request_", "end"),
    [
        (ANALYZE, "so it can use a little more."),
        (MINE, "so it can use a little more."),
        (TRAIN, "and may use 1 GPU-hour on top of that."),
    ],
    ids=["analyze", "mine", "train"],
)
def test_work_that_is_done_once_has_no_rounds_that_could_end_early(desk, request_, end):
    limits = desk.draft(**request_, deployment=None)["summary"]["execution_constraints"]
    text = limits_text(limits, desk.requests.gears)
    assert text.endswith(end)
    assert "round" not in text and "deployment" not in text


@pytest.mark.parametrize(
    ("search", "a_trial"),
    [
        ({}, "one training with other values of"),
        ({"epochs": 3}, "one training of 3 epochs with other values of"),
        ({"epochs": 1, "gpus_per_trial": 1}, "one training of 1 epoch on 1 GPU with other values of"),
    ],
    ids=["as the plan trains", "with epochs of its own", "on fewer GPUs"],
)
def test_a_proposal_says_what_a_search_may_do(desk, search, a_trial):
    params = {"train.optim.vision_lr": {"low": 1e-5, "high": 1e-4}, "train.optim.warmup_steps": None}
    others = dict.fromkeys(("train.optim.text_lr", "train.optim.weight_decay"))
    space = {"params": {**params, **others}}
    request = desk.draft(gears={"hpo": {"trials": 6, "space": space, **search}})
    assert (
        "Unless the target is met by then, it may go on with a search for better training settings (HPO) of"
        f" at most 6 trials. A trial is {a_trial} train.optim.scheduler and train.optim.vision_lr. The score"
    ) in request["summary"]["execution_disclosure"]


def test_a_proposal_says_that_no_file_is_made_for_the_deployment(desk):
    assert desk.draft(deployment=HERE)["summary"]["execution_disclosure"].endswith(
        "The plan keeps your deployment target (rtx-pro-6000, trt), but makes no file for it."
    )


# ---- while the plan runs -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("made", "text"),
    [
        (
            round_(),
            "round 2 of 2 has trained a model on 12 rows, which reaches retrieval_map 0.610 on the proxy set;"
            " the best one before it had 0.500",
        ),
        (
            round_(before=None),
            "round 2 of 2 has trained a model on 12 rows, which reaches retrieval_map 0.610 on the proxy set",
        ),
        (
            round_(after=None, cause="no_data_left"),
            "round 2 of 2 has trained no model, because no new row was found to train on",
        ),
        (round_(after=None), "round 2 of 2 has trained no model"),
    ],
    ids=["better", "nothing before", "no new rows", "no model"],
)
def test_a_round_in_one_sentence(desk, made, text):
    assert round_text(desk, "data", desk.work(), "done", made) == text


def test_a_failed_round_does_not_end_the_plan(desk):
    text = round_text(
        desk, "data", desk.work(), "failed", round_(after=None, failed="out of memory (op_failed)")
    )
    assert text == (
        "round 2 of 2 has failed, and the plan goes on with the best model so far: out of memory (op_failed)"
    )


@pytest.mark.parametrize(
    ("state", "made", "text"),
    [
        (
            "done",
            round_(settings=RATE),
            "trial 2 of 6 (train.optim.scheduler linear, train.optim.vision_lr 0.000123) reaches"
            " retrieval_map 0.610 on the proxy set; the best one before it had 0.500",
        ),
        (
            "done",
            round_(settings={}),
            "trial 2 of 6 (the settings of the plan) reaches retrieval_map 0.610 on the proxy set; the best"
            " one before it had 0.500",
        ),
        (
            "failed",
            round_(after=None, settings={}, failed="out of memory (op_failed)"),
            "trial 2 of 6 (the settings of the plan) has failed, and the search goes on: out of memory"
            " (op_failed)",
        ),
        ("stopped", round_(after=None, settings=RATE), ""),
    ],
    ids=["with other settings", "with those of the plan", "failed", "stopped"],
)
def test_a_trial_in_one_sentence(desk, state, made, text):
    assert round_text(desk, "hpo", desk.work(**SEARCH), state, made) == text


@pytest.mark.parametrize(
    ("better", "brought"),
    [
        (True, "its best model reaches retrieval_map 0.610"),
        (False, "no trial was better than the model before it, which reaches retrieval_map 0.610"),
    ],
)
def test_a_search_says_whether_it_has_found_something_better(desk, better, brought):
    work, found = desk.work(**SEARCH), {"kpi": judged(0.61)}
    assert gear_text(desk, work, "hpo", "max_trials", found, better) == (
        "the search for better training settings has ended, because every trial has run:"
        f" {brought} on the proxy set, and the target is 0.85 or more"
    )


def test_a_gear_says_why_it_ended_and_how_good_its_model_is(desk):
    work = desk.work(decisions={"no_gain_patience": 2})
    assert gear_text(desk, work, "data", "no_gain", {"kpi": judged(0.61)}) == (
        "the work with the model siglip2-pas has ended, because the last 2 rounds brought no better model:"
        " its best model reaches retrieval_map 0.610 on the proxy set, and the target is 0.85 or more"
    )
    analysis = desk.work(**ANALYZE)
    assert gear_text(desk, analysis, "data", "completed", {"kpi": judged(None)}) == (
        "the work with the model siglip2-pas has ended, because every step has run"
    )


def test_a_model_that_was_compared_with_nothing_is_not_called_the_best_one(desk):
    text = gear_text(desk, desk.work(**TRAIN), "data", "completed", {"kpi": judged(0.55)})
    assert text.endswith(
        "because every step has run: its trained model reaches retrieval_map 0.550 on the proxy"
        " set, and the target is 0.85 or more"
    )
    result, _ = ended(desk, request=TRAIN, targets={"kpi": judged(None)}, stop="completed")
    assert "The trained model was not scored on the proxy set. On the test set" in result
    assert "which has decided nothing, the trained model has retrieval_map 0.600" in result


def test_a_reason_that_a_step_card_adds_can_be_said_too(desk):
    assert (
        why("license_expired", desk.work(), desk.requests.gears)
        == "a step of the workflow said so (license expired)"
    )
    assert why("no_gain", desk.work(), desk.requests.gears) == "the last round brought no better model"


# ---- the end -----------------------------------------------------------------------------------------------
def test_a_plan_that_missed_its_target_says_what_it_has_and_what_can_be_done(desk):
    result, rest = ended(desk)
    assert result == (
        "Plan plan-7f3a91 has ended after 2 rounds, because every round has run. **The target was not met:**"
        " the best model reaches retrieval_map 0.610 on the proxy set, and the target is 0.85 or more. The"
        " start model had 0.500. On the test set, which has decided nothing, the best model has retrieval_map"
        " 0.600, and the start model 0.490."
    )
    assert rest == (
        "It used 3.46 of 5 GPU-hours, plus 0.25 for the test set. The model (1.2 GB), the report and the"
        " other files are in the folder /work/plan-1/delivery. What you can do next: allow more rounds. A new"
        " plan can go on from this one. It does not repeat the finished steps."
    )


GO_ON = "A new plan can go on from this one. It does not repeat the finished steps."


@pytest.mark.parametrize(
    ("status", "changes", "said"),
    [
        (PlanStatus.STOPPED, {"stop": "user_stop", "next": []}, True),
        (PlanStatus.STOPPED, {"stop": "user_stop", "next": [], "can_continue": False}, False),
        (PlanStatus.CANDIDATE_FOUND, {"stop": "target_met", "next": []}, False),
        (PlanStatus.FAILED, {"stop": "not_repaired", "next": ["fix what the error names"]}, False),
    ],
    ids=["stopped", "replaced", "target met", "failed"],
)
def test_the_end_of_a_plan_says_when_a_new_one_can_go_on(desk, status, changes, said):
    """A plan that has met its target needs none, and one that has failed can be resumed itself."""
    assert (GO_ON in ended(desk, status=status, **changes)[1]) is said


def test_the_test_set_says_how_often_it_was_used(desk):
    def told(**changes):
        test = {"test_set": "0.600 on the benchmark", "score": {**SCORED, **changes}}
        return ended(desk, test=test)[0].partition("the start model 0.490.")[2]

    assert told(times_used=1, taken_from=[]) == told() == ""  # an older plan does not say it
    assert told(times_used=2, taken_from=[]) == (
        " 2 plans have used this test set by now, which makes its score a weaker proof."
    )
    assert told(times_used=1, taken_from=["plan-1"]) == (
        " The score is the one of plan-1, because the model is the same."
    )


TRIALS = [
    {"trial": "hpo.r1", "settings": {}, "kept": False},
    {"trial": "hpo.r2", "settings": RATE, "kept": True},
    {"trial": "hpo.r3", "settings": {}, "kept": None, "failed": "out of memory (op_failed)"},
    {"trial": "hpo.r4", "settings": {}, "kept": None},  # the search has ended before it was over
]


def test_a_plan_says_which_settings_have_made_its_best_model(desk):
    analysis = {"gap_analysis": {"failure_groups": 2, "checkpoint": "data.r2"}}
    searched = {"stop": "no_settings_left", "trials": TRIALS, "outcome": analysis}
    result, _ = ended(desk, request=SEARCH, round="hpo.r2", **searched)
    assert result.startswith(
        "Plan plan-7f3a91 has ended after 2 rounds and 3 trials, because the search has no other settings to"
        " try. **The target was not met:** the best model reaches retrieval_map 0.610"
    )
    assert (
        " A trial of the search has made it, with train.optim.scheduler linear, train.optim.vision_lr"
        " 0.000123. The start model had 0.500. The gap analysis of the model before the search found 2 groups"
    ) in result
    result, _ = ended(desk, request=SEARCH, round="data.r2", **searched)
    assert "A trial of the search" not in result
    assert "The gap analysis of the best model found 2 groups" in result


def test_training_once_is_no_round_of_a_loop(desk):
    result, _ = ended(desk, request=TRAIN_AND_KEEP, round="r1")
    assert result.startswith(
        "Plan plan-7f3a91 has ended, because every step has run. **The target was not met:** the best model"
    )
    scored = {"workflow": {"intent": {"train": "training", "evaluate_after_train": True}}}
    request = {**TRAIN, **scored, **SEARCH}
    result, _ = ended(desk, request=request, round="hpo.r2", stop="max_trials", trials=TRIALS)
    assert result.startswith(
        "Plan plan-7f3a91 has ended after 3 trials, because every trial has run. **The target was not met:**"
    )


def test_a_target_that_was_met_is_said_once(desk):
    met = {"targets": {"kpi": judged(0.9)}, "stop": "target_met", "next": []}
    result, rest = ended(desk, status=PlanStatus.CANDIDATE_FOUND, **met)
    assert result.startswith(
        "Plan plan-7f3a91 has ended after 2 rounds. **The target was met:** the best model reaches"
        " retrieval_map 0.900"
    )
    assert "What you can do next" not in rest


def test_a_limit_that_nobody_measured_keeps_the_target_from_being_met(desk):
    result, _ = ended(desk, targets={"kpi": judged(0.9), "latency": {**SPEED, "value": None, "met": False}})
    assert "**Not every target was met:** the best model reaches retrieval_map 0.900" in result
    assert "Its latency_ms was not measured, and the target is 40 or less." in result


def test_a_loop_without_a_gain_hands_out_the_start_model_and_says_so(desk):
    result, _ = ended(desk, round="start", stop="no_gain", targets={"kpi": judged(0.5)})
    assert "because the last round brought no better model" in result
    assert "That is the start model: no training has made a better one." in result
    assert "The start model had" not in result


def test_a_stopped_plan_has_no_reason_to_explain(desk):
    test = {"test_set": "not scored (the plan was stopped before its model was scored)", "score": None}
    result, _ = ended(desk, status=PlanStatus.STOPPED, stop="user_stop", test=test)
    assert result.startswith("Plan plan-7f3a91 was stopped after 2 rounds. **The target was not met:**")
    assert result.endswith("Test set: not scored (the plan was stopped before its model was scored).")


@pytest.mark.parametrize(
    ("stop", "said"),
    [
        ("budget", "after 1 round, because the GPU budget is used up"),
        ("no_failures", "after 2 rounds, because the gap analysis found nothing left to fix"),
    ],
)
def test_a_round_that_was_cut_off_is_not_counted(desk, stop, said):
    """In both plans round 2 has judged no model. Only in the first one that is because it was not over."""
    rounds = [
        {"round": "r1", "choice": ["mine"], "kept": True},
        {"round": "r2", "choice": None, "kept": None},
    ]
    result, _ = ended(desk, stop=stop, rounds=[{"round": "start"}, *rounds])
    assert result.startswith(f"Plan plan-7f3a91 has ended {said}.")


def test_a_failed_plan_only_says_what_there_is(desk):
    """The chat has said already that it failed, and how the user can resume it."""
    nothing = {"model": None, "model_size": None, "files": [], "rounds": [], "targets": {"kpi": judged(None)}}
    test = {"test_set": "not scored (no benchmark was given)", "score": None}
    hours = {"used": 0.0, "budget": 5, "test_set": 0.0}
    status = PlanStatus.FAILED
    result, rest = ended(desk, status=status, stop="not_repaired", test=test, gpu_hours=hours, **nothing)
    assert result == "It has made no model."
    assert rest == "It used 0.00 of 5 GPU-hours. The report is in the folder /work/plan-1/delivery."


def test_a_gap_analysis_says_how_many_groups_it_found(desk):
    found = {"gap_analysis": {"failure_groups": 7}}
    nothing = {
        "model": None,
        "model_size": None,
        "files": ["gap_report.json"],
        "round": "start",
        "rounds": [],
    }
    result, rest = ended(
        desk,
        request=ANALYZE,
        status=PlanStatus.COMPLETED,
        stop="completed",
        targets={"kpi": judged(0.5, {**GOAL, "target": None})},
        outcome=found,
        test={"test_set": "not scored (no benchmark was given)", "score": None},
        **nothing,
    )
    assert result == (
        "Plan plan-7f3a91 has ended, because every step has run. The model reaches retrieval_map 0.500 on the"
        " proxy set. The gap analysis found 7 groups of failures."
    )
    assert "The report and the other files are in the folder" in rest


@pytest.mark.parametrize(("checkpoint", "whose"), [("start", "the start model"), ("r1", "the trained model")])
def test_a_gap_analysis_beside_a_training_says_whose_failures_it_found(desk, checkpoint, whose):
    found = {"gap_analysis": {"failure_groups": 1, "checkpoint": checkpoint}}
    result, _ = ended(desk, request=TRAIN, stop="completed", outcome=found)
    assert f"The gap analysis of {whose} found 1 group of failures." in result


def test_mined_rows_are_counted(desk):
    result, _ = ended(desk, request=MINE, stop="completed", outcome={"mining": {"mined": 12_345}}, rounds=[])
    assert result.count("It has mined 12,345 rows from the data pool.") == 1
