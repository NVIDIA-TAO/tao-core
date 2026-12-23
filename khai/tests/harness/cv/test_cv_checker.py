# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KPI & Config checker reports what is unmet, never which gear fixes it: the branch and the
unmet objectives and guards for each KPI x deployment case, the coded stop rules, a bounded answer,
and how a value stored under an earlier branch name reads."""

from unittest import mock

import pytest

from khai.core.cv.schema import RunResult
from khai.core.cv.schema.components import CheckResult
from khai.core.cv.schema.decisions import NextBranchDecision
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import BRANCH_READ_AS, Branch, KpiStatus, StopCause
from khai.core.cv.workflows.declarations import Declarations, installed
from khai.core.errors import KhaiError
from khai.harness.cv.errors import DecisionRequired
from khai.harness.cv.runner.results import Stop, checker_verdict, outcome
from khai.harness.cv.runner.steps.checker import (
    Check,
    KpiChecker,
    Progress,
    bound,
    next_branch,
    unmet,
)

TASK_KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}
DEPLOYMENT = {"device": "orin", "runtime": "trt"}
NOTHING = {"objectives": [], "guards": []}
ANSWER = {"schema_version": 1, "rationale": "keep improving"}
REQUEST = {
    "evaluation": {"metrics": {"m": 0.9}},
    "kpi": TASK_KPI,
    "deployment": DEPLOYMENT,
    "progress": {"round": 1, "rounds": 3},
}


def checked(metric, deployment=DEPLOYMENT, progress=Progress(1, 3)):
    return Check(TASK_KPI, {"m": metric}, deployment, progress)


def _guarded(metrics):
    """A check whose KPI also has a guard on the model's task (``recall`` at least 0.3)."""
    guards = [*TASK_KPI["guards"], {"task": "t", "metric": "recall", "min": 0.3}]
    return Check({**TASK_KPI, "guards": guards}, metrics, DEPLOYMENT, Progress(1, 3))


def test_the_branch_for_each_kpi_and_deployment_case():
    # KPI met, latency to be met
    assert next_branch(checked(0.9))["branch"] == Branch.SYSTEM_UNMET
    met = next_branch(checked(0.9, deployment=None))  # no deployment: no limit to meet
    assert (met["branch"], met["cause"]) == (Branch.STOP, StopCause.KPI_TARGET_REACHED)
    no_limits = Check({"objectives": TASK_KPI["objectives"]}, {"m": 0.9}, DEPLOYMENT, Progress(1, 3))
    assert next_branch(no_limits)["branch"] == Branch.STOP
    assert next_branch(checked(0.1))["branch"] == Branch.TASK_UNMET  # KPI not met
    # An in-task guard is part of the KPI on the task
    assert next_branch(_guarded({"m": 0.9, "recall": 0.1}))["branch"] == Branch.TASK_UNMET
    last_round = next_branch(checked(0.9, deployment=None, progress=Progress(3, 3)))
    assert last_round["cause"] == StopCause.KPI_TARGET_REACHED  # the KPI rule comes first


def test_a_verdict_lists_the_unmet_objectives_and_guards_by_metric():
    missed = next_branch(checked(0.1))
    assert missed["unmet"] == {"objectives": ["m"], "guards": ["latency_ms"]}
    limited = next_branch(checked(0.9))
    assert (limited["branch"], limited["unmet"]) == (
        Branch.SYSTEM_UNMET,
        {"objectives": [], "guards": ["latency_ms"]},
    )
    assert next_branch(checked(0.9, deployment=None))["unmet"] == NOTHING
    broken = next_branch(_guarded({"m": 0.9, "recall": 0.1}))
    assert broken["unmet"] == {"objectives": [], "guards": ["recall", "latency_ms"]}
    assert unmet(_guarded({"m": 0.9, "recall": 0.4})) == {"objectives": [], "guards": ["latency_ms"]}
    assert CheckResult.check({"schema_version": 1, **missed}, "verdict")["unmet"] == missed["unmet"]


def test_the_coded_rules_that_end_the_loop():
    """Rounds, data and gain end the loop with a task_unmet outcome (another stage or model may
    still meet the KPI); the budget ends the plan."""
    cases = {
        Progress(3, 3): (Branch.TASK_UNMET, StopCause.GRAPH_COMPLETED),
        Progress(1, 3, selected=0): (Branch.TASK_UNMET, StopCause.ANNOTATED_POOL_EXHAUSTED),
        Progress(2, 3, kept=(True, False)): (Branch.TASK_UNMET, StopCause.NO_IMPROVEMENT),
        Progress(1, 3, time_left_s=0.0): (Branch.STOP, StopCause.BUDGET_EXHAUSTED),
        # the loop's time: the loop ends as after its last round, the plan goes on
        Progress(1, 3, loop_time_left_s=0.0): (Branch.TASK_UNMET, StopCause.GRAPH_COMPLETED),
    }
    for progress, expected in cases.items():
        verdict = next_branch(checked(0.1, progress=progress))
        assert (verdict["branch"], verdict["cause"]) == expected
    timed_out = next_branch(checked(0.1, progress=Progress(1, 3, loop_time_left_s=-5.0)))
    assert "loop's time is used up" in timed_out["reasons"][0]
    busy = Progress(2, 3, kept=(False, True), selected=4, time_left_s=60.0, loop_time_left_s=60.0)
    going = next_branch(checked(0.1, progress=busy))
    assert (going["branch"], going["cause"]) == (Branch.TASK_UNMET, "")  # the next round runs


def test_the_no_gain_patience_lets_rounds_without_a_kept_candidate_go_on():
    cases = {
        (False,): "",
        (True, False): "",
        (False, False): StopCause.NO_IMPROVEMENT,
        (False, True, False): "",
        (True, False, False): StopCause.NO_IMPROVEMENT,
    }
    for kept, cause in cases.items():
        progress = Progress(len(kept), 5, kept=kept, selected=4, patience=2)
        verdict = next_branch(checked(0.1, progress=progress))
        assert (verdict["branch"], verdict["cause"]) == (Branch.TASK_UNMET, cause)
    ended = next_branch(checked(0.1, progress=Progress(2, 5, kept=(False, False), patience=2)))
    assert "last 2 rounds" in ended["reasons"][0]


def test_an_answer_is_bounded_by_the_coded_rules():
    again = bound(checked(0.9), {**ANSWER, "branch": "task_unmet"})
    assert (again["branch"], again["unmet"]["guards"]) == (Branch.TASK_UNMET, ["latency_ms"])
    stopped = bound(checked(0.1), {**ANSWER, "branch": "stop"})
    assert (stopped["branch"], stopped["cause"]) == (Branch.STOP, StopCause.NO_IMPROVEMENT)
    ended = bound(checked(0.9, progress=Progress(3, 3)), {**ANSWER, "branch": "task_unmet"})
    assert (ended["branch"], ended["cause"]) == (Branch.TASK_UNMET, StopCause.GRAPH_COMPLETED)
    refused = (
        (checked(0.1), "system_unmet"),
        (checked(0.1, progress=Progress(1, 3, time_left_s=0.0)), "task_unmet"),
        (checked(0.9, deployment=None), "system_unmet"),
    )
    for check, branch in refused:
        with pytest.raises(KhaiError) as caught:
            bound(check, {**ANSWER, "branch": branch})
        assert caught.value.code == "invalid_arguments"
    with pytest.raises(ValueError):
        bound(checked(0.1), {"schema_version": 1, "branch": "sideways"})


def test_the_component_answers_itself_or_bounds_a_submitted_answer():
    policy = KpiChecker().invoke_with_context(REQUEST, mock.Mock(control=None, decision=None))
    assert (policy["branch"], policy["schema_version"]) == (Branch.SYSTEM_UNMET, 1)
    assert policy["unmet"] == {"objectives": [], "guards": ["latency_ms"]}
    answering = mock.Mock(
        control=mock.Mock(deadline=None, loop_deadline=None),
        decision={"schema_version": 1, "branch": "task_unmet"},
    )
    assert KpiChecker().invoke_with_context(REQUEST, answering)["branch"] == Branch.TASK_UNMET
    late = KpiChecker().invoke_with_context(
        {**REQUEST, "evaluation": {"metrics": {"m": 0.1}}},
        mock.Mock(control=mock.Mock(deadline=0.0, loop_deadline=None), decision=None),
    )
    assert late["cause"] == StopCause.BUDGET_EXHAUSTED  # the wall-time deadline passed


def test_an_asking_checker_parks_with_the_verdict_as_recommendation():
    with pytest.raises(DecisionRequired) as raised:
        KpiChecker().invoke_with_context(
            {**REQUEST, "ask": True}, mock.Mock(control=None, decision=None)
        )
    ask = raised.value.ask
    assert (ask.point, ask.recommendation["branch"]) == ("next_branch", Branch.SYSTEM_UNMET)
    assert ask.recommendation["unmet"] == {"objectives": [], "guards": ["latency_ms"]}


def test_a_branch_stored_under_its_earlier_name_reads_as_what_is_unmet():
    """An answer parked, a verdict saved or a run result written before the checker stopped naming
    gears: ``data_gear`` reads as ``task_unmet`` and ``model_gear`` as ``system_unmet``, in one
    place (``vocab.Branch``); a new answer may only use the present values."""
    assert BRANCH_READ_AS == {"data_gear": "task_unmet", "model_gear": "system_unmet"}
    assert (Branch("data_gear"), Branch("model_gear")) == (Branch.TASK_UNMET, Branch.SYSTEM_UNMET)
    with pytest.raises(ValueError):
        Branch("hpo_gear")
    # a stored answer
    assert bound(checked(0.9), {**ANSWER, "branch": "data_gear"})["branch"] == Branch.TASK_UNMET
    assert bound(checked(0.9), {**ANSWER, "branch": "model_gear"})["branch"] == Branch.SYSTEM_UNMET
    # a saved verdict: the run's outcome, and the verdict itself as the checker gave it
    saved = {"branch": "model_gear", "cause": "kpi_target_reached", "reasons": ["KPI met"]}
    reached = Stop("kpi_target_reached", "target_met")
    assert outcome([{"metrics": {}}, saved], reached, KpiStatus.MET) == "system_unmet"
    assert checker_verdict([saved]) is saved
    assert CheckResult.parse({"schema_version": 1, **saved}).branch == Branch.SYSTEM_UNMET
    # a stored run result
    result = {
        "schema_version": 1,
        "run_id": "r",
        "status": "succeeded",
        "kpi_status": "unmet",
        "outcome": "data_gear",
    }
    assert RunResult.parse(result).outcome == Branch.TASK_UNMET
    # what a new answer may say
    assert json_schema(NextBranchDecision)["properties"]["branch"]["enum"] == [
        "task_unmet",
        "system_unmet",
        "stop",
    ]


def test_a_run_without_a_checker_ends_task_unmet_until_its_kpi_is_met():
    assert checker_verdict([{"metrics": {"m": 0.1}}]) is None
    # a run that evaluated and did not meet stays task_unmet; one that measured nothing stops —
    # no stage or model can improve what was not measured
    assert outcome([], Stop("graph_completed", "max_rounds"), KpiStatus.UNMET) == "stop"
    evaluated = [{"metrics": {"m": 0.1}}]
    assert outcome(evaluated, Stop("graph_completed", "max_rounds"), KpiStatus.UNMET) == "task_unmet"
    assert outcome([], Stop("kpi_target_reached", "target_met"), KpiStatus.MET) == "stop"
    unmet = [{"branch": "task_unmet", "cause": ""}]
    assert outcome(unmet, Stop("cancel_requested", "user"), KpiStatus.UNMET) == "stop"


def test_a_gears_own_review_stop_ends_the_plan_and_its_other_stops_do_not():
    """A gear's cause is text the engine passes on: the reason its ``gear.yaml`` ``stops`` declares
    says what it does to the plan (``needs_review``: a person must review)."""
    unmet = [{"branch": "task_unmet", "cause": ""}]
    assert outcome(unmet, Stop("toy_needs_a_person", "needs_review"), KpiStatus.UNMET) == "stop"
    assert outcome(unmet, Stop("toy_found_nothing", "no_gain"), KpiStatus.UNMET) == "task_unmet"
    assert outcome(unmet, Stop("toy_undeclared", ""), KpiStatus.UNMET) == "task_unmet"
    # the engine's unanswered decision keeps the checker's verdict, as before
    assert outcome(unmet, Stop("decision_unanswered", "needs_review"), KpiStatus.UNMET) == "task_unmet"


def test_a_stop_reads_a_gears_declared_reason_from_the_installed_declarations():
    gear = {"name": "toy", "title": "Toy", "stops": {"toy_needs_a_person": "needs_review"}}
    with installed({"gears": {"toy": {"gear": gear}}}):
        assert Stop.of({"reason": "toy_needs_a_person"}) == Stop("toy_needs_a_person", "needs_review")
        assert Stop.of({"reason": "toy_undeclared"}) == Stop("toy_undeclared", "")
        assert Stop.of({"reason": "cancel_requested"}) == Stop("cancel_requested", "user")
        assert Stop.of({"reason": None}) == Stop("", "")


def test_a_gear_may_not_declare_an_engine_stop_cause_or_an_unknown_reason():
    gear = {"name": "toy", "title": "Toy"}
    for stops in ({"cancel_requested": "user"}, {"toy_stop": "toy_reason"}):
        with pytest.raises(ValueError):
            Declarations.model_validate({"gears": {"toy": {"gear": {**gear, "stops": stops}}}})
