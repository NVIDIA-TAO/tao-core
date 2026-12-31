# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole CV plans, from the approved request to the folder that the user gets.

Everything is KHAI's own but the model (``worker_image``). It scores 0.5, and 0.01 more for each row that it
was trained on. A round mines 3 rows. From round 2 on the gap analysis also advises to generate, which makes
100 rows. So the usual plan (two rounds, target 0.85) meets its target in round 2; with a model that learns
slower (``SLOW``) it never does.
"""

import json
import logging
from dataclasses import replace

import pytest
from cv_bench_support import BAGS, HATS
from cv_gateway_support import (
    ALWAYS,
    FAILURES,
    MODEL_FILES,
    TRAINING,
    Folder,
    fails_once,
    intent,
    outputs,
    train,
)
from plan_support import ANNA
from workflow_support import RunningClock, until

from khai.core.cv.validation import file_sha256
from khai.core.workflow.names import CommandKind, StepState
from khai.harness.cv.report import files
from khai.harness.workflow.site_containers import SiteContainers
from khai.harness.workflow.store import FINAL, OPEN

SLOW = {"gain": 0.0001}
BETTER_DATA = ["add labelled images of accessory=black hat", "add labelled images of accessory=black bag"]
SEARCH = "let KHAI search for better training settings (HPO)"
NOTHING_LEFT = (
    "check the target and the tuning set, or let the gap analysis report smaller groups (minimum_support):"
    " it finds nothing left to fix"
)


def stands_still(gateway, step="rounds.train", round=2, **changes):
    """A plan that waits for its supervisor, because a step has failed."""
    fails_once(gateway, f"{step}.r{round}")
    plan_id = gateway.start(**changes)
    view = gateway.finish(plan_id)
    assert (view["status"], view.get("delivery")) == ("awaiting_decision", None)
    assert "the loss is not a number" in view["reason"]
    return plan_id


# ---- the loop ----------------------------------------------------------------------------------------------
def test_a_plan_that_meets_its_target_delivers_its_best_model(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start()
    work, target = gateway.view(plan_id)["work"], gateway.view(plan_id)["targets"]["kpi"]
    assert work == {"id": "deft_mining", "title": work["title"], "rounds": 2}
    assert (target["target"], target["value"], target["met"]) == (0.85, None, False)  # nothing has run
    view = gateway.finish(plan_id)
    assert view["status"] == "candidate_found"
    assert view["reason"] == (
        "the gear data has ended (target_met), and no other gear is left: retrieval_map is 1.000, and the"
        " target is 0.85 or more"
    )
    found, folder = view["delivery"], Folder(gateway, plan_id)
    assert (found["stop"], found["round"], found["next"]) == ("target_met", "r2", [])
    assert (found["targets"]["kpi"]["value"], found["targets"]["kpi"]["met"]) == (1.0, True)
    assert (found["kpi_change"]["baseline"], found["kpi_change"]["candidate"]) == (0.5, 1.0)
    score = found["test"]["score"]
    assert (score["winner"], score["baseline"], score["of"]) == (1.0, 0.5, 4)
    assert found["gpu_hours"]["used"] > 0 and found["gpu_hours"]["test_set"] > 0
    used = found["cost"]  # what the plan used, for Intake to explain (the skill run-report)
    assert used["plan"]["gpu_hours"] == found["gpu_hours"]["used"]
    assert [one["round"] for one in used["by_round"]] == ["r1", "r2"]
    assert all(0 < one["gpu_hours"] <= used["plan"]["gpu_hours"] for one in used["by_round"])

    delivered = {*FAILURES, *MODEL_FILES, "root_cause_report_round_02.md"}
    assert set(found["files"]) == delivered
    assert folder.files == delivered | ALWAYS
    made = outputs(gateway, plan_id, "rounds.train", 2)
    card = folder.read("model_card.json")
    assert file_sha256(folder.path / card["file"]) == card["sha256"] == made["checkpoint"]["sha256"]
    log = made["log"]["training_log.jsonl"]
    assert file_sha256(folder.path / "training" / "training_log.jsonl") == log["sha256"]
    assert folder.report[0] == f"# KHAI run {plan_id}: reached the target"
    assert folder.read("report.json")["header"]["target_met"] is True
    standing = folder.read("report.json")["root_cause_standing"]  # from the ledger of the last gap analysis
    ledger = folder.read("root_cause_ledger.json")
    assert (standing["latest_round"], standing["found"]) == (2, len(ledger["causes"]))
    assert "## I. Root cause to result" in folder.report and "## II. Root cause analysis" in folder.report

    [(event, text)] = gateway.told(plan_id)
    assert event == "ended"
    assert "**The target was met:** the best model reaches retrieval_map 1.000 on the proxy set" in text
    assert "the best model has retrieval_map 1.000, and the start model 0.500" in text
    assert str(folder.path) in text


def test_a_plan_that_misses_its_target_delivers_the_best_that_it_has(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    plan_id = gateway.start()
    view = gateway.finish(plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "max_rounds", "r2")
    assert found["targets"]["kpi"]["value"] == found["test"]["score"]["winner"] == 0.5106
    assert found["next"] == ["allow more rounds", SEARCH, *BETTER_DATA]
    assert Folder(gateway, plan_id).report[0] == f"# KHAI run {plan_id}: short of the target"
    [(_, text)] = gateway.told(plan_id)
    assert f"Plan {plan_id} has ended after 2 rounds, because every round has run." in text
    assert "**The target was not met:** the best model reaches retrieval_map 0.511 on the proxy set" in text


@pytest.mark.parametrize(
    ("until", "best", "over"),
    [(0, "start", "after 1 round"), (3, "r1", "after 2 rounds")],
    ids=["the start model fails nowhere", "round 1 has repaired every failure"],
)
def test_a_plan_ends_well_when_nothing_is_left_to_fix(cv_gateway, until, best, over):
    """The ledger still has the causes of round 1 then, and it advises to generate for one of them."""
    groups = [{**group, "until": until} for group in (HATS, BAGS)]
    gateway = cv_gateway(model={**SLOW, "groups": groups})
    plan_id = gateway.start(deft_mining={"iterations": 3})
    view, folder = gateway.finish(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "no_failures", best)
    assert found["next"] == [NOTHING_LEFT]

    last = found["rounds"][-1]
    assert (last["choice"], last["added"], last["kept"], last["scores"]) == (None, None, None, {})
    run = gateway.engine_store.runs(plan_id)[-1]
    worked = {
        one.key.step
        for one in gateway.engine_store.tries(run.run_id)
        if f"r{one.key.round}" == last["round"] and one.state is StepState.SUCCEEDED
    }
    assert worked == {"rounds.gap", "rounds.route"}
    causes = folder.read("root_cause_ledger.json")["causes"].values()
    advice = [cause["suggestion"]["action"] for cause in causes]
    assert advice == ([] if best == "start" else ["mine", "generate"])

    aimed_at = "| nothing: no failure is left |"  # in the rounds summary
    assert any(line.startswith(f"| {last['round']} |") and aimed_at in line for line in folder.report)
    [(_, told)] = gateway.told(plan_id)
    assert f"has ended {over}, because the gap analysis found nothing left to fix." in told
    assert NOTHING_LEFT in told


def test_a_plan_whose_failures_need_a_person_shows_them(cv_gateway):
    gateway = cv_gateway(model={**SLOW, "groups": [HATS, {**BAGS, "kind": "nobody.knows"}]})
    plan_id = gateway.start()
    found, report = gateway.finish(plan_id)["delivery"], Folder(gateway, plan_id).report
    look = "look at the failures in the gap report: no rule for the failures of the kind nobody.knows"
    assert (found["stop"], found["round"], found["next"]) == ("needs_review", "start", [look])
    # each cause's row, in the root-cause report of the ledger, has the share that the run gives it
    assert any("| accessory=black hat |" in line and "| n/a (2 affected in r1) |" in line for line in report)
    assert any("| accessory=black bag |" in line and "| n/a (1 affected in r1) |" in line for line in report)
    aimed_at = "| nothing: a person has to look at the failures first |"  # in the rounds summary
    assert any(line.startswith("| r1 |") and aimed_at in line for line in report)
    assert not any("every failure goes to mining" in line for line in report)  # nothing was mined


def test_the_supervisor_may_try_another_model_when_the_target_is_missed(cv_gateway):
    gateway = cv_gateway(model=SLOW, bindings=[{"id": "siglip2-pas-b", "model": "siglip2-pas"}])
    plan_id = gateway.start(
        task="embedding.retrieval.v1",
        model={"candidates": ["siglip2-pas", "siglip2-pas-b"], "max_candidates": 2},
        kpi={"objectives": [{"metric": "retrieval_map", "target": 0.85}]},
        deft_mining={"iterations": 1},
    )
    first = gateway.finish(plan_id)
    assert (first["status"], first["reason"]) == (
        "awaiting_decision",
        "the gear data has ended (max_rounds). What runs next?",
    )
    assert (first["targets"]["kpi"]["value"], first["targets"]["kpi"]["met"]) == (0.5003, False)
    [choice] = first["next_gears"]
    assert choice["gear"] == "data-2"
    assert choice["why"] == "the target is missed, and the plan may also try the model siglip2-pas-b"

    view = gateway.finish(plan_id, "data-2")
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("exhausted", "max_rounds")
    assert [one["model"] for one in view["models"]] == ["siglip2-pas", "siglip2-pas-b"]
    names = [one["round"] for one in found["rounds"]]
    assert names == ["data.start", "data.r1", "data-2.start", "data-2.r1"]
    assert found["round"] == "data.r1"  # both are equally good, and the first one stays the best
    assert found["test"]["score"]["winner"] == 0.5003


# ---- work that is no loop ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("wishes", "files", "said"),
    [
        ({"evaluate": True}, set(), "The model reaches retrieval_map 0.500 on the proxy set"),
        (
            {"analyze": True},
            {*FAILURES, "root_cause_report_round_01.md"},
            "The gap analysis found 2 groups of failures.",
        ),
    ],
    ids=["score", "find the failures"],
)
def test_a_plan_that_trains_nothing_delivers_what_it_has_found(cv_gateway, wishes, files, said):
    gateway = cv_gateway()
    plan_id = gateway.start(**intent(**wishes))
    view = gateway.finish(plan_id)
    assert (view["status"], view["reason"]) == (
        "completed",
        "the gear data has ended (completed), and no other gear is left: every step has run",
    )
    found = view["delivery"]
    assert (found["model"], found["targets"]["kpi"]["value"]) == (None, 0.5)
    no_score = "not scored (the plan's workflow delivers no model to score)"
    assert found["test"] == {"test_set": no_score, "score": None}
    assert Folder(gateway, plan_id).files == files | ALWAYS
    [(_, text)] = gateway.told(plan_id)
    assert said in text
    assert "train" not in text


def test_a_plan_that_has_ended_closes_what_its_steps_have_left_open(cv_gateway, monkeypatch):
    """A worker may not answer when a step wants to close its container."""
    left = []
    monkeypatch.setattr(SiteContainers, "let_go", lambda self, call, container: left.append(container.name))
    gateway = cv_gateway()
    plan_id = gateway.start(**intent(evaluate=True))
    assert gateway.finish(plan_id)["status"] == "completed" and left
    until(lambda: not gateway.site.docker().open_containers(), "the worker closes them")


def test_a_plan_that_only_mines_delivers_the_mined_rows(cv_gateway):
    """Until now such a plan delivered no row."""
    gateway = cv_gateway()
    plan_id = gateway.start(**intent(mine=True))
    view, folder = gateway.finish(plan_id), Folder(gateway, plan_id)
    assert (view["status"], view["delivery"]["model"]) == ("completed", None)
    mined = {"mined_samples.jsonl", "mined_selection.json"}
    assert folder.files == {*ALWAYS, *FAILURES, *mined, "root_cause_report_round_01.md"}
    rows = [json.loads(line) for line in (folder.path / "mined_samples.jsonl").read_text().splitlines()]
    assert [row["sample_id"] for row in rows] == ["p2", "p3", "p4"]  # p1 shows a person of the test set
    selection = folder.read("mined_selection.json")
    assert selection["by_kind"] == folder.read("model_card.json")["mined"]["by_kind"]
    assert [(one["failures"], one["query_samples"]) for one in selection["by_kind"]] == [(2, 3)]
    assert "It has mined 3 rows from the data pool." in gateway.told(plan_id)[0][1]


@pytest.mark.parametrize(
    ("changes", "status", "stop", "scores", "on_test", "next_"),
    [
        (
            train(keep="better"),
            "exhausted",
            "max_rounds",
            (0.5, 0.55),
            0.55,
            ["train longer or on more data, or run the DEFT loop", SEARCH],
        ),
        (train(), "completed", "completed", (None, None), 0.55, []),
        (
            {**train(evaluate_after_train=True), "roles": TRAINING[:2]},
            "completed",
            "completed",
            (None, 0.55),
            None,
            [],
        ),
    ],
    ids=["judge it", "only train", "score it, no test set"],
)
def test_a_plan_that_trains_once_delivers_its_model(
    cv_gateway, changes, status, stop, scores, on_test, next_
):
    gateway = cv_gateway()
    plan_id = gateway.start(**changes)
    view, folder = gateway.finish(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"], found["next"]) == (status, stop, "r1", next_)
    assert (found["kpi_change"]["baseline"], found["targets"]["kpi"]["value"]) == scores
    assert folder.files == ALWAYS | MODEL_FILES
    trained = outputs(gateway, plan_id, "train")["checkpoint"]
    assert file_sha256(folder.path / "siglip2-pas.model") == trained["sha256"]
    if on_test is None:
        assert found["test"] == {"test_set": "not scored (no benchmark was given)", "score": None}
    else:
        assert (found["test"]["score"]["winner"], found["test"]["score"]["baseline"]) == (on_test, 0.5)


def test_a_gap_analysis_beside_a_training_is_about_the_start_model(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**train(analyze=True))
    view = gateway.finish(plan_id)
    assert view["status"] == "completed"
    assert view["delivery"]["outcome"]["gap_analysis"]["checkpoint"] == "start"
    assert Folder(gateway, plan_id).files == {
        *ALWAYS,
        *MODEL_FILES,
        *FAILURES,
        "root_cause_report_round_01.md",
    }
    assert "The gap analysis of the start model found 2 groups of failures." in gateway.told(plan_id)[0][1]


# ---- plans that end early ----------------------------------------------------------------------------------
def test_a_plan_that_the_user_stops_delivers_the_best_model_so_far(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    plan_id = stands_still(gateway)
    gateway.service.post_command(ANNA, gateway.key(), plan_id, CommandKind.STOP, "that is enough")
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], view["reason"]) == ("stopped", "the user stopped it")
    assert (found["stop"], found["round"], found["targets"]["kpi"]["value"]) == ("user_stop", "r1", 0.5003)
    not_scored = "not scored (the plan was stopped before its model was scored)"
    assert (found["test"]["test_set"], found["gpu_hours"]["test_set"]) == (not_scored, 0)
    first = outputs(gateway, plan_id, "rounds.train", 1)["checkpoint"]
    assert folder.read("model_card.json")["sha256"] == first["sha256"]
    ended = dict(gateway.told(plan_id))["ended"]
    assert ended.startswith(f"Plan {plan_id} was stopped after 1 round.")  # the second one was not over
    # Only one round has a score, so it is too early to say that more rounds do not help
    assert "1. another round on accessory=black hat (KHAI)" in folder.report
    assert found["next"] == [] and "What you can do next" not in ended
    assert ended.endswith("A new plan can go on from this one. It does not repeat the finished steps.")


def test_a_failed_plan_says_what_failed_and_goes_on_after_a_restart_where_it_stopped(cv_gateway):
    gateway = cv_gateway()
    plan_id = stands_still(gateway, round=1)
    for number in range(gateway.options.idle_reports):
        report = {"agent": "supervisor", "report": f"I do not know what to do ({number})"}
        gateway.service.record_run(ANNA, plan_id, report)
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("failed", "not_repaired")
    assert view["delivery"]["round"] == "start"  # the start model is the best one so far
    [problem] = [line for line in folder.report if line.startswith("- **What went wrong:**")]
    assert "rounds.train in round 1: the loss is not a number" in problem
    assert "root_cause_report_round_01.md" in folder.files

    gateway.restart()
    resumed = gateway.service.resume(ANNA, gateway.key(), plan_id)
    assert resumed["status"] == "awaiting_decision"  # the supervisor has not decided anything yet
    gateway.service.run(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["round"]) == ("candidate_found", "r2")
    assert folder.files == {*ALWAYS, *FAILURES, *MODEL_FILES, "root_cause_report_round_02.md"}
    made = outputs(gateway, plan_id, "rounds.train", 2)["checkpoint"]
    assert folder.read("model_card.json")["sha256"] == made["sha256"]
    run = gateway.engine_store.runs(plan_id)[-1]
    again = [one.key.step for one in gateway.engine_store.tries(run.run_id) if one.key.attempt > 1]
    assert again == ["rounds.train"]


def test_a_training_goes_on_with_a_smaller_batch_when_the_user_agrees(cv_gateway):
    gateway = cv_gateway()
    plan_id = stands_still(gateway, round=1)
    batch, rate = {"dataset.train.batch_size": 16}, {"train.optim.vision_lr": 0.0001}
    for question, changes in (("May I learn faster?", rate), ("May I take 16 images at a time?", batch)):
        settings = {"data-gear/train/train": {"hyperparameters": changes}}
        gateway.service.ask(ANNA, gateway.key(), plan_id, question, settings)
        gateway.service.answer(ANNA, gateway.key(), plan_id, "yes", agreed=True)
    # the same file once more: KHAI fills in what the user has agreed to
    gateway.run(plan_id, document=gateway.written(plan_id))
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert view["status"] == "candidate_found"
    assert view["settings"] == {"data-gear/train/train": {"hyperparameters": {**rate, **batch}}}
    run = gateway.engine_store.runs(plan_id)[-1]
    config = json.loads((run.folder / "steps/rounds.train/r2/job/job.json").read_text())["payload"]["config"]
    assert config["dataset"]["train"]["batch_size"] == 16
    assert config["train"]["optim"]["vision_lr"] == 0.0001


def test_a_plan_that_has_made_nothing_says_so(cv_gateway):
    gateway = cv_gateway()
    plan_id = stands_still(gateway, "baseline", 0)
    answer = gateway.service.finish(ANNA, gateway.key(), plan_id, "The start model cannot be scored.")
    assert answer["ends_as"] == "failed"
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    assert (view["status"], view["delivery"]["model"], view["delivery"]["round"]) == ("failed", None, None)
    assert "baseline: the loss is not a number" in view["reason"]
    assert view["delivery"]["test"]["test_set"] == "not scored (the plan ended before it had a model)"
    assert folder.files == ALWAYS
    assert "- **Plan supervisor's note:** The start model cannot be scored." in folder.report
    assert "It has made no model." in dict(gateway.told(plan_id))["ended"]


def test_a_plan_without_a_target_says_once_what_kept_it_from_being_complete(cv_gateway):
    gateway = cv_gateway()
    plan_id = stands_still(gateway, "train", 0, **train(analyze=True))
    why = "the work is not complete: train: the loss is not a number (op_failed) (program_error)"
    answer = gateway.service.finish(ANNA, gateway.key(), plan_id, "The gap analysis is there.")
    assert (answer["ends_as"], answer["reason"]) == ("exhausted", why)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["reason"]) == ("exhausted", why)
    assert Folder(gateway, plan_id).files > FAILURES


def test_the_supervisor_can_end_a_plan_with_the_best_model_so_far(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    plan_id = stands_still(gateway, round=1)
    note = "The training cannot be repaired, so the start model stays."
    assert gateway.service.finish(ANNA, gateway.key(), plan_id, note)["ends_as"] == "exhausted"
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "supervisor", "start")
    assert folder.read("model_card.json")["sha256"] == gateway.site.start_model["sha256"]
    assert found["test"]["score"]["winner"] == 0.5
    assert f"- **Plan supervisor's note:** {note}" in folder.report
    ended = dict(gateway.told(plan_id))["ended"]
    assert "That is the start model: no training has made a better one." in ended
    assert ended.endswith(f"The plan supervisor adds: {note}")


def test_the_test_set_is_scored_from_its_own_gpu_hours(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    plan_id = stands_still(gateway)
    plan = gateway.store.plan(plan_id)
    used = replace(plan.limits, gpu_seconds=gateway.parts.gpu_seconds(plan))
    gateway.store.update(plan_id, limits=used)
    gateway.service.run(ANNA, gateway.key(), plan_id)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "budget", "r1")
    assert view["reason"].startswith("the GPU budget is used up: retrieval_map is 0.500")
    assert found["test"]["score"]["winner"] == 0.5003
    assert "approve more GPU-hours" in found["next"]


def test_a_plan_whose_time_is_up_delivers_its_best_model_without_a_score_of_the_test_set(cv_gateway):
    """Until now such a plan delivered nothing."""
    clock = RunningClock()
    gateway = cv_gateway(model=SLOW, clock=clock)
    plan_id = stands_still(gateway, budget={"gpu_hours": 5, "wall_clock_s": 3600})
    clock.ahead = 3600
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "wall_time", "r1")
    assert view["reason"].startswith("the time is up while it waited for a decision")
    assert found["test"]["test_set"] == "not scored (the plan's time was up first)"
    assert "allow a longer maximum runtime" in found["next"]
    assert "siglip2-pas.model" in Folder(gateway, plan_id).files


# ---- a plan that takes over --------------------------------------------------------------------------------
def test_a_smaller_plan_takes_over_and_repeats_no_program(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    old = stands_still(gateway)
    new = gateway.change(old, {"deft_mining": {"iterations": 1}}, "one round is enough")["plan_id"]
    gateway.carry_on(old)
    view = gateway.view(old)
    assert (view["status"], view["replaced_by"], view["delivery"]["round"]) == ("stopped", new, "r1")

    gateway.service.start(ANNA, new, "executor-1")
    gateway.carry_on(new)
    view = gateway.finish(new)
    assert (view["status"], view["delivery"]["stop"], view["delivery"]["round"]) == (
        "exhausted",
        "max_rounds",
        "r1",
    )
    run = gateway.engine_store.runs(new)[-1]
    tries = [one for one in gateway.engine_store.tries(run.run_id) if one.part != FINAL]
    assert {one.state for one in tries if one.key.step != "rounds.generate"} == {StepState.SUCCEEDED}
    taken = {one.key.step for one in tries if one.reused_from}
    # the folders are read again, because the user may have changed them; code runs in a moment
    folders, code = (
        {"proxy", "pool", "benchmark"},
        {"target", "rounds.route", "rounds.collect", "rounds.keep"},
    )
    assert taken == {one.key.step for one in tries} - folders - code - {"rounds.generate"}
    assert {"baseline", "rounds.mine", "rounds.train", "rounds.evaluate"} <= taken


# ---- the report --------------------------------------------------------------------------------------------
def test_the_report_of_a_running_plan_shows_the_rounds_that_are_over(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    plan_id = gateway.start()
    gateway.run(plan_id)
    [run] = gateway.engine_store.runs(plan_id)
    folder = Folder(gateway, plan_id)
    numbers = "SELECT record_state, stop_case, rounds, kpi_baseline, kpi_value, images_added FROM plans"
    with gateway.background(plan_id):
        over = lambda: any(one.state != OPEN for one in gateway.engine_store.rounds(run.run_id))  # noqa: E731
        until(over, "the first round is over")
        gateway.work.refresh_reports()
        report, files = folder.report, folder.files
        [so_far] = gateway.plans.past_plans.search(ANNA, numbers)["rows"]
    assert files == ALWAYS - {"model_card.json"}
    assert report[2].startswith("_Record running, ")
    assert "- **Model to use:** not chosen yet: the plan is running" in report
    assert any(line.startswith("| r1 |") for line in report)
    assert folder.report[2].startswith("_Record final, ")

    # the search over past plans reads the same report
    [in_the_end] = gateway.plans.past_plans.search(ANNA, numbers)["rows"]
    assert list(so_far.values()) == ["running", "running", 1, 0.5, 0.5003, 3]
    assert list(in_the_end.values()) == ["final", "max_rounds", 2, 0.5, 0.5106, 106]


def test_a_file_that_is_not_copied_well_is_no_part_of_the_delivery(cv_gateway, monkeypatch):
    gateway = cv_gateway()
    plan_id = gateway.start(**train())
    folder = Folder(gateway, plan_id)
    with monkeypatch.context() as broken:
        broken.setattr(files, "file_sha256", lambda path: "0" * 64)
        with pytest.raises(OSError, match="is not the same file"):
            gateway.finish(plan_id)
    assert (gateway.status(plan_id), folder.files) == ("running", {"request_trace.json"})
    gateway.carry_on(plan_id)
    assert (gateway.status(plan_id), folder.files) == ("completed", ALWAYS | MODEL_FILES)


def test_a_ledger_that_khai_cannot_read_is_delivered_without_a_report_on_it(cv_gateway, caplog):
    caplog.set_level(logging.INFO)
    other = {"schema_version": "khai.root-cause-ledger.v9", "roots": []}
    gateway = cv_gateway(model={"ledger": other})
    plan_id = gateway.start(**intent(analyze=True))
    view, folder = gateway.finish(plan_id), Folder(gateway, plan_id)
    assert view["status"] == "completed"
    assert folder.files == ALWAYS | FAILURES
    assert folder.read("root_cause_ledger.json") == other
    assert "plan.root_cause_report_skipped" in caplog.text
