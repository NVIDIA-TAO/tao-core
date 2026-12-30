# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A new CV plan that goes on from one that has ended: which programs run again, and what the user hears.

The model is the one of ``test_cv_plans``. It learns so slowly here that no plan meets its target.
"""

import json

from cv_gateway_support import NOT_A_NUMBER, Folder, fails_once
from plan_support import ANNA, BEN

from khai.core.workflow.names import StepState
from khai.harness.cv.approval import proposal_notices

SLOW, LEARNS_NOTHING = {"gain": 0.0001}, {"gain": 0.0}
ONE_MORE = {"deft_mining": {"iterations": 3}}
FOLDERS = ["proxy", "pool", "benchmark"]  # they are read again, because the user may have changed them
CODE = {  # it runs in a moment
    *("target", "rounds.route", "rounds.collect", "rounds.keep"),
    *("ladder.pick", "ladder.judge"),
}
ROUND = ["rounds.gap", "rounds.mine", "rounds.generate", "rounds.train", "rounds.evaluate"]


def ended(gateway, **changes):
    """A plan that has run to its end."""
    plan_id = gateway.start(**changes)
    assert gateway.finish(plan_id)["status"] == "exhausted"
    return plan_id


def programs(gateway, plan_id, round, gear="data"):
    """The steps of a round (0: those outside the loop) whose programs have run in the plan itself."""
    [run] = [one for one in gateway.engine_store.runs(plan_id) if one.gear == gear]
    return [
        one.key.step
        for one in gateway.engine_store.tries(run.run_id)
        if one.key.round == round
        and one.state is not StepState.SKIPPED
        and not one.reused_from
        and one.key.step not in CODE
    ]


def test_one_more_round_runs_only_that_round(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    first = ended(gateway)
    summary = gateway.service.draft(BEN, ONE_MORE, first)["summary"]  # in another conversation
    before = summary["continues"]
    assert (before["plan_id"], before["status"], before["best"]) == (
        first,
        "exhausted",
        {"retrieval_map": 0.5106},
    )
    assert before["different"] == ["the number of rounds goes from 2 to 3"]
    assert "warnings" not in summary

    second = gateway.start(BEN, first, **ONE_MORE)
    [choice] = gateway.view(second)["next_gears"]
    assert choice["earlier_file"] == {"plan_id": first, "version": 1}
    view = gateway.finish(second)
    assert (view["status"], view["continues"]) == ("exhausted", first)
    found = view["delivery"]
    assert (found["round"], found["targets"]["kpi"]["value"]) == ("r3", 0.5209)

    assert programs(gateway, second, 0) == [*FOLDERS, "best-on-benchmark"]
    assert programs(gateway, second, 1) == programs(gateway, second, 2) == []
    assert programs(gateway, second, 3) == ROUND
    [taken] = view["taken_over"]
    assert (taken["plan_id"], taken["steps"]) == (first, before["finished_steps"] - 1)  # another best model
    assert [row.get("taken_from") for row in found["rounds"]] == [None, [first], [first], None]
    assert found["test"]["score"]["times_used"] == 2
    assert "2 plans have used this test set by now" in dict(gateway.told(second))["ended"]
    report = Folder(gateway, second).report
    assert f"- **Goes on from:** {first}" in report
    assert f"- r1, r2: done in {first}, not again here" in report

    sql = "SELECT plan_id FROM plans WHERE continues IS NOT NULL"
    assert gateway.plans.past_plans.search(ANNA, sql)["rows"] == [{"plan_id": second}]


def test_small_copies_of_the_best_model_of_an_ended_plan(cv_gateway):
    """The loop stands in the new plan too, but none of its programs runs."""
    gateway = cv_gateway(model={"gain": 0.004})  # it meets its target in round 2
    here = {"deployment": {"device": "rtx-pro-6000", "runtime": "trt"}}
    first = gateway.start(**here, gears={"model": None})
    assert gateway.finish(first)["status"] == "candidate_found"

    copies = {"gears": {"model": {"precisions": ["fp16"]}}}
    summary = gateway.service.draft(ANNA, copies, first)["summary"]
    assert summary["continues"]["different"] == [
        "the plan may go on with small copies of its best model, at fp16"
    ]
    assert "warnings" not in summary
    second = gateway.start(continues=first, **copies)
    assert gateway.finish(second)["status"] == "awaiting_decision"
    assert [programs(gateway, second, number) for number in range(3)] == [FOLDERS, [], []]

    view = gateway.finish(second, "model")
    assert (view["status"], view["delivery"]["round"]) == ("candidate_found", "model.r1")
    ladder = [f"ladder.{step}" for step in ("quantize", "evaluate", "export", "compile", "measure")]
    assert programs(gateway, second, 1, "model") == ladder
    # only the copy is new to the test set
    assert programs(gateway, second, 0, "model") == ["disjoint", "small-on-benchmark"]


def test_the_test_set_is_not_used_again_without_a_better_model(cv_gateway):
    gateway = cv_gateway(model=LEARNS_NOTHING)
    first = ended(gateway)
    assert gateway.view(first)["delivery"]["stop"] == "no_gain"
    # more rounds alone are not enough: the new plan would stop after the same round
    [warning] = gateway.service.draft(ANNA, ONE_MORE, first)["summary"]["warnings"]
    assert warning["code"] == "nothing_new"
    assert warning["details"] == {"needs": {"data": ["decisions.no_gain_patience above 1"]}}

    wiser = {**ONE_MORE, "decisions": {"no_gain_patience": 2}}
    assert "warnings" not in gateway.service.draft(ANNA, wiser, first)["summary"]
    second = gateway.start(continues=first, **wiser)
    found = gateway.finish(second)["delivery"]
    assert (found["stop"], found["round"]) == ("no_gain", "start")
    assert programs(gateway, second, 0) == FOLDERS
    score = found["test"]["score"]
    assert (score["times_used"], score["taken_from"], found["gpu_hours"]["test_set"]) == (1, [first], 0)
    assert "The score is the one of" in dict(gateway.told(second))["ended"]


def test_a_new_plan_on_top_of_a_failed_one_begins_with_the_step_that_failed(cv_gateway):
    gateway = cv_gateway(model=SLOW)
    fails_once(gateway, "rounds.train.r2")
    first = gateway.start()
    gateway.finish(first)
    for number in range(gateway.options.idle_reports):
        report = {"agent": "supervisor", "report": f"I do not know what to do ({number})"}
        gateway.service.record_run(ANNA, first, report)
    gateway.carry_on(first)
    assert gateway.status(first) == "failed"

    draft = gateway.service.draft(ANNA, {}, first)  # the same once more
    assert "warnings" not in draft["summary"]
    notice = proposal_notices(draft)["proposal_continues"].splitlines()
    assert NOT_A_NUMBER["message"] in notice[0]
    assert notice[-1] == "- It asks for the same as that plan."
    second = gateway.start(continues=first)
    view = gateway.finish(second)
    assert (view["status"], view["delivery"]["round"]) == ("exhausted", "r2")
    assert programs(gateway, second, 1) == []
    assert programs(gateway, second, 2) == ["rounds.train", "rounds.evaluate"]
    assert view["delivery"]["test"]["score"]["times_used"] == 1  # the failed plan had not come that far

    # the failed plan itself can go on too, at the same step
    gateway.service.resume(ANNA, gateway.key(), first)
    gateway.service.run(ANNA, gateway.key(), first)
    gateway.carry_on(first)
    assert (gateway.status(first), gateway.view(first)["delivery"]["round"]) == ("exhausted", "r2")
    [run] = gateway.engine_store.runs(first)
    again = [one.key for one in gateway.engine_store.tries(run.run_id) if one.key.attempt > 1]
    assert [(key.step, key.round) for key in again] == [("rounds.train", 2)]


def test_a_new_plan_keeps_what_the_user_has_agreed_to(cv_gateway):
    """Without that, every round would be trained again with the settings that had failed."""
    gateway = cv_gateway(model=SLOW)
    fails_once(gateway, "rounds.train.r1")
    first = gateway.start()
    gateway.finish(first)
    smaller = {"data-gear/train/train": {"hyperparameters": {"dataset.train.batch_size": 16}}}
    gateway.service.ask(ANNA, gateway.key(), first, "May I take 16 images at a time?", smaller)
    gateway.service.answer(ANNA, gateway.key(), first, "yes", agreed=True)
    gateway.run(first, document=gateway.written(first))
    gateway.carry_on(first)
    assert gateway.status(first) == "exhausted"

    draft = gateway.service.draft(ANNA, ONE_MORE, first)
    assert draft["summary"]["agreed_settings"] == smaller
    assert proposal_notices(draft)["proposal_continues"].splitlines()[-1] == (
        "- It keeps the settings that you agreed to there: dataset.train.batch_size 16"
        " (data-gear/train/train)."
    )
    second = gateway.start(continues=first, **ONE_MORE)
    view = gateway.finish(second)
    assert (view["settings"], view["delivery"]["round"]) == (smaller, "r3")
    assert programs(gateway, second, 1) == programs(gateway, second, 2) == []
    [run] = gateway.engine_store.runs(second)
    config = json.loads((run.folder / "steps/rounds.train/r3/job/job.json").read_text())["payload"]["config"]
    assert config["dataset"]["train"]["batch_size"] == 16
