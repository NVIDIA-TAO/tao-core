# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The review of a round in a whole CV plan (the skill ``data-gear/review``): which plans have one, what its
agent works with, and what becomes of its answer.

The agents are real ones whose model follows a script, and what they run is run on this machine
(``agent_support``). A round without a limit mines 3 rows here, and with the smallest limit that a review can
set (500) all 12 rows of the pool.
"""

import json
import shlex
import sys

import pytest
from agent_support import Models, ScriptSandbox
from cv_gateway_support import Folder
from cv_plan_support import workflow_file
from plan_support import ANNA
from script_support import call
from workflow_support import until

from khai.core.workflow.names import StepState

ONE_ROUND = {"roles": ("proxy", "mining_pool"), "deft_mining": {"iterations": 1}}
TWO_ROUNDS = {"deft_mining": {"iterations": 2}}  # as a change of that request
LIMITS = {"limited_by": "agent", "min": 500, "max": 20_000}  # what the user sees
SAID = "3 failed queries in 2 groups, so I say {}"


def reviewers(*answers):
    """The language model of agents that review: each one counts with the script of the skill, and then gives
    the next of the ``answers``, however often it is asked. ``counted``: what the script has printed."""

    def reviews(rows):
        def script():
            task = models.task(len(models.asked))
            files = [task["inputs"][name]["file"] for name in ("gaps", "routing", "best")]
            command = [sys.executable, task["skill_files"]["scripts/failures.py"], *files]
            printed = yield from call("exec_bash", script=shlex.join(command))
            models.counted.append(json.loads(printed["stdout"]))
            while True:
                yield "submit_result", {"max_samples": rows, "note": SAID.format(rows)}

        return script

    models = Models(*map(reviews, answers))
    models.counted = []
    return models


def number(rows):
    """What a request says when the user decides how many rows a round mines; None: as many as it finds."""
    return {"methods": {"mining": {"name": "knn_embedding", "params": {"max_samples": rows}}}}


@pytest.fixture
def reviewing(cv_gateway, tmp_path):
    """Makes a gateway whose agents review with this language model."""
    return lambda models: cv_gateway(agents=models, sandbox=ScriptSandbox(tmp_path / "sandboxes"))


def limits(gateway, plan_id):
    """What the user has approved about the rows of a round."""
    return gateway.view(plan_id)["execution_constraints"]["rounds"].get("mined_rows")


def left_out(gateway, plan_id):
    """Whether the status says that the file must have no review."""
    [choice] = gateway.view(plan_id)["next_gears"]
    return "review" in choice["leave_out"]


def last_try(gateway, plan_id, step, round=1):
    """The newest try of a step in the loop."""
    [run] = gateway.engine_store.runs(plan_id)
    tries = [one for one in gateway.engine_store.tries(run.run_id) if one.key.step == f"rounds.{step}"]
    return next((one for one in reversed(tries) if one.key.round == round), None)


def mined(gateway, plan_id, round=1):
    """The most rows that the mining Job of a round was asked for, and how many it has found."""
    [run] = gateway.engine_store.runs(plan_id)
    job = json.loads((run.folder / f"steps/rounds.mine/r{round}/job/job.json").read_text())
    asked = job["payload"]["options"]
    most = asked["request"]["configuration"]["max_samples"]
    assert asked["methods"]["mining"]["params"]["max_samples"] == most  # some methods read it here
    return most, last_try(gateway, plan_id, "mine", round).outputs["selection"]["count"]


def reviews_in(delivery):
    """What the user reads about the reviews of the rounds."""
    return [row["review"] for row in delivery["rounds"] if "review" in row]


# ---- the answer --------------------------------------------------------------------------------------------
def test_an_agent_limits_how_many_rows_a_round_mines(reviewing):
    models = reviewers(500)
    gateway = reviewing(models)
    plan_id = gateway.start(**ONE_ROUND)
    assert limits(gateway, plan_id) == LIMITS
    assert not left_out(gateway, plan_id)
    found = gateway.finish(plan_id)["delivery"]
    assert mined(gateway, plan_id) == (500, 12)

    [counted] = models.counted
    assert (counted["queries"], counted["to_mine"], counted["groups"]) == (6, 3, 2)
    names = [one["name"] for one in counted["largest_groups"]]
    assert names == ["accessory=black hat", "accessory=black bag"]
    assert counted["rounds"] == [{"round": 1, "failed": None, "pool_used": 0.0}]
    [sandbox] = gateway.site.sandbox.made
    [folder] = sandbox.read_only  # its own try, and nothing else of the gateway
    assert folder == str(gateway.plans.agents.way.jobs / f"{plan_id}-1-data.rounds.review.r1.t1")

    said = {"max_samples": 500, "note": SAID.format(500)}
    assert reviews_in(found) == [said]
    folder = Folder(gateway, plan_id)
    assert f"- r1: at most 500 rows. {said['note']}" in folder.report
    [*_, sent] = folder.read("report.json")["constraints"]["data_sent_off_site"]
    assert sent["method"] == "data-gear/review"
    # whoever compares plans later reads it too
    [past] = gateway.plans.past_plans.facts([plan_id])["plans"]
    assert past["facts"]["results"]["rounds"][0]["review"] == said


def test_an_agent_that_sets_no_limit_changes_nothing(reviewing):
    """So a new plan in which the user says "no limit" can use the rounds that it has looked at."""
    gateway = reviewing(reviewers(None))
    first = gateway.start(**ONE_ROUND)
    found = gateway.finish(first)["delivery"]
    assert (mined(gateway, first), reviews_in(found)[0]["max_samples"]) == ((None, 3), None)
    second = gateway.start(continues=first, **TWO_ROUNDS, **number(None))
    assert limits(gateway, second) is None
    found = gateway.finish(second)["delivery"]
    assert [row.get("taken_from") for row in found["rounds"]] == [None, [first], None]
    assert (mined(gateway, second, 2), reviews_in(found)) == ((None, 3), [])


def test_an_agent_that_fails_does_not_stop_the_loop(reviewing):
    gateway = reviewing(reviewers(3))  # the least that the step takes is 500
    plan_id = gateway.start(**ONE_ROUND)
    view = gateway.finish(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("exhausted", "max_rounds")
    assert mined(gateway, plan_id) == (None, 3)
    assert last_try(gateway, plan_id, "review").error["cause"] == "agent_failed"
    [said] = reviews_in(view["delivery"])
    assert said == {"max_samples": None, "note": "The review did not finish: no limit."}
    assert f"- r1: no limit. {said['note']}" in Folder(gateway, plan_id).report


def test_a_review_begins_again_after_a_restart(reviewing):
    begun = "open('begun', 'w').close(); import time; time.sleep(100)"

    def waits():
        yield "exec_python", {"script": begun, "timeout_seconds": 600}

    models = reviewers(500)
    models.scripts.insert(0, waits)
    gateway = reviewing(models)
    plan_id = gateway.start(**ONE_ROUND)
    gateway.run(plan_id)
    made = gateway.site.sandbox.made
    with gateway.background(plan_id):
        until(lambda: made and (made[0].folder / "begun").exists(), "the script of the agent runs")
        gateway.restart()
        assert made[0].closed and not made[0].running  # the old gateway has left nothing behind
        assert last_try(gateway, plan_id, "review").state is StepState.RUNNING
    gateway.carry_on(plan_id)
    assert (gateway.status(plan_id), len(made)) == ("exhausted", 2)
    assert mined(gateway, plan_id) == (500, 12)
    assert last_try(gateway, plan_id, "review").key.attempt == 1  # nothing had failed


# ---- plans without a review --------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [5, None], ids=["a number", "no limit"])
def test_no_agent_has_a_say_when_the_user_has_decided(reviewing, rows):
    models = reviewers(500)
    gateway = reviewing(models)
    plan_id = gateway.start(**ONE_ROUND, **number(rows))
    assert limits(gateway, plan_id) is None
    assert left_out(gateway, plan_id)
    # a file that has one all the same is not accepted
    document = workflow_file("data-gear", "benchmark", "generate")
    problems = gateway.compile(plan_id, document=document)["problems"]
    assert "the approved plan does not allow data-gear/review" in json.dumps(problems)
    found = gateway.finish(plan_id)["delivery"]
    assert (mined(gateway, plan_id), models.asked) == ((rows, rows or 3), [])
    assert reviews_in(found) == []


def test_a_number_that_the_user_agrees_to_later_ends_the_reviews(reviewing):
    models = reviewers(500)
    gateway = reviewing(models)
    plan_id = gateway.start(**ONE_ROUND)
    gateway.service.ask(
        ANNA, gateway.key(), plan_id, "May a round mine 5 rows?", {"data-gear/mine": {"max_samples": 5}}
    )
    gateway.service.answer(ANNA, gateway.key(), plan_id, "yes", agreed=True)
    assert left_out(gateway, plan_id)
    gateway.finish(plan_id)
    assert (mined(gateway, plan_id), models.asked) == ((5, 5), [])


def test_a_gateway_whose_agents_run_no_scripts_plans_without_reviews(reviewing):
    gateway = reviewing(reviewers(500))
    sandbox, gateway.site.sandbox = gateway.site.sandbox, None
    plan_id = gateway.start(**ONE_ROUND)
    assert limits(gateway, plan_id) is None
    assert left_out(gateway, plan_id)
    gateway.site.sandbox = sandbox
    assert left_out(gateway, plan_id)  # the user has never heard of an agent that decides


def test_a_plan_runs_without_its_reviews_when_scripts_cannot_run_any_more(reviewing):
    models = reviewers(500)
    gateway = reviewing(models)
    plan_id = gateway.start(**ONE_ROUND)
    gateway.site.sandbox = None
    assert limits(gateway, plan_id) == LIMITS  # an agent might have had a say
    assert left_out(gateway, plan_id)
    assert gateway.finish(plan_id)["status"] == "exhausted"
    assert (mined(gateway, plan_id), models.asked) == ((None, 3), [])


def test_a_change_of_the_plan_that_gives_the_number_ends_the_reviews(reviewing):
    gateway = reviewing(reviewers(500))
    answer = gateway.change(gateway.start(**ONE_ROUND), number(5), "five rows are enough")
    assert answer["approval_needed"][-1] == "methods.mining.params.max_samples changes from nothing to 5"
    assert "mined_rows" not in answer["summary"]["execution_constraints"]["rounds"]


# ---- plans that come after another one ---------------------------------------------------------------------
def test_a_changed_plan_has_no_reviews_when_it_had_none_before(reviewing):
    gateway = reviewing(reviewers(500))
    sandbox, gateway.site.sandbox = gateway.site.sandbox, None
    plan_id = gateway.start(**ONE_ROUND)
    gateway.site.sandbox = sandbox
    answer = gateway.change(plan_id, TWO_ROUNDS, "one more round")
    assert answer["approval_needed"] == ["the number of rounds goes from 1 to 2"]
    assert "mined_rows" not in answer["summary"]["execution_constraints"]["rounds"]


def test_a_new_plan_has_no_reviews_when_the_one_that_it_goes_on_from_had_none(reviewing):
    """With other rows in its first round it could use nothing of that one."""
    gateway = reviewing(reviewers(500))
    sandbox, gateway.site.sandbox = gateway.site.sandbox, None
    first = gateway.start(**ONE_ROUND)
    gateway.finish(first)
    gateway.site.sandbox = sandbox
    summary = gateway.service.draft(ANNA, TWO_ROUNDS, first)["summary"]
    assert summary["continues"]["different"] == ["the number of rounds goes from 1 to 2"]
    assert "mined_rows" not in summary["execution_constraints"]["rounds"]
    another = gateway.service.draft(ANNA, gateway.task(**ONE_ROUND))["summary"]
    assert another["execution_constraints"]["rounds"]["mined_rows"] == LIMITS


def test_a_new_plan_uses_the_reviews_of_the_one_that_it_goes_on_from(reviewing):
    models = reviewers(500, 600)
    gateway = reviewing(models)
    first = gateway.start(**ONE_ROUND)
    gateway.finish(first)
    second = gateway.start(continues=first, **TWO_ROUNDS)
    assert limits(gateway, second) == LIMITS
    gateway.finish(second)
    assert [last_try(gateway, second, name).reused_from is None for name in ("review", "mine")] == [False] * 2
    assert last_try(gateway, second, "review", 2).outputs["max_samples"] == 600  # the only new question
    assert len(models.asked) == 2
