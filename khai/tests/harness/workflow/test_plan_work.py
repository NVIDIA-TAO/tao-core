# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI does for a plan by itself, from the first gear to the delivery, and after any trouble."""

import json

import pytest
from compile_support import MODEL, inner, workflow
from plan_support import ANNA, PlanBench, score, scores, trains
from workflow_support import fails, runs

from khai.core.errors import ConflictError
from khai.core.workflow.names import Cause, CommandKind, StepState


@pytest.fixture
def gateway(tmp_path):
    """Makes a gateway whose programs do what the test says."""
    made = []

    def make(**plays):
        made.append(PlanBench(tmp_path, **plays))
        return made[-1]

    yield make
    for bench in made:
        bench.engine.close()


def stop(bench, plan_id):
    """The user stops the plan."""
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.STOP, "stop it")


# ---- a plan without trouble --------------------------------------------------------------------------------
def test_a_plan_runs_its_gear_scores_the_test_set_and_delivers(gateway):
    bench = gateway(**scores(0.5, 0.7, 0.95))
    plan_id = bench.start()
    bench.run(plan_id)
    assert bench.work.due() == [plan_id]
    bench.carry_on(plan_id)

    assert bench.status(plan_id) == "candidate_found"
    assert bench.reason(plan_id).endswith("the best score is 0.95, the target is 0.9")
    delivered = bench.delivery(plan_id)
    assert (delivered["best"], delivered["test"], delivered["status"]) == (0.95, 0.7, "candidate_found")
    assert bench.programs.names()[-1] == "best_on_test"
    assert bench.programs.program("best_on_test").inputs["data"] == {"rows": "test"}
    assert bench.work.due() == []
    bench.carry_on(plan_id)  # once more does no harm
    assert bench.programs.names().count("best_on_test") == 1


def test_the_supervisor_is_asked_for_the_next_gear_which_builds_on_the_first(gateway):
    bench = gateway(**scores(0.5, 0.7))
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "awaiting_decision"
    assert bench.reason(plan_id) == "the gear data has ended (no_gain). What runs next?"
    assert [choice["gear"] for choice in bench.view(plan_id)["next_gears"]] == ["more"]
    assert "best_on_test" not in bench.programs.names()  # the test set waits for the end of the plan

    more = workflow()
    inner(more, "baseline")["inputs"]["model"] = "${gears.data.best.model}"
    bench.run(plan_id, "more", more)
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    first, second = bench.engine_store.runs(plan_id)
    assert (first.run_id, second.run_id) == (f"{plan_id}-1-data", f"{plan_id}-2-more")
    given = bench.backend.view.step_result(bench.store.plan(plan_id), "baseline", gear="more")
    assert given["request"]["inputs"]["model"] == first.delivered["best"]["model"]
    assert given["outputs"]["value"] == 0.7
    assert (given["taken_from"]["step"], given["taken_from"]["round"]) == ("rounds.evaluate", 1)
    assert bench.programs.names().count("best_on_test") == 1


def test_a_plan_that_has_met_its_target_ends_without_another_gear(gateway):
    bench = gateway(**scores(0.5, 0.95))
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"


def test_the_report_of_a_running_plan_follows_its_rounds(gateway):
    bench = gateway(**{**scores(0.5, 0.7, 0.8), "rounds.train#2": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    report = bench.parts.folder(plan_id) / "delivery" / "report.json"
    bench.work.refresh_reports()
    assert not report.exists()  # no round has ended yet
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        bench.work.refresh_reports()
        assert json.loads(report.read_text()) == {"status": "running", "rounds": 1}
        report.unlink()
        bench.work.refresh_reports()
        assert not report.exists()  # nothing new, so it is not written again
        trains(program)
    assert bench.status(plan_id) == "exhausted"


# ---- a step that fails -------------------------------------------------------------------------------------
def test_a_failed_step_waits_for_the_supervisor_who_has_it_tried_again(gateway):
    out_of_memory = fails(message="out of memory", times=1, then=trains)
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train": out_of_memory})
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "awaiting_decision"
    assert "rounds.train in round 1: out of memory (program_error)" in bench.reason(plan_id)
    view = bench.view(plan_id)
    assert view["gears"][0]["failures"][0]["step"] == "rounds.train"
    assert view["next_gears"] == []  # first the gear that has failed
    with pytest.raises(ConflictError) as refused:
        bench.compile(plan_id, "more")
    assert refused.value.code == "gear_not_over"

    bench.service.run(ANNA, bench.key(), plan_id)  # no version: as it is
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"
    names = bench.programs.names()
    assert "rounds.train#1~2" in names
    assert names.count("baseline") == names.count("rounds.find#1") == 1


def test_a_failed_step_can_get_another_file(gateway):
    def find(program):
        if program.settings.get("max_rows"):
            program.fail(message="too many rows")
        else:
            program.succeed(rows={"found": 3})

    bench = gateway(**{**scores(0.5, 0.95), "rounds.find": find})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert "too many rows" in bench.reason(plan_id)

    changed = workflow()
    rounds = next(step["loop"] for step in changed["steps"] if "loop" in step)
    rounds["steps"] = [step for step in rounds["steps"] if step["id"] != "advice"]
    del inner(changed, "find")["with"]
    assert bench.compile(plan_id, document=changed)["version"] == 2
    answer = bench.service.run(ANNA, bench.key(), plan_id, 2, "the method chooses the number of rows itself")
    assert answer["version"] == 2
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"
    assert bench.view(plan_id)["gears"][0]["version"] == 2
    events = bench.engine_store.events(f"{plan_id}-1-data", limit=1000)
    assert [event["note"] for event in events if event["kind"] == "version_added"] == [
        "the method chooses the number of rows itself"
    ]
    assert bench.programs.names().count("baseline") == 1


def test_a_step_is_repaired_twice_at_most_and_the_plan_can_still_be_finished(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": fails()})
    plan_id = bench.start(rounds=3)
    bench.run(plan_id)
    for _ in range(2):
        bench.carry_on(plan_id)
        bench.service.run(ANNA, bench.key(), plan_id)
    bench.carry_on(plan_id)
    with pytest.raises(ConflictError) as refused:
        bench.service.run(ANNA, bench.key(), plan_id)
    assert refused.value.code == "repair_limit"
    assert bench.status(plan_id) == "awaiting_decision"

    answer = bench.service.finish(ANNA, bench.key(), plan_id, "training fails on this data")
    assert answer["ends_as"] == "exhausted"
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    delivered = bench.delivery(plan_id)
    assert (delivered["best"], delivered["test"]) == (0.7, 0.7)
    assert delivered["note"] == "training fails on this data"


def test_the_results_say_how_a_finished_plan_ends_not_the_supervisor(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train#2": fails()})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    answer = bench.service.finish(ANNA, bench.key(), plan_id, "I give up, it did not work")
    assert answer["ends_as"] == "candidate_found"
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"


def test_a_gear_that_is_ended_keeps_what_it_has_and_the_plan_goes_on(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": fails()})
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    bench.service.cancel(ANNA, bench.key(), plan_id, "training fails on this data")
    assert bench.status(plan_id) == "running"
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "awaiting_decision"
    view = bench.view(plan_id)
    assert (view["gears"][0]["state"], view["gears"][0]["reason"]) == ("ended", "supervisor")
    assert view["standing"]["result"] == {"score": 0.7}
    assert [choice["gear"] for choice in view["next_gears"]] == ["more"]


def test_a_gear_can_be_ended_while_it_runs(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": runs})
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        bench.service.cancel(ANNA, bench.key(), plan_id, "it takes too long")
    assert program.state is StepState.CANCELLED
    assert bench.status(plan_id) == "awaiting_decision"


# ---- a problem outside KHAI --------------------------------------------------------------------------------
def test_a_lost_worker_is_waited_for_longer_each_time_and_nobody_has_to_decide(gateway):
    lost = fails(Cause.WORKER_LOST, "w1 does not answer", times=3, then=trains)
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train": lost})
    plan_id = bench.start()
    bench.run(plan_id)
    pauses = []
    for _ in range(3):
        bench.carry_on(plan_id)
        plan = bench.store.plan(plan_id)
        assert plan.status.value == "running"
        assert "w1 does not answer" in plan.reason
        pauses.append(plan.retry_at - bench.clock.now)
        assert bench.work.due() == []
        bench.clock.now = plan.retry_at
        assert bench.work.due() == [plan_id]
    assert pauses == [60, 300, 900]
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"
    assert bench.store.plan(plan_id).retry_at is None


def test_the_user_can_have_it_tried_at_once(gateway):
    lost = fails(Cause.WORKER_NOT_READY, "the disk is full", times=1, then=trains)
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train": lost})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.work.due() == []
    assert bench.service.resume(ANNA, bench.key(), plan_id)["status"] == "running"
    assert bench.work.due() == [plan_id]
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"


def test_a_plan_waits_no_longer_than_its_time(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": fails(Cause.WORKER_LOST, "w1 is gone")})
    plan_id = bench.start(hours=0.05)  # three minutes
    bench.run(plan_id)
    pauses = []
    while bench.status(plan_id) == "running":
        bench.carry_on(plan_id)
        plan = bench.store.plan(plan_id)
        if plan.retry_at:
            pauses.append(plan.retry_at - bench.clock.now)
            bench.clock.now = plan.retry_at
    assert pauses == [60, 120]
    assert bench.status(plan_id) == "exhausted"
    assert bench.reason(plan_id).startswith("the time is up: ")
    assert bench.delivery(plan_id)["best"] == 0.7


def test_a_test_set_that_cannot_be_scored_now_is_scored_later(gateway):
    lost = fails(Cause.WORKER_LOST, "w1 is gone", times=2, then=score(0.7))  # its card allows two tries
    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": lost})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    plan = bench.store.plan(plan_id)
    assert (plan.status.value, plan.retry_at - bench.clock.now) == ("running", 60)
    assert "w1 is gone" in plan.reason
    bench.clock.now = plan.retry_at
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"
    assert bench.delivery(plan_id)["test"] == 0.7


def test_a_test_set_that_cannot_be_scored_at_all_does_not_hold_up_the_delivery(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": fails(message="wrong format")})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "candidate_found"
    assert (bench.delivery(plan_id)["best"], bench.delivery(plan_id)["test"]) == (0.95, None)


# ---- limits ------------------------------------------------------------------------------------------------
def test_a_used_up_budget_ends_the_plan_but_the_test_set_has_its_own(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.evaluate#1": score(0.7, seconds=1800)})  # on two GPUs
    plan_id = bench.start(gears=["data", "more"], gpu_hours=1.0, rounds=5)
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    assert bench.reason(plan_id).startswith("the GPU budget is used up: ")
    assert bench.view(plan_id)["budget"]["gpu_hours_used"] == 1.0
    assert (bench.delivery(plan_id)["best"], bench.delivery(plan_id)["test"]) == (0.7, 0.7)


@pytest.mark.parametrize("asked", [False, True])
def test_a_plan_whose_time_is_up_while_it_waits_ends_with_what_it_has(gateway, asked):
    bench = gateway(**scores(0.5, 0.7))
    plan_id = bench.start(gears=["data", "more"], hours=1.0)
    bench.run(plan_id)
    bench.carry_on(plan_id)
    if asked:
        bench.service.ask(ANNA, bench.key(), plan_id, "May I go on?")
    bench.clock.now += 3599
    assert bench.work.due() == []
    bench.clock.now += 1
    assert bench.work.due() == [plan_id]
    bench.carry_on(plan_id)
    assert bench.status(plan_id) == "exhausted"
    whom = "the user's answer" if asked else "a decision"
    assert bench.reason(plan_id).startswith(f"the time is up while it waited for {whom}")
    assert (bench.delivery(plan_id)["best"], bench.delivery(plan_id)["test"]) == (0.7, None)


# ---- the user stops it -------------------------------------------------------------------------------------
def test_a_stop_ends_the_running_step_and_keeps_what_was_made(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        stop(bench, plan_id)
    assert program.state is StepState.CANCELLED
    assert (bench.status(plan_id), bench.reason(plan_id)) == ("stopped", "the user stopped it")
    assert (bench.delivery(plan_id)["best"], bench.delivery(plan_id)["test"]) == (0.7, None)
    assert "best_on_test" not in bench.programs.names()


def test_a_stop_also_ends_the_score_of_the_test_set(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("best_on_test")
        stop(bench, plan_id)
    bench.carry_on(plan_id)
    assert program.state is StepState.CANCELLED
    assert bench.status(plan_id) == "stopped"
    assert (bench.delivery(plan_id)["best"], bench.delivery(plan_id)["test"]) == (0.95, None)


@pytest.mark.parametrize("trouble", [Cause.PROGRAM_ERROR, Cause.WORKER_LOST])
def test_a_plan_that_stands_still_can_be_stopped(gateway, trouble):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": fails(trouble)})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    stop(bench, plan_id)
    assert bench.work.due() == [plan_id]
    bench.carry_on(plan_id)
    assert (bench.status(plan_id), bench.delivery(plan_id)["best"]) == ("stopped", 0.7)


# ---- a restart ---------------------------------------------------------------------------------------------
def test_a_restarted_gateway_goes_on_with_the_program_that_runs(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train#1": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#1")
        bench.engine.close()
    bench.restart()
    assert (bench.status(plan_id), bench.work.due()) == ("running", [plan_id])
    with bench.background(plan_id):
        trains(program)
    assert bench.status(plan_id) == "candidate_found"
    assert bench.programs.names().count("rounds.train#1") == 1


def test_a_restart_while_the_test_set_is_scored_does_not_score_it_twice(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("best_on_test")
        bench.engine.close()
    assert bench.status(plan_id) == "running"
    bench.restart()
    with bench.background(plan_id):
        score(0.8)(program)
    assert bench.status(plan_id) == "candidate_found"
    assert bench.delivery(plan_id)["test"] == 0.8
    assert bench.programs.names().count("best_on_test") == 1


def test_a_stop_that_a_restart_cut_off_is_carried_out(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train#1": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#1")
        bench.engine.close()
    stop(bench, plan_id)  # saved, but nobody could act on it
    bench.restart()
    assert bench.work.due() == [plan_id]
    bench.carry_on(plan_id)
    assert (bench.status(plan_id), program.state) == ("stopped", StepState.CANCELLED)


# ---- a changed plan ----------------------------------------------------------------------------------------
def test_a_smaller_plan_takes_over_and_repeats_nothing(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": runs})
    plan_id = bench.start(rounds=3)
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        new_id = bench.service.replan(ANNA, bench.key(), plan_id, {"rounds": 1}, "one is enough")["plan_id"]
    assert (bench.status(plan_id), program.state) == ("stopped", StepState.CANCELLED)

    bench.service.start(ANNA, new_id, "executor-1")
    bench.run(new_id)
    bench.carry_on(new_id)
    assert bench.status(new_id) == "exhausted"
    assert bench.delivery(new_id)["best"] == 0.7
    names = bench.programs.names()
    for name in ("baseline", "rounds.find#1", "rounds.train#1", "rounds.evaluate#1"):
        assert names.count(name) == 1, name
    assert names.count("train_set") == 2  # the files in a folder may have changed since
    assert bench.programs.program("best_on_test").inputs["model"] != MODEL
