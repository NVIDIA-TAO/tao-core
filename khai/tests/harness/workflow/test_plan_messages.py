# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user hears about a plan: each thing once, and nothing that is not true any more."""

import pytest
from plan_support import ANNA, BEN, PlanBench, score, scores, trains
from workflow_support import fails, runs

from khai.core.workflow.names import Cause, CommandKind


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


def events(told):
    """The names of the events."""
    return [event for event, _ in told]


def test_a_plan_tells_its_start_its_rounds_and_its_end_each_once(gateway):
    bench = gateway(**{**scores(0.5, 0.7, 0.95), "rounds.train#2": runs})
    plan_id = bench.approve()
    assert bench.told(plan_id) == []  # a plan in the queue has nothing to tell
    bench.service.start(ANNA, plan_id, "executor-1")
    (event, text), *others = bench.told(plan_id)
    assert (event, others) == ("submitted", [])
    assert "submitted for execution" in text and "It runs on the test's own workers." in text

    bench.carry_on(plan_id)
    bench.run(plan_id)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        assert bench.told(plan_id) == [
            ("progress", f"Progress on plan {plan_id}: round 1 of the gear data has ended.")
        ]
        assert bench.told(plan_id) == []
        trains(program)
    assert bench.told(plan_id) == [("ended", f"Plan {plan_id} is candidate_found: best 0.95, test 0.7.")]
    assert bench.told(plan_id) == []


def test_the_results_of_a_round_are_read_once(gateway):
    bench = gateway(**{**scores(0.5, 0.7, 0.95), "rounds.train#2": runs})
    plan_id = bench.start()
    bench.run(plan_id)
    read, text = [], bench.domain.progress_text
    bench.domain.progress_text = lambda facts, run, round: read.append(round.round) or text(facts, run, round)
    with bench.background(plan_id):
        program = bench.programs.program("rounds.train#2")
        for _ in range(3):  # the plan scheduler asks every few seconds
            bench.told(plan_id)
        trains(program)
    assert read == [1]


def test_a_round_that_has_nothing_to_tell_gives_no_message(gateway):
    """Such as the round of a search that has found nothing new to try out."""
    bench = gateway(**scores(0.5, 0.7))
    plan_id = bench.start(gears=["data", "more"])
    text = bench.domain.progress_text
    bench.domain.progress_text = lambda facts, run, round: (
        "" if round is not None and round.round == 2 else text(facts, run, round)
    )
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert [text for event, text in bench.told(plan_id) if event == "progress"] == [
        f"Progress on plan {plan_id}: round 1 of the gear data has ended.",
        f"Progress on plan {plan_id}: the gear data has ended (no_gain).",
    ]


def test_a_restart_repeats_nothing(gateway):
    bench = gateway(**scores(0.5, 0.7))
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert events(bench.told(plan_id)) == ["submitted", "progress", "progress", "progress"]
    bench.restart()
    assert bench.told(plan_id) == []


def test_the_end_of_each_gear_is_told(gateway):
    bench = gateway(**scores(0.5, 0.7))
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert bench.told(plan_id)[-1] == (
        "progress",
        f"Progress on plan {plan_id}: the gear data has ended (no_gain).",
    )


def test_the_end_of_the_last_gear_is_told_only_with_the_end_of_the_plan(gateway):
    """The user would hear the same thing twice."""
    bench = gateway(**scores(0.5, 0.7))
    plan_id, heard, score_run = bench.start(), [], bench.engine.score

    def scoring(run_id):  # the gear has ended, and the plan has not
        heard.extend(bench.told(plan_id))
        return score_run(run_id)

    bench.engine.score = scoring
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert events(heard) == ["submitted", "progress", "progress"]  # its two rounds
    assert events(bench.told(plan_id)) == ["ended"]


def test_a_message_goes_to_the_conversation_of_its_plan(gateway):
    bench = gateway()
    mine, theirs = bench.start(ANNA), bench.start(BEN)
    owners = {item["plan_id"]: item["owner"] for item in bench.backend.queue()["to_report"]}
    assert owners == {mine: ANNA, theirs: BEN}


# ---- waiting ---------------------------------------------------------------------------------------------
def test_a_problem_outside_khai_is_told_once_for_each_step(gateway):
    lost = fails(Cause.WORKER_LOST, "w1 does not answer", times=2, then=trains)
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train": lost})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    told = dict(bench.told(plan_id))
    assert "w1 does not answer" in told["waiting"]
    assert "1970-01-01T00:17:40Z" in told["waiting"]  # when it is tried again: a minute from now
    bench.clock.now += 60
    bench.carry_on(plan_id)
    assert bench.told(plan_id) == []  # the same step failed again: nothing new
    bench.clock.now += 300
    bench.carry_on(plan_id)
    assert events(bench.told(plan_id)) == ["ended"]


def test_a_test_set_that_has_to_wait_is_told_too(gateway):
    lost = fails(Cause.WORKER_LOST, "w1 is gone", times=2, then=score(0.7))
    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": lost})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert "best_on_test: w1 is gone" in dict(bench.told(plan_id))["waiting"]


def test_a_step_that_waits_long_for_a_gpu_is_told(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train#1": runs})
    first, second = bench.start(), bench.start(BEN)
    bench.workers.connected = bench.workers.connected[:1]  # one worker with two GPUs, and each plan needs two
    bench.run(first)
    bench.run(second)
    with bench.background(first):
        program = bench.programs.program("rounds.train#1")
        with bench.background(second):
            waits = lambda: [  # noqa: E731
                one for one in bench.engine_store.tries(f"{second}-1-data") if one.waiting_for
            ]
            while not waits():
                pass
            assert "waiting" not in events(bench.told(second))
            bench.clock.now += bench.options.waiting_seconds
            told = dict(bench.told(second))
            assert "waits for" in told["waiting"] and waits()[0].waiting_for in told["waiting"]
            assert events(bench.told(second)) == []
            trains(program)
            bench.programs.plays["rounds.train#1"] = trains
    assert bench.status(second) == "candidate_found"


def test_a_question_is_told_with_what_a_yes_would_change(gateway):
    bench = gateway()
    plan_id = bench.start(hours=1.0)
    bench.told(plan_id)
    settings = {"toy-find": {"depth": 3}}
    bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", settings)
    [(event, text)] = bench.told(plan_id)
    assert event == "question"
    assert "May I look 3 deep?" in text and "toy-find: depth = 3" in text
    assert "until 1970-01-01T01:16:40Z" in text
    assert bench.told(plan_id) == []


def test_a_decision_that_takes_long_is_told_once(gateway):
    bench = gateway()
    plan_id = bench.start()
    bench.told(plan_id)
    bench.clock.now += bench.options.overdue_seconds - 1
    assert bench.told(plan_id) == []
    bench.clock.now += 1
    [(event, text)] = bench.told(plan_id)
    assert event == "decision_overdue" and "it needs the workflow file of its first gear" in text
    bench.clock.now += 3600
    assert bench.told(plan_id) == []


# ---- commands and the end --------------------------------------------------------------------------------
def test_what_was_done_about_a_command_is_told(gateway):
    bench = gateway()
    plan_id = bench.start()
    bench.told(plan_id)
    change = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "one round")
    assert bench.told(plan_id) == []
    report = {"agent": "supervisor", "report": "It has one round now", "command_id": change["command_id"]}
    bench.service.record_run(ANNA, plan_id, report)
    [(event, text)] = bench.told(plan_id)
    assert event == "handled" and "to change plan" in text and text.endswith("It has one round now")


def test_a_change_that_needs_the_users_approval_says_so_and_why(gateway):
    """Whatever the supervisor's report says: the user hears it from KHAI."""
    bench = gateway()
    plan_id = bench.start()
    bench.told(plan_id)
    bench.change(plan_id, {"rounds": 5, "gpu_hours": 12.0})
    [command] = bench.store.commands(plan_id, pending=True)
    said = {"agent": "supervisor", "report": "I have changed it.", "command_id": command.command_id}
    bench.service.record_run(ANNA, plan_id, said)
    [(event, text)] = bench.told(plan_id)
    assert event == "handled" and "I have changed it." in text
    assert "a proposal that waits for the user's approval" in text
    assert "- rounds goes from 2 to 5\n- gpu_hours goes from 10.0 to 12.0" in text
    assert text.endswith(f"nothing changes for plan {plan_id}.")

    # a later answer about the same plan is not about that proposal
    other = bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "paint it blue")
    said = {"agent": "supervisor", "report": "It has no colour.", "command_id": other["command_id"]}
    bench.service.record_run(ANNA, plan_id, said)
    [(_, text)] = bench.told(plan_id)
    assert text.endswith("It has no colour.")


def test_a_change_that_was_made_at_once_names_the_new_plan(gateway):
    bench = gateway()
    plan_id = bench.start()
    bench.told(plan_id)
    new_id = bench.change(plan_id, {"rounds": 1})["plan_id"]
    [command] = bench.store.commands(plan_id, pending=True)
    said = {"agent": "supervisor", "report": "One round now.", "command_id": command.command_id}
    bench.service.record_run(ANNA, plan_id, said)
    [(event, text)] = bench.told(plan_id)
    assert event == "handled"
    assert text.endswith(f"The changed plan is {new_id}. It has taken the place of {plan_id}.")


def test_a_stop_is_told_with_the_end_of_the_plan_and_not_twice(gateway):
    bench = gateway()
    plan_id = bench.start()
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.STOP, "stop")
    bench.carry_on(plan_id)
    assert events(bench.told(plan_id)) == ["ended"]


def test_a_plan_that_never_started_ends_without_a_word(gateway):
    bench = gateway()
    plan_id = bench.approve()
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.STOP, "stop")
    bench.carry_on(plan_id)
    assert (bench.status(plan_id), bench.told(plan_id)) == ("stopped", [])


def test_a_plan_that_another_one_replaces_ends_without_a_word(gateway):
    bench = gateway()
    plan_id = bench.start()
    bench.told(plan_id)
    bench.change(plan_id, {"rounds": 1})
    bench.carry_on(plan_id)
    assert (bench.status(plan_id), bench.told(plan_id)) == ("stopped", [])


def test_a_failed_plan_tells_its_raw_error_and_how_to_go_on(gateway):
    bench = gateway(**{"train_set": fails(message="no such folder: /data/train")})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    bench.service.finish(ANNA, bench.key(), plan_id, "nothing can be done")
    bench.carry_on(plan_id)
    [item] = [one for one in bench.backend.queue()["to_report"] if one["event"] == "ended"]
    assert item["status"] == "failed"
    assert "the user can resume the plan" in item["text"]
    assert item["raw_error"] == bench.reason(plan_id)


def test_the_supervisors_words_are_told_with_the_end(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train#2": fails()})
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    bench.service.finish(ANNA, bench.key(), plan_id, "Training fails on this data.")
    bench.carry_on(plan_id)
    [(event, text)] = bench.told(plan_id)
    assert event == "ended"
    assert text.endswith("The plan supervisor adds: Training fails on this data.")
