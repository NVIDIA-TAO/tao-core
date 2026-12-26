# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an agent finds when it has to explain why something went wrong with a plan."""

import json

import pytest
from compile_support import inner, workflow
from plan_support import ANNA, BEN, PlanBench, scores, trains
from workflow_support import fails, runs, until

from khai.core.cv.validation import atomic_json
from khai.core.errors import ConflictError, KhaiError, NotFoundError
from khai.core.workflow.names import Cause, CommandKind
from khai.harness.readers import LogReader
from khai.harness.workflow.plans.evidence import PlanEvidence
from khai.harness.workflow.plans.store import KEPT_REFUSALS
from khai.harness.workflow.steps import PROGRESS_FILE

KEY = "nvapi-abcdefghijklmnopqrstuvwxyz123456"


@pytest.fixture
def gateway(tmp_path):
    """Makes a gateway whose programs do what the test says. It has ``evidence`` and a folder ``models``."""
    made = []

    def make(**plays):
        bench = PlanBench(tmp_path, **plays)
        bench.models, logs = tmp_path / "models", tmp_path / "logs"
        for folder in (bench.models, logs):
            folder.mkdir()
        bench.evidence = PlanEvidence(bench.parts, LogReader(logs), (bench.models,))
        made.append(bench)
        return bench

    yield make
    for bench in made:
        bench.engine.close()


def refused(code, call, *arguments, **options):
    """What KHAI says when it refuses the call."""
    with pytest.raises(KhaiError) as error:
        call(*arguments, **options)
    assert error.value.code == code
    return error.value


def ran(bench):
    """A plan whose first gear has run as far as it could."""
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    return plan_id


def again(bench, plan_id):
    """The supervisor tries the failed step again."""
    bench.service.run(ANNA, bench.key(), plan_id)
    bench.carry_on(plan_id)


def wrong_file():
    """A workflow file with a wrong name in it."""
    document = workflow()
    inner(document, "train")["uses"] = "toy-train/tarin"
    return document


def of_plan(bench, plan_id):
    return bench.evidence.of_plan(bench.store.plan(plan_id))


def history(bench, plan_id):
    return bench.evidence.history(bench.store.plan(plan_id))


# ---- refused calls -----------------------------------------------------------------------------------------
def test_the_calls_that_khai_refused_are_kept_with_what_they_were_given(gateway):
    bench = gateway()
    refused("invalid_task", bench.service.draft, ANNA, {"taregt": 0.8, "note": f"api_key={KEY}"})
    draft = bench.service.draft(ANNA, {"target": 0.8})
    refused("unconfirmed_task", bench.service.propose, ANNA, "call-1", {"target": 0.7}, draft["digest"])
    refused("no_proposal", bench.service.approve, BEN, "call-1")

    found = bench.evidence.of_conversation(ANNA)["refusals"]
    assert [(one["action"], one["code"]) for one in found] == [
        ("draft", "invalid_task"),
        ("propose", "unconfirmed_task"),
    ]
    first, second = found
    assert first["given"]["task"] == {"taregt": 0.8, "note": "api_key=[redacted]"}
    assert first["details"]["issues"] == ["note", "taregt"]
    assert second["given"] == {"task": {"target": 0.7}, "digest": draft["digest"]}
    assert second["details"]["expected_digest"] != draft["digest"]
    assert not any("completed_by_khai" in one for one in found)
    assert KEY not in json.dumps(bench.evidence.of_conversation(ANNA))
    assert [one["code"] for one in bench.evidence.of_conversation(BEN)["refusals"]] == ["no_proposal"]


def test_a_refused_request_that_khai_has_completed_itself_is_marked(gateway, monkeypatch):
    bench = gateway()
    whole = bench.service.draft(ANNA, {"target": 0.8})

    def refuses(task):
        raise ConflictError("invalid_task", "The task cannot be planned", {"issues": ["rounds: too many"]})

    monkeypatch.setattr(bench.domain, "draft", refuses)
    refused("invalid_task", bench.service.propose, ANNA, "call-1", whole["task"], whole["digest"])
    refused("invalid_task", bench.service.propose, ANNA, "call-2", {"target": 0.8}, whole["digest"])
    found = bench.evidence.of_conversation(ANNA)["refusals"]
    assert [one.get("completed_by_khai") for one in found] == [True, None]


def test_a_refused_call_that_had_begun_leaves_only_its_reason(gateway):
    bench = gateway()
    plan_id = bench.approve()
    refused("no_decision_due", bench.service.finish, ANNA, "call-x", plan_id)
    assert bench.store.response(ANNA, "call-x") is None
    [refusal] = of_plan(bench, plan_id)["refusals"]
    assert (refusal["action"], refusal["plan_id"]) == ("finish", plan_id)
    assert "queued" in refusal["message"]
    assert of_plan(bench, bench.approve())["refusals"] == []  # those of the other plan are not shown


def test_each_conversation_keeps_its_newest_refusals(gateway):
    bench = gateway()
    refused("no_proposal", bench.service.approve, BEN, "call-1")
    for number in range(KEPT_REFUSALS + 5):
        refused("no_proposal", bench.service.approve, ANNA, f"call-{number}")
    assert len(bench.store.refusals(ANNA, 1000)) == KEPT_REFUSALS
    assert len(bench.store.refusals(BEN, 1000)) == 1
    assert len(bench.evidence.of_conversation(ANNA)["refusals"]) == 5


def test_a_conversation_shows_its_proposal_and_its_plans(gateway):
    bench = gateway()
    plan_id = bench.approve()
    bench.approve(BEN)
    shown = bench.service.propose(ANNA, bench.key(), {"target": 0.7})
    found = bench.evidence.of_conversation(ANNA)
    assert found["proposal"]["digest"] == shown["digest"]
    assert [(one["plan_id"], one["status"]) for one in found["plans"]] == [(plan_id, "queued")]
    assert bench.evidence.of_conversation(BEN)["proposal"] is None


# ---- a failed step -----------------------------------------------------------------------------------------
def test_a_failed_step_comes_with_why_it_failed_where_and_the_end_of_its_log(gateway):
    bench = gateway(**{**scores(0.5, 0.7), "rounds.train": fails(message=f"out of memory token={KEY}")})
    plan_id = ran(bench)
    folder = bench.parts.folder(plan_id) / "1-data" / "steps" / "rounds.train" / "r1"
    (folder / "job").mkdir()
    (folder / "job" / "operation.log").write_text("".join(f"epoch {number}\n" for number in range(100)))
    assert "progress" not in of_plan(bench, plan_id)["failures"][0]
    atomic_json(folder / PROGRESS_FILE, {"phase": "train", "epoch": 99})

    found = of_plan(bench, plan_id)
    assert (found["status"], found["next"]) == ("awaiting_decision", "decide")
    assert found["reason"].startswith("a step of the gear data has failed")
    [failure] = found["failures"]
    assert (failure["gear"], failure["step"], failure["round"], failure["attempt"]) == (
        "data",
        "rounds.train",
        1,
        1,
    )
    assert (failure["cause"], failure["message"]) == ("program_error", "out of memory token=[redacted]")
    assert failure["progress"] == {"phase": "train", "epoch": 99}  # how far it had come
    assert (failure["now"], failure["worker"] in ("w1", "w2")) == ("failed", True)
    assert failure["started_at"] and failure["ended_at"]
    assert failure["folder"] == str(folder)
    assert "job/operation.log" in failure["files"]
    assert failure["log"].splitlines()[0] == "epoch 60" and failure["log"].endswith("epoch 99")


def test_a_failure_that_was_overcome_says_so_and_only_the_newest_are_shown(gateway):
    bench = gateway(**{**scores(0.5, 0.95), "rounds.train": fails(times=6, then=trains)})
    plan_id = ran(bench)
    for _ in range(2):  # the supervisor may repair a step twice, and then the user lets it go on
        again(bench, plan_id)
        again(bench, plan_id)
        bench.service.ask(ANNA, bench.key(), plan_id, "Shall I try it once more?")
        bench.service.answer(ANNA, bench.key(), plan_id, "yes", agreed=True)
    again(bench, plan_id)
    found = of_plan(bench, plan_id)
    assert found["failures_total"] == 6
    assert [one["attempt"] for one in found["failures"]] == [2, 3, 4, 5, 6]
    assert {one["now"] for one in found["failures"]} == {"failed"}
    again(bench, plan_id)
    assert {one["now"] for one in of_plan(bench, plan_id)["failures"]} == {"succeeded"}


def test_a_plan_that_waits_says_when_it_tries_again(gateway):
    bench = gateway(
        **{**scores(0.5, 0.95), "rounds.train": fails(Cause.WORKER_NOT_READY, "the disk is full")}
    )
    plan_id = ran(bench)
    found = of_plan(bench, plan_id)
    assert (found["status"], found["next"]) == ("running", "wait")
    assert found["tries_again_at"] > found["failures"][-1]["ended_at"]
    assert "the disk is full" in found["reason"]


def test_wrong_workflow_files_come_with_their_problems(gateway):
    bench = gateway()
    plan_id = bench.start()
    for _ in range(2):
        assert bench.compile(plan_id, document=wrong_file())["version"] is None
    found = of_plan(bench, plan_id)
    assert [(one["gear"], one["version"]) for one in found["wrong_files"]] == [("data", 1), ("data", 1)]
    assert "toy-train/tarin" in found["wrong_files"][0]["problems"][0]
    assert found["failures"] == []


# ---- the history -------------------------------------------------------------------------------------------
def test_the_history_tells_everything_in_the_order_of_time(gateway):
    train = fails(message="no space left", times=1, then=trains)
    bench = gateway(**{**scores(0.5, 0.7, 0.95), "rounds.train": train})
    tick = iter(range(1, 10_000))
    start = bench.clock.now
    bench.engine_store.clock = bench.store.clock = lambda: start + next(tick)
    plan_id = bench.start()
    bench.compile(plan_id, document=wrong_file())
    bench.run(plan_id)
    bench.carry_on(plan_id)
    bench.service.ask(ANNA, bench.key(), plan_id, "May I use another disk?")
    bench.service.answer(ANNA, bench.key(), plan_id, "yes, go on", agreed=True)
    bench.service.run(ANNA, bench.key(), plan_id)
    bench.service.post_command(ANNA, bench.key(), plan_id, CommandKind.CHANGE, "be quick")
    bench.say(plan_id, "I shall.")
    bench.carry_on(plan_id)

    found = history(bench, plan_id)
    assert (found["status"], found["left_out"]) == ("candidate_found", 0)
    events = found["events"]
    assert [one["time"] for one in events] == sorted(one["time"] for one in events)
    what = [one["what"] for one in events]
    assert [one for one in what if one in ("created", "started", "workflow_file", "question", "answer")] == [
        "created",
        "started",
        "workflow_file",
        "workflow_file",
        "question",
        "answer",
    ]
    assert what[-1] == "ended" and "step_started" not in what
    first_file = events[what.index("workflow_file")]
    assert first_file["state"] == "wrong" and "toy-train/tarin" in first_file["problems"][0]
    failure = next(one for one in events if one.get("state") == "failed")
    assert (failure["what"], failure["gear"], failure["step"], failure["round"], failure["message"]) == (
        "step_ended",
        "data",
        "rounds.train",
        1,
        "no space left",
    )
    assert events[what.index("attention")]["failures"] == ["rounds.train: program_error"]
    assert events[what.index("command")]["text"] == "be quick"
    assert events[what.index("command_handled")]["report"] == "I shall."
    assert what.index("command") < what.index("command_handled")
    ends = [one["round"] for one in events if one["what"] == "round_ended"]
    assert ends == [1, 2]


def test_a_long_history_leaves_out_what_is_old(gateway, monkeypatch):
    monkeypatch.setattr("khai.harness.workflow.plans.evidence.SHOWN_EVENTS", 5)
    monkeypatch.setattr("khai.harness.workflow.plans.evidence._PAGE", 3)
    bench = gateway(**scores(0.5, 0.95))
    plan_id = ran(bench)
    found = history(bench, plan_id)
    assert len(found["events"]) == 5 and found["left_out"] > 5
    assert found["events"][-1]["what"] in ("ended", "run_ended")


def test_the_history_of_a_changed_plan_names_the_one_before(gateway):
    bench = gateway(**scores(0.5, 0.7))
    before = bench.start()
    plan_id = bench.change(before, {"rounds": 1})["plan_id"]
    bench.carry_on(before)
    [created] = [one for one in history(bench, plan_id)["events"] if one["what"] == "created"]
    assert created["replaces"] == before
    [ended] = [one for one in history(bench, before)["events"] if one["what"] == "ended"]
    assert plan_id in ended["reason"]


# ---- the test set stays closed -----------------------------------------------------------------------------
def test_nothing_of_the_test_set_is_shown_before_the_plan_has_ended(gateway):
    tries = []

    def scores_test_set(program):
        tries.append(program)
        if len(tries) == 1:
            program.fail(Cause.WORKER_LOST, "the score was nearly 0.8")
        else:
            runs(program)

    bench = gateway(**{**scores(0.5, 0.95), "best_on_test": scores_test_set})
    bench.approve(BEN)
    plan_id = bench.start()
    folder = bench.parts.folder(plan_id) / "1-data" / "steps" / "best_on_test"
    assert bench.evidence.closed_folders() == []
    bench.run(plan_id)
    assert bench.evidence.closed_folders() == [folder]  # known before the step has its turn
    with bench.background(plan_id):
        until(lambda: len(tries) == 2, "the test set is scored once more")
        program = tries[-1]
        assert bench.evidence.closed_folders() == [folder]
        (folder / "log.txt").write_text("the score was nearly 0.8")
        seen = json.dumps([of_plan(bench, plan_id), history(bench, plan_id)])
        assert "best_on_test" not in seen and "nearly" not in seen
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                refused("test_set_closed", bench.evidence.read_file, ANNA, str(path))
        program.succeed(score={"model": program.inputs["model"], "value": 0.8, "values": {}}, value=0.8)

    assert bench.evidence.closed_folders() == []
    [failure] = of_plan(bench, plan_id)["failures"]
    assert (failure["step"], failure["now"]) == ("best_on_test", "succeeded")
    assert "best_on_test" in json.dumps(history(bench, plan_id))
    assert bench.evidence.read_file(ANNA, str(folder / "log.txt"))["lines"] == ["the score was nearly 0.8"]


# ---- files and logs ----------------------------------------------------------------------------------------
def test_an_agent_reads_the_files_of_its_own_plans_and_those_of_the_models(gateway, tmp_path):
    bench = gateway()
    mine, other = bench.approve(), bench.approve(BEN)
    record = bench.parts.folder(mine) / "plan.json"
    lines = bench.evidence.read_file(ANNA, str(record))["lines"]
    assert json.loads("\n".join(lines))["plan_id"] == mine
    (bench.models / "spec.yaml").write_text(f"epochs: 3\ntoken: {KEY}\n")
    page = bench.evidence.read_file(ANNA, str(bench.models / "spec.yaml"), start=2)
    assert page["lines"] == ["token: [redacted]"]

    (tmp_path / "secret.txt").write_text("the user's own")
    (bench.parts.folder(mine) / "link.txt").symlink_to(tmp_path / "secret.txt")
    unreadable = (
        str(bench.parts.folder(other) / "plan.json"),  # another conversation's
        str(tmp_path / "secret.txt"),
        str(bench.parts.folder(mine) / "link.txt"),
        str(bench.parts.folder(mine) / ".." / other / "plan.json"),
        str(bench.parts.folder(mine)),  # a folder
        str(bench.parts.folder(mine) / "gone.txt"),
        "plan.json",  # no full path
        "/\0",
    )
    for path in unreadable:
        with pytest.raises(NotFoundError) as error:
            bench.evidence.read_file(ANNA, path)
        assert error.value.code == "unknown_file"


def test_the_log_is_searched_for_the_conversation_or_for_one_plan(gateway):
    bench = gateway()
    mine, second, other = bench.approve(), bench.approve(), bench.approve(BEN)
    lines = [
        f"2026-12-02 0{number}:00:00,000 INFO khai [main] event {what}"
        for number, what in enumerate(
            (f"plan_id={mine}", f"plan_id={second}", f"plan_id={other}", f"session_id={ANNA}")
        )
    ]
    (bench.evidence.logs.folder / "a.log").write_text("\n".join(lines))
    search = bench.evidence.search_logs
    assert search(ANNA)["lines"] == [lines[0], lines[1], lines[3]]
    assert search(ANNA, bench.store.plan(second))["lines"] == [lines[1]]
    assert search(BEN)["lines"] == [lines[2]]
    assert search(ANNA, text=ANNA, last=1)["lines"] == [lines[3]]
