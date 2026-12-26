# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What is saved of the plans, and what several changes in one transaction guarantee."""

import sqlite3

import pytest
from workflow_support import Clock

from khai.core.errors import NotFoundError, SchemaVersionError
from khai.core.workflow.names import CommandKind, PlanStatus
from khai.harness.workflow.plans.records import (
    SUPERVISOR,
    AgentReport,
    Decision,
    Plan,
    PlanCommand,
    PlanLimits,
    Proposal,
    Question,
    WrittenFile,
)
from khai.harness.workflow.plans.store import PlanStore, SavedResponse
from khai.harness.workflow.store import StepKey, WorkflowStore


@pytest.fixture
def store(tmp_path):
    engine_store = WorkflowStore(tmp_path / "plans.sqlite", clock=Clock())
    yield PlanStore(engine_store)
    engine_store.close()


def a_plan(plan_id="plan-1", owner="anna", **changes):
    known = {
        "plan_id": plan_id,
        "owner": owner,
        "status": PlanStatus.QUEUED,
        "reason": "waiting",
        "spec": {"source_task": {"rounds": 2}},
        "limits": PlanLimits(gpu_seconds=3600.0),
        "created_at": 1.0,
        "since": 1.0,
    }
    return Plan(**{**known, **changes})


def a_command(command_id, plan_id="plan-1", **changes):
    return PlanCommand(command_id, plan_id, CommandKind.CHANGE, "fewer rounds", 5.0, **changes)


def test_everything_that_is_saved_of_a_plan_can_be_read_back(store):
    plan = a_plan(
        servers={"vision": {"model": "a-model", "url": "http://vision.example"}, "images": None},
        settings={"toy-train/train": {"epochs": 3}},
        prepared={"models": {"toy-net": "/models/toy-net"}},
        decision=Decision(SUPERVISOR, "enough", PlanStatus.EXHAUSTED, score=False, note="try more data"),
        delivery={"file": "model.bin"},
        parent_plan_id="plan-0",
        retry_at=9.5,
        started_at=2.0,
        ended_at=8.0,
    )
    store.add(plan)
    proposal = Proposal(
        "anna", ["any", "form"], "d1", {"summary": {}}, 1.0, {"intent": "x"}, {"plan_id": "p"}
    )
    store.put_proposal(proposal)
    question = Question("question-1", "plan-1", "Smaller batches?", {"toy-train/train": {"epochs": 1}}, 3.0)
    store.add_question(question)
    file = store.add_file(WrittenFile(0, "plan-1", "data", 1, 1, "text", None, ("wrong",), (), 4.0))

    assert store.plan("plan-1") == plan
    assert store.proposal("anna") == proposal
    assert store.questions("plan-1") == [question]
    assert store.files("plan-1") == [file]
    assert file.seq == 1


def test_a_new_status_gets_the_time_of_the_change_and_any_other_change_keeps_it(store):
    store.add(a_plan())
    store.clock.now = 20.0
    assert store.update("plan-1", status=PlanStatus.RUNNING).since == 20.0
    store.clock.now = 30.0
    assert store.update("plan-1", reason="round 2", status=PlanStatus.RUNNING).since == 20.0


def test_plans_can_be_found_by_conversation_and_by_status(store):
    store.add(a_plan("plan-1"))
    store.add(a_plan("plan-2", status=PlanStatus.RUNNING, created_at=2.0))
    store.add(a_plan("plan-3", owner="ben", status=PlanStatus.RUNNING, created_at=3.0))
    assert [plan.plan_id for plan in store.plans("anna")] == ["plan-1", "plan-2"]
    assert [plan.plan_id for plan in store.plans(statuses=[PlanStatus.RUNNING])] == ["plan-2", "plan-3"]
    assert [plan.plan_id for plan in store.plans("ben", [PlanStatus.QUEUED])] == []
    with pytest.raises(NotFoundError, match="plan-9"):
        store.plan("plan-9")


def test_a_plan_is_replaced_once(store):
    store.add(a_plan("plan-1"))
    store.add(a_plan("plan-2", parent_plan_id="plan-1"))
    assert store.replaced_by("plan-1") == "plan-2"
    with pytest.raises(sqlite3.IntegrityError):
        store.add(a_plan("plan-3", parent_plan_id="plan-1"))


def test_the_first_answer_to_a_command_stands(store):
    store.add(a_plan())
    store.add_command(a_command("command-1", origin={"request": {"message_id": "request:1"}}))
    assert [command.command_id for command in store.commands("plan-1", pending=True)] == ["command-1"]
    store.handle_command("command-1", "done")
    assert store.handle_command("command-1", "done again").report == "done"
    assert store.commands("plan-1", pending=True) == []
    with pytest.raises(NotFoundError, match="command-9"):
        store.handle_command("command-9", "done")


def test_waiting_commands_move_to_the_plan_that_takes_over(store):
    store.add(a_plan("plan-1"))
    store.add(a_plan("plan-2"))
    for number in (1, 2, 3):
        store.add_command(a_command(f"command-{number}"))
    store.handle_command("command-1", "done")
    store.move_commands("plan-1", "plan-2", keep=["command-2"])
    assert [one.command_id for one in store.commands("plan-1")] == ["command-1", "command-2"]
    assert [one.command_id for one in store.commands("plan-2")] == ["command-3"]


def test_what_the_user_was_told_is_known(store):
    store.add(a_plan(status=PlanStatus.STOPPED, ended_at=7.0))
    assert [plan.plan_id for plan in store.ends_to_tell()] == ["plan-1"]
    store.tell("plan-1", "ended")
    store.tell("plan-1", "ended")  # twice is once
    assert store.ends_to_tell() == []
    assert store.told("plan-1") == {("ended", "")}
    store.forget_told("plan-1", "ended")
    assert [plan.plan_id for plan in store.ends_to_tell()] == ["plan-1"]


def test_only_plans_that_ran_to_their_end_say_how_long_a_plan_takes(store):
    ended = {"started_at": 100.0, "ended_at": 160.0, "lost_seconds": 10.0}
    store.add(a_plan("plan-1", status=PlanStatus.EXHAUSTED, **ended))
    store.add(a_plan("plan-2", status=PlanStatus.CANDIDATE_FOUND, **{**ended, "ended_at": 300.0}))
    store.add(a_plan("plan-3", status=PlanStatus.FAILED, **ended))
    assert store.run_times(last=20) == [190.0, 50.0]
    assert store.run_times(last=1) == [190.0]


def test_the_last_reports_come_oldest_first(store):
    store.add(a_plan())
    for number in (1, 2, 3):
        store.add_report(AgentReport("plan-1", "supervisor", f"report {number}", float(number)))
    assert [report.report for report in store.reports("plan-1", last=2)] == ["report 2", "report 3"]


# ---- transactions ------------------------------------------------------------------------------------------
def test_a_failure_undoes_everything_in_its_transaction(store):
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.add(a_plan())
            store.add_response("anna", "call-1", SavedResponse("approve", "f", {}))
            raise RuntimeError
    assert store.plans() == []
    assert store.response("anna", "call-1") is None


def test_a_part_that_fails_leaves_the_rest_of_the_transaction(store):
    with store.transaction():
        store.add(a_plan("plan-1"))
        with pytest.raises(RuntimeError):
            with store.transaction():
                store.add(a_plan("plan-2"))
                raise RuntimeError
        store.add(a_plan("plan-3"))
    assert [plan.plan_id for plan in store.plans()] == ["plan-1", "plan-3"]


def test_a_booking_that_fails_does_not_undo_the_transaction_around_it(store):
    engine_store = store._engine
    first, second = StepKey("run-1", "a", 0, 1), StepKey("run-1", "b", 0, 1)
    assert engine_store.book(first, "w1", [0])
    with store.transaction():
        store.add(a_plan())
        assert not engine_store.book(second, "w1", [1, 0])
    assert store.knows("plan-1")
    assert engine_store.booked() == {"w1": {0: first}}


def test_the_engines_and_the_plans_changes_are_saved_together(store, tmp_path):
    """A second connection sees neither of them before the end."""
    outside = sqlite3.connect(tmp_path / "plans.sqlite")
    seen = lambda: outside.execute("SELECT COUNT(*) FROM plans").fetchone()[0]  # noqa: E731
    with store.transaction():
        store.add(a_plan())
        assert seen() == 0
    assert seen() == 1
    outside.close()


def test_a_database_of_a_newer_khai_is_refused(store, tmp_path):
    store._engine.close()
    with sqlite3.connect(tmp_path / "plans.sqlite") as raw:
        raw.execute("PRAGMA user_version = 99")
    with pytest.raises(SchemaVersionError, match="newer KHAI"):
        WorkflowStore(tmp_path / "plans.sqlite")


def test_the_folder_of_a_try_tells_its_round_and_its_number(tmp_path):
    assert StepKey("run-1", "rounds.mine", 2, 1).folder(tmp_path) == tmp_path / "steps/rounds.mine/r2"
    assert StepKey("run-1", "score", 0, 2).folder(tmp_path) == tmp_path / "steps/score/try-2"
