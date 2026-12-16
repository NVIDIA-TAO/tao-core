# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sqlite3
from dataclasses import replace

import pytest

from khai.core.errors import NotFoundError, SchemaVersionError
from khai.harness.cv.loop.records import (
    Attempt,
    CommandKind,
    LoopStatus,
    Plan,
    PlanCommand,
    Segment,
    Stage,
    StageStatus,
    StepStatus,
)
from khai.harness.cv.loop.store import SCHEMA_VERSION, LoopStore, Proposal
from khai.harness.cv.targets import Gear

PLAN = Plan(
    plan_id="p", spec={"budget": {"gpu_hours": 1}}, status=LoopStatus.RUNNING, reason="r", created_at=1.0
)


def test_state_survives_reopening(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    with store.transaction():
        store.add_plan(PLAN)
        store.add_attempt(
            Attempt(
                plan_id="p", number=1, revision=1, gears={"model": {"model_id": "m"}}, reason="first"
            )
        )
        store.add_stage(
            Stage(plan_id="p", attempt=1, gear=Gear.DATA, status=StageStatus.RUNNING),
            ("baseline", "mine"),
        )
    store.close()

    reopened = LoopStore(path)

    [stage] = reopened.stages("p")
    assert (stage.gear, stage.status) == (Gear.DATA, StageStatus.RUNNING)
    assert [step.name for step in reopened.steps(stage)] == ["baseline", "mine"]
    assert reopened.gpu_seconds("p") == 0


def test_a_failed_transaction_writes_nothing(tmp_path):
    store = LoopStore(tmp_path / "loop.sqlite")

    with pytest.raises(RuntimeError), store.transaction():
        store.add_plan(PLAN)
        raise RuntimeError("crash before commit")

    with pytest.raises(NotFoundError):
        store.plan("p")


def test_a_newer_store_schema_is_rejected(tmp_path):
    version = SCHEMA_VERSION + 1
    path = tmp_path / "loop.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {version}")
    connection.close()

    with pytest.raises(SchemaVersionError):
        LoopStore(path)


# A schema 13 store, made from a current one: no workflow segments.
_AS_SCHEMA_13 = """
DROP TABLE segments;
PRAGMA user_version = 13;
"""

# A schema 12 store, made from a schema 13 one: proposals and plan commands without their origin.
_AS_SCHEMA_12 = (
    _AS_SCHEMA_13
    + """
ALTER TABLE proposals DROP COLUMN origin;
ALTER TABLE plan_commands DROP COLUMN origin;
PRAGMA user_version = 12;
"""
)

# A schema 11 store, made from a schema 12 one: plans without their automatic resume.
_AS_SCHEMA_11 = (
    _AS_SCHEMA_12
    + """
ALTER TABLE plans DROP COLUMN auto_resume_at;
ALTER TABLE plans DROP COLUMN auto_resumes;
PRAGMA user_version = 11;
"""
)

# A schema 10 store, made from a schema 11 one: steps without their error details.
_AS_SCHEMA_10 = (
    _AS_SCHEMA_11
    + """
ALTER TABLE steps DROP COLUMN error_details;
PRAGMA user_version = 10;
"""
)

# A schema 9 store, made from a schema 10 one: steps without their error code.
_AS_SCHEMA_9 = (
    _AS_SCHEMA_10
    + """
ALTER TABLE steps DROP COLUMN error_code;
PRAGMA user_version = 9;
"""
)

# A schema 8 store, made from a schema 9 one: no plan proposals.
_AS_SCHEMA_8 = (
    _AS_SCHEMA_9
    + """
DROP TABLE proposals;
PRAGMA user_version = 8;
"""
)

# A schema 7 store, made from a schema 8 one: stages without their end and report times.
_AS_SCHEMA_7 = (
    _AS_SCHEMA_8
    + """
ALTER TABLE stages DROP COLUMN ended_at;
ALTER TABLE stages DROP COLUMN progress_reported_at;
ALTER TABLE stages DROP COLUMN decision_overdue_reported_at;
PRAGMA user_version = 7;
"""
)

# A schema 6 store, made from a schema 7 one: plan events, stored requests by request id, and
# revision decisions under ``decision.command``.
_AS_SCHEMA_6 = (
    _AS_SCHEMA_7
    + """
DROP INDEX plan_commands_plan;
ALTER TABLE plan_commands RENAME COLUMN command_id TO event_id;
ALTER TABLE plan_commands RENAME COLUMN text TO request;
ALTER TABLE plan_commands RENAME TO plan_events;
CREATE INDEX plan_events_plan ON plan_events(plan_id);
ALTER TABLE idempotency_keys RENAME COLUMN idempotency_key TO request_id;
ALTER TABLE idempotency_keys RENAME COLUMN action TO tool;
ALTER TABLE idempotency_keys RENAME TO requests;
PRAGMA user_version = 6;
"""
)


def _schema_6_store(path):
    store = LoopStore(path)
    with store.transaction():
        store.add_plan(PLAN)
        store.add_revision("p", {"revision": 2, "decision": {"command": "propose", "attempt": 2}}, 2.0)
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_6)
    connection.execute(
        "INSERT INTO plan_events (event_id, plan_id, kind, request, created_at)"
        " VALUES ('event-1', 'p', 'stop', 'wrong data', 3.0)"
    )
    connection.execute("INSERT INTO requests VALUES ('o', 'key-1', 'start', 'f', '{}')")
    connection.commit()
    connection.close()


def test_a_schema_6_store_gets_plan_commands_idempotency_keys_and_decision_actions(tmp_path):
    path = tmp_path / "loop.sqlite"
    _schema_6_store(path)

    store = LoopStore(path)

    [command] = store.pending_commands()
    assert (command.command_id, command.kind, command.text) == (
        "event-1",
        CommandKind.STOP,
        "wrong data",
    )
    assert store.stored_response("o", "key-1").action == "start"
    assert store.revision("p", 2)["decision"] == {"action": "propose", "attempt": 2}
    version = sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0]
    assert version == SCHEMA_VERSION == 14


ORIGIN = {"request": {"message_id": "request:abc", "text": "train it to 0.9"}, "intent": "Goal: x"}


def test_a_proposal_and_a_plan_command_keep_what_they_came_from(tmp_path):
    store = LoopStore(tmp_path / "loop.sqlite")
    command = PlanCommand(
        command_id="c", plan_id="p", kind=CommandKind.CHANGE, text="t", created_at=2.0, origin=ORIGIN
    )
    with store.transaction():
        store.add_plan(PLAN)
        store.put_proposal("owner", Proposal({"task": "t"}, "d", {"summary": {}}, 1.0, ORIGIN))
        store.add_command(command)
        store.add_command(replace(command, command_id="unknown", origin=None))

    assert store.proposal("owner").origin == ORIGIN
    assert [found.origin for found in store.plan_commands("p")] == [ORIGIN, None]


def segment(index, name, gpu_seconds, attempt=1):
    return Segment(
        plan_id="p",
        attempt=attempt,
        index=index,
        name=name,
        status=StepStatus.SUCCEEDED,
        job={"segment": {"segment": name}},
        job_id=f"p.{attempt}.{name}",
        created_at=float(index),
        gpu_seconds=gpu_seconds,
    )


def test_segments_are_kept_in_order_and_each_attempt_counts_its_last_measured_gpu_time(tmp_path):
    """An attempt's segments share its compute Projects: each one's GPU time is the attempt's so far."""
    store = LoopStore(tmp_path / "loop.sqlite")
    with store.transaction():
        store.add_plan(PLAN)
        for number in (1, 2):
            store.add_attempt(Attempt(plan_id="p", number=number, revision=number, gears={}, reason="r"))
        store.add_segment(replace(segment(0, "baseline", 0.0), status=StepStatus.SUBMITTING))
        ended = replace(segment(0, "baseline", 60.0), digest="segment_ended baseline", ended_at=9.0)
        store.update_segment(ended)
        store.add_segment(segment(1, "round-1", 0.0))
        store.update_segment(segment(1, "round-1", 600.0))
        store.add_segment(segment(2, "baseline", 0.0, attempt=2))
        store.update_segment(segment(2, "baseline", 90.0, attempt=2))
    [first, second, third] = store.segments("p")
    assert (first.status, first.digest, first.ended_at, first.job) == (
        StepStatus.SUCCEEDED,
        "segment_ended baseline",
        9.0,
        {"segment": {"segment": "baseline"}},
    )
    assert [(item.attempt, item.name) for item in (second, third)] == [(1, "round-1"), (2, "baseline")]
    used = (store.gpu_seconds("p"), store.gpu_seconds("p", 1), store.gpu_seconds("p", 2))
    assert used == (690.0, 600.0, 90.0)
    with pytest.raises(sqlite3.IntegrityError), store.transaction():  # a name is used once in an attempt
        store.add_segment(segment(3, "round-1", 0.0))


def test_a_schema_13_store_gains_the_segments_table(tmp_path):
    path = tmp_path / "loop.sqlite"
    LoopStore(path).close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_13)
    connection.close()

    store = LoopStore(path)
    assert store.segments("p") == [] and store.gpu_seconds("p") == 0
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_schema_12_store_gains_the_origin_of_proposals_and_plan_commands_none_for_its_own(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    with store.transaction():
        store.add_plan(PLAN)
        store.put_proposal("owner", Proposal({"task": "t"}, "d", {"summary": {}}, 1.0, ORIGIN))
        store.add_command(
            PlanCommand(command_id="c", plan_id="p", kind=CommandKind.STOP, text="t", created_at=2.0)
        )
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_12)
    connection.close()

    store = LoopStore(path)
    assert store.proposal("owner") == Proposal({"task": "t"}, "d", {"summary": {}}, 1.0, None)
    assert [command.origin for command in store.plan_commands("p")] == [None]
    with store.transaction():
        store.put_proposal("owner", Proposal({"task": "t"}, "d", {"summary": {}}, 1.0, ORIGIN))
    assert store.proposal("owner").origin == ORIGIN
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_schema_11_store_gets_plans_without_an_automatic_resume(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    with store.transaction():
        store.add_plan(PLAN)
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_11)
    connection.close()

    store = LoopStore(path)
    plan = store.plan("p")
    assert (plan.auto_resume_at, plan.auto_resumes) == (None, 0)
    with store.transaction():
        store.update_plan(replace(plan, auto_resume_at=5.0, auto_resumes=2))
    assert (store.plan("p").auto_resume_at, store.plan("p").auto_resumes) == (5.0, 2)
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_schema_7_store_counts_its_ended_stages_as_reported(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    with store.transaction():
        store.add_plan(PLAN)
        for number in (1, 2):
            store.add_attempt(Attempt(plan_id="p", number=number, revision=1, gears={}, reason="r"))
        store.add_stage(Stage(plan_id="p", attempt=1, gear=Gear.DATA, status=StageStatus.FAILED), ())
        store.add_stage(Stage(plan_id="p", attempt=2, gear=Gear.DATA, status=StageStatus.RUNNING), ())
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_7)
    connection.close()

    ended, running = LoopStore(path).stages("p")

    assert (ended.progress_reported_at, ended.decision_overdue_reported_at, ended.ended_at) == (
        0,
        0,
        None,
    )
    assert (running.progress_reported_at, running.decision_overdue_reported_at) == (None, None)


def test_a_schema_5_store_gains_the_plan_commands_table(tmp_path):
    path = tmp_path / "loop.sqlite"
    LoopStore(path).close()
    connection = sqlite3.connect(path)
    connection.executescript(
        _AS_SCHEMA_6.replace(
            "PRAGMA user_version = 6;", "DROP TABLE plan_events; PRAGMA user_version = 5;"
        )
    )
    connection.close()

    store = LoopStore(path)

    assert store.pending_commands() == []
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_schema_8_store_gains_the_proposals_table(tmp_path):
    path = tmp_path / "loop.sqlite"
    LoopStore(path).close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_8)
    connection.close()

    store = LoopStore(path)

    assert store.proposal("o") is None
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def _stage_with_steps(store):
    with store.transaction():
        store.add_plan(PLAN)
        store.add_attempt(Attempt(plan_id="p", number=1, revision=1, gears={}, reason="r"))
        store.add_stage(Stage(plan_id="p", attempt=1, gear=Gear.DATA, status=StageStatus.RUNNING), ("gear",))
    return store.stages("p")[0]


def test_a_failed_steps_error_code_is_kept(tmp_path):
    store = LoopStore(tmp_path / "loop.sqlite")
    stage = _stage_with_steps(store)
    (step,) = store.steps(stage)
    failed = replace(
        step, status=StepStatus.FAILED, error="Worker w failed", error_code="worker_preflight_failed"
    )
    with store.transaction():
        store.update_step(failed)
    assert store.steps(stage) == [failed]


def test_a_schema_9_store_gains_the_steps_error_code_none_for_its_failed_steps(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    stage = _stage_with_steps(store)
    (step,) = store.steps(stage)
    with store.transaction():
        store.update_step(replace(step, status=StepStatus.FAILED, error="boom"))
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_9)
    connection.close()

    store = LoopStore(path)

    (step,) = store.steps(stage)
    assert (step.status, step.error, step.error_code) == (StepStatus.FAILED, "boom", None)
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_failed_steps_error_details_are_kept_and_a_schema_10_store_gains_them(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    stage = _stage_with_steps(store)
    (step,) = store.steps(stage)
    details = {"uri": "ngc://nvidia/tao/m:v1", "files": ["a.pth", "b.pth"], "remediation": "Name it"}
    failed = replace(
        step,
        status=StepStatus.FAILED,
        error="holds 2 files",
        error_code="model_source_missing",
        error_details=details,
    )
    with store.transaction():
        store.update_step(failed)
    assert store.steps(stage) == [failed]
    with store.transaction():  # a schema 10 store's failed step
        store.update_step(replace(failed, error_details=None))
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_10)
    connection.close()

    store = LoopStore(path)

    (step,) = store.steps(stage)
    assert (step.error_code, step.error_details) == ("model_source_missing", None)
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    with store.transaction():
        store.update_step(failed)
    assert store.steps(stage)[0].error_details == details


def test_each_owner_keeps_one_proposal_the_next_replaces(tmp_path):
    store = LoopStore(tmp_path / "loop.sqlite")
    with store.transaction():
        store.put_proposal("o", Proposal({"model": {"id": "a"}}, "d1", {"digest": "d1"}, 1.0))
        store.put_proposal("o", Proposal({"model": {"id": "b"}}, "d2", {"digest": "d2"}, 2.0))
        store.put_proposal("other", Proposal({}, "d3", {"digest": "d3"}, 3.0))

    assert store.proposal("o") == Proposal({"model": {"id": "b"}}, "d2", {"digest": "d2"}, 2.0)
    with store.transaction():
        store.delete_proposal("o")
    assert (store.proposal("o"), store.proposal("other").digest) == (None, "d3")
