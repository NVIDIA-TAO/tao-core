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
    Stage,
    StageStatus,
    StepStatus,
)
from khai.harness.cv.loop.store import SCHEMA_VERSION, LoopStore, Proposal

PLAN = Plan(
    plan_id="p", spec={"budget": {"gpu_hours": 1}}, status=LoopStatus.RUNNING, reason="r", created_at=1.0
)


def _stage(attempt: int, status: StageStatus) -> Stage:
    """A first stage of plan ``p``'s ``attempt``."""
    return Stage(plan_id="p", attempt=attempt, gear="data_gear", workflow="deft_mining", status=status)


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
            _stage(1, StageStatus.RUNNING),
            ("baseline", "mine"),
        )
    store.close()

    reopened = LoopStore(path)

    [stage] = reopened.stages("p")
    assert (stage.gear, stage.workflow, stage.status) == ("data_gear", "deft_mining", StageStatus.RUNNING)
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


def test_a_fresh_store_gets_the_current_schema(tmp_path):
    path = tmp_path / "loop.sqlite"

    LoopStore(path).close()

    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


# A schema 12 store, made from a current one: plans without their automatic resume, no pending
# follow-ups (schema 14's ``follow_ups``), no code bundles (schema 15's), no proposal origin
# (schema 16's), no drafts (schema 17's ``drafts``) and no plan-command origin (schema 18's).
_AS_SCHEMA_12 = """
DROP TABLE code_runs;
DROP TABLE code_bundles;
ALTER TABLE plans DROP COLUMN auto_resume_at;
ALTER TABLE plans DROP COLUMN auto_resumes;
DROP TABLE follow_ups;
ALTER TABLE proposals DROP COLUMN origin;
DROP TABLE drafts;
ALTER TABLE plan_commands DROP COLUMN origin;
PRAGMA user_version = 12;
"""

# A schema 11 store, made from a schema 12 one: steps without their error details.
_AS_SCHEMA_11 = (
    _AS_SCHEMA_12
    + """
ALTER TABLE steps DROP COLUMN error_details;
PRAGMA user_version = 11;
"""
)


def test_a_store_older_than_the_release_is_refused(tmp_path):
    """A store at a schema older than v0.1's (12) is a pre-release dev store: ``store_too_old``,
    naming the version."""
    path = tmp_path / "loop.sqlite"
    LoopStore(path).close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_11)
    connection.close()

    with pytest.raises(SchemaVersionError) as error:
        LoopStore(path)

    assert error.value.code == "store_too_old"
    assert "11" in error.value.message


def test_a_schema_12_store_gets_plans_without_an_automatic_resume(tmp_path):
    path = tmp_path / "loop.sqlite"
    store = LoopStore(path)
    with store.transaction():
        store.add_plan(PLAN)
    store.close()
    connection = sqlite3.connect(path)
    connection.executescript(_AS_SCHEMA_12)
    connection.close()

    store = LoopStore(path)
    plan = store.plan("p")
    assert (plan.auto_resume_at, plan.auto_resumes) == (None, 0)
    with store.transaction():
        store.update_plan(replace(plan, auto_resume_at=5.0, auto_resumes=2))
    assert (store.plan("p").auto_resume_at, store.plan("p").auto_resumes) == (5.0, 2)
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def _stage_with_steps(store):
    with store.transaction():
        store.add_plan(PLAN)
        store.add_attempt(Attempt(plan_id="p", number=1, revision=1, gears={}, reason="r"))
        store.add_stage(_stage(1, StageStatus.RUNNING), ("gear",))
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


def test_a_failed_steps_error_details_are_kept(tmp_path):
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
