# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's database: what it keeps, and what it refuses."""

import sqlite3
import threading

import pytest
from workflow_support import lock, step

from khai.core.errors import NotFoundError, SchemaVersionError
from khai.core.workflow.names import RunState, StepState
from khai.harness.workflow.schema import SCHEMA_VERSION, STATEMENTS
from khai.harness.workflow.store import (
    DONE,
    NewRun,
    RoundRecord,
    RunBusy,
    RunLimits,
    StepKey,
    TryRecord,
    WorkflowStore,
)

KEY = StepKey("run-1", "rounds.train", 2, 1)


@pytest.fixture
def store(tmp_path):
    opened = WorkflowStore(tmp_path / "state" / "engine.sqlite")
    opened.create_run(
        NewRun(
            "run-1",
            "plan-1",
            "data_gear",
            1,
            tmp_path / "run",
            "text",
            lock(step("train")),
            RunLimits(3600.0, 99.0, 60.0),
            {"data_gear": {"best_model": {"sha256": "a"}}},
        )
    )
    yield opened
    opened.close()


def test_a_run_comes_back_as_it_was_saved(store, tmp_path):
    run = store.run("run-1")
    assert (run.state, run.part, run.version, run.folder) == (RunState.READY, "main", 1, tmp_path / "run")
    assert run.limits == RunLimits(3600.0, 99.0, 60.0)
    assert run.handed == {"data_gear": {"best_model": {"sha256": "a"}}}
    changed = store.update_run(
        "run-1", state=RunState.ENDED, reason="budget", delivered={"model": None}, limits=RunLimits()
    )
    assert (changed.state, changed.reason, changed.delivered) == (RunState.ENDED, "budget", {"model": None})
    assert changed.limits == RunLimits()
    with pytest.raises(NotFoundError):
        store.run("run-9")


def test_a_try_comes_back_as_it_was_saved(store):
    record = TryRecord(
        KEY,
        "main",
        StepState.FAILED,
        "w1",
        (1, 3),
        "f",
        "same_plan",
        {"step": "x"},
        {"inputs": {}},
        None,
        {"cause": "killed", "message": "m", "details": {}},
        None,
        10.0,
        20.0,
        True,
        1.0,
        2.0,
    )
    store.save_try(record)
    assert store.tries("run-1") == [record] and store.last_try("run-1", "rounds.train", 2) == record


def test_the_time_of_a_program_never_goes_back(store):
    store.save_try(TryRecord(KEY, "main", StepState.RUNNING))
    store.use_time(KEY, 100.0, 200.0)
    store.use_time(KEY, 90.0, 180.0)  # a worker that restarted counts from its last note
    store.save_try(TryRecord(KEY, "main", StepState.SUCCEEDED, program_seconds=95.0, gpu_seconds=190.0))
    saved = store.last_try("run-1", "rounds.train", 2)
    assert (saved.program_seconds, saved.gpu_seconds, store.gpu_seconds("plan-1")) == (100.0, 200.0, 200.0)


def test_a_round_comes_back_as_it_was_saved(store):
    record = RoundRecord(
        1, DONE, {"best": None}, {"score/0": 2}, {"reason": "no_gain", "step": "score"}, 1.0, 2.0
    )
    store.save_round("run-1", record)
    assert store.rounds("run-1") == [record]


def test_only_one_of_many_gets_a_gpu(store):
    won, barrier = [], threading.Barrier(8)

    def book(number):
        barrier.wait()
        if store.book(StepKey("run-1", f"s{number}", 0, 1), "w1", [0, 1]):
            won.append(number)

    threads = [threading.Thread(target=book, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(won) == 1 and sorted(store.booked()["w1"]) == [0, 1]


def test_a_booking_takes_all_its_gpus_or_none(store):
    assert store.book(KEY, "w1", [1])
    assert not store.book(StepKey("run-1", "other", 0, 1), "w1", [0, 1])
    assert list(store.booked()["w1"]) == [1]


def test_two_processes_cannot_drive_one_run(store):
    other = WorkflowStore(store.path)
    with store.driving("run-1"), pytest.raises(RunBusy), other.driving("run-1"):
        pass
    with other.driving("run-1"):
        pass
    other.close()


def test_events_keep_their_order_and_data(store):
    store.add_event("run-1", "a", step="s", round=1, reason="x")
    second = store.add_event("run-1", "b")
    assert [event["kind"] for event in store.events("run-1")] == ["a", "b"]
    assert store.events("run-1")[0]["reason"] == "x"
    assert store.events("run-1", after=second) == []


def test_a_database_of_an_older_khai_keeps_its_content(store):
    """Version 1 did not know yet which plan a plan goes on from."""
    store.add_event("run-1", "kept")
    path, columns = store.path, ("plans", "proposals")
    store.close()
    with sqlite3.connect(path) as raw:
        for table in columns:
            raw.execute(f"ALTER TABLE {table} DROP COLUMN continues")
        raw.execute("PRAGMA user_version = 1")
    for _ in range(2):  # the second time there is nothing to do
        opened = WorkflowStore(path)
        assert opened.run("run-1").plan_id == "plan-1"
        assert [event["kind"] for event in opened.events("run-1")] == ["kept"]
        with opened.reading() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
            for table in columns:
                assert db.execute(f"SELECT continues FROM {table}").fetchall() == []
        opened.close()


def test_a_database_that_was_brought_up_to_date_has_the_tables_of_a_new_one(tmp_path):
    def columns(path):
        opened = WorkflowStore(path)
        with opened.reading() as db:
            names = [row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            found = {
                name: {row["name"]: row["type"] for row in db.execute(f"PRAGMA table_info({name})")}
                for name in names
            }
        opened.close()
        return found

    new = columns(tmp_path / "new.sqlite")
    with sqlite3.connect(tmp_path / "old.sqlite") as raw:
        for statement in STATEMENTS:
            raw.execute(statement.replace(" continues TEXT,", ""))
        raw.execute("PRAGMA user_version = 1")
    assert columns(tmp_path / "old.sqlite") == new


def test_a_database_of_a_newer_khai_is_refused(store):
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(SchemaVersionError):
        WorkflowStore(store.path)


def test_a_write_that_fails_changes_nothing(store):
    with pytest.raises(ValueError):
        store.save_try(TryRecord(KEY, "main", StepState.SUCCEEDED, outputs={"loss": float("nan")}))
    assert store.tries("run-1") == []
