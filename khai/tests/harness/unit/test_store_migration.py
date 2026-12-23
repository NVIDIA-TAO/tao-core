# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop store written at a released schema opens with the present code and migrates.

Migrations for stores older than the v0.1 release (schema 12) are gone with the states they
served: such a store is refused ``store_too_old`` (``test_store.py``).
"""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from khai.core.errors import KhaiError
from khai.harness.cv.loop.records import Stage, StageStatus
from khai.harness.cv.loop.store import SCHEMA_VERSION, LoopStore, StoredStudy


def _raw(root: Path, query: str) -> list[tuple]:
    connection = sqlite3.connect(root / "loop.sqlite")
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


SCHEMA_13 = """
PRAGMA user_version = 13;
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, status TEXT NOT NULL, spec TEXT NOT NULL, reason TEXT,
    revision INTEGER NOT NULL, created_at REAL NOT NULL, owner TEXT NOT NULL, parent_plan_id TEXT,
    started_at REAL, executor_id TEXT, lease_until REAL, submitted_reported_at REAL,
    ended_reported_at REAL, auto_resume_at REAL, auto_resumes INTEGER NOT NULL DEFAULT 0);
CREATE TABLE attempts (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), number INTEGER NOT NULL, revision INTEGER NOT NULL,
    reason TEXT NOT NULL, PRIMARY KEY (plan_id, number));
CREATE TABLE stages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, attempt INTEGER NOT NULL,
    gear TEXT NOT NULL, status TEXT NOT NULL, outcome TEXT, judgment TEXT, ended_at REAL,
    progress_reported_at REAL, decision_overdue_reported_at REAL, workflow TEXT NOT NULL,
    UNIQUE (plan_id, attempt, gear),
    FOREIGN KEY (plan_id, attempt) REFERENCES attempts(plan_id, number));
CREATE TABLE steps (
    plan_id TEXT NOT NULL, attempt INTEGER NOT NULL, gear TEXT NOT NULL, idx INTEGER NOT NULL,
    name TEXT NOT NULL, status TEXT NOT NULL, job TEXT, result TEXT, error TEXT,
    gpu_seconds REAL NOT NULL DEFAULT 0, error_code TEXT, error_details TEXT, job_id TEXT NOT NULL,
    PRIMARY KEY (plan_id, attempt, gear, idx),
    FOREIGN KEY (plan_id, attempt, gear) REFERENCES stages(plan_id, attempt, gear));
CREATE TABLE plan_commands (
    command_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id), kind TEXT NOT NULL,
    text TEXT NOT NULL, created_at REAL NOT NULL, handled_at REAL, report TEXT, reported_at REAL);
CREATE INDEX plan_commands_plan ON plan_commands(plan_id);
INSERT INTO plans (plan_id, status, spec, reason, revision, created_at, owner, auto_resumes)
    VALUES ('p1', 'running', '{}', 'r', 1, 1.0, 'owner', 0);
INSERT INTO attempts (plan_id, number, revision, reason)
    VALUES ('p1', 1, 1, 'first'), ('p1', 2, 2, 'second');
INSERT INTO stages (plan_id, attempt, gear, status, workflow)
    VALUES ('p1', 1, 'data_gear', 'succeeded', 'deft_mining'),
           ('p1', 1, 'model_gear', 'succeeded', 'compress'),
           ('p1', 2, 'data_gear', 'running', 'deft_mining');
INSERT INTO steps (plan_id, attempt, gear, idx, name, status, gpu_seconds, job_id)
    VALUES ('p1', 1, 'data_gear', 0, 's1', 'succeeded', 10.0, 'p1.1.data_gear.s1'),
           ('p1', 1, 'data_gear', 1, 's2', 'succeeded', 20.0, 'p1.1.data_gear.s2'),
           ('p1', 1, 'model_gear', 0, 's1', 'succeeded', 30.0, 'p1.1.model_gear.s1'),
           ('p1', 2, 'data_gear', 0, 's1', 'submitted', 0.0, 'p1.2.data_gear.s1');
"""


def test_a_schema_13_store_keys_its_stages_by_position(tmp_path):
    """Schema 13's ``stages`` were unique per gear of an attempt — the DEFT
    "a gear runs once in an attempt" rule in storage, which the optimize policy alone keeps:
    migration keys a stage by its position in the attempt and re-keys its steps under it."""
    connection = sqlite3.connect(tmp_path / "loop.sqlite")
    connection.executescript(SCHEMA_13)
    connection.close()

    store = LoopStore(tmp_path / "loop.sqlite")

    assert _raw(tmp_path, "PRAGMA user_version") == [(SCHEMA_VERSION,)] == [(21,)]
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'follow_ups'")
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'drafts'")
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'studies'")
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'study_evaluations'")
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'study_replays'")
    stages = store.stages("p1")
    assert [(stage.attempt, stage.position, stage.gear) for stage in stages] == [
        (1, 1, "data_gear"),
        (1, 2, "model_gear"),
        (2, 1, "data_gear"),
    ]
    assert [step.job_id for step in store.steps(stages[0])] == [
        "p1.1.data_gear.s1",
        "p1.1.data_gear.s2",
    ]
    assert [step.job_id for step in store.steps(stages[2])] == ["p1.2.data_gear.s1"]
    # a gear may run again at a later position of the attempt; its jobs get the suffixed name
    repeat = Stage(
        plan_id="p1",
        attempt=2,
        gear="data_gear",
        workflow="deft_mining",
        status=StageStatus.RUNNING,
        position=2,
    )
    store.add_stage(repeat, ("s1",))
    assert [step.job_id for step in store.steps(repeat)] == ["p1.2.data_gear-2.s1"]
    store.close()


def test_the_migrated_store_serves_a_plans_study_history(tmp_path):
    """Schema 19's ``studies`` holds at most one active study per plan (its partial unique
    index), CASes every mutation on the read ``version``, orders a plan's studies oldest-first
    and keeps a superseded preview as history — never deletes it."""
    connection = sqlite3.connect(tmp_path / "loop.sqlite")
    connection.executescript(SCHEMA_13)
    connection.close()

    store = LoopStore(tmp_path / "loop.sqlite")
    first = StoredStudy("s1", "p1", "owner", "proposed", 1, {"schema": "khai.experiment.v1"}, 1.0, 1.0)
    store.put_study(first)
    store.supersede_proposed_studies("p1")  # a new proposal supersedes the pending preview
    second = StoredStudy("s2", "p1", "owner", "deciding", 1, {"scope": {}}, 2.0, 2.0)
    store.put_study(second)  # the superseded preview freed the plan's active slot
    with pytest.raises(KhaiError) as refused:
        store.put_study(replace(second, study_id="s3"))
    assert refused.value.code == "study_active"  # a second active study never takes

    assert store.active_study("p1").study_id == "s2"
    # every mutation CASes the version its caller read: a stale claim cannot take the decision
    moved = replace(second, state="stopped", version=2, updated_at=3.0)
    assert not store.update_study(moved, expected_version=0)
    assert store.update_study(moved, expected_version=1)

    assert [study.study_id for study in store.studies("p1")] == ["s1", "s2"]
    assert [study.state for study in store.studies("p1")] == ["superseded", "stopped"]
    assert store.studies("p1")[0].payload == {"schema": "khai.experiment.v1"}  # history kept
    store.close()


def test_a_schema_19_store_migrates_keeping_its_studies(tmp_path):
    """v19 → v20 adds ``study_evaluations`` and keeps every study row the store already held."""
    store = LoopStore(tmp_path / "loop.sqlite")  # a fresh store at the present schema
    store._connection.execute(
        "INSERT INTO plans (plan_id, spec, status, reason, created_at, owner)"
        " VALUES ('p1', '{}', 'idle', 'r', 1.0, 'owner')"
    )
    store.put_study(
        StoredStudy("s1", "p1", "owner", "proposed", 1, {"schema": "khai.experiment.v1"}, 1.0, 1.0)
    )
    # the released v19 store: the studies table, no evaluation locks or replays yet
    # (``study_replays`` references ``study_evaluations``: it drops first)
    store._connection.execute("DROP TABLE study_replays")
    store._connection.execute("DROP TABLE study_evaluations")
    store._connection.execute("PRAGMA user_version = 19")
    store._connection.commit()
    store.close()

    store = LoopStore(tmp_path / "loop.sqlite")
    assert _raw(tmp_path, "PRAGMA user_version") == [(SCHEMA_VERSION,)] == [(21,)]
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'study_evaluations'")
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'study_replays'")
    assert [
        (study.study_id, study.state, study.payload)
        for study in store.studies("p1")
    ] == [("s1", "proposed", {"schema": "khai.experiment.v1"})]
    store.close()


def test_evaluation_locks_once_and_finishes_once(tmp_path):
    """``lock_evaluation`` claims one study per dataset key, one dataset per study and one
    claim per digest — every repeat is ``evaluation_locked``. ``finish_evaluation`` CASes the
    one unfinished lock of exactly its digest; ``evaluation`` reads the cached preview and
    result."""
    store = LoopStore(tmp_path / "loop.sqlite")
    store._connection.execute(
        "INSERT INTO plans (plan_id, spec, status, reason, created_at, owner)"
        " VALUES ('p1', '{}', 'idle', 'r', 1.0, 'owner'),"
        "        ('p2', '{}', 'idle', 'r', 1.0, 'owner')"
    )
    store.put_study(StoredStudy("s1", "p1", "owner", "running", 1, {}, 1.0, 1.0))
    store.put_study(StoredStudy("s2", "p2", "owner", "running", 1, {}, 1.0, 1.0))

    preview = {"samples": [{"key": "a"}, {"key": "b"}], "bound": 2}
    store.lock_evaluation("set-a", "s1", "digest-1", preview, 1.0)
    with pytest.raises(KhaiError) as raised:
        store.lock_evaluation("set-a", "s2", "digest-2", preview, 2.0)  # the dataset is taken
    assert raised.value.code == "evaluation_locked"
    with pytest.raises(KhaiError) as raised:
        store.lock_evaluation("set-b", "s1", "digest-3", preview, 2.0)  # the study is taken
    assert raised.value.code == "evaluation_locked"
    with pytest.raises(KhaiError) as raised:
        store.lock_evaluation("set-b", "s2", "digest-1", preview, 2.0)  # the digest is taken
    assert raised.value.code == "evaluation_locked"
    store.lock_evaluation("set-b", "s2", "digest-4", preview, 2.0)

    locked = store.evaluation("s1")
    assert (locked["preview"], locked["digest"], locked["locked_at"]) == (
        preview, "digest-1", 1.0
    )
    assert (locked["result"], locked["finished_at"]) == (None, None)
    assert store.evaluation("absent") is None

    result = {"scores": {"a": 0.5}, "met": True}
    with pytest.raises(KhaiError) as raised:
        store.finish_evaluation("s1", "digest-2", result, 3.0)  # another digest claims nothing
    assert raised.value.code == "evaluation_locked"
    store.finish_evaluation("s1", "digest-1", result, 3.0)
    with pytest.raises(KhaiError) as raised:
        store.finish_evaluation("s1", "digest-1", result, 4.0)  # the one finish is spent
    assert raised.value.code == "evaluation_locked"

    cached = store.evaluation("s1")
    assert (cached["result"], cached["finished_at"]) == (result, 3.0)
    assert store.evaluation("s2")["result"] is None  # its own lock stays unfinished
    store.close()


def test_a_schema_20_store_migrates_keeping_its_evaluation_locks(tmp_path):
    """v20 → v21 adds ``study_replays``; a lock the store already held stays claimed."""
    store = LoopStore(tmp_path / "loop.sqlite")  # a fresh store at the present schema
    store._connection.execute(
        "INSERT INTO plans (plan_id, spec, status, reason, created_at, owner)"
        " VALUES ('p1', '{}', 'idle', 'r', 1.0, 'owner')"
    )
    store.put_study(StoredStudy("s1", "p1", "owner", "running", 1, {}, 1.0, 1.0))
    store.lock_evaluation("set-a", "s1", "digest-1", {"samples": [{"key": "a"}]}, 1.0)
    # the released v20 store: evaluation locks, no replays yet
    store._connection.execute("DROP TABLE study_replays")
    store._connection.execute("PRAGMA user_version = 20")
    store._connection.commit()
    store.close()

    store = LoopStore(tmp_path / "loop.sqlite")
    assert _raw(tmp_path, "PRAGMA user_version") == [(SCHEMA_VERSION,)] == [(21,)]
    assert _raw(tmp_path, "SELECT name FROM sqlite_master WHERE name = 'study_replays'")
    assert store.evaluation("s1")["digest"] == "digest-1"  # the lock held across the upgrade
    store.close()


def test_a_replay_claims_and_records_once(tmp_path):
    """``claim_replay`` needs a real lock and claims it once; ``record_replay`` CASes the one
    pending replay of exactly its request — and the receipt reads back after the store
    reopens."""
    store = LoopStore(tmp_path / "loop.sqlite")
    store._connection.execute(
        "INSERT INTO plans (plan_id, spec, status, reason, created_at, owner)"
        " VALUES ('p1', '{}', 'idle', 'r', 1.0, 'owner')"
    )
    store.put_study(StoredStudy("s1", "p1", "owner", "running", 1, {}, 1.0, 1.0))
    store.lock_evaluation("set-a", "s1", "digest-1", {"samples": []}, 1.0)

    with pytest.raises(KhaiError) as raised:
        store.claim_replay("absent", "req-x", 2.0)  # no lock to replay
    assert raised.value.code == "replay_claimed"
    store.claim_replay("digest-1", "req-1", 2.0)
    with pytest.raises(KhaiError) as raised:
        store.claim_replay("digest-1", "req-2", 3.0)  # the lock's one replay is spent
    assert raised.value.code == "replay_claimed"

    pending = store.replay("digest-1")
    assert (pending["request_id"], pending["receipt"], pending["finished_at"]) == (
        "req-1", None, None
    )
    assert store.replay("absent") is None

    receipt = {"verdict": "met", "score": 0.5}
    with pytest.raises(KhaiError) as raised:
        store.record_replay("digest-1", "req-2", receipt, 4.0)  # another request's
    assert raised.value.code == "replay_claimed"
    store.record_replay("digest-1", "req-1", receipt, 4.0)
    with pytest.raises(KhaiError) as raised:
        store.record_replay("digest-1", "req-1", receipt, 5.0)  # the one record is spent
    assert raised.value.code == "replay_claimed"
    store.close()

    store = LoopStore(tmp_path / "loop.sqlite")  # reopened: the receipt roundtrips
    replay = store.replay("digest-1")
    assert (replay["request_id"], replay["receipt"], replay["finished_at"]) == (
        "req-1", receipt, 4.0
    )
    store.close()
