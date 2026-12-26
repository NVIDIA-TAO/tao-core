# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real SQLite Project identity, startup intent and monotonic stop-gate persistence."""

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ConflictError, ProviderError, SchemaVersionError, ValidationError
from khai.integrations.compute.projects import ProjectJournal


@pytest.fixture
def spec():
    return ProjectSpec(
        key=ProjectKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="local",
            plan_id="plan",
            project_id="project",
        ),
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("provided-startup",)),
    )


@pytest.fixture
def journal(tmp_path):
    return ProjectJournal(tmp_path / "projects.sqlite")


def test_project_reserve_reopens_and_rejects_changed_profile(journal, spec):
    first = journal.reserve(spec)
    assert journal.reserve(spec) == first
    assert ProjectJournal(journal.path).load(first.handle) == first
    with pytest.raises(ConflictError):
        journal.reserve(replace(spec, container=replace(spec.container, argv=("different-startup",))))
    assert journal.load(first.handle) == first


def test_stop_before_prepare_is_a_durable_gate_and_can_escalate(journal, spec):
    handle = project_handle(spec)
    first = journal.request_stop(handle, "close")
    assert first.spec is None and first.stop_kind == "close"
    assert journal.reserve(spec) == first
    cancelled = journal.request_stop(handle, "cancel")
    assert cancelled.stop_kind == "cancel"
    assert journal.request_stop(handle, "close") == cancelled
    assert ProjectJournal(journal.path).load(handle) == cancelled


def test_concurrent_prepare_close_cancel_preserve_one_identity_and_cancel_gate(journal, spec):
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for index in range(18):
            if index % 3 == 0:
                futures.append(pool.submit(journal.reserve, spec))
            else:
                futures.append(
                    pool.submit(
                        journal.request_stop,
                        project_handle(spec),
                        "close" if index % 3 == 1 else "cancel",
                    )
                )
        for future in futures:
            future.result()
    assert len(journal.entries()) == 1
    assert journal.load(project_handle(spec)).stop_kind == "cancel"


def test_startup_attempt_and_container_identity_cannot_be_replaced(journal, spec):
    entry = journal.reserve(spec)
    started = journal.change(
        entry.handle,
        lambda old: replace(
            old,
            create_requested=True,
            start_requested=True,
            create_verified=True,
            snapshot=replace(
                old.snapshot, container_id="container", state=ProjectState.READY, version=1
            ),
        ),
    )
    for fields in (
        {"create_requested": False},
        {"start_requested": False},
        {"create_verified": False},
        {"snapshot": replace(started.snapshot, container_id="other")},
        {"snapshot": replace(started.snapshot, version=0)},
        {"spec": None},
    ):
        with pytest.raises((ConflictError, ValidationError)):
            journal.change(entry.handle, lambda old: replace(old, **fields))
    assert journal.load(entry.handle) == started


def test_change_can_escalate_close_to_cancel_but_cannot_clear_or_downgrade(journal, spec):
    entry = journal.reserve(spec)
    journal.request_stop(entry.handle, "close")
    cancelled = journal.change(entry.handle, lambda old: replace(old, stop_kind="cancel"))
    for kind in (None, "close"):
        with pytest.raises(ConflictError):
            journal.change(entry.handle, lambda old: replace(old, stop_kind=kind))
    assert journal.load(entry.handle) == cancelled


def test_terminal_project_cannot_reopen_or_change_evidence(journal, spec):
    entry = journal.reserve(spec)
    journal.request_stop(entry.handle, "close")
    terminal = journal.change(
        entry.handle,
        lambda old: replace(
            old,
            snapshot=replace(old.snapshot, state=ProjectState.CLOSED, version=1),
        ),
    )
    assert journal.reserve(spec) == terminal
    assert journal.request_stop(entry.handle, "cancel") == terminal
    with pytest.raises(ConflictError):
        journal.change(entry.handle, lambda old: replace(old, stop_kind="cancel"))


def test_scope_and_target_are_part_of_project_identity(journal, spec):
    for key in (
        spec.key,
        replace(spec.key, target_id="ssh"),
        replace(spec.key, scope=replace(spec.key.scope, user_id="other")),
        replace(spec.key, plan_id="other-plan"),
    ):
        assert journal.reserve(replace(spec, key=key)).handle.key == key
    assert len(journal.entries()) == 4


@pytest.mark.parametrize(
    "fields",
    [
        {"create_requested": 1},
        {"start_requested": True},
        {"create_verified": True},
        {"create_verified": 1},
        {"sandbox_requested": 1},
        {"stop_kind": "kill"},
    ],
)
def test_entry_flags_are_strict_and_start_requires_container_identity(journal, spec, fields):
    entry = journal.reserve(spec)
    with pytest.raises(ValidationError):
        replace(entry, **fields)


def test_invalid_updates_and_wrong_handle_are_rejected(journal, spec):
    entry = journal.reserve(spec)
    with pytest.raises(ValidationError):
        journal.change(entry.handle, lambda _: None)
    with pytest.raises(ConflictError):
        journal.load(replace(entry.handle, request_digest="f" * 64))
    with pytest.raises(ValidationError):
        journal.request_stop(entry.handle, "kill")
    assert journal.load(entry.handle) == entry


def test_corrupt_records_and_wrong_indexes_fail_safely(journal, spec):
    entry = journal.reserve(spec)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_projects SET record='private corrupt payload'")
    with pytest.raises(ProviderError) as error:
        journal.load(entry.handle)
    assert "private" not in str(error.value)
    with sqlite3.connect(journal.path) as db:
        db.execute(
            "UPDATE compute_projects SET record=?,identity='wrong-index'", (journal._encode(entry),)
        )
    with pytest.raises(ConflictError):
        journal.entries()


def test_unsupported_versions_and_missing_metadata_are_not_silently_recreated(journal, spec):
    handle = journal.reserve(spec).handle
    with sqlite3.connect(journal.path) as db:
        data = json.loads(db.execute("SELECT record FROM compute_projects").fetchone()[0])
        data["schema_version"] = 2
        db.execute("UPDATE compute_projects SET record=?", (json.dumps(data),))
    with pytest.raises(SchemaVersionError):
        journal.load(handle)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE project_metadata SET version=3")
    with pytest.raises(SchemaVersionError):
        ProjectJournal(journal.path)
    with sqlite3.connect(journal.path) as db:
        db.execute("DROP TABLE project_metadata")
    with pytest.raises(SchemaVersionError):
        ProjectJournal(journal.path)


@pytest.mark.parametrize("path", [None, "", ":memory:"])
def test_path_must_be_an_explicit_persistent_file(path):
    with pytest.raises(ValidationError):
        ProjectJournal(path)


def test_admission_guard_serializes_other_connections_with_stop(journal, spec):
    from threading import Event

    handle = journal.reserve(spec).handle
    entered, release = Event(), Event()
    order = []

    def admit():
        entered.set()
        assert release.wait(5)
        order.append("admitted")
        return "reserved"

    def stop():
        result = other.request_stop(handle, "cancel")
        order.append("stopped")
        return result

    other = ProjectJournal(journal.path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        admitting = pool.submit(journal.guard_job_admission, spec.key, admit)
        try:
            assert entered.wait(5)
            # A separate connection cannot obtain a writer lease while the
            # synchronous admission callback holds the Project gate.
            with sqlite3.connect(journal.path, timeout=0) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("BEGIN IMMEDIATE")
            stopping = pool.submit(stop)
        finally:
            release.set()
        assert admitting.result() == "reserved"
        assert stopping.result().stop_kind == "cancel"
    assert order == ["admitted", "stopped"]


def test_admission_guard_blocks_stopped_or_terminal_projects_and_allows_cleanup(journal, spec):
    handle = journal.reserve(spec).handle
    journal.request_stop(handle, "close")

    def forbidden():
        raise AssertionError("Stopped Project must not admit Jobs")

    with pytest.raises(ConflictError) as failure:
        journal.guard_job_admission(spec.key, forbidden)
    assert failure.value.code == "project_stopping"
    assert journal.guard_job_admission(spec.key, forbidden, stopped=lambda: "retired") == "retired"
    journal.change(
        handle, lambda old: replace(old, snapshot=replace(old.snapshot, state=ProjectState.CLOSED))
    )
    with pytest.raises(ConflictError):
        journal.guard_job_admission(spec.key, forbidden)


def test_private_container_exit_evidence_roundtrips_and_can_only_be_appended_once(journal, spec):
    from khai.integrations.compute.projects import ContainerExitEvidence

    handle = journal.reserve(spec).handle
    journal.change(
        handle, lambda old: replace(old, snapshot=replace(old.snapshot, state=ProjectState.CLOSED))
    )
    evidence = ContainerExitEvidence(
        exit_code=137,
        oom_killed=True,
        engine_error="private engine note",
        log_tail=b"private log\x00",
        logs_collected=True,
    )
    journal.change(handle, lambda old: replace(old, exit_evidence=evidence))
    assert ProjectJournal(journal.path).load(handle).exit_evidence == evidence
    assert "private" not in repr(journal.load(handle))
    with pytest.raises(ConflictError):
        journal.change(handle, lambda old: replace(old, exit_evidence=replace(evidence, exit_code=0)))
    with pytest.raises(ConflictError):
        journal.change(handle, lambda old: replace(old, exit_evidence=None))
    with pytest.raises(ValidationError):
        ContainerExitEvidence(log_tail=b"x" * 65537)


def test_that_a_sandbox_may_exist_is_kept_and_an_older_worker_can_read_every_other_project(journal, spec):
    handle = journal.reserve(spec).handle

    def saved():
        with sqlite3.connect(journal.path) as db:
            return json.loads(db.execute("SELECT record FROM compute_projects").fetchone()[0])

    assert journal.load(handle).sandbox_requested is False and "sandbox_requested" not in saved()
    journal.change(handle, lambda old: replace(old, sandbox_requested=True))
    assert ProjectJournal(journal.path).load(handle).sandbox_requested is True
    assert saved()["sandbox_requested"] is True
    with pytest.raises(ConflictError) as caught:
        journal.change(handle, lambda old: replace(old, sandbox_requested=False))
    assert caught.value.code == "project_attempt_immutable"


def _project(spec, *, plan_id="plan", project_id="project", target_id=None):
    key = replace(spec.key, plan_id=plan_id, project_id=project_id, target_id=target_id or spec.key.target_id)
    return replace(spec, key=key)


def _end(journal, entry, state=ProjectState.CLOSED):
    return journal.change(entry.handle, lambda old: replace(old, snapshot=replace(old.snapshot, state=state)))


def test_routine_reads_select_active_projects_and_one_plan(journal, spec):
    first = journal.reserve(spec)
    sibling = journal.reserve(_project(spec, project_id="sibling"))
    remote = journal.reserve(_project(spec, project_id="remote", target_id="remote"))
    elsewhere = journal.reserve(_project(spec, plan_id="other-plan"))
    sibling = _end(journal, sibling)
    assert journal.active_entries() == (first, remote, elsewhere)
    assert journal.plan_entries(spec.key.scope, "plan") == (first, sibling, remote)
    assert journal.plan_entries(spec.key.scope, "other-plan") == (elsewhere,)
    assert journal.plan_entries(AccessScope(user_id="other", workspace_id="workspace"), "plan") == ()
    with pytest.raises(ValidationError):
        journal.plan_entries(spec.key.scope, "")


def test_only_plans_whose_projects_all_ended_before_the_cutoff_are_forgotten(journal, spec):
    ended = _end(journal, journal.reserve(spec))
    cancelled = _end(journal, journal.reserve(_project(spec, project_id="sibling")), ProjectState.CANCELLED)
    running = journal.reserve(_project(spec, plan_id="running-plan"))
    _end(journal, journal.reserve(_project(spec, plan_id="running-plan", project_id="done")))
    later, earlier = time.time() + 3600, time.time() - 3600
    assert journal.finished_plans(later) == ((ended, cancelled),)
    assert journal.finished_plans(earlier) == ()
    assert journal.forget_plan(spec.key.scope, "plan", earlier) == 0  # ended after the cutoff
    assert journal.forget_plan(spec.key.scope, "running-plan", later) == 0  # one Project still runs
    assert journal.forget_plan(spec.key.scope, "plan", later) == 2
    assert journal.plan_entries(spec.key.scope, "plan") == ()
    assert journal.active_entries() == (running,)
    assert not journal.empty()
    with pytest.raises(ValidationError):
        journal.finished_plans(float("nan"))


def test_a_version_1_project_journal_is_migrated_in_place_when_opened(tmp_path, spec):
    source = ProjectJournal(tmp_path / "source.sqlite")
    active = source.reserve(spec)
    ended = _end(source, source.reserve(_project(spec, project_id="ended")))
    with sqlite3.connect(source.path) as db:
        rows = db.execute("SELECT identity,record FROM compute_projects ORDER BY rowid").fetchall()
    path = tmp_path / "version-1.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE project_metadata (version INTEGER NOT NULL)")
        db.execute("INSERT INTO project_metadata(version) VALUES(1)")
        db.execute("CREATE TABLE compute_projects (identity TEXT PRIMARY KEY, record TEXT NOT NULL)")
        db.executemany("INSERT INTO compute_projects VALUES(?,?)", rows)
    migrated = ProjectJournal(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT version FROM project_metadata").fetchall() == [(2,)]
        flags = db.execute(
            "SELECT terminal, finished_at IS NOT NULL FROM compute_projects ORDER BY rowid"
        ).fetchall()
    assert flags == [(0, 0), (1, 1)]
    assert migrated.entries() == (active, ended)
    assert migrated.active_entries() == (active,)
    assert migrated.finished_plans(time.time() + 3600) == ()  # its plan still has an active Project
