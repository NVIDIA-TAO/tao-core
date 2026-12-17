# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real SQLite job intent, identity, recovery and bounded log evidence."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import project_key
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobAdmission,
    JobAdmissionState,
    JobKey,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import (
    ConflictError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.integrations.compute.backends.registered import RegisteredCompute, journal_job_records
from khai.integrations.compute.journal import JobJournal, SubmissionState
from khai.integrations.compute.projects import project_identity


def test_host_reservation_and_attempt_evidence_survive_reopen(journal, spec):
    handle = journal.reserve_submission(spec).handle
    assert journal.load(handle).submission_state is SubmissionState.RESERVED
    journal.begin_submission(handle, "attempt-one")
    restored = JobJournal(journal.path)
    assert restored.load(handle).submission_state is SubmissionState.ATTEMPTED
    assert restored.load(handle).submission_attempt == "attempt-one"
    with pytest.raises(ConflictError):
        restored.begin_submission(handle, "attempt-two")
    restored.uncertain_submission(handle, "attempt-one")
    assert restored.load(handle).submission_state is SubmissionState.UNKNOWN
    with pytest.raises(ConflictError):
        restored.begin_submission(handle, "attempt-three")
    restored.accept_submission(handle)
    assert restored.load(handle).submission_state is SubmissionState.ACCEPTED
    with pytest.raises(ConflictError):
        restored.change(handle, lambda old: replace(old, submission_state=SubmissionState.UNKNOWN))


def test_rejection_requires_proof_and_matching_attempt(journal, spec):
    handle = journal.reserve_submission(spec).handle
    journal.begin_submission(handle, "attempt")
    unmarked = ConflictError("job_busy", "Worker is busy").info
    rejected = ConflictError("job_busy", "Worker is busy", details={"job_admission": "rejected"}).info
    for error, attempt in ((unmarked, "attempt"), (rejected, "another-attempt")):
        with pytest.raises(ConflictError):
            journal.reject_submission(handle, error, attempt=attempt)
    assert journal.load(handle).submission_state is SubmissionState.ATTEMPTED
    journal.reject_submission(handle, rejected, attempt="attempt")
    restored = JobJournal(journal.path).load(handle)
    assert restored.submission_state is SubmissionState.REJECTED
    assert restored.snapshot.state is JobState.FAILED
    assert restored.snapshot.error == rejected
    with pytest.raises(ConflictError):
        journal.accept_submission(handle)


def test_retiring_a_reservation_cannot_erase_a_concurrent_attempt(journal, spec):
    handle = journal.reserve_submission(spec).handle
    journal.begin_submission(handle, "attempt")
    result = journal.reject_submission(handle, ConflictError("job_not_submitted", "Closed").info)
    assert result.submission_state is SubmissionState.ATTEMPTED
    assert not result.snapshot.state.terminal


def test_only_one_concurrent_controller_can_claim_delivery(journal, spec):
    handle = journal.reserve_submission(spec).handle

    def claim(attempt):
        try:
            journal.begin_submission(handle, attempt)
            return attempt
        except ConflictError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(claim, ("one", "two", "three", "four")))
    winners = [result for result in results if result is not None]
    assert winners == [journal.load(handle).submission_attempt]


def test_unspecified_evidence_cannot_be_reclassified_as_never_dispatched(journal, spec):
    handle = journal.reserve(spec).handle
    assert journal.reserve_submission(spec).submission_state is None
    with pytest.raises(ConflictError):
        journal.begin_submission(handle, "retry")
    prior = journal.load(handle)
    assert journal.reject_submission(handle, ConflictError("closed", "Closed").info) == prior


def test_record_without_host_admission_fields_remains_unspecified(journal, spec):
    entry = journal.reserve(spec)
    raw = json.loads(journal._encode(entry))
    del raw["submission_state"], raw["submission_attempt"]
    assert journal._decode(json.dumps(raw)) == entry


@pytest.mark.parametrize(
    "fields",
    [
        {"submission_state": "reserved"},
        {"submission_state": SubmissionState.ATTEMPTED},
        {"submission_attempt": "without-state"},
        {"submission_state": SubmissionState.REJECTED},
    ],
)
def test_contradictory_host_admission_evidence_is_rejected(journal, spec, fields):
    with pytest.raises(ValidationError):
        replace(journal.reserve(spec), **fields)


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submit",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",)),
    )


@pytest.fixture
def journal(tmp_path):
    return JobJournal(tmp_path / "jobs.sqlite")


def test_reserve_is_durable_idempotent_and_does_not_start_execution(journal, spec):
    first = journal.reserve(spec)
    assert first.handle == job_handle(spec)
    assert first.spec == spec
    assert first.snapshot.state is JobState.SUBMITTED
    assert first.exec_id is None and not first.start_requested
    assert journal.reserve(spec) == first
    reopened = JobJournal(journal.path)
    assert reopened.load(first.handle) == first
    assert reopened.lookup(spec.key, spec.submission_key) == first.handle


def test_submission_conflicts_cannot_overwrite_accepted_request(journal, spec):
    first = journal.reserve(spec)
    with pytest.raises(ConflictError):
        journal.reserve(replace(spec, container=replace(spec.container, argv=("other",))))
    with pytest.raises(ConflictError):
        journal.reserve(replace(spec, submission_key="other-submission"))
    other_job = replace(
        spec, key=replace(spec.key, execution=replace(spec.key.execution, job_id="other"))
    )
    with pytest.raises(ConflictError) as error:
        journal.reserve(other_job)
    assert error.value.code == "submission_key_conflict"
    assert journal.load(first.handle) == first


def test_submission_identity_is_partitioned_by_scope_and_target(journal, spec):
    requests = (
        spec,
        replace(spec, key=replace(spec.key, target_id="other-target")),
        replace(spec, key=replace(spec.key, scope=replace(spec.key.scope, user_id="other"))),
        replace(spec, key=replace(spec.key, scope=replace(spec.key.scope, workspace_id="other"))),
    )
    for request in requests:
        assert journal.reserve(request).spec == request
    assert len(journal.entries()) == 4


def test_wrong_handle_and_lookup_identity_fail_without_mutation(journal, spec):
    entry = journal.reserve(spec)
    wrong = replace(entry.handle, request_digest="f" * 64)
    for operation in (journal.load, journal.request_cancel, journal.mark_logs_incomplete):
        with pytest.raises(ConflictError):
            operation(wrong)
    with pytest.raises(ConflictError):
        journal.lookup(spec.key, "different")
    with pytest.raises(NotFoundError):
        journal.load(replace(entry.handle, key=replace(spec.key, target_id="absent")))
    assert journal.lookup(replace(spec.key, target_id="absent"), spec.submission_key) is None
    assert journal.load(entry.handle) == entry


def test_cancel_tombstone_survives_later_submission_and_reopen(journal, spec):
    handle = job_handle(spec)
    cancelled = journal.request_cancel(handle)
    assert cancelled.spec is None and cancelled.cancel_intent
    accepted = journal.reserve(spec)
    assert accepted.spec == spec and accepted.cancel_intent
    assert accepted.snapshot.cancel_requested
    assert JobJournal(journal.path).load(handle) == accepted


def test_concurrent_reserve_and_cancel_never_lose_intent(journal, spec):
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                journal.reserve if index % 2 else journal.request_cancel,
                spec if index % 2 else job_handle(spec),
            )
            for index in range(24)
        ]
        for future in futures:
            future.result()
    entry = journal.load(job_handle(spec))
    assert entry.spec == spec and entry.cancel_intent
    assert len(journal.entries()) == 1


def test_terminal_evidence_and_completed_cancel_are_immutable(journal, spec):
    entry = journal.reserve(spec)
    terminal = replace(entry.snapshot, state=JobState.SUCCEEDED, exit_code=0, version=1)
    finished = journal.observe(terminal)
    assert journal.request_cancel(entry.handle) == finished
    assert journal.load(entry.handle) == finished
    with pytest.raises(ConflictError):
        journal.change(entry.handle, lambda old: replace(old, cancel_intent=True))
    assert journal.observe(replace(entry.snapshot, version=20)) == finished
    cancelled = replace(terminal, state=JobState.CANCELLED, cancel_requested=True, version=21)
    with pytest.raises(ConflictError):
        journal.observe(cancelled)


def test_out_of_order_observation_does_not_rewind_and_equal_version_conflicts(journal, spec):
    entry = journal.reserve(spec)
    newer = replace(entry.snapshot, state=JobState.RUNNING, version=2, container_id="container")
    assert journal.observe(newer).snapshot == newer
    assert journal.observe(replace(entry.snapshot, version=1)).snapshot == newer
    with pytest.raises(ConflictError):
        journal.observe(replace(newer, state=JobState.UNKNOWN))
    assert journal.load(entry.handle).snapshot == newer


def test_atomic_changes_preserve_request_execution_and_start_evidence(journal, spec):
    entry = journal.reserve(spec)
    running = journal.change(
        entry.handle,
        lambda old: replace(
            old,
            exec_id="exec",
            start_requested=True,
            start_acknowledged=True,
            snapshot=replace(old.snapshot, state=JobState.RUNNING, version=1),
        ),
    )
    changes = (
        {"spec": None},
        {"exec_id": "different"},
        {"start_acknowledged": False},
        {"start_requested": False, "start_acknowledged": False},
        {"snapshot": replace(running.snapshot, version=0)},
    )
    for fields in changes:
        with pytest.raises(ConflictError):
            journal.change(entry.handle, lambda old: replace(old, **fields))
    assert journal.load(entry.handle) == running
    with pytest.raises(ValidationError):
        journal.change(entry.handle, lambda _: None)
    assert journal.load(entry.handle) == running


def test_failed_transaction_does_not_publish_partial_update(journal, spec):
    entry = journal.reserve(spec)

    def fail(old):
        raise RuntimeError("test interruption")

    with pytest.raises(RuntimeError):
        journal.change(entry.handle, fail)
    assert journal.load(entry.handle) == entry


def test_entry_cannot_contain_mismatched_records_or_impossible_start_evidence(journal, spec):
    entry = journal.reserve(spec)
    for fields in (
        {"cancel_intent": 1},
        {"start_requested": True},
        {"start_acknowledged": True},
        {"exec_id": ""},
        {"exec_id": "bad\x00id"},
        {"spec": replace(spec, submission_key="different")},
        {"snapshot": replace(entry.snapshot, handle=replace(entry.handle, request_digest="f" * 64))},
    ):
        with pytest.raises(ValidationError):
            replace(entry, **fields)


def test_logs_bound_tail_retention_and_utf8_bytes(tmp_path, spec):
    journal = JobJournal(tmp_path / "logs.sqlite", log_limit_bytes=12)
    handle = journal.reserve(spec).handle
    journal.append_logs(handle, b"first\nsecond\n")
    output = journal.logs(handle, tail=1, max_bytes=100)
    assert output.text == "second\n" and output.truncated
    assert journal.logs(handle, tail=0, max_bytes=100).text == ""
    journal.append_logs(handle, "漢字🙂\n".encode())
    for limit in range(1, 13):
        output = journal.logs(handle, tail=10, max_bytes=limit)
        assert len(output.text.encode("utf-8")) <= limit
        assert output.truncated
    journal.mark_logs_incomplete(handle)
    assert JobJournal(journal.path).logs(handle, tail=10, max_bytes=100).incomplete


def test_retention_does_not_decode_unbounded_data_or_lose_truncation(tmp_path, spec):
    journal = JobJournal(tmp_path / "logs.sqlite", log_limit_bytes=8)
    handle = journal.reserve(spec).handle
    journal.append_logs(handle, b"x" * 100000 + b"ending\n")
    result = journal.logs(handle, tail=10, max_bytes=100)
    assert result.text.endswith("ending\n") and result.truncated
    with sqlite3.connect(journal.path) as db:
        assert db.execute("SELECT length(logs) FROM compute_jobs").fetchone()[0] == 8


@pytest.mark.parametrize(
    "tail,max_bytes", [(-1, 1), (10001, 1), (True, 1), (1, 0), (1, 262145), (1, True)]
)
def test_invalid_log_limits_fail_before_query(journal, spec, tail, max_bytes):
    with pytest.raises(ValidationError):
        journal.logs(job_handle(spec), tail=tail, max_bytes=max_bytes)


def test_logs_checks_identity_before_append_or_read(journal, spec):
    handle = journal.reserve(spec).handle
    wrong = replace(handle, request_digest="f" * 64)
    with pytest.raises(ConflictError):
        journal.append_logs(wrong, b"unexpected")
    with pytest.raises(ConflictError):
        journal.logs(wrong, tail=10, max_bytes=100)
    with pytest.raises(ValidationError):
        journal.append_logs(handle, "not bytes")
    assert journal.logs(handle, tail=10, max_bytes=100).text == ""


@pytest.mark.parametrize("path", [None, "", ":memory:"])
def test_persistent_journal_path_is_explicit(path):
    with pytest.raises(ValidationError):
        JobJournal(path)


def test_unknown_database_and_record_schema_versions_fail_explicitly(journal, spec):
    handle = journal.reserve(spec).handle
    with sqlite3.connect(journal.path) as db:
        raw = json.loads(db.execute("SELECT record FROM compute_jobs").fetchone()[0])
        raw["schema_version"] = 2
        db.execute("UPDATE compute_jobs SET record=?", (json.dumps(raw),))
    with pytest.raises(SchemaVersionError):
        journal.load(handle)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_metadata SET version=4")
    with pytest.raises(SchemaVersionError):
        JobJournal(journal.path)


def test_corrupt_persisted_evidence_and_sqlite_errors_are_sanitized(journal, spec):
    handle = journal.reserve(spec).handle
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_jobs SET record=?", ("confidential-invalid-json",))
    with pytest.raises(ProviderError) as failure:
        journal.load(handle)
    assert failure.value.code == "invalid_job_record"
    assert "confidential" not in str(failure.value)
    with sqlite3.connect(journal.path) as db:
        db.execute("DROP TABLE compute_jobs")
    with pytest.raises(ProviderError) as failure:
        journal.load(handle)
    assert str(journal.path) not in str(failure.value)
    with pytest.raises(SchemaVersionError):
        JobJournal(journal.path)


def test_connections_close_after_each_operation(journal, spec, tmp_path):
    handle = journal.reserve(spec).handle
    moved = tmp_path / "moved.sqlite"
    journal.path.rename(moved)
    assert JobJournal(moved).load(handle).handle == handle


def test_lookup_and_recovery_reject_records_under_the_wrong_index(journal, spec):
    entry = journal.reserve(spec)
    other = replace(spec, key=replace(spec.key, target_id="other-target"))
    other_entry = journal.reserve(other)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_jobs SET record=?", (journal._encode(other_entry),))
    with pytest.raises(ConflictError):
        journal.lookup(entry.handle.key, entry.handle.submission_key)
    with pytest.raises(ConflictError):
        journal.entries()


def test_corrupted_log_storage_cannot_escape_as_a_raw_type_error(journal, spec):
    handle = journal.reserve(spec).handle
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_jobs SET logs='invalid-text-column'")
    with pytest.raises(ProviderError):
        journal.logs(handle, tail=1, max_bytes=100)
    with pytest.raises(ProviderError):
        journal.append_logs(handle, b"new output")


def test_worker_rejection_is_atomic_durable_and_cannot_later_accept(journal, spec):
    error = ConflictError("project_busy", "Project busy").info
    handle = job_handle(spec)
    assert journal.worker_admission(handle) is None
    receipt = journal.reject_worker_submission(spec, error)
    assert receipt == JobAdmission(handle=handle, state=JobAdmissionState.REJECTED, error=error)
    reopened = JobJournal(journal.path)
    assert reopened.worker_admission(handle) == receipt
    assert reopened.reserve(spec).submission_state is SubmissionState.REJECTED
    assert (
        reopened.reject_worker_submission(spec, ProviderError("changed", "Later error").info) == receipt
    )
    assert reopened.load(handle).snapshot.state is JobState.FAILED
    assert reopened.load(handle).exec_id is None
    with pytest.raises(ConflictError):
        reopened.accept_submission(handle)
    with pytest.raises(ConflictError):
        reopened.reject_worker_submission(
            replace(spec, container=replace(spec.container, argv=("different",))), error
        )
    with pytest.raises(ConflictError):
        reopened.worker_admission(replace(handle, request_digest="b" * 64))


def test_worker_acceptance_wins_over_later_rejection(journal, spec):
    accepted = journal.reserve(spec)
    receipt = journal.reject_worker_submission(spec, ConflictError("busy", "Busy").info)
    assert receipt == JobAdmission(handle=accepted.handle, state=JobAdmissionState.ACCEPTED)
    assert journal.load(accepted.handle) == accepted
    assert JobJournal(journal.path).worker_admission(accepted.handle) == receipt


def test_worker_accept_reject_race_has_one_immutable_classification(journal, spec):
    other = JobJournal(journal.path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        accepted = pool.submit(journal.reserve, spec)
        rejected = pool.submit(other.reject_worker_submission, spec, ConflictError("busy", "Busy").info)
        entry, receipt = accepted.result(), rejected.result()
    assert journal.worker_admission(job_handle(spec)) == receipt
    assert (entry.submission_state is SubmissionState.REJECTED) == (
        receipt.state is JobAdmissionState.REJECTED
    )
    assert len(journal.entries()) == 1


def test_worker_rejection_preserves_submission_key_uniqueness(journal, spec):
    error = ConflictError("busy", "Busy").info
    journal.reject_worker_submission(spec, error)
    other = replace(spec, key=replace(spec.key, execution=replace(spec.key.execution, job_id="other")))
    with pytest.raises(ConflictError) as caught:
        journal.reject_worker_submission(other, error)
    assert caught.value.code == "submission_key_conflict"
    assert journal.worker_admission(job_handle(other)) is None


@pytest.mark.parametrize("uncertain", [False, True])
def test_not_sent_proof_resets_only_the_matching_pending_attempt(journal, spec, uncertain):
    handle = journal.reserve_submission(spec).handle
    journal.begin_submission(handle, "attempt-one")
    if uncertain:
        journal.uncertain_submission(handle, "attempt-one")
    before = journal.load(handle)
    with pytest.raises(ConflictError):
        journal.reset_not_sent(handle, "another-attempt")
    assert journal.load(handle) == before
    restored = JobJournal(journal.path)
    reset = restored.reset_not_sent(handle, "attempt-one")
    assert reset.submission_state is SubmissionState.RESERVED
    assert reset.submission_attempt is None
    restored.begin_submission(handle, "attempt-two")
    with pytest.raises(ConflictError):
        journal.reset_not_sent(handle, "attempt-one")
    restored.accept_submission(handle)
    with pytest.raises(ConflictError):
        journal.reset_not_sent(handle, "attempt-two")
    assert restored.load(handle).submission_state is SubmissionState.ACCEPTED


def test_rejection_receipt_recovers_lost_reply_without_an_rpc_attempt_marker(journal, spec):
    handle = journal.reserve_submission(spec).handle
    journal.begin_submission(handle, "lost-rpc")
    journal.uncertain_submission(handle, "lost-rpc")
    error = ConflictError("project_busy", "Busy").info
    receipt = JobAdmission(handle=handle, state=JobAdmissionState.REJECTED, error=error)
    observed = journal.observe_admission(receipt)
    assert observed.submission_state is SubmissionState.REJECTED
    assert observed.snapshot.error == error
    assert JobJournal(journal.path).observe_admission(receipt) == observed
    for contradictory in (
        JobAdmission(handle=handle, state=JobAdmissionState.ACCEPTED),
        replace(receipt, error=ProviderError("different", "Different evidence").info),
    ):
        with pytest.raises(ConflictError):
            journal.observe_admission(contradictory)
    with pytest.raises(ConflictError):
        journal.reset_not_sent(handle, "lost-rpc")


def test_worker_rejection_cannot_overwrite_terminal_stop_evidence(journal, spec):
    handle = job_handle(spec)
    stopped = journal.request_cancel(handle)
    terminal = journal.observe(replace(stopped.snapshot, state=JobState.CANCELLED, version=1))
    with pytest.raises(ConflictError):
        journal.reject_worker_submission(spec, ConflictError("busy", "Busy").info)
    assert journal.load(handle) == terminal


def test_not_sent_reset_and_stop_retirement_commit_together(journal, spec, monkeypatch):
    handle = journal.reserve_submission(spec).handle
    attempted = journal.begin_submission(handle, "attempt")
    error = ConflictError("job_not_submitted", "Project stop requested before Job dispatch").info
    original = journal._encode

    def fail_commit(entry):
        assert entry.submission_state is SubmissionState.REJECTED
        raise ProviderError("persist_failed", "Storage failure before commit")

    monkeypatch.setattr(journal, "_encode", fail_commit)
    with pytest.raises(ProviderError):
        journal.reset_not_sent(handle, "attempt", retire_error=error)
    assert JobJournal(journal.path).load(handle) == attempted
    monkeypatch.setattr(journal, "_encode", original)
    retired = journal.reset_not_sent(handle, "attempt", retire_error=error)
    assert retired.submission_state is SubmissionState.REJECTED
    assert retired.submission_attempt is None
    assert retired.snapshot.error == error
    assert JobJournal(journal.path).load(handle) == retired


def test_a_diagnosis_reads_a_plans_jobs_from_the_journal_file_alone(journal, spec, tmp_path):
    async def never_connects():
        raise AssertionError("a diagnosis connects no controller")

    entry = journal.reserve(spec)
    error = ProviderError("operation_failed", "khai-op exited with 137").info
    journal.observe(replace(entry.snapshot, state=JobState.FAILED, exit_code=137, error=error, version=1))
    other = replace(spec.key.execution, plan_id="other", job_id="job-2")
    journal.reserve(replace(spec, key=replace(spec.key, execution=other), submission_key="submit-2"))

    (record,) = journal_job_records(tmp_path, "plan")  # the journal's folder: jobs.sqlite in it

    assert (record["job_id"], record["project_id"], record["run_id"]) == ("job", "project", "run")
    assert (record["state"], record["exit_code"]) == ("failed", 137)
    assert record["error"]["code"] == "operation_failed"
    assert journal_job_records(tmp_path, "unknown") == []
    assert journal_job_records(tmp_path / "missing", "plan") == []
    assert RegisteredCompute(never_connects, journals=tmp_path).job_records("plan") == [record]
    assert RegisteredCompute(never_connects).job_records("plan") == []


def _job(spec, *, project_id="project", job_id="job-2", submission="submit-2"):
    execution = replace(spec.key.execution, project_id=project_id, job_id=job_id)
    return replace(spec, key=replace(spec.key, execution=execution), submission_key=submission)


def _rows(journal):
    with sqlite3.connect(journal.path) as db:
        return db.execute("SELECT job_key,submission,record FROM compute_jobs ORDER BY rowid").fetchall()


def _digest_keyed(rows):
    """``rows`` of a current journal keyed as version 1 and 2 journals key them: by the digest of the
    JobKey each ``job_key`` holds."""
    return [(hashlib.sha256(key.encode()).hexdigest(), submission, raw) for key, submission, raw in rows]


def _version_2_journal(path, rows):
    """A journal in the version 2 layout (rows keyed by their JobKey's digest) holding ``rows``."""
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE compute_metadata (version INTEGER NOT NULL)")
        db.execute("INSERT INTO compute_metadata(version) VALUES(2)")
        db.execute(
            "CREATE TABLE compute_jobs (job_key TEXT PRIMARY KEY, submission TEXT UNIQUE NOT NULL, "
            "record TEXT NOT NULL, logs BLOB NOT NULL DEFAULT X'', "
            "truncated INTEGER NOT NULL DEFAULT 0, incomplete INTEGER NOT NULL DEFAULT 0, project TEXT)"
        )
        db.execute("CREATE INDEX compute_jobs_project ON compute_jobs(project)")
        for key, submission, raw in rows:
            job = JobKey.from_dict(json.loads(raw)["handle"]["key"])
            db.execute(
                "INSERT INTO compute_jobs(job_key,submission,record,project) VALUES(?,?,?,?)",
                (key, submission, raw, project_identity(project_key(job))),
            )


def _version_1_journal(path, rows):
    """A journal in the version 1 layout (no ``project`` column) holding ``rows``."""
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE compute_metadata (version INTEGER NOT NULL)")
        db.execute("INSERT INTO compute_metadata(version) VALUES(1)")
        db.execute(
            "CREATE TABLE compute_jobs (job_key TEXT PRIMARY KEY, submission TEXT UNIQUE NOT NULL, "
            "record TEXT NOT NULL, logs BLOB NOT NULL DEFAULT X'', "
            "truncated INTEGER NOT NULL DEFAULT 0, incomplete INTEGER NOT NULL DEFAULT 0)"
        )
        db.executemany("INSERT INTO compute_jobs(job_key,submission,record) VALUES(?,?,?)", rows)


def test_a_projects_jobs_are_read_through_the_project_index_alone(journal, spec):
    first = journal.reserve(spec)
    other = journal.reserve(_job(spec, project_id="other", job_id="other", submission="submit-other"))
    refused = journal.reject_worker_submission(_job(spec), ConflictError("project_busy", "Busy").info)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_jobs SET record=? WHERE rowid=2", ("unreadable",))
    # Another Project's unreadable record is never decoded by a read of one Project's Jobs ...
    jobs = journal.project_entries(project_key(spec.key))
    assert [entry.handle for entry in jobs] == [first.handle, refused.handle]
    # ... while a read of the whole journal still finds it.
    with pytest.raises(ProviderError):
        journal.entries()
    with sqlite3.connect(journal.path) as db:
        columns = [row[0] for row in db.execute("SELECT project FROM compute_jobs ORDER BY rowid")]
    project = project_identity(project_key(spec.key))
    elsewhere = project_identity(project_key(other.handle.key))
    assert columns == [project, elsewhere, project]
    with pytest.raises(ValidationError):
        journal.project_entries(spec.key)


def test_forgetting_projects_deletes_only_their_jobs(journal, spec):
    assert journal.empty()
    first = journal.reserve(spec)
    second = journal.reserve(_job(spec))
    kept = journal.reserve(_job(spec, project_id="other", job_id="other", submission="submit-other"))
    assert not journal.empty()
    assert journal.forget_projects([project_key(spec.key)]) == 2
    assert journal.project_entries(project_key(spec.key)) == ()
    assert journal.entries() == (kept,)
    for handle in (first.handle, second.handle):
        with pytest.raises(NotFoundError):
            journal.load(handle)
    assert journal.forget_projects([project_key(kept.handle.key)]) == 1
    assert journal.empty()


def test_a_version_1_journal_is_migrated_in_place_when_opened(tmp_path, spec):
    source = JobJournal(tmp_path / "source.sqlite")
    first = source.reserve(spec)
    other = source.reserve(_job(spec, project_id="other", job_id="other", submission="submit-other"))
    second = source.reserve(_job(spec))
    path = tmp_path / "version-1.sqlite"
    _version_1_journal(path, _digest_keyed(_rows(source)))
    migrated = JobJournal(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT version FROM compute_metadata").fetchall() == [(3,)]
        assert db.execute("SELECT COUNT(*) FROM compute_jobs WHERE project IS NULL").fetchone() == (0,)
        indexes = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "compute_jobs_project" in indexes
    assert migrated.entries() == source.entries()
    jobs = migrated.project_entries(project_key(spec.key))
    assert [entry.handle for entry in jobs] == [first.handle, second.handle]
    assert [e.handle for e in migrated.project_entries(project_key(other.handle.key))] == [other.handle]
    assert JobJournal(path).entries() == source.entries()  # opening it again changes nothing


def test_a_version_1_journal_that_cannot_be_migrated_is_left_unchanged(tmp_path, spec):
    source = JobJournal(tmp_path / "source.sqlite")
    source.reserve(spec)
    path = tmp_path / "version-1.sqlite"
    _version_1_journal(path, [*_digest_keyed(_rows(source)), ("key", "submission", "unreadable")])
    with pytest.raises(ProviderError):
        JobJournal(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT version FROM compute_metadata").fetchall() == [(1,)]
        columns = {row[1] for row in db.execute("PRAGMA table_info(compute_jobs)")}
    assert "project" not in columns


def test_a_version_2_journal_is_keyed_by_job_in_place_when_opened(tmp_path, spec):
    source = JobJournal(tmp_path / "source.sqlite")
    first = source.reserve_submission(spec)
    source.begin_submission(first.handle, "attempt-one")
    other = source.reserve(_job(spec, project_id="other", job_id="other", submission="submit-other"))
    path = tmp_path / "version-2.sqlite"
    _version_2_journal(path, _digest_keyed(_rows(source)))
    with sqlite3.connect(path) as db:
        db.execute("UPDATE compute_jobs SET logs=? WHERE rowid=1", (b"line one\n",))
    migrated = JobJournal(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT version FROM compute_metadata").fetchall() == [(3,)]
    assert _rows(migrated) == _rows(source)
    assert migrated.entries() == source.entries()
    assert migrated.load(first.handle).submission_attempt == "attempt-one"
    assert migrated.lookup(spec.key, "submit") == first.handle
    assert migrated.logs(first.handle, tail=10, max_bytes=100).text == "line one\n"
    assert [e.handle for e in migrated.project_entries(project_key(other.handle.key))] == [other.handle]
    migrated.accept_submission(first.handle)
    assert JobJournal(path).load(first.handle).submission_state is SubmissionState.ACCEPTED


def test_a_version_2_journal_with_a_row_under_another_key_is_left_unchanged(tmp_path, spec):
    source = JobJournal(tmp_path / "source.sqlite")
    source.reserve(spec)
    source.reserve(_job(spec))
    rows = _digest_keyed(_rows(source))
    (_, submission, raw), second = rows
    path = tmp_path / "version-2.sqlite"
    _version_2_journal(path, [("f" * 64, submission, raw), second])
    with pytest.raises(ConflictError) as failure:
        JobJournal(path)
    assert failure.value.detail["job_id"] == "job"
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT version FROM compute_metadata").fetchall() == [(2,)]
        assert [row[0] for row in db.execute("SELECT job_key FROM compute_jobs ORDER BY rowid")] == [
            "f" * 64,
            second[0],
        ]


def _drop_sidecars(path):
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)


def test_a_file_that_is_not_a_journal_database_is_reported_corrupt(journal, spec):
    journal.reserve(spec)
    _drop_sidecars(journal.path)
    journal.path.write_bytes(b"\x00not-a-database\xff" * 512)
    with pytest.raises(ProviderError) as failure:
        JobJournal(journal.path)
    assert failure.value.code == "job_journal_corrupt"
    assert "corrupt" in failure.value.message
    assert not failure.value.info.retryable
    assert str(journal.path) not in str(failure.value)


def test_a_damaged_journal_page_is_reported_corrupt(journal, spec):
    for number in range(200):
        journal.reserve(_job(spec, job_id=f"job-{number}", submission=f"submit-{number}"))
    with sqlite3.connect(journal.path) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        page = db.execute("PRAGMA page_size").fetchone()[0]
    _drop_sidecars(journal.path)
    data = bytearray(journal.path.read_bytes())
    data[page : len(data)] = b"\xa5" * (len(data) - page)  # every page after the schema's
    journal.path.write_bytes(bytes(data))
    with pytest.raises(ProviderError) as failure:
        JobJournal(journal.path).entries()
    assert failure.value.code == "job_journal_corrupt"


def test_a_damaged_database_is_recognised_by_its_message_without_a_result_code(journal, monkeypatch):
    class Damaged(sqlite3.DatabaseError):
        sqlite_errorcode = None

    def damaged(*args, **kwargs):
        raise Damaged("database disk image is malformed")

    monkeypatch.setattr(sqlite3, "connect", damaged)
    with pytest.raises(ProviderError) as failure:
        journal.empty()
    assert failure.value.code == "job_journal_corrupt"

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite3, "connect", locked)
    with pytest.raises(ProviderError) as failure:
        journal.empty()
    assert failure.value.code == "job_journal_failed"


def test_damaged_records_name_their_job_but_not_their_contents(journal, spec):
    handle = journal.reserve(spec).handle
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_jobs SET submission=?, record=?, project=?", ("{secret",) * 3)
    with pytest.raises(ProviderError) as failure:
        JobJournal(journal.path).entries()
    assert failure.value.code == "invalid_job_record"
    assert "plan plan" in failure.value.message and "job job" in failure.value.message
    assert {"plan_id": "plan", "job_id": "job"}.items() <= failure.value.detail.items()
    with pytest.raises(ProviderError) as failure:
        journal.load(handle)
    assert "submission submit" in failure.value.message
    assert failure.value.detail["submission_key"] == "submit"
    for shown in (str(failure.value), json.dumps(dict(failure.value.detail))):
        assert "secret" not in shown and str(journal.path) not in shown


def test_a_record_under_another_jobs_indexes_names_that_job(journal, spec):
    journal.reserve(spec)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE compute_jobs SET submission=?", ("[]",))
    with pytest.raises(ConflictError) as failure:
        journal.entries()
    assert failure.value.code == "job_identity_conflict"
    assert "plan plan" in failure.value.message
    assert failure.value.detail["submission_key"] == "submit"
