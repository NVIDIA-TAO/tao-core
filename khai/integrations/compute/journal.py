# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit local SQLite job journals; separate from conversation and artifact storage."""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.compute_projects import ProjectKey, project_key
from khai.core.contracts.jobs import (
    JobAdmission,
    JobAdmissionState,
    JobHandle,
    JobKey,
    JobLogs,
    JobSnapshot,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.errors import (
    ConflictError,
    ErrorInfo,
    KhaiError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)

# The table layout (``compute_metadata``). Version 2 added the indexed ``project`` column, so the
# Jobs of one Project are read without decoding the whole journal. Version 3 keys each row by its
# JobKey itself rather than by its digest, so a row whose record is damaged still names its Job.
# Version 1 and 2 journals are migrated when opened.
_SCHEMA_VERSION = 3
_RECORD_VERSION = 1  # the layout of each stored ``record``, unchanged by the table migrations
# SQLite's primary result codes for a damaged database file (SQLITE_CORRUPT) and for a file that is
# not a database (SQLITE_NOTADB), and their messages for Pythons without ``sqlite_errorcode``
_CORRUPT_CODES = (11, 26)
_CORRUPT_MESSAGES = ("database disk image is malformed", "file is not a database")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _key(key: JobKey) -> str:
    """The ``job_key`` column of a Job: its JobKey as canonical JSON."""
    return _json(key.to_dict())


def _digest_key(key: JobKey) -> str:
    """The ``job_key`` column of a Job in a version 1 or 2 journal: the digest of its JobKey."""
    return hashlib.sha256(_key(key).encode()).hexdigest()


def _stored_key(column: Any) -> JobKey | None:
    """The JobKey a ``job_key`` column names; None when it names none (a digest, or damaged)."""
    try:
        return JobKey.from_dict(json.loads(column))
    except (ValueError, TypeError, KeyError, KhaiError):
        return None


def _named(
    message: str, key: JobKey | None, submission_key: str | None = None
) -> tuple[str, dict[str, str]]:
    """``message`` naming the Job it is about by its plan, Job and submission ids (those known), and
    those ids as error details; nothing else of the Job's record."""
    details: dict[str, str] = {}
    if key is not None:
        execution = key.execution
        details = {
            name: value
            for name in ("plan_id", "project_id", "run_id", "job_id")
            if (value := getattr(execution, name)) is not None
        }
    if submission_key is not None:
        details["submission_key"] = submission_key
    names = [
        f"{label} {details[name]}"
        for label, name in (("plan", "plan_id"), ("job", "job_id"), ("submission", "submission_key"))
        if name in details
    ]
    return (f"{message} ({', '.join(names)})" if names else message), details


def _corrupt(error: sqlite3.Error) -> bool:
    """Whether ``error`` says the database file is damaged or is not a database."""
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int):
        return code & 0xFF in _CORRUPT_CODES
    text = str(error).lower()
    return isinstance(error, sqlite3.DatabaseError) and any(item in text for item in _CORRUPT_MESSAGES)


def _project_column(key: ProjectKey) -> str:
    """The ``project`` column of a Project's Jobs: the digest ``projects.project_identity`` gives
    (``projects`` imports this module, so it cannot be imported here)."""
    return hashlib.sha256(_json(key.to_dict()).encode()).hexdigest()


class SubmissionState(str, Enum):
    """Host admission evidence, separate from the worker's execution snapshot."""

    RESERVED = "reserved"
    ATTEMPTED = "attempted"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class JobEntry:
    handle: JobHandle
    spec: JobSpec | None
    snapshot: JobSnapshot
    cancel_intent: bool = False
    exec_id: str | None = None
    start_requested: bool = False
    start_acknowledged: bool = False
    submission_state: SubmissionState | None = None
    submission_attempt: str | None = None
    artifacts: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.handle, JobHandle) or not isinstance(self.snapshot, JobSnapshot):
            raise ValidationError("invalid_job_entry", "Job entry requires typed identity and snapshot")
        if self.snapshot.handle != self.handle:
            raise ValidationError("invalid_job_entry", "Job snapshot identity differs from its entry")
        if self.spec is not None and (
            not isinstance(self.spec, JobSpec) or job_handle(self.spec) != self.handle
        ):
            raise ValidationError("invalid_job_entry", "Job request differs from its accepted identity")
        if any(
            type(value) is not bool
            for value in (
                self.cancel_intent,
                self.start_requested,
                self.start_acknowledged,
            )
        ):
            raise ValidationError("invalid_job_entry", "Job progress flags must be booleans")
        if self.exec_id is not None and (
            type(self.exec_id) is not str or not self.exec_id.strip() or "\x00" in self.exec_id
        ):
            raise ValidationError("invalid_job_entry", "Execution ID must be nonempty text")
        if self.start_requested and self.exec_id is None:
            raise ValidationError(
                "invalid_job_entry", "Starting an operation requires its persisted execution ID"
            )
        if self.start_acknowledged and not self.start_requested:
            raise ValidationError(
                "invalid_job_entry", "Start acknowledgement requires persisted start intent"
            )
        if self.snapshot.cancel_requested and not self.cancel_intent:
            raise ValidationError(
                "invalid_job_entry", "Snapshot stop intent must be preserved by the journal"
            )
        if self.submission_state is not None and not isinstance(self.submission_state, SubmissionState):
            raise ValidationError("invalid_job_entry", "Invalid host submission evidence")
        if self.submission_attempt is not None and (
            type(self.submission_attempt) is not str
            or not self.submission_attempt.strip()
            or "\x00" in self.submission_attempt
        ):
            raise ValidationError("invalid_job_entry", "Invalid submission attempt identity")
        if (
            self.submission_state in (SubmissionState.ATTEMPTED, SubmissionState.UNKNOWN)
            and self.submission_attempt is None
        ):
            raise ValidationError("invalid_job_entry", "Submission attempt requires an identity")
        if self.submission_state in (None, SubmissionState.RESERVED) and self.submission_attempt:
            raise ValidationError("invalid_job_entry", "Unattempted record cannot carry an attempt")
        if self.submission_state is SubmissionState.REJECTED and (
            self.snapshot.state is not JobState.FAILED or self.snapshot.error is None
        ):
            raise ValidationError("invalid_job_entry", "Rejected submission requires failure evidence")
        # A Job's transfer phases record what they uploaded as they finish, so a later failure
        # or cancellation still reports the objects already published.
        if any(not isinstance(item, ArtifactRef) for item in self.artifacts):
            raise ValidationError("invalid_job_entry", "Job artifacts must be ArtifactRefs")


class JobJournal:
    """Persist identities before effects, using atomic transactions and immutable terminal evidence.

    Each controller and target worker uses its own explicitly configured local
    database. This is job control state, not an artifact or shared dataset store.
    Construction creates the job tables; importing the module performs no I/O.
    Call blocking methods through ``asyncio.to_thread`` from asynchronous code.
    """

    def __init__(self, path: Path, *, log_limit_bytes: int = 1048576) -> None:
        if type(log_limit_bytes) is not int or log_limit_bytes < 1:
            raise ValidationError("invalid_log_limit", "Log retention limit must be positive")
        try:
            self.path = Path(path)
        except TypeError:
            raise ValidationError(
                "invalid_journal_path", "Job journal requires an explicit file path"
            ) from None
        if str(self.path) in (".", ":memory:"):
            raise ValidationError("invalid_journal_path", "Job journal requires a persistent file path")
        self.log_limit_bytes = log_limit_bytes
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise ProviderError(
                "job_journal_unavailable", "Cannot prepare the configured job journal"
            ) from None
        with self._connection() as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
                raise ProviderError("job_journal_unavailable", "Job journal requires SQLite WAL support")
            db.execute("BEGIN IMMEDIATE")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if ("compute_jobs" in tables) != ("compute_metadata" in tables):
                raise SchemaVersionError(
                    "unsupported_job_journal", "Job journal schema is not recognized"
                )
            db.execute("CREATE TABLE IF NOT EXISTS compute_metadata (version INTEGER NOT NULL)")
            versions = db.execute("SELECT version FROM compute_metadata").fetchall()
            migrate = None
            if not versions:
                if "compute_metadata" in tables:
                    raise SchemaVersionError(
                        "unsupported_job_journal", "Job journal schema is incomplete"
                    )
                db.execute("INSERT INTO compute_metadata(version) VALUES(?)", (_SCHEMA_VERSION,))
            elif versions in ([(1,)], [(2,)]):
                migrate = versions[0][0]
            elif versions != [(_SCHEMA_VERSION,)]:
                raise SchemaVersionError(
                    "unsupported_job_journal", "Unsupported job journal schema version"
                )
            db.execute(
                "CREATE TABLE IF NOT EXISTS compute_jobs ("
                "job_key TEXT PRIMARY KEY, submission TEXT UNIQUE NOT NULL, "
                "record TEXT NOT NULL, logs BLOB NOT NULL DEFAULT X'', "
                "truncated INTEGER NOT NULL DEFAULT 0, incomplete INTEGER NOT NULL DEFAULT 0, "
                "project TEXT)"
            )
            if migrate == 1:
                self._add_project_column(db)
            if migrate is not None:
                self._key_by_job(db)
            db.execute("CREATE INDEX IF NOT EXISTS compute_jobs_project ON compute_jobs(project)")

    def _add_project_column(self, db: sqlite3.Connection) -> None:
        """Migrate a version 1 journal in the opening transaction: add the ``project`` column and fill
        it from each record. A record that cannot be read fails the open and leaves version 1."""
        db.execute("ALTER TABLE compute_jobs ADD COLUMN project TEXT")
        for identity, raw in db.execute("SELECT job_key,record FROM compute_jobs").fetchall():
            column = _project_column(project_key(self._decode(raw).handle.key))
            db.execute("UPDATE compute_jobs SET project=? WHERE job_key=?", (column, identity))

    def _key_by_job(self, db: sqlite3.Connection) -> None:
        """Migrate a version 2 journal (or a version 1 one, after ``_add_project_column``) in the opening
        transaction: key each row by its record's JobKey instead of its digest. A record that cannot be
        read, or whose digest is not its row's, fails the open and leaves the journal as it was."""
        for identity, raw in db.execute("SELECT job_key,record FROM compute_jobs").fetchall():
            key = self._decode(raw).handle.key
            if identity != _digest_key(key):
                message, details = _named("Stored Job does not match its journal indexes", key)
                raise ConflictError("job_identity_conflict", message, details)
            db.execute("UPDATE compute_jobs SET job_key=? WHERE job_key=?", (_key(key), identity))
        db.execute("UPDATE compute_metadata SET version=?", (_SCHEMA_VERSION,))

    @contextmanager
    def _connection(self):
        db = None
        try:
            db = sqlite3.connect(self.path, timeout=30)
            with db:
                yield db
        except sqlite3.Error as error:
            if _corrupt(error):
                raise ProviderError(
                    "job_journal_corrupt",
                    "Job journal is corrupt and cannot be read; stop its worker, restore the journal from a"
                    " backup or move it aside, and reconcile its Jobs before retry",
                ) from None
            code = getattr(error, "sqlite_errorcode", None)
            retryable = isinstance(code, int) and code & 0xFF in (5, 6)
            raise ProviderError(
                "job_journal_failed",
                "Job journal operation failed; reconcile before retry",
                retryable=retryable,
            ) from None
        finally:
            if db is not None:
                db.close()

    @staticmethod
    def _encode(entry: JobEntry) -> str:
        return _json(
            {
                "schema_version": _RECORD_VERSION,
                "handle": entry.handle.to_dict(),
                "spec": entry.spec.to_dict() if entry.spec else None,
                "snapshot": entry.snapshot.to_dict(),
                "cancel_intent": entry.cancel_intent,
                "exec_id": entry.exec_id,
                "start_requested": entry.start_requested,
                "start_acknowledged": entry.start_acknowledged,
                "submission_state": entry.submission_state.value if entry.submission_state else None,
                "submission_attempt": entry.submission_attempt,
                "artifacts": [artifact.to_dict() for artifact in entry.artifacts],
            }
        )

    @staticmethod
    def _decode(raw: str, key: JobKey | None = None, submission_key: str | None = None) -> JobEntry:
        """The entry a stored ``record`` holds. A record that cannot be read raises an error naming the
        Job by ``key`` and ``submission_key``, those known."""
        try:
            data = json.loads(raw)
            fields = {
                "schema_version",
                "handle",
                "spec",
                "snapshot",
                "cancel_intent",
                "exec_id",
                "start_requested",
                "start_acknowledged",
            }
            optional = {"submission_state", "submission_attempt", "artifacts"}
            if type(data) is not dict or not fields <= set(data) or set(data) - fields - optional:
                raise ValueError("Invalid stored record shape")
            if type(data["schema_version"]) is not int or data["schema_version"] != _RECORD_VERSION:
                message, details = _named("Unsupported stored job record version", key, submission_key)
                raise SchemaVersionError("unsupported_job_record", message, details)
            return JobEntry(
                handle=JobHandle.from_dict(data["handle"]),
                spec=JobSpec.from_dict(data["spec"]) if data["spec"] is not None else None,
                snapshot=JobSnapshot.from_dict(data["snapshot"]),
                cancel_intent=data["cancel_intent"],
                exec_id=data["exec_id"],
                start_requested=data["start_requested"],
                start_acknowledged=data["start_acknowledged"],
                submission_state=(
                    SubmissionState(data["submission_state"])
                    if data.get("submission_state") is not None
                    else None
                ),
                submission_attempt=data.get("submission_attempt"),
                artifacts=tuple(ArtifactRef.from_dict(item) for item in data.get("artifacts", ())),
            )
        except SchemaVersionError:
            raise
        except (ValueError, TypeError, KeyError, KhaiError):
            message, details = _named("Stored job evidence is malformed", key, submission_key)
            raise ProviderError("invalid_job_record", message, details) from None

    @staticmethod
    def _check(entry: JobEntry, handle: JobHandle) -> JobEntry:
        if entry.handle != handle:
            raise ConflictError("job_identity_conflict", "Job identity or submitted content differs")
        return entry

    def reserve(self, spec: JobSpec) -> JobEntry:
        return self._reserve(job_handle(spec), spec, cancel=False)

    def reserve_submission(self, spec: JobSpec) -> JobEntry:
        """Reserve a host request without claiming the worker has accepted it.

        Records without explicit host admission evidence remain unspecified;
        their absence on a worker cannot safely authorize automatic replay.
        """
        return self._reserve(job_handle(spec), spec, cancel=False, host=True)

    def reject_worker_submission(self, spec: JobSpec, error: ErrorInfo) -> JobAdmission:
        """Atomically retain a Job rejection, without an intermediate acceptance.

        Admission is immutable for the complete Job identity. A concurrently
        accepted request wins; a rejected identity cannot later be executed.
        """
        if not isinstance(spec, JobSpec) or not isinstance(error, ErrorInfo):
            raise ValidationError("invalid_job_rejection", "Expected a JobSpec and typed error")
        handle = job_handle(spec)
        identity = _key(handle.key)
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM compute_jobs WHERE job_key=?", (identity,)).fetchone()
            if row:
                old = self._check(self._decode(row[0], handle.key, handle.submission_key), handle)
                receipt = self._worker_admission(old)
                if receipt is not None:
                    return receipt
                if (
                    old.submission_state is not None
                    or old.exec_id is not None
                    or old.snapshot.state.terminal
                ):
                    raise ConflictError("job_admission_conflict", "Record is not worker admission state")
                entry = replace(
                    old,
                    spec=spec,
                    submission_state=SubmissionState.REJECTED,
                    snapshot=replace(
                        old.snapshot,
                        state=JobState.FAILED,
                        error=error,
                        version=old.snapshot.version + 1,
                        updated_at=max(utc_now(), old.snapshot.updated_at),
                    ),
                )
                db.execute(
                    "UPDATE compute_jobs SET record=? WHERE job_key=?",
                    (self._encode(entry), identity),
                )
            else:
                now = utc_now()
                entry = JobEntry(
                    handle,
                    spec,
                    JobSnapshot(
                        handle=handle,
                        state=JobState.FAILED,
                        error=error,
                        version=0,
                        created_at=now,
                        updated_at=now,
                    ),
                    submission_state=SubmissionState.REJECTED,
                )
                submission = _json(
                    [handle.key.scope.to_dict(), handle.key.target_id, handle.submission_key]
                )
                try:
                    db.execute(
                        "INSERT INTO compute_jobs(job_key,submission,record,project) VALUES(?,?,?,?)",
                        (identity, submission, self._encode(entry), _project_column(project_key(handle.key))),
                    )
                except sqlite3.IntegrityError as conflict:
                    raise ConflictError(
                        "submission_key_conflict", "Submission key already identifies another Job"
                    ) from conflict
            return JobAdmission(
                handle=handle, state=JobAdmissionState.REJECTED, error=entry.snapshot.error
            )

    @staticmethod
    def _worker_admission(entry: JobEntry) -> JobAdmission | None:
        if entry.submission_state is SubmissionState.REJECTED:
            return JobAdmission(
                handle=entry.handle, state=JobAdmissionState.REJECTED, error=entry.snapshot.error
            )
        if entry.spec is not None and entry.submission_state in (None, SubmissionState.ACCEPTED):
            return JobAdmission(handle=entry.handle, state=JobAdmissionState.ACCEPTED)
        return None

    def worker_admission(self, handle: JobHandle) -> JobAdmission | None:
        """Return durable admission evidence; absence does not prove rejection."""
        try:
            entry = self.load(handle)
        except NotFoundError:
            return None
        return self._worker_admission(entry)

    def observe_admission(self, receipt: JobAdmission) -> JobEntry:
        """Reconcile a host record using an exact, durable worker receipt."""
        if not isinstance(receipt, JobAdmission):
            raise ValidationError("invalid_job_admission", "Expected a typed admission receipt")
        if receipt.state is JobAdmissionState.ACCEPTED:
            return self.accept_submission(receipt.handle)

        def update(old: JobEntry) -> JobEntry:
            if old.submission_state is SubmissionState.REJECTED:
                if old.snapshot.error != receipt.error:
                    raise ConflictError("job_admission_conflict", "Worker rejection evidence differs")
                return old
            if old.submission_state not in (
                SubmissionState.RESERVED,
                SubmissionState.ATTEMPTED,
                SubmissionState.UNKNOWN,
            ):
                raise ConflictError("job_admission_conflict", "Worker contradicts confirmed acceptance")
            return replace(
                old,
                submission_state=SubmissionState.REJECTED,
                snapshot=replace(
                    old.snapshot,
                    state=JobState.FAILED,
                    error=receipt.error,
                    version=old.snapshot.version + 1,
                    updated_at=max(utc_now(), old.snapshot.updated_at),
                ),
            )

        return self.change(receipt.handle, update)

    def reset_not_sent(
        self, handle: JobHandle, attempt: str, *, retire_error: ErrorInfo | None = None
    ) -> JobEntry:
        """Release the matching attempt fence only with proof of no dispatch.

        This is deliberately separate from ordinary evidence transitions: a
        caller must possess local transport proof that no bytes were queued,
        or a correlated worker reply confirming that this specific attempt was
        not dispatched. Missing receipts and generic failures are not proof;
        neither kind of evidence resets a different attempt or a whole Job.
        If the Project stop gate is already persisted, retire_error records the
        undispatched failure in this same transaction without exposing RESERVED.
        """
        if not isinstance(handle, JobHandle) or type(attempt) is not str or not attempt:
            raise ValidationError("invalid_job_attempt", "Expected a JobHandle and attempt identity")
        if retire_error is not None and not isinstance(retire_error, ErrorInfo):
            raise ValidationError("invalid_job_rejection", "Expected typed retirement evidence")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT record FROM compute_jobs WHERE job_key=?", (_key(handle.key),)
            ).fetchone()
            if row is None:
                raise NotFoundError("job_not_found", "Job is absent from this journal")
            old = self._check(self._decode(row[0], handle.key, handle.submission_key), handle)
            if old.submission_attempt != attempt or old.submission_state not in (
                SubmissionState.ATTEMPTED,
                SubmissionState.UNKNOWN,
            ):
                raise ConflictError(
                    "job_attempt_conflict", "Non-delivery proof does not match the pending attempt"
                )
            if old.snapshot.state.terminal or old.exec_id is not None or old.start_requested:
                raise ConflictError(
                    "job_admission_conflict", "Execution evidence prevents resetting admission"
                )
            entry = replace(old, submission_state=SubmissionState.RESERVED, submission_attempt=None)
            if retire_error is not None:
                entry = replace(
                    entry,
                    submission_state=SubmissionState.REJECTED,
                    snapshot=replace(
                        old.snapshot,
                        state=JobState.FAILED,
                        error=retire_error,
                        version=old.snapshot.version + 1,
                        updated_at=max(utc_now(), old.snapshot.updated_at),
                    ),
                )
            db.execute(
                "UPDATE compute_jobs SET record=? WHERE job_key=?",
                (self._encode(entry), _key(handle.key)),
            )
            return entry

    def begin_submission(self, handle: JobHandle, attempt: str) -> JobEntry:
        """Atomically fence one delivery attempt before sending its request."""

        def update(old: JobEntry) -> JobEntry:
            if old.submission_state is not SubmissionState.RESERVED or old.cancel_intent:
                raise ConflictError("job_submission_unknown", "Submission is not safe to dispatch")
            return replace(old, submission_state=SubmissionState.ATTEMPTED, submission_attempt=attempt)

        return self.change(handle, update)

    def accept_submission(self, handle: JobHandle) -> JobEntry:
        """Record acceptance only after a caller verifies exact worker identity."""

        def update(old: JobEntry) -> JobEntry:
            if old.submission_state is SubmissionState.REJECTED:
                raise ConflictError("job_admission_conflict", "Worker contradicts confirmed rejection")
            if old.snapshot.state.terminal:
                return old
            return replace(old, submission_state=SubmissionState.ACCEPTED)

        return self.change(handle, update)

    def uncertain_submission(self, handle: JobHandle, attempt: str) -> JobEntry:
        """Keep a lost acknowledgement uncertain; never erase possible effects."""

        def update(old: JobEntry) -> JobEntry:
            if old.submission_attempt != attempt:
                raise ConflictError("job_attempt_conflict", "Submission attempt identity differs")
            if old.submission_state is SubmissionState.ATTEMPTED:
                return replace(old, submission_state=SubmissionState.UNKNOWN)
            return old

        return self.change(handle, update)

    def reject_submission(
        self, handle: JobHandle, error: ErrorInfo, *, attempt: str | None = None
    ) -> JobEntry:
        """Record proven non-acceptance, or retire a reservation never dispatched.

        A delivery attempt needs an explicit worker rejection for that attempt.
        Callers must never use lookup absence as rejection evidence.
        """
        if not isinstance(error, ErrorInfo):
            raise ValidationError("invalid_job_rejection", "Expected typed rejection evidence")

        def update(old: JobEntry) -> JobEntry:
            if attempt is None:
                if old.submission_state is not SubmissionState.RESERVED:
                    return old
            elif (
                old.submission_attempt != attempt
                or old.submission_state not in (SubmissionState.ATTEMPTED, SubmissionState.UNKNOWN)
                or error.details.get("job_admission") != "rejected"
            ):
                raise ConflictError("job_admission_conflict", "Rejection does not match pending attempt")
            return replace(
                old,
                submission_state=SubmissionState.REJECTED,
                snapshot=replace(
                    old.snapshot,
                    state=JobState.FAILED,
                    error=error,
                    version=old.snapshot.version + 1,
                    updated_at=max(utc_now(), old.snapshot.updated_at),
                ),
            )

        return self.change(handle, update)

    def request_cancel(self, handle: JobHandle) -> JobEntry:
        """Persist a stop tombstone even if cancellation arrives before submission."""
        self._reserve(handle, None, cancel=True)
        return self.change(
            handle,
            lambda entry: entry if entry.snapshot.state.terminal else replace(entry, cancel_intent=True),
        )

    def _reserve(
        self, handle: JobHandle, spec: JobSpec | None, *, cancel: bool, host: bool = False
    ) -> JobEntry:
        if not isinstance(handle, JobHandle):
            raise ValidationError("invalid_job_handle", "Expected a validated JobHandle")
        identity = _key(handle.key)
        submission = _json(
            [
                handle.key.scope.to_dict(),
                handle.key.target_id,
                handle.submission_key,
            ]
        )
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM compute_jobs WHERE job_key=?", (identity,)).fetchone()
            if row:
                entry = self._check(self._decode(row[0], handle.key, handle.submission_key), handle)
                if entry.spec is None and spec is not None:
                    entry = replace(entry, spec=spec)
                    db.execute(
                        "UPDATE compute_jobs SET record=? WHERE job_key=?",
                        (self._encode(entry), identity),
                    )
                return entry
            now = utc_now()
            snapshot = JobSnapshot(
                handle=handle,
                state=JobState.SUBMITTED,
                version=0,
                created_at=now,
                updated_at=now,
                cancel_requested=cancel,
            )
            entry = JobEntry(
                handle,
                spec,
                snapshot,
                cancel_intent=cancel,
                submission_state=SubmissionState.RESERVED if host else None,
            )
            try:
                db.execute(
                    "INSERT INTO compute_jobs(job_key,submission,record,project) VALUES(?,?,?,?)",
                    (identity, submission, self._encode(entry), _project_column(project_key(handle.key))),
                )
            except sqlite3.IntegrityError as error:
                raise ConflictError(
                    "submission_key_conflict", "Submission key already identifies another Job"
                ) from error
            return entry

    def load(self, handle: JobHandle) -> JobEntry:
        if not isinstance(handle, JobHandle):
            raise ValidationError("invalid_job_handle", "Expected a validated JobHandle")
        with self._connection() as db:
            row = db.execute(
                "SELECT record FROM compute_jobs WHERE job_key=?", (_key(handle.key),)
            ).fetchone()
        if row is None:
            raise NotFoundError("job_not_found", "Job is absent from this journal")
        return self._check(self._decode(row[0], handle.key, handle.submission_key), handle)

    def lookup(self, key: JobKey, submission_key: str) -> JobHandle | None:
        if (
            not isinstance(key, JobKey)
            or type(submission_key) is not str
            or not submission_key.strip()
            or "\x00" in submission_key
        ):
            raise ValidationError("invalid_job_lookup", "Expected a JobKey and nonempty submission key")
        with self._connection() as db:
            row = db.execute("SELECT record FROM compute_jobs WHERE job_key=?", (_key(key),)).fetchone()
        if row is None:
            return None
        handle = self._decode(row[0], key, submission_key).handle
        if handle.key != key:
            raise ConflictError("job_identity_conflict", "Stored Job does not match its journal key")
        if handle.submission_key != submission_key:
            raise ConflictError("submission_key_conflict", "Job uses a different submission key")
        return handle

    def entries(self) -> tuple[JobEntry, ...]:
        """Every Job in the journal, decoded. This reads the whole journal: use ``project_entries`` for
        the Jobs of one Project."""
        with self._connection() as db:
            rows = db.execute("SELECT job_key,submission,record FROM compute_jobs ORDER BY rowid").fetchall()
        return self._validated(rows)

    def project_entries(self, key: ProjectKey) -> tuple[JobEntry, ...]:
        """The Jobs of Project ``key``, in the order they were reserved, read through the ``project``
        index: the cost follows the Project's Jobs, not the journal's history."""
        if not isinstance(key, ProjectKey):
            raise ValidationError("invalid_project_key", "Expected a validated ProjectKey")
        with self._connection() as db:
            rows = db.execute(
                "SELECT job_key,submission,record FROM compute_jobs WHERE project=? ORDER BY rowid",
                (_project_column(key),),
            ).fetchall()
        entries = self._validated(rows)
        for entry in entries:
            if project_key(entry.handle.key) != key:
                message, details = _named(
                    "Stored Job does not match its journal indexes",
                    entry.handle.key,
                    entry.handle.submission_key,
                )
                raise ConflictError("job_identity_conflict", message, details)
        return entries

    def empty(self) -> bool:
        """Whether the journal holds no Job."""
        with self._connection() as db:
            return db.execute("SELECT 1 FROM compute_jobs LIMIT 1").fetchone() is None

    def forget_projects(self, keys: Iterable[ProjectKey]) -> int:
        """Delete every Job of the Projects ``keys`` in one transaction; how many were deleted. Only
        for Projects that ended and whose evidence is no longer needed (``ExecutionWorker`` prunes
        plans finished longer ago than its retention): a deleted Job is unknown afterwards."""
        columns = []
        for key in keys:
            if not isinstance(key, ProjectKey):
                raise ValidationError("invalid_project_key", "Expected a validated ProjectKey")
            columns.append(_project_column(key))
        deleted = 0
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            for column in columns:
                deleted += db.execute("DELETE FROM compute_jobs WHERE project=?", (column,)).rowcount
        return deleted

    def _validated(self, rows: list[tuple[str, str, str]]) -> tuple[JobEntry, ...]:
        entries = []
        for key, submission, raw in rows:
            entry = self._decode(raw, _stored_key(key))
            expected_submission = _json(
                [
                    entry.handle.key.scope.to_dict(),
                    entry.handle.key.target_id,
                    entry.handle.submission_key,
                ]
            )
            if key != _key(entry.handle.key) or submission != expected_submission:
                message, details = _named(
                    "Stored Job does not match its journal indexes",
                    entry.handle.key,
                    entry.handle.submission_key,
                )
                raise ConflictError("job_identity_conflict", message, details)
            entries.append(entry)
        return tuple(entries)

    def change(self, handle: JobHandle, update: Callable[[JobEntry], JobEntry]) -> JobEntry:
        if not isinstance(handle, JobHandle) or not callable(update):
            raise ValidationError("invalid_job_update", "Expected a JobHandle and update function")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT record FROM compute_jobs WHERE job_key=?", (_key(handle.key),)
            ).fetchone()
            if row is None:
                raise NotFoundError("job_not_found", "Job is absent from this journal")
            old = self._check(self._decode(row[0], handle.key, handle.submission_key), handle)
            candidate = update(old)
            if not isinstance(candidate, JobEntry):
                raise ValidationError("invalid_job_update", "Update must return a validated JobEntry")
            new = self._check(candidate, handle)
            if old.snapshot.state.terminal and new != old:
                raise ConflictError(
                    "terminal_job_immutable", "Confirmed terminal evidence cannot change"
                )
            if old.spec is not None and new.spec != old.spec:
                raise ConflictError("job_spec_immutable", "Accepted job request cannot change")
            if old.exec_id is not None and new.exec_id != old.exec_id:
                raise ConflictError("job_exec_immutable", "Accepted execution identity cannot change")
            if (old.start_requested and not new.start_requested) or (
                old.start_acknowledged and not new.start_acknowledged
            ):
                raise ConflictError(
                    "job_start_immutable", "Persisted execution intent cannot be cleared"
                )
            if old.cancel_intent and not new.cancel_intent:
                raise ConflictError("cancel_intent_immutable", "Cancellation intent cannot be cleared")
            transitions = {
                None: {None, SubmissionState.ACCEPTED},
                SubmissionState.RESERVED: {
                    SubmissionState.RESERVED,
                    SubmissionState.ATTEMPTED,
                    SubmissionState.ACCEPTED,
                    SubmissionState.REJECTED,
                },
                SubmissionState.ATTEMPTED: {
                    SubmissionState.ATTEMPTED,
                    SubmissionState.ACCEPTED,
                    SubmissionState.REJECTED,
                    SubmissionState.UNKNOWN,
                },
                SubmissionState.UNKNOWN: {
                    SubmissionState.UNKNOWN,
                    SubmissionState.ACCEPTED,
                    SubmissionState.REJECTED,
                },
                SubmissionState.ACCEPTED: {SubmissionState.ACCEPTED},
                SubmissionState.REJECTED: {SubmissionState.REJECTED},
            }
            if new.submission_state not in transitions[old.submission_state] or (
                old.submission_attempt is not None and new.submission_attempt != old.submission_attempt
            ):
                raise ConflictError("job_admission_conflict", "Submission evidence cannot be erased")
            if new.snapshot.version < old.snapshot.version:
                raise ConflictError("job_version_conflict", "Stored job version cannot decrease")
            db.execute(
                "UPDATE compute_jobs SET record=? WHERE job_key=?", (self._encode(new), _key(handle.key))
            )
            return new

    def observe(self, snapshot: JobSnapshot) -> JobEntry:
        """Record a target observation without overwriting a later observation."""
        if not isinstance(snapshot, JobSnapshot):
            raise ValidationError("invalid_job_snapshot", "Expected a validated JobSnapshot")

        def update(old: JobEntry) -> JobEntry:
            if old.snapshot.state.terminal:
                if snapshot.state.terminal and (snapshot.state, snapshot.exit_code, snapshot.error) != (
                    old.snapshot.state,
                    old.snapshot.exit_code,
                    old.snapshot.error,
                ):
                    raise ConflictError(
                        "terminal_job_immutable", "Worker contradicts confirmed terminal evidence"
                    )
                return old
            if snapshot.version < old.snapshot.version:
                return old
            if snapshot.version == old.snapshot.version and snapshot != old.snapshot:
                # A local admission snapshot is not a target observation.
                if old.snapshot.version != 0 or old.snapshot.state is not JobState.SUBMITTED:
                    raise ConflictError(
                        "job_observation_conflict", "Same version has different observation"
                    )
            return replace(
                old, snapshot=snapshot, cancel_intent=old.cancel_intent or snapshot.cancel_requested
            )

        return self.change(snapshot.handle, update)

    def append_logs(self, handle: JobHandle, chunk: bytes) -> None:
        if not isinstance(handle, JobHandle) or type(chunk) is not bytes:
            raise ValidationError("invalid_job_logs", "Expected a JobHandle and log bytes")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT record,logs,truncated FROM compute_jobs WHERE job_key=?", (_key(handle.key),)
            ).fetchone()
            if row is None:
                raise NotFoundError("job_not_found", "Job is absent from this journal")
            self._check(self._decode(row[0], handle.key, handle.submission_key), handle)
            if type(row[1]) is not bytes or row[2] not in (0, 1):
                raise ProviderError("invalid_job_logs", "Stored log evidence is malformed")
            data = row[1] + chunk[-self.log_limit_bytes :]
            truncated = row[2] or len(chunk) > self.log_limit_bytes or len(data) > self.log_limit_bytes
            db.execute(
                "UPDATE compute_jobs SET logs=?,truncated=? WHERE job_key=?",
                (data[-self.log_limit_bytes :], truncated, _key(handle.key)),
            )

    def mark_logs_incomplete(self, handle: JobHandle) -> None:
        self.load(handle)
        with self._connection() as db:
            db.execute("UPDATE compute_jobs SET incomplete=1 WHERE job_key=?", (_key(handle.key),))

    def logs(self, handle: JobHandle, *, tail: int, max_bytes: int) -> JobLogs:
        if not isinstance(handle, JobHandle):
            raise ValidationError("invalid_job_handle", "Expected a validated JobHandle")
        if (
            type(tail) is not int
            or not 0 <= tail <= 10000
            or type(max_bytes) is not int
            or not 1 <= max_bytes <= 262144
        ):
            raise ValidationError("invalid_log_bounds", "Invalid log line or byte limit")
        with self._connection() as db:
            row = db.execute(
                "SELECT record,logs,truncated,incomplete FROM compute_jobs WHERE job_key=?",
                (_key(handle.key),),
            ).fetchone()
        if row is None:
            raise NotFoundError("job_not_found", "Job is absent from this journal")
        self._check(self._decode(row[0], handle.key, handle.submission_key), handle)
        if type(row[1]) is not bytes or row[2] not in (0, 1) or row[3] not in (0, 1):
            raise ProviderError("invalid_job_logs", "Stored log evidence is malformed")
        original: bytes = row[1]
        selected = b"".join(original.splitlines(keepends=True)[-tail:]) if tail else b""
        bounded = selected[-max_bytes:]
        # Invalid/mid-codepoint bytes cannot expand the requested byte budget.
        text = bounded.decode("utf-8", errors="replace")
        encoded = text.encode("utf-8")
        if len(encoded) > max_bytes:
            text = encoded[-max_bytes:].decode("utf-8", errors="ignore")
        return JobLogs(
            handle=handle,
            text=text,
            truncated=bool(row[2]) or len(bounded) < len(original),
            incomplete=bool(row[3]),
        )
