# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable Project container identity and stop gate on the controller or target."""

import base64
import hashlib
import json
import math
import sqlite3
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import (
    ConflictError,
    KhaiError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.integrations.compute.journal import utc_now

_Admission = TypeVar("_Admission")
# The table layout (``project_metadata``). Version 2 added the indexed ``plan``, ``terminal`` and
# ``finished_at`` columns, so routine reads skip ended Projects and other plans. Version 1 journals
# are migrated when opened; each stored ``record`` keeps its own version 1 layout.
_SCHEMA_VERSION = 2


def _plan_column(scope: AccessScope, plan_id: str) -> str:
    """The ``plan`` column of a plan's Projects: one digest per scope and plan, across targets."""
    encoded = json.dumps(
        {"plan_id": plan_id, "scope": scope.to_dict()}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _finished_at(snapshot: ProjectSnapshot) -> float:
    """When a terminal snapshot ended, in seconds since the epoch: its last update, which a terminal
    record never changes. An unreadable time counts as now, which only delays pruning."""
    try:
        return datetime.fromisoformat(snapshot.updated_at).timestamp()
    except (TypeError, ValueError, OverflowError):
        return time.time()


def _columns(entry: "ProjectEntry") -> tuple[str, int, float | None]:
    """The indexed columns stored beside ``entry``'s record."""
    terminal = entry.snapshot.state.terminal
    key = entry.handle.key
    return (
        _plan_column(key.scope, key.plan_id),
        int(terminal),
        _finished_at(entry.snapshot) if terminal else None,
    )


def project_identity(key: ProjectKey) -> str:
    """Return a stable scoped identity for Project persistence and container labels."""
    if not isinstance(key, ProjectKey):
        raise ValidationError("invalid_project_key", "Expected a validated ProjectKey")
    encoded = json.dumps(key.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ContainerExitEvidence:
    """Protected local evidence; never part of public snapshots or routine telemetry."""

    exit_code: int | None = None
    oom_killed: bool | None = None
    engine_error: str | None = field(default=None, repr=False)
    log_tail: bytes = field(default=b"", repr=False)
    logs_collected: bool = False

    def __post_init__(self) -> None:
        """Validate the bounded private diagnostic fields."""
        invalid_exit = self.exit_code is not None and type(self.exit_code) is not int
        invalid_oom = self.oom_killed is not None and type(self.oom_killed) is not bool
        invalid_error = self.engine_error is not None and (
            type(self.engine_error) is not str or len(self.engine_error) > 4096
        )
        invalid_log = type(self.log_tail) is not bytes or len(self.log_tail) > 65536
        if any(
            (
                invalid_exit,
                invalid_oom,
                invalid_error,
                invalid_log,
                type(self.logs_collected) is not bool,
            )
        ):
            raise ValidationError(
                "invalid_container_exit_evidence", "Container exit evidence is invalid"
            )


@dataclass(frozen=True)
class ProjectEntry:
    """Persist accepted configuration, lifecycle flags and private exit evidence."""

    handle: ProjectHandle
    spec: ProjectSpec | None
    snapshot: ProjectSnapshot
    stop_kind: str | None = None
    create_requested: bool = False
    start_requested: bool = False
    create_verified: bool = False
    exit_evidence: ContainerExitEvidence | None = field(default=None, repr=False)
    # A sandbox for the scripts of an agent may exist beside the container (saved before it is made).
    sandbox_requested: bool = False

    def __post_init__(self) -> None:
        """Reject inconsistent identity, configuration and lifecycle evidence."""
        if self.exit_evidence is not None and not isinstance(self.exit_evidence, ContainerExitEvidence):
            raise ValidationError("invalid_project_entry", "Container exit evidence must be typed")
        if not isinstance(self.handle, ProjectHandle) or not isinstance(self.snapshot, ProjectSnapshot):
            raise ValidationError(
                "invalid_project_entry", "Expected typed Project identity and snapshot"
            )
        if self.snapshot.handle != self.handle or self.stop_kind not in (None, "close", "cancel"):
            raise ValidationError(
                "invalid_project_entry", "Project snapshot or stop intent is inconsistent"
            )
        if self.spec is not None and (
            not isinstance(self.spec, ProjectSpec) or project_handle(self.spec) != self.handle
        ):
            raise ValidationError(
                "invalid_project_entry", "Project settings differ from the accepted identity"
            )
        if any(
            type(flag) is not bool
            for flag in (
                self.create_requested, self.start_requested, self.create_verified, self.sandbox_requested
            )
        ):
            raise ValidationError("invalid_project_entry", "Project attempt flags must be booleans")
        if self.create_verified and (not self.create_requested or self.snapshot.container_id is None):
            raise ValidationError(
                "invalid_project_entry", "Verified creation requires persisted request and identity"
            )
        if self.start_requested and not self.create_verified:
            raise ValidationError(
                "invalid_project_entry", "Project startup requires verified container creation"
            )


def _require_time(value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValidationError("invalid_finish_time", "Expected a finite time in seconds since the epoch")


class ProjectJournal:
    """Store Project admission and state through serialized SQLite transactions."""

    def __init__(self, path: Path) -> None:
        try:
            self.path = Path(path)
        except TypeError:
            raise ValidationError(
                "invalid_project_path", "Project journal requires a persistent file path"
            ) from None
        if str(self.path) in (".", ":memory:"):
            raise ValidationError(
                "invalid_project_path", "Project journal requires a persistent file path"
            )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise ProviderError("project_store_error", "Project journal cannot be prepared") from None
        with self._db() as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
                raise ProviderError("project_store_error", "Project journal requires SQLite WAL support")
            db.execute("BEGIN IMMEDIATE")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if ("compute_projects" in tables) != ("project_metadata" in tables):
                raise SchemaVersionError(
                    "unsupported_project_store", "Project journal schema is incomplete"
                )
            db.execute("CREATE TABLE IF NOT EXISTS project_metadata (version INTEGER NOT NULL)")
            versions = db.execute("SELECT version FROM project_metadata").fetchall()
            migrate = False
            if not versions:
                if "project_metadata" in tables:
                    raise SchemaVersionError(
                        "unsupported_project_store", "Project journal schema is incomplete"
                    )
                db.execute("INSERT INTO project_metadata(version) VALUES(?)", (_SCHEMA_VERSION,))
            elif versions == [(1,)]:
                migrate = True
            elif versions != [(_SCHEMA_VERSION,)]:
                raise SchemaVersionError(
                    "unsupported_project_store", "Unsupported Project journal schema version"
                )
            db.execute(
                "CREATE TABLE IF NOT EXISTS compute_projects "
                "(identity TEXT PRIMARY KEY, record TEXT NOT NULL, plan TEXT, "
                "terminal INTEGER NOT NULL DEFAULT 0, finished_at REAL)"
            )
            if migrate:
                self._add_index_columns(db)
            db.execute("CREATE INDEX IF NOT EXISTS compute_projects_plan ON compute_projects(plan)")
            db.execute("CREATE INDEX IF NOT EXISTS compute_projects_terminal ON compute_projects(terminal)")

    def _add_index_columns(self, db: sqlite3.Connection) -> None:
        """Migrate a version 1 journal in the opening transaction: add the indexed columns and fill
        them from each record. A record that cannot be read fails the open and leaves version 1."""
        db.execute("ALTER TABLE compute_projects ADD COLUMN plan TEXT")
        db.execute("ALTER TABLE compute_projects ADD COLUMN terminal INTEGER NOT NULL DEFAULT 0")
        db.execute("ALTER TABLE compute_projects ADD COLUMN finished_at REAL")
        for identity, raw in db.execute("SELECT identity,record FROM compute_projects").fetchall():
            db.execute(
                "UPDATE compute_projects SET plan=?,terminal=?,finished_at=? WHERE identity=?",
                (*_columns(self._decode(raw)), identity),
            )
        db.execute("UPDATE project_metadata SET version=?", (_SCHEMA_VERSION,))

    @contextmanager
    def _db(self):
        db = None
        try:
            db = sqlite3.connect(self.path, timeout=30)
            with db:
                yield db
        except sqlite3.Error as error:
            code = getattr(error, "sqlite_errorcode", None)
            retryable = isinstance(code, int) and code & 0xFF in (5, 6)
            raise ProviderError(
                "project_store_error",
                "Project state could not be persisted or read",
                retryable=retryable,
            ) from None
        finally:
            if db is not None:
                db.close()

    @staticmethod
    def _encode(entry: ProjectEntry) -> str:
        return json.dumps(
            {
                "schema_version": 1,
                "handle": entry.handle.to_dict(),
                "spec": entry.spec.to_dict() if entry.spec else None,
                "snapshot": entry.snapshot.to_dict(),
                "stop_kind": entry.stop_kind,
                "create_requested": entry.create_requested,
                "start_requested": entry.start_requested,
                "create_verified": entry.create_verified,
                "exit_evidence": {
                    "exit_code": entry.exit_evidence.exit_code,
                    "oom_killed": entry.exit_evidence.oom_killed,
                    "engine_error": entry.exit_evidence.engine_error,
                    "log_tail": base64.b64encode(entry.exit_evidence.log_tail).decode("ascii"),
                    "logs_collected": entry.exit_evidence.logs_collected,
                }
                if entry.exit_evidence is not None
                else None,
                # Only when it is so: a worker of an earlier KHAI can read every other record.
                **({"sandbox_requested": True} if entry.sandbox_requested else {}),
            }
        )

    @staticmethod
    def _decode(raw: str) -> ProjectEntry:
        try:
            data = json.loads(raw)
            expected = {
                "schema_version",
                "handle",
                "spec",
                "snapshot",
                "stop_kind",
                "create_requested",
                "start_requested",
                "create_verified",
            }
            if type(data) is not dict or set(data) - {"exit_evidence", "sandbox_requested"} != expected:
                raise ValueError("Invalid record fields")
            if type(data["schema_version"]) is not int or data["schema_version"] != 1:
                raise SchemaVersionError(
                    "unsupported_project_record", "Unsupported Project record schema version"
                )
            evidence = data.get("exit_evidence")
            if evidence is not None:
                evidence = ContainerExitEvidence(
                    **{**evidence, "log_tail": base64.b64decode(evidence["log_tail"], validate=True)}
                )
            entry = ProjectEntry(
                ProjectHandle.from_dict(data["handle"]),
                ProjectSpec.from_dict(data["spec"]) if data["spec"] is not None else None,
                ProjectSnapshot.from_dict(data["snapshot"]),
                data["stop_kind"],
                data["create_requested"],
                data["start_requested"],
                data["create_verified"],
                evidence,
                data.get("sandbox_requested", False),
            )
            return entry
        except SchemaVersionError:
            raise
        except (ValueError, TypeError, KeyError, KhaiError):
            raise ProviderError("project_store_corrupt", "Stored Project state is invalid") from None

    @classmethod
    def _insert(cls, db: sqlite3.Connection, identity: str, entry: ProjectEntry) -> None:
        db.execute(
            "INSERT INTO compute_projects(identity,record,plan,terminal,finished_at) VALUES(?,?,?,?,?)",
            (identity, cls._encode(entry), *_columns(entry)),
        )

    @classmethod
    def _update(cls, db: sqlite3.Connection, identity: str, entry: ProjectEntry) -> None:
        db.execute(
            "UPDATE compute_projects SET record=?,plan=?,terminal=?,finished_at=? WHERE identity=?",
            (cls._encode(entry), *_columns(entry), identity),
        )

    @staticmethod
    def _check(entry: ProjectEntry, handle: ProjectHandle) -> ProjectEntry:
        if entry.handle != handle:
            raise ConflictError(
                "project_identity_conflict", "Project key already identifies different settings"
            )
        return entry

    def reserve(self, spec: ProjectSpec) -> ProjectEntry:
        """Reserve one immutable Project specification or return its existing record."""
        if not isinstance(spec, ProjectSpec):
            raise ValidationError("invalid_project_spec", "Expected a validated ProjectSpec")
        handle = project_handle(spec)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            identity = project_identity(spec.key)
            row = db.execute(
                "SELECT record FROM compute_projects WHERE identity=?", (identity,)
            ).fetchone()
            if row:
                return self._check(self._decode(row[0]), handle)
            now = utc_now()
            entry = ProjectEntry(
                handle,
                spec,
                ProjectSnapshot(
                    handle=handle, state=ProjectState.STARTING, version=0, created_at=now, updated_at=now
                ),
            )
            self._insert(db, identity, entry)
            return entry

    def request_stop(self, handle: ProjectHandle, kind: str) -> ProjectEntry:
        """Record a stop tombstone even before a concurrent prepare reaches this worker."""
        if not isinstance(handle, ProjectHandle) or kind not in ("close", "cancel"):
            raise ValidationError(
                "invalid_project_stop", "Expected a ProjectHandle and close/cancel intent"
            )
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            identity = project_identity(handle.key)
            row = db.execute(
                "SELECT record FROM compute_projects WHERE identity=?", (identity,)
            ).fetchone()
            if row:
                old = self._check(self._decode(row[0]), handle)
                if old.snapshot.state.terminal or old.stop_kind == "cancel" or old.stop_kind == kind:
                    return old
                entry = replace(old, stop_kind=kind)
                self._update(db, identity, entry)
            else:
                now = utc_now()
                snapshot = ProjectSnapshot(
                    handle=handle,
                    state=ProjectState.STOP_REQUESTED,
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
                entry = ProjectEntry(handle, None, snapshot, kind)
                self._insert(db, identity, entry)
            return entry

    def guard_job_admission(
        self,
        key: ProjectKey,
        admit: Callable[[], _Admission],
        *,
        stopped: Callable[[], _Admission] | None = None,
    ) -> _Admission:
        """Serialize local Job admission bookkeeping with the Project stop gate.

        Callbacks must be synchronous, bounded local journal operations, using
        a separate database; never perform network I/O or re-enter this store.
        A callback may commit its Job record before this transaction ends. This
        is an admission fence, not an atomic commit across both databases.
        """
        identity = project_identity(key)
        if not callable(admit) or (stopped is not None and not callable(stopped)):
            raise ValidationError("invalid_admission_callback", "Expected synchronous journal callbacks")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT record FROM compute_projects WHERE identity=?", (identity,)
            ).fetchone()
            if row:
                entry = self._decode(row[0])
                if entry.handle.key != key:
                    raise ConflictError(
                        "project_identity_conflict", "Stored Project does not match its journal key"
                    )
                if entry.stop_kind or entry.snapshot.state.terminal:
                    if stopped is not None:
                        return stopped()
                    raise ConflictError("project_stopping", "Project no longer accepts Jobs")
            return admit()

    def lookup(self, key: ProjectKey) -> ProjectHandle | None:
        """Look up the accepted handle by scoped Project identity."""
        with self._db() as db:
            row = db.execute(
                "SELECT record FROM compute_projects WHERE identity=?", (project_identity(key),)
            ).fetchone()
        if row is None:
            return None
        handle = self._decode(row[0]).handle
        if handle.key != key:
            raise ConflictError(
                "project_identity_conflict", "Stored Project does not match its journal key"
            )
        return handle

    def load(self, handle: ProjectHandle) -> ProjectEntry:
        """Load the exact accepted Project record."""
        if not isinstance(handle, ProjectHandle):
            raise ValidationError("invalid_project_handle", "Expected a validated ProjectHandle")
        with self._db() as db:
            row = db.execute(
                "SELECT record FROM compute_projects WHERE identity=?", (project_identity(handle.key),)
            ).fetchone()
        if row is None:
            raise NotFoundError("project_not_found", "Project is absent from this worker")
        return self._check(self._decode(row[0]), handle)

    def entries(self) -> tuple[ProjectEntry, ...]:
        """Read and validate all persisted Project records. This reads the whole journal: routine
        reads use ``active_entries`` or ``plan_entries``."""
        with self._db() as db:
            rows = db.execute("SELECT identity,record FROM compute_projects ORDER BY rowid").fetchall()
        return self._validated(rows)

    def active_entries(self) -> tuple[ProjectEntry, ...]:
        """The Projects that have not ended, in the order they were reserved (``terminal`` index)."""
        with self._db() as db:
            rows = db.execute(
                "SELECT identity,record FROM compute_projects WHERE terminal=0 ORDER BY rowid"
            ).fetchall()
        return self._validated(rows)

    def plan_entries(self, scope: AccessScope, plan_id: str) -> tuple[ProjectEntry, ...]:
        """Every Project of plan ``plan_id`` in ``scope``, on any target, ended or not, in the order
        they were reserved (``plan`` index)."""
        if not isinstance(scope, AccessScope) or type(plan_id) is not str or not plan_id:
            raise ValidationError("invalid_plan_reference", "Expected an AccessScope and plan ID")
        with self._db() as db:
            rows = db.execute(
                "SELECT identity,record FROM compute_projects WHERE plan=? ORDER BY rowid",
                (_plan_column(scope, plan_id),),
            ).fetchall()
        entries = self._validated(rows)
        if any(entry.handle.key.scope != scope or entry.handle.key.plan_id != plan_id for entry in entries):
            raise ConflictError("project_identity_conflict", "Stored Project does not match its journal key")
        return entries

    def empty(self) -> bool:
        """Whether the journal holds no Project."""
        with self._db() as db:
            return db.execute("SELECT 1 FROM compute_projects LIMIT 1").fetchone() is None

    def finished_plans(self, finished_before: float) -> tuple[tuple[ProjectEntry, ...], ...]:
        """The Projects of each plan whose Projects have all ended, the last before
        ``finished_before`` (seconds since the epoch): one tuple per plan, in reservation order."""
        _require_time(finished_before)
        with self._db() as db:
            plans = db.execute(
                "SELECT plan FROM compute_projects GROUP BY plan "
                "HAVING MIN(terminal)=1 AND MAX(finished_at)<? ORDER BY MIN(rowid)",
                (finished_before,),
            ).fetchall()
            rows = [
                db.execute(
                    "SELECT identity,record FROM compute_projects WHERE plan=? ORDER BY rowid", (plan,)
                ).fetchall()
                for (plan,) in plans
            ]
        return tuple(self._validated(plan_rows) for plan_rows in rows)

    def forget_plan(self, scope: AccessScope, plan_id: str, finished_before: float) -> int:
        """Delete every Project of plan ``plan_id`` in one transaction, but only when all of them
        ended, the last before ``finished_before``; how many were deleted (0 otherwise). A deleted
        Project is unknown afterwards: delete its Jobs first (``JobJournal.forget_projects``)."""
        if not isinstance(scope, AccessScope) or type(plan_id) is not str or not plan_id:
            raise ValidationError("invalid_plan_reference", "Expected an AccessScope and plan ID")
        _require_time(finished_before)
        plan = _plan_column(scope, plan_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            settled = db.execute(
                "SELECT MIN(terminal)=1 AND MAX(finished_at)<? FROM compute_projects WHERE plan=?",
                (finished_before, plan),
            ).fetchone()[0]
            if not settled:
                return 0
            return db.execute("DELETE FROM compute_projects WHERE plan=?", (plan,)).rowcount

    def _validated(self, rows: list[tuple[str, str]]) -> tuple[ProjectEntry, ...]:
        entries = []
        for identity, raw in rows:
            entry = self._decode(raw)
            if identity != project_identity(entry.handle.key):
                raise ConflictError(
                    "project_identity_conflict", "Stored Project does not match its journal key"
                )
            entries.append(entry)
        return tuple(entries)

    def change(
        self, handle: ProjectHandle, update: Callable[[ProjectEntry], ProjectEntry]
    ) -> ProjectEntry:
        """Apply a validated update while preserving identity and terminal state."""
        if not isinstance(handle, ProjectHandle) or not callable(update):
            raise ValidationError(
                "invalid_project_update", "Expected a ProjectHandle and update function"
            )
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            identity = project_identity(handle.key)
            row = db.execute(
                "SELECT record FROM compute_projects WHERE identity=?", (identity,)
            ).fetchone()
            if row is None:
                raise NotFoundError("project_not_found", "Project is absent from this journal")
            old = self._check(self._decode(row[0]), handle)
            candidate = update(old)
            if not isinstance(candidate, ProjectEntry):
                raise ValidationError(
                    "invalid_project_update", "Update must return a validated ProjectEntry"
                )
            new = self._check(candidate, handle)
            if new.spec != old.spec or new.snapshot.handle != handle:
                raise ConflictError("project_record_conflict", "Project configuration cannot change")
            if (
                old.snapshot.state.terminal
                and new != old
                and not (
                    old.exit_evidence is None
                    and new.exit_evidence is not None
                    and replace(new, exit_evidence=None) == old
                )
            ):
                raise ConflictError(
                    "terminal_project_immutable", "Terminal Project evidence cannot change"
                )
            if (
                old.stop_kind is not None
                and old.stop_kind != new.stop_kind
                and not (old.stop_kind == "close" and new.stop_kind == "cancel")
            ):
                raise ConflictError("project_stop_immutable", "Project stop intent cannot change")
            if (
                (old.create_requested and not new.create_requested)
                or (old.start_requested and not new.start_requested)
                or (old.create_verified and not new.create_verified)
                or (old.sandbox_requested and not new.sandbox_requested)
            ):
                raise ConflictError(
                    "project_attempt_immutable", "Container attempt evidence cannot be cleared"
                )
            if new.snapshot.version < old.snapshot.version:
                raise ConflictError("project_version_conflict", "Project version cannot decrease")
            if (
                old.snapshot.container_id is not None
                and new.snapshot.container_id != old.snapshot.container_id
            ):
                raise ConflictError(
                    "project_container_immutable", "Project container identity cannot change"
                )
            if new != old:
                self._update(db, identity, new)
            return new
