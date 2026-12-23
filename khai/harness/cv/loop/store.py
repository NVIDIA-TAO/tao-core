# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SQLite persistence for plans, attempts, stages, steps, agent reports, plan commands, the plan
proposal waiting for each owner's approval and the responses stored under idempotency keys.

Plans and idempotency keys belong to an owner, so callers sharing one store never see or reuse
each other's.
"""

import fcntl
import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.errors import ConflictError, NotFoundError, SchemaVersionError
from khai.harness.cv.loop.migrations import (
    _MIGRATIONS,
    _TABLES,
    OLDEST_SUPPORTED,
    SCHEMA_VERSION,
)
from khai.harness.cv.loop.records import (
    AgentReport,
    Attempt,
    CommandKind,
    LoopStatus,
    Plan,
    PlanCommand,
    Stage,
    StageStatus,
    StepRecord,
    StepStatus,
)


@dataclass(frozen=True)
class StoredFollowUp:
    """An idle task plan's pending follow-up: the ``change`` the user asked for, the resolved
    ``preview`` it was kept with and why."""

    change: Any
    resolved: Any
    reason: str
    created_at: float


@dataclass(frozen=True)
class StoredBundle:
    """A code bundle the store keeps (``schema.code``): its digest, owner, purpose, status,
    lineage (author, reason, parent), where its document is (``uri``), when it was created and
    approved, and the merge request that promoted it."""

    sha256: str
    owner: str
    purpose: str
    status: str
    author: str
    reason: str
    parent: str | None
    uri: str
    created_at: float
    approved_at: float | None = None
    promotion: str | None = None


@dataclass(frozen=True)
class StoredStudy:
    """An experiment study of an idle task plan (``khai.experiment.v1``, ``experiments.py``): its id,
    plan, owner and state (``proposed``, ``deciding``, ``running``, ``stopping`` while active;
    ``completed``, ``exhausted``, ``stopped``, ``failed`` once ended), the CAS ``version`` every
    mutation claims, the JSON ``payload`` (``digest``, ``scope``, ``trials``, decision provenance)
    and when it was created and last changed. Ended studies stay as history."""

    study_id: str
    plan_id: str
    owner: str
    state: str
    version: int
    payload: Any
    created_at: float
    updated_at: float


# The states a study holds one of a plan's ``studies_active`` slots in.
STUDY_ACTIVE_STATES = ("proposed", "deciding", "running", "stopping")


@dataclass(frozen=True)
class StoredResponse:
    """The first response of a write action, stored under its idempotency key."""

    action: str
    fingerprint: str
    response: Any


@dataclass(frozen=True)
class Proposal:
    """A plan waiting for the owner's approval: the partial TaskSpec as proposed, the digest of its
    completed task, and the draft shown to the user (``task-draft``'s output)."""

    task: Any
    digest: str
    draft: Mapping[str, Any]
    created_at: float
    origin: Mapping[str, Any] | None = None


def _dump(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def _load(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def draft_id(digest: str) -> str:
    """A stored draft's public id — ``draft-<digest prefix>``: it names the draft to the agent;
    the ``sha256`` in its handle pins the exact stored task."""
    return f"draft-{digest[:12]}"


def _tracking(plan: Plan) -> tuple[Any, ...]:
    return (
        plan.started_at,
        plan.executor_id,
        plan.lease_until,
        plan.submitted_reported_at,
        plan.ended_reported_at,
        plan.auto_resume_at,
        plan.auto_resumes,
    )


_PLAN_COLUMNS = (
    "plan_id, spec, status, reason, created_at, owner, parent_plan_id, started_at, executor_id,"
    " lease_until, submitted_reported_at, ended_reported_at, auto_resume_at, auto_resumes"
)
_PLAN_QUERY = f"SELECT {_PLAN_COLUMNS} FROM plans"


def _plan(row: tuple[Any, ...]) -> Plan:
    plan_id, spec, status, reason, created_at, owner, parent_plan_id, *tracking = row
    started_at, executor_id, lease_until, submitted_reported_at, ended_reported_at, *resume = tracking
    auto_resume_at, auto_resumes = resume
    return Plan(
        plan_id=plan_id,
        spec=_load(spec),
        status=LoopStatus(status),
        reason=reason,
        created_at=created_at,
        owner=owner,
        parent_plan_id=parent_plan_id,
        started_at=started_at,
        executor_id=executor_id,
        lease_until=lease_until,
        submitted_reported_at=submitted_reported_at,
        ended_reported_at=ended_reported_at,
        auto_resume_at=auto_resume_at,
        auto_resumes=auto_resumes,
    )


def _study_row(row: tuple[Any, ...]) -> StoredStudy:
    study_id, plan_id, owner, state, version, payload, created_at, updated_at = row
    return StoredStudy(
        study_id=study_id,
        plan_id=plan_id,
        owner=owner,
        state=state,
        version=version,
        payload=_load(payload),
        created_at=created_at,
        updated_at=updated_at,
    )


def _stage(plan_id: str, row: tuple[Any, ...]) -> Stage:
    """The stage of a ``stages`` row (``position``: its place in its attempt, stored)."""
    attempt, position, gear, workflow, status, outcome, judgment, *times = row
    ended_at, progress_reported_at, decision_overdue_reported_at = times
    return Stage(
        plan_id=plan_id,
        attempt=attempt,
        gear=gear,
        workflow=workflow,
        status=StageStatus(status),
        outcome=_load(outcome),
        judgment=_load(judgment),
        ended_at=ended_at,
        progress_reported_at=progress_reported_at,
        decision_overdue_reported_at=decision_overdue_reported_at,
        position=position,
    )


class LoopStore:
    """All loop state in one SQLite file. Writes are atomic per ``transaction()``."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path).resolve()
        # autocommit: a statement outside ``transaction()`` commits by itself; the transactions
        # are explicit ``BEGIN IMMEDIATE`` so a concurrent store on the same file serializes
        # (``busy_timeout`` waits out another's write) instead of racing a read-then-write
        self._connection = sqlite3.connect(
            str(path), check_same_thread=False, isolation_level=None
        )
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 30000")
        # the connection may be shared across threads (``check_same_thread=False``): the open
        # transaction and its depth belong to one thread — the lock serializes writers, a block
        # opened on another thread waits rather than joining a unit it cannot see
        self._transaction_lock = threading.RLock()
        self._transaction_thread = None
        self._depth = 0
        self._migrate()

    def close(self) -> None:
        self._connection.close()

    @contextmanager
    def scoring(self, lock_digest: str) -> Iterator[None]:
        """Serialize one selection's private reads without holding the SQLite writer lock."""
        if self.in_transaction:
            raise ConflictError("evaluation_busy", "Score outside the calling transaction")
        # The caller has matched this digest to the stored approval. Use a sibling of
        # the database so all hosts opening the same store use the same lock.
        if len(lock_digest) != 64 or any(c not in "0123456789abcdef" for c in lock_digest):
            raise ConflictError("evaluation_mismatch", "Invalid lock digest")
        path = self._path.with_name(f"{self._path.name}.{lock_digest}.score.lock")
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    @property
    def in_transaction(self) -> bool:
        """Whether the calling thread already owns an uncommitted write transaction."""
        return bool(self._depth and self._transaction_thread is threading.current_thread())

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit everything written inside the block, or nothing if it raises — one
        ``BEGIN IMMEDIATE`` unit: it takes the write lock up front, so a read-then-write inside
        it (``_once``'s stored response, a study's CAS) cannot race a concurrent store on the
        same file. A block opened inside one joins the open unit — it never commits halfway
        through and a later raise still undoes its writes. Only the thread that began the unit
        may join it: a ``transaction()`` on another thread waits on ``_transaction_lock`` for
        the unit to end, then begins its own — the shared connection never interleaves two."""
        if self._depth and self._transaction_thread is threading.current_thread():
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        with self._transaction_lock:
            self._transaction_thread = threading.current_thread()
            self._connection.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield
            except BaseException:
                self._depth = 0
                self._transaction_thread = None
                self._connection.rollback()
                raise
            self._depth = 0
            self._transaction_thread = None
            self._connection.commit()

    @contextmanager
    def savepoint(self, name: str) -> Iterator[None]:
        """``name``'s undo point inside the open ``transaction()``: a raise rolls back only what
        the block wrote (a study's claimed decision survives a ``code.run`` that fails after it
        wrote the pending follow-up — nothing dangles)."""
        self._connection.execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            self._connection.execute(f"ROLLBACK TO SAVEPOINT {name}")
            self._connection.execute(f"RELEASE SAVEPOINT {name}")
            raise
        else:
            self._connection.execute(f"RELEASE SAVEPOINT {name}")

    def add_plan(self, plan: Plan) -> None:
        self._connection.execute(
            f"INSERT INTO plans ({_PLAN_COLUMNS}) VALUES ({', '.join('?' * 14)})",
            (
                plan.plan_id,
                _dump(plan.spec),
                plan.status.value,
                plan.reason,
                plan.created_at,
                plan.owner,
                plan.parent_plan_id,
                *_tracking(plan),
            ),
        )
        self._insert_revision(plan.plan_id, plan.revision, _dump(plan.spec), plan.created_at)

    def plan(self, plan_id: str) -> Plan:
        row = self._connection.execute(f"{_PLAN_QUERY} WHERE plan_id = ?", (plan_id,)).fetchone()
        if row is None:
            raise NotFoundError("unknown_plan", f"No plan {plan_id!r}", {"plan_id": plan_id})
        return _plan(row)

    def plans(self, owner: str | None = None) -> list[Plan]:
        """Every plan, or only ``owner``'s, oldest first."""
        query, parameters = _PLAN_QUERY, ()
        if owner is not None:
            query, parameters = f"{query} WHERE owner = ?", (owner,)
        rows = self._connection.execute(f"{query} ORDER BY created_at, plan_id", parameters)
        return [_plan(row) for row in rows]

    def plan_heads(self) -> list[tuple[str, str, str, float | None, int | None]]:
        """Every plan's id, status, reason, start time and latest revision, oldest first, of every owner:
        what tells whether a copy of a plan (the plan index) is current, without reading its spec."""
        rows = self._connection.execute(
            "SELECT plan_id, status, reason, started_at,"
            " (SELECT MAX(revision) FROM plan_revisions WHERE plan_revisions.plan_id = plans.plan_id)"
            " FROM plans ORDER BY created_at, plan_id"
        )
        return [tuple(row) for row in rows]

    def active_plans(self) -> list[Plan]:
        """Plans whose loop has not ended, of every owner, oldest first."""
        ended = [status.value for status in LoopStatus if status.terminal]
        rows = self._connection.execute(
            f"{_PLAN_QUERY} WHERE status NOT IN ({', '.join('?' * len(ended))})"
            " ORDER BY created_at, plan_id",
            ended,
        )
        return [_plan(row) for row in rows]

    def put_follow_up(self, plan_id: str, follow_up: StoredFollowUp) -> None:
        """Keep ``follow_up`` as ``plan_id``'s pending one, replacing any before it."""
        self._connection.execute(
            "INSERT OR REPLACE INTO follow_ups (plan_id, change, resolved, reason, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                plan_id,
                _dump(follow_up.change),
                _dump(follow_up.resolved),
                follow_up.reason,
                follow_up.created_at,
            ),
        )

    def follow_up(self, plan_id: str) -> StoredFollowUp | None:
        """``plan_id``'s pending follow-up, or None."""
        row = self._connection.execute(
            "SELECT change, resolved, reason, created_at FROM follow_ups WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
        if row is None:
            return None
        return StoredFollowUp(_load(row[0]), _load(row[1]), row[2], row[3])

    def delete_follow_up(self, plan_id: str) -> None:
        """Drop ``plan_id``'s pending follow-up (it was approved, or the plan closed)."""
        self._connection.execute("DELETE FROM follow_ups WHERE plan_id = ?", (plan_id,))

    def put_bundle(self, bundle: StoredBundle) -> None:
        """Keep ``bundle`` (a new one, or its changed status)."""
        self._connection.execute(
            "INSERT OR REPLACE INTO code_bundles (sha256, owner, purpose, status, author, reason, parent,"
            " uri, created_at, approved_at, promotion) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                bundle.sha256, bundle.owner, bundle.purpose, bundle.status, bundle.author, bundle.reason,
                bundle.parent, bundle.uri, bundle.created_at, bundle.approved_at, bundle.promotion,
            ),
        )

    def bundle(self, sha256: str) -> StoredBundle | None:
        """The bundle ``sha256``, or None."""
        row = self._connection.execute(
            "SELECT sha256, owner, purpose, status, author, reason, parent, uri, created_at, approved_at,"
            " promotion FROM code_bundles WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        return StoredBundle(*row) if row is not None else None

    def bundles(self, owner: str) -> list[StoredBundle]:
        """``owner``'s bundles, oldest first."""
        rows = self._connection.execute(
            "SELECT sha256, owner, purpose, status, author, reason, parent, uri, created_at, approved_at,"
            " promotion FROM code_bundles WHERE owner = ? ORDER BY created_at",
            (owner,),
        ).fetchall()
        return [StoredBundle(*row) for row in rows]

    def put_study(self, study: StoredStudy) -> None:
        """Keep ``study`` (a new row). The ``studies_active`` index refuses a second active study
        on its plan (``study_active``): the check the caller ran before stays enforced."""
        try:
            self._connection.execute(
                "INSERT INTO studies (study_id, plan_id, owner, state, version, payload,"
                " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    study.study_id, study.plan_id, study.owner, study.state, study.version,
                    _dump(study.payload), study.created_at, study.updated_at,
                ),
            )
        except sqlite3.IntegrityError:
            raise ConflictError(
                "study_active",
                f"Plan {study.plan_id} already has an active study",
                {"plan_id": study.plan_id},
            ) from None

    def study(self, study_id: str) -> StoredStudy | None:
        """The study ``study_id``, or None."""
        row = self._connection.execute(
            "SELECT study_id, plan_id, owner, state, version, payload, created_at, updated_at"
            " FROM studies WHERE study_id = ?",
            (study_id,),
        ).fetchone()
        return _study_row(row) if row is not None else None

    def studies(self, plan_id: str) -> list[StoredStudy]:
        """``plan_id``'s studies, active and ended, oldest first."""
        rows = self._connection.execute(
            "SELECT study_id, plan_id, owner, state, version, payload, created_at, updated_at"
            " FROM studies WHERE plan_id = ? ORDER BY created_at, rowid",
            (plan_id,),
        ).fetchall()
        return [_study_row(row) for row in rows]

    def active_study(self, plan_id: str) -> StoredStudy | None:
        """``plan_id``'s active study (one of ``STUDY_ACTIVE_STATES``), or None."""
        row = self._connection.execute(
            "SELECT study_id, plan_id, owner, state, version, payload, created_at, updated_at"
            f" FROM studies WHERE plan_id = ? AND state IN"
            f" ({', '.join('?' * len(STUDY_ACTIVE_STATES))})",
            (plan_id, *STUDY_ACTIVE_STATES),
        ).fetchone()
        return _study_row(row) if row is not None else None

    def update_study(self, study: StoredStudy, expected_version: int) -> bool:
        """Write ``study`` while its row is still at ``expected_version`` (the CAS every study
        mutation claims: a caller that read an older one cannot double-spend a decision or a
        trial). Whether the claim took."""
        cursor = self._connection.execute(
            "UPDATE studies SET state = ?, version = ?, payload = ?, updated_at = ?"
            " WHERE study_id = ? AND version = ?",
            (
                study.state, study.version, _dump(study.payload), study.updated_at,
                study.study_id, expected_version,
            ),
        )
        return cursor.rowcount == 1

    def supersede_proposed_studies(self, plan_id: str) -> None:
        """Mark ``plan_id``'s ``proposed`` studies ``superseded`` (a new proposal supersedes the
        preview): ended, so its ``studies_active`` slot frees, and kept as history."""
        self._connection.execute(
            "UPDATE studies SET state = 'superseded'"
            " WHERE plan_id = ? AND state = 'proposed'",
            (plan_id,),
        )

    def evaluation(self, study_id: str) -> dict[str, Any] | None:
        """``study_id``'s locked evaluation, or None — its preview, lock digest, lock time
        and, once it ran, its result and when it finished."""
        row = self._connection.execute(
            "SELECT preview, lock_digest, locked_at, result, finished_at"
            " FROM study_evaluations WHERE study_id = ?",
            (study_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "preview": _load(row[0]),
            "digest": row[1],
            "locked_at": row[2],
            "result": _load(row[3]),
            "finished_at": row[4],
        }

    def lock_evaluation(
        self,
        dataset_key: str,
        study_id: str,
        lock_digest: str,
        preview: dict[str, Any],
        now: float,
    ) -> None:
        """Claim ``dataset_key`` for ``study_id`` under ``lock_digest`` with its preview —
        one study per dataset, one dataset per study, one claim per digest:
        ``evaluation_locked`` when any is already taken."""
        try:
            self._connection.execute(
                "INSERT INTO study_evaluations"
                " (dataset_key, study_id, lock_digest, preview, locked_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (dataset_key, study_id, lock_digest, _dump(preview), now),
            )
        except sqlite3.IntegrityError:
            raise ConflictError(
                "evaluation_locked", "The study or evaluation set is already locked"
            ) from None

    def finish_evaluation(
        self, study_id: str, lock_digest: str, result: dict[str, Any], now: float
    ) -> None:
        """Record ``result`` on ``study_id``'s unfinished lock of exactly ``lock_digest`` —
        the CAS of the evaluation's one finish: ``evaluation_locked`` for a second finish,
        another digest's or none."""
        changed = self._connection.execute(
            "UPDATE study_evaluations SET result = ?, finished_at = ?"
            " WHERE study_id = ? AND lock_digest = ? AND result IS NULL",
            (_dump(result), now, study_id, lock_digest),
        )
        if changed.rowcount != 1:
            raise ConflictError("evaluation_locked", "No matching unfinished evaluation")

    def claim_replay(self, lock_digest: str, request_id: str, now: float) -> None:
        """Claim ``lock_digest``'s one replay for ``request_id`` — the lock must exist and a
        replay is claimed once: ``replay_claimed`` for a second claim or a missing lock."""
        try:
            self._connection.execute(
                "INSERT INTO study_replays (lock_digest, request_id, started_at)"
                " VALUES (?, ?, ?)",
                (lock_digest, request_id, now),
            )
        except sqlite3.IntegrityError:
            raise ConflictError(
                "replay_claimed", "Replay already claimed or lock missing"
            ) from None

    def replay(self, lock_digest: str) -> dict[str, Any] | None:
        """``lock_digest``'s replay, or None — the request that claimed it, when it started
        and, once it ran, its receipt and when it finished."""
        row = self._connection.execute(
            "SELECT request_id, started_at, receipt, finished_at"
            " FROM study_replays WHERE lock_digest = ?",
            (lock_digest,),
        ).fetchone()
        if row is None:
            return None
        return {
            "request_id": row[0],
            "started_at": row[1],
            "receipt": _load(row[2]),
            "finished_at": row[3],
        }

    def record_replay(
        self, lock_digest: str, request_id: str, receipt: dict[str, Any], now: float
    ) -> None:
        """Record ``receipt`` on ``lock_digest``'s pending replay of exactly ``request_id`` —
        the replay's one finish: ``replay_claimed`` for a second record, another request's
        or none."""
        changed = self._connection.execute(
            "UPDATE study_replays SET receipt = ?, finished_at = ?"
            " WHERE lock_digest = ? AND request_id = ? AND receipt IS NULL",
            (_dump(receipt), now, lock_digest, request_id),
        )
        if changed.rowcount != 1:
            raise ConflictError("replay_claimed", "No matching pending replay")

    def add_code_run(self, plan_id: str, sha256: str, created_at: float) -> None:
        """Record that ``plan_id`` ran bundle ``sha256``."""
        self._connection.execute(
            "INSERT INTO code_runs (plan_id, sha256, created_at) VALUES (?, ?, ?)",
            (plan_id, sha256, created_at),
        )

    def code_runs(self, plan_id: str) -> int:
        """How many bundle runs ``plan_id`` made."""
        return self._connection.execute(
            "SELECT COUNT(*) FROM code_runs WHERE plan_id = ?", (plan_id,)
        ).fetchone()[0]

    def add_revision(self, plan_id: str, spec: Mapping[str, Any], created_at: float) -> None:
        """Store ``spec`` as the plan's revision ``spec["revision"]`` and make it current.

        The current spec is also kept on the plan row, so loading a plan reads one row.
        """
        text = _dump(spec)
        self._insert_revision(plan_id, spec["revision"], text, created_at)
        self._connection.execute("UPDATE plans SET spec = ? WHERE plan_id = ?", (text, plan_id))

    def revision_summaries(self, plan_id: str) -> list[dict[str, Any]]:
        """Every revision's number, decision and time, oldest first (specs are not loaded)."""
        rows = self._connection.execute(
            "SELECT revision, json_extract(spec, '$.decision'), created_at FROM plan_revisions"
            " WHERE plan_id = ? ORDER BY revision",
            (plan_id,),
        ).fetchall()
        return [{"revision": row[0], "decision": _load(row[1]), "created_at": row[2]} for row in rows]

    def revision(self, plan_id: str, revision: int) -> Mapping[str, Any] | None:
        """The PlanSpec of one revision, or None if the plan has no such revision."""
        row = self._connection.execute(
            "SELECT spec FROM plan_revisions WHERE plan_id = ? AND revision = ?",
            (plan_id, revision),
        ).fetchone()
        return None if row is None else _load(row[0])

    def replaced_by(self, plan_id: str) -> str | None:
        """The plan that replaced ``plan_id`` (``replan``), if any."""
        row = self._connection.execute(
            "SELECT plan_id FROM plans WHERE parent_plan_id = ?", (plan_id,)
        ).fetchone()
        return None if row is None else row[0]

    def _insert_revision(self, plan_id: str, revision: int, spec: str, created_at: float) -> None:
        self._connection.execute(
            "INSERT INTO plan_revisions VALUES (?, ?, ?, ?)", (plan_id, revision, spec, created_at)
        )

    def update_plan(self, plan: Plan) -> None:
        """Store the plan's status, reason, start, lease, report times and automatic resume (not
        its spec)."""
        self._connection.execute(
            "UPDATE plans SET status = ?, reason = ?, started_at = ?, executor_id = ?,"
            " lease_until = ?, submitted_reported_at = ?, ended_reported_at = ?, auto_resume_at = ?,"
            " auto_resumes = ? WHERE plan_id = ?",
            (plan.status.value, plan.reason, *_tracking(plan), plan.plan_id),
        )

    def add_agent_run(self, run: AgentReport) -> None:
        self._connection.execute(
            "INSERT INTO agent_runs (plan_id, revision, agent, report, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (run.plan_id, run.revision, run.agent, run.report, run.created_at),
        )

    def agent_runs(self, plan_id: str, last: int) -> list[AgentReport]:
        """The plan's ``last`` agent reports, oldest first."""
        rows = self._connection.execute(
            "SELECT revision, agent, report, created_at FROM agent_runs WHERE plan_id = ?"
            " ORDER BY seq DESC LIMIT ?",
            (plan_id, last),
        ).fetchall()
        return [
            AgentReport(plan_id=plan_id, revision=row[0], agent=row[1], report=row[2], created_at=row[3])
            for row in reversed(rows)
        ]

    def add_command(self, command: PlanCommand) -> None:
        self._connection.execute(
            "INSERT INTO plan_commands (command_id, plan_id, kind, text, created_at, origin)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                command.command_id,
                command.plan_id,
                command.kind.value,
                command.text,
                command.created_at,
                _dump(command.origin),
            ),
        )

    def update_command(self, command: PlanCommand) -> None:
        """Store when the command was handled (with the report) and when the user was told."""
        self._connection.execute(
            "UPDATE plan_commands SET handled_at = ?, report = ?, reported_at = ? WHERE command_id = ?",
            (command.handled_at, command.report, command.reported_at, command.command_id),
        )

    def move_pending_commands(self, from_plan_id: str, to_plan_id: str) -> None:
        """Move the plan commands of ``from_plan_id`` not handled yet to ``to_plan_id``."""
        self._connection.execute(
            "UPDATE plan_commands SET plan_id = ? WHERE plan_id = ? AND handled_at IS NULL",
            (to_plan_id, from_plan_id),
        )

    def command(self, command_id: str) -> PlanCommand | None:
        rows = self._commands("WHERE command_id = ?", (command_id,))
        return rows[0] if rows else None

    def plan_commands(self, plan_id: str) -> list[PlanCommand]:
        """Every plan command of the plan, handled or not, oldest first."""
        return self._commands("WHERE plan_id = ?", (plan_id,))

    def pending_commands(self, plan_id: str | None = None) -> list[PlanCommand]:
        """Plan commands not handled yet, oldest first: the plan's, or every plan's."""
        if plan_id is None:
            return self._commands("WHERE handled_at IS NULL", ())
        return self._commands("WHERE handled_at IS NULL AND plan_id = ?", (plan_id,))

    def unreported_commands(self) -> list[PlanCommand]:
        """Handled plan commands the user was not told about yet, oldest first."""
        return self._commands("WHERE handled_at IS NOT NULL AND reported_at IS NULL", ())

    def _commands(self, where: str, parameters: tuple[Any, ...]) -> list[PlanCommand]:
        rows = self._connection.execute(
            "SELECT command_id, plan_id, kind, text, created_at, handled_at, report, reported_at, origin"
            f" FROM plan_commands {where} ORDER BY created_at, command_id",
            parameters,
        ).fetchall()
        return [
            PlanCommand(
                command_id=row[0],
                plan_id=row[1],
                kind=CommandKind(row[2]),
                text=row[3],
                created_at=row[4],
                handled_at=row[5],
                report=row[6],
                reported_at=row[7],
                origin=_load(row[8]),
            )
            for row in rows
        ]

    def add_attempt(self, attempt: Attempt) -> None:
        self._connection.execute(
            "INSERT INTO attempts (plan_id, number, revision, reason) VALUES (?, ?, ?, ?)",
            (attempt.plan_id, attempt.number, attempt.revision, attempt.reason),
        )

    def update_attempt_revision(self, plan_id: str, number: int, revision: int) -> None:
        """Set the revision attempt ``number`` runs under: a user's ``retry`` writes the raised
        budget in a new revision and points the attempt at it (its gears, and so its GPU cap,
        are read from that revision's spec)."""
        self._connection.execute(
            "UPDATE attempts SET revision = ? WHERE plan_id = ? AND number = ?",
            (revision, plan_id, number),
        )

    def attempts(self, plan_id: str) -> list[Attempt]:
        rows = self._connection.execute(
            "SELECT a.plan_id, a.number, a.revision, json_extract(r.spec, '$.gears'), a.reason"
            " FROM attempts a JOIN plan_revisions r"
            " ON r.plan_id = a.plan_id AND r.revision = a.revision"
            " WHERE a.plan_id = ? ORDER BY a.number",
            (plan_id,),
        ).fetchall()
        return [
            Attempt(plan_id=row[0], number=row[1], revision=row[2], gears=_load(row[3]), reason=row[4])
            for row in rows
        ]

    def add_stage(self, stage: Stage, step_names: tuple[str, ...]) -> None:
        """Store the stage at ``stage.position`` of its attempt with its steps, each under the id
        its job is submitted under (``<plan>.<attempt>.<stage>.<step>``, kept with the step from
        here on): the stage name is its gear's, suffixed with its position when the attempt ran
        that gear already (a task plan's follow-ups may)."""
        self._connection.execute(
            "INSERT INTO stages (plan_id, attempt, position, gear, workflow, status)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                stage.plan_id,
                stage.attempt,
                stage.position,
                stage.gear,
                stage.workflow,
                stage.status.value,
            ),
        )
        stage_id = f"{stage.plan_id}.{stage.attempt}.{stage.gear}"
        repeated = self._connection.execute(
            "SELECT 1 FROM stages WHERE plan_id = ? AND attempt = ? AND gear = ? AND position != ?",
            (stage.plan_id, stage.attempt, stage.gear, stage.position),
        ).fetchone()
        if repeated:
            stage_id += f"-{stage.position}"
        pending = StepStatus.PENDING.value
        self._connection.executemany(
            "INSERT INTO steps (plan_id, attempt, position, idx, gear, name, status, job_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    stage.plan_id,
                    stage.attempt,
                    stage.position,
                    index,
                    stage.gear,
                    name,
                    pending,
                    f"{stage_id}.{name}",
                )
                for index, name in enumerate(step_names)
            ],
        )

    def stages(self, plan_id: str) -> list[Stage]:
        """Every stage of the plan, in the order they started, each with its place in its attempt."""
        rows = self._connection.execute(
            "SELECT attempt, position, gear, workflow, status, outcome, judgment, ended_at,"
            " progress_reported_at, decision_overdue_reported_at FROM stages"
            " WHERE plan_id = ? ORDER BY seq",
            (plan_id,),
        ).fetchall()
        return [_stage(plan_id, row) for row in rows]

    def update_stage(self, stage: Stage) -> None:
        self._connection.execute(
            "UPDATE stages SET status = ?, outcome = ?, judgment = ?, ended_at = ?,"
            " progress_reported_at = ?, decision_overdue_reported_at = ?"
            " WHERE plan_id = ? AND attempt = ? AND position = ?",
            (
                stage.status.value,
                _dump(stage.outcome),
                _dump(stage.judgment),
                stage.ended_at,
                stage.progress_reported_at,
                stage.decision_overdue_reported_at,
                stage.plan_id,
                stage.attempt,
                stage.position,
            ),
        )

    def steps(self, stage: Stage) -> list[StepRecord]:
        rows = self._connection.execute(
            "SELECT idx, name, status, job, result, error, gpu_seconds, error_code, error_details,"
            " job_id FROM steps WHERE plan_id = ? AND attempt = ? AND position = ? ORDER BY idx",
            (stage.plan_id, stage.attempt, stage.position),
        ).fetchall()
        return [
            StepRecord(
                plan_id=stage.plan_id,
                attempt=stage.attempt,
                gear=stage.gear,
                index=row[0],
                name=row[1],
                status=StepStatus(row[2]),
                job_id=row[9],
                job=_load(row[3]),
                result=_load(row[4]),
                error=row[5],
                gpu_seconds=row[6],
                error_code=row[7],
                error_details=_load(row[8]),
                position=stage.position,
            )
            for row in rows
        ]

    def update_step(self, step: StepRecord) -> None:
        self._connection.execute(
            "UPDATE steps SET status = ?, job = ?, result = ?, error = ?, gpu_seconds = ?,"
            " error_code = ?, error_details = ?"
            " WHERE plan_id = ? AND attempt = ? AND position = ? AND idx = ?",
            (
                step.status.value,
                _dump(step.job),
                _dump(step.result),
                step.error,
                step.gpu_seconds,
                step.error_code,
                _dump(step.error_details),
                step.plan_id,
                step.attempt,
                step.position,
                step.index,
            ),
        )

    def gpu_seconds(self, plan_id: str, attempt: int | None = None) -> float:
        """GPU time charged so far to the plan, or to one of its attempts."""
        query = "SELECT COALESCE(SUM(gpu_seconds), 0) FROM steps WHERE plan_id = ?"
        if attempt is None:
            return self._connection.execute(query, (plan_id,)).fetchone()[0]
        return self._connection.execute(f"{query} AND attempt = ?", (plan_id, attempt)).fetchone()[0]

    def stored_response(self, owner: str, idempotency_key: str) -> StoredResponse | None:
        row = self._connection.execute(
            "SELECT action, fingerprint, response FROM idempotency_keys"
            " WHERE owner = ? AND idempotency_key = ?",
            (owner, idempotency_key),
        ).fetchone()
        return (
            None
            if row is None
            else StoredResponse(action=row[0], fingerprint=row[1], response=_load(row[2]))
        )

    def add_response(self, owner: str, idempotency_key: str, stored: StoredResponse) -> None:
        self._connection.execute(
            "INSERT INTO idempotency_keys VALUES (?, ?, ?, ?, ?)",
            (owner, idempotency_key, stored.action, stored.fingerprint, _dump(stored.response)),
        )

    def proposal(self, owner: str) -> Proposal | None:
        """The owner's plan proposal waiting for approval, if any."""
        row = self._connection.execute(
            "SELECT task, digest, draft, created_at, origin FROM proposals WHERE owner = ?",
            (owner,),
        ).fetchone()
        return (
            None
            if row is None
            else Proposal(_load(row[0]), row[1], _load(row[2]), row[3], _load(row[4]))
        )

    def put_proposal(self, owner: str, proposal: Proposal) -> None:
        """Store ``proposal`` as the owner's, replacing the one before."""
        self._connection.execute(
            "INSERT OR REPLACE INTO proposals VALUES (?, ?, ?, ?, ?, ?)",
            (
                owner,
                _dump(proposal.task),
                proposal.digest,
                _dump(proposal.draft),
                proposal.created_at,
                _dump(proposal.origin),
            ),
        )

    def delete_proposal(self, owner: str) -> None:
        self._connection.execute("DELETE FROM proposals WHERE owner = ?", (owner,))

    def put_draft(
        self, owner: str, digest: str, draft: Mapping[str, Any], created_at: float
    ) -> None:
        """Keep the completed draft of ``digest`` — the proposal of the same task carries its
        field classification and applied defaults forward (re-drafting the same task stores the
        newest classification)."""
        self._connection.execute(
            "INSERT OR REPLACE INTO drafts VALUES (?, ?, ?, ?)",
            (owner, digest, _dump(draft), created_at),
        )

    def stored_draft(self, owner: str, digest: str) -> Mapping[str, Any] | None:
        """The owner's stored draft of ``digest``, or None."""
        row = self._connection.execute(
            "SELECT draft FROM drafts WHERE owner = ? AND digest = ?",
            (owner, digest),
        ).fetchone()
        return None if row is None else _load(row[0])

    def stored_draft_by_id(
        self, owner: str, draft_id: str
    ) -> tuple[str, Mapping[str, Any]] | None:
        """The owner's stored draft named by ``draft_id`` — its ``(digest, draft)`` — or None
        (a draft belongs to its owner: another session's draft is None too)."""
        prefix = draft_id.removeprefix("draft-")
        if not prefix:
            return None
        row = self._connection.execute(
            "SELECT digest, draft FROM drafts WHERE owner = ? AND substr(digest, 1, ?) = ?",
            (owner, len(prefix), prefix),
        ).fetchone()
        return None if row is None else (row[0], _load(row[1]))

    def _migrate(self) -> None:
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise SchemaVersionError(
                "unsupported_store_version",
                f"Store schema {version} is newer than supported {SCHEMA_VERSION}",
            )
        if 0 < version < OLDEST_SUPPORTED:
            raise SchemaVersionError(
                "store_too_old",
                f"Store schema {version} predates the v0.1 release (schema {OLDEST_SUPPORTED}); "
                "start a new store",
            )
        if version < SCHEMA_VERSION:
            # Version n migrates with every step from n on; a new store gets the tables.
            script = _TABLES if version == 0 else "".join(_MIGRATIONS[version - OLDEST_SUPPORTED :])
            # executescript commits first, so the version is written inside the same script.
            self._connection.executescript(
                f"BEGIN;\n{script}\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;"
            )
