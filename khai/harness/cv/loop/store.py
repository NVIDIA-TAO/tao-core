# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SQLite persistence for plans, attempts, stages, steps, agent reports, plan commands, the plan
proposal waiting for each owner's approval and the responses stored under idempotency keys.

Plans and idempotency keys belong to an owner, so callers sharing one store never see or reuse
each other's.
"""

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.errors import NotFoundError, SchemaVersionError
from khai.harness.cv.loop.records import (
    AgentReport,
    Attempt,
    CommandKind,
    LoopStatus,
    Plan,
    PlanCommand,
    Segment,
    Stage,
    StageStatus,
    StepRecord,
    StepStatus,
)
from khai.harness.cv.report.plan_index import PastPlan
from khai.harness.cv.targets import Gear

SCHEMA_VERSION = 14

_REVISIONS_TABLE = """
CREATE TABLE plan_revisions (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), revision INTEGER NOT NULL,
    spec TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (plan_id, revision));
"""
# A plan can be replaced once: at most one plan names it as its parent.
_PARENT_INDEX = "CREATE UNIQUE INDEX plans_parent ON plans(parent_plan_id);"
_AGENT_RUNS_TABLE = """
CREATE TABLE agent_runs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    revision INTEGER NOT NULL, agent TEXT NOT NULL, report TEXT NOT NULL, created_at REAL NOT NULL);
"""

# ``origin`` (JSON): what the command came from (``PlanCommand.origin``).
_COMMANDS_TABLE = """
CREATE TABLE plan_commands (
    command_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id), kind TEXT NOT NULL,
    text TEXT NOT NULL, created_at REAL NOT NULL, handled_at REAL, report TEXT, reported_at REAL,
    origin TEXT);
CREATE INDEX plan_commands_plan ON plan_commands(plan_id);
"""

# The plan proposal waiting for the owner's approval: at most one per owner, replaced by the next;
# ``origin`` (JSON): what it came from (``Proposal.origin``).
_PROPOSALS_TABLE = """
CREATE TABLE proposals (
    owner TEXT PRIMARY KEY, task TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL,
    created_at REAL NOT NULL, origin TEXT);
"""

# The plan supervisor's workflow segments (``Segment``): unique by name within an attempt.
_SEGMENTS_TABLE = """
CREATE TABLE segments (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), idx INTEGER NOT NULL, attempt INTEGER NOT NULL,
    name TEXT NOT NULL, status TEXT NOT NULL, job TEXT NOT NULL, job_id TEXT NOT NULL,
    created_at REAL NOT NULL, digest TEXT, error_code TEXT, gpu_seconds REAL NOT NULL DEFAULT 0,
    ended_at REAL, PRIMARY KEY (plan_id, idx), UNIQUE (plan_id, attempt, name),
    FOREIGN KEY (plan_id, attempt) REFERENCES attempts(plan_id, number));
"""

_TABLES = f"""
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
    created_at REAL NOT NULL, owner TEXT NOT NULL, parent_plan_id TEXT, started_at REAL,
    executor_id TEXT, lease_until REAL, submitted_reported_at REAL, ended_reported_at REAL,
    auto_resume_at REAL, auto_resumes INTEGER NOT NULL DEFAULT 0);
{_PARENT_INDEX}
CREATE TABLE attempts (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), number INTEGER NOT NULL, revision INTEGER NOT NULL,
    reason TEXT NOT NULL, PRIMARY KEY (plan_id, number));
CREATE TABLE stages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, attempt INTEGER NOT NULL,
    gear TEXT NOT NULL, status TEXT NOT NULL, outcome TEXT, judgment TEXT, ended_at REAL,
    progress_reported_at REAL, decision_overdue_reported_at REAL,
    UNIQUE (plan_id, attempt, gear),
    FOREIGN KEY (plan_id, attempt) REFERENCES attempts(plan_id, number));
CREATE TABLE steps (
    plan_id TEXT NOT NULL, attempt INTEGER NOT NULL, gear TEXT NOT NULL, idx INTEGER NOT NULL,
    name TEXT NOT NULL, status TEXT NOT NULL, job TEXT, result TEXT, error TEXT,
    gpu_seconds REAL NOT NULL DEFAULT 0, error_code TEXT, error_details TEXT,
    PRIMARY KEY (plan_id, attempt, gear, idx),
    FOREIGN KEY (plan_id, attempt, gear) REFERENCES stages(plan_id, attempt, gear));
CREATE TABLE idempotency_keys (
    owner TEXT NOT NULL, idempotency_key TEXT NOT NULL, action TEXT NOT NULL,
    fingerprint TEXT NOT NULL, response TEXT NOT NULL, PRIMARY KEY (owner, idempotency_key));
{_REVISIONS_TABLE}{_AGENT_RUNS_TABLE}{_COMMANDS_TABLE}{_PROPOSALS_TABLE}{_SEGMENTS_TABLE}"""

# Version 1 had no plan links and stored only each plan's spec, which becomes its first revision.
_FROM_V1 = f"""
ALTER TABLE plans ADD COLUMN parent_plan_id TEXT;
{_PARENT_INDEX}
{_REVISIONS_TABLE}
INSERT INTO plan_revisions
    SELECT plan_id, COALESCE(json_extract(spec, '$.revision'), 1), spec, created_at FROM plans;
"""

# Version 2 PlanSpecs listed every project so far (``projects``) and capped them with
# ``scope.max_projects``. Version 3 describes only the current teacher, the last of that list, at
# the top level (its GPU hours as ``teacher_budget``) and caps teachers with ``scope.max_teachers``.
# Earlier teachers are kept with their attempts.
_LAST = "'$.projects[' || (json_array_length(spec, '$.projects') - 1) || ']'"
# The version 3 field and the version 2 project field it comes from; fixed, like the migration.
_V3_TEACHER = (
    ("model", "model"),
    ("recipe", "recipe"),
    ("datasets", "datasets"),
    ("kpi", "kpi"),
    ("data_gear", "data_gear"),
    ("model_gear", "model_gear"),
    ("teacher_budget", "budget"),
)
_TEACHER_PATHS = ",\n    ".join(
    f"'$.{field}', json(json_extract(spec, {_LAST} || '.{source}'))" for field, source in _V3_TEACHER
)
_FLAT_TEACHER = f"""
json_set(json_remove(spec, '$.projects', '$.scope.max_projects'),
    {_TEACHER_PATHS},
    '$.scope.max_teachers', json_extract(spec, '$.scope.max_projects'))"""
_FROM_V2 = f"""
UPDATE plans SET spec = {_FLAT_TEACHER} WHERE json_type(spec, '$.projects') = 'array';
UPDATE plan_revisions SET spec = {_FLAT_TEACHER} WHERE json_type(spec, '$.projects') = 'array';
"""

# Version 3 PlanSpecs held the current teacher's gears at the top level (and its GPU hours as
# ``teacher_budget``), and each attempt stored a copy of them. Version 4 groups them under
# ``gears``, and an attempt stores the number of the revision whose gears it runs: the revision
# whose ``propose`` decision started it, else revision 1.
_NESTED_GEARS = """
json_set(json_remove(spec, '$.model', '$.recipe', '$.datasets', '$.kpi', '$.data_gear',
                     '$.model_gear', '$.teacher_budget'),
    '$.gears', json_object(
        'model', json(json_extract(spec, '$.model')),
        'recipe', json(json_extract(spec, '$.recipe')),
        'datasets', json(json_extract(spec, '$.datasets')),
        'kpi', json(json_extract(spec, '$.kpi')),
        'data_gear', json(json_extract(spec, '$.data_gear')),
        'model_gear', json(json_extract(spec, '$.model_gear')),
        'budget', json(json_extract(spec, '$.teacher_budget'))))"""
_FROM_V3 = f"""
UPDATE plans SET spec = {_NESTED_GEARS} WHERE json_type(spec, '$.teacher_budget') IS NOT NULL;
UPDATE plan_revisions SET spec = {_NESTED_GEARS}
    WHERE json_type(spec, '$.teacher_budget') IS NOT NULL;
ALTER TABLE attempts ADD COLUMN revision INTEGER NOT NULL DEFAULT 1;
UPDATE attempts SET revision = COALESCE((
    SELECT r.revision FROM plan_revisions r
    WHERE r.plan_id = attempts.plan_id
      AND json_extract(r.spec, '$.decision.command') = 'propose'
      AND json_extract(r.spec, '$.decision.attempt') = attempts.number), 1);
ALTER TABLE attempts DROP COLUMN project;
"""

# Version 4 started a plan when it was created. Version 5 queues it until the plan executor starts
# it, leases it to one executor and records when the user was told it was submitted and ended.
# Existing plans count as started and reported, so nobody is told about them again.
_FROM_V4 = f"""
ALTER TABLE plans ADD COLUMN started_at REAL;
ALTER TABLE plans ADD COLUMN executor_id TEXT;
ALTER TABLE plans ADD COLUMN lease_until REAL;
ALTER TABLE plans ADD COLUMN submitted_reported_at REAL;
ALTER TABLE plans ADD COLUMN ended_reported_at REAL;
UPDATE plans SET started_at = created_at, submitted_reported_at = created_at;
UPDATE plans SET ended_reported_at = created_at
    WHERE status IN ('candidate_found', 'exhausted', 'stopped');
{_AGENT_RUNS_TABLE}"""

# Version 6 adds the users' commands about existing plans (change, stop) for the plan supervisor.
_FROM_V5 = """
CREATE TABLE plan_events (
    event_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id), kind TEXT NOT NULL,
    request TEXT NOT NULL, created_at REAL NOT NULL, handled_at REAL, report TEXT, reported_at REAL);
CREATE INDEX plan_events_plan ON plan_events(plan_id);
"""

# Version 7 names them plan commands (``command_id``, the user's ``text``), names the stored
# responses by idempotency key and action, and records a revision's decision under
# ``decision.action``.
_DECISION_ACTION = """
json_set(json_remove(spec, '$.decision.command'),
    '$.decision.action', json_extract(spec, '$.decision.command'))"""
_FROM_V6 = f"""
DROP INDEX plan_events_plan;
ALTER TABLE plan_events RENAME TO plan_commands;
ALTER TABLE plan_commands RENAME COLUMN event_id TO command_id;
ALTER TABLE plan_commands RENAME COLUMN request TO text;
CREATE INDEX plan_commands_plan ON plan_commands(plan_id);
ALTER TABLE requests RENAME TO idempotency_keys;
ALTER TABLE idempotency_keys RENAME COLUMN request_id TO idempotency_key;
ALTER TABLE idempotency_keys RENAME COLUMN tool TO action;
UPDATE plans SET spec = {_DECISION_ACTION} WHERE json_type(spec, '$.decision.command') IS NOT NULL;
UPDATE plan_revisions SET spec = {_DECISION_ACTION}
    WHERE json_type(spec, '$.decision.command') IS NOT NULL;
"""

# Version 8 records when a stage ended, when the user was told about it and when the user was told
# its decision is overdue. Stages that already ended count as reported, so nobody is told about them
# again.
_FROM_V7 = """
ALTER TABLE stages ADD COLUMN ended_at REAL;
ALTER TABLE stages ADD COLUMN progress_reported_at REAL;
ALTER TABLE stages ADD COLUMN decision_overdue_reported_at REAL;
UPDATE stages SET progress_reported_at = 0, decision_overdue_reported_at = 0
    WHERE status != 'running';
"""

# Version 9 keeps the plan proposal each owner has not approved yet.
_FROM_V8 = """
CREATE TABLE proposals (
    owner TEXT PRIMARY KEY, task TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL,
    created_at REAL NOT NULL);
"""

# Version 10 records a failed step's error code (``error_code``): a step whose worker failed its
# preflight check fails the plan. Earlier failed steps have none.
_FROM_V9 = """
ALTER TABLE steps ADD COLUMN error_code TEXT;
"""

# Version 11 records a failed step's error details (``error_details``, JSON): the evidence its error
# was raised with and what fixes it. Earlier failed steps have none.
_FROM_V10 = """
ALTER TABLE steps ADD COLUMN error_details TEXT;
"""

# Version 12 records when the plan scheduler resumes a failed plan by itself (``auto_resume_at``: its
# gap analysis was rate-limited by its VLM endpoint) and how often it did (``auto_resumes``).
_FROM_V11 = """
ALTER TABLE plans ADD COLUMN auto_resume_at REAL;
ALTER TABLE plans ADD COLUMN auto_resumes INTEGER NOT NULL DEFAULT 0;
"""

# Version 13 records what each proposal and plan command came from (``origin``, JSON: the user's request
# of the turn that made it and, for a proposal, the intent Intake handed the CV agent). Earlier ones have
# none.
_FROM_V12 = """
ALTER TABLE proposals ADD COLUMN origin TEXT;
ALTER TABLE plan_commands ADD COLUMN origin TEXT;
"""

# Version 14 records the plan supervisor's workflow segments.
_FROM_V13 = _SEGMENTS_TABLE

# The migration from each version to the next, from version 1.
_MIGRATIONS = (
    _FROM_V1, _FROM_V2, _FROM_V3, _FROM_V4, _FROM_V5, _FROM_V6, _FROM_V7, _FROM_V8, _FROM_V9, _FROM_V10,
    _FROM_V11, _FROM_V12, _FROM_V13,
)


@dataclass(frozen=True)
class StoredResponse:
    """The first response of a write action, stored under its idempotency key."""

    action: str
    fingerprint: str
    response: Any


@dataclass(frozen=True)
class Proposal:
    """A plan waiting for the owner's approval: the partial TaskSpec as proposed, the digest of its
    completed task, the draft shown to the user (``task-draft``'s output) and what it came from
    (``origin``: the user's ``request`` of the turn that proposed it, ``{message_id, text}``, and the
    ``intent`` Intake handed the CV agent; None when not known)."""

    task: Any
    digest: str
    draft: Mapping[str, Any]
    created_at: float
    origin: Mapping[str, Any] | None = None


def _dump(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def _load(text: str | None) -> Any:
    return None if text is None else json.loads(text)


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


class LoopStore:
    """All loop state in one SQLite file. Writes are atomic per ``transaction()``."""

    def __init__(self, path: Path) -> None:
        self._connection = sqlite3.connect(str(path), check_same_thread=False)
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def close(self) -> None:
        self._connection.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit everything written inside the block, or nothing if it raises."""
        with self._connection:
            yield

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

    def past_plan(self, plan_id: str) -> PastPlan:
        """The plan as the plan index reads it; it ended when its last stage did."""
        plan = self.plan(plan_id)
        ends = [stage.ended_at for stage in self.stages(plan_id) if stage.ended_at is not None]
        return PastPlan(
            plan_id=plan.plan_id,
            owner=plan.owner,
            status=plan.status.value,
            reason=plan.reason,
            spec=plan.spec,
            parent_plan_id=plan.parent_plan_id,
            created_at=plan.created_at,
            started_at=plan.started_at,
            ended_at=max(ends) if plan.status.terminal and ends else None,
        )

    def active_plans(self) -> list[Plan]:
        """Plans whose loop has not ended, of every owner, oldest first."""
        ended = [status.value for status in LoopStatus if status.terminal]
        rows = self._connection.execute(
            f"{_PLAN_QUERY} WHERE status NOT IN ({', '.join('?' * len(ended))})"
            " ORDER BY created_at, plan_id",
            ended,
        )
        return [_plan(row) for row in rows]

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
        self._connection.execute(
            "INSERT INTO stages (plan_id, attempt, gear, status) VALUES (?, ?, ?, ?)",
            (stage.plan_id, stage.attempt, stage.gear.value, stage.status.value),
        )
        self._connection.executemany(
            "INSERT INTO steps (plan_id, attempt, gear, idx, name, status) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (stage.plan_id, stage.attempt, stage.gear.value, index, name, StepStatus.PENDING.value)
                for index, name in enumerate(step_names)
            ],
        )

    def stages(self, plan_id: str) -> list[Stage]:
        """Every stage of the plan, in the order they started."""
        rows = self._connection.execute(
            "SELECT attempt, gear, status, outcome, judgment, ended_at, progress_reported_at,"
            " decision_overdue_reported_at FROM stages WHERE plan_id = ? ORDER BY seq",
            (plan_id,),
        ).fetchall()
        return [
            Stage(
                plan_id=plan_id,
                attempt=row[0],
                gear=Gear(row[1]),
                status=StageStatus(row[2]),
                outcome=_load(row[3]),
                judgment=_load(row[4]),
                ended_at=row[5],
                progress_reported_at=row[6],
                decision_overdue_reported_at=row[7],
            )
            for row in rows
        ]

    def update_stage(self, stage: Stage) -> None:
        self._connection.execute(
            "UPDATE stages SET status = ?, outcome = ?, judgment = ?, ended_at = ?,"
            " progress_reported_at = ?, decision_overdue_reported_at = ?"
            " WHERE plan_id = ? AND attempt = ? AND gear = ?",
            (
                stage.status.value,
                _dump(stage.outcome),
                _dump(stage.judgment),
                stage.ended_at,
                stage.progress_reported_at,
                stage.decision_overdue_reported_at,
                stage.plan_id,
                stage.attempt,
                stage.gear.value,
            ),
        )

    def steps(self, stage: Stage) -> list[StepRecord]:
        rows = self._connection.execute(
            "SELECT idx, name, status, job, result, error, gpu_seconds, error_code, error_details"
            " FROM steps WHERE plan_id = ? AND attempt = ? AND gear = ? ORDER BY idx",
            (stage.plan_id, stage.attempt, stage.gear.value),
        ).fetchall()
        return [
            StepRecord(
                plan_id=stage.plan_id,
                attempt=stage.attempt,
                gear=stage.gear,
                index=row[0],
                name=row[1],
                status=StepStatus(row[2]),
                job=_load(row[3]),
                result=_load(row[4]),
                error=row[5],
                gpu_seconds=row[6],
                error_code=row[7],
                error_details=_load(row[8]),
            )
            for row in rows
        ]

    def update_step(self, step: StepRecord) -> None:
        self._connection.execute(
            "UPDATE steps SET status = ?, job = ?, result = ?, error = ?, gpu_seconds = ?,"
            " error_code = ?, error_details = ? WHERE plan_id = ? AND attempt = ? AND gear = ? AND idx = ?",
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
                step.gear.value,
                step.index,
            ),
        )

    def gpu_seconds(self, plan_id: str, attempt: int | None = None, gear: Gear | None = None) -> float:
        """GPU time charged so far to the plan's budget, or to one of its attempts: its Data Gear and Model
        Gear steps' and, for each attempt, the GPU time its last read segment measured
        (``Segment.gpu_seconds``: every segment of the attempt so far); with ``gear``, that gear's steps
        only (``Gear.BENCHMARK``: the benchmark scoring, which has its own allowance and is never charged
        to the plan's budget)."""
        where, attempts = ("", ()) if attempt is None else (" AND attempt = ?", (attempt,))
        steps = f"SELECT COALESCE(SUM(gpu_seconds), 0) FROM steps WHERE plan_id = ? AND gear {{}} ?{where}"
        if gear is not None:
            return self._connection.execute(steps.format("="), (plan_id, gear.value, *attempts)).fetchone()[0]
        segments = (
            "SELECT COALESCE(SUM(used), 0) FROM (SELECT MAX(gpu_seconds) AS used FROM segments"
            f" WHERE plan_id = ?{where} GROUP BY attempt)"
        )
        charged = self._connection.execute(steps.format("!="), (plan_id, Gear.BENCHMARK.value, *attempts))
        return charged.fetchone()[0] + self._connection.execute(segments, (plan_id, *attempts)).fetchone()[0]

    def add_segment(self, segment: Segment) -> None:
        self._connection.execute(
            "INSERT INTO segments (plan_id, idx, attempt, name, status, job, job_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                segment.plan_id,
                segment.index,
                segment.attempt,
                segment.name,
                segment.status.value,
                _dump(segment.job),
                segment.job_id,
                segment.created_at,
            ),
        )

    def update_segment(self, segment: Segment) -> None:
        """Save the segment's state, and its request (``job``: a resume's ``runtime_config`` changes it)."""
        self._connection.execute(
            "UPDATE segments SET status = ?, job = ?, digest = ?, error_code = ?, gpu_seconds = ?,"
            " ended_at = ? WHERE plan_id = ? AND idx = ?",
            (
                segment.status.value,
                _dump(segment.job),
                segment.digest,
                segment.error_code,
                segment.gpu_seconds,
                segment.ended_at,
                segment.plan_id,
                segment.index,
            ),
        )

    def segments(self, plan_id: str) -> list[Segment]:
        """Every segment of the plan, in the order they were run."""
        rows = self._connection.execute(
            "SELECT idx, attempt, name, status, job, job_id, created_at, digest, error_code, gpu_seconds,"
            " ended_at FROM segments WHERE plan_id = ? ORDER BY idx",
            (plan_id,),
        ).fetchall()
        return [
            Segment(
                plan_id=plan_id,
                index=row[0],
                attempt=row[1],
                name=row[2],
                status=StepStatus(row[3]),
                job=_load(row[4]),
                job_id=row[5],
                created_at=row[6],
                digest=row[7],
                error_code=row[8],
                gpu_seconds=row[9],
                ended_at=row[10],
            )
            for row in rows
        ]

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
            "SELECT task, digest, draft, created_at, origin FROM proposals WHERE owner = ?", (owner,)
        ).fetchone()
        if row is None:
            return None
        return Proposal(_load(row[0]), row[1], _load(row[2]), row[3], _load(row[4]))

    def put_proposal(self, owner: str, proposal: Proposal) -> None:
        """Store ``proposal`` as the owner's, replacing the one before."""
        self._connection.execute(
            "INSERT OR REPLACE INTO proposals (owner, task, digest, draft, created_at, origin)"
            " VALUES (?, ?, ?, ?, ?, ?)",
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

    def _migrate(self) -> None:
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise SchemaVersionError(
                "unsupported_store_version",
                f"Store schema {version} is newer than supported {SCHEMA_VERSION}",
            )
        if version < SCHEMA_VERSION:
            # Version n migrates with every step from n on; a new store gets the tables.
            script = _TABLES if version == 0 else "".join(_MIGRATIONS[version - 1 :])
            # executescript commits first, so the version is written inside the same script.
            self._connection.executescript(
                f"BEGIN;\n{script}\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;"
            )
