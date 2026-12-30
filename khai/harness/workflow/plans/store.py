# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans' part of the engine's SQLite database.

It shares the connection and the lock of the engine's store, so ``transaction`` covers both: what a plan says
and what the engine is to do about it change together. Each table has the fields of its record as columns.
"""

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, is_dataclass, replace
from enum import Enum
from typing import Any

from khai.core.errors import NotFoundError
from khai.core.workflow.names import CommandKind, PlanStatus, Reason
from khai.harness.workflow.plans.records import (
    AgentReport,
    Decision,
    Plan,
    PlanCommand,
    PlanLimits,
    Proposal,
    Question,
    Refusal,
    WrittenFile,
)
from khai.harness.workflow.store import WorkflowStore, dump, load

KEPT_REFUSALS = 50  # of each conversation, the newest


@dataclass(frozen=True)
class SavedResponse:
    """What a command with a request id returned the first time."""

    action: str
    fingerprint: str
    response: Any


class PlanStore:
    """The plans in the database of ``engine_store``."""

    def __init__(self, engine_store: WorkflowStore) -> None:
        self._engine = engine_store
        self.clock = engine_store.clock

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]:
        """Everything written inside is saved together, or nothing of it."""
        return self._engine.transaction()

    # ---- plans -------------------------------------------------------------------------------------------
    def add(self, plan: Plan) -> None:
        """Save a new plan."""
        self._insert("plans", vars(plan))

    def plan(self, plan_id: str) -> Plan:
        """The plan; ``NotFoundError`` for an unknown one."""
        rows = self._rows("SELECT * FROM plans WHERE plan_id = ?", plan_id)
        if not rows:
            raise NotFoundError("unknown_plan", f"There is no plan {plan_id}", {"plan_id": plan_id})
        return _plan(rows[0])

    def knows(self, plan_id: str) -> bool:
        """Whether there is such a plan."""
        return bool(self._rows("SELECT 1 FROM plans WHERE plan_id = ?", plan_id))

    def plans(self, owner: str | None = None, statuses: Iterable[PlanStatus] | None = None) -> list[Plan]:
        """The plans, oldest first: of one conversation, or in one of some states."""
        where, values = [], []
        if owner is not None:
            where.append("owner = ?")
            values.append(owner)
        if statuses is not None:
            wanted = [status.value for status in statuses]
            where.append(f"status IN ({_marks(wanted)})")
            values += wanted
        condition = f" WHERE {' AND '.join(where)}" if where else ""
        return [
            _plan(row)
            for row in self._rows(f"SELECT * FROM plans{condition} ORDER BY created_at, rowid", *values)
        ]

    def heads(self) -> list[tuple[Any, ...]]:
        """Every plan's id with what changes when the plan does, oldest first: its status, why, and its times.
        What was approved is not read, so this is quick."""
        rows = self._rows(
            "SELECT plan_id, status, reason, started_at, ended_at FROM plans ORDER BY created_at, rowid"
        )
        return [tuple(row) for row in rows]

    def update(self, plan_id: str, **changes: Any) -> Plan:
        """Change fields of a plan. ``since`` follows a new ``status`` by itself."""
        with self.transaction() as db:
            plan = self.plan(plan_id)
            if changes.get("status", plan.status) is not plan.status:
                changes.setdefault("since", self.clock())
            names = ", ".join(f"{name} = ?" for name in changes)
            values = [_column(value) for value in changes.values()]
            db.execute(f"UPDATE plans SET {names} WHERE plan_id = ?", (*values, plan_id))
            return self.plan(plan_id)

    def replaced_by(self, plan_id: str) -> str | None:
        """The plan that took this one's place."""
        rows = self._rows("SELECT plan_id FROM plans WHERE parent_plan_id = ?", plan_id)
        return rows[0]["plan_id"] if rows else None

    def earlier(self, plan_id: str) -> list[str]:
        """The plans that this one builds on, the nearest first: the one whose place it took, the one that it
        goes on from, and those that these build on. What they have done need not be done again
        (``WorkflowEngine``'s ``earlier_plans``)."""
        found = [plan_id]
        for one in found:  # it grows while it is read
            for row in self._rows("SELECT parent_plan_id, continues FROM plans WHERE plan_id = ?", one):
                found += [other for other in dict.fromkeys(row) if other is not None and other not in found]
        return found[1:]

    # ---- proposals ---------------------------------------------------------------------------------------
    def put_proposal(self, proposal: Proposal) -> None:
        """Keep a proposal; it takes the place of the one before in the same conversation."""
        self._insert("proposals", {**vars(proposal), "task": dump(proposal.task)}, "INSERT OR REPLACE")

    def proposal(self, owner: str) -> Proposal | None:
        """What waits for this conversation's approval."""
        rows = self._rows("SELECT * FROM proposals WHERE owner = ?", owner)
        return Proposal(**_fields(rows[0], "task", "draft", "origin", "replaces")) if rows else None

    def drop_proposal(self, owner: str) -> None:
        """Forget a proposal: it was approved, or the plan that it would change is gone."""
        with self.transaction() as db:
            db.execute("DELETE FROM proposals WHERE owner = ?", (owner,))

    # ---- workflow files ----------------------------------------------------------------------------------
    def add_file(self, file: WrittenFile) -> WrittenFile:
        """Keep a file that the supervisor gave to the compile step, right or wrong."""
        columns = {name: value for name, value in vars(file).items() if name != "seq"}
        return replace(file, seq=self._insert("files", columns))

    def files(self, plan_id: str) -> list[WrittenFile]:
        """Every file of a plan, oldest first."""
        rows = self._rows("SELECT * FROM files WHERE plan_id = ? ORDER BY seq", plan_id)
        found = [_fields(row, "lock", "problems", "notes") for row in rows]
        return [
            WrittenFile(**{**one, "problems": tuple(one["problems"]), "notes": tuple(one["notes"])})
            for one in found
        ]

    # ---- commands ----------------------------------------------------------------------------------------
    def add_command(self, command: PlanCommand) -> None:
        """Keep what the user wants of a plan, until it is handled."""
        self._insert("commands", vars(command))

    def commands(self, plan_id: str, *, pending: bool = False) -> list[PlanCommand]:
        """The commands about a plan, oldest first. ``pending``: only those that nobody has handled yet."""
        condition = " AND handled_at IS NULL" if pending else ""
        rows = self._rows(
            f"SELECT * FROM commands WHERE plan_id = ?{condition} ORDER BY created_at, rowid", plan_id
        )
        return [_command(row) for row in rows]

    def handle_command(self, command_id: str, report: str) -> PlanCommand:
        """Save what was done about a command. The first answer stands."""
        with self.transaction() as db:
            db.execute(
                "UPDATE commands SET handled_at = ?, report = ? WHERE command_id = ? AND handled_at IS NULL",
                (self.clock(), report, command_id),
            )
            rows = self._rows("SELECT * FROM commands WHERE command_id = ?", command_id)
        if not rows:
            raise NotFoundError(
                "unknown_command", f"There is no command {command_id}", {"command_id": command_id}
            )
        return _command(rows[0])

    def move_commands(self, plan_id: str, to_plan_id: str, keep: Sequence[str] = ()) -> None:
        """Hand the pending commands about a plan to the one that took its place, all but ``keep``."""
        with self.transaction() as db:
            db.execute(
                "UPDATE commands SET plan_id = ? WHERE plan_id = ? AND handled_at IS NULL"
                f" AND command_id NOT IN ({_marks(keep)})",
                (to_plan_id, plan_id, *keep),
            )

    # ---- questions to the user ---------------------------------------------------------------------------
    def add_question(self, question: Question) -> None:
        """Keep a question until the user has answered it."""
        self._insert("questions", vars(question))

    def questions(self, plan_id: str) -> list[Question]:
        """Every question about a plan, oldest first."""
        rows = self._rows("SELECT * FROM questions WHERE plan_id = ? ORDER BY asked_at, rowid", plan_id)
        found = [_fields(row, "settings") for row in rows]
        return [
            Question(**{**one, "agreed": None if one["agreed"] is None else bool(one["agreed"])})
            for one in found
        ]

    def answer(self, question_id: str, answer: str, agreed: bool) -> None:
        """Save the user's answer."""
        with self.transaction() as db:
            db.execute(
                "UPDATE questions SET answer = ?, agreed = ?, answered_at = ? WHERE question_id = ?",
                (answer, agreed, self.clock(), question_id),
            )

    # ---- what the user has to hear -----------------------------------------------------------------------
    def ends_to_tell(self) -> list[Plan]:
        """The plans that have ended without the user having been told, oldest first."""
        ended = [status.value for status in PlanStatus if status.ended]
        rows = self._rows(
            f"SELECT * FROM plans WHERE status IN ({_marks(ended)}) AND NOT EXISTS"
            " (SELECT 1 FROM told WHERE told.plan_id = plans.plan_id AND told.event = 'ended')"
            " ORDER BY ended_at, rowid",
            *ended,
        )
        return [_plan(row) for row in rows]

    def answers_to_tell(self) -> list[PlanCommand]:
        """The handled commands whose report the user has not been told, oldest first."""
        rows = self._rows(
            "SELECT * FROM commands WHERE handled_at IS NOT NULL AND NOT EXISTS (SELECT 1 FROM told WHERE"
            " told.plan_id = commands.plan_id AND told.event = 'handled' AND told.ref = commands.command_id)"
            " ORDER BY handled_at, rowid"
        )
        return [_command(row) for row in rows]

    def waiting_commands(self) -> list[PlanCommand]:
        """Every command that nobody has handled yet, oldest first."""
        rows = self._rows("SELECT * FROM commands WHERE handled_at IS NULL ORDER BY created_at, rowid")
        return [_command(row) for row in rows]

    def run_times(self, last: int) -> list[float]:
        """How long the ``last`` plans that ran to their end took, in seconds, the newest first."""
        to_the_end = (PlanStatus.CANDIDATE_FOUND, PlanStatus.EXHAUSTED, PlanStatus.COMPLETED)
        rows = self._rows(
            "SELECT ended_at - started_at - lost_seconds AS took FROM plans WHERE started_at IS NOT NULL"
            f" AND status IN ({_marks(to_the_end)}) ORDER BY created_at DESC, rowid DESC LIMIT ?",
            *(status.value for status in to_the_end),
            last,
        )
        return [row["took"] for row in rows]

    # ---- reports and messages ----------------------------------------------------------------------------
    def add_report(self, report: AgentReport) -> None:
        """Keep what an agent said."""
        self._insert("agent_reports", vars(report))

    def reports(self, plan_id: str, last: int) -> list[AgentReport]:
        """The last reports about a plan, oldest first."""
        rows = self._rows(
            "SELECT plan_id, agent, report, created_at, command_id FROM agent_reports WHERE plan_id = ?"
            " ORDER BY seq DESC LIMIT ?",
            plan_id,
            last,
        )
        return [AgentReport(**_fields(row)) for row in reversed(rows)]

    def tell(self, plan_id: str, event: str, ref: str = "") -> None:
        """Save that the user was told about an event of a plan."""
        columns = {"plan_id": plan_id, "event": event, "ref": ref, "at": self.clock()}
        self._insert("told", columns, "INSERT OR IGNORE")

    def told(self, plan_id: str) -> set[tuple[str, str]]:
        """What the user was told about a plan: each event with its ``ref``."""
        rows = self._rows("SELECT event, ref FROM told WHERE plan_id = ?", plan_id)
        return {(row["event"], row["ref"]) for row in rows}

    def forget_told(self, plan_id: str, event: str) -> None:
        """Let an event be told again: the plan was resumed, and ends once more."""
        with self.transaction() as db:
            db.execute("DELETE FROM told WHERE plan_id = ? AND event = ?", (plan_id, event))

    # ---- refused calls -----------------------------------------------------------------------------------
    def add_refusal(self, refusal: Refusal) -> None:
        """Keep why a call was refused. Of each conversation, the newest ``KEPT_REFUSALS`` stay."""
        with self.transaction() as db:
            self._insert("refusals", vars(refusal))
            db.execute(
                "DELETE FROM refusals WHERE owner = ? AND seq <= (SELECT seq FROM refusals WHERE owner = ?"
                " ORDER BY seq DESC LIMIT 1 OFFSET ?)",
                (refusal.owner, refusal.owner, KEPT_REFUSALS),
            )

    def refusals(self, owner: str, last: int, plan_id: str | None = None) -> list[Refusal]:
        """The last refused calls of a conversation, oldest first; with ``plan_id``, those about that plan."""
        condition, values = (" AND plan_id = ?", (plan_id,)) if plan_id else ("", ())
        rows = self._rows(
            "SELECT owner, action, code, message, details, arguments, created_at, plan_id FROM refusals"
            f" WHERE owner = ?{condition} ORDER BY seq DESC LIMIT ?",
            owner,
            *values,
            last,
        )
        return [Refusal(**_fields(row, "details", "arguments")) for row in reversed(rows)]

    # ---- request ids -------------------------------------------------------------------------------------
    def response(self, owner: str, request_id: str) -> SavedResponse | None:
        """What a command with this request id returned the first time."""
        rows = self._rows(
            "SELECT action, fingerprint, response FROM responses WHERE owner = ? AND request_id = ?",
            owner,
            request_id,
        )
        return SavedResponse(**_fields(rows[0], "response")) if rows else None

    def add_response(self, owner: str, request_id: str, saved: SavedResponse) -> None:
        """Keep the response of a command, in the transaction of what it changed."""
        columns = {**vars(saved), "response": dump(saved.response)}
        columns |= {"owner": owner, "request_id": request_id, "created_at": self.clock()}
        self._insert("responses", columns)

    # ---- helpers -----------------------------------------------------------------------------------------
    def _rows(self, query: str, *values: Any) -> list[sqlite3.Row]:
        with self._engine.reading() as db:
            return db.execute(query, values).fetchall()

    def _insert(self, table: str, columns: Mapping[str, Any], verb: str = "INSERT") -> int:
        with self.transaction() as db:
            return db.execute(
                f"{verb} INTO {table} ({', '.join(columns)}) VALUES ({_marks(columns)})",
                [_column(value) for value in columns.values()],
            ).lastrowid


def _marks(values: Iterable[Any]) -> str:
    return ", ".join("?" for _ in values)


def _column(value: Any) -> Any:
    """A value as its column holds it: a record, a mapping or a list as JSON, a name as its text."""
    if is_dataclass(value):
        return dump(asdict(value))
    if isinstance(value, (Mapping, list, tuple)):
        return dump(value)
    return value.value if isinstance(value, Enum) else value


def _fields(row: sqlite3.Row, *json_columns: str) -> dict[str, Any]:
    """A row by column, with the JSON columns read."""
    return {name: load(row[name]) if name in json_columns else row[name] for name in row.keys()}


def _plan(row: sqlite3.Row) -> Plan:
    one = _fields(row, "spec", "limits", "servers", "settings", "prepared", "decision", "delivery")
    one["status"], one["limits"] = PlanStatus(one["status"]), PlanLimits(**one["limits"])
    if one["decision"] is not None:
        one["decision"] = _decision(one["decision"])
    return Plan(**one)


def _decision(saved: Mapping[str, Any]) -> Decision:
    status, limit = saved["status"], saved.get("limit")
    names = {"status": PlanStatus(status) if status else None, "limit": Reason(limit) if limit else None}
    return Decision(**{**saved, **names})


def _command(row: sqlite3.Row) -> PlanCommand:
    one = _fields(row, "origin")
    return PlanCommand(**{**one, "kind": CommandKind(one["kind"])})


__all__ = ["PlanStore", "SavedResponse"]
