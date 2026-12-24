# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's SQLite database: workflow runs and their versions, every try of every step, the rounds of the
loop, the booked GPUs and the events.

One process owns the file; its threads share one connection behind a lock. Every method is one transaction.
A run is driven by one driver at a time (``driving``), so only bookings are ever contested: two rows can never
hold the same GPU of a worker, whichever plans they belong to.
"""

import fcntl
import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.errors import ConflictError, NotFoundError, SchemaVersionError
from khai.core.workflow.names import Cause, RunState, StepState

SCHEMA_VERSION = 1
LOCKS_DIR = "locks"
MAIN, FINAL = "main", "final"  # the part of a file a step belongs to; ``final`` has its own GPU allowance

_TABLES = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL, gear TEXT NOT NULL, number INTEGER NOT NULL,
    state TEXT NOT NULL, reason TEXT, detail TEXT, part TEXT NOT NULL, version INTEGER NOT NULL,
    folder TEXT NOT NULL, limits TEXT NOT NULL, handed TEXT NOT NULL, stop_request TEXT,
    delivered TEXT, created_at REAL NOT NULL, started_at REAL, ended_at REAL,
    UNIQUE (plan_id, number));
CREATE TABLE versions (
    run_id TEXT NOT NULL REFERENCES runs(run_id), version INTEGER NOT NULL, source TEXT NOT NULL,
    lock TEXT NOT NULL, note TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (run_id, version));
CREATE TABLE step_tries (
    run_id TEXT NOT NULL REFERENCES runs(run_id), step TEXT NOT NULL, round INTEGER NOT NULL,
    attempt INTEGER NOT NULL, part TEXT NOT NULL, state TEXT NOT NULL, worker_id TEXT, gpus TEXT NOT NULL,
    fingerprint TEXT, reuse TEXT NOT NULL, reused_from TEXT, request TEXT, outputs TEXT, error TEXT,
    waiting_for TEXT, program_seconds REAL NOT NULL DEFAULT 0, gpu_seconds REAL NOT NULL DEFAULT 0,
    uncertain INTEGER NOT NULL DEFAULT 0, started_at REAL, ended_at REAL,
    PRIMARY KEY (run_id, step, round, attempt));
CREATE INDEX step_tries_fingerprint ON step_tries(fingerprint) WHERE state = 'succeeded';
CREATE TABLE rounds (
    run_id TEXT NOT NULL REFERENCES runs(run_id), round INTEGER NOT NULL, state TEXT NOT NULL,
    vars TEXT, counts TEXT NOT NULL, stop TEXT, started_at REAL NOT NULL, ended_at REAL,
    PRIMARY KEY (run_id, round));
CREATE TABLE bookings (
    worker_id TEXT NOT NULL, gpu INTEGER NOT NULL, run_id TEXT NOT NULL, step TEXT NOT NULL,
    round INTEGER NOT NULL, attempt INTEGER NOT NULL, since REAL NOT NULL, PRIMARY KEY (worker_id, gpu));
CREATE TABLE events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id),
    kind TEXT NOT NULL, step TEXT, round INTEGER, at REAL NOT NULL, data TEXT NOT NULL);
CREATE INDEX events_run ON events(run_id, seq);
"""


class RunBusy(RuntimeError):
    """Another driver holds the run."""


@dataclass(frozen=True)
class RunLimits:
    """What a run may use. ``gpu_seconds``: the GPU time of the whole plan, all its gears together.
    ``deadline``: Unix time. ``final_gpu_seconds``: the test set's own allowance, for the whole plan. None:
    no limit."""

    gpu_seconds: float | None = None
    deadline: float | None = None
    final_gpu_seconds: float | None = None


@dataclass(frozen=True)
class RunRecord:
    """One workflow run: one gear of a plan. ``detail`` says more about its state (the step that failed, what
    it waits for). ``handed``: what the gears before it handed on, by gear. ``delivered``: what this one hands
    on. ``stop_request``: a stop that was asked for and may not have happened yet."""

    run_id: str
    plan_id: str
    gear: str
    number: int
    state: RunState
    reason: str | None
    detail: Mapping[str, Any]
    part: str
    version: int
    folder: Path
    limits: RunLimits
    handed: Mapping[str, Any]
    stop_request: str | None
    delivered: Mapping[str, Any] | None
    created_at: float
    started_at: float | None
    ended_at: float | None


@dataclass(frozen=True)
class StepKey:
    """One try of one step: ``step`` is the full name (``rounds.mine``), ``round`` is 0 outside the loop."""

    run_id: str
    step: str
    round: int
    attempt: int

    def __str__(self) -> str:
        """The try in words, for logs and messages."""
        where = f", round {self.round}" if self.round else ""
        again = f", try {self.attempt}" if self.attempt > 1 else ""
        return f"{self.step}{where}{again}"


@dataclass(frozen=True)
class TryRecord:
    """One try of one step, as it is saved. ``request``: its inputs and settings. ``error``: ``cause``,
    ``message`` and ``details``. ``reused_from``: the try whose result it took over. ``uncertain``: the GPU
    time is a lower bound, because the worker lost track of a part of it."""

    key: StepKey
    part: str
    state: StepState
    worker_id: str | None = None
    gpus: tuple[int, ...] = ()
    fingerprint: str | None = None
    reuse: str = "always"
    reused_from: Mapping[str, Any] | None = None
    request: Mapping[str, Any] | None = None
    outputs: Mapping[str, Any] | None = None
    error: Mapping[str, Any] | None = None
    waiting_for: str | None = None
    program_seconds: float = 0.0
    gpu_seconds: float = 0.0
    uncertain: bool = False
    started_at: float | None = None
    ended_at: float | None = None

    @property
    def cause(self) -> Cause | None:
        """Why it failed, if it did."""
        return Cause(self.error["cause"]) if self.error else None


@dataclass(frozen=True)
class RoundRecord:
    """One round of the loop. ``state``: ``open``, ``done``, ``failed`` (left out) or ``stopped`` (a stop rule
    ended the loop in it). ``variables``: what it hands to the next round. ``counts``: for how many rounds in
    a row each ``in_a_row`` rule has held, by rule."""

    round: int
    state: str
    variables: Mapping[str, Any] | None
    counts: Mapping[str, int]
    stop: Mapping[str, Any] | None
    started_at: float
    ended_at: float | None = None


OPEN, DONE, FAILED_ROUND, STOPPED_ROUND = "open", "done", "failed", "stopped"


@dataclass(frozen=True)
class NewRun:
    """What ``create_run`` saves: ``source`` is the text of ``workflow.yaml``, ``lock`` the compiled file."""

    run_id: str
    plan_id: str
    gear: str
    number: int
    folder: Path
    source: str
    lock: Mapping[str, Any]
    limits: RunLimits = field(default_factory=RunLimits)
    handed: Mapping[str, Any] = field(default_factory=dict)


class WorkflowStore:
    """The database at ``path`` (made on first use)."""

    def __init__(self, path: str | Path, *, clock: Any = time.time) -> None:
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        for pragma in ("journal_mode = WAL", "foreign_keys = ON", "busy_timeout = 30000"):
            self._db.execute(f"PRAGMA {pragma}")
        self._prepare()

    def close(self) -> None:
        """Close the connection."""
        with self._lock:
            self._db.close()

    # ---- runs --------------------------------------------------------------------------------------------
    def create_run(self, new: NewRun) -> RunRecord:
        """Save a run with its first version. The same run again returns what is saved; a run id with other
        content is a ``ConflictError``."""
        with self._write() as db:
            saved = db.execute("SELECT * FROM runs WHERE run_id = ?", (new.run_id,)).fetchone()
            if saved is not None:
                first = db.execute(
                    "SELECT lock FROM versions WHERE run_id = ? AND version = 1", (new.run_id,)
                ).fetchone()
                if first["lock"] != _dump(new.lock) or saved["plan_id"] != new.plan_id:
                    raise ConflictError("run_conflict", f"The run {new.run_id} exists with another workflow")
                return _run(saved)
            now = self.clock()
            db.execute(
                "INSERT INTO runs (run_id, plan_id, gear, number, state, part, version, folder, limits,"
                " handed, detail, created_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, '{}', ?)",
                (
                    new.run_id,
                    new.plan_id,
                    new.gear,
                    new.number,
                    RunState.READY.value,
                    MAIN,
                    str(new.folder),
                    _dump(vars(new.limits)),
                    _dump(new.handed),
                    now,
                ),
            )
            self._add_version(db, new.run_id, 1, new.source, new.lock, "", now)
            return self._run(db, new.run_id)

    def run(self, run_id: str) -> RunRecord:
        """The run; ``NotFoundError`` for an unknown one."""
        with self._read() as db:
            return self._run(db, run_id)

    def runs(self, plan_id: str) -> list[RunRecord]:
        """Every run of a plan, in the order of its gears."""
        with self._read() as db:
            rows = db.execute("SELECT * FROM runs WHERE plan_id = ? ORDER BY number", (plan_id,))
            return [_run(row) for row in rows]

    def unfinished_runs(self) -> list[RunRecord]:
        """Every run a driver was working on when the gateway stopped, oldest first."""
        with self._read() as db:
            rows = db.execute(
                "SELECT * FROM runs WHERE state = ? ORDER BY created_at", (RunState.RUNNING.value,)
            )
            return [_run(row) for row in rows]

    def update_run(self, run_id: str, **changes: Any) -> RunRecord:
        """Change fields of a run: ``state``, ``reason``, ``detail``, ``part``, ``limits``, ``handed``,
        ``delivered``, ``started_at``, ``ended_at``."""
        columns = {name: _column(value) for name, value in changes.items()}
        with self._write() as db:
            self._run(db, run_id)
            assignments = ", ".join(f"{name} = ?" for name in columns)
            db.execute(f"UPDATE runs SET {assignments} WHERE run_id = ?", (*columns.values(), run_id))
            return self._run(db, run_id)

    def request_stop(self, run_id: str, reason: str) -> RunRecord:
        """Save that the run has to stop, before anything is stopped. The first request stands."""
        with self._write() as db:
            db.execute(
                "UPDATE runs SET stop_request = ? WHERE run_id = ? AND stop_request IS NULL", (reason, run_id)
            )
            return self._run(db, run_id)

    def clear_stop(self, run_id: str) -> RunRecord:
        """Forget a stop request that has been carried out, so that the run can go on."""
        with self._write() as db:
            db.execute("UPDATE runs SET stop_request = NULL WHERE run_id = ?", (run_id,))
            return self._run(db, run_id)

    def add_version(self, run_id: str, source: str, lock: Mapping[str, Any], note: str) -> int:
        """Save the next version of a run's workflow and make it the one that runs; its number."""
        with self._write() as db:
            version = self._run(db, run_id).version + 1
            self._add_version(db, run_id, version, source, lock, note, self.clock())
            db.execute("UPDATE runs SET version = ? WHERE run_id = ?", (version, run_id))
            return version

    def lock_document(self, run_id: str, version: int | None = None) -> Mapping[str, Any]:
        """The compiled workflow of a run: its newest version, or ``version``."""
        with self._read() as db:
            wanted = version or self._run(db, run_id).version
            row = db.execute(
                "SELECT lock FROM versions WHERE run_id = ? AND version = ?", (run_id, wanted)
            ).fetchone()
            if row is None:
                raise NotFoundError("unknown_version", f"The run {run_id} has no version {wanted}")
            return json.loads(row["lock"])

    def versions(self, run_id: str) -> list[dict[str, Any]]:
        """Every version of a run's workflow: ``version``, ``source`` (the file's text), ``note``,
        ``created_at``."""
        with self._read() as db:
            rows = db.execute(
                "SELECT version, source, note, created_at FROM versions WHERE run_id = ? ORDER BY version",
                (run_id,),
            )
            return [dict(row) for row in rows]

    @contextmanager
    def driving(self, run_id: str) -> Iterator[None]:
        """Hold the run, so that one driver works on it. ``RunBusy`` when another one does, in this process or
        in another."""
        folder = self.path.parent / LOCKS_DIR
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{run_id}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RunBusy(f"The run {run_id} is already being worked on") from None
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    # ---- tries -------------------------------------------------------------------------------------------
    def tries(self, run_id: str) -> list[TryRecord]:
        """Every try of every step of a run, in the order they started."""
        with self._read() as db:
            rows = db.execute("SELECT * FROM step_tries WHERE run_id = ? ORDER BY rowid", (run_id,))
            return [_try(row) for row in rows]

    def last_try(self, run_id: str, step: str, round: int) -> TryRecord | None:
        """The newest try of one step in one round."""
        with self._read() as db:
            row = db.execute(
                "SELECT * FROM step_tries WHERE run_id = ? AND step = ? AND round = ?"
                " ORDER BY attempt DESC LIMIT 1",
                (run_id, step, round),
            ).fetchone()
            return _try(row) if row else None

    def save_try(self, record: TryRecord) -> None:
        """Save a try as it is now."""
        with self._write() as db:
            self._save_try(db, record)

    def use_time(self, key: StepKey, program_seconds: float, gpu_seconds: float) -> None:
        """Save how long a running try's program has run. The time never goes back."""
        with self._write() as db:
            db.execute(
                "UPDATE step_tries SET program_seconds = MAX(program_seconds, ?),"
                " gpu_seconds = MAX(gpu_seconds, ?)"
                " WHERE run_id = ? AND step = ? AND round = ? AND attempt = ?",
                (program_seconds, gpu_seconds, key.run_id, key.step, key.round, key.attempt),
            )

    def gpu_seconds(self, plan_id: str, part: str = MAIN) -> float:
        """The GPU time a plan has used so far, on all workers: finished and running steps."""
        with self._read() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(t.gpu_seconds), 0) AS used FROM step_tries t JOIN runs r USING (run_id)"
                " WHERE r.plan_id = ? AND t.part = ?",
                (plan_id, part),
            ).fetchone()
            return row["used"]

    def saved_result(self, fingerprint: str, plan_ids: Iterable[str], own_plan: str) -> TryRecord | None:
        """The newest finished try of the same work: in ``own_plan``, or in another of ``plan_ids`` when its
        card lets other plans use it."""
        plans = [own_plan, *(plan for plan in plan_ids if plan != own_plan)]
        with self._read() as db:
            row = db.execute(
                "SELECT t.* FROM step_tries t JOIN runs r USING (run_id) WHERE t.fingerprint = ?"
                f" AND t.state = 'succeeded' AND r.plan_id IN ({', '.join('?' * len(plans))})"
                " AND (r.plan_id = ? OR t.reuse = 'always') AND t.reuse != 'never'"
                " ORDER BY r.plan_id = ? DESC, t.ended_at DESC LIMIT 1",
                (fingerprint, *plans, own_plan, own_plan),
            ).fetchone()
            return _try(row) if row else None

    # ---- rounds ------------------------------------------------------------------------------------------
    def rounds(self, run_id: str) -> list[RoundRecord]:
        """Every round that has started, in order."""
        with self._read() as db:
            rows = db.execute("SELECT * FROM rounds WHERE run_id = ? ORDER BY round", (run_id,))
            return [
                RoundRecord(
                    round=row["round"],
                    state=row["state"],
                    variables=_load(row["vars"]),
                    counts=json.loads(row["counts"]),
                    stop=_load(row["stop"]),
                    started_at=row["started_at"],
                    ended_at=row["ended_at"],
                )
                for row in rows
            ]

    def save_round(self, run_id: str, record: RoundRecord) -> None:
        """Save a round as it is now."""
        with self._write() as db:
            db.execute(
                "INSERT OR REPLACE INTO rounds"
                " (run_id, round, state, vars, counts, stop, started_at, ended_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    record.round,
                    record.state,
                    _column(record.variables),
                    _dump(record.counts),
                    _column(record.stop),
                    record.started_at,
                    record.ended_at,
                ),
            )

    # ---- GPU bookings ------------------------------------------------------------------------------------
    def book(self, key: StepKey, worker_id: str, gpus: Iterable[int]) -> bool:
        """Book ``gpus`` of a worker for a try, all of them or none. False when one is booked already."""
        try:
            with self._write() as db:
                db.executemany(
                    "INSERT INTO bookings (worker_id, gpu, run_id, step, round, attempt, since)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (worker_id, gpu, key.run_id, key.step, key.round, key.attempt, self.clock())
                        for gpu in gpus
                    ],
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def release(self, key: StepKey) -> None:
        """Free the GPUs a try has booked."""
        with self._write() as db:
            db.execute(
                "DELETE FROM bookings WHERE run_id = ? AND step = ? AND round = ? AND attempt = ?",
                (key.run_id, key.step, key.round, key.attempt),
            )

    def booked(self) -> dict[str, dict[int, StepKey]]:
        """Every booked GPU by worker, and the try that has it."""
        with self._read() as db:
            found: dict[str, dict[int, StepKey]] = {}
            for row in db.execute("SELECT * FROM bookings"):
                key = StepKey(row["run_id"], row["step"], row["round"], row["attempt"])
                found.setdefault(row["worker_id"], {})[row["gpu"]] = key
            return found

    def busy_workers(self) -> dict[str, int]:
        """How many steps run on each worker now, with and without GPUs."""
        with self._read() as db:
            rows = db.execute(
                "SELECT worker_id, COUNT(*) AS steps FROM step_tries"
                " WHERE state = ? AND worker_id IS NOT NULL GROUP BY worker_id",
                (StepState.RUNNING.value,),
            )
            return {row["worker_id"]: row["steps"] for row in rows}

    def release_ended(self) -> int:
        """Free every GPU whose step is not running any more (the gateway stopped between the two writes);
        how many."""
        with self._write() as db:
            return db.execute(
                "DELETE FROM bookings WHERE NOT EXISTS (SELECT 1 FROM step_tries t WHERE t.run_id ="
                " bookings.run_id AND t.step = bookings.step AND t.round = bookings.round"
                " AND t.attempt = bookings.attempt AND t.state = ?)",
                (StepState.RUNNING.value,),
            ).rowcount

    # ---- events ------------------------------------------------------------------------------------------
    def add_event(
        self, run_id: str, kind: str, *, step: str | None = None, round: int | None = None, **data: Any
    ) -> int:
        """Append one event; its number."""
        with self._write() as db:
            return db.execute(
                "INSERT INTO events (run_id, kind, step, round, at, data) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, kind, step, round, self.clock(), _dump(data)),
            ).lastrowid

    def events(self, run_id: str, after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        """The events of a run after number ``after``, oldest first."""
        with self._read() as db:
            rows = db.execute(
                "SELECT * FROM events WHERE run_id = ? AND seq > ? ORDER BY seq LIMIT ?",
                (run_id, after, limit),
            )
            return [
                {
                    "seq": row["seq"],
                    "kind": row["kind"],
                    "step": row["step"],
                    "round": row["round"],
                    "at": row["at"],
                    **json.loads(row["data"]),
                }
                for row in rows
            ]

    # ---- the database itself ------------------------------------------------------------------------------
    def _prepare(self) -> None:
        with self._write() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise SchemaVersionError(
                    "unsupported_schema_version",
                    f"{self.path} was written by a newer KHAI (version {version}, this one reads"
                    f" {SCHEMA_VERSION})",
                )
            if version == 0:
                for statement in _TABLES.split(";\n"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._db

    def _run(self, db: sqlite3.Connection, run_id: str) -> RunRecord:
        row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise NotFoundError("unknown_run", f"There is no workflow run {run_id}")
        return _run(row)

    @staticmethod
    def _add_version(
        db: sqlite3.Connection,
        run_id: str,
        version: int,
        source: str,
        lock: Mapping[str, Any],
        note: str,
        now: float,
    ) -> None:
        db.execute(
            "INSERT INTO versions (run_id, version, source, lock, note, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, version, source, _dump(lock), note, now),
        )

    @staticmethod
    def _save_try(db: sqlite3.Connection, record: TryRecord) -> None:
        key = record.key
        db.execute(
            "INSERT INTO step_tries (run_id, step, round, attempt, part, state, worker_id, gpus, fingerprint,"
            " reuse, reused_from, request, outputs, error, waiting_for, program_seconds, gpu_seconds,"
            " uncertain, started_at, ended_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (run_id, step, round, attempt) DO UPDATE SET part = excluded.part,"
            " state = excluded.state, worker_id = excluded.worker_id, gpus = excluded.gpus,"
            " fingerprint = excluded.fingerprint, reuse = excluded.reuse, reused_from = excluded.reused_from,"
            " request = excluded.request, outputs = excluded.outputs, error = excluded.error,"
            " waiting_for = excluded.waiting_for,"
            " program_seconds = MAX(program_seconds, excluded.program_seconds),"
            " gpu_seconds = MAX(gpu_seconds, excluded.gpu_seconds), uncertain = excluded.uncertain,"
            " started_at = excluded.started_at, ended_at = excluded.ended_at",
            (
                key.run_id,
                key.step,
                key.round,
                key.attempt,
                record.part,
                record.state.value,
                record.worker_id,
                _dump(record.gpus),
                record.fingerprint,
                record.reuse,
                _column(record.reused_from),
                _column(record.request),
                _column(record.outputs),
                _column(record.error),
                record.waiting_for,
                record.program_seconds,
                record.gpu_seconds,
                int(record.uncertain),
                record.started_at,
                record.ended_at,
            ),
        )


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=False, separators=(",", ":"), allow_nan=False)


def _load(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _column(value: Any) -> Any:
    """A value as its column holds it: mappings and lists as JSON, names as text."""
    if isinstance(value, RunLimits):
        return _dump(vars(value))
    if isinstance(value, (Mapping, list, tuple)):
        return _dump(value)
    return str(value) if isinstance(value, (Path, RunState, StepState)) else value


def _run(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        plan_id=row["plan_id"],
        gear=row["gear"],
        number=row["number"],
        state=RunState(row["state"]),
        reason=row["reason"],
        detail=json.loads(row["detail"] or "{}"),
        part=row["part"],
        version=row["version"],
        folder=Path(row["folder"]),
        limits=RunLimits(**json.loads(row["limits"])),
        handed=json.loads(row["handed"]),
        stop_request=row["stop_request"],
        delivered=_load(row["delivered"]),
        created_at=row["created_at"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
    )


def _try(row: sqlite3.Row) -> TryRecord:
    return TryRecord(
        key=StepKey(row["run_id"], row["step"], row["round"], row["attempt"]),
        part=row["part"],
        state=StepState(row["state"]),
        worker_id=row["worker_id"],
        gpus=tuple(json.loads(row["gpus"])),
        fingerprint=row["fingerprint"],
        reuse=row["reuse"],
        reused_from=_load(row["reused_from"]),
        request=_load(row["request"]),
        outputs=_load(row["outputs"]),
        error=_load(row["error"]),
        waiting_for=row["waiting_for"],
        program_seconds=row["program_seconds"],
        gpu_seconds=row["gpu_seconds"],
        uncertain=bool(row["uncertain"]),
        started_at=row["started_at"],
        ended_at=row["ended_at"],
    )


__all__ = [
    "DONE",
    "FAILED_ROUND",
    "FINAL",
    "MAIN",
    "NewRun",
    "OPEN",
    "RoundRecord",
    "RunBusy",
    "RunLimits",
    "RunRecord",
    "STOPPED_ROUND",
    "StepKey",
    "TryRecord",
    "WorkflowStore",
]
