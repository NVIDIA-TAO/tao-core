# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's part of its SQLite database: workflow runs and their versions, every try of every step, the
rounds of the loop, the booked GPUs and the events.

One process owns the file; its threads share one connection behind a lock. Every method is one transaction,
or a part of the one that the caller holds (``transaction``). A run is driven by one driver at a time
(``driving``), so only bookings are ever contested: two rows can never hold the same GPU of a worker,
whichever plans they belong to.
"""

import fcntl
import json
import sqlite3
import threading
import time
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.errors import ConflictError, NotFoundError, ProviderError, SchemaVersionError
from khai.core.workflow.names import Cause, RunState, StepState
from khai.harness.workflow.schema import MIGRATIONS, SCHEMA_VERSION, STATEMENTS

LOCKS_DIR = "locks"
# How a transaction begins, is undone and is saved: on its own, and inside another one
_OUTER = ("BEGIN IMMEDIATE", ("ROLLBACK",), "COMMIT")
_INNER = ("SAVEPOINT part", ("ROLLBACK TO part", "RELEASE part"), "RELEASE part")
MAIN, FINAL = "main", "final"  # the part of a file a step belongs to; ``final`` has its own GPU allowance


class RunBusy(RuntimeError):
    """Another driver holds the run."""


@dataclass(frozen=True)
class RunLimits:
    """What a run may use. ``gpu_seconds``: the GPU time of the whole plan, all its gears together.
    ``deadline``: Unix time. ``final_gpu_seconds``: the test set's own allowance, for the whole plan.
    ``gpus``: how many GPUs its steps may have at the same time. None: no limit."""

    gpu_seconds: float | None = None
    deadline: float | None = None
    final_gpu_seconds: float | None = None
    gpus: int | None = None


@dataclass(frozen=True)
class RunRecord:
    """One workflow run: one gear of a plan. ``detail`` says more about its state (the step that failed, what
    it waits for). ``handed``: what the gears before it handed on, by gear. ``delivered``: what this one hands
    on. ``stop_request``: a stop that was asked for and may not have happened yet. ``images``: the digest that
    stands for each image of the run, by the address in its file, as the first worker pulled it."""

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
    images: Mapping[str, str] = field(default_factory=dict)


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

    def folder(self, run_folder: Path) -> Path:
        """The folder of the try: ``steps/<step>/r<round>``, and ``try-2`` below it for the second one."""
        folder = run_folder / "steps" / self.step
        if self.round:
            folder /= f"r{self.round}"
        return folder / f"try-{self.attempt}" if self.attempt > 1 else folder


@dataclass(frozen=True)
class TryRecord:
    """One try of one step, as it is saved. ``request``: its inputs and settings. ``error``: ``cause``,
    ``message`` and ``details``. ``reused_from``: the try whose result it took over (the fields of its
    ``StepKey``); that one ran the program itself. ``uncertain``: the GPU time is a lower bound, because the
    worker lost track of a part of it."""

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
        with self.transaction() as db:
            saved = db.execute("SELECT * FROM runs WHERE run_id = ?", (new.run_id,)).fetchone()
            if saved is not None:
                first = db.execute(
                    "SELECT lock FROM versions WHERE run_id = ? AND version = 1", (new.run_id,)
                ).fetchone()
                if first["lock"] != dump(new.lock) or saved["plan_id"] != new.plan_id:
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
                    dump(vars(new.limits)),
                    dump(new.handed),
                    now,
                ),
            )
            self._add_version(db, new.run_id, 1, new.source, new.lock, "", now)
            return self._run(db, new.run_id)

    def run(self, run_id: str) -> RunRecord:
        """The run; ``NotFoundError`` for an unknown one."""
        with self.reading() as db:
            return self._run(db, run_id)

    def runs(self, plan_id: str) -> list[RunRecord]:
        """Every run of a plan, in the order of its gears."""
        with self.reading() as db:
            rows = db.execute("SELECT * FROM runs WHERE plan_id = ? ORDER BY number", (plan_id,))
            return [_run(row) for row in rows]

    def unfinished_runs(self) -> list[RunRecord]:
        """Every run a driver was working on when the gateway stopped, oldest first."""
        with self.reading() as db:
            rows = db.execute(
                "SELECT * FROM runs WHERE state = ? ORDER BY created_at", (RunState.RUNNING.value,)
            )
            return [_run(row) for row in rows]

    def update_run(self, run_id: str, **changes: Any) -> RunRecord:
        """Change fields of a run: ``state``, ``reason``, ``detail``, ``part``, ``limits``, ``handed``,
        ``delivered``, ``started_at``, ``ended_at``, ``images``."""
        columns = {name: _column(value) for name, value in changes.items()}
        with self.transaction() as db:
            self._run(db, run_id)
            assignments = ", ".join(f"{name} = ?" for name in columns)
            db.execute(f"UPDATE runs SET {assignments} WHERE run_id = ?", (*columns.values(), run_id))
            return self._run(db, run_id)

    def request_stop(self, run_id: str, reason: str) -> RunRecord:
        """Save that the run has to stop, before anything is stopped. The first request stands."""
        with self.transaction() as db:
            db.execute(
                "UPDATE runs SET stop_request = ? WHERE run_id = ? AND stop_request IS NULL", (reason, run_id)
            )
            return self._run(db, run_id)

    def clear_stop(self, run_id: str) -> RunRecord:
        """Forget a stop request that has been carried out, so that the run can go on."""
        with self.transaction() as db:
            db.execute("UPDATE runs SET stop_request = NULL WHERE run_id = ?", (run_id,))
            return self._run(db, run_id)

    def add_version(self, run_id: str, source: str, lock: Mapping[str, Any], note: str) -> int:
        """Save the next version of a run's workflow and make it the one that runs; its number."""
        with self.transaction() as db:
            version = self._run(db, run_id).version + 1
            self._add_version(db, run_id, version, source, lock, note, self.clock())
            db.execute("UPDATE runs SET version = ? WHERE run_id = ?", (version, run_id))
            return version

    def lock_document(self, run_id: str, version: int | None = None) -> Mapping[str, Any]:
        """The compiled workflow of a run: its newest version, or ``version``."""
        with self.reading() as db:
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
        with self.reading() as db:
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
        with self.reading() as db:
            rows = db.execute("SELECT * FROM step_tries WHERE run_id = ? ORDER BY rowid", (run_id,))
            return [_try(row) for row in rows]

    def last_try(self, run_id: str, step: str, round: int) -> TryRecord | None:
        """The newest try of one step in one round."""
        with self.reading() as db:
            row = db.execute(
                "SELECT * FROM step_tries WHERE run_id = ? AND step = ? AND round = ?"
                " ORDER BY attempt DESC LIMIT 1",
                (run_id, step, round),
            ).fetchone()
            return _try(row) if row else None

    def save_try(self, record: TryRecord) -> None:
        """Save a try as it is now."""
        with self.transaction() as db:
            self._save_try(db, record)

    def use_time(self, key: StepKey, program_seconds: float, gpu_seconds: float) -> None:
        """Save how long a running try's program has run. The time never goes back."""
        with self.transaction() as db:
            db.execute(
                "UPDATE step_tries SET program_seconds = MAX(program_seconds, ?),"
                " gpu_seconds = MAX(gpu_seconds, ?)"
                " WHERE run_id = ? AND step = ? AND round = ? AND attempt = ?",
                (program_seconds, gpu_seconds, key.run_id, key.step, key.round, key.attempt),
            )

    def gpu_seconds(self, plan_id: str, part: str = MAIN) -> float:
        """The GPU time a plan has used so far, on all workers: finished and running steps."""
        with self.reading() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(t.gpu_seconds), 0) AS used FROM step_tries t JOIN runs r USING (run_id)"
                " WHERE r.plan_id = ? AND t.part = ?",
                (plan_id, part),
            ).fetchone()
            return row["used"]

    def saved_result(self, fingerprint: str, plan_ids: Iterable[str], own_plan: str) -> TryRecord | None:
        """The newest finished try of the same work: in ``own_plan``, or in another of ``plan_ids`` when its
        card lets other plans use it. What counted because a step failed (``on_error``) is no result."""
        plans = [own_plan, *(plan for plan in plan_ids if plan != own_plan)]
        with self.reading() as db:
            row = db.execute(
                "SELECT t.* FROM step_tries t JOIN runs r USING (run_id) WHERE t.fingerprint = ?"
                f" AND r.plan_id IN ({', '.join('?' * len(plans))})"
                " AND t.state = 'succeeded' AND t.error IS NULL"
                " AND (r.plan_id = ? OR t.reuse = 'always') AND t.reuse != 'never'"
                " ORDER BY r.plan_id = ? DESC, t.ended_at DESC LIMIT 1",
                (fingerprint, *plans, own_plan, own_plan),
            ).fetchone()
            return _try(row) if row else None

    def finished(self, plan_ids: Collection[str]) -> list[TryRecord]:
        """The finished tries of these plans whose results any other plan can take, each work once."""
        with self.reading() as db:
            rows = db.execute(
                "SELECT t.* FROM step_tries t JOIN runs r USING (run_id)"
                f" WHERE r.plan_id IN ({', '.join('?' * len(plan_ids))})"
                " AND t.state = 'succeeded' AND t.error IS NULL AND t.reuse = 'always'"
                " AND t.reused_from IS NULL GROUP BY t.fingerprint",
                tuple(plan_ids),
            )
            return [_try(row) for row in rows]

    def taken_over(self, plan_id: str) -> dict[str, list[TryRecord]]:
        """The tries of other plans whose results this plan has taken, by plan. Each of them ran its program
        itself."""
        found: dict[str, list[TryRecord]] = {}
        with self.reading() as db:
            sources = db.execute(
                "SELECT t.reused_from FROM step_tries t JOIN runs r USING (run_id) WHERE r.plan_id = ?"
                " AND t.reused_from IS NOT NULL GROUP BY t.reused_from ORDER BY MIN(t.rowid)",
                (plan_id,),
            ).fetchall()
            for source in sources:
                key = StepKey(**load(source["reused_from"]))
                row = db.execute(
                    "SELECT t.*, r.plan_id FROM step_tries t JOIN runs r USING (run_id)"
                    " WHERE t.run_id = ? AND t.step = ? AND t.round = ? AND t.attempt = ?",
                    (key.run_id, key.step, key.round, key.attempt),
                ).fetchone()
                if row["plan_id"] != plan_id:
                    found.setdefault(row["plan_id"], []).append(_try(row))
        return found

    # ---- rounds ------------------------------------------------------------------------------------------
    def rounds(self, run_id: str) -> list[RoundRecord]:
        """Every round that has started, in order."""
        with self.reading() as db:
            rows = db.execute("SELECT * FROM rounds WHERE run_id = ? ORDER BY round", (run_id,))
            return [
                RoundRecord(
                    round=row["round"],
                    state=row["state"],
                    variables=load(row["vars"]),
                    counts=json.loads(row["counts"]),
                    stop=load(row["stop"]),
                    started_at=row["started_at"],
                    ended_at=row["ended_at"],
                )
                for row in rows
            ]

    def save_round(self, run_id: str, record: RoundRecord) -> None:
        """Save a round as it is now."""
        with self.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO rounds"
                " (run_id, round, state, vars, counts, stop, started_at, ended_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    record.round,
                    record.state,
                    _column(record.variables),
                    dump(record.counts),
                    _column(record.stop),
                    record.started_at,
                    record.ended_at,
                ),
            )

    # ---- GPU bookings ------------------------------------------------------------------------------------
    def book(self, key: StepKey, worker_id: str, gpus: Iterable[int]) -> bool:
        """Book ``gpus`` of a worker for a try, all of them or none. False when one is booked already."""
        try:
            with self.transaction() as db:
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
        with self.transaction() as db:
            db.execute(
                "DELETE FROM bookings WHERE run_id = ? AND step = ? AND round = ? AND attempt = ?",
                (key.run_id, key.step, key.round, key.attempt),
            )

    def booked(self) -> dict[str, dict[int, StepKey]]:
        """Every booked GPU by worker, and the try that has it."""
        with self.reading() as db:
            found: dict[str, dict[int, StepKey]] = {}
            for row in db.execute("SELECT * FROM bookings"):
                key = StepKey(row["run_id"], row["step"], row["round"], row["attempt"])
                found.setdefault(row["worker_id"], {})[row["gpu"]] = key
            return found

    def busy_workers(self) -> dict[str, int]:
        """How many steps run on each worker now, with and without GPUs."""
        with self.reading() as db:
            rows = db.execute(
                "SELECT worker_id, COUNT(*) AS steps FROM step_tries"
                " WHERE state = ? AND worker_id IS NOT NULL GROUP BY worker_id",
                (StepState.RUNNING.value,),
            )
            return {row["worker_id"]: row["steps"] for row in rows}

    def release_ended(self) -> int:
        """Free every GPU whose step is not running any more (the gateway stopped between the two writes);
        how many."""
        with self.transaction() as db:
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
        with self.transaction() as db:
            return db.execute(
                "INSERT INTO events (run_id, kind, step, round, at, data) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, kind, step, round, self.clock(), dump(data)),
            ).lastrowid

    def events(self, run_id: str, after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        """The events of a run after number ``after``, oldest first."""
        with self.reading() as db:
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
        with self.transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise SchemaVersionError(
                    "unsupported_schema_version",
                    f"{self.path} was written by a newer KHAI (version {version}, this one reads"
                    f" {SCHEMA_VERSION})",
                )
            if version == SCHEMA_VERSION:
                return
            if version == 0:
                statements = STATEMENTS
            else:
                statements = [one for old in range(version, SCHEMA_VERSION) for one in MIGRATIONS[old]]
            for statement in statements:
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Save everything that is written inside, by this store or by the plans' one, or nothing of it. Other
        threads wait meanwhile, so do no slow work inside. Inside another one it is a part of that one."""
        with self._lock:
            inner = self._db.in_transaction  # the lock is held, so the outer one is this thread's
            begin, undo, save = _INNER if inner else _OUTER
            self._db.execute(begin)
            try:
                yield self._db
            except BaseException:
                for statement in undo:
                    self._db.execute(statement)
                raise
            self._db.execute(save)

    @contextmanager
    def reading(self) -> Iterator[sqlite3.Connection]:
        """The connection, for one reading query at a time."""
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
            (run_id, version, source, dump(lock), note, now),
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
                dump(record.gpus),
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


def copy_database(database: Path, target: Path) -> None:
    """Copy the database of a gateway, which may be running, to the new file ``target``. Nothing changes
    beside the original. Nothing happens when there is none; ``ProviderError`` when it cannot be read now."""
    if not database.is_file():
        return
    # Whoever has it open keeps the newest rows in a file beside it, and a reader shares that one. Beside a
    # closed database a reader would leave such files itself, in the way of a gateway with another account
    is_open = database.with_name(f"{database.name}-wal").exists()
    source = f"{database.absolute().as_uri()}?{'mode=ro' if is_open else 'immutable=1'}"
    try:
        with closing(sqlite3.connect(source, uri=True)) as original, closing(sqlite3.connect(target)) as copy:
            original.backup(copy)
    except sqlite3.Error as error:
        raise ProviderError("database_unreadable", f"{database} cannot be read now: {error}") from error


def dump(value: Any) -> str:
    """``value`` as a column holds it."""
    return json.dumps(value, sort_keys=False, separators=(",", ":"), allow_nan=False)


def load(text: str | None) -> Any:
    """The value of a column that ``dump`` wrote; None for an empty one."""
    return None if text is None else json.loads(text)


def _column(value: Any) -> Any:
    """A value as its column holds it: mappings and lists as JSON, names as text."""
    if isinstance(value, RunLimits):
        return dump(vars(value))
    if isinstance(value, (Mapping, list, tuple)):
        return dump(value)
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
        delivered=load(row["delivered"]),
        created_at=row["created_at"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        images=load(row["images"]) or {},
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
        reused_from=load(row["reused_from"]),
        request=load(row["request"]),
        outputs=load(row["outputs"]),
        error=load(row["error"]),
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
    "copy_database",
]
