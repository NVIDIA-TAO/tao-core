# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-local durable host lease and conservative Project execution accounting."""

import math
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

from khai.core.errors import ProviderError, SchemaVersionError, ValidationError


class WorkerAccounting:
    """One time interval per GPU Job, independent of allocated GPU count.

    A stopped process cannot measure a completion timestamp. Recovery retains
    the interval until an observation bounds it and marks that estimate uncertain.
    SQLite transactions make repeat reconciliation and restart idempotent.
    """

    def __init__(self, path: Path, *, existing_history: bool = False) -> None:
        self.path = path
        if existing_history and not path.is_file():
            raise ProviderError(
                "worker_accounting_missing", "Existing execution history requires its accounting journal"
            )
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if (version == 1 and tables != {"clock", "intervals"}) or (
                version == 0 and (tables or existing_history)
            ):
                raise SchemaVersionError(
                    "incomplete_accounting_store", "Worker accounting schema is incomplete"
                )
            if version not in (0, 1):
                raise SchemaVersionError(
                    "unsupported_accounting_store", "Unsupported worker accounting schema"
                )
            db.execute("PRAGMA user_version=1")
            db.execute(
                "CREATE TABLE IF NOT EXISTS clock (id INTEGER PRIMARY KEY CHECK(id=1), "
                "high_water REAL NOT NULL, last_contact REAL NOT NULL, expired INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS intervals (job TEXT PRIMARY KEY, project TEXT NOT NULL, "
                "started REAL NOT NULL, ended REAL, uncertain INTEGER NOT NULL DEFAULT 0)"
            )
            # Project totals read one Project's intervals, not every interval the worker kept.
            db.execute("CREATE INDEX IF NOT EXISTS intervals_project ON intervals(project)")
            if existing_history and db.execute("SELECT id FROM clock WHERE id=1").fetchone() is None:
                raise ProviderError(
                    "worker_accounting_missing", "Existing execution history has no host deadline"
                )

    @contextmanager
    def _db(self):
        db = None
        try:
            db = sqlite3.connect(self.path, timeout=30)
            with db:
                yield db
        except sqlite3.Error:
            raise ProviderError(
                "worker_accounting_unavailable", "Worker accounting cannot be persisted"
            ) from None
        finally:
            if db is not None:
                db.close()

    @staticmethod
    def _valid_time(now: float) -> None:
        if type(now) not in (int, float) or not math.isfinite(now) or now < 0:
            raise ValidationError("invalid_worker_clock", "Worker clock must return a finite timestamp")

    def tick(self, now: float, *, recover: bool = False) -> tuple[float, float, bool]:
        """Advance durable accounting time and detect clock rollback."""
        self._valid_time(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT high_water,last_contact,expired FROM clock WHERE id=1").fetchone()
            if row is None:
                db.execute("INSERT INTO clock VALUES(1,?,?,0)", (now, now))
                row = (now, now, 0)
            if any(
                type(value) not in (float, int) or not math.isfinite(value) or value < 0
                for value in row[:2]
            ) or row[2] not in (0, 1):
                raise ProviderError("worker_accounting_corrupt", "Worker deadline evidence is invalid")
            if now < row[0]:
                # Wall-clock rollback cannot buy additional execution time.
                db.execute("UPDATE clock SET expired=1 WHERE id=1")
                db.execute("UPDATE intervals SET uncertain=1 WHERE ended IS NULL")
                row = (row[0], row[1], 1)
            now = max(now, row[0])
            db.execute("UPDATE clock SET high_water=? WHERE id=1", (now,))
            if recover:
                db.execute("UPDATE intervals SET uncertain=1 WHERE ended IS NULL")
            return now, row[1], bool(row[2])

    def contact(self, observed_at: float, timeout: float) -> None:
        """Persist a pong's observation time and latch gaps until Projects are fenced.

        Contact writes never wait for Docker or extend a lease to the time of a
        delayed write. The channel supplies observations in arrival order. An
        accounting tick may already have advanced high_water; that alone does
        not make an older observation evidence of wall-clock rollback.
        """
        self._valid_time(observed_at)
        self._valid_time(timeout)
        if timeout <= 0:
            raise ValidationError("invalid_worker_timeout", "Host timeout must be positive")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT high_water,last_contact,expired FROM clock WHERE id=1").fetchone()
            if row is None:
                raise ProviderError("worker_accounting_missing", "Host deadline evidence is missing")
            if any(
                type(value) not in (float, int) or not math.isfinite(value) or value < 0
                for value in row[:2]
            ) or row[2] not in (0, 1):
                raise ProviderError("worker_accounting_corrupt", "Worker deadline evidence is invalid")
            gap = observed_at - row[1]
            db.execute(
                "UPDATE clock SET last_contact=MAX(last_contact,?),expired=MAX(expired,?) WHERE id=1",
                (observed_at, int(gap < 0 or gap >= timeout)),
            )

    def acknowledge_expiry(self, contact: float, now: float, timeout: float) -> None:
        """Allow future Projects only after fencing and an unchanged fresh contact.

        Concurrent contacts can latch another gap while fences are persisted.
        Conditional clearing leaves such evidence for the next enforcement pass.
        Existing per-Project stop intents are never cleared here.
        """
        if 0 <= now - contact < timeout:
            with self._db() as db:
                db.execute(
                    "UPDATE clock SET expired=0 WHERE id=1 AND last_contact=? AND high_water<=?",
                    (contact, now),
                )

    def expire(self) -> None:
        """Latch host expiry until Project stop fences are durable."""
        with self._db() as db:
            db.execute("UPDATE clock SET expired=1 WHERE id=1")

    def begin(self, job: str, project: str, now: float) -> None:
        """Record the first GPU execution interval for a Job."""
        with self._db() as db:
            db.execute(
                "INSERT OR IGNORE INTO intervals(job,project,started) VALUES(?,?,?)", (job, project, now)
            )

    def finish(self, job: str, now: float, *, uncertain: bool = False) -> None:
        """Close a GPU interval once, preserving uncertain timing evidence."""
        with self._db() as db:
            db.execute(
                "UPDATE intervals SET ended=MAX(started,?),uncertain=MAX(uncertain,?) "
                "WHERE job=? AND ended IS NULL",
                (now, int(uncertain), job),
            )

    def forget_projects(self, projects: Iterable[str]) -> int:
        """Delete the intervals of Projects (``project_identity`` digests) whose plan was pruned
        from the worker journals; how many were deleted."""
        deleted = 0
        with self._db() as db:
            for project in projects:
                deleted += db.execute("DELETE FROM intervals WHERE project=?", (project,)).rowcount
        return deleted

    def require_interval(self, job: str) -> None:
        """Reject missing execution timing evidence during recovery."""
        with self._db() as db:
            if db.execute("SELECT job FROM intervals WHERE job=?", (job,)).fetchone() is None:
                raise ProviderError(
                    "worker_accounting_missing", "GPU execution interval evidence is missing"
                )

    def totals(self, project: str, now: float) -> tuple[float, bool]:
        """Return accumulated Project duration and whether any interval is uncertain."""
        with self._db() as db:
            rows = db.execute(
                "SELECT started,ended,uncertain FROM intervals WHERE project=?", (project,)
            ).fetchall()
        for start, end, uncertain in rows:
            if (
                type(start) not in (int, float)
                or not math.isfinite(start)
                or start < 0
                or (
                    end is not None
                    and (type(end) not in (int, float) or not math.isfinite(end) or end < start)
                )
                or uncertain not in (0, 1)
            ):
                raise ProviderError("worker_accounting_corrupt", "GPU interval evidence is invalid")
        return sum((max(0.0, (end if end is not None else now) - start) for start, end, _ in rows), 0.0), any(
            bool(uncertain) for _, _, uncertain in rows
        )

    def completed_interval(self, job: str) -> tuple[float, bool, float] | None:
        """Read a closed GPU execution interval for diagnostics without changing its accounting."""
        with self._db() as db:
            row = db.execute("SELECT started,ended,uncertain FROM intervals WHERE job=?", (job,)).fetchone()
        if row is None or row[1] is None:
            return None
        start, end, uncertain = row
        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or not math.isfinite(start)
            or not math.isfinite(end)
            or end < start
            or uncertain not in (0, 1)
        ):
            raise ProviderError("worker_accounting_corrupt", "GPU interval evidence is invalid")
        return end - start, bool(uncertain), end
