# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture one filtered telemetry selection on disk and derive evidence-only report summaries."""

import json
import math
import sqlite3
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

from khai.apps.cli.client import GatewayError
from khai.core.contracts.telemetry import normalize_timestamp, utc_now
from khai.core.errors import ValidationError

GROUP_LIMIT = 200
_SELECTION_FIELDS = ("start", "end", "timezone", "filters")
_PROJECT = "compute.project.snapshot"
_JOB = "compute.job.snapshot"
_FAILURES = {"error", "failure", "failed", "rejected"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _number(value: Any) -> int | float | None:
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _io_error() -> GatewayError:
    return GatewayError(
        "telemetry_export_io", "Could not prepare the report; check destination, permissions and free space"
    )


def _invalid() -> GatewayError:
    return GatewayError("invalid_response", "Gateway returned an inconsistent telemetry snapshot")


class ReportSnapshot:
    """Spool records in a private temporary directory; keep report memory independent of record count.

    The gateway's high-water bound excludes new arrivals. Concurrent explicit deletion and producer
    collection gaps remain possible; this report describes only the records actually exported.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._temporary: tempfile.TemporaryDirectory | None = None
        self._db: sqlite3.Connection | None = None
        self._metadata: dict[str, Any] | None = None
        self._attempted = False

    def __enter__(self) -> "ReportSnapshot":
        if self._temporary is not None:
            raise RuntimeError("Snapshot is already open")
        self._temporary = tempfile.TemporaryDirectory(prefix=".khai-report-", dir=self._directory)
        try:
            self._db = sqlite3.connect(Path(self._temporary.name) / "snapshot.sqlite")
            self._db.execute("PRAGMA cache_size = -2048")
            self._db.execute("PRAGMA temp_store = FILE")
            self._db.executescript("""
                CREATE TABLE records (
                    sequence INTEGER PRIMARY KEY, identity TEXT UNIQUE NOT NULL,
                    occurred_at TEXT NOT NULL, event_name TEXT NOT NULL, category TEXT, outcome TEXT,
                    error INTEGER NOT NULL, model TEXT, input_tokens INTEGER, output_tokens INTEGER,
                    raw TEXT NOT NULL
                );
                CREATE INDEX record_names ON records(event_name, occurred_at, sequence);
                CREATE TABLE latest (
                    kind TEXT NOT NULL, identity TEXT NOT NULL, version INTEGER NOT NULL,
                    sequence INTEGER NOT NULL, state TEXT, execution_seconds REAL,
                    accounting_uncertain INTEGER NOT NULL, PRIMARY KEY(kind, identity)
                );
            """)
        except sqlite3.Error:
            self.close()
            raise _io_error() from None
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Remove the private spool, including after a failed fetch or failed export."""
        try:
            if self._db is not None:
                self._db.close()
        except sqlite3.Error:
            raise _io_error() from None
        finally:
            self._db = None
            if self._temporary is not None:
                self._temporary.cleanup()
                self._temporary = None

    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            raise RuntimeError("Snapshot is not open")
        return self._db

    @property
    def metadata(self) -> dict[str, Any]:
        """Versioned export metadata without gateway URLs, credentials or configuration."""
        if self._metadata is None:
            raise RuntimeError("Snapshot has not been captured")
        return self._metadata

    @property
    def summary(self) -> dict[str, Any]:
        """Facts derived solely from captured records; missing measurements remain unavailable."""
        return self.metadata["summary"]

    def capture(self, client: Any, selection: dict[str, Any]) -> None:
        """Fetch once using an immutable high-water mark; reject broken pagination without publishing."""
        if self._attempted:
            raise RuntimeError("A snapshot can only be captured once")
        self._attempted = True
        db = self._connection()
        selected = json.loads(_json({key: selection.get(key) for key in _SELECTION_FIELDS}))
        after, highwater, record_count, selected_range = 0, None, 0, None
        try:
            while True:
                page = client.telemetry_events(**selected, after=after, highwater=highwater, limit=500)
                if not isinstance(page, dict):
                    raise _invalid()
                bound = page.get("highwater")
                if type(bound) is not int or bound < 0 or (highwater is not None and bound != highwater):
                    raise _invalid()
                if highwater is None:
                    selected_range = page.get("range")
                elif page.get("range") != selected_range:
                    raise _invalid()
                highwater = bound
                records = page.get("records")
                if not isinstance(records, list) or len(records) > 500 or "next_cursor" not in page:
                    raise _invalid()
                previous = after
                for record in records:
                    if not isinstance(record, dict):
                        raise _invalid()
                    sequence = record.get("sequence")
                    if type(sequence) is not int or sequence <= previous or sequence > highwater:
                        raise _invalid()
                    self._add(record)
                    previous = sequence
                    record_count += 1
                cursor = page["next_cursor"]
                db.commit()
                if cursor is None:
                    break
                if type(cursor) is not int or cursor <= after or cursor != previous or cursor >= highwater:
                    raise _invalid()
                after = cursor
            self._metadata = {
                "schema_version": 1,
                "report_type": "khai.telemetry",
                "generated_at": utc_now(),
                "selection": selected,
                "range": selected_range,
                "highwater": highwater,
                "record_count": record_count,
                "coverage": "selected_records_only",
                "summary": self._summarize(),
            }
        except sqlite3.Error:
            self.close()
            raise _io_error() from None
        except BaseException:
            self.close()
            raise

    def _add(self, record: dict[str, Any]) -> None:
        try:
            event = record["event"]
            if not isinstance(event, dict):
                raise _invalid()
            attributes = event.get("attributes") or {}
            measurements = event.get("measurements") or {}
            scope = event["scope"]
            if (
                not isinstance(attributes, dict)
                or not isinstance(measurements, dict)
                or not isinstance(scope, dict)
            ):
                raise _invalid()
            event_name = event["event_name"]
            if not isinstance(event_name, str):
                raise _invalid()
            # Identity is scoped exactly as collector deduplication; repeated pages must not inflate totals.
            identity = [scope["user_id"], scope["workspace_id"], event.get("source_id"), event["event_id"]]
            timestamp = normalize_timestamp(event["occurred_at"])
            inputs, outputs = measurements.get("input_tokens"), measurements.get("output_tokens")
            if type(inputs) is not int or inputs < 0:
                inputs = None
            if type(outputs) is not int or outputs < 0:
                outputs = None
            outcome = event.get("outcome")
            self._connection().execute(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["sequence"],
                    _json(identity),
                    timestamp,
                    event_name,
                    event.get("category"),
                    outcome,
                    int(outcome in _FAILURES or bool(attributes.get("error_code"))),
                    attributes.get("model"),
                    inputs,
                    outputs,
                    _json(record),
                ),
            )
            if event_name in {_PROJECT, _JOB}:
                self._update_latest(record, event, attributes, measurements)
        except (KeyError, TypeError, ValueError, OverflowError, sqlite3.IntegrityError, ValidationError):
            raise _invalid() from None

    def _update_latest(self, record: dict, event: dict, attributes: dict, measurements: dict) -> None:
        version = measurements.get("state_version")
        if type(version) is not int or version < 0:
            return  # Preserve raw evidence, but do not pretend unversioned data is authoritative.
        if not event.get("plan_id") or not event.get("project_id"):
            return
        kind = "project" if event["event_name"] == _PROJECT else "job"
        if kind == "job" and (not event.get("run_id") or not event.get("job_id")):
            return
        scope = event["scope"]
        identity = [
            scope["user_id"],
            scope["workspace_id"],
            attributes.get("target_id") or event.get("source_id"),
            event["plan_id"],
            event["project_id"],
        ]
        if kind == "job":
            identity.extend([event["run_id"], event["job_id"]])
        self._connection().execute(
            """INSERT INTO latest VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(kind, identity) DO UPDATE SET version=excluded.version,
               sequence=excluded.sequence, state=excluded.state, execution_seconds=excluded.execution_seconds,
               accounting_uncertain=excluded.accounting_uncertain
               WHERE excluded.version > latest.version
                  OR (excluded.version = latest.version AND excluded.sequence > latest.sequence)""",
            (
                kind,
                _json(identity),
                version,
                record["sequence"],
                attributes.get("state") or event.get("outcome"),
                _number(measurements.get("gpu_execution_seconds")),
                int(attributes.get("accounting_uncertain") is True),
            ),
        )

    def _groups(self, column: str, *, where: str = "1", table: str = "records") -> tuple[list[dict], bool]:
        # All SQL identifiers and predicates come from fixed call sites, never from user filters.
        rows = (
            self._connection()
            .execute(
                f"SELECT {column}, COUNT(*) AS n FROM {table} WHERE {where} "
                f"GROUP BY {column} ORDER BY n DESC, {column} LIMIT ?",
                (GROUP_LIMIT + 1,),
            )
            .fetchall()
        )
        return (
            [{"name": name, "count": count} for name, count in rows[:GROUP_LIMIT]],
            len(rows) > GROUP_LIMIT,
        )

    def _summarize(self) -> dict[str, Any]:
        db = self._connection()
        count, start, end = db.execute(
            "SELECT COUNT(*), MIN(occurred_at), MAX(occurred_at) FROM records"
        ).fetchone()
        categories, cat_truncated = self._groups("category")
        outcomes, outcome_truncated = self._groups("outcome")
        turns, turn_truncated = self._groups("outcome", where="event_name='turn.completed'")
        models, model_truncated = self._groups("model", where="event_name='llm.call'")
        projects, project_truncated = self._groups("state", where="kind='project'", table="latest")
        jobs, job_truncated = self._groups("state", where="kind='job'", table="latest")
        llm_count, known_inputs, known_outputs, missing_inputs, missing_outputs = 0, 0, 0, 0, 0
        for inputs, outputs in db.execute(
            "SELECT input_tokens, output_tokens FROM records WHERE event_name='llm.call'"
        ):
            llm_count += 1
            known_inputs += inputs or 0
            known_outputs += outputs or 0
            missing_inputs += inputs is None
            missing_outputs += outputs is None
        project_count, job_count, gpu_known, gpu_missing, uncertain = 0, 0, 0.0, 0, 0
        for kind, seconds, accounting_uncertain in db.execute(
            "SELECT kind, execution_seconds, accounting_uncertain FROM latest"
        ):
            if kind == "job":
                job_count += 1
            else:
                project_count += 1
                gpu_known += seconds or 0
                gpu_missing += seconds is None
                uncertain += accounting_uncertain
        return {
            "event_count": count,
            "observed_range": {"start": start, "end": end},
            "category_counts": categories,
            "outcome_counts": outcomes,
            "group_limit": GROUP_LIMIT,
            "groups_truncated": any(
                (
                    cat_truncated,
                    outcome_truncated,
                    turn_truncated,
                    model_truncated,
                    project_truncated,
                    job_truncated,
                )
            ),
            "errors": {
                "count": db.execute("SELECT COUNT(*) FROM records WHERE error=1").fetchone()[0],
                "unknown_count": db.execute(
                    "SELECT COUNT(*) FROM records WHERE outcome='unknown'"
                ).fetchone()[0],
            },
            "turns": {
                "count": db.execute(
                    "SELECT COUNT(*) FROM records WHERE event_name='turn.completed'"
                ).fetchone()[0],
                "outcome_counts": turns,
            },
            "llm": {
                "call_count": llm_count,
                "input_tokens": known_inputs if llm_count and not missing_inputs else None,
                "output_tokens": known_outputs if llm_count and not missing_outputs else None,
                "known_input_tokens": known_inputs,
                "known_output_tokens": known_outputs,
                "calls_missing_input_tokens": missing_inputs,
                "calls_missing_output_tokens": missing_outputs,
                "model_counts": models,
                "models_truncated": model_truncated,
            },
            "execution": {
                "project_count": project_count,
                "job_count": job_count,
                "project_state_counts": projects,
                "job_state_counts": jobs,
                "gpu_execution_seconds": gpu_known
                if project_count and not gpu_missing and not uncertain
                else None,
                "known_gpu_execution_seconds": gpu_known,
                "projects_missing_execution_seconds": gpu_missing,
                "accounting_uncertain_projects": uncertain,
            },
            "resource_window_count": db.execute(
                "SELECT COUNT(*) FROM records WHERE event_name='resource.summary'"
            ).fetchone()[0],
            "deft_measurement_count": db.execute(
                "SELECT COUNT(*) FROM records WHERE event_name IN ('deft.metric', 'deft.baseline_metric')"
            ).fetchone()[0],
        }

    def records(
        self, *, event_names: tuple[str, ...] | None = None, limit: int | None = None, newest: bool = False
    ) -> Iterator[dict[str, Any]]:
        """Iterate unchanged captured records in insertion order, or latest occurrence first."""
        self.metadata  # Do not expose a partial capture.
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Limit must be a nonnegative integer")
        if event_names == ():
            return
        parameters: list[Any] = []
        predicate = "1"
        if event_names is not None:
            predicate = "event_name IN (" + ",".join("?" for _ in event_names) + ")"
            parameters.extend(event_names)
        order = "occurred_at DESC, sequence DESC" if newest else "sequence"
        query = f"SELECT raw FROM records WHERE {predicate} ORDER BY {order}"
        if limit is not None:
            query += " LIMIT ?"
            parameters.append(limit)
        try:
            for (raw,) in self._connection().execute(query, parameters):
                yield json.loads(raw)
        except sqlite3.Error:
            raise _io_error() from None

    def latest_records(self, event_name: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """Yield the highest-version captured Project/Job state for each full execution identity."""
        self.metadata
        if event_name not in {_PROJECT, _JOB}:
            raise ValueError("Expected a Project or Job snapshot event")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Limit must be a nonnegative integer")
        query = "SELECT records.raw FROM latest JOIN records USING(sequence) WHERE kind=? ORDER BY occurred_at DESC, sequence DESC"
        parameters: list[Any] = ["project" if event_name == _PROJECT else "job"]
        if limit is not None:
            query += " LIMIT ?"
            parameters.append(limit)
        try:
            for (raw,) in self._connection().execute(query, parameters):
                yield json.loads(raw)
        except sqlite3.Error:
            raise _io_error() from None

    def write_json(self, handle: TextIO) -> None:
        """Stream one JSON object containing metadata, summaries and every selected raw record."""
        metadata = self.metadata
        handle.write("{\n")
        for key, value in metadata.items():
            handle.write("  " + _json(key) + ": " + _json(value) + ",\n")
        handle.write('  "records": [\n')
        first = True
        for record in self.records():
            if not first:
                handle.write(",\n")
            handle.write("    " + _json(record))
            first = False
        handle.write("\n  ]\n}\n")
