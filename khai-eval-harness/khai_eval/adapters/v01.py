# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI v0.1: plan state from its loop store and results from the plan's delivery folder, both read-only.

Its REST API answers plan requests with "not implemented", and its chat answers are text without a flag for
"waiting for approval", so the harness reads the same store the gateway writes.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from khai_eval.adapters.base import Delivery, Plan
from khai_eval.errors import InfraError

FINISHED = frozenset({"candidate_found", "exhausted", "completed"})
BROKEN = frozenset({"stopped", "failed"})
# Step error codes (khai.core.cv.vocab.ErrorCode) that say the machine or a provider failed, not KHAI.
INFRA_CODES = frozenset({
    "disk_full", "job_killed", "vlm_rate_limited", "worker_accounting_unavailable", "worker_preflight_failed",
})
REPORT_SCHEMA = "khai.run-record."
PROXY_ROLE = "tuning"  # what a report calls the proxy set


class V01:
    def __init__(self, work: Path, database: Path) -> None:
        self._loop = work / "state" / "loop.sqlite"
        self._plans = work / "state" / "work"
        self._telemetry = database.with_name("telemetry.sqlite")

    def proposal(self, session_id: str) -> dict[str, Any] | None:
        """The task of the plan proposal waiting for this session's approval."""
        rows = self._rows(self._loop, "SELECT task FROM proposals WHERE owner = ?", (session_id,))
        return json.loads(rows[0][0]) if rows else None

    def plan(self, session_id: str) -> Plan | None:
        """The session's newest plan (a replan replaces the one before)."""
        rows = self._rows(
            self._loop,
            "SELECT plan_id, status, reason, auto_resume_at FROM plans WHERE owner = ?"
            " ORDER BY created_at DESC, rowid DESC LIMIT 1", (session_id,))
        if not rows:
            return None
        plan_id, status, reason, resume_at = rows[0]
        if status in FINISHED:
            return Plan(plan_id, status, ended=True)
        if status not in BROKEN or (status == "failed" and resume_at is not None):
            return Plan(plan_id, status, ended=False)
        failure = f"the plan {status}" + (f": {reason}" if reason else "")
        code = self._last_error(plan_id) if status == "failed" else None
        infra = code if code in INFRA_CODES else None
        return Plan(plan_id, status, True, failure, infra)

    def _last_error(self, plan_id: str) -> str | None:
        """The error code of the last failed step, or workflow segment: earlier ones were recovered from."""
        for table in ("steps", "segments"):
            rows = self._rows(self._loop, f"SELECT error_code FROM {table} WHERE plan_id = ?"
                                          " AND error_code IS NOT NULL ORDER BY rowid DESC LIMIT 1", (plan_id,))
            if rows:
                return rows[0][0]
        return None

    def delivery(self, plan_id: str) -> Delivery | None:
        """The final report and model file, or None while KHAI has not written them."""
        folder = self._plans / plan_id / "delivery"
        report = _document(folder / "report.json")
        header = report.get("header") or {}
        if header.get("record_state") != "final":
            return None
        version = header.get("schema_version") or report.get("schema_version")
        if not str(version).startswith(REPORT_SCHEMA):
            raise InfraError(f"report.json of {plan_id} has a schema this adapter does not know: {version!r}")
        model = (report.get("final") or {}).get("model") or {}
        checkpoint = folder / Path(model["file"]).name if model.get("file") else None
        return Delivery(
            checkpoint=checkpoint if checkpoint and checkpoint.exists() else None,
            checkpoint_sha256=model.get("sha256"), target_met=header.get("target_met"),
            proxy=_proxy(header.get("headline") or {}),
            gpu_hours=(report.get("cost") or {}).get("gpu_hours"),
            stop_case=(header.get("stop") or {}).get("case"), schema_version=version,
        )

    def tokens(self) -> int | None:
        """Input and output tokens of every model call the gateway made in this trial (its store is new for each
        trial). None when telemetry has none. Calls from inside gear containers are not in it."""
        rows = self._rows(self._telemetry, "SELECT payload FROM events WHERE event_name = 'llm.call'")
        counts = []
        for (payload,) in rows:
            measured = json.loads(payload).get("measurements") or {}
            counts += [measured[name] for name in ("input_tokens", "output_tokens") if measured.get(name) is not None]
        return sum(counts) if counts else None

    @staticmethod
    def _rows(path: Path, query: str, values: Sequence[Any] = ()) -> list[tuple]:
        if not path.is_file():
            return []
        try:
            with closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True, timeout=30)) as store:
                return store.execute(query, values).fetchall()
        except sqlite3.Error as error:
            if "no such table" in str(error):  # KHAI has not created it yet
                return []
            raise InfraError(f"{path.name} cannot be read: {error}") from None


def _proxy(headline: dict[str, Any]) -> dict[str, Any] | None:
    if headline.get("data_role") != PROXY_ROLE:
        return None
    return {name: headline.get(name) for name in ("metric", "start", "end", "target")}


def _document(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing, or being written
        return {}
    return found if isinstance(found, dict) else {}
