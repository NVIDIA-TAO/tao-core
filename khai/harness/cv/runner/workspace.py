# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's workspace on the harness host (SDD A.6 ``<workspace>/.khai/``; layout:
``khai.core.cv.runs``).

The runner runs on the host; its own state stays here, while every Job's data lives in the
ArtifactStore:

    <workspace>/
      objects/<sha256>                 local artifact cache, verified on every read (``runner.cache``)
      runs/<run_id>/run.json           run state (atomic replace)
      runs/<run_id>/events.jsonl       append-only RunEvents, ``seq`` increasing; read by cursor
      runs/<run_id>/control.json       pause / continue / cancel request (``Runner.pause``, ``cancel``)
                                       and the heartbeat of the process advancing the run
      runs/<run_id>/lock               one runner process per run
      keys/<sha256(key)>               idempotency key -> run id
      work/<run_id>/<step>/<attempt>/  step workspaces (``receipt.json``)
      work/<run_id>/operations/        Job submission intents (``runner.operations``)

Event pages are ``runner.engine.event_page`` events (at most ``limits.event_page``) in the CV defaults; a
composition root that needs other values passes ``defaults`` (``khai.core.cv.defaults``, loaded
by the composition root).
"""

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from khai.core.cv.runs import (
    CONTROL_FILE,
    EVENTS_FILE,
    EXPORT_MANIFEST_FILE,
    KEYS_DIR,
    KEYS_LOCK_FILE,
    LOCK_FILE,
    OBJECTS_DIR,
    RUN_FILE,
    RUNS_DIR,
    WORK_DIR,
    ControlRequest,
)
from khai.core.cv.validation import PENDING_PREFIX, atomic_json, canonical_json, digest
from khai.core.cv.vocab import IdPrefix, StepState, engine_event, event_type
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.ids import id_pattern, new_id
from khai.harness.cv.runner.cache import Fetch, ObjectStore, is_reference
from khai.harness.cv.runner.engine import RunBusy


class WorkspaceArtifacts(ObjectStore):
    """The workspace's artifact cache (``runner.cache.ObjectStore``), plus delivery export."""

    def export(self, value: Any, destination: str | Path) -> dict[str, Any]:
        """Copy a verified artifact graph into a new directory with rebased references and a manifest."""
        self.verify_tree(value)
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=False)
        target = WorkspaceArtifacts(destination / OBJECTS_DIR)
        memo = {}

        def copy(item):
            """``item`` with every reference copied into ``target`` and rebased onto the copy; a
            container artifact is rewritten with its own nested references rebased.
            """
            if is_reference(item):
                key = (item["uri"], item["sha256"], item["schema"])
                if key not in memo:
                    memo[key] = (
                        target.put_json(copy(self.read_json(item)), item["schema"])
                        if item["schema"] in self.CONTAINERS
                        else target.put_file(self.path(item), item["schema"])
                    )
                return memo[key]
            if isinstance(item, dict):
                return {k: copy(v) for k, v in item.items()}
            if isinstance(item, list):
                return [copy(v) for v in item]
            return item

        result = {"schema_version": SCHEMA_VERSION, "source_digest": digest(value), "value": copy(value)}
        atomic_json(destination / EXPORT_MANIFEST_FILE, result)
        return {
            "manifest": str(destination / EXPORT_MANIFEST_FILE),
            "objects": len(memo),
            "source_digest": result["source_digest"],
        }


class WorkspaceRunStore:
    """File-backed run state, the engine's ``runs``: ``run.json`` + append-only ``events.jsonl`` +
    ``control.json`` per run under ``root``, and the idempotency keys. ``defaults``: the CV defaults its
    event paging reads (shipped ones if omitted).
    """

    def __init__(
        self, root: str | Path, *, defaults: Mapping[str, Any], telemetry: TelemetryRecorder | None = None
    ) -> None:
        self._telemetry = telemetry
        self.root = Path(root).resolve()  # created on first write
        self.defaults = defaults

    def _dir(self, run_id: str) -> Path:
        """The run's folder ``runs/<run_id>``; ``ValueError`` for an id that is not a run id."""
        if not re.fullmatch(id_pattern(IdPrefix.RUN), run_id):
            raise ValueError("Invalid run ID")
        return self.root / RUNS_DIR / run_id

    def _key(self, key: str) -> Path:
        """The file ``keys/<sha256(key)>`` that holds the run id an idempotency key created."""
        return self.root / KEYS_DIR / hashlib.sha256(key.encode()).hexdigest()

    @contextmanager
    def _keys_locked(self) -> Iterator[None]:
        """Hold the idempotency keys' lock (blocking), so check-and-create is atomic across processes."""
        (self.root / KEYS_DIR).mkdir(parents=True, exist_ok=True)
        with (self.root / KEYS_DIR / KEYS_LOCK_FILE).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def create(self, value: Mapping[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        """Create a run; with ``idempotency_key`` the check-and-create is atomic across processes."""
        if idempotency_key is None:
            return self._create(value, None)
        with self._keys_locked():
            return self._create(value, idempotency_key)

    def _create(self, value: Mapping[str, Any], idempotency_key: str | None) -> dict[str, Any]:
        """The run ``idempotency_key`` already created (``ValueError`` when its graph digest or bindings
        differ from ``value``'s), else ``value`` saved as a new run with an id and an empty event log.
        """
        if idempotency_key is not None and self._key(idempotency_key).is_file():
            saved = self.get(self._key(idempotency_key).read_text().strip())
            if saved.get("graph_digest") != value.get("graph_digest") or saved.get(
                "bindings"
            ) != value.get("bindings"):
                raise ValueError("Idempotency key is bound to a different graph or binding")
            return saved
        value = {**value, "id": new_id(IdPrefix.RUN), "created_at": time.time()}
        directory = self._dir(value["id"])
        directory.mkdir(parents=True)
        (self.root / KEYS_DIR).mkdir(parents=True, exist_ok=True)
        atomic_json(directory / RUN_FILE, value)
        (directory / EVENTS_FILE).touch()
        if idempotency_key is not None:
            key = self._key(idempotency_key)
            # atomic, like ``atomic_json``: a reader of ``find`` sees the whole run id or no file,
            # never the empty file an open-and-write would expose mid-write
            handle, temporary = tempfile.mkstemp(dir=key.parent, prefix=PENDING_PREFIX)
            try:
                with os.fdopen(handle, "w") as file:
                    file.write(value["id"])
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(temporary, key)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return value

    def count(self) -> int:
        """How many runs are saved."""
        runs = self.root / RUNS_DIR
        return sum(1 for _ in runs.iterdir()) if runs.is_dir() else 0

    def find(self, idempotency_key: str) -> dict[str, Any] | None:
        """The run ``idempotency_key`` created, or None when it has created none yet."""
        key = self._key(idempotency_key)
        return self.get(key.read_text().strip()) if key.is_file() else None

    def get(self, run_id: str) -> dict[str, Any]:
        """The saved run ``run_id``; an unknown run fails."""
        path = self._dir(run_id) / RUN_FILE
        if not path.is_file():
            raise ValueError(f"Unknown run: {run_id}")
        return json.loads(path.read_text())

    def save(self, value: dict[str, Any], event: Mapping[str, Any]) -> None:
        """Commit run state, then append one contract RunEvent line
        (``khai.core.cv.schema.RunEvent``).
        """
        directory = self._dir(value["id"])
        if not (directory / RUN_FILE).is_file():
            raise ValueError("Unknown run")
        value["updated_at"] = time.time()
        atomic_json(directory / RUN_FILE, value)
        events = directory / EVENTS_FILE
        with events.open() as stream:
            sequence = sum(1 for _ in stream) + 1
        with events.open("a") as stream:
            decimals = self.defaults["display"]["seconds_decimals"]
            stream.write(canonical_json(_event_line(value, event, sequence, decimals)) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if self._telemetry is not None:
            self._telemetry.record(
                "deft.run_event",
                component="deft_runner",
                category="deft",
                event_id=f"deft:{value['id']}:{sequence}",
                occurred_at=datetime.fromtimestamp(value["updated_at"], timezone.utc).isoformat(),
                run_id=value["id"],
                outcome=str(value.get("status", "unknown")),
                attributes={"event_type": event_type(event["event"]), "step_id": event.get("step")},
                measurements={
                    "sequence": sequence,
                    "failed_steps": sum(
                        1
                        for step in value.get("steps", {}).values()
                        if step.get("status") == StepState.FAILED
                    ),
                },
            )

    def events(self, run_id: str, after: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
        """Engine view of the event log: ``{**payload, event, sequence, time}`` after ``after``."""
        limit = self.defaults["runner"]["engine"]["event_page"] if limit is None else limit
        if (
            type(after) is not int
            or after < 0
            or type(limit) is not int
            or not 1 <= limit <= self.defaults["limits"]["event_page"]
        ):
            raise ValueError("Invalid event cursor or limit")
        rows = []
        with (self._dir(run_id) / EVENTS_FILE).open() as stream:
            for raw in stream:
                line = json.loads(raw)
                if line["seq"] > after:
                    rows.append(
                        {
                            **line["payload"],
                            "event": engine_event(line["type"]),
                            "sequence": line["seq"],
                            "time": line["time"],
                        }
                    )
                    if len(rows) == limit:
                        break
        return rows

    def control(self, run_id: str, request: str | None = None) -> dict[str, Any]:
        """Read (and with ``request``, set) the run's control request. An independent file, so a
        running runner cannot overwrite another caller's request.
        """
        self.get(run_id)
        if request is not None and request not in set(ControlRequest):
            raise ValueError("Unknown run control request")
        path = self._dir(run_id) / CONTROL_FILE
        state = (
            json.loads(path.read_text())
            if path.is_file()
            else {"request": ControlRequest.CONTINUE.value, "heartbeat": None, "owner_pid": None}
        )
        if request is not None:
            state["request"] = request
            atomic_json(path, state)
        return state

    def heartbeat(self, run_id: str) -> None:
        """Record that this process is advancing the run, now."""
        self._write_heartbeat(run_id, os.getpid())

    def release_heartbeat(self, run_id: str) -> None:
        """Record a last heartbeat with no owner: no process is advancing the run any more."""
        self._write_heartbeat(run_id, None)

    def _write_heartbeat(self, run_id: str, owner_pid: int | None) -> None:
        """Stamp ``control.json`` with the time now and ``owner_pid``, keeping its request."""
        path = self._dir(run_id) / CONTROL_FILE
        state = (
            json.loads(path.read_text())
            if path.is_file()
            else {"request": ControlRequest.CONTINUE.value}
        )
        state.update(heartbeat=time.time(), owner_pid=owner_pid)
        atomic_json(path, state)

    @contextmanager
    def lock(self, run_id: str) -> Iterator[None]:
        """Hold the run's lock (one runner process per run); raises ``RunBusy`` when another process
        holds it.
        """
        with (self._dir(run_id) / LOCK_FILE).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RunBusy("Run is already being advanced by another host") from None
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _event_line(
    run: Mapping[str, Any], event: Mapping[str, Any], sequence: int, decimals: int
) -> dict[str, Any]:
    """The contract RunEvent line for ``event``, committed with ``run``'s state as event ``sequence``."""
    payload = {k: v for k, v in event.items() if k != "event"}
    return {
        "schema_version": SCHEMA_VERSION,
        "event_id": f"{run['id']}:{sequence}",
        "run_id": run["id"],
        "seq": sequence,
        "timestamp": datetime.fromtimestamp(run["updated_at"], timezone.utc).isoformat(),
        "time": run["updated_at"],
        "type": event_type(event["event"]),
        "payload": payload,
        "usage": {
            "failures": sum(
                1 for s in run.get("steps", {}).values() if s.get("status") == StepState.FAILED
            ),
            "wall_s": round(
                run["updated_at"] - run.get("created_at", run["updated_at"]),
                decimals,
            ),
        },
    }


class WorkspaceProviders:
    """``artifacts`` (the local cache) and ``runs`` over one workspace root, and ``work`` (what
    ``Runner`` needs). ``defaults`` are the CV defaults (from ``khai.core.cv.defaults``) the
    run store reads; ``fetch`` brings the cache an object a worker published straight to the
    object store when it is read (``cache.ObjectStore``).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        defaults: Mapping[str, Any],
        telemetry: TelemetryRecorder | None = None,
        fetch: Fetch | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.defaults = defaults
        self.artifacts = WorkspaceArtifacts(self.root / OBJECTS_DIR, fetch)
        self.runs = WorkspaceRunStore(self.root, defaults=defaults, telemetry=telemetry)
        self.work = self.root / WORK_DIR  # runner-private step workspaces and Job submission intents


__all__ = ["WorkspaceArtifacts", "WorkspaceProviders", "WorkspaceRunStore", "is_reference"]
