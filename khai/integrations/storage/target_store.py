# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private local target artifacts, exact human approvals and a durable dispatch journal.

Only trusted gateway/CLI code opens this root. Workers receive bytes, never paths to the
store. All methods are blocking. Call them off the event loop, including verification.
"""

import json
import os
import re
import secrets
import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from khai.core.contracts.targets import (
    MAX_BATCH_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES,
    gpu_resource_id,
    gpu_uuid_resource_id,
    valid_path,
)
from khai.core.errors import ConflictError, KhaiError
from khai.integrations.storage.local_datasets import DirectoryRef, _install, directory
from khai.integrations.storage.script_artifacts import (
    ScriptStorage,
    _copy,
    _owner_key,
    _private,
    _regular,
    _write,
)

_SCHEMA_V1 = (
    """CREATE TABLE approvals (
        approval_id TEXT PRIMARY KEY, owner TEXT NOT NULL, manifest TEXT NOT NULL,
        state TEXT NOT NULL, requested_ns INTEGER NOT NULL, decided_ns INTEGER
    )""",
    """CREATE TABLE jobs (
        job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, target TEXT NOT NULL, manifest TEXT NOT NULL,
        approval_id TEXT UNIQUE, state TEXT NOT NULL, started_ns INTEGER NOT NULL,
        result TEXT, finished_ns INTEGER, reconciled_ns INTEGER
    )""",
    "CREATE INDEX jobs_by_owner ON jobs(owner, started_ns DESC)",
    """CREATE UNIQUE INDEX pending_by_target ON jobs(owner, target)
       WHERE state IN ('running', 'unknown')""",
    """CREATE TABLE artifacts (
        owner TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY(owner, sha256)
    )""",
)


@contextmanager
def _errors() -> Iterator[None]:
    """Keep source and storage paths, private command text and DB details local."""
    try:
        yield
    except (OSError, KhaiError, sqlite3.Error, UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Cannot safely access private target storage") from None


def _check_owner(owner: str) -> None:
    if not isinstance(owner, str) or not owner or len(owner) > 4096:
        raise ValueError("Invalid target session owner")


def _encode(record: dict) -> str:
    try:
        value = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid target record") from None
    if len(value) > 2 * 1024**2:
        raise ValueError("Target record exceeds the size limit")
    return value


def _check_resource_id(resource_id: str) -> None:
    if not isinstance(resource_id, str) or not re.fullmatch("[0-9a-f]{64}", resource_id):
        raise ValueError("Invalid target resource ID")


def _resource_id(manifest: dict) -> str | None:
    """Index old and new jobs by the same physical GPU without altering the approved manifest."""
    if not isinstance(manifest, dict):
        raise ValueError("Invalid target manifest")
    resource_id = manifest.get("resource_id")
    if "resource_id" in manifest:
        _check_resource_id(resource_id)
    host, device = manifest.get("host"), manifest.get("device")
    if device is None:
        if resource_id is not None:
            raise ValueError("CPU jobs cannot reserve a GPU")
        return None
    if type(device) is not int or device < 0:
        raise ValueError("Invalid target device")
    if manifest.get("schema") == "khai.target-manifest.v3":
        if gpu_uuid_resource_id(manifest.get("gpu_uuid")) != resource_id:
            raise ValueError("Target resource does not match enrolled physical GPU")
        return resource_id
    if manifest.get("schema") == "khai.target-manifest.v2" and resource_id is None:
        raise ValueError("Missing target resource ID")
    if host is None:
        return resource_id
    if not isinstance(host, str) or not host:
        raise ValueError("Invalid target host")
    expected = gpu_resource_id(host, device)
    if resource_id is not None and resource_id != expected:
        raise ValueError("Target resource does not match worker device")
    return expected


def _upgrade_v1(db: sqlite3.Connection) -> None:
    """Backfill active leases under the same write lock as the schema upgrade.

    Several v1 owners could have incomplete jobs on one GPU. Keep every reservation
    until its own cleanup is confirmed. BEGIN IMMEDIATE serializes all future claims.
    """
    db.execute("ALTER TABLE jobs ADD COLUMN resource_id TEXT")
    # Snapshot IDs before updating this table, then read one large manifest at a time.
    pending = db.execute("SELECT job_id FROM jobs WHERE state IN ('running','unknown')").fetchall()
    for (job_id,) in pending:
        encoded = db.execute("SELECT manifest FROM jobs WHERE job_id=?", (job_id,)).fetchone()[0]
        resource = _resource_id(json.loads(encoded))
        if resource is not None:
            db.execute("UPDATE jobs SET resource_id=? WHERE job_id=?", (resource, job_id))
    db.execute("CREATE INDEX pending_by_resource ON jobs(resource_id) WHERE state IN ('running','unknown')")
    db.execute("PRAGMA user_version=2")


def _busy(db: sqlite3.Connection, resource_id: str) -> bool:
    return db.execute(
        "SELECT 1 FROM jobs WHERE resource_id=? AND state IN ('running','unknown') LIMIT 1", (resource_id,),
    ).fetchone() is not None


def _manifest(owner: str, manifest: dict) -> tuple[str, str | None]:
    _check_owner(owner)
    target = manifest.get("target") if isinstance(manifest, dict) else None
    if not isinstance(target, str) or not target:
        raise ValueError("Expected a target manifest")
    return _encode(manifest), _resource_id(manifest)


def _check_id(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{32}", value):
        raise ValueError("Expected a target job or approval ID")


def _row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data.pop("resource_id", None)  # Internal reservation index. Preserve the job history format.
    data["manifest"] = json.loads(data["manifest"])
    if data.get("result") is not None:
        data["result"] = json.loads(data["result"])
    return data


class TargetStore:
    """One database per operator-configured root. All agent access is owner-scoped."""

    def __init__(self, root: Path) -> None:
        with _errors():
            self._storage = ScriptStorage(root)
        with self._transaction(initialize=True):
            pass

    @contextmanager
    def _transaction(self, *, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        with _errors(), self._storage._area("target-ledger") as parent:
            name = "ledger.sqlite3"
            for suffix in ("", "-journal", "-wal", "-shm"):
                try:
                    info = os.stat(name + suffix, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    if not suffix and not initialize:
                        raise ValueError("Target journal unavailable")
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
                    raise ValueError("Unsafe target journal")
            path = f"/proc/self/fd/{parent}/{name}"
            with closing(sqlite3.connect(path, isolation_level=None)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if initialize and version == 0:
                    for statement in _SCHEMA_V1:
                        db.execute(statement)
                    version = 1
                if initialize and version == 1:
                    _upgrade_v1(db)
                elif version != 2:
                    raise ValueError("Unsupported target storage schema")
                yield db

    def request(self, owner: str, manifest: dict) -> str:
        """Save the exact reviewed job, including declared inputs, flags, image and limits."""
        encoded, _ = _manifest(owner, manifest)
        approval_id = secrets.token_hex(16)
        with self._transaction() as db:
            db.execute(
                "INSERT INTO approvals VALUES (?, ?, ?, 'pending', ?, NULL)",
                (approval_id, owner, encoded, time.time_ns()),
            )
        return approval_id

    def inspect(self, approval_id: str) -> dict[str, Any]:
        """Return a private request for local operator review."""
        _check_id(approval_id)
        with self._transaction() as db:
            row = db.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            if row is None:
                raise ValueError("Target approval not found")
            return _row(row)

    def decide(self, approval_id: str, approve: bool) -> None:
        """Record a human decision once. This method is never exposed as an agent tool."""
        _check_id(approval_id)
        if type(approve) is not bool:
            raise ValueError("Expected an explicit approval decision")
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE approvals SET state=?, decided_ns=? WHERE approval_id=? AND state='pending'",
                ("approved" if approve else "rejected", time.time_ns(), approval_id),
            )
            if not updated.rowcount:
                raise ValueError("No pending target approval with this ID")

    def busy(self, resource_id: str) -> bool:
        """Whether discovery should avoid probing a GPU. Only begin atomically reserves it."""
        _check_resource_id(resource_id)
        with self._transaction() as db:
            return _busy(db, resource_id)

    def begin(self, owner: str, manifest: dict, approval_id: str | None) -> str:
        """Commit dispatch intent and consume any required approval in one transaction.

        The controller decides whether this target requires an approval. Unconfirmed
        cleanup and a crash between dispatch and finish both block the next attempt.
        """
        encoded, resource_id = _manifest(owner, manifest)
        target = manifest["target"]
        job_id = secrets.token_hex(16)
        with self._transaction() as db:
            pending = db.execute(
                "SELECT job_id FROM jobs WHERE owner=? AND target=? AND state IN ('running','unknown')",
                (owner, target),
            ).fetchone()
            if pending or (resource_id is not None and _busy(db, resource_id)):
                raise ValueError("Target has an active or unconfirmed job. Check history before retrying.")
            if approval_id is not None:
                _check_id(approval_id)
                updated = db.execute(
                    "UPDATE approvals SET state='consumed' WHERE approval_id=? AND owner=? AND manifest=? "
                    "AND state='approved'",
                    (approval_id, owner, encoded),
                )
                if not updated.rowcount:
                    raise ValueError("A matching unused human approval is required")
            db.execute(
                "INSERT INTO jobs(job_id,owner,target,manifest,approval_id,state,started_ns,resource_id) "
                "VALUES (?, ?, ?, ?, ?, 'running', ?, ?)",
                (job_id, owner, target, encoded, approval_id, time.time_ns(), resource_id),
            )
        return job_id

    def finish(self, owner: str, job_id: str, result: dict) -> None:
        """Save structured output and cleanup evidence, excluding standard streams."""
        _check_owner(owner)
        _check_id(job_id)
        if not isinstance(result, dict):
            raise ValueError("Expected a target result")
        encoded = _encode({key: val for key, val in result.items() if key not in ("stdout", "stderr")})
        state = "finished" if result.get("cleanup") == "confirmed" else "unknown"
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE jobs SET state=?, result=?, finished_ns=? "
                "WHERE owner=? AND job_id=? AND state='running'",
                (state, encoded, time.time_ns(), owner, job_id),
            )
            if not updated.rowcount:
                raise ValueError("No matching active target job")

    def reconcile(self, owner: str, job_id: str) -> None:
        """Operator-only confirmation of external termination after a crash or lost connection."""
        _check_owner(owner)
        _check_id(job_id)
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE jobs SET state='reconciled', reconciled_ns=? WHERE owner=? AND job_id=? "
                "AND state IN ('running', 'unknown')",
                (time.time_ns(), owner, job_id),
            )
            if not updated.rowcount:
                raise ValueError("No matching unresolved target job")

    def history(self, owner: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent private target jobs, including interrupted submissions."""
        _check_owner(owner)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Target history limit must be between 1 and 100")
        with self._transaction() as db:
            rows = db.execute(
                "SELECT * FROM jobs WHERE owner=? ORDER BY started_ns DESC, rowid DESC LIMIT ?",
                (owner, limit),
            )
            return [_row(row) for row in rows]

    @staticmethod
    def _verify(folder: int, digest: str, size: int, writer: BinaryIO | None = None) -> None:
        with _regular(folder, digest) as reader:
            if os.fstat(reader.fileno()).st_mode & 0o222:
                raise ValueError("Stored target artifacts must be read-only")
            if _copy(reader, MAX_FILE_BYTES, writer) != (digest, size):
                raise ValueError("Target artifact failed integrity verification")

    def publish(
        self, owner: str, files: dict[str, Path], *, expected: dict[str, tuple[str, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Stream an entire batch to private storage before making its digests visible."""
        _check_owner(owner)
        if not isinstance(files, dict) or not 1 <= len(files) <= MAX_FILES:
            raise ValueError("Invalid target artifact count")
        if expected is not None and expected.keys() != files.keys():
            raise ValueError("Missing target artifact identities")
        for name, source in files.items():
            if not valid_path(name) or not isinstance(source, Path) or not source.is_absolute():
                raise ValueError("Invalid target artifact name or source")

        items = []
        remaining = MAX_BATCH_BYTES
        staged = {}
        with (
            _errors(),
            self._storage._area("target-files") as parent,
            _private(parent, _owner_key(owner), create=True) as folder,
        ):
            try:
                for name, source in files.items():
                    temporary = ".staging-" + secrets.token_hex(16)
                    with (
                        directory(source.parent) as source_dir,
                        _regular(source_dir, source.name) as reader,
                        _write(folder, temporary) as writer,
                    ):
                        staged[temporary] = None
                        digest, size = _copy(reader, min(MAX_FILE_BYTES, remaining), writer)
                    # A chat grant covers only the exact bytes copied by the consenting terminal.
                    if expected is not None and expected[name] != (digest, size):
                        raise ValueError("Staged input changed before publication")
                    remaining -= size
                    staged[temporary] = (digest, size)
                    items.append({"name": name, "size": size, "sha256": digest, "artifact_id": digest})

                # No reader sees a partially committed batch. If a crash orphaned a
                # blob before the catalog commit, require matching bytes before reuse.
                for temporary, (digest, size) in staged.items():
                    try:
                        _install(folder, temporary, digest)
                    except ConflictError:
                        self._verify(folder, digest, size)
                os.fsync(folder)
                with self._transaction() as db:
                    db.executemany(
                        "INSERT OR IGNORE INTO artifacts VALUES (?, ?, ?)",
                        [(owner, item["sha256"], item["size"]) for item in items],
                    )
            finally:
                for temporary in staged:
                    try:
                        os.unlink(temporary, dir_fd=folder)
                    except FileNotFoundError:
                        pass
        return items

    def _size(self, owner: str, artifact_id: str) -> int:
        _check_owner(owner)
        if not isinstance(artifact_id, str) or not re.fullmatch("[a-f0-9]{64}", artifact_id):
            raise ValueError("Invalid target artifact ID")
        with self._transaction() as db:
            row = db.execute(
                "SELECT size FROM artifacts WHERE owner=? AND sha256=?", (owner, artifact_id)
            ).fetchone()
            if row is None:
                raise ValueError("Target artifact not found for this session")
            return row["size"]

    def dataset_root(self, owner: str) -> DirectoryRef:
        """Pin a persistent, owner-private dataset directory for gateways without managed CV."""
        _check_owner(owner)
        key = _owner_key(owner)
        with (
            _errors(), self._storage._area("datasets") as parent,
            _private(parent, key, create=True) as folder,
        ):
            return DirectoryRef.of(self._storage.root / "datasets" / key, folder)

    def resolve(self, owner: str, artifact_id: str) -> Path:
        """Resolve only committed owner artifacts and rehash on each use."""
        size = self._size(owner, artifact_id)
        with _errors(), self._storage._area("target-files") as parent:
            key = _owner_key(owner)
            with _private(parent, key) as folder:
                self._verify(folder, artifact_id, size)
        return self._storage.root / "target-files" / key / artifact_id

    def retrieve(self, owner: str, artifact_id: str, destination: Path) -> int:
        """Copy and verify in one pass. Only expose the destination after durable, complete transfer."""
        size = self._size(owner, artifact_id)
        if (not isinstance(destination, Path) or not destination.is_absolute()
                or destination.is_relative_to(self._storage.root)):
            raise ValueError("Choose a destination outside private storage")
        with (
            _errors(),
            self._storage._area("target-files") as parent,
            _private(parent, _owner_key(owner)) as folder,
            directory(destination.parent) as output,
        ):
            pending = ".receiving-" + secrets.token_hex(16)
            staged = False
            try:
                with _write(output, pending) as writer:
                    staged = True
                    self._verify(folder, artifact_id, size, writer)
                    os.fchmod(writer.fileno(), 0o600)
                _install(output, pending, destination.name)
                staged = False
                os.fsync(output)
            finally:
                if staged:
                    os.unlink(pending, dir_fd=output)
        return size
