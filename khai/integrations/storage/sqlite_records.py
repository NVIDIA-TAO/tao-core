# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The record layer under the SQLite stores: the store's config, the deterministic
serialization every view shares, and the read/write/version helpers one connection runs."""

import json
import math
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.errors import ConflictError, ProviderError, ValidationError

_SCHEMA_VERSION = 1
_Record = TypeVar("_Record")


def _json(record: Any) -> str:
    value = record.to_dict() if hasattr(record, "to_dict") else record
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


@dataclass(frozen=True, kw_only=True)
class SQLiteStoreConfig:
    """Explicit trusted local ownership binding and database file location."""

    path: Path
    scope: AccessScope
    gateway: AgentRef
    busy_timeout_seconds: float
    allow_cross_session_memory: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or str(self.path) == ":memory:":
            raise ValidationError(
                "invalid_sqlite_path", "SQLite requires an explicit local database path"
            )
        if not isinstance(self.scope, AccessScope) or not isinstance(self.gateway, AgentRef):
            raise ValidationError(
                "invalid_sqlite_binding",
                "SQLite requires typed scope and gateway bindings",
            )
        timeout = self.busy_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValidationError("invalid_sqlite_timeout", "SQLite timeout must be finite and positive")
        if type(self.allow_cross_session_memory) is not bool:
            raise ValidationError(
                "invalid_memory_policy", "Cross-session memory policy must be a boolean"
            )


@dataclass(frozen=True, kw_only=True)
class _RecordKey:
    kind: str
    session: SessionKey
    identifier: str = ""


@dataclass(frozen=True, kw_only=True)
class _TranscriptCheck:
    state: SessionState
    previous: SessionState | None


def _read(connection: sqlite3.Connection, key: _RecordKey) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT payload FROM records WHERE kind=? AND session_key=? AND identifier=?",
        (key.kind, _json(key.session), key.identifier),
    ).fetchone()
    return json.loads(row[0]) if row else None


def _write(connection: sqlite3.Connection, key: _RecordKey, record: Any) -> None:
    connection.execute(
        "INSERT INTO records(kind,scope_key,session_key,identifier,payload) VALUES(?,?,?,?,?) "
        "ON CONFLICT(kind,session_key,identifier) DO UPDATE SET payload=excluded.payload",
        (
            key.kind,
            _json(key.session.scope),
            _json(key.session),
            key.identifier,
            _json(record),
        ),
    )


def _immutable(connection: sqlite3.Connection, key: _RecordKey, record: Any) -> None:
    stored = _read(connection, key)
    if stored is not None and stored != record.to_dict():
        raise ConflictError("immutable_record_changed", "An immutable record retry changed its payload")
    if stored is None:
        _write(connection, key, record)


def _stamp(state: _Record, stored: _Record | None) -> _Record:
    now = datetime.now(timezone.utc)
    if stored is not None and stored.updated_at is not None:
        now = max(now, datetime.fromisoformat(stored.updated_at.replace("Z", "+00:00")))
    timestamp = now.isoformat(timespec="microseconds").replace("+00:00", "Z")
    return replace(
        state,
        version=state.version + 1,
        created_at=stored.created_at if stored is not None else timestamp,
        updated_at=timestamp,
    )


def _version(state: Any, stored: Any | None) -> None:
    expected = stored.version if stored is not None else 0
    if state.version != expected:
        raise ConflictError("snapshot_version_conflict", "Stored snapshot version changed")


def _sqlite_error(error: sqlite3.Error) -> ProviderError:
    code = getattr(error, "sqlite_errorcode", None)
    # Python 3.10 has neither sqlite_errorcode nor the exported result constants.
    retryable = isinstance(code, int) and code & 0xFF in (5, 6)  # SQLITE_BUSY / SQLITE_LOCKED
    if code is None and isinstance(error, sqlite3.OperationalError):
        message = str(error)
        retryable = any(
            message == marker or message.startswith(marker + ":")
            for marker in ("database is locked", "database table is locked", "database schema is locked")
        )
    return ProviderError(
        "sqlite_operation_failed", "SQLite operation failed; reconcile before retry", retryable=retryable
    )
