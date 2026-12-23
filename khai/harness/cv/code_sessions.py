# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host side of a ``run_code`` interactive session: its binding and its mailbox.

One mounted Job spans an agent's turns: the service starts it with ``interactive`` bounds and a
``session_id`` it issued (``CodeBundles.run``), and the Job's worker keeps the bundle's entry
instance alive between turns, waiting for further settings. Two places hold a session's files:

- ``<job folders>/../code-sessions/<session_id>/`` — host-only, never mounted into a container:
  ``binding.json`` (who started it: plan, owner, bundle, bounds) and ``job.json`` (the Job it
  bound to when its stage submitted — bound once, a different Job never rebinds it).
- the Job folder itself (mounted, shared with the worker): the mailbox. ``turn-<n>.json`` replies
  and ``closed.json`` are the worker's; ``next-<n>.json`` commands are the host's, written
  immutably (a temporary file linked into place — an existing one is compared, never replaced).

Everything the worker writes is untrusted data: every host read is a bounded open of a regular
file (``O_NOFOLLOW``/``O_NONBLOCK``, an ``fstat`` kind check, a capped read — no isfile-then-read
races, no unbounded reads), a linked Job root is refused for reads and writes alike, replies are
read in turn order and the first gap or mismatch ends the sequence (an out-of-order reply is
never accepted), and the Job id ``job.json`` names must be a bare basename. The host never takes
a path from a Job's files.
"""

import json
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.cv.schema.code import (
    MAX_SESSION_REPLY_BYTES,
    SESSION_CLOSED_FILE,
    SESSION_MESSAGE_VERSION,
    session_closed,
    session_id_shape,
    session_next_file,
    session_reply,
    session_turn_file,
)
from khai.core.cv.validation import canonical_json
from khai.core.errors import ConflictError, ValidationError

SESSIONS_DIR = "code-sessions"  # <job folders>/../code-sessions/<session_id>/{binding,job}.json
BINDING_FILE = "binding.json"  # {schema_version, plan_id, owner, sha256, max_turns, idle_s}
JOB_FILE = "job.json"  # {job_id} — the Job the session bound to
# A ``next-<n>.json`` command file allows the envelope overhead a reply's bound does not
# (``settings`` is ``check_variants``-bounded at the service already).
_COMMAND_BYTES = MAX_SESSION_REPLY_BYTES + 64 * 1024


def sessions_root(job_folders: Path | None) -> Path:
    """The sessions' root beside the Job folders. ``code_session_unavailable`` when the service
    keeps no Job folders a session could bind to."""
    if job_folders is None:
        raise ConflictError(
            "code_session_unavailable", "This site keeps no Job folders a code session can bind to"
        )
    return job_folders.parent / SESSIONS_DIR


def _session_folder(job_folders: Path, session_id: Any) -> Path:
    """``code-sessions/<session_id>`` — only a shaped session id is ever a path segment."""
    if not session_id_shape(session_id):
        raise ValidationError("invalid_arguments", "session_id is 32 lowercase hex")
    return sessions_root(job_folders) / session_id


def bind_session(
    job_folders: Path | None, *, session_id: str, plan_id: str, owner: str, sha256: str,
    max_turns: int, idle_s: int,
) -> None:
    """Write the session's ``binding.json`` atomically — before its stage exists, so no command
    can ever precede the session's owner."""
    folder = _session_folder(job_folders, session_id)
    folder.mkdir(parents=True, exist_ok=True)
    _atomic(
        folder / BINDING_FILE,
        {
            "schema_version": SESSION_MESSAGE_VERSION, "plan_id": plan_id, "owner": owner,
            "sha256": sha256, "max_turns": max_turns, "idle_s": idle_s,
        },
    )


def read_binding(job_folders: Path | None, session_id: Any) -> dict[str, Any] | None:
    """The session's binding, or None — a malformed id or file is no session, never an error."""
    if not session_id_shape(session_id) or job_folders is None:
        return None
    binding = _read(_session_folder(job_folders, session_id) / BINDING_FILE)
    if not isinstance(binding, dict) or set(binding) != {
        "schema_version", "plan_id", "owner", "sha256", "max_turns", "idle_s",
    }:
        return None
    if (
        binding["schema_version"] != SESSION_MESSAGE_VERSION
        or not all(isinstance(binding[name], str) for name in ("plan_id", "owner", "sha256"))
        or not all(
            isinstance(binding[name], int) and not isinstance(binding[name], bool)
            for name in ("max_turns", "idle_s")
        )
    ):
        return None
    return binding


def bind_job(
    job_folders: Path | None, session_id: Any, *, plan_id: str, sha256: str, job_id: str,
    max_turns: int, idle_s: int,
) -> None:
    """Bind the session to ``job_id`` at submit time (its ``job.json``, published immutably like
    a command): the binding must exist and match the Job's plan, bundle and bounds, and a
    session is bound once — a different Job id never rebinds it (``code_session_rebound``), the
    same one re-reads fine."""
    binding = read_binding(job_folders, session_id)
    if binding is None:
        raise ConflictError("code_session_unknown", "A run_code interactive request has no session")
    if (
        binding["plan_id"] != plan_id or binding["sha256"] != sha256
        or binding["max_turns"] != max_turns or binding["idle_s"] != idle_s
    ):
        raise ConflictError(
            "code_session_mismatch",
            f"Session {session_id} belongs to another plan, bundle or bounds",
            {"session_id": session_id},
        )
    file = _session_folder(job_folders, session_id) / JOB_FILE
    try:
        _link(file, {"job_id": job_id})
    except FileExistsError:
        existing = _read(file)
        bound = existing.get("job_id") if isinstance(existing, dict) else existing
        if bound == job_id:
            return  # the Job's submit was retried: the same binding, fine
        raise ConflictError(
            "code_session_rebound",
            f"Session {session_id} is bound to Job {bound}, not {job_id}",
            {"session_id": session_id},
        ) from None


def session_view(job_folders: Path | None, session_id: Any) -> dict[str, Any] | None:
    """The session's live view for ``code-session`` — ``None`` when there is no binding.

    ``state``: ``starting`` (bound, the Job has answered no turn yet — ``job.json`` may not even
    exist), ``waiting`` (its last reply arrived, no command pending), ``running`` (a command is
    queued or the Job is between read and reply), ``closed`` (its ``closed.json`` — the worker's
    word; the stage's own status is what confirms the result) and ``gone`` (the Job folder was
    swept — its reply files are gone too; gone is not success). ``turn`` is the last completed
    turn, ``summary``/``execution_key`` its reply's, ``reason`` the close reason."""
    binding = read_binding(job_folders, session_id)
    if binding is None:
        return None
    job = _read(_session_folder(job_folders, session_id) / JOB_FILE) or {}
    job_id = job.get("job_id") if isinstance(job, dict) else None
    root = _job_root(job_folders, job_id)
    if root is not None and (root.is_symlink() or not root.is_dir()):
        # a linked Job root is refused like a swept one: its files are not the Job's
        return {"binding": binding, "job_id": job_id, "state": "gone", "turn": 0,
                "summary": None, "execution_key": None, "reason": None}
    replies = _replies(root, session_id, binding["max_turns"]) if root is not None else {}
    last = max(replies) if replies else 0
    closed = session_closed(
        _read(root / SESSION_CLOSED_FILE) if root is not None else None, session_id
    )
    if closed is not None:
        state = "closed"
    elif job_id is None or last == 0:
        state = "starting"
    elif _exists(root / session_next_file(last + 1)):
        state = "running"  # a command is queued or the Job is between read and reply
    else:
        state = "waiting"
    reply = replies.get(last) or {}
    return {
        "binding": binding, "job_id": job_id, "state": state, "turn": last,
        "summary": reply.get("summary"), "execution_key": reply.get("execution_key"),
        "reason": (closed or {}).get("reason"),
    }


def write_command(
    job_folders: Path | None, session_id: str, turn: int, command: dict[str, Any]
) -> None:
    """Publish ``next-<turn>.json`` in the session's Job folder — immutable: a temporary file is
    linked into place and an existing file is compared, never replaced. The identical command is
    a retry (fine); anything different is ``code_session_conflict`` — same turn, another caller."""
    binding = read_binding(job_folders, session_id)
    if binding is None:
        raise ConflictError("code_session_unknown", f"No code session {session_id}")
    job = _read(_session_folder(job_folders, session_id) / JOB_FILE) or {}
    job_id = job.get("job_id") if isinstance(job, dict) else None
    root = _job_root(job_folders, job_id)
    if root is None or root.is_symlink() or not root.is_dir():
        raise ConflictError(
            "code_session_gone",
            f"Session {session_id} has no Job folder to command",
            {"session_id": session_id},
        )
    target = root / session_next_file(turn)
    try:
        _link(target, command)
    except FileExistsError:
        if _read_bytes(target, _COMMAND_BYTES) == canonical_json(command).encode():
            return  # the same command already queued: this is a retry
        raise ConflictError(
            "code_session_conflict",
            f"Session {session_id} turn {turn} already carries a different command",
            {"session_id": session_id, "turn": turn},
        ) from None


def _job_root(job_folders: Path, job_id: Any) -> Path | None:
    """The Job folder ``job.json`` names — a bare basename only, never a path out of a Job."""
    if not isinstance(job_id, str) or not job_id or job_id in (".", ".."):
        return None
    if PurePosixPath(job_id).name != job_id:
        return None
    return job_folders / job_id


def _atomic(path: Path, value: Any) -> None:
    """Write ``value``'s canonical JSON to ``path`` atomically (temporary file, replace)."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(canonical_json(value).encode())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _link(path: Path, value: Any) -> None:
    """Link ``value``'s canonical bytes into place — immutable: ``FileExistsError`` when the
    file is already there (the caller compares, never replaces)."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(canonical_json(value).encode())
        os.link(temporary, path)  # appears whole or not at all
    finally:
        Path(temporary).unlink(missing_ok=True)


def _exists(path: Path) -> bool:
    """``path`` exists in any form — a pending command is ``running`` even malformed or linked."""
    return os.path.lexists(path)


def _read_bytes(path: Path, limit: int = MAX_SESSION_REPLY_BYTES) -> bytes | None:
    """At most ``limit`` bytes of a regular ``path`` — ``None`` for a link, a special file or an
    oversized one. One bounded open: ``O_NOFOLLOW``/``O_NONBLOCK``, the ``fstat`` kind check on
    the descriptor itself, a capped read — no isfile-then-read race."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            return None
        raw = file.read(limit + 1)
    return raw if len(raw) <= limit else None


def _read(path: Path, limit: int = MAX_SESSION_REPLY_BYTES) -> Any:
    """The JSON of ``_read_bytes(path, limit)``, or None — a malformed document (a recursion
    bomb included) is no message."""
    raw = _read_bytes(path, limit)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def _replies(root: Path, session_id: str, max_turns: int) -> dict[int, dict[str, Any]]:
    """The session's ``turn-<n>.json`` replies, in order 1..``max_turns`` — the first missing,
    invalid or turn-mismatched file ends the sequence (an out-of-order reply is never
    accepted)."""
    found = {}
    for turn in range(1, max_turns + 1):
        reply = session_reply(
            _read(root / session_turn_file(turn), MAX_SESSION_REPLY_BYTES), session_id
        )
        if reply is None or reply["turn"] != turn:
            break
        found[turn] = reply
    return found


__all__ = [
    "BINDING_FILE",
    "JOB_FILE",
    "SESSIONS_DIR",
    "bind_job",
    "bind_session",
    "read_binding",
    "session_view",
    "sessions_root",
    "write_command",
]
