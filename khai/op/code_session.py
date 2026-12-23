# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's side of a ``run_code`` interactive session (the request's ``interactive``).

One Job keeps one instance of the bundle's entry alive for up to ``max_turns`` turns: the first
from the request's ``variants[0]`` (it executes immediately), each further one from the
``next-<n>.json`` command the host links into the Job root while the worker waits ``idle_s``
between replies. The Job root is the mailbox: ``turn-<n>.json`` replies and the final
``closed.json`` are the worker's; a command the host wrote is validated before it runs — a
malformed one fails the session, it is never skipped. A Job that finds its mailbox occupied
(turn files or a closed session) never rejoins it: one Job per session.
"""

import json
import os
import stat
import time
from pathlib import Path
from typing import Any, Callable

from khai.core.cv.container import CANCEL_FILE
from khai.core.cv.schema.code import (
    MAX_SESSION_REPLY_BYTES,
    SESSION_CLOSED_FILE,
    SESSION_MESSAGE_VERSION,
    check_session_command,
    check_variants,
    session_next_file,
    session_turn_file,
)
from khai.core.cv.validation import atomic_json, canonical_json
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op.progress import Cancelled, current

_POLL_S = 0.05  # how often the wait loop checks the mailbox and the cancel file
# A command is a reply's envelope plus ``settings`` (``check_variants``'s own bound); a file
# beyond this is malformed, never run.
_MAX_COMMAND_BYTES = MAX_SESSION_REPLY_BYTES + 64 * 1024


def run_turns(
    *,
    root: Path,
    run_variant: Callable[[dict[str, Any], Path, dict[str, Any]], Any],
    named: dict[str, Path],
    outputs: Path,
    session: dict[str, Any],
    first: dict[str, Any],
    key_of: Callable[[list[dict[str, Any]]], str],
    checked: Callable[[Any, str], Any],
) -> tuple[list[Any], str, list[dict[str, Any]]]:
    """Run the session's turns on the instance ``run_variant`` is bound to — ``root`` the Job
    root (the mailbox), ``first`` the request's own settings (turn 1, executed immediately),
    each further turn the settings a validated ``next-<n>.json`` carries. ``key_of(settings
    prefix)`` is the execution key of the turns so far; ``checked`` detaches a turn's summary
    like a batch's does.

    ``(summaries, reason, all_settings)``: every turn's own summary, how the session ended
    (``idle`` | ``limit`` | ``closed`` — ``failed`` and ``cancelled`` are written to
    ``closed.json`` before their error propagates) and every settings used."""
    session_id, max_turns, idle_s = (
        session["session_id"], session["max_turns"], session["idle_s"],
    )
    if (root / SESSION_CLOSED_FILE).exists() or any(root.glob("turn-*.json")):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"code session {session_id} is occupied: a fresh Job never rejoins one",
        )
    all_settings, summaries = [first], []
    reason = "limit"
    for turn in range(1, max_turns + 1):
        settings = all_settings[turn - 1]
        variant_dir = outputs / f"variant-{turn - 1}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        try:
            _check_cancel(root)
            summaries.append(
                checked(
                    run_variant(named, variant_dir, json.loads(json.dumps(settings))),
                    f"run_variant({turn})",
                )
            )
            _check_cancel(root)  # a cancel during the turn takes no reply
            _write_reply(root, turn, session_id, summaries[-1], key_of(all_settings))
        except Cancelled:
            _write_closed(root, session_id, turn - 1, "cancelled")
            raise
        except Exception:
            _write_closed(root, session_id, turn - 1, "failed")
            raise
        if turn == max_turns:
            break
        try:
            command = _wait_command(root, turn + 1, session_id, idle_s)
        except Cancelled:
            _write_closed(root, session_id, turn, "cancelled")
            raise
        except Exception:
            _write_closed(root, session_id, turn, "failed")
            raise
        if command is None:
            reason = "idle"
            break
        if command.get("close"):
            reason = "closed"
            break
        try:
            check_variants(all_settings + [command["settings"]])  # the batch's own bound, per session
        except ValueError as error:
            _write_closed(root, session_id, turn, "failed")
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        all_settings.append(command["settings"])
    _write_closed(root, session_id, len(summaries), reason)
    return summaries, reason, all_settings


def _check_cancel(root: Path) -> None:
    """``Cancelled`` once the Job's deadline passed or its cancel file is there — before a turn
    as during the wait. The active Job's ``Progress`` is checked first (a no-op outside one)."""
    current().check()
    if (root / CANCEL_FILE).exists():
        raise Cancelled(
            ErrorCode.CANCELLED.value, f"Cancelled: {CANCEL_FILE} was written", retryable=True
        )


def _wait_command(root: Path, turn: int, session_id: str, idle_s: int) -> dict[str, Any] | None:
    """The validated command of ``next-<turn>.json``, or None once ``idle_s`` passed. A cancel
    file is a ``Cancelled``; a linked or special file, a file beyond the bound or malformed JSON
    fails the session, it is never skipped."""
    target, deadline = root / session_next_file(turn), time.monotonic() + idle_s
    while time.monotonic() < deadline:
        _check_cancel(root)
        if os.path.lexists(target):
            value = _read_file(target, turn)
            try:
                command = check_session_command(value, session_id)
            except ValueError as error:
                raise ValidationError(
                    ErrorCode.INVALID_ARGUMENTS.value, f"session command {turn}: {error}"
                ) from None
            if command["turn"] != turn:
                raise ValidationError(
                    ErrorCode.INVALID_ARGUMENTS.value,
                    f"session command {turn} names turn {command['turn']}",
                )
            return command
        time.sleep(_POLL_S)
    return None


def _read_file(path: Path, turn: int) -> Any:
    """The JSON of a bounded, regular ``path`` — a linked, special or oversized file and
    malformed JSON are a malformed command (``ValidationError``), never a skipped one."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        descriptor = None
    if descriptor is None:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"session command {turn} is no regular file"
        )
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value, f"session command {turn} is no regular file"
            )
        raw = file.read(_MAX_COMMAND_BYTES + 1)
        if len(raw) > _MAX_COMMAND_BYTES:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"session command {turn} exceeds {_MAX_COMMAND_BYTES} bytes",
            )
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"session command {turn} is no JSON document",
            ) from None


def _write_reply(
    root: Path, turn: int, session_id: str, summary: Any, execution_key: str
) -> None:
    """``turn-<n>.json``, atomically, before the wait for ``next-<n+1>.json`` starts — bounded:
    the whole reply is at most ``MAX_SESSION_REPLY_BYTES`` of canonical JSON."""
    reply = {
        "schema_version": SESSION_MESSAGE_VERSION, "session_id": session_id, "turn": turn,
        "summary": summary, "execution_key": execution_key,
    }
    if len(canonical_json(reply).encode()) > MAX_SESSION_REPLY_BYTES:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"the turn {turn} summary exceeds the reply's {MAX_SESSION_REPLY_BYTES} bytes",
        )
    atomic_json(root / session_turn_file(turn), reply)


def _write_closed(root: Path, session_id: str, turn: int, reason: str) -> None:
    """``closed.json`` — best effort: it never masks the error it records."""
    try:
        atomic_json(
            root / SESSION_CLOSED_FILE,
            {
                "schema_version": SESSION_MESSAGE_VERSION, "session_id": session_id,
                "turn": turn, "reason": reason,
            },
        )
    except OSError:
        pass


__all__ = ["run_turns"]
