# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sandbox in which agents run the scripts they write (the ``exec_bash`` and ``exec_python``
tools)."""

import asyncio
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any, Literal, Protocol

from khai.core.contracts.sandboxes import INTERPRETERS as INTERPRETERS
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.script_provenance import ScriptRecord

MAX_READ_BYTES = 8 * 1024 * 1024
# Includes the command metadata and JSON escaping in a disposable CPU Job's private request.
MAX_CPU_PAYLOAD_BYTES = 12 * 1024
# Session commands and each private tree travel separately in bounded frames.
MAX_SESSION_COMMAND_BYTES = 1024 * 1024
MAX_SESSION_ARGV_BYTES = 64 * 1024
MAX_SESSION_SCRIPT_BYTES = 512 * 1024
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
MAX_SESSION_OUTPUT_BYTES = 16 * 1024 * 1024


class ScriptProvenanceStore(Protocol):
    """Persist scoped evidence independently of sandbox workspaces and tool outputs."""

    async def start(self, session: SessionKey, record: ScriptRecord) -> None:
        """Create a unique pending attempt before dispatch."""
        ...

    async def get_workflow(self, session: SessionKey, request_id: str) -> dict[str, Any] | None:
        """Read the private workflow checkpoint in this session, or None if it has never started."""
        ...

    async def save_workflow(
        self, session: SessionKey, request_id: str, expected: int, state: Mapping[str, Any],
    ) -> None:
        """Atomically replace a workflow checkpoint at the expected revision, zero for creation.

        The JSON object carries version 1, the request ID and revision expected + 1.
        A competing writer raises workflow_conflict and callers must reread before acting.
        """
        ...

    async def reserve_process(
        self, session: SessionKey, request_hash: str, action_hash: str, intent: ScriptRecord | None,
    ) -> ScriptRecord | None:
        """Atomically claim a start (with intent) or stop (without one). A repeated start
        returns the prior record. Reusing a request for another action is a conflict.
        """
        ...

    async def get(self, session: SessionKey, record_id: str) -> ScriptRecord | None:
        """Read one scoped execution request and its outcome, if present."""
        ...

    async def finish(self, session: SessionKey, record: ScriptRecord, *, patch: str | None = None) -> None:
        """Finalize once, atomically retaining any workspace diff outside the record."""
        ...

    async def load_patch(self, session: SessionKey, record_id: str) -> str | None:
        """Return a verified patch only for this session's successful workspace diff."""
        ...

    async def list(
        self, session: SessionKey, limit: int, before: str | None,
    ) -> tuple[tuple[ScriptRecord, ...], str | None]:
        """Return a descending page and the exclusive cursor for the next page."""
        ...


class GpuSandbox(Protocol):
    """An optional, user-approved worker environment scoped to one conversation."""

    def describe(self, owner: str) -> dict[str, Any]:
        """Availability, observed packages, device, remaining time and model input indexes."""
        ...

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        artifacts: tuple[str, ...], progress: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        """Run one bounded command, optionally retaining selected files on clean success."""
        ...

    async def run_process(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        artifacts: tuple[str, ...], progress: Callable[[dict[str, Any]], None] | None, stop: asyncio.Event,
    ) -> dict[str, Any]:
        """Run under the same grant and stop only this job when requested."""
        ...

    async def release(self, owner: str) -> None:
        """Revoke the session grant and discard scratch only after confirmed cleanup."""
        ...


class ProcessSandbox(Protocol):
    """Optional live output and cooperative cancellation for confined scripts."""

    async def run_process(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        output: Callable[[str, bytes], None], stop: asyncio.Event,
    ) -> Mapping[str, Any]:
        """Run with the same limits as CodeSandbox.run and return its terminal result.

        The nonblocking output observer must be thread-safe. It receives stdout and stderr
        chunks as bytes, including partial characters. Setting stop requests termination.
        Check cleanup and workspace_reset even for a stopped="cancelled" result.
        """
        ...


class CodeSandbox(Protocol):
    """Run an agent's isolated script without network access or ungranted files.

    A session sandbox preserves its owner's working folder between scripts. A
    DisposableSandbox starts with an empty working folder on every call.
    """

    writable: tuple[str, ...]  # absolute folders a script may also change, besides its working folder

    async def run(self, owner: str, interpreter: str, script: str, timeout_seconds: int) -> Mapping[str, Any]:
        """Run ``script`` with ``interpreter`` (one of ``INTERPRETERS``) in ``owner``'s sandbox.
        Returns ``exit_code`` (None if the script was stopped before its end could be seen),
        ``stopped`` (None, or why the sandbox stopped the script: ``"timeout"`` after
        ``timeout_seconds``, ``"output_limit"`` when it printed too much), ``stdout`` and
        ``stderr`` (each the start and end of a long stream, with the count of bytes left out
        between them) and ``truncated``. Providers may also report ``duration_ms``, ``stdout_bytes``,
        ``stderr_bytes`` and ``cleanup``. An ``uncertain`` cleanup means the caller must not retry
        or reuse that workspace. Missing cleanup evidence does not confirm termination.
        Raises a ``KhaiError`` when the script could not run."""
        ...

    async def close(self) -> None:
        """Delete the sandboxes it created."""
        ...


class WorkflowSandbox(CodeSandbox, Protocol):
    """A sandbox from which the workflow can retrieve files under the current access policy."""

    async def read(self, owner: str, path: str, offset: int, size: int) -> bytes:
        """The next ``size`` bytes (at most ``MAX_READ_BYTES``) of the file ``path`` from ``offset`` on; fewer
        only at its end. The file is opened in ``owner``'s sandbox, as a script would open it: a path that is
        not absolute starts in the working folder, and what no script may read cannot be read here, whatever
        links there are. ``ValidationError`` (``file_unreadable``) says why there is nothing to read."""
        ...


class GatewaySandbox(WorkflowSandbox, Protocol):
    """The sandbox on the gateway's own machine. It also makes sandboxes for single pieces of work."""

    def private(self, read_only: Sequence[str]) -> WorkflowSandbox:
        """A sandbox for one piece of work. Its scripts read the absolute folders ``read_only`` and nothing
        else of the gateway's files, except what is closed to every script; they change only their working
        folder. Whoever asks for it closes it. It can be used in another event loop than this one."""
        ...


def closed_in(mounts: Iterable[tuple[Path, PurePath]], closed: Iterable[str]) -> list[str]:
    """What of the folders and files ``closed`` here is in a sandbox, by its paths there. ``mounts``: what the
    sandbox has, each with its path here and its path there. The links of this machine that lead to them are
    not in the sandbox, so both are compared by what they really are."""
    real = [(source.resolve(), target) for source, target in mounts]
    found = set()
    for path in {Path(one).resolve() for one in closed}:
        for source, target in real:
            if source.is_relative_to(path):
                found.add(str(target))
            elif path.is_relative_to(source):
                found.add(str(target / path.relative_to(source)))
    return sorted(found)


class ScriptSandbox(CodeSandbox, Protocol):
    """An execution environment with information available for script provenance."""

    def describe(self, owner: str) -> dict[str, Any]:
        """Return the execution backend and grant-time input fingerprints without paths."""
        ...


class DisposableSandbox(ScriptSandbox, Protocol):
    """An isolated worker sandbox with one command per workspace and no persistent files."""

    disposable: Literal[True]

    async def run_argv(
        self, owner: str, argv: tuple[str, ...], timeout_seconds: int
    ) -> Mapping[str, Any]:
        """Run a literal executable and arguments, returning the same result as run()."""
        ...


class SessionSandbox(ScriptSandbox, ProcessSandbox, Protocol):
    """Isolated commands with a private working copy scoped to the trusted session owner."""

    session_workspace: Literal[True]

    async def run_argv(
        self, owner: str, argv: tuple[str, ...], timeout_seconds: int, *,
        output: Callable[[str, bytes], None] | None = None, stop: asyncio.Event | None = None,
    ) -> Mapping[str, Any]:
        """Execute literal arguments with the same optional stream and stop signal as scripts."""
        ...
