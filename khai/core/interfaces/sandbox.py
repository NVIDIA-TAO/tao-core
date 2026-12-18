# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sandbox in which agents run the scripts they write (the ``exec_bash`` and ``exec_python``
tools)."""

import asyncio
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from khai.core.contracts.scope import SessionKey
from khai.core.contracts.script_provenance import ScriptRecord

INTERPRETERS = ("bash", "python")


class ScriptProvenanceStore(Protocol):
    """Persist scoped evidence independently of sandbox workspaces and tool outputs."""

    async def start(self, session: SessionKey, record: ScriptRecord) -> None:
        """Create a unique pending attempt before dispatch."""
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
    """Runs an agent's script away from the gateway: no network, only the files the
    implementation mounts. Each owner has one sandbox, kept between scripts, so the files a script
    writes in its working folder are there for the next one."""

    writable: tuple[str, ...]  # absolute folders a script may also change, besides its working folder

    def describe(self, owner: str) -> dict[str, Any]:
        """Return the execution backend and grant-time input fingerprints without paths."""
        ...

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
