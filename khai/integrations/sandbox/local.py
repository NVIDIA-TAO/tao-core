# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agents' scripts run in place, inside the gateway's own sandbox: ``LocalSandbox``.

For a gateway in an OpenShell sandbox, which may not create sandboxes of its own: the OpenShell
credential that could would let code in its sandbox escape it. A script is a child of the gateway,
narrowed by ``confine.py`` before it starts: it reads the system folders and the ``read_only``
folders (what is ``closed`` in them it can only list), writes only its owner's working folder, has no
network, cannot read other processes' memory or environment, and its own environment holds no
credentials. Each owner's working folder
(``root/<the gateway's run id>/<a hash of the owner>``) is kept for its next scripts until the
gateway restarts, and one owner's scripts cannot read another's. A ``private`` sandbox keeps its folders in
the gateway's (``root/<the gateway's run id>/<its own run id>``), so a restart deletes them as well.

A script is stopped when it passes its timeout, prints more than ``MAX_OUTPUT_BYTES`` or its tool call is
cancelled. Its launcher ends it, with all that it has started. If the launcher does not, the script's process
group is killed: one process after the other, twice, since an OpenShell sandbox refuses a signal to a group.
Only the start and end of each output stream are returned, as from ``OpenShellSandbox``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from khai.core.errors import ProviderError
from khai.integrations.sandbox import confine
from khai.integrations.sandbox.openshell import (
    MAX_OUTPUT_BYTES,
    READ_SECONDS,
    OutputCapture,
    WholeOutput,
    read_result,
    reading_source,
    script_result,
    script_source,
)

SYSTEM_READ = ("/usr", "/bin", "/lib", "/lib64", "/etc", "/proc", "/dev")
COMMANDS = {"bash": ("bash", "-s", "--"), "python": ("python3", "-")}
PATH = "/usr/local/bin:/usr/bin:/bin"  # the image's Python, not the gateway's virtual environment
MAX_RUNNING = 4  # scripts at a time; more wait for one to end
STOP_SECONDS = 2.0  # how long a launcher may take to end its script
KILL_WAIT_SECONDS = 5.0  # after a kill, how long its output may take to close


@dataclass(frozen=True)
class LocalSandboxSettings:
    """``read_only``: absolute folders scripts may read; ``closed``: gives the absolute folders and files in
    those that scripts may only list, asked for each script; ``root``: the folder of the owners' working
    folders, only the sandbox's; ``writable``: absolute folders scripts may also change; ``memory_bytes``:
    each script's address-space limit."""

    read_only: tuple[str, ...] = ()
    closed: Callable[[], Sequence[str]] = tuple
    writable: tuple[str, ...] = ()
    root: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "khai-exec")
    memory_bytes: int = 4 * 1024**3


class LocalSandbox:
    """The ``CodeSandbox`` of a gateway in an OpenShell sandbox: each script narrowed in place."""

    def __init__(self, settings: LocalSandboxSettings) -> None:
        self._settings = settings
        self.writable = settings.writable
        self._running = asyncio.Semaphore(MAX_RUNNING)
        self._launchers: set[int] = set()  # of the scripts running now; each leads a process group
        self._run = uuid.uuid4().hex[:12]  # this gateway's folder under root, which reap keeps

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int
    ) -> Mapping[str, Any]:
        source = script_source(interpreter, script)
        streams = OutputCapture(), OutputCapture()
        code, stopped = await self._execute(owner, interpreter, source, timeout_seconds, *streams)
        return script_result(code, stopped, *streams)

    async def read(self, owner: str, path: str, offset: int, size: int) -> bytes:
        data, errors = WholeOutput(), OutputCapture()
        source = reading_source(path, offset, size)
        code, stopped = await self._execute(owner, "python", source, READ_SECONDS, data, errors)
        return read_result(path, code, stopped, data, errors)

    def private(self, read_only: Sequence[str]) -> LocalSandbox:
        root = self._settings.root / self._run
        return LocalSandbox(replace(self._settings, read_only=tuple(read_only), writable=(), root=root))

    async def _execute(
        self,
        owner: str,
        interpreter: str,
        source: bytes,
        timeout_seconds: int,
        stdout: OutputCapture | WholeOutput,
        stderr: OutputCapture,
    ) -> tuple[int | None, str | None]:
        """Run one script in ``owner``'s folder. Its exit code, and why it was stopped."""
        folder = await asyncio.to_thread(self._folder, owner)
        rules = {
            "read": [*SYSTEM_READ, *self._settings.read_only],
            "closed": list(await asyncio.to_thread(self._settings.closed)),
            "write": [str(folder), "/dev/null", *self._settings.writable],
            "memory_bytes": self._settings.memory_bytes,
        }
        environment = {
            "PATH": PATH, "HOME": str(folder), "TMPDIR": str(folder), "LANG": "C.UTF-8",
            "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
        }
        async with self._running:
            try:
                process = await asyncio.create_subprocess_exec(
                    sys.executable, "-I", confine.__file__, json.dumps(rules), "--", *COMMANDS[interpreter],
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, cwd=folder, env=environment, start_new_session=True,
                )
            except OSError as error:
                raise ProviderError("sandbox_failed", f"The script could not be started: {error}") from None
            self._launchers.add(process.pid)
            try:
                return await _finish(process, source, timeout_seconds, stdout, stderr)
            finally:
                self._launchers.discard(process.pid)

    async def close(self) -> None:
        await asyncio.gather(*(asyncio.to_thread(_stop, launcher) for launcher in list(self._launchers)))
        await asyncio.to_thread(shutil.rmtree, self._settings.root / self._run, True)

    def reap(self) -> int:
        """Delete the working folders an earlier gateway left; how many gateways' folders."""
        root = self._settings.root
        if not root.is_dir():
            return 0
        # A gateway upgrading in place can share this root with leased execution
        # sessions. Only Workspaces may reap their active, staged or quarantined runs.
        left = [
            entry for entry in root.iterdir()
            if entry.name != self._run and not entry.name.startswith(("run-", ".run-"))
        ]
        for entry in left:
            shutil.rmtree(entry, ignore_errors=True)
        return len(left)

    def _folder(self, owner: str) -> Path:
        folder = self._settings.root / self._run / hashlib.sha256(owner.encode()).hexdigest()[:16]
        for path in reversed([folder, *folder.parents]):  # none is made for others to read
            if not path.is_dir():
                path.mkdir(mode=0o700, exist_ok=True)
        return folder


async def _finish(
    process: asyncio.subprocess.Process,
    source: bytes,
    timeout_seconds: int,
    stdout: OutputCapture | WholeOutput,
    stderr: OutputCapture,
) -> tuple[int | None, str | None]:
    """Feed the script its source, read its output and wait for its end, within its limits. Its exit code, and
    why it was stopped."""
    received, stopped = 0, None

    async def stop(reason: str) -> None:
        nonlocal stopped
        if stopped is None:
            stopped = reason
            await asyncio.to_thread(_stop, process.pid)

    async def feed() -> None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            process.stdin.write(source)
            await process.stdin.drain()
        process.stdin.close()

    async def read(stream: asyncio.StreamReader, output: OutputCapture | WholeOutput) -> None:
        nonlocal received
        while data := await stream.read(1 << 16):
            output.add(data)
            received += len(data)
            if received > MAX_OUTPUT_BYTES:
                await stop("output_limit")
                return

    async def communicate() -> int:
        await asyncio.gather(feed(), read(process.stdout, stdout), read(process.stderr, stderr))
        return await process.wait()

    task = asyncio.ensure_future(communicate())
    try:
        code: int | None = await asyncio.wait_for(asyncio.shield(task), timeout_seconds)
    except TimeoutError:
        await stop("timeout")
        try:  # what a launcher has not ended may hold the output open
            code = await asyncio.wait_for(task, KILL_WAIT_SECONDS)
        except TimeoutError:
            code = None
    except asyncio.CancelledError:
        await stop("cancelled")
        raise
    finally:
        task.cancel()
    return None if stopped else code, stopped


def _stop(launcher: int) -> None:
    """End a script: its launcher does it, with all that the script has started. Then kill what is still
    there of its process group. It blocks for as long as this takes."""
    with contextlib.suppress(OSError):
        os.kill(launcher, signal.SIGTERM)
    deadline = time.monotonic() + STOP_SECONDS
    while _fields(launcher)[:1] not in ([], ["Z"]) and time.monotonic() < deadline:
        time.sleep(0.02)
    _kill(launcher)


def _kill(group: int) -> None:
    """Kill every process of ``group``: a signal to the group, then to each member, twice."""
    with contextlib.suppress(OSError):
        os.killpg(group, signal.SIGKILL)
    for _ in range(2):
        for pid in _members(group):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


def _members(group: int) -> list[int]:
    processes = [int(name) for name in os.listdir("/proc") if name.isdigit()]
    return [process for process in processes if _fields(process)[2:3] == [str(group)]]


def _fields(process: int) -> list[str]:
    """What the kernel says of a process after its command: its state, its parent, its group, and more. Empty
    when there is none."""
    try:
        return Path(f"/proc/{process}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return []
