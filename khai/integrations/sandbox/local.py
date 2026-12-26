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
gateway restarts, and one owner's scripts cannot read another's.

A script runs in a process group of its own. Its processes are killed when it passes its timeout,
prints more than ``MAX_OUTPUT_BYTES`` or its tool call is cancelled: one by one, twice, since an
OpenShell sandbox refuses a signal to a process group. Only the start and end of each output stream
are returned, as from ``OpenShellSandbox``.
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
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import INTERPRETERS
from khai.integrations.sandbox import confine
from khai.integrations.sandbox.openshell import MAX_OUTPUT_BYTES, MAX_SCRIPT_BYTES, OutputCapture

SYSTEM_READ = ("/usr", "/bin", "/lib", "/lib64", "/etc", "/proc", "/dev")
COMMANDS = {"bash": ("bash", "-s", "--"), "python": ("python3", "-")}
PATH = "/usr/local/bin:/usr/bin:/bin"  # the image's Python, not the gateway's virtual environment
MAX_RUNNING = 4  # scripts at a time; more wait for one to end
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
        self._groups: set[int] = set()  # the process groups of the scripts running now
        self._run = uuid.uuid4().hex[:12]  # this gateway's folder under root, which reap keeps

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int
    ) -> Mapping[str, Any]:
        if interpreter not in INTERPRETERS:
            raise ValidationError("invalid_interpreter", f"No interpreter is named {interpreter!r}")
        source = script.encode()
        if len(source) > MAX_SCRIPT_BYTES:
            raise ValidationError(
                "script_too_large", f"A script is at most {MAX_SCRIPT_BYTES} bytes; write a long one in parts"
            )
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
            self._groups.add(process.pid)
            try:
                return await _finish(process, source, timeout_seconds)
            finally:
                self._groups.discard(process.pid)

    async def close(self) -> None:
        for group in list(self._groups):
            _kill(group)
        await asyncio.to_thread(shutil.rmtree, self._settings.root / self._run, True)

    def reap(self) -> int:
        """Delete the working folders an earlier gateway left; how many gateways' folders."""
        root = self._settings.root
        left = [entry for entry in root.iterdir() if entry.name != self._run] if root.is_dir() else []
        for entry in left:
            shutil.rmtree(entry, ignore_errors=True)
        return len(left)

    def _folder(self, owner: str) -> Path:
        run = self._settings.root / self._run
        folder = run / hashlib.sha256(owner.encode()).hexdigest()[:16]
        self._settings.root.mkdir(mode=0o700, exist_ok=True)
        run.mkdir(mode=0o700, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)
        return folder


async def _finish(process: asyncio.subprocess.Process, source: bytes, timeout_seconds: int) -> dict[str, Any]:
    """Feed the script its source, read its output and wait for its end, within its limits."""
    outputs = {"stdout": OutputCapture(), "stderr": OutputCapture()}
    received, stopped = 0, None

    def stop(reason: str) -> None:
        nonlocal stopped
        if stopped is None:
            stopped = reason
            _kill(process.pid)

    async def feed() -> None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            process.stdin.write(source)
            await process.stdin.drain()
        process.stdin.close()

    async def read(stream: asyncio.StreamReader, output: OutputCapture) -> None:
        nonlocal received
        while data := await stream.read(1 << 16):
            output.add(data)
            received += len(data)
            if received > MAX_OUTPUT_BYTES:
                stop("output_limit")
                return

    async def communicate() -> int:
        await asyncio.gather(
            feed(), read(process.stdout, outputs["stdout"]), read(process.stderr, outputs["stderr"])
        )
        return await process.wait()

    task = asyncio.ensure_future(communicate())
    try:
        code: int | None = await asyncio.wait_for(asyncio.shield(task), timeout_seconds)
    except TimeoutError:
        stop("timeout")
        try:  # a process that left the group may hold the output open
            code = await asyncio.wait_for(task, KILL_WAIT_SECONDS)
        except TimeoutError:
            code = None
    except asyncio.CancelledError:
        stop("cancelled")
        task.cancel()
        raise
    stdout, stderr = outputs["stdout"], outputs["stderr"]
    return {
        "exit_code": None if stopped else code,
        "stopped": stopped,
        "stdout": stdout.text(),
        "stderr": stderr.text(),
        "truncated": stopped == "output_limit" or bool(stdout.omitted or stderr.omitted),
    }


def _kill(group: int) -> None:
    """Kill every process of ``group``: a signal to the group, then to each member, twice."""
    with contextlib.suppress(OSError):
        os.killpg(group, signal.SIGKILL)
    for _ in range(2):
        for pid in _members(group):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


def _members(group: int) -> list[int]:
    members = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            fields = Path(entry.path, "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[2:3] == [str(group)]:  # after the command: state, parent, group
            members.append(int(entry.name))
    return members
