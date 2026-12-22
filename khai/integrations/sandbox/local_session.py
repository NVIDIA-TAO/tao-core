# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Confined, single-owner script execution inside the gateway's own OpenShell sandbox.

A workspace lease lasts through process cleanup. A busy marker survives a gateway crash or
unconfirmed stop so that another gateway cannot reap potentially live files. Scripts run as
a fresh process group. The launcher prevents changing groups. With an explicit delegation a
fresh cgroup also enforces aggregate limits and confirms termination of the entire tree.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import INTERPRETERS
from khai.integrations.sandbox import cgroups
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.openshell import (
    MAX_OUTPUT_BYTES,
    MAX_SCRIPT_BYTES,
    OutputCapture,
)
from khai.integrations.sandbox.session import process_slot
from khai.integrations.sandbox.workspaces import Workspaces

COMMANDS = {"bash": ("bash", "-s", "--"), "python": ("python3", "-")}
MAX_RUNNING = 4
KILL_WAIT_SECONDS = 5.0
DirectoryGrant = tuple[str, int, int]  # absolute directory path, device and inode


@dataclass(frozen=True)
class LocalSandboxSettings:
    """Static folders are shared by explicit operator grant. The inputs callback grants additional
    read-only folders to one owner. Resource limits other than max_running apply per process unless
    the gateway has a delegated cgroup parent, which additionally bounds aggregate memory and tasks.
    """

    read_only: tuple[str, ...] = ()
    writable: tuple[str, ...] = ()
    root: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "khai-sessions")
    memory_bytes: int = 4 * 1024**3
    file_bytes: int = 256 * 1024**2
    cpu_seconds: int = 600
    max_running: int = MAX_RUNNING
    max_processes: int = 64
    cgroup_parent: Path | None = None
    inputs: Callable[[str], tuple[DirectoryGrant, ...]] | None = None

    def __post_init__(self) -> None:
        limits = (self.memory_bytes, self.file_bytes, self.cpu_seconds, self.max_running, self.max_processes)
        if any(type(value) is not int or not 0 < value <= sys.maxsize for value in limits):
            raise ValidationError("invalid_config", "Execution limits must be positive integers")
        if not self.root.is_absolute() or ".." in self.root.parts or self.root == Path("/"):
            raise ValidationError("invalid_config", "Execution requires an absolute private root")
        if any(self.root.is_relative_to(path) for path in confine.SYSTEM_READ):
            raise ValidationError("invalid_config", "The execution root cannot be system-readable")


class LocalSandbox:
    """Run at most one command per owner and a bounded number across the gateway."""

    def __init__(self, settings: LocalSandboxSettings) -> None:
        self._settings = settings
        self.writable = settings.writable
        self._running = asyncio.Semaphore(settings.max_running)
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._active: set[_Command] = set()
        self._closed = False
        self._folders = Workspaces(settings.root)
        self._groups: cgroups.CgroupLimits | None = None
        if settings.cgroup_parent is not None:
            self._groups = cgroups.CgroupLimits(
                settings.cgroup_parent, settings.memory_bytes, settings.max_processes
            )
            try:
                self._groups.probe()
            except OSError:
                raise ProviderError("sandbox_unavailable", "The delegated cgroup probe failed") from None

    @property
    def inputs(self) -> Callable[[str], tuple[DirectoryGrant, ...]] | None:
        """The trusted input adapter selected by the application."""
        return self._settings.inputs

    def describe(self, owner: str) -> dict[str, Any]:
        """The in-place provider has no host-session directory grants or pinned worker image."""
        return {"backend": "local"}

    def capabilities(self) -> dict[str, bool]:
        """Report what this provider enforces. A per-file limit is never a disk quota."""
        delegated = self._groups is not None
        return {
            "aggregate_cpu": delegated,
            "aggregate_memory": delegated,
            "aggregate_processes": delegated,
            "disk_quota": False,
            "process_group_cleanup": True,
            "process_tree_termination": delegated,
        }

    @contextlib.asynccontextmanager
    async def workspace(self, owner: str) -> AsyncIterator[Path]:
        """Lease a private directory for one script or trusted publication, never both."""
        key = hashlib.sha256(owner.encode()).hexdigest()
        async with self._locks.setdefault(key, asyncio.Lock()):
            self._check_open()
            try:
                folder = await asyncio.to_thread(self._folders.owner, key)
                if await asyncio.to_thread(_marker(folder).exists):
                    raise ProviderError(
                        "sandbox_quarantined", "The last script's cleanup is uncertain. Do not retry."
                    )
            except OSError:
                raise ProviderError("sandbox_unavailable", "No private workspace is available") from None
            self._check_open()
            yield folder

    def _check_open(self) -> None:
        if self._closed:
            raise ProviderError("sandbox_closed", "The sandbox is closing")

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int
    ) -> Mapping[str, Any]:
        """Run a confined script and retain the workspace lease until its cleanup is known."""
        return await self.run_process(owner, interpreter, script, timeout_seconds)

    async def run_process(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        output: Callable[[str, bytes], None] | None = None, stop: asyncio.Event | None = None,
    ) -> Mapping[str, Any]:
        """Stream from the existing pipe readers and keep the lease until the process group is gone."""
        if interpreter not in INTERPRETERS:
            raise ValidationError("invalid_interpreter", f"No interpreter is named {interpreter!r}")
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValidationError("invalid_timeout", "A script timeout must be a positive integer")
        source = script.encode()
        if len(source) > MAX_SCRIPT_BYTES:
            raise ValidationError(
                "script_too_large", f"A script is at most {MAX_SCRIPT_BYTES} bytes. Write it in parts."
            )
        async with process_slot(self.workspace(owner), self._running, stop) as (_, folder):
            if folder is None:
                return {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed"}
            self._check_open()
            command = _Command(output, stop)
            self._active.add(command)
            operation = asyncio.create_task(
                self._execute(command, owner, folder, interpreter, source, timeout_seconds)
            )
            try:
                return await asyncio.shield(operation)
            except asyncio.CancelledError:
                # Cancellation can arrive during spawn, before a child handle exists.
                command.stop("cancelled")
                while not operation.done():
                    with contextlib.suppress(asyncio.CancelledError, ProviderError):
                        await asyncio.shield(operation)
                raise
            finally:
                self._active.discard(command)

    async def _execute(
        self, command: _Command, owner: str, folder: Path, interpreter: str, source: bytes, timeout: int
    ) -> Mapping[str, Any]:
        marker = _marker(folder)
        try:
            rules, environment = await asyncio.to_thread(self._policy, owner, folder)
            if command.should_stop():
                return {"exit_code": None, "stopped": command.stopped, "cleanup": "confirmed"}
            group = await asyncio.to_thread(self._groups.create) if self._groups else None
        except OSError:
            raise ProviderError("sandbox_unavailable", "Cannot enforce the requested script policy") from None
        if group is not None:
            rules["cgroup"] = str(group)
        try:
            await asyncio.to_thread(marker.touch, exist_ok=False)
            try:
                process = await asyncio.create_subprocess_exec(
                    sys.executable, "-I", confine.__file__, json.dumps(rules), "--", *COMMANDS[interpreter],
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, cwd=folder, env=environment, start_new_session=True,
                )
            except OSError:
                await asyncio.to_thread(marker.unlink)
                raise
        except OSError:
            if group is not None:
                await asyncio.to_thread(group.rmdir)
            raise ProviderError("sandbox_failed", "The script could not be started") from None
        result = await command.finish(process, source, timeout, group)
        if result["cleanup"] == "confirmed":
            await asyncio.to_thread(marker.unlink)
        return result

    def _policy(self, owner: str, folder: Path) -> tuple[dict[str, Any], dict[str, str]]:
        settings = self._settings
        inputs = settings.inputs(owner) if settings.inputs else ()
        grants = [(*_identity(folder), True)]
        for path, device, inode in inputs:
            self._check_grant(Path(path))
            grants.append((path, device, inode, False))
        for paths, writable in ((settings.read_only, False), (settings.writable, True)):
            for path in paths:
                self._check_grant(Path(path))
                grants.append((*_identity(Path(path)), writable))
        rules = {
            "read": confine.SYSTEM_READ, "write": ["/dev/null"], "grants": grants,
            "memory_bytes": settings.memory_bytes, "cpu_seconds": settings.cpu_seconds,
            "file_bytes": settings.file_bytes,
        }
        environment = confine.environment(folder)
        if inputs:
            environment["KHAI_INPUTS_JSON"] = json.dumps([path for path, _, _ in inputs])
        return rules, environment

    def _check_grant(self, path: Path) -> None:
        protected = (self._settings.root, Path("/proc"), Path("/dev"), Path("/sys"),
                     *(Path(root) for root in confine.SYSTEM_READ))
        if path.anchor != "/" or ".." in path.parts or any(
            root.is_relative_to(path) or path.is_relative_to(root) for root in protected
        ):
            raise ValidationError("invalid_grant", "Unsafe script directory grant")

    async def close(self) -> None:
        """Stop active commands, await all current leases and delete only confirmed idle workspaces."""
        self._closed = True
        for command in self._active:
            command.stop("shutdown")
        for lock in list(self._locks.values()):
            async with lock:
                pass
        await asyncio.to_thread(self._folders.close)

    def reap(self) -> int:
        """Validate the scratch root and delete only previous idle gateways with expired leases."""
        try:
            return self._folders.reap()
        except OSError:
            raise OSError("The private execution directory could not be secured") from None


def _identity(folder: Path) -> DirectoryGrant:
    fd = confine.directory(folder)
    try:
        info = os.fstat(fd)
        return str(folder), info.st_dev, info.st_ino
    finally:
        os.close(fd)


def _marker(folder: Path) -> Path:
    return folder.parent / f".active-{folder.name}"


class _Command:
    """Keep draining both pipes while observing the parent and terminating any descendants."""

    def __init__(
        self, output: Callable[[str, bytes], None] | None, stop: asyncio.Event | None,
    ) -> None:
        self._output = output
        self._cancel = stop
        self.stopped: str | None = None
        self.outputs = {"stdout": OutputCapture(), "stderr": OutputCapture()}

    def should_stop(self) -> bool:
        """Check cancellation without overwriting an earlier stop reason."""
        if self._cancel is not None and self._cancel.is_set():
            self.stop("cancelled")
        return self.stopped is not None

    def stop(self, reason: str) -> None:
        """Record the first stop request independently of cleanup confirmation."""
        if self.stopped is None:
            self.stopped = reason

    async def _read(self, name: str, stream: asyncio.StreamReader) -> None:
        while data := await stream.read(1 << 16):
            self.outputs[name].add(data)
            if sum(output.size for output in self.outputs.values()) > MAX_OUTPUT_BYTES:
                self.stop("output_limit")
            elif self._output is not None:
                self._output(name, data)

    async def finish(
        self, process: asyncio.subprocess.Process, source: bytes, timeout: int, group: Path | None
    ) -> dict[str, Any]:
        """Observe leader exit without waiting indefinitely on pipes inherited by background children."""
        started = time.monotonic()
        streams = asyncio.gather(
            _feed(process.stdin, b"" if self.should_stop() else source),
            self._read("stdout", process.stdout), self._read("stderr", process.stderr),
            process.wait(),
        )
        # asyncio's wait() can wait for pipe EOF even after the leader has exited.
        while process.returncode is None and not self.should_stop():
            if time.monotonic() - started >= timeout:
                self.stop("timeout")
                break
            await asyncio.sleep(0.02)
        confirmed = await asyncio.to_thread(_terminate, process.pid, group)
        try:
            await asyncio.wait_for(streams, KILL_WAIT_SECONDS)
        except (asyncio.TimeoutError, OSError):
            confirmed = False
        stdout, stderr = self.outputs["stdout"], self.outputs["stderr"]
        return {
            "exit_code": None if self.stopped else process.returncode,
            "stopped": self.stopped,
            "stdout": stdout.text(),
            "stderr": stderr.text(),
            "truncated": self.stopped == "output_limit" or bool(stdout.omitted or stderr.omitted),
            "cleanup": "confirmed" if confirmed else "uncertain",
            "duration_ms": int((time.monotonic() - started) * 1000),
            "stdout_bytes": stdout.size,
            "stderr_bytes": stderr.size,
        }


async def _feed(stream: asyncio.StreamWriter, source: bytes) -> None:
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        stream.write(source)
        await stream.drain()
    stream.close()


def _terminate(group: int, cgroup: Path | None) -> bool:
    """Confirm process-group exit and, if delegated, an empty cgroup after termination."""
    if cgroup is None:
        return confine.terminate_group(group)
    try:
        cgroups.kill(cgroup)
    except OSError:
        confine.terminate_group(group)
        return False
    # On a launch cancellation the trusted child may not have joined the cgroup yet.
    if not confine.terminate_group(group):
        return False
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    try:
        while cgroups.populated(cgroup):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.025)
        cgroup.rmdir()
        return True
    except OSError:
        return False
