# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sandboxes in which this worker runs the scripts of agents. The OpenShell of its own machine makes them.

    open, asked again until it is ready -> run a script, ask for its result -> read a file
    -> gone, asked again until nothing is left

A Project has at most one, and only when the host asks for it. It has the image, the files and the GPUs of the
Project's container, so a script reaches what the worker's launch policy has admitted for the Project, and
nothing else: all files only to read, and no network. How a script is started, narrowed and stopped is in
``khai.integrations.sandbox.openshell``.

OpenShell keeps a sandbox until someone deletes it, whatever becomes of this service, and a script in it may
still use a GPU. So a Project ends only when its sandbox is gone (``ExecutionWorker``), and a service that
starts first deletes what the one before has left: each sandbox carries the state folder of its worker as a
label.

Nobody switches this on. A worker looks at its machine when it starts (``unavailable``), and tells the host
that it can run the scripts of agents, or why not.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from pathlib import Path
from typing import Any, TypeVar

from khai.core.contracts.compute_projects import ProjectHandle
from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.errors import ConflictError, KhaiError, NotFoundError, ProviderError, ValidationError
from khai.integrations.compute.projects import project_identity
from khai.integrations.sandbox import confine, openshell
from khai.integrations.sandbox.openshell import OpenShellSandbox, OpenShellSandboxSettings

_LOGGER = logging.getLogger(__name__)

LANDLOCK_ABI = 3  # what OpenShell needs of the kernel: Linux 6.2
DOCKER = (28, 0)  # the first Docker that gives a sandbox its GPUs as OpenShell asks for them
DOCKER_LISTS_DEVICES = (28, 2)  # the first one whose ``info`` has the CDI devices that it found
CDI_GPU = "nvidia.com/gpu="
ANSWER_SECONDS = 60.0  # OpenShell is a service of the user, and may start after the worker
# For a container that names no limits of its own; without any, a script could take all of the machine.
MAX_CPUS = 8
MEMORY = "32Gi"
OPEN_SECONDS = 420.0  # from the first call of ``open`` until a first script has run
FIRST_SCRIPT_SECONDS = 60
READ_SECONDS = 20.0  # for a part of a file: a worker has 30 seconds to answer a command
CLOSE_SECONDS = 40.0  # how long a service that ends waits for its sandboxes to be deleted
PAUSE_SECONDS, MAX_PAUSE_SECONDS = 0.5, 30.0  # between two looks at what OpenShell still has
ANSWER_PAUSE_SECONDS = 2.0  # between two questions whether it is there
# Whether CUDA starts here and sees the GPUs of the sandbox. It needs the library of the driver and no other.
COUNT_GPUS = """
import ctypes, sys
try:
    cuda = ctypes.CDLL("libcuda.so.1")
except OSError as error:
    sys.exit(f"the NVIDIA driver is not there ({error})")
found = ctypes.c_int()
failed = cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(found))
if failed:
    sys.exit(f"CUDA does not start (error {failed})")
if found.value != WANTED:
    sys.exit(f"it has {found.value} GPUs, not {WANTED}")
"""
_USER = re.compile(r"(\d+)(?::(\d+))?")
_DOCKER_VERSION = re.compile(r"(\d{1,6})\.(\d{1,6})")
_T = TypeVar("_T")


async def unavailable(
    docker_info: Callable[[], Mapping[str, Any]],
    seconds: float = ANSWER_SECONDS,
    stop: asyncio.Event | None = None,
) -> str | None:
    """Why this worker cannot run the scripts of agents, in words that follow its name; None when it can.

    ``docker_info``: gives what Docker says of itself. Where all else is there, it waits up to ``seconds`` for
    OpenShell to answer, or until ``stop``. It makes no sandbox, so whether CUDA starts in one, and whether
    OpenShell may mount folders, is seen when the first one is opened."""
    why = await asyncio.to_thread(_lacks, docker_info)
    if why is None:
        why = await _unanswered(seconds, stop or asyncio.Event())
    if why is None:
        return None
    _LOGGER.info("This worker runs no scripts of agents: %s", why)
    return why.partition(":")[0]  # what follows can name folders of this machine


def _lacks(docker_info: Callable[[], Mapping[str, Any]]) -> str | None:
    """What this machine lacks, before OpenShell is asked anything."""
    if confine.landlock_abi() < LANDLOCK_ABI:
        return "its Linux is too old for OpenShell, which needs 6.2 or later"
    missing = openshell.missing()
    if missing is not None:
        return missing
    try:
        info = docker_info()
    except KhaiError as error:
        return f"its Docker does not answer: {error.message}"
    found = _DOCKER_VERSION.match(str(info.get("ServerVersion") or ""))
    version = (int(found[1]), int(found[2])) if found else None
    if version is None or version < DOCKER:
        return "its Docker is too old for sandboxes with GPUs, which need 28 or later"
    if version >= DOCKER_LISTS_DEVICES:  # an older one does not say, so there the first sandbox shows it
        devices = info.get("DiscoveredDevices") or ()  # left out when there are none
        if not any(str(one.get("ID", "")).startswith(CDI_GPU) for one in devices if isinstance(one, Mapping)):
            return "its Docker has no CDI devices for NVIDIA GPUs (nvidia-ctk cdi list shows them)"
    return None


async def _unanswered(seconds: float, stop: asyncio.Event) -> str | None:
    """Why OpenShell cannot be used after ``seconds``; None as soon as it answers."""
    end = time.monotonic() + seconds
    while (why := await asyncio.to_thread(openshell.silent)) is not None:
        left = end - time.monotonic()
        if left <= 0 or stop.is_set():
            return why
        try:
            await asyncio.wait_for(stop.wait(), min(left, ANSWER_PAUSE_SECONDS))
        except asyncio.TimeoutError:
            pass
    return None


class WorkerSandboxes:
    """The sandboxes of the worker with this ``state_dir``. Its calls belong to one event loop."""

    def __init__(self, state_dir: Path, client_factory: Callable[[], Any] | None = None) -> None:
        self._site = hashlib.sha256(str(Path(state_dir).resolve()).encode()).hexdigest()[:16]
        self._client_factory, self._service = client_factory, uuid.uuid4().hex[:12]
        self._all = self._made(OpenShellSandboxSettings(site=self._site))  # only to list and to delete
        self._projects: dict[str, _Sandbox] = {}  # by the digest of their Project, until ``forget``
        self._earlier: asyncio.Task[None] | None = None

    # ---- the service -------------------------------------------------------------------------------------
    def start(self) -> None:
        """Begin to delete what an earlier service of this worker has left."""
        self._earlier = _watched(self._until_none())

    async def settle(self, seconds: float = CLOSE_SECONDS) -> None:
        """Wait until all that is being deleted is gone, at most this long."""
        tasks = [self._earlier, *(one.ending for one in self._projects.values())]
        pending = [task for task in tasks if task is not None and not task.done()]
        if pending:
            await asyncio.wait(pending, timeout=seconds)

    async def close(self) -> None:
        """Delete every sandbox: the service ends. What cannot be deleted in time the next one deletes."""
        for one in self._projects.values():
            self._end(one)
        await self.settle()
        tasks = [task for task in (self._earlier, *(one.ending for one in self._projects.values())) if task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._all.close()

    # ---- the sandbox of a Project ------------------------------------------------------------------------
    def open(self, handle: ProjectHandle, container: ContainerSpec) -> bool:
        """Make the sandbox of a Project with this container; whether it is ready. The first call begins, the
        later ones ask. Once it has failed, each of them says why."""
        one = self._projects.get(handle.request_digest)
        if one is None:
            one = _Sandbox(self._made(self._settings(container)), handle)
            one.ready = _watched(self._make(one, len(container.resources.gpu_devices)))
            self._projects[handle.request_digest] = one
        if one.ending is not None:
            raise _not_open()
        if not one.ready.done():
            return False
        one.ready.result()
        return True

    def run(self, handle: ProjectHandle, code: CodeRun) -> CodeResult:
        """Start a script, unless one with its id has been started; what is known of it."""
        one = self._open(handle)
        digest = hashlib.sha256(json.dumps(code.to_dict(), sort_keys=True).encode()).hexdigest()
        run = one.runs.get(code.run_id)
        if run is None:
            run = one.runs[code.run_id] = _Run(digest, _watched(self._run(one, code)))
        elif run.digest != digest:
            raise ConflictError("code_run_conflict", "Another script has this id")
        return run.known(code.run_id)

    def result(self, handle: ProjectHandle, run_id: str) -> CodeResult:
        """What is known of a script, or why it could not run."""
        run = self._open(handle).runs.get(run_id)
        if run is None:
            raise NotFoundError("code_run_not_found", "No script with this id was started")
        return run.known(run_id)

    async def read(self, handle: ProjectHandle, part: FilePart) -> bytes:
        """One part of a file, as a script would read it."""
        one = self._open(handle)
        reading = one.sandbox.read(one.owner, part.path, part.offset, part.size, part.closed)
        try:
            return await asyncio.wait_for(reading, READ_SECONDS)
        except asyncio.TimeoutError:
            raise ProviderError(
                "sandbox_failed", f"{part.path} could not be read within {READ_SECONDS:.0f} seconds"
            ) from None

    def gone(self, handle: ProjectHandle) -> bool:
        """Whether nothing is left of the Project's sandbox. The first call stops its scripts and begins to
        delete it."""
        one = self._projects.get(handle.request_digest)
        if one is None:  # if it had one, an earlier service made it
            return _succeeded(self._earlier)
        return _succeeded(self._end(one))

    def forget(self, handle: ProjectHandle) -> None:
        """The Project has ended: nobody asks about its scripts any more."""
        one = self._projects.get(handle.request_digest)
        if one is not None and _succeeded(one.ending):
            del self._projects[handle.request_digest]

    # ---- how ---------------------------------------------------------------------------------------------
    def _made(self, settings: OpenShellSandboxSettings) -> OpenShellSandbox:
        return OpenShellSandbox(settings, self._client_factory, self._service)

    def _settings(self, container: ContainerSpec) -> OpenShellSandboxSettings:
        resources = container.resources
        if not all(number.isdigit() for number in resources.gpu_devices):
            raise ValidationError("invalid_sandbox_gpus", "The GPUs of a sandbox are named by their numbers")
        cpus, memory = str(min(MAX_CPUS, os.cpu_count() or 1)), MEMORY
        if resources.cpu_millis is not None:
            whole, rest = divmod(resources.cpu_millis, 1000)
            cpus = f"{resources.cpu_millis}m" if rest else str(whole)
        if resources.memory_bytes is not None:
            memory = f"{max(1, resources.memory_bytes >> 20)}Mi"
        return OpenShellSandboxSettings(
            image=container.image,
            mounts=container.mounts,
            gpus=resources.gpu_devices,
            user=_user(container.docker_options.get("user")),
            site=self._site,
            cpu=cpus,
            memory=memory,
        )

    def _open(self, handle: ProjectHandle) -> _Sandbox:
        one = self._projects.get(handle.request_digest)
        if one is None or one.ending is not None or not _succeeded(one.ready):
            raise _not_open()
        return one

    async def _make(self, one: _Sandbox, gpus: int) -> None:
        """Make a sandbox, and run a first script in it."""
        try:
            await asyncio.wait_for(self._first(one, gpus), OPEN_SECONDS)
        except asyncio.TimeoutError:
            raise ProviderError(
                "sandbox_unavailable", f"OpenShell made no sandbox within {OPEN_SECONDS:.0f} seconds"
            ) from None

    async def _first(self, one: _Sandbox, gpus: int) -> None:
        while await asyncio.to_thread(self._all.reap):  # a script from before may use the same GPUs
            await asyncio.sleep(PAUSE_SECONDS)
        first = ("python", f"WANTED = {gpus}{COUNT_GPUS}") if gpus else ("bash", "true")
        tried = await one.sandbox.run(one.owner, *first, FIRST_SCRIPT_SECONDS)
        if tried["exit_code"] != 0:
            why = tried["stderr"].strip() or tried["stopped"] or f"exit code {tried['exit_code']}"
            raise ProviderError("sandbox_unavailable", f"The sandbox cannot be used: {why}")

    async def _run(self, one: _Sandbox, code: CodeRun) -> CodeResult:
        started = time.monotonic()
        try:
            result = await one.sandbox.run(
                one.owner, code.interpreter, code.script, code.timeout_seconds, code.closed
            )
        except KhaiError as error:
            _LOGGER.warning("Script %s of %s could not run (error=%s)", code.run_id, one.name, error.code)
            raise
        seconds = time.monotonic() - started
        ended = result["stopped"] or f"exit code {result['exit_code']}"
        _LOGGER.info("Script %s of %s ended after %.1f s: %s", code.run_id, one.name, seconds, ended)
        return CodeResult(run_id=code.run_id, ended=True, seconds=seconds, **result)

    def _end(self, one: _Sandbox) -> asyncio.Task[None]:
        if one.ending is None:
            one.ending = _watched(self._delete(one))
        return one.ending

    async def _delete(self, one: _Sandbox) -> None:
        for task in (one.ready, *(run.task for run in one.runs.values())):
            task.cancel()
        await one.sandbox.close()  # it says what it could not delete
        await self._until_none(one.owner)

    async def _until_none(self, owner: str | None = None) -> None:
        """Delete the sandboxes of ``owner``, or those of an earlier service, until OpenShell has none."""
        pause, said = PAUSE_SECONDS, False
        while True:
            try:
                if not await asyncio.to_thread(self._all.reap, owner):
                    return
            except ProviderError as error:
                if not said:
                    _LOGGER.warning("Sandboxes of agents may be left; trying again: %s", error.message)
                    said = True
            await asyncio.sleep(pause)
            pause = min(2 * pause, MAX_PAUSE_SECONDS)


class _Run:
    """One script: what it was, and what becomes of it."""

    def __init__(self, digest: str, task: asyncio.Task[CodeResult]) -> None:
        self.digest, self.task, self.started = digest, task, time.monotonic()

    def known(self, run_id: str) -> CodeResult:
        if self.task.done():
            return self.task.result()
        return CodeResult(run_id=run_id, ended=False, seconds=time.monotonic() - self.started)


class _Sandbox:
    """The sandbox of one Project."""

    ready: asyncio.Task[None]  # done once a first script has run in it

    def __init__(self, sandbox: OpenShellSandbox, handle: ProjectHandle) -> None:
        self.sandbox, self.owner = sandbox, project_identity(handle.key)
        self.name = f"{handle.key.plan_id}/{handle.key.project_id}"
        self.runs: dict[str, _Run] = {}
        self.ending: asyncio.Task[None] | None = None


def _watched(work: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
    """A task whose failure is no warning when nobody asks about it any more."""
    task = asyncio.create_task(work)
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    return task


def _succeeded(task: asyncio.Task[Any] | None) -> bool:
    return task is not None and task.done() and not task.cancelled() and task.exception() is None


def _not_open() -> ConflictError:
    return ConflictError("sandbox_not_open", "This worker has no open sandbox for the Project")


def _user(option: str | None) -> tuple[int, int] | None:
    """Who runs the scripts: the user of the Project's container, when that is a number and not root. A user
    without a group has the group of the same number."""
    if option is None:
        return None
    numbers = _USER.fullmatch(option)
    if numbers is None:
        raise ValidationError(
            "invalid_sandbox_user", "OpenShell takes the user of a sandbox as a number, or <user>:<group>"
        )
    user, group = int(numbers[1]), int(numbers[2] or numbers[1])
    return (user, group) if user else None
