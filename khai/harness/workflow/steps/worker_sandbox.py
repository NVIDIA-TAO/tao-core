# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sandbox of an agent step on a worker. The agent works in the gateway, and its scripts run there.

    the container of the try is opened -> its files reach the worker -> the worker makes the sandbox
    -> scripts run and files are read -> the container is closed, and the sandbox is deleted with it

The container only holds the place: the image, the files and the GPUs of the step, which no other step gets
meanwhile. A script is sent with one call and asked about with others, so it can run for longer than a call
may take, and a connection that breaks for a moment costs nothing.

An agent hears of what it can do something about: a script that is too long, a file that is not there. It can
do nothing about a worker that has lost the sandbox, so that ends its work at once, and the step fails.
"""

import asyncio
import logging
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from khai.core.contracts.sandboxes import MAX_PART_BYTES, CodeRun, FilePart
from khai.core.errors import KhaiError, ProviderError
from khai.core.workflow.names import Cause
from khai.harness.logs import log_event
from khai.harness.workflow.files import StepFiles, carried
from khai.harness.workflow.site_containers import SiteContainers
from khai.harness.workflow.steps import ScriptCall, StepCall, StepDeferred, StepFailed
from khai.harness.workflow.store import StepKey, WorkflowStore
from khai.harness.workflow.workers import Placement, free_gpus

_LOGGER = logging.getLogger(__name__)
PAUSE_SECONDS, MAX_PAUSE_SECONDS = 0.2, 2.0  # between two questions about a script
_FOR_THE_AGENT = frozenset({"file_unreadable", "sandbox_failed"})  # the worker's errors that it can act on


class WorkerSandbox:
    """The ``CodeSandbox`` of the try ``call``, on its worker. ``closed``: gives what no script may read, by
    its paths there, asked for each script. ``give_up``: called with the reason when the worker has lost the
    sandbox.

    ``seconds``: how long scripts have run. ``uncertain``: the end of one was never seen, so it may be more.
    """

    writable: tuple[str, ...] = ()

    def __init__(
        self,
        containers: SiteContainers,
        call: StepCall | ScriptCall,
        closed: Callable[[], Sequence[str]],
        give_up: Callable[[StepFailed], None],
    ) -> None:
        self.containers, self.call, self.container = containers, call, containers.of(call)
        self._closed, self._give_up = closed, give_up
        self.seconds, self.uncertain = 0.0, False

    def open(self, files: StepFiles | None) -> None:
        """Open the container, give the worker the ``files`` that it lacks, and let it make the sandbox. It
        blocks for as long as this takes. ``StepDeferred`` when the worker cannot take the step now,
        ``StepFailed`` when it cannot at all."""
        call, container, site = self.call, self.container, self.containers.site
        worker = self.containers.worker(call)
        with self.containers.told(call):
            if container.is_open():  # by a gateway that broke off
                container.close()
            # A standalone script travels in CodeRun. It has no site files or mounts.
            way = self.containers.way(worker, container) if files is not None else None
            user = None if way is None or carried(way) else site.user or _own_user()
            profile = self.containers.profile(call, way.mounts(files) if way else {}, user)
            self.containers.check_ready(container, profile)
            container.open(profile)
            if way is not None:
                if carried(way):
                    call.say(f"its files, which go to the worker {worker.worker_id}")
                way.send(files, container.move)
            call.say(f"its sandbox on the worker {worker.worker_id}")
            container.open_sandbox()
        log_event(
            _LOGGER,
            "workflow.sandbox_opened",
            plan_id=call.plan_id,
            step=str(call.key),
            container=container.name,
            worker_id=worker.worker_id,
            gpus=list(call.placement.gpus),
            image=profile.image,
            files=way.KIND if way else "none",
        )

    async def run(self, owner: str, interpreter: str, script: str, timeout_seconds: int) -> Mapping[str, Any]:
        """Run a script, and wait for its end."""
        code = CodeRun(
            run_id=uuid.uuid4().hex,
            interpreter=interpreter,
            script=script,
            timeout_seconds=timeout_seconds,
            closed=tuple(await asyncio.to_thread(self._closed)),
        )
        before, pause, ended = self.seconds, PAUSE_SECONDS, False
        try:
            seen = await self._ask(self.container.run_code, code)
            while not seen.ended:
                self.seconds = before + seen.seconds
                await asyncio.sleep(pause)
                pause = min(1.5 * pause, MAX_PAUSE_SECONDS)
                seen = await self._ask(self.container.code_result, code.run_id)
            self.seconds, ended = before + seen.seconds, True
        finally:
            self.uncertain = self.uncertain or not ended
        return {
            "exit_code": seen.exit_code,
            "stopped": seen.stopped,
            "stdout": seen.stdout,
            "stderr": seen.stderr,
            "truncated": seen.truncated,
        }

    async def read(self, owner: str, path: str, offset: int, size: int) -> bytes:
        """The next ``size`` bytes of a file, in parts that fit in a message."""
        closed, data = tuple(await asyncio.to_thread(self._closed)), bytearray()
        while len(data) < size:
            wanted = min(MAX_PART_BYTES, size - len(data))
            part = FilePart(path=path, offset=offset + len(data), size=wanted, closed=closed)
            received = await self._ask(self.container.read_file, part)
            data += received
            if len(received) < wanted:
                break
        return bytes(data)

    async def close(self) -> None:
        """Close the container, which deletes the sandbox, and wait for it."""
        await asyncio.to_thread(self.containers.let_go, self.call, self.container)

    async def _ask(self, work: Callable[[Any], Any], argument: Any) -> Any:
        try:
            return await asyncio.to_thread(work, argument)
        except KhaiError as error:
            if error.code not in _FOR_THE_AGENT:
                worker_id = self.container.worker_id
                text = f"The worker {worker_id} lost the sandbox of the step: {error.message} ({error.code})"
                details = {"worker_id": worker_id, "code": error.code}
                self._give_up(StepFailed(Cause.WORKER_LOST, text, details))
            raise


def _own_user() -> str | None:
    """This process's user and group, who can read the files that it has laid out. None for root, as whom
    OpenShell runs nothing."""
    return f"{os.getuid()}:{os.getgid()}" if os.getuid() else None


async def run_worker_script(
    containers: SiteContainers,
    image: str,
    store: WorkflowStore | None,
    worker: str,
    device: int | None,
    interpreter: str,
    script: str,
    timeout_seconds: int,
) -> Mapping[str, Any]:
    """One Intake call on a named worker, without a plan. The worker enforces GPU exclusivity."""
    registration = next((w for w in containers.computes.workers() if w.worker_id == worker), None)
    if registration is None:
        raise ProviderError("worker_unavailable", f"Worker {worker} is not connected to this site.")
    if registration.sandbox_error is not None:
        raise ProviderError("sandbox_unavailable", f"Worker {worker}: {registration.sandbox_error}")
    booked = (await asyncio.to_thread(store.booked)).get(worker, {}) if store else {}
    wanted = {"gpu_devices": [device]} if device is not None else {}
    devices = free_gpus(registration, wanted, booked)
    if not devices:
        raise ProviderError("gpu_unavailable", f"Worker {worker} has no matching unbooked GPU.")

    for index in devices:
        key = StepKey(uuid.uuid4().hex, "script", 0, 1)
        call = ScriptCall(key, Placement(worker, (index,)), image, timeout_seconds)
        sandbox = WorkerSandbox(containers, call, tuple, lambda error: None)
        opening = asyncio.create_task(asyncio.to_thread(sandbox.open, None))
        try:
            try:
                await asyncio.shield(opening)
            except asyncio.CancelledError:
                # Closing before the thread finishes opening could leave a late sandbox on the worker.
                call.stopping.set()
                await asyncio.gather(opening, return_exceptions=True)
                raise
            except StepDeferred as busy:
                if index != devices[-1]:
                    continue  # only before sending the script, and only on this worker
                raise ProviderError("gpu_unavailable", str(busy)) from busy
            except StepFailed as error:
                raise ProviderError(error.cause.value, error.message) from error

            result = await sandbox.run(key.run_id, interpreter, script, timeout_seconds)
            return {**result, "worker": worker, "device": index, "duration_ms": round(sandbox.seconds * 1000)}
        finally:
            # Let the controller retry a dropped connection. There is no plan to clean up later.
            try:
                await asyncio.to_thread(sandbox.container.close)
            except (StepFailed, KhaiError) as error:
                raise ProviderError(
                    "sandbox_close_unconfirmed",
                    f"Worker {worker} did not confirm sandbox cleanup. Check GPU {index} before retrying.",
                ) from error


__all__ = ["WorkerSandbox", "run_worker_script"]
