# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute plugin for a worker that enrolled itself with the host listener.

Workers are installed on their own machine by an operator running the setup
script from a checkout; see ``compute/scripts/setup_worker.sh``. Nothing here
provisions a target, reaches a target or starts a process: by the time a plugin
exists the worker has already registered over its own WebSocket connection.
"""

import asyncio
import concurrent.futures
import ipaddress
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration, has_gpu_devices, has_gpu_type
from khai.core.errors import ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.backends._base import TransportComputePlugin
from khai.integrations.compute.connections import HostWorkerListener
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.journal import JobJournal
from khai.integrations.compute.projects import ProjectJournal
from khai.integrations.compute.transport import WorkerTransport

JOBS_JOURNAL, PROJECTS_JOURNAL = "jobs.sqlite", "projects.sqlite"  # in the controller's journals folder
PLAN_OF_JOB = "json_extract(record, '$.handle.key.execution.plan_id')"  # a Job journal record's plan


class RegisteredComputePlugin(TransportComputePlugin):
    """Bind one registered worker to a configured scope and target.

    Supply either a ``listener`` the worker registered with or an injected
    ``transport``, never both. ``require_loopback`` refuses a listener bound to
    a routable interface, for compositions that intend a same-host worker. A
    listener that signs object URLs also lets this worker run transfer Jobs.
    """

    def __init__(
        self,
        scope: AccessScope,
        target_id: str,
        *,
        listener: HostWorkerListener | None = None,
        worker_id: str | None = None,
        transport: WorkerTransport | None = None,
        require_loopback: bool = False,
    ) -> None:
        if (listener is None) == (transport is None):
            raise ValidationError(
                "invalid_compute_transport", "Configure a listener or injected transport"
            )
        self.listener = listener
        self.worker_id = worker_id
        if listener is None:
            if worker_id is not None:
                raise ValidationError(
                    "invalid_compute_transport", "Worker identity requires a host listener"
                )
        else:
            if require_loopback and not ipaddress.ip_address(listener.bind_host).is_loopback:
                raise ValidationError(
                    "invalid_local_worker_transport", "Local workers require a loopback listener"
                )
            if not listener.open_enrollment:
                binding = listener.binding(worker_id)
                if binding.scope != scope or binding.target_id != target_id:
                    raise ValidationError(
                        "compute_binding_mismatch", "Worker binding does not match plugin"
                    )
            transport = listener.transport(worker_id)
        super().__init__(scope, target_id, transport)


def registered_controller(
    listener: HostWorkerListener,
    registration: WorkerRegistration,
    journals: Path,
    telemetry: TelemetryRecorder | None = None,
    *,
    pin_registration: bool = False,
) -> ComputeController:
    """A ComputeController for one worker registered with ``listener``: its plugin, and the Job and
    Project journals in ``journals`` (``jobs.sqlite``, ``projects.sqlite``; the folder is created).
    ``pin_registration`` prevents dispatch after that worker's identity or advertised devices change.
    Blocking file I/O: call it off the event loop."""
    if pin_registration:
        plugin = RegisteredComputePlugin(
            registration.scope, registration.target_id,
            transport=listener.transport(registration.worker_id, expected=registration),
        )
    else:
        plugin = RegisteredComputePlugin(
            registration.scope, registration.target_id, listener=listener, worker_id=registration.worker_id
        )
    journals.mkdir(parents=True, exist_ok=True)
    return ComputeController(
        scope=registration.scope,
        plugins={registration.target_id: plugin},
        journal=JobJournal(journals / JOBS_JOURNAL),
        projects=ProjectJournal(journals / PROJECTS_JOURNAL),
        telemetry=telemetry,
    )


def journal_job_records(journals: Path, plan_id: str) -> list[dict[str, Any]]:
    """The Job journal's record of each Job of ``plan_id`` (``journals/jobs.sqlite``), read from the file
    alone (opened read-only: no controller, worker or write): its ``job_id``, ``project_id`` and
    ``run_id``, its latest ``state``, ``exit_code`` and ``error``, its ``submission_state`` and when it
    was ``created_at`` and ``updated_at``, oldest first. The journal keeps a Job's latest snapshot only,
    not its transitions. Empty when there is no journal or it cannot be read."""
    path = journals / JOBS_JOURNAL
    if not path.is_file():
        return []
    try:
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    try:
        rows = db.execute(f"SELECT record FROM compute_jobs WHERE {PLAN_OF_JOB} = ?", (plan_id,)).fetchall()
    except sqlite3.Error:
        return []
    finally:
        db.close()
    found = []
    for (raw,) in rows:
        try:
            record = json.loads(raw)
            execution = record["handle"]["key"]["execution"]
        except (ValueError, KeyError, TypeError):
            continue
        snapshot = record.get("snapshot") or {}
        shown = ("state", "exit_code", "error", "created_at", "updated_at")
        found.append(
            {
                **{key: execution.get(key) for key in ("job_id", "project_id", "run_id")},
                **{key: snapshot.get(key) for key in shown},
                "submission_state": record.get("submission_state"),
            }
        )
    return sorted(found, key=lambda job: str(job.get("created_at") or ""))


CALL_SECONDS = 120.0  # one controller call
# Errors of a lost worker connection: the call is made again once the worker registers again (its accepted
# operations survive the loss and are never replayed, so a repeated call re-attaches)
RECONNECT_CODES = frozenset(
    {"worker_connection_unavailable", "worker_disconnected", "compute_worker_unavailable"}
)
# Errors of a worker that is connected but slow: a command got no reply within the request timeout (its
# outcome is unknown, the worker may still run it), or the host held a command back while the worker still
# runs ones it stopped waiting for. The call is made again after a pause that doubles each time, so the
# worker's queue drains instead of growing.
SLOW_WORKER_CODES = frozenset({"worker_reply_timeout", "worker_busy"})
_LOGGER = logging.getLogger(__name__)

# Moves objects between this host's files and object URLs ({object URL: local file}) with this host's own
# credentials: an upload puts each file at its URL, a download writes each object to its file.
ObjectMoves = Callable[[Mapping[str, Path]], Awaitable[Any]]


@dataclass(frozen=True)
class ComputeTimings:
    """How often to poll the worker and how long to wait for each stage."""

    poll_seconds: float = 2.0
    project_ready_seconds: float = 1800.0  # the first pull of an operation image can take many minutes
    worker_wait_seconds: float = 60.0
    submit_seconds: float = 3600.0  # how long a submit is retried while the worker is busy
    reconnect_seconds: float = 900.0  # retry window from a call's first failure (lost or slow worker)
    slow_worker_max_delay_seconds: float = 60.0  # the longest pause before calling a slow worker again


class RegisteredCompute:
    """A registered worker's ComputeController for callers on other threads (the gear sessions).

    ``connect`` returns the controller and is awaited once, on first use (``on_listener``: the given
    worker, else the first to register). ``start`` binds the event loop every ``call`` runs on.
    ``timings`` are the callers' waits (Job starts) and the worker wait. ``uploads`` and ``downloads``
    (None: none) move objects between local files and object URLs with this host's credentials, for
    callers that check the worker's transfers or run its Jobs over S3. ``journals`` is the folder of the
    controller's journals, which ``job_records`` reads for a diagnosis (None: not known).
    """

    def __init__(
        self,
        connect: Callable[[], Awaitable[ComputeController]],
        timings: ComputeTimings = ComputeTimings(),
        uploads: ObjectMoves | None = None,
        downloads: ObjectMoves | None = None,
        *,
        journals: Path | None = None,
    ) -> None:
        self.timings, self.uploads, self.downloads, self._connect = timings, uploads, downloads, connect
        self.journals = journals
        self._loop: asyncio.AbstractEventLoop | None = None
        self._controller: ComputeController | None = None
        self._connecting: asyncio.Lock | None = None

    def job_records(self, plan_id: str) -> list[dict[str, Any]]:
        """The Job journal's record of each Job of ``plan_id`` (``journal_job_records``), read from its
        file without the controller or a worker, so a diagnosis has it while no worker is connected;
        empty when the journals' folder is not known."""
        return [] if self.journals is None else journal_job_records(self.journals, plan_id)

    @classmethod
    def on_listener(
        cls,
        listener: HostWorkerListener,
        journals: Path,
        worker_id: str | None = None,
        timings: ComputeTimings = ComputeTimings(),
        uploads: ObjectMoves | None = None,
        downloads: ObjectMoves | None = None,
        *,
        telemetry: TelemetryRecorder | None = None,
    ) -> "RegisteredCompute":
        """The controller of ``worker_id`` (any worker when None) once it registers with ``listener``
        within ``timings.worker_wait_seconds``; its journals in ``journals``."""

        async def connect() -> ComputeController:
            wait = timings.worker_wait_seconds
            try:
                if worker_id is None:
                    registration = await listener.wait_for_any_worker(timeout_seconds=wait)
                else:
                    registration = await listener.wait_for_worker(worker_id, timeout_seconds=wait)
            except ProviderError:
                worker = f"worker {worker_id}" if worker_id else "a worker"
                raise ProviderError(
                    "compute_worker_unavailable", f"No {worker} registered within {wait:g} s", retryable=True
                ) from None
            return await asyncio.to_thread(registered_controller, listener, registration, journals, telemetry)

        return cls(connect, timings, uploads, downloads, journals=journals)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def controller(self) -> ComputeController:
        """The worker's ComputeController, connected once."""
        if self._connecting is None:
            self._connecting = asyncio.Lock()
        async with self._connecting:
            if self._controller is None:
                self._controller = await self._connect()
            return self._controller

    def call(self, work: Callable[[Any], Awaitable[Any]], timeout_seconds: float = CALL_SECONDS) -> Any:
        """``work(controller)`` run on the bound loop; its result. A lost worker connection
        (``RECONNECT_CODES``: the worker or the gateway restarted, the link dropped) is not the call's
        failure: it is made again every ``poll_seconds`` until the worker registers again. Nor is a worker
        that is connected but slow (``SLOW_WORKER_CODES``: a command got no reply in time, or the worker is
        still running commands the host stopped waiting for): the call is made again after ``poll_seconds``,
        doubled after each such failure up to ``timings.slow_worker_max_delay_seconds``.

        The first attempt has the whole ``timeout_seconds``, however long it runs; the retry window,
        ``timings.reconnect_seconds``, starts when it fails, so a long first attempt (a Project's first image
        pull, a Job start) never leaves a lost worker without time to come back. No pause or retry runs past
        that window: a retry gets the time left when that is less than ``timeout_seconds``, and once the
        window is spent the last of these errors is the call's (also when a retry it cut short times out).
        ``compute_not_started`` before ``start``, ``compute_call_timeout`` (cancelled) past the timeout;
        refused on the loop's own thread, which it would block."""
        deadline: float | None = None  # set when the first attempt fails: reconnect_seconds from then on
        failure: ProviderError | None = None  # the last connection-loss or slow-worker error
        attempt, slow_delay = 0, self.timings.poll_seconds
        while True:
            attempt += 1
            budget = timeout_seconds
            if deadline is not None:
                budget = min(timeout_seconds, deadline - time.monotonic())
                if budget <= 0:
                    raise failure
            try:
                return self._call_once(work, budget)
            except ProviderError as error:
                if failure is not None and budget < timeout_seconds and error.code == "compute_call_timeout":
                    raise failure from None  # the window, not the caller's timeout, ran out
                if error.code not in RECONNECT_CODES | SLOW_WORKER_CODES:
                    raise
                failure = error
                if deadline is None:
                    deadline = time.monotonic() + self.timings.reconnect_seconds
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                if error.code in RECONNECT_CODES:
                    _LOGGER.warning(
                        "Worker connection lost (%s); waiting for the worker to register again", error.code
                    )
                    time.sleep(min(self.timings.poll_seconds, remaining))
                    continue
                pause = min(slow_delay, remaining)
                slow_delay = min(slow_delay * 2, self.timings.slow_worker_max_delay_seconds)
                _LOGGER.warning(
                    "%s (%s); calling again in %g s (attempt %d)",
                    error.info.message,
                    error.code,
                    pause,
                    attempt,
                )
                time.sleep(pause)

    def _call_once(self, work: Callable[[Any], Awaitable[Any]], timeout_seconds: float) -> Any:
        """One ``call`` attempt."""
        loop = self._loop
        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            raise RuntimeError("A compute call would block the event loop it runs on")
        if loop is None or loop.is_closed():
            raise ProviderError(
                "compute_not_started", "The compute backend runs only while the gateway is running"
            )

        async def run() -> Any:
            return await work(await self.controller())

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        try:
            return future.result(timeout_seconds)
        except (TimeoutError, concurrent.futures.TimeoutError):  # one class only from Python 3.11
            future.cancel()
            raise ProviderError(
                "compute_call_timeout", "The compute call did not finish in time", retryable=True
            ) from None


class WorkerComputes:
    """The gateway's compute over every worker registered with ``listener``: each plan's gear sessions run
    on one of them, a worker with a GPU of the plan's type.

    ``workers`` lists the workers connected now, in the order they registered (the first to register
    first), each with the GPUs it reported when it registered. ``for_worker`` is one worker's
    ``RegisteredCompute`` (its ComputeController, connected on first use and kept), started on the loop
    ``start`` binds; every worker's over the same journals (``journals``: a Job or Project record names its
    worker's target, and a plan's Projects stay on the worker it started on, so a Job journaled before
    the gateway drove several workers is still found). ``with_gpu_type`` waits up to the worker wait
    (``timings.worker_wait_seconds``) for a worker with a GPU of a type. ``worker_id`` (``site.json``'s
    ``data_gear.execution.worker_id``) pins the gateway to that worker: the only one listed and used.

    ``call`` (on the pinned worker, else the first registered), ``timings``, ``uploads``, ``downloads`` and
    ``job_records`` serve a caller that drives no worker of its own, as one ``RegisteredCompute`` would.
    """

    ROUTES_WORKERS: ClassVar[bool] = True  # each gear session chooses its worker (harness.cv.gear_session)

    def __init__(
        self,
        listener: HostWorkerListener,
        journals: Path,
        worker_id: str | None = None,
        timings: ComputeTimings = ComputeTimings(),
        uploads: ObjectMoves | None = None,
        downloads: ObjectMoves | None = None,
        *,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self.listener, self.journals, self.worker_id = listener, journals, worker_id
        self.timings, self.uploads, self.downloads, self.telemetry = timings, uploads, downloads, telemetry
        self._computes: dict[str, RegisteredCompute] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the event loop every worker's calls run on (the gateway's)."""
        with self._lock:
            self._loop = loop
            for compute in self._computes.values():
                compute.start(loop)

    def workers(self) -> tuple[WorkerRegistration, ...]:
        """The workers connected now, in the order they registered (only the pinned one, when pinned)."""
        return tuple(
            worker
            for worker in self.listener.workers()
            if self.worker_id is None or worker.worker_id == self.worker_id
        )

    def for_worker(self, worker_id: str) -> RegisteredCompute:
        """The compute of worker ``worker_id``, made on first use and kept."""
        with self._lock:
            compute = self._computes.get(worker_id)
            if compute is None:
                compute = RegisteredCompute.on_listener(
                    self.listener,
                    self.journals,
                    worker_id,
                    self.timings,
                    self.uploads,
                    self.downloads,
                    telemetry=self.telemetry,
                )
                if self._loop is not None:
                    compute.start(self._loop)
                self._computes[worker_id] = compute
            return compute

    def with_gpu_type(
        self, gpu_type: str | None, gpu_devices: Sequence[int] | None = None
    ) -> WorkerRegistration | None:
        """The first worker, in registration order, with a GPU of ``gpu_type`` (``has_gpu_type``; any
        worker when None) and, with ``gpu_devices``, a GPU at each of those host indexes, each of the type
        (``has_gpu_devices``), waited for up to ``timings.worker_wait_seconds``; None when none is connected
        by then. Blocks: call it from a driver thread, never the event loop."""
        deadline = time.monotonic() + self.timings.worker_wait_seconds
        while True:
            found = next(
                (
                    worker
                    for worker in self.workers()
                    if (gpu_type is None or has_gpu_type(worker, gpu_type))
                    and (not gpu_devices or has_gpu_devices(worker, gpu_devices, gpu_type))
                ),
                None,
            )
            remaining = deadline - time.monotonic()
            if found is not None or remaining <= 0:
                return found
            time.sleep(min(self.timings.poll_seconds, remaining))

    def call(self, work: Callable[[Any], Awaitable[Any]], timeout_seconds: float = CALL_SECONDS) -> Any:
        """``work(controller)`` on the pinned worker, else the first registered (``RegisteredCompute.call``);
        ``compute_worker_unavailable`` when no worker registers within the worker wait."""
        worker = self.with_gpu_type(None)
        if worker is None:
            wait = self.timings.worker_wait_seconds
            raise ProviderError(
                "compute_worker_unavailable", f"No worker registered within {wait:g} s", retryable=True
            )
        return self.for_worker(worker.worker_id).call(work, timeout_seconds)

    def job_records(self, plan_id: str) -> list[dict[str, Any]]:
        """The Job journal's record of each Job of ``plan_id`` on any worker (``journal_job_records``)."""
        return journal_job_records(self.journals, plan_id)
