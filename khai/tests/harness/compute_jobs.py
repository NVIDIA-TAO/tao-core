# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Jobs for the CV suites, through ComputeController, as in production.

``ComputeJobs(root)`` starts a worker (Docker) that registers with a worker listener, both in this
process on a background event loop, and the gateway's compute (``RegisteredCompute``) on them, whose
``site`` (a ``GearSite``, ``cv/gear_session.py``) runs the Jobs: every Job runs ``khai-op run`` in a
compute Project of ``KHAI_TEST_CV_IMAGE``, with ``root`` mounted as the data store. Nothing starts a process
for a Job. Each instance has its own worker and its own state folder (beside ``root``, so it outlives a
test's own cleanup), so two tests never share a Job; ``close`` cancels its Projects, stops the worker
and removes the state folder.

The suites that run real Jobs skip unless ``KHAI_TEST_CV_IMAGE`` names a pinned khai-cv operation image
(``<ref>@sha256:<digest>``) and Docker is reachable.
"""

import asyncio
import os
import shutil
import tempfile
import threading
import time
import unittest
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.container import JOB_FILE
from khai.core.cv.defaults import load as load_defaults
from khai.harness.cv.context import CvContext
from khai.harness.cv.gear_session import GearSite
from khai.harness.cv.site import GearExecution
from khai.harness.cv.stores import ContainerPaths, Stores
from khai.integrations.compute.backends.registered import ComputeTimings, RegisteredCompute
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.workers.docker import DockerRuntime
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.service import WorkerService
from khai.integrations.compute.workers.settings import allowed_image

CV_IMAGE = os.environ.get("KHAI_TEST_CV_IMAGE", "")
NO_CV_IMAGE = (
    "set KHAI_TEST_CV_IMAGE to a pinned khai-cv operation image (<ref>@sha256:<digest>), where Docker"
    " runs, to run real Jobs through ComputeController"
)
DOCKER_ENDPOINT = "unix:///var/run/docker.sock"
IMAGE_KEY = "khai_cv"
START_SECONDS = 60.0
TIMINGS = ComputeTimings(
    poll_seconds=0.2, project_ready_seconds=600.0, worker_wait_seconds=30.0, submit_seconds=60.0
)
_OPEN: list["ComputeJobs"] = []
JOBS_FOLDER = "jobs"  # <state>/jobs: the Job folders, mounted at /khai/jobs


def require_compute():
    """Skip the calling test unless real Jobs can run (``KHAI_TEST_CV_IMAGE``)."""
    if not CV_IMAGE:
        raise unittest.SkipTest(NO_CV_IMAGE)


class _Loop:
    """One event loop on a daemon thread for every instance (the gateway's loop in production)."""

    _loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def get(cls) -> asyncio.AbstractEventLoop:
        if cls._loop is None:
            cls._loop = asyncio.new_event_loop()
            threading.Thread(target=cls._loop.run_forever, name="compute-jobs", daemon=True).start()
        return cls._loop

    @classmethod
    def run(cls, coroutine, timeout=START_SECONDS):
        return asyncio.run_coroutine_threadsafe(coroutine, cls.get()).result(timeout)


class ComputeJobs:
    """A worker on this machine and the gateway's compute backend on it; ``root``: the data store
    (every path a Job names lies under it). ``ComputeJobs.shared(root)``: the open instance of
    ``root``."""

    def __init__(self, root, packs=(), argv=None) -> None:
        """``argv``: an optional ``(argv, container Job folder) -> argv`` in place of each Job's
        ``khai-op run`` command (a test's stand-in operation, still a Job on the worker)."""
        require_compute()
        self.root = Path(root).resolve()
        (self.root / "models").mkdir(parents=True, exist_ok=True)
        roots = load_defaults()["packs"]["container"]["roots"]
        stores = Stores(self.root, self.root / "models")
        self.paths = ContainerPaths.of(stores, roots, tuple(str(pack) for pack in packs))
        self.state = Path(tempfile.mkdtemp(prefix="khai-compute-", dir=self.root.parent))
        self._listener, self._worker, self._service, self._stop, self._task = _Loop.run(self._start())
        self.compute = RegisteredCompute.on_listener(self._listener, self.state / "journal", None, TIMINGS)
        self.compute.start(_Loop.get())
        self._argv = argv
        self.site = self.new_site()
        _OPEN.append(self)

    @classmethod
    def shared(cls, root, packs=()) -> "ComputeJobs":
        """The open instance of ``root`` (a runner restarted on the same folder reconciles with the same
        controller and worker), or a new one."""
        root = Path(root).resolve()
        for jobs in _OPEN:
            if jobs.root == root and jobs._argv is None:  # never one running a stand-in command
                return jobs
        return cls(root, packs)

    def new_site(self, context: CvContext | None = None, root: Path | None = None) -> GearSite:
        """A new gear site over this instance's controller and folders (as after a restart);
        ``context`` and ``root``: the site's (default: an empty context and the state folder)."""
        images = GearExecution(  # no free-disk floor: the fixtures' Jobs write a few files
            {IMAGE_KEY: CV_IMAGE}, IMAGE_KEY, container_user=f"{os.getuid()}:{os.getgid()}", root=self.state,
            min_free_gb=0,
        )
        site = {"compute": self.compute, "execution": images, "paths": self.paths}
        if self._argv is not None:
            return _Command(context or CvContext(None), root or self.state, argv=self._argv, **site)
        return GearSite(context or CvContext(None), root or self.state, **site)

    def open_projects(self, plan_id: str) -> list:
        """The plan's compute Projects that have not ended."""
        return self.compute.call(lambda controller: controller._open_plan_projects(plan_id))

    def job_folders(self) -> list[Path]:
        """This instance's Job folders (each with its ``job.json``; not the worker's mount check), sorted."""
        folder = self.state / JOBS_FOLDER
        return sorted(path for path in folder.iterdir() if (path / JOB_FILE).is_file()) if folder.is_dir() else []

    def close(self) -> None:
        """Cancel every Project this instance prepared and stop its worker."""
        if self not in _OPEN:
            return
        _OPEN.remove(self)
        try:
            for plan_id in self._plan_ids():
                self.compute.call(lambda controller, plan=plan_id: controller.cancel_plan(plan))
        finally:
            try:
                _Loop.run(self._shutdown())
            finally:
                shutil.rmtree(self.state, ignore_errors=True)

    def _plan_ids(self) -> set[str]:
        """The plans whose Projects this instance's controller journaled (none before its first Job)."""
        controller = self.compute._controller
        if controller is None:
            return set()
        return {entry.handle.key.plan_id for entry in controller.projects.entries()}

    async def _start(self):
        scope = AccessScope(user_id="test", workspace_id="test")
        target = f"test-{uuid.uuid4().hex[:8]}"
        listener = HostWorkerListener("127.0.0.1", 0)
        await listener.start()
        runtime = await asyncio.to_thread(DockerRuntime, DOCKER_ENDPOINT)
        worker = await asyncio.to_thread(
            ExecutionWorker,
            scope=scope,
            target_id=target,
            state_dir=self.state / "worker",
            runtime=runtime,
            launch_policy=LaunchPolicy(
                allowed_images=(allowed_image(CV_IMAGE),),
                allowed_mount_roots=(self.root, self.state, *self.packs_outside()),
                docker_socket=Path("/var/run/docker.sock"),
            ),
            max_active_projects=4,
        )
        await worker.start()
        service = WorkerService(worker)
        connection = WorkerConnection(
            WorkerRegistration(worker_id=target, instance_id=uuid.uuid4().hex, scope=scope, target_id=target),
            "127.0.0.1",
            listener.bound_port,
            dispatch=service.dispatch,
            reject_admission=service.reject,
            on_host_contact=worker.record_host_contact,
            contact_clock=worker.clock,
        )
        stop = asyncio.Event()
        task = asyncio.create_task(service.run(connection, stop))
        await listener.wait_for_worker(target, timeout_seconds=START_SECONDS)
        return listener, worker, service, stop, task

    def packs_outside(self):
        """The pack folders not under ``root`` (each is mounted, so the worker must allow it)."""
        return [Path(m.source) for m in self.paths.mounts if not Path(m.source).is_relative_to(self.root)]

    async def _shutdown(self) -> None:
        self._stop.set()
        try:
            await asyncio.wait_for(self._task, 10)
        finally:
            await self._listener.close()
            await self._service.close()
            await self._worker.shutdown()


@dataclass(frozen=True)
class _Command(GearSite):
    """A site's Jobs with each Job's command replaced (still a Job on the worker): ``argv(command,
    container Job folder)``."""

    argv: Callable[[tuple[str, ...], str], Sequence[str]] | None = None

    def command(self, inside):
        return tuple(self.argv(super().command(inside), str(inside)))

    def _log_submitted(self, request, argv, folder, unconfirmed):
        """Logged as the ``khai-op run`` it replaces."""
        super()._log_submitted(request, GearSite.command(self, self.jobs_root / folder.name), folder, unconfirmed)


def sleeping(started: str = "started", seconds: int = 60):
    """A stand-in operation that marks its Job folder (``<folder>/<started>``) and then sleeps, never
    reading its cancel file (a long GPU operation)."""

    def argv(_, folder):
        code = f"import pathlib, time; pathlib.Path({folder!r}, {started!r}).touch(); time.sleep({seconds})"
        return ("python", "-c", code)

    return argv


class _OnFirstUse:
    """The ``GearSite`` of ``ComputeJobs.shared(root)``, started by the first call (a runner that
    runs no Job needs no worker)."""

    def __init__(self, root) -> None:
        self._root = root

    def __getattr__(self, name):
        return getattr(ComputeJobs.shared(self._root).site, name)


def compute_site(root):
    """Jobs that run through ComputeController with ``root`` as the data store."""
    return _OnFirstUse(root)


def job_folders(root) -> list[Path]:
    """The Job folders of ``root``'s instance, sorted (none before its first Job)."""
    root = Path(root).resolve()
    return next((jobs.job_folders() for jobs in _OPEN if jobs.root == root), [])


def in_worker(root, code: str, seconds: float = 600.0) -> tuple[str, Path]:
    """Run Python ``code`` as one Job on a new worker of ``root`` (through ComputeController, in the
    operation image); ``OUT`` in ``code`` is the Job's outputs folder. Its stripped stdout ("" when it
    failed) and a copy of its outputs folder under ``root``; the worker is stopped before returning."""
    def argv(_, folder):
        script = f"import sys; OUT = {folder + '/outputs'!r}\n{code}"
        return ("sh", "-c", 'python -c "$0" > "$1/outputs/stdout.txt"', script, folder)

    jobs = ComputeJobs(root, argv=argv)
    key = uuid.uuid4().hex * 2
    request = {"operation": "probe", "plan_id": "probe", "project_id": "probe", "run_id": "probe",
               "step_id": "probe", "stage": "planning", "payload": {}}
    request["idempotency_key"] = key
    try:
        jobs.site.submit(request)
        deadline = time.monotonic() + seconds
        while not (status := jobs.site.status(request)).state.terminal:
            if time.monotonic() > deadline:
                raise TimeoutError(f"the worker did not run the code within {seconds:g} s")
            time.sleep(TIMINGS.poll_seconds)
        outputs = Path(root).resolve() / "worker-outputs" / key[:12]
        shutil.copytree(jobs.site.outputs(request), outputs)
    finally:
        jobs.close()
    stdout = outputs / "stdout.txt"
    text = stdout.read_text().strip() if stdout.is_file() and status.state.value == "succeeded" else ""
    return text, outputs


def close_all() -> None:
    """Close every instance still open (the CV suites' conftest calls it after each test)."""
    while _OPEN:
        _OPEN[-1].close()


def open_count() -> int:
    return len(_OPEN)


def close_since(count: int) -> None:
    """Close the instances opened after ``open_count()`` was ``count``."""
    while len(_OPEN) > count:
        _OPEN[-1].close()
