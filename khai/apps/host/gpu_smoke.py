# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU smoke test the gateway runs against one registered worker.

It exercises the host→worker path end to end: register the requested S3 credentials with the
gateway, prepare a GPU Project from a pinned PyTorch image, run a Job that renders a fractal on
the GPU into the worker's data directory, then a transfer Job in which the worker hashes the
image, asks the gateway for a presigned PUT URL and uploads it. The gateway names no worker path:
the worker mounts its own data directory into the container, and keeps the image at the path
its object key names. Finally the gateway downloads the
object with its own credentials and checks the SHA-256 the worker reported. The credentials
never leave the gateway. Each step is reported to the caller and logged to the gateway output;
nothing is retried.
"""

import asyncio
import hashlib
import logging
import math
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSpec,
    ProjectState,
    project_handle,
)
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobHandle,
    JobKey,
    JobResult,
    JobSpec,
    JobState,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
)
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError
from khai.core.interfaces.storage import StorageController

from khai.apps.config.gpu_smoke import GpuSmokeConfig

if TYPE_CHECKING:
    from khai.integrations.compute.connections import HostWorkerListener
    from khai.integrations.storage.s3_config import S3StorageConfig
    from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

# pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime for linux/amd64. CUDA 12.8 and PyTorch 2.9
# support Blackwell GPUs (compute capability 12.0) as well as earlier generations.
IMAGE = "pytorch/pytorch@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385"
CONTAINER_DATA = "/khai/data"
PLAN_ID = "gpu-smoke"
# Bounds the GPU time this Project may use across its Jobs.
EXECUTION_BUDGET_SECONDS = 900.0
_OUTPUT_LINES = 20
_OUTPUT_BYTES = 4096

# Reuse uvicorn's logger so the workflow appears in the gateway's own output.
_LOGGER = logging.getLogger("uvicorn.error")

# Runs inside the container as `python -c FRACTAL_SCRIPT <output path>`. umask 002 keeps the
# PNG readable by the worker service, which runs as a non-root user outside the container.
FRACTAL_SCRIPT = """\
import os
import sys
import time

import torch
from torchvision.utils import save_image

output = sys.argv[1]
if not torch.cuda.is_available():
    sys.exit("CUDA is not available in this container")
device = torch.device("cuda")
width, height, iterations = 1536, 1024, 256
started = time.perf_counter()
real = torch.linspace(-2.2, 1.0, width, device=device).expand(height, width)
imaginary = torch.linspace(-1.2, 1.2, height, device=device).unsqueeze(1).expand(height, width)
c = torch.complex(real, imaginary)
z = torch.zeros_like(c)
escape = torch.full(c.shape, iterations, device=device, dtype=torch.int32)
for step in range(iterations):
    inside = escape == iterations
    z = torch.where(inside, z * z + c, z)
    escape[inside & (z.abs() > 2)] = step
shade = escape.float() / iterations
image = torch.stack((shade**0.3, shade**0.8, 1 - shade), dim=0)
torch.cuda.synchronize()
elapsed = time.perf_counter() - started
os.umask(0o002)
os.makedirs(os.path.dirname(output), exist_ok=True)
save_image(image, output)
print(f"rendered {width}x{height} Mandelbrot ({iterations} iterations) in {elapsed:.3f}s"
      f" on {torch.cuda.get_device_name(0)}")
print(f"saved {output} ({os.path.getsize(output)} bytes)")
"""


DEFAULT_WAIT_SECONDS = 60.0
MAX_WAIT_SECONDS = 3600.0
# A stream that stays silent this long gets a keepalive, so a long image pull does not look dead.
KEEPALIVE_SECONDS = 15.0

ProgressReport = Callable[[str], None]


@dataclass(frozen=True)
class SmokeTimings:
    """How often to poll and how long to wait; the first image pull can take many minutes."""

    poll_seconds: float = 2.0
    project_ready_seconds: float = 1800.0
    job_seconds: float = 600.0


DEFAULT_TIMINGS = SmokeTimings()


@dataclass(frozen=True, kw_only=True)
class GpuSmokeRequest:
    """One requested run.

    ``storage`` names the S3 bucket; its credentials stay with the gateway, which signs the
    worker's upload. Without ``worker_id`` the first registered worker runs the test.
    ``wait_seconds`` bounds the wait for that worker to be registered.
    """

    storage: "S3StorageConfig"
    worker_id: str | None = None
    wait_seconds: float = DEFAULT_WAIT_SECONDS

    def __post_init__(self) -> None:
        worker_id = self.worker_id
        if worker_id is not None and (type(worker_id) is not str or not worker_id.strip()):
            raise ValidationError("invalid_smoke_request", "worker_id must be non-empty text")
        wait = self.wait_seconds
        if type(wait) not in (int, float) or not math.isfinite(wait) or not 0 < wait <= MAX_WAIT_SECONDS:
            raise ValidationError(
                "invalid_smoke_request",
                f"wait_seconds must be more than 0 and at most {MAX_WAIT_SECONDS:g}",
            )

    def describe_worker(self) -> str:
        return f"worker {self.worker_id}" if self.worker_id else "a worker"


@dataclass(frozen=True)
class GpuSmokeResult:
    """Where the rendered image ended up, and its SHA-256 as the worker and the gateway saw it."""

    worker_id: str
    object_uri: str
    local_path: Path
    size_bytes: int
    sha256: str


@dataclass(frozen=True, kw_only=True)
class SmokeEvent:
    """One streamed event: ``step``, ``keepalive``, then ``result`` or ``error``, then ``done``."""

    name: str
    data: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class _Run:
    """One workflow run: identities and paths derived from a random run ID, timings and reporting."""

    run_id: str
    registration: WorkerRegistration
    request: GpuSmokeRequest
    state_dir: Path
    timings: SmokeTimings
    report: "_StepReport"

    @property
    def object_key(self) -> str:
        """The image's object key, and its path in the worker's data directory."""
        return f"khai-gpu-smoke/{self.run_id}/fractal.png"

    @property
    def object_url(self) -> str:
        """The path-style URL of the uploaded image on the requested endpoint."""
        from khai.integrations.storage.s3_urls import normalize_endpoint_url

        storage = self.request.storage
        return f"{normalize_endpoint_url(storage.endpoint_url)}/{storage.bucket}/{self.object_key}"

    @property
    def local_image(self) -> Path:
        return self.state_dir / "downloads" / self.run_id / "fractal.png"

    def container(self, argv: tuple[str, ...]) -> ContainerSpec:
        """The shared Project profile: pinned image, the worker's data directory and every GPU."""
        return ContainerSpec(
            image=IMAGE,
            argv=argv,
            data_dir_mount=CONTAINER_DATA,
            resources=ResourceRequirements(gpu_devices=("all",)),
        )

    def project(self) -> ProjectSpec:
        return ProjectSpec(
            key=ProjectKey(
                scope=self.registration.scope,
                target_id=self.registration.target_id,
                plan_id=PLAN_ID,
                project_id=self.run_id,
            ),
            container=self.container(("sleep", "infinity")),
            execution_budget_seconds=EXECUTION_BUDGET_SECONDS,
        )

    def render_job(self) -> JobSpec:
        return JobSpec(
            key=JobKey(
                scope=self.registration.scope,
                target_id=self.registration.target_id,
                execution=ExecutionRef(
                    plan_id=PLAN_ID,
                    project_id=self.run_id,
                    run_id="render",
                    job_id="fractal",
                ),
            ),
            submission_key=f"gpu-smoke-{self.run_id}",
            container=self.container(
                (
                    "python",
                    "-c",
                    FRACTAL_SCRIPT,
                    f"{CONTAINER_DATA}/{self.object_key}",
                )
            ),
        )

    def upload_job(self) -> JobSpec:
        """The transfer Job that uploads the rendered image from the worker's data directory."""
        upload = ObjectTransfer(direction=TransferDirection.UPLOAD, url=self.object_url)
        return JobSpec(
            key=JobKey(
                scope=self.registration.scope,
                target_id=self.registration.target_id,
                execution=ExecutionRef(
                    plan_id=PLAN_ID,
                    project_id=self.run_id,
                    run_id="upload",
                    job_id="fractal",
                ),
            ),
            submission_key=f"gpu-smoke-{self.run_id}-upload",
            post_transfers=(upload,),
        )


def _registered_endpoint(storage: "S3StorageConfig"):
    """The gateway-held credentials of the requested storage's endpoint."""
    from khai.integrations.storage.s3_endpoints import S3Endpoint

    return S3Endpoint(
        endpoint_url=storage.endpoint_url,
        access_key_id=storage.access_key_id,
        secret_access_key=storage.secret_access_key,
        region=storage.region,
        ca_bundle=storage.ca_bundle,
    )


class GpuSmokeRunner:
    """Run GPU smoke tests against workers registered with ``listener``, one at a time.

    Each run adds (or replaces) its storage's credentials in ``endpoints``, which the listener
    signs workers' object URLs with. ``storage_controllers`` makes a fresh host storage
    controller for each run's download; the run closes it. ``state_dir`` from ``config`` holds
    the journals and downloaded images.
    """

    def __init__(
        self,
        listener: "HostWorkerListener",
        endpoints: "S3EndpointRegistry",
        config: GpuSmokeConfig,
        *,
        storage_controllers: Callable[[], StorageController],
        timings: SmokeTimings = DEFAULT_TIMINGS,
    ) -> None:
        self._listener = listener
        self._endpoints = endpoints
        self._state_dir = config.state_dir
        self._storage_controllers = storage_controllers
        self._timings = timings
        self._current: GpuSmokeRun | None = None

    async def run(self, request: GpuSmokeRequest, report: ProgressReport) -> GpuSmokeResult:
        """Run the workflow on the requested worker, reporting each step.

        Raises a ``KhaiError`` naming the failed step. The Project is closed after success and
        cancelled after a failure or cancellation, so the worker's container never outlives it.
        """
        run_id = uuid.uuid4().hex[:12]
        step = _StepReport(run_id, report)
        endpoint = _registered_endpoint(request.storage)
        self._endpoints.put(endpoint)
        step(f"registered the credentials of {endpoint.endpoint_url} with the gateway")
        run = _Run(
            run_id=run_id,
            registration=await self._registered_worker(request, step),
            request=request,
            state_dir=self._state_dir,
            timings=self._timings,
            report=step,
        )
        return await _Workflow.start(self._listener, run).run(self._storage_controllers())

    def start(self, request: GpuSmokeRequest) -> "GpuSmokeRun":
        """Start a run in its own task; a second run while one is still active is refused."""
        if self._current is not None and not self._current.finished:
            raise ConflictError(
                "smoke_test_in_progress", "A GPU smoke test is already running; wait for it to finish"
            )
        self._current = GpuSmokeRun(self.run, request)
        return self._current

    async def close(self) -> None:
        """Cancel an active run and wait until its Project is stopped."""
        if self._current is not None:
            await self._current.stop()

    async def _registered_worker(
        self, request: GpuSmokeRequest, report: ProgressReport
    ) -> WorkerRegistration:
        wait = request.wait_seconds
        worker = request.describe_worker()
        report(f"waiting up to {wait:g} s for {worker} to be registered")
        try:
            if request.worker_id is None:
                return await self._listener.wait_for_any_worker(timeout_seconds=wait)
            return await self._listener.wait_for_worker(request.worker_id, timeout_seconds=wait)
        except ProviderError:
            raise ProviderError(
                "gpu_smoke_no_worker", f"{worker.capitalize()} was not registered within {wait:g} s"
            ) from None


class _StepReport:
    """Send each step to the caller and to the gateway log, tagged with the run ID."""

    def __init__(self, run_id: str, report: ProgressReport) -> None:
        self._run_id = run_id
        self._report = report

    def __call__(self, message: str) -> None:
        _LOGGER.info("GPU smoke test %s: %s", self._run_id, message)
        self._report(message)


class GpuSmokeRun:
    """One run in its own task, so a disconnecting caller cancels it once and its cleanup still runs.

    Events are queued as the run progresses and read with ``events``. Leaving ``events`` early,
    as a closed stream does, cancels the run.
    """

    def __init__(
        self,
        run: Callable[[GpuSmokeRequest, ProgressReport], Awaitable[GpuSmokeResult]],
        request: GpuSmokeRequest,
    ) -> None:
        self._queue: asyncio.Queue[SmokeEvent] = asyncio.Queue()
        self._task = asyncio.create_task(self._execute(run, request))

    @property
    def finished(self) -> bool:
        return self._task.done()

    async def events(self, keepalive_seconds: float = KEEPALIVE_SECONDS) -> AsyncIterator[SmokeEvent]:
        """Yield events until ``done``; a ``keepalive`` event marks each silent interval."""
        try:
            while True:
                try:
                    event = await asyncio.wait_for(self._queue.get(), keepalive_seconds)
                except asyncio.TimeoutError:
                    event = SmokeEvent(name="keepalive", data={})
                yield event
                if event.name == "done":
                    return
        finally:
            self._task.cancel()

    async def stop(self) -> None:
        """Cancel the run and wait for its cleanup."""
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    def _emit(self, name: str, data: dict[str, Any]) -> None:
        self._queue.put_nowait(SmokeEvent(name=name, data=data))

    def _step(self, message: str) -> None:
        self._emit("step", {"message": message})

    async def _execute(
        self,
        run: Callable[[GpuSmokeRequest, ProgressReport], Awaitable[GpuSmokeResult]],
        request: GpuSmokeRequest,
    ) -> None:
        try:
            result = await run(request, self._step)
        except KhaiError as error:
            _LOGGER.error("GPU smoke test failed: %s (%s)", error.code, error.info.message)
            self._fail(error.code, error.info.message, error.info.retryable)
            return
        except asyncio.CancelledError:
            _LOGGER.info("GPU smoke test cancelled")
            raise
        except Exception:
            # The caller only sees a code; keep the traceback in the gateway log.
            _LOGGER.exception("GPU smoke test crashed")
            self._fail("gpu_smoke_crashed", "The GPU smoke test crashed; see the gateway log", False)
            return
        _LOGGER.info(
            "GPU smoke test passed: %s from worker %s is at %s",
            result.object_uri,
            result.worker_id,
            result.local_path,
        )
        self._emit(
            "result",
            {
                "worker_id": result.worker_id,
                "object_uri": result.object_uri,
                "gateway_path": str(result.local_path),
                "size_bytes": result.size_bytes,
                "sha256": result.sha256,
            },
        )
        self._emit("done", {"status": "passed"})

    def _fail(self, code: str, message: str, retryable: bool) -> None:
        self._emit("error", {"error": {"code": code, "message": message, "retryable": retryable}})
        self._emit("done", {"status": "failed"})


@dataclass(frozen=True)
class _LocalCopy:
    size_bytes: int
    sha256: str

    @classmethod
    def of(cls, path: Path) -> "_LocalCopy":
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        return cls(path.stat().st_size, digest.hexdigest())


class _Workflow:
    """One run against one worker: its identities and its journaled compute controller."""

    def __init__(self, run: _Run, controller) -> None:
        self.run_ = run
        self.controller = controller

    @classmethod
    def start(cls, listener: "HostWorkerListener", run: _Run) -> "_Workflow":
        """Bind a plugin and a journaled controller to the registered worker."""
        from khai.integrations.compute.backends.registered import (
            RegisteredComputePlugin,
        )
        from khai.integrations.compute.controller import ComputeController
        from khai.integrations.compute.journal import JobJournal
        from khai.integrations.compute.projects import ProjectJournal

        registration = run.registration
        plugin = RegisteredComputePlugin(
            registration.scope,
            registration.target_id,
            listener=listener,
            worker_id=registration.worker_id,
        )
        run.state_dir.mkdir(parents=True, exist_ok=True)
        controller = ComputeController(
            scope=registration.scope,
            plugins={registration.target_id: plugin},
            journal=JobJournal(run.state_dir / "jobs.sqlite"),
            projects=ProjectJournal(run.state_dir / "projects.sqlite"),
        )
        return cls(run, controller)

    async def run(self, storage_controller: StorageController) -> GpuSmokeResult:
        run = self.run_
        report = run.report
        registration = run.registration
        report(f"worker {registration.worker_id} (target {registration.target_id}) is registered")
        report(f"preparing a GPU Project from {IMAGE}")
        spec = run.project()
        # The handle follows from the spec, so a run cancelled while the worker is still
        # preparing can stop the Project the controller has already reserved.
        project = project_handle(spec)
        succeeded = False
        try:
            await self.controller.prepare_project(spec)
            await self._wait_until_ready(project)
            await self._render()
            uploaded = await self._upload()
            downloaded = await self._download(storage_controller)
            if (downloaded.size_bytes, downloaded.sha256) != (uploaded.size_bytes, uploaded.sha256):
                raise ProviderError(
                    "gpu_smoke_checksum_mismatch",
                    "The downloaded image differs from what the worker uploaded",
                )
            report(
                f"downloaded {uploaded.uri} to {run.local_image}: {downloaded.size_bytes} bytes,"
                " SHA-256 matches the worker's"
            )
            succeeded = True
            return GpuSmokeResult(
                registration.worker_id, uploaded.uri, run.local_image, uploaded.size_bytes, uploaded.sha256
            )
        finally:
            await self._stop(project, succeeded)

    async def _wait_until_ready(self, project: ProjectHandle) -> None:
        deadline = asyncio.get_running_loop().time() + self.run_.timings.project_ready_seconds
        reported = None
        while True:
            snapshot = await self.controller.get_project(project)
            if snapshot.state is not reported:
                reported = snapshot.state
                self.run_.report(f"Project is {snapshot.state.value}")
            if snapshot.state in (ProjectState.READY, ProjectState.RUNNING):
                return
            if snapshot.state not in (ProjectState.STARTING, ProjectState.PULLING):
                raise ProviderError(
                    "gpu_smoke_project_failed",
                    "The GPU Project did not become ready",
                    details={
                        "state": snapshot.state.value,
                        "error": snapshot.error.code if snapshot.error else "-",
                    },
                )
            if asyncio.get_running_loop().time() >= deadline:
                raise ProviderError("gpu_smoke_timeout", "The GPU Project did not become ready in time")
            await asyncio.sleep(self.run_.timings.poll_seconds)

    async def _render(self) -> JobResult:
        handle = await self.controller.submit(self.run_.render_job())
        self.run_.report("submitted the fractal Job")
        result = await self._wait_for_result(handle)
        logs = await self.controller.logs(handle, tail=_OUTPUT_LINES, max_bytes=_OUTPUT_BYTES)
        exit_code = "-" if result.exit_code is None else result.exit_code
        self.run_.report(f"fractal Job {result.state.value} (exit code {exit_code})")
        for line in logs.text.splitlines():
            # Container output is untrusted text: !r keeps it on one escaped line.
            self.run_.report(f"Job output {line!r}")
        if result.state is not JobState.SUCCEEDED:
            raise ProviderError(
                "gpu_smoke_job_failed",
                "The fractal Job did not succeed",
                details={"state": result.state.value, "exit_code": result.exit_code},
            )
        return result

    async def _upload(self) -> ArtifactRef:
        """Have the worker upload the image through a transfer Job; return what it reported."""
        handle = await self.controller.submit(self.run_.upload_job())
        self.run_.report("submitted the upload Job; the worker asks the gateway for a presigned URL")
        result = await self._wait_for_result(handle)
        if result.state is not JobState.SUCCEEDED:
            raise ProviderError(
                "gpu_smoke_upload_failed",
                "The upload Job did not succeed",
                details={"state": result.state.value, "error": result.error.code if result.error else "-"},
            )
        if len(result.artifacts) != 1:
            raise ProviderError("gpu_smoke_upload_unreported", "The upload Job did not report the image")
        (uploaded,) = result.artifacts
        self.run_.report(
            f"worker uploaded {uploaded.uri} ({uploaded.size_bytes} bytes, SHA-256 {uploaded.sha256})"
        )
        return uploaded

    async def _wait_for_result(self, handle: JobHandle) -> JobResult:
        deadline = asyncio.get_running_loop().time() + self.run_.timings.job_seconds
        while True:
            if (await self.controller.get(handle)).state.terminal:
                result = await self.controller.result(handle)
                if result is not None:
                    return result
            if asyncio.get_running_loop().time() >= deadline:
                raise ProviderError("gpu_smoke_timeout", "The Job did not finish in time")
            await asyncio.sleep(self.run_.timings.poll_seconds)

    async def _download(self, storage_controller: StorageController) -> "_LocalCopy":
        """Download the object with the gateway's own credentials and hash the local copy."""
        run = self.run_
        try:
            storage = await storage_controller.create_storage(run.request.storage)
            if storage is None:
                raise ProviderError(
                    "gpu_smoke_storage_unavailable",
                    "The gateway could not open the S3 storage; see the gateway log"
                    " (under OpenShell, the sandbox policy must allow the S3 endpoint)",
                )
            run.local_image.parent.mkdir(parents=True, exist_ok=True)
            await storage.download(run.object_key, run.local_image)
        finally:
            await storage_controller.close()
        return await asyncio.to_thread(_LocalCopy.of, run.local_image)

    async def _stop(self, project: ProjectHandle, succeeded: bool) -> None:
        # Closing needs an idle Project; after a failure a Job may still run, so cancel instead.
        stop = self.controller.close_project if succeeded else self.controller.cancel_project
        try:
            snapshot = await stop(project)
        except KhaiError as error:
            _LOGGER.warning(
                "GPU smoke test %s: could not stop the Project (%s); the worker's safeguards will stop it",
                self.run_.run_id,
                error.code,
            )
            return
        self.run_.report(f"Project {snapshot.state.value}")
