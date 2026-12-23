# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU smoke test of the gear containers, run by the gateway against one registered worker.

It takes the path a gear session takes, with the gear session's own code (khai.harness ``ExecutionSite``)
over the khai-cv config's gear execution (``gears.data.execution``) and site stores:

1. download one NGC model file into the site's models store;
2. check how the worker gets the site's files: the mount check, and on a worker that shares none of
   the folders the transfers check of the gear's S3 location (``transfers_url``); with an S3 bucket in
   the request, also that the worker moves objects through it (the gateway signs the worker's URLs,
   so the credentials never leave the gateway);
3. open a container of every gear image (the worker pulls the images it lacks);
4. have each container hash the downloaded file where it sees the models store (over S3, once the
   worker downloaded it);
5. probe a small image dataset the gateway writes into the data store with khai-op, as one gear Job
   through the gear sessions' Job client (over S3: the folder delivered as its content tree, khai-op's
   outputs packed, uploaded and extracted on the gateway);
6. render a fractal on the GPU in the image that trains, into the Job folders, where the gateway reads
   it (over S3, once the worker uploaded it and the gateway downloaded it).

Each step is reported to the caller and logged to the gateway output; nothing is retried. The
containers are closed at the end, or cancelled after a failure or cancellation.
"""

import asyncio
import hashlib
import logging
import math
import struct
import uuid
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey
from khai.core.contracts.jobs import (
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSpec,
    JobState,
    ObjectTransfer,
    TransferDirection,
)
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.container import Stage
from khai.core.cv.vocab import Operation
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.harness.cv.sessions.records import SessionState
from khai.harness.cv.site.files import SHARE_BY_MOUNTS, SHARE_BY_TRANSFERS
from khai.harness.cv.site.site import ExecutionSite
from khai.harness.cv.runner.operations import DatasetOperations, OperationScope

from khai.harness.cv.loop import session
from khai.harness.cv.loop.session import SessionConfig, gear_site
from khai.integrations.storage.s3_endpoints import S3Endpoint
from khai.integrations.storage.s3_urls import normalize_endpoint_url

from khai.apps.bootstrap.providers import provider_module
from khai.apps.config.gpu_smoke import GpuSmokeConfig

if TYPE_CHECKING:
    from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
    from khai.integrations.compute.backends.registered import ObjectMoves
    from khai.integrations.compute.connections import HostWorkerListener
    from khai.integrations.storage.s3_config import S3StorageConfig
    from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

PLAN_ID = "gpu-smoke"
# A small public NGC model with one file (5 MB): what the gateway downloads and every container hashes.
DEFAULT_MODEL_URI = "ngc://nvidia/tao/pretrained_classification:mobilenet_v2"
SMOKE_FOLDER = "gpu-smoke"  # <Job folders>/gpu-smoke/<run>/fractal.png: the rendered image
SMOKE_IMAGES = 6  # <data store>/gpu-smoke/<run>/images/: the dataset khai-op probes
SMOKE_REVISION = 1  # the plan revision of that probe Job: its container is the plan Project r1's
_OUTPUT_LINES = 20
_OUTPUT_BYTES = 4096
_LINE_BYTES = 512  # a Job's output is read up to this per line it may print
MAX_LOG_BYTES = 262144  # the most a controller reads of a Job's log

# Reuse uvicorn's logger so the workflow appears in the gateway's own output.
_LOGGER = logging.getLogger("uvicorn.error")

# Runs inside the container as `python -c FRACTAL_SCRIPT <output path>`. umask 002 keeps the
# PNG readable by the gateway and the worker service, which run as other accounts of its group.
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

    ``model_uri`` names the model release the gateway downloads (``ngc://<org>/[<team>/]<model>:<version>``,
    or ``hf://``). ``storage``, when given, names an S3 bucket the worker's transfers are checked
    against; its credentials stay with the gateway, which signs the worker's URL. Without ``worker_id``
    the first registered worker runs the test. ``wait_seconds`` bounds the wait for that worker to be
    registered.
    """

    model_uri: str = DEFAULT_MODEL_URI
    storage: "S3StorageConfig | None" = None
    worker_id: str | None = None
    wait_seconds: float = DEFAULT_WAIT_SECONDS

    def __post_init__(self) -> None:
        if type(self.model_uri) is not str or "://" not in self.model_uri:
            raise ValidationError("invalid_smoke_request", "model_uri must be a model source URI")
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
    """What the run found: the worker and how it gets the gear's files (``mounts`` or ``transfers``),
    the downloaded model files every gear container hashed alike (by gateway path), the containers'
    image keys, the rendered image as the gateway read it from the Job folders, and the S3 location of
    the request's transfers check (None: none)."""

    worker_id: str
    sharing: str
    model_files: dict[str, str]
    images: tuple[str, ...]
    fractal: Path
    fractal_bytes: int
    fractal_sha256: str
    transfers_url: str | None = None


@dataclass(frozen=True, kw_only=True)
class SmokeEvent:
    """One streamed event: ``step``, ``keepalive``, then ``result`` or ``error``, then ``done``."""

    name: str
    data: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class _Run:
    """One workflow run: its random ID, the worker, the request, the S3 location of its transfers check
    (None: none), timings and reporting."""

    run_id: str
    registration: WorkerRegistration
    request: GpuSmokeRequest
    transfers_url: str | None
    timings: SmokeTimings
    report: "_StepReport"

    @property
    def plan_project(self) -> ProjectKey:
        """The plan Project of the run's containers (one per gear image)."""
        registration = self.registration
        return ProjectKey(
            scope=registration.scope,
            target_id=registration.target_id,
            plan_id=PLAN_ID,
            project_id=self.run_id,
        )


def _registered_endpoint(storage: "S3StorageConfig"):
    """The gateway-held credentials of the requested storage's endpoint."""
    return S3Endpoint(
        endpoint_url=storage.endpoint_url,
        access_key_id=storage.access_key_id,
        secret_access_key=storage.secret_access_key,
        region=storage.region,
        ca_bundle=storage.ca_bundle,
    )


def _transfers_url(storage: "S3StorageConfig", run_id: str) -> str:
    """The path-style object URL prefix of a run's transfers check in the requested bucket."""
    return f"{normalize_endpoint_url(storage.endpoint_url)}/{storage.bucket}/khai-gpu-smoke/{run_id}/"


class GpuSmokeRunner:
    """Run GPU smoke tests against workers registered with ``listener``, one at a time.

    ``cv``: the khai-cv tool settings, whose config names the gear execution and the site stores the
    test uses, and whose models store factory downloads the model; ``uploads`` and ``downloads`` move
    objects between files and object URLs with the gateway's credentials (the transfers checks, the
    files of a worker that shares no folders). A run with an S3 bucket adds (or replaces) its
    storage's credentials in ``endpoints``, which the listener signs workers' object URLs with.
    ``state_dir`` from ``config`` holds the journals of the runs' ComputeController.
    """

    def __init__(
        self,
        listener: "HostWorkerListener",
        endpoints: "S3EndpointRegistry",
        config: GpuSmokeConfig,
        *,
        cv: "KhaiCvToolSettings | None" = None,
        uploads: "ObjectMoves | None" = None,
        downloads: "ObjectMoves | None" = None,
        timings: SmokeTimings = DEFAULT_TIMINGS,
    ) -> None:
        self._listener = listener
        self._endpoints = endpoints
        self._state_dir = config.state_dir
        self._cv = cv
        self._uploads = uploads
        self._downloads = downloads
        self._timings = timings
        self._current: GpuSmokeRun | None = None

    async def run(self, request: GpuSmokeRequest, report: ProgressReport) -> GpuSmokeResult:
        """Run the workflow on the requested worker, reporting each step.

        Raises a ``KhaiError`` naming the failed step. The containers are closed after success and
        cancelled after a failure or cancellation, so none outlives the run.
        """
        run_id = uuid.uuid4().hex[:12]
        step = _StepReport(run_id, report)
        transfers_url = None
        if request.storage is not None:
            endpoint = _registered_endpoint(request.storage)
            self._endpoints.put(endpoint)
            transfers_url = _transfers_url(request.storage, run_id)
            step(f"registered the credentials of {endpoint.endpoint_url} with the gateway")
        registration = await self._registered_worker(request, step)
        loop = asyncio.get_running_loop()
        site = await asyncio.to_thread(self._gear_site, registration, request.wait_seconds, loop)
        run = _Run(
            run_id=run_id,
            registration=registration,
            request=request,
            transfers_url=transfers_url,
            timings=self._timings,
            report=step,
        )
        return await _Workflow(run, site).run()

    def start(self, request: GpuSmokeRequest) -> "GpuSmokeRun":
        """Start a run in its own task; a second run while one is still active is refused."""
        if self._current is not None and not self._current.finished:
            raise ConflictError(
                "smoke_test_in_progress", "A GPU smoke test is already running; wait for it to finish"
            )
        self._current = GpuSmokeRun(self.run, request)
        return self._current

    async def close(self) -> None:
        """Cancel an active run; its containers are cancelled, those it was still opening once open."""
        if self._current is not None:
            await self._current.stop()

    def _gear_site(
        self, registration: WorkerRegistration, wait_seconds: float, loop: asyncio.AbstractEventLoop
    ) -> ExecutionSite:
        """The gear site of the khai-cv config, over a ComputeController of the registered worker on
        ``loop``, whose journals are in ``state_dir``. Blocking file I/O: run it in a thread."""
        if self._cv is None or not Path(self._cv.config_path).is_file():
            raise CapabilityError(
                "gpu_smoke_needs_gear_site",
                "The GPU smoke test opens the gear containers: set KHAI_WORK_DIR to the working folder"
                " whose site.json declares the stores",
            )
        config = SessionConfig.load(Path(self._cv.config_path), self._cv.work_dir)
        registered = provider_module("compute", "registered")
        timings = registered.ComputeTimings(
            poll_seconds=self._timings.poll_seconds,
            project_ready_seconds=self._timings.project_ready_seconds,
            worker_wait_seconds=wait_seconds,
            submit_seconds=self._timings.job_seconds,
        )
        compute = registered.RegisteredCompute.on_listener(
            self._listener,
            self._state_dir / "journal",
            registration.worker_id,
            timings,
            self._uploads,
            self._downloads,
            telemetry=self._cv.telemetry,
        )
        compute.start(loop)
        return gear_site(
            config, session.load_site(config.site, bindings=False), compute, self._cv.model_store, telemetry=self._cv.telemetry
        )

    async def _registered_worker(
        self, request: GpuSmokeRequest, report: ProgressReport
    ) -> WorkerRegistration:
        wait = request.wait_seconds
        worker = request.describe_worker()
        report(f"waiting up to {wait:g} s for {worker} to be registered")
        try:
            if request.worker_id is None:
                registration = await self._listener.wait_for_any_worker(timeout_seconds=wait)
            else:
                registration = await self._listener.wait_for_worker(request.worker_id, timeout_seconds=wait)
        except ProviderError:
            raise ProviderError(
                "gpu_smoke_no_worker", f"{worker.capitalize()} was not registered within {wait:g} s"
            ) from None
        report(f"worker {registration.worker_id} (target {registration.target_id}) is registered")
        return registration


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
            "GPU smoke test passed: worker %s (%s), containers %s",
            result.worker_id,
            result.sharing,
            ", ".join(result.images),
        )
        self._emit(
            "result",
            {
                "worker_id": result.worker_id,
                "sharing": result.sharing,
                "model_files": result.model_files,
                "images": list(result.images),
                "fractal_path": str(result.fractal),
                "fractal_bytes": result.fractal_bytes,
                "fractal_sha256": result.fractal_sha256,
                "transfers_url": result.transfers_url,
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


def _write_images(folder: Path, count: int) -> None:
    """``count`` 1x1 PNG images in ``folder``, each its own color."""
    folder.mkdir(parents=True, exist_ok=True)
    for number in range(count):
        (folder / f"{number:02d}.png").write_bytes(_png((40 * number % 256, 255 - 40 * number % 256, 128)))


def _png(rgb: tuple[int, int, int]) -> bytes:
    """A 1x1 PNG of the color ``rgb``."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # width, height, 8-bit RGB
    pixels = zlib.compress(b"\x00" + bytes(rgb))  # one row, no filter
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def _sha256sums(text: str) -> dict[str, str]:
    """``sha256sum`` output (``<digest>  <path>`` lines) as path -> digest."""
    sums = {}
    for line in text.splitlines():
        digest, _, path = line.partition(" ")
        if path:
            sums[path.strip().lstrip("*")] = digest
    return sums


class _Workflow:
    """One run against one worker, on the gear site over its own ComputeController."""

    def __init__(self, run: _Run, site: ExecutionSite) -> None:
        self.run_ = run
        self.site = site
        self._opening: asyncio.Future | None = None  # the thread opening the containers
        self._late_release: asyncio.Future | None = None

    async def run(self) -> GpuSmokeResult:
        run, site = self.run_, self.site
        succeeded = False
        try:
            model_files = await self._download()
            await self._open()
            controller = await site.compute.controller()
            if run.transfers_url is not None:
                await self._check_transfers()
            for image_key in site.execution.images:
                await self._check_model_files(controller, image_key, model_files)
            await self._probe_dataset()
            fractal, copy = await self._render(controller)
            succeeded = True
            return GpuSmokeResult(
                worker_id=run.registration.worker_id,
                sharing=self.site.files.mode,
                model_files={str(path): sha256 for path, sha256 in model_files.items()},
                images=tuple(site.execution.images),
                fractal=fractal,
                fractal_bytes=copy.size_bytes,
                fractal_sha256=copy.sha256,
                transfers_url=run.transfers_url,
            )
        finally:
            if self._opening is not None and not self._opening.done():
                # Cancelled while the containers open: those opened after this release are stopped too.
                self._opening.add_done_callback(self._release_once_opened)
            await self._release(succeeded)

    async def _download(self) -> dict[Path, str]:
        """The model release's files on this host (in the site's models store), with their SHA-256."""
        uri, report = self.run_.request.model_uri, self.run_.report
        if self.site.model_store is None:
            raise CapabilityError(
                "gpu_smoke_no_model_store", "The gateway has no models store to download into"
            )
        report(f"downloading {uri} into the models store")
        release = await asyncio.to_thread(self.site.model_store.ensure, uri, lambda *_: None)
        files = {release.folder / entry["path"]: entry["sha256"] for entry in release.files}
        for path, sha256 in files.items():
            report(f"the gateway holds {path} (SHA-256 {sha256})")
        return files

    async def _open(self) -> None:
        """The gear site opens a container of each image once it knows how the worker gets its files
        (the mount check, then the transfers check of the gear's S3 location; ``worker_files_unshared``
        with each folder's reason otherwise); the workflow goes on with the site as opened."""
        run, site = self.run_, self.site
        folders = ", ".join(mount.source for mount in site.mounts)
        images = ", ".join(f"{key} ({image})" for key, image in site.execution.images.items())
        run.report(f"checking that worker {run.registration.worker_id} sees the gear's folders: {folders}")
        run.report(f"opening a container of each gear image (the worker pulls those it lacks): {images}")
        self._opening = asyncio.ensure_future(asyncio.to_thread(site.open, PLAN_ID, run.run_id))
        self.site = await asyncio.shield(self._opening)
        if self.site.files.mode == SHARE_BY_MOUNTS:
            run.report("the worker shares every gear folder with the gateway: the containers mount them as they are")
        else:
            url = site.execution.transfers_url
            run.report(f"the worker shares none of the gear's folders but moves objects at {url}: the files go there")
        run.report(f"the {len(site.execution.images)} containers are ready")

    async def _check_transfers(self) -> None:
        """The worker downloads a probe object the gateway put in the requested bucket."""
        run, site = self.run_, self.site
        url = run.transfers_url
        run.report(f"checking the worker's S3 transfers: it downloads a probe object put under {url}")
        project = site.project(run.plan_project, site.execution.default_image)
        reason = await asyncio.to_thread(site.check_transfers, project, url)
        if reason is not None:
            raise ProviderError(
                "gpu_smoke_transfers_failed",
                f"The worker did not download the probe object from {url} ({reason})",
            )
        run.report("the worker downloaded the probe object; its size and SHA-256 match")

    async def _check_model_files(self, controller: Any, image_key: str, files: dict[Path, str]) -> None:
        """The container of ``image_key`` hashes every model file where it sees the models store (over
        S3, once the worker downloaded them: ``ExecutionSite.deliver``)."""
        site = self.site
        project = site.project(self.run_.plan_project, image_key)
        await asyncio.to_thread(site.deliver, project, [str(path) for path in files])
        paths = {site.translate(str(path)): sha256 for path, sha256 in files.items()}
        argv = ("sha256sum", *paths)
        result, logs = await self._command(
            controller, image_key, f"model-{image_key}", argv, lines=len(paths) + _OUTPUT_LINES
        )
        seen = _sha256sums(logs.text) if result.state is JobState.SUCCEEDED else {}
        for inside, sha256 in paths.items():
            if inside not in seen:
                raise ProviderError(
                    "gpu_smoke_file_unseen",
                    f"The {image_key} container could not read {inside}",
                    {"image": image_key, "output": logs.text[-_OUTPUT_BYTES:]},
                )
            if seen[inside] != sha256:
                raise ProviderError(
                    "gpu_smoke_checksum_mismatch",
                    f"The {image_key} container reads {inside} with another SHA-256 than the gateway's",
                )
        self.run_.report(f"the {image_key} container sees {', '.join(paths)}: SHA-256 matches the gateway's")

    async def _probe_dataset(self) -> None:
        """khai-op probes a small image dataset the gateway writes into the data store, as one gear Job
        through the gear sessions' Job client: its request, inputs and outputs move as a gear session's
        do (over S3 the folder goes as its content tree and khai-op's outputs come back packed)."""
        run, site = self.run_, self.site
        folder = site.context.stores.data / SMOKE_FOLDER / run.run_id
        await asyncio.to_thread(_write_images, folder / "images", SMOKE_IMAGES)
        image_key = self._image_for(Operation.PROBE.value)
        run.report(f"probing the {SMOKE_IMAGES} images of {folder} with khai-op in a {image_key} container")
        scope = OperationScope(PLAN_ID, SMOKE_REVISION, run.run_id, Stage.PLANNING)
        report = await asyncio.to_thread(DatasetOperations(site.client(site.providers), scope).probe, str(folder))
        seen = report.get("image_count")
        if not report.get("reachable") or seen != SMOKE_IMAGES:
            raise ProviderError(
                "gpu_smoke_probe_mismatch",
                f"khai-op saw {seen} of the {SMOKE_IMAGES} images the gateway wrote to {folder}",
                {"report": report},
            )
        run.report(f"khai-op found the {seen} images ({report.get('format')}); its report reached the gateway")

    def _image_for(self, operation: str) -> str:
        """The image a packless ``operation`` Job runs in, chosen as a plan's Jobs are
        (``Offers.image_for`` over the images' describe documents, fetched when missing)."""
        offers = self.site.offers(PLAN_ID, self.run_.run_id)
        return offers.image_for({"operation": operation, "payload": {"operation": operation}})

    async def _render(self, controller: Any) -> tuple[Path, _LocalCopy]:
        """The fractal rendered on the GPU by the image that trains, read by the gateway from the Job
        folders where the container wrote it (over S3, uploaded by the worker after the Job and
        downloaded by the gateway)."""
        run, site = self.run_, self.site
        image_key = self._image_for("train")  # the image that trains (tao-pytorch's), by its describe
        folder = PurePosixPath(SMOKE_FOLDER) / run.run_id / "fractal.png"
        inside, outside = site.jobs_root / folder, site.jobs / folder
        url = site.url_of(outside) if site.files.mode == SHARE_BY_TRANSFERS else None
        uploads = () if url is None else (ObjectTransfer(direction=TransferDirection.UPLOAD, url=url),)
        argv = ("python", "-c", FRACTAL_SCRIPT, str(inside))
        run.report(f"rendering a fractal on the GPU in the {image_key} container")
        result, logs = await self._command(controller, image_key, "fractal", argv, post_transfers=uploads)
        exit_code = "-" if result.exit_code is None else result.exit_code
        run.report(f"fractal Job {result.state.value} (exit code {exit_code})")
        for line in logs.text.splitlines():
            # Container output is untrusted text: !r keeps it on one escaped line.
            run.report(f"Job output {line!r}")
        if result.state is not JobState.SUCCEEDED:
            raise ProviderError(
                "gpu_smoke_job_failed",
                "The fractal Job did not succeed",
                details={"state": result.state.value, "exit_code": result.exit_code},
            )
        if url is not None:
            outside.parent.mkdir(parents=True, exist_ok=True)
            await site.compute.downloads({url: outside})
            run.report(f"the worker uploaded the image to {url}; the gateway downloaded it")
        try:
            copy = await asyncio.to_thread(_LocalCopy.of, outside)
        except OSError:
            raise ProviderError(
                "gpu_smoke_render_unshared", f"The gateway cannot read the rendered image at {outside}"
            ) from None
        run.report(f"the gateway reads {outside}: {copy.size_bytes} bytes, SHA-256 {copy.sha256}")
        return outside, copy

    async def _command(
        self,
        controller: Any,
        image_key: str,
        name: str,
        argv: tuple[str, ...],
        *,
        lines: int = _OUTPUT_LINES,
        post_transfers: tuple[ObjectTransfer, ...] = (),
    ) -> tuple[JobResult, JobLogs]:
        """Run ``argv`` as a Job in the open container of ``image_key``, then its ``post_transfers``;
        its result and the last ``lines`` of its output."""
        run, timings = self.run_, self.run_.timings
        project = self.site.project(run.plan_project, image_key)
        execution = ExecutionRef(
            plan_id=PLAN_ID, project_id=project.key.project_id, run_id="smoke", job_id=name
        )
        job = JobSpec(
            key=JobKey(scope=project.key.scope, target_id=project.key.target_id, execution=execution),
            submission_key=f"gpu-smoke-{run.run_id}-{name}",
            container=replace(project.container, argv=argv),
            post_transfers=post_transfers,
        )
        handle = await controller.start_job(
            project,
            job,
            ready_seconds=timings.project_ready_seconds,
            submit_seconds=timings.job_seconds,
            poll_seconds=timings.poll_seconds,
        )
        result = await self._wait_for_result(controller, handle)
        max_bytes = min(MAX_LOG_BYTES, lines * _LINE_BYTES)
        return result, await controller.logs(handle, tail=lines, max_bytes=max_bytes)

    async def _wait_for_result(self, controller: Any, handle: JobHandle) -> JobResult:
        timings = self.run_.timings
        deadline = asyncio.get_running_loop().time() + timings.job_seconds
        while True:
            if (await controller.get(handle)).state.terminal:
                result = await controller.result(handle)
                if result is not None:
                    return result
            if asyncio.get_running_loop().time() >= deadline:
                raise ProviderError("gpu_smoke_timeout", "The Job did not finish in time")
            await asyncio.sleep(timings.poll_seconds)

    async def _release(self, succeeded: bool) -> None:
        """Close the run's containers, or cancel them after a failure (a Job may still run)."""
        state = SessionState.SUCCEEDED if succeeded else SessionState.FAILED
        self.run_.report("closing the containers" if succeeded else "cancelling the containers")
        await asyncio.to_thread(self.site.release, PLAN_ID, state)

    def _release_once_opened(self, _opening: asyncio.Future) -> None:
        """Cancel the containers a cancelled run's opening thread left open."""
        self._late_release = asyncio.ensure_future(
            asyncio.to_thread(self.site.release, PLAN_ID, SessionState.CANCELLED)
        )
