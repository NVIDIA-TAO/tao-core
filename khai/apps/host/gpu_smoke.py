# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU smoke test of KHAI's images, run by the gateway against one registered worker.

What is tested is in ``khai.harness.cv.smoke``: the gateway downloads the files of one small model, and the
engine runs a small workflow on the worker, the same way as the workflow of a plan. This module is the
gateway's side of it: it waits for the worker, starts one test at a time, tells the caller of every step while
it runs, and stops the test when the caller goes away.

With an S3 bucket in the request the files of the test go through it, also for a worker that shares the
gateway's folders. The gateway signs the worker's URLs, so the credentials never leave the gateway.
"""

import asyncio
import logging
import math
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.harness.cv.smoke import SmokeFound, SmokeRun, SmokeTests

if TYPE_CHECKING:
    from khai.integrations.compute.connections import HostWorkerListener
    from khai.integrations.storage.s3_config import S3StorageConfig
    from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

# A small public NGC model with one file (5 MB): what the gateway downloads and every image reads.
DEFAULT_MODEL_URI = "ngc://nvidia/tao/pretrained_classification:mobilenet_v2"
# Reuse uvicorn's logger so the workflow appears in the gateway's own output.
_LOGGER = logging.getLogger("uvicorn.error")

DEFAULT_WAIT_SECONDS = 60.0
MAX_WAIT_SECONDS = 3600.0
# A stream that stays silent this long gets a keepalive, so a long image pull does not look dead.
KEEPALIVE_SECONDS = 15.0

ProgressReport = Callable[[str], None]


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


@dataclass(frozen=True, kw_only=True)
class SmokeEvent:
    """One streamed event: ``step``, ``keepalive``, then ``result`` or ``error``, then ``done``."""

    name: str
    data: dict[str, Any]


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


def _transfers_url(storage: "S3StorageConfig", run_id: str) -> str:
    """The path-style object URL prefix of a run's transfers check in the requested bucket."""
    from khai.integrations.storage.s3_urls import normalize_endpoint_url

    return f"{normalize_endpoint_url(storage.endpoint_url)}/{storage.bucket}/khai-gpu-smoke/{run_id}/"


class GpuSmokeRunner:
    """Run GPU smoke tests against workers registered with ``listener``, one at a time.

    ``tests``: what runs them, with the plans' own engine; None: the gateway has no plans. A run with an S3
    bucket adds (or replaces) its storage's credentials in ``endpoints``, which the listener signs workers'
    object URLs with. ``news_seconds``: how often the caller hears what is new.
    """

    def __init__(
        self,
        listener: "HostWorkerListener",
        endpoints: "S3EndpointRegistry",
        tests: SmokeTests | None,
        *,
        news_seconds: float = 2.0,
    ) -> None:
        self._listener, self._endpoints, self._tests = listener, endpoints, tests
        self._news_seconds = news_seconds
        self._current: GpuSmokeRun | None = None

    async def run(self, request: GpuSmokeRequest, report: ProgressReport) -> SmokeFound:
        """Run the test on the requested worker, reporting each step. A ``KhaiError`` says what is wrong. When
        it is cancelled, it ends once the containers of the test have stopped."""
        tests = self._tests
        if tests is None:
            raise CapabilityError(
                "gpu_smoke_needs_gear_site",
                "The GPU smoke test runs like a plan: set KHAI_WORK_DIR to the working folder whose site.json"
                " declares the stores",
            )
        step = _StepReport(uuid.uuid4().hex[:12], report)
        storage_url = None
        if request.storage is not None:
            endpoint = _registered_endpoint(request.storage)
            self._endpoints.put(endpoint)
            storage_url = _transfers_url(request.storage, step.run_id)
            step(f"registered the credentials of {endpoint.endpoint_url} with the gateway")
        worker = await self._registered_worker(request, step)
        step(f"downloading {request.model_uri} into the models store")
        files = await asyncio.to_thread(tests.download, request.model_uri)
        for path, sha256 in files.items():
            step(f"the gateway holds {path} (SHA-256 {sha256})")
        await asyncio.to_thread(tests.clean_up)
        test = await asyncio.to_thread(tests.create, worker.worker_id, files, storage_url)
        step(f"running a small workflow in the images {', '.join(tests.images)} on {worker.worker_id}")
        return await self._carried_out(tests, test, step)

    async def _carried_out(self, tests: SmokeTests, test: SmokeRun, step: "_StepReport") -> SmokeFound:
        """The end of the test, with every news of it until then."""

        async def tell() -> None:
            for text in await asyncio.to_thread(tests.news, test):
                step(text)

        running = asyncio.ensure_future(asyncio.to_thread(tests.carry_out, test))
        try:
            while not (await asyncio.wait({running}, timeout=self._news_seconds))[0]:
                await tell()
            await tell()
            return running.result()
        except asyncio.CancelledError:
            step("cancelling the containers")
            stopping = asyncio.to_thread(tests.cancel, test)
            await asyncio.shield(asyncio.gather(stopping, running, return_exceptions=True))
            raise

    def start(self, request: GpuSmokeRequest) -> "GpuSmokeRun":
        """Start a run in its own task; a second run while one is still active is refused."""
        if self._current is not None and not self._current.finished:
            raise ConflictError(
                "smoke_test_in_progress", "A GPU smoke test is already running; wait for it to finish"
            )
        self._current = GpuSmokeRun(self.run, request)
        return self._current

    async def close(self) -> None:
        """Cancel an active run, and wait until its containers have stopped."""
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
                registration = await self._listener.wait_for_any_worker(timeout_seconds=wait)
            else:
                registration = await self._listener.wait_for_worker(request.worker_id, timeout_seconds=wait)
        except ProviderError:
            text = f"{worker[:1].upper()}{worker[1:]} was not registered within {wait:g} s"
            for one in self._listener.outdated_workers():
                if request.worker_id in (None, one.worker_id):
                    text += f". The worker {one.worker_id} {one.problem}. {one.advice}"
            raise ProviderError("gpu_smoke_no_worker", text) from None
        report(f"worker {registration.worker_id} (target {registration.target_id}) is registered")
        return registration


class _StepReport:
    """Send each step to the caller and to the gateway log, tagged with the run ID."""

    def __init__(self, run_id: str, report: ProgressReport) -> None:
        self.run_id = run_id
        self._report = report

    def __call__(self, message: str) -> None:
        _LOGGER.info("GPU smoke test %s: %s", self.run_id, message)
        self._report(message)


class GpuSmokeRun:
    """One run in its own task, so a disconnecting caller cancels it once and its cleanup still runs.

    Events are queued as the run progresses and read with ``events``. Leaving ``events`` early,
    as a closed stream does, cancels the run.
    """

    def __init__(
        self,
        run: Callable[[GpuSmokeRequest, ProgressReport], Awaitable[SmokeFound]],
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
        run: Callable[[GpuSmokeRequest, ProgressReport], Awaitable[SmokeFound]],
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
            "GPU smoke test passed: worker %s (%s), images %s",
            result.worker_id,
            result.way,
            ", ".join(result.images),
        )
        self._emit(
            "result",
            {
                "worker_id": result.worker_id,
                "sharing": result.way,
                "model_files": dict(result.model_files),
                "images": list(result.images),
                "fractal_path": str(result.picture),
                "fractal_bytes": result.picture_bytes,
                "fractal_sha256": result.picture_sha256,
            },
        )
        self._emit("done", {"status": "passed"})

    def _fail(self, code: str, message: str, retryable: bool) -> None:
        self._emit("error", {"error": {"code": code, "message": message, "retryable": retryable}})
        self._emit("done", {"status": "failed"})
