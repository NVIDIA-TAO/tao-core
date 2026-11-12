# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The on-demand GPU smoke test: request validation, the workflow, the streamed run, the gateway
route, the client and the `khai smoke-test gpu` command."""

import asyncio
import hashlib
import io
import json
import unittest
from unittest import mock
from urllib.parse import urlsplit

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.compute_projects import (
    ProjectSnapshot,
    ProjectState,
    project_handle,
)
from khai.core.contracts.jobs import (
    JobAdmission,
    JobAdmissionState,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobState,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.storage_objects import StorageObject
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerAction, WorkerReply
from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlRequest
from khai.integrations.compute.object_urls import ObjectUrlSigner
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

from khai.apps.cli.main import main
from khai.apps.config.gpu_smoke import GpuSmokeConfig
from khai.apps.config.storage import s3_config
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.apps.host.gpu_smoke import (
    CONTAINER_DATA,
    IMAGE,
    MAX_WAIT_SECONDS,
    GpuSmokeRequest,
    GpuSmokeRunner,
    SmokeTimings,
)
from apps_support import TemporaryDirectoryMixin, make_config, open_application

AGENT = {"KHAI_GATEWAY_AGENT_NAME": "intake", "KHAI_GATEWAY_AGENT_VERSION": "1"}
S3 = {
    "endpoint_url": "https://s3.example.invalid",
    "bucket": "smoke-bucket",
    "access_key_id": "host-access-id",
    "secret_access_key": "host-secret",
}
S3_FLAGS = [
    "--s3-endpoint",
    "https://s3.example.invalid",
    "--s3-bucket",
    "smoke-bucket",
    "--s3-access-key-id",
    "host-access-id",
    "--s3-secret-access-key",
    "host-secret",
]
FAST = SmokeTimings(poll_seconds=0, project_ready_seconds=5, job_seconds=5)
IMAGE_BYTES = 1234
IMAGE_CONTENT = b"x" * IMAGE_BYTES
IMAGE_SHA256 = hashlib.sha256(IMAGE_CONTENT).hexdigest()


def smoke_request(**changes) -> GpuSmokeRequest:
    return GpuSmokeRequest(**{"storage": s3_config(S3), **changes})


class GpuSmokeRequestTests(unittest.TestCase):
    def test_defaults_use_the_first_registered_worker_within_a_minute(self):
        request = smoke_request()
        self.assertIsNone(request.worker_id)
        self.assertEqual(request.wait_seconds, 60)
        self.assertEqual(smoke_request(wait_seconds=MAX_WAIT_SECONDS).wait_seconds, MAX_WAIT_SECONDS)

    def test_invalid_requests_are_refused_before_anything_runs(self):
        cases = [
            {"worker_id": ""},
            {"worker_id": "  "},
            {"wait_seconds": 0},
            {"wait_seconds": -1},
            {"wait_seconds": float("nan")},
            {"wait_seconds": MAX_WAIT_SECONDS + 1},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValidationError) as caught:
                smoke_request(**change)
            self.assertEqual(caught.exception.code, "invalid_smoke_request")

    def test_the_request_keeps_the_secret_out_of_repr(self):
        self.assertNotIn("host-secret", repr(smoke_request()))


class ScriptedWorker:
    """Answers worker commands the way a healthy or failing worker would.

    A transfer Job asks the listener's authority for a presigned URL for its upload, as a real
    worker does, and reports the image as uploaded. With ``hold``, every Project state request
    waits until the event is set.
    """

    # The controller's own prepare_project reads the first Project state.
    def __init__(
        self,
        *,
        project_states=(ProjectState.PULLING, ProjectState.PULLING, ProjectState.READY),
        exit_code=0,
        hold=None,
        upload_fails=False,
    ):
        self.project_states = list(project_states)
        self.exit_code = exit_code
        self.hold = hold
        self.upload_fails = upload_fails
        self.requests = []
        self.version = 0
        self.jobs = {}
        self.presigned = []
        self.authority = None
        self.registration = None

    def _version(self):
        self.version += 1
        return self.version

    def _project(self, handle, state):
        # A pulling Project has no container yet, and a failed one must say why.
        return ProjectSnapshot(
            handle=handle,
            state=state,
            version=self._version(),
            created_at="2026-10-30T00:00:00Z",
            updated_at="2026-10-30T00:00:01Z",
            container_id=None if state is ProjectState.PULLING else "container-1",
            error=ProviderError("image_pull_failed", "Image pull failed").info
            if state is ProjectState.FAILED
            else None,
        )

    def _outcome(self, handle):
        """State, exit code, error and artifacts of a submitted Job."""
        spec = self.jobs[handle.request_digest]
        if not spec.transfers:
            if self.exit_code == 0:
                return JobState.SUCCEEDED, 0, None, ()
            failure = ProviderError("job_exit_nonzero", "Job exited with an error").info
            return JobState.FAILED, self.exit_code, failure, ()
        if self.upload_fails or any(reply.error for reply in self.presigned):
            failure = ProviderError("storage_unavailable", "Object storage could not be reached").info
            return JobState.FAILED, None, failure, ()
        (upload,) = spec.transfers
        uploaded = ArtifactRef(
            artifact_id=upload.url,
            storage_binding="s3",
            uri=upload.url,
            sha256=IMAGE_SHA256,
            size_bytes=IMAGE_BYTES,
            kind="object",
            producer="job:test",
        )
        return JobState.SUCCEEDED, 0, None, (uploaded,)

    async def _transfer(self, handle, spec):
        for transfer in spec.transfers:
            request = ObjectUrlRequest(
                request_id=f"object-url:{len(self.presigned)}",
                job=handle,
                url=transfer.url,
                access=ObjectAccess.WRITE,
            )
            self.presigned.append(await self.authority.resolve(self.registration, request))

    async def call(self, request):
        self.requests.append(request)
        reply = {"request_id": request.request_id, "action": request.action}
        action = request.action
        if action is WorkerAction.LOOKUP_PROJECT or action is WorkerAction.LOOKUP:
            pass  # Nothing known yet: a successful null reply.
        elif action is WorkerAction.PREPARE_PROJECT:
            self.project = project_handle(request.project_spec)
            reply["project_handle"] = self.project
        elif action is WorkerAction.GET_PROJECT:
            if self.hold is not None:
                await self.hold.wait()
            state = (
                self.project_states.pop(0)
                if len(self.project_states) > 1
                else self.project_states[0]
            )
            reply["project_snapshot"] = self._project(request.project_handle, state)
        elif action in (WorkerAction.CLOSE_PROJECT, WorkerAction.CANCEL_PROJECT):
            stopped = (
                ProjectState.CLOSED
                if action is WorkerAction.CLOSE_PROJECT
                else ProjectState.CANCELLED
            )
            reply["project_snapshot"] = self._project(request.project_handle, stopped)
        elif action is WorkerAction.SUBMIT:
            handle = job_handle(request.spec)
            self.jobs[handle.request_digest] = request.spec
            if request.spec.transfers:
                await self._transfer(handle, request.spec)
            reply["handle"] = handle
        elif action is WorkerAction.ADMISSION:
            reply["admission"] = JobAdmission(
                handle=request.handle, state=JobAdmissionState.ACCEPTED
            )
        elif action is WorkerAction.GET:
            state, exit_code, error, _ = self._outcome(request.handle)
            reply["snapshot"] = JobSnapshot(
                handle=request.handle,
                state=state,
                version=self._version(),
                created_at="2026-10-30T00:00:00Z",
                updated_at="2026-10-30T00:00:02Z",
                container_id="container-1",
                exit_code=exit_code,
                error=error,
            )
        elif action is WorkerAction.RESULT:
            state, exit_code, error, artifacts = self._outcome(request.handle)
            reply["result"] = JobResult(
                handle=request.handle,
                state=state,
                exit_code=exit_code,
                error=error,
                artifacts=artifacts,
            )
        elif action is WorkerAction.LOGS:
            reply["logs"] = JobLogs(
                handle=request.handle,
                text="rendered 1536x1024 Mandelbrot on GPU\nsaved fractal.png\x1b[31m",
            )
        return WorkerReply(**reply)

    def actions(self):
        return [request.action for request in self.requests]

    def first(self, action):
        return next(request for request in self.requests if request.action is action)

    def submitted(self):
        return [request.spec for request in self.requests if request.action is WorkerAction.SUBMIT]


class SmokeListener:
    """The worker listener as the workflow sees it: one registered worker, ``gpu-1``.

    ``object_urls`` signs the worker's object URLs, as the gateway's listener does.
    """

    open_enrollment = True
    bind_host, bound_port = "0.0.0.0", 2333
    registration = WorkerRegistration(
        worker_id="gpu-1",
        instance_id="instance-1",
        scope=AccessScope(user_id="dummy-user", workspace_id="default"),
        target_id="gpu-1",
    )

    def __init__(self, worker, object_urls, *, registered=True):
        self.worker = worker
        self.object_urls = object_urls
        self.registered = registered
        self.waits = []
        worker.authority, worker.registration = object_urls, self.registration

    async def start(self):
        pass

    async def close(self):
        pass

    async def wait_for_any_worker(self, *, timeout_seconds=None):
        self.waits.append((None, timeout_seconds))
        return self._registration()

    async def wait_for_worker(self, worker_id, *, timeout_seconds=30):
        self.waits.append((worker_id, timeout_seconds))
        if worker_id != "gpu-1":
            raise ProviderError("worker_connection_unavailable", "Worker connection is unavailable")
        return self._registration()

    def _registration(self):
        if not self.registered:
            raise ProviderError("worker_connection_unavailable", "Worker connection is unavailable")
        return self.registration

    def transport(self, worker_id):
        assert worker_id == "gpu-1"
        return self.worker


class HostStorage:
    """The host's own S3 storage controller; downloads write ``content`` locally."""

    def __init__(self, content=IMAGE_CONTENT):
        self.content = content
        self.closed = 0
        self.key = None

    async def create_storage(self, config):
        self.config = config
        return self

    async def download(self, key, destination):
        self.key = key
        destination.write_bytes(self.content)
        return StorageObject(key=key, size_bytes=len(self.content))

    async def close(self):
        self.closed += 1


def smoke_runner(directory, listener, endpoints, storage_controllers):
    config = GpuSmokeConfig(state_dir=directory / "smoke")
    return GpuSmokeRunner(
        listener, endpoints, config, storage_controllers=storage_controllers, timings=FAST
    )


class RunnerMixin(TemporaryDirectoryMixin):
    def runner(self, worker, storage=None, **listener_options):
        self.storage = storage or HostStorage()
        self.endpoints = S3EndpointRegistry()
        self.listener = SmokeListener(worker, ObjectUrlSigner(self.endpoints), **listener_options)
        return smoke_runner(self.directory, self.listener, self.endpoints, lambda: self.storage)


class GpuSmokeWorkflowTests(RunnerMixin, unittest.IsolatedAsyncioTestCase):
    async def run_workflow(self, worker, request=None, storage=None, **listener_options):
        steps = []
        runner = self.runner(worker, storage, **listener_options)
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            try:
                result = await runner.run(request or smoke_request(), steps.append)
            except ProviderError as error:
                result = error
        return result, steps, "\n".join(logs.output)

    async def test_the_workflow_renders_uploads_and_downloads_the_image(self):
        worker = ScriptedWorker()

        result, steps, logs = await self.run_workflow(worker)

        run_id = worker.first(WorkerAction.PREPARE_PROJECT).project_spec.key.project_id
        key = f"khai-gpu-smoke/{run_id}/fractal.png"
        url = f"https://s3.example.invalid/smoke-bucket/{key}"
        self.assertEqual((result.object_uri, result.sha256, result.worker_id), (url, IMAGE_SHA256, "gpu-1"))
        self.assertEqual(result.local_path, self.directory / "smoke" / "downloads" / run_id / "fractal.png")
        self.assertEqual(result.local_path.stat().st_size, IMAGE_BYTES)
        self.assertEqual((self.storage.key, self.storage.closed), (key, 1))
        self.assertEqual(self.listener.waits, [(None, 60)])
        registered = [endpoint.describe() for endpoint in self.endpoints.endpoints()]
        self.assertEqual(registered[0]["endpoint_url"], "https://s3.example.invalid")

        project = worker.first(WorkerAction.PREPARE_PROJECT).project_spec
        self.assertEqual(project.container.image, IMAGE)
        self.assertEqual(project.container.argv, ("sleep", "infinity"))
        self.assertEqual(project.container.resources.gpu_devices, ("all",))
        # The gateway names no worker path: the worker mounts its own data directory, and the
        # image lies there at the path its object key names.
        self.assertEqual((project.container.mounts, project.container.data_dir_mount), ((), CONTAINER_DATA))
        render, upload = worker.submitted()
        self.assertEqual(render.container.argv[:2], ("python", "-c"))
        self.assertEqual(render.container.argv[3], f"{CONTAINER_DATA}/{key}")
        (transfer,) = upload.transfers
        self.assertEqual((upload.container, upload.key.execution.project_id), (None, run_id))
        self.assertEqual(transfer.url, url)
        # The worker got a URL signed by the gateway for exactly that object, never the secret.
        (signed,) = worker.presigned
        self.assertEqual(signed.method, "PUT")
        self.assertEqual(urlsplit(signed.url)[1:3], ("s3.example.invalid", f"/smoke-bucket/{key}"))
        sent = json.dumps([request.to_dict() for request in worker.requests])
        self.assertNotIn("host-secret", sent + signed.url)
        self.assertEqual(worker.actions()[-1], WorkerAction.CLOSE_PROJECT)

        self.assertEqual(steps[0], "registered the credentials of https://s3.example.invalid with the gateway")
        self.assertEqual(steps[1], "waiting up to 60 s for a worker to be registered")
        self.assertIn(f"GPU smoke test {run_id}: waiting up to 60 s", logs)
        for expected in (
            "worker gpu-1 (target gpu-1) is registered",
            "Project is pulling",
            "Project is ready",
            "fractal Job succeeded (exit code 0)",
            "Job output 'rendered 1536x1024 Mandelbrot on GPU'",
            "Job output 'saved fractal.png\\x1b[31m'",  # escaped, not raw
            "submitted the upload Job; the worker asks the gateway for a presigned URL",
            f"worker uploaded {url} ({IMAGE_BYTES} bytes, SHA-256 {IMAGE_SHA256})",
            f"downloaded {url} to {result.local_path}: {IMAGE_BYTES} bytes, SHA-256 matches the worker's",
            "Project closed",
        ):
            self.assertIn(expected, steps)
            self.assertIn(f"GPU smoke test {run_id}: {expected}", logs)
        self.assertNotIn("host-secret", logs + "\n".join(steps))

    async def test_a_failed_upload_job_stops_the_test_and_cancels_the_project(self):
        worker = ScriptedWorker(upload_fails=True)

        error, _, _ = await self.run_workflow(worker)

        self.assertEqual((error.code, error.info.details["error"]), ("gpu_smoke_upload_failed", "storage_unavailable"))
        self.assertFalse(hasattr(self.storage, "config"))  # Nothing was downloaded.
        self.assertEqual(worker.actions()[-1], WorkerAction.CANCEL_PROJECT)

    async def test_a_downloaded_image_that_differs_from_the_upload_fails_the_test(self):
        worker = ScriptedWorker()

        error, _, _ = await self.run_workflow(worker, storage=HostStorage(b"y" * IMAGE_BYTES))

        self.assertEqual(error.code, "gpu_smoke_checksum_mismatch")
        self.assertEqual(worker.actions()[-1], WorkerAction.CANCEL_PROJECT)

    async def test_a_named_worker_is_waited_for_by_its_id(self):
        result, steps, _ = await self.run_workflow(
            ScriptedWorker(), smoke_request(worker_id="gpu-1", wait_seconds=5)
        )
        self.assertEqual(result.worker_id, "gpu-1")
        self.assertEqual(self.listener.waits, [("gpu-1", 5)])
        self.assertEqual(steps[1], "waiting up to 5 s for worker gpu-1 to be registered")

    async def test_no_registered_worker_fails_without_touching_any_worker(self):
        worker = ScriptedWorker()
        for request, options, message in (
            (smoke_request(), {"registered": False}, "A worker was not registered within 60 s"),
            (smoke_request(worker_id="gpu-9"), {}, "Worker gpu-9 was not registered within 60 s"),
        ):
            with self.subTest(message=message):
                steps = []
                with self.assertRaises(ProviderError) as caught:
                    await self.runner(worker, **options).run(request, steps.append)
                self.assertEqual(caught.exception.code, "gpu_smoke_no_worker")
                self.assertEqual(caught.exception.info.message, message)
        self.assertEqual(worker.requests, [])

    async def test_a_failed_job_stops_before_upload_and_cancels_the_project(self):
        worker = ScriptedWorker(exit_code=3)

        error, steps, _ = await self.run_workflow(worker)

        self.assertEqual(error.code, "gpu_smoke_job_failed")
        self.assertEqual(len(worker.submitted()), 1)  # No upload Job followed.
        self.assertEqual(worker.actions()[-1], WorkerAction.CANCEL_PROJECT)
        self.assertFalse(hasattr(self.storage, "config"))
        self.assertIn("fractal Job failed (exit code 3)", steps)
        self.assertEqual(steps[-1], "Project cancelled")

    async def test_a_project_that_never_becomes_ready_is_cancelled(self):
        worker = ScriptedWorker(project_states=(ProjectState.FAILED,))

        error, steps, _ = await self.run_workflow(worker)

        self.assertEqual(error.code, "gpu_smoke_project_failed")
        self.assertEqual(error.info.details, {"state": "failed", "error": "image_pull_failed"})
        self.assertNotIn(WorkerAction.SUBMIT, worker.actions())
        # A failed Project is already terminal: the stop is answered from the journal.
        self.assertEqual(steps[-1], "Project failed")

    async def test_a_storage_the_gateway_cannot_open_names_the_sandbox_policy(self):
        worker = ScriptedWorker()
        runner = self.runner(worker)
        self.storage.create_storage = mock.AsyncMock(return_value=None)

        with self.assertLogs("uvicorn.error"), self.assertRaises(ProviderError) as caught:
            await runner.run(smoke_request(), lambda message: None)

        self.assertEqual(caught.exception.code, "gpu_smoke_storage_unavailable")
        self.assertIn("sandbox policy", caught.exception.info.message)
        self.assertEqual((self.storage.closed, worker.actions()[-1]), (1, WorkerAction.CANCEL_PROJECT))


class GpuSmokeRunTests(RunnerMixin, unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def until_the_worker_reports_the_project_state(worker):
        async def project_state_requested():
            while WorkerAction.GET_PROJECT not in worker.actions():
                await asyncio.sleep(0.001)

        await asyncio.wait_for(project_state_requested(), 5)

    async def collect(self, run, **options):
        with self.assertLogs("uvicorn.error"):
            return [(event.name, event.data) async for event in run.events(**options)]

    async def test_a_passing_run_streams_steps_then_the_result_then_done(self):
        events = await self.collect(self.runner(ScriptedWorker()).start(smoke_request()))

        names = [name for name, _ in events]
        self.assertEqual(names[-2:], ["result", "done"])
        self.assertEqual(set(names[:-2]), {"step"})
        result = events[-2][1]
        self.assertEqual(result["worker_id"], "gpu-1")
        self.assertTrue(result["object_uri"].startswith("https://s3.example.invalid/smoke-bucket/khai-gpu-smoke/"))
        self.assertEqual(result["sha256"], IMAGE_SHA256)
        self.assertEqual(result["size_bytes"], IMAGE_BYTES)
        self.assertTrue(result["gateway_path"].endswith("/fractal.png"))
        self.assertEqual(events[-1][1], {"status": "passed"})

    async def test_a_failing_run_streams_the_error_then_done(self):
        events = await self.collect(self.runner(ScriptedWorker(exit_code=1)).start(smoke_request()))

        self.assertEqual([name for name, _ in events[-2:]], ["error", "done"])
        self.assertEqual(events[-2][1]["error"]["code"], "gpu_smoke_job_failed")
        self.assertEqual(events[-1][1], {"status": "failed"})

    async def test_an_unexpected_failure_is_reported_by_code_and_logged_in_full(self):
        runner = self.runner(ScriptedWorker())
        self.listener.wait_for_any_worker = mock.AsyncMock(side_effect=RuntimeError("bug"))

        with self.assertLogs("uvicorn.error", level="ERROR") as logs:
            events = [(event.name, event.data) async for event in runner.start(smoke_request()).events()]

        self.assertEqual(events[-2][1]["error"]["code"], "gpu_smoke_crashed")
        self.assertIn("RuntimeError: bug", "\n".join(logs.output))

    async def test_only_one_run_at_a_time(self):
        worker = ScriptedWorker(hold=asyncio.Event())
        runner = self.runner(worker)
        first = runner.start(smoke_request())

        with self.assertRaises(ConflictError) as caught:
            runner.start(smoke_request())
        self.assertEqual(caught.exception.code, "smoke_test_in_progress")

        worker.hold.set()
        await self.collect(first)
        self.assertTrue(first.finished)
        await self.collect(runner.start(smoke_request()))

    async def test_leaving_the_stream_while_the_worker_prepares_cancels_the_project(self):
        worker = ScriptedWorker(hold=asyncio.Event())
        runner = self.runner(worker)
        run = runner.start(smoke_request())

        with self.assertLogs("uvicorn.error") as logs:
            stream = run.events()
            await anext(stream)
            await self.until_the_worker_reports_the_project_state(worker)
            await stream.aclose()
            await asyncio.wait_for(runner.close(), 5)

        self.assertTrue(run.finished)
        self.assertEqual(worker.actions()[-1], WorkerAction.CANCEL_PROJECT)
        self.assertIn("GPU smoke test cancelled", "\n".join(logs.output))

    async def test_closing_the_runner_cancels_an_active_run(self):
        worker = ScriptedWorker(hold=asyncio.Event())
        runner = self.runner(worker)
        run = runner.start(smoke_request())
        await self.until_the_worker_reports_the_project_state(worker)

        with self.assertLogs("uvicorn.error"):
            await asyncio.wait_for(runner.close(), 5)

        self.assertTrue(run.finished)
        self.assertEqual(worker.actions()[-1], WorkerAction.CANCEL_PROJECT)

    async def test_a_silent_interval_yields_a_keepalive(self):
        worker = ScriptedWorker(hold=asyncio.Event())
        run = self.runner(worker).start(smoke_request())

        with self.assertLogs("uvicorn.error"):
            names = []
            async for event in run.events(keepalive_seconds=0.01):
                names.append(event.name)
                if event.name == "keepalive":
                    worker.hold.set()
        self.assertIn("keepalive", names)
        self.assertEqual(names[-1], "done")


def parse_sse(text: str) -> list:
    """Parse a complete event stream into (event, data) pairs; comment frames are skipped."""
    events = []
    for frame in text.strip().split("\n\n"):
        if frame.startswith(":"):
            continue
        fields = dict(line.split(": ", 1) for line in frame.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


class GpuSmokeRouteTests(TemporaryDirectoryMixin, unittest.TestCase):
    def build(self, runner, listener=None):
        from fastapi.testclient import TestClient

        application = open_application(make_config(self.directory))
        app = create_app(
            SessionService(application.sessions), worker_listener=listener, gpu_smoke=runner
        )
        client = TestClient(app, base_url="http://127.0.0.1")
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def runner(self, worker):
        endpoints = S3EndpointRegistry()
        self.listener = SmokeListener(worker, ObjectUrlSigner(endpoints))
        return smoke_runner(self.directory, self.listener, endpoints, HostStorage)

    def body(self, **changes):
        return {"s3": dict(S3), **changes}

    def test_the_route_streams_the_run_as_server_sent_events(self):
        client = self.build(self.runner(ScriptedWorker()), self.listener)

        with self.assertLogs("uvicorn.error"), client.stream("POST", "/v1/smoke-tests/gpu", json=self.body()) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            text = "".join(response.iter_text())

        events = parse_sse(text)
        self.assertEqual([name for name, _ in events[-2:]], ["result", "done"])
        self.assertTrue(all(data["api_version"] == 1 for _, data in events))
        self.assertEqual(events[-1][1]["status"], "passed")
        self.assertNotIn("host-secret", text)

    def test_invalid_requests_are_refused_before_the_stream_opens(self):
        client = self.build(self.runner(ScriptedWorker()), self.listener)
        cases = [
            (self.body(wait_seconds=0), "invalid_smoke_request"),
            (self.body(s3={**S3, "bucket": "Not A Bucket!"}), "invalid_storage_config"),
            (self.body(s3={**S3, "secret_access_key": None}), "invalid_request"),
            ({"worker_id": "gpu-1"}, "invalid_request"),
        ]
        for body, code in cases:
            with self.subTest(code=code):
                response = client.post("/v1/smoke-tests/gpu", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertNotIn("host-secret", response.text)
        response = client.post("/v1/smoke-tests/gpu", json=self.body(s3={**S3, "bucket": "khai_bucket"}))
        self.assertIn("Invalid S3 bucket: use", response.json()["error"]["message"])

    def test_a_run_in_progress_is_a_conflict(self):
        runner = self.runner(ScriptedWorker())
        runner.start = mock.Mock(side_effect=ConflictError("smoke_test_in_progress", "busy"))
        client = self.build(runner, self.listener)

        response = client.post("/v1/smoke-tests/gpu", json=self.body())

        self.assertEqual((response.status_code, response.json()["error"]["code"]), (409, "smoke_test_in_progress"))

    def test_without_the_worker_listener_the_test_is_unavailable(self):
        response = self.build(None).post("/v1/smoke-tests/gpu", json=self.body())

        self.assertEqual((response.status_code, response.json()["error"]["code"]), (409, "worker_listener_disabled"))


class FakeSmokeClient:
    """The GatewayClient as the smoke command uses it; replays canned events."""

    def __init__(self, events, *, interrupt=False):
        self.events = events
        self.interrupt = interrupt
        self.requests = []
        self.stream_closed = False

    def gpu_smoke_stream(self, request):
        self.requests.append(request)
        return self._stream()

    def _stream(self):
        try:
            yield from self.events
            if self.interrupt:
                raise KeyboardInterrupt
        finally:
            self.stream_closed = True

    def close(self):
        pass


class SmokeTestCommandTests(unittest.TestCase):
    PASSED = (
        ("step", {"message": "Project is ready"}),
        (
            "result",
            {
                "worker_id": "gpu-1",
                "object_uri": "https://s3.example.invalid/smoke-bucket/k",
                "size_bytes": 5,
                "sha256": "a" * 64,
                "gateway_path": "/g/f.png",
            },
        ),
        ("done", {"status": "passed"}),
    )

    def run_command(self, client, *extra):
        out, err = io.StringIO(), io.StringIO()
        argv = ["smoke-test", "gpu", *S3_FLAGS, *extra]
        code = main(argv, environment={}, client_factory=lambda settings: client, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def test_a_passing_test_prints_each_step_and_the_result(self):
        client = FakeSmokeClient(self.PASSED)

        code, out, err = self.run_command(client, "--worker", "gpu-1", "--wait-seconds", "5", "--s3-region", "eu-west-1")

        self.assertEqual(code, 0)
        self.assertEqual(
            out.splitlines(),
            [
                "Project is ready",
                "passed: https://s3.example.invalid/smoke-bucket/k (5 bytes, SHA-256 " + "a" * 64 + ") "
                "from worker gpu-1; the gateway saved it at /g/f.png",
            ],
        )
        self.assertIn("the worker never receives them", err)
        self.assertNotIn("host-secret", out + err)
        self.assertEqual(
            client.requests,
            [
                {
                    "worker_id": "gpu-1",
                    "wait_seconds": 5.0,
                    "s3": {**S3, "region": "eu-west-1", "addressing_style": None},
                }
            ],
        )

    def test_defaults_leave_the_worker_choice_to_the_gateway(self):
        client = FakeSmokeClient(self.PASSED)
        self.run_command(client)
        self.assertEqual((client.requests[0]["worker_id"], client.requests[0]["wait_seconds"]), (None, 60.0))

    def test_a_failed_test_prints_the_error_and_exits_1(self):
        client = FakeSmokeClient(
            [
                ("error", {"error": {"code": "gpu_smoke_job_failed", "message": "The fractal Job did not succeed"}}),
                ("done", {"status": "failed"}),
            ]
        )

        code, _, err = self.run_command(client)

        self.assertEqual(code, 1)
        self.assertIn("error [gpu_smoke_job_failed]: The fractal Job did not succeed", err)

    def test_ctrl_c_closes_the_stream_so_the_gateway_cancels_the_run(self):
        client = FakeSmokeClient(self.PASSED[:1], interrupt=True)

        code, _, err = self.run_command(client)

        self.assertEqual(code, 130)
        self.assertTrue(client.stream_closed)
        self.assertIn("cancelled", err)


class GpuSmokeClientTests(unittest.TestCase):
    def client(self, handler):
        import httpx

        from khai.apps.cli.client import GatewayClient

        return GatewayClient("http://gateway.test", transport=httpx.MockTransport(handler))

    def test_keepalive_comments_are_skipped_and_the_request_body_is_sent(self):
        import httpx

        seen = []
        body = (
            b": keepalive\n\n"
            + b'event: step\ndata: {"api_version": 1, "message": "Project is pulling"}\n\n'
            + b": keepalive\n\n"
            + b'event: done\ndata: {"api_version": 1, "status": "passed"}\n\n'
        )

        def handler(request):
            seen.append((request.url.path, json.loads(request.content)))
            return httpx.Response(200, content=body)

        events = list(self.client(handler).gpu_smoke_stream({"worker_id": "gpu-1"}))

        self.assertEqual([name for name, _ in events], ["step", "done"])
        self.assertEqual(seen, [("/v1/smoke-tests/gpu", {"worker_id": "gpu-1"})])

    def test_a_stream_without_done_is_interrupted(self):
        import httpx

        from khai.apps.cli.client import GatewayError

        body = b'event: step\ndata: {"api_version": 1, "message": "Project is pulling"}\n\n'
        with self.assertRaises(GatewayError) as caught:
            list(self.client(lambda request: httpx.Response(200, content=body)).gpu_smoke_stream({}))
        self.assertEqual(caught.exception.code, "stream_interrupted")


class GpuSmokeServeWiringTests(TemporaryDirectoryMixin, unittest.TestCase):
    def serve(self, extra):
        env_file = self.directory / ".env"
        env_file.write_text("", encoding="utf-8")
        environment = {
            **AGENT,
            "KHAI_ENV_FILE": str(env_file),
            "KHAI_DATABASE_PATH": str(self.directory / "data" / "khai.db"),
            **extra,
        }
        with mock.patch("uvicorn.run"), mock.patch("khai.apps.gateway.app.create_app", wraps=create_app) as built:
            code = main(["gateway", "serve"], environment=environment, stdout=io.StringIO(), stderr=io.StringIO())
        return code, built.call_args

    def test_the_runner_serves_the_worker_listener_and_keeps_its_state_where_configured(self):
        code, call = self.serve(
            {"KHAI_GPU_SMOKE_DIR": str(self.directory / "smoke"), "KHAI_OBJECT_URL_EXPIRY_SECONDS": "120"}
        )
        listener, runner = call.kwargs["worker_listener"], call.kwargs["gpu_smoke"]
        self.assertEqual(code, 0)
        self.assertIsInstance(runner, GpuSmokeRunner)
        self.assertIs(runner._listener, listener)
        self.assertEqual(runner._state_dir, self.directory / "smoke")
        # One in-memory registry: the endpoint API fills it, the listener signs with it.
        self.assertIs(runner._endpoints, call.kwargs["storage_endpoints"])
        self.assertIs(listener.object_urls._endpoints, runner._endpoints)
        self.assertEqual(listener.object_urls._expires_seconds, 120)

    def test_no_runner_without_the_worker_listener(self):
        code, call = self.serve({"KHAI_WORKER_LISTENER_ENABLED": "false"})
        listener, runner = call.kwargs["worker_listener"], call.kwargs["gpu_smoke"]
        self.assertEqual((code, listener, runner), (0, None, None))
        self.assertIsNotNone(call.kwargs["storage_endpoints"])


if __name__ == "__main__":
    unittest.main()
