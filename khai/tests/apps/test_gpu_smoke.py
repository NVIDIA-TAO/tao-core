# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The on-demand GPU smoke test: request validation, the runner, the streamed run,
the gateway route, the client and the `khai smoke-test gpu` command."""

import asyncio
import io
import json
import threading
import unittest
from pathlib import Path
from unittest import mock

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import OutdatedWorker, WorkerRegistration
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.harness.cv.smoke import SmokeFound, SmokeRun
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

from khai.apps.cli.main import main
from khai.apps.config.storage import s3_config
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.apps.host.gpu_smoke import (
    DEFAULT_MODEL_URI,
    MAX_WAIT_SECONDS,
    GpuSmokeRequest,
    GpuSmokeRunner,
)
from apps_support import TemporaryDirectoryMixin, make_config, open_application

AGENT = {}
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
MODEL = Path("/site/models/mobilenet_v2.hdf5")
MODEL_SHA256 = "b" * 64
PICTURE_SHA256 = "a" * 64


def smoke_request(**changes) -> GpuSmokeRequest:
    return GpuSmokeRequest(**changes)


class GpuSmokeRequestTests(unittest.TestCase):
    def test_defaults_use_the_first_registered_worker_within_a_minute_and_no_bucket(self):
        request = smoke_request()
        self.assertEqual((request.worker_id, request.storage), (None, None))
        self.assertEqual((request.wait_seconds, request.model_uri), (60, DEFAULT_MODEL_URI))
        self.assertEqual(smoke_request(wait_seconds=MAX_WAIT_SECONDS).wait_seconds, MAX_WAIT_SECONDS)

    def test_invalid_requests_are_refused_before_anything_runs(self):
        cases = [
            {"worker_id": ""},
            {"worker_id": "  "},
            {"wait_seconds": 0},
            {"wait_seconds": -1},
            {"wait_seconds": float("nan")},
            {"wait_seconds": MAX_WAIT_SECONDS + 1},
            {"model_uri": "mobilenet_v2"},
            {"model_uri": None},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValidationError) as caught:
                smoke_request(**change)
            self.assertEqual(caught.exception.code, "invalid_smoke_request")

    def test_the_request_keeps_the_secret_out_of_repr(self):
        self.assertNotIn("host-secret", repr(smoke_request(storage=s3_config(S3))))


class FakeTests:
    """What runs a test (``khai.harness.cv.smoke.SmokeTests``), without an engine or a worker.

    ``error``: how a test ends. ``hold``: a test waits until this is set, or until somebody cancels it.
    ``told``: the news of a test, which every caller hears once."""

    images = {"pytorch": "registry/pytorch", "data_services": "registry/data-services"}

    def __init__(self, error=None, hold=None, told=("render runs", "render printed 'saved\\x1b[31m'")):
        self.error, self.hold, self.told = error, hold, list(told)
        self.calls, self.cancelled = [], threading.Event()

    def download(self, uri):
        self.calls.append(("download", uri))
        return {MODEL: MODEL_SHA256}

    def clean_up(self):
        self.calls.append(("clean_up",))

    def create(self, worker_id, files, storage_url=None):
        self.calls.append(("create", worker_id, dict(files), storage_url))
        return SmokeRun("gpu-smoke-1", worker_id, dict(files))

    def carry_out(self, test):
        self.calls.append(("carry_out", test.run_id))
        while self.hold is not None and not self.hold.wait(0.005):
            if self.cancelled.is_set():
                self.calls.append(("stopped",))
                raise ProviderError("gpu_smoke_stopped", "The test ended before it was over")
        if self.error is not None:
            raise self.error
        return SmokeFound(
            worker_id=test.worker_id,
            way="folders",
            model_files={str(path): sha256 for path, sha256 in test.files.items()},
            images=tuple(self.images),
            picture=Path("/site/smoke/gpu-smoke-1/fractal.png"),
            picture_bytes=1234,
            picture_sha256=PICTURE_SHA256,
        )

    def cancel(self, test):
        self.calls.append(("cancel", test.run_id))
        self.cancelled.set()

    def news(self, test):
        told, self.told = self.told, []
        return told

    def names(self):
        return [name for name, *_ in self.calls]


class FakeListener:
    """The worker listener with one registered worker, ``gpu-1``."""

    open_enrollment = True
    bind_host, bound_port = "0.0.0.0", 2333
    registration = WorkerRegistration(
        worker_id="gpu-1",
        instance_id="instance-1",
        scope=AccessScope(user_id="dummy-user", workspace_id="default"),
        target_id="gpu-1",
    )

    def __init__(self, registered=True):
        self.registered, self.waits, self.outdated = registered, [], ()

    def outdated_workers(self):
        return self.outdated

    async def start(self):
        pass

    async def close(self):
        pass

    async def wait_for_any_worker(self, *, timeout_seconds=None):
        return await self.wait_for_worker("gpu-1", timeout_seconds=timeout_seconds, asked=None)

    async def wait_for_worker(self, worker_id, *, timeout_seconds=30, asked="same"):
        self.waits.append((worker_id if asked else None, timeout_seconds))
        if not self.registered or worker_id != "gpu-1":
            raise ProviderError("worker_connection_unavailable", "Worker connection is unavailable")
        return self.registration


class RunnerMixin(TemporaryDirectoryMixin):
    def runner(self, tests=None, *, registered=True):
        self.endpoints, self.listener = S3EndpointRegistry(), FakeListener(registered)
        self.tests = tests or FakeTests()
        return GpuSmokeRunner(self.listener, self.endpoints, self.tests, news_seconds=0.005)


class GpuSmokeRunnerTests(RunnerMixin, unittest.IsolatedAsyncioTestCase):
    async def run_test(self, runner, request=None):
        steps = []
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            found = await runner.run(request or smoke_request(), steps.append)
        return found, steps, "\n".join(logs.output)

    async def test_the_first_registered_worker_runs_the_test_on_the_downloaded_model(self):
        found, steps, logs = await self.run_test(self.runner())

        self.assertEqual((found.worker_id, found.way), ("gpu-1", "folders"))
        self.assertEqual(self.listener.waits, [(None, 60)])
        self.assertEqual(
            self.tests.calls,
            [
                ("download", DEFAULT_MODEL_URI),
                ("clean_up",),  # what an earlier gateway has left
                ("create", "gpu-1", {MODEL: MODEL_SHA256}, None),
                ("carry_out", "gpu-smoke-1"),
            ],
        )
        self.assertEqual(list(self.endpoints.endpoints()), [])  # no bucket: no credentials registered
        self.assertEqual(
            steps,
            [
                "waiting up to 60 s for a worker to be registered",
                "worker gpu-1 (target gpu-1) is registered",
                f"downloading {DEFAULT_MODEL_URI} into the models store",
                f"the gateway holds {MODEL} (SHA-256 {MODEL_SHA256})",
                "running a small workflow in the images pytorch, data_services on gpu-1",
                "render runs",
                "render printed 'saved\\x1b[31m'",  # escaped, not raw
            ],
        )
        for step in steps:
            self.assertIn(step, logs)

    async def test_with_a_bucket_the_files_go_there_and_its_credentials_stay_with_the_gateway(self):
        found, steps, logs = await self.run_test(self.runner(), smoke_request(storage=s3_config(S3)))

        [url] = [call[3] for call in self.tests.calls if call[0] == "create"]
        self.assertTrue(url.startswith("https://s3.example.invalid/smoke-bucket/khai-gpu-smoke/"))
        self.assertTrue(url.endswith("/"))
        [registered] = [endpoint.describe() for endpoint in self.endpoints.endpoints()]
        self.assertEqual(registered["endpoint_url"], "https://s3.example.invalid")
        self.assertNotIn("host-secret", repr(self.tests.calls) + logs + "\n".join(steps))

    async def test_a_named_worker_is_waited_for_by_its_id(self):
        request = smoke_request(worker_id="gpu-1", wait_seconds=5)
        found, steps, _ = await self.run_test(self.runner(), request)
        self.assertEqual((found.worker_id, self.listener.waits), ("gpu-1", [("gpu-1", 5)]))
        self.assertEqual(steps[0], "waiting up to 5 s for worker gpu-1 to be registered")

    async def test_no_registered_worker_fails_before_anything_is_downloaded(self):
        for request, registered, message in (
            (smoke_request(), False, "A worker was not registered within 60 s"),
            (smoke_request(worker_id="gpu-9"), True, "Worker gpu-9 was not registered within 60 s"),
        ):
            with self.subTest(message=message):
                with self.assertRaises(ProviderError) as caught:
                    await self.runner(registered=registered).run(request, lambda message: None)
                self.assertEqual(caught.exception.code, "gpu_smoke_no_worker")
                self.assertEqual(caught.exception.info.message, message)
                self.assertEqual(self.tests.calls, [])

    async def test_an_outdated_worker_is_named_with_what_to_do(self):
        runner = self.runner(registered=False)
        self.listener.outdated = (
            OutdatedWorker(worker_id="GPU-9", service_version="v0.9"),
            OutdatedWorker(worker_id="gpu-8"),
        )
        with self.assertRaises(ProviderError) as caught:
            await runner.run(smoke_request(worker_id="GPU-9"), lambda message: None)
        message = caught.exception.info.message
        self.assertIn("Worker GPU-9 was not registered", message)
        self.assertIn("The worker GPU-9 has version v0.9 of the worker service", message)
        self.assertIn("Upgrade the worker service", message)
        self.assertNotIn("gpu-8", message)

    async def test_a_gateway_without_plans_refuses_the_test(self):
        runner = GpuSmokeRunner(FakeListener(), S3EndpointRegistry(), None)
        with self.assertRaises(CapabilityError) as caught:
            await runner.run(smoke_request(), lambda message: None)
        self.assertEqual(caught.exception.code, "gpu_smoke_needs_gear_site")
        self.assertIn("KHAI_WORK_DIR", caught.exception.info.message)


class GpuSmokeRunTests(RunnerMixin, unittest.IsolatedAsyncioTestCase):
    async def collect(self, run, **options):
        with self.assertLogs("uvicorn.error"):
            return [(event.name, event.data) async for event in run.events(**options)]

    async def until_it_runs(self):
        async def runs():
            while "carry_out" not in self.tests.names():
                await asyncio.sleep(0.001)

        await asyncio.wait_for(runs(), 5)

    async def test_a_passing_run_streams_steps_then_the_result_then_done(self):
        events = await self.collect(self.runner().start(smoke_request()))

        names = [name for name, _ in events]
        self.assertEqual(names[-2:], ["result", "done"])
        self.assertEqual(set(names[:-2]), {"step"})
        self.assertEqual(
            events[-2][1],
            {
                "worker_id": "gpu-1",
                "sharing": "folders",
                "model_files": {str(MODEL): MODEL_SHA256},
                "images": ["pytorch", "data_services"],
                "fractal_path": "/site/smoke/gpu-smoke-1/fractal.png",
                "fractal_bytes": 1234,
                "fractal_sha256": PICTURE_SHA256,
            },
        )
        self.assertEqual(events[-1][1], {"status": "passed"})

    async def test_a_failing_run_streams_the_error_then_done(self):
        error = ProviderError("gpu_smoke_failed", "render: CUDA is not available")
        events = await self.collect(self.runner(FakeTests(error)).start(smoke_request()))

        self.assertIn(("step", {"message": "render runs"}), events)  # the news of a failed test come first
        self.assertEqual([name for name, _ in events[-2:]], ["error", "done"])
        self.assertEqual(
            events[-2][1]["error"],
            {"code": "gpu_smoke_failed", "message": "render: CUDA is not available", "retryable": False},
        )
        self.assertEqual(events[-1][1], {"status": "failed"})

    async def test_an_unexpected_failure_is_reported_by_code_and_logged_in_full(self):
        runner = self.runner(FakeTests(RuntimeError("bug")))
        with self.assertLogs("uvicorn.error", level="ERROR") as logs:
            events = [(event.name, event.data) async for event in runner.start(smoke_request()).events()]

        self.assertEqual(events[-2][1]["error"]["code"], "gpu_smoke_crashed")
        self.assertNotIn("bug", events[-2][1]["error"]["message"])
        self.assertIn("RuntimeError: bug", "\n".join(logs.output))

    async def test_only_one_run_at_a_time(self):
        hold = threading.Event()
        runner = self.runner(FakeTests(hold=hold))
        first = runner.start(smoke_request())

        with self.assertRaises(ConflictError) as caught:
            runner.start(smoke_request())
        self.assertEqual(caught.exception.code, "smoke_test_in_progress")

        hold.set()
        await self.collect(first)
        self.assertTrue(first.finished)
        await self.collect(runner.start(smoke_request()))

    async def test_leaving_the_stream_stops_the_test_and_waits_for_its_containers(self):
        runner = self.runner(FakeTests(hold=threading.Event()))
        run = runner.start(smoke_request())

        with self.assertLogs("uvicorn.error") as logs:
            stream = run.events()
            await anext(stream)
            await self.until_it_runs()
            await stream.aclose()
            await asyncio.wait_for(runner.close(), 5)

        self.assertTrue(run.finished)
        self.assertEqual(self.tests.names()[-2:], ["cancel", "stopped"])  # the run ended after them
        self.assertIn("GPU smoke test cancelled", "\n".join(logs.output))

    async def test_a_silent_interval_yields_a_keepalive(self):
        hold = threading.Event()
        run = self.runner(FakeTests(hold=hold)).start(smoke_request())

        with self.assertLogs("uvicorn.error"):
            names = []
            async for event in run.events(keepalive_seconds=0.01):
                names.append(event.name)
                if event.name == "keepalive":
                    hold.set()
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


class GpuSmokeRouteTests(RunnerMixin, unittest.TestCase):
    def build(self, runner, listener=None):
        from fastapi.testclient import TestClient

        application = open_application(make_config(self.directory))
        app = create_app(SessionService(application.sessions), worker_listener=listener, gpu_smoke=runner)
        client = TestClient(app, base_url="http://127.0.0.1")
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def test_the_route_streams_the_run_as_server_sent_events(self):
        client = self.build(self.runner(), self.listener)

        with self.assertLogs("uvicorn.error"), client.stream(
            "POST", "/v1/smoke-tests/gpu", json={"s3": dict(S3)}
        ) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            text = "".join(response.iter_text())

        events = parse_sse(text)
        self.assertEqual([name for name, _ in events[-2:]], ["result", "done"])
        self.assertTrue(all(data["api_version"] == 1 for _, data in events))
        self.assertEqual(events[-1][1]["status"], "passed")
        [url] = [call[3] for call in self.tests.calls if call[0] == "create"]
        self.assertTrue(url.startswith("https://s3.example.invalid/smoke-bucket/"))
        self.assertNotIn("host-secret", text)

    def test_a_request_without_a_bucket_leaves_the_way_of_the_files_to_the_worker(self):
        client = self.build(self.runner(), self.listener)

        with self.assertLogs("uvicorn.error"), client.stream(
            "POST", "/v1/smoke-tests/gpu", json={"worker_id": "gpu-1", "model_uri": DEFAULT_MODEL_URI}
        ) as response:
            events = parse_sse("".join(response.iter_text()))

        self.assertEqual(events[-1][1]["status"], "passed")
        self.assertIn(("create", "gpu-1", {MODEL: MODEL_SHA256}, None), self.tests.calls)

    def test_invalid_requests_are_refused_before_the_stream_opens(self):
        client = self.build(self.runner(), self.listener)
        cases = [
            ({"wait_seconds": 0}, "invalid_smoke_request"),
            ({"model_uri": "mobilenet_v2"}, "invalid_smoke_request"),
            ({"s3": {**S3, "bucket": "Not A Bucket!"}}, "invalid_storage_config"),
            ({"s3": {**S3, "secret_access_key": None}}, "invalid_request"),
        ]
        for body, code in cases:
            with self.subTest(code=code):
                response = client.post("/v1/smoke-tests/gpu", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertNotIn("host-secret", response.text)
        response = client.post("/v1/smoke-tests/gpu", json={"s3": {**S3, "bucket": "khai_bucket"}})
        self.assertIn("Invalid S3 bucket: use", response.json()["error"]["message"])

    def test_a_run_in_progress_is_a_conflict(self):
        runner = self.runner()
        runner.start = mock.Mock(side_effect=ConflictError("smoke_test_in_progress", "busy"))
        client = self.build(runner, self.listener)

        response = client.post("/v1/smoke-tests/gpu", json={})

        self.assertEqual((response.status_code, response.json()["error"]["code"]), (409, "smoke_test_in_progress"))

    def test_without_the_worker_listener_the_test_is_unavailable(self):
        response = self.build(None).post("/v1/smoke-tests/gpu", json={})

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
        ("step", {"message": "the 2 containers are ready"}),
        (
            "result",
            {
                "worker_id": "gpu-1",
                "sharing": "folders",
                "model_files": {"/m/model.hdf5": "b" * 64},
                "images": ["pytorch", "data_services"],
                "fractal_path": "/j/fractal.png",
                "fractal_bytes": 5,
                "fractal_sha256": "a" * 64,
            },
        ),
        ("done", {"status": "passed"}),
    )

    def run_command(self, client, *extra):
        out, err = io.StringIO(), io.StringIO()
        argv = ["smoke-test", "gpu", *extra]
        code = main(argv, environment={}, client_factory=lambda settings: client, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def test_a_passing_test_prints_each_step_and_the_result(self):
        client = FakeSmokeClient(self.PASSED)

        code, out, err = self.run_command(client, "--worker", "gpu-1", "--wait-seconds", "5")

        self.assertEqual(code, 0)
        self.assertEqual(
            out.splitlines(),
            [
                "the 2 containers are ready",
                "passed: worker gpu-1 shares the gateway's folders (folders); the containers of pytorch, "
                "data_services see /m/model.hdf5; the GPU image is at /j/fractal.png (5 bytes, SHA-256 "
                + "a" * 64
                + ")",
            ],
        )
        self.assertEqual(err, "")
        self.assertEqual(
            client.requests,
            [{"model_uri": DEFAULT_MODEL_URI, "worker_id": "gpu-1", "wait_seconds": 5.0, "s3": None}],
        )

    def test_a_worker_passing_over_s3_is_said_to_get_the_files_through_s3(self):
        result = {**self.PASSED[1][1], "sharing": "storage"}
        client = FakeSmokeClient((self.PASSED[0], ("result", result), self.PASSED[2]))

        code, out, _ = self.run_command(client)

        self.assertEqual(code, 0)
        self.assertTrue(out.splitlines()[-1].startswith("passed: worker gpu-1 gets its files through S3 (storage);"))

    def test_a_bucket_is_sent_whole_and_its_secret_never_printed(self):
        client = FakeSmokeClient(self.PASSED)

        code, out, err = self.run_command(client, *S3_FLAGS, "--s3-region", "eu-west-1", "--model-uri", "ngc://o/m:v")

        self.assertEqual(code, 0)
        self.assertIn("the worker never receives them", err)
        self.assertNotIn("host-secret", out + err)
        (request,) = client.requests
        self.assertEqual(request["s3"], {**S3, "region": "eu-west-1", "addressing_style": None})
        self.assertEqual(request["model_uri"], "ngc://o/m:v")

    def test_part_of_a_bucket_is_refused_before_the_gateway_is_asked(self):
        client = FakeSmokeClient(self.PASSED)

        code, _, err = self.run_command(client, "--s3-endpoint", "https://s3.example.invalid")

        self.assertEqual((code, client.requests), (2, []))
        self.assertIn("together, or none", err)

    def test_a_failed_test_prints_the_error_and_exits_1(self):
        client = FakeSmokeClient(
            [
                ("error", {"error": {"code": "gpu_smoke_failed", "message": "The fractal Job did not succeed"}}),
                ("done", {"status": "failed"}),
            ]
        )

        code, _, err = self.run_command(client)

        self.assertEqual(code, 1)
        self.assertIn("error [gpu_smoke_failed]: The fractal Job did not succeed", err)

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
            + b'event: step\ndata: {"api_version": 1, "message": "the 2 containers are ready"}\n\n'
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

        body = b'event: step\ndata: {"api_version": 1, "message": "the 2 containers are ready"}\n\n'
        with self.assertRaises(GatewayError) as caught:
            list(self.client(lambda request: httpx.Response(200, content=body)).gpu_smoke_stream({}))
        self.assertEqual(caught.exception.code, "stream_interrupted")


class FakeS3Controller:
    """The S3 storage controller the gateway's object moves open; ``opens``: whether its storage can be
    created; ``objects``: what its buckets hold, by key. ``made`` holds every instance."""

    opens = True
    made: list = []
    objects: dict = {}

    def __init__(self, *, telemetry=None):
        self.telemetry = telemetry
        self.config, self.moved, self.closed = None, [], False
        FakeS3Controller.made.append(self)

    async def create_storage(self, config):
        self.config = config
        return self if self.opens else None

    async def upload(self, source, key):
        self.moved.append(("upload", key))
        self.objects[key] = source.read_bytes()

    async def download(self, key, destination):
        self.moved.append(("download", key))
        destination.write_bytes(self.objects[key])

    async def close(self):
        self.closed = True


class MoveObjectsTests(TemporaryDirectoryMixin, unittest.IsolatedAsyncioTestCase):
    """The gateway's object uploads and downloads (the files of steps over S3): its own
    credentials, one storage controller per endpoint and bucket, closed whatever happens."""

    URL = "https://s3.example.invalid/smoke-bucket/khai/"

    async def move(self, move, files, opens=True, telemetry=None):
        from khai.apps.bootstrap.factory import _move_objects
        from khai.integrations.storage.s3_endpoints import S3Endpoint

        endpoints = S3EndpointRegistry()
        endpoints.put(S3Endpoint(**{key: S3[key] for key in ("endpoint_url", "access_key_id", "secret_access_key")}))
        FakeS3Controller.opens, FakeS3Controller.made = opens, []
        with mock.patch("khai.integrations.storage.s3.S3StorageController", FakeS3Controller):
            await _move_objects(endpoints, move, files, telemetry=telemetry)
        return FakeS3Controller.made

    async def test_files_go_to_the_keys_their_urls_name_and_come_back_one_controller_per_bucket(self):
        from khai.apps.bootstrap.factory import _get_object, _put_object

        for name in ("a", "b"):
            (self.directory / name).write_bytes(name.encode())
        other = "https://s3.example.invalid/other-bucket/x"
        files = {f"{self.URL}a": self.directory / "a", f"{self.URL}b": self.directory / "b", other: self.directory / "a"}
        first, second = await self.move(_put_object, files)
        self.assertEqual((first.config.bucket, first.config.endpoint_url), ("smoke-bucket", S3["endpoint_url"]))
        self.assertEqual(sorted(first.moved), [("upload", "khai/a"), ("upload", "khai/b")])
        self.assertEqual((second.config.bucket, second.moved), ("other-bucket", [("upload", "x")]))
        self.assertTrue(first.closed and second.closed)
        back = self.directory / "back"
        (controller,) = await self.move(_get_object, {f"{self.URL}b": back})
        self.assertEqual((controller.moved, back.read_bytes(), controller.closed), ([("download", "khai/b")], b"b", True))

    async def test_object_moves_pass_the_injected_recorder_to_storage(self):
        from khai.apps.bootstrap.factory import _put_object
        from khai.core.telemetry import TelemetryRecorder

        recorder = mock.Mock(spec=TelemetryRecorder)
        source = self.directory / "source"
        source.write_bytes(b"test data")
        (controller,) = await self.move(_put_object, {f"{self.URL}source": source}, telemetry=recorder)
        self.assertIs(controller.telemetry, recorder)
        self.assertTrue(controller.closed)

    async def test_a_storage_that_cannot_be_opened_is_refused_and_the_controller_closed(self):
        from khai.apps.bootstrap.factory import _put_object

        (self.directory / "a").write_bytes(b"a")
        with self.assertRaises(ProviderError) as caught:
            await self.move(_put_object, {f"{self.URL}a": self.directory / "a"}, opens=False)
        self.assertEqual(caught.exception.code, "storage_unavailable")
        self.assertTrue(FakeS3Controller.made[0].closed)

    async def test_a_batch_moves_at_most_objects_at_once_at_the_same_time(self):
        from khai.apps.bootstrap.factory import OBJECTS_AT_ONCE

        moving, most = [], []

        async def counting(storage, key, path):
            moving.append(key)
            most.append(len(moving))
            await asyncio.sleep(0.01)
            moving.remove(key)

        await self.move(counting, {f"{self.URL}{number}": self.directory / str(number) for number in range(20)})
        self.assertEqual(max(most), OBJECTS_AT_ONCE)

    async def test_the_first_failure_stops_the_others_and_closes_the_controller(self):
        moved = []

        async def failing(storage, key, path):
            if key == "khai/a":
                raise ProviderError("storage_failed", "The upload failed")
            await asyncio.sleep(1)
            moved.append(key)

        with self.assertRaises(ProviderError) as caught:
            await self.move(failing, {f"{self.URL}a": self.directory / "a", f"{self.URL}b": self.directory / "b"})
        self.assertEqual((caught.exception.code, moved), ("storage_failed", []))
        self.assertTrue(FakeS3Controller.made[0].closed)


class GpuSmokeServeWiringTests(TemporaryDirectoryMixin, unittest.TestCase):
    def serve(self, extra):
        env_file = self.directory / ".env"
        env_file.write_text("", encoding="utf-8")
        environment = {
            **AGENT,
            "HOME": str(self.directory),
            "KHAI_ENV_FILE": str(env_file),
            "KHAI_DATABASE_PATH": str(self.directory / "data" / "khai.db"),
            **extra,
        }
        with mock.patch("uvicorn.run"), mock.patch("khai.apps.gateway.app.create_app", wraps=create_app) as built:
            code = main(["gateway", "serve"], environment=environment, stdout=io.StringIO(), stderr=io.StringIO())
        return code, built.call_args

    def test_the_runner_shares_the_listener_and_the_credentials_of_the_gateway(self):
        code, call = self.serve({"KHAI_OBJECT_URL_EXPIRY_SECONDS": "120"})
        listener, runner = call.kwargs["worker_listener"], call.kwargs["gpu_smoke"]
        self.assertEqual(code, 0)
        self.assertIsInstance(runner, GpuSmokeRunner)
        self.assertIs(runner._listener, listener)
        # One in-memory registry: the endpoint API fills it, the listener signs with it.
        self.assertIs(runner._endpoints, call.kwargs["storage_endpoints"])
        self.assertIs(listener.object_urls._endpoints, runner._endpoints)
        self.assertEqual(listener.object_urls._expires_seconds, 120)
        self.assertIsNone(runner._tests)  # no working folder: a run is refused with the reason

    def test_no_runner_without_the_worker_listener(self):
        code, call = self.serve({"KHAI_WORKER_LISTENER_ENABLED": "false"})
        listener, runner = call.kwargs["worker_listener"], call.kwargs["gpu_smoke"]
        self.assertEqual((code, listener, runner), (0, None, None))
        self.assertIsNotNone(call.kwargs["storage_endpoints"])


if __name__ == "__main__":
    unittest.main()
