# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The on-demand GPU smoke test: request validation, the workflow on the gear site, the streamed run,
the gateway route, the client and the `khai smoke-test gpu` command."""

import asyncio
import hashlib
import io
import json
import subprocess
import unittest
from pathlib import Path, PurePosixPath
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
    TransferDirection,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import MOUNT_CHECK_FILE, WorkerAction, WorkerReply
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlRequest
from khai.integrations.compute.object_urls import ObjectUrlSigner
from khai.integrations.model_sources.store import LocalRelease
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

from khai.apps.cli.main import main
from khai.apps.config.gpu_smoke import GpuSmokeConfig
from khai.apps.config.storage import s3_config
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.apps.host.gpu_smoke import (
    DEFAULT_MODEL_URI,
    MAX_WAIT_SECONDS,
    GpuSmokeRequest,
    GpuSmokeRunner,
    SmokeTimings,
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
PYTORCH = "registry.example/khai-pytorch@sha256:" + "a" * 64
DATA_SERVICES = "registry.example/khai-data-services@sha256:" + "b" * 64
EXECUTION = {
    "images": {"pytorch": PYTORCH, "data_services": DATA_SERVICES},
    "default_image": "pytorch",
}
FAST = SmokeTimings(poll_seconds=0, project_ready_seconds=5, job_seconds=5)
MODEL_CONTENT = b"weights" * 100
MODEL_SHA256 = hashlib.sha256(MODEL_CONTENT).hexdigest()
MODEL_FILE = "mobilenet_v2.hdf5"
IMAGE_BYTES = 1234
IMAGE_CONTENT = b"x" * IMAGE_BYTES
IMAGE_SHA256 = hashlib.sha256(IMAGE_CONTENT).hexdigest()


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


class FakeModelStore:
    """The site's models store: ``ensure`` puts the model's one file in place, as a download would."""

    def __init__(self, root, sources):
        self.root, self.uris = root, []

    def ensure(self, uri, progress):
        self.uris.append(uri)
        folder = self.root / "ngc" / "nvidia" / "tao" / "pretrained_classification" / "mobilenet_v2"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / MODEL_FILE).write_bytes(MODEL_CONTENT)
        entry = {"path": MODEL_FILE, "size": len(MODEL_CONTENT), "sha256": MODEL_SHA256}
        return LocalRelease(uri, "mobilenet_v2", folder, (entry,))


def seed_describe_store(root: Path) -> None:
    """The two fake images' ``khai-op describe`` documents in the gear execution's describe store
    (``<root>/gears/compute/state/describe/<digest>.json``): the pytorch image offers the model
    operations, the data_services image the dataset ones — ``image_for`` then routes the smoke's
    Jobs and no describe Job runs."""
    store = root / "gears" / "compute" / "state" / "describe"
    store.mkdir(parents=True, exist_ok=True)
    documents = {
        PYTORCH.rsplit("@sha256:", 1)[-1]: {
            "operations": {
                operation: 1
                for operation in (
                    "train", "evaluate", "predict", "export", "measure",
                    "mine", "distill", "quantize", "pseudo_label",
                )
            },
            "container_contract": 1,
            "capabilities": {"versions": {"cv_contract": 1}, "models": ["mobilenet_v2"], "stacks": {"model": {}},
                      "plugins": {"model": {"khai_api": {"op": 1, "core": 1}}}},
        },
        DATA_SERVICES.rsplit("@sha256:", 1)[-1]: {
            "operations": {
                operation: 1
                for operation in (
                    "probe", "profile", "snapshot", "analyze",
                    "check_disjoint", "check_embeddings",
                )
            },
            "container_contract": 1,
            "capabilities": {"versions": {"cv_contract": 1}, "models": [], "stacks": {"data": {}},
                      "plugins": {"data": {"khai_api": {"op": 1, "core": 1}}}},
        },
    }
    for digest, document in documents.items():
        (store / f"{digest}.json").write_text(json.dumps(document))


def write_gear_config(root: Path, execution=None) -> Path:
    """A khai-cv config whose gear runs on ``execution``'s images, with the site's stores under ``root``."""
    for store in ("data", "models"):
        (root / store).mkdir(exist_ok=True)
    stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
    (root / "site.json").write_text(json.dumps({"bindings": [], "stores": stores}))
    (root / "scenario.json").write_text(json.dumps({}))
    path = root / "khai-cv.json"
    config = {
        "db": "state/loop.sqlite",
        "workspace": "state/work",
        "site": "site.json",
        "domain": "production",
        "gears": {"data": {"root": "gears", "execution": execution or EXECUTION}},
        "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
    }
    path.write_text(json.dumps(config))
    seed_describe_store(root)
    return path


def _uploaded(url, content):
    """The ArtifactRef a worker reports for an object its transfers uploaded."""
    sha256 = hashlib.sha256(content).hexdigest()
    return ArtifactRef(
        artifact_id=url, storage_binding="s3", uri=url, sha256=sha256, size_bytes=len(content), kind="object", producer="job"
    )


def host_path(mounts, inside: str) -> Path:
    """The host file a container path names, through the container's mounts."""
    for mount in mounts:
        if PurePosixPath(inside).is_relative_to(mount.target):
            return Path(mount.source) / PurePosixPath(inside).relative_to(mount.target)
    raise AssertionError(f"{inside} is not mounted")


class ScriptedWorker:
    """Answers worker commands the way a healthy or failing worker on the gateway's machine would.

    The mount check reads each folder's check file on this machine, unless ``answers`` says what the
    worker reads there (another machine's folder) or why it cannot mount it. A Job runs its phases in
    order: its pre transfers, its container, its post transfers. A container runs on the mounted folders,
    or in ``data_dir`` where it mounts the data directory: ``sha256sum`` hashes the files (``unreadable``:
    fails; ``digest``: answers that digest), the fractal Job writes the image (``exit_code``: fails).
    Each transfer asks the listener's authority for a presigned URL, as a real worker does: a download
    checks the object the gateway uploaded and keeps it in ``data_dir`` at its key (with one), an upload
    sends the file there to ``objects``. With ``hold``, every Project state request waits until it is set.
    """

    def __init__(
        self,
        *,
        project_states=(ProjectState.PULLING, ProjectState.READY),
        exit_code=0,
        hold=None,
        answers=None,
        unreadable=False,
        digest=None,
    ):
        self.project_states = tuple(project_states)
        self.exit_code, self.hold, self.answers = exit_code, hold, answers or {}
        self.unreadable, self.digest = unreadable, digest
        self.requests = []
        self.version = 0
        self.states = {}
        self.outcomes = {}
        self.presigned = []
        self.objects = {}
        self.uploaded = {}  # request digest -> the objects a Job's transfers uploaded, as its result says
        self.data_dir = None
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

    def _check_mounts(self, mounts):
        tokens, errors = {}, {}
        for mount in mounts:
            answer = self.answers.get(mount.source)
            if answer is None:
                tokens[mount.source] = (Path(mount.source) / MOUNT_CHECK_FILE).read_text()
            elif answer.startswith("mount_"):
                errors[mount.source] = answer
            else:
                tokens[mount.source] = answer
        return tokens, errors

    def _run_container(self, spec):
        """State, exit code and output of a container Job."""
        argv, container = spec.container.argv, spec.container
        if "khai-op" in argv:
            return self._run_op(container)
        if argv[0] == "sha256sum":
            if self.unreadable:
                return JobState.FAILED, 1, f"sha256sum: {argv[1]}: No such file or directory"
            sums = [
                f"{self.digest or hashlib.sha256(self._host(container, inside).read_bytes()).hexdigest()}  {inside}"
                for inside in argv[1:]
            ]
            return JobState.SUCCEEDED, 0, "\n".join(sums)
        if self.exit_code:
            return JobState.FAILED, self.exit_code, "CUDA is not available in this container"
        output = self._host(container, argv[3])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(IMAGE_CONTENT)
        return JobState.SUCCEEDED, 0, "rendered 1536x1024 Mandelbrot on GPU\nsaved fractal.png\x1b[31m"

    def _run_op(self, container):
        """A khai-op Job: the probe of the folder its request names, its outputs written as khai-op
        writes them, published over S3 by the script the Job carries (khai-op standing in as `true`)."""
        argv = container.argv
        published = argv[:2] == ("bash", "-c")
        command = argv[8:] if published else argv
        paths = dict(zip(command[2::2], command[3::2]))
        request = json.loads(self._host(container, paths["--job"]).read_text())
        location = self._host(container, request["payload"]["options"]["uri"])
        images = sorted(location.rglob("*.png"))
        report = json.dumps({"reachable": location.is_dir(), "image_count": len(images), "format": "image_folder"})
        result = {"contract_version": 1, "operation": "probe", "model": "", "task_profile": "", "status": "succeeded"}
        files = {"report.json": report.encode(), "result.json": json.dumps({**result, "report": "report.json"}).encode()}
        entries = [{"path": name, "sha256": hashlib.sha256(data).hexdigest(), "schema": "json", "size": len(data)} for name, data in files.items()]
        files["manifest.json"] = json.dumps({"files": entries}).encode()
        outputs = self._host(container, paths["--outputs"])
        outputs.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (outputs / name).write_bytes(data)
        if published:
            folders = [str(self._host(container, path)) for path in argv[5:7]]
            subprocess.run(["bash", "-c", argv[2], "khai-run", argv[4], *folders, argv[7], "true"], check=True)
        return JobState.SUCCEEDED, 0, f"probed {len(images)} images"

    def _host(self, container, inside):
        """The file a container path names: in ``data_dir`` where it mounts the data directory, else
        through its mounts."""
        if container.data_dir_mount is not None:
            return self.data_dir / PurePosixPath(inside).relative_to(container.data_dir_mount)
        return host_path(container.mounts, inside)

    async def _run(self, handle, spec):
        """A Job's phases in order, the first failure ending it; the container's output is kept."""
        outcome = await self._run_transfers(handle, spec.pre_transfers)
        if outcome[0] is JobState.SUCCEEDED and spec.container is not None:
            outcome = self._run_container(spec)
        if outcome[0] is JobState.SUCCEEDED:
            state, exit_code, _ = await self._run_transfers(handle, spec.post_transfers)
            outcome = (state, exit_code, outcome[2])
        return outcome

    async def _presigned(self, handle, url, access):
        """Whether the listener's authority signs ``url`` for ``access``, as a real worker asks it."""
        request = ObjectUrlRequest(request_id=f"object-url:{len(self.presigned)}", job=handle, url=url, access=access)
        reply = await self.authority.resolve(self.registration, request)
        self.presigned.append(reply)
        return reply.error is None

    async def _run_transfers(self, handle, transfers):
        for transfer in transfers:
            key = urlsplit(transfer.url).path.split("/", 2)[2]  # path style: /<bucket>/<key>
            local = None if self.data_dir is None else self.data_dir / key
            if transfer.direction is TransferDirection.UPLOAD:  # each file, a folder's one by one
                files = {transfer.url: local}
                if transfer.is_prefix:
                    files = {transfer.url + path.relative_to(local).as_posix(): path for path in local.rglob("*")}
                for url, path in ((url, path) for url, path in files.items() if path.is_file()):
                    if not await self._presigned(handle, url, ObjectAccess.WRITE):
                        return JobState.FAILED, None, ""
                    self.objects[url] = content = path.read_bytes()
                    self.uploaded.setdefault(handle.request_digest, []).append(_uploaded(url, content))
                continue
            if not await self._presigned(handle, transfer.url, ObjectAccess.READ):
                return JobState.FAILED, None, ""
            content = self.objects.get(transfer.url)
            if content is None or hashlib.sha256(content).hexdigest() != transfer.sha256:
                return JobState.FAILED, None, ""
            if local is not None:
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(content)
        return JobState.SUCCEEDED, 0, ""

    async def call(self, request):
        self.requests.append(request)
        reply = {"request_id": request.request_id, "action": request.action}
        action = request.action
        if action is WorkerAction.LOOKUP_PROJECT or action is WorkerAction.LOOKUP:
            pass  # Nothing known yet: a successful null reply.
        elif action is WorkerAction.CHECK_MOUNTS:
            mounts = request.project_spec.container.mounts
            reply["mount_tokens"], reply["mount_errors"] = self._check_mounts(mounts)
        elif action is WorkerAction.PREPARE_PROJECT:
            handle = project_handle(request.project_spec)
            self.states.setdefault(handle, list(self.project_states))
            reply["project_handle"] = handle
        elif action is WorkerAction.GET_PROJECT:
            if self.hold is not None:
                await self.hold.wait()
            states = self.states[request.project_handle]
            state = states.pop(0) if len(states) > 1 else states[0]
            reply["project_snapshot"] = self._project(request.project_handle, state)
        elif action in (WorkerAction.CLOSE_PROJECT, WorkerAction.CANCEL_PROJECT):
            stopped = ProjectState.CLOSED if action is WorkerAction.CLOSE_PROJECT else ProjectState.CANCELLED
            self.states[request.project_handle] = [stopped]
            reply["project_snapshot"] = self._project(request.project_handle, stopped)
        elif action is WorkerAction.SUBMIT:
            handle = job_handle(request.spec)
            self.outcomes[handle.request_digest] = await self._run(handle, request.spec)
            reply["handle"] = handle
        elif action is WorkerAction.ADMISSION:
            reply["admission"] = JobAdmission(handle=request.handle, state=JobAdmissionState.ACCEPTED)
        elif action in (WorkerAction.GET, WorkerAction.RESULT):
            state, exit_code, _ = self.outcomes[request.handle.request_digest]
            error = None if state is JobState.SUCCEEDED else ProviderError("job_failed", "Job failed").info
            if action is WorkerAction.GET:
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
            else:
                artifacts = tuple(self.uploaded.get(request.handle.request_digest, ()))
                reply["result"] = JobResult(
                    handle=request.handle, state=state, exit_code=exit_code, error=error, artifacts=artifacts
                )
        elif action is WorkerAction.LOGS:
            _, _, text = self.outcomes[request.handle.request_digest]
            reply["logs"] = JobLogs(handle=request.handle, text=text)
        return WorkerReply(**reply)

    def actions(self):
        return [request.action for request in self.requests]

    def of(self, action):
        return [request for request in self.requests if request.action is action]

    def submitted(self):
        return [request.spec for request in self.of(WorkerAction.SUBMIT)]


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


class RunnerMixin(TemporaryDirectoryMixin):
    def runner(self, worker, *, gear=True, uploads=None, execution=None, **listener_options):
        """A runner on ``worker`` whose gear site is the one under the test's folder (``gear=False``:
        the gateway has no khai-cv config; ``execution``: its gear execution); ``uploads`` (default: into
        the worker's bucket)."""
        self.endpoints = S3EndpointRegistry()
        self.listener = SmokeListener(worker, ObjectUrlSigner(self.endpoints), **listener_options)
        self.config_path = write_gear_config(self.directory, execution)
        cv = KhaiCvToolSettings(config_path=self.config_path, model_store=FakeModelStore) if gear else None

        async def upload(files):
            for url, path in files.items():
                worker.objects[url] = path.read_bytes()

        async def download(files):
            for url, path in files.items():
                path.write_bytes(worker.objects[url])

        config = GpuSmokeConfig(state_dir=self.directory / "smoke")
        return GpuSmokeRunner(
            self.listener,
            self.endpoints,
            config,
            cv=cv,
            uploads=uploads or upload,
            downloads=download,
            timings=FAST,
        )

    @property
    def jobs(self):
        return self.directory / "gears" / "compute" / "jobs"


class GpuSmokeWorkflowTests(RunnerMixin, unittest.IsolatedAsyncioTestCase):
    def test_a_binding_whose_model_the_packaged_catalog_lacks_is_not_the_smoke_tests(self):
        """The gear site reads only the site's stores and gears: a binding of a model the packaged
        catalog does not know (``siglip2-pas`` is a gear image's) must not fail ``unknown_model``."""
        runner = self.runner(ScriptedWorker())
        site = json.loads((self.directory / "site.json").read_text())
        site["bindings"] = [{"id": "pas", "model": "siglip2-pas", "config": {"model": {}}}]
        (self.directory / "site.json").write_text(json.dumps(site))
        loop = asyncio.new_event_loop()
        try:
            gear = runner._gear_site(self.listener.registration, 0, loop)
        finally:
            loop.close()
        self.assertEqual(dict(gear.execution.images), EXECUTION["images"])
        self.assertIsNotNone(gear.context.stores)

    async def run_workflow(self, worker, request=None, **runner_options):
        steps = []
        runner = self.runner(worker, **runner_options)
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            try:
                result = await runner.run(request or smoke_request(), steps.append)
            except (ProviderError, ConflictError) as error:
                result = error
        return result, steps, "\n".join(logs.output)

    async def test_every_gear_container_sees_the_downloaded_model_and_the_gpu_image_reaches_the_gateway(self):
        worker = ScriptedWorker()

        result, steps, logs = await self.run_workflow(worker)

        run_id = worker.of(WorkerAction.PREPARE_PROJECT)[0].project_spec.key.project_id.split(".")[0]
        model = self.directory / "models" / "ngc/nvidia/tao/pretrained_classification/mobilenet_v2" / MODEL_FILE
        fractal = self.jobs / "gpu-smoke" / run_id / "fractal.png"
        self.assertEqual((result.worker_id, result.sharing, result.images), ("gpu-1", "mounts", ("pytorch", "data_services")))
        self.assertEqual(result.model_files, {str(model): MODEL_SHA256})
        self.assertEqual((result.fractal, result.fractal_bytes, result.fractal_sha256), (fractal, IMAGE_BYTES, IMAGE_SHA256))
        self.assertIsNone(result.transfers_url)
        self.assertEqual(self.listener.waits[0], (None, 60))
        self.assertEqual(list(self.endpoints.endpoints()), [])  # no bucket: no credentials registered

        # The worker was asked once about the gear's folders, then a container of each image opened.
        (check,) = worker.of(WorkerAction.CHECK_MOUNTS)
        describes = self.jobs.parent / "describe-jobs"  # the describe Jobs' folders, beside the Job folders
        folders = [str(self.jobs), str(describes), str(self.directory / "data"), str(self.directory / "models")]
        self.assertEqual([mount.source for mount in check.project_spec.container.mounts], folders)
        projects = {request.project_spec.key.project_id: request.project_spec for request in worker.of(WorkerAction.PREPARE_PROJECT)}
        self.assertEqual(set(projects), {f"{run_id}.pytorch.1", f"{run_id}.data_services.1", "r1.data_services.1"})
        container = projects[f"{run_id}.data_services.1"].container
        self.assertEqual((container.image, container.argv, container.resources.gpu_devices), (DATA_SERVICES, ("khai-op", "idle"), ("all",)))
        # Each container hashed the model file where its models store is mounted; the fractal ran where
        # the gear trains, into the shared Job folders.
        inside = f"/khai/models/ngc/nvidia/tao/pretrained_classification/mobilenet_v2/{MODEL_FILE}"
        model_jobs = [spec for spec in worker.submitted() if spec.container.argv[0] == "sha256sum"]
        (probe,) = [spec for spec in worker.submitted() if spec.container.argv[0] == "khai-op"]
        (render,) = [spec for spec in worker.submitted() if spec.container.argv[0] == "python"]
        self.assertEqual({spec.key.execution.project_id: spec.container.argv for spec in model_jobs}, {f"{run_id}.pytorch.1": ("sha256sum", inside), f"{run_id}.data_services.1": ("sha256sum", inside)})
        # khai-op probed the dataset as a gear Job of the data stack's image, on the shared folders
        self.assertEqual((probe.key.execution.project_id, probe.container.argv[1]), ("r1.data_services.1", "run"))
        request = json.loads((self.jobs / probe.key.execution.job_id / "job.json").read_text())
        self.assertEqual(request["payload"]["options"]["uri"], f"/khai/data/gpu-smoke/{run_id}")
        self.assertEqual(render.key.execution.project_id, f"{run_id}.pytorch.1")
        self.assertEqual(render.container.argv[:2], ("python", "-c"))
        self.assertEqual(render.container.argv[3], f"/khai/jobs/gpu-smoke/{run_id}/fractal.png")
        self.assertEqual(set(worker.actions()[-2:]), {WorkerAction.CLOSE_PROJECT})

        for expected in (
            "waiting up to 60 s for a worker to be registered",
            "worker gpu-1 (target gpu-1) is registered",
            f"downloading {DEFAULT_MODEL_URI} into the models store",
            f"the gateway holds {model} (SHA-256 {MODEL_SHA256})",
            "the worker shares every gear folder with the gateway: the containers mount them as they are",
            "the 2 containers are ready",
            f"the pytorch container sees {inside}: SHA-256 matches the gateway's",
            f"the data_services container sees {inside}: SHA-256 matches the gateway's",
            f"probing the 6 images of {self.directory / 'data' / 'gpu-smoke' / run_id} with khai-op in a data_services container",
            "khai-op found the 6 images (image_folder); its report reached the gateway",
            "fractal Job succeeded (exit code 0)",
            "Job output 'rendered 1536x1024 Mandelbrot on GPU'",
            "Job output 'saved fractal.png\\x1b[31m'",  # escaped, not raw
            f"the gateway reads {fractal}: {IMAGE_BYTES} bytes, SHA-256 {IMAGE_SHA256}",
            "closing the containers",
        ):
            self.assertIn(expected, steps)
            self.assertIn(f"GPU smoke test {run_id}: {expected}", logs)

    async def test_with_a_bucket_the_worker_also_downloads_a_probe_object_with_a_url_the_gateway_signed(self):
        worker = ScriptedWorker()

        result, steps, logs = await self.run_workflow(worker, smoke_request(storage=s3_config(S3)))

        run_id = result.fractal.parent.name
        prefix = f"https://s3.example.invalid/smoke-bucket/khai-gpu-smoke/{run_id}/"
        self.assertEqual(result.transfers_url, prefix)
        registered = [endpoint.describe() for endpoint in self.endpoints.endpoints()]
        self.assertEqual(registered[0]["endpoint_url"], "https://s3.example.invalid")
        (probe,) = [spec for spec in worker.submitted() if spec.container is None]
        (download,) = probe.pre_transfers
        self.assertTrue(download.url.startswith(f"{prefix}khai-probe/"))
        self.assertEqual(download.sha256, hashlib.sha256(worker.objects[download.url]).hexdigest())
        (signed,) = worker.presigned
        self.assertEqual(signed.method, "GET")
        self.assertEqual(urlsplit(signed.url)[1:3], ("s3.example.invalid", urlsplit(download.url).path))
        sent = json.dumps([request.to_dict() for request in worker.requests])
        self.assertNotIn("host-secret", sent + signed.url + logs + "\n".join(steps))
        self.assertIn("the worker downloaded the probe object; its size and SHA-256 match", steps)

    async def test_a_probe_the_worker_cannot_download_fails_the_test_and_cancels_the_containers(self):
        worker = ScriptedWorker()

        async def lost(files):  # the objects never reach the bucket
            pass

        runner = self.runner(worker, uploads=lost)
        with self.assertLogs("uvicorn.error"), self.assertRaises(ProviderError) as caught:
            await runner.run(smoke_request(storage=s3_config(S3)), lambda message: None)

        self.assertEqual(caught.exception.code, "gpu_smoke_transfers_failed")
        self.assertEqual(set(worker.actions()[-2:]), {WorkerAction.CANCEL_PROJECT})

    async def test_a_worker_seeing_other_folders_is_refused_before_any_container_opens(self):
        worker = ScriptedWorker(answers={str(self.directory / "data"): "mount_source_not_allowed"})

        error, steps, _ = await self.run_workflow(worker)

        self.assertEqual(error.code, "worker_files_unshared")
        self.assertIn(f"{self.directory / 'data'}: outside the worker's allowed mount roots", error.info.message)
        self.assertEqual(len(worker.of(WorkerAction.CHECK_MOUNTS)), 1)  # checked once
        self.assertNotIn(WorkerAction.PREPARE_PROJECT, worker.actions())

    async def test_a_worker_on_another_machine_gets_the_model_and_returns_the_gpu_image_through_s3(self):
        folders = (self.jobs, self.jobs.parent / "describe-jobs", self.directory / "data", self.directory / "models")
        worker = ScriptedWorker(answers={str(folder): "mount_source_not_allowed" for folder in folders})
        worker.data_dir = self.directory / "worker"
        gear = "https://s3.example.invalid/smoke-bucket/khai-gear/"

        result, steps, logs = await self.run_workflow(
            worker, smoke_request(storage=s3_config(S3)), execution={**EXECUTION, "transfers_url": gear}
        )

        run_id = result.fractal.parent.name
        self.assertEqual((result.sharing, result.fractal_bytes, result.fractal_sha256), ("transfers", IMAGE_BYTES, IMAGE_SHA256))
        self.assertEqual(result.fractal, self.jobs / "gpu-smoke" / run_id / "fractal.png")
        model = f"models/ngc/nvidia/tao/pretrained_classification/mobilenet_v2/{MODEL_FILE}"
        self.assertEqual((worker.data_dir / "khai-gear" / model).read_bytes(), MODEL_CONTENT)
        specs = worker.submitted()
        model_delivery, dataset_delivery = [spec for spec in specs if spec.key.execution.job_id.startswith("deliver-")]
        self.assertEqual([transfer.url for transfer in model_delivery.pre_transfers], [f"{gear}{model}"])
        # khai-op probed the dataset over S3: delivered as its content tree, its outputs published by content
        tree = {transfer.url.split("/trees/")[1].split("/")[0] for transfer in dataset_delivery.pre_transfers}
        self.assertEqual((len(dataset_delivery.pre_transfers), len(tree)), (6, 1))
        (probe,) = [spec for spec in specs if spec.container is not None and spec.container.argv[0] == "bash"]
        self.assertEqual(probe.container.argv[:2] + probe.container.argv[8:10], ("bash", "-c", "khai-op", "run"))
        self.assertTrue(any(url.startswith(f"{gear}jobs/{probe.key.execution.job_id}/publish/") for url in worker.objects))
        self.assertTrue(any(url.startswith(f"{gear}jobs/{probe.key.execution.job_id}/report/") for url in worker.objects))
        self.assertIn("khai-op found the 6 images (image_folder); its report reached the gateway", steps)
        commands = {spec.container.argv[0]: spec for spec in specs if spec.container is not None}
        self.assertEqual(commands["sha256sum"].container.argv, ("sha256sum", f"/khai/data/khai-gear/{model}"))
        render = commands["python"]
        self.assertEqual((render.container.mounts, render.container.data_dir_mount), ((), "/khai/data"))
        self.assertEqual(render.container.argv[3], f"/khai/data/khai-gear/jobs/gpu-smoke/{run_id}/fractal.png")
        (upload,) = render.post_transfers
        self.assertEqual(upload.url, f"{gear}jobs/gpu-smoke/{run_id}/fractal.png")
        self.assertIn(f"the worker shares none of the gear's folders but moves objects at {gear}: the files go there", steps)
        sent = json.dumps([request.to_dict() for request in worker.requests])
        self.assertNotIn("host-secret", sent + logs + "\n".join(steps))

    async def test_a_container_that_cannot_read_the_model_fails_the_test(self):
        error, _, _ = await self.run_workflow(ScriptedWorker(unreadable=True))
        self.assertEqual(error.code, "gpu_smoke_file_unseen")

    async def test_a_container_reading_another_file_fails_the_checksum(self):
        worker = ScriptedWorker(digest="f" * 64)

        error, _, _ = await self.run_workflow(worker)

        self.assertEqual(error.code, "gpu_smoke_checksum_mismatch")
        self.assertEqual(set(worker.actions()[-2:]), {WorkerAction.CANCEL_PROJECT})

    async def test_a_failed_fractal_job_fails_the_test_and_cancels_the_containers(self):
        worker = ScriptedWorker(exit_code=3)

        error, steps, _ = await self.run_workflow(worker)

        self.assertEqual(error.code, "gpu_smoke_job_failed")
        self.assertIn("fractal Job failed (exit code 3)", steps)
        self.assertEqual(steps[-1], "cancelling the containers")
        self.assertEqual(set(worker.actions()[-2:]), {WorkerAction.CANCEL_PROJECT})

    async def test_a_container_that_never_becomes_ready_fails_the_test(self):
        worker = ScriptedWorker(project_states=(ProjectState.FAILED,))

        error, steps, _ = await self.run_workflow(worker)

        self.assertEqual((error.code, error.info.details["error"]), ("project_not_ready", "image_pull_failed"))
        self.assertNotIn(WorkerAction.SUBMIT, worker.actions())
        self.assertEqual(steps[-1], "cancelling the containers")

    async def test_a_named_worker_is_waited_for_by_its_id(self):
        result, steps, _ = await self.run_workflow(ScriptedWorker(), smoke_request(worker_id="gpu-1", wait_seconds=5))
        self.assertEqual(result.worker_id, "gpu-1")
        self.assertEqual(self.listener.waits[0], ("gpu-1", 5))
        self.assertEqual(steps[0], "waiting up to 5 s for worker gpu-1 to be registered")

    async def test_no_registered_worker_fails_without_touching_any_worker(self):
        worker = ScriptedWorker()
        for request, options, message in (
            (smoke_request(), {"registered": False}, "A worker was not registered within 60 s"),
            (smoke_request(worker_id="gpu-9"), {}, "Worker gpu-9 was not registered within 60 s"),
        ):
            with self.subTest(message=message):
                with self.assertRaises(ProviderError) as caught:
                    await self.runner(worker, **options).run(request, lambda message: None)
                self.assertEqual(caught.exception.code, "gpu_smoke_no_worker")
                self.assertEqual(caught.exception.info.message, message)
        self.assertEqual(worker.requests, [])

    async def test_without_the_gear_config_the_test_is_refused_before_any_worker_command(self):
        worker = ScriptedWorker()
        with self.assertRaises(CapabilityError) as caught:
            await self.runner(worker, gear=False).run(smoke_request(), lambda message: None)
        self.assertEqual(caught.exception.code, "gpu_smoke_needs_gear_site")
        self.assertEqual(worker.requests, [])


class GpuSmokeRunTests(RunnerMixin, unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def until_the_worker_reports_a_project_state(worker, containers=1):
        """Until the worker was asked the state of ``containers`` containers."""

        async def project_state_requested():
            while len({request.project_handle for request in worker.of(WorkerAction.GET_PROJECT)}) < containers:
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
        self.assertEqual((result["worker_id"], result["sharing"]), ("gpu-1", "mounts"))
        self.assertEqual(result["images"], ["pytorch", "data_services"])
        self.assertEqual(list(result["model_files"].values()), [MODEL_SHA256])
        self.assertEqual((result["fractal_bytes"], result["fractal_sha256"]), (IMAGE_BYTES, IMAGE_SHA256))
        self.assertTrue(result["fractal_path"].endswith("/fractal.png"))
        self.assertIsNone(result["transfers_url"])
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

    async def test_leaving_the_stream_while_the_images_are_pulled_cancels_the_containers(self):
        worker = ScriptedWorker(project_states=(ProjectState.PULLING,))  # pulls until cancelled
        runner = self.runner(worker)
        run = runner.start(smoke_request())

        with self.assertLogs("uvicorn.error") as logs:
            stream = run.events()
            await anext(stream)
            await self.until_the_worker_reports_a_project_state(worker, containers=2)  # both pulling
            await stream.aclose()
            await asyncio.wait_for(runner.close(), 5)

            async def both_cancelled():
                while len(worker.of(WorkerAction.CANCEL_PROJECT)) < 2:
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(both_cancelled(), 5)

        self.assertTrue(run.finished)
        self.assertNotIn(WorkerAction.CLOSE_PROJECT, worker.actions())
        self.assertNotIn(WorkerAction.SUBMIT, worker.actions())
        self.assertIn("GPU smoke test cancelled", "\n".join(logs.output))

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
        client = self.build(self.runner(ScriptedWorker()), self.listener)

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
        self.assertTrue(events[-2][1]["transfers_url"].startswith("https://s3.example.invalid/smoke-bucket/"))
        self.assertNotIn("host-secret", text)

    def test_a_request_without_a_bucket_runs_the_gear_check_alone(self):
        client = self.build(self.runner(ScriptedWorker()), self.listener)

        with self.assertLogs("uvicorn.error"), client.stream(
            "POST", "/v1/smoke-tests/gpu", json={"worker_id": "gpu-1", "model_uri": DEFAULT_MODEL_URI}
        ) as response:
            events = parse_sse("".join(response.iter_text()))

        self.assertEqual(events[-1][1]["status"], "passed")
        self.assertIsNone(events[-2][1]["transfers_url"])

    def test_invalid_requests_are_refused_before_the_stream_opens(self):
        client = self.build(self.runner(ScriptedWorker()), self.listener)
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
        runner = self.runner(ScriptedWorker())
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
                "sharing": "mounts",
                "model_files": {"/m/model.hdf5": "b" * 64},
                "images": ["pytorch", "data_services"],
                "fractal_path": "/j/fractal.png",
                "fractal_bytes": 5,
                "fractal_sha256": "a" * 64,
                "transfers_url": None,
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
                "passed: worker gpu-1 shares the gear's folders (mounts); the containers of pytorch, "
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
        result = {**self.PASSED[1][1], "sharing": "transfers"}
        client = FakeSmokeClient((self.PASSED[0], ("result", result), self.PASSED[2]))

        code, out, _ = self.run_command(client)

        self.assertEqual(code, 0)
        self.assertTrue(out.splitlines()[-1].startswith("passed: worker gpu-1 gets the gear's files through S3 (transfers);"))

    def test_a_bucket_is_sent_whole_and_its_secret_never_printed(self):
        result = {**self.PASSED[1][1], "transfers_url": "https://s3.example.invalid/smoke-bucket/k/"}
        client = FakeSmokeClient((self.PASSED[0], ("result", result), self.PASSED[2]))

        code, out, err = self.run_command(client, *S3_FLAGS, "--s3-region", "eu-west-1", "--model-uri", "ngc://o/m:v")

        self.assertEqual(code, 0)
        self.assertIn("it moves objects at https://s3.example.invalid/smoke-bucket/k/", out)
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
    """The gateway's object uploads and downloads (the transfers checks, gear Jobs over S3): its own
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
        self.assertIsNotNone(runner._uploads)
        self.assertIsNotNone(runner._downloads)
        self.assertIsNone(runner._cv)  # no khai-cv config: a run is refused with the reason

    def test_no_runner_without_the_worker_listener(self):
        code, call = self.serve({"KHAI_WORKER_LISTENER_ENABLED": "false"})
        listener, runner = call.kwargs["worker_listener"], call.kwargs["gpu_smoke"]
        self.assertEqual((code, listener, runner), (0, None, None))
        self.assertIsNotNone(call.kwargs["storage_endpoints"])


if __name__ == "__main__":
    unittest.main()
