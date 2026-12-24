# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A gear site's Jobs (``khai.harness.cv.gear_session.GearSite``) over a fake ComputeController whose
worker runs each Job on the mounted folders, or with its transfers through a fake S3 bucket into its
data directory (the controller's own wait and dispatch retry, its Project generations and plan close /
cancel): the containers a session opens once it is known how the worker gets the site's files, and the
Job client on them."""

import asyncio
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import threading
import time
import unittest
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest import mock

from khai.core.contracts.compute_projects import ProjectState, project_handle, project_key
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.contracts.jobs import TransferDirection, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import MOUNT_CHECK_FILE
from khai.core.cv.container import JobState, Stage
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import (
    ConflictError,
    ErrorCategory,
    ErrorInfo,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.gear_session import (
    _SHARING_LOCK,
    LOST_SUBMISSION_SECONDS,
    PACK_SCRIPT,
    UNCONFIRMED_FILE,
    GearSite,
    SessionCancel,
    _object_key,
    _plan_project,
    _unpack,
)
from khai.harness.cv.loop.session import GearExecution
from khai.harness.cv.runner.operations import (
    Job,
    OperationClient,
    OperationFailed,
    OperationScope,
    Submission,
    job_execution,
    job_id,
    job_usage,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.stores import ContainerPaths, Stores
from khai.harness.cv.vlm_check import (
    EXIT_BUSY,
    EXIT_UNREACHABLE,
    VLM_CHECK_BASE_URL,
    VLM_CHECK_KEY_ENV,
    VLM_CHECK_MODEL,
    VLM_CHECK_RUN,
    VLM_PROBE,
)
from khai.integrations.compute.backends.registered import ComputeTimings, RegisteredCompute
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.workers.transfers import WorkerTransfers
from khai.integrations.storage.s3_urls import parse_object_url

PYTORCH = "registry.example/tao-pytorch@sha256:" + "a" * 64
DATA_SERVICES = "registry.example/tao-data-services@sha256:" + "b" * 64
SCOPE = AccessScope(user_id="worker-user", workspace_id="worker-space")
TARGET = "gpu-server"
FAST = ComputeTimings(
    poll_seconds=0.01, project_ready_seconds=2, worker_wait_seconds=1, submit_seconds=2, reconnect_seconds=0
)
PAYLOAD = {"contract_version": 1, "operation": "probe", "model": "", "pack": "", "checkpoint": ""}
PAYLOAD |= {"config": {}, "output": ".", "options": {"uri": "s3://data/proxy"}}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class FakeWorker:
    """The worker's plugin as the gear site reaches it: its registration, its mount check, which reads
    each source's check file on this machine unless ``answers`` says what it reads there (another
    machine's folder) or why it cannot mount it (an error code), and its readiness check, which answers
    ``readiness`` (image -> failed check -> reason) and ``free_bytes`` (or raises ``readiness_error``)."""

    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    answers: dict = field(default_factory=dict)
    asked: list = field(default_factory=list)
    delay: float = 0.0  # seconds between being asked and reading the check files
    worker_id: str = TARGET
    readiness: dict = field(default_factory=dict)
    free_bytes: int = 500 * 10**9
    readiness_error: Exception | None = None
    readiness_asked: list = field(default_factory=list)
    registered: bool = True
    machine_id: str | None = None  # the machine it registered with (None: it named none)

    @property
    def listener(self):
        return self

    async def wait_for_worker(self, worker_id, timeout_seconds):
        if not self.registered:
            raise ProviderError("worker_connection_unavailable", "The worker is not connected")
        return WorkerRegistration(
            worker_id=worker_id,
            instance_id=self.instance_id,
            scope=SCOPE,
            target_id=TARGET,
            machine_id=self.machine_id,
        )

    async def check_readiness(self, spec):
        self.readiness_asked.append(spec)
        if self.readiness_error is not None:
            raise self.readiness_error
        return dict(self.readiness.get(spec.container.image, {})), self.free_bytes

    async def check_mounts(self, spec):
        mounts = spec.container.mounts
        self.asked.append(mounts)
        await asyncio.sleep(self.delay)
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


@dataclass
class FakeJob:
    spec: object
    state: ComputeState = ComputeState.RUNNING
    exit_code: int | None = None
    error: ErrorInfo | None = None
    artifacts: list = field(default_factory=list)  # the objects its transfers uploaded, as its result says


@dataclass
class FakeProject:
    spec: object
    state: ProjectState = ProjectState.READY
    error: ErrorInfo | None = None
    stop_reason: str | None = None


def failed(code, exit_code=1):
    """A Job's end as the worker reports a failure: its state, exit code and error."""
    return ComputeState.FAILED, exit_code, ErrorInfo(code=code, message=code, category=ErrorCategory.PROVIDER)


@dataclass
class FakeController:
    """A ComputeController whose worker runs each Job at once: its transfers between ``bucket`` (object
    URL -> content) and its ``data_dir`` (at each URL's key), its container on the mounted Job folder or
    in the data directory, ending as ``outcome`` says (``succeed`` writes the Job's outputs, ``op_error``
    a failed op's ``result.json``)."""

    bucket: dict = field(default_factory=dict)
    data_dir: Path | None = None
    extra_outputs: int = 0  # more output objects a Job writes
    usage: dict = field(default_factory=lambda: {"gpu_seconds": 12.5, "wall_seconds": 12.5})  # its result's
    scope: object = SCOPE
    plugins: dict = field(default_factory=lambda: {TARGET: FakeWorker()})
    outcome: str = "succeed"
    capacity: int | None = None  # the worker's open Projects at most
    busy: int = 0  # submits refused as not dispatched before one is accepted
    uncertain: bool = False
    hold: bool = False  # container Jobs stay running
    reject: int = 0  # submits rejected after their submission key was recorded (lookup finds none)
    used_keys: dict = field(default_factory=dict)  # submission key -> Job key: one per key, as the journal
    projects: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    mounted_requests: list = field(default_factory=list)
    vlm_exit: int = 0  # how the VLM check's probe ends (``vlm_check``: 0 answered, else its exit code)
    vlm_checks: list = field(default_factory=list)  # the containers of the VLM check's Jobs

    async def prepare_project(self, spec):
        self.calls.append(("prepare_project", spec.key.project_id))
        handle = project_handle(spec)
        open_projects = sum(not project.state.terminal for project in self.projects.values())
        if handle not in self.projects and self.capacity is not None and open_projects >= self.capacity:
            raise ConflictError("worker_project_capacity", "Close a Project before preparing another")
        self.projects.setdefault(handle, FakeProject(spec))
        return handle

    async def lookup_project(self, key):
        return next((handle for handle in self.projects if handle.key == key), None)

    async def get_project(self, handle):
        return self.projects[handle]

    async def close_project(self, handle):
        self.calls.append(("close_project", handle.key.project_id))
        if any(not job.state.terminal for job in self._jobs_of(handle)):
            raise ConflictError("project_has_active_job", "Cannot close a Project with active Jobs")
        self.projects[handle].state = ProjectState.CLOSED
        return self.projects[handle]

    async def cancel_project(self, handle):
        self.calls.append(("cancel_project", handle.key.project_id))
        self.projects[handle].state = ProjectState.CANCELLED
        for job in self._jobs_of(handle):
            if not job.state.terminal:
                job.state, job.exit_code = ComputeState.CANCELLED, 137
        return self.projects[handle]

    async def submit(self, spec):
        if self.busy:
            self.busy -= 1
            raise ConflictError(
                "project_job_busy", "busy", {"request_admission": "not_dispatched"}, retryable=True
            )
        handle = job_handle(spec)
        if handle in self.jobs:
            return handle
        if self.used_keys.setdefault(spec.submission_key, spec.key) != spec.key:
            raise ConflictError("submission_key_conflict", "The submission key names another Job")
        if self.reject:
            self.reject -= 1
            raise ProviderError("job_rejected", "rejected")
        self.calls.append(("submit", spec.key.execution.job_id))
        project = next(p for h, p in self.projects.items() if h.key == project_key(spec.key))
        if project.state is not ProjectState.READY:
            raise ConflictError("project_not_ready", "Project container is not running")
        self.jobs[handle] = job = FakeJob(spec)
        if not self.hold:
            self._run(job)
        return handle

    async def _open_plan_projects(self, plan_id):
        handles = sorted(
            (handle for handle in self.projects if handle.key.plan_id == plan_id),
            key=lambda handle: handle.key.project_id,
        )
        return [handle for handle in handles if not self.projects[handle].state.terminal]

    # the real controller's methods over this fake's Projects and Jobs
    wait_project_ready = ComputeController.wait_project_ready
    open_project = ComputeController.open_project
    prepare_open = ComputeController.prepare_open
    newest_generation = ComputeController.newest_generation
    submit_when_dispatched = ComputeController.submit_when_dispatched
    start_job = ComputeController.start_job
    submit_open = ComputeController.submit_open
    find_job = ComputeController.find_job
    cancel_generations = ComputeController.cancel_generations
    close_plan = ComputeController.close_plan
    cancel_plan = ComputeController.cancel_plan
    _generations = ComputeController._generations
    _close_or_cancel = ComputeController._close_or_cancel

    async def lookup(self, key, submission_key):
        if self.uncertain:
            raise ConflictError("job_submission_unknown", "Reconcile the previous submission attempt")
        return next((h for h in self.jobs if h.key == key and h.submission_key == submission_key), None)

    async def get(self, handle):
        return self.jobs[handle]

    async def result(self, handle):
        return SimpleNamespace(artifacts=tuple(self.jobs[handle].artifacts))

    async def logs(self, handle, *, tail, max_bytes):
        return SimpleNamespace(text="loading model\nTraceback: boom\napi_key=sk-secretsecret12345\n")

    def _jobs_of(self, handle):
        return [job for job in self.jobs.values() if project_key(job.spec.key) == handle.key]

    def _run(self, job):
        """Run the Job's phases in order, as the worker does, the first failure ending it: its pre
        transfers, its container, its post transfers."""
        spec = job.spec
        ended = (
            self._transfer(spec.pre_transfers, job.artifacts)
            or self._container(spec.container)
            or self._transfer(spec.post_transfers, job.artifacts)
        )
        job.state, job.exit_code, job.error = ended or (ComputeState.SUCCEEDED, 0, None)

    def _transfer(self, transfers, uploaded):
        """Move each object between ``bucket`` and ``data_dir``, at its URL's key, each upload added to
        ``uploaded``; the failure that ends the Job, or None."""
        for transfer in transfers:
            local = self.data_dir / parse_object_url(transfer.url).key
            if transfer.direction is TransferDirection.DOWNLOAD:
                content = self.bucket.get(transfer.url)
                if content is None or transfer.sha256 not in (None, sha256(content)):
                    return failed("transfer_failed")
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(content)
                continue
            if transfer.is_prefix and local.is_dir():
                files = {transfer.url + path.relative_to(local).as_posix(): path for path in local.rglob("*")}
            elif local.is_file():
                files = {transfer.url: local}
            else:
                return failed("worker_path_unavailable")
            for url, path in files.items():
                if path.is_file():
                    self.bucket[url] = content = path.read_bytes()
                    uploaded.append(SimpleNamespace(uri=url, sha256=sha256(content), size_bytes=len(content)))
        return None

    def _container(self, container):
        """Read the Job's request where the container sees its folder, check its inputs are there and
        end as ``outcome`` says; the failure that ends the Job, or None."""
        if container is None:
            return None
        if container.argv[:2] == ("python3", "-c"):  # the VLM check's probe
            self.vlm_checks.append(container)
            if self.vlm_exit:
                error = ErrorInfo(
                    code="container_exit", message=f"exited {self.vlm_exit}", category=ErrorCategory.PROVIDER
                )
                return ComputeState.FAILED, self.vlm_exit, error
            return None
        host = self._host(container)
        packed = container.argv[:3] == ("bash", "-c", PACK_SCRIPT)  # over S3: khai-op, then outputs packed
        command = container.argv[7:] if packed else container.argv
        argv = dict(zip(command[2::2], command[3::2]))
        request = json.loads(host(argv["--job"]).read_text())
        self.mounted_requests.append(request)
        if any(not (host(argv["--inputs"]) / ref["sha256"]).is_file() for ref in request.get("inputs", [])):
            return failed("input_missing")
        if self.outcome in ("fail", "cancelled"):
            code = 20 if self.outcome == "fail" else 10
            return ComputeState.FAILED, code, ErrorInfo(
                code="container_exit", message=f"exited {code}", category=ErrorCategory.PROVIDER
            )
        outputs = host(argv["--outputs"])
        outputs.mkdir(parents=True, exist_ok=True)
        if self.outcome == "op_error":
            error = {"code": "dataset", "message": "no images", "category": "validation", "retryable": False}
            (outputs / "result.json").write_text(json.dumps({"status": "failed", "error": error}))
            return failed("container_exit", 2)
        report = json.dumps({"reachable": True}).encode()
        result = {"contract_version": 1, "operation": request["operation"], "model": "", "task_profile": ""}
        result = json.dumps(
            {**result, "status": "succeeded", "report": "report.json", "usage": self.usage}
        ).encode()
        files = {"report.json": report, "result.json": result}
        files |= {f"objects/{n:04d}": f"object {n}".encode() for n in range(self.extra_outputs)}
        entries = [
            {"path": n, "sha256": sha256(d), "schema": "json", "size": len(d)} for n, d in files.items()
        ]
        files["manifest.json"] = json.dumps({"files": entries}).encode()
        for name, data in files.items():
            (outputs / name).parent.mkdir(parents=True, exist_ok=True)
            (outputs / name).write_bytes(data)
        if packed:  # the real script, khai-op standing in as `true`
            folders = [str(host(path)) for path in container.argv[4:6]]
            packing = ["bash", "-c", PACK_SCRIPT, "khai-pack", *folders, container.argv[6], "true"]
            subprocess.run(packing, check=True)
        return None

    def _host(self, container):
        """The host path of a container path: in ``data_dir`` where the container mounts it
        (``data_dir_mount``), else through its read-write mount (the Job folders)."""
        if container.data_dir_mount is not None:
            return lambda path: self.data_dir / PurePosixPath(path).relative_to(container.data_dir_mount)
        jobs = next(mount for mount in container.mounts if not mount.read_only)
        return lambda path: Path(jobs.source) / PurePosixPath(path).relative_to(jobs.target)


class LoopThread:
    """An event loop on its own thread, standing in for the gateway's."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


def request(operation="probe", plan_id="plan-a", project_id="r1", key="k" * 64, **options):
    return {
        "operation": operation,
        "payload_type": "khai.cv.operation",
        "payload": {**PAYLOAD, "operation": operation, **({"options": options} if options else {})},
        "plan_id": plan_id,
        "project_id": project_id,
        "run_id": "default",
        "step_id": f"planning.{operation}",
        "stage": "planning",
        "idempotency_key": key,
        "inputs": [],
    }


def astra_method(params):
    """A Job's ``gap_analysis`` method: ``astra_attribute`` with ``params`` (its endpoint)."""
    return {"name": "astra_attribute", "params": params}


JOB = job_id(request())
HERE = "a" * 64  # the gateway's machine (``machine_identity``)
IMAGES = GearExecution(
    {"pytorch": PYTORCH, "data_services": DATA_SERVICES}, "pytorch", {"probe": "data_services"}
)


def result_of(site, job):
    return json.loads((site.outputs(job) / "result.json").read_text())


class ComputeBackendTestCase(unittest.TestCase):
    TRANSFERS = "s3://bucket/khai/"

    def setUp(self):
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.directory = Path(holder.name)
        self.bucket = {}  # the S3 bucket: object URL -> content
        self.uploaded = []  # every object URL the gateway uploaded, in order
        self.controller = FakeController(bucket=self.bucket, data_dir=self.directory / "worker")
        self.loop = LoopThread()
        self.addCleanup(self.loop.stop)
        self.compute = self.make_compute()
        self.execution = replace(IMAGES, root=self.directory / "compute")
        self.site = self.make_site(self.compute)

    async def uploads(self, files):
        """The gateway's uploads into the bucket."""
        for url, path in files.items():
            self.bucket[url] = path.read_bytes()
            self.uploaded.append(url)

    async def downloads(self, files):
        """The gateway's downloads from the bucket."""
        for url, path in files.items():
            if url not in self.bucket:
                raise NotFoundError("storage_object_not_found", "The object does not exist")
            path.write_bytes(self.bucket[url])

    def make_compute(self, uploads=None, downloads=None):
        async def connect():
            return self.controller

        compute = RegisteredCompute(connect, FAST, uploads, downloads)
        compute.start(self.loop.loop)
        return compute

    def make_site(self, compute, execution=None):
        execution = execution or self.execution
        return GearSite(CvContext(None), self.directory, compute, execution, self.make_paths())

    def transfers_site(self, uploads=None):
        """A site with the S3 location ``TRANSFERS``, its objects moved by ``uploads`` (default: into the
        bucket) and the gateway's downloads."""
        execution = replace(self.execution, transfers_url=self.TRANSFERS)
        return self.make_site(self.make_compute(uploads or self.uploads, self.downloads), execution)

    def worker(self):
        return self.controller.plugins[TARGET]

    def folders(self):
        return [self.directory / "compute" / "jobs", self.data, self.models]

    def unshare(self):
        """The worker sees none of the site's folders: it runs on another machine."""
        self.worker().answers = {str(folder): "mount_source_not_allowed" for folder in self.folders()}

    def make_paths(self):
        self.data, self.models = self.directory / "datasets", self.directory / "models"
        self.data.mkdir(exist_ok=True)
        self.models.mkdir(exist_ok=True)
        return ContainerPaths.of(
            Stores(self.data, self.models), load_cv_defaults()["packs"]["container"]["roots"]
        )

    def submitted(self, kind="submit"):
        return [name for call, name in self.controller.calls if call == kind]

    def state(self, job=None):
        return self.site.status(job or request()).state


class SubmissionTests(ComputeBackendTestCase):
    def test_a_job_runs_in_its_images_project_on_the_mounted_folders(self):
        path = self.directory / "input"
        path.write_bytes(b"weights")
        job = request("snapshot", location=str(self.data / "pas" / "proxy"))
        self.site.stage(job, {sha256(b"weights"): path})
        self.site.submit(job)

        status = self.site.status(job)
        self.assertEqual((status.state, status.gpu_seconds), (JobState.SUCCEEDED, 12.5))
        self.assertEqual(result_of(self.site, job)["report"], "report.json")
        folder = self.directory / "compute" / "jobs" / JOB
        self.assertEqual(self.site.outputs(job), folder / "outputs")
        self.assertEqual((folder / "inputs" / sha256(b"weights")).stat().st_ino, path.stat().st_ino)
        (sent,) = self.controller.mounted_requests
        self.assertEqual(sent["payload"]["options"]["location"], "/khai/data/pas/proxy")
        (project,) = self.controller.projects.values()
        container = project.spec.container
        self.assertEqual(project.spec.key.project_id, "r1.pytorch.1")
        self.assertEqual(container.argv, ("khai-op", "idle"))
        self.assertIsNone(container.data_dir_mount)
        self.assertEqual(container.docker_options, {"init": True})
        self.assertEqual(
            [(m.source, m.target, m.read_only) for m in container.mounts],
            [
                (str(folder.parent), "/khai/jobs", False),
                (str(self.data), "/khai/data", True),
                (str(self.models), "/khai/models", True),
            ],
        )
        (spec,) = [job.spec for job in self.controller.jobs.values()]
        inside = f"/khai/jobs/{JOB}"
        self.assertEqual(
            spec.container.argv,
            ("khai-op", "run", "--job", f"{inside}/job.json", "--inputs", f"{inside}/inputs")
            + ("--outputs", f"{inside}/outputs"),
        )
        self.assertEqual(spec.submission_key, JOB)

    def test_a_job_whose_method_calls_the_gateways_llm_gets_its_key_as_a_credential(self):
        site = replace(self.site, credentials={"KHAI_LLM_API_KEY": "https://llm.example/v1"})
        astra = {"model": "vlm", "base_url": "https://llm.example/v1/", "api_key_env": "KHAI_LLM_API_KEY"}
        other = {**astra, "api_key_env": "NVIDIA_API_KEY"}
        jobs = {
            "with": request("analyze", key="a" * 64, methods={"gap_analysis": astra_method(astra)}),
            "other": request("analyze", key="b" * 64, methods={"gap_analysis": astra_method(other)}),
            "none": request("analyze", key="c" * 64),
        }
        for job in jobs.values():
            site.submit(job)
            self.assertEqual(site.status(job).state, JobState.SUCCEEDED)
        submitted = self.controller.jobs.values()
        declared = {job.spec.submission_key: job.spec.container.credentials for job in submitted}
        self.assertEqual(
            {name: declared[job_id(job)] for name, job in jobs.items()},
            {"with": ("KHAI_LLM_API_KEY",), "other": (), "none": ()},
        )
        # Only the Job's operation gets it: the image's container declares none.
        projects = self.controller.projects.values()
        self.assertTrue(all(not project.spec.container.credentials for project in projects))

    def test_saved_astra_jobs_must_match_the_current_deft_profile_before_dispatch(self):
        profile = {"model": "plan", "base_url": "https://plan.example/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
        site = replace(self.site, context=replace(self.site.context, vlm_endpoint=profile))
        for changed in ({"model": "chat"}, {"api_key_env": "KHAI_LLM_API_KEY"}, {"base_url": "https://other.example"}):
            params = {**profile, **changed}
            job = request("analyze", key="b" * 64, methods={"gap_analysis": astra_method(params)})
            with self.assertRaises(ValidationError) as refused:
                site.submit(job)
            self.assertEqual(refused.exception.code, "deft_profile_changed")
        self.assertFalse(self.controller.jobs)

    def test_each_gateway_endpoint_key_goes_only_to_the_jobs_that_ask_that_endpoint(self):
        """With the gap analysis' own VLM endpoint, a Job gets the key of the endpoint its method asks;
        a VLM endpoint whose key is empty is not among the credentials, and its Jobs get none."""
        vlm = {"model": "qwen3-vl", "base_url": "http://vlm.local:8000/v1", "api_key_env": "KHAI_VLM_API_KEY"}
        llm = {"model": "gpt", "base_url": "https://llm.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
        both = {"KHAI_LLM_API_KEY": "https://llm.example/v1", "KHAI_VLM_API_KEY": "http://vlm.local:8000/v1"}
        cases = [
            (both, vlm, "d", ("KHAI_VLM_API_KEY",)),
            (both, llm, "e", ("KHAI_LLM_API_KEY",)),
            ({"KHAI_LLM_API_KEY": "https://llm.example/v1"}, vlm, "f", ()),  # the VLM's key is empty
        ]
        for credentials, params, key, expected in cases:
            site = replace(self.site, credentials=credentials)
            job = request("analyze", key=key * 64, methods={"gap_analysis": astra_method(params)})
            site.submit(job)
            submitted = {found.spec.submission_key: found.spec for found in self.controller.jobs.values()}
            self.assertEqual(submitted[job_id(job)].container.credentials, expected)
        # The LLM's key never goes to the VLM endpoint, nor the VLM's to the LLM's.
        swapped = replace(self.site, credentials=both)
        swaps = ({**vlm, "api_key_env": "KHAI_LLM_API_KEY"}, {**llm, "api_key_env": "KHAI_VLM_API_KEY"})
        for params in swaps:
            mixed = request("analyze", key="9" * 64, methods={"gap_analysis": astra_method(params)})
            with self.assertRaises(ValidationError) as raised:
                swapped.submit(mixed)
            self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")

    def test_a_job_that_would_send_the_gateways_key_elsewhere_is_refused_before_it_is_submitted(self):
        site = replace(self.site, credentials={"KHAI_LLM_API_KEY": "https://llm.example/v1"})
        astra = {"model": "vlm", "base_url": "https://other.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
        with self.assertRaises(ValidationError) as raised:
            site.submit(request("analyze", methods={"gap_analysis": astra_method(astra)}))
        self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")
        self.assertEqual(self.submitted(), [])

    def test_a_host_path_outside_the_stores_is_refused_before_the_job_is_submitted(self):
        with self.assertRaises(ValidationError) as raised:
            self.site.submit(request("snapshot", location="/home/someone/data"))
        self.assertEqual(raised.exception.code, "path_outside_stores")
        self.assertEqual(self.submitted(), [])

    def test_a_rejected_job_moved_to_the_next_generation_gets_its_own_submission_key(self):
        self.controller.reject = 1
        with self.assertRaises(ProviderError):
            self.site.submit(request())
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        self.assertEqual(job.spec.submission_key, f"{JOB}.g2")
        self.assertEqual(self.state(), JobState.SUCCEEDED)

    def test_a_busy_worker_is_asked_again_and_a_repeated_submit_is_left_alone(self):
        self.controller.busy = 2
        self.site.submit(request())
        self.site.submit(request())
        self.assertEqual(self.submitted(), [JOB])

    def test_a_job_intended_but_never_accepted_is_unknown_and_submitted_again(self):
        compute_after_restart = self.make_compute()
        lost = ProviderError("lost", "lost")
        with mock.patch.object(FakeController, "submit", side_effect=lost), self.assertRaises(ProviderError):
            self.site.submit(request())
        self.assertTrue((self.directory / f"compute/jobs/{JOB}/job.json").is_file())
        site = self.make_site(compute_after_restart)
        self.assertIsNone(site.status(request()))
        site.submit(request())
        self.assertEqual(site.status(request()).state, JobState.SUCCEEDED)

    def test_an_uncertain_submission_reports_running_and_is_never_repeated(self):
        self.site.submit(request())
        self.controller.uncertain = True
        self.assertEqual(self.state(), JobState.RUNNING)
        self.site.submit(request())
        self.assertEqual(self.submitted(), [JOB])

    def test_an_unknown_job_has_no_status(self):
        self.assertIsNone(self.site.status(request(key="u" * 64)))

    def test_a_project_that_never_becomes_ready_fails_the_submit(self):
        error = ErrorInfo(code="image_pull_failed", message="x", category=ErrorCategory.PROVIDER)

        async def failing(handle):
            return SimpleNamespace(state=ProjectState.FAILED, error=error)

        with mock.patch.object(FakeController, "get_project", side_effect=failing):
            with self.assertRaises(ProviderError) as raised:
                self.site.submit(request())
        self.assertEqual(raised.exception.code, "project_not_ready")
        self.assertIn("image_pull_failed", raised.exception.info.message)


class StatusTests(ComputeBackendTestCase):
    def test_a_failed_job_reports_the_error_and_its_masked_log_tail(self):
        self.controller.outcome = "fail"
        self.site.submit(request())
        status = self.site.status(request())
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("container_exit: exited 20 (exit code 20)", status.error)
        self.assertIn("Traceback: boom", status.error)
        self.assertIn("api_key=[redacted]", status.error)
        self.assertNotIn("sk-secret", status.error)

    def test_khai_ops_cancelled_exit_is_a_cancel(self):
        self.controller.outcome = "cancelled"
        self.site.submit(request())
        self.assertEqual(self.state(), JobState.CANCELLED)

    def test_a_cancel_stops_the_project_counts_once_the_status_says_so_and_states_map(self):
        self.controller.hold = True
        self.site.submit(request())
        self.assertEqual(self.state(), JobState.RUNNING)
        self.site.cancel(request())
        self.assertEqual(self.submitted("cancel_project"), ["r1.data_services.1"])
        self.assertEqual(self.state(), JobState.CANCELLED)
        (job,) = self.controller.jobs.values()
        for compute, expected in (
            (ComputeState.SUBMITTED, JobState.QUEUED),
            (ComputeState.STARTING, JobState.QUEUED),
            (ComputeState.RUNNING, JobState.RUNNING),
            (ComputeState.UNKNOWN, JobState.RUNNING),
            (ComputeState.CANCELLED, JobState.CANCELLED),
        ):
            job.state = compute
            self.assertEqual(self.state(), expected, compute)


class LostJobTests(ComputeBackendTestCase):
    def test_a_job_its_restarted_worker_lost_fails_with_a_retryable_code_not_running_forever(self):
        """A restarted worker that cannot say what came of a Job reports it UNKNOWN: it was cut off while
        it ran, while it was started or while its files moved. The Job is lost, its status failed with
        one code (a step runs it again); any other UNKNOWN stays running."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        job.state = ComputeState.UNKNOWN
        self.assertEqual(self.state(), JobState.RUNNING)
        for code, state in (
            ("job_completion_unknown", JobState.RUNNING),
            ("job_execution_uncertain", JobState.FAILED),
            ("job_start_uncertain", JobState.FAILED),
            ("job_transfer_uncertain", JobState.FAILED),
        ):
            with self.subTest(code):
                job.error = ErrorInfo(code=code, message="cut off", category=ErrorCategory.PROVIDER)
                status = self.site.status(request())
                lost = "job_execution_uncertain" if state is JobState.FAILED else None
                self.assertEqual((status.state, status.error_code), (state, lost))

    def test_a_job_sent_as_its_worker_went_away_runs_until_it_stays_unconfirmed_then_is_lost(self):
        """The worker restarted while a Job was sent and holds no record of it: the submit is not the
        step's failure, the Job is never sent again, and once its worker leaves it unconfirmed for
        ``LOST_SUBMISSION_SECONDS`` it is lost (the step runs again as a new attempt)."""
        unknown = ConflictError("job_submission_unknown", "Reconcile the previous submission attempt")
        with mock.patch.object(FakeController, "submit_when_dispatched", side_effect=unknown):
            self.site.submit(request())
        self.controller.uncertain = True
        self.assertEqual(self.state(), JobState.RUNNING)
        since = self.directory / f"compute/jobs/{JOB}/{UNCONFIRMED_FILE}"
        first_seen = since.stat().st_mtime - LOST_SUBMISSION_SECONDS
        os.utime(since, (first_seen, first_seen))
        self.site.submit(request())
        self.assertEqual(self.submitted(), [])
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_execution_uncertain"))
        self.assertEqual(since.stat().st_mtime, first_seen)  # asking again does not restart the wait

    def test_a_job_whose_container_died_is_lost_but_one_killed_in_a_live_container_is_killed(self):
        """The worker reports a Job whose container exited (a reboot, a killed container) failed, with
        its Project stopped ``container_failed``: lost. Killed inside a live container (exit code 137:
        the host's OOM killer took the work itself) it is ``job_killed``, not its work's failure; any
        other exit code is the Job's own failure."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        job.state, job.exit_code, job.error = failed("operation_failed", 1)
        self.assertEqual(self.site.status(request()).error_code, None)
        job.state, job.exit_code, job.error = failed("operation_failed", 137)
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_killed"))
        self.assertIn("most likely out of memory", status.error)
        (project,) = self.controller.projects.values()
        project.state, project.stop_reason = ProjectState.FAILED, "container_failed"
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_execution_uncertain"))


    def test_a_job_its_worker_stopped_on_an_accounting_failure_is_not_killed_and_resumes_by_itself(self):
        """The worker stopped every Project when its accounting database failed (their stop reason
        ``accounting_unavailable``; the Job's exit code 137 comes from that stop, not from the host):
        the Job fails with ``worker_accounting_unavailable``, cancelled or failed, so its plan resumes
        by itself."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        (project,) = self.controller.projects.values()
        STOPPED = "worker_accounting_unavailable"
        project.state, project.stop_reason = ProjectState.CANCELLED, "accounting_unavailable"
        job.state, job.exit_code = ComputeState.CANCELLED, 137
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, STOPPED))
        self.assertIn("accounting database was unavailable", status.error)
        job.state, job.exit_code, job.error = failed("operation_failed", 137)
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, STOPPED))
        project.stop_reason = "cancel"  # a Job cancelled for any other reason stays cancelled
        job.state, job.exit_code, job.error = ComputeState.CANCELLED, 137, None
        self.assertEqual(self.site.status(request()).state, JobState.CANCELLED)

    def test_a_job_its_worker_stopped_on_the_gpu_allowance_is_cancelled_by_the_budget_not_killed(self):
        """QAA-165: the worker stops a Project once it used the session's GPU-hour allowance (its stop
        reason ``budget_exhausted``; the Job's exit code 137 comes from that stop): the Job is cancelled
        with the budget's stop cause, so its run stops on the budget and keeps what it completed, instead
        of failing with ``job_killed`` (free memory, then resume)."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        (project,) = self.controller.projects.values()
        project.state, project.stop_reason = ProjectState.CANCELLED, "budget_exhausted"
        for job.state, job.exit_code, job.error in ((ComputeState.CANCELLED, 137, None), failed("x", 137)):
            status = self.site.status(request())
            self.assertEqual((status.state, status.error_code), (JobState.CANCELLED, "budget_exhausted"))
            self.assertIn("GPU-hour allowance", status.error)


class ProjectLifecycleTests(ComputeBackendTestCase):
    def test_each_image_gets_its_own_project_prepared_on_its_first_job(self):
        for number, operation in enumerate(("probe", "profile", "snapshot")):
            self.site.submit(request(operation, key=str(number) * 64))
        images = sorted(p.spec.container.image for p in self.controller.projects.values())
        self.assertEqual(images, sorted([DATA_SERVICES, PYTORCH]))

    def test_closing_a_plan_closes_its_projects_and_cancels_one_still_running(self):
        self.site.submit(request("probe"))
        self.controller.hold = True
        self.site.submit(request("train", key="2" * 64))
        self.site.submit(request("probe", plan_id="plan-b", key="3" * 64))
        self.compute.call(lambda controller: controller.close_plan("plan-a"))
        self.assertEqual(self.submitted("close_project"), ["r1.data_services.1", "r1.pytorch.1"])
        self.assertEqual(self.submitted("cancel_project"), ["r1.pytorch.1"])
        states = {
            (p.spec.key.plan_id, p.spec.key.project_id): p.state for p in self.controller.projects.values()
        }
        self.assertEqual(states["plan-b", "r1.data_services.1"], ProjectState.READY)

    def test_cancelling_a_plan_cancels_its_open_projects(self):
        self.site.submit(request("probe"))
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        self.assertEqual(self.submitted("cancel_project"), ["r1.data_services.1"])

    def test_a_later_stage_of_the_plan_prepares_the_next_generation(self):
        self.site.submit(request("probe"))
        self.compute.call(lambda controller: controller.close_plan("plan-a"))
        self.site.submit(request("probe", key="2" * 64))
        self.assertEqual(self.submitted("prepare_project"), ["r1.data_services.1", "r1.data_services.2"])
        self.assertEqual(self.state(request("probe", key="2" * 64)), JobState.SUCCEEDED)

    def test_closing_a_plan_finds_its_projects_in_the_controllers_journal(self):
        self.site.submit(request("probe"))
        # a new process, whatever images it configures
        self.make_compute().call(lambda controller: controller.close_plan("plan-a"))
        self.assertEqual(self.submitted("close_project"), ["r1.data_services.1"])


class OpenTests(ComputeBackendTestCase):
    """The containers a session opens, once it is known how the worker gets the site's files."""

    def test_a_session_opens_a_container_of_every_image_at_once_once_its_folders_are_shared(self):
        self.assertFalse(self.folders()[0].exists())  # the gateway's Job folders exist before their check
        self.site.open("plan-a", "r1")
        projects = sorted(project.spec.key.project_id for project in self.controller.projects.values())
        self.assertEqual(projects, ["r1.data_services.1", "r1.pytorch.1"])
        (asked,) = self.worker().asked
        self.assertEqual([mount.source for mount in asked], [str(folder) for folder in self.folders()])
        for folder in self.folders():
            token = folder / MOUNT_CHECK_FILE
            self.assertEqual((len(token.read_text()), token.stat().st_mode & 0o777), (64, 0o644))
        self.site.submit(request())
        self.assertEqual(len(self.controller.projects), 2)  # the Job ran in an open container

    def test_a_plan_that_names_its_gpus_gets_containers_and_jobs_with_only_those_gpus(self):
        """``gpu_devices`` (host indexes) become the containers' Docker device IDs, which the container
        numbers 0..n-1 (``CUDA_VISIBLE_DEVICES``); the readiness check asks for the same GPUs."""
        site = replace(self.site, gpu_devices=(4, 5), gpus=2)
        site.preflight("plan-a", "r1")
        for spec in self.worker().readiness_asked:
            self.assertEqual(spec.container.resources.gpu_devices, ("4", "5"))
        site.open("plan-a", "r1")
        site.submit(request())
        containers = [project.spec.container for project in self.controller.projects.values()]
        containers += [job.spec.container for job in self.controller.jobs.values()]
        self.assertEqual(len(containers), 3)
        for container in containers:
            self.assertEqual(container.resources.gpu_devices, ("4", "5"))
            self.assertEqual(container.environment["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_a_plan_that_names_no_gpus_gets_every_gpu_as_before(self):
        self.site.open("plan-a", "r1")
        self.site.submit(request())
        containers = [project.spec.container for project in self.controller.projects.values()]
        containers += [job.spec.container for job in self.controller.jobs.values()]
        for container in containers:
            self.assertEqual(container.resources.gpu_devices, ("all",))
            self.assertNotIn("CUDA_VISIBLE_DEVICES", container.environment)

    def test_opening_logs_the_pinned_reference_and_digest_of_each_image(self):
        with self.assertLogs("khai.harness.cv.gear_session", "INFO") as logs:
            self.site.open("plan-a", "r1")
        (opened,) = [record for record in logs.records if record.getMessage() == "gear.containers_opened"]
        fields = opened.khai_event_fields
        self.assertEqual(fields["images"], {"data_services": DATA_SERVICES, "pytorch": PYTORCH})
        self.assertEqual(
            fields["digests"], {"data_services": "sha256:" + "b" * 64, "pytorch": "sha256:" + "a" * 64}
        )

    def test_opening_again_keeps_the_containers_and_the_decided_mode_until_the_worker_restarts(self):
        self.site.open("plan-a", "r1")
        self.site.open("plan-a", "r1")
        self.assertEqual((len(self.controller.projects), len(self.worker().asked)), (2, 1))
        self.worker().instance_id = "restarted"
        self.site.open("plan-a", "r1")
        self.assertEqual(len(self.worker().asked), 2)

    def test_a_job_of_a_decided_worker_waits_for_no_check_running_for_another(self):
        self.site.open("plan-a", "r1")
        submitted = threading.Event()

        def submit():
            self.site.submit(request())
            submitted.set()

        with _SHARING_LOCK:  # another worker's check runs
            threading.Thread(target=submit, daemon=True).start()
            self.assertTrue(submitted.wait(5))

    def test_two_sessions_opening_at_once_check_one_after_the_other(self):
        """Each check writes new tokens: two at once would overwrite each other's and both fail."""
        self.worker().delay = 0.05
        outcomes = []

        def open_plan(plan_id):
            try:
                self.site.open(plan_id, "r1")
                outcomes.append("opened")
            except ProviderError as error:
                outcomes.append(error.code)

        threads = [threading.Thread(target=open_plan, args=(plan,)) for plan in ("plan-a", "plan-b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual((outcomes, len(self.worker().asked)), (["opened", "opened"], 1))

    def test_a_worker_seeing_other_folders_is_refused_with_each_folders_reason(self):
        self.worker().answers = {str(self.data): "mount_source_not_allowed", str(self.models): "f" * 64}
        with self.assertRaises(ProviderError) as raised:
            self.site.open("plan-a", "r1")
        error = raised.exception
        self.assertEqual(error.code, "worker_files_unshared")
        self.assertIn(f"{self.data}: outside the worker's allowed mount roots", error.info.message)
        self.assertIn(f"{self.models}: not shared (the worker sees another folder there)", error.info.message)
        self.assertIn("no S3 location is configured", error.info.message)
        self.assertEqual(self.controller.projects, {})
        self.worker().answers = {}  # a refusal is not kept: once the worker sees the folders, it opens
        self.site.open("plan-a", "r1")
        self.assertEqual(len(self.controller.projects), 2)

    def test_a_worker_sharing_no_folder_but_moving_objects_gets_containers_over_s3_until_it_restarts(self):
        """A worker on another machine: the mount check fails, the S3 check passes."""
        self.unshare()
        site = self.transfers_site()
        self.assertEqual(site.open("plan-a", "r1").sharing, "transfers")
        site.open("plan-a", "r2")
        (probe,) = self.bucket
        self.assertTrue(probe.startswith(f"{self.TRANSFERS}khai-probe/"))
        self.assertEqual(len(self.worker().asked), 1)  # the second session uses the kept mode
        projects = {project.spec.key.project_id: project for project in self.controller.projects.values()}
        self.assertEqual(
            sorted(projects),
            ["r1.data_services.1", "r1.pytorch.1", "r1.transfers-probe.1"]
            + ["r2.data_services.1", "r2.pytorch.1"],
        )
        checked = projects["r1.transfers-probe.1"]
        self.assertEqual((checked.spec.container.mounts, checked.state), ((), ProjectState.CANCELLED))
        for name in ("r1.pytorch.1", "r2.data_services.1"):
            container = projects[name].spec.container
            self.assertEqual((container.mounts, container.data_dir_mount), ((), "/khai/data"))
        self.worker().instance_id = "restarted"
        site.open("plan-a", "r3")
        self.assertEqual(len(self.worker().asked), 2)

    def vlm_site(self, credentials=None):
        site = self.site.open("plan-a", "r1")
        return replace(site, credentials=credentials or {})

    def test_the_vlm_check_asks_the_vlm_from_the_gap_analysis_container_with_its_key(self):
        site = self.vlm_site({"KHAI_DEFT_API_KEY": "http://10.0.0.5:8000/v1/"})
        url = "http://10.0.0.5:8000/v1"
        endpoint = {"model": "qwen-vl", "base_url": url, "api_key_env": "KHAI_DEFT_API_KEY"}

        site.check_vlm("plan-a", "r1", endpoint)

        (container,) = self.controller.vlm_checks
        (job,) = [job.spec for job in self.controller.jobs.values() if job.spec.container is container]
        gap_image = self.execution.key_for("analyze")
        self.assertEqual(job.key.execution.project_id, f"r1.{gap_image}.1")  # its open container
        self.assertEqual(job.key.execution.run_id, VLM_CHECK_RUN)
        self.assertEqual(container.argv, ("python3", "-c", VLM_PROBE))
        self.assertEqual(container.credentials, ("KHAI_DEFT_API_KEY",))
        asked = (VLM_CHECK_BASE_URL, VLM_CHECK_MODEL, VLM_CHECK_KEY_ENV)
        self.assertEqual(
            [container.environment[name] for name in asked], [url, "qwen-vl", "KHAI_DEFT_API_KEY"]
        )
        project = site.project(_plan_project(self.controller, "plan-a", "r1"), gap_image).container
        self.assertEqual((container.image, container.mounts), (project.image, project.mounts))

    def test_a_vlm_endpoint_without_a_key_is_checked_without_one(self):
        endpoint = {"model": "m", "base_url": "http://h:1/v1", "api_key_env": "K"}
        self.vlm_site().check_vlm("plan-a", "r1", endpoint)
        (container,) = self.controller.vlm_checks
        self.assertEqual((container.credentials, container.environment[VLM_CHECK_KEY_ENV]), ((), ""))

    def test_an_unreachable_localhost_vlm_fails_the_preflight_check_saying_what_to_set(self):
        self.controller.vlm_exit = EXIT_UNREACHABLE
        endpoint = {"model": "qwen-vl", "base_url": "http://localhost:8000/v1", "api_key_env": ""}
        with self.assertRaises(ProviderError) as raised:
            self.vlm_site().check_vlm("plan-a", "r1", endpoint)

        self.assertEqual(raised.exception.code, "worker_preflight_failed")
        message = raised.exception.info.message
        unreachable = "the endpoint cannot be reached from the gear container (http://localhost:8000/v1)"
        self.assertIn(f"- VLM: {unreachable}", message)
        self.assertIn("names the gateway's machine, which gear containers reach only when", message)
        self.assertIn(f"worker {TARGET} is not on the gateway's machine", message)
        self.assertIn("(exit code 11)", message)
        self.assertNotIn("sk-secretsecret12345", message)  # the Job's output is masked
        details = raised.exception.info.to_dict()["details"]
        self.assertEqual(details["vlm"], {"model": "qwen-vl", "base_url": "http://localhost:8000/v1"})

    def on_the_gateways_machine(self, machine=HERE):
        """The worker registers with ``machine``; the gateway is on ``HERE``."""
        self.worker().machine_id = machine
        return mock.patch("khai.harness.cv.gear_session.machine_identity", return_value=HERE)

    def test_a_localhost_vlm_is_checked_as_the_host_from_a_worker_on_the_gateways_machine(self):
        site = self.vlm_site({"KHAI_DEFT_API_KEY": "http://localhost:8000/v1/"})
        url = "http://localhost:8000/v1/"
        endpoint = {"model": "qwen-vl", "base_url": url, "api_key_env": "KHAI_DEFT_API_KEY"}
        with self.on_the_gateways_machine():
            site.check_vlm("plan-a", "r1", endpoint)

        (container,) = self.controller.vlm_checks
        self.assertEqual(container.environment[VLM_CHECK_BASE_URL], "http://host.docker.internal:8000/v1/")
        self.assertEqual(container.credentials, ("KHAI_DEFT_API_KEY",))  # the key goes to the same machine

    def test_a_localhost_vlm_the_container_cannot_reach_on_the_gateways_machine_says_what_to_check(self):
        self.controller.vlm_exit = EXIT_UNREACHABLE
        endpoint = {"model": "qwen-vl", "base_url": "http://127.0.0.1:8000/v1", "api_key_env": ""}
        with self.on_the_gateways_machine(), self.assertRaises(ProviderError) as raised:
            self.vlm_site().check_vlm("plan-a", "r1", endpoint)

        message = raised.exception.info.message
        self.assertIn("(http://127.0.0.1:8000/v1, asked as http://host.docker.internal:8000/v1)", message)
        self.assertIn("must listen on all interfaces (0.0.0.0), not only 127.0.0.1", message)
        self.assertIn("host firewall must accept connections from Docker's networks", message)

    def test_a_worker_on_another_machine_gets_the_localhost_vlm_unchanged(self):
        endpoint = {"model": "qwen-vl", "base_url": "http://localhost:8000/v1", "api_key_env": ""}
        for machine in ("b" * 64, None):  # another machine, or one the worker did not name
            self.controller.vlm_checks.clear()
            with self.on_the_gateways_machine(machine):
                self.vlm_site().check_vlm("plan-a", "r1", endpoint)
            (container,) = self.controller.vlm_checks
            self.assertEqual(container.environment[VLM_CHECK_BASE_URL], "http://localhost:8000/v1")

    def test_a_jobs_localhost_endpoint_is_sent_as_the_host_only_to_a_worker_on_the_gateways_machine(self):
        """Only the ``job.json`` the worker gets changes: the credential check and the request keep the
        URL as configured, and a worker on another machine gets it unchanged."""
        astra = {"model": "vlm", "base_url": "http://localhost:8000/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
        site = replace(self.site, credentials={"KHAI_DEFT_API_KEY": "http://localhost:8000/v1"})
        sent = {}
        for machine, key in ((HERE, "a"), ("b" * 64, "b")):
            job = request("analyze", key=key * 64, methods={"gap_analysis": astra_method(astra)})
            with (
                self.on_the_gateways_machine(machine),
                self.assertLogs("khai.harness.cv.gear_session", "INFO") as logs,
            ):
                site.submit(job)
            written = json.loads((site.folder(job) / "job.json").read_text())
            sent[machine] = written["payload"]["options"]["methods"]["gap_analysis"]["params"]["base_url"]
            self.assertEqual(job["payload"]["options"]["methods"]["gap_analysis"]["params"], astra)
            rewritten = [line for line in logs.output if "gear.endpoint_rewritten" in line]
            self.assertEqual(len(rewritten), 1 if machine == HERE else 0)
        self.assertEqual(sent[HERE], "http://host.docker.internal:8000/v1")
        self.assertEqual(sent["b" * 64], "http://localhost:8000/v1")
        declared = [job.spec.container.credentials for job in self.controller.jobs.values()]
        self.assertEqual(declared, [("KHAI_DEFT_API_KEY",)] * 2)

    def test_a_generate_jobs_services_each_get_only_their_own_key_and_their_localhost_rewritten(self):
        """The synthetic method names three services (``generator``, ``verifier``, ``vlm``): each key goes
        only to the URL it was given for, and each localhost URL is sent as the host to a worker on the
        gateway's machine."""
        services = {
            "generator": {"base_url": "http://127.0.0.1:8091/v1", "model": "z-image"},
            "verifier": {"base_url": "https://pas.example/v1", "api_key_env": "KHAI_SDG_KEY_V"},
            "vlm": {
                "model": "qwen3-vl",
                "base_url": "http://localhost:8000/v1",
                "api_key_env": "KHAI_DEFT_API_KEY",
            },
        }
        synthetic = {"name": "zimage_t2i_v2", "params": {"count": 10, **services}}
        site = replace(
            self.site,
            credentials={"KHAI_SDG_KEY_V": "https://pas.example/v1", "KHAI_DEFT_API_KEY": "http://localhost:8000/v1"},
        )
        job = request("generate", key="g" * 64, methods={"synthetic": synthetic})
        with (
            self.on_the_gateways_machine(HERE),
            self.assertLogs("khai.harness.cv.gear_session", "INFO") as logs,
        ):
            site.submit(job)
        written = json.loads((site.folder(job) / "job.json").read_text())["payload"]["options"]["methods"]
        params = written["synthetic"]["params"]
        self.assertEqual(params["generator"]["base_url"], "http://host.docker.internal:8091/v1")
        self.assertEqual(params["vlm"]["base_url"], "http://host.docker.internal:8000/v1")
        self.assertEqual(params["verifier"], services["verifier"])
        self.assertEqual(params["count"], 10)
        self.assertEqual(len([line for line in logs.output if "gear.endpoint_rewritten" in line]), 2)
        jobs = self.controller.jobs.values()
        (spec,) = [found.spec for found in jobs if found.spec.submission_key == job_id(job)]
        self.assertEqual(spec.container.credentials, ("KHAI_DEFT_API_KEY", "KHAI_SDG_KEY_V"))
        # the verifier's key is never sent to another URL
        moved = {**synthetic, "params": {**synthetic["params"], "verifier": {
            **services["verifier"], "base_url": "https://elsewhere.example/v1"}}}
        with self.assertRaises(ValidationError) as raised:
            site.submit(request("generate", key="h" * 64, methods={"synthetic": moved}))
        self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")

    def test_a_busy_vlm_was_reached_so_the_check_passes(self):
        self.controller.vlm_exit = EXIT_BUSY
        with self.assertLogs("khai.harness.cv.gear_session", "WARNING"):
            self.vlm_site().check_vlm("plan-a", "r1", {"model": "m", "base_url": "http://h:1/v1"})

    def test_the_vlm_check_never_sends_a_key_to_another_endpoint(self):
        site = self.vlm_site({"KHAI_DEFT_API_KEY": "http://10.0.0.5:8000/v1"})
        endpoint = {"model": "m", "base_url": "http://elsewhere:1/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
        with self.assertRaises(ValidationError) as raised:
            site.check_vlm("plan-a", "r1", endpoint)
        self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")
        self.assertEqual(self.controller.vlm_checks, [])

    def test_the_transfers_check_downloads_a_new_probe_object_by_its_size_and_sha256(self):
        site = self.transfers_site()
        project = site.project(_plan_project(self.controller, "plan-a", "r1"), "data_services")
        self.assertIsNone(site.check_transfers(project, self.TRANSFERS))
        ((url, content),) = self.bucket.items()
        self.assertTrue(url.startswith(f"{self.TRANSFERS}khai-probe/"))
        (job,) = [job.spec for job in self.controller.jobs.values()]
        (download,) = job.pre_transfers
        self.assertEqual((job.container, job.post_transfers, download.url), (None, (), url))
        self.assertEqual((download.sha256, download.size_bytes), (sha256(content), len(content)))

    def test_a_probe_job_that_does_not_end_in_time_is_a_failed_check(self):
        self.controller.hold = True
        site = self.transfers_site()
        project = site.project(_plan_project(self.controller, "plan-a", "r1"), "data_services")
        with mock.patch("khai.harness.cv.gear_session.PROBE_SECONDS", 0.05):
            self.assertEqual(site.check_transfers(project, self.TRANSFERS), "transfers_timeout")

    def test_a_failed_transfers_check_names_why_the_worker_cannot_move_objects_each_time(self):
        async def refused(files):
            raise ProviderError("storage_endpoint_unknown", "no credentials for that endpoint")

        site = self.transfers_site(refused)
        self.worker().answers = {str(self.data): "mount_token_missing"}
        for plan_project in ("r1", "r2"):  # a refusal is not kept: the second session checks again
            with self.assertRaises(ProviderError) as raised:
                site.open("plan-a", plan_project)
            message = raised.exception.info.message
            self.assertIn(f"{self.data}: not shared (the worker sees another folder there)", message)
            self.assertIn(f"it cannot move objects at {self.TRANSFERS} (storage_endpoint_unknown)", message)
        self.assertEqual(len(self.worker().asked), 2)
        self.assertEqual(self.controller.jobs, {})  # nothing was uploaded, so no probe Job ran
        execution = replace(self.execution, transfers_url=self.TRANSFERS)
        no_uploads = self.make_site(self.make_compute(), execution)
        project = no_uploads.project(_plan_project(self.controller, "plan-a", "r1"), "data_services")
        self.assertEqual(no_uploads.check_transfers(project, self.TRANSFERS), "transfers_unsupported")

    def test_a_worker_short_of_containers_is_told_the_setting_to_raise(self):
        self.controller.capacity = 1
        with self.assertRaises(ConflictError) as raised:
            self.site.open("plan-a", "r1")
        self.assertEqual(raised.exception.code, "worker_project_capacity")
        self.assertIn("raise it to at least 2", raised.exception.info.message)
        self.assertIn("KHAI_MAX_ACTIVE_PROJECTS", raised.exception.info.message)


class PreflightTests(ComputeBackendTestCase):
    """The worker's preflight check when a plan Project starts there: every check again, each time."""

    LOGIN = "registry_login_required: registry.example refuses the registry login of account khai"

    def preflight_error(self, site=None, project_id="r1"):
        with self.assertRaises(ProviderError) as raised:
            (site or self.site).preflight("plan-a", project_id)
        self.assertEqual(raised.exception.code, "worker_preflight_failed")
        return raised.exception

    def test_a_worker_passing_every_check_is_recorded_and_no_container_opens(self):
        checked = self.site.preflight("plan-a", "r1")
        self.assertEqual(
            {key: checked[key] for key in ("worker_id", "free_gb", "sharing")},
            {"worker_id": TARGET, "free_gb": 500.0, "sharing": "mounts"},
        )
        self.assertEqual(checked["instance_id"], self.worker().instance_id)
        asked = {spec.key.project_id: spec.container for spec in self.worker().readiness_asked}
        self.assertEqual(sorted(asked), ["r1.data_services", "r1.pytorch"])
        self.assertEqual(asked["r1.pytorch"].image, PYTORCH)
        for container in asked.values():  # the containers as they would run, their files checked apart
            self.assertEqual((container.mounts, container.resources.gpu_devices), ((), ("all",)))
        self.assertEqual(len(self.worker().asked), 1)  # the mount check
        self.assertEqual(self.controller.projects, {})

    def test_every_check_runs_again_each_time_a_plan_project_starts(self):
        """Nothing an earlier check found is trusted: the worker machine can change."""
        self.site.open("plan-a", "r1")  # decides the worker's mode and keeps it for the Jobs
        self.site.preflight("plan-a", "r2")
        self.site.preflight("plan-a", "r3")
        self.assertEqual(len(self.worker().asked), 3)
        self.assertEqual(len(self.worker().readiness_asked), 4)

    def test_failed_checks_are_reported_each_with_its_reason_and_what_passed(self):
        self.worker().readiness = {PYTORCH: {"image": self.LOGIN}}
        self.worker().free_bytes = 150 * 10**9
        error = self.preflight_error()
        message = error.info.message
        self.assertTrue(
            message.startswith(
                f"Worker {TARGET} failed the preflight check, so plan plan-a's gear cannot run there"
                " (2 checks failed):\n"
            )
        )
        self.assertIn(f"\n- image pytorch (registry.example/tao-pytorch): {self.LOGIN}\n", message)
        self.assertIn(
            "\n- disk: 150.0 GB free on the disk of the worker's root folder; a plan needs at least 200 GB"
            " free there (data_gear.execution.min_free_gb)",
            message,
        )
        self.assertIn("\nPassed: image data_services (registry.example/tao-data-services); GPU.", message)
        self.assertTrue(message.endswith("\nNot checked until the checks above pass: files."))
        self.assertEqual(self.worker().asked, [])  # the files are checked once the rest passed
        self.assertEqual(self.controller.projects, {})
        details = error.info.details
        self.assertEqual((details["free_bytes"], details["min_free_bytes"]), (150 * 10**9, 200 * 10**9))
        self.assertEqual(sorted(details["failed"]), ["disk", "image pytorch (registry.example/tao-pytorch)"])

    def test_a_gpu_the_containers_cannot_use_is_reported_once(self):
        reason = "nvidia_runtime_not_configured: Configure the NVIDIA runtime for Docker and recheck"
        self.worker().readiness = {image: {"gpu": reason} for image in (PYTORCH, DATA_SERVICES)}
        message = self.preflight_error().info.message
        self.assertIn("(1 check failed)", message)
        needs = "(the containers need the NVIDIA driver, the NVIDIA Container"
        self.assertIn(f"\n- GPU: {reason} {needs}", message)

    def test_unshared_files_fail_the_check_and_no_job_uses_the_mode_kept_before(self):
        self.site.open("plan-a", "r1")
        self.worker().answers = {str(self.data): "mount_source_not_allowed"}
        message = self.preflight_error(project_id="r2").info.message
        self.assertIn(
            f"\n- files: Worker {TARGET} does not share the gear's folders with the gateway"
            f" ({self.data}: outside the worker's allowed mount roots); no S3 location is configured",
            message,
        )
        self.assertIn("Passed: image data_services", message)
        with self.assertRaises(ProviderError) as raised:  # the kept mode is gone: the next open checks
            self.site.open("plan-a", "r2")
        self.assertEqual(raised.exception.code, "worker_files_unshared")

    def test_a_worker_sharing_no_folder_passes_over_s3(self):
        self.unshare()
        site = self.transfers_site()
        self.assertEqual(site.preflight("plan-a", "r1")["sharing"], "transfers")
        projects = self.controller.projects.values()
        probe = next(p for p in projects if "transfers-probe" in p.spec.key.project_id)
        self.assertIs(probe.state, ProjectState.CANCELLED)

    def test_a_worker_that_cannot_be_checked_fails_the_check(self):
        self.worker().readiness_error = ProviderError("worker_disk_unreadable", "Cannot read the disk")
        message = self.preflight_error().info.message
        self.assertIn(
            f"\n- worker: Worker {TARGET} could not be checked: worker_disk_unreadable: Cannot read the disk",
            message,
        )
        self.assertTrue(message.endswith("\nNot checked until the checks above pass: GPU, disk, files."))

    def test_no_worker_to_check_fails_the_check(self):
        self.worker().registered = False
        message = self.preflight_error().info.message
        self.assertTrue(message.startswith("No worker could be checked for plan plan-a:"))
        self.assertIn("worker_connection_unavailable", message)

    def test_the_free_space_a_plan_needs_is_the_sites_setting(self):
        self.worker().free_bytes = 150 * 10**9
        site = self.make_site(self.compute, replace(self.execution, min_free_gb=100))
        self.assertEqual(site.preflight("plan-a", "r1")["free_gb"], 150.0)


class TransfersTests(ComputeBackendTestCase):
    """Jobs on a worker that shares none of the site's folders but moves objects at its S3 location."""

    def setUp(self):
        super().setUp()
        self.unshare()
        self.site = self.transfers_site()
        self.weights = self.directory / "weights"
        self.weights.write_bytes(b"weights")
        self.dataset = self.data / "pas" / "proxy"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "images" / "a.jpg").write_bytes(b"a")
        (self.dataset / "labels.json").write_text("{}")

    def snapshot(self, key="k" * 64, site=None):
        """Submit a snapshot of the dataset that reads the weights."""
        site = site or self.site
        job = request("snapshot", key=key, location=str(self.dataset))
        site.stage(job, {sha256(b"weights"): self.weights})
        site.submit(job)
        return job

    def deliveries(self):
        """What each Job that gave the worker files downloaded, by object URL."""
        return [
            sorted(transfer.url for transfer in job.spec.pre_transfers)
            for job in self.controller.jobs.values()
            if job.spec.key.execution.job_id.startswith("deliver-")
        ]

    def reports(self):
        """The Jobs that brought a failed op's report back."""
        jobs = self.controller.jobs.values()
        return [job for job in jobs if job.spec.key.execution.job_id.endswith(".report")]

    def tree(self):
        """The content tree the last Job read the dataset from (its digest)."""
        return self.controller.mounted_requests[-1]["payload"]["options"]["location"].rsplit("/", 1)[1]

    def worker_files(self, tree):
        """The files of a content tree in the worker's data directory."""
        folder = self.directory / "worker" / "khai" / "trees" / tree
        return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())

    def test_a_job_gets_its_files_runs_in_the_workers_data_directory_and_its_outputs_come_back(self):
        job = self.snapshot()

        status = self.site.status(job)
        self.assertEqual((status.state, status.gpu_seconds), (JobState.SUCCEEDED, 12.5))
        self.assertEqual(result_of(self.site, job)["report"], "report.json")
        listing = [["images/a.jpg", sha256(b"a")], ["labels.json", sha256(b"{}")]]
        tree = hashlib.sha256(json.dumps(listing).encode()).hexdigest()  # the folder by its content
        weights, base = sha256(b"weights"), self.TRANSFERS
        dataset = [f"{base}trees/{tree}/images/a.jpg", f"{base}trees/{tree}/labels.json"]
        self.assertEqual(self.deliveries(), [[f"{base}inputs/{weights}", *dataset]])
        self.assertEqual((self.directory / "worker" / "khai" / "inputs" / weights).read_bytes(), b"weights")
        self.assertEqual(self.worker_files(tree), ["images/a.jpg", "labels.json"])
        (sent,) = self.controller.mounted_requests
        self.assertEqual(sent["payload"]["options"]["location"], f"/khai/data/khai/trees/{tree}")
        (spec,) = [job.spec for job in self.controller.jobs.values() if job.spec.container is not None]
        inside = f"/khai/data/khai/jobs/{JOB}"
        run = ("khai-op", "run", "--job", f"{inside}/job.json", "--inputs", "/khai/data/khai/inputs")
        packing = (f"{inside}/outputs", f"{inside}/archive", str(1 << 30))
        argv = ("bash", "-c", PACK_SCRIPT, "khai-pack", *packing, *run, "--outputs", f"{inside}/outputs")
        self.assertEqual(spec.container.argv, argv)
        self.assertEqual((spec.container.mounts, spec.container.data_dir_mount), ((), "/khai/data"))
        (download,) = spec.pre_transfers
        local_request = (self.directory / "compute" / "jobs" / JOB / "job.json").read_bytes()
        job_file = f"{base}jobs/{JOB}/job.json"
        self.assertEqual((download.url, download.sha256), (job_file, sha256(local_request)))
        (upload,) = spec.post_transfers
        archive = f"{base}jobs/{JOB}/archive/"
        self.assertEqual((upload.direction, upload.url), (TransferDirection.UPLOAD, archive))
        self.assertEqual([url for url in self.bucket if url.startswith(archive)], [f"{archive}part-00000"])
        self.assertFalse((self.directory / "compute" / "jobs" / JOB / "archive").exists())

    def test_outputs_of_any_number_of_files_come_back_packed_in_parts(self):
        self.controller.extra_outputs = 40
        with mock.patch("khai.harness.cv.gear_session.PART_BYTES", 128):
            job = self.snapshot()
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)
        archive = f"{self.TRANSFERS}jobs/{JOB}/archive/"
        parts = sorted(url for url in self.bucket if url.startswith(archive))
        self.assertEqual(parts[:2], [f"{archive}part-00000", f"{archive}part-00001"])
        outputs = self.site.outputs(job)
        entries = json.loads((outputs / "manifest.json").read_text())["files"]
        self.assertEqual(len(entries), 42)
        for entry in entries:
            self.assertEqual(sha256((outputs / entry["path"]).read_bytes()), entry["sha256"])

    def test_the_pack_script_keeps_the_ops_exit_code_and_packs_only_after_it_succeeded(self):
        outputs, archive = self.directory / "outputs", self.directory / "archive"
        outputs.mkdir()
        (outputs / "result.json").write_text("{}")
        for command, code in ((("sh", "-c", "exit 10"), 10), (("true",), 0)):
            with self.subTest(command=command):
                run = ["bash", "-c", PACK_SCRIPT, "khai-pack", str(outputs), str(archive), "64", *command]
                self.assertEqual(subprocess.run(run).returncode, code)
                self.assertEqual(archive.is_dir(), code == 0)

    def test_an_archive_part_other_than_the_one_the_worker_uploaded_is_refused(self):
        job = self.snapshot()
        self.bucket[f"{self.TRANSFERS}jobs/{JOB}/archive/part-00000"] = b"tampered"
        with self.assertRaises(ProviderError) as raised:
            self.site.status(job)
        self.assertEqual(raised.exception.code, "worker_output_invalid")
        self.assertFalse((self.site.outputs(job) / "manifest.json").exists())

    def test_an_archive_holding_more_than_files_and_folders_inside_the_outputs_is_refused(self):
        for name in ("../outside", "/absolute", "link"):
            with self.subTest(member=name):
                archive = self.directory / "outputs.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    member = tarfile.TarInfo(name)
                    if name == "link":
                        member.type, member.linkname = tarfile.SYMTYPE, "/etc/passwd"
                        tar.addfile(member)
                    else:
                        member.size = 1
                        tar.addfile(member, io.BytesIO(b"x"))
                with self.assertRaises(ProviderError) as raised:
                    _unpack(archive, self.directory / "unpacked")
                self.assertEqual(raised.exception.code, "worker_output_invalid")
        self.assertFalse((self.directory / "outside").exists())

    def test_a_job_reads_exactly_the_files_its_folder_has_now(self):
        self.snapshot("1" * 64)
        first = self.tree()
        (self.dataset / "images" / "a.jpg").unlink()
        (self.dataset / "images" / "z.jpg").write_bytes(b"z")
        self.snapshot("2" * 64)
        self.assertNotEqual(self.tree(), first)
        self.assertEqual(self.worker_files(self.tree()), ["images/z.jpg", "labels.json"])

    def test_files_the_bucket_and_the_worker_hold_move_again_only_when_changed_or_the_worker_restarts(self):
        self.snapshot("1" * 64)
        stored = len(self.uploaded)
        self.snapshot("2" * 64)
        second = job_id(request("snapshot", key="2" * 64))
        self.assertEqual(self.uploaded[stored:], [f"{self.TRANSFERS}jobs/{second}/job.json"])
        self.assertEqual(len(self.deliveries()), 1)  # the worker holds the files the second Job reads

        (self.dataset / "labels.json").write_text('{"changed": true}')
        self.snapshot("3" * 64)
        tree = f"{self.TRANSFERS}trees/{self.tree()}/"
        self.assertEqual(self.deliveries()[-1], [f"{tree}images/a.jpg", f"{tree}labels.json"])

        self.worker().instance_id = "restarted"
        moved = len(self.uploaded)
        self.snapshot("4" * 64)
        self.assertEqual(len(self.deliveries()[-1]), 3)  # a new instance gets every file again
        self.assertFalse(any("/trees/" in url or "/inputs/" in url for url in self.uploaded[moved:]))

    def test_files_the_bucket_lost_are_uploaded_again_and_tried_once_more(self):
        self.snapshot("1" * 64)
        for url in [url for url in self.bucket if "/trees/" in url or "/inputs/" in url]:
            del self.bucket[url]  # expired by a lifecycle rule
        self.worker().instance_id = "restarted"
        job = self.snapshot("2" * 64)
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)
        self.assertEqual(len(self.deliveries()), 3)  # the first Job's, then a failed one and its retry

    def test_more_files_than_one_job_carries_go_in_several_deliveries(self):
        with mock.patch("khai.harness.cv.gear_session.MAX_JOB_TRANSFERS", 2):
            job = self.snapshot()
        self.assertEqual([len(delivery) for delivery in self.deliveries()], [2, 1])
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)

    def test_links_in_a_store_are_delivered_as_the_files_they_name_one_out_of_it_is_refused(self):
        (self.dataset / "images" / "b.jpg").symlink_to("a.jpg")
        self.snapshot("1" * 64)
        tree = self.directory / "worker" / "khai" / "trees" / self.tree()
        self.assertEqual((tree / "images" / "b.jpg").read_bytes(), b"a")

        outside = self.directory / "elsewhere.jpg"
        outside.write_bytes(b"x")
        (self.dataset / "images" / "c.jpg").symlink_to(outside)
        with self.assertRaises(ValidationError) as raised:
            self.snapshot("2" * 64)
        self.assertEqual(raised.exception.code, "path_outside_stores")
        self.assertFalse(any(url.endswith("c.jpg") for url in self.bucket))

    def test_a_store_file_an_object_url_cannot_name_is_refused_with_its_path(self):
        (self.dataset / "images" / "a#b.jpg").write_bytes(b"x")
        with self.assertRaises(ValidationError) as raised:
            self.snapshot()
        self.assertEqual(raised.exception.code, "untransferable_store_file")
        self.assertIn(str(self.dataset / "images" / "a#b.jpg"), raised.exception.info.message)

    def test_records_of_a_newer_schema_are_refused(self):
        self.site.open("plan-a", "r1")
        (self.directory / "compute" / "objects.json").write_text(json.dumps({"schema_version": 2}))
        with self.assertRaises(SchemaVersionError) as raised:
            self.snapshot()
        self.assertEqual(raised.exception.code, "unsupported_schema_version")

    def test_a_path_style_location_works_like_an_s3_one_and_maps_as_the_worker_does(self):
        execution = replace(self.execution, transfers_url="http://s3.local:9000/bucket/khai/")
        site = self.make_site(self.make_compute(self.uploads, self.downloads), execution)
        job = self.snapshot("p" * 64, site)
        self.assertEqual(site.status(job).state, JobState.SUCCEEDED)
        self.assertIn(f"http://s3.local:9000/bucket/khai/inputs/{sha256(b'weights')}", self.bucket)
        worker = WorkerTransfers(self.directory / "data-dir")
        for url in ("s3://bucket/khai/x/y", "s3://bucket/z", "http://s3.local:9000/bucket/a/b", "https://h/bucket/c"):
            with self.subTest(url=url):
                where = worker._local_path(parse_object_url(url))
                self.assertEqual(where, self.directory / "data-dir" / _object_key(url))

    def test_a_delivery_the_worker_cannot_download_fails_the_submit_and_is_uploaded_again_next_time(self):
        async def losing_the_image(files):
            await self.uploads({url: path for url, path in files.items() if not url.endswith("a.jpg")})

        with self.assertRaises(ProviderError) as raised:
            self.snapshot(site=self.transfers_site(losing_the_image))
        self.assertEqual(raised.exception.code, "worker_delivery_failed")
        self.assertIn(f"from {self.TRANSFERS} (transfer_failed)", raised.exception.info.message)
        self.assertNotIn(JOB, self.submitted())
        job = self.snapshot()
        self.assertTrue(any(url.endswith("images/a.jpg") for url in self.bucket))
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)

    def test_a_failed_op_brings_its_own_error_back_from_the_worker_once(self):
        self.controller.outcome = "op_error"
        job = self.snapshot()
        self.assertEqual(self.site.status(job).state, JobState.FAILED)
        self.assertEqual(result_of(self.site, job)["error"]["code"], "dataset")
        self.site.status(job)
        self.assertEqual(len(self.reports()), 1)

    def test_a_job_that_left_no_report_fails_with_the_workers_error_and_log(self):
        self.controller.outcome = "fail"
        job = self.snapshot()
        status = self.site.status(job)
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("container_exit: exited 20 (exit code 20)", status.error)
        self.assertFalse((self.site.outputs(job) / "result.json").exists())

    def test_a_job_never_accepted_over_s3_then_submitted_on_shared_folders_forgets_its_transfers(self):
        start_job = FakeController.start_job

        async def losing_the_job(controller, project, job, **waits):
            if job.container is not None:
                raise ProviderError("lost", "The submission was lost")
            return await start_job(controller, project, job, **waits)

        with mock.patch.object(FakeController, "start_job", losing_the_job), self.assertRaises(ProviderError):
            self.snapshot()
        folder = self.directory / "compute" / "jobs" / JOB
        self.assertTrue((folder / "transfers.json").is_file())
        self.worker().answers, self.worker().instance_id = {}, "restarted"  # now it shares the folders
        self.controller.outcome = "fail"
        job = request("snapshot", location=str(self.dataset))
        self.site.submit(job)
        self.assertEqual(self.site.status(job).state, JobState.FAILED)
        self.assertFalse((folder / "transfers.json").exists())
        self.assertEqual(self.reports(), [])

    def test_a_run_cancelled_while_the_worker_gets_the_files_submits_no_job(self):
        self.site.open("plan-a", "r1")
        self.controller.hold = True  # the delivery never ends
        cancelled = SessionCancel(lambda: bool(self.deliveries()))  # once the worker is getting the files
        with self.assertRaises(RunCancelled):
            self.site.submit(request("snapshot", location=str(self.dataset)), cancelled)
        self.assertEqual(len(self.deliveries()), 1)
        self.assertNotIn(JOB, self.submitted())

    def test_a_run_cancelled_while_the_gateway_uploads_keeps_what_it_uploaded(self):
        self.site.open("plan-a", "r1")
        checks = iter((False, False, True))  # the folder, the first upload, then cancelled
        cancel = SessionCancel(lambda: next(checks))
        with mock.patch("khai.harness.cv.gear_session.MAX_JOB_TRANSFERS", 1), self.assertRaises(RunCancelled):
            self.site.submit(request("snapshot", location=str(self.dataset)), cancel)
        record = json.loads((self.directory / "compute" / "objects.json").read_text())
        self.assertEqual((len(record["uploaded"]), self.deliveries()), (1, []))

    def test_the_report_of_a_job_whose_container_ended_opens_no_new_one(self):
        self.controller.outcome = "op_error"
        job = self.snapshot()
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        prepared = self.submitted("prepare_project")
        status = self.site.status(job)
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("container_exit", status.error)
        self.assertEqual(self.submitted("prepare_project"), prepared)
        self.assertFalse((self.site.outputs(job) / "result.json").exists())

    def test_the_job_client_collects_the_outputs_of_a_job_over_s3_and_times_it_from_its_start(self):
        defaults = load_cv_defaults()
        defaults["execution"]["poll_s"] = 0.01
        workspace = WorkspaceProviders(self.directory / "runner", defaults=defaults)
        client = OperationClient(self.site, workspace, defaults)
        submission = Submission(OperationScope("plan-a", 1, "default", Stage.PLANNING), "planning.probe")
        bundle = workspace.artifacts.put_json({"rows": 3})
        deliver = GearSite._deliver

        def slowly(site, *args, **kwargs):
            time.sleep(0.2)
            return deliver(site, *args, **kwargs)

        started = time.time()
        with mock.patch.object(GearSite, "_deliver", slowly):
            outcome = client.run(submission, Job(PAYLOAD, (bundle,)))
        self.assertEqual(outcome.document(workspace.artifacts), {"reachable": True})
        self.assertIn(f"{self.TRANSFERS}inputs/{bundle['sha256']}", self.bucket)
        (intent,) = [json.loads(path.read_text()) for path in Path(workspace.work).rglob("*.json")]
        self.assertGreaterEqual(intent["submitted_at"], started + 0.2)  # the files' time is not the Job's


class OperationClientTests(ComputeBackendTestCase):
    """The harness's Job client on this backend, as a gear session drives it."""

    def setUp(self):
        super().setUp()
        defaults = load_cv_defaults()
        defaults["execution"]["poll_s"] = 0.01
        self.workspace = WorkspaceProviders(self.directory / "runner", defaults=defaults)
        self.client = OperationClient(self.site, self.workspace, defaults)
        self.submission = Submission(OperationScope("plan-a", 1, "default", Stage.PLANNING), "planning.probe")

    def test_a_job_runs_its_outputs_land_in_the_cache_and_its_id_names_its_folder(self):
        bundle = self.workspace.artifacts.put_json({"rows": 3})
        request_, _ = self.client.request(self.submission, Job(PAYLOAD, (bundle,)))
        outcome = self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        self.assertEqual(outcome.document(self.workspace.artifacts), {"reachable": True})
        folder = self.directory / "compute" / "jobs" / job_id(request_)
        self.assertTrue((folder / "inputs" / bundle["sha256"]).is_file())
        self.assertTrue((folder / "job.json").is_file())

    def test_a_failed_job_raises_with_the_workers_log(self):
        self.controller.outcome = "fail"
        with self.assertRaises(OperationFailed) as raised:
            self.client.run(self.submission, Job(PAYLOAD))
        self.assertIn("Traceback: boom", raised.exception.info.message)

    def _receipt(self):
        """The one Job receipt (submission record) of the run so far."""
        (path,) = Path(self.workspace.work).rglob("*.json")
        return path

    def test_a_jobs_receipt_keeps_its_gpu_seconds_and_the_time_the_budget_counts_once_for_all_its_gpus(self):
        self.controller.usage = {"gpu_seconds": 100.0, "wall_seconds": 12.5}  # 12.5 s on 8 GPUs
        request_, _ = self.client.request(self.submission, Job(PAYLOAD))
        self.client.run(self.submission, Job(PAYLOAD))
        usage = json.loads(self._receipt().read_text())["usage"]
        self.assertEqual(usage, {"gpu_s": 100.0, "execution_s": 12.5})
        run_id = request_["run_id"]
        self.assertEqual(job_usage(self.workspace.work, run_id), {"planning.probe": 100.0})
        self.assertEqual(job_execution(self.workspace.work, run_id), {"planning.probe": 12.5})

    def test_the_budget_counts_a_jobs_wall_time_whether_it_ran_on_2_gpus_or_every_gpu(self):
        """A plan pinned to 2 GPUs spends its GPU hours as one on every GPU: wall time, not GPU time."""
        for plan_id, gpu_seconds in (("plan-two", 25.0), ("plan-all", 100.0)):  # 12.5 s on 2 or 8 GPUs
            self.controller.usage = {"gpu_seconds": gpu_seconds, "wall_seconds": 12.5}
            submission = Submission(OperationScope(plan_id, 1, "default", Stage.PLANNING), "planning.probe")
            self.client.run(submission, Job(PAYLOAD))
        receipts = [json.loads(path.read_text()) for path in Path(self.workspace.work).rglob("*.json")]
        counted = {receipt["request"]["plan_id"]: receipt["usage"] for receipt in receipts}
        self.assertEqual(
            counted,
            {
                "plan-two": {"gpu_s": 25.0, "execution_s": 12.5},
                "plan-all": {"gpu_s": 100.0, "execution_s": 12.5},
            },
        )

    def test_a_job_without_a_gpu_or_that_failed_counts_no_budget_time(self):
        self.controller.usage = {"gpu_seconds": 0.0, "wall_seconds": 5.0}
        self.client.run(self.submission, Job(PAYLOAD))
        usage = json.loads(self._receipt().read_text())["usage"]
        self.assertEqual(usage, {"gpu_s": 0.0, "execution_s": 0.0})
        self.controller.outcome = "fail"
        failing = Submission(OperationScope("plan-b", 1, "default", Stage.PLANNING), "planning.probe")
        request_, _ = self.client.request(failing, Job(PAYLOAD))
        with self.assertRaises(OperationFailed):
            self.client.run(failing, Job(PAYLOAD))
        self.assertEqual(job_execution(self.workspace.work, request_["run_id"]), {"planning.probe": 0.0})

    def test_a_step_with_a_receipt_written_before_the_budget_time_was_kept_has_unknown_budget_time(self):
        self.controller.usage = {"gpu_seconds": 100.0, "wall_seconds": 12.5}
        request_, _ = self.client.request(self.submission, Job(PAYLOAD))
        self.client.run(self.submission, Job(PAYLOAD))
        path = self._receipt()
        path.write_text(json.dumps({**json.loads(path.read_text()), "usage": {"gpu_s": 100.0}}))
        run_id = request_["run_id"]
        self.assertEqual(job_usage(self.workspace.work, run_id), {"planning.probe": 100.0})
        self.assertEqual(job_execution(self.workspace.work, run_id), {"planning.probe": None})

    def test_a_jobs_submission_and_end_are_logged_with_its_command_image_and_arguments(self):
        bundle = self.workspace.artifacts.put_json({"rows": 3})
        request_, _ = self.client.request(self.submission, Job(PAYLOAD, (bundle,)))
        with self.assertLogs("khai.harness.cv", "INFO") as logs:
            self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        events = {record.getMessage(): record for record in logs.records}
        submitted, finished = events["job.submitted"].khai_event_fields, events["job.finished"]
        name = job_id(request_)
        self.assertEqual(
            (submitted["job_id"], submitted["step"], submitted["operation"]),
            (name, "planning.probe", "probe"),
        )
        self.assertEqual((submitted["image"], submitted["digest"]), (DATA_SERVICES, "sha256:" + "b" * 64))
        self.assertTrue(submitted["command"].startswith("khai-op run --job "), submitted["command"])
        self.assertIn(f"/{name}/job.json", submitted["command"])
        self.assertEqual(submitted["folder"], str(self.directory / "compute" / "jobs" / name))
        self.assertEqual((submitted["inputs"], submitted["arguments"]["options"]), (1, PAYLOAD["options"]))
        self.assertEqual(finished.levelname, "INFO")
        fields = finished.khai_event_fields
        self.assertEqual(
            (fields["job_id"], fields["state"], fields["gpu_seconds"]), (name, "succeeded", 12.5)
        )
        self.assertNotIn("error", fields)

    def test_a_failed_jobs_end_is_logged_as_a_warning_with_its_error(self):
        self.controller.outcome = "fail"
        with (
            self.assertLogs("khai.harness.cv.runner.operations", "INFO") as logs,
            self.assertRaises(OperationFailed),
        ):
            self.client.run(self.submission, Job(PAYLOAD))
        (finished,) = [record for record in logs.records if record.getMessage() == "job.finished"]
        self.assertEqual((finished.levelname, finished.khai_event_fields["state"]), ("WARNING", "failed"))
        self.assertIn("Traceback: boom", finished.khai_event_fields["error"])


if __name__ == "__main__":
    unittest.main()
