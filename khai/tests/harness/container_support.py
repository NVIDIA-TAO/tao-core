# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway and its worker machines in one process, for the tests of container steps.

Everything is KHAI's own: the engine, the container step, the gateway's compute with its journals, the
channel to the workers and the worker service. Only two things are replaced:

- ``LocalDocker`` runs what a container would run as a process of this machine. The paths of the container are
  put into the program's command and environment by the container's mounts, and a program that reads a path
  from a file asks ``PATHS`` for the real one.
- ``Bucket`` keeps the objects of the object storage in memory.

For the scripts of agents a machine can have an OpenShell of the tests as well (``openshell_support``).
"""

import asyncio
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from workflow_support import FAST, RTX, Site, step, until

from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import (
    NO_SANDBOXES,
    GpuInfo,
    WorkerRegistration,
)
from khai.core.errors import CapabilityError, ProviderError
from khai.core.workflow.names import StepType
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.files import SiteFolder
from khai.harness.workflow.objects import ObjectStore
from khai.harness.workflow.services import Services
from khai.harness.workflow.site_containers import ContainerSite, SiteContainers
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps.command import CommandTask
from khai.harness.workflow.steps.docker import DockerSteps
from khai.harness.workflow.steps.exchange import Exchange
from khai.harness.workflow.store import WorkflowStore
from khai.integrations.compute.backends.registered import JOBS_JOURNAL, ComputeTimings, WorkerComputes
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.job_access import JournaledJobs
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlReply
from khai.integrations.compute.relay import GatewayFiles
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerObservation, ExecObservation
from khai.integrations.compute.workers.sandboxes import WorkerSandboxes
from khai.integrations.compute.workers.service import WorkerService
from khai.integrations.compute.workers.transfers import WorkerTransfers

IMAGE = "registry.example/tools@sha256:" + "a" * 64
STORAGE_URL = "s3://khai-test/engine/"
PATHS = "KHAI_TEST_PATHS"  # in a program's environment: container path -> path on this machine, as JSON
GPUS = "KHAI_TEST_GPUS"  # ... and the names of the GPUs that the container sees, as JSON
OF_IMAGE = "KHAI_TEST_IMAGE"  # ... and the image that the container was made of
THIS_MACHINE = "e" * 64  # the machine of the gateway, also where the system names none, as in a container
PROBLEM_SECONDS = 20.0  # how long a call of a test may take before it is a fault
TIMINGS = ComputeTimings(
    poll_seconds=0.01,
    project_ready_seconds=10.0,
    worker_wait_seconds=2.0,
    submit_seconds=5.0,
    reconnect_seconds=1.0,
)
# Goes on top of a Python program that reads container paths from its files.
HERE = f"""
import json, os, sys
_paths = json.loads(os.environ[{PATHS!r}])
def here(path):
    for inside, real in _paths:
        if path == inside or path.startswith(inside + "/"):
            return real + path[len(inside):]
    return path
"""


REPORT = {"report": {"type": "json", "path": "report.json"}}  # the rule of an output that is a JSON value
CHANNEL = "channel"  # as the ``storage`` of a bench: it has none, and no folder is shared
all_ways = pytest.mark.parametrize(
    "storage", [False, True, CHANNEL], ids=["shared folders", "object storage", "worker channel"]
)


def program(
    id: str,
    code: str,
    *arguments: str,
    outputs: Mapping[str, Any] = REPORT,
    image: str = IMAGE,
    env: Mapping[str, str] | None = None,
    **more: Any,
) -> dict[str, Any]:
    """A step that runs Python ``code``; its ``arguments`` are in ``sys.argv[1:]``. ``more``: see ``step``."""
    task = {"image": image, "command": ["python", "-c", HERE + code, *arguments], "env": dict(env or {})}
    return step(id, task=task, outputs=outputs, **more)


class _Output:
    """What a program prints, in pieces, until it ends. ``close`` stops the reading; the program goes on."""

    def __init__(self, process: subprocess.Popen) -> None:
        self.process, self.closed = process, False

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        while not select.select([self.process.stdout], [], [], 0.02)[0]:
            if self.closed:
                raise ProviderError("docker_stream_lost", "Execution output stream was interrupted")
        chunk = self.process.stdout.read1(65536)
        if not chunk:
            self.process.wait()
            raise StopIteration
        return chunk

    def close(self) -> None:
        self.closed = True


class LocalDocker:
    """A container engine whose containers are names, and whose programs are processes of this machine. It
    outlives a worker service, as Docker does.

    ``images``: on the machine already. ``registry``: what can be pulled, and the error that ends a pull.
    ``tags``: which image by its digest a name with a tag stands for.
    ``may_pull``: a pull waits for it. ``busy_gpus``: GPUs that a program outside KHAI uses."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.images = {IMAGE}
        self.registry: dict[str, Exception | None] = {}
        self.tags: dict[str, str] = {}
        self.may_pull = threading.Event()
        self.may_pull.set()
        self.busy_gpus: set[str] = set()
        self.gpus: tuple[str, ...] = ()  # the names of the machine's GPUs
        self.profiles: dict[str, ContainerSpec] = {}  # every container ever made, by its Docker name
        self.containers: dict[str, dict[str, Any]] = {}
        self.programs: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()

    # ---- readiness
    def check_ready(self, profile: ContainerSpec) -> None:
        if profile.image not in self.images:
            raise CapabilityError("container_image_missing", "The image is not here")

    def check_prerequisites(self, gpu_devices: tuple[str, ...] = ()) -> None:
        pass

    def check_gpus_free(self, gpu_devices: tuple[str, ...]) -> None:
        if self.busy_gpus & set(gpu_devices):
            raise ProviderError("gpu_in_use", "Another program uses the GPU", retryable=True)

    def check_pull_access(self, profile: ContainerSpec) -> None:
        if profile.image not in self.images and profile.image not in self.registry:
            raise ProviderError("image_not_in_registry", "The registry has no such image")

    def pull_image(self, profile: ContainerSpec) -> None:
        assert self.may_pull.wait(PROBLEM_SECONDS)
        if self.registry[profile.image] is not None:
            raise self.registry[profile.image]
        self.images.add(profile.image)

    def fetch_image(self, image: str) -> str:
        pinned = self.tags.get(image, image)
        if pinned not in self.images:
            assert self.may_pull.wait(PROBLEM_SECONDS)
            if pinned not in self.registry:
                raise ProviderError("image_not_in_registry", "The registry has no such image")
            if self.registry[pinned] is not None:
                raise self.registry[pinned]
            self.images.add(pinned)
        return pinned

    # ---- containers
    def inspect_container(self, name_or_id: str) -> ContainerObservation | None:
        with self.lock:
            for container in self.containers.values():
                if name_or_id in (container["id"], container["name"]):
                    return ContainerObservation(
                        container_id=container["id"],
                        image_id="image",
                        running=container["running"],
                        labels=container["labels"],
                        image_reference=container["profile"].image,
                        exit_code=None if container["running"] else 0,
                        oom_killed=False,
                    )
        return None

    def create_container(self, profile: ContainerSpec, name: str, labels: Mapping[str, str]) -> str:
        with self.lock:
            assert all(container["name"] != name for container in self.containers.values()), name
            for mount in profile.mounts:
                assert Path(mount.source).exists(), f"Docker would refuse the mount of {mount.source}"
            container = {
                "id": uuid.uuid4().hex,
                "name": name,
                "profile": profile,
                "labels": dict(labels),
                "running": False,
            }
            self.containers[container["id"]] = container
            self.profiles[name] = profile
            return container["id"]

    def start_container(self, container_id: str) -> None:
        self.containers[container_id]["running"] = True

    def stop_container(self, container_id: str, timeout_seconds: int = 10) -> None:
        with self.lock:
            self.containers[container_id]["running"] = False
            programs = [one for one in self.programs.values() if one["container"] == container_id]
        for program in programs:
            if program["process"] is not None and program["process"].poll() is None:
                os.killpg(program["process"].pid, signal.SIGKILL)
                program["process"].wait()

    def remove_container(self, container_id: str) -> None:
        with self.lock:
            assert not self.containers[container_id]["running"]
            del self.containers[container_id]

    def container_logs(self, container_id: str, *, tail: int = 100, max_bytes: int = 65536) -> bytes:
        return b""

    # ---- programs
    def create_exec(
        self, container_id: str, spec: ContainerSpec, secrets: Mapping[str, str] | None = None
    ) -> str:
        with self.lock:
            assert self.containers[container_id]["running"]
            program = {"container": container_id, "spec": spec, "secrets": dict(secrets or {})}
            program |= {"process": None, "id": uuid.uuid4().hex}
            self.programs[program["id"]] = program
            return program["id"]

    def start_exec(self, exec_id: str) -> Iterator[bytes]:
        program = self.programs[exec_id]
        profile = self.containers[program["container"]]["profile"]
        paths = [(mount.target, mount.source) for mount in profile.mounts]
        paths.sort(key=lambda pair: -len(pair[0]))
        spec = program["spec"]
        environment = {
            "PATH": os.environ["PATH"],
            PATHS: json.dumps(paths),
            GPUS: json.dumps([self.gpus[int(index)] for index in profile.resources.gpu_devices]),
            OF_IMAGE: profile.image,
            **{name: _real(value, paths) for name, value in spec.environment.items()},
            **program["secrets"],
        }
        program["process"] = self.process([_real(argument, paths) for argument in spec.argv], environment)
        return _Output(program["process"])

    def process(self, argv: list[str], environment: dict[str, str]) -> Any:
        """The process that does what ``argv`` does in a container, in a session of its own."""
        return subprocess.Popen(
            [sys.executable if argument == "python" else argument for argument in argv],
            env=environment,
            cwd=self.folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def inspect_exec(self, exec_id: str) -> ExecObservation:
        program = self.programs[exec_id]
        process = program["process"]
        code = 0 if process is None else process.poll()
        return ExecObservation(
            running=process is not None and code is None,
            exit_code=128 - code if code is not None and code < 0 else code,
            pid=process.pid if process else 0,
            container_id=program["container"],
        )

    def close(self) -> None:
        pass

    # ---- what a test asks
    def open_containers(self) -> list[str]:
        """The containers that are there now."""
        with self.lock:
            return [container["name"] for container in self.containers.values()]

    def started(self) -> list[tuple[str, ...]]:
        """The command of every program that was started, in order."""
        with self.lock:
            return [one["spec"].argv for one in self.programs.values() if one["process"] is not None]

    def wait(self) -> None:
        """Wait until every program has ended."""
        for program in self.programs.values():
            program["process"].wait(PROBLEM_SECONDS)

    def kill(self) -> None:
        """End all processes."""
        for container_id in list(self.containers):
            self.stop_container(container_id)


def _real(text: str, paths: Iterable[tuple[str, str]]) -> str:
    """``text`` with the path of a container in it as it is on this machine: the path of a mount, or one below
    it, but not one that only starts with the same letters (``inputs`` and ``inputs-best.json``)."""
    for inside, real in paths:
        changed = re.sub(re.escape(inside) + r"(?![\w.-])", lambda _: real, text)
        if changed != text:
            return changed
    return text


class Bucket:
    """Object storage in memory: what the gateway's own login moves (``uploads``, ``downloads``), the URLs it
    signs for workers, and the requests that workers make to them. ``down``: every request fails.
    ``lose_downloads``: how many of the gateway's next downloads fail; ``lose_uploads``: of the workers' next
    uploads. ``may_upload``: a worker's upload waits for it; ``uploading``: one waits now."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.uploaded: list[str] = []
        self.fetched: list[str] = []  # by workers
        self.down, self.lose_downloads, self.lose_uploads = False, 0, 0
        self.may_upload, self.uploading = threading.Event(), False
        self.may_upload.set()

    async def uploads(self, files: Mapping[str, Path]) -> None:
        self._up()
        for url, path in files.items():
            self.objects[url] = Path(path).read_bytes()
            self.uploaded.append(url)

    async def downloads(self, files: Mapping[str, Path]) -> None:
        if self.lose_downloads:
            self.lose_downloads -= 1
            raise ProviderError("storage_unreachable", "The object storage does not answer", retryable=True)
        self._up()
        for url, path in files.items():
            Path(path).write_bytes(self.objects[url])

    def _up(self) -> None:
        if self.down:
            raise ProviderError("storage_unreachable", "The object storage does not answer", retryable=True)

    async def resolve(self, worker: WorkerRegistration, request: Any) -> ObjectUrlReply:
        method = {ObjectAccess.READ: "GET", ObjectAccess.WRITE: "PUT", ObjectAccess.LIST: "GET"}
        return ObjectUrlReply(
            request_id=request.request_id,
            method=method[request.access],
            url=request.url.replace("s3://", "https://storage.invalid/"),
            expires_at="2099-01-01T00:00:00Z",
        )

    def __call__(self) -> "Bucket":
        return self

    def download(self, url: str, destination: Any, cancel: threading.Event) -> None:
        self._up()
        name = url.replace("https://storage.invalid/", "s3://")
        if name not in self.objects:
            raise ProviderError("storage_request_failed", "404", details={"status_code": 404})
        self.fetched.append(name)
        destination.write(self.objects[name])

    def upload(self, url: str, source: Path, cancel: threading.Event) -> None:
        while not self.may_upload.wait(0.01):
            self.uploading = True
            if cancel.is_set():
                raise ProviderError("transfer_cancelled", "The transfer was cancelled")
        if self.lose_uploads:
            self.lose_uploads -= 1
            raise ProviderError("storage_unavailable", "503", retryable=True)
        self._up()
        self.objects[url.replace("https://storage.invalid/", "s3://")] = source.read_bytes()

    def close(self) -> None:
        pass


class GatewayLoop:
    """The event loop of the gateway and of the workers, on a thread of its own."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="bench-loop", daemon=True)
        self.thread.start()

    def run(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(PROBLEM_SECONDS)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(PROBLEM_SECONDS)
        self.loop.close()


class Machine:
    """A worker machine with one GPU of each name. ``shared``: it has the gateway's folders. ``here``: it is
    the gateway's own machine. ``runtime``: its container engine. ``openshell``: the client of its OpenShell;
    None: it has no OpenShell. ``stop`` ends its worker service and leaves its programs running,
    as a real one (``killed``: in the middle of what it does); ``start`` starts it again."""

    def __init__(
        self,
        worker_id: str,
        *gpus: str,
        shared: bool = True,
        here: bool = True,
        runtime: Callable[[Path], LocalDocker] = LocalDocker,
        openshell: Any = None,
    ) -> None:
        self.worker_id, self.gpus, self.shared, self.here = worker_id, gpus, shared, here
        self.runtime, self.openshell = runtime, openshell
        self.scope = AccessScope(user_id="user", workspace_id="workspace")
        self.worker: ExecutionWorker | None = None

    def join(self, bench: "Bench") -> None:
        """Put the machine beside the gateway and start its worker service."""
        self.bench, self.folder = bench, bench.folder / self.worker_id
        (self.folder / "data").mkdir(parents=True)
        self.docker = self.runtime(self.folder)
        self.docker.gpus = self.gpus
        self.start()

    def start(self) -> None:
        self.bench.loop.run(self._start())

    def stop(self, *, killed: bool = False) -> None:
        self.bench.loop.run(self._stop(killed))
        until(lambda: self.worker_id not in self.bench.connected(), "the gateway sees that the worker left")

    def disconnect(self) -> None:
        """Break its connection to the gateway. It makes a new one by itself."""

        async def abort() -> None:
            self.bench.listener._connections[self.worker_id].abort()

        self.bench.loop.run(abort())

    def lose_count(self) -> None:
        """Break its count of GPU time, as a disk that does not answer does. Its worker service then stops
        every container and ends."""

        def broken(*_: Any, **__: Any) -> None:
            raise ProviderError("worker_accounting_unavailable", "Worker accounting cannot be persisted")

        async def lose() -> None:
            self.worker.accounting.tick = broken
            with pytest.raises(ProviderError):
                await asyncio.wait_for(self.task, PROBLEM_SECONDS)
            await self._leave()

        self.bench.loop.run(lose())

    async def _start(self) -> None:
        roots = (self.folder, *(self.bench.shared_folders if self.shared else ()))
        self.transfers = WorkerTransfers(self.folder / "data", http_factory=self.bench.bucket)
        sandboxes = None
        if self.openshell is not None:
            sandboxes = WorkerSandboxes(self.folder / "state", lambda: self.openshell)
        self.worker = await asyncio.to_thread(
            ExecutionWorker,
            scope=self.scope,
            target_id=f"{self.worker_id}-host",
            state_dir=self.folder / "state",
            runtime=self.docker,
            launch_policy=LaunchPolicy(
                allowed_mount_roots=roots,
                docker_socket=self.folder / "docker.sock",
                data_dir=self.folder / "data",
            ),
            max_active_projects=8,
            transfers=self.transfers,
            sandboxes=sandboxes,
        )
        await self.worker.start()
        self.service = WorkerService(self.worker, safeguard_interval_seconds=0.05)
        gpus = tuple(
            GpuInfo(index=index, name=name, memory_mib=97_887) for index, name in enumerate(self.gpus)
        )
        connection = WorkerConnection(
            WorkerRegistration(
                worker_id=self.worker_id,
                instance_id=uuid.uuid4().hex,
                scope=self.scope,
                target_id=f"{self.worker_id}-host",
                gpus=gpus,
                machine_id=THIS_MACHINE if self.here else "f" * 64,
                sandbox_error=None if sandboxes else NO_SANDBOXES,
            ),
            "127.0.0.1",
            self.bench.port,
            dispatch=self.service.dispatch,
            reject_admission=self.service.reject,
            on_host_contact=self.worker.record_host_contact,
            contact_clock=self.worker.clock,
            heartbeat_interval_seconds=1.0,
            reconnect_delay_seconds=0.05,
        )
        self.transfers.bind(connection.resolve_object_url, connection.move_object_part)
        self.worker.credentials = connection.resolve_credential
        self.stopping = asyncio.Event()
        self.task = asyncio.create_task(self.service.run(connection, self.stopping))
        await self.bench.listener.wait_for_worker(self.worker_id, timeout_seconds=PROBLEM_SECONDS)

    async def _stop(self, killed: bool = False) -> None:
        if self.worker is None:
            return
        for task in self.worker._tasks.values() if killed else ():
            task.cancel()
        self.stopping.set()
        await self.task
        await self._leave()

    async def _leave(self) -> None:
        await self.service.close()
        await self.worker.shutdown()
        self.worker = None


class Bench(Site):
    """A site whose steps run on worker machines, as they do at a user's. ``storage``: it has object storage.
    A machine without the gateway's folders gets its files over the worker channel when it has none
    (``CHANNEL`` says the same as False here, and reads better beside ``shared=not storage``).
    ``keys``: the environment variables whose values the gateway gives to workers. ``formats``: the checks of
    the formats whose value is JSON. ``STATE``: the folder for what the gateway and its workers share besides
    the data and the models, and ``JOBS``: the one in it for the steps that run."""

    FILE_STORE = ObjectStore
    STATE, JOBS = "state", "jobs"

    def __init__(
        self,
        folder: Path,
        *machines: Machine,
        storage: bool | str = False,
        services: Services | None = None,
        keys: tuple[str, ...] = (),
        formats: Mapping[str, Any] | None = None,
        site: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> None:
        self.data, self.skills = folder / "data", folder / "skills"
        self.models, state = folder / "models", folder / self.STATE
        for one in (self.data, self.skills, self.models, state):
            one.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.jobs = state / self.JOBS
        self.shared_folders = (self.data, self.models, state)
        self.storage, self.keys, self.site_options = storage is True, keys, dict(site or {})
        self.services = services or Services()
        self.objects = self.FILE_STORE(state / "objects")
        self.formats = dict(formats or {})
        self.bucket, self.loop, self.port = Bucket(), GatewayLoop(), 0
        self._listen()
        self.machines = {machine.worker_id: machine for machine in machines}
        for machine in machines:
            machine.join(self)
        super().__init__(folder, options=options.pop("options", replace(FAST, poll_seconds=0.02)), **options)

    @property
    def journals(self) -> Path:
        """The folder in which the gateway writes down what it sends to its workers."""
        return self.folder / self.STATE / "journals"

    @property
    def relay_folder(self) -> Path:
        """Where files of workers are on their way over the channel."""
        return self.folder / self.STATE / "relay"

    def _listen(self) -> None:
        self.relay = GatewayFiles(self.relay_folder, spare_bytes=0)

        async def listen() -> HostWorkerListener:
            listener = HostWorkerListener(
                "127.0.0.1",
                self.port,
                object_urls=self.bucket if self.storage else None,
                credentials=self.keys,
                jobs=JournaledJobs(self.journals / JOBS_JOURNAL),
                files=self.relay,
            )
            await listener.start()
            return listener

        self.listener = self.loop.run(listen())
        self.port = self.listener.bound_port

    def _computes(self) -> WorkerComputes:
        """The gateway's workers, as its engine calls them."""
        moves = (self.bucket.uploads, self.bucket.downloads) if self.storage else (None, None)
        computes = WorkerComputes(self.listener, self.journals, None, TIMINGS, *moves, relay=self.relay)
        computes.start(self.loop.loop)
        return computes

    def _engine(self) -> WorkflowEngine:
        self.store = WorkflowStore(self.folder / "engine.sqlite", clock=self.clock)
        self.computes = self._computes()
        settings = {
            "jobs": self.jobs,
            "folders": (
                SiteFolder(self.data.resolve(), PurePosixPath("/khai/data")),
                SiteFolder(self.models.resolve(), PurePosixPath("/khai/models"), whole=True),
            ),
            "storage_url": STORAGE_URL if self.storage else None,
        }
        self.containers = SiteContainers(self.computes, ContainerSite(**{**settings, **self.site_options}))
        self.steps = DockerSteps(self.containers, self.tasks())
        return WorkflowEngine(
            self.store,
            self.runners(),
            self.computes,
            options=self.options,
            clock=self.clock,
            earlier_plans=lambda plan_id: self.earlier_plans(plan_id),
            holds=self.objects.holds,
        )

    def earlier_plans(self, plan_id: str) -> Sequence[str]:
        """The plans whose results a plan may use besides its own."""
        return ()

    def tasks(self) -> dict[str, Any]:
        """What the containers of this site can run, by the word on a step card."""
        services = lambda plan_id: self.services  # noqa: E731
        exchange = Exchange(self.objects, self.formats)
        return {"command": CommandTask(exchange, SkillFolders(self.skills), services)}

    def runners(self) -> dict[StepType, Any]:
        """The runner of each type of step."""
        return {StepType.DOCKER: self.steps}

    def restart(self) -> None:
        """Stop the gateway and start it again: its engine, its computes and its listener. What it was doing
        ends with it, as with a process. The workers connect again by themselves."""
        self._stop_gateway()
        self.loop.run(self.listener.close())
        for thread in threading.enumerate():
            if thread.name.startswith("khai-step"):
                thread.join(PROBLEM_SECONDS)
        self._listen()
        until(lambda: len(self.connected()) == len(self.machines), "the workers connect again")
        self.engine = self._engine()

    def close(self) -> None:
        """Stop everything."""
        self._stop_gateway()
        for machine in self.machines.values():
            machine.docker.may_pull.set()
            self.loop.run(machine._stop())
            machine.docker.kill()
        self.loop.run(self.listener.close())
        self.loop.close()

    def _stop_gateway(self) -> None:
        self.engine.close()
        until(lambda: not self.engine.driven(), "the engine lets go of its runs")
        self._close_parts()

    def _close_parts(self) -> None:
        """Close what belongs to the engine."""
        self.store.close()

    # ---- what a test asks
    def connected(self) -> list[str]:
        """The workers connected now."""
        return [worker.worker_id for worker in self.listener.workers()]

    def docker(self, worker_id: str = "w1") -> LocalDocker:
        """The container engine of a machine."""
        return self.machines[worker_id].docker

    def step_folder(self, name: str, run_id: str = "run-1") -> Path:
        """The folder of a step in the run's folder."""
        return self.folder / "runs" / run_id / "steps" / name

    def error(self, name: str) -> dict[str, Any]:
        """Why a step failed."""
        record = next(one for one in reversed(self.store.tries("run-1")) if one.key.step == name)
        return dict(record.error or {})


@contextmanager
def benches(
    fallback: Path, kind: type[Bench] = Bench, machine: Callable[[], Machine] = lambda: Machine("w1", RTX)
) -> Iterator[Callable[..., Bench]]:
    """Makes benches of one ``kind``, each with one worker (``machine``) unless told otherwise, and closes
    them in the end. ``fallback``: see ``fast_folder``."""
    opened = []

    def make(*machines: Machine, **options: Any) -> Bench:
        folder, clean = fast_folder(fallback)
        opened.append((kind(folder, *(machines or (machine(),)), **options), clean))
        return opened[-1][0]

    try:
        yield make
    finally:
        for one, clean in opened:
            one.close()
            clean()


def fast_folder(fallback: Path) -> tuple[Path, Any]:
    """A folder for a bench, and how to delete it: in memory when there is room, because the databases of the
    gateway and the workers sync often."""
    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free > 256 * 1024**2:
        scratch = tempfile.TemporaryDirectory(prefix="khai-", dir="/dev/shm", ignore_cleanup_errors=True)
        return Path(scratch.name), scratch.cleanup
    return fallback, lambda: None
