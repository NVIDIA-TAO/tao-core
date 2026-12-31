# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The containers of a site: what all steps that run on a worker have in common, whatever runs in them.

``SiteContainers`` says what the container of a try is like, asks the worker whether it can run it, finds out
how files reach the worker, and closes the container. ``containers.Container`` is one container.
"""

import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.contracts.images import ImageState
from khai.core.contracts.jobs import ContainerSpec, ResourceRequirements
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import READINESS_GPU, READINESS_GPU_FREE, READINESS_IMAGE
from khai.core.errors import KhaiError
from khai.core.workflow.cards import NO_NETWORK
from khai.core.workflow.names import Cause
from khai.harness.logs import log_event
from khai.harness.workflow.containers import (
    CALL_SECONDS,
    KEEP_OPEN,
    MOVE_SECONDS,
    Computes,
    Container,
    busy,
    pull_image,
    step_error,
)
from khai.harness.workflow.files import (
    OTHER_FOLDER,
    UNWRITABLE,
    FileRecord,
    GatewayChannel,
    MoveFiles,
    ObjectStorage,
    SharedFolders,
    SiteFolder,
    unshared_reasons,
    written_token,
)
from khai.harness.workflow.steps import ScriptCall, StepCall, StepFailed

_LOGGER = logging.getLogger(__name__)

# The rights a container keeps: what ``root`` in it needs to own the files that it makes, and to change user.
KEPT_CAPABILITIES = ("CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "SETGID", "SETUID")
MAX_PROCESSES = 16384
_UNITS = {"b": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}


@dataclass(frozen=True)
class ContainerSite:
    """What all containers of a site have in common.

    ``jobs``: the tries' own folders here, which a program sees below ``inside``. ``folders``: the site's
    folders that steps may read. ``storage_url``: the object URL prefix through which a worker without these
    folders gets its files (None: such a worker cannot run steps). ``user``: the account that programs run
    as (None: the image's). ``shm``: the shared memory that each of them gets; one whose card asks for more
    gets that. ``min_free_bytes``: a worker with less free disk space starts no step. ``news_seconds``: how
    often the log of a running program is saved, and how far it is. ``ending_seconds``: how long a program may
    take to end by itself when it is asked to, before its container is stopped."""

    jobs: Path
    folders: tuple[SiteFolder, ...] = ()
    inside: PurePosixPath = PurePosixPath("/khai/jobs")
    storage_url: str | None = None
    user: str | None = None
    shm: str | None = None
    min_free_bytes: float = 0.0
    news_seconds: float = 15.0
    ending_seconds: float = 30.0


class SiteContainers:
    """The containers of the ``site`` on the gateway's workers (``computes``): one for each try of a step that
    runs on one."""

    def __init__(self, computes: Computes, site: ContainerSite) -> None:
        self.computes, self.site = computes, site
        self.record = FileRecord(site.jobs.parent / "files.sqlite")
        self._ways: dict[tuple[str, str], str] = {}  # (worker, its start) -> how files reach it
        self._asked: dict[str, tuple[str, FileRecord]] = {}  # run -> the storage it was asked to use
        self._checking = threading.Lock()  # one check of the folders at a time: they hold one token each

    def of(self, call: StepCall | ScriptCall) -> Container:
        """The container of a try."""
        return Container(self.computes.for_worker(call.placement.worker_id), call)

    def connected(self, worker_id: str) -> bool:
        """Whether the worker is connected now."""
        return any(worker.worker_id == worker_id for worker in self.computes.workers())

    def worker(self, call: StepCall | ScriptCall) -> WorkerRegistration:
        """The worker of a try. ``StepFailed`` (``worker_lost``) when it is not connected."""
        worker_id = call.placement.worker_id
        for worker in self.computes.workers():
            if worker.worker_id == worker_id:
                return worker
        raise StepFailed(
            Cause.WORKER_LOST, f"The worker {worker_id} is not connected", {"worker_id": worker_id}
        )

    def pull(self, worker_id: str, image: str) -> ImageState:
        """Let the worker pull an image, and say how far that is (``images.ImagePort``)."""
        return pull_image(self.computes.for_worker(worker_id), image)

    @contextmanager
    def told(self, call: StepCall | ScriptCall) -> Iterator[None]:
        """An error of the compute, as the engine knows it."""
        try:
            yield
        except KhaiError as error:
            raise step_error(error, call.placement.worker_id) from error

    # ---- before it is opened -----------------------------------------------------------------------------
    def profile(
        self, call: StepCall | ScriptCall, mounts: Mapping[str, Any], user: str | None
    ) -> ContainerSpec:
        """The container of a try, in which nothing runs yet: only what the card asks for, and few rights.
        ``mounts``: what it sees, as the way of its files gives them. ``user``: who its programs run as."""
        if isinstance(call, ScriptCall):
            wanted, image = {}, call.image
        else:
            wanted, image = call.step.requirements, call.step.task["image"]
        gpus = call.placement.gpus
        options: dict[str, Any] = {
            "init": True,
            "cap_drop": ["ALL"],
            "cap_add": list(KEPT_CAPABILITIES),
            "security_opt": ["no-new-privileges:true"],
            "pids_limit": MAX_PROCESSES,
        }
        if shm := [size for size in (wanted.get("shm"), self.site.shm) if size]:
            options["shm_size"] = max(shm, key=_bytes)
        if user:
            options["user"] = user
        if wanted.get("network", NO_NETWORK) == NO_NETWORK:
            options["network_mode"] = "none"
        devices = {"NVIDIA_VISIBLE_DEVICES": "void"}  # no GPU, also where Docker gives them to all containers
        if gpus:
            devices = {"CUDA_VISIBLE_DEVICES": ",".join(str(number) for number in range(len(gpus)))}
        cpus, memory = wanted.get("cpus"), wanted.get("memory")
        return ContainerSpec(
            image=image,
            argv=KEEP_OPEN,
            environment=devices,
            resources=ResourceRequirements(
                cpu_millis=round(cpus * 1000) if cpus else None,
                memory_bytes=_bytes(memory) if memory else None,
                gpu_devices=tuple(str(index) for index in gpus),
            ),
            docker_options=options,
            **mounts,
        )

    def check_ready(self, container: Container, profile: ContainerSpec) -> None:
        """Ask the worker, before anything is opened there, whether it can run the container. ``StepFailed``
        when it cannot, ``StepDeferred`` when it cannot now."""
        worker_id = container.worker_id
        errors, free = container.readiness(profile)
        for check, cause in (
            (READINESS_IMAGE, Cause.IMAGE_PULL_FAILED),
            (READINESS_GPU, Cause.WORKER_NOT_READY),
        ):
            if check in errors:
                raise StepFailed(
                    cause, f"Worker {worker_id}: {errors[check]}", {"worker_id": worker_id, "check": check}
                )
        if free < self.site.min_free_bytes:
            raise StepFailed(
                Cause.WORKER_NOT_READY,
                f"The disk of the worker {worker_id} has {free / 1e9:.1f} GB free, and a step needs"
                f" {self.site.min_free_bytes / 1e9:g} GB. Free some space there",
                {"worker_id": worker_id, "check": "disk", "free_bytes": free},
            )
        if READINESS_GPU_FREE in errors:
            code = errors[READINESS_GPU_FREE].partition(":")[0]
            raise busy(code, worker_id) or busy("gpu_in_use", worker_id)

    # ---- how files reach a worker ------------------------------------------------------------------------
    def through_storage(self, run_id: str, url: str, folder: Path) -> None:
        """Let the files of this run go through the object storage at ``url``, although its worker may have
        the site's folders: somebody wants to know whether that works. ``folder``: of the run, for what is
        known of the files there."""
        folder.mkdir(parents=True, exist_ok=True)
        self._asked[run_id] = (url, FileRecord(folder / "files.sqlite"))

    def forget_way(self, run_id: str) -> None:
        """The run has ended."""
        self._asked.pop(run_id, None)

    def way(self, worker: WorkerRegistration, container: Container) -> SharedFolders | ObjectStorage:
        """How files reach this worker: it has the site's folders, object storage carries them, or they go
        over its connection with the gateway. Checked once each time a worker starts."""
        if container.call.key.run_id in self._asked:
            return self.way_of_kind(ObjectStorage.KIND, container)
        kept = (worker.worker_id, worker.instance_id)
        with self._checking:
            if kept not in self._ways:
                unshared = self._unshared(container)
                self._ways[kept] = SharedFolders.KIND if not unshared else self._carrier(worker, unshared)
                log_event(
                    _LOGGER,
                    "workflow.files_way",
                    worker_id=worker.worker_id,
                    way=self._ways[kept],
                    unshared=unshared,
                )
        return self.way_of_kind(self._ways[kept], container)

    def way_of_kind(self, kind: str, container: Container) -> SharedFolders | ObjectStorage:
        """The way with this ``KIND`` to the worker of ``container``."""
        if kind == SharedFolders.KIND:
            return SharedFolders(self.site.jobs)
        if kind == GatewayChannel.KIND:
            return GatewayChannel(self.site.jobs, container.worker_id, self.record, self.computes.relay)
        compute = container.compute
        url, record = self._asked.get(container.call.key.run_id, (self.site.storage_url, self.record))
        return ObjectStorage(
            self.site.jobs,
            url,
            container.worker_id,
            record,
            _mover(compute, compute.uploads),
            _mover(compute, compute.downloads),
        )

    def _carrier(self, worker: WorkerRegistration, unshared: Mapping[str, str]) -> str:
        """What carries the files to a worker without the site's folders. ``StepFailed`` when nothing does."""
        if self.site.storage_url is not None:
            return ObjectStorage.KIND
        if self.computes.relay is not None:
            return GatewayChannel.KIND
        raise StepFailed(
            Cause.WORKER_NOT_READY,
            f"The worker {worker.worker_id} does not have the gateway's folders"
            f" ({unshared_reasons(unshared)}), and this site has neither object storage nor a gateway that"
            " carries files",
            {"worker_id": worker.worker_id, "unshared": dict(unshared)},
        )

    def _unshared(self, container: Container) -> dict[str, str]:
        """The site's folders that the worker does not see as the gateway does, each with the reason. The
        gateway writes a new random token into each folder, and the worker reads it back."""
        self.site.jobs.mkdir(parents=True, exist_ok=True)
        folders = [self.site.jobs, *(folder.source for folder in self.site.folders)]
        tokens = {str(folder): written_token(folder) for folder in folders}
        unwritable = {folder: UNWRITABLE for folder, token in tokens.items() if token is None}
        read, errors = container.folder_tokens([folder for folder in tokens if folder not in unwritable])
        others = {folder: OTHER_FOLDER for folder, token in read.items() if token != tokens[folder]}
        return {**unwritable, **errors, **others}

    # ---- its end -----------------------------------------------------------------------------------------
    def let_go(self, call: StepCall | ScriptCall, container: Container) -> None:
        """Close the container with all that runs in it. When the worker does not answer, ``close_plan`` does
        it later, or the worker by itself."""
        if not self.connected(container.worker_id):
            return
        try:
            container.close()
        except (KhaiError, StepFailed) as error:
            _LOGGER.warning("The container of the step %s may still be open: %s", call.key, error)

    def close_plan(self, plan_id: str) -> None:
        """Close what is still open of a plan that has ended. Each step closes its own container, but its
        worker may not have answered then."""
        for worker in self.computes.workers():
            compute = self.computes.for_worker(worker.worker_id)
            try:
                compute.call(lambda controller: controller.close_plan(plan_id), CALL_SECONDS)
            except KhaiError as error:
                _LOGGER.warning(
                    "Containers of the plan %s may still be open on the worker %s: %s",
                    plan_id,
                    worker.worker_id,
                    error.code,
                )


def _bytes(size: str) -> int:
    """A size as cards and site files write it (``16g``, ``512M``, ``4096``) in bytes."""
    number, unit = (size[:-1], size[-1].lower()) if size[-1].isalpha() else (size, "b")
    return int(number) * _UNITS[unit]


def _mover(compute: Any, move: Any) -> MoveFiles:
    """Moves files between here and the object storage with the gateway's own login."""

    def run(files: Mapping[str, Path]) -> None:
        if not files:
            return
        if move is None:
            raise StepFailed(Cause.WORKER_NOT_READY, "The gateway has no login for the object storage")
        compute.call(lambda _controller: move(files), MOVE_SECONDS)

    return run


__all__ = ["ContainerSite", "SiteContainers"]
