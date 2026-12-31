# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One try's container on its worker: open it, move files, run the program, look at it, close it.

For KHAI's worker module a container is a Project and what runs in it is a Job. Both have the name of the try
(``try_name``), and the gateway's compute journals keep them, so a gateway that starts again finds them. Every
call here goes through the gateway's compute, which waits for a lost worker to come back.

The scripts of an agent do not run in the container. The worker makes a sandbox beside it, with its image, its
files and its GPUs, and closing the container deletes that too.
"""

import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_key,
)
from khai.core.contracts.images import ImageState
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    JobHandle,
    JobKey,
    JobSnapshot,
    JobSpec,
    JobState,
    ObjectLinks,
    ObjectTransfer,
)
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.contracts.worker_channels import OutdatedWorker, WorkerRegistration
from khai.core.cv.validation import digest
from khai.core.errors import KhaiError
from khai.core.workflow.names import Cause
from khai.harness.masking import mask_secrets
from khai.harness.workflow.files import NotMoved, Relay
from khai.harness.workflow.steps import ScriptCall, StepCall, StepDeferred, StepFailed

# What a container itself runs until its program comes: nothing. Any image has a shell.
KEEP_OPEN = ("sh", "-c", "trap 'exit 0' TERM INT; while :; do sleep 3600 & wait $!; done")
LOG_LINES, LOG_BYTES = 10_000, 262_144  # the most that a worker gives at once

CALL_SECONDS = 120.0  # one question to a worker
SLICE_SECONDS = 15.0  # a call that waits for the worker comes back this often, to see whether to stop
MAKE_SANDBOX_SECONDS = 600.0  # how long a worker may take for it; it gives up by itself before
STOP_SECONDS = 180.0  # how long a worker may take to confirm that a container has stopped
MOVE_SECONDS = 6 * 3600.0  # how long one batch of files may take

NO_ANSWER = frozenset(  # the worker does not answer, although the call was made again for minutes
    {
        "worker_connection_unavailable",
        "worker_disconnected",
        "compute_worker_unavailable",
        "worker_reply_timeout",
        "worker_busy",
        "compute_call_timeout",
        "compute_not_started",
        "worker_unavailable",
        "worker_accounting_unavailable",
    }
)
START_LOST = "job_start_uncertain"  # the worker went down as it started a program: nobody knows if it ran
_BUSY = {  # the worker is fine, but it cannot take the step now: what the step waits for
    "worker_project_capacity": "room for one more container on the worker {worker}",
    "worker_gpu_busy": "its GPUs on the worker {worker}, which another container uses",
    "gpu_in_use": "its GPUs on the worker {worker}, which a program outside KHAI uses",
    "image_pull_busy": "the worker {worker} to finish pulling other images",
    "host_contact_expired": "the worker {worker} to hear from the gateway again",
}
_WRONG_SETTINGS = frozenset(
    {
        "unsupported_docker_option",
        "invalid_docker_option",
        "invalid_container_request",
        "invalid_sandbox_user",
    }
)
_NO_IMAGE = "none@sha256:" + "0" * 64  # for a question about folders, which runs no container


class Computes(Protocol):
    """The gateway's workers. ``for_worker(id)`` has ``call(work, timeout_seconds)``, which runs
    ``work(controller)`` against that worker, and the gateway's ``timings``, ``uploads`` and ``downloads``.
    ``relay``: gives workers files over their connection with the gateway, and takes theirs; None: it does
    not."""

    relay: Relay | None

    def workers(self) -> Sequence[WorkerRegistration]:
        """The workers connected now."""
        ...

    def outdated_workers(self) -> Sequence[OutdatedWorker]:
        """The workers that cannot be used until a person upgrades them."""
        ...

    def for_worker(self, worker_id: str) -> Any:
        """The compute of one worker."""
        ...


def try_name(call: StepCall | ScriptCall) -> str:
    """The name of a try's container, of its program and of its folder. A step that waited may start on
    another worker or on other GPUs without using up a try, so these are part of the name."""
    key, place = call.key, call.placement
    name = f"{key.run_id}.{key.step}.r{key.round}.t{key.attempt}"
    if place is None:  # it runs here, on no worker
        return name
    return f"{name}.{digest({'worker': place.worker_id, 'gpus': list(place.gpus)})[:8]}"


@dataclass(frozen=True)
class Seen:
    """The program and its container, as the worker saw them last."""

    job: JobSnapshot
    project: ProjectSnapshot

    @property
    def over(self) -> bool:
        """Whether nothing runs any more, or the worker will never know whether it does."""
        lost = self.job.error is not None and self.job.error.code == START_LOST
        return self.job.state.terminal or self.project.state.terminal or lost


class NotConfirmed(Exception):
    """The program was sent as the connection broke, and the worker has not said whether it got it."""


class Container:
    """The container of the try ``call`` on its worker. ``compute``: the gateway's compute for that worker."""

    def __init__(self, compute: Any, call: StepCall | ScriptCall) -> None:
        self.compute, self.call, self.name = compute, call, try_name(call)
        self.worker_id = call.placement.worker_id
        self.poll_seconds = compute.timings.poll_seconds
        self._handle: ProjectHandle | None = None  # once it was opened here

    def _ask(self, work: Callable[[Any], Any], seconds: float = CALL_SECONDS) -> Any:
        return self.compute.call(work, seconds)

    def _key(self, controller: Any) -> ProjectKey:
        (target_id,) = controller.plugins  # a worker's controller drives this one worker
        return ProjectKey(
            scope=controller.scope, target_id=target_id, plan_id=self.call.plan_id, project_id=self.name
        )

    def _job_key(self, controller: Any, name: str) -> JobKey:
        project = self._key(controller)
        execution = ExecutionRef(
            plan_id=project.plan_id, project_id=project.project_id, run_id=self.call.key.run_id, job_id=name
        )
        return JobKey(scope=project.scope, target_id=project.target_id, execution=execution)

    def _project(self, controller: Any, profile: ContainerSpec) -> ProjectSpec:
        idle = replace(profile, argv=KEEP_OPEN, credentials=(), progress_file=None, cancel_file=None)
        return ProjectSpec(
            key=self._key(controller),
            container=idle,
            execution_budget_seconds=self.call.limit_seconds,
            exclusive_gpus=bool(profile.resources.gpu_devices),
        )

    def _stop_if_asked(self, seconds: float = 0.0) -> None:
        """Wait ``seconds``, and give up at once when the step has to stop."""
        if self.call.stopping.wait(seconds):
            raise StepFailed(Cause.CANCELLED, "The step was stopped")

    # ---- questions to the worker -------------------------------------------------------------------------
    def readiness(self, profile: ContainerSpec) -> tuple[Mapping[str, str], int]:
        """Why the worker could not run the container, by check, and the bytes free on its disk."""
        return self._ask(
            lambda controller: _plugin(controller).check_readiness(self._project(controller, profile))
        )

    def folder_tokens(self, folders: Sequence[str]) -> tuple[Mapping[str, str], Mapping[str, str]]:
        """What the worker reads in the check file of each of these folders, and why it cannot read others."""
        mounts = tuple(
            BindMount(source=folder, target=f"/check/{number}") for number, folder in enumerate(folders)
        )
        profile = ContainerSpec(image=_NO_IMAGE, argv=KEEP_OPEN, mounts=mounts)
        return self._ask(
            lambda controller: _plugin(controller).check_mounts(self._project(controller, profile))
        )

    def is_open(self) -> bool:
        """Whether the try has a container already, from before the gateway started again."""
        newest = self._ask(lambda controller: controller.newest_generation(self._key(controller)))
        return newest is not None and not newest.state.terminal

    def look(self) -> Seen | None:
        """The program and its container now; None when the program was never started. ``NotConfirmed`` when
        the worker has not said whether it got the program."""

        async def ask(controller: Any) -> Seen | None:
            handle = await self._program(controller)
            if handle is None:
                return None
            job = await controller.get(handle)
            project = await controller.lookup_project(project_key(handle.key))
            return Seen(job, await controller.get_project(project))

        try:
            return self._ask(ask)
        except KhaiError as error:
            if error.code != "job_submission_unknown":
                raise
            raise NotConfirmed from error

    async def _program(self, controller: Any) -> JobHandle | None:
        return await controller.find_job(self._job_key(controller, self.name), self.name)

    def log(self) -> str:
        """What the program printed last, its secrets masked."""

        async def ask(controller: Any) -> str:
            handle = await self._program(controller)
            return (await controller.logs(handle, tail=LOG_LINES, max_bytes=LOG_BYTES)).text

        return mask_secrets(self._ask(ask))

    def progress(self) -> str | None:
        """What the program says about how far it is: the newest line of its progress file, as it wrote it.
        None while it says nothing."""

        async def ask(controller: Any) -> str | None:
            handle = await self._program(controller)
            return None if handle is None else await controller.progress(handle)

        return self._ask(ask)

    # ---- opening it and running things in it -------------------------------------------------------------
    def open(self, profile: ContainerSpec) -> None:
        """Open the container and wait until it runs. The worker pulls the image first when it lacks it."""

        async def prepare(controller: Any) -> Any:
            return await controller.prepare_open(self._project(controller, profile))

        def say(state: ProjectState) -> None:
            if state is ProjectState.PULLING:
                self.call.say(f"its image, which the worker {self.worker_id} pulls")

        deadline = time.monotonic() + self.compute.timings.project_ready_seconds
        while True:
            try:  # a worker that started again goes on with a pull when it is asked again
                handle = self._ask(prepare)
            except KhaiError as error:
                if error.code != "project_identity_conflict":
                    raise
                self.stop()  # the site's settings have changed since this try opened its container
                handle = self._ask(prepare)
            self._handle = handle
            try:
                self._ask(
                    lambda controller: controller.wait_project_ready(
                        handle,
                        timeout_seconds=SLICE_SECONDS,
                        poll_seconds=self.poll_seconds,
                        on_state=say,
                    ),
                    SLICE_SECONDS + CALL_SECONDS,
                )
                return
            except KhaiError as error:
                if error.code != "project_ready_timeout" or time.monotonic() > deadline:
                    raise
            self._stop_if_asked()

    def move(
        self, transfers: tuple[ObjectTransfer, ...], links: ObjectLinks | None = None
    ) -> tuple[ArtifactRef, ...]:
        """Let the worker download or upload files (``files.RunTransfers``)."""
        handle = self._submit(f"files-{uuid.uuid4().hex[:16]}", pre_transfers=transfers, links=links)
        deadline = time.monotonic() + MOVE_SECONDS
        while not (job := self._ask(lambda controller: controller.get(handle))).state.terminal:
            if time.monotonic() > deadline:
                raise NotMoved("transfers_timeout")
            self._stop_if_asked(self.poll_seconds)
        if job.state is not JobState.SUCCEEDED:
            raise NotMoved(job.error.code if job.error else job.state.value)
        return tuple(self._ask(lambda controller: controller.result(handle)).artifacts)

    def run(self, profile: ContainerSpec) -> None:
        """Start the program."""
        self._submit(self.name, container=profile)

    def _submit(self, name: str, **phases: Any) -> JobHandle:
        """Start a Job. A worker that is busy did not take it, so it is asked again."""
        deadline = time.monotonic() + self.compute.timings.submit_seconds
        while True:
            try:
                return self._ask(
                    lambda controller: controller.submit_open(
                        JobSpec(key=self._job_key(controller, name), submission_key=name, **phases),
                        submit_seconds=SLICE_SECONDS,
                        poll_seconds=self.poll_seconds,
                    ),
                    SLICE_SECONDS + CALL_SECONDS,
                )
            except KhaiError as error:
                not_taken = error.info.details.get("request_admission") == "not_dispatched"
                if not not_taken or time.monotonic() > deadline:
                    raise
            self._stop_if_asked()

    # ---- the scripts of an agent -------------------------------------------------------------------------
    def open_sandbox(self) -> None:
        """Let the worker make the sandbox beside the open container, and wait until scripts can run there."""
        deadline = time.monotonic() + MAKE_SANDBOX_SECONDS
        while not self._ask(lambda controller: _plugin(controller).open_sandbox(self._handle)):
            if time.monotonic() > deadline:
                raise StepFailed(
                    Cause.WORKER_NOT_READY,
                    f"The worker {self.worker_id} made no sandbox within {MAKE_SANDBOX_SECONDS:.0f} s",
                    {"worker_id": self.worker_id},
                )
            self._stop_if_asked(self.poll_seconds)

    def run_code(self, code: CodeRun) -> CodeResult:
        """Start a script in the sandbox; what is known of it. Called again, it does not start twice."""
        return self._ask(lambda controller: _plugin(controller).run_code(self._handle, code))

    def code_result(self, run_id: str) -> CodeResult:
        """What is known of a script that was started."""
        return self._ask(lambda controller: _plugin(controller).get_code(self._handle, run_id))

    def read_file(self, part: FilePart) -> bytes:
        """A part of a file, as a script would read it; shorter than asked for only at the file's end."""
        return self._ask(lambda controller: _plugin(controller).read_file(self._handle, part))

    # ---- ending it ---------------------------------------------------------------------------------------
    def ask_to_end(self) -> bool:
        """Ask the program to end by itself, at the next point where it can. False when it does not know how
        to, or is not there."""

        async def ask(controller: Any) -> bool:
            handle = await self._program(controller)
            if handle is None:
                return False
            await controller.cancel(handle)
            return True

        try:
            return self._ask(ask)
        except KhaiError as error:
            if error.code in NO_ANSWER:
                raise
            return False

    def stop(self) -> None:
        """Stop the container with all that runs in it, and wait until the worker confirms it."""
        self._end(lambda controller: controller.cancel_generations(self._key(controller)))

    def close(self) -> None:
        """Close the container after its program has ended."""
        self._end(lambda controller: controller.close_generations(self._key(controller)))

    def _end(self, end: Callable[[Any], Any]) -> None:
        deadline = time.monotonic() + STOP_SECONDS
        while not all(snapshot.state.terminal for snapshot in self._ask(end)):
            if time.monotonic() > deadline:
                raise StepFailed(
                    Cause.WORKER_LOST,
                    f"The worker {self.worker_id} did not confirm that the step's container has stopped",
                    {"worker_id": self.worker_id},
                )
            time.sleep(self.poll_seconds)


def _plugin(controller: Any) -> Any:
    (plugin,) = controller.plugins.values()
    return plugin


def pull_image(compute: Any, image: str) -> ImageState:
    """Let a worker (``Computes.for_worker``) pull an image, named by its tag or its digest, and say how far
    that is. It does not wait: ask again while the state is ``pulling``. ``pinned`` of a ready one is the
    image for a container."""
    return compute.call(lambda controller: _plugin(controller).pull_image(image), CALL_SECONDS)


def busy(code: str, worker_id: str) -> StepDeferred | None:
    """What a step waits for when the worker cannot take it now for the reason ``code``; None when the reason
    is a real problem."""
    return StepDeferred(_BUSY[code].format(worker=worker_id)) if code in _BUSY else None


def step_error(error: KhaiError, worker_id: str) -> StepFailed | StepDeferred:
    """What an error of the compute means for the step."""
    code, details, pulling = error.code, error.info.details, False
    if code == "project_not_ready":
        pulling = details.get("state") == ProjectState.PULLING.value
        code = details.get("cause") or details.get("error") or code
    deferred = busy(code, worker_id)
    if deferred is not None:
        return deferred
    if code in NO_ANSWER:
        cause = Cause.WORKER_LOST
    elif pulling:
        cause = Cause.IMAGE_PULL_FAILED
    elif code in _WRONG_SETTINGS:
        cause = Cause.BAD_REQUEST
    else:
        cause = Cause.WORKER_NOT_READY
    return StepFailed(
        cause, f"Worker {worker_id}: {error.message} ({code})", {"worker_id": worker_id, "code": code}
    )


__all__ = [
    "Computes",
    "Container",
    "KEEP_OPEN",
    "MOVE_SECONDS",
    "NO_ANSWER",
    "NotConfirmed",
    "Seen",
    "busy",
    "pull_image",
    "step_error",
    "try_name",
]
