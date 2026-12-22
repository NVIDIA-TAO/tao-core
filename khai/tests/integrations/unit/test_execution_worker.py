# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project container lifetime and recoverable operation execution with a controlled engine."""

import asyncio
import logging
import os
import queue
import shutil
import sqlite3
import stat
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.images import ImageState, PullState
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    DataMount,
    JobAdmissionState,
    JobKey,
    JobSpec,
    JobState,
    ObjectLinks,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import MAX_READINESS_ERROR_CHARS, MOUNT_CHECK_FILE
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.integrations.compute.object_url_messages import CredentialReply
from khai.integrations.compute.projects import project_identity
from khai.integrations.compute.workers import entrypoint as entrypoint_module
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerObservation, ExecObservation


class Output:
    def __init__(self):
        self.items = queue.Queue()
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        item = self.items.get(timeout=5)
        if item is None:
            raise StopIteration
        return item

    def close(self):
        if not self.closed:
            self.closed = True
            self.items.put(None)


class FakeRuntime:
    def __init__(self):
        self.containers = {}
        self.names = {}
        self.execs = {}
        self.outputs = {}
        self.operations = {}
        self.secrets = {}  # exec id -> the credential values its operation got
        self.calls = []
        self.fail_create_reply = False
        self.configuration_warning = False
        self.fail_start_reply = False
        self.fail_exec_start = False
        self.fail_inspect_exec = False
        self.startup_exits = False
        self.stop_confirms = True
        self.readiness_failures = {}  # a readiness method's name -> the error it raises
        self.may_fetch = threading.Event()  # an image is pulled only once this is set
        self.may_fetch.set()
        self.fetch_failure = None

    def inspect_container(self, identity):
        self.calls.append(("inspect_container", identity))
        return self.containers.get(self.names.get(identity, identity))

    def check_ready(self, profile):
        pass

    def check_pull_access(self, profile):
        self.calls.append(("check_pull_access", profile.image))
        if "check_pull_access" in self.readiness_failures:
            raise self.readiness_failures["check_pull_access"]

    def check_prerequisites(self, gpu_devices=()):
        self.calls.append(("check_prerequisites", gpu_devices))
        if "check_prerequisites" in self.readiness_failures:
            raise self.readiness_failures["check_prerequisites"]

    def check_gpus_free(self, gpu_devices):
        self.calls.append(("check_gpus_free", gpu_devices))
        if "check_gpus_free" in self.readiness_failures:
            raise self.readiness_failures["check_gpus_free"]

    def pull_image(self, profile):
        self.calls.append(("pull_image", profile.image))

    def fetch_image(self, image):
        self.calls.append(("fetch_image", image))
        assert self.may_fetch.wait(30)
        if self.fetch_failure is not None:
            raise self.fetch_failure
        return image.partition(":")[0] + "@sha256:" + "a" * 64

    def remove_container(self, identity):
        self.calls.append(("remove_container", identity))
        assert not self.containers[identity].running
        del self.containers[identity]
        self.names = {name: value for name, value in self.names.items() if value != identity}

    def create_container(self, profile, name, labels):
        self.calls.append(("create_container", name))
        assert name not in self.names
        identity = "container-" + str(sum(name == "create_container" for name, _ in self.calls))
        self.names[name] = identity
        self.containers[identity] = ContainerObservation(
            container_id=identity,
            image_id="image",
            running=False,
            labels=dict(labels),
            image_reference=profile.image,
        )
        if self.configuration_warning:
            raise ProviderError("docker_configuration_warning", "Container configuration was rejected")
        if self.fail_create_reply:
            self.fail_create_reply = False
            raise ProviderError("lost_create_reply", "Container creation acknowledgement unavailable")
        return identity

    def start_container(self, identity):
        self.calls.append(("start_container", identity))
        self.containers[identity] = replace(self.containers[identity], running=not self.startup_exits)
        if self.fail_start_reply:
            self.fail_start_reply = False
            raise ProviderError("lost_start_reply", "Container startup acknowledgement unavailable")

    def stop_container(self, identity, timeout_seconds=10):
        self.calls.append(("stop_container", identity))
        if not self.stop_confirms:
            return
        self.containers[identity] = replace(self.containers[identity], running=False)
        for exec_id, operation in tuple(self.execs.items()):
            if operation.container_id == identity and operation.running:
                self.finish(exec_id, 137)

    def create_exec(self, identity, spec, secrets=None):
        self.calls.append(("create_exec", identity))
        assert self.containers[identity].running
        exec_id = "exec-" + str(len(self.execs) + 1)
        self.execs[exec_id] = ExecObservation(running=False, exit_code=0, pid=0, container_id=identity)
        self.operations[exec_id] = spec
        self.secrets[exec_id] = dict(secrets or {})
        return exec_id

    def start_exec(self, exec_id):
        self.calls.append(("start_exec", exec_id))
        if self.fail_exec_start:
            raise ProviderError("lost_exec_ack", "Operation start acknowledgement unavailable")
        self.execs[exec_id] = replace(self.execs[exec_id], running=True, exit_code=None, pid=123)
        output = Output()
        self.outputs[exec_id] = output
        return output

    def inspect_exec(self, exec_id):
        self.calls.append(("inspect_exec", exec_id))
        if self.fail_inspect_exec:
            raise ProviderError("exec_unavailable", "Operation observation unavailable")
        if exec_id not in self.execs:
            raise ProviderError(
                "docker_api_rejected", "Operation observation unavailable", details={"status_code": 404}
            )
        return self.execs[exec_id]

    def finish(self, exec_id, exit_code=0, text=b"completed\n"):
        self.execs[exec_id] = replace(self.execs[exec_id], running=False, exit_code=exit_code)
        if exec_id in self.outputs:
            self.outputs[exec_id].items.put(text)
            self.outputs[exec_id].close()

    def close(self):
        self.calls.append(("close", None))


@pytest.fixture(name="tmp_path")
def worker_tmp_path(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """Give each fake worker a private directory for its SQLite journals."""
    if request.config.getoption("basetemp") is not None:
        return tmp_path
    try:
        # A worker needs only a few small databases, even across restarts.
        if shutil.disk_usage("/dev/shm").free < 8 * 1024**2:
            return tmp_path
        scratch = tempfile.TemporaryDirectory(prefix="khai-worker-", dir="/dev/shm")
    except OSError:
        return tmp_path
    request.addfinalizer(scratch.cleanup)
    return Path(scratch.name)


@pytest.fixture
def project():
    return ProjectSpec(
        key=ProjectKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            plan_id="plan",
            project_id="project",
        ),
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("explicit-startup",)),
    )


def job(project, name="job", run="run"):
    return JobSpec(
        key=JobKey(
            scope=project.key.scope,
            target_id=project.key.target_id,
            execution=ExecutionRef(
                plan_id=project.key.plan_id, project_id=project.key.project_id, run_id=run, job_id=name
            ),
        ),
        submission_key="submission-" + name,
        container=replace(project.container, argv=("operation", name), environment={"MODE": name}),
    )


def worker(tmp_path, project, runtime, **options):
    return ExecutionWorker(
        scope=project.key.scope,
        target_id=project.key.target_id,
        state_dir=tmp_path / "worker",
        runtime=runtime,
        launch_policy=options.pop("launch_policy", launch_policy(tmp_path)),
        **options,
    )


def launch_policy(folder, **changes):
    """Mounts from ``folder``."""
    policy = LaunchPolicy(allowed_mount_roots=(folder,), docker_socket=folder / "docker.sock")
    return replace(policy, **changes)


def with_input(folder, project):
    """The Project, with a container that mounts a folder of this machine."""
    (folder / "input").mkdir()
    (folder / "other").mkdir()
    mounts = (BindMount(source=str(folder / "input"), target="/input"),)
    return replace(project, container=replace(project.container, mounts=mounts))


async def wait_for(predicate):
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("Expected execution state did not become observable")


async def terminal(executor, handle):
    for _ in range(200):
        snapshot = await executor.get(handle)
        if snapshot.state.terminal:
            return snapshot
        await asyncio.sleep(0.005)
    raise AssertionError("Expected terminal operation result")


def count(runtime, command):
    return sum(name == command for name, _ in runtime.calls)


def test_project_and_job_lifecycles_are_logged_by_identifier(tmp_path, project, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    runtime = FakeRuntime()

    async def scenario():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(job(project))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            runtime.finish("exec-1")
            await terminal(executor, handle)
            await executor.close_project(owner)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert caplog.messages == [
        "Worker state recovered: 0 active Projects, 0 unfinished Jobs",
        "Project plan/project: starting -> ready (container=container-1 stop_reason=- error=-)",
        "Job plan/project/run/job: accepted",
        "Job plan/project/run/job: submitted -> starting (exit_code=- error=-)",
        "Job plan/project/run/job: starting -> running (exit_code=- error=-)",
        "Project plan/project: ready -> running (container=container-1 stop_reason=- error=-)",
        "Job plan/project/run/job output: completed",  # the operation's output, forwarded
        "Job plan/project/run/job: running -> succeeded (exit_code=0 error=-)",
        "Project plan/project: running -> ready (container=container-1 stop_reason=- error=-)",
        "Project plan/project: ready -> stop_requested (container=container-1 stop_reason=- error=-)",
        "Project plan/project: stop_requested -> closed (container=container-1 stop_reason=- error=-)",
    ]


def _forwarded_lines(chunks, *, clock=None):
    """What ``_forwarded`` logs of a Job's output ``chunks``; it passes every chunk on unchanged."""
    handle = SimpleNamespace(
        key=SimpleNamespace(
            execution=SimpleNamespace(plan_id="plan", project_id="project", run_id="run", job_id="job")
        )
    )
    records = []

    def record(message, *arguments):
        records.append(message % arguments)

    with (
        mock.patch.object(entrypoint_module.JOB_OUTPUT, "info", record),
        mock.patch.object(entrypoint_module.JOB_OUTPUT, "warning", record),
    ):
        if clock is not None:
            with mock.patch.object(entrypoint_module.time, "monotonic", clock):
                passed = list(entrypoint_module._forwarded(handle, iter(chunks)))
        else:
            passed = list(entrypoint_module._forwarded(handle, iter(chunks)))
    assert passed == list(chunks)
    return [record.removeprefix("Job plan/project/run/job output: ") for record in records]


def test_a_jobs_output_reaches_the_log_line_by_line_as_a_terminal_shows_it():
    chunks = [
        b"epoch 1: loss 0.5\nepo",
        b"ch 2: loss 0.4\r\n",  # a line split across chunks, with a CRLF ending
        b"  3%|#  | 1/30\r 50%|##### | 15/30\r100%|##########| 30/30\n",  # a progress bar redrawn
        b"\x1b[32mgreen\x1b[0m text\n\n   \n",  # colour codes dropped, blank lines left out
        b"no newline at the end",
    ]
    assert _forwarded_lines(chunks) == [
        "epoch 1: loss 0.5",
        "epoch 2: loss 0.4",
        "100%|##########| 30/30",
        "green text",
        "no newline at the end",
    ]


def test_a_secret_is_masked_also_when_two_chunks_share_it():
    output = f"env KHAI_LLM_API_KEY={SECRET}\nkey again {SECRET}{SECRET}\nhost-sec".encode()
    wanted = b"env KHAI_LLM_API_KEY=[masked]\nkey again [masked][masked]\nhost-sec"
    for size in (1, 7, len(output)):
        chunks = [output[start : start + size] for start in range(0, len(output), size)]
        assert b"".join(entrypoint_module._masked(iter(chunks), [SECRET, ""])) == wanted
    # nothing waits that cannot become a secret, and without secrets the output passes as it is
    assert next(entrypoint_module._masked(iter([b"progress 5% ho", b"st-"]), [SECRET])) == b"progress 5% "
    assert list(entrypoint_module._masked(iter([b"a", b"b"]), [])) == [b"a", b"b"]


def test_a_long_line_is_cut_and_a_chatty_job_is_capped_per_minute():
    (line,) = _forwarded_lines([b"x" * 5000 + b"\n"])
    assert line == "x" * entrypoint_module.MAX_OUTPUT_LINE_CHARS
    now = [0.0]
    chunks = [b"line\n" * (entrypoint_module.MAX_OUTPUT_LINES_PER_MINUTE + 5)]
    lines = _forwarded_lines(chunks, clock=lambda: now[0])
    assert lines[:-1] == ["line"] * entrypoint_module.MAX_OUTPUT_LINES_PER_MINUTE
    assert lines[-1] == ("5 lines left out of this log (more than 1200 a minute); the Job's logs keep them")


@pytest.mark.parametrize("isolated", [False, True])
def test_private_jobs_keep_output_out_of_worker_log(tmp_path, project, caplog, isolated):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    runtime = FakeRuntime()
    if isolated:
        project = replace(project, container=replace(project.container, docker_options={
            "isolated_script": True, "user": "1000:1000", "read_only": True,
            "network_mode": "none", "ipc_mode": "private",
        }))

    async def scenario():
        executor = worker(tmp_path, project, runtime, forward_output=isolated)
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(job(project))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            runtime.finish("exec-1", text=b"secret-looking output\n")
            await terminal(executor, handle)
            return (await executor.logs(handle, tail=10, max_bytes=1000)).text
        finally:
            await executor.shutdown()

    kept = asyncio.run(scenario())
    assert "secret-looking output" in kept  # still kept with the Job
    assert "secret-looking output" not in caplog.text
    assert "output:" not in caplog.text


def test_multiple_runs_and_jobs_reuse_one_container_until_explicit_project_close(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            handle = await executor.prepare_project(project)
            for index in range(2):
                request = job(project, str(index), "run-" + str(index))
                operation = await executor.submit(request)
                await wait_for(lambda: len(runtime.outputs) == index + 1)
                runtime.finish("exec-" + str(index + 1))
                assert (await terminal(executor, operation)).state is JobState.SUCCEEDED
                assert (await executor.result(operation)).exit_code == 0
                assert (await executor.get_project(handle)).state is ProjectState.READY
            assert count(runtime, "create_container") == count(runtime, "start_container") == 1
            assert count(runtime, "stop_container") == 0
            assert (await executor.close_project(handle)).state is ProjectState.CLOSED
            assert count(runtime, "stop_container") == 1
            assert runtime.operations["exec-1"].environment == {"MODE": "0"}
            assert await executor.prepare_project(project) == handle
            assert count(runtime, "start_container") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_a_project_that_asks_for_the_data_directory_gets_it_mounted(tmp_path, project):
    class RecordingRuntime(FakeRuntime):
        def create_container(self, profile, name, labels):
            self.launched = profile
            return super().create_container(profile, name, labels)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    runtime = RecordingRuntime()
    policy = launch_policy(tmp_path, data_dir=data_dir)
    mounted = replace(project, container=replace(project.container, data_dir_mount="/khai/data"))
    executor = worker(tmp_path, mounted, runtime, launch_policy=policy)
    elsewhere = replace(
        job(mounted, "elsewhere"),
        container=replace(job(mounted, "elsewhere").container, data_dir_mount="/khai/other"),
    )

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(mounted)
            with pytest.raises(ConflictError) as error:
                await executor.submit(elsewhere)
            assert error.value.code == "project_profile_mismatch"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert runtime.launched.mounts == (BindMount(source=str(data_dir), target="/khai/data", read_only=False),)


def test_a_project_that_names_folders_of_the_data_directory_gets_them_made_and_mounted(tmp_path, project):
    class RecordingRuntime(FakeRuntime):
        def create_container(self, profile, name, labels):
            self.launched = profile
            return super().create_container(profile, name, labels)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    runtime = RecordingRuntime()
    policy = launch_policy(tmp_path, data_dir=data_dir)
    own = (DataMount(folder="steps/a", target="/khai/data"),)
    mounted = replace(project, container=replace(project.container, data_mounts=own))
    executor = worker(tmp_path, mounted, runtime, launch_policy=policy)
    others = replace(job(mounted, "elsewhere").container, data_mounts=(replace(own[0], folder="steps/b"),))

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(mounted)
            with pytest.raises(ConflictError) as error:
                await executor.submit(replace(job(mounted, "elsewhere"), container=others))
            assert error.value.code == "project_profile_mismatch"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert runtime.launched.mounts == (BindMount(source=str(data_dir / "steps/a"), target="/khai/data"),)
    assert [path.name for path in (data_dir / "steps").iterdir()] == ["a"]


def test_the_folder_of_a_container_goes_with_it_unless_another_project_has_it(tmp_path, project):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    policy = launch_policy(tmp_path, data_dir=data_dir)
    own = DataMount(folder="steps/a/job", target="/khai/jobs/a", read_only=False)
    first = replace(
        project, container=replace(project.container, data_mounts=(own,), data_scratch="steps/a")
    )
    second = replace(first, key=replace(first.key, project_id="the-next-try"))
    executor = worker(tmp_path, first, FakeRuntime(), launch_policy=policy)

    async def scenario():
        await executor.start()
        try:
            opened = [await executor.prepare_project(spec) for spec in (first, second)]
            (data_dir / "steps/a/job/output").write_text("made")
            await executor.cancel_project(opened[0])
            assert (data_dir / "steps/a/job/output").read_text() == "made"
            await executor.close_project(opened[1])
            assert not (data_dir / "steps/a").exists()
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    deadline = time.monotonic() + 10
    while list((data_dir / ".khai-deleted").iterdir()):
        assert time.monotonic() < deadline, "the folder that was set aside was not deleted"
        time.sleep(0.01)


def on_gpus(project, name, *gpus, alone=True):
    """``project`` under another name with the GPUs ``gpus``, alone on them unless it says otherwise."""
    resources = ResourceRequirements(gpu_devices=gpus)
    return replace(
        project,
        key=replace(project.key, project_id=name),
        container=replace(project.container, resources=resources),
        exclusive_gpus=alone,
    )


def test_a_project_alone_on_its_gpus_shares_them_with_no_other_until_it_ends(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime, max_active_projects=8)

    async def refused(spec):
        with pytest.raises(ConflictError) as error:
            await executor.prepare_project(spec)
        assert (error.value.code, error.value.info.retryable) == ("worker_gpu_busy", True)

    async def scenario():
        await executor.start()
        try:
            first = await executor.prepare_project(on_gpus(project, "first", "0"))
            assert await executor.prepare_project(on_gpus(project, "first", "0")) == first  # asked again
            await executor.prepare_project(on_gpus(project, "second", "1"))
            await executor.prepare_project(on_gpus(project, "no-gpu"))
            for name, gpus, alone in (
                ("same", ("0",), True),
                ("one-of-two", ("1", "2"), True),
                ("all", ("all",), True),
                ("by-uuid", ("GPU-1",), True),  # it may be the same GPU
                ("shares", ("0",), False),
                ("shares-all", ("all",), False),
            ):
                await refused(on_gpus(project, name, *gpus, alone=alone))
            kept = {entry.handle.key.project_id for entry in executor.projects.entries()}
            assert kept == {"first", "second", "no-gpu"}  # a refused Project leaves nothing behind
            await executor.close_project(first)
            await executor.prepare_project(on_gpus(project, "same", "0"))
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_projects_that_share_their_gpus_still_do(tmp_path, project):
    executor = worker(tmp_path, project, FakeRuntime(), max_active_projects=8)

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(on_gpus(project, "first", "all", alone=False))
            await executor.prepare_project(on_gpus(project, "second", "all", alone=False))
            with pytest.raises(ConflictError) as error:
                await executor.prepare_project(on_gpus(project, "alone", "3"))
            assert error.value.code == "worker_gpu_busy"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert count(executor.runtime, "check_gpus_free") == 0


def test_a_project_waits_while_a_program_outside_khai_uses_its_gpu(tmp_path, project):
    runtime = FakeRuntime()
    runtime.readiness_failures["check_gpus_free"] = ConflictError("gpu_in_use", "in use", retryable=True)
    executor = worker(tmp_path, project, runtime)
    alone = on_gpus(project, "alone", "0")

    async def scenario():
        await executor.start()
        try:
            with pytest.raises(ConflictError) as error:
                await executor.prepare_project(alone)
            assert error.value.code == "gpu_in_use"
            assert not executor.projects.entries()  # nothing is left to clean up
            del runtime.readiness_failures["check_gpus_free"]
            owner = await executor.prepare_project(alone)
            assert (await executor.get_project(owner)).state is ProjectState.READY
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert runtime.calls.count(("check_gpus_free", ("0",))) == 2


def test_a_gpu_taken_while_the_image_was_pulled_is_noticed_before_the_container_exists(tmp_path, project):
    class Pulling(FakeRuntime):
        def check_ready(self, profile):
            if not count(self, "pull_image"):
                raise CapabilityError("container_image_missing", "Prepare the pinned container image")

        def pull_image(self, profile):
            super().pull_image(profile)
            self.readiness_failures["check_gpus_free"] = ConflictError("gpu_in_use", "in use", retryable=True)

    runtime = Pulling()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(on_gpus(project, "alone", "0"))
            await wait_for(lambda: not executor._preparing)
            return await executor.get_project(owner)
        finally:
            await executor.shutdown()

    snapshot = asyncio.run(scenario())
    assert snapshot.state is ProjectState.PULLING
    assert (snapshot.error.code, snapshot.error.retryable) == ("image_pull_failed", True)
    assert snapshot.error.details == {"cause_code": "gpu_in_use"}
    assert count(runtime, "create_container") == 0


def test_project_requires_prepare_profile_match_and_one_active_job(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            with pytest.raises(ConflictError) as error:
                await executor.submit(job(project, "unprepared"))
            assert error.value.code == "project_not_prepared"
            assert error.value.info.details == {"request_admission": "not_dispatched"}
            assert await executor.admission(job_handle(job(project, "unprepared"))) is None
            owner = await executor.prepare_project(project)
            mismatch = replace(
                job(project, "mismatch"),
                container=replace(
                    job(project, "mismatch").container,
                    resources=ResourceRequirements(gpu_devices=("0",)),
                ),
            )
            with pytest.raises(ConflictError) as error:
                await executor.submit(mismatch)
            assert error.value.code == "project_profile_mismatch"
            assert error.value.info.details["job_admission"] == "rejected"
            operation = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            assert await executor.submit(job(project)) == operation
            assert count(runtime, "create_exec") == 1
            with pytest.raises(ConflictError):
                await executor.submit(job(project, "next"))
            with pytest.raises(ConflictError):
                await executor.close_project(owner)
            before = executor.journal.load(operation)
            with pytest.raises(CapabilityError):
                await executor.cancel(operation)
            assert executor.journal.load(operation) == before
            assert count(runtime, "stop_container") == 0
            assert (await executor.cancel_project(owner)).state is ProjectState.CANCELLED
            assert (await executor.get(operation)).state is JobState.CANCELLED
            with pytest.raises(ConflictError):
                await executor.submit(job(project, "after-stop"))
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_unknown_exec_ack_cannot_become_success_from_unstarted_exit_zero(tmp_path, project):
    runtime = FakeRuntime()
    runtime.fail_exec_start = True
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(job(project))
            await wait_for(lambda: not executor._tasks)
            assert runtime.execs["exec-1"].exit_code == 0
            assert (await executor.get(handle)).state is JobState.UNKNOWN
            assert await executor.result(handle) is None
            assert (await executor.logs(handle)).incomplete
            await executor.submit(job(project))
            assert count(runtime, "start_exec") == 1
            assert (await executor.cancel_project(owner)).state is ProjectState.CANCELLED
            assert (await executor.get(handle)).state is JobState.UNKNOWN
            assert await executor.result(handle) is None
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_worker_restart_observes_existing_exec_without_container_restart_or_job_replay(tmp_path, project):
    runtime = FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        owner = await first.prepare_project(project)
        handle = await first.submit(job(project))
        await wait_for(lambda: len(runtime.outputs) == 1)
        await first.shutdown()
        assert runtime.containers["container-1"].running
        assert runtime.execs["exec-1"].running
        assert count(runtime, "stop_container") == 0
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            assert (await second.get(handle)).state is JobState.RUNNING
            assert (await second.logs(handle)).incomplete
            assert await second.submit(job(project)) == handle
            runtime.finish("exec-1")
            assert (await second.get(handle)).state is JobState.SUCCEEDED
            assert (await second.get_project(owner)).state is ProjectState.READY
            assert count(runtime, "create_container") == count(runtime, "start_exec") == 1
            assert count(runtime, "start_container") == 1
        finally:
            await second.shutdown()

    asyncio.run(scenario())


class StreamRuntime(FakeRuntime):
    """Model a runtime whose only execution evidence can disappear with its stream."""

    requires_confirmed_removal = True
    stream_lost = False
    pending_removal = False

    def inspect_exec(self, exec_id):
        if self.stream_lost:
            raise ProviderError("exec_evidence_lost", "No terminal event")
        return super().inspect_exec(exec_id)

    def remove_container(self, identity):
        if self.pending_removal:
            raise ProviderError("openshell_cleanup_pending", "Removal pending", retryable=True)
        super().remove_container(identity)

    def container_logs(self, identity, *, tail, max_bytes):
        raise ProviderError("container_logs_unavailable", "Only Job logs are available")


@pytest.mark.parametrize("completed", [False, True])
def test_recovery_reaps_idle_disposable_projects_and_preserves_results(tmp_path, project, completed):
    runtime = StreamRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime, max_active_projects=1)
        await first.start()
        try:
            owner = await first.prepare_project(project)
            if completed:
                handle = await first.submit(job(project))
                await wait_for(lambda: "exec-1" in runtime.outputs)
                runtime.finish("exec-1")
                assert (await terminal(first, handle)).state is JobState.SUCCEEDED
            assert (await first.get_project(owner)).state is ProjectState.READY
        finally:
            await first.shutdown()

        second = worker(tmp_path, project, runtime, max_active_projects=1)
        await second.start()
        try:
            closed = await second.get_project(owner)
            assert closed.state is ProjectState.CLOSED and closed.stop_reason == "worker_restarted"
            assert not runtime.containers
            if completed:
                assert (await second.result(handle)).state is JobState.SUCCEEDED
                assert await second.submit(job(project)) == handle
            assert count(runtime, "start_exec") == int(completed)
            next_project = replace(project, key=replace(project.key, project_id="next"))
            new = await second.prepare_project(next_project)
            assert (await second.get_project(new)).state is ProjectState.READY
            await second.close_project(new)
        finally:
            await second.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("run_job", [False, True])
def test_only_idle_disposable_sandboxes_expire_after_two_minutes(tmp_path, project, run_job):
    clock, runtime = Clock(), StreamRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            if run_job:
                handle = await executor.submit(job(project))
                await wait_for(lambda: "exec-1" in runtime.outputs)
                clock.value += 300
                await executor.enforce_safeguards()
                assert (await executor.get_project(owner)).state is ProjectState.RUNNING
                runtime.finish("exec-1")
                assert (await terminal(executor, handle)).state is JobState.SUCCEEDED
                await wait_for(lambda: not executor._tasks)
            clock.value += 119
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner)).state is ProjectState.READY
            clock.value += 1
            await executor.enforce_safeguards()
            state = await executor.get_project(owner)
            assert state.state is ProjectState.CLOSED and state.stop_reason == "idle_timeout"
            assert count(runtime, "remove_container") == 1 and not runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_openshell_rejects_a_project_profile_passed_as_an_operation_at_admission(tmp_path):
    from khai.core.contracts.worker_channels import WorkerRegistration
    from khai.integrations.compute.cpu_jobs import cpu_requests
    from khai.integrations.compute.workers.openshell import OpenShellLaunchPolicy

    registration = WorkerRegistration(
        worker_id="worker",
        instance_id="first",
        target_id="cpu",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        runtime="openshell",
    )
    image = "cpu@sha256:" + "f" * 64
    project, spec, _ = cpu_requests(registration, image, "job", interpreter="python", script="pass")
    invalid = replace(spec, container=project.container)
    runtime = StreamRuntime()
    executor = worker(tmp_path, project, runtime, launch_policy=OpenShellLaunchPolicy(image=image))

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            with pytest.raises(ValidationError) as error:
                await executor.submit(invalid)
            assert error.value.code == "invalid_container_request"
            assert (await executor.admission(job_handle(invalid))).state is JobAdmissionState.REJECTED
            assert not runtime.execs
            await executor.close_project(owner)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_failed_sandbox_creation_is_recovered_for_cleanup_only(tmp_path, project):
    runtime = StreamRuntime()
    runtime.fail_create_reply = True
    runtime.pending_removal = True

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        try:
            with pytest.raises(ProviderError, match="creation acknowledgement unavailable"):
                await first.prepare_project(project)
            owner = project_handle(project)
            assert first.projects.load(owner).create_requested
            assert not first.projects.load(owner).create_verified
        finally:
            await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            pending = await second.get_project(owner)
            assert pending.state is ProjectState.STOP_REQUESTED
            assert pending.stop_reason == "project_preparation_uncertain"
            assert pending.error.details["cause_code"] == "openshell_cleanup_pending"
            assert second.projects.load(owner).stop_kind == "cancel"
            runtime.pending_removal = False
            await second.enforce_safeguards()
            assert (await second.get_project(owner)).state is ProjectState.CANCELLED
            assert count(runtime, "create_container") == count(runtime, "remove_container") == 1
            assert count(runtime, "start_container") == 0 and not runtime.containers
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_lost_stream_stops_only_its_project_and_keeps_the_job_unknown(tmp_path, project):
    class Interrupted(StreamRuntime):
        def start_exec(self, exec_id):
            super().start_exec(exec_id)

            def stream():
                yield b"partial output\n"
                self.stream_lost = True
                raise ProviderError("exec_evidence_lost", "Sensitive provider diagnostics")

            return stream()

    runtime = Interrupted()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            other = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="other"))
            )
            handle = await executor.submit(job(project))
            await wait_for(lambda: not executor._tasks)
            assert executor.projects.load(owner).stop_kind == "cancel"
            state = await executor.get_project(owner)
            assert state.state is ProjectState.CANCELLED and state.stop_reason == "exec_evidence_lost"
            assert (await executor.get_project(other)).state is ProjectState.READY
            assert list(runtime.containers) == ["container-2"]
            assert count(runtime, "stop_container") == count(runtime, "remove_container") == 1
            assert (await executor.get(handle)).state is JobState.UNKNOWN
            assert (await executor.logs(handle)).incomplete
            assert await executor.result(handle) is None
            assert await executor.submit(job(project)) == handle
            assert count(runtime, "start_exec") == 1
            with pytest.raises(ConflictError):
                await executor.submit(job(project, "next"))
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("launched", [True, False])
def test_unrecoverable_exec_after_restart_fences_project_until_confirmed_removal(tmp_path, project, launched):
    runtime = StreamRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        owner = await first.prepare_project(project)
        if launched:
            handle = await first.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
        else:
            handle = first.journal.reserve(job(project)).handle
        await first.shutdown()
        runtime.stream_lost = True
        runtime.stop_confirms = False
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            assert second.projects.load(owner).stop_kind == "cancel"
            assert (await second.get_project(owner)).state is ProjectState.STOP_REQUESTED
            assert (await second.get(handle)).state is JobState.UNKNOWN
            assert count(runtime, "remove_container") == 0
            runtime.stop_confirms = True
            runtime.pending_removal = True
            pending = await second.get_project(owner)
            assert pending.state is ProjectState.STOP_REQUESTED
            assert pending.error.details["cause_code"] == "openshell_cleanup_pending"
            assert not runtime.containers["container-1"].running
        finally:
            await second.shutdown()
        third = worker(tmp_path, project, runtime)
        await third.start()
        try:
            assert (await third.get_project(owner)).state is ProjectState.STOP_REQUESTED
            runtime.pending_removal = False
            await third.enforce_safeguards()
            assert (await third.get_project(owner)).state is ProjectState.CANCELLED
            if launched:
                assert (await third.get(handle)).state is JobState.UNKNOWN
                assert await third.result(handle) is None
            else:
                assert (await third.get(handle)).state is JobState.CANCELLED
            assert await third.submit(job(project)) == handle
            assert count(runtime, "start_exec") == int(launched)
            assert count(runtime, "remove_container") == 1
            assert not runtime.containers
        finally:
            await third.shutdown()

    asyncio.run(scenario())


def test_strict_runtime_interrupts_a_blocked_reader_before_closing_the_generator(tmp_path, project):
    reading, interrupted = threading.Event(), threading.Event()

    class BlockingRuntime(StreamRuntime):
        def start_exec(self, exec_id):
            super().start_exec(exec_id)

            def stream():
                reading.set()
                yield b"pending\n"
                assert interrupted.wait(3)
                self.stream_lost = True
                raise ProviderError("exec_evidence_lost", "Stream interrupted")

            return stream()

        def interrupt_streams(self):
            self.calls.append(("interrupt", None))
            interrupted.set()

    runtime = BlockingRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        await executor.prepare_project(project)
        handle = await executor.submit(job(project))
        await wait_for(reading.is_set)
        await executor.shutdown()
        assert count(runtime, "interrupt") == 1
        assert runtime.calls[-1][0] == "close"
        assert executor.journal.load(handle).snapshot.state is JobState.UNKNOWN

    asyncio.run(scenario())


@pytest.mark.parametrize("crashed", [True, False])
def test_sandbox_removal_ack_alone_never_releases_the_project(tmp_path, project, crashed):
    class DelayedRemoval(StreamRuntime):
        pending_removal = True

        def remove_container(self, identity):
            if not self.pending_removal:
                super().remove_container(identity)

    runtime = DelayedRemoval()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            if crashed:
                runtime.stop_container("container-1")
            else:
                with pytest.raises(ProviderError, match="removal needs confirmation"):
                    await executor.close_project(owner)
            pending = await executor.get_project(owner)
            assert pending.state is ProjectState.STOP_REQUESTED
            assert pending.error.details["cause_code"] == "project_cleanup_pending"
            assert executor.projects.active_entries()[0].handle == owner
            runtime.pending_removal = False
            await executor.enforce_safeguards()
            final = await executor.get_project(owner)
            assert final.state is (ProjectState.FAILED if crashed else ProjectState.CLOSED)
            assert not executor.projects.load(owner).exit_evidence.logs_collected
            assert not runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_matching_labels_do_not_authorize_stopping_a_replacement_sandbox(tmp_path, project):
    runtime = StreamRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            runtime.containers["container-1"] = replace(
                runtime.containers["container-1"], container_id="other"
            )
            with pytest.raises(ConflictError) as error:
                await executor.cancel_project(owner)
            assert error.value.code == "container_identity_conflict"
            assert count(runtime, "stop_container") == count(runtime, "remove_container") == 0
            assert executor.projects.load(owner).snapshot.state is ProjectState.STOP_REQUESTED
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_lost_start_ack_reconciles_existing_verified_container_without_duplicate_effect(tmp_path, project):
    runtime = FakeRuntime()
    runtime.fail_start_reply = True
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            with pytest.raises(ProviderError):
                await executor.prepare_project(project)
            handle = await executor.prepare_project(project)
            assert (await executor.get_project(handle)).state is ProjectState.READY
            assert count(runtime, "create_container") == count(runtime, "start_container") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_lost_create_ack_cannot_prove_configuration_was_accepted(tmp_path, project):
    runtime = FakeRuntime()
    runtime.fail_create_reply = True

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        with pytest.raises(ProviderError):
            await first.prepare_project(project)
        owner = await first.lookup_project(project.key)
        assert first.projects.load(owner).create_requested
        assert not first.projects.load(owner).create_verified
        await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            with pytest.raises(ConflictError) as error:
                await second.prepare_project(project)
            assert error.value.code == "project_configuration_unverified"
            assert (await second.get_project(owner)).state is ProjectState.UNKNOWN
            assert count(runtime, "create_container") == 1
            assert count(runtime, "start_container") == 0
            assert (await second.cancel_project(owner)).state is ProjectState.CANCELLED
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_verified_create_survives_interruption_before_startup_attempt(tmp_path, project):
    class InterruptedRuntime(FakeRuntime):
        failed = False

        def inspect_container(self, identity):
            if identity == "container-1" and not self.failed:
                self.failed = True
                raise ProviderError("lost_observation", "Container observation unavailable")
            return super().inspect_container(identity)

    runtime = InterruptedRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        with pytest.raises(ProviderError):
            await first.prepare_project(project)
        owner = await first.lookup_project(project.key)
        assert first.projects.load(owner).create_verified
        assert not first.projects.load(owner).start_requested
        await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            assert await second.prepare_project(project) == owner
            assert (await second.get_project(owner)).state is ProjectState.READY
            assert count(runtime, "create_container") == count(runtime, "start_container") == 1
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_exited_startup_is_not_restarted_and_cancel_before_prepare_prevents_launch(tmp_path, project):
    runtime = FakeRuntime()
    runtime.startup_exits = True
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            with pytest.raises(ProviderError):
                await executor.prepare_project(project)
            with pytest.raises(ConflictError) as error:
                await executor.prepare_project(project)
            assert error.value.code == "project_start_uncertain"
            assert count(runtime, "start_container") == 1
            await executor.cancel_project(project_handle(project))
            other = replace(project, key=replace(project.key, project_id="never-started"))
            stopped = await executor.cancel_project(project_handle(other))
            assert stopped.state is ProjectState.CANCELLED
            assert await executor.prepare_project(other) == project_handle(other)
            assert count(runtime, "create_container") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_stop_requires_confirmation_and_only_affects_selected_project(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime, max_active_projects=2)

    async def scenario():
        await executor.start()
        try:
            first = await executor.prepare_project(project)
            other = replace(project, key=replace(project.key, project_id="other"))
            second = await executor.prepare_project(other)
            handle = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.stop_confirms = False
            assert (await executor.cancel_project(first)).state is ProjectState.STOP_REQUESTED
            assert not (await executor.get(handle)).state.terminal
            assert runtime.containers["container-2"].running
            runtime.stop_confirms = True
            assert (await executor.cancel_project(first)).state is ProjectState.CANCELLED
            assert (await executor.get(handle)).state is JobState.CANCELLED
            assert (await executor.get_project(second)).state is ProjectState.READY
            assert all(
                identity == "container-1" for action, identity in runtime.calls if action == "stop_container"
            )
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_missing_exec_observation_does_not_block_explicit_project_termination(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.fail_inspect_exec = True
            assert (await executor.cancel_project(owner)).state is ProjectState.CANCELLED
            assert (await executor.get(handle)).state is JobState.UNKNOWN
            assert await executor.result(handle) is None
            assert "container-1" not in runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_racing_success_and_nonzero_failure_remain_terminal_evidence(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            failed = await executor.submit(job(project, "failed"))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.finish("exec-1", 7)
            assert (await terminal(executor, failed)).state is JobState.FAILED
            succeeded = await executor.submit(job(project, "succeeded"))
            await wait_for(lambda: len(runtime.outputs) == 2)
            runtime.finish("exec-2", 0)
            assert (await executor.cancel_project(owner)).state is ProjectState.CANCELLED
            assert (await executor.get(failed)).state is JobState.FAILED
            assert (await executor.get(succeeded)).state is JobState.SUCCEEDED
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_foreign_scope_target_and_container_are_rejected_before_side_effects(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            for key in (
                replace(project.key, target_id="other"),
                replace(project.key, scope=replace(project.key.scope, user_id="other")),
            ):
                with pytest.raises(ValidationError):
                    await executor.prepare_project(replace(project, key=key))
            assert not runtime.calls and not executor.projects.entries()
            owner = await executor.prepare_project(project)
            runtime.containers["container-1"] = replace(runtime.containers["container-1"], labels={})
            with pytest.raises(ConflictError):
                await executor.cancel_project(owner)
            assert count(runtime, "stop_container") == 0
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_capacity_and_exclusive_worker_lock_are_explicit(tmp_path, project):
    runtime = FakeRuntime()
    first = worker(tmp_path, project, runtime, max_active_projects=1)
    second = worker(tmp_path, project, runtime, max_active_projects=1)

    async def scenario():
        await first.start()
        try:
            with pytest.raises(ConflictError) as error:
                await second.start()
            assert error.value.code == "worker_already_running"
            await first.prepare_project(project)
            with pytest.raises(ConflictError):
                await first.prepare_project(replace(project, key=replace(project.key, project_id="another")))
            assert count(runtime, "create_container") == 1
        finally:
            await first.shutdown()
        await second.start()
        await second.shutdown()

    asyncio.run(scenario())


def test_configuration_warning_stays_blocked_across_retry_and_worker_restart(tmp_path, project):
    runtime = FakeRuntime()
    runtime.configuration_warning = True

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        with pytest.raises(ProviderError):
            await first.prepare_project(project)
        owner = await first.lookup_project(project.key)
        assert (await first.get_project(owner)).state is ProjectState.UNKNOWN
        await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            with pytest.raises(ProviderError) as error:
                await second.prepare_project(project)
            assert error.value.code == "project_configuration_rejected"
            with pytest.raises(ConflictError):
                await second.submit(job(project))
            assert count(runtime, "create_container") == 1
            assert count(runtime, "start_container") == 0
            assert (await second.cancel_project(owner)).state is ProjectState.CANCELLED
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_unverified_creation_stays_blocked_if_warning_record_could_not_be_saved(
    tmp_path, project, monkeypatch
):
    runtime = FakeRuntime()
    runtime.configuration_warning = True

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        original = first._project_update

        async def fail_warning_record(handle, state, **fields):
            if fields.get("error") is not None:
                raise ProviderError("project_store_error", "Project state could not be persisted")
            return await original(handle, state, **fields)

        monkeypatch.setattr(first, "_project_update", fail_warning_record)
        with pytest.raises(ProviderError):
            await first.prepare_project(project)
        owner = await first.lookup_project(project.key)
        assert first.projects.load(owner).snapshot.error is None
        await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            with pytest.raises(ConflictError) as error:
                await second.prepare_project(project)
            assert error.value.code == "project_configuration_unverified"
            assert (await second.get_project(owner)).state is ProjectState.UNKNOWN
            assert count(runtime, "start_container") == 0
            await second.cancel_project(owner)
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_cancelled_prepare_cannot_start_container_after_project_stop(tmp_path, project):
    entered, release = threading.Event(), threading.Event()

    class BlockingRuntime(FakeRuntime):
        def start_container(self, identity):
            entered.set()
            assert release.wait(5)
            super().start_container(identity)

    runtime = BlockingRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            preparing = asyncio.create_task(executor.prepare_project(project))
            await wait_for(entered.is_set)
            preparing.cancel()
            stopping = asyncio.create_task(executor.cancel_project(project_handle(project)))
            await asyncio.sleep(0.02)
            assert not preparing.done() and not stopping.done()
            assert count(runtime, "stop_container") == 0
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await preparing
            assert (await stopping).state is ProjectState.CANCELLED
            assert "container-1" not in runtime.containers
            assert count(runtime, "start_container") == count(runtime, "stop_container") == 1
        finally:
            release.set()
            await executor.shutdown()

    asyncio.run(scenario())


def test_shutdown_and_cancelled_launch_retain_ownership_until_engine_call_settles(tmp_path, project):
    entered, release = threading.Event(), threading.Event()

    class BlockingRuntime(FakeRuntime):
        def start_exec(self, exec_id):
            entered.set()
            assert release.wait(5)
            return super().start_exec(exec_id)

    runtime = BlockingRuntime()
    first, second = worker(tmp_path, project, runtime), worker(tmp_path, project, runtime)

    async def scenario():
        await first.start()
        owner = await first.prepare_project(project)
        handle = await first.submit(job(project))
        await wait_for(entered.is_set)
        first._tasks[handle.request_digest].cancel()
        closing = asyncio.create_task(first.shutdown())
        await asyncio.sleep(0.02)
        closing.cancel()
        with pytest.raises(ConflictError):
            await second.start()
        assert count(runtime, "close") == 0 and not closing.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        stored = first.journal.load(handle)
        assert stored.start_acknowledged
        assert first.journal.logs(handle, tail=100, max_bytes=65536).incomplete
        assert count(runtime, "stop_container") == 0
        assert runtime.execs["exec-1"].running
        await second.start()
        try:
            assert (await second.get(handle)).state is JobState.RUNNING
            await second.cancel_project(owner)
        finally:
            await second.shutdown()

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_a_mount_that_is_not_allowed_is_refused_before_anything_is_recorded(tmp_path, project):
    runtime = FakeRuntime()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    executor = worker(
        tmp_path, project, runtime, launch_policy=launch_policy(tmp_path, data_dir=data_dir)
    )
    refused = {
        "mount_source_not_allowed": {"mounts": (BindMount(source=str(outside), target="/input"),)},
    }

    async def scenario():
        await executor.start()
        try:
            for code, change in refused.items():
                with pytest.raises(ValidationError) as error:
                    await executor.prepare_project(
                        replace(project, container=replace(project.container, **change))
                    )
                assert error.value.code == code
            assert await executor.lookup_project(project.key) is None
            assert count(runtime, "create_container") == count(runtime, "pull_image") == 0
            assert list(data_dir.iterdir()) == []  # not even a folder for the container
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_a_mount_that_is_no_longer_allowed_starts_nothing_new(tmp_path, project):
    project = with_input(tmp_path, project)
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            executor.launch_policy = launch_policy(tmp_path, allowed_mount_roots=(tmp_path / "other",))
            request = job(project)
            with pytest.raises(ValidationError) as error:
                await executor.submit(request)
            assert error.value.code == "mount_source_not_allowed"
            assert error.value.info.details["job_admission"] == "rejected"
            assert await executor.lookup(request.key, request.submission_key) is None
            assert count(runtime, "create_exec") == 0
            # Revoking new launches must not prevent controlling accepted work.
            assert (await executor.get_project(owner)).state is ProjectState.READY
            assert (await executor.cancel_project(owner)).state is ProjectState.CANCELLED
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_committed_completion_survives_disappearing_engine_record_and_restart(tmp_path, project):
    runtime = FakeRuntime()
    first = worker(tmp_path, project, runtime)

    async def scenario():
        await first.start()
        owner = await first.prepare_project(project)
        handle = await first.submit(job(project))
        await wait_for(lambda: len(runtime.outputs) == 1)
        runtime.finish("exec-1")
        assert (await terminal(first, handle)).state is JobState.SUCCEEDED
        await first.shutdown()
        del runtime.execs["exec-1"]
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            assert (await second.get(handle)).state is JobState.SUCCEEDED
            assert (await second.result(handle)).exit_code == 0
            assert (await second.cancel_project(owner)).state is ProjectState.CANCELLED
            assert (await second.result(handle)).state is JobState.SUCCEEDED
            assert count(runtime, "start_exec") == 1
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_profile_rejection_survives_lost_reply_and_restart(tmp_path, project):
    runtime = FakeRuntime()
    first = worker(tmp_path, project, runtime)
    request = replace(
        job(project),
        container=replace(job(project).container, resources=ResourceRequirements(gpu_devices=("0",))),
    )

    async def scenario():
        await first.start()
        await first.prepare_project(project)
        with pytest.raises(ConflictError) as original:
            await first.submit(request)
        receipt = await first.admission(job_handle(request))
        assert receipt.state is JobAdmissionState.REJECTED
        assert receipt.error == original.value.info
        assert await first.lookup(request.key, request.submission_key) is None
        await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            await second.prepare_project(project)
            assert await second.admission(job_handle(request)) == receipt
            with pytest.raises(ConflictError) as replayed:
                await second.submit(request)
            assert replayed.value.info == original.value.info
            assert await second.lookup(request.key, request.submission_key) is None
            assert count(runtime, "create_exec") == 0
            # A new attempt uses a new Job identity; the original rejection is immutable.
            fresh = await second.submit(job(project, "fresh"))
            assert (await second.admission(fresh)).state is JobAdmissionState.ACCEPTED
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_rejected_job_identity_cannot_be_reused_with_different_content_or_scope(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = replace(
        job(project),
        container=replace(job(project).container, resources=ResourceRequirements(gpu_devices=("0",))),
    )

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(project)
            with pytest.raises(ConflictError):
                await executor.submit(request)
            changed = replace(request, container=replace(request.container, argv=("different",)))
            with pytest.raises(ConflictError):
                await executor.submit(changed)
            with pytest.raises(ConflictError):
                await executor.admission(job_handle(changed))
            foreign = replace(job_handle(request), key=replace(request.key, target_id="other"))
            with pytest.raises(ValidationError):
                await executor.admission(foreign)
            with pytest.raises(ValidationError):
                await executor.reject_submission(
                    replace(request, key=foreign.key), ProviderError("capacity", "Busy").info
                )
            assert (await executor.admission(job_handle(request))).error.code == "project_profile_mismatch"
            assert await executor.admission(job_handle(job(project, "absent"))) is None
            assert not runtime.execs
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("reject_first", [False, True])
def test_submission_and_capacity_rejection_are_serialized_with_first_decision_preserved(
    tmp_path, project, reject_first
):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = job(project)
    capacity = ProviderError("worker_request_limit", "Worker request was not admitted", retryable=True)

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(project)
            calls = [executor.submit(request), executor.reject_submission(request, capacity.info)]
            if reject_first:
                calls.reverse()
            observed = await asyncio.gather(*calls, return_exceptions=True)
            receipt = await executor.admission(job_handle(request))
            if reject_first:
                assert receipt.state is JobAdmissionState.REJECTED
                assert observed[0] == receipt
                assert isinstance(observed[1], ProviderError)
                assert observed[1].info == receipt.error
                assert receipt.error.retryable
                assert await executor.lookup(request.key, request.submission_key) is None
                assert count(runtime, "create_exec") == 0
            else:
                assert receipt.state is JobAdmissionState.ACCEPTED
                assert observed == [receipt.handle, receipt]
                assert await executor.submit(request) == receipt.handle
                await wait_for(lambda: count(runtime, "start_exec") == 1)
                assert count(runtime, "create_exec") == 1
            # Later refusals cannot replace either the original rejection or acceptance.
            assert (
                await executor.reject_submission(request, ProviderError("different", "A later refusal").info)
                == receipt
            )
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_policy_revoked_after_admission_fails_job_without_changing_admission(tmp_path, project, monkeypatch):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        launching = asyncio.Event()
        proceed = asyncio.Event()
        original = executor._launch

        async def delayed(handle, owner, *secrets):
            launching.set()
            await proceed.wait()
            return await original(handle, owner, *secrets)

        monkeypatch.setattr(executor, "_launch", delayed)
        await executor.start()
        try:
            # The Project and its Job both carry a mount, so revoking the roots mid-launch
            # actually bites. A Job's container must match its Project's.
            mounted = tmp_path / "dataset"
            mounted.mkdir()
            owner_spec = replace(
                project,
                container=replace(
                    project.container, mounts=(BindMount(source=str(mounted), target="/input"),)
                ),
            )
            await executor.prepare_project(owner_spec)
            request = job(owner_spec)
            handle = await executor.submit(request)
            await launching.wait()
            executor.launch_policy = replace(executor.launch_policy, allowed_mount_roots=())
            proceed.set()
            outcome = await terminal(executor, handle)
            assert outcome.state is JobState.FAILED
            assert outcome.error.code == "mount_source_not_allowed"
            assert outcome.error.category.value == "validation"
            assert "job_admission" not in outcome.error.details
            assert (await executor.admission(handle)).state is JobAdmissionState.ACCEPTED
            assert await executor.submit(request) == handle
            assert count(runtime, "create_exec") == count(runtime, "start_exec") == 0
        finally:
            proceed.set()
            await executor.shutdown()

    asyncio.run(scenario())


def test_cancelled_rejection_finishes_persistence_before_worker_ownership_release(
    tmp_path, project, monkeypatch
):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = job(project)
    entered, release = threading.Event(), threading.Event()
    original = executor.journal.reject_worker_submission

    def delayed(spec, error):
        entered.set()
        assert release.wait(5), "Test did not release rejection persistence"
        assert executor._guard is not None
        return original(spec, error)

    monkeypatch.setattr(executor.journal, "reject_worker_submission", delayed)

    async def scenario():
        await executor.start()
        rejecting = asyncio.create_task(
            executor.reject_submission(request, ProviderError("capacity", "Busy").info)
        )
        closing = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            rejecting.cancel()
            closing = asyncio.create_task(executor.shutdown())
            await asyncio.sleep(0.02)
            assert executor._guard is not None
            assert not closing.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await rejecting
            await closing
            second = worker(tmp_path, project, runtime)
            await second.start()
            try:
                assert (await second.admission(job_handle(request))).state is JobAdmissionState.REJECTED
            finally:
                await second.shutdown()
        finally:
            release.set()
            await asyncio.gather(rejecting, return_exceptions=True)
            if closing is not None:
                await closing
            await executor.shutdown()

    asyncio.run(scenario())


def test_closed_worker_does_not_persist_or_claim_admission_rejection(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = job(project)

    async def scenario():
        await executor.start()
        await executor.shutdown()
        for operation in (
            executor.submit(request),
            executor.reject_submission(request, ProviderError("capacity", "Busy").info),
        ):
            with pytest.raises(ProviderError) as error:
                await operation
            assert error.value.code == "worker_unavailable"
            assert "job_admission" not in error.value.info.details
        assert executor.journal.worker_admission(job_handle(request)) is None

    asyncio.run(scenario())


def test_rejection_queued_behind_shutdown_rechecks_ownership_before_persistence(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = job(project)

    async def scenario():
        await executor.start()
        await executor._lock.acquire()
        closing = asyncio.create_task(executor.shutdown())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        rejecting = asyncio.create_task(
            executor.reject_submission(request, ProviderError("capacity", "Busy").info)
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        executor._lock.release()
        with pytest.raises(ProviderError) as error:
            await rejecting
        await closing
        assert error.value.code == "worker_unavailable"
        assert "job_admission" not in error.value.info.details
        assert executor.journal.worker_admission(job_handle(request)) is None

    asyncio.run(scenario())


def test_cancelled_reservation_remains_accepted_before_shutdown_releases_ownership(
    tmp_path, project, monkeypatch
):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = job(project)
    entered, release = threading.Event(), threading.Event()
    original = executor.journal.reserve

    def delayed(spec):
        entered.set()
        assert release.wait(5), "Test did not release acceptance persistence"
        assert executor._guard is not None
        return original(spec)

    monkeypatch.setattr(executor.journal, "reserve", delayed)

    async def scenario():
        await executor.start()
        await executor.prepare_project(project)
        submitting = asyncio.create_task(executor.submit(request))
        closing = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            submitting.cancel()
            closing = asyncio.create_task(executor.shutdown())
            await asyncio.sleep(0.02)
            assert executor._guard is not None and not closing.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await submitting
            await closing
            second = worker(tmp_path, project, runtime)
            await second.start()
            try:
                assert (await second.admission(job_handle(request))).state is JobAdmissionState.ACCEPTED
                assert await second.submit(request) == job_handle(request)
                assert count(runtime, "create_exec") <= 1
            finally:
                await second.shutdown()
        finally:
            release.set()
            await asyncio.gather(submitting, return_exceptions=True)
            if closing is not None:
                await closing
            await executor.shutdown()

    asyncio.run(scenario())


def test_prerequisite_failure_can_be_retried_without_unknown_creation(tmp_path, project):
    class NotReady(FakeRuntime):
        ready = False

        def check_ready(self, profile):
            if not self.ready:
                raise CapabilityError("nvidia_driver_unavailable", "Driver needs remediation")

    async def scenario():
        runtime = NotReady()
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            with pytest.raises(CapabilityError, match="Driver needs remediation"):
                await executor.prepare_project(project)
            entry = executor.projects.load(executor.projects.lookup(project.key))
            assert not entry.create_requested
            assert entry.snapshot.container_id is None
            assert not runtime.containers
            runtime.ready = True
            handle = await executor.prepare_project(project)
            assert (await executor.get_project(handle)).state is ProjectState.READY
            assert len(runtime.containers) == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_created_container_checks_readiness_before_first_start_intent(tmp_path, project):
    class NeedsRemediation(FakeRuntime):
        ready = True

        def check_ready(self, profile):
            if not self.ready:
                raise CapabilityError("nvidia_driver_unavailable", "Driver needs remediation")

        def create_container(self, profile, name, labels):
            result = super().create_container(profile, name, labels)
            self.ready = False
            return result

    async def scenario():
        runtime = NeedsRemediation()
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            with pytest.raises(CapabilityError):
                await executor.prepare_project(project)
            handle = executor.projects.lookup(project.key)
            entry = executor.projects.load(handle)
            assert entry.create_verified
            assert not entry.start_requested
            assert len(runtime.containers) == 1
            runtime.ready = True
            assert await executor.prepare_project(project) == handle
            assert (await executor.get_project(handle)).state is ProjectState.READY
            assert len(runtime.containers) == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


class Clock:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value


def gpu_project(project, budget=1000.0):
    return replace(
        project,
        execution_budget_seconds=budget,
        container=replace(project.container, resources=ResourceRequirements(gpu_devices=("0", "1"))),
    )


def test_project_budget_counts_job_duration_once_and_excludes_between_job_idle(tmp_path, project, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    project = gpu_project(project)
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            clock.value += 100
            first = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            assert (await executor.get_project(owner)).state is ProjectState.RUNNING
            clock.value += 600
            runtime.finish("exec-1")
            await terminal(executor, first)
            assert (await executor.get_project(owner)).execution_seconds == 600.0
            clock.value += 50
            await executor.record_host_contact()
            assert (await executor.get_project(owner)).execution_seconds == 600.0
            second = await executor.submit(job(project, "second", "next-run"))
            await wait_for(lambda: len(runtime.outputs) == 2)
            clock.value += 400
            await executor.enforce_safeguards()
            state = await executor.get_project(owner)
            assert state.state is ProjectState.CANCELLED
            assert state.stop_reason == "budget_exhausted"
            assert state.execution_seconds == 1000.0  # Two GPUs do not double the budget.
            assert (
                "Project plan/project used its execution budget (1000s of 1000s); stopping it"
                in caplog.messages
            )
            assert "container-1" not in runtime.containers
            assert (await executor.get(second)).state is JobState.CANCELLED
            with pytest.raises(ConflictError):
                await executor.submit(job(project, "after-budget"))
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_cpu_job_and_idle_container_do_not_consume_execution_budget(tmp_path, project):
    project = replace(project, execution_budget_seconds=1.0)
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            operation = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            clock.value += 500
            await executor.record_host_contact()
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner)).execution_seconds == 0.0
            assert runtime.containers["container-1"].running
            runtime.finish("exec-1")
            await terminal(executor, operation)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_worker_restart_retains_budget_and_reconciles_running_container(tmp_path, project):
    project = gpu_project(project, 30.0)
    clock, runtime = Clock(), FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime, clock=clock)
        await first.start()
        owner = await first.prepare_project(project)
        operation = await first.submit(job(project))
        await wait_for(lambda: len(runtime.outputs) == 1)
        clock.value += 10
        await first.shutdown()
        clock.value += 10
        second = worker(tmp_path, project, runtime, clock=clock)
        await second.start()
        try:
            snapshot = await second.get_project(owner)
            assert snapshot.state is ProjectState.RUNNING
            assert snapshot.execution_seconds == 20.0
            assert snapshot.accounting_uncertain
            assert count(runtime, "create_exec") == count(runtime, "start_container") == 1
            clock.value += 10
            await second.enforce_safeguards()
            assert (await second.get_project(owner)).stop_reason == "budget_exhausted"
            assert (await second.get(operation)).state is JobState.CANCELLED
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_host_contact_expiry_and_restoration_are_logged_once_each(tmp_path, project, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    clock, runtime = Clock(), FakeRuntime()

    async def scenario():
        executor = worker(tmp_path, project, runtime, clock=clock)
        await executor.start()
        try:
            await executor.prepare_project(project)
            clock.value += 901
            for _ in range(3):
                await executor.enforce_safeguards()
            await executor.record_host_contact()
            # The contact after a gap stays latched until one more pass has fenced
            # every Project; only the pass after that admits new Projects.
            for _ in range(3):
                await executor.enforce_safeguards()
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert [m for m in caplog.messages if m.startswith("Host contact")] == [
        "Host contact expired (last contact 901s ago, limit 900s); stopping every active Project",
        "Host contact restored; new Projects may be prepared",
    ]
    assert (
        "Project plan/project: ready -> stop_requested "
        "(container=container-1 stop_reason=host_contact_expired error=-)"
    ) in caplog.messages
    assert any(m.startswith("Project plan/project: stop_requested -> cancelled") for m in caplog.messages)


def test_expired_host_deadline_survives_restart_and_late_ack_cannot_revive_project(tmp_path, project):
    clock, runtime = Clock(), FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime, clock=clock)
        await first.start()
        owner = await first.prepare_project(project)
        await first.record_host_contact()
        await first.shutdown()
        clock.value += 901
        second = worker(tmp_path, project, runtime, clock=clock)
        await second.start()
        try:
            snapshot = await second.get_project(owner)
            assert snapshot.state is ProjectState.CANCELLED
            assert snapshot.stop_reason == "host_contact_expired"
            await second.record_host_contact()
            assert (await second.get_project(owner)).state is ProjectState.CANCELLED
            assert count(runtime, "start_container") == 1
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_watchdog_requires_stop_confirmation_and_retries_persisted_intent(tmp_path, project):
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            runtime.stop_confirms = False
            clock.value += 901
            await executor.enforce_safeguards()
            pending = await executor.get_project(owner)
            assert pending.state is ProjectState.STOP_REQUESTED
            assert pending.error.code == "stop_confirmation_pending"
            assert pending.error.details == {"cause_code": "container_still_running"}
            await executor.record_host_contact()
            assert executor.projects.load(owner).stop_kind == "cancel"
            runtime.stop_confirms = True
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner)).state is ProjectState.CANCELLED
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_container_crash_is_observed_with_job_evidence_and_owned_cleanup(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            operation = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.stop_container(
                "container-1"
            )  # Simulates engine/container failure, not KHAI cancellation.
            await executor.enforce_safeguards()
            snapshot = await executor.get_project(owner)
            assert snapshot.state is ProjectState.FAILED
            assert snapshot.stop_reason == "container_failed"
            assert (await executor.get(operation)).state is JobState.FAILED
            assert count(runtime, "remove_container") == 1
            assert count(runtime, "start_container") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_crashed_container_without_exec_evidence_preserves_unknown_job(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            operation = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.containers["container-1"] = replace(runtime.containers["container-1"], running=False)
            runtime.execs.clear()
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner)).state is ProjectState.FAILED
            assert (await executor.get(operation)).state is JobState.UNKNOWN
            assert count(runtime, "create_exec") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_cancel_during_image_pull_is_responsive_and_never_starts_late_container(tmp_path, project):
    class PullRuntime(FakeRuntime):
        loaded = False

        def __init__(self):
            super().__init__()
            self.pulling = threading.Event()
            self.release = threading.Event()

        def check_ready(self, profile):
            if not self.loaded:
                raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            self.pulling.set()
            assert self.release.wait(5)
            self.loaded = True

    runtime = PullRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            assert (await executor.get_project(owner)).state is ProjectState.PULLING
            await wait_for(runtime.pulling.is_set)
            assert (await asyncio.wait_for(executor.cancel_project(owner), 1)).state is ProjectState.CANCELLED
            runtime.release.set()
            await wait_for(lambda: not executor._preparing)
            assert count(runtime, "create_container") == count(runtime, "start_container") == 0
        finally:
            runtime.release.set()
            await executor.shutdown()

    asyncio.run(scenario())


def test_clock_rollback_stops_project_instead_of_extending_budget(tmp_path, project):
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            clock.value -= 30
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner)).state is ProjectState.CANCELLED
            assert "container-1" not in runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_host_timeout_fences_all_projects_even_when_one_container_stop_fails(tmp_path, project):
    class FailedStop(FakeRuntime):
        def stop_container(self, identity, timeout_seconds=10):
            if identity == "container-1":
                raise ProviderError("docker_unavailable", "Engine operation unavailable")
            super().stop_container(identity, timeout_seconds)

    clock, runtime = Clock(), FailedStop()
    executor = worker(tmp_path, project, runtime, clock=clock, max_active_projects=2)

    async def scenario():
        await executor.start()
        try:
            first = await executor.prepare_project(project)
            second = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="two"))
            )
            clock.value += 901
            with pytest.raises(ProviderError):
                await executor.enforce_safeguards()
            assert executor.projects.load(first).stop_kind == "cancel"
            assert executor.projects.load(second).stop_kind == "cancel"
            assert executor.projects.load(second).snapshot.state is ProjectState.CANCELLED
            await executor.record_host_contact()
            assert executor.projects.load(first).stop_kind == "cancel"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_budget_interval_is_durable_before_any_exec_start_intent(tmp_path, project):
    project = gpu_project(project)
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)
    original_change = executor.journal.change

    def intercept(handle, update):
        old = executor.journal.load(handle)
        candidate = update(old)
        if candidate.start_requested and not old.start_requested:
            total, _ = executor.accounting.totals(
                project_identity(project.key),
                clock() + 1,
            )
            assert total == 1.0
            raise ProviderError("simulated_crash", "Cannot persist start intent")
        return original_change(handle, update)

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(project)
            executor.journal.change = intercept
            operation = await executor.submit(job(project))
            await wait_for(lambda: not executor._tasks)
            assert count(runtime, "start_exec") == 0
            assert (await executor.get(operation)).state is JobState.UNKNOWN
        finally:
            executor.journal.change = original_change
            await executor.shutdown()

    asyncio.run(scenario())


def test_pull_then_lost_start_reply_preserves_recoverable_project(tmp_path, project):
    class PulledRuntime(FakeRuntime):
        loaded = False

        def check_ready(self, profile):
            if not self.loaded:
                raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            self.loaded = True

    runtime = PulledRuntime()
    runtime.fail_start_reply = True
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            # Preparation includes threaded engine calls and durable writes, not
            # a one-second startup SLA. Wait for the owned task to record the
            # lost reply before asking status reconciliation to recover it.
            preparation = executor._preparing[owner.request_digest]
            await asyncio.wait_for(asyncio.shield(preparation), timeout=10)
            uncertain = executor.projects.load(owner)
            assert uncertain.snapshot.state is ProjectState.UNKNOWN
            assert uncertain.snapshot.error.code == "project_preparation_uncertain"
            assert uncertain.snapshot.error.details["cause_code"] == "lost_start_reply"
            assert uncertain.start_requested
            assert runtime.containers["container-1"].running
            snapshot = await executor.get_project(owner)
            assert snapshot.state is ProjectState.READY
            assert not snapshot.state.terminal
            assert (await executor.get_project(owner)).state is ProjectState.READY
            assert count(runtime, "start_container") == 1
            await executor.cancel_project(owner)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("damage", ["delete_file", "drop_table", "delete_clock", "delete_interval"])
def test_missing_accounting_evidence_cannot_reset_budget_or_host_lease(tmp_path, project, damage):
    import sqlite3

    project = gpu_project(project)
    clock, runtime = Clock(), FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime, clock=clock)
        await first.start()
        await first.prepare_project(project)
        await first.submit(job(project))
        await wait_for(lambda: len(runtime.outputs) == 1)
        await first.shutdown()
        path = tmp_path / "worker" / "accounting.sqlite"
        if damage == "delete_file":
            path.unlink()
        else:
            with sqlite3.connect(path) as db:
                db.execute(
                    {
                        "drop_table": "DROP TABLE intervals",
                        "delete_clock": "DELETE FROM clock",
                        "delete_interval": "DELETE FROM intervals",
                    }[damage]
                )
        from khai.core.errors import KhaiError

        with pytest.raises(KhaiError):
            second = worker(tmp_path, project, runtime, clock=clock)
            await second.start()
        assert count(runtime, "start_exec") == 1
        assert not runtime.containers  # Owned stale container removed after confirmed stop.

    asyncio.run(scenario())


JOURNALS = ["accounting.sqlite", "jobs.sqlite", "projects.sqlite"]


def test_worker_shares_its_state_and_journals_with_its_group_only(tmp_path, project):
    worker(tmp_path, project, FakeRuntime())

    state = tmp_path / "worker"
    assert stat.S_IMODE(state.stat().st_mode) == 0o2770
    assert sorted(path.name for path in state.iterdir()) == JOURNALS
    for name in JOURNALS:
        assert stat.S_IMODE((state / name).stat().st_mode) == 0o660


def test_worker_opens_private_state_it_owns_to_its_group(tmp_path, project):
    worker(tmp_path, project, FakeRuntime())
    state = tmp_path / "worker"
    state.chmod(0o700)
    for name in JOURNALS:
        (state / name).chmod(0o600)

    worker(tmp_path, project, FakeRuntime())

    assert stat.S_IMODE(state.stat().st_mode) == 0o2770
    for name in JOURNALS:
        assert stat.S_IMODE((state / name).stat().st_mode) == 0o660


@pytest.fixture
def another_account(monkeypatch):
    """Make the state directory look owned by a different member of its group."""
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 1)


def test_worker_uses_state_another_group_member_owns(tmp_path, project, another_account):
    state = tmp_path / "worker"
    state.mkdir()
    state.chmod(0o2770)

    worker(tmp_path, project, FakeRuntime())

    assert sorted(path.name for path in state.iterdir()) == JOURNALS


@pytest.mark.parametrize("mode", [0o2750, 0o777])
def test_worker_refuses_state_closed_to_its_group_or_open_to_everyone(
    tmp_path, project, another_account, mode
):
    state = tmp_path / "worker"
    state.mkdir()
    state.chmod(mode)

    with pytest.raises(ValidationError) as error:
        worker(tmp_path, project, FakeRuntime())

    assert error.value.code == "unsafe_worker_directory"
    assert list(state.iterdir()) == []


def test_a_restarted_worker_refuses_a_corrupt_job_journal(tmp_path, project):
    runtime = FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        await first.prepare_project(project)
        await first.shutdown()
        path = tmp_path / "worker" / "jobs.sqlite"
        for suffix in ("-wal", "-shm"):
            path.with_name(path.name + suffix).unlink(missing_ok=True)
        path.write_bytes(b"\x00damaged\xff" * 1024)
        with pytest.raises(ProviderError) as error:
            worker(tmp_path, project, runtime)
        assert error.value.code == "job_journal_corrupt"
        assert "corrupt" in error.value.message and str(path) not in error.value.message
        assert path.read_bytes() == b"\x00damaged\xff" * 1024  # kept for the operator

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["projects.sqlite", "jobs.sqlite"])
def test_missing_identity_journal_is_not_silently_recreated(tmp_path, project, missing):
    runtime = FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        await first.prepare_project(project)
        await first.shutdown()
        path = tmp_path / "worker" / missing
        path.unlink()
        with pytest.raises(ProviderError) as error:
            worker(tmp_path, project, runtime)
        assert error.value.code == "worker_state_incomplete"
        assert not path.exists()
        assert count(runtime, "start_container") == 1

    asyncio.run(scenario())


def test_corrupt_accounting_during_execution_stops_owned_container_before_refusal(tmp_path, project):
    import sqlite3

    project = gpu_project(project)
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            with sqlite3.connect(tmp_path / "worker" / "accounting.sqlite") as db:
                db.execute("UPDATE intervals SET started='invalid'")
            with pytest.raises(ProviderError):
                await executor.enforce_safeguards()
            assert executor.projects.load(owner).snapshot.state is ProjectState.CANCELLED
            assert executor.projects.load(owner).snapshot.accounting_uncertain
            assert executor.projects.load(owner).snapshot.stop_reason == "accounting_unavailable"
            assert not runtime.containers
            with pytest.raises(ProviderError):
                await executor.submit(job(project, "new"))
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_transient_image_pull_can_retry_same_project_without_early_container_creation(tmp_path, project):
    class RetryPull(FakeRuntime):
        loaded = False
        pulls = 0

        def check_ready(self, profile):
            if not self.loaded:
                raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            self.pulls += 1
            if self.pulls == 1:
                raise ProviderError("image_pull_interrupted", "Image registry unavailable", retryable=True)
            self.loaded = True

    runtime = RetryPull()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            handle = await executor.prepare_project(project)
            await wait_for(lambda: not executor._preparing)
            pending = await executor.get_project(handle)
            assert pending.state is ProjectState.PULLING
            assert pending.error.code == "image_pull_failed"
            assert pending.error.retryable
            assert not executor.projects.load(handle).create_requested
            assert not runtime.containers
            assert await executor.prepare_project(project) == handle
            await wait_for(lambda: not executor._preparing)
            assert (await executor.get_project(handle)).state is ProjectState.READY
            assert runtime.pulls == 2
            assert count(runtime, "create_container") == count(runtime, "start_container") == 1
            await executor.cancel_project(handle)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_cancelled_pull_retains_capacity_and_shutdown_never_waits_for_registry(tmp_path, project):
    class BlockedPull(FakeRuntime):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()
            self.finished = threading.Event()

        def check_ready(self, profile):
            raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            self.started.set()
            self.release.wait(10)
            self.finished.set()

    runtime = BlockedPull()
    executor = worker(tmp_path, project, runtime, max_active_projects=1)

    async def scenario():
        await executor.start()
        try:
            handle = await executor.prepare_project(project)
            await wait_for(runtime.started.is_set)
            assert (await executor.cancel_project(handle)).state is ProjectState.CANCELLED
            await wait_for(lambda: not executor._preparing)
            another = replace(project, key=replace(project.key, project_id="next"))
            with pytest.raises(ProviderError) as error:
                await executor.prepare_project(another)
            assert error.value.code == "image_pull_busy"
            # The SDK client stays open until its existing image-only I/O ends.
            await asyncio.wait_for(executor.shutdown(), timeout=1)
            assert not runtime.finished.is_set()
            assert count(runtime, "close") == 0
            assert not runtime.containers
        finally:
            runtime.release.set()
            await wait_for(lambda: count(runtime, "close") == 1)
            await executor.shutdown()
        assert count(runtime, "create_container") == count(runtime, "start_container") == 0

    asyncio.run(scenario())


def test_container_crash_preserves_private_exit_details_before_removal(tmp_path, project):
    class DiagnosticRuntime(FakeRuntime):
        def container_logs(self, identity, *, tail, max_bytes):
            self.calls.append(("container_logs", identity))
            assert tail == 100 and max_bytes == 65536
            return b"private diagnostic output"

        def remove_container(self, identity):
            evidence = executor.projects.load(owner[0]).exit_evidence
            assert evidence.exit_code == 137
            assert evidence.oom_killed is True
            assert evidence.log_tail == b"private diagnostic output"
            super().remove_container(identity)

    runtime = DiagnosticRuntime()
    executor = worker(tmp_path, project, runtime)
    owner = []

    async def scenario():
        await executor.start()
        try:
            owner.append(await executor.prepare_project(project))
            operation = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.containers["container-1"] = replace(
                runtime.containers["container-1"],
                running=False,
                exit_code=137,
                oom_killed=True,
                error="private engine diagnostic",
            )
            runtime.execs.clear()
            runtime.outputs["exec-1"].close()
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner[0])).state is ProjectState.FAILED
            assert (await executor.get(operation)).state is JobState.UNKNOWN
            saved = executor.projects.load(owner[0])
            assert saved.exit_evidence.logs_collected
            assert saved.snapshot.error.details == {"exit_code": 137, "oom_killed": True}
            assert "private" not in repr(saved)
            assert "private" not in repr(saved.snapshot.to_dict())
            assert not runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_transient_docker_observation_does_not_tombstone_job_identity(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    original_inspect = runtime.inspect_container
    request = job(project)

    async def scenario():
        await executor.start()
        try:
            handle = await executor.prepare_project(project)

            def unavailable(identity):
                raise ProviderError("docker_transport_error", "Engine unreachable", retryable=True)

            runtime.inspect_container = unavailable
            with pytest.raises(ProviderError) as error:
                await executor.submit(request)
            assert error.value.info.retryable
            assert error.value.info.details == {"request_admission": "not_dispatched"}
            assert await executor.admission(job_handle(request)) is None
            runtime.inspect_container = original_inspect
            accepted = await executor.submit(request)
            await wait_for(lambda: len(runtime.outputs) == 1)
            assert (await executor.admission(accepted)).state is JobAdmissionState.ACCEPTED
            await executor.cancel_project(handle)
        finally:
            runtime.inspect_container = original_inspect
            await executor.shutdown()

    asyncio.run(scenario())


def test_transient_stop_is_retried_without_losing_persisted_stop_intent(tmp_path, project):
    class RetryStop(FakeRuntime):
        fail = True

        def stop_container(self, identity, timeout_seconds=10):
            if self.fail:
                raise ProviderError("docker_transport_error", "Engine unavailable", retryable=True)
            super().stop_container(identity, timeout_seconds)

    clock, runtime = Clock(), RetryStop()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            clock.value += 901
            with pytest.raises(ProviderError) as error:
                await executor.enforce_safeguards()
            assert error.value.code == "worker_safeguard_retryable"
            assert executor.projects.load(owner).stop_kind == "cancel"
            assert runtime.containers["container-1"].running
            runtime.fail = False
            await executor.enforce_safeguards()
            assert (await executor.get_project(owner)).state is ProjectState.CANCELLED
            assert not runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_idle_reconciliation_does_not_rewrite_project_version(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            handle = await executor.prepare_project(project)
            before = await executor.get_project(handle)
            for _ in range(3):
                await executor.enforce_safeguards()
            assert await executor.get_project(handle) == before
            await executor.close_project(handle)
            removed = count(runtime, "remove_container")
            await executor.enforce_safeguards()
            assert removed == count(runtime, "remove_container") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_definite_create_rejection_is_failed_without_unknown_creation_replay(tmp_path, project):
    class RejectedCreate(FakeRuntime):
        def create_container(self, profile, name, labels):
            self.calls.append(("create_container", name))
            raise ProviderError("docker_api_rejected", "Configuration rejected", {"status_code": 400})

    runtime = RejectedCreate()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            with pytest.raises(ProviderError):
                await executor.prepare_project(project)
            handle = await executor.lookup_project(project.key)
            snapshot = await executor.get_project(handle)
            assert snapshot.state is ProjectState.FAILED
            assert snapshot.error.code == "container_create_rejected"
            assert await executor.prepare_project(project) == handle
            assert count(runtime, "create_container") == 1
            assert not runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_queued_job_cannot_launch_after_project_has_failed(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            request = job(project)
            operation = executor.journal.reserve(request).handle
            runtime.containers["container-1"] = replace(runtime.containers["container-1"], running=False)
            await executor.get_project(owner)
            assert await executor._launch(operation, owner) is None
            assert (await executor.get(operation)).state is JobState.FAILED
            assert count(runtime, "create_exec") == 0
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_busy_project_job_can_be_resubmitted_after_current_job_completes(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            first = await executor.submit(job(project, "first"))
            await wait_for(lambda: len(runtime.outputs) == 1)
            next_job = job(project, "second")
            with pytest.raises(ConflictError) as error:
                await executor.submit(next_job)
            assert error.value.info.retryable
            assert error.value.info.details == {"request_admission": "not_dispatched"}
            assert await executor.admission(job_handle(next_job)) is None
            runtime.finish("exec-1")
            assert (await terminal(executor, first)).state is JobState.SUCCEEDED
            second = await executor.submit(next_job)
            await wait_for(lambda: len(runtime.outputs) == 2)
            assert second == job_handle(next_job)
            await executor.cancel_project(owner)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_one_unavailable_container_does_not_skip_other_project_crash_cleanup(tmp_path, project):
    class UnavailableFirst(FakeRuntime):
        fail = False

        def inspect_container(self, identity):
            if self.fail and identity == "container-1":
                raise ProviderError("docker_transport_error", "Observation unavailable", retryable=True)
            return super().inspect_container(identity)

    runtime = UnavailableFirst()
    executor = worker(tmp_path, project, runtime, max_active_projects=2)

    async def scenario():
        await executor.start()
        try:
            first = await executor.prepare_project(project)
            second = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="two"))
            )
            runtime.fail = True
            runtime.containers["container-2"] = replace(runtime.containers["container-2"], running=False)
            with pytest.raises(ProviderError) as error:
                await executor.enforce_safeguards()
            assert error.value.code == "worker_safeguard_retryable"
            assert executor.projects.load(second).snapshot.state is ProjectState.FAILED
            assert "container-2" not in runtime.containers
            assert runtime.containers["container-1"].running
            runtime.fail = False
            assert (await executor.get_project(first)).state is ProjectState.READY
            await executor.cancel_project(first)
        finally:
            runtime.fail = False
            await executor.shutdown()

    asyncio.run(scenario())


def test_startup_exit_evidence_write_failure_is_fatal_and_preserves_container(tmp_path, project):
    runtime = FakeRuntime()
    first = worker(tmp_path, project, runtime)

    async def scenario():
        await first.start()
        owner = await first.prepare_project(project)
        await first.shutdown()
        runtime.containers["container-1"] = replace(
            runtime.containers["container-1"], running=False, exit_code=137, oom_killed=True
        )
        restored = worker(tmp_path, project, runtime)
        original_change = restored.projects.change

        def unavailable(handle, update):
            candidate = update(restored.projects.load(handle))
            if candidate.exit_evidence is not None:
                raise ProviderError("project_journal_unavailable", "Cannot persist exit evidence")
            return original_change(handle, update)

        restored.projects.change = unavailable
        try:
            with pytest.raises(ProviderError) as error:
                await restored.start()
            assert error.value.code == "project_journal_unavailable"
            assert restored._guard is None
            assert restored.projects.load(owner).exit_evidence is None
            assert "container-1" in runtime.containers
            assert count(runtime, "remove_container") == 0
        finally:
            restored.projects.change = original_change
            await restored.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "operation, other_stop_unavailable", [("enforce", False), ("enforce", True), ("cancel", False)]
)
def test_job_persistence_failure_stays_fatal_after_container_stop(
    tmp_path, project, operation, other_stop_unavailable
):
    class StopFailure(FakeRuntime):
        def stop_container(self, identity, timeout_seconds=10):
            if other_stop_unavailable and identity == "container-2":
                self.calls.append(("stop_container", identity))
                raise ProviderError("docker_transport_error", "Engine unavailable", retryable=True)
            super().stop_container(identity, timeout_seconds)

    runtime, clock = StopFailure(), Clock()
    executor = worker(tmp_path, project, runtime, clock=clock, max_active_projects=2)

    async def scenario():
        await executor.start()
        original_change = executor.journal.change
        try:
            owner = await executor.prepare_project(project)
            another = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="second"))
            )
            accepted = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)

            def unavailable(handle, update):
                if handle == accepted:
                    raise ProviderError("job_journal_unavailable", "Cannot persist Job evidence")
                return original_change(handle, update)

            executor.journal.change = unavailable
            with pytest.raises(ProviderError) as error:
                if operation == "enforce":
                    clock.value += 901
                    await executor.enforce_safeguards()
                else:
                    await executor.cancel_project(owner)
            assert error.value.code == "job_journal_unavailable"
            assert not runtime.containers["container-1"].running
            assert executor.projects.load(owner).stop_kind == "cancel"
            assert executor.projects.load(owner).snapshot.state is ProjectState.STOP_REQUESTED
            # Preserve engine evidence until the failed receipt can be reconciled.
            assert not executor.journal.load(accepted).snapshot.state.terminal
            assert not any(
                name == "remove_container" and value == "container-1" for name, value in runtime.calls
            )
            if operation == "enforce":
                assert executor.projects.load(another).stop_kind == "cancel"
                assert ("stop_container", "container-2") in runtime.calls
                if other_stop_unavailable:
                    assert runtime.containers["container-2"].running
                else:
                    assert executor.projects.load(another).snapshot.state is ProjectState.CANCELLED
                    assert "container-2" not in runtime.containers
        finally:
            executor.journal.change = original_change
            await executor.shutdown()

    asyncio.run(scenario())


def test_healthy_contacts_survive_another_projects_failing_committed_stop(tmp_path, project):
    class FailingStop(FakeRuntime):
        def stop_container(self, identity, timeout_seconds=10):
            if identity == "container-1":
                raise ProviderError("docker_transport_error", "Engine stop unavailable", retryable=True)
            super().stop_container(identity, timeout_seconds)

    clock, runtime = Clock(), FailingStop()
    executor = worker(tmp_path, project, runtime, clock=clock, max_active_projects=2)

    async def scenario():
        await executor.start()
        try:
            first = await executor.prepare_project(project)
            second = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="two"))
            )
            with pytest.raises(ProviderError):
                await executor.cancel_project(first)
            for _ in range(5):
                clock.value += 300
                await executor.record_host_contact()
                with pytest.raises(ProviderError, match="Docker safeguard"):
                    await executor.enforce_safeguards()
                assert executor.projects.load(second).stop_kind is None
                assert runtime.containers["container-2"].running
                assert executor.accounting.tick(clock())[1] == clock()
            assert executor.projects.load(first).stop_kind == "cancel"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_contact_persists_while_real_lifecycle_lock_is_held_by_docker_stop(tmp_path, project):
    class BlockingStop(FakeRuntime):
        entered = threading.Event()
        release = threading.Event()

        def stop_container(self, identity, timeout_seconds=10):
            if identity == "container-1":
                self.entered.set()
                assert self.release.wait(10)
            super().stop_container(identity, timeout_seconds)

    clock, runtime = Clock(), BlockingStop()
    executor = worker(tmp_path, project, runtime, clock=clock, max_active_projects=2)

    async def scenario():
        await executor.start()
        stopping = None
        try:
            first = await executor.prepare_project(project)
            second = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="two"))
            )
            stopping = asyncio.create_task(executor.cancel_project(first))
            await wait_for(runtime.entered.is_set)
            for _ in range(4):
                clock.value += 300
                await asyncio.wait_for(executor.record_host_contact(), 1)
            assert not stopping.done()
            runtime.release.set()
            await stopping
            await executor.enforce_safeguards()
            assert executor.projects.load(second).stop_kind is None
            assert runtime.containers["container-2"].running
        finally:
            runtime.release.set()
            if stopping:
                await stopping
            await executor.shutdown()

    asyncio.run(scenario())


def test_late_contact_cannot_erase_expiration_before_safeguards_run(tmp_path, project):
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            clock.value += 901
            await executor.record_host_contact(clock())
            assert executor.accounting.tick(clock())[2]
            await executor.enforce_safeguards()
            assert executor.projects.load(owner).snapshot.stop_reason == "host_contact_expired"
            assert executor.projects.load(owner).snapshot.state is ProjectState.CANCELLED
            assert not executor.accounting.tick(clock())[2]
            new = await executor.prepare_project(replace(project, key=replace(project.key, project_id="new")))
            assert (await executor.get_project(new)).state is ProjectState.READY
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "code",
    [
        "project_not_prepared",
        "container_identity_conflict",
        "project_store_error",
        "job_journal_failed",
        "docker_invalid_response",
        "docker_configuration_error",
        "invalid_worker_clock",
    ],
)
def test_unrelated_validation_fault_does_not_create_rejected_job_receipt(tmp_path, project, code):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    request = job(project)
    original = executor._validate_submission

    async def unavailable(spec):
        raise (ValidationError if code == "invalid_worker_clock" else ProviderError)(
            code, "Validation unavailable"
        )

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            executor._validate_submission = unavailable
            with pytest.raises((ProviderError, ValidationError)) as error:
                await executor.submit(request)
            assert error.value.info.details == {"request_admission": "not_dispatched"}
            assert await executor.admission(job_handle(request)) is None
            executor._validate_submission = original
            accepted = await executor.submit(request)
            await wait_for(lambda: len(runtime.outputs) == 1)
            assert (await executor.admission(accepted)).state is JobAdmissionState.ACCEPTED
            await executor.cancel_project(owner)
        finally:
            executor._validate_submission = original
            await executor.shutdown()

    asyncio.run(scenario())


def test_terminal_status_remains_readable_while_cleanup_is_retryable(tmp_path, project):
    class RetryRemove(FakeRuntime):
        fail = True

        def remove_container(self, identity):
            if self.fail:
                raise ProviderError("docker_cleanup_pending", "Removal in progress", retryable=True)
            super().remove_container(identity)

    runtime = RetryRemove()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            with pytest.raises(ProviderError):
                await executor.close_project(owner)
            before = count(runtime, "inspect_container")
            assert (await executor.get_project(owner)).state is ProjectState.CLOSED
            assert count(runtime, "inspect_container") == before
            with pytest.raises(ProviderError) as error:
                await executor.enforce_safeguards()
            assert error.value.code == "worker_safeguard_retryable"
            runtime.fail = False
            await executor.enforce_safeguards()
            assert not runtime.containers
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure_code", ["docker_transport_error", "image_digest_mismatch"])
def test_image_preparation_preserves_cause_before_any_create_intent(tmp_path, project, failure_code):
    class RetryPreparation(FakeRuntime):
        loaded = False
        fail = True

        def check_ready(self, profile):
            if not self.loaded:
                raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            if self.fail and failure_code == "image_digest_mismatch":
                raise CapabilityError(failure_code, "Image mismatch")
            self.loaded = True

        def inspect_container(self, identity):
            if self.loaded and self.fail:
                raise ProviderError(failure_code, "Preparation unavailable", retryable=True)
            return super().inspect_container(identity)

    runtime = RetryPreparation()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            await wait_for(lambda: not executor._preparing)
            snapshot = await executor.get_project(owner)
            assert snapshot.state is ProjectState.PULLING
            assert snapshot.error.details == {"cause_code": failure_code}
            assert snapshot.error.retryable == (failure_code == "docker_transport_error")
            assert not executor.projects.load(owner).create_requested
            assert count(runtime, "create_container") == 0
            runtime.fail = False
            assert await executor.prepare_project(project) == owner
            await wait_for(lambda: not executor._preparing)
            assert (await executor.get_project(owner)).state is ProjectState.READY
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_new_project_is_not_admitted_if_contact_expires_during_slow_enforcement(tmp_path, project):
    clock = Clock()

    class SlowStop(FakeRuntime):
        def stop_container(self, identity, timeout_seconds=10):
            clock.value += 901
            super().stop_container(identity, timeout_seconds)

    runtime = SlowStop()
    executor = worker(tmp_path, project, runtime, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            executor.projects.request_stop(owner, "cancel")
            new = replace(project, key=replace(project.key, project_id="new"))
            with pytest.raises(ConflictError) as error:
                await executor.prepare_project(new)
            assert error.value.code == "host_contact_expired"
            assert await executor.lookup_project(new.key) is None
            assert count(runtime, "create_container") == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_failed_pull_cleanup_cannot_forget_a_concurrently_retried_pull(tmp_path, project):
    class RetriedPull(FakeRuntime):
        attempts = 0
        loaded = False
        entered = threading.Event()
        release = threading.Event()

        def check_ready(self, profile):
            if not self.loaded:
                raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            self.attempts += 1
            if self.attempts == 1:
                raise ProviderError("docker_transport_error", "Registry unavailable", retryable=True)
            self.entered.set()
            assert self.release.wait(10)
            self.loaded = True

    runtime = RetriedPull()
    executor = worker(tmp_path, project, runtime)
    update = executor._project_update
    retry = []

    async def publish_failure(handle, state, **fields):
        value = await update(handle, state, **fields)
        if fields.get("error") and fields["error"].code == "image_pull_failed" and not retry:
            retry.append(asyncio.create_task(executor.prepare_project(project)))
            # A retry is already waiting on the lifecycle lock when publication returns.
            await asyncio.sleep(0)
        return value

    async def scenario():
        await executor.start()
        executor._project_update = publish_failure
        try:
            owner = await executor.prepare_project(project)
            await wait_for(runtime.entered.is_set)
            assert await retry[0] == owner
            # Let the failed task's finalization execute after retry admission.
            await asyncio.sleep(0.02)
            assert owner.request_digest in executor._preparing
            assert await executor.prepare_project(project) == owner
            assert runtime.attempts == 2
            runtime.release.set()
            await wait_for(lambda: not executor._preparing)
            assert (await executor.get_project(owner)).state is ProjectState.READY
        finally:
            runtime.release.set()
            executor._project_update = update
            await executor.shutdown()

    asyncio.run(scenario())


UPLOADED = ArtifactRef(
    artifact_id="s3://khaibucket/out/b.png",
    storage_binding="s3",
    uri="s3://khaibucket/out/b.png",
    sha256="a" * 64,
    size_bytes=3,
    kind="object",
    producer="job:plan/project/run/transfer",
)


def transfer_job(project, name="transfer"):
    upload = ObjectTransfer(
        direction=TransferDirection.UPLOAD,
        url="s3://khaibucket/out/b.png",
    )
    return JobSpec(
        key=JobKey(
            scope=project.key.scope,
            target_id=project.key.target_id,
            execution=ExecutionRef(
                plan_id=project.key.plan_id, project_id=project.key.project_id, run_id="run", job_id=name
            ),
        ),
        submission_key="submission-" + name,
        post_transfers=(upload,),
    )


class FakeTransfers:
    """Runs until released; records refusals, cancellation and what it was asked to move."""

    def __init__(self, *, failure=None, refusal=None):
        self.failure = failure
        self.refusal = refusal
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.cancelled = False
        self.runs = []

    def check(self, spec):
        if self.refusal is not None:
            raise self.refusal

    async def run(self, handle, transfers, links=None):
        self.runs.append((handle, transfers) if links is None else (handle, transfers, links))
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self.failure is not None:
            raise self.failure
        return (UPLOADED,)


def test_transfer_jobs_run_in_the_service_and_report_their_uploads(tmp_path, project, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    runtime, transfers = FakeRuntime(), FakeTransfers()

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            spec = transfer_job(project)
            handle = await executor.submit(spec)
            await asyncio.wait_for(transfers.started.wait(), 1)
            running = (await executor.get(handle)).state, (await executor.get_project(owner)).state
            transfers.release.set()
            final = await terminal(executor, handle)
            return running, final, await executor.result(handle), await executor.get_project(owner), spec
        finally:
            await executor.shutdown()

    running, final, result, owner, spec = asyncio.run(scenario())
    assert running == (JobState.RUNNING, ProjectState.RUNNING)
    assert (final.state, final.exit_code) == (JobState.SUCCEEDED, 0)
    assert result.artifacts == (UPLOADED,)
    assert owner.state is ProjectState.READY
    assert transfers.runs == [(job_handle(spec), spec.transfers)]
    assert count(runtime, "create_exec") == 0  # Nothing ran in the container.
    assert "Job plan/project/run/transfer: submitted -> running (exit_code=- error=-)" in caplog.messages
    assert "Job plan/project/run/transfer: running -> succeeded (exit_code=0 error=-)" in caplog.messages


def test_a_failed_transfer_fails_the_job_with_its_reason_and_frees_the_project(tmp_path, project):
    failure = ProviderError("storage_unavailable", "Object storage could not be reached", retryable=True)
    transfers = FakeTransfers(failure=failure)
    transfers.release.set()

    async def scenario():
        executor = worker(tmp_path, project, FakeRuntime(), transfers=transfers)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(transfer_job(project))
            final = await terminal(executor, handle)
            return final, await executor.result(handle), await executor.get_project(owner)
        finally:
            await executor.shutdown()

    final, result, owner = asyncio.run(scenario())
    assert (final.state, final.error.code) == (JobState.FAILED, "storage_unavailable")
    assert result.artifacts == ()
    assert owner.state is ProjectState.READY


def test_a_running_transfer_is_the_projects_one_active_job(tmp_path, project):
    runtime, transfers = FakeRuntime(), FakeTransfers()

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            await executor.prepare_project(project)
            first = await executor.submit(transfer_job(project))
            await asyncio.wait_for(transfers.started.wait(), 1)
            refusals = []
            for later in (job(project), transfer_job(project, "second")):
                with pytest.raises(ConflictError) as caught:
                    await executor.submit(later)
                refusals.append(caught.value.code)
            transfers.release.set()
            await terminal(executor, first)
            return refusals
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()) == ["project_job_busy", "project_job_busy"]


@pytest.mark.parametrize(
    "transfers,code",
    [
        (None, "transfers_unsupported"),
        (
            FakeTransfers(refusal=ValidationError("worker_path_not_allowed", "Outside the roots")),
            "worker_path_not_allowed",
        ),
        (
            FakeTransfers(refusal=ValidationError("invalid_object_url", "Invalid object URL")),
            "invalid_object_url",
        ),
    ],
)
def test_unrunnable_transfer_jobs_are_refused_for_good(tmp_path, project, transfers, code):
    async def scenario():
        executor = worker(tmp_path, project, FakeRuntime(), transfers=transfers)
        await executor.start()
        try:
            await executor.prepare_project(project)
            spec = transfer_job(project)
            with pytest.raises(KhaiError) as caught:
                await executor.submit(spec)
            return caught.value.code, await executor.admission(job_handle(spec))
        finally:
            await executor.shutdown()

    refused, admission = asyncio.run(scenario())
    assert refused == code
    assert (admission.state, admission.error.code) == (JobAdmissionState.REJECTED, code)


def test_cancelling_the_project_cancels_its_running_transfer(tmp_path, project):
    transfers = FakeTransfers()

    async def scenario():
        executor = worker(tmp_path, project, FakeRuntime(), transfers=transfers)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(transfer_job(project))
            await asyncio.wait_for(transfers.started.wait(), 1)
            stopped = await executor.cancel_project(owner)
            await wait_for(lambda: transfers.cancelled)
            return stopped, await executor.get(handle)
        finally:
            await executor.shutdown()

    stopped, final = asyncio.run(scenario())
    assert stopped.state is ProjectState.CANCELLED
    assert (final.state, final.cancel_requested) == (JobState.CANCELLED, True)


@pytest.mark.parametrize("operation", [True, False], ids=["with an operation", "only transfers"])
def test_a_transfer_interrupted_by_a_restart_is_not_resumed(tmp_path, project, operation):
    """Nobody can say what came of a Job with an operation: it is UNKNOWN, and its Project takes no other. A
    Job that only moves files has failed, and the Project takes another one that moves them again."""
    first, second = FakeTransfers(), FakeTransfers()
    runtime = FakeRuntime()

    async def interrupted():
        executor = worker(tmp_path, project, runtime, transfers=first)
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(staged_job(project) if operation else transfer_job(project))
            await asyncio.wait_for(first.started.wait(), 1)
            # The service dies while transferring: the task ends without an outcome.
            executor._tasks[handle.request_digest].cancel()
            await wait_for(lambda: first.cancelled)
            return handle
        finally:
            await executor.shutdown()

    async def restarted(handle):
        executor = worker(tmp_path, project, runtime, transfers=second)
        await executor.start()
        try:
            snapshot = await executor.get(handle)
            assert second.runs == []
            again = transfer_job(project, "again")
            if operation:
                with pytest.raises(ConflictError, match="Only one active Job") as refused:
                    await executor.submit(again)
                assert refused.value.info.details == {"request_admission": "not_dispatched"}
            else:
                second.release.set()
                assert (await terminal(executor, await executor.submit(again))).state is JobState.SUCCEEDED
            return snapshot
        finally:
            await executor.shutdown()

    snapshot = asyncio.run(restarted(asyncio.run(interrupted())))
    state = JobState.UNKNOWN if operation else JobState.FAILED
    assert (snapshot.state, snapshot.error.code) == (state, "job_transfer_uncertain")
    assert snapshot.error.retryable is not operation


def stored(url):
    return replace(UPLOADED, artifact_id=url, uri=url)


def staged_job(project, *, pre=None, post=None):
    """A container Job that downloads its input first and uploads its result after."""
    download = ObjectTransfer(
        direction=TransferDirection.DOWNLOAD,
        url="s3://khaibucket/in/a.png",
    )
    upload = ObjectTransfer(
        direction=TransferDirection.UPLOAD,
        url="s3://khaibucket/out/b.png",
    )
    return replace(
        job(project, "staged"),
        pre_transfers=(download,) if pre is None else pre,
        post_transfers=(upload,) if post is None else post,
    )


class PhasedTransfers:
    """Completes each phase at once, failing the phase that moves ``failing``; records the
    container operations that existed, and whether they ran, when each phase started."""

    def __init__(self, runtime, *, failing=None, hold_post=False):
        self.runtime = runtime
        self.failing = failing
        self.hold_post = hold_post
        self.post_started = asyncio.Event()
        self.cancelled = False
        self.phases = []

    def check(self, spec):
        pass

    async def run(self, handle, transfers, links=None):
        operations = [operation.running for operation in self.runtime.execs.values()]
        self.phases.append((transfers, operations))
        if self.runtime.execs:
            self.post_started.set()
            if self.hold_post:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
        if self.failing in transfers:
            raise ProviderError("storage_unavailable", "Object storage could not be reached")
        return tuple(stored(item.url) for item in transfers if item.direction is TransferDirection.UPLOAD)


async def run_staged(executor, runtime, spec, exit_code=0):
    """Submit ``spec``, let its container operation exit with ``exit_code`` and await the end."""
    handle = await executor.submit(spec)
    await wait_for(lambda: "exec-1" in runtime.outputs)
    running = await executor.get(handle)
    runtime.finish("exec-1", exit_code)
    return running, await terminal(executor, handle)


def test_a_job_transfers_before_and_after_its_container_operation(tmp_path, project, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    runtime = FakeRuntime()
    transfers = PhasedTransfers(runtime)
    spec = staged_job(project)

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            running, final = await run_staged(executor, runtime, spec)
            return running, final, await executor.result(final.handle), await executor.get_project(owner)
        finally:
            await executor.shutdown()

    running, final, result, owner = asyncio.run(scenario())
    # Pre transfers ran before any operation existed; post transfers after it had ended.
    assert transfers.phases == [(spec.pre_transfers, []), (spec.post_transfers, [False])]
    assert running.state is JobState.RUNNING
    assert (final.state, final.exit_code) == (JobState.SUCCEEDED, 0)
    assert result.artifacts == (stored("s3://khaibucket/out/b.png"),)
    assert owner.state is ProjectState.READY
    # Running its pre transfers, the Job never goes back to starting for its operation.
    assert not [line for line in caplog.messages if "-> starting" in line]


def test_a_jobs_links_are_made_with_its_downloads_before_its_operation(tmp_path, project):
    runtime, transfers = FakeRuntime(), FakeTransfers()
    listing = "s3://khaibucket/steps/a/inputs.json"
    links = ObjectLinks(
        listing=listing, source="s3://khaibucket/objects/", destination="s3://khaibucket/steps/a/inputs/"
    )
    download = ObjectTransfer(direction=TransferDirection.DOWNLOAD, url=listing)
    spec = replace(job(project), pre_transfers=(download,), links=links)

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(spec)
            await asyncio.wait_for(transfers.started.wait(), 1)
            assert count(runtime, "create_exec") == 0
            transfers.release.set()
            await wait_for(lambda: "exec-1" in runtime.outputs)
            runtime.finish("exec-1")
            return await terminal(executor, handle)
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()).state is JobState.SUCCEEDED
    assert transfers.runs == [(job_handle(spec), (download,), links)]


def test_a_failed_container_operation_skips_post_transfers(tmp_path, project):
    runtime = FakeRuntime()
    transfers = PhasedTransfers(runtime)

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            await executor.prepare_project(project)
            return (await run_staged(executor, runtime, staged_job(project), exit_code=3))[1]
        finally:
            await executor.shutdown()

    final = asyncio.run(scenario())
    assert (final.state, final.exit_code, final.error.code) == (JobState.FAILED, 3, "operation_failed")
    assert len(transfers.phases) == 1


def test_a_failed_pre_transfer_never_starts_the_container_operation(tmp_path, project):
    runtime = FakeRuntime()
    spec = staged_job(project)
    transfers = PhasedTransfers(runtime, failing=spec.pre_transfers[0])

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            final = await terminal(executor, await executor.submit(spec))
            return final, await executor.get_project(owner)
        finally:
            await executor.shutdown()

    final, owner = asyncio.run(scenario())
    assert (final.state, final.error.code) == (JobState.FAILED, "storage_unavailable")
    assert count(runtime, "create_exec") == 0
    assert owner.state is ProjectState.READY


def test_a_failed_post_transfer_fails_the_job_and_still_reports_earlier_uploads(tmp_path, project):
    runtime = FakeRuntime()
    early = ObjectTransfer(direction=TransferDirection.UPLOAD, url="s3://khaibucket/out/config.json")
    spec = staged_job(project, pre=(early,))
    transfers = PhasedTransfers(runtime, failing=spec.post_transfers[0])

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            await executor.prepare_project(project)
            final = (await run_staged(executor, runtime, spec))[1]
            return final, await executor.result(final.handle)
        finally:
            await executor.shutdown()

    final, result = asyncio.run(scenario())
    assert (final.state, final.exit_code, final.error.code) == (
        JobState.FAILED,
        None,
        "storage_unavailable",
    )
    assert result.artifacts == (stored("s3://khaibucket/out/config.json"),)


def test_cancelling_the_project_during_post_transfers_cancels_the_job(tmp_path, project):
    runtime = FakeRuntime()
    transfers = PhasedTransfers(runtime, hold_post=True)

    async def scenario():
        executor = worker(tmp_path, project, runtime, transfers=transfers)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(staged_job(project))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            runtime.finish("exec-1", 0)
            await asyncio.wait_for(transfers.post_started.wait(), 1)
            stopped = await executor.cancel_project(owner)
            await wait_for(lambda: transfers.cancelled)
            return stopped, await executor.get(handle)
        finally:
            await executor.shutdown()

    stopped, final = asyncio.run(scenario())
    assert stopped.state is ProjectState.CANCELLED
    # The container operation succeeded, but its Job never published its result.
    assert (final.state, final.cancel_requested) == (JobState.CANCELLED, True)


def test_post_transfers_never_start_after_a_worker_restart(tmp_path, project):
    runtime = FakeRuntime()
    first, second = PhasedTransfers(runtime), PhasedTransfers(runtime)

    async def interrupted():
        executor = worker(tmp_path, project, runtime, transfers=first)
        await executor.start()
        await executor.prepare_project(project)
        handle = await executor.submit(staged_job(project))
        await wait_for(lambda: "exec-1" in runtime.outputs)
        await executor.shutdown()
        return handle

    async def restarted(handle):
        executor = worker(tmp_path, project, runtime, transfers=second)
        await executor.start()
        try:
            running = await executor.get(handle)
            runtime.finish("exec-1", 0)
            return running, await executor.get(handle)
        finally:
            await executor.shutdown()

    handle = asyncio.run(interrupted())
    running, final = asyncio.run(restarted(handle))
    assert running.state is JobState.RUNNING
    assert (final.state, final.error.code) == (JobState.UNKNOWN, "job_transfer_uncertain")
    assert (len(first.phases), second.phases) == (1, [])


def test_mount_check_reads_each_token_where_a_project_could_mount_it(tmp_path, project):
    """A token is read only from a source the launch policy admits; nothing else is touched."""
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    shared, empty, linked = (tmp_path / name for name in ("shared", "empty", "linked"))
    for folder in (shared, empty, linked):
        folder.mkdir()
    (shared / MOUNT_CHECK_FILE).write_text("a" * 64)
    (tmp_path / "token-elsewhere").write_text("b" * 64)
    (linked / MOUNT_CHECK_FILE).symlink_to(tmp_path / "token-elsewhere")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / MOUNT_CHECK_FILE).write_text("c" * 64)
    sources = {
        "shared": shared,
        "empty": empty,
        "linked": linked,
        "outside": outside,
        "missing": tmp_path / "missing",
    }
    mounts = tuple(BindMount(source=str(path), target=f"/khai/{name}") for name, path in sources.items())
    checked = replace(project, container=replace(project.container, mounts=mounts))

    async def scenario():
        await executor.start()
        try:
            return await executor.check_mounts(checked)
        finally:
            await executor.shutdown()

    tokens, errors = asyncio.run(scenario())
    assert tokens == {str(shared): "a" * 64}
    assert errors == {
        str(empty): "mount_token_missing",
        str(linked): "mount_token_unreadable",
        str(outside): "mount_source_not_allowed",
        str(tmp_path / "missing"): "mount_source_unavailable",
    }
    assert runtime.calls == [("close", None)]  # the shutdown's only: no container was touched
    assert not executor.projects.entries()


def test_mount_check_belongs_to_the_worker_binding_and_a_started_worker(tmp_path, project):
    executor = worker(tmp_path, project, FakeRuntime())
    mounts = (BindMount(source=str(tmp_path), target="/khai/jobs"),)
    checked = replace(project, container=replace(project.container, mounts=mounts))

    async def scenario():
        with pytest.raises(ProviderError) as unavailable:
            await executor.check_mounts(checked)
        assert unavailable.value.code == "worker_unavailable"
        await executor.start()
        try:
            with pytest.raises(ValidationError) as foreign:
                await executor.check_mounts(replace(checked, key=replace(project.key, target_id="other")))
            assert foreign.value.code == "worker_scope_mismatch"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_mount_check_never_waits_on_a_fifo_planted_as_the_check_file(tmp_path, project):
    """A container may plant a FIFO in a folder it mounts read-write; the worker must not block on it."""
    folder = tmp_path / "jobs"
    folder.mkdir()
    os.mkfifo(folder / MOUNT_CHECK_FILE)
    executor = worker(tmp_path, project, FakeRuntime())
    mounts = (BindMount(source=str(folder), target="/khai/jobs", read_only=False),)
    checked = replace(project, container=replace(project.container, mounts=mounts))

    async def scenario():
        await executor.start()
        try:
            return await asyncio.wait_for(executor.check_mounts(checked), 5)
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()) == ({}, {str(folder): "mount_token_unreadable"})


def _gpu_project(project):
    """``project`` with a container that asks for every GPU, as a gear container does."""
    gpus = ResourceRequirements(gpu_devices=("all",))
    return replace(project, container=replace(project.container, resources=gpus))


def _checked(executor, spec, times=1):
    async def scenario():
        await executor.start()
        try:
            return [await executor.check_readiness(spec) for _ in range(times)]
        finally:
            await executor.shutdown()

    return asyncio.run(scenario())


def test_readiness_check_reports_each_failed_check_and_the_free_space_and_changes_nothing(
    tmp_path, project, monkeypatch
):
    """The image's registry login and the GPU prerequisites are asked of the engine; the free space is
    the state directory's disk. No container, pull or Project comes of it."""
    runtime = FakeRuntime()
    runtime.readiness_failures = {
        "check_pull_access": CapabilityError("registry_login_required", "nvcr.io refuses the login"),
        "check_prerequisites": CapabilityError("nvidia_toolkit_missing", "Install the toolkit"),
    }
    executor = worker(tmp_path, project, runtime)
    disks = []

    def disk_usage(path):
        disks.append(path)
        return SimpleNamespace(total=10**12, used=9 * 10**11, free=150 * 10**9)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    ((errors, free_bytes),) = _checked(executor, _gpu_project(project))
    assert errors == {
        "image": "registry_login_required: nvcr.io refuses the login",
        "gpu": "nvidia_toolkit_missing: Install the toolkit",
    }
    assert (free_bytes, disks) == (150 * 10**9, [executor.state_dir])
    assert runtime.calls == [
        ("check_pull_access", project.container.image),
        ("check_prerequisites", ("all",)),
        ("close", None),
    ]
    assert not executor.projects.entries()


# ---- images that are pulled before a step needs them
TOOL = "registry.example/tool:v1"
PINNED = "registry.example/tool@sha256:" + "a" * 64


def pulling(tmp_path, project, runtime, scenario):
    """Run ``scenario`` with a worker that has started."""

    async def run():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            return await scenario(executor)
        finally:
            runtime.may_fetch.set()
            await executor.shutdown()

    return asyncio.run(run())


async def pulled(executor, image=TOOL):
    while (state := await executor.pull_image(image)).state is PullState.PULLING:
        await asyncio.sleep(0.01)
    return state


def test_an_image_is_pulled_once_however_often_it_is_asked_for(tmp_path, project, monkeypatch):
    monkeypatch.setattr(entrypoint_module, "_PULL_ANSWER_SECONDS", 0.01)
    runtime = FakeRuntime()
    runtime.may_fetch.clear()

    async def scenario(executor):
        asked = await asyncio.gather(*(executor.pull_image(TOOL) for _ in range(5)))
        assert {(one.image, one.state) for one in asked} == {(TOOL, PullState.PULLING)}
        runtime.may_fetch.set()
        done = await pulled(executor)
        return done, await executor.pull_image(TOOL)

    first, again = pulling(tmp_path, project, runtime, scenario)
    assert first == again == ImageState(image=TOOL, state=PullState.READY, pinned=PINNED)
    assert count(runtime, "fetch_image") == 1


def test_a_later_question_pulls_the_image_anew(tmp_path, project, monkeypatch):
    """Its tag can have been moved."""
    monkeypatch.setattr(entrypoint_module, "_PULL_RESULT_SECONDS", 0.0)
    runtime = FakeRuntime()

    async def scenario(executor):
        for _ in range(2):
            assert (await executor.pull_image(TOOL)).state is PullState.READY

    pulling(tmp_path, project, runtime, scenario)
    assert count(runtime, "fetch_image") == 2


@pytest.mark.parametrize(
    ("failure", "text"),
    [
        (CapabilityError("worker_disk_full", "The disk is full"), "The disk is full (worker_disk_full)"),
        (RuntimeError("secret-of-docker"), "The pull failed, nobody knows why"),
        (ProviderError("image_pull_failed", "x" * 5000), "x" * 2048),
    ],
)
def test_a_pull_that_fails_is_an_answer_in_words(tmp_path, project, failure, text):
    runtime = FakeRuntime()
    runtime.fetch_failure = failure
    state = pulling(tmp_path, project, runtime, pulled)
    assert state == ImageState(image=TOOL, state=PullState.FAILED, error=text)


def test_a_worker_pulls_only_so_many_images_at_once(tmp_path, project, monkeypatch):
    monkeypatch.setattr(entrypoint_module, "_PULL_ANSWER_SECONDS", 0.01)
    monkeypatch.setattr(entrypoint_module, "_MAX_IMAGE_PULLS", 2)
    runtime = FakeRuntime()
    runtime.may_fetch.clear()

    async def scenario(executor):
        for name in ("a", "b"):
            assert (await executor.pull_image(name)).state is PullState.PULLING
        with pytest.raises(ProviderError) as busy:
            await executor.pull_image("c")
        assert (busy.value.code, busy.value.info.retryable) == ("image_pull_busy", True)
        assert (await executor.pull_image("a")).state is PullState.PULLING  # asking again is no new pull
        runtime.may_fetch.set()
        await pulled(executor, "a")
        return await pulled(executor, "c")

    assert pulling(tmp_path, project, runtime, scenario).state is PullState.READY


def test_a_worker_that_ends_does_not_wait_for_a_pull(tmp_path, project, monkeypatch):
    monkeypatch.setattr(entrypoint_module, "_PULL_ANSWER_SECONDS", 0.01)
    runtime = FakeRuntime()
    runtime.may_fetch.clear()

    async def scenario():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        await executor.pull_image(TOOL)
        await asyncio.wait_for(executor.shutdown(), 5)
        with pytest.raises(KhaiError):
            await executor.pull_image(TOOL)

    try:
        asyncio.run(scenario())
        assert ("close", None) not in runtime.calls  # the pull still uses the engine
    finally:
        runtime.may_fetch.set()


def test_a_name_that_is_no_image_is_refused_before_anything_is_pulled(tmp_path, project):
    runtime = FakeRuntime()

    async def scenario(executor):
        with pytest.raises(ValidationError):
            await executor.pull_image("no image")

    pulling(tmp_path, project, runtime, scenario)
    assert count(runtime, "fetch_image") == 0


def test_readiness_check_passes_with_no_reasons_and_checks_again_each_time(tmp_path, project):
    """Nothing is kept: the worker machine can change between two checks."""
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    first, second = _checked(executor, _gpu_project(project), times=2)
    assert first[0] == second[0] == {}
    assert first[1] > 0
    asked = [call for call in runtime.calls if call[0] in ("check_pull_access", "check_prerequisites")]
    assert len(asked) == 4


def test_readiness_says_whether_a_gpu_is_free_only_for_a_project_alone_on_it(tmp_path, project):
    runtime = FakeRuntime()
    runtime.readiness_failures["check_gpus_free"] = ConflictError("gpu_in_use", "GPU 0 is in use")
    executor = worker(tmp_path, project, runtime)
    ((errors, _),) = _checked(executor, on_gpus(project, "alone", "0"))
    assert errors == {"gpu_free": "gpu_in_use: GPU 0 is in use"}
    shares = on_gpus(project, "shares", "0", alone=False)
    ((errors, _),) = _checked(worker(tmp_path, project, runtime), shares)
    assert errors == {}


def test_a_readiness_reason_is_bounded(tmp_path, project):
    runtime = FakeRuntime()
    runtime.readiness_failures = {"check_pull_access": ProviderError("registry_unreachable", "x" * 5000)}
    ((errors, _),) = _checked(worker(tmp_path, project, runtime), project)
    assert len(errors["image"]) == MAX_READINESS_ERROR_CHARS
    assert errors["image"].startswith("registry_unreachable: xxx")


def test_readiness_check_belongs_to_the_worker_binding_and_a_started_worker(tmp_path, project):
    executor = worker(tmp_path, project, FakeRuntime())

    async def scenario():
        with pytest.raises(ProviderError) as unavailable:
            await executor.check_readiness(project)
        assert unavailable.value.code == "worker_unavailable"
        await executor.start()
        try:
            with pytest.raises(ValidationError) as foreign:
                await executor.check_readiness(replace(project, key=replace(project.key, target_id="other")))
            assert foreign.value.code == "worker_scope_mismatch"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_committed_worker_telemetry_is_recoverable_and_preserves_stop_confirmation(tmp_path, project):
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    async def scenario():
        runtime = FakeRuntime()
        store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        recorder = TelemetryRecorder(store, project.key.scope, "worker")
        executor = worker(tmp_path, project, runtime, telemetry=recorder)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(job(project))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            await executor.cancel_project(owner)
            await terminal(executor, handle)
        finally:
            await executor.shutdown()
        await store.flush()
        page = await store.query(project.key.scope, limit=100)
        snapshots = [record.event for record in page.records if record.event.event_name.endswith(".snapshot")]
        project_states = [
            event.outcome for event in snapshots if event.event_name == "compute.project.snapshot"
        ]
        assert "stop_requested" in project_states
        assert project_states[-1] == "cancelled"
        assert project_states.index("stop_requested") < project_states.index("cancelled")
        assert all(event.plan_id == project.key.plan_id for event in snapshots)
        before = {event.event_id for event in snapshots}
        assert recorder.failed_events == 0
        recovered = worker(tmp_path, project, runtime, telemetry=recorder)
        await recovered.start()
        await recovered.shutdown()
        await store.flush()
        after = [
            record.event
            for record in (await store.query(project.key.scope, limit=100)).records
            if record.event.event_name.endswith(".snapshot")
        ]
        assert len({event.event_id for event in after}) == len(after)
        assert before.issubset({event.event_id for event in after})
        assert store.health()["write_failures"] == 0
        await store.close()

    asyncio.run(scenario())


def test_telemetry_separates_execution_budget_and_requested_gpu_hours(tmp_path, project):
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    async def scenario():
        selected = gpu_project(project)
        clock, runtime = Clock(), FakeRuntime()
        store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        recorder = TelemetryRecorder(store, selected.key.scope, "worker")
        executor = worker(tmp_path, selected, runtime, clock=clock, telemetry=recorder)
        await executor.start()
        try:
            owner = await executor.prepare_project(selected)
            handle = await executor.submit(job(selected))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            clock.value += 600
            runtime.finish("exec-1")
            await terminal(executor, handle)
            await executor.close_project(owner)
            await store.flush()
            page = await store.query(selected.key.scope, filters={"event_name": "compute.job.gpu_accounting"})
            assert len(page.records) == 1
            evidence = page.records[0].event
            assert evidence.measurements["gpu_execution_seconds"] == 600
            assert evidence.measurements["gpu_allocated_hours"] == pytest.approx(2 * 600 / 3600)
            assert evidence.attributes["accounting_uncertain"] is False
            timings = await store.query(
                selected.key.scope, filters={"event_name": "compute.job.execution_timing"}
            )
            assert len(timings.records) == 1
            assert timings.records[0].event.measurements["duration_ms"] >= 0
            assert recorder.failed_events == 0
        finally:
            await executor.shutdown()
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("diagnostic_failure", ("telemetry_store", "resource_monitor"))
def test_worker_recovers_and_supervises_existing_container_with_unavailable_diagnostics(
    tmp_path, project, monkeypatch, caplog, diagnostic_failure
):
    from khai.integrations.compute import connections
    from khai.integrations.compute.workers import bootstrap, docker
    from khai.integrations.sandbox import openshell
    from khai.integrations.telemetry import resource_monitoring

    class Runtime(FakeRuntime):
        def check_prerequisites(self, devices=()):
            pass

        def info(self):
            return {}

    runtime = Runtime()
    watchdog_calls = []
    original_enforce = ExecutionWorker.enforce_safeguards

    async def enforce(self):
        watchdog_calls.append(True)
        return await original_enforce(self)

    class Connection:
        def __init__(self, *args, **kwargs):
            assert (kwargs["telemetry_store"] is None) == (diagnostic_failure == "telemetry_store")

        def set_rejection_handler(self, handler):
            pass

        def set_host_contact_handler(self, handler):
            pass

        async def resolve_credential(self, request, *, wait_seconds=120.0):
            raise AssertionError("Recovery must not ask for credentials")

        async def run(self, stop):
            # Startup reconciled the surviving container and its expired host lease.
            assert not runtime.containers
            await wait_for(lambda: bool(watchdog_calls))
            stop.set()

        async def drain(self):
            pass

    async def scenario():
        existing = worker(tmp_path, project, runtime, clock=Clock())
        await existing.start()
        await existing.prepare_project(project)
        assert runtime.containers
        await existing.shutdown()  # The Project container intentionally survives shutdown.
        if diagnostic_failure == "telemetry_store":
            (tmp_path / "worker" / "telemetry.sqlite").write_bytes(b"broken diagnostic database")
        configuration = bootstrap.WorkerConfiguration(
            scope=project.key.scope,
            target_id=project.key.target_id,
            worker_id="worker",
            state_dir=tmp_path / "worker",
            docker_endpoint="unix:///var/run/docker.sock",
            allowed_mount_roots=(tmp_path,),
            host="127.0.0.1",
            host_port=8765,
        )
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", lambda *_: None)
        monkeypatch.setattr(loop, "remove_signal_handler", lambda *_: True)
        await bootstrap.run_service(configuration)
        assert watchdog_calls
        assert count(runtime, "stop_container") == 1
        assert not runtime.containers

    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: None)
    monkeypatch.setattr(docker, "DockerRuntime", lambda endpoint: runtime)
    monkeypatch.setattr(connections, "WorkerConnection", Connection)
    monkeypatch.setattr(openshell, "missing", lambda: "this is a test")
    monkeypatch.setattr(ExecutionWorker, "enforce_safeguards", enforce)
    if diagnostic_failure == "resource_monitor":

        def broken_monitor(*args, **kwargs):
            raise OSError("private resource diagnostic path")

        monkeypatch.setattr(resource_monitoring, "ResourceMonitoring", broken_monitor)
    asyncio.run(scenario())
    expected = (
        "Worker telemetry unavailable; execution recovery and safety supervision continue"
        if diagnostic_failure == "telemetry_store"
        else "Worker resource monitoring unavailable; safety supervision continues"
    )
    assert expected in caplog.messages
    assert not any("private resource" in message for message in caplog.messages)


def test_restart_reprojects_completed_gpu_interval_missing_from_telemetry(tmp_path, project):
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    async def scenario():
        selected = gpu_project(project)
        clock, runtime = Clock(), FakeRuntime()
        first = worker(tmp_path, selected, runtime, clock=clock)
        await first.start()
        owner = await first.prepare_project(selected)
        handle = await first.submit(job(selected))
        await wait_for(lambda: "exec-1" in runtime.outputs)
        clock.value += 42
        runtime.finish("exec-1")
        await terminal(first, handle)
        await first.close_project(owner)
        await first.shutdown()
        # Authoritative interval is committed; no diagnostic collector existed.
        store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        recorder = TelemetryRecorder(store, selected.key.scope, "worker")
        for index in range(2):
            recovered = worker(tmp_path, selected, runtime, clock=clock, telemetry=recorder)
            if index == 0:
                completed = recovered.accounting.completed_interval
                reads = []

                def intermittent(job_id):
                    reads.append(job_id)
                    if len(reads) == 1:
                        raise ProviderError("temporarily_unavailable", "Retry timing evidence")
                    return completed(job_id)

                recovered.accounting.completed_interval = intermittent
            await recovered.start()
            if index == 0:
                assert handle.request_digest not in recovered._timing_emitted
                await recovered._observe_execution_timing(handle)
                assert handle.request_digest in recovered._timing_emitted
            await recovered.shutdown()
        await store.flush()
        page = await store.query(selected.key.scope, filters={"event_name": "compute.job.gpu_accounting"})
        assert len(page.records) == 1
        assert page.records[0].event.measurements["gpu_execution_seconds"] == 42
        assert page.records[0].event.measurements["gpu_allocated_hours"] == pytest.approx(2 * 42 / 3600)
        assert store.health()["write_failures"] == 0
        await store.close()

    asyncio.run(scenario())


class RecordingResourceMonitor:
    def __init__(self, runtime, *, fail=False):
        self.runtime = runtime
        self.calls = []
        self.fail = fail
        self.check_admission = None

    async def recover(self, identities):
        # No engine effect may occur before recovery of the partial window.
        assert not self.runtime.calls
        self.calls.append(("recover", tuple(identities)))
        if self.fail:
            raise OSError("private diagnostic path")

    async def project_started(self, identity):
        if self.check_admission is not None:
            self.check_admission(identity)
        self.calls.append(("started", identity))
        if self.fail:
            raise RuntimeError("private diagnostic payload")

    async def project_finished(self, identity):
        self.calls.append(("finished", identity))
        if self.fail:
            raise RuntimeError("private diagnostic payload")

    async def close(self):
        self.calls.append(("close", None))
        if self.fail:
            raise RuntimeError("private diagnostic payload")


def test_resource_window_starts_after_reservation_before_container_effects(tmp_path, project):
    async def scenario():
        runtime = FakeRuntime()
        monitor = RecordingResourceMonitor(runtime)
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        assert monitor.calls == [("recover", ())]

        def admitted(identity):
            entries = executor.projects.entries()
            assert identity == project_identity(project.key)
            assert len(entries) == 1 and not entries[0].snapshot.state.terminal
            assert not any(
                name in {"pull_image", "create_container", "start_container"} for name, _ in runtime.calls
            )

        monitor.check_admission = admitted
        owner = await executor.prepare_project(project)
        assert monitor.calls[-1] == ("started", project_identity(project.key))
        await executor.close_project(owner)
        assert not runtime.containers
        assert monitor.calls[-1] == ("finished", project_identity(project.key))
        await executor.shutdown()
        assert monitor.calls[-1] == ("close", None)

    asyncio.run(scenario())


def test_resource_window_stays_active_until_terminal_container_cleanup_confirms(tmp_path, project):
    async def scenario():
        runtime = FakeRuntime()
        monitor = RecordingResourceMonitor(runtime)
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        owner = await executor.prepare_project(project)
        remove = runtime.remove_container

        def unavailable(identity):
            raise ProviderError("docker_unavailable", "Engine cleanup unavailable", retryable=True)

        runtime.remove_container = unavailable
        with pytest.raises(ProviderError):
            await executor.cancel_project(owner)
        assert executor.projects.load(owner).snapshot.state is ProjectState.CANCELLED
        assert not any(name == "finished" for name, _ in monitor.calls)
        runtime.remove_container = remove
        await executor.enforce_safeguards()
        assert not runtime.containers
        assert monitor.calls[-1] == ("finished", project_identity(project.key))
        await executor.shutdown()

    asyncio.run(scenario())


def test_resource_window_recovers_before_engine_reconciliation_and_shutdown_only_pauses(tmp_path, project):
    async def scenario():
        runtime = FakeRuntime()
        first_monitor = RecordingResourceMonitor(runtime)
        executor = worker(tmp_path, project, runtime, resource_monitor=first_monitor)
        await executor.start()
        owner = await executor.prepare_project(project)
        await executor.shutdown()
        assert first_monitor.calls[-1] == ("close", None)
        assert not any(name == "finished" for name, _ in first_monitor.calls)
        runtime.calls.clear()
        recovered_monitor = RecordingResourceMonitor(runtime)
        recovered = worker(tmp_path, project, runtime, resource_monitor=recovered_monitor)
        await recovered.start()
        assert recovered_monitor.calls[0] == ("recover", (project_identity(project.key),))
        assert not any(name == "finished" for name, _ in recovered_monitor.calls)
        await recovered.cancel_project(owner)
        assert recovered_monitor.calls[-1] == ("finished", project_identity(project.key))
        await recovered.shutdown()

    asyncio.run(scenario())


def test_resource_monitor_failure_does_not_block_worker_stop_or_leak_diagnostics(tmp_path, project, caplog):
    async def scenario():
        runtime = FakeRuntime()
        monitor = RecordingResourceMonitor(runtime, fail=True)
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        owner = await executor.prepare_project(project)
        await executor.prepare_project(project)
        result = await executor.cancel_project(owner)
        assert result.state is ProjectState.CANCELLED
        assert not runtime.containers
        await executor.shutdown()
        messages = [message for message in caplog.messages if "resource monitoring unavailable" in message]
        assert len(messages) == 4  # Once per failing hook, including duplicate prepare.
        assert not any("private diagnostic" in message for message in caplog.messages)

    asyncio.run(scenario())


def test_resource_monitor_finishes_rejected_create_without_container(tmp_path, project):
    async def scenario():
        runtime = FakeRuntime()
        monitor = RecordingResourceMonitor(runtime)
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()

        def rejected(*args):
            raise ProviderError("docker_api_rejected", "Container creation rejected")

        runtime.create_container = rejected
        with pytest.raises(ProviderError):
            await executor.prepare_project(project)
        assert not runtime.containers
        assert executor.projects.entries()[0].snapshot.state is ProjectState.FAILED
        assert monitor.calls[-1] == ("finished", project_identity(project.key))
        await executor.shutdown()

    asyncio.run(scenario())


def test_overlapping_worker_projects_emit_one_resource_summary_and_idle_emits_none(tmp_path, project):
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring
    from khai.integrations.telemetry.resources import GPUReading, ResourceSample
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    class Sampler:
        def __init__(self):
            self.calls = 0

        def sample(self):
            self.calls += 1
            return ResourceSample(
                host={"cpu_utilization_percent": 10, "system_ram_available_bytes": 1024},
                gpu=(GPUReading(uuid="GPU-1", utilization_percent=20, vram_used_bytes=100),),
                host_source="fixture",
            )

    async def scenario():
        runtime, sampler = FakeRuntime(), Sampler()
        store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        monitor = ResourceMonitoring(
            TelemetryRecorder(store, project.key.scope, "worker"),
            disk_path=tmp_path,
            state_dir=tmp_path,
            interval_seconds=60,
            sampler=sampler,
            disk_usage=lambda path: SimpleNamespace(used=100, total=1000),
        )
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        assert sampler.calls == 0
        first = await executor.prepare_project(project)
        second_spec = replace(project, key=replace(project.key, project_id="second"))
        second = await executor.prepare_project(second_spec)
        assert sampler.calls == 1  # One baseline for the overlapping window.
        await executor.close_project(first)
        await store.flush()
        assert not (await store.query(project.key.scope)).records
        await executor.close_project(second)
        await store.flush()
        records = (await store.query(project.key.scope)).records
        assert len(records) == 1
        event = records[0].event
        assert event.event_name == "resource.summary"
        assert event.measurements["project_count"] == 2
        assert event.measurements["max_active_projects"] == 2
        assert event.project_id is None  # Machine-wide window, not either Project's allocation.
        samples = sampler.calls
        await executor.enforce_safeguards()
        await executor.shutdown()
        assert sampler.calls == samples
        await store.flush()
        assert len((await store.query(project.key.scope)).records) == 1
        await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ("timeout", "incomplete"))
def test_resource_finish_retries_without_repeating_container_cleanup(tmp_path, project, monkeypatch, failure):
    from khai.core.telemetry import TelemetryRecorder
    from khai.integrations.compute.workers import entrypoint
    from khai.integrations.telemetry.resource_monitoring import ResourceMonitoring
    from khai.integrations.telemetry.resources import ResourceSample
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    class Monitor(ResourceMonitoring):
        attempts = 0

        async def project_finished(self, identity):
            self.attempts += 1
            if self.attempts == 1:
                if failure == "timeout":
                    await asyncio.Event().wait()
                return False
            return await super().project_finished(identity)

    async def scenario():
        runtime = FakeRuntime()
        sampled = []

        def sample():
            sampled.append(True)
            return ResourceSample(host={"cpu_utilization_percent": 10}, gpu_reason="gpu_unavailable")

        store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        monitor = Monitor(
            TelemetryRecorder(store, project.key.scope, "worker"),
            disk_path=tmp_path,
            state_dir=tmp_path,
            interval_seconds=60,
            sampler=SimpleNamespace(sample=sample),
            disk_usage=lambda path: SimpleNamespace(used=100, total=1000),
        )
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        owner = await executor.prepare_project(project)
        monkeypatch.setattr(entrypoint, "_RESOURCE_HOOK_TIMEOUT_SECONDS", 0.1)
        monkeypatch.setattr(entrypoint, "_RESOURCE_FINISH_RETRY_SECONDS", 0.01)
        result = await executor.close_project(owner)
        assert result.state is ProjectState.CLOSED
        assert not runtime.containers
        assert executor._pending_resource_finishes == {project_identity(project.key)}
        await wait_for(lambda: not executor._pending_resource_finishes)
        assert monitor.attempts == 2
        assert count(runtime, "remove_container") == 1
        await store.flush()
        records = (await store.query(project.key.scope)).records
        assert len(records) == 1 and records[0].event.event_name == "resource.summary"
        samples_at_finish = len(sampled)
        await executor.enforce_safeguards()
        await executor.shutdown()
        assert executor._resource_finish_retry is None
        assert len(sampled) == samples_at_finish
        await store.close()

    asyncio.run(scenario())


def test_worker_shutdown_cancels_diagnostic_finish_retry_before_pausing_monitor(
    tmp_path, project, monkeypatch
):
    from khai.integrations.compute.workers import entrypoint

    class Monitor(RecordingResourceMonitor):
        attempts = 0
        cancelled = False

        async def project_finished(self, identity):
            self.attempts += 1
            if self.attempts == 1:
                return False
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled = True

        async def close(self):
            assert self.cancelled
            await super().close()

    async def scenario():
        runtime = FakeRuntime()
        monitor = Monitor(runtime)
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        owner = await executor.prepare_project(project)
        monkeypatch.setattr(entrypoint, "_RESOURCE_FINISH_RETRY_SECONDS", 0.001)
        await executor.close_project(owner)
        await wait_for(lambda: monitor.attempts == 2)
        await executor.shutdown()
        assert executor._resource_finish_retry is None
        assert monitor.calls[-1] == ("close", None)
        assert executor._guard is None
        assert count(runtime, "remove_container") == 1

    asyncio.run(scenario())


def test_caller_cancellation_does_not_strand_resource_finish_notification(tmp_path, project, monkeypatch):
    from khai.integrations.compute.workers import entrypoint

    class Monitor(RecordingResourceMonitor):
        attempts = 0

        async def project_finished(self, identity):
            self.attempts += 1
            if self.attempts == 1:
                await asyncio.Event().wait()
            await super().project_finished(identity)
            return True

    async def scenario():
        runtime = FakeRuntime()
        monitor = Monitor(runtime)
        executor = worker(tmp_path, project, runtime, resource_monitor=monitor)
        await executor.start()
        monkeypatch.setattr(entrypoint, "_RESOURCE_FINISH_RETRY_SECONDS", 0.001)
        identity = project_identity(project.key)
        notification = asyncio.create_task(executor._finish_resource_project(identity))
        await wait_for(lambda: monitor.attempts == 1)
        notification.cancel()
        with pytest.raises(asyncio.CancelledError):
            await notification
        await wait_for(lambda: not executor._pending_resource_finishes)
        assert monitor.attempts == 2
        assert monitor.calls[-1] == ("finished", identity)
        assert not runtime.calls  # Notification retry performs no container operation.
        await executor.shutdown()
        assert executor._resource_finish_retry is None

    asyncio.run(scenario())


SECRET = "host-secret-value"


def credential_job(project, name="llm"):
    spec = job(project, name)
    return replace(spec, container=replace(spec.container, credentials=("KHAI_LLM_API_KEY",)))


class Credentials:
    """Answers each credential request as the host would: the value, or ``error``'s refusal."""

    def __init__(self, error=None):
        self.error, self.asked = error, []

    async def __call__(self, request):
        self.asked.append((request.job, request.name))
        if self.error is not None:
            return CredentialReply(request_id=request.request_id, error=self.error.info)
        return CredentialReply(request_id=request.request_id, value=SECRET)


def test_an_operation_gets_its_credentials_from_the_host_in_its_environment_only(tmp_path, project, caplog):
    caplog.set_level(logging.DEBUG)
    runtime, credentials = FakeRuntime(), Credentials()

    async def scenario():
        executor = worker(tmp_path, project, runtime, credentials=credentials)
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(credential_job(project))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            runtime.finish("exec-1", text=f"the key is {SECRET}\n".encode())
            state = (await terminal(executor, handle)).state
            return handle, state, (await executor.logs(handle, tail=10, max_bytes=1000)).text
        finally:
            await executor.shutdown()

    handle, state, printed = asyncio.run(scenario())
    assert state is JobState.SUCCEEDED
    assert printed == "the key is [masked]\n"  # an operation that prints its own key
    assert credentials.asked == [(handle, "KHAI_LLM_API_KEY")]
    assert runtime.secrets["exec-1"] == {"KHAI_LLM_API_KEY": SECRET}
    assert runtime.operations["exec-1"].credentials == ("KHAI_LLM_API_KEY",)
    assert "KHAI_LLM_API_KEY" not in runtime.operations["exec-1"].environment
    # The value is in no journal and no log line.
    files = [path for path in (tmp_path / "worker").rglob("*") if path.is_file()]
    assert files and not any(SECRET.encode() in path.read_bytes() for path in files)
    assert SECRET not in caplog.text


def test_a_refused_credential_fails_the_job_before_its_operation_starts(tmp_path, project):
    runtime = FakeRuntime()
    refusal = ProviderError("credential_unset", "KHAI_LLM_API_KEY is not set on the host")

    async def scenario():
        executor = worker(tmp_path, project, runtime, credentials=Credentials(refusal))
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(credential_job(project))
            return await terminal(executor, handle)
        finally:
            await executor.shutdown()

    snapshot = asyncio.run(scenario())
    assert snapshot.state is JobState.FAILED
    assert snapshot.error.code == "credential_unset"
    assert snapshot.error.details["credential"] == "KHAI_LLM_API_KEY"
    assert count(runtime, "create_exec") == 0


def test_a_worker_that_cannot_ask_for_credentials_refuses_the_jobs_that_need_them(tmp_path, project):
    runtime = FakeRuntime()

    async def scenario():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            await executor.prepare_project(project)
            with pytest.raises(KhaiError) as caught:
                await executor.submit(credential_job(project))
            # The refusal is durable: the same Job is refused again, never launched.
            with pytest.raises(KhaiError):
                await executor.submit(credential_job(project))
            return caught.value
        finally:
            await executor.shutdown()

    error = asyncio.run(scenario())
    assert error.code == "credentials_unsupported"
    assert count(runtime, "create_exec") == 0


def test_shared_budget_counts_closed_images_stops_active_siblings_and_blocks_recovery(tmp_path, project):
    """An image/generation switch cannot reset a session's remaining Plan allowance."""
    project = replace(gpu_project(project, 20.0), execution_budget_group="revision-1")
    sibling = replace(project, key=replace(project.key, project_id="another-image"))
    idle = replace(project, key=replace(project.key, project_id="idle-image"))
    clock, runtime = Clock(), FakeRuntime()

    async def scenario():
        first = worker(tmp_path, project, runtime, clock=clock, max_active_projects=3)
        await first.start()
        owner = await first.prepare_project(project)
        operation = await first.submit(job(project))
        await wait_for(lambda: len(runtime.outputs) == 1)
        clock.value += 12
        runtime.finish("exec-1")
        await terminal(first, operation)
        await first.close_project(owner)
        await first.shutdown()
        # Recovery reads durable history, including the image whose Project closed.
        recovered = worker(tmp_path, project, runtime, clock=clock, max_active_projects=3)
        await recovered.start()
        try:
            owner2 = await recovered.prepare_project(sibling)
            idle_owner = await recovered.prepare_project(idle)
            clock.value += 50  # idle is free, even with two persistent image containers
            operation2 = await recovered.submit(job(sibling, "second"))
            await wait_for(lambda: len(runtime.outputs) == 2)
            clock.value += 8
            await recovered.enforce_safeguards()
            assert (await recovered.get_project(owner2)).execution_seconds == 8.0
            assert (await recovered.get_project(owner2)).stop_reason == "budget_exhausted"
            assert (await recovered.get_project(idle_owner)).stop_reason == "budget_exhausted"
            assert (await recovered.get(operation2)).state is JobState.CANCELLED
            generation = replace(project, key=replace(project.key, project_id="project.2"))
            with pytest.raises(ConflictError, match="allowance is exhausted"):
                await recovered.prepare_project(generation)
            assert count(runtime, "create_exec") == 2
        finally:
            await recovered.shutdown()

    asyncio.run(scenario())


def test_a_shared_worker_allowance_cannot_change_or_leak_across_plans(tmp_path, project):
    project = replace(gpu_project(project, 1.0), execution_budget_group="revision-1")
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock, max_active_projects=3)

    async def scenario():
        await executor.start()
        try:
            await executor.prepare_project(project)
            different = replace(
                project, key=replace(project.key, project_id="image-2"), execution_budget_seconds=2.0
            )
            with pytest.raises(ConflictError, match="immutable"):
                await executor.prepare_project(different)
            another_plan = replace(different, key=replace(different.key, plan_id="another-plan"))
            assert await executor.prepare_project(another_plan)
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_corrupt_closed_member_accounting_fences_live_budget_siblings(tmp_path, project):
    import sqlite3

    project = replace(gpu_project(project, 20.0), execution_budget_group="revision-1")
    sibling = replace(project, key=replace(project.key, project_id="another-image"))
    clock, runtime = Clock(), FakeRuntime()
    executor = worker(tmp_path, project, runtime, clock=clock, max_active_projects=2)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            first = await executor.submit(job(project))
            await wait_for(lambda: len(runtime.outputs) == 1)
            clock.value += 2
            runtime.finish("exec-1")
            await terminal(executor, first)
            await executor.close_project(owner)
            other = await executor.prepare_project(sibling)
            await executor.submit(job(sibling, "second"))
            await wait_for(lambda: len(runtime.outputs) == 2)
            with sqlite3.connect(executor.accounting.path) as db:
                db.execute("UPDATE intervals SET started='corrupt' WHERE ended IS NOT NULL")
            with pytest.raises(ProviderError) as error:
                await executor.enforce_safeguards()
            assert error.value.code == "worker_accounting_corrupt"
            saved = executor.projects.load(other)
            assert saved.stop_kind == "cancel"
            assert saved.snapshot.stop_reason == "accounting_unavailable"
            assert not any(container.running for container in runtime.containers.values())
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def _in_plan(project, plan_id):
    return replace(project, key=replace(project.key, plan_id=plan_id))


def test_routine_commands_and_safety_passes_never_read_whole_journals(tmp_path, project):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    def whole_journal():
        raise AssertionError("a routine path read the whole journal")

    async def scenario():
        await executor.start()
        try:
            handle = await executor.prepare_project(project)
            first = await executor.submit(job(project, "first"))
            await wait_for(lambda: len(runtime.outputs) == 1)
            runtime.finish("exec-1")
            assert (await terminal(executor, first)).state is JobState.SUCCEEDED
            # Startup recovery reads every record once; from here on, each read goes through an index.
            executor.journal.entries = executor.projects.entries = whole_journal
            await executor.enforce_safeguards()
            second = await executor.submit(job(project, "second"))
            await wait_for(lambda: len(runtime.outputs) == 2)
            runtime.finish("exec-2")
            assert (await terminal(executor, second)).state is JobState.SUCCEEDED
            assert (await executor.get_project(handle)).state is ProjectState.READY
            await executor.enforce_safeguards()
            assert (await executor.close_project(handle)).state is ProjectState.CLOSED
            assert await executor.prune_finished_plans() == 0
        finally:
            del executor.journal.entries, executor.projects.entries
            await executor.shutdown()

    asyncio.run(scenario())


def test_plans_leave_the_journals_once_every_project_ended_past_the_retention(tmp_path, project, caplog):
    runtime = FakeRuntime()
    clock = Clock(time.time())
    # The test moves the clock past the retention in one step; a host lease longer than that step
    # keeps the safety pass from treating the jump as a lost host and stopping the active plan.
    executor = worker(
        tmp_path, project, runtime, clock=clock, host_disconnect_timeout_seconds=10 * 24 * 3600.0
    )
    done = gpu_project(_in_plan(project, "plan-done"))
    active = _in_plan(project, "plan-active")
    blocked = _in_plan(project, "plan-blocked")

    async def finished_job(spec, number):
        handle = await executor.prepare_project(spec)
        operation = await executor.submit(job(spec, "job-" + str(number)))
        await wait_for(lambda: len(runtime.outputs) == number)
        runtime.finish("exec-" + str(number))
        assert (await terminal(executor, operation)).state is JobState.SUCCEEDED
        return handle

    def intervals(spec):
        with sqlite3.connect(executor.accounting.path) as db:
            query = "SELECT COUNT(*) FROM intervals WHERE project=?"
            return db.execute(query, (project_identity(spec.key),)).fetchone()[0]

    def refuse(identity):
        raise ProviderError("docker_unavailable", "The engine did not answer")

    async def scenario():
        await executor.start()
        try:
            done_handle = await finished_job(done, 1)
            await finished_job(active, 2)
            blocked_handle = await finished_job(blocked, 3)
            assert (await executor.close_project(done_handle)).state is ProjectState.CLOSED
            remove, runtime.remove_container = runtime.remove_container, refuse
            with pytest.raises(ProviderError):
                await executor.close_project(blocked_handle)  # ended, but its container stays
            runtime.remove_container = remove
            assert intervals(done) == 1
            assert await executor.prune_finished_plans() == 0  # every plan ended within the retention

            clock.value += executor.finished_plan_retention_seconds + 3600
            await executor.record_host_contact(clock())
            with caplog.at_level(logging.INFO, logger=entrypoint_module.__name__):
                assert await executor.prune_finished_plans() == 1
            assert "Pruned plan plan-done from the worker journals: 1 Projects and 1 Jobs" in caplog.text
            assert executor.projects.plan_entries(done.key.scope, "plan-done") == ()
            assert executor.journal.project_entries(done.key) == ()
            assert intervals(done) == 0
            # A plan whose container still awaits removal is kept until the safety pass removes it.
            assert len(executor.projects.plan_entries(blocked.key.scope, "plan-blocked")) == 1
            await executor.enforce_safeguards()
            assert await executor.prune_finished_plans() == 1
            assert executor.projects.plan_entries(blocked.key.scope, "plan-blocked") == ()
            # A plan with a Project that has not ended keeps everything.
            assert [entry.handle.key for entry in executor.projects.active_entries()] == [active.key]
            assert len(executor.journal.project_entries(active.key)) == 1
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("retention", [60, 3651 * 24 * 3600.0, float("inf"), True, "3d"])
def test_finished_plans_are_kept_from_an_hour_to_ten_years(tmp_path, project, retention):
    with pytest.raises(ValidationError) as error:
        worker(tmp_path, project, FakeRuntime(), finished_plan_retention_seconds=retention)
    assert error.value.code == "invalid_journal_retention"


WORK = "/khai/jobs/one"


def talking(project, tmp_path):
    """The Project with a folder that its operations write to; a Job whose operation says there how far it is
    and looks there for the file that asks it to end; and the folder."""
    folder = tmp_path / "one"
    folder.mkdir()
    mounts = (BindMount(source=str(folder), target=WORK, read_only=False),)
    project = replace(project, container=replace(project.container, mounts=mounts))
    spec, files = job(project), {"progress_file": f"{WORK}/progress.jsonl", "cancel_file": f"{WORK}/cancel"}
    return project, replace(spec, container=replace(spec.container, **files)), folder


def test_a_job_says_how_far_it_is(tmp_path, project):
    runtime = FakeRuntime()
    project, spec, folder = talking(project, tmp_path)

    async def scenario():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(spec)
            await wait_for(lambda: "exec-1" in runtime.outputs)
            assert await executor.progress(handle) is None
            (folder / "progress.jsonl").write_text('{"step": 1}\n{"step": 2}\n{"st')
            before = executor.journal.load(handle)
            assert await executor.progress(handle) == '{"step": 2}'
            assert executor.journal.load(handle) == before
            runtime.finish("exec-1")
            await terminal(executor, handle)
            assert await executor.progress(handle) == '{"step": 2}'  # its last word
            silent = await executor.submit(job(project, "silent"))
            assert await executor.progress(silent) is None
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("exit_code, state", [(10, JobState.CANCELLED), (0, JobState.SUCCEEDED)])
def test_a_job_that_is_asked_to_end_ends_by_itself_and_its_project_goes_on(
    tmp_path, project, exit_code, state
):
    runtime = FakeRuntime()
    project, spec, folder = talking(project, tmp_path)

    async def scenario():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            handle = await executor.submit(spec)
            await wait_for(lambda: "exec-1" in runtime.outputs)
            asked = await executor.cancel(handle)
            assert (asked.state, asked.cancel_requested) == (JobState.RUNNING, True)
            assert (folder / "cancel").read_bytes() == b""
            assert await executor.cancel(handle) == asked  # asked twice is asked once
            assert await executor.result(handle) is None
            runtime.finish("exec-1", exit_code)
            ended = await terminal(executor, handle)
            assert (ended.state, ended.exit_code, ended.error) == (state, exit_code, None)
            assert (await executor.result(handle)).state is state
            assert await executor.cancel(handle) == ended
            assert count(runtime, "stop_container") == 0
            await wait_for(lambda: not executor._tasks)
            assert (await executor.get_project(owner)).state is ProjectState.READY
            following = await executor.submit(job(project, "next"))
            await wait_for(lambda: "exec-2" in runtime.outputs)
            runtime.finish("exec-2")
            assert (await terminal(executor, following)).state is JobState.SUCCEEDED
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_the_wish_to_end_a_job_is_saved_before_the_operation_can_see_it(tmp_path, project):
    """The file could not be made, and the worker starts again: the wish is not forgotten, and an operation
    that ends by itself after it has been cancelled, not failed."""
    runtime = FakeRuntime()
    project, spec, folder = talking(project, tmp_path)
    refused = ProviderError("job_file_unavailable", "Cannot create a file for the operation")

    async def scenario():
        first = worker(tmp_path, project, runtime)
        await first.start()
        await first.prepare_project(project)
        handle = await first.submit(spec)
        await wait_for(lambda: "exec-1" in runtime.outputs)
        with mock.patch.object(LaunchPolicy, "create_file", side_effect=refused):
            with pytest.raises(ProviderError) as error:
                await first.cancel(handle)
        assert error.value.code == "job_file_unavailable"
        assert first.journal.load(handle).cancel_intent
        await first.shutdown()
        second = worker(tmp_path, project, runtime)
        await second.start()
        try:
            assert (await second.get(handle)).state is JobState.RUNNING
            assert (await second.cancel(handle)).cancel_requested
            assert (folder / "cancel").is_file()
            runtime.finish("exec-1", 10)
            assert (await terminal(second, handle)).state is JobState.CANCELLED
        finally:
            await second.shutdown()

    asyncio.run(scenario())


def test_the_files_of_a_job_belong_to_the_scope_of_its_worker(tmp_path, project):
    runtime = FakeRuntime()
    project, spec, folder = talking(project, tmp_path)
    foreign = job_handle(replace(spec, key=replace(spec.key, target_id="other")))

    async def scenario():
        executor = worker(tmp_path, project, runtime)
        await executor.start()
        try:
            for call in (executor.progress, executor.cancel):
                with pytest.raises(ValidationError):
                    await call(foreign)
                with pytest.raises(KhaiError) as error:
                    await call(job_handle(spec))  # nobody has sent this one
                assert error.value.code == "job_not_found"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    assert list(folder.iterdir()) == []


# ---- the sandbox for the scripts of an agent ---------------------------------------------------------------
class FakeSandboxes:
    """What ExecutionWorker asks of WorkerSandboxes. While a sandbox is ``left``, OpenShell still has it."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.calls = []  # of these, and in the runtime's list as well: what came first
        self.opened = None
        self.left = False
        self.settles = False  # whether waiting is enough for OpenShell to delete it

    def _note(self, name, handle=None):
        self.calls.append(name)
        self.runtime.calls.append(("sandbox " + name, handle and handle.key.project_id))

    def start(self):
        self._note("start")

    def open(self, handle, container):
        self._note("open", handle)
        self.opened = container
        return self.calls.count("open") > 1

    def run(self, handle, code):
        self._note("run", handle)
        return CodeResult(run_id=code.run_id, ended=False, seconds=0.5)

    def result(self, handle, run_id):
        self._note("result", handle)
        return CodeResult(run_id=run_id, ended=True, seconds=1.5, exit_code=0)

    async def read(self, handle, part):
        self._note("read", handle)
        return b"x" * part.size

    def gone(self, handle):
        self._note("gone", handle)
        return not self.left

    def forget(self, handle):
        self._note("forget", handle)

    async def settle(self):
        self._note("settle")
        self.left = self.left and not self.settles

    async def close(self):
        self._note("close")


SCRIPT = CodeRun(run_id="1", interpreter="bash", script="true", timeout_seconds=30)


def with_sandbox(tmp_path, project, scenario, runtime=None, *, sandboxes=None, **options):
    """Run ``scenario(executor, handle)`` with a Project that has a sandbox."""
    runtime = runtime or FakeRuntime()
    sandboxes = sandboxes or FakeSandboxes(runtime)
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes, **options)

    async def whole():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            assert await executor.open_sandbox(owner) is False
            assert await executor.open_sandbox(owner) is True
            return await scenario(executor, owner)
        finally:
            await executor.shutdown()

    result = asyncio.run(whole())
    assert sandboxes.calls[0] == "start" and sandboxes.calls[-1] == "close"
    return runtime, sandboxes, result


async def refused(call):
    with pytest.raises(KhaiError) as caught:
        await call
    return caught.value.code


def test_a_ready_project_gets_a_sandbox_with_the_files_of_its_container(tmp_path, project):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    own = (DataMount(folder="steps/a", target="/khai/data"),)
    project = replace(project, container=replace(project.container, data_mounts=own))
    saved = []

    class Watching(FakeSandboxes):
        def open(self, handle, container):
            saved.append(executor.projects.load(handle).sandbox_requested)
            return super().open(handle, container)

    runtime = FakeRuntime()
    sandboxes = Watching(runtime)
    policy = launch_policy(tmp_path, data_dir=data_dir)
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes, launch_policy=policy)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            assert executor.projects.load(owner).sandbox_requested is False
            assert await executor.open_sandbox(owner) is False
            assert await executor.open_sandbox(owner) is True
            begun = await executor.run_code(owner, SCRIPT)
            ended = await executor.get_code(owner, "1")
            part = await executor.read_file(owner, FilePart(path="rows", offset=0, size=3))
            return begun, ended, part
        finally:
            await executor.shutdown()

    begun, ended, part = asyncio.run(scenario())
    assert saved == [True, True]  # before it is made: the service may end in between
    assert sandboxes.opened.mounts == (BindMount(source=str(data_dir / "steps/a"), target="/khai/data"),)
    assert (begun.ended, ended.ended, part) == (False, True, b"xxx")


def test_only_a_project_whose_container_runs_has_a_sandbox(tmp_path, project):
    async def scenario(executor, owner):
        await executor.close_project(owner)
        part = FilePart(path="rows", offset=0, size=3)
        said = [
            await refused(call)
            for call in (
                executor.open_sandbox(owner),
                executor.run_code(owner, SCRIPT),
                executor.read_file(owner, part),
            )
        ]
        elsewhere = replace(owner, key=replace(owner.key, target_id="elsewhere"))
        unknown = replace(owner, key=replace(owner.key, project_id="unknown"))
        return said, await refused(executor.open_sandbox(elsewhere)), await refused(
            executor.open_sandbox(unknown)
        )

    _, sandboxes, (said, elsewhere, unknown) = with_sandbox(tmp_path, project, scenario)
    assert said == ["project_stopping"] * 3
    assert (elsewhere, unknown) == ("worker_scope_mismatch", "project_not_found")
    assert sandboxes.calls.count("open") == 2


def test_a_project_without_its_container_has_no_sandbox_yet(tmp_path, project):
    class Pulling(FakeRuntime):
        def __init__(self):
            super().__init__()
            self.loaded = threading.Event()

        def check_ready(self, profile):
            if not self.loaded.is_set():
                raise CapabilityError("container_image_missing", "Needs pull")

        def pull_image(self, profile):
            assert self.loaded.wait(5)

    runtime = Pulling()
    sandboxes = FakeSandboxes(runtime)
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            calls = executor.open_sandbox(owner), executor.run_code(owner, SCRIPT)
            return [await refused(call) for call in calls], executor.projects.load(owner)
        finally:
            runtime.loaded.set()
            await executor.shutdown()

    said, entry = asyncio.run(scenario())
    assert entry.snapshot.state is ProjectState.PULLING and entry.sandbox_requested is False
    assert said == ["project_not_ready"] * 2 and "open" not in sandboxes.calls


def test_no_sandbox_is_made_when_the_service_ends_before_its_turn(tmp_path, project):
    async def scenario(executor, owner):
        async with executor._lock:  # another command is at work, and then the end comes first
            ending = asyncio.create_task(executor.shutdown())
            await asyncio.sleep(0.05)
            waiting = asyncio.create_task(refused(executor.open_sandbox(owner)))
            await asyncio.sleep(0.05)
        said = await waiting
        await ending
        return said

    _, sandboxes, said = with_sandbox(tmp_path, project, scenario)
    assert said == "worker_unavailable" and sandboxes.calls.count("open") == 2


def test_a_sandbox_is_not_made_for_a_mount_or_a_host_that_is_gone_since(tmp_path, project):
    """The Project was admitted when both were there."""
    project = with_input(tmp_path, project)
    clock, runtime = Clock(), FakeRuntime()
    sandboxes = FakeSandboxes(runtime)
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes, clock=clock)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            policy = executor.launch_policy
            executor.launch_policy = replace(policy, allowed_mount_roots=(tmp_path / "other",))
            mount = await refused(executor.open_sandbox(owner))
            executor.launch_policy = policy
            clock.value += 901
            return mount, await refused(executor.open_sandbox(owner)), executor.projects.load(owner)
        finally:
            await executor.shutdown()

    mount, host, entry = asyncio.run(scenario())
    assert (mount, host) == ("mount_source_not_allowed", "host_contact_expired")
    assert "open" not in sandboxes.calls and entry.sandbox_requested is False


def test_a_worker_without_sandboxes_says_so(tmp_path, project):
    executor = worker(tmp_path, project, FakeRuntime())

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            part = FilePart(path="rows", offset=0, size=3)
            said = [
                await refused(call)
                for call in (
                    executor.open_sandbox(owner),
                    executor.run_code(owner, SCRIPT),
                    executor.get_code(owner, "1"),
                    executor.read_file(owner, part),
                )
            ]
            assert (await executor.close_project(owner)).state is ProjectState.CLOSED
            return said
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()) == ["sandboxes_unsupported"] * 4


@pytest.mark.parametrize("end, state", [("close", ProjectState.CLOSED), ("cancel", ProjectState.CANCELLED)])
def test_a_project_ends_only_when_its_sandbox_is_gone(tmp_path, project, end, state):
    """A script in it may still use the GPUs, so the Project keeps them until then."""
    alone = on_gpus(project, "project", "0")

    async def scenario(executor, owner):
        executor.sandboxes.left = True
        stopping = await getattr(executor, end + "_project")(owner)
        assert await refused(executor.run_code(owner, SCRIPT)) == "project_stopping"
        again = await executor.get_project(owner)
        await executor.enforce_safeguards()
        other = await refused(executor.prepare_project(on_gpus(project, "next", "0")))
        stopped = count(executor.runtime, "stop_container")
        executor.sandboxes.left = False
        await executor.enforce_safeguards()
        return stopping, again, other, stopped, await executor.get_project(owner)

    runtime, sandboxes, (stopping, again, other, stopped, last) = with_sandbox(tmp_path, alone, scenario)
    for snapshot in (stopping, again):
        assert snapshot.state is ProjectState.STOP_REQUESTED
        assert snapshot.error.code == "stop_confirmation_pending"
        assert snapshot.error.details == {"cause_code": "sandbox_still_open"}
    assert (other, stopped) == ("worker_gpu_busy", 0)
    assert last.state is state and last.error is None
    assert count(runtime, "stop_container") == count(runtime, "remove_container") == 1
    assert sandboxes.calls[-2:] == ["forget", "close"]


def test_only_a_project_that_asked_for_a_sandbox_waits_for_openshell(tmp_path, project):
    """OpenShell may be down for good, and most work needs none of it."""
    runtime = FakeRuntime()
    sandboxes = FakeSandboxes(runtime)
    sandboxes.left = True
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes)

    async def scenario():
        await executor.start()
        try:
            owner = await executor.prepare_project(project)
            return (await executor.close_project(owner)).state
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()) is ProjectState.CLOSED
    assert "gone" not in sandboxes.calls


def test_when_a_container_ends_by_itself_its_sandbox_goes_too(tmp_path, project):
    async def scenario(executor, owner):
        executor.sandboxes.left = True
        executor.runtime.stop_container("container-1")  # by somebody else than KHAI
        await executor.enforce_safeguards()
        failed = await executor.get_project(owner)
        assert await refused(executor.run_code(owner, SCRIPT)) == "project_stopping"
        kept = dict(executor.runtime.containers)
        executor.sandboxes.left = False
        await executor.enforce_safeguards()
        return failed, kept, dict(executor.runtime.containers)

    _, sandboxes, (failed, kept, left) = with_sandbox(tmp_path, project, scenario)
    assert failed.state is ProjectState.FAILED and len(kept) == 1 and left == {}
    assert sandboxes.calls.count("gone") >= 2


def test_the_sandboxes_of_a_worker_that_lost_its_host_go_with_its_projects(tmp_path, project):
    clock = Clock()

    async def scenario(executor, owner):
        clock.value += 901
        await executor.enforce_safeguards()
        return await executor.get_project(owner)

    _, sandboxes, snapshot = with_sandbox(tmp_path, project, scenario, clock=clock)
    assert snapshot.state is ProjectState.CANCELLED and snapshot.stop_reason == "host_contact_expired"
    assert "gone" in sandboxes.calls


def test_after_a_restart_a_project_still_waits_for_its_sandbox(tmp_path, project):
    """That it may exist is in the journal, since the service that made it has ended."""
    runtime = FakeRuntime()

    async def nothing(executor, owner):
        return owner

    _, _, owner = with_sandbox(tmp_path, project, nothing, runtime)
    sandboxes = FakeSandboxes(runtime)
    sandboxes.left = True
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes)

    async def scenario():
        await executor.start()
        try:
            assert (await executor.get_project(owner)).state is ProjectState.READY
            pending = await executor.cancel_project(owner)
            sandboxes.left = False
            return pending.state, (await executor.get_project(owner)).state
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()) == (ProjectState.STOP_REQUESTED, ProjectState.CANCELLED)
    assert count(runtime, "create_container") == 1


def test_a_worker_whose_openshell_is_gone_since_ends_its_projects_and_says_what_may_be_left(
    tmp_path, project, caplog
):
    runtime = FakeRuntime()

    async def nothing(executor, owner):
        return owner

    _, _, owner = with_sandbox(tmp_path, project, nothing, runtime)
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            return (await executor.cancel_project(owner)).state
        finally:
            await executor.shutdown()

    assert asyncio.run(scenario()) is ProjectState.CANCELLED and not runtime.containers
    warned = [line for line in caplog.messages if "finds no OpenShell any more" in line]
    assert warned == [
        "Project plan/project had a sandbox, and this worker finds no OpenShell any more:"
        " the sandbox may still be there"
    ]


@pytest.mark.parametrize("settles", [True, False])
def test_with_damaged_accounting_the_sandboxes_go_before_the_service_ends(tmp_path, project, settles):
    """No later safety pass comes, so the service waits a while. What is still left then, the next one
    deletes, and the container stays until it has."""
    runtime = FakeRuntime()

    async def nothing(executor, owner):
        return owner

    with_sandbox(tmp_path, project, nothing, runtime)
    (tmp_path / "worker" / "accounting.sqlite").unlink()
    sandboxes = FakeSandboxes(runtime)
    sandboxes.left, sandboxes.settles = True, settles
    executor = worker(tmp_path, project, runtime, sandboxes=sandboxes)

    async def scenario():
        await executor.start()

    with pytest.raises(KhaiError):
        asyncio.run(scenario())
    assert "settle" in sandboxes.calls and bool(runtime.containers) is not settles
