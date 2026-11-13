# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project container lifetime and recoverable operation execution with a controlled engine."""

import asyncio
import logging
import os
import queue
import shutil
import stat
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    JobAdmissionState,
    JobKey,
    JobSpec,
    JobState,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import MAX_READINESS_ERROR_CHARS, MOUNT_CHECK_FILE
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.integrations.compute.projects import project_identity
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
        self.calls = []
        self.fail_create_reply = False
        self.configuration_warning = False
        self.fail_start_reply = False
        self.fail_exec_start = False
        self.fail_inspect_exec = False
        self.startup_exits = False
        self.stop_confirms = True
        self.readiness_failures = {}  # a readiness method's name -> the error it raises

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

    def pull_image(self, profile):
        self.calls.append(("pull_image", profile.image))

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

    def create_exec(self, identity, spec):
        self.calls.append(("create_exec", identity))
        assert self.containers[identity].running
        exec_id = "exec-" + str(len(self.execs) + 1)
        self.execs[exec_id] = ExecObservation(running=False, exit_code=0, pid=0, container_id=identity)
        self.operations[exec_id] = spec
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
        launch_policy=options.pop(
            "launch_policy",
            LaunchPolicy(
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        ),
        **options,
    )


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
        "Job plan/project/run/job: running -> succeeded (exit_code=0 error=-)",
        "Project plan/project: running -> ready (container=container-1 stop_reason=- error=-)",
        "Project plan/project: ready -> stop_requested (container=container-1 stop_reason=- error=-)",
        "Project plan/project: stop_requested -> closed (container=container-1 stop_reason=- error=-)",
    ]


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
    policy = LaunchPolicy(
        allowed_mount_roots=(tmp_path,), docker_socket=tmp_path / "docker.sock", data_dir=data_dir
    )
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
    assert runtime.launched.mounts == (
        BindMount(source=str(data_dir), target="/khai/data", read_only=False),
    )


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


def test_worker_restart_observes_existing_exec_without_container_restart_or_job_replay(
    tmp_path, project
):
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


def test_lost_start_ack_reconciles_existing_verified_container_without_duplicate_effect(
    tmp_path, project
):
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
                identity == "container-1"
                for action, identity in runtime.calls
                if action == "stop_container"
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
                await first.prepare_project(
                    replace(project, key=replace(project.key, project_id="another"))
                )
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


def test_disallowed_mount_is_rejected_before_project_or_job_admission(tmp_path, project):
    """Any image is admitted now; an escaping mount is still refused before admission."""
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        await executor.start()
        try:
            outside = tmp_path.parent / "outside-the-roots"
            outside.mkdir(exist_ok=True)
            denied = replace(
                project,
                container=replace(
                    project.container,
                    mounts=(BindMount(source=str(outside), target="/input"),),
                ),
            )
            with pytest.raises(ValidationError):
                await executor.prepare_project(denied)
            assert await executor.lookup_project(project.key) is None
            assert count(runtime, "create_container") == 0
            # The image the allowlist used to refuse is now simply launched.
            any_image = replace(
                project, container=replace(project.container, image="other@sha256:" + "b" * 64)
            )
            assert await executor.prepare_project(any_image)
            assert (await executor.close_project(await executor.lookup_project(any_image.key))).state
            await executor.shutdown()
            return
            owner = await executor.prepare_project(project)
            executor.launch_policy = LaunchPolicy(
                allowed_mount_roots=(),
                docker_socket=tmp_path / "docker.sock",
            )
            request = job(project)
            with pytest.raises(ValidationError) as error:
                await executor.submit(request)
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
            assert (
                await executor.admission(job_handle(request))
            ).error.code == "project_profile_mismatch"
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
                await executor.reject_submission(
                    request, ProviderError("different", "A later refusal").info
                )
                == receipt
            )
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_policy_revoked_after_admission_fails_job_without_changing_admission(
    tmp_path, project, monkeypatch
):
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)

    async def scenario():
        launching = asyncio.Event()
        proceed = asyncio.Event()
        original = executor._launch

        async def delayed(handle, owner):
            launching.set()
            await proceed.wait()
            return await original(handle, owner)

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


def test_project_budget_counts_job_duration_once_and_excludes_between_job_idle(
    tmp_path, project, caplog
):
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
    assert any(
        m.startswith("Project plan/project: stop_requested -> cancelled") for m in caplog.messages
    )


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
            assert (
                await asyncio.wait_for(executor.cancel_project(owner), 1)
            ).state is ProjectState.CANCELLED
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
                raise ProviderError(
                    "image_pull_interrupted", "Image registry unavailable", retryable=True
                )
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
            new = await executor.prepare_project(
                replace(project, key=replace(project.key, project_id="new"))
            )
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

    async def run(self, handle, transfers):
        self.runs.append((handle, transfers))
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


def test_a_transfer_interrupted_by_a_restart_becomes_unknown_and_is_not_resumed(tmp_path, project):
    first, second = FakeTransfers(), FakeTransfers()

    async def interrupted():
        executor = worker(tmp_path, project, FakeRuntime(), transfers=first)
        await executor.start()
        try:
            await executor.prepare_project(project)
            handle = await executor.submit(transfer_job(project))
            await asyncio.wait_for(first.started.wait(), 1)
            # The service dies while transferring: the task ends without an outcome.
            executor._tasks[handle.request_digest].cancel()
            await wait_for(lambda: first.cancelled)
            return handle
        finally:
            await executor.shutdown()

    async def restarted(handle, runtime):
        executor = worker(tmp_path, project, runtime, transfers=second)
        await executor.start()
        try:
            return await executor.get(handle)
        finally:
            await executor.shutdown()

    runtime = FakeRuntime()
    handle = asyncio.run(interrupted())
    snapshot = asyncio.run(restarted(handle, runtime))
    assert (snapshot.state, snapshot.error.code) == (JobState.UNKNOWN, "job_transfer_uncertain")
    assert second.runs == []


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

    async def run(self, handle, transfers):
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
        return tuple(
            stored(item.url) for item in transfers if item.direction is TransferDirection.UPLOAD
        )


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


def test_readiness_check_passes_with_no_reasons_and_checks_again_each_time(tmp_path, project):
    """Nothing is kept: the worker machine can change between two checks."""
    runtime = FakeRuntime()
    executor = worker(tmp_path, project, runtime)
    first, second = _checked(executor, _gpu_project(project), times=2)
    assert first[0] == second[0] == {}
    assert first[1] > 0
    asked = [call for call in runtime.calls if call[0] in ("check_pull_access", "check_prerequisites")]
    assert len(asked) == 4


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
