# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real INET WebSocket and SQLite coverage; only the container engine is a CPU fake.

These tests validate host/worker coordination, not worker installation,
Docker daemon behavior, GPU operation correctness or CV image compatibility.
Worker reconstruction replaces Python objects against durable SQLite state; it
does not simulate an OS-process or Docker-daemon restart.
"""

import asyncio
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass, field, replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState
from khai.core.contracts.jobs import ContainerSpec, JobKey, JobSpec, JobState, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerAction
from khai.core.errors import CapabilityError, ConflictError, ProviderError
from khai.integrations.compute.backends.registered import RegisteredComputePlugin
from khai.integrations.compute.connections import (
    HostWorkerListener,
    WorkerBinding,
    WorkerConnection,
)
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.journal import JobJournal
from khai.integrations.compute.projects import ProjectJournal
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerObservation, ExecObservation
from khai.integrations.compute.workers.service import WorkerService


class EngineOutput:
    def __init__(self):
        self.queue = queue.Queue()
        self.closed = threading.Event()

    def __iter__(self):
        return self

    def __next__(self):
        while not self.closed.is_set():
            try:
                item = self.queue.get(timeout=0.02)
            except queue.Empty:
                continue
            if item is None:
                raise StopIteration
            return item
        raise StopIteration

    def close(self):
        self.closed.set()


@dataclass
class Operation:
    container_id: str
    running: bool = False
    exit_code: int | None = None
    output: EngineOutput = field(default_factory=EngineOutput)


class Engine:
    """Keep operation state independent from the host connection lifetime."""

    def __init__(self):
        self.lock = threading.Lock()
        self.containers = {}
        self.names = {}
        self.operations = {}
        self.calls = []
        self.missing_execs = set()
        self.stop_confirms = True

    def inspect_container(self, identity):
        with self.lock:
            return self.containers.get(self.names.get(identity, identity))

    def check_ready(self, profile):
        pass

    def pull_image(self, profile):
        self.calls.append("pull_image")

    def remove_container(self, identity):
        with self.lock:
            assert not self.containers[identity].running
            del self.containers[identity]
            self.calls.append("remove_container")

    def container_logs(self, identity, *, tail=100, max_bytes=65536):
        with self.lock:
            assert not self.containers[identity].running
            self.calls.append("container_logs")
            return b"container shutdown evidence\n"[:max_bytes]

    def create_container(self, profile, name, labels):
        with self.lock:
            identity = f"container-{len(self.containers) + 1}"
            self.containers[identity] = ContainerObservation(
                container_id=identity,
                image_id="sha256:" + "b" * 64,
                running=False,
                labels=dict(labels),
                image_reference=profile.image,
            )
            self.names[name] = identity
            self.calls.append("create_container")
            return identity

    def start_container(self, identity):
        with self.lock:
            self.containers[identity] = replace(self.containers[identity], running=True)
            self.calls.append("start_container")

    def stop_container(self, identity, timeout_seconds=10):
        with self.lock:
            self.calls.append("stop_container")
            if self.stop_confirms:
                self._confirm_stop(identity)

    def confirm_stop(self, identity):
        """Make engine stop evidence observable separately from its acknowledgement."""
        with self.lock:
            self._confirm_stop(identity)

    def _confirm_stop(self, identity):
        self.containers[identity] = replace(
            self.containers[identity], running=False, exit_code=137, oom_killed=False
        )
        for operation in self.operations.values():
            if operation.container_id == identity and operation.running:
                operation.running = False
                operation.exit_code = 137
                operation.output.queue.put(None)

    def create_exec(self, container_id, spec, secrets=None):
        with self.lock:
            assert self.containers[container_id].running
            identity = f"exec-{len(self.operations) + 1}"
            self.operations[identity] = Operation(container_id)
            self.calls.append("create_exec")
            return identity

    def start_exec(self, identity):
        with self.lock:
            operation = self.operations[identity]
            operation.running = True
            operation.output.queue.put(f"started {identity}\n".encode())
            self.calls.append("start_exec")
            return operation.output

    def inspect_exec(self, identity):
        with self.lock:
            if identity in self.missing_execs:
                raise ProviderError("exec_unavailable", "Operation evidence is unavailable")
            operation = self.operations[identity]
            return ExecObservation(
                running=operation.running,
                exit_code=operation.exit_code,
                pid=123 if operation.running else 0,
                container_id=operation.container_id,
            )

    def finish(self, identity):
        with self.lock:
            operation = self.operations[identity]
            assert operation.running
            operation.running = False
            operation.exit_code = 0
            operation.output.queue.put(f"finished {identity}\n".encode())
            operation.output.queue.put(None)

    def close(self):
        with self.lock:
            for operation in self.operations.values():
                operation.output.close()

    def count(self, method):
        with self.lock:
            return self.calls.count(method)


@pytest.fixture(params=["local", "remote"])
def endpoint(request):
    return request.param


@pytest.fixture
def spec():
    return ProjectSpec(
        key=ProjectKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            plan_id="plan",
            project_id="project",
        ),
        container=ContainerSpec(
            image="registry.invalid/cv@sha256:" + "a" * 64,
            argv=("project-service", "--serve"),
        ),
    )


def job(spec, number):
    return JobSpec(
        key=JobKey(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            execution=ExecutionRef(
                plan_id=spec.key.plan_id,
                project_id=spec.key.project_id,
                run_id=f"run-{number}",
                job_id=f"job-{number}",
            ),
        ),
        submission_key=f"submit-{number}",
        container=replace(spec.container, argv=("operation", str(number))),
    )


def listener(spec, endpoint, port=0, *, open_enrollment=False):
    workers = (
        None
        if open_enrollment
        else (WorkerBinding(worker_id="worker", scope=spec.key.scope, target_id=spec.key.target_id),)
    )
    host = HostWorkerListener(
        "127.0.0.1",
        port,
        workers=workers,
        heartbeat_timeout_seconds=2,
        request_timeout_seconds=2,
    )
    host.test_backend = endpoint
    return host


def connection(spec, endpoint, host, dispatch, *, instance_id="process-1", contact_clock=time.time):
    return WorkerConnection(
        WorkerRegistration(
            worker_id="worker",
            instance_id=instance_id,
            scope=spec.key.scope,
            target_id=spec.key.target_id,
        ),
        host="127.0.0.1",
        port=host.bound_port,
        dispatch=dispatch,
        heartbeat_interval_seconds=0.1,
        connect_timeout_seconds=1,
        reconnect_delay_seconds=0.05,
        expected_host_timeout_seconds=2,
        contact_clock=contact_clock,
    )


def controller(root, spec, host):
    plugin = RegisteredComputePlugin(
        spec.key.scope,
        spec.key.target_id,
        listener=host,
        worker_id="worker",
        require_loopback=host.test_backend == "local",
    )
    return ComputeController(
        scope=spec.key.scope,
        plugins={spec.key.target_id: plugin},
        journal=JobJournal(root / "host-jobs.sqlite"),
        projects=ProjectJournal(root / "host-projects.sqlite"),
    )


async def await_job_state(caller, handle, state):
    async def observe():
        while True:
            snapshot = await caller.get(handle)
            if snapshot.state is state:
                return snapshot
            if snapshot.state.terminal:
                pytest.fail(f"Expected {state}, got terminal {snapshot.state}")
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(observe(), 4)


async def assert_removed_with_evidence(worker, project, engine):
    assert engine.inspect_container("container-1") is None
    assert engine.count("remove_container") == 1
    entry = await asyncio.to_thread(worker.projects.load, project)
    assert entry.exit_evidence is not None
    assert entry.exit_evidence.exit_code == 137
    assert entry.exit_evidence.oom_killed is False
    assert entry.exit_evidence.logs_collected
    assert entry.exit_evidence.log_tail == b"container shutdown evidence\n"
    assert engine.calls.index("container_logs") < engine.calls.index("remove_container")


async def stop_connection(stop, task):
    stop.set()
    await asyncio.wait_for(task, 3)


def test_worker_registers_before_project_and_reuses_container_across_runs(
    tmp_path, spec, endpoint, monkeypatch
):
    async def forbid_command_subprocess(*args, **kwargs):
        pytest.fail("Registered worker commands must use the existing channel, not SSH subprocesses")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbid_command_subprocess)

    async def scenario():
        engine = Engine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        await worker.start()
        service = WorkerService(worker)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            registered = await host.wait_for_worker("worker", timeout_seconds=3)
            assert registered.worker_id == "worker"
            assert registered.target_id == spec.key.target_id
            assert host.is_connected("worker")
            assert isinstance(host.bound_port, int)
            assert engine.count("create_container") == 0
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            assert (await caller.get_project(project)).state is ProjectState.READY
            for number in (1, 2):
                handle = await caller.submit(job(spec, number))
                snapshot = await await_job_state(caller, handle, JobState.RUNNING)
                assert snapshot.container_id == "container-1"
                assert engine.count("stop_container") == 0
                engine.finish(f"exec-{number}")
                await await_job_state(caller, handle, JobState.SUCCEEDED)
                result = await caller.result(handle)
                assert result.exit_code == 0
                assert result.artifacts == ()
            assert engine.count("create_container") == engine.count("start_container") == 1
            assert engine.count("create_exec") == engine.count("start_exec") == 2
            assert (await caller.close_project(project)).state is ProjectState.CLOSED
            assert engine.count("stop_container") == 1
            assert host.is_connected("worker")
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_open_enrollment_host_runs_project_and_job_for_worker_it_never_configured(
    tmp_path, spec, endpoint
):
    async def scenario():
        engine = Engine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        await worker.start()
        service = WorkerService(worker)
        host = listener(spec, endpoint, open_enrollment=True)
        assert host.open_enrollment
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            registered = await host.wait_for_worker("worker", timeout_seconds=3)
            assert (registered.scope, registered.target_id) == (spec.key.scope, spec.key.target_id)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            assert (await caller.get_project(project)).state is ProjectState.READY
            handle = await caller.submit(job(spec, 1))
            await await_job_state(caller, handle, JobState.RUNNING)
            engine.finish("exec-1")
            await await_job_state(caller, handle, JobState.SUCCEEDED)
            assert (await caller.result(handle)).exit_code == 0
            assert (await caller.close_project(project)).state is ProjectState.CLOSED
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_reverse_channel_cancels_project_without_supporting_job_only_cancel(tmp_path, spec, endpoint):
    async def scenario():
        engine = Engine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        await worker.start()
        service = WorkerService(worker)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            handle = await caller.submit(job(spec, 1))
            await await_job_state(caller, handle, JobState.RUNNING)
            with pytest.raises(CapabilityError) as error:
                await caller.cancel(handle)
            assert error.value.code == "job_cancel_unsupported"
            assert engine.count("stop_container") == 0
            assert engine.inspect_exec("exec-1").running
            assert (await caller.cancel_project(project)).state is ProjectState.CANCELLED
            assert engine.count("stop_container") == 1
            await await_job_state(caller, handle, JobState.CANCELLED)
            assert (await caller.result(handle)).state is JobState.CANCELLED
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_lost_submission_reply_reconnects_without_replaying_job(tmp_path, spec, endpoint):
    async def scenario():
        engine = Engine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        await worker.start()
        service = WorkerService(worker)
        accepted = asyncio.Event()
        release_reply = asyncio.Event()

        async def delay_submission_reply(request):
            reply = await service.dispatch(request)
            if request.action is WorkerAction.SUBMIT:
                accepted.set()
                await release_reply.wait()
            return reply

        host = listener(spec, endpoint)
        await host.start()
        port = host.bound_port
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, delay_submission_reply), stop)
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            request = job(spec, 1)
            submitting = asyncio.create_task(caller.submit(request))
            await asyncio.wait_for(accepted.wait(), 3)
            expected = job_handle(request)
            await await_job_state(worker, expected, JobState.RUNNING)
            await host.close()
            with pytest.raises(ProviderError):
                await submitting
            assert not host.is_connected("worker")
            assert engine.inspect_exec("exec-1").running
            assert engine.count("stop_container") == 0
            release_reply.set()

            host = listener(spec, endpoint, port=port)
            await host.start()
            await host.wait_for_worker("worker", timeout_seconds=4)
            restored = controller(tmp_path, spec, host)
            assert await restored.lookup_project(spec.key) == project
            assert await restored.lookup(request.key, request.submission_key) == expected
            assert (await restored.get(expected)).state is JobState.RUNNING
            assert await restored.submit(request) == expected
            assert engine.count("create_container") == engine.count("start_container") == 1
            assert engine.count("create_exec") == engine.count("start_exec") == 1
            engine.finish("exec-1")
            await await_job_state(restored, expected, JobState.SUCCEEDED)
            assert (await restored.result(expected)).exit_code == 0
            assert (await restored.close_project(project)).state is ProjectState.CLOSED
        finally:
            release_reply.set()
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("missing_completion", [False, True], ids=["exec-observable", "exec-missing"])
def test_reconstructed_worker_restores_durable_job_without_replay(
    tmp_path, spec, endpoint, missing_completion
):
    async def scenario():
        engine = Engine()
        worker_arguments = dict(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        worker = ExecutionWorker(**worker_arguments)
        await worker.start()
        service = WorkerService(worker)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            request = job(spec, 1)
            handle = await caller.submit(request)
            await await_job_state(caller, handle, JobState.RUNNING)
            original_worker, original_service = worker, service
            await stop_connection(stop, outbound)
            await service.close()
            await worker.shutdown()
            # The engine outlives the Python worker. Shutdown disconnects readers;
            # it must not stop the Project or re-execute its accepted operation.
            assert engine.inspect_exec("exec-1").running
            assert engine.count("stop_container") == 0

            async def disconnected():
                while host.is_connected("worker"):
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(disconnected(), 3)
            if missing_completion:
                engine.missing_execs.add("exec-1")
            worker = ExecutionWorker(**worker_arguments)
            await worker.start()
            service = WorkerService(worker)
            assert worker is not original_worker
            assert service is not original_service
            stop = asyncio.Event()
            outbound = asyncio.create_task(
                service.run(
                    connection(spec, endpoint, host, service.dispatch, instance_id="process-2"),
                    stop,
                )
            )
            registered = await host.wait_for_worker("worker", timeout_seconds=3)
            assert registered.instance_id == "process-2"
            assert await caller.lookup_project(spec.key) == project
            assert await caller.lookup(request.key, request.submission_key) == handle
            assert (await caller.get_project(project)).state is ProjectState.RUNNING
            expected = JobState.UNKNOWN if missing_completion else JobState.RUNNING
            await await_job_state(caller, handle, expected)
            assert await caller.result(handle) is None
            assert (await caller.logs(handle)).incomplete
            # Exercise target-side durable lookup and repeated submit, not only
            # the existing host controller's stored acknowledgement.
            assert await worker.lookup(request.key, request.submission_key) == handle
            assert await worker.submit(request) == handle
            assert await caller.submit(request) == handle
            assert engine.count("create_container") == engine.count("start_container") == 1
            assert engine.count("create_exec") == engine.count("start_exec") == 1

            if missing_completion:
                assert (await caller.cancel_project(project)).state is ProjectState.CANCELLED
                await assert_removed_with_evidence(worker, project, engine)
                # Project termination establishes containment, not a fabricated
                # outcome for a Job whose completion evidence cannot be read.
                snapshot = await caller.get(handle)
                assert snapshot.state is JobState.UNKNOWN
                assert snapshot.cancel_requested
                assert await caller.result(handle) is None
            else:
                engine.finish("exec-1")
                await await_job_state(caller, handle, JobState.SUCCEEDED)
                assert (await caller.result(handle)).exit_code == 0
                assert (await caller.close_project(project)).state is ProjectState.CLOSED
            assert engine.count("create_exec") == engine.count("start_exec") == 1
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_project_stop_acknowledgement_waits_for_confirmed_container_termination(
    tmp_path, spec, endpoint
):
    async def scenario():
        engine = Engine()
        engine.stop_confirms = False
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        await worker.start()
        service = WorkerService(worker)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            handle = await caller.submit(job(spec, 1))
            await await_job_state(caller, handle, JobState.RUNNING)
            stopping = await caller.cancel_project(project)
            assert stopping.state is ProjectState.STOP_REQUESTED
            assert engine.count("stop_container") == 1
            assert engine.inspect_container("container-1").running
            assert (await caller.get_project(project)).state is ProjectState.STOP_REQUESTED
            assert (await caller.get(handle)).state is JobState.RUNNING
            assert await caller.result(handle) is None

            engine.confirm_stop("container-1")
            confirmed = await caller.get_project(project)
            assert confirmed.state is ProjectState.CANCELLED
            assert confirmed.version > stopping.version
            assert (await caller.get(handle)).state is JobState.CANCELLED
            assert (await caller.result(handle)).state is JobState.CANCELLED
            await assert_removed_with_evidence(worker, project, engine)
            assert (await caller.get_project(project)).state is ProjectState.CANCELLED
            assert engine.count("create_container") == engine.count("start_container") == 1
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("permanent", [True, False], ids=["durable-rejection", "transient-refusal"])
def test_lost_rejection_receipt_survives_worker_reconstruction(tmp_path, spec, endpoint, permanent):
    """Recover durable refusals; a lost transient refusal must preserve uncertainty."""

    async def scenario():
        engine = Engine()
        policy = LaunchPolicy(
            allowed_images=("registry.invalid/cv",),
            allowed_mount_roots=(tmp_path,),
            docker_socket=tmp_path / "docker.sock",
        )

        def make_worker():
            return ExecutionWorker(
                scope=spec.key.scope,
                target_id=spec.key.target_id,
                state_dir=tmp_path / "worker-state",
                runtime=engine,
                launch_policy=policy,
            )

        worker = make_worker()
        await worker.start()
        service = WorkerService(worker)
        rejected = asyncio.Event()
        release = asyncio.Event()

        async def lose_refusal(request):
            reply = await service.dispatch(request)
            if request.action is WorkerAction.SUBMIT:
                assert reply.error is not None
                rejected.set()
                await release.wait()
            return reply

        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(service.run(connection(spec, endpoint, host, lose_refusal), stop))
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            request = job(spec, 1)
            if permanent:
                request = replace(
                    request, container=replace(request.container, docker_options={"shm_size": "1g"})
                )
            else:
                other = await worker.submit(job(spec, 2))
                await await_job_state(worker, other, JobState.RUNNING)
            pending = asyncio.create_task(caller.submit(request))
            await asyncio.wait_for(rejected.wait(), 3)
            port = host.bound_port
            await host.close()
            with pytest.raises(ProviderError):
                await pending
            release.set()
            await stop_connection(stop, outbound)
            await service.close()
            await worker.shutdown()

            if not permanent:
                engine.finish("exec-1")
            worker = make_worker()
            await worker.start()
            service = WorkerService(worker)
            host = listener(spec, endpoint, port=port)
            await host.start()
            stop = asyncio.Event()
            outbound = asyncio.create_task(
                service.run(
                    connection(spec, endpoint, host, service.dispatch, instance_id="process-2"),
                    stop,
                )
            )
            await host.wait_for_worker("worker", timeout_seconds=3)
            restored = controller(tmp_path, spec, host)
            observed = await restored.get(job_handle(request))
            if permanent:
                assert observed.state is JobState.FAILED
                assert observed.error.code == "project_profile_mismatch"
                assert (await restored.result(job_handle(request))).state is JobState.FAILED
                with pytest.raises(ConflictError) as caught:
                    await restored.submit(request)
                assert caught.value.code == "project_profile_mismatch"
                assert engine.count("create_exec") == engine.count("start_exec") == 0
                assert (await restored.close_project(project)).state is ProjectState.CLOSED
            else:
                # A lost capacity response proves neither acceptance nor rejection
                # to the host. No durable tombstone and no automatic replay follow.
                assert observed.state is JobState.UNKNOWN
                assert observed.error.code == "job_submission_unknown"
                assert await restored.result(job_handle(request)) is None
                assert await worker.admission(job_handle(request)) is None
                with pytest.raises(ConflictError) as caught:
                    await restored.submit(request)
                assert caught.value.code == "job_submission_unknown"
                assert engine.count("create_exec") == engine.count("start_exec") == 1
                assert (await restored.cancel_project(project)).state is ProjectState.CANCELLED
                assert (await restored.get(job_handle(request))).state is JobState.UNKNOWN
            await assert_removed_with_evidence(worker, project, engine)
        finally:
            release.set()
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_project_budget_stops_two_gpu_jobs_after_ten_active_wall_minutes(tmp_path, spec, endpoint):
    """The real command channel carries Project budget state without multiplying GPUs."""
    from khai.core.contracts.jobs import ResourceRequirements

    async def scenario():
        configured = replace(
            spec,
            execution_budget_seconds=600,
            container=replace(spec.container, resources=ResourceRequirements(gpu_devices=("0", "1"))),
        )
        clock = [100.0]
        engine = Engine()
        worker = ExecutionWorker(
            scope=configured.key.scope,
            target_id=configured.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
            clock=lambda: clock[0],
        )
        await worker.start()
        service = WorkerService(worker)
        host = listener(configured, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(
                connection(configured, endpoint, host, service.dispatch, contact_clock=worker.clock),
                stop,
            )
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, configured, host)
            project = await caller.prepare_project(configured)
            handle = await caller.submit(job(configured, 1))
            await await_job_state(caller, handle, JobState.RUNNING)
            clock[0] = 400.0
            await worker.enforce_safeguards()
            halfway = await caller.get_project(project)
            assert halfway.state is ProjectState.RUNNING
            assert halfway.execution_seconds == 300
            assert engine.count("stop_container") == 0
            engine.finish("exec-1")
            await await_job_state(caller, handle, JobState.SUCCEEDED)
            assert (await caller.get_project(project)).state is ProjectState.READY
            clock[0] = 500.0  # An idle gap between Jobs does not consume the budget.
            await worker.enforce_safeguards()
            idle = await caller.get_project(project)
            assert idle.execution_seconds == 300
            assert idle.state is ProjectState.READY
            second = await caller.submit(job(configured, 2))
            await await_job_state(caller, second, JobState.RUNNING)
            clock[0] = 800.0
            await worker.enforce_safeguards()
            stopped = await caller.get_project(project)
            assert stopped.state is ProjectState.CANCELLED
            assert stopped.execution_seconds == 600
            assert stopped.stop_reason == "budget_exhausted"
            assert engine.count("stop_container") == 1
            assert (await caller.get(second)).state is JobState.CANCELLED
            await assert_removed_with_evidence(worker, project, engine)
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_real_heartbeat_loss_stops_project_without_host_polling(tmp_path, spec, endpoint):
    """The real application heartbeat renews the lease; the service watchdog owns expiry."""

    async def scenario():
        engine = Engine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
            host_disconnect_timeout_seconds=2,
        )
        await worker.start()
        service = WorkerService(worker, safeguard_interval_seconds=0.05)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            handle = await caller.submit(job(spec, 1))
            await await_job_state(caller, handle, JobState.RUNNING)
            # Exceed the worker deadline while real heartbeat acknowledgements
            # arrive. No get/status calls renew the lease in this interval.
            await asyncio.sleep(2.5)
            assert engine.count("stop_container") == 0
            assert host.is_connected("worker") and not outbound.done()
            await host.close()
            disconnected_at = time.monotonic()

            async def stopped_by_watchdog():
                while engine.count("stop_container") == 0:
                    assert not outbound.done()
                    await asyncio.sleep(0.05)

            await asyncio.wait_for(stopped_by_watchdog(), 5)
            # Stop intent must come from the independent service timer. Only
            # inspect the worker after the engine observed the stop request.
            assert time.monotonic() - disconnected_at >= 1
            snapshot = await worker.get_project(project)
            assert snapshot.state is ProjectState.CANCELLED
            assert snapshot.stop_reason == "host_contact_expired"
            assert (await worker.get(handle)).state is JobState.CANCELLED
            observed = engine.inspect_container("container-1")
            assert observed is None or not observed.running
            assert engine.count("stop_container") == 1
        finally:
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("stop_failure", ["blocked", "unavailable"])
def test_real_pongs_preserve_healthy_project_during_another_project_stop(
    tmp_path, spec, endpoint, stop_failure
):
    """Actual worker locking and failing stops cannot starve durable host contact."""

    class StopEngine(Engine):
        def __init__(self):
            super().__init__()
            self.stopping_container = None
            self.stop_started = threading.Event()
            self.release_stop = threading.Event()
            self.stop_attempts = 0

        def stop_container(self, identity, timeout_seconds=10):
            if identity == self.stopping_container and not self.release_stop.is_set():
                self.stop_attempts += 1
                self.stop_started.set()
                if stop_failure == "unavailable":
                    raise ProviderError("docker_outcome_unknown", "Container stop is unavailable")
                if not self.release_stop.wait(10):
                    raise AssertionError("Test did not release the blocked container stop")
            return super().stop_container(identity, timeout_seconds)

    async def scenario():
        clock = [100.0]
        engine = StopEngine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
            max_active_projects=2,
            host_disconnect_timeout_seconds=5,
            clock=lambda: clock[0],
        )
        await worker.start()
        service = WorkerService(worker, safeguard_interval_seconds=0.03)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(
                connection(spec, endpoint, host, service.dispatch, contact_clock=worker.clock), stop
            )
        )
        pending_cancel = None

        def stored_contact():
            # Read without refreshing the worker's clock or bypassing the real
            # channel's contact handler. This also works while _lock is held.
            with sqlite3.connect(worker.accounting.path) as db:
                return db.execute("SELECT last_contact,expired FROM clock WHERE id=1").fetchone()

        async def await_contact(timestamp):
            while True:
                assert not outbound.done()
                observed, expired = await asyncio.to_thread(stored_contact)
                assert not expired
                if observed >= timestamp:
                    return
                await asyncio.sleep(0.01)

        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            problem = await caller.prepare_project(spec)
            engine.stopping_container = (await caller.get_project(problem)).container_id
            healthy_spec = replace(spec, key=replace(spec.key, project_id="healthy-project"))
            healthy = await caller.prepare_project(healthy_spec)
            handle = await caller.submit(job(healthy_spec, 1))
            await await_job_state(caller, handle, JobState.RUNNING)
            pending_cancel = asyncio.create_task(caller.cancel_project(problem))
            assert await asyncio.to_thread(engine.stop_started.wait, 3)
            if stop_failure == "blocked":
                assert worker._lock.locked()
            # Continuous actual pongs cross more than one worker deadline while
            # the other Project holds the lifecycle lock or repeatedly fails stop.
            for timestamp in (102.0, 104.0, 106.0, 108.0, 110.0):
                clock[0] = timestamp
                await asyncio.wait_for(await_contact(timestamp), 2)
                assert host.is_connected("worker")
                entry = await asyncio.to_thread(worker.projects.load, healthy)
                assert entry.stop_kind is None
            if stop_failure == "unavailable":
                assert engine.stop_attempts >= 3
            engine.release_stop.set()
            await asyncio.wait_for(asyncio.gather(pending_cancel, return_exceptions=True), 3)
            await worker.enforce_safeguards()
            assert (await caller.get_project(healthy)).state is ProjectState.RUNNING
            assert (await caller.get(handle)).state is JobState.RUNNING
            assert (await caller.get_project(problem)).state is ProjectState.CANCELLED
            assert not outbound.done() and host.is_connected("worker")
            engine.finish("exec-1")
            await await_job_state(caller, handle, JobState.SUCCEEDED)
            assert (await caller.close_project(healthy)).state is ProjectState.CLOSED
        finally:
            engine.release_stop.set()
            if pending_cancel is not None:
                await asyncio.wait_for(asyncio.gather(pending_cancel, return_exceptions=True), 3)
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())


def test_pulling_is_observable_over_channel_before_container_creation(tmp_path, spec, endpoint):
    """A blocked image transfer leaves status and real heartbeat traffic available."""

    class PullEngine(Engine):
        def __init__(self):
            super().__init__()
            self.pull_started = threading.Event()
            self.release_pull = threading.Event()
            self.pulled = False

        def check_ready(self, profile):
            if not self.pulled:
                raise CapabilityError("container_image_missing", "Pinned image is not cached")

        def pull_image(self, profile):
            self.calls.append("pull_image")
            self.pull_started.set()
            if not self.release_pull.wait(10):
                raise AssertionError("Test did not release image pull")
            self.pulled = True

    async def scenario():
        engine = PullEngine()
        worker = ExecutionWorker(
            scope=spec.key.scope,
            target_id=spec.key.target_id,
            state_dir=tmp_path / "worker-state",
            runtime=engine,
            launch_policy=LaunchPolicy(
                allowed_images=("registry.invalid/cv",),
                allowed_mount_roots=(tmp_path,),
                docker_socket=tmp_path / "docker.sock",
            ),
        )
        await worker.start()
        service = WorkerService(worker, safeguard_interval_seconds=0.05)
        host = listener(spec, endpoint)
        await host.start()
        stop = asyncio.Event()
        outbound = asyncio.create_task(
            service.run(connection(spec, endpoint, host, service.dispatch), stop)
        )
        try:
            await host.wait_for_worker("worker", timeout_seconds=3)
            caller = controller(tmp_path, spec, host)
            project = await caller.prepare_project(spec)
            assert await asyncio.to_thread(engine.pull_started.wait, 3)
            pulling = await caller.get_project(project)
            assert pulling.state is ProjectState.PULLING
            assert pulling.container_id is None and engine.count("create_container") == 0
            # More than one heartbeat is exchanged while the engine is blocked.
            await asyncio.sleep(0.3)
            assert host.is_connected("worker") and not outbound.done()
            assert (await caller.get_project(project)).state is ProjectState.PULLING
            engine.release_pull.set()

            async def ready():
                while True:
                    snapshot = await caller.get_project(project)
                    if snapshot.state is ProjectState.READY:
                        return snapshot
                    assert snapshot.state in (ProjectState.PULLING, ProjectState.STARTING)
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(ready(), 5)
            assert engine.count("pull_image") == engine.count("create_container") == 1
            assert (await caller.close_project(project)).state is ProjectState.CLOSED
        finally:
            engine.release_pull.set()
            await stop_connection(stop, outbound)
            await host.close()
            await service.close()
            await worker.shutdown()

    asyncio.run(scenario())
