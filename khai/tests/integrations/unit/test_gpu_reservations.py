# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise OpenShell GPU ownership against real worker journals and controlled sandbox effects."""

import asyncio
import sqlite3
import threading
from dataclasses import replace

import pytest

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobState,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute.workers.gpu_reservations import select_gpu_uuids, validate_gpu_inventory
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.tests.integrations.unit.test_execution_worker import (
    Clock,
    FakeRuntime,
    StreamRuntime,
    count,
    job,
    terminal,
    wait_for,
    worker,
)

DEVICES = {str(i): f"GPU-12345678-1111-2222-3333-{i:012d}" for i in range(3)}
TARGET_IMAGES = ("gpu@sha256:" + "a" * 64,)


class GpuRuntime(StreamRuntime):
    gpu_devices = DEVICES


class TargetRuntime(StreamRuntime):
    target_worker = True

    def __init__(self, devices=None):
        super().__init__()
        self.gpu_devices = devices or {}
        self.publishing = threading.Event()
        self.release = threading.Event()

    def begin_close(self, identity):
        assert identity in self.containers
        self.calls.append(("begin_close", identity))

    def finish_project(self, identity):
        assert identity not in self.containers
        self.calls.append(("finish_project", identity))
        self.publishing.set()
        assert self.release.wait(5)

    def discard_project(self, identity):
        self.calls.append(("discard_project", identity))


class MixedRuntime(TargetRuntime):
    target_worker = False
    target_images = TARGET_IMAGES

    def __init__(self, devices=None):
        super().__init__()
        self.gpu_devices = devices


class TestPolicy(LaunchPolicy):
    """Admit controlled profiles so reservation checks run independently of the real GPU policy."""

    __test__ = False

    def validate(self, container):
        assert container.image.startswith("gpu@")


class MixedPolicy(TestPolicy):
    target_images = TARGET_IMAGES


def project(plan, name="train", devices=("0",), *, script=False):
    return ProjectSpec(
        key=ProjectKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target", plan_id=plan, project_id=name,
        ),
        container=ContainerSpec(
            image="gpu@sha256:" + ("a" if name == "train" else "b") * 64,
            argv=("idle",), resources=ResourceRequirements(gpu_devices=devices),
            docker_options={"isolated_script": True} if script else {},
        ),
        execution_budget_seconds=600,
        execution_budget_group=None if script else "group",
    )


def executor(tmp_path, runtime, **kwargs):
    policy_class = MixedPolicy if isinstance(runtime, MixedRuntime) else TestPolicy
    policy = policy_class(allowed_mount_roots=(), docker_socket=tmp_path / "docker.sock")
    return worker(tmp_path, project("plan"), runtime, launch_policy=policy, **kwargs)


def target(plan, devices=()):
    spec = project(plan, devices=devices, script=True)
    return replace(
        spec, execution_budget_seconds=2400,
        container=replace(
            spec.container, docker_options={"isolated_script": True, "openshell_target": "a" * 64},
        ),
    )


def test_targets_require_opt_in_from_both_runtime_and_policy(tmp_path):
    policy = TestPolicy(allowed_mount_roots=(), docker_socket=tmp_path / "docker.sock")
    with pytest.raises(ValidationError) as error:
        worker(tmp_path, project("plan"), MixedRuntime(), launch_policy=policy)
    assert error.value.code == "invalid_target_profile"

    async def scenario():
        for runtime in (StreamRuntime(), GpuRuntime()):
            service = executor(tmp_path, runtime)
            await service.start()
            try:
                with pytest.raises(ValidationError):
                    await service.prepare_project(target("disabled"))
                assert count(runtime, "create_container") == 0
            finally:
                await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("devices", [None, DEVICES])
def test_mixed_worker_routes_by_immutable_project_profile(tmp_path, devices):
    runtime = MixedRuntime(devices)
    runtime.release.set()

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            command = target("command", ("1",) if devices else ())
            ordinary = project("script", script=True) if devices else replace(
                project("session", devices=()), execution_budget_seconds=None, execution_budget_group=None,
            )
            assert ordinary.container.image == command.container.image
            for index, (spec, other) in enumerate(((ordinary, command), (command, ordinary)), start=1):
                owner = await service.prepare_project(spec)
                wrong = replace(spec.container, docker_options=other.container.docker_options)
                with pytest.raises(ConflictError) as error:
                    await service.submit(replace(job(spec, name=f"wrong-{index}"), container=wrong))
                assert error.value.code == "project_profile_mismatch"
                handle = await service.submit(job(spec, name=f"job-{index}"))
                await wait_for(lambda: f"exec-{index}" in runtime.outputs)
                runtime.finish(f"exec-{index}")
                assert (await terminal(service, handle)).state is JobState.SUCCEEDED
                assert (await service.close_project(owner)).state is ProjectState.CLOSED
                assert count(runtime, "begin_close") == count(runtime, "finish_project") == index - 1
            assert count(runtime, "discard_project") == 0
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("named", [False, True])
def test_mixed_cpu_recovery_requires_timing_evidence_only_for_targets(tmp_path, named):
    runtime = MixedRuntime()
    spec = target("command") if named else replace(
        project("session", devices=()), execution_budget_seconds=None, execution_budget_group=None,
    )

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            owner = await service.prepare_project(spec)
            handle = await service.submit(job(spec))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            runtime.finish("exec-1")
            assert (await terminal(service, handle)).state is JobState.SUCCEEDED
        finally:
            await service.shutdown()
        with sqlite3.connect(tmp_path / "worker" / "accounting.sqlite") as db:
            assert db.execute("DELETE FROM intervals").rowcount == int(named)
        recovered = executor(tmp_path, runtime)
        try:
            if named:
                with pytest.raises(ProviderError) as error:
                    await recovered.start()
                assert error.value.code == "worker_accounting_missing"
                assert recovered.projects.load(owner).snapshot.stop_reason == "accounting_unavailable"
            else:
                await recovered.start()
                assert (await recovered.get_project(owner)).stop_reason == "worker_restarted"
            assert not runtime.containers and count(runtime, "finish_project") == 0
        finally:
            await recovered.shutdown()

    asyncio.run(scenario())


def test_mixed_gpu_worker_shares_one_reservation_across_all_workloads(tmp_path):
    runtime = MixedRuntime(DEVICES)

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            command = target("command", ("2",))
            ordinary = replace(command.container, docker_options={"isolated_script": True})
            for denied in (
                replace(command, container=replace(command.container, image="gpu@sha256:" + "b" * 64)),
                replace(command, container=ordinary),
                replace(command, execution_budget_seconds=2701),
                replace(command, execution_budget_group="group"),
                target("multi", ("0", "1")),
            ):
                with pytest.raises(ValidationError):
                    await service.prepare_project(denied)
                assert await service.lookup_project(denied.key) is None
            training = await service.prepare_project(project("training"))
            script = await service.prepare_project(project("script", devices=("1",), script=True))
            owner = await service.prepare_project(command)
            for denied in (
                target("probe", ("0",)), target("other", ("1",)), target("busy", ("2",)),
                project("train", devices=("2",)), project("other", devices=("2",), script=True),
            ):
                with pytest.raises(ConflictError) as error:
                    await service.prepare_project(denied)
                assert error.value.code == "gpu_busy"
            assert count(runtime, "create_container") == 3
            for handle in (training, script, owner):
                await service.close_project(handle)
            await service.prepare_project(project("combined", devices=("0", "1", "2")))
        finally:
            await service.shutdown()

    asyncio.run(scenario())


def test_target_admits_cpu_and_exclusive_gpu_only_within_capacity_and_budget(tmp_path):
    runtime = TargetRuntime(DEVICES)

    async def scenario():
        service = executor(tmp_path, runtime, max_active_projects=2)
        await service.start()
        try:
            for denied in (
                project("managed"), project("script", script=True), target("multi", ("0", "1")),
                target("unknown", ("3",)), replace(target("group"), execution_budget_group="group"),
                replace(target("unbounded"), execution_budget_seconds=None),
                replace(target("excessive"), execution_budget_seconds=2701),
            ):
                with pytest.raises(ValidationError):
                    await service.prepare_project(denied)
                assert await service.lookup_project(denied.key) is None
            gpu = await service.prepare_project(target("gpu", ("1",)))
            with pytest.raises(ConflictError) as error:
                await service.prepare_project(target("busy", ("1",)))
            assert error.value.code == "gpu_busy"
            cpu = await service.prepare_project(target("cpu"))
            with pytest.raises(ConflictError) as error:
                await service.prepare_project(target("full"))
            assert error.value.code == "worker_project_capacity"
            for owner in (cpu, gpu):
                await service.close_project(owner)
            assert count(runtime, "begin_close") == 0
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("runtime_type", [TargetRuntime, MixedRuntime])
def test_cpu_target_accepts_one_job_and_publishes_after_removal_outside_lock(tmp_path, runtime_type):
    runtime = runtime_type()

    async def scenario():
        service = executor(tmp_path, runtime, max_active_projects=1)
        await service.start()
        try:
            with pytest.raises(ValidationError):
                await service.prepare_project(target("gpu", ("0",)))
            spec = target("cpu")
            owner = await service.prepare_project(spec)
            handle = await service.submit(job(spec))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            with pytest.raises(ConflictError):
                await service.close_project(owner)
            runtime.finish("exec-1")
            assert (await terminal(service, handle)).state is JobState.SUCCEEDED
            assert await service.submit(job(spec)) == handle
            with pytest.raises(ConflictError) as error:
                await service.submit(job(spec, name="second"))
            assert error.value.code == "target_project_used" and not error.value.info.retryable
            closing = asyncio.create_task(service.close_project(owner))
            try:
                assert await asyncio.to_thread(runtime.publishing.wait, 2)
                assert count(runtime, "remove_container") == 1 and not closing.done()
                # Staging a result for the previous invocation cannot stall the watchdog.
                await asyncio.wait_for(service.enforce_safeguards(), 1)
            finally:
                runtime.release.set()
            assert (await closing).state is ProjectState.CLOSED
            assert (await service.close_project(owner)).state is ProjectState.CLOSED
            assert count(runtime, "finish_project") == count(runtime, "start_exec") == 1
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("runtime_type", [TargetRuntime, MixedRuntime])
@pytest.mark.parametrize("mode", ["cancel", "timeout", "restart", "failed", "pending", "unconfirmed"])
def test_target_never_publishes_from_failed_or_interrupted_operations(tmp_path, mode, runtime_type):
    runtime, clock = runtime_type(), Clock()
    runtime.release.set()

    async def scenario():
        service = executor(tmp_path, runtime, clock=clock)
        await service.start()
        try:
            spec = replace(target("cpu"), execution_budget_seconds=2)
            owner = await service.prepare_project(spec)
            handle = await service.submit(job(spec))
            await wait_for(lambda: "exec-1" in runtime.outputs)
            if mode == "timeout":
                clock.value += 3
                await service.enforce_safeguards()
                assert (await service.get_project(owner)).stop_reason == "budget_exhausted"
            else:
                runtime.finish("exec-1", exit_code=int(mode == "failed"))
                await terminal(service, handle)
                if mode == "cancel":
                    await service.cancel_project(owner)
                elif mode == "restart":
                    await service.shutdown()
                    service = executor(tmp_path, runtime, clock=clock)
                    await service.start()
                elif mode == "pending":
                    runtime.pending_removal = True
                    with pytest.raises(ProviderError):
                        await service.close_project(owner)
                    runtime.pending_removal = False
                elif mode == "unconfirmed":
                    runtime.stop_confirms = False
                    assert (await service.close_project(owner)).state is ProjectState.STOP_REQUESTED
                    runtime.stop_confirms = True
            assert (await service.close_project(owner)).state.terminal
            assert not runtime.containers and count(runtime, "finish_project") == 0
            assert count(runtime, "discard_project") == int(mode in ("pending", "unconfirmed"))
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("devices", [
    {}, {"00": DEVICES["0"]}, {"all": DEVICES["0"]}, {"0": "GPU-1234"},
    {"0": DEVICES["0"], "1": DEVICES["0"]},
    {"0": DEVICES["0"].replace("1234", "abcd"), "1": DEVICES["0"].replace("1234", "ABCD")},
])
def test_gpu_inventory_rejects_aliases_and_partial_ids(devices):
    with pytest.raises(ValidationError):
        validate_gpu_inventory(devices)


@pytest.mark.parametrize("devices", [(), ("all",), ("01",), ("3",), ("1", "1"), (DEVICES["0"],)])
def test_only_exact_configured_indices_can_be_reserved(devices):
    with pytest.raises(ValidationError):
        select_gpu_uuids(DEVICES, devices)
    assert select_gpu_uuids(DEVICES, ("2", "0")) == (DEVICES["2"], DEVICES["0"])


def test_gpu_worker_rejects_unbounded_or_wrong_budget_before_reserving(tmp_path):
    runtime = GpuRuntime()

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            for denied in (
                replace(project("one"), execution_budget_group=None),
                replace(project("two", script=True), execution_budget_seconds=None),
                replace(project("three", script=True), execution_budget_seconds=606),
                replace(project("four", script=True), execution_budget_group="group"),
            ):
                with pytest.raises(ValidationError) as error:
                    await service.prepare_project(denied)
                assert error.value.code == "invalid_project_budget"
                assert await service.lookup_project(denied.key) is None
            assert count(runtime, "create_container") == 0
        finally:
            await service.shutdown()

    asyncio.run(scenario())


def test_competing_multi_gpu_requests_reserve_atomically_before_create(tmp_path):
    runtime = GpuRuntime()

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            first = project("first", devices=("0", "1"))
            other = project("other", devices=("1", "2"))
            results = await asyncio.gather(
                service.prepare_project(first), service.prepare_project(other), return_exceptions=True
            )
            winner, loser = (other, first) if isinstance(results[0], ConflictError) else (first, other)
            assert project_handle(winner) in results
            assert [error.code for error in results if isinstance(error, ConflictError)] == ["gpu_busy"]
            assert await service.lookup_project(loser.key) is None
            assert await service.prepare_project(winner) == project_handle(winner)
            assert count(runtime, "create_container") == 1
            unused = ("0",) if winner == other else ("2",)
            extra = await service.prepare_project(project("independent", devices=unused))
            assert count(runtime, "create_container") == 2
            await service.close_project(extra)
            await service.close_project(project_handle(winner))
            await service.prepare_project(loser)
        finally:
            await service.shutdown()

    asyncio.run(scenario())


def test_same_plan_images_share_one_allocation_until_last_removal(tmp_path):
    runtime = GpuRuntime()

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            first = project("plan", devices=("0", "1"))
            second = project("plan", "export", ("0", "1"))
            a = await service.prepare_project(first)
            for denied in (
                project("plan", "script", script=True), project("plan", "partial"),
                project("plan", "different", ("2",)),
                project("plan", "reordered", ("1", "0")), replace(second, execution_budget_group="other"),
            ):
                with pytest.raises(ConflictError) as error:
                    await service.prepare_project(denied)
                assert error.value.code == "gpu_busy"
            b = await service.prepare_project(second)
            await service.close_project(a)
            with pytest.raises(ConflictError):
                await service.prepare_project(project("other"))
            await service.close_project(b)
            await service.prepare_project(project("other", script=True))
            with pytest.raises(ConflictError):
                await service.prepare_project(project("other", "script", script=True))
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("runtime_type", [GpuRuntime, MixedRuntime])
def test_managed_project_retains_devices_and_accepts_more_jobs_after_idle_and_restart(tmp_path, runtime_type):
    runtime, clock = runtime_type(), Clock()
    runtime.gpu_devices = DEVICES

    async def scenario():
        plan = project("plan")
        for index in (1, 2):
            service = executor(tmp_path, runtime, clock=clock)
            await service.start()
            try:
                owner = await service.prepare_project(plan)
                handle = await service.submit(job(plan, name=f"job-{index}"))
                await wait_for(lambda: f"exec-{index}" in runtime.outputs)
                runtime.finish(f"exec-{index}")
                assert (await terminal(service, handle)).state is JobState.SUCCEEDED
                await wait_for(lambda: not service._tasks)
                clock.value += 125
                await service.enforce_safeguards()
                assert (await service.get_project(owner)).state is ProjectState.READY
                with pytest.raises(ConflictError):
                    await service.prepare_project(project("other"))
            finally:
                await service.shutdown()
        assert count(runtime, "create_container") == 1 and count(runtime, "start_exec") == 2

    asyncio.run(scenario())


def test_shared_gpu_admits_only_one_job_even_during_admission_or_uncertainty(tmp_path):
    runtime = GpuRuntime()

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            a, b = project("plan"), project("plan", "export")
            separate = project("other", devices=("1",))
            for spec in (a, b, separate):
                await service.prepare_project(spec)
            jobs = job(a, name="train"), job(b, name="export")
            results = await asyncio.gather(*(service.submit(op) for op in jobs), return_exceptions=True)
            active, refused = (1, 0) if isinstance(results[0], ConflictError) else (0, 1)
            assert results[refused].code == "gpu_busy" and results[refused].info.retryable
            await wait_for(lambda: "exec-1" in runtime.outputs)
            other = await service.submit(job(separate))
            await wait_for(lambda: "exec-2" in runtime.outputs)
            runtime.finish("exec-2")
            assert (await terminal(service, other)).state is JobState.SUCCEEDED
            retry = jobs[refused]
            runtime.fail_inspect_exec = True
            assert (await service.get(results[active])).state is JobState.UNKNOWN
            with pytest.raises(ConflictError) as error:
                await service.submit(retry)
            assert error.value.code == "gpu_busy" and count(runtime, "start_exec") == 2
            runtime.fail_inspect_exec = False
            runtime.finish("exec-1")
            assert (await terminal(service, results[active])).state is JobState.SUCCEEDED
            next_job = await service.submit(retry)
            await wait_for(lambda: "exec-3" in runtime.outputs)
            runtime.finish("exec-3")
            assert (await terminal(service, next_job)).state is JobState.SUCCEEDED
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("runtime_type,field", [
    (runtime, field) for runtime in (GpuRuntime, TargetRuntime, MixedRuntime)
    for field in ("pre_transfers", "post_transfers", "credentials")
] + [(TargetRuntime, "input_artifacts"), (MixedRuntime, "input_artifacts")])
def test_workers_deny_external_channels_even_if_misconfigured(tmp_path, runtime_type, field):
    runtime = runtime_type()

    async def scenario():
        service = executor(tmp_path, runtime, transfers=object(), credentials=object())
        await service.start()
        try:
            plan = project("plan") if runtime_type is GpuRuntime else target("plan")
            await service.prepare_project(plan)
            operation = job(plan)
            if field == "credentials":
                operation = replace(operation, container=replace(operation.container, credentials=("TOKEN",)))
                code = "credentials_unsupported"
            elif field == "input_artifacts":
                ref = ArtifactRef(
                    artifact_id="input", storage_binding="store", uri="s3://bucket/object",
                    sha256="a" * 64, size_bytes=0, kind="file", producer="other",
                )
                operation = replace(operation, input_artifacts=(ref,))
                code = "transfers_unsupported"
            else:
                transfer = ObjectTransfer(direction=TransferDirection.DOWNLOAD, url="s3://bucket/object")
                operation = replace(operation, **{field: (transfer,)})
                code = "transfers_unsupported"
            for _ in range(2):
                with pytest.raises(CapabilityError) as error:
                    await service.submit(operation)
                assert error.value.code == code
            assert count(runtime, "create_exec") == 0
        finally:
            await service.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("mixed", [False, True])
def test_disposable_gpu_script_expires_but_reservation_waits_for_removal(tmp_path, mixed):
    runtime, clock = MixedRuntime(DEVICES) if mixed else GpuRuntime(), Clock()

    async def scenario():
        service = executor(tmp_path, runtime, clock=clock)
        await service.start()
        try:
            initial = target("command", ("0",)) if mixed else project("script", script=True)
            owner = await service.prepare_project(initial)
            runtime.stop_confirms = False
            clock.value += 120
            assert (await service.get_project(owner)).state is ProjectState.STOP_REQUESTED
            with pytest.raises(ConflictError) as error:
                await service.prepare_project(project("other"))
            assert error.value.code == "gpu_busy"
        finally:
            await service.shutdown()
        service = executor(tmp_path, runtime, clock=clock)
        await service.start()
        try:
            with pytest.raises(ConflictError):
                await service.prepare_project(project("other"))
            runtime.stop_confirms = True
            runtime.pending_removal = True
            assert (await service.get_project(owner)).state is ProjectState.STOP_REQUESTED
            runtime.pending_removal = False
            assert (await service.get_project(owner)).state is ProjectState.CLOSED
            await service.prepare_project(project("other"))
        finally:
            await service.shutdown()

    asyncio.run(scenario())


def test_unknown_creation_holds_devices_during_recovery(tmp_path):
    runtime = GpuRuntime()
    runtime.fail_create_reply = True
    runtime.pending_removal = True

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            with pytest.raises(ProviderError):
                await service.prepare_project(project("uncertain"))
            with pytest.raises(ConflictError):
                await service.prepare_project(project("other"))
        finally:
            await service.shutdown()
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            owner = project_handle(project("uncertain"))
            assert (await service.get_project(owner)).state is ProjectState.STOP_REQUESTED
            with pytest.raises(ProviderError):
                await service.prepare_project(project("other"))
            assert count(runtime, "create_container") == 1
            runtime.pending_removal = False
            await service.prepare_project(project("other"))
            assert count(runtime, "remove_container") == 1
        finally:
            await service.shutdown()

    asyncio.run(scenario())


def test_legacy_docker_jobs_keep_legacy_device_selection(tmp_path):
    runtime = FakeRuntime()

    async def scenario():
        service = executor(tmp_path, runtime)
        await service.start()
        try:
            await service.prepare_project(project("one", devices=("all",)))
            await service.prepare_project(project("two"))
            assert count(runtime, "create_container") == 2
        finally:
            await service.shutdown()

    asyncio.run(scenario())
