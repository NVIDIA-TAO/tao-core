# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise GPU script Jobs through both real journals and WorkerService with a controlled engine."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from khai.core.contracts.jobs import BindMount
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.contracts.workers import WorkerAction
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute import script_jobs
from khai.integrations.compute.projects import ProjectJournal
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.service import WorkerService
from khai.tests.integrations.unit.test_execution_worker import FakeRuntime, wait_for


def envelope(**changes):
    return (json.dumps({
        "schema": "khai.gpu-result.v1", "stdout": "private report", "stderr": "warning",
        "exit_code": 0, "duration_ms": 1000, "stdout_bytes": 14, "stderr_bytes": 7,
        "truncated": False, "stopped": None, **changes,
    }) + "\n").encode()


@pytest.fixture
def site(tmp_path, monkeypatch):
    registration = WorkerRegistration(
        scope=AccessScope(user_id="user", workspace_id="workspace"), target_id="target",
        worker_id="gpu-worker", instance_id="worker-instance", machine_id="a" * 64,
        gpus=(GpuInfo(index=2, name="GPU 2"),),
    )
    monkeypatch.setattr(script_jobs, "machine_identity", lambda: registration.machine_id)
    monkeypatch.setattr(script_jobs, "os", SimpleNamespace(geteuid=lambda: 2000, getegid=lambda: 3000))
    monkeypatch.setattr(script_jobs, "_POLL", 0.01)
    for name in ("workspace", "commands", "inputs"):
        (tmp_path / name).mkdir()
    mounts = (
        BindMount(source=str(tmp_path / "workspace"), target="/sandbox", read_only=False),
        BindMount(source=str(tmp_path / "commands"), target="/khai-command"),
        BindMount(source=str(tmp_path / "inputs"), target="/inputs"),
    )
    events = []
    options = {
        "registration": registration, "image": "test.invalid/pytorch@sha256:" + "a" * 64,
        "gpu": 2, "mounts": mounts, "timeout_seconds": 10, "on_event": events.append,
        "argv": ("python3", "-I", "-B", "-c", "trusted_launcher", "{}"),
    }
    runtime = FakeRuntime()
    listener = Mock()
    listener.workers.return_value = (registration,)
    worker = ExecutionWorker(
        scope=registration.scope, target_id=registration.target_id, state_dir=tmp_path / "worker",
        runtime=runtime, launch_policy=LaunchPolicy(
            allowed_mount_roots=(tmp_path,), docker_socket=tmp_path / "docker.sock",
        ),
    )
    transport = SimpleNamespace(call=WorkerService(worker).dispatch)
    listener.transport.return_value = transport
    jobs = script_jobs.ScriptJobs(listener, tmp_path / "host")

    @asynccontextmanager
    async def run(**overrides):
        await worker.start()
        task = asyncio.create_task(jobs.run(**{**options, **overrides}))
        try:
            yield task
        finally:
            runtime.stop_confirms = True
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await worker.shutdown()

    return SimpleNamespace(
        run=run, options=options, events=events, runtime=runtime, worker=worker,
        listener=listener, transport=transport,
    )


@pytest.mark.parametrize("code,stopped", [(0, None), (7, None), (None, "timeout"), (None, "output_limit")])
def test_script_result_progress_and_verified_cleanup(site, caplog, code, stopped):
    caplog.set_level(logging.INFO, logger="khai.integrations")

    async def scenario():
        async with site.run() as task:
            await wait_for(lambda: "exec-1" in site.runtime.outputs)
            output = site.runtime.outputs["exec-1"]
            output.items.put(b'{"schema":"khai.gpu-progress.v1","output":"counted 2"}\n')
            await wait_for(lambda: any(e.get("output") == "counted 2" for e in site.events))
            site.runtime.finish("exec-1", text=envelope(exit_code=code, stopped=stopped))
            result = await task
            assert not site.runtime.containers
            return result

    result = asyncio.run(scenario())
    assert result["exit_code"] == code and result["stopped"] == stopped
    assert result["stdout"] == "private report" and result["stderr"] == "warning"
    assert "private report" not in caplog.text and "counted 2" not in caplog.text
    assert result["cleanup"] == "confirmed" and {e["job_id"] for e in site.events} == {result["job_id"]}
    spec = site.runtime.operations["exec-1"]
    assert spec.resources.gpu_devices == ("2",) and spec.resources.memory_bytes == 24 * 1024**3
    assert spec.docker_options["isolated_script"] and spec.docker_options["user"] == "2000:3000"
    assert spec.docker_options["network_mode"] == "none" and spec.docker_options["read_only"]
    assert not spec.credentials and spec.data_dir_mount is None
    assert spec.mounts == site.options["mounts"] and spec.argv == site.options["argv"]
    site.listener.transport.assert_called_once_with("gpu-worker", expected=site.options["registration"])


@pytest.mark.parametrize("changes", [
    {"gpu": True}, {"gpu": 1}, {"timeout_seconds": 601}, {"mounts": ()}, {"argv": ("bash", "-c", "true")},
])
def test_unapproved_request_cannot_reach_worker(site, changes):
    async def scenario():
        async with site.run(**changes) as task:
            with pytest.raises(ValidationError):
                await task

    asyncio.run(scenario())
    site.listener.transport.assert_not_called()


def test_target_worker_cannot_run_a_gpu_session_even_on_the_same_machine(site):
    registration = site.options["registration"]
    target = replace(
        registration, runtime="openshell-target",
        gpus=(replace(registration.gpus[0], uuid="GPU-11111111-2222-3333-4444-555555555555"),),
    )
    site.listener.workers.return_value = (target,)

    async def scenario():
        async with site.run(registration=target) as task:
            with pytest.raises(ValidationError) as refused:
                await task
        assert refused.value.code == "invalid_gpu_profile"

    asyncio.run(scenario())
    site.listener.transport.assert_not_called()


@pytest.mark.parametrize("changed", ["different_host", "different_process"])
def test_worker_must_still_be_the_approved_local_instance(site, monkeypatch, changed):
    if changed == "different_host":
        monkeypatch.setattr(script_jobs, "machine_identity", lambda: "b" * 64)
    else:
        site.listener.workers.return_value = (replace(site.options["registration"], instance_id="new"),)

    async def scenario():
        async with site.run() as task:
            with pytest.raises(ProviderError, match="unavailable"):
                await task

    asyncio.run(scenario())
    site.listener.transport.assert_not_called()


def test_missing_image_does_not_pull_or_leave_project(site):
    site.runtime.check_ready = Mock(side_effect=CapabilityError("script_image_missing", "secret detail"))

    async def scenario():
        async with site.run() as task:
            with pytest.raises(ProviderError, match="not cached") as error:
                await task
            assert "secret detail" not in str(error.value)
            assert not site.runtime.containers
            assert all(action not in ("pull_image", "create_container") for action, _ in site.runtime.calls)

    asyncio.run(scenario())


def test_lost_submit_reply_does_not_resubmit_or_leave_a_container(site):
    dispatch = site.transport.call
    calls = []

    async def lose_reply(request):
        reply = await dispatch(request)
        calls.append(request.action)
        if request.action == WorkerAction.SUBMIT:
            raise ProviderError("lost_reply", "secret")
        return reply

    site.transport.call = lose_reply

    async def scenario():
        async with site.run() as task:
            with pytest.raises(ProviderError) as error:
                await task
            assert "secret" not in str(error.value)
            assert not site.runtime.containers
            assert calls.count(WorkerAction.SUBMIT) == 1 and WorkerAction.CANCEL_PROJECT in calls

    asyncio.run(scenario())


def test_connection_loss_persists_stop_intent_and_blocks_replay(site, tmp_path):
    dispatch = site.transport.call
    disconnected = False
    project = None

    async def disconnect(request):
        nonlocal disconnected, project
        if disconnected:
            raise ProviderError("worker_connection_unavailable", "disconnected")
        reply = await dispatch(request)
        if request.action == WorkerAction.PREPARE_PROJECT:
            project = reply.project_handle
        if request.action == WorkerAction.SUBMIT:
            disconnected = True
        return reply

    site.transport.call = disconnect

    async def scenario():
        async with site.run() as task:
            try:
                with pytest.raises(ProviderError) as error:
                    await task
                assert error.value.code == "cleanup_uncertain"
                entry = ProjectJournal(tmp_path / "host" / "projects.sqlite").load(project)
                assert entry.stop_kind == "cancel" and not entry.snapshot.state.terminal
            finally:
                await site.worker.cancel_project(project)

    asyncio.run(scenario())


def test_host_watchdog_cancels_when_supervisor_stalls(site, monkeypatch):
    monkeypatch.setattr(script_jobs, "_RESULT_GRACE", 0)

    async def scenario():
        async with site.run(timeout_seconds=1) as task:
            result = await task
            assert result["stopped"] == "timeout" and result["exit_code"] is None
            assert result["cleanup"] == "confirmed" and not site.runtime.containers

    asyncio.run(scenario())


@pytest.mark.parametrize("confirm", [True, False])
def test_cancellation_requires_confirmation_even_when_interrupted_twice(site, monkeypatch, confirm):
    monkeypatch.setattr(script_jobs, "_CLEANUP_SECONDS", 0.5)
    site.runtime.stop_confirms = False

    async def scenario():
        async with site.run() as task:
            await wait_for(lambda: "exec-1" in site.runtime.outputs)
            task.cancel()
            await wait_for(lambda: any(name == "stop_container" for name, _ in site.runtime.calls))
            task.cancel()
            assert not task.done()
            site.runtime.stop_confirms = confirm
            if confirm:
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not site.runtime.containers
            else:
                with pytest.raises(ProviderError) as error:
                    await task
                assert error.value.code == "cleanup_uncertain"
                assert site.runtime.containers

    asyncio.run(scenario())


@pytest.mark.parametrize("text", [
    b"secret\n", envelope(schema="v2"), envelope(exit_code=False), envelope(exit_code=None),
    envelope(stdout="x" * 8500), envelope(unknown="secret"), envelope(truncated="false"),
])
def test_unframed_or_corrupt_output_cannot_be_reported_as_a_result(site, text):
    async def scenario():
        async with site.run() as task:
            await wait_for(lambda: "exec-1" in site.runtime.outputs)
            site.runtime.finish("exec-1", text=text)
            with pytest.raises(ProviderError) as error:
                await task
            assert "secret" not in str(error.value) and "secret" not in str(site.events)
            assert not site.runtime.containers

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["refused", "accepted", "disconnected"])
def test_busy_reply_requires_confirmation_before_reporting_a_clean_refusal(site, outcome):
    dispatch = site.transport.call
    calls = []

    async def busy(request):
        calls.append(request.action)
        if request.action == WorkerAction.PREPARE_PROJECT:
            if outcome == "accepted":
                await dispatch(request)
            raise ConflictError("gpu_busy", "Busy")
        if outcome == "disconnected" and WorkerAction.PREPARE_PROJECT in calls:
            raise ProviderError("disconnected", "Lost worker")
        return await dispatch(request)

    site.transport.call = busy

    async def scenario():
        async with site.run() as task:
            expected = {
                "refused": (ConflictError, "gpu_busy"),
                "accepted": (ProviderError, "gpu_execution_failed"),
                "disconnected": (ProviderError, "cleanup_uncertain"),
            }
            error_type, code = expected[outcome]
            with pytest.raises(error_type) as error:
                await task
            assert error.value.code == code
            assert WorkerAction.SUBMIT not in calls and calls.count(WorkerAction.PREPARE_PROJECT) == 1
            assert not site.runtime.containers

    asyncio.run(scenario())
