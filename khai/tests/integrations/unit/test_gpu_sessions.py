# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU session grants and cleanup with local storage and a simulated worker connection."""

import asyncio
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.targets import gpu_uuid_resource_id
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.integrations.sandbox import gpu
from khai.integrations.storage.local_datasets import DirectoryRef, directory

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux script storage")
SCOPE = AccessScope(user_id="test", workspace_id="site")
WORKER = WorkerRegistration(
    worker_id="compute-1", target_id="local", instance_id="first", scope=SCOPE, machine_id="a" * 64,
    gpus=(GpuInfo(index=3, name="GPU", memory_mib=4096),),
)
IMAGE = "example/pytorch@sha256:" + "b" * 64
SCRIPT = "print('private code')"


def _probe(**overrides):
    info = {
        "schema": "khai.gpu-probe.v1", "gpu_name": "GPU", "memory_bytes": 4096 * 1024**2, "cuda": True,
        "packages": {"torch": "2.0", "transformers": "4.0", "Pillow": "10.0", "numpy": "2",
                     "safetensors": None, "sentencepiece": None},
        "model_inputs": [], "extra": "do not advertise",
    }
    return {"exit_code": 0, "cleanup": "confirmed", "stdout": json.dumps({**info, **overrides})}


def _ref(path):
    with directory(path) as fd:
        return DirectoryRef.of(path, fd)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "machine_identity", lambda: WORKER.machine_id)
    jobs = AsyncMock(return_value=_probe())
    monkeypatch.setattr(gpu.ScriptJobs, "run", jobs)
    listener = Mock()
    listener.workers.return_value = (WORKER,)
    listener.is_connected.return_value = True
    execution = gpu.GpuExecution(listener, SCOPE, tmp_path / "private", IMAGE)
    return execution, listener, jobs


def _prepare(execution, owner="alice", *, device=3, seconds=100, inputs=()):
    return execution.prepare(owner, WORKER.worker_id, device, seconds, inputs)


def _run(execution, *, owner="alice", artifacts=(), progress=None):
    return execution.run(owner, "python", SCRIPT, 90, artifacts, progress)


@pytest.fixture
def enrolled(tmp_path, monkeypatch):
    """Two workers both use their local device zero."""
    listener = Mock()
    listener.workers.return_value = tuple(
        replace(
            WORKER, worker_id=name, target_id=f"target-{name}", runtime="openshell-gpu",
            gpus=(GpuInfo(index=0, name="GPU", uuid=f"GPU-{digit * 8}-1111-2222-3333-444444444444"),),
        )
        for name, digit in (("first", "a"), ("second", "b"))
    )
    listener.is_connected.return_value = True
    jobs = AsyncMock(return_value=_probe())
    monkeypatch.setattr(gpu.ScriptJobs, "run", jobs)
    root = tmp_path / "private"
    execution = gpu.GpuExecution(
        listener, SCOPE, root, IMAGE, openshell=True, physical_reservations=True,
    )
    return execution, listener, jobs


def test_distinct_physical_gpus_with_same_index_accept_concurrent_probes_and_scripts(enrolled):
    execution, listener, jobs = enrolled
    commands, expected = set(), set()
    for worker in listener.workers():
        expected.add(".active-gpu-" + gpu_uuid_resource_id(worker.gpus[0].uuid))

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def launch(**kwargs):
            assert kwargs["gpu"] == 0
            commands.add(kwargs["registration"].worker_id)
            if len(commands) == 2:
                started.set()
            await release.wait()
            return _probe()

        jobs.side_effect = launch
        for probing in (True, False):
            commands.clear()
            started.clear()
            release.clear()
            group = asyncio.gather(*(
                execution.prepare(owner, name, 0, 100, ()) if probing else _run(execution, owner=owner)
                for owner, name in (("alice", "first"), ("bob", "second"))
            ))
            try:
                await asyncio.wait_for(started.wait(), 3)
                assert commands == {"first", "second"}
                assert {p.name for p in execution.root.glob(".active-gpu-*")} == expected
                with pytest.raises(ConflictError) as busy:
                    await execution.prepare("third", "first", 0, 100, ())
                assert busy.value.code == "gpu_busy" and not execution.active("third")
            finally:
                release.set()
                await group
            assert not list(execution.root.glob(".active-gpu-*"))
        assert jobs.await_count == 4
        await execution.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("legacy", [False, True])
def test_unresolved_gpu_reservations_survive_mode_switches(enrolled, legacy):
    execution, listener, jobs = enrolled
    if legacy:
        previous = "0"
    else:
        previous = gpu_uuid_resource_id(listener.workers()[0].gpus[0].uuid)
        execution = gpu.GpuExecution(listener, SCOPE, execution.root, IMAGE, openshell=True)
    marker = execution.root / f".active-gpu-{previous}"
    marker.touch(mode=0o600)
    with pytest.raises(ConflictError) as blocked:
        asyncio.run(execution.prepare("alice", "first", 0, 100, ()))
    assert blocked.value.code == "gpu_busy"
    assert marker.is_file() and not execution.active("alice")
    jobs.assert_not_awaited()


def test_uncertain_cleanup_retains_uuid_across_reindexing_without_blocking_other_worker(enrolled):
    execution, listener, jobs = enrolled

    async def scenario():
        await execution.prepare("alice", "first", 0, 100, ())
        jobs.return_value = {"exit_code": 0, "cleanup": "uncertain"}
        with pytest.raises(ProviderError) as error:
            await _run(execution)
        assert error.value.code == "cleanup_uncertain"
        assert not execution.describe("alice")["available"]
        with pytest.raises(ProviderError):
            await execution.close()
        first, second = listener.workers()
        marker = execution.root / (".active-gpu-" + gpu_uuid_resource_id(first.gpus[0].uuid))
        assert marker.exists()
        moved = replace(first.gpus[0], index=5, uuid=first.gpus[0].uuid.upper())
        listener.workers.return_value = (replace(first, worker_id="renamed", gpus=(moved,)), second)
        restarted = gpu.GpuExecution(
            listener, SCOPE, execution.root, IMAGE, openshell=True, physical_reservations=True,
        )
        quarantined = execution._storage.workspace("alice") / "unconfirmed"
        quarantined.write_text("retained")
        with pytest.raises(ConflictError) as blocked:
            await restarted.prepare("alice", "renamed", 5, 100, ())
        assert blocked.value.code == "gpu_busy" and jobs.await_count == 2
        assert quarantined.read_text() == "retained"
        jobs.return_value = _probe()
        await restarted.prepare("bob", "second", 0, 100, ())
        assert restarted.describe("bob")["available"] and marker.exists()
        await restarted.close()
        assert marker.exists()

    asyncio.run(scenario())


def test_lost_scratch_grant_cannot_be_reused_by_the_worker(worker, tmp_path):
    execution, _, jobs = worker
    approved = {"alice"}
    execution._inputs_active = approved.__contains__
    source = tmp_path / "source"
    source.mkdir()
    asyncio.run(_prepare(execution, inputs=(_ref(source),)))
    approved.clear()
    assert execution.describe("alice")["available"] is False
    with pytest.raises(CapabilityError):
        asyncio.run(_run(execution))
    jobs.assert_awaited_once()
    asyncio.run(execution.close())


def test_shutdown_cancels_running_script_while_detaching(worker, monkeypatch):
    execution, _, jobs = worker
    release = Mock(wraps=execution._storage.release)
    monkeypatch.setattr(execution._storage, "release", release)

    async def scenario():
        await _prepare(execution)
        started = asyncio.Event()

        async def busy(**kwargs):
            started.set()
            await asyncio.Event().wait()

        jobs.side_effect = busy
        task = asyncio.create_task(_run(execution))
        await started.wait()
        detach = asyncio.create_task(execution.release("alice"))
        await asyncio.sleep(0)
        await asyncio.wait_for(execution.close(), 2)
        await detach
        assert (await task)["stopped"] == "cancelled"
        release.assert_called_once_with("alice")

    asyncio.run(scenario())


def test_inventory_filters_by_scope_machine_connection_and_usable_identity(worker):
    execution, listener, jobs = worker
    listener.workers.return_value = (
        WORKER,
        replace(WORKER, worker_id="wrong-scope", scope=replace(SCOPE, user_id="other")),
        replace(WORKER, worker_id="remote", machine_id="b" * 64),
        replace(WORKER, worker_id="unknown", machine_id=None),
        replace(WORKER, worker_id="disconnected"),
        replace(WORKER, worker_id="../invalid"),
    )
    listener.is_connected.side_effect = lambda worker_id: worker_id != "disconnected"
    assert execution.inventory() == {"image": IMAGE, "workers": [
        {"worker": "compute-1", "devices": [{"index": 3, "name": "GPU", "memory_mib": 4096}]},
    ]}
    assert not execution.describe("alice")["available"]
    with pytest.raises(CapabilityError):
        asyncio.run(_run(execution))
    for registration in listener.workers()[1:]:
        with pytest.raises(CapabilityError):
            asyncio.run(execution.prepare("alice", registration.worker_id, 3, 10, ()))
    for invalid in ({"device": 0}, {"seconds": True}, {"seconds": 0}, {"seconds": 3601}):
        with pytest.raises((ValidationError, CapabilityError)):
            asyncio.run(_prepare(execution, **invalid))
    jobs.assert_not_awaited()


@pytest.mark.parametrize("probe", [
    _probe(cuda=False), _probe(schema="future"), _probe(model_inputs=[0]), _probe(gpu_name="invalid\n"),
    _probe(memory_bytes=True), _probe(packages={"torch": "1"}), {**_probe(), "truncated": True},
    {**_probe(), "stdout": "secret worker diagnostics"}, {**_probe(), "exit_code": 1},
    _probe(python_version="3.12\nsecret"), _probe(torch_cuda_version={"secret": "x"}),
])
def test_invalid_probes_leave_no_grant_scratch_or_command(worker, probe):
    execution, _, jobs = worker
    jobs.return_value = probe
    with pytest.raises(CapabilityError) as failure:
        asyncio.run(_prepare(execution))
    assert failure.value.code == "gpu_probe_failed" and "secret" not in str(failure.value)
    assert not execution.active("alice")
    assert not any((execution.root / "scratch").iterdir())
    assert not any((execution.root / "commands").iterdir())
    assert not list(execution.root.glob(".active-gpu-*"))


def test_probe_run_progress_publication_and_detach_share_only_the_authorized_mounts(worker, tmp_path):
    execution, _, jobs = worker
    inputs = tmp_path / "model snapshot"
    inputs.mkdir()
    jobs.return_value = _probe(model_inputs=[0])
    asyncio.run(_prepare(execution, inputs=(_ref(inputs),), seconds=60))
    probe = jobs.await_args.kwargs
    assert json.loads(probe["argv"][-1])["interpreter"] == "probe"
    ready = execution.describe("alice")
    assert ready["available"] and ready["seconds_remaining"] == 60 and ready["device"] == 3
    assert ready["model_inputs"] == [0] and ready["packages"]["torch"] == "2.0"
    assert "extra" not in ready and str(inputs) not in str(ready)
    with pytest.raises(ConflictError):
        asyncio.run(_prepare(execution))
    with pytest.raises(CapabilityError):
        asyncio.run(_run(execution, owner="bob"))

    progress = []
    event = {"state": "running", "job_id": "script-1", "output": "private output"}

    async def run(**job):
        assert job["registration"] == WORKER and job["gpu"] == 3 and job["image"] == IMAGE
        assert job["timeout_seconds"] == 60
        scratch, command, grant = job["mounts"]
        assert (scratch, grant) == (probe["mounts"][0], probe["mounts"][2])
        assert scratch.target == "/sandbox" and not scratch.read_only
        assert command.target == "/khai-command" and command.read_only
        assert grant.source == grant.target == str(inputs) and grant.read_only
        assert (Path(command.source) / "script").read_text() == SCRIPT and SCRIPT not in str(job["argv"])
        (Path(scratch.source) / "report").write_text("result")
        job["on_event"](event)
        assert execution.describe("alice")["job"] == {"state": "running", "job_id": "script-1"}
        return {"exit_code": 0, "cleanup": "confirmed"}

    jobs.side_effect = run
    result = asyncio.run(_run(execution, artifacts=("report",), progress=progress.append))
    assert progress == [event] and execution.describe("alice")["job"]["state"] == "succeeded"
    [record] = result["artifacts"]
    assert record["name"] == "report" and "path" not in record
    assert not any((execution.root / "commands").iterdir())
    asyncio.run(execution.release("alice"))
    assert not execution.active("alice") and not Path(probe["mounts"][0].source).exists()
    [saved] = asyncio.run(execution.artifacts("alice"))
    assert saved["id"] == record["id"] and Path(saved["path"]).read_text() == "result"
    assert asyncio.run(execution.artifacts("bob")) == []


def test_listing_artifacts_checks_each_file_with_one_catalog_scan(worker, monkeypatch):
    from khai.integrations.storage import script_artifacts

    execution, _, _ = worker
    storage = execution._storage
    report = storage.workspace("alice") / "report"
    for version in range(4):
        report.write_text(str(version))
        storage.publish("alice", ("report",))
    scan = Mock(wraps=script_artifacts._catalog)
    monkeypatch.setattr(script_artifacts, "_catalog", scan)
    files = asyncio.run(execution.artifacts("alice"))
    assert {Path(item["path"]).read_text() for item in files} == {"0", "1", "2", "3"}
    scan.assert_called_once()
    damaged = Path(files[-1]["path"])
    damaged.chmod(0o600)
    damaged.write_text("X")
    with pytest.raises(ProviderError, match="verification"):
        asyncio.run(execution.artifacts("alice"))


def test_grants_expire_and_only_successful_commands_can_publish(worker):
    execution, _, jobs = worker
    asyncio.run(_prepare(execution, seconds=1))
    scratch = Path(jobs.await_args.kwargs["mounts"][0].source)
    (scratch / "report").write_text("partial")
    jobs.return_value = {"exit_code": 1, "cleanup": "confirmed"}
    assert asyncio.run(_run(execution, artifacts=("report",)))["exit_code"] == 1
    assert jobs.await_args.kwargs["timeout_seconds"] == 1
    info = execution.describe("alice")
    assert not info["available"] and info["seconds_remaining"] == 0
    with pytest.raises(CapabilityError):
        asyncio.run(_run(execution))
    assert asyncio.run(execution.artifacts("alice")) == [] and jobs.await_count == 2
    asyncio.run(execution.close())


@pytest.mark.parametrize("change", ["worker-restarted", "disconnected", "input-replaced", "input-linked"])
def test_changed_registration_and_replaced_sources_stop_before_submission(worker, tmp_path, change):
    execution, listener, jobs = worker
    folder = tmp_path / "input"
    folder.mkdir()
    asyncio.run(_prepare(execution, inputs=(_ref(folder),)))
    if change == "worker-restarted":
        listener.workers.return_value = (replace(WORKER, instance_id="restarted"),)
    elif change == "disconnected":
        listener.is_connected.return_value = False
    else:
        original = folder.rename(tmp_path / "old")
        if change == "input-replaced":
            folder.mkdir()
        else:
            folder.symlink_to(original)
    with pytest.raises(KhaiError):
        asyncio.run(_run(execution))
    jobs.assert_awaited_once()
    assert not list(execution.root.glob(".active-gpu-*"))
    asyncio.run(execution.close())


def test_cancel_waits_for_the_job_to_stop_and_disables_the_grant(worker):
    execution, _, jobs = worker

    async def scenario():
        await _prepare(execution)
        started, stopping, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def run(**kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopping.set()
                await stopped.wait()

        jobs.side_effect = run
        command = asyncio.create_task(_run(execution))
        await started.wait()
        with pytest.raises(ConflictError):
            await _run(execution)
        with pytest.raises(ConflictError):
            await _prepare(execution, owner="bob")
        cancel = asyncio.create_task(execution.cancel("alice"))
        await stopping.wait()
        assert not cancel.done() and list(execution.root.glob(".active-gpu-*"))
        stopped.set()
        result = await command
        await cancel
        assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
        assert not execution.describe("alice")["available"] and not list(execution.root.glob(".active-gpu-*"))
        await execution.close()
        assert not execution.active("alice")

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("stage", ["reservation", "command"])
@pytest.mark.parametrize("cooperative", [True, False])
def test_cancellation_before_submission_reclaims_files_only_after_io_finishes(
    worker, monkeypatch, stage, cooperative,
):
    execution, _, jobs = worker

    async def scenario():
        await _prepare(execution)
        started = asyncio.Event()
        resume = threading.Event()
        loop = asyncio.get_running_loop()
        target, name = (Path, "touch") if stage == "reservation" else (gpu.ScriptStorage, "command")
        original = getattr(target, name)

        def delayed(*args, **kwargs):
            result = original(*args, **kwargs)
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(5)
            return result

        monkeypatch.setattr(target, name, delayed)
        stop = asyncio.Event()
        if cooperative:
            command = asyncio.create_task(execution.run_process(
                "alice", "python", SCRIPT, 90, (), None, stop,
            ))
        else:
            command = asyncio.create_task(_run(execution))
        try:
            await asyncio.wait_for(started.wait(), 3)
            if cooperative:
                stop.set()
            else:
                command.cancel()
            await asyncio.sleep(0)
            assert not command.done()
        finally:
            resume.set()
        if cooperative:
            result = await command
            assert result["cleanup"] == "confirmed" and result["stopped"] == "cancelled"
        else:
            with pytest.raises(asyncio.CancelledError):
                await command
        jobs.assert_awaited_once()  # the initial grant probe only
        assert not list(execution.root.glob(".active-gpu-*"))
        assert not any((execution.root / "commands").iterdir())
        await execution.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["unconfirmed", "exception"])
def test_uncertain_cleanup_quarantines_the_session_and_prevents_device_reuse(worker, failure):
    execution, _, jobs = worker
    asyncio.run(_prepare(execution))
    if failure == "unconfirmed":
        jobs.return_value = {"exit_code": 0, "cleanup": "uncertain"}
    else:
        jobs.side_effect = RuntimeError("private detail")
    with pytest.raises(ProviderError) as error:
        asyncio.run(_run(execution))
    assert error.value.code == "cleanup_uncertain" and "private detail" not in str(error.value)
    assert execution.active("alice") and not execution.describe("alice")["available"]
    assert list(execution.root.glob(".active-gpu-*")) and any((execution.root / "commands").iterdir())
    with pytest.raises(ConflictError):
        asyncio.run(_prepare(execution, owner="bob"))
    with pytest.raises(ProviderError):
        asyncio.run(execution.release("alice"))
    with pytest.raises(ProviderError):
        asyncio.run(execution.close())
    assert jobs.await_count == 2


def test_stopped_process_never_submits_or_charges_and_late_stop_does_not_change_a_result(worker):
    execution, _, jobs = worker

    async def scenario():
        await _prepare(execution)
        stop = asyncio.Event()
        stop.set()
        result = await execution.run_process("alice", "python", SCRIPT, 30, (), None, stop)
        assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
        jobs.assert_awaited_once()  # Probe only
        assert execution.describe("alice")["seconds_remaining"] == 100

        stop.clear()

        async def finish(**kwargs):
            stop.set()
            return {"exit_code": 7, "cleanup": "confirmed"}

        jobs.side_effect = finish
        result = await execution.run_process("alice", "python", SCRIPT, 30, (), None, stop)
        assert result["exit_code"] == 7 and execution.describe("alice")["available"]
        await execution.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("uncertain", [False, True])
def test_process_stop_drains_the_job_and_quarantines_uncertain_cleanup(worker, uncertain):
    execution, _, jobs = worker

    async def scenario():
        await _prepare(execution)
        stop, started, stopping, settled = (asyncio.Event() for _ in range(4))
        events = []
        event = {"job_id": "script-1", "state": "running", "output": "start"}

        async def busy(**kwargs):
            kwargs["on_event"](event)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopping.set()
                await settled.wait()
                if uncertain:
                    raise ProviderError("cleanup_uncertain", "Unconfirmed")

        jobs.side_effect = busy
        task = asyncio.create_task(execution.run_process(
            "alice", "python", SCRIPT, 30, ("report",), events.append, stop,
        ))
        await started.wait()
        stop.set()
        await stopping.wait()
        assert events == [event] and not task.done()
        with pytest.raises(ConflictError):
            await _run(execution)
        settled.set()
        if uncertain:
            with pytest.raises(ProviderError) as error:
                await task
            assert error.value.code == "cleanup_uncertain"
            assert not execution.describe("alice")["available"]
            assert list(execution.root.glob(".active-gpu-*"))
            with pytest.raises(ProviderError):
                await execution.close()
        else:
            result = await task
            assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
            assert not await execution.artifacts("alice")
            assert not list(execution.root.glob(".active-gpu-*"))
            jobs.side_effect = None
            jobs.return_value = {"exit_code": 0, "cleanup": "confirmed"}
            assert (await _run(execution))["exit_code"] == 0
            await execution.close()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
