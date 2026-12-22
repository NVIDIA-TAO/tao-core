# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end shared worker acceptance. Live tests run the unmodified worker entry point."""

import asyncio
import hashlib
import json
import os
import platform
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.compute_projects import ProjectState
from khai.core.contracts.jobs import JobState
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ConflictError, ValidationError
from khai.integrations.compute import target_jobs
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding
from khai.integrations.compute.journal import JobJournal
from khai.integrations.compute.projects import ProjectJournal
from khai.integrations.compute.workers.bootstrap import load_configuration
from khai.integrations.compute.workers.settings import worker_document
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.cpu import CpuSession
from khai.integrations.sandbox.gpu import GpuExecution
from khai.integrations.sandbox.targets import TargetExecution
from khai.integrations.sandbox.worker_inventory import load_inventory
from khai.tests.integrations.integration.test_cpu_channel import HOST, _connected, client_identity, tls_pair

pytest.importorskip("openshell")

_OWNER = "qualification"
_WORKER = "local-worker"
_SCOPE = AccessScope(user_id="tester", workspace_id="qualification")
_BOOTSTRAP = "khai.integrations.compute.workers.bootstrap"
_SIMULATION = "khai.tests.integrations.integration.qualification_service"
_CUDA = 'import torch; print(torch.ones(3, device="cuda").sum().item())'
_TRANSFORM = """from pathlib import Path
assert not Path("session.txt").exists()
Path("output.bin").write_bytes(Path("/inputs/input.bin").read_bytes()[::-1])
print("target-ok")
"""
_DELAY = "import time; time.sleep(90)"


def _write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    path.chmod(0o600)


def _gateway(root, image, target_image, devices, trusted_ws=True):
    base = root / "gateway"
    base.mkdir(mode=0o700)
    member = {
        "target_id": "test-node", "architecture": platform.machine(),
        "environments": {"tools": target_image},
        "runtime": "openshell-gpu" if devices else "openshell",
        "capabilities": ["targets", "pytorch" if devices else "scratch"],
    }
    server = None
    if not trusted_ws:
        server, _, member["certificate_sha256"] = tls_pair(root / "tls")
    route = {"worker": _WORKER, "environments": ["tools"], "resource": "gpu" if devices else "cpu"}
    if devices:
        member["gpu_devices"] = devices
        route["device"] = int(next(iter(devices)))
    else:
        member["image"] = image
    _write(base / "workers.json", {
        "schema": "khai.workers.v2", "workers": {_WORKER: member}, "targets": {"acceptance": route},
    })
    inventory = load_inventory(base)
    inventory.check_routes(pytorch=bool(devices), training=False)
    worker, = inventory.members
    binding = WorkerBinding(
        worker_id=worker.worker_id, scope=_SCOPE, target_id=worker.target_id,
        certificate_sha256=worker.certificate_sha256, gpu_devices=worker.devices,
        target_images=worker.target_images, trusted_ws=trusted_ws,
    )
    host = HostWorkerListener(HOST, 0, workers=(binding,), ssl_context=server, request_timeout_seconds=90)
    targets = TargetExecution(
        base, listener=host.for_targets(inventory.select("targets")), registered=True, inventory=inventory,
    )
    if devices:
        scripts = GpuExecution(
            host.for_workers(inventory.select("pytorch")), _SCOPE, root / "scripts", image,
            openshell=True, physical_reservations=True,
        )
    else:
        scripts = CpuSession(
            host.for_workers(inventory.select("scratch")), base / "sessions",
            inventory.cpu.image, unified=True,
        )
    return host, targets, scripts


@pytest.mark.parametrize("trusted_ws", [True, False], ids=["ws", "mtls"])
def test_discovery_forgets_the_runtime_on_same_process_reconnect(tmp_path, monkeypatch, trusted_ws):
    image = "test@sha256:" + "1" * 64
    gpu = GpuInfo(index=3, name="H100", memory_mib=81920, uuid="GPU-abcdef12-1234-1234-1234-0123456789ab")
    host, targets, scripts = _gateway(tmp_path, image, image, {"3": gpu.uuid}, trusted_ws)
    client = None if trusted_ws else client_identity(tmp_path / "tls", "worker")[0]
    peer = WorkerRegistration(
        worker_id=_WORKER, scope=_SCOPE, instance_id="process", target_id="test-node",
        runtime="openshell-gpu", target_images=(image,), gpus=(gpu,),
    )
    probe = AsyncMock(return_value={
        "exit_code": 0, "cleanup": "confirmed", "stdout": json.dumps({
            "architecture": platform.machine(), "cuda": True, "gpu": gpu.name, "compute_capability": "9.0",
            "gpu_uuid": gpu.uuid[4:].replace("-", ""),
        }),
    })
    monkeypatch.setattr(target_jobs, "registered_transfer", probe)

    async def discover(**options):
        return (await targets.describe(_OWNER, target="acceptance", **options))["acceptance"]

    async def scenario():
        loop = asyncio.get_running_loop()
        reading, resume = asyncio.Event(), threading.Event()

        def pause_reservation_check(resource):
            loop.call_soon_threadsafe(reading.set)
            assert resume.wait(5)
            return False

        await host.start()
        try:
            async with _connected(host, client, peer):
                cold = await discover()
                assert cold["connected"] and cold["readiness"] == "unknown"
                assert cold["registered_gpu"]["memory_mib"] == gpu.memory_mib
                probe.assert_not_awaited()
                assert (await discover(refresh=True))["available"]
                assert (await discover())["cached"]
                monkeypatch.setattr(targets.store, "busy", pause_reservation_check)
                pending = asyncio.create_task(discover())
                await reading.wait()
            # Reconnect with exactly the same worker, instance ID and GPU before the read completes.
            async with _connected(host, client, peer):
                resume.set()
                result = await pending
                assert result["connected"] and result["readiness"] == "unknown"
                assert not result["available"] and "runtime" not in result
                probe.assert_awaited_once()
                assert (await discover(refresh=True))["available"]
            offline = await discover()
            assert not offline["connected"] and offline["readiness"] == "unavailable"
            assert "runtime" not in offline and "registered_gpu" not in offline
            assert probe.await_count == 2
        finally:
            resume.set()
            await scripts.close()
            await host.close()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def _configure(root, port, image, target_image, devices, trusted_ws=True):
    worker = root / "worker"
    worker.mkdir(mode=0o700)
    env = {
        "KHAI_HOST": HOST, "KHAI_HOST_PORT": str(port), "KHAI_TARGET_ROOT": str(worker),
        "KHAI_WORKER_ID": _WORKER, "KHAI_TARGET_ID": "test-node",
        "KHAI_USER_ID": _SCOPE.user_id, "KHAI_WORKSPACE_ID": _SCOPE.workspace_id,
        "KHAI_WORKER_RUNTIME": "openshell-gpu" if devices else "openshell",
        "KHAI_WORKER_IMAGE": image, "KHAI_WORKER_TARGET_IMAGES": json.dumps([target_image]),
    }
    if trusted_ws:
        env["KHAI_WORKER_TRANSPORT"] = "ws"
    else:
        env.update(
            KHAI_WORKER_TLS_CA=str(root / "tls/ca.crt"), KHAI_WORKER_TLS_CERT=str(root / "tls/worker.crt"),
            KHAI_WORKER_TLS_KEY=str(root / "tls/worker.key"),
        )
    if devices:
        env.update(KHAI_WORKER_GPU_ROOT=str(root / "scripts"), KHAI_WORKER_GPU_MAP=json.dumps(devices))
    path = worker / "worker.json"
    doc = worker_document(env, hostname=_WORKER)
    assert doc["schema_version"] == 6
    _write(path, doc)
    assert load_configuration(path).target_images == (target_image,)
    return path


@asynccontextmanager
async def _service(host, config, module):
    """Run the bootstrap in a fresh process with its own signal handlers, including on restart."""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-m", module, "--config", str(config),
        cwd=Path(__file__).resolve().parents[4], stdin=asyncio.subprocess.DEVNULL,
    )
    exit_status = asyncio.create_task(child.wait())
    ready = asyncio.create_task(host.wait_for_worker(_WORKER, timeout_seconds=45))
    try:
        done, _ = await asyncio.wait((ready, exit_status), return_when=asyncio.FIRST_COMPLETED)
        assert exit_status not in done, f"Worker exited during startup with code {child.returncode}"
        peer = ready.result()
        assert peer.to_dict()["schema_version"] == 11
        yield peer
        assert child.returncode is None
    finally:
        ready.cancel()
        await asyncio.gather(ready, return_exceptions=True)
        if child.returncode is None:
            child.terminate()
        try:
            await asyncio.wait_for(asyncio.shield(exit_status), 45)
        except asyncio.TimeoutError:
            child.kill()
            await exit_status
            raise
    assert child.returncode == 0
    for _ in range(100):
        if not host.is_connected(_WORKER):
            return
        await asyncio.sleep(0.05)
    pytest.fail("Old worker is still registered after shutdown")


async def _approve(targets, args):
    """Act as reviewer only for fixed test commands in this disposable, private ledger."""
    pending = await targets.request(_OWNER, "python", args)
    approval = pending["approval_id"]
    review = await asyncio.to_thread(targets.store.inspect, approval)
    manifest = review["manifest"]
    assert review["owner"] == _OWNER and review["state"] == "pending"
    assert manifest["script"] == args["script"] and manifest["script"] in (_TRANSFORM, _DELAY)
    assert manifest["target"] == "acceptance" and manifest["worker_id"] == _WORKER
    assert manifest["trust_sha256"] == targets.inventory_sha256
    assert manifest["transport"] == "openshell-target"
    if targets.trusted_ws:
        assert manifest["worker_transport"] == "ws" and "certificate_sha256" not in manifest
    else:
        assert len(manifest["certificate_sha256"]) == 64
    await asyncio.to_thread(targets.store.decide, approval, True)
    return {**args, "approval_id": approval}


async def _round_trip(root, targets, devices):
    payload = bytes(range(256)) * 1024
    source = root / "input.bin"
    source.write_bytes(payload)
    item, = await asyncio.to_thread(targets.store.publish, _OWNER, {"input.bin": source})
    assert item["artifact_id"] == hashlib.sha256(payload).hexdigest()
    grant = await _approve(targets, {
        "target": "acceptance", "script": _TRANSFORM,
        "inputs": {"input.bin": item["artifact_id"]}, "artifacts": ["output.bin"],
    })
    with pytest.raises(ValidationError):
        await targets.execute(_OWNER, "python", {**grant, "script": "pass"}, dict, asyncio.Event())
    result = await targets.execute(_OWNER, "python", grant, dict, asyncio.Event())
    assert result["cleanup"] == "confirmed" and result["exit_code"] == 0, result
    assert result["stdout"].strip() == "target-ok"
    assert result["runtime"]["cuda"] is bool(devices)
    if devices:
        assert result["runtime"]["gpu_uuid"] == next(iter(devices.values()))[4:].replace("-", "").lower()
    output, = result["artifacts"]
    assert output["artifact_id"] == hashlib.sha256(payload[::-1]).hexdigest()
    path = await asyncio.to_thread(targets.store.resolve, _OWNER, output["artifact_id"])
    assert path.read_bytes() == payload[::-1]
    return grant


async def _conflict(root, targets, scripts, gpu):
    """Observe the accepted target Job before competing for its device or CPU slot."""
    grant = await _approve(targets, {"target": "acceptance", "script": _DELAY, "timeout_seconds": 120})
    journal = JobJournal(root / "gateway/state/compute" / _WORKER / "jobs.sqlite")
    stop = asyncio.Event()
    task = asyncio.create_task(targets.execute(_OWNER, "python", grant, dict, stop))
    try:
        for _ in range(900):
            assert not task.done(), f"Target ended before the conflict check: {task.result()}"
            entries = await asyncio.to_thread(journal.entries)
            if any(
                row.handle.key.execution.plan_id.startswith("target-job-")
                and row.snapshot.state == JobState.RUNNING for row in entries
            ):
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail("No running target observed")
        before = scripts.describe(_OWNER)
        with pytest.raises(ConflictError) as error:
            if gpu:
                await scripts.run(_OWNER, "python", _CUDA, 30, (), None)
            else:
                await scripts.run(_OWNER, "python", "pass", 30)
        assert error.value.code == ("gpu_busy" if gpu else "worker_busy")
        if gpu:
            assert scripts.describe(_OWNER)["seconds_remaining"] == before["seconds_remaining"]
    finally:
        stop.set()
        result = await task
    assert result["cleanup"] == "confirmed" and result["stopped"] == "cancelled"
    assert not result.get("artifacts")
    return "target-job-" + result["job_id"]


def _receipts(root, cancelled):
    state = root / "worker/state"
    assert (state / "projects.sqlite").is_file() and (state / "jobs.sqlite").is_file()
    projects = ProjectJournal(state / "projects.sqlite").entries()
    assert projects
    for project in projects:
        stopped = project.handle.key.plan_id == cancelled
        assert project.snapshot.state == (ProjectState.CANCELLED if stopped else ProjectState.CLOSED)
    assert not list((state / "openshell").glob("target-*"))
    assert not list((root / "scripts").glob(".active-gpu-*"))
    rows = JobJournal(state / "jobs.sqlite").entries()
    receipts = {row.handle.key.execution.job_id: row.snapshot for row in rows}
    assert len(receipts) == len(rows) == len(projects)
    interrupted = receipts[cancelled]
    # Removal proves isolation ended. A missing exec exit must remain unknown even after restart.
    assert interrupted.cancel_requested and interrupted.state in (JobState.CANCELLED, JobState.UNKNOWN)
    if interrupted.state == JobState.UNKNOWN:
        assert interrupted.error.code in ("job_completion_unknown", "job_execution_uncertain")
        assert interrupted.exit_code is None
    assert all(s.state == JobState.SUCCEEDED for key, s in receipts.items() if key != cancelled)
    return receipts


async def _exercise(root, image, target_image, devices, *, module, trusted_ws=True):
    host, targets, scripts = await asyncio.to_thread(_gateway, root, image, target_image, devices, trusted_ws)
    await host.start()
    try:
        config = _configure(root, host.bound_port, image, target_image, devices, trusted_ws)
        async with _service(host, config, module) as first:
            initial = (await targets.describe(_OWNER))["acceptance"]
            assert initial["connected"] and initial["readiness"] == "unknown"
            assert ("registered_gpu" in initial) is bool(devices)
            if devices:
                await scripts.prepare(_OWNER, _WORKER, int(next(iter(devices))), 180, ())
            else:
                result = await scripts.run(_OWNER, "python", "open('session.txt','w').write('kept')", 30)
                assert result["exit_code"] == 0 and result["cleanup"] == "confirmed"
            spent = await _round_trip(root, targets, devices)
            cached = (await targets.describe(_OWNER))["acceptance"]
            assert cached["cached"] and cached["runtime"]["cuda"] is bool(devices)
            cancelled = await _conflict(root, targets, scripts, bool(devices))
            if devices:
                result = await scripts.run(_OWNER, "python", _CUDA, 60, (), None)
                assert result["stdout"].strip() == "3.0"
            else:
                result = await scripts.run(_OWNER, "python", "print(open('session.txt').read())", 30)
                assert result["stdout"].strip() == "kept"
            assert result["exit_code"] == 0 and result["cleanup"] == "confirmed"
        before = await asyncio.to_thread(_receipts, root, cancelled)
        async with _service(host, config, module) as second:
            assert second.instance_id != first.instance_id
            after = (await targets.describe(_OWNER))["acceptance"]
            assert not after["cached"] and "runtime" not in after
            if devices:
                assert not scripts.describe(_OWNER)["available"]
            with pytest.raises(ValidationError) as rejected:
                await targets.execute(_OWNER, "python", spent, dict, asyncio.Event())
            assert rejected.value.code == "target_rejected"
        assert await asyncio.to_thread(_receipts, root, cancelled) == before
    finally:
        try:
            await scripts.close()
        finally:
            await host.close()


def _live(root, role):
    if os.getenv("KHAI_TEST_OPENSHELL_SHARED") != "1":
        pytest.skip("requires explicit opt-in on a dedicated idle OpenShell service")
    image = os.environ[f"KHAI_TEST_OPENSHELL_{role}_IMAGE"]
    target_image = os.environ[f"KHAI_TEST_OPENSHELL_TARGET_{role}_IMAGE"]
    devices = {os.environ["KHAI_TEST_GPU_INDEX"]: os.environ["KHAI_TEST_GPU_UUID"]} if role == "GPU" else {}
    asyncio.run(asyncio.wait_for(_exercise(root, image, target_image, devices, module=_BOOTSTRAP), 600))


def test_live_shared_cpu(tmp_path):
    _live(tmp_path, "CPU")


@pytest.mark.gpu
def test_live_shared_gpu(tmp_path):
    _live(tmp_path, "GPU")


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("trusted_ws", [True, False], ids=["ws", "mtls"])
def test_simulated_shared_service(tmp_path, gpu, trusted_ws):
    """Same flow with a separate test process simulating the SDK service and physical GPU."""
    if not confine.supported() or os.geteuid() == 0 or sys.version_info < (3, 11):
        pytest.skip("worker requires a non-root Linux account with Landlock and Python 3.11+")
    devices = {"3": "GPU-abcdef12-1234-1234-1234-0123456789ab"} if gpu else {}
    scenario = _exercise(
        tmp_path, "example/script@sha256:" + "1" * 64, "example/tool@sha256:" + "2" * 64,
        devices, module=_SIMULATION, trusted_ws=trusted_ws,
    )
    asyncio.run(asyncio.wait_for(scenario, 90))
