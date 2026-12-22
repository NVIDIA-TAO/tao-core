# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator-approved OpenShell targets through mTLS, journals and SDK with simulated service RPCs."""

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState
from khai.core.contracts.jobs import BindMount, ContainerSpec, JobState, ResourceRequirements
from khai.core.contracts.worker_channels import GpuInfo
from khai.core.errors import ConflictError, ValidationError
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding, WorkerConnection
from khai.integrations.compute.target_session import TargetTransfer, worker_exchange
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy
from khai.integrations.compute.workers.openshell import (
    OpenShellGpuRuntime,
    OpenShellLaunchPolicy,
    OpenShellRuntime,
    OpenShellTargetRuntime,
)
from khai.integrations.compute.workers.service import WorkerService
from khai.integrations.compute.workers.target_policy import OpenShellTargetLaunchPolicy
from khai.integrations.sandbox.cpu import CpuSession
from khai.integrations.sandbox.gpu import GpuExecution
from khai.integrations.sandbox.targets import TargetExecution
from khai.integrations.sandbox.worker_inventory import load_inventory
from khai.tests.integrations.integration.test_cpu_channel import CPU, HOST, tls_pair
from khai.tests.integrations.integration.test_openshell_cpu import wire
from khai.tests.integrations.integration.test_openshell_gpu import DEVICES, IMAGE, GpuService

OWNER = "d" * 64
SCRIPT = "print('private target script')"
PAYLOAD = bytes(range(256)) * 5000
IDENTITY = {
    "gpu": "NVIDIA H100", "compute_capability": "9.0", "gpu_uuid": DEVICES["3"][4:].replace("-", ""),
}


class TargetService(GpuService):
    """Use the files mounted by the worker as a sandboxed application would."""

    def ExecSandbox(self, request, timeout):
        if self.current.metadata.labels["app"] == "khai-gpu":
            yield from super().ExecSandbox(request, timeout)
            return
        assert request.sandbox == self.current.metadata.name and request.no_login_shell
        docker = self.current.spec.template.driver_config["docker"]
        if request.command[:4] == ["python3", "-I", "-S", "-B"]:
            uuids = json.loads(request.command[-1])["uuids"]
            if uuids:
                assert list(docker["cdi_devices"]) == ["nvidia.com/gpu=" + DEVICES["3"]]
            else:
                assert "cdi_devices" not in docker
            yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=b"khai.gpu-ready.v1\n"))
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=0))
            return
        assert list(request.command) == ["python3", "-I", "-B", "/khai-command/launch.py", "--openshell"]
        assert request.workdir == "/work" and not request.environment
        paths = {
            m["target"]: Path(m["source"]) for m in docker["mounts"] if m["type"] == "bind"
        }
        assert set(paths) == {"/work", "/inputs", "/khai-command"}
        command = paths["/khai-command"]
        manifest = json.loads((command / "command.json").read_text())
        self.calls.append(request)
        if manifest["interpreter"] == "probe":
            facts = {"architecture": "x86_64", "cuda": manifest["gpu"]}
            if manifest["gpu"]:
                facts.update(IDENTITY)
            output = json.dumps(facts).encode()
        else:
            self.started.set()
            if self.block:
                assert self.stopped.wait(10)
                return
            assert manifest["expected_gpu"] == (IDENTITY if manifest["gpu"] else None)
            if manifest["interpreter"] == "python":
                assert (command / "script").read_text() == SCRIPT
                (paths["/work"] / "weights.bin").write_bytes(PAYLOAD)
            else:
                assert manifest["argv"] == ["optimize", "private;literal"]
                data = (paths["/inputs"] / "nested/weights.bin").read_bytes()
                (paths["/work"] / "optimized.bin").write_bytes(data[::-1])
            output = b"private target output"
        yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=b"khai.target.ready\n" + output))
        if not self.disconnected or manifest["interpreter"] == "probe":
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=0))


@asynccontextmanager
async def stack(tmp_path, monkeypatch, *, gpu, shared=False):
    server, peer, pin = tls_pair(tmp_path / "tls")
    devices = {"3": DEVICES["3"]} if gpu else {}
    registration = replace(
        CPU, runtime=("openshell-gpu" if gpu else "openshell") if shared else "openshell-target",
        worker_id="test-worker", target_id="test-node", target_images=(IMAGE,) if shared else (),
        gpus=(GpuInfo(index=3, name="NVIDIA H100", uuid=DEVICES["3"]),) if gpu else (),
    )
    binding = WorkerBinding(
        worker_id=registration.worker_id, scope=registration.scope, target_id=registration.target_id,
        certificate_sha256=pin, target_worker=not shared, gpu_devices=tuple(devices.items()),
        target_images=registration.target_images,
    )
    root = tmp_path / "inventory"
    root.mkdir(mode=0o700)
    selection = {"worker": registration.worker_id, "resource": "cpu", "environments": ["model"]}
    targets = {"preprocess": selection}
    if gpu:
        targets["optimize"] = {**selection, "resource": "gpu", "device": 3, "gpu_type": "H100"}
    inventory = {
        "schema": "khai.targets.v3", "targets": targets,
        "workers": {registration.worker_id: {
            "target_id": registration.target_id, "certificate_sha256": pin, "architecture": "x86_64",
            "gpu_devices": devices, "environments": {"model": IMAGE},
        }},
    }
    if shared:
        inventory["schema"] = "khai.workers.v2"
        member = inventory["workers"][registration.worker_id]
        member.update(
            runtime=registration.runtime,
            capabilities=["targets", "training", "pytorch"] if gpu else ["targets"],
        )
        if not gpu:
            del member["gpu_devices"]
            member["capabilities"].append("scratch")
            member["image"] = IMAGE
    path = root / ("workers.json" if shared else "targets.json")
    path.write_text(json.dumps(inventory))
    path.chmod(0o600)
    stub = TargetService()
    answer = TargetTransfer.answer

    def check_order(transfer, frame):
        if frame.stream in ("result", "artifact"):
            assert stub.current is None and len(stub.created) == len(stub.deleted)
        return answer(transfer, frame)

    monkeypatch.setattr(TargetTransfer, "answer", check_order)
    host = HostWorkerListener(HOST, 0, workers=(binding,), ssl_context=server, request_timeout_seconds=30)
    state = tmp_path / "worker"
    if shared and not gpu:
        policy = OpenShellLaunchPolicy(image=IMAGE, target_images=(IMAGE,))
        runtime = OpenShellRuntime(image=IMAGE, target_images=(IMAGE,), state_dir=state, client=stub.client)
    elif shared:
        jobs = tmp_path / "jobs"
        jobs.mkdir()
        policy = OpenShellGpuLaunchPolicy(
            gpu_devices=devices, target_images=(IMAGE,), images=(IMAGE,), mount_roots=(jobs,),
            script_image=IMAGE, script_root=tmp_path / "scripts",
        )
        monkeypatch.setattr(OpenShellGpuLaunchPolicy, "check_inventory", lambda _: registration.gpus)
        runtime = OpenShellGpuRuntime(policy=policy, state_dir=state, client=stub.client)
    else:
        policy = OpenShellTargetLaunchPolicy(images=(IMAGE,), gpu_devices=devices)
        monkeypatch.setattr(OpenShellTargetLaunchPolicy, "check_inventory", lambda _: registration.gpus)
        runtime = OpenShellTargetRuntime(policy=policy, state_dir=state, client=stub.client)
    worker = ExecutionWorker(
        scope=binding.scope, target_id=binding.target_id, state_dir=state, runtime=runtime,
        launch_policy=policy, forward_output=False, max_active_projects=1 if shared and not gpu else 10,
    )
    await worker.start()
    await host.start()
    service = WorkerService(worker, safeguard_interval_seconds=0.1)
    connection = WorkerConnection(
        registration, HOST, host.bound_port, ssl_context=peer, dispatch=service.dispatch,
    )
    runtime.bind_target(worker_exchange(connection.target_frame))
    stop = asyncio.Event()
    task = asyncio.create_task(service.run(connection, stop))
    try:
        await host.wait_for_worker(registration.worker_id, timeout_seconds=3)
        endpoint = host.for_targets((registration.worker_id,)) if shared else host
        yield TargetExecution(
            root, listener=endpoint, registered=True, inventory=load_inventory(root) if shared else None,
        ), worker, stub, host
    finally:
        stop.set()
        await asyncio.wait_for(task, 5)
        await service.close()
        await host.close()
        await worker.shutdown()


async def approve(targets, interpreter, args):
    review = await targets.request(OWNER, interpreter, args)
    assert review["state"] == "pending"
    approval = review["approval_id"]
    manifest = targets.store.inspect(approval)["manifest"]
    assert manifest["schema"] == "khai.target-manifest.v3" and "host" not in manifest
    if manifest["resource"] == "gpu":
        assert manifest["expected_gpu"] == IDENTITY
    targets.store.decide(approval, True)
    return {**args, "approval_id": approval}


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("gpu", [False, True])
def test_approved_cpu_and_gpu_pipeline_through_registered_targets(tmp_path, monkeypatch, gpu, shared):
    async def scenario():
        async with stack(tmp_path, monkeypatch, gpu=gpu, shared=shared) as (targets, worker, stub, _):
            args = {"target": "preprocess", "script": SCRIPT, "artifacts": ["weights.bin"]}
            grant = await approve(targets, "python", args)
            stop = asyncio.Event()
            with pytest.raises(ValidationError):
                await targets.execute(OWNER, "python", {**grant, "script": "other"}, dict, stop)
            first = await targets.execute(OWNER, "python", grant, dict, stop)
            assert first["cleanup"] == "confirmed" and first["exit_code"] == 0
            assert first["stdout"] == "private target output"
            artifact = first["artifacts"][0]["artifact_id"]
            assert artifact == hashlib.sha256(PAYLOAD).hexdigest()
            with pytest.raises(ValidationError):
                await targets.execute(OWNER, "python", grant, dict, stop)
            next_args = {
                "target": "optimize" if gpu else "preprocess", "argv": ["optimize", "private;literal"],
                "inputs": {"nested/weights.bin": artifact}, "artifacts": ["optimized.bin"],
            }
            next_grant = await approve(targets, "argv", next_args)
            result = await targets.execute(OWNER, "argv", next_grant, dict, stop)
            assert result["runtime"]["cuda"] is gpu and result["cleanup"] == "confirmed"
            final = result["artifacts"][0]["artifact_id"]
            assert targets.store.resolve(OWNER, final).read_bytes() == PAYLOAD[::-1]
            assert len(stub.created) == len(stub.deleted) == len(stub.calls) == 6
            assert not list(worker.state_dir.rglob("target-*"))
            assert all(entry.snapshot.state == ProjectState.CLOSED for entry in worker.projects.entries())
            ids = {entry.snapshot.handle.key.project_id for entry in worker.projects.entries()}
            for job in (first, result):
                assert {f"target-{stage}-{job['job_id']}" for stage in ("probe", "job")} <= ids
            assert all(entry.snapshot.state == JobState.SUCCEEDED for entry in worker.journal.entries())
            for path in worker.state_dir.glob("*.sqlite*"):
                data = path.read_bytes()
                assert SCRIPT.encode() not in data and b"private;literal" not in data
                assert b"private target output" not in data

    asyncio.run(asyncio.wait_for(scenario(), 30))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "lost", "stop_output"])
def test_interrupted_target_never_publishes_artifacts(tmp_path, monkeypatch, mode, shared):
    async def scenario():
        async with stack(tmp_path, monkeypatch, gpu=False, shared=shared) as (targets, worker, stub, _):
            args = {"target": "preprocess", "script": SCRIPT, "artifacts": ["weights.bin"]}
            grant = await approve(targets, "python", args)
            stub.block = mode == "cancel"
            stub.disconnected = mode == "lost"
            stop = asyncio.Event()

            if mode == "stop_output":
                answer = TargetTransfer.answer
                loop = asyncio.get_running_loop()

                def interrupt(transfer, frame):
                    if frame.stream == "artifact" and frame.offset == 0:
                        loop.call_soon_threadsafe(stop.set)
                    return answer(transfer, frame)

                monkeypatch.setattr(TargetTransfer, "answer", interrupt)

            def progress(event):
                if event["state"] == "running":
                    stub.stopped.clear()

            task = asyncio.create_task(targets.execute(OWNER, "python", grant, progress, stop))
            if mode == "cancel":
                assert await asyncio.to_thread(stub.started.wait, 5)
                stop.set()
            result = await task
            assert not result.get("artifacts") and not result.get("stdout")
            if mode in ("cancel", "stop_output"):
                assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
            else:
                assert result["cleanup"] == "uncertain" and result["error"] == "unconfirmed_worker_result"
            assert len(stub.created) == len(stub.deleted) == 3
            assert not worker.projects.active_entries()

    asyncio.run(asyncio.wait_for(scenario(), 20))


def test_training_refusal_leaves_no_phantom_target_lease(tmp_path, monkeypatch):
    async def scenario():
        async with stack(tmp_path, monkeypatch, shared=True, gpu=True) as (targets, worker, stub, _):
            args = {"target": "optimize", "script": SCRIPT, "artifacts": ["weights.bin"]}
            grant = await approve(targets, "python", args)
            spec = ProjectSpec(
                key=ProjectKey(scope=CPU.scope, target_id="test-node", plan_id="cv", project_id="training"),
                execution_budget_group="train", execution_budget_seconds=600,
                container=ContainerSpec(
                    image=IMAGE, argv=("khai-op", "idle"),
                    environment={"KHAI_IMAGE_DIGEST": IMAGE.split("@")[1], "CUDA_VISIBLE_DEVICES": "0"},
                    resources=ResourceRequirements(gpu_devices=("3",)), docker_options={"init": True},
                    mounts=(BindMount(source=str(tmp_path / "jobs"), target="/khai/jobs", read_only=False),),
                ),
            )
            training = await worker.prepare_project(spec)
            refused = await targets.execute(OWNER, "python", grant, dict, asyncio.Event())
            assert refused["error"] == "device_reserved" and refused["cleanup"] == "confirmed", refused
            assert len(stub.created) == 2 and len(stub.deleted) == 1
            assert (await worker.get_project(training)).state == ProjectState.READY
            await worker.close_project(training)
            with pytest.raises(ValidationError):
                await targets.execute(OWNER, "python", grant, dict, asyncio.Event())
            fresh = await approve(targets, "python", args)
            result = await targets.execute(OWNER, "python", fresh, dict, asyncio.Event())
            assert result["exit_code"] == 0 and result["cleanup"] == "confirmed"
            assert len(stub.created) == len(stub.deleted) == 5

    asyncio.run(asyncio.wait_for(scenario(), 20))


@pytest.mark.parametrize("gpu", [False, True])
def test_approved_job_blocks_scripts_without_consuming_the_session(tmp_path, monkeypatch, gpu):
    async def scenario():
        async with stack(tmp_path, monkeypatch, gpu=gpu, shared=True) as (targets, _, stub, host):
            endpoint = host.for_workers(("test-worker",))
            if gpu:
                scripts = GpuExecution(endpoint, CPU.scope, tmp_path / "scripts", IMAGE, openshell=True)
                await scripts.prepare(OWNER, "test-worker", 3, 120, ())
            else:
                scripts = CpuSession(endpoint, tmp_path / "sessions", IMAGE, unified=True)
                await scripts.prepare_inputs(
                    OWNER, b'[{"note":["YQ==",false]}]', project_ids=("5" * 64,), work_id="7" * 64,
                )
            before = scripts.describe(OWNER)
            args = {"target": "optimize" if gpu else "preprocess", "script": SCRIPT}
            grant = await approve(targets, "python", args)
            stub.started.clear()
            stub.block = True
            stop = asyncio.Event()

            def progress(event):
                if event["state"] == "running":
                    stub.stopped.clear()

            task = asyncio.create_task(targets.execute(OWNER, "python", grant, progress, stop))
            try:
                assert await asyncio.to_thread(stub.started.wait, 5)
                count = len(stub.created)
                with pytest.raises(ConflictError) as refused:
                    if gpu:
                        await scripts.run(OWNER, "python", "pass", 10, (), None)
                    else:
                        await scripts.run(OWNER, "python", "pass", 10)
                assert refused.value.code == ("gpu_busy" if gpu else "worker_busy")
                assert len(stub.created) == count
                if gpu:
                    assert scripts.describe(OWNER)["seconds_remaining"] == before["seconds_remaining"]
                    assert not list((tmp_path / "scripts").glob(".active-gpu-*"))
                else:
                    assert scripts.has_inputs(OWNER) and scripts.describe(OWNER) == before
            finally:
                stop.set()
                result = await task
                await scripts.close()
            assert result["cleanup"] == "confirmed" and result["stopped"] == "cancelled"
            assert len(stub.created) == len(stub.deleted)

    asyncio.run(asyncio.wait_for(scenario(), 20))
