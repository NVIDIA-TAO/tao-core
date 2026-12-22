# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU Jobs through the registered OpenShell worker using the real SDK and a fake service."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    JobKey,
    JobSpec,
    JobState,
    ResourceRequirements,
)
from khai.core.contracts.worker_channels import GpuInfo
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute.backends.registered import registered_controller
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding, WorkerConnection
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy
from khai.integrations.compute.workers.openshell import OpenShellGpuRuntime
from khai.integrations.compute.workers.service import WorkerService
from khai.integrations.sandbox.gpu import GpuExecution
from khai.tests.integrations.integration.test_cpu_channel import CPU, HOST, tls_pair
from khai.tests.integrations.integration.test_openshell_cpu import Service, wire

IMAGE = "example/training@sha256:" + "4" * 64
SCRIPT = "example/scripts@sha256:" + "3" * 64
DEVICES = {
    "0": "GPU-00000000-1234-1234-1234-0123456789ab",
    "3": "GPU-abcdef12-1234-1234-1234-0123456789ab",
}
PROJECT = "khai-project-123"


class GpuService(Service):
    def CreateSandbox(self, request, timeout):
        super().CreateSandbox(request, timeout)
        self.current.status.main_process_instance_id = "instance-1"
        return wire.SandboxResponse(sandbox=self.current)

    def ExecSandbox(self, request, timeout):
        assert request.sandbox == self.current.metadata.name and request.no_login_shell
        assert request.environment == self.current.spec.environment
        if request.command[:4] == ["python3", "-I", "-S", "-B"]:
            rules = json.loads(request.command[-1])
            docker = self.current.spec.template.driver_config["docker"]
            assert [f"nvidia.com/gpu={u}" for u in rules["uuids"]] == list(docker["cdi_devices"])
            tmpfs = [mount for mount in docker["mounts"] if mount["type"] == "tmpfs"]
            assert rules["tmpfs"] == [mount["target"] for mount in tmpfs]
            script = any(mount["target"] == "/sandbox/work" for mount in docker["mounts"])
            assert rules["tmpfs"] == (["/dev/shm", "/tmp"] if script else ["/dev/shm"])
            assert all("options" not in mount for mount in tmpfs)
            self.probes += 1
            yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=b"khai.gpu-ready.v1\n"))
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=int(self.fail_probe)))
            return
        self.calls.append(request)
        self.started.set()
        output = self.output
        if request.workdir == "/sandbox/work":
            stdout = "script output"
            if json.loads(request.command[-1])["interpreter"] == "probe":
                stdout = json.dumps({
                    "schema": "khai.gpu-probe.v1", "gpu_name": "H100", "memory_bytes": 2**36,
                    "cuda": True, "packages": {"torch": "2.8", "numpy": "2.0", "Pillow": "10.0",
                        "transformers": None, "safetensors": None, "sentencepiece": None},
                    "model_inputs": [],
                })
            output = (json.dumps({
                "schema": "khai.gpu-result.v1", "exit_code": 0, "stopped": None, "duration_ms": 1,
                "truncated": False, "stdout": stdout, "stdout_bytes": len(stdout),
                "stderr": "", "stderr_bytes": 0,
            }) + "\n").encode()
        yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=output))
        if self.block:
            assert self.stopped.wait(10)
            return
        if not self.disconnected:
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=self.code))


@pytest.fixture
def stub(tmp_path, monkeypatch):
    def inventory(policy):
        return tuple(GpuInfo(index=int(i), uuid=u, name="H100") for i, u in policy.gpu_devices.items())

    monkeypatch.setattr(OpenShellGpuLaunchPolicy, "check_inventory", inventory)
    jobs, data = tmp_path / "jobs", tmp_path / "data"
    jobs.mkdir()
    data.mkdir()
    policy = OpenShellGpuLaunchPolicy(
        gpu_devices=DEVICES, images=(IMAGE,), mount_roots=(jobs, data),
        script_root=tmp_path / "scripts", script_image=SCRIPT,
    )
    profile = ContainerSpec(
        image=IMAGE, argv=("khai-op", "idle"),
        environment={"KHAI_IMAGE_DIGEST": IMAGE.split("@")[1], "CUDA_VISIBLE_DEVICES": "0,1"},
        resources=ResourceRequirements(gpu_devices=("0", "3")),
        docker_options={"init": True, "shm_size": "8g"},
        mounts=(BindMount(source=str(data), target="/khai/data"),
                BindMount(source=str(jobs), target="/khai/jobs", read_only=False)),
    )
    return policy, profile, GpuService()


def operation(profile, key):
    root = f"/khai/jobs/{key}"
    return replace(profile, argv=(
        "khai-op", "run", "--job", f"{root}/job.json", "--inputs", f"{root}/inputs",
        "--outputs", f"{root}/outputs",
    ))


def test_exclusive_gpu_check_uses_only_enrolled_devices(stub, tmp_path, monkeypatch):
    policy, _, service = stub
    observed = []
    monkeypatch.setattr("khai.integrations.compute.workers.openshell.require_free_gpus", observed.append)
    runtime = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    try:
        runtime.check_gpus_free(("3",))
        with pytest.raises(ValidationError):
            runtime.check_gpus_free(("2",))
        assert observed == [(DEVICES["3"],)]
    finally:
        runtime.close()


def test_managed_jobs_reuse_only_verified_project_and_retain_each_exit(stub, tmp_path):
    policy, profile, service = stub
    runtime = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    with pytest.raises(CapabilityError) as exc:
        runtime.check_pull_access(replace(profile, mounts=()))
    assert exc.value.code == "image_check_unsupported" and not service.created
    container = runtime.create_container(profile, PROJECT, {"khai.project": "123"})
    spec = service.current.spec
    assert spec.template.image == IMAGE
    assert spec.policy.landlock.compatibility == "hard_requirement"
    assert not spec.policy.network_policies and not spec.providers
    assert spec.restart_policy == wire.SANDBOX_RESTART_POLICY_NEVER
    assert spec.resource_requirements.gpu.count == 2
    assert spec.template.resources["limits"]["cpu"] == "8000m"
    assert spec.template.resources["limits"]["memory"] == str(32 * 1024**3)
    docker = spec.template.driver_config["docker"]
    assert list(docker["cdi_devices"]) == [f"nvidia.com/gpu={u}" for u in DEVICES.values()]
    shared, data, jobs = docker["mounts"]
    assert shared["type"] == "tmpfs" and shared["target"] == "/dev/shm"
    assert shared["size_bytes"] == 8 * 1024**3
    assert data["source"] == str(tmp_path / "data") and data["read_only"]
    assert jobs["source"] == str(tmp_path / "jobs") and not jobs["read_only"]
    assert "/khai/jobs" in spec.policy.filesystem.read_write
    assert "/khai/data" in spec.policy.filesystem.read_only
    first = runtime.create_exec(container, operation(profile, "first"))
    with pytest.raises(ConflictError):
        runtime.create_exec(container, operation(profile, "other"))
    stream = runtime.start_exec(first)
    assert next(stream) == service.output and runtime.inspect_exec(first).running
    assert list(stream) == [] and runtime.inspect_exec(first).exit_code == 0
    service.code = 7
    second = runtime.create_exec(container, operation(profile, "second"))
    assert list(runtime.start_exec(second)) == [service.output]
    assert [req.request_id for req in service.calls] == [first, second] and first != second
    assert service.probes == 3 and len(service.created) == 1
    assert not service.calls[0].HasField("execution_timeout")
    again = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    assert again.inspect_exec(first).exit_code == 0 and again.inspect_exec(second).exit_code == 7
    with pytest.raises(ProviderError):
        again.start_exec(first)
    service.fail_delete = True
    with pytest.raises(ProviderError) as error:
        again.stop_container(container)
    assert error.value.code == "openshell_cleanup_pending"
    assert again.inspect_container(container).running
    service.fail_delete = False
    again.remove_container(container)
    assert again.inspect_container(container) is None and again.inspect_exec(second).exit_code == 7
    again.forget_removed([PROJECT])
    with pytest.raises(ProviderError):
        again.inspect_exec(first)


@pytest.mark.parametrize("cause", [
    "image", "policy", "instance", "device", "count", "mount", "host-directory",
    "probe", "inventory", "lost", "abandoned",
])
def test_binding_or_evidence_loss_blocks_reuse_and_replay(stub, tmp_path, monkeypatch, cause):
    policy, profile, service = stub
    runtime = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    container = runtime.create_container(profile, PROJECT, {})
    job = operation(profile, "first")
    with pytest.raises(ValidationError):
        runtime.create_exec(container, job, {"TOKEN": "private"})
    with pytest.raises(ConflictError):
        runtime.create_exec(container, replace(job, docker_options={"init": True, "shm_size": "2g"}))
    exec_id = runtime.create_exec(container, job)
    spec = service.current.spec
    if cause == "image":
        spec.template.image = SCRIPT
    elif cause == "policy":
        spec.policy.filesystem.read_write.append("/root")
    elif cause == "instance":
        service.current.status.main_process_instance_id = "replacement"
    elif cause == "device":
        spec.template.driver_config["docker"]["cdi_devices"][1] = "nvidia.com/gpu=all"
    elif cause == "count":
        spec.resource_requirements.gpu.count = 1
    elif cause == "mount":
        spec.template.driver_config["docker"]["mounts"][1]["read_only"] = False
    elif cause == "host-directory":
        (tmp_path / "jobs").rename(tmp_path / "earlier")
        (tmp_path / "jobs").mkdir()
    elif cause == "probe":
        service.fail_probe = True
    elif cause == "inventory":
        def missing(self):
            raise OSError("private host diagnostic")
        monkeypatch.setattr(OpenShellGpuLaunchPolicy, "check_inventory", missing)
    elif cause == "lost":
        service.disconnected = True
    stream = runtime.start_exec(exec_id)
    if cause == "abandoned":
        assert next(stream) == service.output
        stream.close()
    else:
        with pytest.raises(ProviderError) as error:
            list(stream)
        assert error.value.code == "exec_evidence_lost" and "private" not in str(error.value)
    again = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    with pytest.raises(ProviderError):
        again.inspect_exec(exec_id)
    with pytest.raises(ProviderError):
        again.start_exec(exec_id)
    with pytest.raises(ConflictError):
        again.create_exec(container, job)
    assert len(service.calls) == int(cause in ("lost", "abandoned"))
    if cause == "image":
        with pytest.raises(ConflictError):
            again.stop_container(container)
        assert not service.deleted
    else:
        again.stop_container(container)
        assert service.deleted == [container]


@asynccontextmanager
async def stack(root: Path, policy, client):
    server, peer, pin = tls_pair(root / "tls")
    gpu = replace(
        CPU, runtime="openshell-gpu", gpus=policy.check_inventory(), worker_id="gpu-worker", target_id="gpu",
    )
    binding = WorkerBinding(
        worker_id=gpu.worker_id, scope=gpu.scope, target_id=gpu.target_id, certificate_sha256=pin,
        gpu_devices=tuple(policy.gpu_devices.items()),
    )
    host = HostWorkerListener(HOST, 0, workers=(binding,), ssl_context=server, request_timeout_seconds=60)
    state = root / "worker"
    runtime = OpenShellGpuRuntime(policy=policy, state_dir=state, client=client)
    worker = ExecutionWorker(
        scope=gpu.scope, target_id=gpu.target_id, state_dir=state, runtime=runtime, launch_policy=policy,
    )
    await worker.start()
    await host.start()
    service = WorkerService(worker, safeguard_interval_seconds=0.1)
    connection = WorkerConnection(gpu, HOST, host.bound_port, ssl_context=peer, dispatch=service.dispatch)
    stop = asyncio.Event()
    task = asyncio.create_task(service.run(connection, stop))
    try:
        await host.wait_for_worker(gpu.worker_id, timeout_seconds=3)
        scripts = GpuExecution(host, gpu.scope, policy.script_root, policy.script_image, openshell=True)
        try:
            yield scripts, worker, host, gpu
        finally:
            await scripts.close()
    finally:
        stop.set()
        await asyncio.wait_for(task, 5)
        await service.close()
        await host.close()
        await worker.shutdown()


def test_managed_jobs_through_registered_worker(stub, tmp_path):
    policy, profile, service = stub

    async def scenario():
        async with stack(tmp_path, policy, service.client) as (_, _, host, gpu):
            controller = await asyncio.to_thread(
                registered_controller, host, gpu, tmp_path / "controller", pin_registration=True,
            )
            key = ProjectKey(scope=gpu.scope, target_id=gpu.target_id, plan_id="plan", project_id="project")
            project = await controller.prepare_project(ProjectSpec(
                key=key, container=profile, execution_budget_group="group", execution_budget_seconds=600,
            ))
            assert (await controller.get_project(project)).state == ProjectState.READY
            for name in ("train", "evaluate"):
                execution = ExecutionRef(
                    plan_id=key.plan_id, project_id=key.project_id, run_id="run", job_id=name,
                )
                job = JobSpec(
                    key=JobKey(scope=gpu.scope, target_id=gpu.target_id, execution=execution),
                    submission_key=name, container=operation(profile, name),
                )
                handle = await controller.submit(job)
                while not (snapshot := await controller.get(handle)).state.terminal:
                    await asyncio.sleep(0.05)
                assert snapshot.state == JobState.SUCCEEDED and snapshot.exit_code == 0
                assert await controller.submit(job) == handle
            assert (await controller.close_project(project)).state == ProjectState.CLOSED
            assert len(service.created) == len(service.deleted) == 1
            assert [req.command[3] for req in service.calls] == [
                "/khai/jobs/train/job.json", "/khai/jobs/evaluate/job.json",
            ]

    asyncio.run(asyncio.wait_for(scenario(), 10))


@pytest.mark.parametrize("mode", ["success", "lost", "cancel"])
def test_private_script_through_registered_worker(stub, tmp_path, mode):
    policy, _, service = stub

    async def scenario():
        async with stack(tmp_path, policy, service.client) as (scripts, worker, _, _):
            await scripts.prepare("alice", "gpu-worker", 3, 120, ())
            service.stopped.clear()
            service.started.clear()
            service.disconnected = mode == "lost"
            service.block = mode == "cancel"
            task = asyncio.create_task(scripts.run("alice", "python", "print('private')", 30, (), None))
            if mode == "cancel":
                assert await asyncio.to_thread(service.started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif mode == "lost":
                with pytest.raises(ProviderError):
                    await task
                assert any(e.snapshot.state == JobState.UNKNOWN for e in worker.journal.entries())
            else:
                result = await task
                assert result["cleanup"] == "confirmed" and result["stdout"] == "script output"
            assert len(service.created) == len(service.deleted) == len(service.calls) == 2
            assert service.current is None
            spec = service.created[-1].spec
            docker = spec.template.driver_config["docker"]
            assert list(docker["cdi_devices"]) == ["nvidia.com/gpu=" + DEVICES["3"]]
            assert docker["mounts"][0]["size_bytes"] == 2 * 1024**3
            assert spec.resource_requirements.gpu.count == 1 and spec.template.image == SCRIPT
            assert service.calls[-1].workdir == "/sandbox/work"
            assert "print('private')" not in str(service.calls[-1])

    asyncio.run(scenario())


@pytest.mark.gpu
@pytest.mark.skipif(
    not os.getenv("KHAI_TEST_OPENSHELL_GPU_IMAGE"), reason="requires live OpenShell GPU worker",
)
def test_live_gpu_script(tmp_path):
    """Opt in only on an exclusive worker and use the exact physical UUID to authorize."""
    index, device = os.environ["KHAI_TEST_GPU_INDEX"], os.environ["KHAI_TEST_GPU_UUID"]
    policy = OpenShellGpuLaunchPolicy(
        gpu_devices={index: device}, script_root=tmp_path / "scripts",
        script_image=os.environ["KHAI_TEST_OPENSHELL_GPU_IMAGE"],
    )

    async def scenario():
        async with stack(tmp_path, policy, None) as (scripts, _, _, _):
            await scripts.prepare("alice", "gpu-worker", int(index), 120, ())
            result = await scripts.run(
                "alice", "python", "import torch; print(torch.ones(3, device='cuda').sum().item())",
                30, (), None,
            )
            assert result["cleanup"] == "confirmed" and result["stdout"].strip() == "3.0"
            # Exercise the supervisor with a live leader and a descendant holding the pipes.
            timed = await scripts.run(
                "alice", "python",
                "import subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "print('started', flush=True)\n"
                "time.sleep(60)\n",
                3, (), None,
            )
            assert timed["stdout"].strip() == "started"
            assert timed["stopped"] == "timeout" and timed["exit_code"] is None
            assert timed["cleanup"] == "confirmed"

    asyncio.run(scenario())
