# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Path C CPU lifecycle with real worker journals, mTLS and SDK, simulating only the service."""

import asyncio
import base64
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import Mock

import pytest

from khai.core.contracts.jobs import JobState
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding, WorkerConnection
from khai.integrations.compute.cpu_jobs import CPU_CREDENTIAL, cpu_requests
from khai.integrations.compute.cpu_session import worker_exchange
from khai.integrations.compute.workers.entrypoint import ExecutionWorker
from khai.integrations.compute.workers.openshell import OpenShellLaunchPolicy, OpenShellRuntime
from khai.integrations.compute.workers.service import WorkerService
from khai.integrations.sandbox.cpu import CpuExecution
from khai.tests.integrations.integration.test_cpu_channel import CPU, HOST, IMAGE, tls_pair

sdk = pytest.importorskip("openshell")
wire = pytest.importorskip("openshell._proto.openshell_pb2")
policies = pytest.importorskip("openshell._proto.sandbox_pb2")
grpc = pytest.importorskip("grpc")


class Missing(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.NOT_FOUND


class Service:
    """SDK RPC double. The caller cannot bypass SDK serialization, validation or stream parsing."""

    def __init__(self):
        self.client = object.__new__(sdk.SandboxClient)
        self.client._timeout = 3
        self.client._stub = self
        self.client._owner_of = Mock(return_value="")
        self.client.close = Mock()
        self.current = None
        self.created = []
        self.deleted = []
        self.calls = []
        self.probes = 0
        self.code = 0
        self.output = b'hello\n{"exit_code":42}\n'
        self.disconnected = False
        self.block = False
        self.stopped = threading.Event()
        self.started = threading.Event()
        self.fail_delete = False
        self.fail_probe = False
        self.admitted = True
        self.policy_source = policies.POLICY_SOURCE_SANDBOX

    def Health(self, request, timeout):
        return wire.HealthResponse(status=wire.SERVICE_STATUS_HEALTHY)

    def CreateSandbox(self, request, timeout):
        assert self.current is None
        assert re.fullmatch(r"[a-z][a-z0-9-]{0,17}[a-z0-9]", request.name)
        assert all(len(value) <= 63 for value in request.labels.values())
        self.created.append(request)
        sandbox = wire.Sandbox(spec=request.spec)
        sandbox.metadata.id = f"cpu-{len(self.created)}"
        sandbox.metadata.name = request.name
        sandbox.metadata.workspace = request.workspace_scope.workspace
        sandbox.metadata.labels.update(request.labels)
        sandbox.status.phase = wire.SANDBOX_PHASE_READY
        sandbox.status.current_policy_version = 1
        self.probes = 0
        self.current = sandbox
        return wire.SandboxResponse(sandbox=sandbox)

    def GetSandbox(self, request, timeout):
        if self.current is None:
            raise Missing
        assert request.name == self.current.metadata.name
        return wire.SandboxResponse(sandbox=self.current)

    def GetSandboxConfig(self, request, timeout):
        assert request.name == self.current.metadata.name
        return policies.GetSandboxConfigResponse(
            workspace=self.current.metadata.workspace, version=1, policy=self.current.spec.policy,
            configuration_admitted=self.admitted, policy_source=self.policy_source,
        )

    def GetSandboxPolicyStatus(self, request, timeout):
        assert request.sandbox == self.current.metadata.name
        reply = wire.GetSandboxPolicyStatusResponse(active_version=1)
        reply.revision.version = 1
        reply.revision.status = wire.POLICY_STATUS_LOADED
        return reply

    def DeleteSandbox(self, request, timeout):
        if self.fail_delete:
            raise RuntimeError("private service error")
        assert request.name == self.current.metadata.name
        self.deleted.append(self.current.metadata.id)
        self.current = None
        self.stopped.set()
        return wire.DeleteSandboxResponse(sandbox_id=self.deleted[-1], outcome=1)

    def ExecSandbox(self, request, timeout):
        assert request.sandbox == self.current.metadata.name
        assert request.workdir == "/sandbox" and request.no_login_shell
        assert not request.environment
        if self.probes < 2:
            self.probes += 1
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=int(self.fail_probe)))
            return
        self.calls.append(request)
        self.started.set()
        if self.block:
            assert self.stopped.wait(8)
            return
        yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=self.output))
        yield wire.ExecSandboxEvent(stderr=wire.ExecSandboxStderr(data=b"diagnostics"))
        if not self.disconnected:
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=self.code))


@asynccontextmanager
async def stack(root, client, image=IMAGE, *, session=False):
    server, peer, pin = tls_pair(root / "tls")
    binding = WorkerBinding(
        worker_id=CPU.worker_id, scope=CPU.scope, target_id=CPU.target_id, certificate_sha256=pin
    )
    host = HostWorkerListener(HOST, 0, workers=(binding,), ssl_context=server, request_timeout_seconds=60)
    state = root / "worker"
    runtime = OpenShellRuntime(image=image, state_dir=state, client=client)
    worker = ExecutionWorker(
        scope=CPU.scope, target_id=CPU.target_id, state_dir=state, runtime=runtime,
        launch_policy=OpenShellLaunchPolicy(image=image), forward_output=False,
    )
    await worker.start()
    await host.start()
    service = WorkerService(worker, safeguard_interval_seconds=0.1)
    connection = WorkerConnection(CPU, HOST, host.bound_port, ssl_context=peer, dispatch=service.dispatch)
    worker.credentials = connection.resolve_credential
    runtime.bind_session(worker_exchange(connection.session_frame))
    stop = asyncio.Event()
    task = asyncio.create_task(service.run(connection, stop))
    try:
        await host.wait_for_worker(CPU.worker_id, timeout_seconds=3)
        if session:
            from khai.integrations.sandbox.cpu import CpuSession

            yield CpuSession(host, root / "gateway", image), worker
        else:
            yield CpuExecution(host, root / "gateway", image), worker
    finally:
        stop.set()
        await asyncio.wait_for(task, 5)
        await service.close()
        await host.close()
        await worker.shutdown()


def test_cpu_worker_refuses_exclusive_gpu_checks_and_workflow_image_pulls(tmp_path):
    service = Service()
    runtime = OpenShellRuntime(image=IMAGE, state_dir=tmp_path, client=service.client)
    try:
        runtime.check_gpus_free(())
        with pytest.raises(CapabilityError) as error:
            runtime.check_gpus_free(("0",))
        assert error.value.code == "invalid_gpu_devices"
        with pytest.raises(CapabilityError) as error:
            runtime.fetch_image(IMAGE)
        assert error.value.code == "image_pull_unsupported"
        assert not service.created
    finally:
        runtime.close()


def test_path_c_scripts_and_literal_argv_keep_separate_results_and_delete(tmp_path, caplog):
    service = Service()

    async def scenario():
        async with stack(tmp_path, service.client) as (cpu, worker):
            for language, script, code in [("python", "print('private-source')", 0), ("bash", "exit 7", 7)]:
                service.code = code
                result = await cpu.run("session", language, script, 10)
                assert result["cleanup"] == "confirmed" and result["exit_code"] == code
                assert result["stdout"] == service.output.decode()
                assert result["stderr"] == "diagnostics"
                assert service.calls[-1].stdin == script.encode()
                assert script not in str(service.calls[-1].command)
                assert service.current is None
            service.code = 0
            service.output = b"a" * 16000 + b"last"
            args = ("printf", "%s", "$HOME", "a b", "&&", "literal")
            result = await cpu.run_argv("session", args, 10)
            assert tuple(service.calls[-1].command[-len(args):]) == args
            assert result["truncated"] and result["stdout"].endswith("last")
            assert service.deleted == ["cpu-1", "cpu-2", "cpu-3"]
            assert len({req.name for req in service.created}) == 3
            assert not cpu._listener._commands
            await cpu.close()
            with pytest.raises(ProviderError, match="unavailable"):
                await cpu.run("session", "python", "pass", 5)

    asyncio.run(scenario())
    assert "private-source" not in caplog.text and "diagnostics" not in caplog.text
    for file in tmp_path.rglob("*.sqlite*"):
        assert b"private-source" not in file.read_bytes()


@pytest.mark.parametrize("case", ["lost-stream", "cancel", "timeout", "failed-probe"])
def test_uncertain_work_never_replayed_and_cleanup_waits_for_deletion(tmp_path, case):
    service = Service()
    service.disconnected = case == "lost-stream"
    service.block = case in ("cancel", "timeout")
    service.fail_probe = case == "failed-probe"

    async def scenario():
        async with stack(tmp_path, service.client) as (cpu, worker):
            task = asyncio.create_task(cpu.run("owner", "python", "print(42)", 1 if service.block else 10))
            if case == "cancel":
                assert await asyncio.to_thread(service.started.wait, 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif case == "timeout":
                result = await task
                assert result["stopped"] == "timeout" and result["cleanup"] == "confirmed"
            else:
                with pytest.raises(ProviderError):
                    await task
            assert service.deleted == ["cpu-1"]
            assert len(service.calls) == int(not service.fail_probe)
            if service.disconnected:
                assert worker.journal.entries()[0].snapshot.state == JobState.UNKNOWN

    asyncio.run(scenario())


def prepared(root, service):
    runtime = OpenShellRuntime(image=IMAGE, state_dir=root, client=service.client)
    project, job, raw = cpu_requests(CPU, IMAGE, "script-id", interpreter="python", script="pass")
    sandbox_id = runtime.create_container(project.container, "khai-project-123", {"khai.project": "123"})
    private = {CPU_CREDENTIAL: base64.b64encode(raw).decode("ascii")}
    return runtime, sandbox_id, job.container, private


def test_compact_sandbox_identity_survives_restart_and_rejects_substitution(tmp_path):
    service = Service()
    runtime = OpenShellRuntime(image=IMAGE, state_dir=tmp_path, client=service.client)
    project, _, _ = cpu_requests(CPU, IMAGE, "script-id", interpreter="python", script="pass")
    # Only the final bit differs. Truncating either digest would hide a substitution.
    labels = {"khai.project": "ab" * 31 + "00", "khai.profile": "ab" * 31 + "01", "role": "cpu"}
    sandbox_id = runtime.create_container(project.container, "khai-project-123", labels)
    metadata = service.current.metadata
    assert re.fullmatch(r"kh-[a-z2-7]{16}", metadata.name)
    assert metadata.labels["role"] == "cpu"
    for key in ("khai.project", "khai.profile"):
        encoded = metadata.labels[key]
        assert re.fullmatch(r"[a-z2-7]{52}", encoded)
        assert base64.b32decode(encoded.upper() + "====").hex() == labels[key]

    recovered = OpenShellRuntime(image=IMAGE, state_dir=tmp_path, client=service.client)
    observed = recovered.inspect_container(sandbox_id)
    assert all(observed.labels[key] == value for key, value in labels.items())
    metadata.labels["khai.project"] = metadata.labels["khai.profile"]
    with pytest.raises(ConflictError, match="identity changed"):
        recovered.inspect_container(sandbox_id)
    with pytest.raises(ConflictError, match="identity changed"):
        recovered.stop_container(sandbox_id)
    assert not service.deleted


@pytest.mark.parametrize(
    "change",
    ["policy", "admission", "global", "command", "image", "provider", "labels", "id", "restart", "limits"],
)
def test_worker_rechecks_identity_and_effective_policy_at_dispatch(tmp_path, change):
    service = Service()
    runtime, sandbox_id, job, payload = prepared(tmp_path, service)
    operation = runtime.create_exec(sandbox_id, job, payload)
    sandbox = service.current
    if change == "policy":
        sandbox.spec.policy.landlock.compatibility = "best_effort"
    elif change == "admission":
        service.admitted = False
    elif change == "global":
        service.policy_source = policies.POLICY_SOURCE_GLOBAL
    elif change == "command":
        sandbox.spec.command.append("injected")
    elif change == "restart":
        sandbox.status.restart_count = 1
    elif change == "provider":
        sandbox.spec.providers.append("unapproved")
    elif change == "image":
        sandbox.spec.template.image = "other"
    elif change == "limits":
        sandbox.spec.template.resources.Clear()
    elif change == "labels":
        sandbox.metadata.labels.clear()
    else:
        sandbox.metadata.id = "replacement"
    with pytest.raises(ProviderError) as exc:
        list(runtime.start_exec(operation))
    assert exc.value.code == "exec_evidence_lost"
    assert not service.calls
    if change in ("image", "labels", "id"):
        with pytest.raises(ConflictError):
            runtime.stop_container(sandbox_id)
        assert not service.deleted


@pytest.mark.parametrize("completed", [False, True])
def test_restart_recovers_only_confirmed_terminal_facts(tmp_path, completed):
    service = Service()
    runtime, sandbox_id, spec, payload = prepared(tmp_path, service)
    assert service.current.spec.policy.landlock.compatibility == "hard_requirement"
    assert not service.current.spec.policy.network_policies and not service.current.spec.providers
    assert not service.current.spec.template.driver_config
    assert not service.current.spec.resource_requirements.gpu.count
    with pytest.raises(ValidationError):
        runtime.create_exec(sandbox_id, spec, {CPU_CREDENTIAL: "invalid!"})
    with pytest.raises(ValidationError):
        runtime.create_exec(sandbox_id, replace(spec, environment={"PATH": "/bad"}), payload)
    with pytest.raises(CapabilityError):
        runtime.check_prerequisites(("0",))
    operation = runtime.create_exec(sandbox_id, spec, payload)
    stream = runtime.start_exec(operation)
    if completed:
        assert json.loads(next(stream))["exit_code"] == 0
        assert list(stream) == []
    again = OpenShellRuntime(image=IMAGE, state_dir=tmp_path, client=service.client)
    assert again.inspect_container(sandbox_id).container_id == sandbox_id
    if completed:
        assert again.inspect_exec(operation).exit_code == 0
    else:
        with pytest.raises(ProviderError) as exc:
            again.inspect_exec(operation)
        assert exc.value.code == "exec_evidence_lost"
    with pytest.raises(ProviderError):
        again.start_exec(operation)
    with pytest.raises(ConflictError):
        again.create_exec(sandbox_id, spec, payload)
    service.fail_delete = True
    with pytest.raises(ProviderError) as exc:
        again.stop_container(sandbox_id)
    assert exc.value.code == "openshell_cleanup_pending" and "private service" not in str(exc.value)
    assert again.inspect_container(sandbox_id).running
    again.forget_removed(["khai-project-123"])
    assert again.inspect_container(sandbox_id).running
    service.fail_delete = False
    again.remove_container(sandbox_id)
    assert again.inspect_container(sandbox_id) is None
    again.forget_removed(["khai-project-123"])
    assert again._lookup(sandbox_id) is None
    assert len(service.calls) == int(completed)


@pytest.mark.skipif(
    not os.getenv("KHAI_TEST_OPENSHELL_CPU_IMAGE"), reason="requires live OpenShell CPU image"
)
def test_live_worker(tmp_path):
    """Run with a cached operator-approved CPU image on a dedicated local OpenShell service."""

    async def scenario():
        async with stack(tmp_path, None, os.environ["KHAI_TEST_OPENSHELL_CPU_IMAGE"]) as (cpu, _):
            result = await cpu.run("owner", "python", "open('local','w').write('hello'); print(123)", 10)
            assert result["exit_code"] == 0 and result["stdout"].strip() == "123"
            assert result["cleanup"] == "confirmed"
            result = await cpu.run("owner", "bash", "test ! -e local && echo isolated", 10)
            assert result["exit_code"] == 0 and result["stdout"].strip() == "isolated"
            result = await cpu.run_argv("owner", ("printf", "%s", "$HOME"), 10)
            assert result["stdout"] == "$HOME"

    asyncio.run(scenario())
