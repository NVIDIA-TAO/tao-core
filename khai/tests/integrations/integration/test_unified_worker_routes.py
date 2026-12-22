# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise simultaneous OpenShell worker types on real loopback WebSockets."""

import asyncio
import base64
import json
from contextlib import AsyncExitStack
from dataclasses import replace

import pytest

from khai.core.contracts.compute_projects import ProjectKey, project_handle
from khai.core.contracts.jobs import ObjectTransfer, TransferDirection, job_handle
from khai.core.contracts.targets import WIRE_SCHEMA
from khai.core.contracts.worker_channels import GpuInfo
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.backends.registered import WorkerComputes
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding, WorkerConnection
from khai.integrations.compute.cpu_jobs import CPU_CREDENTIAL, cpu_requests
from khai.integrations.compute.object_part_messages import ObjectPartRequest
from khai.integrations.compute.object_url_messages import CredentialRequest, ObjectAccess
from khai.integrations.compute.relay import GatewayFiles
from khai.integrations.compute.target_jobs import target_requests
from khai.integrations.compute.target_session import TargetFrame, TargetTransfer
from khai.integrations.compute.transport import RequestNotSentError
from khai.integrations.sandbox.cpu import CpuSession
from khai.integrations.sandbox.gpu import GpuExecution
from khai.integrations.sandbox.worker_inventory import load_inventory
from khai.tests.integrations.integration.test_cpu_channel import (
    CPU,
    HOST,
    IMAGE,
    _connected,
    _no_dispatch,
    client_identity,
    tls_pair,
)
from khai.tests.integrations.unit.test_worker_connections import (
    SERVED_KEY,
    Jobs,
    SigningAuthority,
    credential_request,
    object_url_request,
    sent_job,
)


def _gpu(name, digit, model="H100", runtime="openshell-gpu"):
    uuid = "GPU-" + "-".join(digit * n for n in (8, 4, 4, 4, 12))
    return replace(
        CPU, worker_id=name, target_id="machine-" + name, runtime=runtime,
        gpus=(GpuInfo(index=2, name=model, uuid=uuid),),
    )


_SCRIPT = _gpu("pytorch", "1")
_SECOND_GPU = _gpu("second-gpu", "2", model="A100")
_TARGET = _gpu("target", "3", runtime="openshell-target")
_PEERS = (CPU, _SCRIPT, _SECOND_GPU, _TARGET)


def _binding(peer, pin):
    return WorkerBinding(
        worker_id=peer.worker_id, scope=peer.scope, target_id=peer.target_id, certificate_sha256=pin,
        trusted_ws=pin is None,
        gpu_devices=tuple((str(g.index), g.uuid) for g in peer.gpus),
        target_worker=peer.runtime == "openshell-target", target_images=peer.target_images,
    )


def _inventory(root, *, trusted_ws=False):
    if trusted_ws:
        bindings = tuple(_binding(peer, None) for peer in _PEERS)
        return HostWorkerListener(HOST, 0, workers=bindings), {peer: (None, None) for peer in _PEERS}
    server, client, pin = tls_pair(root, other_clients=tuple(w.worker_id for w in _PEERS[1:]))
    identities = {CPU: (client, pin)}
    identities.update({peer: client_identity(root, peer.worker_id) for peer in _PEERS[1:]})
    bindings = tuple(_binding(peer, identities[peer][1]) for peer in _PEERS)
    return HostWorkerListener(HOST, 0, ssl_context=server, workers=bindings), identities


def _request(peer):
    return WorkerRequest(
        request_id=peer.worker_id, action=WorkerAction.LOOKUP_PROJECT,
        project_key=ProjectKey(scope=peer.scope, target_id=peer.target_id, plan_id="p", project_id="q"),
    )


@pytest.mark.parametrize("trusted_ws", [True, False], ids=["ws", "mtls"])
def test_distinct_routes_and_private_payloads_share_one_listener(tmp_path, trusted_ws):
    host, identities = _inventory(tmp_path / "tls", trusted_ws=trusted_ws)
    views = {peer: host.for_workers((peer.worker_id,)) for peer in _PEERS}
    gpu_workers = host.for_workers((_SECOND_GPU.worker_id, _SCRIPT.worker_id))
    with pytest.raises(ValidationError):
        WorkerComputes(gpu_workers, tmp_path / "gpu_workers")
    gpu = GpuExecution(views[_SCRIPT], CPU.scope, tmp_path / "gpu", IMAGE, openshell=True)
    cpu = CpuSession(views[CPU], tmp_path / "cpu", IMAGE)
    calls = []

    async def scenario():
        async with AsyncExitStack() as stack:
            await host.start()
            stack.push_async_callback(host.close)
            clients = {}

            async def connect(peer):
                async def dispatch(command):
                    calls.append((peer.worker_id, command.request_id))
                    return WorkerReply(request_id=command.request_id, action=command.action)

                clients[peer] = await stack.enter_async_context(
                    _connected(host, identities[peer][0], peer, dispatch=dispatch),
                )

            # The target advertises the same GPU name and index as the experimental worker.
            # Neither it nor a CPU worker can satisfy a pending GPU request.
            waiting = asyncio.create_task(gpu_workers.wait_for_any_worker(timeout_seconds=3))
            await connect(_TARGET)
            await connect(CPU)
            assert not waiting.done() and not gpu_workers.workers() and not gpu.inventory()["workers"]
            with pytest.raises(ProviderError) as unavailable:
                await gpu_workers.wait_for_any_worker(timeout_seconds=0.01)
            assert unavailable.value.code == "worker_connection_unavailable"
            await connect(_SCRIPT)
            await connect(_SECOND_GPU)
            assert await waiting == _SCRIPT
            assert host.workers() == (_TARGET, CPU, _SCRIPT, _SECOND_GPU)
            assert gpu_workers.workers() == (_SCRIPT, _SECOND_GPU)
            assert await gpu_workers.wait_for_any_worker() == _SCRIPT
            assert await gpu_workers.wait_for_worker(_SECOND_GPU.worker_id) == _SECOND_GPU
            assert cpu._worker() == CPU
            assert [w["worker"] for w in gpu.inventory()["workers"]] == [_SCRIPT.worker_id]
            assert [peer.gpus[0].name for peer in gpu_workers.workers()] == ["H100", "A100"]
            assert views[_TARGET].workers() == (_TARGET,)

            _, spec, payload = cpu_requests(CPU, IMAGE, "private", interpreter="python", script="print(5)")
            handle = job_handle(spec)
            message = {
                "schema": WIRE_SCHEMA, "job_id": "e" * 32, "device": 2, "image": IMAGE,
                "timeout_seconds": 30, "interpreter": "probe", "script": "",
                "argv": [], "inputs": [], "artifacts": [],
            }
            transfer = TargetTransfer(message, {}, tmp_path)
            target = job_handle(target_requests(_TARGET, message, transfer.digest)[1])
            frame = TargetFrame(request_id="frame", digest=transfer.digest, stream="command")
            credential = CredentialRequest(request_id="payload", job=handle, name=CPU_CREDENTIAL)
            with (
                views[CPU].cpu_command(CPU, handle, payload),
                views[_TARGET].target_command(_TARGET, target, transfer),
            ):
                replies = await asyncio.gather(
                    clients[CPU].resolve_credential(credential), clients[_TARGET].target_frame(frame),
                    clients[_SECOND_GPU].resolve_credential(credential),
                    clients[_TARGET].resolve_credential(credential),
                    *(views[w].transport(w.worker_id, expected=w).call(_request(w)) for w in _PEERS),
                )
                assert base64.b64decode(replies[0].value, validate=True) == payload
                assert json.loads(base64.b64decode(replies[1].data, validate=True))["message"] == message
                assert all(
                    r.value is None and r.error.code == "worker_binding_mismatch" for r in replies[2:4]
                )
                assert [reply.request_id for reply in replies[4:]] == [w.worker_id for w in _PEERS]
            assert sorted(calls) == sorted((w.worker_id, w.worker_id) for w in _PEERS)
            wrong_peer = gpu_workers.transport(
                _SCRIPT.worker_id, expected=replace(_SCRIPT, instance_id="stale")
            )
            with pytest.raises(RequestNotSentError) as error:
                await wrong_peer.call(_request(_SCRIPT))
            assert error.value.code == "worker_changed"
            with pytest.raises(RequestNotSentError):
                await gpu_workers.transport(_SECOND_GPU.worker_id).call(_request(_TARGET))
            assert len(calls) == len(_PEERS)
            await gpu.close()
            await cpu.close()

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_disallowed_workers_cannot_be_discovered_or_selected_by_id(tmp_path):
    host, _ = _inventory(tmp_path)
    with pytest.raises(ValidationError):
        HostWorkerListener(HOST, 0).for_workers((CPU.worker_id,))
    for invalid in ((), (_SECOND_GPU.worker_id,) * 2, ("missing",), (CPU.worker_id, _SCRIPT.worker_id),
                    (_SECOND_GPU.worker_id, _TARGET.worker_id), [_SECOND_GPU.worker_id]):
        with pytest.raises(ValidationError):
            host.for_workers(invalid)
    gpu_workers = host.for_workers((_SECOND_GPU.worker_id, _SCRIPT.worker_id))
    with pytest.raises(ValidationError):
        WorkerComputes(host.for_workers((_TARGET.worker_id,)), tmp_path)
    with pytest.raises(ValidationError):
        WorkerComputes(gpu_workers, tmp_path, _TARGET.worker_id)
    with pytest.raises(ValidationError):
        gpu_workers.transport(_SECOND_GPU.worker_id, expected=_TARGET)
    with pytest.raises(ValidationError), gpu_workers.cpu_command(CPU, None, b""):
        pytest.fail("CPU command authorized outside the CPU worker view")
    with pytest.raises(ValidationError), gpu_workers.target_command(_TARGET, None, None):
        pytest.fail("Target command authorized outside the target worker view")
    for peer in (_TARGET, CPU):
        for lookup in (gpu_workers.binding, gpu_workers.is_connected, gpu_workers.transport):
            with pytest.raises(ValidationError) as error:
                lookup(peer.worker_id)
            assert error.value.code == "unknown_worker"
        with pytest.raises(ValidationError):
            asyncio.run(gpu_workers.wait_for_worker(peer.worker_id))

    async def close():
        task = asyncio.create_task(gpu_workers.wait_for_any_worker())
        await asyncio.sleep(0)
        await host.close()
        with pytest.raises(ProviderError) as unavailable:
            await asyncio.wait_for(task, 1)
        assert unavailable.value.code == "worker_connection_unavailable"

    asyncio.run(close())


def test_trusted_ws_requires_explicit_uniform_bindings():
    cpu = _binding(CPU, None)
    with pytest.raises(ValidationError):
        replace(cpu, certificate_sha256="a" * 64)
    with pytest.raises(ValidationError):
        replace(cpu, trusted_ws="yes")
    with pytest.raises(ValidationError):
        WorkerConnection(CPU, HOST, 2333, dispatch=_no_dispatch, trusted_ws="yes")
    for options in (
        {"workers": (cpu, replace(_binding(_SECOND_GPU, None), trusted_ws=False, gpu_devices=()))},
        {"workers": (cpu, _binding(_SECOND_GPU, "a" * 64))},
        {"workers": (cpu,), "credentials": ("MODEL_KEY",)},
        {"workers": (cpu,), "object_urls": object()},
        {"workers": (_binding(_SCRIPT, None), _binding(_gpu("another", "1"), None))},
    ):
        with pytest.raises(ValidationError):
            HostWorkerListener(HOST, 0, **options)


def test_trusted_ws_rejects_incorrect_scope_runtime_images_and_devices():
    enrolled = replace(_SCRIPT, target_images=(IMAGE,))
    host = HostWorkerListener(HOST, 0, workers=(_binding(enrolled, None),))

    async def scenario():
        await host.start()
        try:
            for invalid in (
                replace(enrolled, target_id="another"),
                replace(enrolled, scope=replace(enrolled.scope, workspace_id="another")),
                replace(enrolled, worker_id="unknown"),
                replace(enrolled, gpus=(_SECOND_GPU.gpus[0],)),
                replace(enrolled, target_images=()),
                replace(CPU, worker_id=enrolled.worker_id, target_id=enrolled.target_id),
                replace(CPU, worker_id=enrolled.worker_id, target_id=enrolled.target_id, runtime="docker"),
            ):
                rejected = WorkerConnection(
                    invalid, HOST, host.bound_port, dispatch=_no_dispatch,
                    trusted_ws=invalid.runtime != "docker",
                )
                with pytest.raises(ProviderError) as error:
                    await asyncio.wait_for(rejected._connect_and_serve(), 3)
                assert error.value.code == "worker_registration_rejected"
                assert not host.workers()
            async with _connected(host, None, enrolled):
                assert host.workers() == (enrolled,)
        finally:
            await host.close()

    asyncio.run(scenario())


def test_registration_cannot_swap_certificates_or_reuse_physical_gpu(tmp_path):
    host, identities = _inventory(tmp_path)
    with pytest.raises(ValidationError):
        WorkerConnection(
            CPU, HOST, 2333, dispatch=_no_dispatch, ssl_context=identities[CPU][0], trusted_ws=True,
        )
    with pytest.raises(ValidationError):
        HostWorkerListener(HOST, 0, ssl_context=host._ssl_context, workers=(_binding(CPU, None),))

    async def scenario():
        await host.start()
        try:
            wrong_client = WorkerConnection(
                _SECOND_GPU, HOST, host.bound_port, dispatch=_no_dispatch, ssl_context=identities[_TARGET][0],
            )
            with pytest.raises(ProviderError) as refused:
                await asyncio.wait_for(wrong_client._connect_and_serve(), 3)
            assert refused.value.info.details["reason_code"] == "worker_binding_mismatch"
            assert not host.workers()
        finally:
            await host.close()

    asyncio.run(scenario())
    registration = _gpu("another", "a", runtime="openshell-target")
    overlapping = _gpu("uppercase", "A")
    with pytest.raises(ValidationError) as error:
        HostWorkerListener(
            HOST, 0, ssl_context=host._ssl_context,
            workers=(_binding(registration, "a" * 64), _binding(overlapping, "b" * 64)),
        )
    assert error.value.code == "duplicate_worker_binding"


async def _denied(transport, *requests):
    for request in requests:
        with pytest.raises(RequestNotSentError) as refused:
            await transport.call(request)
        assert refused.value.code == "worker_binding_mismatch"


@pytest.mark.parametrize("trusted_ws", [True, False], ids=["ws", "mtls"])
def test_shared_workers_only_dispatch_exact_authorized_targets(tmp_path, trusted_ws):
    cpu, gpu = (replace(peer, target_images=(IMAGE,)) for peer in (CPU, _SCRIPT))
    server = cpu_client = cpu_pin = gpu_client = gpu_pin = None
    if not trusted_ws:
        server, cpu_client, cpu_pin = tls_pair(tmp_path, other_clients=(gpu.worker_id,))
        gpu_client, gpu_pin = client_identity(tmp_path, gpu.worker_id)
    host = HostWorkerListener(
        HOST, 0, ssl_context=server, workers=(_binding(cpu, cpu_pin), _binding(gpu, gpu_pin)),
    )
    targets = host.for_targets((cpu.worker_id, gpu.worker_id))
    regular = {peer: host.for_workers((peer.worker_id,)) for peer in (cpu, gpu)}
    assert targets.runtime is None
    assert all(regular[peer].runtime == peer.runtime for peer in (cpu, gpu))
    with pytest.raises(ValidationError):
        WorkerComputes(targets, tmp_path / "gpu_workers")
    with pytest.raises(ValidationError):
        host.for_workers((cpu.worker_id, gpu.worker_id))
    calls = []

    async def dispatch(request):
        calls.append(request)
        return WorkerReply(
            request_id=request.request_id, action=request.action,
            project_handle=project_handle(request.project_spec) if request.project_spec else None,
            handle=job_handle(request.spec) if request.spec else None,
        )

    async def exercise(peer, owner, other):
        private = targets.transport(peer.worker_id, expected=peer)
        normal = regular[peer].transport(peer.worker_id, expected=peer)
        lookup = _request(peer)
        await _denied(private, lookup)
        assert (await normal.call(lookup)).request_id == peer.worker_id
        message = {
            "schema": WIRE_SCHEMA, "job_id": "b" * 32, "device": 2 if peer.gpus else None, "image": IMAGE,
            "timeout_seconds": 30, "interpreter": "probe" if peer.gpus else "python",
            "script": "" if peer.gpus else "print(1)", "argv": [], "inputs": [], "artifacts": [],
        }
        transfer = TargetTransfer(message, {}, tmp_path)
        with pytest.raises(ValidationError):
            target_requests(peer, dict(message, image="other@sha256:" + "f" * 64), transfer.digest)
        with pytest.raises(ValidationError):
            target_requests(peer, dict(message, device=1), transfer.digest)
        project, job = target_requests(peer, message, transfer.digest)
        handle = job_handle(job)
        prepare = WorkerRequest(
            request_id="prepare", action=WorkerAction.PREPARE_PROJECT, project_spec=project,
        )
        submit = WorkerRequest(request_id="submit", action=WorkerAction.SUBMIT, spec=job)
        find_project = replace(lookup, request_id="find", project_key=project.key)
        find_job = WorkerRequest(
            request_id="job", action=WorkerAction.LOOKUP, key=job.key, submission_key=job.submission_key,
        )
        close = WorkerRequest(
            request_id="close", action=WorkerAction.CLOSE_PROJECT, project_handle=project_handle(project),
        )
        read = WorkerRequest(request_id="read", action=WorkerAction.GET, handle=handle)
        requests = (prepare, submit, find_project, find_job, close, read)
        await _denied(private, *requests)
        with pytest.raises(ValidationError), regular[peer].target_command(peer, handle, transfer):
            pytest.fail("Regular route authorized a target transfer")
        with targets.target_command(peer, handle, transfer):
            with pytest.raises(ProviderError), regular[peer].cpu_command(peer, handle, b"invalid"):
                pytest.fail("A target Job received a CPU command credential")
            await _denied(normal, *requests)
            changed = replace(prepare, project_spec=replace(project, execution_budget_seconds=60))
            stripped = replace(submit, spec=replace(job, container=replace(job.container, docker_options={})))
            disguised = replace(prepare, project_spec=replace(project, key=lookup.project_key))
            await _denied(normal, changed, stripped, disguised)
            await _denied(private, changed, stripped, disguised, replace(find_job, submission_key="other"))
            assert (await private.call(prepare)).project_handle == project_handle(project)
            assert (await private.call(submit)).handle == handle
            await private.call(find_project)
            await private.call(find_job)
            frame = TargetFrame(request_id="frame", digest=transfer.digest, stream="command")
            with pytest.raises(ProviderError) as error:
                await other.target_frame(frame)
            assert error.value.code == "target_stream_rejected"
            reply = await owner.target_frame(frame)
            assert json.loads(base64.b64decode(reply.data, validate=True))["message"] == message
            denied = await owner.resolve_credential(
                CredentialRequest(request_id="target-credential", job=handle, name=CPU_CREDENTIAL),
            )
            assert denied.error.code == "credential_not_served"
        await _denied(normal, *requests)
        await _denied(private, *requests)
        assert calls == [lookup, prepare, submit, find_project, find_job]
        calls.clear()

    async def scenario():
        await host.start()
        try:
            async with (
                _connected(host, cpu_client, cpu, dispatch=dispatch) as first,
                _connected(host, gpu_client, gpu, dispatch=dispatch) as second,
            ):
                assert targets.workers() == (cpu, gpu)
                assert regular[cpu].workers() == (cpu,) and regular[gpu].workers() == (gpu,)
                _, job, payload = cpu_requests(cpu, IMAGE, "private", interpreter="python", script="print(5)")
                handle = job_handle(job)
                with pytest.raises(ValidationError), targets.cpu_command(cpu, handle, payload):
                    pytest.fail("A target route opened a CPU session")
                with regular[cpu].cpu_command(cpu, handle, payload):
                    await exercise(cpu, first, second)
                    await exercise(gpu, second, first)
                    response = await first.resolve_credential(
                        CredentialRequest(request_id="cpu-credential", job=handle, name=CPU_CREDENTIAL),
                    )
                    assert base64.b64decode(response.value, validate=True) == payload
        finally:
            await host.close()

    asyncio.run(asyncio.wait_for(scenario(), 15))



@pytest.mark.parametrize("version", ["v1", "v2"])
def test_inventory_requires_a_separate_workflow_worker_for_training(tmp_path, version):
    config = tmp_path / "workers.json"
    workflow = {"runtime": "docker", "target_id": "training-target", "capabilities": ["training"]}
    gpu = {
        "runtime": "openshell-gpu", "target_id": _SCRIPT.target_id, "capabilities": ["pytorch"],
        "gpu_devices": {"2": _SCRIPT.gpus[0].uuid},
    }

    def read(**workers):
        document = {"schema": "khai.workers." + version, "workers": workers, "targets": {}}
        config.write_text(json.dumps(document))
        config.chmod(0o600)
        return load_inventory(tmp_path)

    inventory = read(training=workflow, script=gpu)
    inventory.check_routes(training=True, pytorch=True)
    assert inventory.select("training") == ("training",)
    assert inventory.select("pytorch") == ("script",)
    for extra in ({"capabilities": ["pytorch"]}, {"gpu_devices": {}}, {"certificate_sha256": "b" * 64}):
        with pytest.raises(ValidationError):
            read(training={**workflow, **extra})
    legacy = read(script={**gpu, "capabilities": ["pytorch", "training"]})
    with pytest.raises(ValidationError, match="separate|distinct"):
        legacy.check_routes(training=True, pytorch=True)


def test_workflow_transfer_and_credentials_are_isolated_from_script_workers(tmp_path, monkeypatch):
    workflow = replace(
        CPU, worker_id="flow", target_id="flow-target", runtime="docker",
        gpus=(GpuInfo(index=0, name="A100"),),
    )
    binding = WorkerBinding(
        worker_id=workflow.worker_id, target_id=workflow.target_id,
        scope=workflow.scope, workflow=True, trusted_ws=True,
    )
    second = replace(binding, worker_id="other", target_id="other-target")
    with pytest.raises(ValidationError):
        replace(binding, trusted_ws=False)
    with pytest.raises(ValidationError):
        replace(binding, gpu_devices=(("2", _SCRIPT.gpus[0].uuid),))
    monkeypatch.setenv(SERVED_KEY, "workflow-credential")
    files = GatewayFiles(tmp_path / "relay", spare_bytes=0)
    payload = tmp_path / "inputs.txt"
    payload.write_bytes(b"workflow")
    url = "khai://gateway/khai/steps/one/inputs.txt"
    files.offer({url: payload})
    authority = SigningAuthority()
    jobs = Jobs(sent_job(workflow), sent_job(CPU), sent_job(_SCRIPT))

    def read(peer):
        spec = replace(
            sent_job(peer, name="files"),
            pre_transfers=(ObjectTransfer(direction=TransferDirection.DOWNLOAD, url=url),),
            post_transfers=(),
        )
        handle = job_handle(spec)
        jobs.jobs[handle] = spec
        return ObjectPartRequest(
            request_id="read", job=handle, url=url, access=ObjectAccess.READ, offset=0, size=8,
        )

    host = HostWorkerListener(
        HOST, 0, workers=(binding, second, _binding(CPU, None), _binding(_SCRIPT, None)),
        credentials=(SERVED_KEY,), jobs=jobs, files=files, object_urls=authority,
    )
    training = host.for_workers(("flow", "other"))
    computes = WorkerComputes(training, tmp_path / "jobs", "flow", relay=files)
    assert computes.for_worker("flow")
    with pytest.raises(ValidationError):
        computes.for_worker("other")
    with pytest.raises(ValidationError):
        computes.for_worker(CPU.worker_id)
    with pytest.raises(ValidationError):
        host.for_workers(("flow", CPU.worker_id))

    async def scenario():
        async with AsyncExitStack() as stack:
            await host.start()
            stack.push_async_callback(host.close)
            for peer in (CPU, _SCRIPT):
                client = await stack.enter_async_context(_connected(host, None, peer))
                assert (await client.move_object_part(read(peer))).error.code == "object_parts_unsupported"
                url_reply = await client.resolve_object_url(object_url_request(peer))
                credential = await client.resolve_credential(credential_request(peer))
                assert url_reply.error.code == "object_urls_unsupported"
                assert credential.error.code == "credential_not_served"
                assert not computes.workers()
            assert not authority.seen
            client = await stack.enter_async_context(_connected(host, None, workflow))
            assert computes.workers() == (workflow,)
            assert computes.outdated_workers() == ()
            data = await client.move_object_part(read(workflow))
            assert base64.b64decode(data.data) == payload.read_bytes()
            credential = await client.resolve_credential(credential_request(workflow))
            assert credential.value == "workflow-credential"
            assert (await client.resolve_object_url(object_url_request(workflow))).error is None
            assert authority.seen == [("flow", "object-url:1")]
            denied = await client.resolve_credential(credential_request(_SCRIPT))
            assert denied.error.code == "worker_binding_mismatch"

    asyncio.run(asyncio.wait_for(scenario(), 15))
