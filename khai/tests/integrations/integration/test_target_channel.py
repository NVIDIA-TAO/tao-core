# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real loopback WSS traffic between a pinned OpenShell target and its gateway."""

import asyncio
import base64
import hashlib
import logging
from contextlib import ExitStack
from dataclasses import replace

import pytest

from khai.core.contracts.jobs import job_handle
from khai.core.contracts.targets import WIRE_SCHEMA
from khai.core.contracts.worker_channels import GpuInfo
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.cpu_jobs import CPU_CREDENTIAL
from khai.integrations.compute.object_url_messages import CredentialRequest, ObjectAccess, ObjectUrlRequest
from khai.integrations.compute.target_jobs import target_requests
from khai.integrations.compute.target_session import TargetFrame, TargetTransfer, worker_exchange
from khai.tests.integrations.integration.test_cpu_channel import (
    CPU,
    HOST,
    IMAGE,
    _binding,
    _connected,
    _no_dispatch,
    tls_pair,
)

_WORKER = replace(CPU, runtime="openshell-target")
_GPU = GpuInfo(index=2, uuid="GPU-11111111-1111-1111-1111-111111111111", name="H100")
_SHARED = (
    replace(CPU, target_images=(IMAGE,)),
    replace(CPU, runtime="openshell-gpu", gpus=(_GPU,), target_images=(IMAGE,)),
)
_MESSAGE = {
    "schema": WIRE_SCHEMA, "job_id": "a"*32, "device": None, "image": IMAGE,
    "timeout_seconds": 30, "interpreter": "python", "script": "print('private target')",
    "argv": [], "inputs": [], "artifacts": [],
}


def test_streams_only_verified_files_for_the_exact_live_job(tmp_path, caplog):
    server, client, pin = tls_pair(tmp_path)
    inputs, work, staging = (tmp_path / name for name in ("inputs", "work", "staging"))
    for folder in inputs, work, staging:
        folder.mkdir(mode=0o700)
    contents = {"model/weights": b"private asset" * 92000, "empty": b""}
    files, entries = {}, []
    for i, (name, content) in enumerate(contents.items()):
        files[name] = tmp_path / str(i)
        files[name].write_bytes(content)
        entries.append({"name": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    message = dict(_MESSAGE, inputs=entries, artifacts=["out/data", "empty"], script="\t" * 199999)
    transfer = TargetTransfer(message, files, staging)
    handle = job_handle(target_requests(_WORKER, message, transfer.digest)[1])
    frame = TargetFrame(request_id="command", digest=transfer.digest, stream="command")

    async def scenario():
        binding = replace(_binding(pin), target_worker=True)
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(binding,))
        await listener.start()
        try:
            async with _connected(listener, client, _WORKER) as worker:
                for wrong in (
                    replace(handle, request_digest="0" * 64),
                    replace(handle, key=replace(handle.key, target_id="other")),
                    replace(handle, key=replace(handle.key, scope=replace(handle.key.scope, user_id="next"))),
                ):
                    with pytest.raises(ValidationError), listener.target_command(_WORKER, wrong, transfer):
                        pytest.fail("Unexpected job accepted")
                with listener.target_command(_WORKER, handle, transfer):
                    denied = await worker.resolve_credential(
                        CredentialRequest(request_id="private", job=handle, name=CPU_CREDENTIAL),
                    )
                    assert denied.error.code == "credential_not_served"
                    denied = await worker.resolve_object_url(ObjectUrlRequest(
                        request_id="url", job=handle, url="s3://bucket/private", access=ObjectAccess.READ,
                    ))
                    assert denied.error.code == "object_urls_unsupported"
                    with pytest.raises(ProviderError):
                        await worker.target_frame(replace(frame, digest="0"*64))
                    exchange = worker_exchange(worker.target_frame)
                    staged = await asyncio.to_thread(exchange.stage, transfer.digest, inputs)
                    assert staged == message
                    assert all((inputs / name).read_bytes() == data for name, data in contents.items())
                    (work / "out").mkdir()
                    (work / "out/data").write_bytes(contents["model/weights"][::-1])
                    (work / "empty").touch()
                    (work / "undeclared").write_text("private extra")
                    result = {
                        "exit_code": 0, "stopped": None, "truncated": False, "stdout": "private sample",
                        "stderr": "", "stdout_bytes": 14, "stderr_bytes": 0,
                    }
                    with pytest.raises(ProviderError):
                        transfer.finish()
                    await asyncio.to_thread(exchange.publish, transfer.digest, staged, result, work)
                    reply = transfer.finish()
                    assert reply["cleanup"] == "confirmed" and reply["stdout"] == result["stdout"]
                    assert [item["name"] for item in reply["artifacts"]] == ["empty", "out/data"]
                    assert (staging / "out/data").read_bytes() == contents["model/weights"][::-1]
                    assert not (staging / "empty").read_bytes() and not (staging / "undeclared").exists()
                with pytest.raises(ProviderError):
                    await worker.target_frame(frame)
                with pytest.raises(ValidationError), listener.target_command(_WORKER, handle, transfer):
                    pytest.fail("Expired transfer reused")
        finally:
            await listener.close()

    with caplog.at_level(logging.INFO):
        asyncio.run(asyncio.wait_for(scenario(), 15))
    for secret in ("private asset", "private sample", str(inputs)):
        assert secret not in caplog.text and base64.b64encode(secret.encode()).decode() not in caplog.text


@pytest.mark.parametrize("peer", [_WORKER, *_SHARED])
def test_target_ticket_cannot_be_used_after_reconnect_even_with_same_identity(tmp_path, peer):
    server, client, pin = tls_pair(tmp_path)
    transfer = TargetTransfer(_MESSAGE, {}, tmp_path)
    handle = job_handle(target_requests(peer, _MESSAGE, transfer.digest)[1])
    frame = TargetFrame(request_id="test", digest=transfer.digest, stream="command")

    async def scenario():
        binding = replace(
            _binding(pin), target_worker=peer.runtime == "openshell-target", target_images=peer.target_images,
            gpu_devices=tuple((str(g.index), g.uuid) for g in peer.gpus),
        )
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(binding,))
        await listener.start()
        try:
            with ExitStack() as pending:
                async with _connected(listener, client, peer):
                    pending.enter_context(listener.target_command(peer, handle, transfer))
                async with _connected(listener, client, peer) as worker:
                    with pytest.raises(ProviderError) as error:
                        await worker.target_frame(frame)
                    assert error.value.code == "target_stream_rejected"
        finally:
            await listener.close()

    asyncio.run(asyncio.wait_for(scenario(), 10))


def test_target_enrollment_pins_runtime_and_physical_devices(tmp_path):
    server, client, pin = tls_pair(tmp_path)
    gpu = _GPU
    worker = replace(_WORKER, gpus=(gpu,))
    with pytest.raises(ValidationError):
        replace(_binding(pin), certificate_sha256=None, target_worker=True)

    async def scenario():
        binding = replace(_binding(pin), target_worker=True, gpu_devices=(("2", gpu.uuid),))
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(binding,))
        await listener.start()
        try:
            for invalid in (
                CPU, _WORKER, replace(worker, runtime="openshell-gpu"),
                replace(worker, gpus=(replace(gpu, index=1),)),
            ):
                connection = WorkerConnection(
                    invalid, HOST, listener.bound_port, dispatch=_no_dispatch, ssl_context=client,
                )
                with pytest.raises(ProviderError) as refusal:
                    await asyncio.wait_for(connection._connect_and_serve(), 3)
                assert refusal.value.info.details["reason_code"] == "worker_binding_mismatch"
            async with _connected(listener, client, worker):
                assert listener.workers() == (worker,)
        finally:
            await listener.close()

    asyncio.run(asyncio.wait_for(scenario(), 10))


@pytest.mark.parametrize("peer", _SHARED)
def test_shared_target_enrollment_needs_exact_matching_pins(tmp_path, peer):
    server, client, pin = tls_pair(tmp_path)
    other = "other@sha256:" + "b" * 64
    binding = replace(
        _binding(pin), target_images=(IMAGE,), gpu_devices=tuple((str(g.index), g.uuid) for g in peer.gpus),
    )
    with pytest.raises(ValidationError):
        replace(binding, certificate_sha256=None)
    with pytest.raises(ValidationError):
        replace(binding, target_worker=True)
    with pytest.raises(ValidationError):
        replace(binding, target_images=("untrusted:latest",))

    async def scenario():
        for grant in ((), (IMAGE,)):
            listener = HostWorkerListener(
                HOST, 0, ssl_context=server, workers=(replace(binding, target_images=grant),),
            )
            await listener.start()
            try:
                if not grant:
                    with pytest.raises(ValidationError):
                        listener.for_targets((peer.worker_id,))
                for claim in ((), (IMAGE,), (other,), (IMAGE, other)):
                    registration = replace(peer, target_images=claim)
                    if claim == grant:
                        async with _connected(listener, client, registration):
                            assert listener.workers() == (registration,)
                        continue
                    connection = WorkerConnection(
                        registration, HOST, listener.bound_port, dispatch=_no_dispatch, ssl_context=client,
                    )
                    with pytest.raises(ProviderError) as error:
                        await asyncio.wait_for(connection._connect_and_serve(), 3)
                    assert error.value.info.details["reason_code"] == "worker_binding_mismatch"
                    assert not listener.workers()
            finally:
                await listener.close()

    asyncio.run(asyncio.wait_for(scenario(), 15))
