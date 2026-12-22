# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mutual TLS, worker enrollment and private CPU commands over real loopback WebSockets."""

import asyncio
import base64
import hashlib
import logging
import shutil
import ssl
import subprocess
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from websockets.asyncio.client import connect

from khai.core.contracts.jobs import job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ProviderError, SchemaVersionError, ValidationError
from khai.integrations.compute.channel import WorkerChannel, rpc_request
from khai.integrations.compute.connections import (
    HostWorkerListener,
    WorkerBinding,
    WorkerConnection,
    listener_tls,
    worker_tls,
)
from khai.integrations.compute.cpu_jobs import (
    CPU_CREDENTIAL,
    MAX_PAYLOAD_BYTES,
    cpu_requests,
    session_requests,
)
from khai.integrations.compute.cpu_session import SessionFrame, SessionTransfer
from khai.integrations.compute.object_url_messages import CredentialRequest, ObjectAccess, ObjectUrlRequest

HOST = "127.0.0.1"
IMAGE = "cpu@sha256:" + "a" * 64
CPU = WorkerRegistration(
    worker_id="cpu-worker",
    instance_id="process-1",
    target_id="cpu",
    scope=AccessScope(user_id="user", workspace_id="workspace"),
    runtime="openshell",
)


def tls_pair(tmp_path: Path, *, other_clients=()) -> tuple[ssl.SSLContext, ssl.SSLContext, str]:
    """Create a disposable CA, distinct loopback server and client identities, and a leaf pin."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("TLS integration checks need the openssl command to create test identities")
    tmp_path.mkdir(parents=True, exist_ok=True)

    def issue(*args: str) -> None:
        subprocess.run([openssl, *args], cwd=tmp_path, capture_output=True, check=True, timeout=10)

    create = ("req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes")
    issue(
        *create,
        "-x509",
        "-days",
        "1",
        "-subj",
        "/CN=KHAI Test CA",
        "-keyout",
        "ca.key",
        "-out",
        "ca.crt",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
    )
    for name in ("gateway", "worker", *other_clients):
        usage = "serverAuth" if name == "gateway" else "clientAuth"
        issue(*create, "-subj", f"/CN={name}", "-keyout", f"{name}.key", "-out", f"{name}.csr")
        ext = f"basicConstraints=critical,CA:FALSE\nextendedKeyUsage={usage}\n"
        if name == "gateway":
            ext += f"subjectAltName=IP:{HOST}\n"
        (tmp_path / "extensions.cnf").write_text(ext, encoding="ascii")
        issue(
            "x509",
            "-req",
            "-days",
            "1",
            "-in",
            f"{name}.csr",
            "-out",
            f"{name}.crt",
            "-CA",
            "ca.crt",
            "-CAkey",
            "ca.key",
            "-CAcreateserial",
            "-extfile",
            "extensions.cnf",
        )
        (tmp_path / f"{name}.key").chmod(0o600)
    ca = tmp_path / "ca.crt"
    server = listener_tls(ca=ca, cert=tmp_path / "gateway.crt", key=tmp_path / "gateway.key")
    return server, *client_identity(tmp_path, "worker")


def client_identity(tmp_path: Path, name: str) -> tuple[ssl.SSLContext, str]:
    """Read one of the test identities signed by tls_pair's disposable CA."""
    cert = tmp_path / f"{name}.crt"
    client = worker_tls(ca=tmp_path / "ca.crt", cert=cert, key=tmp_path / f"{name}.key")
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text(encoding="ascii"))).hexdigest()
    return client, digest


def _binding(pin):
    return WorkerBinding(
        worker_id=CPU.worker_id, scope=CPU.scope, target_id=CPU.target_id, certificate_sha256=pin
    )


async def _no_dispatch(request):
    pytest.fail("These channel tests never submit compute operations")


@asynccontextmanager
async def _connected(listener, tls, registration=CPU, *, dispatch=_no_dispatch):
    client = WorkerConnection(
        registration, HOST, listener.bound_port, ssl_context=tls, dispatch=dispatch,
        trusted_ws=tls is None and registration.runtime != "docker",
    )
    stop = asyncio.Event()
    task = asyncio.create_task(client.run(stop))
    try:
        registered = await listener.wait_for_worker(registration.worker_id, timeout_seconds=3)
        assert registered == registration
        # The gateway publishes presence just before the worker reads its registration reply.
        await asyncio.wait_for(client._serving.wait(), 3)
        yield client
    finally:
        stop.set()
        await asyncio.wait_for(task, 3)
        await client.drain()

        async def disconnected():
            while listener.is_connected(registration.worker_id):
                await asyncio.sleep(0.005)

        await asyncio.wait_for(disconnected(), 3)


def test_mutual_tls_rejects_unenrolled_and_downgraded_registrations(tmp_path):
    server, client, pin = tls_pair(tmp_path)

    async def scenario():
        for registered, bound_pin, code in (
            (CPU, "1" * 64, "worker_binding_mismatch"),
            (replace(CPU, worker_id="other"), pin, "unknown_worker"),
            (replace(CPU, target_id="other"), pin, "worker_binding_mismatch"),
            (replace(CPU, runtime="docker"), pin, "worker_binding_mismatch"),
        ):
            listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(_binding(bound_pin),))
            await listener.start()
            try:
                worker = WorkerConnection(
                    registered, HOST, listener.bound_port, dispatch=_no_dispatch, ssl_context=client
                )
                with pytest.raises(ProviderError) as refused:
                    await asyncio.wait_for(worker._connect_and_serve(), 3)
                assert refused.value.code == "worker_registration_rejected"
                assert refused.value.info.details["reason_code"] == code
                assert not listener.workers()
            finally:
                await listener.close()

    asyncio.run(scenario())


def test_mutual_tls_enforces_the_gpu_capability_and_physical_inventory(tmp_path):
    server, client, pin = tls_pair(tmp_path)
    uuid = "GPU-11111111-1111-1111-1111-111111111111"
    gpu = GpuInfo(index=2, uuid=uuid, name="H100")
    worker = replace(CPU, runtime="openshell-gpu", gpus=(gpu,))
    binding = replace(_binding(pin), gpu_devices=(("2", uuid),))
    wire = worker.to_dict()
    assert wire["schema_version"] == 9 and WorkerRegistration.from_dict(wire) == worker
    assert "uuid" not in replace(gpu, uuid=None).to_dict()
    for version in range(3, 9):
        with pytest.raises((ValidationError, SchemaVersionError)):
            WorkerRegistration.from_dict({**wire, "schema_version": version})
    for gpus in ((), (replace(gpu, uuid=None),), (gpu, replace(gpu, index=1))):
        with pytest.raises(ValidationError):
            replace(worker, gpus=gpus)
    with pytest.raises(ValidationError):
        WorkerConnection(worker, HOST, 2333, dispatch=_no_dispatch)

    async def scenario():
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(binding,))
        await listener.start()
        try:
            for invalid in (
                CPU, replace(worker, gpus=(replace(gpu, index=1),)),
                replace(worker, gpus=(replace(gpu, uuid=uuid[:-1] + "2"),)),
            ):
                connection = WorkerConnection(
                    invalid, HOST, listener.bound_port, dispatch=_no_dispatch, ssl_context=client
                )
                with pytest.raises(ProviderError) as refused:
                    await asyncio.wait_for(connection._connect_and_serve(), 3)
                assert refused.value.info.details["reason_code"] == "worker_binding_mismatch"
                assert not listener.workers()
            async with _connected(listener, client, worker):
                assert listener.workers() == (worker,)
                assert not listener.credentials and listener.object_urls is None
        finally:
            await listener.close()

    asyncio.run(scenario())


def test_untrusted_peer_and_client_without_certificate_never_register(tmp_path):
    server, client, pin = tls_pair(tmp_path)
    _, unrelated, _ = tls_pair(tmp_path / "other")
    missing = ssl.create_default_context(cafile=tmp_path / "ca.crt")
    # Trust this gateway on the unrelated client so the server must reject the client's CA.
    unrelated.load_verify_locations(cafile=tmp_path / "ca.crt")

    async def scenario():
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(_binding(pin),))
        await listener.start()
        try:
            with pytest.raises(ssl.SSLCertVerificationError):
                await asyncio.open_connection(
                    HOST,
                    listener.bound_port,
                    ssl=client,
                    server_hostname="wrong.invalid",
                    ssl_handshake_timeout=3,
                )
            for tls in (missing, unrelated):
                worker = WorkerConnection(
                    CPU, HOST, listener.bound_port, dispatch=_no_dispatch, ssl_context=tls
                )
                with pytest.raises((ConnectionError, ssl.SSLError)):
                    await asyncio.wait_for(worker._connect_and_serve(), 3)
                assert not listener.workers()
        finally:
            await listener.close()

    asyncio.run(scenario())


def test_normal_listener_rejects_openshell_even_with_a_raw_registration():
    async def scenario():
        listener = HostWorkerListener(HOST, 0)
        await listener.start()
        try:
            async with connect(f"ws://{HOST}:{listener.bound_port}", proxy=None) as socket:
                channel = WorkerChannel(socket, timeout_seconds=2)
                await channel.send(rpc_request("worker.register", CPU.to_dict(), "register"))
                response = await channel.read()
                assert response.value["error"]["data"]["code"] == "invalid_worker_tls"
                assert not listener.workers()
        finally:
            await listener.close()

    asyncio.run(scenario())


def test_dedicated_listener_forbids_credentials_storage_and_unauthenticated_access(tmp_path):
    server, client, pin = tls_pair(tmp_path)
    bound = _binding(pin)
    duplicate = replace(bound, worker_id="second", target_id="other")
    for args in (
        dict(ssl_context=server),
        dict(workers=(bound,)),
        dict(ssl_context=server, workers=(_binding(None),)),
        dict(ssl_context=server, workers=(bound, duplicate)),
        dict(ssl_context=server, workers=(bound,), credentials=("MODEL_KEY",)),
        dict(ssl_context=server, workers=(bound,), object_urls=object()),
    ):
        with pytest.raises(ValidationError) as failure:
            HostWorkerListener(HOST, 0, **args)
        assert failure.value.code == "invalid_worker_tls"
    client.check_hostname = False
    for context in (None, client, server):
        with pytest.raises(ValidationError) as failure:
            WorkerConnection(CPU, HOST, 1234, ssl_context=context, dispatch=_no_dispatch)
        assert failure.value.code == "invalid_worker_tls"
    key = tmp_path / "worker.key"
    key.chmod(0o640)
    with pytest.raises(ValidationError) as failure:
        worker_tls(ca=tmp_path / "ca.crt", cert=tmp_path / "worker.crt", key=key)
    assert failure.value.code == "invalid_worker_tls"


def test_private_command_is_bound_to_exact_job_and_worker_process(tmp_path, monkeypatch, caplog):
    server, client, pin = tls_pair(tmp_path)
    source = "print('private test script')"
    _, spec, payload = cpu_requests(CPU, IMAGE, "first", interpreter="python", script=source)
    handle = job_handle(spec)
    request = CredentialRequest(request_id="command", job=handle, name=CPU_CREDENTIAL)
    monkeypatch.setenv(CPU_CREDENTIAL, "unrelated-host-value")
    monkeypatch.setenv("MODEL_KEY", "private-model-value")
    caplog.set_level(logging.INFO, logger="khai.integrations")

    async def scenario():
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(_binding(pin),))
        await listener.start()
        try:
            with pytest.raises(ProviderError), listener.cpu_command(CPU, handle, payload):
                pytest.fail("No enrolled worker is connected")
            async with _connected(listener, client) as worker:
                assert (await worker.resolve_credential(request)).error.code == "credential_not_served"
                for invalid in (b"", b"a" * (MAX_PAYLOAD_BYTES + 1)):
                    with pytest.raises(ProviderError), listener.cpu_command(CPU, handle, invalid):
                        pytest.fail("Invalid payload size")
                with listener.cpu_command(CPU, handle, payload):
                    with pytest.raises(ProviderError), listener.cpu_command(CPU, handle, payload):
                        pytest.fail("A pending Job payload cannot be replaced")
                    reply = await worker.resolve_credential(request)
                    assert reply.error is None and base64.b64decode(reply.value, validate=True) == payload
                    assert reply.value not in repr(reply)
                    for invalid in (
                        replace(request, name="MODEL_KEY"),
                        replace(request, job=replace(handle, request_digest="0" * 64)),
                    ):
                        answer = await worker.resolve_credential(invalid)
                        assert answer.value is None and answer.error.code == "credential_not_served"
                    other = replace(handle, key=replace(handle.key, target_id="other"))
                    refused = await worker.resolve_credential(replace(request, job=other))
                    assert refused.value is None and refused.error.code == "worker_binding_mismatch"
                    storage = await worker.resolve_object_url(
                        ObjectUrlRequest(
                            request_id="url", job=handle, url="s3://bucket/private", access=ObjectAccess.READ
                        )
                    )
                    assert storage.url is None and storage.error.code == "object_urls_unsupported"
                assert (await worker.resolve_credential(request)).error.code == "credential_not_served"
        finally:
            await listener.close()

    asyncio.run(asyncio.wait_for(scenario(), 10))
    for private in (
        source,
        base64.b64encode(payload).decode(),
        "unrelated-host-value",
        "private-model-value",
    ):
        assert private not in caplog.text


def test_restarted_worker_cannot_read_its_predecessors_command(tmp_path):
    server, client, pin = tls_pair(tmp_path)
    _, spec, payload = cpu_requests(CPU, IMAGE, "private", interpreter="bash", script="true")
    request = CredentialRequest(request_id="command", job=job_handle(spec), name=CPU_CREDENTIAL)

    async def scenario():
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(_binding(pin),))
        await listener.start()
        try:
            with ExitStack() as pending:
                async with _connected(listener, client) as first:
                    pending.enter_context(listener.cpu_command(CPU, request.job, payload))
                    assert (await first.resolve_credential(request)).error is None
                replacement = replace(CPU, instance_id="process-2")
                async with _connected(listener, client, replacement) as second:
                    answer = await second.resolve_credential(request)
                    assert answer.value is None and answer.error.code == "credential_not_served"
        finally:
            await listener.close()

    asyncio.run(asyncio.wait_for(scenario(), 10))


def test_registration_version_prevents_runtime_downgrade_or_gpu_claims():
    legacy = replace(CPU, runtime="docker")
    assert legacy.to_dict()["schema_version"] == 5 and "runtime" not in legacy.to_dict()
    assert CPU.to_dict()["schema_version"] == 8 and CPU.to_dict()["runtime"] == "openshell"
    for registration in (legacy, CPU):
        assert WorkerRegistration.from_dict(registration.to_dict()) == registration
    with pytest.raises(ValidationError):
        WorkerRegistration.from_dict({**CPU.to_dict(), "schema_version": 5})
    with pytest.raises(SchemaVersionError):
        WorkerRegistration.from_dict({**legacy.to_dict(), "schema_version": 8})
    with pytest.raises(ValidationError):
        replace(CPU, gpus=(GpuInfo(index=0, name="GPU"),))
    with pytest.raises(ValidationError):
        replace(CPU, gpu_error="opaque")


def test_private_session_stream_expires_with_its_job_and_rejects_a_restarted_worker(tmp_path, caplog):
    server, client, pin = tls_pair(tmp_path)
    workspace = b'{"private-file":null}'
    _, job, ticket, command = session_requests(
        CPU, IMAGE, "test", workspace=workspace, inputs=b"[]", interpreter="python",
        script="private_source = 1", argv=(), timeout_seconds=60,
    )
    session = SessionTransfer(command, workspace, b"[]", None)
    frame = SessionFrame(
        request_id="snapshot", digest=hashlib.sha256(ticket).hexdigest(), stream="workspace", offset=0,
    )

    async def scenario():
        listener = HostWorkerListener(HOST, 0, ssl_context=server, workers=(_binding(pin),))
        await listener.start()
        try:
            with ExitStack() as pending:
                async with _connected(listener, client) as worker:
                    with pytest.raises(ProviderError) as expired:
                        await worker.session_frame(frame)
                    assert expired.value.code == "cpu_stream_rejected"
                    pending.enter_context(listener.cpu_command(CPU, job_handle(job), ticket, session))
                    with pytest.raises(ProviderError):
                        await worker.session_frame(replace(frame, digest="0" * 64))
                    response = await worker.session_frame(frame)
                    assert response.complete and base64.b64decode(response.data) == workspace
                    assert response.data not in repr(response)
                    with pytest.raises(ProviderError):
                        await worker.session_frame(frame)
                replacement = replace(CPU, instance_id="replacement")
                async with _connected(listener, client, replacement) as other:
                    with pytest.raises(ProviderError) as changed:
                        await other.session_frame(replace(frame, stream="command"))
                    assert changed.value.code == "cpu_stream_rejected"
            async with _connected(listener, client) as worker:
                with pytest.raises(ProviderError) as expired:
                    await worker.session_frame(replace(frame, stream="command"))
                assert expired.value.code == "cpu_stream_rejected"
        finally:
            await listener.close()

    with caplog.at_level(logging.INFO):
        asyncio.run(asyncio.wait_for(scenario(), 10))
    for content in (workspace, command, ticket):
        assert content.decode() not in caplog.text and base64.b64encode(content).decode() not in caplog.text
