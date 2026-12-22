# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU snapshots and GPU grants remain independent on a shared OpenShell gateway."""

import asyncio
import hashlib
import io
import json
import tarfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from apps_support import open_application
from test_cli import serve

from khai.apps.bootstrap import host_inputs
from khai.apps.bootstrap.attachments import request_attachment
from khai.apps.bootstrap.host_inputs import GpuGrant, request_inputs, request_snapshot
from khai.apps.cli.attachments import attach_path
from khai.apps.cli.client import GatewayClient, GatewayError
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.harness.runtime.engine import ChatService
from khai.harness.tools.registry import execution_owner

_IMAGE = "registry.invalid/python@sha256:" + "e" * 64
_GPU = GpuGrant("gpu-1", 2, 30)


@pytest.fixture
def project(tmp_path):
    work = tmp_path / "private"
    work.mkdir(mode=0o700)
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_text("print('cpu-only')")
    return work, source


@pytest.fixture
def service(project, monkeypatch):
    work, _ = project
    example = Path(__file__).resolve().parents[2] / "examples/optimization/workers.json"
    inventory = json.loads(example.read_text())
    assert inventory["workers"][_GPU.worker]["capabilities"] == ["pytorch", "targets"]
    root = work / "execution"
    root.mkdir(mode=0o700)
    (root / "workers.json").write_text(json.dumps(inventory))
    (root / "workers.json").chmod(0o600)
    config = AppConfig.from_environment({
        "KHAI_WORK_DIR": str(work), "KHAI_DATABASE_PATH": str(work / "state.db"),
        "KHAI_EXECUTION_MODE": "openshell", "KHAI_DEPLOY_MODE": "openshell",
        "KHAI_WORKER_LISTENER_ENABLED": "true", "KHAI_TELEMETRY_ENABLED": "false",
        "KHAI_CV_ENABLED": "false", "KHAI_EXECUTION_ROOT": str(root),
        "KHAI_WORKER_TRANSPORT": "ws", "KHAI_EXECUTION_GPU_IMAGE": _IMAGE,
        "KHAI_EXECUTION_GPU_ROOT": str(work / "gpu"),
    })
    app = open_application(config)
    worker = WorkerRegistration(
        scope=config.scope, worker_id=_GPU.worker, target_id="gpu-lab", instance_id="worker-1",
        runtime="openshell-gpu", target_images=app.worker_listener.binding(_GPU.worker).target_images,
        gpus=(GpuInfo(index=2, name="H100", uuid="GPU-11111111-2222-3333-4444-555555555555"),),
    )
    monkeypatch.setattr(app.worker_listener, "workers", lambda: (worker,))
    monkeypatch.setattr(app.worker_listener, "is_connected", lambda name: name == worker.worker_id)
    probe = {
        "schema": "khai.gpu-probe.v1", "gpu_name": "H100", "memory_bytes": 8 * 1024**3,
        "cuda": True, "model_inputs": [], "packages": {
            "torch": "2.4", "transformers": None, "Pillow": None, "numpy": "2",
            "safetensors": None, "sentencepiece": None,
        },
    }
    app.gpu._jobs.run = AsyncMock(return_value={
        "cleanup": "confirmed", "exit_code": 0, "stdout": json.dumps(probe),
    })
    try:
        yield SessionService(app.sessions, inputs=app.host_inputs(work))
    finally:
        asyncio.run(app.close_resources())


def test_one_cli_session_has_separate_cpu_and_gpu_grants(project, service):
    work, source = project
    with serve(create_app(service)) as port:
        def cli(*args):
            stdout, stderr = io.StringIO(), io.StringIO()
            code = main(
                ["session", *args],
                environment={"KHAI_GATEWAY_PORT": str(port), "KHAI_WORK_DIR": str(work),
                             "KHAI_ENV_FILE": str(work / "absent")},
                stdout=stdout, stderr=stderr,
            )
            assert code == 0, stderr.getvalue()
            assert str(source) not in stdout.getvalue() + stderr.getvalue()
            return stdout.getvalue().strip()

        snapshot = ("--snapshot", str(source))
        gpu = ("--gpu-worker", _GPU.worker, "--gpu-device", "2", "--gpu-seconds", "30")
        both = cli("new", *snapshot, *gpu, "--no-chat")
        status = cli("show", both)
        assert "Read-only project snapshots" in status and _GPU.worker in status
        assert '"seconds_remaining": 30' in status
        owner = execution_owner(SessionKey(scope=service._sessions.binding.scope, session_id=both))
        assert service._inputs.sandbox.has_inputs(owner)
        assert service.gpu._sessions[owner].inputs == ()
        job = service.gpu._jobs.run.await_args.kwargs
        assert [m.target for m in job["mounts"]] == ["/sandbox/work", "/khai-command"]
        assert str(source) not in str(job) and "cpu-only" not in str(job)
        other = cli("new", *gpu, "--no-chat")
        assert "Read-only" not in cli("show", other)
        separate = cli("new", *snapshot, "--no-chat")
        assert _GPU.worker not in cli("show", separate)
        cli("detach", both, "--yes")
        assert not service._inputs.sandbox.has_inputs(owner) and not service.gpu.active(owner)
        assert _GPU.worker in cli("show", other)
        assert "Read-only project snapshots" in cli("show", separate)
        assert not list(work.glob(".khai-inputs-*"))


@pytest.mark.parametrize("failure", ["probe", "cancel", "session"])
def test_combined_grant_rolls_back_on_interruption_or_failed_session(project, service, failure, monkeypatch):
    work, source = project
    error = ProviderError("provider_failed", "Failed")
    if failure == "session":
        monkeypatch.setattr(service._sessions, "create", AsyncMock(side_effect=error))
    else:
        service.gpu._jobs.run.side_effect = asyncio.CancelledError() if failure == "cancel" else error

    async def scenario():
        with request_snapshot(work, (source,), gpu=_GPU) as token:
            with pytest.raises(asyncio.CancelledError if failure == "cancel" else ProviderError):
                await service.create(token)
            with pytest.raises(ValidationError):
                await service.create(token)
        assert not service._inputs.sandbox._owners
        assert not service.gpu._sessions
        assert not (await service.list(10, None))["sessions"]

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["cpu", "gpu"])
def test_no_partial_grant_with_missing_provider(project, service, missing):
    work, source = project
    unavailable = replace(service._inputs, **{"sandbox" if missing == "cpu" else "gpu": None})
    endpoint = SessionService(service._sessions, inputs=unavailable)
    with request_snapshot(work, (source,), gpu=_GPU) as token, pytest.raises(ValidationError):
        asyncio.run(endpoint.create(token))
    assert not service._inputs.sandbox._owners
    service.gpu._jobs.run.assert_not_called()


@pytest.mark.parametrize("cpu", [True, False])
def test_openshell_gateway_rejects_live_mounts_before_opening_paths(project, service, monkeypatch, cpu):
    work, source = project
    inputs = service._inputs if cpu else replace(service._inputs, sandbox=None)
    endpoint = SessionService(service._sessions, inputs=inputs)
    with request_inputs(work, (source,), _GPU) as token, pytest.raises(ValidationError):
        monkeypatch.setattr(host_inputs, "_pin", Mock(side_effect=AssertionError("live mount attempted")))
        asyncio.run(endpoint.create(token))
    service.gpu._jobs.run.assert_not_called()


@pytest.mark.parametrize("change", ["none", "missing", "wrong-device", "wrong-kind"])
def test_combined_grant_requires_both_gateway_confirmations(project, change):
    work, source = project

    def gateway(request):
        grant = json.loads(request.content)
        assert set(grant) == {"input_grant"}
        payload, ids, _, gpu = host_inputs.consume_session_grant(work, grant["input_grant"], ())
        assert payload and len(ids) == 1 and gpu == _GPU
        response = {
            "api_version": 1, "session_id": "new", "read_only_inputs": True, "input_kind": "snapshot",
            "pytorch": {"worker": _GPU.worker, "device": _GPU.device, "available": True},
        }
        if change == "missing":
            response.pop("pytorch")
        elif change == "wrong-device":
            response["pytorch"]["device"] = 1
        elif change == "wrong-kind":
            response.pop("input_kind")
        return httpx.Response(201, json=response)

    client = GatewayClient("http://127.0.0.1", transport=httpx.MockTransport(gateway))
    out = io.StringIO()
    code = main(
        ["session", "new", "--snapshot", str(source), "--gpu-worker", _GPU.worker,
         "--gpu-device", "2", "--gpu-seconds", "30", "--no-chat"],
        environment={"KHAI_WORK_DIR": str(work), "KHAI_ENV_FILE": str(work / "absent")},
        client_factory=lambda _: client, stdout=out, stderr=io.StringIO(),
    )
    assert (code, out.getvalue()) == ((0, "new\n") if change == "none" else (1, ""))


@pytest.mark.parametrize("change", ["v1", "future", "missing", "extra", "seconds", "device"])
def test_combined_envelope_requires_exact_schema_and_valid_device_budget(project, change, monkeypatch):
    work, source = project
    publish = host_inputs._publish

    def invalid(stack, parent, data):
        header, payload = data.split(b"\n", 1)
        meta = json.loads(header)
        assert meta["schema"] == "khai.input-snapshot.v2"
        if change == "v1":
            meta["schema"] = "khai.input-snapshot.v1"
        elif change == "future":
            meta["schema"] = "khai.input-snapshot.v3"
        elif change == "missing":
            del meta["gpu"]
        elif change == "extra":
            meta["mounts"] = [str(source)]
        elif change == "seconds":
            meta["gpu"][2] = 3601
        else:
            meta["gpu"][1] = True
        return publish(stack, parent, host_inputs._encode(meta) + b"\n" + payload)

    monkeypatch.setattr(host_inputs, "_publish", invalid)
    with request_snapshot(work, (source,), gpu=_GPU) as token:
        with pytest.raises(ValidationError):
            host_inputs.consume_session_grant(work, token, ())
        assert not list(work.iterdir())


def _owner(service, session_id):
    return execution_owner(SessionKey(scope=service._sessions.binding.scope, session_id=session_id))


def test_existing_session_receives_only_the_selected_text_and_preserves_indexes(project, service):
    work, source = project
    (source / "unselected.py").write_text("private")
    selected = source / "model.py"
    extra = source.parent / "extra"
    extra.mkdir()
    (extra / "entry.py").write_text("print(42)")
    (extra / ".env").write_text("secret")

    chat = ChatService(service._sessions, Mock(), Mock())
    with serve(create_app(service, chat)) as port, closing(GatewayClient(f"http://127.0.0.1:{port}")) as client:
        with request_inputs(work, (), _GPU) as token:
            session = client.create_session(input_grant=token, gpu_worker=_GPU.worker, gpu_device=2, has_inputs=False)
        sid = session["session_id"]
        assert session["input_options"] == ["snapshot", "artifact"]
        first = attach_path(client, sid, work, selected, "snapshot")
        assert first["files"] == 1 and first["input_index"] == 0
        assert attach_path(client, sid, work, selected, "snapshot") == first
        second = attach_path(client, sid, work, extra, "snapshot")
        assert second["files"] == second["input_index"] == 1 and second["excluded"]
        owner = _owner(service, sid)
        original = service._inputs.sandbox._owners[owner].inputs
        assert [list(root) for root in json.loads(original)] == [["model.py"], ["entry.py"]]
        assert service.gpu._sessions[owner].inputs == ()
        selected.write_text("changed")
        with pytest.raises(GatewayError, match="snapshot"):
            attach_path(client, sid, work, selected, "snapshot")
        assert service._inputs.sandbox._owners[owner].inputs == original
        status = client.get_session(sid)
        assert status["snapshot_ids"] == [first["snapshot_id"], second["snapshot_id"]]
        assert str(source) not in str(status) and "unselected" not in str(status)
        assert not client.list_messages(sid)["messages"]
        client.detach_inputs(sid)
        assert "snapshot_ids" not in client.get_session(sid)
        assert owner not in service._inputs.sandbox._owners
        assert attach_path(client, sid, work, selected, "snapshot")["input_index"] == 0
        assert not list(work.glob(".khai-*"))


def test_target_attachments_are_retained_owner_scoped_and_do_not_launch_work(project, service):
    work, source = project
    model = source / "model.onnx"
    model.write_bytes(b"\x00\xffmodel")
    data = source / "eval_inputs"
    data.mkdir()
    (data / "sample.bin").write_bytes(b"\x00\xffsample")
    store = service._inputs.target_store
    with serve(create_app(service)) as port, closing(GatewayClient(f"http://127.0.0.1:{port}")) as client:
        sid = client.create_session()["session_id"]
        owner = _owner(service, sid)
        other = _owner(service, client.create_session()["session_id"])
        receipt = attach_path(client, sid, work, model, "artifact")
        dataset = attach_path(client, sid, work, data, "artifact")
        assert receipt["name"] == "model.onnx" and not receipt["archive"]
        assert receipt["artifact_id"] == hashlib.sha256(model.read_bytes()).hexdigest()
        assert dataset["archive"] and dataset["name"] == "eval_inputs.tar"
        assert not list(work.glob(".khai-*"))
        assert not service._inputs.sandbox.has_inputs(owner)
        assert not service.gpu.active(owner)
        assert not store.history(owner)
        client.detach_inputs(sid)
        assert store.resolve(owner, receipt["artifact_id"]).read_bytes() == model.read_bytes()
        with tarfile.open(store.resolve(owner, dataset["artifact_id"])) as archive:
            assert archive.getnames() == ["sample.bin"]
            assert archive.extractfile("sample.bin").read() == b"\x00\xffsample"
        with pytest.raises(ValueError):
            store.resolve(other, receipt["artifact_id"])


def test_route_accepts_only_live_session_specific_terminal_grants(project, service):
    work, source = project
    with serve(create_app(service)) as port, closing(GatewayClient(f"http://127.0.0.1:{port}")) as client:
        sid = client.create_session()["session_id"]
        other = client.create_session()["session_id"]
        url = f"/v1/sessions/{sid}/inputs"
        for body in ({"path": str(source)}, {"input_grant": str(source)}, {"input_grant": "f" * 32, "gpu": {}}):
            response = client._http.post(url, json=body)
            assert response.status_code == 422 and str(source) not in response.text
        with request_snapshot(work, (source,)) as initial, pytest.raises(GatewayError):
            client.attach_input(sid, initial)
        with request_attachment(work, sid, source, "snapshot") as (token, _):
            with pytest.raises(GatewayError):
                client.attach_input(other, token)
            with pytest.raises(GatewayError):
                client.attach_input(sid, token)
        with request_attachment(work, sid, source, "snapshot") as (token, _):
            with pytest.raises(GatewayError):
                client.create_session(input_grant=token)
        assert not service._inputs.sandbox._owners
        with request_attachment(work, sid, source, "snapshot") as (token, _):
            assert client.attach_input(sid, token)["input"]["input_index"] == 0
            with pytest.raises(GatewayError):
                client.attach_input(sid, token)
        assert "snapshot_ids" not in client.get_session(other)


@pytest.mark.parametrize("mode", ["snapshot", "artifact"])
def test_gateway_protects_private_roots_even_if_not_known_to_cli(project, service, mode):
    work, source = project
    api = SessionService(service._sessions, inputs=replace(service._inputs, protected=(source,)))
    with serve(create_app(api)) as port, closing(GatewayClient(f"http://127.0.0.1:{port}")) as client:
        sid = client.create_session()["session_id"]
        with pytest.raises(GatewayError):
            attach_path(client, sid, work, source / "model.py", mode)
        assert not service._inputs.sandbox._owners and not list(work.glob(".khai-*"))


def test_changed_artifact_is_never_committed_or_resolved(project, service):
    work, source = project
    model = source / "model.onnx"
    model.write_bytes(b"original")
    with serve(create_app(service)) as port, closing(GatewayClient(f"http://127.0.0.1:{port}")) as client:
        sid = client.create_session()["session_id"]
        with request_attachment(work, sid, model, "artifact") as (token, _):
            [path] = work.glob(".khai-stage-*")
            path.write_bytes(b"tampered")
            with pytest.raises(GatewayError):
                client.attach_input(sid, token)
            for contents in (b"original", b"tampered"):
                with pytest.raises(ValueError):
                    service._inputs.target_store.resolve(_owner(service, sid), hashlib.sha256(contents).hexdigest())
        assert not list(work.glob(".khai-*"))


def test_grant_reservation_excludes_turns_and_input_changes(project, service, monkeypatch):
    async def scenario():
        work, source = project
        chat = ChatService(service._sessions, Mock(), Mock())
        sid = (await service.create())["session_id"]
        async with chat.between_turns(sid):
            with pytest.raises(ConflictError, match="reply"):
                await chat.start_turn(sid, "Read the next input")
        entered = asyncio.Event()
        release = asyncio.Event()
        original = service._inputs.sandbox.append_inputs

        async def delayed(*args, **kwargs):
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)

        monkeypatch.setattr(service._inputs.sandbox, "append_inputs", delayed)
        with request_attachment(work, sid, source, "snapshot") as (token, _):
            task = asyncio.create_task(service.attach_input(sid, token))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                for operation in (service.detach_inputs, service.delete):
                    with pytest.raises(ConflictError, match="input change"):
                        await operation(sid)
            finally:
                release.set()
                await task
        await service.detach_inputs(sid)
        assert not service._inputs.sandbox._owners

    asyncio.run(scenario())


def test_mixed_terminal_consent_reaches_real_session_and_target_store(project, service, monkeypatch):
    """Drive a terminal and loopback gateway with four decisions. No model or worker is needed."""
    import os
    import select
    import sys
    import threading

    from khai.apps.cli.path_consent import PathConsent
    from khai.apps.cli.render import Renderer

    work, source = project
    model = source / "model.onnx"
    model.write_bytes(b"\x00model")
    data = source / "eval_inputs"
    data.mkdir()
    (data / "sample.bin").write_bytes(b"\x00example")
    denied = source / "other.py"
    denied.write_text("never share")
    master, slave = os.openpty()
    with (
        serve(create_app(service)) as port,
        closing(GatewayClient(f"http://127.0.0.1:{port}")) as client,
        os.fdopen(master, "r+b", buffering=0) as screen,
        os.fdopen(slave, encoding="utf-8") as stdin,
        os.fdopen(os.dup(slave), "w", encoding="utf-8") as out,
    ):
        sid = client.create_session()["session_id"]
        owner = _owner(service, sid)
        prompt = PathConsent(client, sid, work, Renderer(out, io.StringIO(), color=False))
        monkeypatch.setattr(sys, "stdin", stdin)
        decisions = []

        def operator():
            for reply in (b"s\n", b"y\n", b"a\n", b"\n"):
                review = bytearray()
                while b"[N] > " not in review:
                    if not select.select([screen], [], [], 5)[0]:
                        screen.write(b"\x04")
                        return
                    review.extend(screen.read(4096))
                decisions.append(review)
                screen.write(reply)

        task = threading.Thread(target=operator, daemon=True)
        task.start()
        script = source / "model.py"
        message = prompt.prepare(f'Use "{script}" with {model} and {data}. Also consider {denied}.')
        task.join(6)
        assert len(decisions) == 4
        for path, review in zip((script, model, data, denied), decisions, strict=True):
            assert str(path).encode() in review
        assert "input_index=0" in message and "no new access granted" in message
        assert "never share" not in message and "cpu-only" not in message
        (tree,) = json.loads(service._inputs.sandbox._owners[owner].inputs)
        assert list(tree) == ["model.py"]
        store = service._inputs.target_store
        assert hashlib.sha256(model.read_bytes()).hexdigest() in message
        assert "eval_inputs.tar" in message
        assert not service.gpu.active(owner) and not store.history(owner)
        assert not list(work.glob(".khai-*"))
