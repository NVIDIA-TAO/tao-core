# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Intake tools and approval ledger use only the enrolled target transport."""

import asyncio
import io
import json
import ssl
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_execution import configured
from test_target_execution import _settings

from khai.apps.bootstrap import factory
from khai.apps.cli.main import main
from khai.core.contracts.tools import ToolCall
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ProviderError, ValidationError
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.registry import ToolContext
from khai.integrations.compute import connections, target_jobs
from khai.integrations.sandbox import targets

_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
_IMAGE = "example.test/torch@sha256:" + "a" * 64


def _env(root):
    return {
        "KHAI_EXECUTION_MODE": "openshell-targets",
        "KHAI_WORKER_LISTENER_ENABLED": "true",
        "KHAI_EXECUTION_TARGET_ROOT": str(root),
        "KHAI_TARGET_TLS_CA": "/gateway/ca.crt",
        "KHAI_TARGET_TLS_CERT": "/gateway/server.crt",
        "KHAI_TARGET_TLS_KEY": "/gateway/server.key",
    }


def _inventory(root):
    root.mkdir(exist_ok=True, mode=0o700)
    config = {
        "schema": "khai.targets.v3",
        "workers": {
            "lab": {
                "target_id": "lab-server", "architecture": "x86_64", "gpu_devices": {"2": _UUID},
                "certificate_sha256": "b" * 64, "environments": {"torch": _IMAGE},
            },
            "build": {
                "target_id": "build-server", "architecture": "aarch64", "gpu_devices": {},
                "certificate_sha256": "c" * 64, "environments": {"tools": _IMAGE},
            },
        },
        "targets": {
            "compile": {"worker": "build", "resource": "cpu", "environments": ["tools"]},
            **{name: {
                "worker": "lab", "resource": "gpu", "gpu_type": "H100",
                "device": 2, "environments": ["torch"],
            } for name in ("train", "infer")},
        },
    }
    path = root / "targets.json"
    path.write_text(json.dumps(config))
    path.chmod(0o600)
    return config


@pytest.mark.parametrize("changes", [
    {"KHAI_EXECUTION_MODE": "targets"}, {"KHAI_DEPLOY_MODE": "host"}, {"KHAI_CV_ENABLED": "true"},
    {"KHAI_WORKER_LISTENER_ENABLED": "false"}, {"KHAI_EXECUTION_TARGET_ROOT": ""},
    {"KHAI_TARGET_TLS_KEY": ""}, {"KHAI_TARGET_TLS_CA": "relative"}, {"KHAI_TARGET_TLS_CERT": "/../bad"},
    {"KHAI_CPU_WORKER_ID": "unrelated"}, {"KHAI_EXECUTION_GPU_ROOT": "/other/root"},
    {"KHAI_EXECUTION_CGROUP_PARENT": "/sys/fs/cgroup"},
])
def test_invalid_gateway_configuration(tmp_path, changes):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**_env(tmp_path), **changes})


@pytest.mark.parametrize("bad", ["ssh", "uuid", "pin", "physical", "device", "target_id", "untrusted"])
def test_invalid_inventory(tmp_path, bad):
    cfg = _inventory(tmp_path)
    workers = cfg["workers"]
    if bad == "ssh":
        workers["lab"]["host"] = "user@lab"
    if bad == "uuid":
        workers["lab"]["gpu_devices"] = {"2": "GPU-abcd"}
    if bad == "pin":
        workers["build"]["certificate_sha256"] = workers["lab"]["certificate_sha256"]
    if bad == "physical":
        workers["build"]["gpu_devices"] = {"0": _UUID.upper()}
    if bad == "target_id":
        workers["build"]["target_id"] = workers["lab"]["target_id"]
    if bad == "device":
        cfg["targets"]["train"]["device"] = 0
    path = tmp_path / "targets.json"
    path.write_text(json.dumps(cfg))
    if bad == "untrusted":
        path.chmod(0o644)
    with pytest.raises(ValidationError):
        targets.TargetExecution(tmp_path)


@pytest.fixture
def tls(monkeypatch):
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.verify_mode = ssl.CERT_REQUIRED
    stub = Mock(return_value=server)
    monkeypatch.setattr(connections, "listener_tls", stub)
    return stub


def test_target_attachment_protects_custom_tls_paths_and_containing_directories(tmp_path, tls):
    from khai.apps.bootstrap.attachments import request_attachment
    from khai.apps.gateway.service import SessionService

    work = tmp_path / "gateway"
    work.mkdir(mode=0o700)
    root = work / "targets"
    _inventory(root)
    data = tmp_path / "data"
    data.mkdir()
    private = data / "neutral.dat"
    private.write_bytes(b"not for publication")
    config = configured(work, **{**_env(root), "KHAI_TARGET_TLS_KEY": str(private)})

    async def scenario():
        app = await factory.ApplicationFactory(config).open()
        try:
            service = SessionService(app.sessions, inputs=app.host_inputs(work))
            session = await service.create()
            assert session["input_options"] == ["artifact"]
            sid = session["session_id"]
            for path in (private, data):
                with request_attachment(work, sid, path, "artifact") as (token, _):
                    with pytest.raises(ValidationError):
                        await service.attach_input(sid, token)
            assert not list(work.glob(".khai-*"))
        finally:
            await app.close_resources()

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["valid", "outside", "shared", "absent"])
def test_serve_requires_private_gateway_and_registered_inventory(tmp_path, monkeypatch, tls, case):
    monkeypatch.setattr("khai.apps.cli.main._check_cpu_gateway", Mock())
    start = Mock()
    monkeypatch.setattr("uvicorn.run", start)
    root = tmp_path / "targets"
    if case != "absent":
        _inventory(root)
    work = tmp_path
    if case == "outside":
        work = tmp_path / "other"
        work.mkdir()
    work.chmod(0o770 if case == "shared" else 0o700)
    environment = {
        **_env(root), "KHAI_WORK_DIR": str(work), "KHAI_DATABASE_PATH": str(work / "messages.db"),
        "KHAI_ENV_FILE": str(work / "absent.env"), "KHAI_CV_ENABLED": "false",
        "KHAI_DEPLOY_MODE": "openshell", "KHAI_TELEMETRY_ENABLED": "false",
    }
    stderr = io.StringIO()
    status = main(["gateway", "serve"], environment=environment, stdout=io.StringIO(), stderr=stderr)
    if case == "valid":
        assert status == 0, stderr.getvalue()
        start.assert_called_once()
        tls.assert_called_once()
        assert "enrolled OpenShell target worker certificates" in stderr.getvalue()
    else:
        assert status != 0
        start.assert_not_called()


@pytest.fixture
def site(tmp_path, monkeypatch, tls):
    root = tmp_path / "targets"
    _inventory(root)
    config = configured(tmp_path, **_env(root))
    listener = factory._build_target_listener(config, None)
    assert not listener.open_enrollment and listener.binding("lab").target_worker
    assert listener.binding("lab").gpu_devices == (("2", _UUID),)
    assert listener.binding("build").gpu_devices == ()
    assert factory._code_sandbox(config, worker_listener=listener) is None
    with pytest.raises(ValidationError):
        factory._code_sandbox(config)
    with pytest.raises(ValidationError):
        targets.TargetExecution(root, registered=False)
    registered = [
        WorkerRegistration(
            worker_id=name, target_id=listener.binding(name).target_id, scope=config.scope,
            instance_id="test", runtime="openshell-target",
            gpus=(GpuInfo(index=2, name="NVIDIA H100", memory_mib=81920, uuid=_UUID),) if name == "lab" else (),
        ) for name in ("lab", "build")
    ]
    monkeypatch.setattr(listener, "workers", lambda: tuple(registered))
    monkeypatch.setattr(targets, "transfer", AsyncMock(side_effect=AssertionError("SSH attempted")))
    execution = targets.TargetExecution(root, registered=True, listener=listener)
    runtime = {
        "architecture": "x86_64", "cuda": True, "gpu": "NVIDIA H100",
        "compute_capability": "9.0", "gpu_uuid": _UUID[4:].replace("-", ""),
    }
    state = SimpleNamespace(
        root=root, config=config, execution=execution, runtime=runtime, registrations=registered,
        calls=[], swap=False, fail=False,
    )

    async def dispatch(channel, registration, journals, message, files, staging, stop):
        assert channel is listener and registration in registered
        assert journals == root / "state" / "compute" / registration.worker_id
        state.calls.append((registration.worker_id, message))
        response = {"exit_code": 0, "cleanup": "confirmed", "artifacts": []}
        if message["interpreter"] == "probe":
            if state.swap:
                registered[0] = replace(registered[0], instance_id="replacement")
            cpu = {"architecture": "aarch64", "cuda": False}
            response["stdout"] = json.dumps(runtime if registration.worker_id == "lab" else cpu)
        elif state.fail:
            raise ProviderError("target_execution_unknown", "Transport failed")
        return response

    monkeypatch.setattr(target_jobs, "registered_transfer", dispatch)
    return state


def test_intake_uses_registered_inventory_across_turns(tmp_path, site):
    settings, session = _settings(tmp_path)
    settings = replace(settings, execution=site.config.execution, targets=site.execution)
    intake = factory._build_agents(settings, RetrievalPorts()).intake

    async def call(name, **args):
        context = DispatchContext(
            allowed_tools=intake.definition.allowed_tools, tool_timeout_seconds=5,
            tool_context=ToolContext(owner="gateway", session=session),
        )
        tool = ToolCall(call_id="call", name=name, arguments=args)
        return await intake._builder.dispatcher.invoke(tool, context)

    async def run():
        discovery = (await call("execution_environments")).output
        assert not site.calls
        for info in discovery["targets"].values():
            assert info["connected"] and info["readiness"] == "unknown"
            assert not info["available"] and "runtime" not in info
        train = discovery["targets"]["train"]
        assert train["transport"] == "openshell-target"
        assert train["registered_gpu"] == {
            "index": 2, "name": "NVIDIA H100", "uuid": _UUID, "memory_mib": 81920, "shared_memory": False,
        }
        assert "registered_gpu" not in discovery["targets"]["compile"]
        assert "b" * 64 not in str(discovery)
        selection = {"target": "train", "environment": "torch"}
        fresh = (await call("execution_environments", **selection, refresh=True)).output["targets"]
        assert list(fresh) == ["train"] and fresh["train"]["available"] and not fresh["train"]["cached"]
        cached = (await call("execution_environments", **selection)).output["targets"]["train"]
        assert cached["cached"] and cached["readiness"] == "ready" and cached["runtime"] == site.runtime
        assert [(name, msg["interpreter"]) for name, msg in site.calls] == [("lab", "probe")]
        for name, interpreter, args in [
            ("train", "python", {"script": "print(1)"}),
            ("compile", "argv", {"argv": ["python3", "-V"]}),
            ("infer", "bash", {"script": "true"}),
        ]:
            site.calls.clear()
            tool = "exec_python" if interpreter == "python" else "exec_bash"
            request = await call(tool, target=name, **args)
            assert request.output["state"] == "pending"
            assert [msg["interpreter"] for _, msg in site.calls] == ["probe"]
            approval = request.output["approval_id"]
            ledger = site.execution.store
            manifest = ledger.inspect(approval)["manifest"]
            assert manifest["interpreter"] == interpreter
            assert manifest["schema"] == "khai.target-manifest.v3" and "host" not in manifest
            assert manifest["trust_sha256"] == site.execution.inventory_sha256
            assert manifest["certificate_sha256"] == ("c" if name == "compile" else "b") * 64
            if name != "compile":
                assert manifest["gpu_uuid"] == _UUID
            ledger.decide(approval, True)
            result = await call("exec_bash", approval_id=approval)
            assert result.ok and result.output["exit_code"] == 0
            assert result.output["manifest_sha256"] == request.output["manifest_sha256"]
            assert (await settings.provenance.get(session, result.output["provenance_id"])).state == "succeeded"
            assert site.calls[-1][0] == manifest["worker_id"]
            assert [msg["interpreter"] for _, msg in site.calls] == ["probe", "probe", interpreter]
            assert not (await call("exec_bash", approval_id=approval)).ok

    asyncio.run(run())


@pytest.mark.parametrize("change", ["legacy", "inventory", "unchanged"])
def test_restarting_gateway_preserves_only_matching_approvals(site, change):
    async def run():
        original = site.execution
        args = {"target": "compile", "argv": ["python3", "-V"]}
        request = await original.request("owner", "argv", args)
        approval = request["approval_id"]
        if change == "legacy":
            manifest = original.store.inspect(approval)["manifest"]
            for key in ("certificate_sha256", "target_id", "transport"):
                del manifest[key]
            manifest.update(schema="khai.target-manifest.v2", host="runner@build")
            approval = original.store.request("owner", manifest)
        original.store.decide(approval, True)
        if change == "inventory":
            with (site.root / "targets.json").open("a") as stream:
                stream.write("\n")
        restarted = targets.TargetExecution(site.root, listener=original._listener, registered=True)
        site.calls.clear()
        args["approval_id"] = approval
        job = restarted.execute("owner", "argv", args, lambda event: None, asyncio.Event())
        if change == "unchanged":
            assert (await job)["exit_code"] == 0
            assert restarted.store.inspect(approval)["state"] == "consumed"
        else:
            with pytest.raises(ValidationError):
                await job
            assert not site.calls
            assert restarted.store.inspect(approval)["state"] == "approved"
            if change == "legacy":
                with pytest.raises(ValidationError):
                    await restarted.resolve("owner", approval)

    asyncio.run(run())


@pytest.mark.parametrize("case", ["inventory", "pin", "missing", "swap", "uuid", "unconfirmed"])
def test_stale_or_interrupted_job_never_switches_transport_or_device(site, case):
    async def run():
        execution = site.execution
        args = {"target": "train", "script": "print(1)"}
        request = await execution.request("owner", "python", args)
        approval = request["approval_id"]
        execution.store.decide(approval, True)
        args["approval_id"] = approval
        site.calls.clear()
        if case == "inventory":
            with (site.root / "targets.json").open("a") as stream:
                stream.write("\n")
        elif case == "pin":
            execution._listener = Mock(wraps=execution._listener, open_enrollment=False)
            binding = execution._listener.binding("lab")
            execution._listener.binding.return_value = replace(binding, certificate_sha256="a" * 64)
        elif case == "missing":
            site.registrations.clear()
        elif case == "swap":
            site.swap = True
        elif case == "uuid":
            site.runtime["gpu_uuid"] = "f" * 32
        elif case == "unconfirmed":
            site.fail = True
        job = execution.execute("owner", "python", args, lambda event: None, asyncio.Event())
        if case in ("inventory", "pin", "missing"):
            with pytest.raises(ValidationError):
                await job
            assert not site.calls and execution.store.inspect(approval)["state"] == "approved"
        elif case == "unconfirmed":
            assert (await job)["cleanup"] == "uncertain"
            alias = await execution.describe("owner", target="infer")
            assert alias["infer"]["error"] == "device_reserved"
        else:
            assert (await job)["error"] in ("capability_mismatch", "target_unavailable")
            assert [m["interpreter"] for _, m in site.calls] == ["probe"]

    asyncio.run(run())


def test_ws_target_listener_requires_a_matching_inventory(tmp_path, tls):
    root = tmp_path / "targets"
    data = _inventory(root)
    settings = {k: v for k, v in _env(root).items() if "_TLS_" not in k}
    config = configured(tmp_path, **settings, KHAI_WORKER_TRANSPORT="ws")
    with pytest.raises(ValidationError, match="KHAI_WORKER_TRANSPORT"):
        factory._build_target_listener(config, None)
    for member in data["workers"].values():
        member.pop("certificate_sha256")
    (root / "targets.json").write_text(json.dumps(data))
    listener = factory._build_target_listener(config, None)
    tls.assert_not_called()
    assert not listener.open_enrollment
    assert listener.binding("lab").gpu_devices == (("2", _UUID),)
    assert listener.binding("build").runtime == "openshell-target"
    assert listener.binding("build").trusted_ws
