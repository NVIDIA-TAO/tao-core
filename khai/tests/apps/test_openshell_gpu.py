# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The OpenShell GPU gateway exercises a real grant, tool bindings and script staging."""

import asyncio
import io
import json
import ssl
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from test_execution import configured, scripted_chat

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.host_inputs import GpuGrant, request_inputs
from khai.apps.cli.main import main
from khai.apps.gateway.service import SessionService
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ValidationError
from khai.core.validation import digest
from khai.integrations.compute import connections
from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy
from khai.integrations.sandbox import session_confine as confine

_UUID = "GPU-11111111-2222-3333-4444-555555555555"
_IMAGE = "pytorch@sha256:" + "a" * 64
_GPU = {
    "KHAI_EXECUTION_MODE": "openshell-gpu",
    "KHAI_WORKER_LISTENER_ENABLED": "true",
    "KHAI_GPU_WORKER_ID": "gpu-worker",
    "KHAI_GPU_TARGET_ID": "gpu-target",
    "KHAI_GPU_MAP": json.dumps({"2": _UUID}),
    "KHAI_GPU_WORKER_SHA256": "b" * 64,
    "KHAI_GPU_TLS_CA": "/worker/ca.pem",
    "KHAI_GPU_TLS_CERT": "/worker/gateway.pem",
    "KHAI_GPU_TLS_KEY": "/worker/gateway.key",
    "KHAI_EXECUTION_GPU_IMAGE": _IMAGE,
}


def _config(tmp_path, **changes):
    settings = {**_GPU, "KHAI_EXECUTION_GPU_ROOT": str(tmp_path / "private"), **changes}
    return configured(tmp_path, **settings)


@pytest.mark.parametrize("field", [*_GPU, "KHAI_EXECUTION_GPU_ROOT"])
def test_partial_gpu_configuration_is_rejected(tmp_path, field):
    with pytest.raises(ValidationError):
        _config(tmp_path, **{field: ""})


@pytest.mark.parametrize("changes", [
    {"KHAI_DEPLOY_MODE": "host"}, {"KHAI_EXECUTION_MODE": "scratch"},
    {"KHAI_WORKER_LISTENER_ENABLED": "false"}, {"KHAI_GPU_WORKER_SHA256": "0" * 63},
    {"KHAI_EXECUTION_GPU_IMAGE": "registry/image:latest"}, {"KHAI_GPU_TLS_KEY": "relative"},
    {"KHAI_GPU_MAP": "[]"}, {"KHAI_GPU_MAP": "{}"}, {"KHAI_GPU_MAP": '{"0":"GPU-abc"}'},
    {"KHAI_GPU_MAP": '{"2":"' + _UUID + '","2":"' + _UUID + '"}'},
    {"KHAI_GPU_MAP": json.dumps({"2": _UUID, "4": _UUID})},
    {"KHAI_GPU_MAP": json.dumps({"all": _UUID})},
    {"KHAI_GPU_MAP": json.dumps({"1": [_UUID]})},
    {"KHAI_EXECUTION_CGROUP_PARENT": "/sys/fs/cgroup"}, {"KHAI_EXECUTION_TARGET_ROOT": "/tmp/other"},
    {"KHAI_EXECUTION_GPU_ROOT": "", "KHAI_EXECUTION_GPU_IMAGE": ""},
])
def test_invalid_enrollment_never_reverts_to_scratch(tmp_path, changes):
    with pytest.raises(ValidationError):
        _config(tmp_path, **changes)


@pytest.mark.parametrize("private", [False, True])
def test_gateway_rejects_shared_script_workspace_before_serving(tmp_path, monkeypatch, private):
    monkeypatch.setattr("khai.apps.cli.main._check_cpu_gateway", Mock())
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.verify_mode = ssl.CERT_REQUIRED
    monkeypatch.setattr(connections, "listener_tls", Mock(return_value=server))
    start = Mock()
    monkeypatch.setattr("uvicorn.run", start)
    tmp_path.chmod(0o700 if private else 0o770)
    environment = {
        **_GPU,
        "KHAI_WORK_DIR": str(tmp_path),
        "KHAI_EXECUTION_GPU_ROOT": str(tmp_path / "private"),
        "KHAI_DATABASE_PATH": str(tmp_path / "messages.db"),
        "KHAI_ENV_FILE": str(tmp_path / "absent.env"),
        "KHAI_CV_ENABLED": "false",
        "KHAI_DEPLOY_MODE": "openshell",
        "KHAI_TELEMETRY_ENABLED": "false",
    }
    stderr = io.StringIO()
    status = main(["gateway", "serve"], environment=environment, stdout=io.StringIO(), stderr=stderr)
    if private:
        assert status == 0, stderr.getvalue()
        start.assert_called_once()
        assert "enrolled OpenShell GPU worker certificate" in stderr.getvalue()
    else:
        assert status != 0 and "0700" in stderr.getvalue()
        start.assert_not_called()


def test_gpu_only_gateway_needs_a_verified_listener(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    with pytest.raises(ValidationError):
        factory._code_sandbox(config)
    with pytest.raises(ValidationError):
        factory._code_sandbox(config, worker_listener=connections.HostWorkerListener("127.0.0.1", 0))
    with pytest.raises(ValidationError) as error:
        asyncio.run(factory.ApplicationFactory(config).open())
    assert error.value.code == "invalid_worker_tls"


def test_gpu_session_grant_drives_intake_through_verified_script_profiles(tmp_path, monkeypatch):
    config = _config(tmp_path)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.verify_mode = ssl.CERT_REQUIRED
    monkeypatch.setattr(connections, "listener_tls", Mock(return_value=server))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(confine, "supported", Mock(side_effect=AssertionError))
    monkeypatch.setattr(factory, "_build_worker_listener", Mock(side_effect=AssertionError))
    worker = WorkerRegistration(
        worker_id="gpu-worker", instance_id="worker-1", target_id="gpu-target", scope=config.scope,
        runtime="openshell-gpu", gpus=(GpuInfo(index=2, name="H100", uuid=_UUID),),
    )
    policy = OpenShellGpuLaunchPolicy(gpu_devices={"2": _UUID}, script_root=tmp_path / "private",
                                     script_image=_IMAGE)
    launched = []
    argv = ["printf", "%s", "$HOME", "*", "private arg", ""]

    async def submit(registration, project, job, timeout, on_event):
        assert registration == worker
        policy.validate(project.container)
        policy.validate_job(job.container)
        assert project.container.resources.gpu_devices == ("2",)
        assert project.container.workdir == "/sandbox/work"
        assert project.execution_budget_seconds == timeout + 5
        assert "private arg" not in str(job.to_dict())
        source = (Path(job.container.mounts[1].source) / "script").read_text()
        interpreter = json.loads(job.container.argv[-1])["interpreter"]
        launched.append((interpreter, source))
        probe = {
            "schema": "khai.gpu-probe.v1", "gpu_name": "H100", "memory_bytes": 8 * 1024**3,
            "cuda": True, "model_inputs": [], "packages": {
                "torch": "2.4", "transformers": None, "Pillow": None, "numpy": "2",
                "safetensors": None, "sentencepiece": None,
            },
        }
        return {"cleanup": "confirmed", "job_id": job.submission_key, "stderr": "", "exit_code": 0,
                "stdout": json.dumps(probe) if interpreter == "probe" else "ok"}

    requests = scripted_chat(monkeypatch, [
        ("exec_python", {"script": "print(1)"}), ("exec_bash", {"script": "pwd"}),
        ("exec_bash", {"argv": argv}),
    ])

    async def scenario():
        app = await factory.ApplicationFactory(config).open()
        try:
            assert app.sandbox is app.gpu_smoke is None
            listener = app.worker_listener
            assert not listener.open_enrollment and not listener.credentials and not listener.object_urls
            assert listener.binding("gpu-worker").gpu_devices == (("2", _UUID),)
            monkeypatch.setattr(listener, "workers", lambda: (worker,))
            monkeypatch.setattr(listener, "is_connected", lambda name: True)
            monkeypatch.setattr(app.gpu._jobs, "_run", submit)
            sessions = SessionService(app.sessions, inputs=app.host_inputs(tmp_path))
            with request_inputs(tmp_path, (), GpuGrant("gpu-worker", 2, 100)) as token:
                session = await sessions.create(token)
            assert session["pytorch"]["available"]
            turn = await app.chat.start_turn(session["session_id"], "Run three commands")
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["content"] for e in events if e.name == "message"] == ["ok"]
            tools = {tool["function"]["name"] for tool in requests[0]["tools"]}
            assert {"exec_python", "exec_bash", "execution_environments"} <= tools
            assert not {"start_process", "read_process", "list_processes", "stop_process"} & tools
            assert "Pass process alone" in requests[0]["messages"][0]["content"]
            assert not tools.intersection({
                "exec_command", "read_file", "copy_project", "inspect_reference", "compare_results",
            })
            assert all("project" not in item["function"]["parameters"]["properties"] for item in requests[0]["tools"])
            assert "project.base_id" not in requests[0]["messages"][0]["content"]
            assert [kind for kind, _ in launched] == ["probe", "python", "bash", "argv"]
            assert json.loads(launched[-1][1]) == argv
            records = (await sessions.provenance(session["session_id"]))["records"]
            assert records[0]["request"]["script_sha256"] == digest(argv)
            assert records[0]["request"]["tool"] == "exec_bash" and records[0]["request"]["interpreter"] == "argv"
            assert all(record["request"]["environment"] == "pytorch" for record in records)
            assert "private arg" not in str(records)
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(scenario())


def test_ws_gpu_listener_keeps_exact_devices_and_rejects_a_certificate_pin(tmp_path):
    settings = {k: v for k, v in _GPU.items() if "_TLS_" not in k and not k.endswith("_SHA256")}
    settings.update(KHAI_WORKER_TRANSPORT="ws", KHAI_EXECUTION_GPU_ROOT=str(tmp_path / "gpu"))
    config = configured(tmp_path, **settings)
    listener = factory._build_openshell_listener(config, None)
    binding = listener.binding("gpu-worker")
    assert binding.runtime == "openshell-gpu" and binding.gpu_devices == (("2", _UUID),)
    assert binding.trusted_ws and not listener.open_enrollment
    assert factory._code_sandbox(config, worker_listener=listener) is None
    with pytest.raises(ValidationError):
        configured(tmp_path, **settings, KHAI_GPU_WORKER_SHA256="b" * 64)
