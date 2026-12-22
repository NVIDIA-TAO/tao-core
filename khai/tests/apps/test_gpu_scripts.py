# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local GPU approval through the CLI, gateway and real Intake dispatcher without GPU hardware."""

import asyncio
import io
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.host_inputs import GpuGrant, request_inputs
from khai.apps.cli.main import main
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import OpenShellSandbox, gpu
from test_cli import serve
from test_execution import configured

IMAGE = "example/pytorch@sha256:" + "c" * 64
LOCAL = {
    "KHAI_DEPLOY_MODE": "host", "KHAI_WORKER_LISTENER_ENABLED": "true",
    "KHAI_WORKER_LISTENER_ADDRESS": "127.0.0.1", "KHAI_WORKER_LISTENER_PORT": "0",
    "KHAI_EXECUTION_GPU_IMAGE": IMAGE, "KHAI_EXECUTION_MAX_TOOL_CALLS": "6",
}


@pytest.mark.parametrize("change", [
    {"KHAI_DEPLOY_MODE": "docker"}, {"KHAI_DEPLOY_MODE": "openshell"},
    {"KHAI_WORKER_LISTENER_ENABLED": "false"}, {"KHAI_WORKER_LISTENER_ADDRESS": "0.0.0.0"},
    {"KHAI_EXECUTION_GPU_ROOT": "relative"}, {"KHAI_EXECUTION_GPU_IMAGE": "pytorch:latest"},
    {"KHAI_EXECUTION_MODE": "off"}, {"KHAI_EXECUTION_GPU_IMAGE": ""},
])
def test_gpu_config_requires_local_listener_scratch_and_pinned_image(tmp_path, change):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**LOCAL, "KHAI_EXECUTION_GPU_ROOT": str(tmp_path / "gpu"), **change})


def _model(monkeypatch):
    requests = []
    calls = [
        ("skill_load", {"name": "run-code"}), ("execution_environments", {}),
        ("exec_python", {"script": "print(22)", "environment": "pytorch", "artifacts": ["score.txt"]}),
        ("exec_bash", {"script": "cat score.txt", "environment": "pytorch"}),
    ]

    def reply(request):
        body = json.loads(request.content)
        index = len(requests)
        requests.append(body)
        if index < len(calls):
            name, args = calls[index]
            message = {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": f"call{index}",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}
        else:
            output = json.loads(body["messages"][-1]["content"])["result"]["output"]
            message = {"role": "assistant", "content": output["stdout"]}
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": reason}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reply), **kw))
    return requests


@pytest.fixture
def setup(tmp_path, monkeypatch):
    work, data = tmp_path / "work", tmp_path / "inputs"
    work.mkdir(mode=0o700)
    data.mkdir()
    config = configured(work, **LOCAL, KHAI_EXECUTION_GPU_ROOT=str(tmp_path / "private"))
    monkeypatch.setattr(gpu, "machine_identity", lambda: "b" * 64)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(OpenShellSandbox, "preflight", lambda _: None)
    requests = _model(monkeypatch)
    app = asyncio.run(factory.ApplicationFactory(config).open())
    worker = WorkerRegistration(
        scope=config.scope, worker_id="one", instance_id="a", target_id="test", machine_id="b" * 64,
        gpus=(GpuInfo(index=2, name="GPU", memory_mib=4096),),
    )
    monkeypatch.setattr(app.worker_listener, "workers", lambda: (worker,))
    monkeypatch.setattr(app.worker_listener, "is_connected", lambda _: True)
    # Keep the real grant, fingerprint and release lifecycle. Only the external SDK is absent.
    monkeypatch.setattr(app.sandbox, "_connect", lambda: Mock(_endpoint="127.0.0.1:17670"))
    monkeypatch.setattr(app.sandbox, "_create", lambda _: None)
    monkeypatch.setattr(app.sandbox, "_delete", lambda _: True)
    monkeypatch.setattr(app.sandbox, "release_inputs", AsyncMock(wraps=app.sandbox.release_inputs))
    monkeypatch.setattr(app.sandbox, "run", AsyncMock(side_effect=AssertionError("unexpected CPU fallback")))
    service = SessionService(app.sessions, inputs=app.host_inputs(work))
    gateway = create_app(service, app.chat, close_resources=app.close_resources)
    return app, gateway, work, data, requests


def test_cli_gpu_session_end_to_end(setup, monkeypatch, caplog):
    app, gateway, work, data, requests = setup
    (data / "private-file").write_bytes(b"test")
    stages = []

    async def run(**job):
        assert job["gpu"] == 2 and job["image"] == IMAGE
        stage = json.loads(job["argv"][-1])["interpreter"]
        stages.append(stage)
        scratch = Path(job["mounts"][0].source)
        assert job["mounts"][-1].source == str(data) and job["mounts"][-1].read_only
        if stage == "probe":
            out = json.dumps({
                "schema": "khai.gpu-probe.v1", "cuda": True, "gpu_name": "GPU", "memory_bytes": 4096,
                "python_version": "3.12.3", "torch_cuda_version": "13.0",
                "packages": {"torch": "2.9", "transformers": "4.57", "Pillow": "11", "numpy": "2",
                             "safetensors": "0.6", "sentencepiece": "0.2"}, "model_inputs": [0],
            })
        else:
            job["on_event"]({"job_id": "job-1", "state": "running", "output": "started GPU command"})
            if stage == "python":
                (scratch / "score.txt").write_text("22")
            out = (scratch / "score.txt").read_text()
        return {"exit_code": 0, "stdout": out, "cleanup": "confirmed"}

    monkeypatch.setattr(app.gpu._jobs, "run", run)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["Run on the GPU.", "/exit"]))
    monkeypatch.setattr("khai.apps.cli.render._pending_input", lambda: False)
    with caplog.at_level(logging.INFO), serve(gateway) as port:
        env = {"KHAI_WORK_DIR": str(work), "KHAI_GATEWAY_PORT": str(port),
               "KHAI_ENV_FILE": str(work / "absent"), "KHAI_CHAT_WATCH_SECONDS": "0"}

        def cli(*args):
            stdout, stderr = io.StringIO(), io.StringIO()
            assert main(list(args), environment=env, stdout=stdout, stderr=stderr) == 0, stderr.getvalue()
            return stdout.getvalue()

        assert IMAGE in cli("execution", "list")
        assert not stages
        output = cli("session", "new", "--gpu-worker", "one", "--gpu-device", "2", "--gpu-seconds", "60",
                     "--read-only", str(data), "--show-commands")
        session = output.splitlines()[0]
        assert "started GPU command" in output and "khai> 22" in output
        assert stages == ["probe", "python", "bash"]
        assert set(t["function"]["name"] for t in requests[0]["tools"]) == {
            "skill_load", "execution_environments", "exec_python", "exec_bash",
            "inspect_reference", "compare_results", "start_process", "read_process",
            "stop_process", "list_processes",
            "list_files", "search_files", "read_file", "copy_project", "apply_patch", "workspace_diff",
        }
        versions = {ref.name: ref.version for ref in app.chat._agent.definition.allowed_tools}
        assert versions["compare_results"] == versions["start_process"] == "2"
        assert versions["exec_python"] == versions["exec_bash"] == "4"
        probe = json.loads(requests[2]["messages"][-1]["content"])["result"]["output"]["pytorch"]
        assert probe["model_inputs"] == [0] and probe["seconds_remaining"] == 60
        assert "succeeded" in cli("session", "show", session)
        other = cli("session", "new", "--no-chat").strip()
        assert "pytorch" not in cli("session", "show", other)
        assert json.loads(cli("session", "artifacts", other)) == []
        assert json.loads(cli("session", "provenance", other)) == []
        cli("session", "detach", session, "--yes")
        assert "pytorch" not in cli("session", "show", session)
        [export] = json.loads(cli("session", "artifacts", session))
        assert export["name"] == "score.txt" and Path(export["path"]).read_text() == "22"
        bash, python = json.loads(cli("session", "provenance", session))
        assert bash["state"] == python["state"] == "succeeded"
        assert all(f"record {entry['record_id'][-8:]}" in output for entry in (bash, python))
        assert python["request"]["environment"] == "pytorch"
        [observed] = python["request"]["inputs_at_grant"]
        assert observed["index"] == 0 and observed["files"] == 1 and observed["bytes"] == 4
        assert observed["status"] == "complete" and len(observed["sha256"]) == 64
        assert bash["request"]["inputs_at_grant"] == [observed]
        assert "private-file" not in str(python) and str(data) not in str(python)
        runtime = python["request"]["runtime"]
        assert runtime["image"] == IMAGE and runtime["device"] == 2 and runtime["worker"] == "one"
        assert runtime["packages"]["torch"] == "2.9" and runtime["timeout_seconds"] == 60
        assert runtime["python_version"] == "3.12.3" and runtime["torch_cuda_version"] == "13.0"
        assert python["result"]["artifacts"] == [{k: export[k] for k in ("id", "sha256", "size_bytes")}]
        assert "score.txt" not in str(python) and "print(22)" not in str(python)
        assert json.loads(cli("session", "provenance", session, "--limit", "1")) == [bash]
        assert "started GPU command" not in caplog.text and str(data) not in caplog.text
        assert not list(work.glob(".khai-inputs-*"))


def test_grant_requires_local_approval_and_rolls_back_on_failed_probe(setup, monkeypatch):
    app, gateway, work, data, _ = setup
    monkeypatch.setattr(app.gpu._jobs, "run", AsyncMock(side_effect=ProviderError("no_gpu", "No GPU")))
    with TestClient(gateway, base_url="http://127.0.0.1") as client:
        route = "/v1/sessions"
        assert client.post(route, json={"gpu_worker": "one", "gpu": 2}).status_code == 422
        with request_inputs(work, (data,), GpuGrant("one", 2, 60)) as token:
            assert client.post(route, json={"input_grant": token}).status_code == 502
            assert client.post(route, json={"input_grant": token}).status_code == 422
        app.sandbox.release_inputs.assert_awaited_once()
        assert not client.get(route).json()["sessions"]
        with request_inputs(work, (), GpuGrant("one", 1, 60)) as token:
            assert client.post(route, json={"input_grant": token}).status_code == 409
        session = client.post(route).json()["session_id"]
        assert client.delete(f"{route}/{session}/gpu-command").status_code == 409


@pytest.mark.parametrize("args", [("--gpu-seconds", "10"), ("--gpu-worker", "../worker"),
                                  ("--gpu-worker", "one", "--gpu-seconds", "3601")])
def test_invalid_grants_do_not_contact_gateway(tmp_path, args):
    client = Mock()
    assert main(["session", "new", *args], environment={"KHAI_WORK_DIR": str(tmp_path)},
                client_factory=lambda _: client) == 1
    client.create_session.assert_not_called()


def test_local_worker_uses_only_selected_mount_roots_and_separate_state(tmp_path, monkeypatch):
    from khai.integrations.compute.workers import bootstrap

    run = AsyncMock()
    monkeypatch.setattr(bootstrap, "run_service", run)
    monkeypatch.setattr(bootstrap, "configure_logging", Mock())
    data = tmp_path / "data"
    data.mkdir()
    root = tmp_path / "private"
    args = ["execution", "worker", "--root", str(root), "--port", "2357", "--allow-input"]
    assert main([*args, str(data)], environment={}) == 0
    settings = run.await_args.args[0]
    assert settings.allowed_mount_roots == (root / "scratch", root / "commands", data)
    assert settings.host == "127.0.0.1" and settings.host_port == 2357
    assert settings.state_dir == root / "worker" and not settings.forward_job_output
    assert settings.data_dir is None
    assert main([*args, str(root)], environment={}) == 1
    run.assert_awaited_once()
