# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One real Intake turn routes CPU, granted PyTorch and approved worker calls independently."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from test_execution import configured, scripted_chat
from test_unified_gateway import _with_training

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.host_inputs import GpuGrant, request_inputs
from khai.apps.gateway.service import SessionService
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.harness.tools.registry import execution_owner
from khai.integrations.compute import connections, target_jobs


def test_one_intake_turn_uses_three_execution_routes_with_training_enabled(tmp_path, monkeypatch):
    inventory, env = _with_training(tmp_path)
    config = configured(
        tmp_path, **env, KHAI_EXECUTION_MAX_TOOL_CALLS="8",
        KHAI_LLM_MAX_CONTEXT_TOKENS="131072", KHAI_CONTEXT_COMPACTION="false",
    )
    monkeypatch.setattr(connections, "listener_tls", Mock(side_effect=AssertionError))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(factory, "_build_worker_listener", Mock(side_effect=AssertionError))
    launched, probes = [], []
    approved = ["compile", "--target", "$literal"]
    expected = {"cleanup": "confirmed", "exit_code": 0, "stderr": ""}

    async def cpu(registration, image, *, interpreter, script, workspace, inputs, **kwargs):
        assert registration.worker_id == "cpu" and image == inventory["workers"]["cpu"]["image"]
        assert inputs == b"[]" and workspace == b"{}"
        launched.append((registration.worker_id, interpreter, script))
        return {**expected, "stdout": "cpu result"}, workspace

    async def gpu(registration, project, job, timeout, on_event):
        assert registration.worker_id == "gpu" and project.container.resources.gpu_devices == ("0",)
        assert project.container.image == config.execution.gpu_image
        source = (Path(job.container.mounts[1].source) / "script").read_text()
        interpreter = json.loads(job.container.argv[-1])["interpreter"]
        if interpreter == "probe":
            return {**expected, "stdout": json.dumps({
                "schema": "khai.gpu-probe.v1", "gpu_name": "H100", "memory_bytes": 8 * 1024**3,
                "cuda": True, "model_inputs": [], "packages": {
                    "torch": "2.4", "transformers": None, "Pillow": None, "numpy": "2",
                    "safetensors": None, "sentencepiece": None,
                },
            })}
        assert timeout <= 100
        launched.append((registration.worker_id, interpreter, source))
        return {**expected, "stdout": "gpu result", "job_id": job.submission_key}

    async def target(channel, registration, journals, message, files, staging, stop):
        assert registration.worker_id == "edge" and not files and message["device"] is None
        assert message["image"] == inventory["workers"]["edge"]["environments"]["tools"]
        if message["interpreter"] == "probe":
            probes.append(registration.worker_id)
            result = json.dumps({"architecture": "x86_64", "cuda": False})
        else:
            launched.append((registration.worker_id, message["interpreter"], message["argv"]))
            result = "target result"
        return {**expected, "artifacts": [], "stdout": result}

    def use_cpu(discovery):
        available = discovery["output"]
        assert available["scratch"]["available"] and available["pytorch"]["available"]
        target = available["targets"]["compile"]
        assert target["available"] and target["cached"] and target["runtime"]["cuda"] is False
        assert probes == ["edge"]  # Discovery reused the approval preflight.
        assert "certificate_sha256" not in str(available)
        return "exec_bash", {"script": "echo private-cpu"}

    def use_gpu(cpu_result):
        assert cpu_result["output"]["stdout"] == "cpu result"
        return "exec_python", {"environment": "pytorch", "script": "print('private-gpu')"}

    async def run():
        steps = [
            ("execution_environments", {}),
            ("exec_bash", {"target": "compile", "argv": approved}),
        ]
        requests = scripted_chat(monkeypatch, steps, answer=lambda out: (
            out["approval_id"] if out.get("state") == "pending" else out["stdout"]
        ))
        app = await factory.ApplicationFactory(config).open()
        try:
            assert app.cv_compute and app.gpu_smoke is None
            listener = app.worker_listener
            registrations = tuple(
                WorkerRegistration(
                    scope=config.scope, worker_id=name, instance_id="instance-" + name,
                    runtime=entry["runtime"], target_id=entry["target_id"],
                    gpus=tuple(GpuInfo(index=int(i), name="H100", uuid=uuid)
                               for i, uuid in entry.get("gpu_devices", {}).items()),
                ) for name, entry in reversed(inventory["workers"].items())
            )
            monkeypatch.setattr(listener, "workers", lambda: registrations)
            monkeypatch.setattr(listener, "is_connected", lambda worker_id: True)
            monkeypatch.setattr(app.sandbox._jobs, "run_session", cpu)
            monkeypatch.setattr(app.gpu._jobs, "_run", gpu)
            monkeypatch.setattr(target_jobs, "registered_transfer", target)
            sessions = SessionService(app.sessions, inputs=app.host_inputs(tmp_path))
            with request_inputs(tmp_path, (), GpuGrant("gpu", 0, 100)) as token:
                session = await sessions.create(token)
            session_id = session["session_id"]
            owner = execution_owner((await app.sessions.restore(session_id)).key)
            review = await app.chat.start_turn(session_id, "Request review of the compile step", show_commands=True)
            events = [event async for event in review.events()]
            await review.result()
            approval, = [e.data["content"] for e in events if e.name == "message"]
            assert not any(e.name.startswith("command") for e in events)
            assert "$literal" not in str(events)
            assert not launched and probes == ["edge"]
            assert not (await sessions.provenance(session_id))["records"]
            pending = app.targets.store.inspect(approval)
            assert pending["owner"] == owner and pending["state"] == "pending"
            assert pending["manifest"]["argv"] == approved
            app.targets.store.decide(approval, True)

            def use_target(gpu_result):
                assert gpu_result["output"]["stdout"] == "gpu result"
                return "exec_bash", {"approval_id": approval}

            steps[:] = [("execution_environments", {}), use_cpu, use_gpu, use_target]
            requests.clear()
            turn = await app.chat.start_turn(session_id, "Run the CPU, GPU and reviewed compile steps")
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["content"] for e in events if e.name == "message"] == ["target result"]
            assert launched == [
                ("cpu", "bash", "echo private-cpu"), ("gpu", "python", "print('private-gpu')"),
                ("edge", "argv", approved),
            ]
            assert probes == ["edge", "edge"]  # Launch still checked the approved target.
            assert "refresh=true" in requests[0]["messages"][0]["content"]
            names = [tool["function"]["name"] for tool in requests[0]["tools"]]
            assert len(names) == len(set(names))
            assert {
                "exec_bash", "exec_python", "execution_environments", "list_files", "read_file", "search_files",
            } <= set(names)
            assert "feedback_agent" in names
            assert {"plan_search", "plan_observations"}.isdisjoint(names)
            fields = {
                item["function"]["name"]: item["function"]["parameters"]["properties"]
                for item in requests[0]["tools"]
            }
            for key in ("project", "process"):
                assert [name for name, props in fields.items() if key in props] == ["exec_bash"]
            assert "project.base_id" in requests[0]["messages"][0]["content"]
            assert "Pass process alone" in requests[0]["messages"][0]["content"]
            for name in ("exec_python", "exec_bash"):
                assert {"request_id", "yield_ms"} <= fields[name].keys()
            for retired in (
                "exec_command", "ask_approval", "copy_project", "apply_patch", "workspace_diff",
                "start_process", "read_process", "list_processes", "stop_process",
                "inspect_reference", "compare_results",
            ):
                assert retired not in names and retired not in requests[0]["messages"][0]["content"]
            assert app.targets.store.inspect(approval)["state"] == "consumed"
            records = (await sessions.provenance(session_id))["records"]
            assert [item["request"]["environment"] for item in records] == ["compile", "pytorch", "scratch"]
            assert all(item["state"] == "succeeded" for item in records)
            assert all(text not in str(records) for text in ("private-cpu", "private-gpu", "$literal"))
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(run())
