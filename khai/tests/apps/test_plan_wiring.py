# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan runtime the factory composes: the plan supervisor; and the start line that says where the
gateway keeps its state."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest
from apps_support import make_config
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
from khai.harness.agents.cv_agent import CV_AGENT
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT
from khai.harness.agents.plan_supervisor import PLAN_SUPERVISOR

from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.registry import ToolContext

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.factory import _Agents, _AgentSettings, _build_agents, _log_paths, _plan_runtime
from khai.apps.config.cv import BUILTIN_CV_CONFIG, PlanRuntimeSettings
from khai.apps.config.llm import DeftModelSettings, LLMSettings
from khai.integrations.sandbox import LocalSandbox


@pytest.mark.parametrize(("keyed", "same_url"), [(False, False), (True, False), (True, True)])
def test_supervisor_tools_and_inference_use_only_the_deft_profile(tmp_path, monkeypatch, keyed, same_url):
    chat_url = "https://chat.example/v1"
    profile = DeftModelSettings(
        model="vision", base_url=chat_url if same_url else "https://deft.example/v1", api_key_set=keyed,
    )
    llm = LLMSettings(
        model_name="chat", base_url=chat_url, max_context_tokens=8192, max_output_tokens=512, deft=profile,
    )
    monkeypatch.setenv("KHAI_LLM_API_KEY", "chat-key")
    monkeypatch.setenv("KHAI_DEFT_API_KEY", "vision-key" if keyed else "")
    requests = []

    def reply(request):
        body = json.loads(request.content)
        requests.append((str(request.url), request.headers.get("Authorization"), body))
        if request.url.path.endswith("/chat/completions"):
            message = {"role": "assistant", "content": "ready"}
            if len(requests) == 1:
                message["tool_calls"] = [{"type": "function", "id": "cv1", "function": {
                    "name": "cv_agent", "arguments": json.dumps({"instruction": "propose", "intent": "check"}),
                }}]
            reason = "tool_calls" if "tool_calls" in message else "stop"
            return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": reason}]})
        if "tools" in body:
            assert all(tool["strict"] is False for tool in body["tools"])
            tools = [tool["name"] for tool in body["tools"]]
            if not any(item.get("type") == "function_call_output" for item in body["input"]):
                return httpx.Response(200, json={"status": "completed", "output": [{
                    "type": "function_call", "name": tools[0], "arguments": "{}", "call_id": "call1",
                }]})
            calls = [item for item in body["input"] if item.get("call_id") == "call1"]
            assert [item["type"] for item in calls] == ["function_call", "function_call_output"]
        return httpx.Response(200, json={
            "status": "completed", "model": "vision-served", "output_text": '{"ok":true}',
            "usage": {"input_tokens": 23, "output_tokens": 7},
        })

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reply), **kw))
    settings = _AgentSettings(
        llm=llm, cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG), gateway=make_config(tmp_path).gateway_agent,
    )
    agents = _build_agents(settings, RetrievalPorts())
    assert agents.intake.model.model.name == "chat"
    intake_context = ToolContext(owner="owner", max_handoffs=1)
    asyncio.run(agents.intake.reply(intake_context, (), "check"))
    assert len(intake_context.agent_runs) == 1
    assert intake_context.agent_runs[0].error is None
    assert [(url, auth, body["model"]) for url, auth, body in requests] == [
        (chat_url + "/chat/completions", "Bearer chat-key", "chat"),
    ] * 3
    # Check the system instructions delivered to Intake and to the CV agent it calls.
    for _, _, body in requests[:2]:
        instructions = "\n".join(msg["content"] for msg in body["messages"] if msg["role"] == "system")
        for setting in ("KHAI_LLM_MODEL", "KHAI_LLM_BASE_URL", "KHAI_DEFT_MODEL", "KHAI_DEFT_BASE_URL"):
            assert setting in instructions
        assert "deft_not_configured" in instructions
        assert "astra_attribute" in instructions
        serialized = json.dumps(body)
        assert "chat-key" not in serialized
        assert "vision-key" not in serialized
    requests.clear()
    run = asyncio.run(agents.supervisor.supervise("owner", "plan-1", None, ()))
    assert run.error is None
    assert len(requests) == 2
    assert requests[0][2]["tools"][-1]["name"] == "skill_load"
    # The supervisor's prompt lists its skills; their instructions arrive only through skill_load.
    system = requests[0][2]["input"][0]["content"]
    assert "- `run-report`:" in system and "- `next-teacher`:" in system and "- `plan-command`:" in system
    assert "mined_selection.json" not in system and "supports_epochs" not in system
    assert all((url, key, body["model"]) == (
        profile.base_url + "/responses", "Bearer vision-key" if keyed else None, profile.model,
    ) for url, key, body in requests)

    chat_only = _build_agents(replace(settings, llm=replace(llm, deft=None)), RetrievalPorts())
    assert chat_only.intake is not None
    assert chat_only.supervisor is None


def test_with_a_sandbox_intake_the_cv_agent_and_the_plan_supervisor_can_run_scripts(tmp_path, monkeypatch):
    built = {}  # each agent's definition, as the factory builds it

    def record(cls):
        class Recording(cls):
            def __init__(self, definition, llm, builder):
                built[definition.ref] = definition
                super().__init__(definition, llm, builder)

        return Recording

    monkeypatch.setattr(factory, "SubAgent", record(factory.SubAgent))
    monkeypatch.setattr(factory, "PlanSupervisor", record(factory.PlanSupervisor))
    llm = LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        deft=DeftModelSettings(model="vision", base_url="https://deft.example/v1"),
    )
    settings = _AgentSettings(
        llm=llm, cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG), gateway=make_config(tmp_path).gateway_agent,
    )

    def tools(agent):
        return {ref.name for ref in built[agent].allowed_tools}

    built[settings.gateway] = _build_agents(settings, RetrievalPorts()).intake.definition
    intake_only = {
        "inspect_reference", "compare_results", "start_process", "read_process", "stop_process", "list_processes",
        "list_files", "search_files", "copy_project", "apply_patch", "workspace_diff",
    }
    disabled = tools(CV_AGENT) | tools(PLAN_SUPERVISOR) | tools(settings.gateway) | tools(FEEDBACK_AGENT)
    assert not {"exec_bash", "exec_python", *intake_only} & disabled
    assert "`run-code`" not in built[CV_AGENT].instructions + built[PLAN_SUPERVISOR].instructions

    enabled = replace(settings, sandbox=SimpleNamespace(writable=(), run_process=mock.AsyncMock()), provenance=mock.Mock())
    built[settings.gateway] = _build_agents(enabled, RetrievalPorts()).intake.definition
    for agent in (settings.gateway, CV_AGENT, PLAN_SUPERVISOR):
        assert {"exec_bash", "exec_python", "skill_load"} <= tools(agent)
        assert "- `run-code`:" in built[agent].instructions
    for agent in (CV_AGENT, PLAN_SUPERVISOR):
        versions = {ref.name: ref.version for ref in built[agent].allowed_tools}
        assert versions["exec_python"] == versions["exec_bash"] == "1"
    # The Feedback agent already has its own, unrelated evidence reader.
    for agent, version in ((settings.gateway, "scratch-1"), (FEEDBACK_AGENT, "1")):
        assert [ref.version for ref in built[agent].allowed_tools if ref.name == "read_file"] == [version]
    assert intake_only <= tools(settings.gateway)
    assert intake_only.isdisjoint(tools(CV_AGENT) | tools(PLAN_SUPERVISOR) | tools(FEEDBACK_AGENT))
    assert not {"exec_bash", "exec_python"} & tools(FEEDBACK_AGENT)


class CodeSandboxTests(unittest.TestCase):
    """``_code_sandbox``: where agents run their scripts, by where the gateway runs."""

    def config(self, root: Path, **changes):
        work = root / "work"
        work.mkdir()
        stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
        (work / "site.json").write_text(json.dumps({"stores": stores}))
        cv = KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG, work_dir=work, log_dir=work / "logs" / "gateway")
        return replace(make_config(root), cv=cv, **changes), work

    def test_cv_does_not_implicitly_grant_site_paths_or_create_a_shared_derived_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            config, work = self.config(Path(folder), exec_image=None, exec_in_place=True)
            with (
                mock.patch("khai.integrations.sandbox.confine.supported", return_value=True),
                mock.patch("khai.integrations.sandbox.confine.check_launcher"),
                mock.patch.object(LocalSandbox, "reap", return_value=0) as reap,
            ):
                sandbox = factory._code_sandbox(config)
            self.assertIsInstance(sandbox, LocalSandbox)
            self.assertEqual(sandbox._settings.read_only, ())
            self.assertEqual(sandbox.writable, ())
            self.assertIsNone(sandbox._settings.inputs)
            self.assertFalse((work / "derived").exists())
            reap.assert_called_once()
            asyncio.run(sandbox.close())

    def test_scratch_never_loads_a_cv_grant_even_if_the_site_file_is_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            from khai.apps.config.execution import ExecutionSettings

            config, work = self.config(
                Path(folder), exec_image=None, exec_in_place=True, execution=ExecutionSettings(mode="scratch")
            )
            (work / "script-inputs.json").write_text("invalid")
            with (
                mock.patch("khai.integrations.sandbox.confine.supported", return_value=True),
                mock.patch("khai.integrations.sandbox.confine.check_launcher"),
                mock.patch.object(LocalSandbox, "reap", return_value=0),
            ):
                sandbox = factory._code_sandbox(config)
            self.assertIsNone(sandbox._settings.inputs)
            self.assertEqual((sandbox.writable, sandbox._settings.read_only), ((), ()))
            asyncio.run(sandbox.close())

    def test_without_landlock_a_gateway_in_a_sandbox_runs_no_scripts(self):
        with tempfile.TemporaryDirectory() as folder:
            config, _ = self.config(Path(folder), exec_image=None, exec_in_place=True)
            with (
                mock.patch("khai.integrations.sandbox.confine.supported", return_value=False),
                self.assertLogs("khai.apps.bootstrap.factory", "WARNING") as logs,
            ):
                self.assertIsNone(factory._code_sandbox(config))
        self.assertIn("no Landlock", logs.output[0])

    def test_a_gateway_in_a_container_runs_no_scripts(self):
        with tempfile.TemporaryDirectory() as folder:
            config, _ = self.config(Path(folder), exec_image=None, exec_in_place=False)
            self.assertIsNone(factory._code_sandbox(config))

    def test_a_gateway_on_the_host_does_not_contact_openshell_by_default(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("khai.integrations.sandbox.openshell.OpenShellSandbox") as host:
            config, _ = self.config(Path(folder), exec_image="python:3.12-slim-bookworm", exec_in_place=False)
            self.assertIsNone(factory._code_sandbox(config))
        host.assert_not_called()


class GatewayPathsTests(unittest.TestCase):
    """``gateway.paths``: each database, folder and store the gateway keeps its state in, once at start."""

    def test_the_start_line_names_the_databases_the_work_folders_and_the_sites_stores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "work"
            work.mkdir()
            stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
            (work / "site.json").write_text(json.dumps({"stores": stores}))
            cv = KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG, work_dir=work, log_dir=work / "logs" / "gateway")
            config = replace(make_config(root), cv=cv)
            with self.assertLogs("khai.apps.bootstrap.factory", "INFO") as logs:
                _log_paths(config, SimpleNamespace(root=work / "gears" / "compute"))
            (line,) = [record.khai_event_fields for record in logs.records if record.getMessage() == "gateway.paths"]
            gears = work / "gears"
            self.assertEqual(
                line,
                {
                    "database": str(root / "khai.db"),
                    "work_dir": str(work),
                    "logs": str(work / "logs" / "gateway"),
                    "cv_config": str(BUILTIN_CV_CONFIG),
                    "cv_database": str(work / "state" / "loop.sqlite"),
                    "plans": str(work / "state" / "work"),
                    "site": str(work / "site.json"),
                    "jobs": str(gears / "compute" / "jobs"),
                    "runner": str(gears / "runner"),
                    "gear_sessions": str(gears / "sessions"),
                    "datasets": str((work / "data").resolve()),
                    "models": str((work / "models").resolve()),
                    "compute_journal": str(gears / "compute" / "journal"),
                },
            )

    def test_without_the_cv_service_only_the_conversation_database_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertLogs("khai.apps.bootstrap.factory", "INFO") as logs:
                _log_paths(make_config(Path(folder)), None)
        (line,) = [record.khai_event_fields for record in logs.records if record.getMessage() == "gateway.paths"]
        self.assertEqual(line, {"database": str(Path(folder) / "khai.db")})


class PlanWiringTests(unittest.TestCase):
    def setUp(self):
        self.cv = KhaiCvToolSettings(config_path=Path("khai-cv.json"))

    def test_the_plans_actions_run_on_the_injected_compute_backend_and_model_store(self):
        compute, store, check = object(), object(), object()
        endpoint = {"model": "vlm", "base_url": "https://llm.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
        vlm = {"model": "qwen3-vl", "base_url": "http://10.0.0.5:8000/v1", "api_key_env": "KHAI_VLM_API_KEY"}
        credentials = {"KHAI_LLM_API_KEY": "https://llm.example/v1", "KHAI_VLM_API_KEY": "http://10.0.0.5:8000/v1"}
        sdg = {
            "generator": {"base_url": "http://127.0.0.1:8091/v1", "model": "Tongyi-MAI/Z-Image-Turbo"},
            "verifier": {"base_url": "https://verifier.example"},
        }
        cv = KhaiCvToolSettings(
            config_path=Path("khai-cv.json"),
            work_dir=Path("/work"),
            compute=compute,
            model_store=store,
            llm_endpoint=endpoint,
            vlm_endpoint=vlm,
            sdg_endpoint=sdg,
            credentials=credentials,
            vlm_check=check,
        )
        agents = _Agents(intake=object(), supervisor=object())
        calls = []

        with mock.patch("khai.apps.bootstrap.factory.run_action", lambda *args, **kw: calls.append(kw)):
            runtime = _plan_runtime(cv, agents, PlanRuntimeSettings(poll_seconds=5))
            runtime.scheduler._backend.queue()

        self.assertEqual(
            calls,
            [
                {
                    "compute": compute,
                    "model_store": store,
                    "base": Path("/work"),
                    "telemetry": None,
                    "llm_endpoint": endpoint,
                    "vlm_endpoint": vlm,
                    "credentials": credentials,
                    "vlm_check": check,
                    "sdg_endpoint": sdg,
                }
            ],
        )

    def test_no_plan_runtime_without_a_plan_supervisor_or_when_it_is_off(self):
        self.assertIsNone(_plan_runtime(self.cv, _Agents(intake=object()), PlanRuntimeSettings()))
        agents = _Agents(intake=object(), supervisor=object())
        self.assertIsNone(_plan_runtime(self.cv, agents, PlanRuntimeSettings(poll_seconds=0)))


if __name__ == "__main__":
    unittest.main()
