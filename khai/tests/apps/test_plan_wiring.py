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
from khai.apps.config.llm import DeftModelSettings, LLMSettings, NemoRelaySettings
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
    assert not {"exec_bash", "exec_python"} & (tools(CV_AGENT) | tools(PLAN_SUPERVISOR) | tools(settings.gateway))
    assert "`run-code`" not in built[CV_AGENT].instructions + built[PLAN_SUPERVISOR].instructions

    built[settings.gateway] = _build_agents(replace(settings, sandbox=SimpleNamespace(writable=())), RetrievalPorts()).intake.definition
    for agent in (settings.gateway, CV_AGENT, PLAN_SUPERVISOR):
        assert {"exec_bash", "exec_python", "skill_load"} <= tools(agent)
        assert "- `run-code`:" in built[agent].instructions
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

    def test_in_an_openshell_sandbox_scripts_run_in_place_reading_the_datasets_and_the_plans(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading") as threads:
            config, work = self.config(Path(folder), exec_image=None, exec_in_place=True)
            with mock.patch("khai.integrations.sandbox.confine.supported", return_value=True):
                sandbox = factory._code_sandbox(config)
        self.assertIsInstance(sandbox, LocalSandbox)
        self.assertEqual(sandbox._settings.read_only, (str((work / "data").resolve()), str(work / "state" / "work")))
        threads.Thread.assert_called_once()  # what an earlier gateway left is cleared in the background

    def test_scripts_may_change_the_derived_folder_of_the_working_folder_and_it_is_made_when_missing(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading"):
            config, work = self.config(Path(folder), exec_image=None, exec_in_place=True)
            self.assertFalse((work / "derived").exists())
            with mock.patch("khai.integrations.sandbox.confine.supported", return_value=True):
                sandbox = factory._code_sandbox(config)
            self.assertEqual(sandbox.writable, (str((work / "derived").resolve()),))
            self.assertTrue((work / "derived").is_dir())
            # the datasets and the plans stay read-only, whatever is in the derived folder
            self.assertEqual(sandbox._settings.read_only, (str((work / "data").resolve()), str(work / "state" / "work")))

    def test_a_derived_folder_that_cannot_be_made_is_a_warning_and_scripts_change_nothing_else(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading"):
            config, work = self.config(Path(folder), exec_image=None, exec_in_place=True)
            (work / "derived").write_text("a file, not a folder")
            with (
                mock.patch("khai.integrations.sandbox.confine.supported", return_value=True),
                self.assertLogs("khai.apps.bootstrap.factory", "WARNING") as logs,
            ):
                sandbox = factory._code_sandbox(config)
        self.assertEqual(sandbox.writable, ())
        self.assertIn("cannot change", logs.output[0])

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

    def test_a_gateway_on_the_host_runs_no_scripts_while_its_openshell_sandboxes_are_disabled(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading") as threads:
            config, _ = self.config(Path(folder), exec_image="python:3.12-slim-bookworm", exec_in_place=False)
            with self.assertLogs("khai.apps.bootstrap.factory", "WARNING") as logs:
                self.assertIsNone(factory._code_sandbox(config))
        self.assertIn("disabled until the openshell SDK is an approved dependency", logs.output[0])
        threads.Thread.assert_not_called()  # and no OpenShell gateway is asked for sandboxes to delete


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


@pytest.mark.parametrize("traced", [False, True])
def test_trace_headers_reach_both_the_harness_and_the_deft_provider(tmp_path, monkeypatch, traced):
    """KHAI_LLM_TRACE_HEADERS reaches the chat provider and the DEFT provider built from it (plan
    supervisor), so one tracing gateway sees each agent model call's correlation."""
    built = []
    from khai.integrations.llm import openai

    real = openai.OpenAICompatibleProvider

    def capture(config, *args, **kwargs):
        built.append(config)
        return real(config, *args, **kwargs)

    monkeypatch.setattr(openai, "OpenAICompatibleProvider", capture)
    monkeypatch.setenv("KHAI_LLM_API_KEY", "chat-key")
    llm = LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        deft=DeftModelSettings(model="vision", base_url="https://deft.example/v1"), trace_headers=traced,
    )
    settings = _AgentSettings(
        llm=llm, cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG), gateway=make_config(tmp_path).gateway_agent,
    )
    _build_agents(settings, RetrievalPorts())
    assert [(config.use_responses, config.trace_headers) for config in built] == [(False, traced), (True, traced)]


class _Relay:
    def __init__(self, url):
        self.url, self.calls = url, []

    def route(self, upstream, **options):
        self.calls.append((upstream, options))
        return self.url


@pytest.mark.parametrize("running", [True, False])
def test_nemo_relay_routes_the_harness_and_leaves_deft_direct(tmp_path, monkeypatch, running):
    """KHAI_NEMO_RELAY sends the harness provider to the Relay gateway started for KHAI_LLM_BASE_URL,
    with the correlation headers; the DEFT provider keeps its own endpoint and no headers. When Relay
    does not run, the harness calls its endpoint directly."""
    built = []
    from khai.integrations.llm import openai

    real = openai.OpenAICompatibleProvider

    def capture(config, *args, **kwargs):
        built.append(config)
        return real(config, *args, **kwargs)

    monkeypatch.setattr(openai, "OpenAICompatibleProvider", capture)
    monkeypatch.setenv("KHAI_LLM_API_KEY", "chat-key")
    llm = LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        deft=DeftModelSettings(model="vision", base_url="https://deft.example/v1"),
        nemo_relay=NemoRelaySettings(otlp_endpoint="https://traces.example/v1/traces"),
    )
    relay = _Relay("http://127.0.0.1:41234/v1" if running else None)
    settings = _AgentSettings(
        llm=llm, cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG), gateway=make_config(tmp_path).gateway_agent,
        relay=relay,
    )
    _build_agents(settings, RetrievalPorts())
    assert relay.calls == [("https://chat.example/v1", {
        "binary": "nemo-relay", "otlp_endpoint": "https://traces.example/v1/traces", "service_name": "khai",
    })]
    chat, plan = built
    if running:
        assert (chat.base_url, chat.allow_http, chat.trace_headers) == ("http://127.0.0.1:41234/v1", True, True)
    else:
        assert (chat.base_url, chat.allow_http, chat.trace_headers) == ("https://chat.example/v1", False, False)
    assert (plan.base_url, plan.trace_headers) == ("https://deft.example/v1", False)


@pytest.mark.parametrize("tracing", [True, False])
def test_sdk_mode_calls_the_model_directly_only_while_tracing_in_process(tmp_path, monkeypatch, tracing):
    """KHAI_NEMO_RELAY_MODE=sdk: with the in-process tracer running, the harness calls its endpoint
    directly (no Relay gateway); when it is not running, the harness falls back to the gateway."""
    built = []
    from khai.integrations.llm import openai

    real = openai.OpenAICompatibleProvider

    def capture(config, *args, **kwargs):
        built.append(config)
        return real(config, *args, **kwargs)

    monkeypatch.setattr(openai, "OpenAICompatibleProvider", capture)
    monkeypatch.setenv("KHAI_LLM_API_KEY", "chat-key")
    llm = LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        nemo_relay=NemoRelaySettings(mode="sdk"),
    )
    relay = _Relay("http://127.0.0.1:41234/v1")
    settings = _AgentSettings(
        llm=llm, cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG), gateway=make_config(tmp_path).gateway_agent,
        relay=relay, sdk_tracing=tracing,
    )
    _build_agents(settings, RetrievalPorts())
    (chat,) = built
    if tracing:
        assert relay.calls == [] and chat.base_url == "https://chat.example/v1"
    else:
        assert len(relay.calls) == 1 and chat.base_url == "http://127.0.0.1:41234/v1"


@pytest.mark.parametrize(("value", "mode"), [("", "gateway"), ("gateway", "gateway"), (" SDK ", "sdk")])
def test_nemo_relay_mode_is_read_from_the_environment(value, mode):
    settings = NemoRelaySettings.from_environment({"KHAI_NEMO_RELAY": "true", "KHAI_NEMO_RELAY_MODE": value})
    assert settings is not None and settings.mode == mode


def test_an_unknown_nemo_relay_mode_is_refused():
    from khai.core.errors import ValidationError

    with pytest.raises(ValidationError):
        NemoRelaySettings.from_environment({"KHAI_NEMO_RELAY": "true", "KHAI_NEMO_RELAY_MODE": "proxy"})


def test_nemo_relay_mode_stays_out_of_the_saved_configuration():
    from khai.apps.config.workspace import ENVIRONMENT_ONLY

    assert "KHAI_NEMO_RELAY_MODE" in ENVIRONMENT_ONLY


class _PluginRelay:
    def __init__(self, path):
        self.path, self.calls = path, []

    def plugin_config(self, otlp_endpoint, service_name):
        self.calls.append((otlp_endpoint, service_name))
        return self.path


def test_sdk_tracing_starts_once_attaches_the_tracer_and_detaches_it_on_close(tmp_path, monkeypatch):
    from khai.core.contracts.scope import AccessScope
    from khai.core.telemetry import TelemetryRecorder
    from khai.core.tracing import NO_TRACER
    from khai.integrations.llm import relay_sdk

    events = []

    async def start(self, path):
        events.append(("start", path))
        return True

    async def stop(self):
        events.append(("stop",))

    monkeypatch.setattr(relay_sdk.RelayTracer, "start", start)
    monkeypatch.setattr(relay_sdk.RelayTracer, "stop", stop)
    monkeypatch.setattr(factory.importlib.util, "find_spec", lambda name: object())
    recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    relay = _PluginRelay(tmp_path / "plugins.toml")
    tracing = factory._SdkTracing(relay, recorder)
    llm = LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        nemo_relay=NemoRelaySettings(mode="sdk", otlp_endpoint="https://traces.example/v1/traces"),
    )

    async def scenario():
        await tracing.start(llm)
        await tracing.start(llm)  # a later profile never starts it again
        assert tracing.active and isinstance(recorder.tracer, relay_sdk.RelayTracer)
        await tracing.close()

    asyncio.run(scenario())
    assert relay.calls == [("https://traces.example/v1/traces", "khai")]
    assert events == [("start", tmp_path / "plugins.toml"), ("stop",)]
    assert not tracing.active and recorder.tracer is NO_TRACER


@pytest.mark.parametrize("case", ["gateway_mode", "no_recorder", "no_package"])
def test_sdk_tracing_stays_off_without_what_it_needs(tmp_path, monkeypatch, case):
    from khai.core.contracts.scope import AccessScope
    from khai.core.telemetry import TelemetryRecorder

    recorder = None if case == "no_recorder" else TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    monkeypatch.setattr(factory.importlib.util, "find_spec", lambda name: None if case == "no_package" else object())
    relay = _PluginRelay(tmp_path / "plugins.toml")
    tracing = factory._SdkTracing(relay, recorder)
    llm = LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        nemo_relay=NemoRelaySettings(mode="gateway" if case == "gateway_mode" else "sdk"),
    )
    asyncio.run(tracing.start(llm))
    assert not tracing.active and relay.calls == []
