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
from apps_support import made_up_plans, make_config
from khai.core.contracts.llm import LLMRequest, Message, Role
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.agents.cv_agent import CV_AGENT
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT
from khai.harness.agents.plan_supervisor import PLAN_SUPERVISOR

from khai.harness.cv.plan.gateway import OBJECTS_FOLDER, STEPS_FOLDER
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.registry import ToolContext

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.factory import _Agents, _AgentSettings, _build_agents, _log_paths, _plan_runtime
from khai.apps.config.cv import PlanRuntimeSettings
from khai.apps.config.llm import DeftModelSettings, LLMSettings, NemoRelaySettings
from khai.integrations.sandbox import LocalSandbox, OpenShellSandbox, OpenShellSandboxSettings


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
        llm=llm, cv=KhaiCvToolSettings(work_dir=tmp_path), gateway=make_config(tmp_path).gateway_agent,
        plans=made_up_plans(),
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
    assert "- `next-gear`:" in system and "- `workflow-yaml`:" in system and "- `plan-command`:" in system
    assert "apiVersion: khai.workflow/v1" not in system
    assert all((url, key, body["model"]) == (
        profile.base_url + "/responses", "Bearer vision-key" if keyed else None, profile.model,
    ) for url, key, body in requests)

    requests.clear()  # the agents that do steps of a workflow have the supervisor's model
    messages = (Message(role=Role.USER, content="check"),)
    asked = LLMRequest(request_id="r1", model=agents.steps.config, messages=messages)
    asyncio.run(agents.steps.llm.generate(asked))
    [(url, key, body)] = requests
    assert (url, key, body["model"]) == (
        profile.base_url + "/responses", "Bearer vision-key" if keyed else None, profile.model,
    )

    chat_only = _build_agents(replace(settings, llm=replace(llm, deft=None)), RetrievalPorts())
    assert chat_only.intake is not None
    assert chat_only.supervisor is None and chat_only.steps is None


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
        llm=llm, cv=KhaiCvToolSettings(work_dir=tmp_path), gateway=make_config(tmp_path).gateway_agent,
        plans=made_up_plans(),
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

    both = replace(settings, sandbox=SimpleNamespace(writable=()), gpu=mock.AsyncMock())
    built[settings.gateway] = _build_agents(both, RetrievalPorts()).intake.definition
    for agent, version in ((settings.gateway, "2"), (CV_AGENT, "1"), (PLAN_SUPERVISOR, "1")):
        script_refs = [ref for ref in built[agent].allowed_tools if ref.name.startswith("exec_")]
        assert len(script_refs) == 2 and all(ref.version == version for ref in script_refs)
    assert "- `model-catalog`:" in built[settings.gateway].instructions
    assert "- `model-catalog`:" not in built[CV_AGENT].instructions


@pytest.mark.parametrize("local,remote", [(True, False), (False, True), (True, True)])
def test_intake_without_cv_can_use_scripts_but_has_no_plan_tools(tmp_path, local, remote):
    settings = _AgentSettings(
        llm=LLMSettings(model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512),
        cv=None, gateway=make_config(tmp_path).gateway_agent,
        sandbox=SimpleNamespace(writable=()) if local else None,
        gpu=mock.AsyncMock() if remote else None,
    )
    intake = _build_agents(settings, RetrievalPorts()).intake.definition
    assert {ref.name for ref in intake.allowed_tools} == {"exec_bash", "exec_python", "skill_load"}
    assert {ref.version for ref in intake.allowed_tools if ref.name.startswith("exec_")} == (
        {"2"} if remote else {"1"}
    )
    assert intake.limits.max_tool_calls > 0 and intake.limits.max_model_turns > 1
    assert all(f"- `{name}`:" in intake.instructions for name in ("run-code", "data-gear", "model-catalog"))


def test_configured_worker_is_available_in_a_gateway_without_plans_or_a_local_sandbox(tmp_path):
    from khai.apps.config.worker_listener import WorkerListenerConfig

    async def check():
        config = replace(
            make_config(tmp_path),
            llm=LLMSettings(model_name="chat", base_url="https://chat.example/v1",
                            max_context_tokens=8192, max_output_tokens=512),
            worker_listener=WorkerListenerConfig(host="127.0.0.1", port=0),
            worker_exec_image="registry.example/tools@sha256:" + "a" * 64,
        )
        application = await factory.ApplicationFactory(config).open()
        try:
            assert application.sandbox is None and application.cv_plans is None
            assert application.cv_compute.listener is application.worker_listener
            refs = application.chat._agent.definition.allowed_tools
            assert {ref.name for ref in refs if ref.version == "2"} == {"exec_bash", "exec_python"}
        finally:
            await application.chat.close()
            await application.close_resources()

    asyncio.run(check())


def test_no_cv_sandbox_uses_the_pinned_image_and_mounts_no_host_data(tmp_path):
    image = "registry.example/tao-pytorch@sha256:" + "a" * 64
    config = replace(make_config(tmp_path), cv=None, exec_image=image)
    with (
        mock.patch("khai.integrations.sandbox.openshell.missing", return_value=None),
        mock.patch.object(factory, "threading"),
    ):
        settings = factory._code_sandbox(config)._settings
    assert not settings.read_only and not settings.writable
    assert settings.image == image


TRACED = {
    "KHAI_NEMO_RELAY": "true",
    "KHAI_NEMO_RELAY_OTLP_ENDPOINT": "https://traces.example/v1/traces",
    "KHAI_NEMO_RELAY_SERVICE_NAME": "khai-test",
    "AURA_OTLP_AUTHORIZATION": "Basic dGVzdA==",
}


def test_the_gap_analyses_export_their_traces_where_the_gateway_does():
    tracing = factory._job_tracing(TRACED)
    assert (tracing.endpoint, tracing.service_name, tracing.key) == (
        "https://traces.example/v1/traces", "khai-test", "AURA_OTLP_AUTHORIZATION",
    )
    assert "dGVzdA" not in repr(tracing)


@pytest.mark.parametrize("changes", [
    {"KHAI_NEMO_RELAY": "false"},
    {"KHAI_NEMO_RELAY": "perhaps"},
    {"KHAI_NEMO_RELAY_OTLP_ENDPOINT": ""},
    {"KHAI_NEMO_RELAY_OTLP_ENDPOINT": "not a url"},
    {"AURA_OTLP_AUTHORIZATION": " "},
])
def test_without_tracing_an_endpoint_or_a_credential_no_job_is_traced(changes):
    """A Job must not ask for a credential that the gateway does not have: it would fail."""
    assert factory._job_tracing({**TRACED, **changes}) is None


class CodeSandboxTests(unittest.TestCase):
    """``_code_sandbox``: where agents run their scripts, by where the gateway runs."""

    def config(self, root: Path, **changes):
        work = root / "work"
        work.mkdir()
        cv = KhaiCvToolSettings(work_dir=work, log_dir=work / "logs" / "gateway")
        return replace(make_config(root), cv=cv, **changes), work

    def test_in_an_openshell_sandbox_scripts_run_in_place_reading_the_datasets_and_the_plans(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading") as threads:
            config, work = self.config(Path(folder), exec_image=None, exec_in_place=True)
            with mock.patch("khai.integrations.sandbox.confine.supported", return_value=True):
                sandbox = factory._code_sandbox(config)
        self.assertIsInstance(sandbox, LocalSandbox)
        self.assertEqual(sandbox._settings.read_only, (str((work / "data").resolve()), str(work / "state" / "work")))
        threads.Thread.assert_called_once()  # what an earlier gateway left is cleared in the background

    def test_what_the_plans_keep_closed_is_closed_to_scripts_from_then_on(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading"):
            config, _ = self.config(Path(folder), exec_image=None, exec_in_place=True)
            plans = SimpleNamespace(closed_folders=lambda: ["/data/test"])
            with mock.patch("khai.integrations.sandbox.confine.supported", return_value=True):
                sandbox, without = factory._code_sandbox(config, plans), factory._code_sandbox(config)
        self.assertEqual(sandbox._settings.closed(), ["/data/test"])
        self.assertEqual(list(without._settings.closed()), [])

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

    def test_on_the_host_scripts_run_in_openshell_sandboxes_with_the_same_folders(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading") as threads:
            config, work = self.config(Path(folder), exec_image="tools:1", exec_in_place=False)
            plans = SimpleNamespace(closed_folders=lambda: ["/data/test"])
            with mock.patch("khai.integrations.sandbox.openshell.missing", return_value=None):
                sandbox = factory._code_sandbox(config, plans)
        self.assertIsInstance(sandbox, OpenShellSandbox)
        settings = sandbox._settings
        self.assertEqual(settings.image, "tools:1")
        self.assertEqual(settings.read_only, (str((work / "data").resolve()), str(work / "state" / "work")))
        self.assertEqual(settings.closed(), ["/data/test"])
        self.assertEqual(settings.writable, (str((work / "derived").resolve()),))
        threads.Thread.assert_called_once()  # what an earlier gateway left is deleted in the background

    def test_each_working_folder_is_a_site_of_its_own_in_openshell(self):
        """So a gateway deletes no sandboxes of another one on its machine."""
        def site(folder):
            config, _ = self.config(folder, exec_image="tools:1", exec_in_place=False)
            with (
                mock.patch("khai.integrations.sandbox.openshell.missing", return_value=None),
                mock.patch.object(factory, "threading"),
            ):
                return factory._code_sandbox(config)._settings.site, factory._code_sandbox(config)._settings.site

        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as other:
            first, after_a_restart = site(Path(one))
            self.assertRegex(first, "^[0-9a-f]{16}$")
            self.assertEqual(first, after_a_restart)
            self.assertNotEqual(first, site(Path(other))[0])

    def test_without_openshell_a_gateway_on_the_host_runs_no_scripts_and_says_what_is_missing(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(factory, "threading") as threads:
            config, _ = self.config(Path(folder), exec_image="tools:1", exec_in_place=False)
            with (
                mock.patch("khai.integrations.sandbox.openshell.missing", return_value="there is no SDK"),
                self.assertLogs("khai.apps.bootstrap.factory", "WARNING") as logs,
            ):
                self.assertIsNone(factory._code_sandbox(config))
        self.assertIn("No local script sandbox: there is no SDK", logs.output[0])
        threads.Thread.assert_not_called()  # and no OpenShell gateway is asked for sandboxes to delete

    def test_a_gateway_starts_although_openshell_does_not_answer(self):
        client = mock.Mock(list_all=mock.Mock(side_effect=OSError("connection refused")))
        sandbox = OpenShellSandbox(OpenShellSandboxSettings(), client_factory=lambda: client)
        with self.assertLogs("khai.apps.bootstrap.factory", "WARNING") as logs:
            factory._reap_sandboxes(sandbox)
        self.assertIn("connection refused", logs.output[0])


class GatewayPathsTests(unittest.TestCase):
    """``gateway.paths``: each database, folder and store the gateway keeps its state in, once at start."""

    def test_the_start_line_names_the_databases_the_work_folders_and_the_sites_stores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "work"
            work.mkdir()
            stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
            (work / "site.json").write_text(json.dumps({"stores": stores}))
            cv = KhaiCvToolSettings(work_dir=work, log_dir=work / "logs" / "gateway")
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
                    "cv_database": str(work / "state" / "plans.sqlite"),
                    "plans": str(work / "state" / "work"),
                    "site": str(work / "site.json"),
                    "jobs": str(gears / STEPS_FOLDER),
                    "objects": str(gears / OBJECTS_FOLDER),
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
    def test_the_runtime_drives_the_plans_of_the_site(self):
        plans, supervisor = made_up_plans(), object()
        agents = _Agents(intake=object(), supervisor=supervisor)
        settings = PlanRuntimeSettings(poll_seconds=5, max_executing_plans=3)
        runtime = _plan_runtime(agents, settings, plans=plans)
        self.assertIs(runtime.scheduler._backend, plans.backend)
        self.assertIs(runtime.executor._backend, plans.backend)
        self.assertIs(runtime.executor._agent, supervisor)

    def test_no_plan_runtime_without_plans_or_a_plan_supervisor_or_when_it_is_off(self):
        plans, agents = made_up_plans(), _Agents(intake=object(), supervisor=object())
        self.assertIsNone(_plan_runtime(agents, PlanRuntimeSettings()))
        self.assertIsNone(_plan_runtime(_Agents(intake=object()), PlanRuntimeSettings(), plans=plans))
        self.assertIsNone(_plan_runtime(agents, PlanRuntimeSettings(poll_seconds=0), plans=plans))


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
        llm=llm, cv=KhaiCvToolSettings(work_dir=tmp_path), gateway=make_config(tmp_path).gateway_agent,
        plans=made_up_plans(),
    )
    _build_agents(settings, RetrievalPorts())
    assert [(config.use_responses, config.trace_headers) for config in built] == [(False, traced), (True, traced)]


def test_nemo_relay_leaves_every_provider_on_its_own_endpoint(tmp_path, monkeypatch):
    """KHAI_NEMO_RELAY traces in process: it changes no provider's endpoint and turns on no headers."""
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
        nemo_relay=NemoRelaySettings(),
    )
    settings = _AgentSettings(
        llm=llm, cv=KhaiCvToolSettings(work_dir=tmp_path), gateway=make_config(tmp_path).gateway_agent,
        plans=made_up_plans(),
    )
    _build_agents(settings, RetrievalPorts())
    assert [(config.base_url, config.trace_headers) for config in built] == [
        ("https://chat.example/v1", False), ("https://deft.example/v1", False),
    ]


def _traced_llm(**relay):
    return LLMSettings(
        model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192, max_output_tokens=512,
        nemo_relay=NemoRelaySettings(**relay),
    )


def test_tracing_starts_once_attaches_the_tracer_and_detaches_it_on_close(tmp_path, monkeypatch):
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
    tracing = factory._RelayTracing(tmp_path / "nemo-relay", recorder)

    async def scenario():
        await tracing.start(None)  # a gateway opened with no profile starts with its first
        assert not tracing.active
        await tracing.start(_traced_llm(service_name="khai-test"))
        await tracing.start(_traced_llm(service_name="khai-test"))  # a later profile never starts it again
        assert tracing.active and isinstance(recorder.tracer, relay_sdk.RelayTracer)
        await tracing.close()

    asyncio.run(scenario())
    plugins = tmp_path / "nemo-relay" / "plugins.toml"
    assert events == [("start", plugins), ("stop",)]
    assert str(tmp_path / "nemo-relay" / "logs") in plugins.read_text()
    assert not tracing.active and recorder.tracer is NO_TRACER


@pytest.mark.parametrize("case", ["off", "no_recorder", "no_package"])
def test_tracing_stays_off_without_what_it_needs(tmp_path, monkeypatch, caplog, case):
    from khai.core.contracts.scope import AccessScope
    from khai.core.telemetry import TelemetryRecorder

    recorder = None if case == "no_recorder" else TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    monkeypatch.setattr(factory.importlib.util, "find_spec", lambda name: None if case == "no_package" else object())
    tracing = factory._RelayTracing(tmp_path / "nemo-relay", recorder)
    llm = _traced_llm() if case != "off" else replace(_traced_llm(), nemo_relay=None)
    asyncio.run(tracing.start(llm))
    assert not tracing.active and not (tmp_path / "nemo-relay").exists()
    assert ("KHAI runs without tracing" in caplog.text) == (case != "off")


def test_an_unexpected_error_while_tracing_starts_never_stops_khai(tmp_path, monkeypatch, caplog):
    from khai.core.contracts.scope import AccessScope
    from khai.core.telemetry import TelemetryRecorder
    from khai.core.tracing import NO_TRACER
    from khai.integrations.llm import relay

    def broken(*args, **kwargs):
        raise RuntimeError("Basic secret-value")

    monkeypatch.setattr(relay, "write_plugin_configuration", broken)
    monkeypatch.setattr(factory.importlib.util, "find_spec", lambda name: object())
    recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    tracing = factory._RelayTracing(tmp_path / "nemo-relay", recorder)
    asyncio.run(tracing.start(_traced_llm()))
    assert not tracing.active and recorder.tracer is NO_TRACER
    assert "RuntimeError" in caplog.text and "KHAI runs without tracing" in caplog.text
    assert "secret-value" not in caplog.text


if __name__ == "__main__":
    unittest.main()
