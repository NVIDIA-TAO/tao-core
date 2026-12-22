# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Script policy and a complete Intake turn without a CV site or worker."""

import asyncio
import hashlib
import io
import json
import logging
import os
import tempfile
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from apps_support import made_up_plans
from khai.apps.bootstrap import factory
from khai.apps.bootstrap.host_inputs import request_inputs
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.errors import ProviderError, ValidationError
from khai.core.validation import digest
from khai.harness.agents.intake import PLANS_UNAVAILABLE_RULE
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.registry import ToolContext
from khai.integrations.sandbox import session_confine as confine
from test_cli import serve


def configured(tmp_path, **changes):
    return AppConfig.from_environment({
        "KHAI_WORK_DIR": str(tmp_path),
        "KHAI_DATABASE_PATH": str(tmp_path / "state.db"),
        "KHAI_TELEMETRY_ENABLED": "false",
        "KHAI_CV_ENABLED": "false",
        "KHAI_WORKER_LISTENER_ENABLED": "false",
        "KHAI_DEPLOY_MODE": "openshell",
        "KHAI_EXECUTION_MODE": "scratch",
        "KHAI_EXECUTION_MAX_TOOL_CALLS": "3",
        "KHAI_LLM_MODEL": "chat",
        "KHAI_LLM_BASE_URL": "https://model.example/v1",
        "KHAI_LLM_MAX_CONTEXT_TOKENS": "32768",
        "KHAI_LLM_MAX_OUTPUT_TOKENS": "1024",
        **changes,
    })


@pytest.mark.parametrize("invalid", [
    {"KHAI_EXECUTION_MODE": "host"}, {"KHAI_EXECUTION_MODE": ""},
    {"KHAI_EXECUTION_MAX_TOOL_CALLS": "0"}, {"KHAI_EXECUTION_MAX_TOOL_CALLS": "1.1"},
    {"KHAI_EXECUTION_CGROUP_PARENT": "relative"}, {"KHAI_CV_ENABLED": "maybe"},
    {"KHAI_LLM_SUPPORTS_TOOLS": "sometimes"},
])
def test_invalid_policy_is_rejected(tmp_path, invalid):
    with pytest.raises(ValidationError):
        configured(tmp_path, **invalid)


def test_defaults_preserve_cv_selection_and_standalone_chat(tmp_path):
    assert AppConfig.from_environment({"KHAI_WORK_DIR": str(tmp_path)}).cv is not None
    default = AppConfig.from_environment({})
    assert default.execution.mode == "auto" and default.cv is None
    assert factory._code_sandbox(replace(default, exec_in_place=True)) is None


def build(config, sandbox):
    return factory._build_agents(factory._AgentSettings(
        llm=config.llm, cv=config.cv, gateway=config.gateway_agent, plans=made_up_plans() if config.cv else None,
        sandbox=sandbox, execution=config.execution,
    ), RetrievalPorts())


@pytest.mark.parametrize("changes", [
    {"KHAI_EXECUTION_MODE": "off"}, {"KHAI_EXECUTION_MODE": "auto"},
    {"KHAI_DEPLOY_MODE": "host", "KHAI_EXECUTION_CGROUP_PARENT": "/invalid"},
    {"KHAI_DEPLOY_MODE": "docker"},
    {"KHAI_LLM_SUPPORTS_TOOLS": "false"},
])
def test_unavailable_scripts_keep_plain_chat_without_probing_or_fallback(tmp_path, changes, monkeypatch, caplog):
    config = configured(tmp_path, **changes)
    probe = Mock(side_effect=AssertionError)
    monkeypatch.setattr(confine, "supported", probe)
    with caplog.at_level(logging.INFO):
        assert factory._code_sandbox(config) is None
    status = next(record.khai_event_fields for record in caplog.records if record.msg == "gateway.execution")
    assert status["backend"] == "none" and status["tools"] == [] and status["reason"]
    definition = build(config, None).intake.definition
    assert definition.allowed_tools == () and definition.limits.max_model_turns == 1
    assert definition.limits.max_tool_calls == 0 and PLANS_UNAVAILABLE_RULE in definition.instructions
    probe.assert_not_called()


@pytest.mark.parametrize("reason", ["missing_sandbox_sdk", "gateway_unavailable", "sandbox_policy_failed"])
def test_host_fails_closed_without_an_available_provider(tmp_path, monkeypatch, caplog, reason):
    config = configured(tmp_path, KHAI_DEPLOY_MODE="host")
    probe = Mock(side_effect=ProviderError(reason, "private diagnostic"))
    monkeypatch.setattr("khai.integrations.sandbox.session.OpenShellSandbox.preflight", probe)
    assert factory._code_sandbox(config) is None
    probe.assert_called_once()
    assert reason in caplog.text and "private diagnostic" not in caplog.text


def test_host_requires_preflight_and_mounts_no_host_paths_by_default(tmp_path, monkeypatch, caplog):
    config = configured(tmp_path, KHAI_DEPLOY_MODE="host", KHAI_EXEC_IMAGE="tools:1")
    probe = Mock()
    monkeypatch.setattr("khai.integrations.sandbox.session.OpenShellSandbox.preflight", probe)
    with caplog.at_level(logging.INFO):
        sandbox = factory._code_sandbox(config)
    status = next(record.khai_event_fields for record in caplog.records if record.msg == "gateway.execution")
    assert set(status["tools"]) == {"exec_python", "exec_bash"}
    probe.assert_called_once()
    assert sandbox._settings.image == "tools:1"
    assert sandbox._settings.read_only == sandbox.writable == ()
    definition = build(config, sandbox).intake.definition
    assert definition.allowed_skills == ("run-code",)
    tools = {ref.name: ref.version for ref in definition.allowed_tools}
    assert set(tools) == {"skill_load", "exec_python", "exec_bash"}
    assert "compare/SKILL.md" in definition.instructions
    assert "Pass process alone" not in definition.instructions
    asyncio.run(sandbox.close())


def test_execution_off_keeps_cv_tools_even_if_a_provider_was_injected(tmp_path):
    config = configured(tmp_path, KHAI_CV_ENABLED="true", KHAI_EXECUTION_MODE="off")
    assert factory._code_sandbox(config) is None
    definition = build(config, SimpleNamespace(writable=())).intake.definition
    tools = {ref.name for ref in definition.allowed_tools}
    assert {"cv_agent", "feedback_agent", "skill_load"} <= tools
    assert set(definition.allowed_skills) == {"data-gear", "hpo-gear", "model-gear"}
    assert "run_skill_workflow" not in tools
    assert not {
        "exec_bash", "exec_python", "inspect_reference", "compare_results",
        "start_process", "read_process", "stop_process", "list_processes",
        "list_files", "search_files", "read_file", "copy_project", "apply_patch", "workspace_diff",
    } & tools
    assert "run-code" not in definition.instructions


def test_model_without_tools_cannot_be_used_for_cv(tmp_path):
    config = configured(tmp_path, KHAI_LLM_SUPPORTS_TOOLS="false", KHAI_CV_ENABLED="true")
    with pytest.raises(ValidationError, match="tool-capable"):
        build(config, None)


def test_failed_knowledge_shutdown_still_closes_sandbox_and_storage(tmp_path):
    app = factory.Application(
        config=configured(tmp_path), store=Mock(), sessions=Mock(), storage_endpoints=Mock(),
        knowledge=SimpleNamespace(close=AsyncMock(side_effect=RuntimeError("shutdown failed"))),
        sandbox=SimpleNamespace(close=AsyncMock()),
    )
    with pytest.raises(RuntimeError, match="shutdown failed"):
        asyncio.run(app.close_resources())
    app.sandbox.close.assert_awaited_once()
    app.storage_endpoints.close.assert_called_once()


def test_failed_preflight_does_not_advertise_tools_or_log_provider_details(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(confine, "supported", lambda: True)
    monkeypatch.setattr(confine, "check_launcher", Mock(side_effect=OSError("private context")))
    config = configured(tmp_path)
    assert factory._code_sandbox(config) is None
    assert "unavailable" in caplog.text and "private context" not in caplog.text


def test_explicit_cgroup_parent_cannot_silently_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(confine, "supported", lambda: True)
    monkeypatch.setattr(confine, "check_launcher", lambda: None)
    config = configured(tmp_path, KHAI_EXECUTION_CGROUP_PARENT=str(tmp_path / "missing"))
    assert factory._code_sandbox(config) is None


def test_standalone_scratch_refuses_system_readable_databases(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(confine, "supported", lambda: True)
    monkeypatch.setattr(confine, "SYSTEM_READ", (str(tmp_path),))
    assert factory._code_sandbox(configured(tmp_path)) is None
    assert "private database" in caplog.text and str(tmp_path) not in caplog.text


def scripted_model(monkeypatch, *, count_script=None):
    """Use the real HTTP encoder and decoder. The answer must come from the final Bash result."""
    steps = [
        ("skill_load", {"name": "run-code"}),
        ("exec_python", {"script": count_script or (
            "from pathlib import Path\n"
            "count = ['car', 'bike', 'car'].count('car')\n"
            "Path('count.txt').write_text(str(count))"
        )}),
        ("exec_bash", {"script": 'cat count.txt && test "$(cat count.txt)" = 2'}),
    ]

    return scripted_chat(monkeypatch, steps)


def scripted_chat(monkeypatch, steps, *, answer=None):
    requests = []

    async def reply(request):
        body = json.loads(request.content)
        requests.append(body)
        n = len(requests) - 1
        if n < len(steps):
            step = steps[n]
            if callable(step):
                step = step(json.loads(body["messages"][-1]["content"])["result"])
            name, arguments = step
            message = {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": f"call{n}",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }]}
            reason = "tool_calls"
        else:
            result = json.loads(body["messages"][-1]["content"])["result"]
            assert result["output"] is not None, result["failure"]
            output = result["output"]
            content = answer(output) if answer else output["stdout"]
            message = {"role": "assistant", "content": await content if asyncio.iscoroutine(content) else content}
            reason = "stop"
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": reason}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reply), **kw))
    return requests


def test_budget_is_enforced_before_execution(tmp_path, monkeypatch):
    config = configured(tmp_path, KHAI_EXECUTION_MAX_TOOL_CALLS="1", KHAI_CONTEXT_COMPACTION="false")
    requests = scripted_model(monkeypatch)
    sandbox = SimpleNamespace(writable=(), run=AsyncMock())
    intake = build(config, sandbox).intake
    with pytest.raises(ProviderError) as error:
        asyncio.run(intake.reply(ToolContext(owner="s"), (), "Count the cars"))
    assert error.value.code == "tool_calls_exhausted" and len(requests) == 2
    sandbox.run.assert_not_awaited()


@pytest.mark.parametrize("deployment", ["openshell", "host"])
def test_standalone_intake_runs_python_then_bash_in_one_private_workspace(tmp_path, monkeypatch, caplog, deployment):
    if deployment == "host" and os.environ.get("KHAI_TEST_OPENSHELL") != "1":
        pytest.skip("set KHAI_TEST_OPENSHELL=1 to run the real host provider")
    if deployment == "openshell" and not confine.supported():
        pytest.skip("requires Linux script confinement")
    config = configured(tmp_path, KHAI_DEPLOY_MODE=deployment)
    requests = scripted_model(monkeypatch)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    async def scenario():
        app = await factory.ApplicationFactory(config).open()
        try:
            assert app.plans is app.worker_listener is app.cv_compute is app.config.cv is None
            assert app.sandbox is not None and app.sandbox.writable == ()
            definition = app.chat._agent.definition
            assert definition.limits.max_handoffs == 0 and definition.handoff_targets == ()
            assert definition.limits.max_model_turns == 4 and definition.limits.max_tool_calls == 3
            await app.sessions.create("s1")
            turn = await app.chat.start_turn("s1", "Count the cars")
            events = [event async for event in turn.events()]
            await turn.result()
            assert [event.data["content"] for event in events if event.name == "message"] == ["2"]
            progress = [event.data for event in events if event.name == "tool"]
            assert [item["tool"] for item in progress] == ["skill_load", "exec_python", "exec_bash"]
            assert "bike" not in str(progress) and "cat count" not in str(progress)
            assert all(event.name not in ("command", "command_result") for event in events)
            history = await SessionService(app.sessions).provenance("s1")
            bash, python = history["records"]
            assert bash["state"] == python["state"] == "succeeded"
            assert python["request"]["tool"] == "exec_python"
            assert bash["request"]["tool"] == "exec_bash"
            assert bash["request"]["script_sha256"] == hashlib.sha256(
                b'cat count.txt && test "$(cat count.txt)" = 2'
            ).hexdigest()
            assert bash["request"]["runtime"]["backend"] == (
                "openshell" if deployment == "host" else "local"
            )
            assert bash["result"]["exit_code"] == 0 and "script_reported" not in bash["result"]
            assert "count.txt" not in str(history) and "bike" not in str(history)
        finally:
            await app.chat.close()
            await app.close_resources()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert len(requests) == 4
    assert "bike" not in caplog.text and "cat count" not in caplog.text
    assert PLANS_UNAVAILABLE_RULE in requests[0]["messages"][0]["content"]
    for request in requests:
        assert sorted(item["function"]["name"] for item in request["tools"]) == [
            "exec_bash", "exec_python", "list_files", "read_file", "search_files", "skill_load",
        ]
    results = [json.loads(message["content"])["result"] for message in requests[-1]["messages"]
               if message["role"] == "tool"]
    assert results[0]["output"]["skill"] == "run-code"
    assert [r["output"]["exit_code"] for r in results[1:]] == [0, 0]
    assert results[2]["output"]["stdout"] == "2"


def test_intake_compares_script_output_and_reports_a_mismatch_without_rerunning(tmp_path, monkeypatch):
    if not confine.supported():
        pytest.skip("requires Linux script confinement")
    config = configured(tmp_path, KHAI_EXECUTION_MAX_TOOL_CALLS="4")
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def compare(result):
        measured = result["output"]
        assert measured["exit_code"] == 0 and measured["cleanup"] == "confirmed"
        score = json.loads(measured["stdout"])["private_score"]
        return "exec_python", {"script": (
            "from fractions import Fraction\n"
            f"error = abs(Fraction({str(score)!r}) - Fraction('0.9375'))\n"
            "print('Match' if error <= Fraction('0.01') else f'Mismatch by {float(error)}')"
        )}

    requests = scripted_chat(monkeypatch, [
        ("skill_load", {"name": "run-code"}),
        ("skill_load", {"name": "run-code", "file": "compare/SKILL.md"}),
        ("exec_python", {"script": "import json\nprint(json.dumps({'private_score': 7 / 8}))"}),
        compare,
    ])

    async def scenario():
        app = await factory.ApplicationFactory(config).open()
        try:
            await app.sessions.create("s1")
            turn = await app.chat.start_turn("s1", "Compare 7/8 against 0.9375 with absolute tolerance 0.01.")
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["content"].strip() for e in events if e.name == "message"] == ["Mismatch by 0.0625"]
            tools = [e.data for e in events if e.name == "tool"]
            assert [t["tool"] for t in tools] == ["skill_load", "skill_load", "exec_python", "exec_python"]
            runs = (await SessionService(app.sessions).provenance("s1"))["records"]
            assert len(runs) == 2
            assert all(r["request"]["tool"] == "exec_python" and r["state"] == "succeeded" for r in runs)
            assert runs[0]["request"]["script_sha256"] != runs[1]["request"]["script_sha256"]
            assert all(value not in str((tools, runs)) for value in ("private_score", "Fraction", "Mismatch by"))
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(scenario())
    assert len(requests) == 5
    assert "compare/SKILL.md" in requests[0]["messages"][0]["content"]
    for name in ("inspect_reference", "compare_results"):
        assert name not in requests[0]["messages"][0]["content"]
        assert name not in {t["function"]["name"] for t in requests[0]["tools"]}


@pytest.mark.parametrize("deployment", ["openshell", "host"])
def test_cli_shows_live_commands_without_replaying_them(tmp_path, monkeypatch, caplog, deployment):
    if deployment == "host" and os.environ.get("KHAI_TEST_OPENSHELL") != "1":
        pytest.skip("set KHAI_TEST_OPENSHELL=1 to run the real host provider")
    if deployment == "openshell" and not confine.supported():
        pytest.skip("requires Linux script confinement")
    config = configured(tmp_path, KHAI_DEPLOY_MODE=deployment)
    scripted_model(monkeypatch)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    prompt = (
        'Use Python to count how many times "car" appears in ["car", "bike", "car"]. '
        'Save the result to count.txt, then use Bash to read and verify it.'
    )
    monkeypatch.setattr("builtins.input", Mock(side_effect=[prompt, "/exit"]))
    monkeypatch.setattr("khai.apps.cli.render._pending_input", lambda: False)
    app = asyncio.run(factory.ApplicationFactory(config).open())
    gateway = create_app(SessionService(app.sessions), app.chat, close_resources=app.close_resources)
    with caplog.at_level(logging.INFO), serve(gateway) as port:
        env = {"KHAI_WORK_DIR": str(tmp_path), "KHAI_GATEWAY_PORT": str(port),
               "KHAI_ENV_FILE": str(tmp_path / "absent.env"), "KHAI_CHAT_WATCH_SECONDS": "0"}
        out = io.StringIO()
        assert main(["session", "new", "--show-commands"], environment=env, stdout=out) == 0
        text = out.getvalue()
        history = io.StringIO()
        session = text.splitlines()[0]
        assert main(["session", "resume", session, "--no-chat"], environment=env, stdout=history) == 0
    assert text.index("skill_load") < text.index("exec_python") < text.index("Path('count.txt')")
    assert text.index("exit 0") < text.index("exec_bash") < text.index("cat count.txt")
    assert text.count("exit 0") == text.count("cleanup confirmed") == 2
    assert "stdout\n    | 2" in text and text.endswith("khai> 2\n")
    assert "khai> 2" in history.getvalue()
    finished = [r.khai_event_fields for r in caplog.records if r.msg == "script.finished"]
    assert [(r["tool"], r["exit_code"]) for r in finished] == [("exec_python", 0), ("exec_bash", 0)]
    for saved in (history.getvalue(), str(finished), caplog.text):
        assert "cat count.txt" not in saved and "write_text" not in saved


@pytest.mark.skipif(os.environ.get("KHAI_TEST_OPENSHELL") != "1", reason="requires local OpenShell")
def test_intake_reads_granted_file_then_cli_detaches_without_losing_the_reply(tmp_path, monkeypatch, caplog):
    work = tmp_path / "work"
    work.mkdir(mode=0o700)
    data = tmp_path / "selected data"
    data.mkdir()
    data.chmod(0o755)
    rows = data / "rows.txt"
    rows.write_text("car\nbike\ncar\n")
    rows.chmod(0o644)
    config = configured(work, KHAI_DEPLOY_MODE="host")
    scripted_model(monkeypatch, count_script=(
        "from pathlib import Path\n"
        "import json, os\n"
        "[root] = json.loads(os.environ['KHAI_INPUTS_JSON'])\n"
        "count = Path(root, 'rows.txt').read_text().splitlines().count('car')\n"
        "Path('count.txt').write_text(str(count))"
    ))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr("builtins.input", Mock(side_effect=["Count cars in the input and verify.", "/exit"]))
    monkeypatch.setattr("khai.apps.cli.render._pending_input", lambda: False)
    app = asyncio.run(factory.ApplicationFactory(config).open())
    service = SessionService(app.sessions, inputs=app.host_inputs(work))
    gateway = create_app(service, app.chat, close_resources=app.close_resources)
    with caplog.at_level(logging.INFO), serve(gateway) as port:
        env = {"KHAI_WORK_DIR": str(work), "KHAI_GATEWAY_PORT": str(port),
               "KHAI_ENV_FILE": str(work / "absent.env"), "KHAI_CHAT_WATCH_SECONDS": "0"}
        out = io.StringIO()
        args = ["session", "new", "--read-only", str(data), "--show-commands"]
        assert main(args, environment=env, stdout=out) == 0
        session = out.getvalue().splitlines()[0]
        assert out.getvalue().count("exit 0") == 2 and out.getvalue().endswith("khai> 2\n")
        assert main(["session", "detach", session, "--yes"], environment=env) == 0
        summary, history = io.StringIO(), io.StringIO()
        assert main(["session", "show", session], environment=env, stdout=summary) == 0
        assert main(["session", "resume", session, "--no-chat"], environment=env, stdout=history) == 0
    assert "Read-only" not in summary.getvalue() and "khai> 2" in history.getvalue()
    assert str(data) not in caplog.text and str(data) not in history.getvalue()


@pytest.mark.skipif(os.environ.get("KHAI_TEST_OPENSHELL") != "1", reason="requires local OpenShell")
def test_inspect_granted_reference_then_use_configured_precision(tmp_path, monkeypatch):
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir(mode=0o700)
    data.mkdir()
    data.chmod(0o755)
    config = data / "reference.json"
    config.write_text('{"dtype":"float64","train":{"precision":"fp16"},"token":"PRIVATE"}')
    config.chmod(0o644)
    settings = configured(work, KHAI_DEPLOY_MODE="host")
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=settings.llm))

    def reproduce(result):
        report = result["output"]
        assert report["exit_code"] == 0 and report["cleanup"] == "confirmed"
        observed = json.loads(report["stdout"])
        assert observed["sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
        code = {"float32": "f", "float64": "d"}[observed["dtype"]]
        return "exec_python", {
            "mode": "reproduce", "expected_settings": {"precision": observed["dtype"]},
            "script": (
                "import array, json\n"
                f"x = array.array({code!r}, [16777217])\n"
                "print('KHAI_SETTINGS=' + json.dumps({'precision': f'float{x.itemsize * 8}'}))\n"
                "print(int(x[0]))"
            ),
        }

    requests = scripted_chat(monkeypatch, [
        ("skill_load", {"name": "run-code"}),
        ("exec_python", {"script": (
            "import hashlib, json, os\n"
            "from pathlib import Path\n"
            "root = Path(json.loads(os.environ['KHAI_INPUTS_JSON'])[0])\n"
            "data = (root / 'reference.json').read_bytes()\n"
            "print(json.dumps({'dtype': json.loads(data)['dtype'], 'sha256': hashlib.sha256(data).hexdigest()}))"
        )}),
        reproduce,
    ])

    async def scenario():
        app = await factory.ApplicationFactory(settings).open()
        service = SessionService(app.sessions, inputs=app.host_inputs(work))
        try:
            with request_inputs(work, (data,)) as token:
                session = (await service.create(token))["session_id"]
            turn = await app.chat.start_turn(session, "Reproduce the reference precision.", show_commands=True)
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["tool"] for e in events if e.name == "command"] == ["exec_python", "exec_python"]
            answer, = (e.data["content"] for e in events if e.name == "message")
            assert answer.splitlines()[-1] == "16777217"
            await service.detach_inputs(session)
            run, source = (await service.provenance(session))["records"]
            assert source["request"]["tool"] == "exec_python" and source["state"] == "succeeded"
            assert run["result"]["execution"]["settings_check"] == "matched"
            assert run["result"]["script_reported"] == {"precision": "float64"}
            assert run["request"]["invocation_id"] == source["request"]["invocation_id"]
            assert "PRIVATE" not in str((requests, events, run, source))
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(scenario())


@pytest.fixture
def process_config(tmp_path, monkeypatch):
    if not confine.supported():
        pytest.skip("requires Linux script confinement")
    config = configured(tmp_path, KHAI_EXECUTION_MAX_TOOL_CALLS="7", KHAI_LLM_MAX_OUTPUT_TOKENS="2048")
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return config


def test_intake_reads_process_output_then_compares_verified_metrics(process_config, monkeypatch):
    handle = measured = checksum = None

    def discover(result):
        nonlocal handle
        assert result["output"]["state"] == "running"
        handle = result["output"]["handle"]
        return "exec_bash", {"process": {}}

    def read(result):
        process, = result["output"]["processes"]
        assert process["handle"] == handle
        return "exec_bash", {"process": {"handle": handle, "wait_ms": 5000}}

    def drain(result):
        nonlocal measured
        page = result["output"]
        event, = page["events"]
        assert event["stream"] == "stdout" and event["text"].startswith("KHAI_METRICS=")
        measured = event["text"].removeprefix("KHAI_METRICS=")
        return "exec_bash", {"process": {"handle": handle, "cursor": page["next_cursor"], "wait_ms": 5000}}

    def load_metrics(result):
        nonlocal checksum
        page = result["output"]
        assert page["events"] == [] and page["state"] == "succeeded"
        assert page["cleanup"] == "confirmed" and page["provenance_id"] == handle
        checksum = page["metrics_sha256"]
        assert checksum == digest(json.loads(measured))
        return "skill_load", {"name": "run-code", "file": "compare/metrics.py"}

    def compare(result):
        return "exec_python", {"script": (
            result["output"]["content"] + "\n"
            f"report = compare({{'private_total': 42}}, {measured!r}, actual_sha256={checksum!r})\n"
            "value = report['metrics']['private_total']['actual']\n"
            "print(f'Matched {value}' if report['match'] else 'Mismatch')"
        )}

    scripted_chat(monkeypatch, [
        ("skill_load", {"name": "run-code"}),
        ("exec_python", {
            "request_id": "private-request", "yield_ms": 0,
            "script": "import json\nprint('KHAI_METRICS=' + json.dumps({'private_total': 6 * 7}))",
        }),
        discover, read, drain, load_metrics, compare,
    ])

    async def scenario():
        app = await factory.ApplicationFactory(process_config).open()
        try:
            versions = {ref.name: ref.version for ref in app.chat._agent.definition.allowed_tools}
            assert versions["exec_python"] == "3-managed-v1"
            assert versions["exec_bash"] == "3-project-v1-managed-v1"
            assert {"compare_results", "inspect_reference"}.isdisjoint(versions)
            assert "Pass process alone" in app.chat._agent.definition.instructions
            await app.sessions.create("s1")
            turn = await app.chat.start_turn("s1", "Compare the result with 42.")
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["content"].strip() for e in events if e.name == "message"] == ["Matched 42"]
            progress = [e.data for e in events if e.name == "tool"]
            assert [item["tool"] for item in progress] == [
                "skill_load", "exec_python", "exec_bash", "exec_bash", "exec_bash", "skill_load", "exec_python",
            ]
            comparison, record = (await SessionService(app.sessions).provenance("s1"))["records"]
            assert comparison["request"]["tool"] == "exec_python" and comparison["state"] == "succeeded"
            assert record["record_id"] == handle and record["state"] == "succeeded"
            assert record["request"]["tool"] == "exec_python"
            assert json.loads(measured) == {"private_total": 42}
            assert record["result"]["metrics_sha256"] == checksum
            assert handle not in str(progress)
            assert all(value not in str((progress, record, comparison))
                       for value in ("private_total", "private-request"))
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(scenario())


def test_intake_stops_managed_bash_then_records_confirmed_cleanup(process_config, monkeypatch):
    def stop(result):
        assert result["output"]["state"] == "running"
        return "exec_bash", {"process": {
            "handle": result["output"]["handle"], "stop_request_id": "private-stop",
        }}

    def drain(result):
        assert result["output"]["stop_requested"]
        return "exec_bash", {"process": {
            "handle": result["output"]["handle"], "wait_for_exit": True, "wait_ms": 5000,
        }}

    def answer(receipt):
        assert receipt["state"] == "stopped" and receipt["cleanup"] == "confirmed"
        return "Stopped."

    scripted_chat(monkeypatch, [
        ("skill_load", {"name": "run-code"}),
        ("exec_bash", {"script": "sleep 30", "request_id": "private-start", "yield_ms": 0}),
        stop, drain,
    ], answer=answer)

    async def scenario():
        app = await factory.ApplicationFactory(process_config).open()
        try:
            await app.sessions.create("s1")
            turn = await app.chat.start_turn("s1", "Start and stop a Bash command.", show_commands=True)
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["content"] for e in events if e.name == "message"] == ["Stopped."]
            record, = (await SessionService(app.sessions).provenance("s1"))["records"]
            assert record["request"]["tool"] == "exec_bash" and record["state"] == "stopped"
            assert record["result"]["stopped"] == "cancelled" and record["result"]["cleanup"] == "confirmed"
            assert all(key not in str((events, record)) for key in ("private-start", "private-stop"))
            commands = [e.data["script"] for e in events if e.name == "command"]
            assert commands == ["sleep 30", "Request process termination", "Read process output"]
            final = [e.data for e in events if e.name == "command_result"][-1]
            assert final["handle"] == record["record_id"] and final["state"] == "stopped"
            progress = [e.data for e in events if e.name == "tool"]
            assert record["record_id"] not in str(progress)
            assert [e["tool"] for e in progress] == ["skill_load", "exec_bash", "exec_bash", "exec_bash"]
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(asyncio.wait_for(scenario(), 10))


@pytest.mark.parametrize("cancel", [False, True], ids=["final-answer", "chat-shutdown"])
def test_turn_stops_an_unpolled_process_before_releasing_its_workspace(process_config, monkeypatch, cancel):
    async def scenario():
        launched = asyncio.Event()

        async def answer(receipt):
            assert receipt["state"] == "running"
            if cancel:
                launched.set()
                await asyncio.Future()
            return "End the turn."

        scripted_chat(monkeypatch, [
            ("skill_load", {"name": "run-code"}),
            ("exec_python", {
                "script": "import time\ntime.sleep(30)",
                "request_id": "sleep", "yield_ms": 0,
            }),
        ], answer=answer)
        app = await factory.ApplicationFactory(process_config).open()
        try:
            await app.sessions.create("s1")
            turn = await app.chat.start_turn("s1", "Start a long script.")
            if cancel:
                await asyncio.wait_for(launched.wait(), 5)
                await app.chat.close()
                with pytest.raises(asyncio.CancelledError):
                    await turn.result()
            else:
                await turn.result()
            record, = (await SessionService(app.sessions).provenance("s1"))["records"]
            assert record["state"] == "stopped"
            assert record["result"]["stopped"] == "cancelled"
            assert record["result"]["cleanup"] == "confirmed"
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(asyncio.wait_for(scenario(), 10))
