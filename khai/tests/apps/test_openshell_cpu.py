# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gateway wiring for the dedicated OpenShell CPU execution mode."""

import asyncio
import io
import logging
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from test_execution import configured, scripted_chat

from khai.apps.bootstrap import factory
from khai.apps.cli.main import main
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.errors import ProviderError, ValidationError
from khai.core.validation import digest
from khai.integrations.compute import connections
from khai.integrations.sandbox import session_confine as confine

_IMAGE = "test.invalid/worker@sha256:" + "a" * 64
_CPU = {
    "KHAI_EXECUTION_MODE": "openshell-cpu",
    "KHAI_WORKER_LISTENER_ENABLED": "true",
    "KHAI_CPU_WORKER_ID": "cpu-worker",
    "KHAI_CPU_TARGET_ID": "cpu-target",
    "KHAI_CPU_IMAGE": _IMAGE,
    "KHAI_CPU_WORKER_SHA256": "b" * 64,
    "KHAI_CPU_TLS_CA": "/worker/ca.pem",
    "KHAI_CPU_TLS_CERT": "/worker/gateway.pem",
    "KHAI_CPU_TLS_KEY": "/worker/gateway.key",
}


@pytest.mark.parametrize("field", [name for name in _CPU if name.startswith("KHAI_CPU_")])
def test_cpu_mode_requires_explicit_worker_tls_and_image(tmp_path, field):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**_CPU, field: ""})


@pytest.mark.parametrize(
    "change",
    [
        {"KHAI_DEPLOY_MODE": "host"},
        {"KHAI_DEPLOY_MODE": "docker"},
        {"KHAI_CV_ENABLED": "true"},
        {"KHAI_WORKER_LISTENER_ENABLED": "false"},
        {"KHAI_EXECUTION_MODE": "scratch"},
        {"KHAI_EXECUTION_MODE": "auto"},
        {"KHAI_EXECUTION_TARGET_ROOT": "/tmp/targets"},
        {"KHAI_EXECUTION_GPU_ROOT": "/tmp/gpu", "KHAI_EXECUTION_GPU_IMAGE": _IMAGE},
        {"KHAI_EXECUTION_CGROUP_PARENT": "/sys/fs/cgroup"},
        {"KHAI_CPU_WORKER_ID": "bad id"},
        {"KHAI_CPU_WORKER_SHA256": "A" * 64},
        {"KHAI_CPU_WORKER_SHA256": "b" * 63},
        {"KHAI_CPU_IMAGE": "registry/worker:latest"},
        {"KHAI_CPU_TLS_CA": "/worker/../ca.pem"},
        {"KHAI_CPU_TLS_KEY": "relative"},
    ],
)
def test_cpu_mode_rejects_mixed_policies_and_unsafe_settings(tmp_path, change):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**_CPU, **change})


def test_no_fallback_on_missing_tls_or_worker_listener(tmp_path, monkeypatch):
    config = configured(tmp_path, **_CPU)
    monkeypatch.setattr(factory, "_build_worker_listener", Mock(side_effect=AssertionError))
    monkeypatch.setattr(confine, "supported", Mock(side_effect=AssertionError))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    with pytest.raises(ValidationError) as failure:
        asyncio.run(factory.ApplicationFactory(config).open())
    assert failure.value.code == "invalid_worker_tls"
    assert "/worker/" not in str(failure.value)
    with pytest.raises(ValidationError):
        factory._code_sandbox(config)
    with pytest.raises(ValidationError):
        factory._code_sandbox(config, worker_listener=connections.HostWorkerListener("127.0.0.1", 0))


@pytest.fixture
def tls(monkeypatch):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.verify_mode = ssl.CERT_REQUIRED
    create = Mock(return_value=context)
    monkeypatch.setattr(connections, "listener_tls", create)
    return create


def test_changed_worker_certificate_cannot_reuse_the_listener(tmp_path, tls):
    config = configured(tmp_path, **_CPU)
    listener = factory._build_openshell_listener(config, None)
    changed = configured(tmp_path, **{**_CPU, "KHAI_CPU_WORKER_SHA256": "d" * 64})
    with pytest.raises(ValidationError, match="enrollment mismatch"):
        factory._code_sandbox(changed, worker_listener=listener)


def test_unavailable_cpu_worker_never_starts_a_local_sandbox(tmp_path, tls, monkeypatch):
    config = configured(tmp_path, **_CPU)
    monkeypatch.setattr(confine, "supported", Mock(side_effect=AssertionError))
    listener = factory._build_openshell_listener(config, None)
    sandbox = factory._code_sandbox(config, worker_listener=listener)
    with pytest.raises(ProviderError) as failure:
        asyncio.run(sandbox.run("owner", "python", "pass", 10))
    assert failure.value.code == "sandbox_unavailable"
    assert not (tmp_path / "cpu-jobs").exists()
    asyncio.run(sandbox.close())


@pytest.mark.parametrize("account,privileges,filter_mode,caps", [
    ("host", 1, 2, "0"), ("sandbox", 0, 2, "0"), ("sandbox", 1, 0, "0"), ("sandbox", 1, 2, "1"),
    ("sandbox", 1, 2, "0"),
])
def test_cpu_gateway_requires_process_confinement(account, privileges, filter_mode, caps, monkeypatch):
    import os
    import pwd
    from pathlib import Path

    from khai.apps.cli.main import _check_cpu_gateway

    status = f"NoNewPrivs: {privileges}\nSeccomp: {filter_mode}\nCapEff: {caps}"
    monkeypatch.setattr(Path, "read_text", lambda _: status)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(pwd, "getpwuid", lambda _: SimpleNamespace(pw_name=account))
    if (account, privileges, filter_mode, caps) == ("sandbox", 1, 2, "0"):
        _check_cpu_gateway()
    else:
        with pytest.raises(ValidationError) as error:
            _check_cpu_gateway()
        assert error.value.code == "unconfined_cpu_gateway"


def test_gateway_announces_pinned_listener_in_cpu_mode(tmp_path, tls, monkeypatch):
    check_gateway = Mock()
    monkeypatch.setattr("khai.apps.cli.main._check_cpu_gateway", check_gateway)
    stderr = io.StringIO()
    start = Mock()
    monkeypatch.setattr("uvicorn.run", start)
    environment = {
        **_CPU,
        "KHAI_WORK_DIR": str(tmp_path),
        "KHAI_DATABASE_PATH": str(tmp_path / "messages.db"),
        "KHAI_ENV_FILE": str(tmp_path / "absent.env"),
        "KHAI_CV_ENABLED": "false",
        "KHAI_DEPLOY_MODE": "openshell",
        "KHAI_TELEMETRY_ENABLED": "false",
    }
    assert main(["gateway", "serve"], environment=environment, stdout=io.StringIO(), stderr=stderr) == 0
    start.assert_called_once()
    check_gateway.assert_called_once()
    assert "requires mutual TLS" in stderr.getvalue() and "accepts any worker" not in stderr.getvalue()


def test_cpu_gateway_closes_active_turns_before_dropping_the_channel():
    events = []
    listener = SimpleNamespace(
        bind_host="127.0.0.1",
        bound_port=2333,
        open_enrollment=False,
        start=AsyncMock(),
        close=AsyncMock(side_effect=lambda: events.append("listener")),
    )
    chat = SimpleNamespace(close=AsyncMock(side_effect=lambda: events.append("chat")))
    with TestClient(create_app(Mock(), chat, worker_listener=listener)):
        listener.start.assert_awaited_once()
    assert events == ["chat", "listener"]


def test_cpu_intake_runs_only_two_disposable_tools_and_preserves_private_history(
    tmp_path, monkeypatch, tls, caplog
):
    config = configured(tmp_path, **_CPU)
    monkeypatch.setattr(confine, "supported", Mock(side_effect=AssertionError))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    argv = ["printf", "%s", "private arg", "$HOME", ";", ""]
    steps = [
        ("exec_python", {"script": "print('private-python')"}),
        ("exec_bash", {"script": "echo private-bash", "timeout_seconds": 5}),
        ("exec_bash", {"argv": argv, "timeout_seconds": 10}),
    ]
    requests = scripted_chat(monkeypatch, steps)
    result = {
        "exit_code": 0,
        "stdout": "ok",
        "stderr": "",
        "cleanup": "confirmed",
        "job_id": "script-" + "1" * 32,
    }

    async def scenario():
        app = await factory.ApplicationFactory(config).open()
        try:
            listener, cpu = app.worker_listener, config.execution.cpu
            tls.assert_called_once_with(ca=cpu.ca, cert=cpu.cert, key=cpu.key)
            assert not listener.open_enrollment and not listener.credentials and not listener.object_urls
            assert listener.binding("cpu-worker") == connections.WorkerBinding(
                worker_id="cpu-worker",
                target_id="cpu-target",
                scope=config.scope,
                certificate_sha256="b" * 64,
            )
            assert (
                app.gpu_smoke is app.gpu is app.plans is app.cv_compute is app.host_inputs(tmp_path) is None
            )
            assert app.sandbox.disposable and not app.chat._agent.definition.allowed_skills
            script = AsyncMock(return_value=result)
            literal = AsyncMock(return_value=result)
            monkeypatch.setattr(app.sandbox, "run", script)
            monkeypatch.setattr(app.sandbox, "run_argv", literal)
            await app.sessions.create("s")
            turn = await app.chat.start_turn("s", "Exercise each tool")
            events = [event async for event in turn.events()]
            await turn.result()
            assert [e.data["content"] for e in events if e.name == "message"] == ["ok"]
            assert "private-" not in str([e.data for e in events if e.name == "tool"])
            owner = script.await_args_list[0].args[0]
            assert [call.args for call in script.await_args_list] == [
                (owner, "python", "print('private-python')", 120),
                (owner, "bash", "echo private-bash", 5),
            ]
            literal.assert_awaited_once_with(owner, tuple(argv), 10)
            history = await SessionService(app.sessions).provenance("s")
            assert "private-" not in str(history) and "private arg" not in str(history)
            command, bash, python = history["records"]
            assert command["request"]["script_sha256"] == digest(argv)
            assert command["request"]["tool"] == bash["request"]["tool"] == "exec_bash"
            assert command["request"]["interpreter"] == "argv" and bash["request"]["interpreter"] == "bash"
            for record in (command, bash, python):
                assert record["state"] == "succeeded"
                assert record["request"]["environment"] == "openshell-cpu"
                assert record["request"]["runtime"]["backend"] == "openshell"
                assert record["request"]["runtime"]["image"] == _IMAGE
                assert record["result"]["job_id"] == result["job_id"]
        finally:
            await app.chat.close()
            await app.close_resources()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert "private-" not in caplog.text and "private arg" not in caplog.text
    startup = next(record.khai_event_fields for record in caplog.records if record.msg == "gateway.execution")
    assert sorted(startup["tools"]) == ["exec_bash", "exec_python"]
    assert len(requests) == 4
    for request in requests:
        assert sorted(item["function"]["name"] for item in request["tools"]) == ["exec_bash", "exec_python"]
        for item in request["tools"]:
            fields = item["function"]["parameters"]["properties"]
            assert {"project", "process", "request_id", "yield_ms"}.isdisjoint(fields)
        assert "Pass process alone" not in request["messages"][0]["content"]
        assert "fresh offline sandbox" in request["messages"][0]["content"]
        assert "argv" in request["messages"][0]["content"]
        assert "exec_command" not in request["messages"][0]["content"]
        assert "run-code" not in request["messages"][0]["content"]


@asynccontextmanager
async def _registered(tmp_path, monkeypatch, service, **settings):
    """Only the model endpoint and OpenShell service are simulated."""
    from dataclasses import replace

    pytest.importorskip("openshell")
    from khai.integrations.compute.cpu_session import worker_exchange
    from khai.integrations.compute.workers.entrypoint import ExecutionWorker
    from khai.integrations.compute.workers.openshell import OpenShellLaunchPolicy, OpenShellRuntime
    from khai.integrations.compute.workers.service import WorkerService
    from khai.tests.integrations.integration.test_cpu_channel import CPU, HOST, tls_pair
    tls_dir = tmp_path / "tls"
    _, peer, pin = tls_pair(tls_dir)
    config = configured(tmp_path, **{
        **_CPU, "KHAI_WORKER_LISTENER_ADDRESS": HOST, "KHAI_WORKER_LISTENER_PORT": "0",
        "KHAI_CPU_WORKER_SHA256": pin, "KHAI_CPU_TLS_CA": str(tls_dir / "ca.crt"),
        "KHAI_CPU_TLS_CERT": str(tls_dir / "gateway.crt"), "KHAI_CPU_TLS_KEY": str(tls_dir / "gateway.key"),
        **settings,
    })
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    app = await factory.ApplicationFactory(config).open()
    host = app.worker_listener
    await host.start()
    state = tmp_path / "worker"
    registration = replace(CPU, scope=config.scope, target_id=config.execution.cpu.target_id)
    worker = ExecutionWorker(
        scope=config.scope, target_id=registration.target_id, state_dir=state,
        runtime=OpenShellRuntime(image=_IMAGE, state_dir=state, client=service.client),
        launch_policy=OpenShellLaunchPolicy(image=_IMAGE), forward_output=False,
    )
    await worker.start()
    outbound = WorkerService(worker)
    channel = connections.WorkerConnection(
        registration, HOST, host.bound_port, ssl_context=peer, dispatch=outbound.dispatch
    )
    worker.credentials = channel.resolve_credential
    worker.runtime.bind_session(worker_exchange(channel.session_frame))
    stop = asyncio.Event()
    running = asyncio.create_task(outbound.run(channel, stop))
    try:
        await host.wait_for_worker(registration.worker_id, timeout_seconds=3)
        yield app
    finally:
        await app.chat.close()
        stop.set()
        await asyncio.wait_for(running, 5)
        await outbound.close()
        await host.close()
        await worker.shutdown()
        await app.close_resources()


def test_intake_through_registered_worker_and_sdk(tmp_path, monkeypatch):
    pytest.importorskip("openshell")
    from khai.tests.integrations.integration.test_openshell_cpu import Service

    service = Service()
    service.output = b"validated"
    steps = [
        ("exec_python", {"script": "print('first')"}),
        ("exec_bash", {"script": "echo second"}),
        ("exec_bash", {"argv": ["printf", "%s", "$HOME"]}),
    ]
    requests = scripted_chat(monkeypatch, steps)

    async def scenario():
        async with _registered(tmp_path, monkeypatch, service) as app:
            await app.sessions.create("cpu-session")
            turn = await app.chat.start_turn("cpu-session", "Test the registered worker.")
            messages = [e.data["content"] async for e in turn.events() if e.name == "message"]
            await turn.result()
            assert messages == ["validated"] and len(requests) == 4
            assert service.calls[0].stdin == b"print('first')"
            assert service.calls[1].stdin == b"echo second"
            assert list(service.calls[2].command[-3:]) == ["printf", "%s", "$HOME"]
            assert len(service.deleted) == 3 and service.current is None
            history = await SessionService(app.sessions).provenance("cpu-session")
            assert len({record["result"]["job_id"] for record in history["records"]}) == 3
            assert all(record["result"]["cleanup"] == "confirmed" for record in history["records"])

    asyncio.run(scenario())


@pytest.mark.parametrize("settings", [
    {"KHAI_CPU_WORKSPACE": "shared"},
    {"KHAI_CPU_WORKSPACE": "session", "KHAI_EXECUTION_MODE": "scratch"},
])
def test_worker_workspace_cannot_silently_downgrade(tmp_path, settings):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**_CPU, **settings})


@pytest.mark.parametrize("when", ["creation", "in_chat"])
def test_intake_inspects_a_granted_reference_as_data_on_the_registered_worker(tmp_path, monkeypatch, when):
    import hashlib
    import json

    pytest.importorskip("openshell")
    from khai.apps.bootstrap.host_inputs import request_snapshot
    from khai.tests.integrations.integration.test_cpu_workspace import WorkspaceService

    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir(mode=0o700)
    data.mkdir()
    reference = data / "evaluate.py"
    reference.write_text("raise RuntimeError('PRIVATE')\ndtype = 'float64'\n")

    def inspect(result):
        source = result["output"]["content"]
        return "exec_python", {"script": source + '\nprobe({"input_index": 0, "files": ["evaluate.py"]})'}

    def answer(output):
        assert output["exit_code"] == 0 and output["cleanup"] == "confirmed"
        report, = json.loads(output["stdout"])["files"]
        assert report["status"] == "inspected"
        assert report["sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
        assert report["observations"] == [{"line": 2, "hint": "dtype=float64"}]
        return "The declared dtype is float64."

    requests = scripted_chat(monkeypatch, [
        ("skill_load", {"name": "run-code"}),
        ("skill_load", {"name": "run-code", "file": "compare/SKILL.md"}),
        ("skill_load", {"name": "run-code", "file": "compare/reference.py"}),
        inspect,
    ], answer=answer)

    async def scenario():
        async with _registered(
            work, monkeypatch, WorkspaceService(tmp_path), KHAI_CPU_WORKSPACE="session",
            KHAI_EXECUTION_MAX_TOOL_CALLS="4", KHAI_LLM_MAX_OUTPUT_TOKENS="4096",
        ) as app:
            sessions = SessionService(app.sessions, inputs=app.host_inputs(work))
            if when == "creation":
                with request_snapshot(work, (data,)) as grant:
                    session = (await sessions.create(grant))["session_id"]
            else:
                from khai.apps.bootstrap.attachments import request_attachment

                session = (await sessions.create())["session_id"]
                with request_attachment(work, session, reference, "snapshot") as (token, review):
                    async with app.chat.between_turns(session):
                        confirmed = await sessions.attach_input(session, token)
                assert confirmed["input"]["input_index"] == 0
                assert confirmed["input"]["snapshot_id"] == review["snapshot_id"]
            turn = await app.chat.start_turn(session, "Check the declared precision without running evaluate.py.")
            events = [e async for e in turn.events()]
            await turn.result()
            assert [e.data["content"] for e in events if e.name == "message"] == ["The declared dtype is float64."]
            await sessions.detach_inputs(session)
            record, = (await sessions.provenance(session))["records"]
            assert record["request"]["tool"] == "exec_python" and record["state"] == "succeeded"
            assert "PRIVATE" not in str((requests, events, record))

    asyncio.run(scenario())


@pytest.mark.parametrize("approve", [False, True], ids=["deny", "apply"])
def test_session_intake_exports_complete_reviewable_patch_on_the_registered_worker(tmp_path, monkeypatch, approve):
    """Edit the private copy with scripts through the SDK and mTLS, then review the exact export."""
    pytest.importorskip("openshell")
    from khai.apps.bootstrap.host_inputs import request_snapshot
    from khai.apps.bootstrap.project_review import review_project
    from khai.tests.integrations.integration.test_cpu_workspace import WorkspaceService

    service = WorkspaceService(tmp_path)
    work, project = tmp_path / "work", tmp_path / "source"
    work.mkdir(mode=0o700)
    project.mkdir()
    source = project / "check.py"
    original = "assert 2 + 2 == 5\n"
    source.write_text(original)
    export = {}

    def read(result):
        export["base_id"] = result["output"]["provenance_id"]
        return "read_file", {"path": "project/check.py"}

    def baseline(result):
        assert result["output"]["lines"][0]["text"] == original.strip()
        return "exec_bash", {"argv": ["python3", "-B", "project/check.py"]}

    def edit(result):
        assert result["output"]["exit_code"] == 1
        return "exec_python", {"script": (
            "from pathlib import Path\n"
            "path = Path('project/check.py')\n"
            "source = path.read_text()\n"
            f"assert source == {original!r}\n"
            "path.write_text(source.replace('5', '4'))"
        )}

    def finish(result):
        assert result["output"]["exit_code"] == 0
        return "exec_bash", {"project": {
            "base_id": export["base_id"], "verify_argv": ["python3", "-B", "check.py"],
        }}

    def answer(output):
        export.update(output)
        return "Ready for review."

    steps = [
        ("skill_load", {"name": "run-code"}),
        ("exec_bash", {"project": {"input_index": 0}}), read, baseline, edit,
        ("exec_python", {"script": "open('project/data.txt', 'w').write('x' * 520000)"}),
        ("exec_bash", {"script": "cd project && python3 -B check.py && test -s data.txt"}), finish,
    ]
    requests = scripted_chat(monkeypatch, steps, answer=answer)

    async def scenario():
        async with _registered(
            work, monkeypatch, service, KHAI_CPU_WORKSPACE="session", KHAI_EXECUTION_MAX_TOOL_CALLS="10",
            KHAI_CONTEXT_COMPACTION="false",
        ) as app:
            sessions = SessionService(app.sessions, inputs=app.host_inputs(work))
            with request_snapshot(work, (project,)) as grant:
                view = await sessions.create(grant)
            session = view["session_id"]
            turn = await app.chat.start_turn(session, "Fix check.py and export the patch", show_commands=True)
            events = [event async for event in turn.events()]
            await turn.result()
            assert export.get("verification_exit_code") == 0, [e.data for e in events if e.name == "error"]
            assert export["patch_bytes"] > 520000 and export["preview_truncated"]
            commands = [e.data["script"] for e in events if e.name == "command"]
            assert len(commands) == 5 and commands[-1] == "python3 -B check.py"
            verification = [e.data for e in events if e.name == "command_result"][-1]
            assert verification["exit_code"] == 0 and verification["provenance_id"] == export["provenance_id"]
            assert "preview" not in verification and "patch" not in verification
            tools = {tool["function"]["name"] for tool in requests[0]["tools"]}
            assert {
                "list_files", "read_file", "search_files",
                "exec_python", "exec_bash",
            } <= tools
            assert not {"exec_command", "ask_approval", "copy_project", "apply_patch", "workspace_diff"} & tools
            assert not {"start_process", "read_process", "list_processes", "stop_process"} & tools
            assert not {"inspect_reference", "compare_results"} & tools
            assert "project.base_id" in requests[0]["messages"][0]["content"]
            assert str(project) not in str(requests)
            assert len(service.deleted) == len(service.created) == 7 and service.current is None
            assert source.read_text() == original and not (project / "data.txt").exists()
            await sessions.detach_inputs(session)
            proposal = await sessions.workspace_diff(session, export["provenance_id"])
            assert "x" * 520000 in proposal["patch"]
            assert proposal["project"]["verification_exit_code"] == 0
            proposal.pop("api_version")
            proposal.update(proposal.pop("project"))
            return session, proposal

    session, proposal = asyncio.run(scenario())
    receipt = review_project(
        work, project, session, export["provenance_id"], lambda: proposal, lambda _: approve,
    )
    if approve:
        assert receipt["state"] == "applied" and source.read_text() == "assert 2 + 2 == 4\n"
        assert (project / "data.txt").read_text() == "x" * 520000
    else:
        assert receipt["state"] == "denied" and source.read_text() == original
        assert not (project / "data.txt").exists()


def test_ws_cpu_listener_retains_enrollment_and_protected_paths(tmp_path, tls):
    settings = {k: v for k, v in _CPU.items() if "_TLS_" not in k and not k.endswith("_SHA256")}
    config = configured(tmp_path, **settings, KHAI_CPU_WORKSPACE="session", KHAI_WORKER_TRANSPORT="ws")
    assert config.execution.cpu.private_files == ()
    listener = factory._build_openshell_listener(config, None)
    assert not listener.open_enrollment and listener.binding("cpu-worker").runtime == "openshell"
    assert listener.binding("cpu-worker").trusted_ws
    sandbox = factory._code_sandbox(config, worker_listener=listener)
    asyncio.run(sandbox.close())
    tls.assert_not_called()
    with pytest.raises(ValidationError):
        configured(tmp_path, **settings)
