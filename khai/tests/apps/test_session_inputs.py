# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only the local CLI can approve host folders for a newly allocated script owner."""

import asyncio
import io
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.bootstrap.host_inputs import request_inputs
from khai.apps.cli.client import GatewayClient
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.script_provenance import project_identity
from khai.core.errors import ProviderError
from khai.harness.tools.registry import execution_owner
from khai.integrations.sandbox.session import OpenShellSandbox
from test_cli import serve


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    work = tmp_path / "workspace"
    data = tmp_path / "data" / "nested inputs"
    data.mkdir(parents=True)
    work.mkdir(mode=0o700)
    config = AppConfig.from_environment({
        "KHAI_WORK_DIR": str(work), "KHAI_EXECUTION_MODE": "scratch", "KHAI_DEPLOY_MODE": "host",
        "KHAI_CV_ENABLED": "false", "KHAI_WORKER_LISTENER_ENABLED": "false",
        "KHAI_DATABASE_PATH": str(tmp_path / "state" / "sessions.db"), "KHAI_TELEMETRY_ENABLED": "false",
    })
    monkeypatch.setattr(OpenShellSandbox, "preflight", lambda _: None)
    application = asyncio.run(ApplicationFactory(config).open())
    sandbox = application.sandbox
    attached = {}
    def attach(owner, refs, *, work_id):
        info = work.stat()
        assert work_id == project_identity(str(work), info.st_dev, info.st_ino)
        attached[owner] = refs

    monkeypatch.setattr(sandbox, "prepare_inputs", AsyncMock(side_effect=attach))
    monkeypatch.setattr(sandbox, "has_inputs", attached.__contains__)
    monkeypatch.setattr(sandbox, "release_inputs", AsyncMock(side_effect=lambda owner: attached.pop(owner, None)))
    service = SessionService(application.sessions, inputs=application.host_inputs(work))
    try:
        yield application, service, work, data
    finally:
        asyncio.run(application.close_resources())


def test_cli_grants_only_the_new_session_and_reports_no_paths_in_public_metadata(gateway, monkeypatch):
    application, service, work, data = gateway
    # A loopback-only client must not send the user's one-use authorization to a configured proxy.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.delenv("NO_PROXY", raising=False)
    other = data.with_name("more")
    other.mkdir()
    launcher = work / "launcher.env"
    launcher.write_text(f"KHAI_WORK_DIR={work}\n")
    with serve(create_app(service)) as port:
        env = {"KHAI_ENV_FILE": str(launcher), "KHAI_GATEWAY_PORT": str(port)}

        def cli(*args):
            out, err = io.StringIO(), io.StringIO()
            assert main(["session", *args], environment=env, stdout=out, stderr=err) == 0, err.getvalue()
            return out.getvalue().strip()

        session = cli("new", "--read-only", str(data), "--read-only", str(other), "--no-chat")
        assert "Read-only host folders attached" in cli("show", session)
        assert "Read-only" not in cli("show", cli("new", "--no-chat"))
        monkeypatch.setattr("builtins.input", lambda _: "/exit")
        monkeypatch.setattr("khai.apps.cli.render._pending_input", lambda: False)
        assert "Read-only host folders attached" in cli("resume", session)
        key = SessionKey(scope=application.config.scope, session_id=session)
        owner = execution_owner(key)
        sandbox = application.sandbox
        sandbox.prepare_inputs.assert_awaited_once()
        actual, grants = sandbox.prepare_inputs.await_args.args
        assert actual == owner and [ref.path for ref in grants] == [str(data), str(other)]
        assert not list(work.glob(".khai-inputs-*"))
        response = httpx.get(f"http://127.0.0.1:{port}/v1/sessions/{session}", trust_env=False)
        assert response.json()["read_only_inputs"] is True and str(data) not in response.text
        cli("delete", session, "--yes")
        sandbox.release_inputs.assert_awaited_once_with(owner)


def test_detach_requires_confirmation_and_preserves_history(gateway, monkeypatch):
    application, service, work, data = gateway
    with request_inputs(work, (data,)) as token:
        session = asyncio.run(service.create(token))["session_id"]
    key = SessionKey(scope=application.config.scope, session_id=session)
    asyncio.run(application.sessions.accept(
        UserRequest(request_id="r1", task_id="t1", session=key, text="Count the rows")
    ))
    with serve(create_app(service)) as port:
        env = {"KHAI_GATEWAY_PORT": str(port), "KHAI_WORK_DIR": str(work), "KHAI_ENV_FILE": str(work / "absent")}
        args = ["session", "detach", session[:8]]
        monkeypatch.setattr("builtins.input", lambda _: "n")
        assert main(args, environment=env) == 1
        application.sandbox.release_inputs.assert_not_awaited()
        assert main([*args, "--yes"], environment=env) == 0
        application.sandbox.release_inputs.assert_awaited_once_with(execution_owner(key))
        assert "read_only_inputs" not in asyncio.run(service.get(session))
        assert asyncio.run(service.messages(session))["messages"][0]["content"] == "Count the rows"
        assert main([*args, "--yes"], environment=env) == 0


def test_rest_cannot_grant_a_path_replay_or_attach_to_an_existing_session(gateway):
    application, service, work, data = gateway
    with TestClient(create_app(service), base_url="http://127.0.0.1") as client:
        with request_inputs(work, (data,)) as token:
            for body in ({"paths": [str(data)]}, {"input_grant": str(data)},
                         {"input_grant": token, "session_id": "existing"}, {"input_grant": "0" * 32}):
                response = client.post("/v1/sessions", json=body)
                assert response.status_code == 422 and str(data) not in response.text
            assert client.post("/v1/sessions", json={"input_grant": token}).status_code == 201
            replay = client.post("/v1/sessions", json={"input_grant": token})
            assert replay.status_code == 422 and token not in replay.text
        with request_inputs(work, (application.config.database.path.parent,)) as token:
            assert client.post("/v1/sessions", json={"input_grant": token}).status_code == 422
        assert len(client.get("/v1/sessions").json()["sessions"]) == 1
    application.sandbox.prepare_inputs.assert_awaited_once()


def test_no_session_is_published_if_the_mount_fails_or_is_unsupported(gateway):
    application, service, work, data = gateway
    application.sandbox.prepare_inputs.side_effect = ProviderError("sandbox_policy_failed", "Probe failed")
    for selected, expected in ((service, 502), (SessionService(application.sessions), 409)):
        with TestClient(create_app(selected), base_url="http://127.0.0.1") as client:
            with request_inputs(work, (data,)) as token:
                response = client.post("/v1/sessions", json={"input_grant": token})
                assert response.status_code == expected and token not in response.text
                assert not client.get("/v1/sessions").json()["sessions"]


def test_permission_error_reaches_the_cli_without_publishing_a_session(gateway):
    application, service, work, data = gateway
    application.sandbox.prepare_inputs.side_effect = ProviderError(
        "sandbox_input_permission_denied", "Check read and execute permissions on --read-only folder #1."
    )
    err = io.StringIO()
    with serve(create_app(service)) as port:
        code = main(
            ["session", "new", "--read-only", str(data), "--no-chat"],
            environment={"KHAI_WORK_DIR": str(work), "KHAI_GATEWAY_PORT": str(port),
                         "KHAI_ENV_FILE": str(work / "absent")},
            stderr=err,
        )
        assert code == 1 and "error [sandbox_input_permission_denied]" in err.getvalue()
        assert "read and execute" in err.getvalue() and str(data) not in err.getvalue()
        assert not list(work.glob(".khai-inputs-*"))
    assert not asyncio.run(service.list(limit=1, cursor=None))["sessions"]


def test_failed_session_persistence_releases_prepared_inputs(gateway, monkeypatch):
    application, service, work, data = gateway
    monkeypatch.setattr(application.sessions, "create", AsyncMock(side_effect=RuntimeError("store failed")))
    with request_inputs(work, (data,)) as token, pytest.raises(RuntimeError, match="store failed"):
        asyncio.run(service.create(token))
    sandbox = application.sandbox
    sandbox.release_inputs.assert_awaited_once_with(sandbox.prepare_inputs.await_args.args[0])


def test_older_gateway_cannot_silently_start_a_chat_without_the_requested_mount(gateway, monkeypatch):
    _, _, work, data = gateway
    requests = []

    def old_gateway(request):
        requests.append(json.loads(request.content))
        return httpx.Response(201, json={"api_version": 1, "session_id": "old"})

    client = GatewayClient("http://127.0.0.1", transport=httpx.MockTransport(old_gateway))
    monkeypatch.setattr("builtins.input", Mock(side_effect=AssertionError))
    err = io.StringIO()
    code = main(
        ["session", "new", "--read-only", str(data)],
        environment={"KHAI_WORK_DIR": str(work), "KHAI_ENV_FILE": str(work / "absent")},
        client_factory=lambda _: client, stderr=err,
    )
    assert code == 1 and "host_inputs_unavailable" in err.getvalue()
    assert len(requests) == 1 and set(requests[0]) == {"input_grant"} and str(data) not in str(requests)
    assert not list(work.glob(".khai-inputs-*"))
