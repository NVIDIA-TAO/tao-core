# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A script call persisted by Intake, read back through the gateway after a restart."""

import hashlib
import io
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from khai.apps.cli.client import GatewayClient, GatewayError
from khai.apps.cli.main import main
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.contracts.llm import FinishReason, LLMTurn
from khai.core.contracts.tools import ToolCall, ToolFailure, ToolFailureKind, ToolResult
from khai.harness.agents.intake import IntakeAgent
from khai.harness.context.builder import ContextBuilder
from khai.harness.runtime.engine import ChatService
from khai.harness.sessions.script_history import _outcome
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry
from khai.harness.tools.sandbox import sandbox_bindings
from apps_support import FAKE_MODEL, ScriptedLLM, make_chat_service, make_config, open_application
from test_cli import serve


class Sandbox:
    writable = ()

    async def run(self, owner, interpreter, script, timeout_seconds):
        return {"stdout": "private output", "stderr": "", "exit_code": 0}


async def _gpu(worker, device, interpreter, script, timeout):
    return {"worker": worker, "device": device, "duration_ms": 12, "exit_code": 1, "stderr": "private error"}


def _chat(app, llm):
    agent = make_chat_service(app, llm)._agent.definition
    limits = replace(agent.limits, max_model_turns=3, max_tool_calls=2, max_context_tokens=16_000)
    bindings = sandbox_bindings(Sandbox(), gpu=_gpu)
    definition = replace(agent, allowed_tools=tuple(binding.ref for binding in bindings), limits=limits)
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    capabilities = replace(llm.capabilities(FAKE_MODEL), max_context_tokens=16_000, supports_tools=True)
    builder = ContextBuilder(dispatcher, capabilities)
    return ChatService(app.sessions, app.store.coordinator, IntakeAgent(definition, llm, builder))


def test_checkpoint_history_after_restart_is_scoped_paged_and_contains_no_source_or_streams(tmp_path):
    from fastapi.testclient import TestClient

    config = make_config(tmp_path)
    app = open_application(config)
    script = "print('private source')"
    llm = ScriptedLLM(turns=[
        LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(
            ToolCall(call_id="a", name="exec_bash", arguments={"script": "hostname"}),
            ToolCall(call_id="b", name="exec_python", arguments={"script": script, "worker": "gpu-2", "device": 1}),
        )),
        LLMTurn(finish_reason=FinishReason.END_TURN, text="done"),
    ])
    gateway = create_app(SessionService(app.sessions), _chat(app, llm))
    with TestClient(gateway, base_url="http://127.0.0.1") as client:
        sid = client.post("/v1/sessions").json()["session_id"]
        stream = client.post(f"/v1/sessions/{sid}/chat/stream", json={"text": "run"})
        assert "completed" in stream.text and "script (" in stream.text and "private" not in stream.text, stream.text
    restarted = create_app(SessionService(open_application(config).sessions))
    with TestClient(restarted, base_url="http://127.0.0.1") as client:
        path = f"/v1/sessions/{sid}/provenance"
        first = client.get(path, params={"limit": 1}).json()
        assert len(first["records"]) == 1
        record = first["records"][0]
        assert record["request"]["script_sha256"] == hashlib.sha256(script.encode()).hexdigest()
        assert record["state"] == "failed" and record["result"]["duration_ms"] == 12
        assert record["result"]["worker"] == "gpu-2" and record["result"]["device"] == 1
        cursor = first["next_before"]
        assert cursor == record["record_id"]
        second = client.get(path, params={"before": cursor}).json()
        assert second["next_before"] is None
        assert second["records"][0]["state"] == "succeeded"
        assert second["records"][0]["request"]["tool"] == "exec_bash"
        assert "private" not in json.dumps([first, second])
        other = client.post("/v1/sessions").json()["session_id"]
        assert client.get(f"/v1/sessions/{other}/provenance").json()["records"] == []
        assert client.get(f"/v1/sessions/{other}/provenance", params={"before": cursor}).status_code == 422
        assert client.get(path, params={"before": "bogus"}).status_code == 422
        for limit in (0, 201, "bad"):
            assert client.get(path, params={"limit": limit}).status_code == 422
        assert client.get("/v1/sessions/missing/provenance").status_code == 404


def test_unfinished_stopped_and_uncertain_calls_remain_distinct():
    failure = ToolFailure(kind=ToolFailureKind.CANCELLED, message="private")
    assert _outcome(None) == ("pending", {})
    assert _outcome(ToolResult.failed("a", failure)) == ("unknown", {"failure_kind": "cancelled"})
    lost = ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="lost worker")
    assert _outcome(ToolResult.failed("a", lost))[0] == "unknown"
    rejected = ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="invalid script")
    assert _outcome(ToolResult.failed("a", rejected))[0] == "rejected"
    stopped = ToolResult.succeeded("a", {"stopped": "timeout", "duration_ms": 50, "stderr": "private"})
    assert _outcome(stopped) == ("stopped", {"duration_ms": 50, "stopped": "timeout"})


def test_session_provenance_cli_pages_newest_first_and_honors_limit(tmp_path):
    records = [{"id": str(i)} for i in reversed(range(204))]
    cursor = "opaque +/?&"
    calls = []

    async def provenance(session_id, limit, before):
        calls.append((session_id, limit, before))
        start = 0 if before is None else int(before.removeprefix(cursor))
        end = start + limit
        return {
            "api_version": 1, "session_id": session_id, "records": records[start:end],
            "next_before": f"{cursor}{end}" if end < len(records) else None,
        }

    service = SimpleNamespace(provenance=provenance, list=AsyncMock(return_value={
        "api_version": 1, "sessions": [{"session_id": "ab-1"}, {"session_id": "ac-2"}], "next_cursor": None,
    }))
    with serve(create_app(service)) as port:
        def run(*args):
            out, err = io.StringIO(), io.StringIO()
            env = {"HOME": str(tmp_path), "KHAI_ENV_FILE": str(tmp_path / "absent"), "KHAI_GATEWAY_PORT": str(port)}
            code = main(["session", "provenance", *args], environment=env, stdout=out, stderr=err)
            return code, out.getvalue(), err.getvalue()

        for options, count, pages in [
            ([], 204, [(200, None), (200, cursor + "200")]),
            (["--limit", "1"], 1, [(1, None)]),
            (["--limit", "202"], 202, [(200, None), (2, cursor + "200")]),
        ]:
            calls.clear()
            code, out, err = run("ab", *options)
            assert code == 0, err
            assert json.loads(out) == records[:count]
            assert calls == [("ab-1", size, before) for size, before in pages]

        calls.clear()
        for args, error in [(("a",), "ambiguous_session"), (("ab", "--limit", "0"), "invalid_page_size")]:
            code, out, err = run(*args)
            assert code == 1 and not out and error in err
        assert not calls

        # A stale gateway should not keep the CLI fetching the same page forever.
        service.provenance = AsyncMock(return_value={
            "api_version": 1, "session_id": "ab-1", "records": records[:1], "next_before": cursor,
        })
        code, out, err = run("ab")
        assert code == 1 and not out and "invalid_response" in err
        assert service.provenance.await_count == 2


@pytest.mark.parametrize("session,records,cursor", [
    ("other", [{"id": "private"}], None),
    ("a/b?c", [], "cursor-with-no-records"),
    ("a/b?c", [{"id": "private"}] * 51, None),
])
def test_session_provenance_client_encodes_id_and_rejects_unscoped_or_invalid_page(session, records, cursor):
    def reply(request):
        assert request.url.raw_path == b"/v1/sessions/a%2Fb%3Fc/provenance?limit=50"
        return httpx.Response(200, json={
            "api_version": 1, "session_id": session, "records": records, "next_before": cursor,
        })

    client = GatewayClient("http://localhost", transport=httpx.MockTransport(reply))
    try:
        with pytest.raises(GatewayError) as failure:
            client.provenance("a/b?c")
        assert failure.value.code == "invalid_response" and "private" not in str(failure.value)
    finally:
        client.close()
