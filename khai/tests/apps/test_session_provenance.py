# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session-scoped script provenance through the CLI and REST gateway."""

import asyncio
import hashlib
import io
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from khai.apps.cli.client import GatewayClient, GatewayError
from khai.apps.cli.main import main
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.contracts.script_provenance import PROJECT_POLICY_VERSION, ScriptRecord, project_identity
from apps_support import make_config, open_application
from test_cli import serve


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


def test_gateway_scopes_history_and_pages_after_reopen(tmp_path):
    config = make_config(tmp_path)
    application = open_application(config)
    records = [
        ScriptRecord(record_id=f"{i:020d}-{'a' * 32}", state="pending", request={})
        for i in range(51)
    ]

    async def seed():
        session = await application.sessions.create("s")
        await application.sessions.create("other")
        for record in records:
            await application.sessions.stores.provenance.start(session.key, record)
        await application.close_resources()

    asyncio.run(seed())
    reopened = open_application(config)
    app = create_app(SessionService(reopened.sessions), close_resources=reopened.close_resources)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        path = "/v1/sessions/s/provenance"
        page = client.get(path).json()
        assert page["session_id"] == "s" and page["api_version"] == 1
        assert page["records"] == [r.to_dict() for r in reversed(records[1:])]
        tail = client.get(path, params={"before": page["next_before"]}).json()
        assert tail["records"] == [records[0].to_dict()] and tail["next_before"] is None
        assert client.get("/v1/sessions/other/provenance").json()["records"] == []
        for params in ({"limit": "bad"}, {"limit": 0}, {"limit": 201}, {"before": "bad"}):
            assert client.get(path, params=params).status_code == 422
        response = client.get("/v1/sessions/missing/provenance")
        assert response.status_code == 404 and response.json()["error"]["code"] == "session_not_found"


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


def test_cli_exports_verified_patch_after_restart_as_exact_redirected_utf8(tmp_path):
    config = make_config(tmp_path)
    application = open_application(config)
    record = ScriptRecord(record_id="0" * 20 + "-" + "a" * 32, state="pending", request={"tool": "workspace_diff"})
    patch = "--- a/test\n+++ b/test\n@@ -1 +1 @@\n-a\r\n+é\x1b[2J\r\n"
    result = {"patch_sha256": hashlib.sha256(patch.encode()).hexdigest()}

    async def seed():
        session = await application.sessions.create("source")
        await application.sessions.create("other")
        store = application.sessions.stores.provenance
        await store.start(session.key, record)
        await store.finish(session.key, replace(record, state="succeeded", result=result), patch=patch)
        await application.close_resources()

    asyncio.run(seed())
    reopened = open_application(config)
    app = create_app(SessionService(reopened.sessions), close_resources=reopened.close_resources)
    with serve(app) as port:
        env = {"HOME": str(tmp_path), "KHAI_ENV_FILE": str(tmp_path / "none"), "KHAI_GATEWAY_PORT": str(port)}

        def run(session, *, terminal=False):
            out = io.TextIOWrapper(io.BytesIO(), encoding="ascii", newline="\r\n")
            out.isatty = lambda: terminal
            err = io.StringIO()
            code = main(["session", "diff", session, record.record_id], environment=env, stdout=out, stderr=err)
            return code, out.buffer.getvalue(), err.getvalue()

        assert run("sou") == (0, patch.encode(), "")
        for session, tty, reason in [("source", True, "redirect_required"), ("other", False, "patch_not_found")]:
            code, data, err = run(session, terminal=tty)
            assert code == 1 and data == b"" and reason in err
        path = f"http://127.0.0.1:{port}/v1/sessions/source/provenance"
        with httpx.Client(trust_env=False) as client:
            assert client.get(f"{path}/{record.record_id}/diff").headers["cache-control"] == "no-store"
            assert client.get(f"{path}/bad/diff").status_code == 422
            assert client.get(path).json()["records"][0]["result"] == result


def test_project_export_joins_only_its_own_successful_bound_copy_after_restart(tmp_path):
    config = make_config(tmp_path)
    application = open_application(config)
    patch = "changed UTF-8 text ✓\n"
    base_hash, target_hash = "d" * 64, "e" * 64
    project_id = project_identity("/private/original", 5, 7)
    info = tmp_path.stat()
    work_id = project_identity(str(tmp_path), info.st_dev, info.st_ino)
    base = ScriptRecord(
        record_id="1" * 20 + "-" + "a" * 32, state="pending",
        request={"tool": "copy_project", "input_index": 1, "project_id": project_id, "work_id": work_id},
    )
    export = ScriptRecord(
        record_id="2" * 20 + "-" + "b" * 32, state="pending",
        request={
            "tool": "workspace_diff", "input_index": 1, "base_id": base.record_id, "base_sha256": base_hash,
            "policy_version": PROJECT_POLICY_VERSION, "expires_at": 3600, "work_id": work_id,
        },
    )
    result = {
        "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(), "workspace_sha256": target_hash,
        "verification_exit_code": 3,
    }

    async def seed():
        store = application.sessions.stores.provenance
        for name in ("source", "no-base", "mismatched", "legacy", "wrong-work", "bad-index"):
            session = await application.sessions.create(name)
            if name != "no-base":
                initial = base_hash if name != "mismatched" else "c" * 64
                request = dict(base.request)
                if name == "legacy":
                    request.pop("work_id")
                if name == "wrong-work":
                    request["work_id"] = "a" * 64
                copy = replace(base, request=request)
                await store.start(session.key, copy)
                await store.finish(session.key, replace(copy, state="succeeded", result={"base_sha256": initial}))
            request = dict(export.request)
            if name == "legacy":
                request.pop("work_id")
            if name == "bad-index":
                request["input_index"] = True
            attempt = replace(export, request=request)
            await store.start(session.key, attempt)
            await store.finish(session.key, replace(attempt, state="succeeded", result=result), patch=patch)
        await application.close_resources()

    asyncio.run(seed())
    reopened = open_application(config)
    service = SessionService(reopened.sessions, inputs=SimpleNamespace(work=tmp_path, gpu=None))
    plain = SessionService(reopened.sessions)
    assert "project" not in asyncio.run(plain.workspace_diff("source", export.record_id))
    # Reopening the same database from another workspace cannot grant a fresh review.
    other = tmp_path / "other"
    other.mkdir()
    moved = SessionService(reopened.sessions, inputs=SimpleNamespace(work=other, gpu=None))
    other_diff = asyncio.run(moved.workspace_diff("source", export.record_id))
    assert other_diff["patch"] == patch and "project" not in other_diff
    with serve(create_app(service, close_resources=reopened.close_resources)) as port:
        client = GatewayClient(f"http://127.0.0.1:{port}")
        try:
            assert client.project_export("source", export.record_id) == {
                "session_id": "source", "record_id": export.record_id, "patch": patch,
                "work_id": project_identity(str(tmp_path), info.st_dev, info.st_ino),
                "project_id": project_id, "base_sha256": base_hash,
                "policy_version": PROJECT_POLICY_VERSION, "expires_at": 3600, **result,
            }
            for session in ("no-base", "mismatched", "legacy", "wrong-work", "bad-index"):
                assert client.workspace_diff(session, export.record_id) == patch
                with pytest.raises(GatewayError) as failure:
                    client.project_export(session, export.record_id)
                assert failure.value.code == "project_unavailable"
        finally:
            client.close()


@pytest.mark.parametrize("field,value", [
    ("work_id", None), ("project_id", "secret path"), ("base_sha256", ""), ("workspace_sha256", "x" * 64),
    ("policy_version", True), ("expires_at", -1), ("verification_exit_code", False), ("patch", "secret"),
])
def test_project_export_rejects_malformed_or_extra_metadata(field, value):
    record_id = "1" * 20 + "-" + "a" * 32
    project = {
        "work_id": "1" * 64, "project_id": "2" * 64, "base_sha256": "3" * 64, "workspace_sha256": "4" * 64,
        "policy_version": PROJECT_POLICY_VERSION, "expires_at": 3600, "verification_exit_code": None,
    }
    project[field] = value

    def reply(request):
        return httpx.Response(200, json={
            "api_version": 1, "session_id": "s", "record_id": record_id, "patch": "secret",
            "patch_sha256": hashlib.sha256(b"secret").hexdigest(), "project": project,
        })

    client = GatewayClient("http://localhost", transport=httpx.MockTransport(reply))
    try:
        with pytest.raises(GatewayError) as failure:
            client.project_export("s", record_id)
        assert failure.value.code == "project_unavailable" and "secret" not in str(failure.value)
    finally:
        client.close()


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("fault", [None, "short", "blocked", "write", "flush"])
def test_diff_cli_requires_complete_flushed_output(tmp_path, binary, fault):
    patch = "+private ✓\n"
    data = patch.encode("utf-8") if binary else patch
    sink = SimpleNamespace(write=Mock(return_value=len(data)), flush=Mock(), isatty=lambda: False)
    if fault in ("short", "blocked"):
        sink.write.return_value = len(data) - 1 if fault == "short" else None
    elif fault:
        getattr(sink, fault).side_effect = OSError("private output path")

    client = SimpleNamespace(
        list_sessions=lambda **_: {"sessions": [{"session_id": "source"}], "next_cursor": None},
        workspace_diff=lambda session, record: patch, close=lambda: None,
    )
    out = SimpleNamespace(buffer=sink, isatty=lambda: False) if binary else sink
    err = io.StringIO()
    code = main(
        ["session", "diff", "source", "0" * 20 + "-" + "a" * 32],
        environment={"HOME": str(tmp_path), "KHAI_ENV_FILE": str(tmp_path / "none")},
        client_factory=lambda _: client, stdout=out, stderr=err,
    )
    sink.write.assert_called_once_with(data)
    if fault:
        assert code == 1 and "patch_write_failed" in err.getvalue() and "private" not in err.getvalue()
    else:
        assert code == 0 and not err.getvalue()
        sink.flush.assert_called_once_with()


@pytest.mark.parametrize("field", ["record_id", "session_id", "patch", "patch_sha256"])
def test_diff_client_rejects_mismatches_without_printing_private_content(field):
    record_id = "0" * 20 + "-" + "a" * 32

    def reply(request):
        assert request.url.raw_path == f"/v1/sessions/a%2Fb/provenance/{record_id}/diff".encode()
        payload = {
            "api_version": 1, "session_id": "a/b", "record_id": record_id,
            "patch": "private", "patch_sha256": hashlib.sha256(b"private").hexdigest(),
        }
        payload[field] = "wrong"
        return httpx.Response(200, json=payload)

    client = GatewayClient("http://localhost", transport=httpx.MockTransport(reply))
    try:
        with pytest.raises(GatewayError) as failure:
            client.workspace_diff("a/b", record_id)
        assert failure.value.code == "invalid_response" and "private" not in str(failure.value)
        with pytest.raises(GatewayError) as failure:
            client.workspace_diff("a/b", "../x")
        assert failure.value.code == "invalid_record_id"
    finally:
        client.close()
