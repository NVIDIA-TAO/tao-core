# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File-tool permission, recovery, confidentiality and streaming contracts."""

import asyncio
import hashlib
import json
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.script_provenance import PROJECT_POLICY_VERSION, ScriptRecord
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ProviderError
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolEffect, ToolRegistry
from khai.harness.tools.sandbox import command_preview, execution_bindings

_SESSION = SessionKey(scope=AccessScope(user_id="user", workspace_id="work"), session_id="s")
_ID = "1" * 20 + "-" + "a" * 32
_BASE = "b" * 64
_HASH = "c" * 64


@pytest.fixture(params=(False, True), ids=("scratch", "openshell-session"))
def files(request):
    base = ScriptRecord(
        record_id=_ID, state="succeeded", request={"tool": "copy_project", "input_index": 1},
        result={"base_sha256": _BASE},
    )
    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock(), get=AsyncMock(return_value=base))
    provider = SimpleNamespace(writable=(), describe=lambda owner: {}, run_process=AsyncMock())
    if request.param:
        provider.session_workspace = True
        provider.run_argv = AsyncMock()
        provider.run = AsyncMock()
    bindings = execution_bindings(provider, managed=True, provenance=store)
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    progress = []
    context = ToolContext(owner="user", session=_SESSION, on_tool=lambda *args: progress.append(args))
    dispatch = DispatchContext(
        allowed_tools=tuple(item.ref for item in bindings), tool_timeout_seconds=5, tool_context=context,
    )

    def invoke(name, **arguments):
        call = ToolCall(call_id="call", name=name, arguments=arguments)
        return asyncio.run(dispatcher.invoke(call, dispatch))

    return SimpleNamespace(
        store=store, provider=provider, bindings={b.ref.name: b for b in bindings}, invoke=invoke,
        progress=progress, context=context,
    )


def _reply(report, patch="", *, missing=0):
    async def run(owner, interpreter, source, timeout, output, stop):
        assert interpreter == "bash" and source.startswith("exec python3 -I -S -B -u -")
        payload = (json.dumps(report) + "\n" + patch).encode()
        for i in range(0, len(payload), 113):
            output("stdout", payload[i:i + 113])
            output("stderr", b"private traceback")
        return {
            "cleanup": "confirmed", "exit_code": 0, "duration_ms": 5, "stdout_bytes": len(payload) + missing,
            "truncated": len(payload) > 8192, "stdout": "incomplete preview", "stderr": "private traceback",
        }
    return run


def test_queries_use_read_bindings_and_progress_has_no_paths_or_search_terms(files):
    files.provider.run_process.side_effect = _reply({"matches": []})
    for name in ("list_files", "search_files", "read_file"):
        assert files.bindings[name].effect == ToolEffect.READ_ONLY
    result = files.invoke("search_files", path="private/path", query="private text", input_index=1)
    assert result.ok and result.output == {"matches": ()}
    assert files.progress == [("search_files", "private arguments")]
    files.store.start.assert_not_awaited()
    files.provider.run_process.assert_awaited_once()


def test_edits_use_scripts_and_project_is_available_only_on_bash(files):
    assert {"copy_project", "apply_patch", "workspace_diff"}.isdisjoint(files.bindings)
    for name, binding in files.bindings.items():
        fields = binding.definition.input_schema["properties"]
        assert ("project" in fields) is (name == "exec_bash")
    assert files.bindings["exec_bash"].effect == ToolEffect.SIDE_EFFECTING
    assert files.bindings["exec_bash"].private_arguments
    for args in ({"input_index": 0}, {"base_id": _ID}):
        call = ToolCall(call_id="call", name="exec_bash", arguments={"project": args})
        assert command_preview(call, None) is None


@pytest.mark.parametrize("project", [
    {}, {"input_index": -1}, {"input_index": True}, {"input_index": 0, "base_id": _ID},
    {"input_index": 0, "verify_argv": ["true"]}, {"verify_argv": ["true"]},
    {"base_id": "unknown"}, {"base_id": _ID, "verify_argv": []},
    {"base_id": _ID, "verify_argv": ["a", ""]}, {"base_id": _ID, "base_sha256": _BASE},
    {"input_index": 1, "work_id": _HASH}, {"changes": [{"op": "delete", "path": "secret"}]},
])
def test_refuse_malformed_project_before_history_or_dispatch(files, project):
    failed = files.invoke("exec_bash", project=project)
    assert failed.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
    files.store.get.assert_not_awaited()
    files.store.start.assert_not_awaited()
    files.provider.run_process.assert_not_awaited()


def test_ordinary_script_output_cannot_create_a_reviewable_base(files):
    files.provider.run = AsyncMock(return_value={
        "exit_code": 0, "cleanup": "confirmed", "stdout": json.dumps({"base_sha256": _BASE}),
    })
    script = files.invoke("exec_bash", script="echo test")
    assert script.ok
    record = files.store.finish.await_args.args[1]
    assert record.request["tool"] == "exec_bash" and "base_sha256" not in record.result
    files.store.get.return_value = record
    rejected = files.invoke("exec_bash", project={"base_id": script.output["provenance_id"]})
    assert not rejected.ok and "import" in rejected.failure.message
    files.provider.run_process.assert_not_awaited()
    files.store.start.assert_awaited_once()


def test_no_launch_for_untrusted_base_illegal_targets_or_active_process(files):
    files.store.get.return_value = None
    assert not files.invoke("exec_bash", project={"base_id": _ID}).ok
    files.store.get.assert_awaited_once_with(_SESSION, _ID)
    files.context.processes = SimpleNamespace(active=True)
    blocked = files.invoke("exec_bash", project={"base_id": _ID, "verify_argv": ["private text"]})
    assert not blocked.ok and "active process" in blocked.failure.message
    assert "private text" not in str(files.progress)
    files.provider.run_process.assert_not_awaited()
    files.store.start.assert_not_awaited()


def _diff(patch):
    return {
        "base_sha256": _BASE, "workspace_sha256": _HASH,
        "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(), "changed_files": 1,
    }


@pytest.fixture
def mount(files):
    live = {"backend": "openshell", "project_ids": ["0" * 64, "1" * 64], "work_id": "2" * 64}
    files.provider.describe = lambda _: live
    return live


def test_only_the_selected_live_grant_can_bind_the_export(files, mount):
    grant = mount["project_ids"][1]
    files.provider.run_process.side_effect = _reply({
        "base_sha256": _BASE, "project_id": "f" * 64, "work_id": "f" * 64,
    })
    copy = files.invoke("exec_bash", project={"input_index": 1})
    assert copy.ok
    base = files.store.finish.await_args.args[1]
    assert base.request["project_id"] == grant
    assert base.request["work_id"] == mount["work_id"]
    assert mount["project_ids"][0] not in str(base) and "project_id" not in base.result
    files.store.get.return_value = base
    files.provider.run_process.side_effect = _reply(_diff("patch"), "patch")
    before = int(time.time())
    result = files.invoke("exec_bash", project={"base_id": base.record_id})
    assert result.ok
    request = files.store.finish.await_args.args[1].request
    assert result.output["review_expires_at"] == request["expires_at"]
    notice = files.context.reply_notices["project_review"]
    assert f"khai session apply {_SESSION.session_id} {result.output['provenance_id']}" in notice
    assert grant not in notice and mount["work_id"] not in notice
    assert request["work_id"] == base.request["work_id"]
    assert request["policy_version"] == PROJECT_POLICY_VERSION
    assert before <= request["expires_at"] - 86400 <= int(time.time())
    assert request["base_id"] == base.record_id and request["base_sha256"] == _BASE

    for key, value in (("work_id", "f" * 64), ("work_id", None),
                       ("project_ids", ["0" * 64, "f" * 64]), ("project_ids", [])):
        original = mount[key]
        mount[key] = value
        assert not files.invoke("exec_bash", project={"base_id": base.record_id}).ok
        mount[key] = original
    assert files.provider.run_process.await_count == files.store.start.await_count == 2


@pytest.mark.parametrize("failure", [False, True])
def test_new_export_clears_an_obsolete_review_command(files, mount, failure):
    files.provider.run_process.side_effect = _reply({"base_sha256": _BASE})
    copy = files.invoke("exec_bash", project={"input_index": 1})
    files.store.get.return_value = files.store.finish.await_args.args[1]
    base_id = copy.output["provenance_id"]
    files.provider.run_process.side_effect = _reply(_diff("patch"), "patch")
    assert files.invoke("exec_bash", project={"base_id": base_id}).ok
    notices = files.context.reply_notices
    assert "project_review" in notices

    notices["other"] = "unrelated notice"
    if failure:
        files.store.finish.side_effect = ProviderError("cannot_save", "storage failed")
    else:
        files.provider.run_process.side_effect = _reply({
            **_diff(""), "changed_files": 0, "workspace_sha256": _BASE,
        })
    result = files.invoke("exec_bash", project={"base_id": base_id})
    assert result.ok == (not failure)
    assert notices == {"other": "unrelated notice"}


@pytest.mark.parametrize("has_project_id", [False, True])
def test_legacy_copy_cannot_gain_a_host_binding_from_a_live_grant(files, mount, has_project_id):
    if has_project_id:
        base = files.store.get.return_value
        request = {**base.request, "project_id": mount["project_ids"][1]}
        files.store.get.return_value = replace(base, request=request)
    files.provider.run_process.side_effect = _reply(_diff("patch"), "patch")
    output = files.invoke("exec_bash", project={"base_id": _ID}).output
    assert "review_expires_at" not in output
    assert "project_review" not in files.context.reply_notices
    record = files.store.finish.await_args.args[1]
    assert not {"policy_version", "expires_at", "work_id"}.intersection(record.request)


def test_patch_is_saved_whole_and_only_the_preview_reaches_the_model(files):
    patch = "猫\n" * 5000 + "private end"
    report = {**_diff(patch), "verification_exit_code": 7}
    files.provider.run_process.side_effect = _reply(report, patch)
    args = {"base_id": _ID, "verify_argv": ["python3", "private_script.py"]}
    result = files.invoke("exec_bash", project=args)
    assert result.ok and result.output["preview_truncated"] and result.output["preview"] == patch[:3000]
    assert "private" not in str(result.output)
    call = ToolCall(call_id="call", name="exec_bash", arguments={"project": args})
    assert command_preview(call, None)["script"] == "python3 private_script.py"
    assert command_preview(call, result)["exit_code"] == 7
    session, record = files.store.finish.await_args.args
    assert session == _SESSION and record.result["verification_exit_code"] == 7
    assert "private" not in str(record) and "猫" not in str(record)
    assert files.store.finish.await_args.kwargs == {"patch": patch}


@pytest.mark.parametrize("fault", ["digest", "length", "base", "storage"])
def test_refuse_export_with_invalid_or_unconfirmed_bytes(files, fault):
    report = _diff("patch")
    if fault == "digest":
        report["patch_sha256"] = "0" * 64
    if fault == "base":
        report["base_sha256"] = _HASH
    if fault == "storage":
        files.store.finish.side_effect = ProviderError("cannot_save", "private detail")
    files.provider.run_process.side_effect = _reply(report, "patch", missing=int(fault == "length"))
    result = files.invoke("exec_bash", project={"base_id": _ID})
    assert not result.ok and "private" not in str(result.failure)
    if fault != "storage":
        assert not files.store.finish.await_args.kwargs
    files.provider.run_process.assert_awaited_once()


def test_interrupted_verification_does_not_claim_a_rejection_or_retry(files):
    files.provider.run_process.return_value = {"cleanup": "confirmed", "stopped": "timeout"}
    failed = files.invoke("exec_bash", project={"base_id": _ID, "verify_argv": ["private text"]})
    assert failed.failure.details["outcome"] == "unknown"
    assert files.store.finish.await_args.args[1].state == "unknown"
    assert "private text" not in str(files.store.start.await_args)
    files.provider.run_process.assert_awaited_once()
