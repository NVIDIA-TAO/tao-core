# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the full read-only project → scratch fix → reviewable Git patch workflow."""

import asyncio
import hashlib
import os
import shutil
import subprocess

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import execution_bindings
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.local_session import LocalSandbox, LocalSandboxSettings
from khai.integrations.sandbox.session import OpenShellSandbox, OpenShellSandboxSettings
from khai.integrations.storage.local_datasets import DirectoryRef, directory
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig


def _provider(provider, root, owner, grant):
    if provider == "local":
        if not confine.supported():
            pytest.skip("the kernel cannot confine scripts")
        return LocalSandbox(LocalSandboxSettings(
            root=root, inputs=lambda user: (grant,) if user == owner else (),
        ))
    if os.environ.get("KHAI_TEST_OPENSHELL") != "1":
        pytest.skip("set KHAI_TEST_OPENSHELL=1 to create temporary sandboxes on the active gateway")
    sandbox = OpenShellSandbox(OpenShellSandboxSettings())
    sandbox.preflight()
    return sandbox


@pytest.mark.parametrize("provider", ["local", "openshell"])
def test_fix_project_without_changing_input_and_apply_saved_diff(provider, tmp_path):
    source = tmp_path / "input"
    (source / "src").mkdir(parents=True)
    module = source / "src" / "bounds.py"
    original = "# uncommitted local note\ndef inclusive(n):\n    return list(range(n))\n"
    check = "from src.bounds import inclusive\nassert inclusive(2) == [0, 1, 2]\n"
    module.write_text(original)
    (source / "check.py").write_text(check)
    (source / ".env").write_text("private fixture")
    (source / "notes.txt").write_text("initial\n")
    config = SQLiteStoreConfig(
        path=tmp_path / "agent.sqlite3", scope=AccessScope(user_id="user", workspace_id="ws"),
        gateway=AgentRef(name="intake", version="1"), busy_timeout_seconds=2,
    )
    key = SessionKey(scope=config.scope, session_id="session")

    async def scenario():
        store = await SQLiteAgentStore.open(config)
        await store.sessions.save(SessionState(key=key, gateway_agent=config.gateway), 0)
        tools = ToolContext(owner="user", session=key)
        with directory(source) as fd:
            grant = DirectoryRef.of(source, fd)
        sandbox = _provider(provider, tmp_path / "exec", tools.execution_owner, grant)
        try:
            if provider == "openshell":
                await sandbox.prepare_inputs(tools.execution_owner, (grant,), work_id="b" * 64)
            bindings = execution_bindings(sandbox, managed=True, provenance=store.provenance)
            assert {"copy_project", "apply_patch", "workspace_diff"}.isdisjoint(b.ref.name for b in bindings)
            dispatcher = ToolDispatcher(ToolRegistry(bindings))
            context = DispatchContext(
                allowed_tools=tuple(b.ref for b in bindings), tool_timeout_seconds=90, tool_context=tools,
            )

            async def call(name, *, rejected=False, **arguments):
                request = ToolCall(call_id="call", name=name, arguments=arguments)
                result = await dispatcher.invoke(request, context)
                if rejected:
                    assert not result.ok and result.failure.kind == ToolFailureKind.TOOL_ERROR, result
                    assert "changed" in result.failure.message and not result.failure.details
                else:
                    assert result.ok, result
                    return result.output

            base = await call("exec_bash", project={"input_index": 0})
            listed = await call("list_files", path="project")
            assert {row["path"] for row in listed["files"]} == {
                "project/src/bounds.py", "project/check.py", "project/notes.txt",
            }
            run = "cd project && test ! -e .env && python3 -B check.py"
            before = await call("exec_bash", script=run)
            assert before["exit_code"] == 1 and "AssertionError" in before["stderr"]
            hit, = (await call("search_files", path="project", query="range(n)"))["matches"]
            page = await call("read_file", path=hit["path"])
            assert page["sha256"] == hit["sha256"] == hashlib.sha256(original.encode()).hexdigest()
            assert page["lines"][2] == {"line": hit["line"], "text": hit["text"]}
            edit = f"""
import hashlib
from pathlib import Path

path = Path({hit["path"]!r})
data = path.read_bytes()
if hashlib.sha256(data).hexdigest() != {page["sha256"]!r} or data.count(b"range(n)") != 1:
    raise SystemExit("stale or ambiguous edit")
path.write_bytes(data.replace(b"range(n)", b"range(n + 1)", 1))
"""
            fixed = await call("exec_python", script=edit)
            assert fixed["exit_code"] == 0
            repeated = await call("exec_python", script=edit)
            assert repeated["exit_code"] == 1 and "stale or ambiguous edit" in repeated["stderr"]
            edited = await call("read_file", path=hit["path"])
            expected = original.replace("range(n)", "range(n + 1)")
            assert edited["sha256"] == hashlib.sha256(expected.encode()).hexdigest()
            after = await call("exec_bash", script=run + " && printf 'verified\\n' > notes.txt")
            assert after["exit_code"] == 0
            diff = await call(
                "exec_bash",
                project={"base_id": base["provenance_id"], "verify_argv": ["python3", "-B", "check.py"]},
            )
            assert diff["verification_exit_code"] == 0
            record = await store.provenance.get(key, diff["provenance_id"])
            if provider == "openshell":
                assert record.request["work_id"] == "b" * 64
                assert "review_expires_at" in diff
            assert record.result["workspace_sha256"] == diff["workspace_sha256"]
            assert record.result["verification_exit_code"] == 0 and "check.py" not in str(record)
            assert diff["base_sha256"] == base["base_sha256"] != diff["workspace_sha256"]
            assert diff["changed_files"] == 2
            assert module.read_text() == original and (source / "check.py").read_text() == check
            assert (source / "notes.txt").read_text() == "initial\n"
            fresh = shutil.copytree(source, tmp_path / "review")
            if provider == "local":
                await _race_export(sandbox, tools.execution_owner, call, store, key, base["provenance_id"])
            # Change a disposable input after the export. Never rebase silently.
            module.write_text("# external edit\n" + original)
            await call("exec_bash", project={"base_id": base["provenance_id"]}, rejected=True)
        finally:
            await sandbox.close()

        reopened = await SQLiteAgentStore.open(config)
        patch = await reopened.provenance.load_patch(key, diff["provenance_id"])
        assert hashlib.sha256(patch.encode()).hexdigest() == diff["patch_sha256"]
        assert diff["preview"] == patch
        assert "private fixture" not in patch and "check.py" not in patch
        subprocess.run(["git", "apply", "-"], input=patch.encode(), cwd=fresh, check=True, timeout=10)
        assert (fresh / "src" / "bounds.py").read_text() == expected
        assert (fresh / "notes.txt").read_text() == "verified\n"
        assert (fresh / "check.py").read_text() == check
        subprocess.run(["python3", "-B", "check.py"], cwd=fresh, check=True, timeout=10)

    asyncio.run(scenario())


async def _race_export(sandbox, owner, call, store, key, base_id):
    """A shell holds the lease while the project is inconsistent. A diff must see its final state."""
    running = asyncio.Event()

    def ready(name, data):
        if name == "stdout":
            running.set()

    script = """
set -eu
printf 'raise RuntimeError("unsafe scratch import")' > tempfile.py
printf 'partial' > project/notes.txt
printf 'ready'
sleep 0.25
printf '%012000d\\n' 1 > project/notes.txt
"""
    writer = asyncio.create_task(sandbox.run_process(owner, "bash", script, 10, ready, asyncio.Event()))
    try:
        await asyncio.wait_for(running.wait(), timeout=5)
        export = await call("exec_bash", project={"base_id": base_id})
    finally:
        outcome = await writer
    assert outcome["exit_code"] == 0 and export["preview_truncated"]
    full = await store.provenance.load_patch(key, export["provenance_id"])
    assert "partial" not in full and "+" + "0" * 11999 + "1\n" in full
    assert export["patch_bytes"] == len(full.encode()) > 8192
