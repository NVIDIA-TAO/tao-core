# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two approved YAML steps over the shared CPU worker's loopback WebSocket."""

import asyncio
import hashlib
import os
import sys

import pytest
import yaml

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.jobs import JobState
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.contracts.tools import ToolCall
from khai.core.validation import digest
from khai.harness.skill_workflows import compile_workflows
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import execution_bindings
from khai.harness.tools.skill_workflows import workflow_binding
from khai.integrations.compute.journal import JobJournal
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig

pytest.importorskip("openshell")
from khai.tests.integrations.integration import test_openshell_qualification as shared  # noqa: E402


def _bundle(root):
    master = root / "round-trip"
    operation = master / "reverse"
    operation.mkdir(parents=True)
    for path in (master, operation):
        (path / "SKILL.md").write_text(
            f"---\nname: {path.name}\ndescription: Test the approved CPU transform.\n---\n\n"
            "Reverse the bytes of the supplied artifact.\n", encoding="utf-8",
        )
    (operation / "command.yml").write_text(yaml.safe_dump({
        "apiVersion": "khai.skill/v1", "name": "reverse", "timeout_seconds": 30,
        "task": {"type": "openshell", "interpreter": "python", "script": shared._TRANSFORM},
        "inputs": {"source": "input.bin"}, "outputs": {"result": "output.bin"},
    }), encoding="utf-8")
    (master / "execution.yml").write_text(yaml.safe_dump({
        "apiVersion": "khai.workflow/v1", "kind": "Workflow", "metadata": {"name": "round-trip"},
        "inputs": ["original"], "steps": [
            {"id": "first", "uses": "round-trip/reverse", "inputs": {"source": "${inputs.original}"}},
            {
                "id": "second", "uses": "round-trip/reverse",
                "inputs": {"source": "${steps.first.outputs.result}"},
            },
        ],
    }), encoding="utf-8")
    return load_skills(root)


async def _workflow(root, targets, scripts, target_image):
    gateway = AgentRef(name="intake", version="1")
    session = SessionKey(scope=shared._SCOPE, session_id="round-trip")
    database = SQLiteStoreConfig(
        path=root / "agent.sqlite", scope=session.scope, gateway=gateway, busy_timeout_seconds=2,
    )
    store = await SQLiteAgentStore.open(database)
    await store.sessions.save(SessionState(key=session, gateway_agent=gateway), 0)
    bundle = _bundle(root / "skills")
    bindings = execution_bindings(
        scripts, targets=targets, provenance=store.provenance, managed=True, unified=True,
    )
    workflow = workflow_binding(compile_workflows(bundle), targets, store.provenance, bindings)
    loader = bundle.binding()
    dispatcher = ToolDispatcher(ToolRegistry((loader, workflow, *bindings)))
    context = ToolContext(owner="tester", session=session, allowed_skills=("round-trip",))
    dispatch = DispatchContext(
        allowed_tools=(loader.ref, workflow.ref), tool_timeout_seconds=300, tool_context=context,
    )

    async def invoke(tool, call_id, **arguments):
        call = ToolCall(call_id=call_id, name=tool.ref.name, arguments=arguments)
        result = await dispatcher.invoke(call, dispatch)
        assert result.ok, result.failure
        return result.output

    ledger, owner = targets.store, context.execution_owner
    original = bytes(range(256)) * 1024
    source = root / "input.bin"
    source.write_bytes(original)
    item, = await asyncio.to_thread(ledger.publish, owner, {"input.bin": source})
    input_id = hashlib.sha256(original).hexdigest()
    assert item["artifact_id"] == input_id
    await invoke(loader, "load", name="round-trip")
    state = await invoke(
        workflow, "start", workflow="round-trip", request_id="test", target="acceptance",
        environment="tools", inputs={"original": input_id},
    )
    jobs = set()
    for step, expected in (("first", original[::-1]), ("second", original)):
        assert state["state"] == "awaiting_approval" and state["step"] == step, state
        approval = state["approval_id"]
        # Approve only the fixed fixture in this test's disposable operator ledger.
        review = await asyncio.to_thread(ledger.inspect, approval)
        manifest = review["manifest"]
        assert review["owner"] == owner and review["state"] == "pending"
        assert manifest["target"] == "acceptance" and manifest["worker_id"] == shared._WORKER
        assert manifest["trust_sha256"] == targets.inventory_sha256
        assert digest(manifest) == state["manifest_sha256"]
        assert manifest["environment"] == "tools" and manifest["image"] == target_image
        assert manifest["interpreter"] == "python" and manifest["script"] == shared._TRANSFORM
        assert manifest["device"] is None and manifest["timeout_seconds"] == 30
        assert manifest["inputs"] == [{"name": "input.bin", "size": len(original), "sha256": input_id}]
        assert manifest["artifacts"] == ["output.bin"]
        await asyncio.to_thread(ledger.decide, approval, True)
        state = await invoke(workflow, step, request_id="test", approval_id=approval)
        assert state["untrusted_stdout"].strip() == "target-ok", state
        assert (await asyncio.to_thread(ledger.inspect, approval))["state"] == "consumed"
        receipt = state["last_result"]
        assert receipt["step"] == step and receipt["approval_id"] == approval
        jobs.add("target-job-" + receipt["job_id"])
        record = await store.provenance.get(session, receipt["provenance_id"])
        assert record.state == "succeeded" and record.result["cleanup"] == "confirmed"
        input_id = hashlib.sha256(expected).hexdigest()
        assert receipt["outputs"] == {"result": input_id}
        path = await asyncio.to_thread(ledger.resolve, owner, input_id)
        assert path.read_bytes() == expected

    reopened = await SQLiteAgentStore.open(database)
    saved = await reopened.provenance.get_workflow(session, "test")
    assert state["state"] == saved["state"] == "succeeded"
    assert [item["step"] for item in saved["completed"]] == ["first", "second"]
    assert len(jobs) == 2
    return jobs


async def _exercise(root, image, target_image, module):
    host, targets, scripts = await asyncio.to_thread(shared._gateway, root, image, target_image, {})
    await host.start()
    try:
        config = shared._configure(root, host.bound_port, image, target_image, {})
        async with shared._service(host, config, module):
            jobs = await _workflow(root, targets, scripts, target_image)
        receipts = JobJournal(root / "worker/state/jobs.sqlite").entries()
        assert all(row.snapshot.state == JobState.SUCCEEDED for row in receipts)
        ids = {row.handle.key.execution.job_id for row in receipts}
        assert {key for key in ids if key.startswith("target-job-")} == jobs
        assert not list((root / "worker/state/openshell").glob("target-*"))
    finally:
        try:
            await scripts.close()
        finally:
            await host.close()


def test_simulated_workflow_on_registered_cpu(tmp_path):
    """Keep the worker process, WebSocket, SQLite, approvals and artifact transport real."""
    if not confine.supported() or os.geteuid() == 0 or sys.version_info < (3, 11):
        pytest.skip("worker requires a non-root Linux account with Landlock and Python 3.11+")
    scenario = _exercise(
        tmp_path, "example/script@sha256:" + "1" * 64, "example/tool@sha256:" + "2" * 64, shared._SIMULATION,
    )
    asyncio.run(asyncio.wait_for(scenario, 90))


def test_live_workflow_on_registered_cpu(tmp_path):
    if os.getenv("KHAI_TEST_OPENSHELL_SHARED") != "1":
        pytest.skip("requires explicit opt-in on a dedicated idle OpenShell service")
    scenario = _exercise(
        tmp_path, os.environ["KHAI_TEST_OPENSHELL_CPU_IMAGE"],
        os.environ["KHAI_TEST_OPENSHELL_TARGET_CPU_IMAGE"], shared._BOOTSTRAP,
    )
    asyncio.run(asyncio.wait_for(scenario, 600))
