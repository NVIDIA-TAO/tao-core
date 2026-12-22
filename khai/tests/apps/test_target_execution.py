# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run through factory role grants, Intake dispatch, approvals, storage and real script history."""

import asyncio
import hashlib
import json
from pathlib import Path

from apps_support import made_up_plans, make_config

from khai.apps.bootstrap import factory
from khai.apps.config.execution import ExecutionSettings
from khai.apps.config.llm import DeftModelSettings, LLMSettings
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.contracts.tools import ToolCall
from khai.harness.agents.cv_agent import CV_AGENT
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.agents.plan_supervisor import PLAN_SUPERVISOR
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.registry import ToolContext
from khai.integrations.sandbox import targets
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig

_IMAGE = "example.test/deploy@sha256:" + "f" * 64


def _worker_root(tmp_path: Path) -> Path:
    root = tmp_path / "workers"
    root.mkdir(mode=0o700)
    inventory = {
        "schema": "khai.targets.v1", "targets": {
            "host_cpu": {
                "image": _IMAGE, "host": "test@host", "device": None, "architecture": "x86_64",
            },
            "edge_gpu": {
                "image": _IMAGE, "host": "test@edge", "device": 0, "architecture": "aarch64",
            },
        },
    }
    for name in ("identity", "known_hosts", "targets.json"):
        path = root / name
        path.write_text(json.dumps(inventory) if name == "targets.json" else "fixture")
        path.chmod(0o600)
    return root


def _settings(tmp_path):
    execution = ExecutionSettings.from_environment({
        "KHAI_EXECUTION_MODE": "targets",
        "KHAI_EXECUTION_TARGET_ROOT": str(_worker_root(tmp_path)),
    })
    config = make_config(tmp_path)
    store = asyncio.run(SQLiteAgentStore.open(SQLiteStoreConfig(
        path=tmp_path / "agent.sqlite3", scope=config.scope, gateway=config.gateway_agent,
        busy_timeout_seconds=2,
    )))
    settings = factory._AgentSettings(
        gateway=config.gateway_agent, execution=execution,
        targets=targets.TargetExecution(execution.target_root), provenance=store.provenance,
        llm=LLMSettings(
            model_name="chat", base_url="https://chat.example/v1", max_context_tokens=8192,
            max_output_tokens=512, deft=DeftModelSettings(model="vision", base_url="https://deft.example/v1"),
        ),
        cv=KhaiCvToolSettings(work_dir=tmp_path), plans=made_up_plans(),
    )
    session = SessionKey(scope=config.scope, session_id="demo")
    asyncio.run(store.sessions.save(SessionState(key=session, gateway_agent=settings.gateway), 0))
    return settings, session


def test_worker_only_grants_are_scoped_to_intake(tmp_path, monkeypatch):
    settings, _ = _settings(tmp_path)
    roles = {}

    def record(cls):
        class Recording(cls):
            def __init__(self, definition, llm, builder):
                roles[definition.ref] = definition
                super().__init__(definition, llm, builder)

        return Recording

    monkeypatch.setattr(factory, "SubAgent", record(factory.SubAgent))
    monkeypatch.setattr(factory, "PlanSupervisor", record(factory.PlanSupervisor))
    intake = factory._build_agents(settings, RetrievalPorts()).intake
    worker_tools = {"exec_python", "exec_bash", "execution_environments"}
    retired = {
        "start_process", "stop_process", "list_processes", "read_process",
        "ask_approval", "inspect_reference", "compare_results",
    }
    grants = {ref.name for ref in intake.definition.allowed_tools}
    assert worker_tools <= grants and "run-code" in intake.definition.allowed_skills
    assert retired.isdisjoint(grants)
    assert all(name not in intake.definition.instructions for name in retired)
    assert "Pass process alone" in intake.definition.instructions
    assert "project.base_id" not in intake.definition.instructions
    assert not {"exec_command", "copy_project", "workspace_diff", "apply_patch"} & grants
    for role in (CV_AGENT, PLAN_SUPERVISOR, FEEDBACK_AGENT):
        assert (worker_tools | retired).isdisjoint(ref.name for ref in roles[role].allowed_tools)
        assert "run-code" not in roles[role].allowed_skills


def test_intake_approval_and_cross_target_handoff_use_one_real_store(tmp_path, monkeypatch):
    """Only replace SSH transport. Check that altered or unapproved code never reaches it."""
    settings, session = _settings(tmp_path)
    intake = factory._build_agents(settings, RetrievalPorts()).intake
    dispatcher = intake._builder.dispatcher
    launches = []
    payload = b"binary\x00reference"
    artifact = hashlib.sha256(payload).hexdigest()

    async def transfer(worker, message, inputs, staging, stop):
        response = {"exit_code": 0, "cleanup": "confirmed", "artifacts": []}
        if message["interpreter"] == "probe":
            return {**response, "stdout": json.dumps({
                "architecture": worker.architecture, "cuda": worker.device is not None,
            })}
        launches.append((worker.host, message["interpreter"]))
        if worker.host == "test@host":
            assert message["artifacts"] == ["reference.bin"]
            (staging / "reference.bin").write_bytes(payload)
            response["artifacts"] = [{"name": "reference.bin", "sha256": artifact, "size": len(payload)}]
        else:
            assert inputs["ref.bin"].read_bytes() == payload
            assert message["argv"] == ["verify", "/inputs/ref.bin", "$literal"]
            response["stdout"] = "match"
        return response

    monkeypatch.setattr(targets, "transfer", transfer)

    async def run():
        def new_turn():
            return DispatchContext(
                allowed_tools=intake.definition.allowed_tools, tool_timeout_seconds=5,
                tool_context=ToolContext(owner="gateway", session=session),
            )

        async def call(name, **args):
            return await dispatcher.invoke(ToolCall(call_id="call", name=name, arguments=args), turn)

        turn = new_turn()
        discovery = await call("execution_environments")
        owner = discovery.output["owner"]
        assert all(t["available"] and t["approval_required"] for t in discovery.output["targets"].values())
        source = {"target": "host_cpu", "script": "write_reference()", "artifacts": ["reference.bin"]}
        assert not (await call("ask_approval", interpreter="python", **source)).ok
        assert not (await call("exec_python", interpreter="python", **source)).ok
        request = await call("exec_python", **source)
        assert request.output["state"] == "pending" and not launches
        assert "provenance_id" not in request.output and "job_id" not in request.output
        approval_id = request.output["approval_id"]
        submit = {**source, "approval_id": approval_id}
        assert not (await call("exec_python", **submit)).ok
        assert not (await call("exec_bash", approval_id=approval_id)).ok
        assert not launches
        # Simulate the separate operator reviewing and deciding outside the agent's API.
        operator = settings.targets.store
        assert operator.inspect(approval_id)["manifest"]["script"] == source["script"]
        operator.decide(approval_id, True)
        turn = new_turn()
        assert not (await call("exec_bash", **submit)).ok
        assert not (await call("exec_python", **{**submit, "script": "changed()"})).ok
        assert not launches
        result = await call("exec_bash", approval_id=approval_id)
        assert result.output["artifacts"][0]["artifact_id"] == artifact
        assert not (await call("exec_bash", approval_id=approval_id)).ok
        assert not (await call("exec_python", **submit)).ok
        edge = {
            "target": "edge_gpu", "argv": ["verify", "/inputs/ref.bin", "$literal"],
            "inputs": {"ref.bin": artifact},
        }
        request = await call("exec_bash", **edge)
        assert request.output["state"] == "pending" and launches == [("test@host", "python")]
        edge_approval = request.output["approval_id"]
        operator.decide(edge_approval, True)
        turn = new_turn()
        # The retired tool and ambiguous payloads must leave a reviewed command untouched.
        assert not (await call("exec_command", approval_id=edge_approval)).ok
        assert not (await call("exec_bash", approval_id=edge_approval, script="echo x", **edge)).ok
        assert not (await call("exec_bash", approval_id=edge_approval, argv=["changed"])).ok
        assert operator.inspect(edge_approval)["state"] == "approved"
        result = await call("exec_bash", approval_id=edge_approval, **edge)
        assert result.output["stdout"] == "match"
        assert result.output["manifest_sha256"] == request.output["manifest_sha256"]
        assert launches == [("test@host", "python"), ("test@edge", "argv")]
        history = operator.history(owner)
        assert len(history) == 2 and history[0]["job_id"] == result.output["job_id"]
        record = await settings.provenance.get(session, result.output["provenance_id"])
        assert record.state == "succeeded"
        assert record.request["tool"] == "exec_bash" and record.request["interpreter"] == "argv"
        assert record.result["job_id"] == result.output["job_id"]
        assert record.request["runtime"]["inputs"] == (artifact,)
        assert "$literal" not in str(record.to_dict())

    asyncio.run(run())
