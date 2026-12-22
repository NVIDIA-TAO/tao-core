# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A partner workflow uses Intake's registered target approvals and artifacts across turns."""

import asyncio
import hashlib
import json
import ssl
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from test_execution import configured, scripted_chat
from test_unified_gateway import _env, _inventory

from khai.apps.bootstrap import factory
from khai.apps.gateway.service import SessionService
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.harness.tools.registry import execution_owner
from khai.integrations.compute import connections, target_jobs


def test_intake_runs_partner_steps_only_after_separate_operator_reviews(tmp_path, monkeypatch):
    partners = Path(__file__).resolve().parents[2] / "examples/partner-skills"
    (tmp_path / "site.json").write_text(json.dumps({"skills": {"extra": [str(partners)]}}))
    inventory = _inventory(tmp_path)
    config = configured(
        tmp_path, **_env(tmp_path), KHAI_EXECUTION_MAX_TOOL_CALLS="10",
        KHAI_LLM_MAX_CONTEXT_TOKENS="131072", KHAI_CONTEXT_COMPACTION="false",
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.verify_mode = ssl.CERT_REQUIRED
    monkeypatch.setattr(connections, "listener_tls", Mock(return_value=server))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    monkeypatch.setattr(factory, "_build_worker_listener", Mock(side_effect=AssertionError))
    worker = inventory["workers"]["edge"]
    launches = []
    source = tmp_path / "source.txt"
    source.write_bytes(b" one  two  \n\n")
    cleaned, summary = b"one two\n", b'{"records": 1}'

    async def target(channel, registration, journals, message, files, staging, stop):
        # Simulate just the registered transfer. No partner program runs on the host.
        assert registration.worker_id == "edge" and message["device"] is None
        assert message["image"] == worker["environments"]["tools"]
        result = {"cleanup": "confirmed", "exit_code": 0, "stderr": ""}
        if message["interpreter"] == "probe":
            probe = {"architecture": "x86_64", "cuda": False}
            return {**result, "artifacts": [], "stdout": json.dumps(probe)}
        assert message["interpreter"] == "python" and message["timeout_seconds"] == 30
        name, = message["artifacts"]
        launches.append(message["job_id"])
        if name == "cleaned.txt":
            assert files["source.txt"].read_bytes() == source.read_bytes()
            payload = cleaned
        else:
            assert name == "summary.json" and files["cleaned.txt"].read_bytes() == cleaned
            payload = summary
        (staging / name).write_bytes(payload)
        artifact = {"name": name, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        stdout = summary.decode() if name == "summary.json" else ""
        return {**result, "artifacts": [artifact], "stdout": stdout}

    monkeypatch.setattr(target_jobs, "registered_transfer", target)

    async def run():
        steps = []
        requests = scripted_chat(monkeypatch, steps, answer=json.dumps)
        app = await factory.ApplicationFactory(config).open()
        try:
            assert app.cv_compute is None and app.config.cv is None
            registration = WorkerRegistration(
                scope=config.scope, worker_id="edge", instance_id="instance-edge",
                runtime=worker["runtime"], target_id=worker["target_id"], gpus=(),
            )
            monkeypatch.setattr(app.worker_listener, "workers", lambda: (registration,))
            monkeypatch.setattr(app.worker_listener, "is_connected", lambda name: name == "edge")
            sessions = SessionService(app.sessions, inputs=app.host_inputs(tmp_path))
            session = (await sessions.create())["session_id"]
            owner = execution_owner((await app.sessions.restore(session)).key)
            ledger = app.targets.store
            source_id = ledger.publish(owner, {"source.txt": source})[0]["artifact_id"]
            workflow = "run_skill_workflow"
            request = {"request_id": "normalize-1"}
            partner = {"name": "normalize-data"}

            async def turn(prompt, *actions):
                requests.clear()
                steps[:] = actions
                chat = await app.chat.start_turn(session, prompt)
                events = [event async for event in chat.events()]
                await chat.result()
                message, = [event.data["content"] for event in events if event.name == "message"]
                return json.loads(message)

            first = await turn(
                "Normalize the supplied text and count the records.",
                ("skill_load", {"name": "run-code"}), ("execution_environments", {}),
                ("skill_load", partner), ("skill_load", {**partner, "file": "execution.yml"}),
                ("skill_load", {**partner, "file": "normalize/SKILL.md"}),
                (workflow, {**request, "workflow": "normalize-data", "target": "compile",
                            "environment": "tools", "inputs": {"source": source_id}}),
            )
            names = [tool["function"]["name"] for tool in requests[0]["tools"]]
            assert names.count(workflow) == names.count("skill_load") == 1
            assert {"exec_bash", "exec_python"} <= set(names)
            assert "cv_agent" not in names
            assert not {"exec_command", "ask_approval"}.intersection(names)
            assert "- `normalize-data`:" in requests[0]["messages"][0]["content"]
            assert first["state"] == "awaiting_approval" and first["step"] == "clean" and not launches

            def approve(pending, expected_input):
                approval = pending["approval_id"]
                entry = ledger.inspect(approval)
                assert entry["owner"] == owner and entry["state"] == "pending"
                manifest = entry["manifest"]
                assert manifest["worker_id"] == "edge" and manifest["environment"] == "tools"
                assert manifest["inputs"][0]["sha256"] == expected_input
                ledger.decide(approval, True)
                return workflow, {**request, "approval_id": approval}

            def check_unapproved(result):
                assert result["failure"]["kind"] == "tool_error"
                return workflow, request

            pending = await turn(
                "Can the pending job run yet?",
                (workflow, {**request, "approval_id": first["approval_id"]}), check_unapproved,
            )
            assert pending == first and not launches
            first_launch = approve(first, source_id)
            second = await turn(
                "Continue after the operator's review.", ("skill_load", partner),
                ("skill_load", {**partner, "file": "summarize/SKILL.md"}), first_launch,
            )
            assert second["state"] == "awaiting_approval" and second["step"] == "count"
            assert second["completed"] == ["clean"] and launches == [second["last_result"]["job_id"]]
            assert ledger.inspect(first["approval_id"])["state"] == "consumed"
            cleaned_id = second["last_result"]["outputs"]["cleaned"]
            assert ledger.resolve(owner, cleaned_id).read_bytes() == cleaned

            def check_duplicate(result):
                assert result["failure"]["kind"] == "invalid_arguments"
                return workflow, request

            status = await turn(
                "Check that the old approval cannot advance the count.", first_launch, check_duplicate,
            )
            assert status["approval_id"] == second["approval_id"] and len(launches) == 1
            final = await turn("Run the reviewed count.", approve(second, cleaned_id))
            assert final["state"] == "succeeded" and final["completed"] == ["clean", "count"]
            assert ledger.inspect(second["approval_id"])["state"] == "consumed"
            assert ledger.resolve(owner, final["last_result"]["outputs"]["summary"]).read_bytes() == summary
            assert final["untrusted_stdout"] == summary.decode()
            saved = await turn("Check the final workflow status.", (workflow, request))
            assert saved["last_result"] == final["last_result"] and "untrusted_stdout" not in saved
            records = (await sessions.provenance(session))["records"]
            assert len(records) == len(launches) == 2 and launches[-1] == final["last_result"]["job_id"]
            assert all(r["state"] == "succeeded" for r in records)
            assert all(r["request"]["environment"] == "compile" for r in records)
        finally:
            await app.chat.close()
            await app.close_resources()

    asyncio.run(run())
