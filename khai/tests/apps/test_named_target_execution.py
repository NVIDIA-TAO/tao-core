# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise named GPU routes through Intake's dispatcher, approval ledger and provenance."""

import asyncio
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from khai.apps.bootstrap import factory
from khai.core.contracts.targets import GPU_WIRE_SCHEMA, WIRE_SCHEMA
from khai.core.contracts.tools import ToolCall
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.registry import ToolContext
from khai.integrations.sandbox import targets
from test_target_execution import _settings

_DEPLOY = "example.test/deploy@sha256:" + "a" * 64
_TORCH = "example.test/torch@sha256:" + "b" * 64
_JETSON = "example.test/jetson@sha256:" + "c" * 64
_INVENTORY = {
    "schema": "khai.targets.v2",
    "workers": {
        "server": {
            "host": "runner@server", "architecture": "x86_64",
            "environments": {"deploy": _DEPLOY, "torch": _TORCH},
        },
        "jetson": {
            "host": "runner@jetson", "architecture": "aarch64", "environments": {"deploy": _JETSON},
        },
    },
    "targets": {
        "a100-0": {
            "worker": "server", "resource": "gpu", "device": 0, "gpu_type": "A100",
            "environments": ["deploy", "torch"],
        },
        "h100-1": {
            "worker": "server", "resource": "gpu", "device": 1, "gpu_type": "H100",
            "environments": ["deploy", "torch"],
        },
        "thor": {
            "worker": "jetson", "resource": "gpu", "device": 0, "gpu_type": "Thor",
            "environments": ["deploy"],
        },
    },
}


def test_unregistered_targets_without_cv_exclude_managed_dataset_guidance(tmp_path):
    settings, _ = _settings(tmp_path)
    root = settings.execution.target_root
    (root / "targets.json").write_text(json.dumps(_INVENTORY))
    settings = replace(settings, cv=None, targets=targets.TargetExecution(root))
    intake = factory._build_agents(settings, RetrievalPorts()).intake
    assert "data-gear" not in intake.definition.allowed_skills
    assert "run_skill_workflow" not in {tool.name for tool in intake.definition.allowed_tools}


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    settings, session = _settings(tmp_path)
    root = settings.execution.target_root
    (root / "targets.json").write_text(json.dumps(_INVENTORY))
    settings = replace(settings, targets=targets.TargetExecution(root))
    intake = factory._build_agents(settings, RetrievalPorts()).intake
    assert "model-gear" in intake.definition.instructions
    assert "model-gear" in intake.definition.allowed_skills
    assert "model-catalog" in intake.definition.allowed_skills
    # Managed CV needs the DEFT guides even when this backend cannot submit a split.
    assert intake.definition.allowed_skills.count("data-gear") == 1
    assert "run_skill_workflow" not in {tool.name for tool in intake.definition.allowed_tools}
    assert "run-code" in intake.definition.allowed_skills
    gpus = {
        ("runner@server", 0): {"gpu": "NVIDIA A100", "compute_capability": "8.0", "gpu_uuid": "a" * 32},
        ("runner@server", 1): {"gpu": "NVIDIA H100", "compute_capability": "9.0", "gpu_uuid": "b" * 32},
        ("runner@jetson", 0): {"gpu": "NVIDIA Thor", "compute_capability": "11.0", "gpu_uuid": "c" * 32},
    }
    launches = []

    async def transfer(worker, message, inputs, staging, stop):
        response = {"exit_code": 0, "cleanup": "confirmed", "artifacts": []}
        if message["interpreter"] == "probe":
            assert message["schema"] == WIRE_SCHEMA
            response["stdout"] = json.dumps({
                "architecture": worker.architecture, "cuda": True, **gpus[worker.host, message["device"]],
            })
        else:
            launches.append((worker.host, message))
        return response

    monkeypatch.setattr(targets, "transfer", transfer)

    def new_turn():
        context = DispatchContext(
            allowed_tools=intake.definition.allowed_tools, tool_timeout_seconds=5,
            tool_context=ToolContext(owner="gateway", session=session),
        )

        async def call(name, **args):
            tool = ToolCall(call_id="call", name=name, arguments=args)
            return await intake._builder.dispatcher.invoke(tool, context)

        return call

    return SimpleNamespace(
        new_turn=new_turn, operator=settings.targets.store, launches=launches,
        gpus=gpus, provenance=settings.provenance, session=session,
    )


def test_intake_selects_gpu_and_profile_across_turns(cluster):
    async def run():
        call = cluster.new_turn()
        discovery = await call("execution_environments")
        devices = discovery.output["targets"]
        assert devices.keys() == _INVENTORY["targets"].keys()
        assert all(info["readiness"] == "unknown" and info["resource"] == "gpu" for info in devices.values())
        assert devices["thor"]["architecture"] == "aarch64"
        assert "runner@" not in str(discovery.output)
        assert devices["a100-0"]["image"] == _DEPLOY
        selection = {"target": "a100-0", "environment": "torch"}
        selected = await call("execution_environments", **selection, refresh=True)
        assert list(selected.output["targets"]) == ["a100-0"]
        assert selected.output["targets"]["a100-0"]["available"]
        assert selected.output["targets"]["a100-0"]["image"] == _TORCH
        cached = (await call("execution_environments", **selection)).output["targets"]["a100-0"]
        assert cached["cached"] and cached["runtime"]["gpu"] == "NVIDIA A100"
        default = (await call("execution_environments")).output["targets"]["a100-0"]
        assert default["readiness"] == "unknown" and default["image"] == _DEPLOY
        assert not (await call("execution_environments", target="host_gpu")).ok
        assert not (await call("execution_environments", target="thor", environment="torch")).ok

        job = {**selection, "script": "import torch; torch.cuda.synchronize()"}
        request = await call("exec_python", **job)
        assert request.output["state"] == "pending" and not cluster.launches
        approval = request.output["approval_id"]
        manifest = cluster.operator.inspect(approval)["manifest"]
        assert manifest["schema"] == "khai.target-manifest.v2"
        assert manifest["image"] == _TORCH and manifest["expected_gpu"] == cluster.gpus["runner@server", 0]
        assert not (await call("exec_bash", approval_id=approval)).ok
        cluster.operator.decide(approval, True)
        call = cluster.new_turn()
        for change in ({"target": "h100-1"}, {"environment": "deploy"}):
            assert not (await call("exec_python", approval_id=approval, **{**job, **change})).ok
        assert not cluster.launches
        result = await call("exec_bash", approval_id=approval)
        assert result.output["manifest_sha256"] == request.output["manifest_sha256"]
        record = await cluster.provenance.get(cluster.session, result.output["provenance_id"])
        assert record.state == "succeeded"
        assert record.request["tool"] == "exec_bash" and record.request["interpreter"] == "python"
        assert record.request["environment"] == "a100-0" and record.request["runtime"]["profile"] == "torch"
        assert not (await call("exec_bash", approval_id=approval)).ok

        for interpreter, args in (
            ("argv", {"target": "h100-1", "argv": ["benchmark", "--fp16"]}),
            ("bash", {"target": "thor", "environment": "deploy", "script": "benchmark"}),
        ):
            request = await call("exec_bash", **args)
            approval = request.output["approval_id"]
            assert cluster.operator.inspect(approval)["manifest"]["interpreter"] == interpreter
            cluster.operator.decide(approval, True)
            call = cluster.new_turn()
            result = await call("exec_bash", approval_id=approval, **args)
            assert result.output["exit_code"] == 0
            assert result.output["target"] == args["target"] and result.output["environment"] == "deploy"

        assert [
            (host, msg["device"], msg["image"], msg["interpreter"]) for host, msg in cluster.launches
        ] == [
            ("runner@server", 0, _TORCH, "python"),
            ("runner@server", 1, _DEPLOY, "argv"),
            ("runner@jetson", 0, _JETSON, "bash"),
        ]
        for host, message in cluster.launches:
            assert message["schema"] == GPU_WIRE_SCHEMA
            assert message["expected_gpu"] == cluster.gpus[host, message["device"]]
        assert len(cluster.operator.history(discovery.output["owner"])) == 3

    asyncio.run(run())


def test_denied_target_request_cannot_start_a_job_across_turns(cluster):
    async def run():
        job = {"target": "h100-1", "argv": ["benchmark", "--fp16"]}
        submit = cluster.new_turn()
        request = await submit("exec_bash", **job)
        approval = request.output["approval_id"]
        assert request.output["state"] == "pending" and not cluster.launches
        cluster.operator.decide(approval, False)
        call = cluster.new_turn()
        assert not (await call("exec_bash", approval_id=approval)).ok
        assert not (await call("exec_bash", approval_id=approval, **job)).ok
        assert not (await call("exec_bash", request_id="denied", approval_id=approval)).ok
        assert cluster.operator.inspect(approval)["state"] == "rejected"
        assert not cluster.launches

    asyncio.run(run())


def test_intake_rejects_replacement_gpu_of_same_model_after_approval(cluster):
    async def run():
        call = cluster.new_turn()
        request = await call("exec_bash", target="h100-1", argv=["benchmark"])
        approval = request.output["approval_id"]
        cluster.operator.decide(approval, True)
        cluster.gpus["runner@server", 1]["gpu_uuid"] = "d" * 32
        call = cluster.new_turn()
        result = await call("exec_bash", approval_id=approval)
        assert result.output["error"] == "gpu_identity_mismatch"
        record = await cluster.provenance.get(cluster.session, result.output["provenance_id"])
        assert record.state == "failed" and record.result["error"] == "gpu_identity_mismatch"
        assert not (await call("exec_bash", approval_id=approval)).ok
        assert not cluster.launches

    asyncio.run(run())


def test_intake_can_compare_two_devices_with_the_same_input_in_one_turn(cluster, monkeypatch, tmp_path):
    """Only SSH is simulated. Approvals, reservations, artifact reads and process handles are real."""
    transfer = targets.transfer
    active, both_started, release = set(), asyncio.Event(), asyncio.Event()

    async def benchmark(worker, message, inputs, staging, stop):
        result = await transfer(worker, message, inputs, staging, stop)
        if message["interpreter"] != "probe":
            assert inputs["reference.bin"].read_bytes() == b"control"
            active.add(worker.host)
            if len(active) == 2:
                both_started.set()
            await release.wait()
            payload = message["expected_gpu"]["gpu"].encode()
            (staging / "device.txt").write_bytes(payload)
            result["artifacts"] = [{
                "name": "device.txt", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            }]
        return result

    monkeypatch.setattr(targets, "transfer", benchmark)

    async def run():
        plan = cluster.new_turn()
        owner = (await plan("execution_environments")).output["owner"]
        source = tmp_path / "reference.bin"
        source.write_bytes(b"control")
        artifact = cluster.operator.publish(owner, {"reference.bin": source})[0]["artifact_id"]
        jobs = {}
        for target in ("h100-1", "thor"):
            request = await plan(
                "exec_bash", target=target, environment="deploy",
                argv=["compare", "/inputs/reference.bin"], inputs={"reference.bin": artifact},
                artifacts=["device.txt"],
            )
            approval = request.output["approval_id"]
            cluster.operator.decide(approval, True)
            jobs[target] = approval

        call = cluster.new_turn()
        handles = {}
        try:
            for target, approval in jobs.items():
                result = await call("exec_bash", request_id=target, approval_id=approval, yield_ms=0)
                assert result.ok and result.output["target"] == target
                handles[target] = result.output["handle"]
            await asyncio.wait_for(both_started.wait(), 3)
            # A repeated start recovers the handle even after the one-use approval is consumed.
            repeat = await call("exec_bash", request_id="thor", approval_id=jobs["thor"], yield_ms=0)
            assert repeat.output["handle"] == handles["thor"]
            assert not (await call("exec_bash", request_id="thor", approval_id=jobs["h100-1"])).ok
            assert len(cluster.launches) == 2
            listed = (await call("exec_bash", process={})).output["processes"]
            assert {entry["target"]: entry["handle"] for entry in listed} == handles
        finally:
            release.set()

        receipts = {}
        for target, handle in handles.items():
            result = await call("exec_bash", process={"handle": handle, "wait_for_exit": True, "wait_ms": 3000})
            assert result.output["state"] == "succeeded" and result.output["cleanup"] == "confirmed"
            assert result.output["target"] == target and result.output["environment"] == "deploy"
            record = await cluster.provenance.get(cluster.session, handle)
            assert record.request["tool"] == "exec_bash" and record.request["interpreter"] == "argv"
            output = result.output["artifacts"][0]["artifact_id"]
            receipts[target] = cluster.operator.resolve(owner, output).read_bytes()
        assert receipts == {"h100-1": b"NVIDIA H100", "thor": b"NVIDIA Thor"}
        assert len(cluster.operator.history(owner)) == 2

    asyncio.run(run())
