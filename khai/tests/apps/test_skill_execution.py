# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The YAML engine uses the real Intake dispatcher, operator ledger, storage and job history."""

import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_openshell_targets import _env, site, tls  # noqa: F401
from test_target_execution import _settings
from test_unified_gateway import _env as unified_env

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.agent_execution import intake_execution
from khai.apps.bootstrap.attachments import request_attachment
from khai.apps.config.execution import ExecutionSettings
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ProviderError, ValidationError
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import DispatchContext
from khai.harness.tools.registry import ToolContext, execution_owner
from khai.harness.tools.skill_workflows import RUN_SKILL_WORKFLOW
from khai.integrations.compute import target_jobs

_PARTNERS = Path(__file__).resolve().parents[2] / "examples" / "partner-skills"
_STEPS = ("inspect", "baseline", "compile", "verify", "benchmark", "select-best")


@pytest.fixture
def flow(tmp_path, site, monkeypatch):  # noqa: F811
    settings, session = _settings(tmp_path)
    settings = replace(
        settings, cv=None, execution=site.config.execution, targets=site.execution, skill_roots=(_PARTNERS,),
    )
    ledger = site.execution.store
    owner = execution_owner(session)
    inputs = {}
    for name in ("driver", "model", "examples"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        inputs[name] = ledger.publish(owner, {name: path})[0]["artifact_id"]
    start = {
        "workflow": "model-gear", "target": "infer", "environment": "torch", "inputs": inputs,
    }
    case = SimpleNamespace(
        session=session, site=site, store=settings.provenance, owner=owner, ledger=ledger,
        start=start, jobs=[], fail=None, driver=None, entered=asyncio.Event(), release=asyncio.Event(),
    )
    dispatch = target_jobs.registered_transfer

    async def worker(channel, registration, journals, message, files, staging, stop):
        response = await dispatch(channel, registration, journals, message, files, staging, stop)
        if message["interpreter"] == "probe":
            return response
        case.jobs.append(message)
        if case.fail == "block":
            case.entered.set()
            await case.release.wait()
        if case.fail == "transport":
            raise ProviderError("target_execution_unknown", "Unconfirmed")
        if case.fail == "exit":
            return {**response, "exit_code": 9}
        if case.fail == "missing":
            return response
        if case.fail == "cleanup":
            return {**response, "cleanup": "uncertain"}
        stdout = "sensitive preview"
        if case.driver:
            # Run the checked-in driver on the real staged folder. Only the transport is simulated.
            assert message["script"].endswith(case.driver.read_text())
            result = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-I", "-B", "-", "--input", files["dataset.tar"], "--output", staging],
                input=message["script"], capture_output=True, text=True, timeout=5, check=True,
            )
            stdout = result.stdout
        for name in message["artifacts"]:
            if not case.driver:
                (staging / name).write_bytes(name.encode())
            payload = (staging / name).read_bytes()
            response["artifacts"].append({
                "name": name, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            })
        return {**response, "stdout": stdout}

    monkeypatch.setattr(target_jobs, "registered_transfer", worker)

    def turn(current=settings):
        intake = factory._build_agents(current, RetrievalPorts()).intake
        definition = intake.definition
        context = ToolContext(owner="gateway", session=session, allowed_skills=definition.allowed_skills)
        masters = {"run-code", "model-gear", "data-gear", "model-catalog", "normalize-data"}
        if current.cv:
            masters.add("hpo-gear")
        assert set(definition.allowed_skills) == masters
        assert len(definition.allowed_skills) == len(masters)
        assert RUN_SKILL_WORKFLOW in {ref.name for ref in definition.allowed_tools}

        async def call(tool_name=RUN_SKILL_WORKFLOW, **args):
            if tool_name == RUN_SKILL_WORKFLOW:
                args.setdefault("request_id", "run")
            tool = ToolCall(call_id="test", name=tool_name, arguments=args)
            return await intake._builder.dispatcher.invoke(tool, DispatchContext(
                allowed_tools=definition.allowed_tools, tool_timeout_seconds=10, tool_context=context,
            ))

        async def load(name="model-gear"):
            result = await call("skill_load", name=name)
            assert result.ok

        case.call, case.load, case.context = call, load, context

    case.settings = settings
    case.turn = turn
    turn()
    return case


@pytest.mark.parametrize("mode", ["private", "cv", "granted"])
def test_data_split_binds_a_consented_dataset_to_one_reviewed_cpu_job(flow, tmp_path, mode):
    """Exercise the CLI grant, operator review and persistent experiment paths across turns."""
    work = tmp_path / "gateway"
    work.mkdir(mode=0o700)
    settings = flow.settings
    custom = mode != "private"
    if custom:
        (work / "data").mkdir()
        stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
        (work / "site.json").write_text(json.dumps({"stores": stores}))
        settings = replace(settings, cv=KhaiCvToolSettings(work_dir=work))
        if mode == "granted":
            (work / "script-inputs.json").write_text(json.dumps({
                "schema": "khai.cv.script-inputs.v1",
                "sessions": {flow.session.session_id: {"publish": ["run"]}},
            }))
        flow.turn(settings)
    source = tmp_path / "photos"
    source.mkdir()
    for i in range(10):
        (source / f"photo-{i}.ppm").write_bytes(b"P6\n1 1\n255\n" + i.to_bytes(3, "big"))
    attachments = factory.HostSessionInputs(
        sandbox=None, work=work, protected=(flow.site.root,), target_store=flow.ledger,
    )

    async def run():
        with request_attachment(work, flow.session.session_id, source, "artifact") as (token, _):
            dataset = await attachments.attach(flow.session, token)
        request = {
            "workflow": "data-gear", "target": "compile", "environment": "tools",
            "inputs": {"dataset": dataset["artifact_id"]},
        }
        assert not (await flow.call(**request)).ok
        await flow.load("data-gear")
        for invalid in ({"ratios": [2, 0, 1]}, {"seed": -1}, {"group_by": "../"}, {"destination": "/tmp"}):
            assert not (await flow.call(**request, options=invalid)).ok
        if custom:
            request["options"] = {"ratios": [6, 2, 2], "seed": 7}
        if mode == "granted":
            assert not (await flow.call(**request, request_id="unauthorized")).ok
        for resource in ("split/SKILL.md", "execution.yml"):
            assert (await flow.call("skill_load", name="data-gear", file=resource)).ok
        assert not (await flow.call(**{**request, "inputs": {"dataset": str(source)}})).ok
        assert not (await flow.call(**request, script="print(42)")).ok
        pending = await flow.call(**request)
        assert pending.ok, pending.failure
        assert pending.output["state"] == "awaiting_approval" and pending.output["step"] == "split"
        approval = pending.output["approval_id"]
        manifest = flow.ledger.inspect(approval)["manifest"]
        assert manifest["worker_id"] == "build" and manifest["device"] is None
        assert manifest["interpreter"] == "python"
        flow.driver = Path(__file__).resolve().parents[2] / "skills/data-gear/split/split.py"
        assert manifest["script"].endswith(flow.driver.read_text())
        assert "Approval includes creating" in manifest["script"]
        assert str(work) not in manifest["script"] and str(source) not in manifest["script"]
        assert not (await flow.call(**{**request, "options": {"seed": 9}})).ok
        assert manifest["inputs"] == [
            {"name": "dataset.tar", "sha256": dataset["artifact_id"], "size": dataset["size"]},
        ]
        assert manifest["artifacts"] == ["split.json"]
        store = work / "data" if custom else Path(flow.ledger.dataset_root(flow.owner).path)
        assert not list(store.iterdir())
        assert not (await flow.call(approval_id=approval)).ok and not flow.jobs
        flow.ledger.decide(approval, True)
        flow.context.allowed_skills = ("run-code", "model-gear")
        assert not (await flow.call(approval_id=approval)).ok and not flow.jobs
        flow.turn(settings)
        done = await flow.call(approval_id=approval)
        assert done.ok, done.failure
        assert done.output["state"] == "succeeded" and done.output["completed"] == ("split",)
        published = done.output["last_result"]["outputs"]
        assert set(published) == {"report"}
        report = json.loads(flow.ledger.resolve(flow.owner, published["report"]).read_bytes())
        assert report["dataset_sha256"] == dataset["artifact_id"]
        expected = {"train": 6, "val": 2, "test": 2} if custom else {"train": 8, "val": 1, "test": 1}
        assert report["seed"] == (7 if custom else 42)
        assert report["counts"] == done.output["counts"] == expected
        assert done.output["managed_cv"] is custom
        root = Path(done.output["data_root"])
        assert root.parent == store
        if mode == "granted":
            assert root.name == "run"
        else:
            assert root.name.startswith("split-run-")
        assert {path.name for path in root.iterdir()} == {"training", "proxy", "benchmark"}
        for role, folder in {"train": "training", "val": "proxy", "test": "benchmark"}.items():
            path = Path(done.output["split_paths"][role])
            assert path == root / folder
            assert len(list(path.iterdir())) == expected[role]
            for member in path.iterdir():
                assert member.read_bytes() == (source / member.name).read_bytes()
        flow.turn(settings)
        status = await flow.call()
        assert status.output["split_paths"] == done.output["split_paths"]
        assert status.output["counts"] == expected
        assert not (await flow.call(approval_id=approval)).ok
        job, = flow.jobs
        assert job["script"] == manifest["script"] and job["inputs"] == manifest["inputs"]

    asyncio.run(run())


def test_preparation_reuses_verified_artifacts_and_requires_independent_approvals(flow, tmp_path):
    """Exercise standalone commands and the original publisher across fresh Intake turns."""
    root = Path(__file__).resolve().parents[2] / "skills/data-gear"
    table = tmp_path / "table"
    table.mkdir()
    entries = []
    for i in range(30):
        name = f"frame-{i}.ppm"
        (table / name).write_bytes(b"P6\n1 1\n255\n" + i.to_bytes(3, "big"))
        entries.append({"filename": name, "capture": i // 2, "batch": i // 3, "tags": [i % 2, "object"]})
    (table / "metadata.json").write_text(json.dumps(entries))
    work = tmp_path / "gateway"
    work.mkdir(mode=0o700)
    attachments = factory.HostSessionInputs(
        sandbox=None, work=work, protected=(flow.site.root,), target_store=flow.ledger,
    )

    async def run():
        with request_attachment(work, flow.session.session_id, table, "artifact") as (token, _):
            dataset = await attachments.attach(flow.session, token)
        original = current = dataset["artifact_id"]
        approvals = set()
        for operation, driver in (("inspect", "inspect_dataset"), ("convert", "convert"), ("split", "split")):
            flow.turn()
            request = {
                "request_id": operation, "workflow": "data-gear" if operation == "split"
                else f"data-gear/{operation}", "inputs": {"dataset": current},
                "target": "compile", "environment": "tools",
            }
            assert not (await flow.call(**request)).ok
            await flow.load("data-gear")
            assert (await flow.call("skill_load", name="data-gear", file=f"{operation}/SKILL.md")).ok
            if operation == "split":
                for bad in (
                    {"group_by": []}, {"group_by": ["batch", "batch"]}, {"stratify_by": "../tags"},
                    {"group_by": ["capture", "batch"], "stratify_by": "batch"},
                ):
                    assert not (await flow.call(**request, options=bad)).ok
                request["options"] = {"group_by": ["capture", "batch"], "stratify_by": "tags"}
            else:
                assert not (await flow.call(**request, options={"seed": 2})).ok
            pending = await flow.call(**request)
            assert pending.ok and pending.output["state"] == "awaiting_approval", pending.failure
            approval = pending.output["approval_id"]
            assert approval not in approvals
            approvals.add(approval)
            manifest = flow.ledger.inspect(approval)["manifest"]
            assert manifest["inputs"][0]["sha256"] == current
            assert manifest["worker_id"] == "build" and manifest["device"] is None
            flow.driver = root / operation / f"{driver}.py"
            if operation == "split":
                assert current != original
                assert '"--group-by", "capture", "--group-by", "batch"' in manifest["script"]
                assert '"--stratify-by", "tags"' in manifest["script"]
            else:
                assert manifest["script"] == (root / "dataset.py").read_text() + "\n" + flow.driver.read_text()
            assert not (await flow.call(request_id=operation, approval_id=approval)).ok
            flow.ledger.decide(approval, True)
            flow.turn()
            done = await flow.call(request_id=operation, approval_id=approval)
            assert done.ok and done.output["state"] == "succeeded", done
            output = done.output["last_result"]["outputs"]
            report = json.loads(flow.ledger.resolve(flow.owner, output["report"]).read_bytes())
            status = (await flow.call(request_id=operation)).output
            assert status["last_result"]["outputs"] == output and report["dataset_sha256"] == current
            assert not (await flow.call(request_id=operation, approval_id=approval)).ok
            if operation == "inspect":
                assert report["next"] == "convert" and "split_paths" not in done.output
                assert report["group_candidates"] == {"capture": 15, "batch": 10}
                assert report["multilabel_candidates"] == ["tags"]
            elif operation == "convert":
                current = output["dataset"]
                assert current == report["normalized_sha256"] and "split_paths" not in done.output
            else:
                assert status["coverage"] == done.output["coverage"] == {
                    "all": 3, "train": 3, "val": 3, "test": 3, "labels": 3, "rare": 0,
                }
                assert report["groups"] == 5
                assert all(Path(p, "annotations.jsonl").is_file() for p in status["split_paths"].values())
        assert len(flow.jobs) == 3

    asyncio.run(run())


def test_failed_delivery_never_returns_paths_or_relaunches_worker(flow):
    async def run():
        await flow.load("data-gear")
        pending = await flow.call(
            workflow="data-gear", target="compile", environment="tools",
            inputs={"dataset": flow.start["inputs"]["examples"]},
        )
        approval = pending.output["approval_id"]
        flow.ledger.decide(approval, True)
        # The simulated worker returns an opaque blob instead of a valid assignment manifest.
        result = await flow.call(approval_id=approval)
        assert result.ok and result.output["state"] == "failed"
        assert "invalid_dataset_split" in result.output["error"]
        assert "split_paths" not in result.output and "data_root" not in result.output
        assert not list(Path(flow.ledger.dataset_root(flow.owner).path).iterdir())
        assert (await flow.call()).output == result.output
        assert not (await flow.call(approval_id=approval)).ok and len(flow.jobs) == 1

    asyncio.run(run())


def test_split_approval_cannot_authorize_a_replaced_destination(flow):
    async def run():
        await flow.load("data-gear")
        pending = await flow.call(
            workflow="data-gear", target="compile", environment="tools",
            inputs={"dataset": flow.start["inputs"]["examples"]},
        )
        approval = pending.output["approval_id"]
        flow.ledger.decide(approval, True)
        root = Path(flow.ledger.dataset_root(flow.owner).path)
        root.rename(root.with_name("previous"))
        root.mkdir(mode=0o700)
        assert not (await flow.call(approval_id=approval)).ok
        assert not flow.jobs and not list(root.iterdir())

    asyncio.run(run())


def test_six_steps_share_the_execution_ledger_across_turns(flow):
    async def run():
        assert not (await flow.call(**flow.start)).ok
        await flow.load()
        pending = await flow.call(**flow.start)
        assert pending.ok, pending.failure
        assert (await flow.call(**flow.start)).output == pending.output
        assert not (await flow.call(**{**flow.start, "target": "train"})).ok
        for index, step in enumerate(_STEPS):
            assert pending.output["state"] == "awaiting_approval" and pending.output["step"] == step
            approval = pending.output["approval_id"]
            review = flow.ledger.inspect(approval)
            manifest = review["manifest"]
            assert manifest["schema"] == "khai.target-manifest.v3"
            assert manifest["target"] == "infer" and manifest["environment"] == "torch"
            assert manifest["argv"] == ["python3", "/inputs/driver.py", step]
            ids = {item["name"]: item["sha256"] for item in manifest["inputs"]}
            assert ids["driver.py"] == flow.start["inputs"]["driver"]
            if step == "select-best":
                assert set(ids) == {
                    "driver.py", "model.onnx", "candidate.onnx", "baseline.json",
                    "timing.json", "verification.json",
                }
                for name in ("timing.json", "baseline.json", "candidate.onnx", "verification.json"):
                    assert ids[name] == hashlib.sha256(name.encode()).hexdigest()
            assert not (await flow.call(approval_id=approval)).ok
            assert len(flow.jobs) == index
            flow.ledger.decide(approval, True)
            flow.turn()
            pending = await flow.call(approval_id=approval)
            assert pending.ok, pending.failure
            assert pending.output["untrusted_stdout"] == "sensitive preview"
            receipt = pending.output["last_result"]
            assert receipt["step"] == step and receipt["approval_id"] == approval
            stored = await flow.store.get(flow.session, receipt["provenance_id"])
            assert stored.state == "succeeded" and stored.request["tool"] == "exec_bash"
            assert stored.request["interpreter"] == "argv"
            assert stored.result["job_id"] == receipt["job_id"]
            assert stored.result["manifest_sha256"] == receipt["manifest_sha256"]
            assert not (await flow.call(approval_id=approval)).ok
            assert not (await flow.call("exec_bash", approval_id=approval)).ok
            assert len(flow.jobs) == index + 1
        done = (await flow.call()).output
        assert done["state"] == "succeeded" and done["completed"] == _STEPS
        assert done["last_result"]["outputs"].keys() == {"selected", "report"}
        assert "approval_id" not in done and "sensitive preview" not in str(done)
        assert len(flow.ledger.history(flow.owner)) == 6
        saved = await flow.store.get_workflow(flow.session, "run")
        assert "sensitive preview" not in str(saved) and "/inputs/driver.py" not in str(saved)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["missing", "exit", "transport", "cleanup", "history"])
def test_unconfirmed_or_failed_step_never_advances(flow, failure, monkeypatch):
    async def run():
        await flow.load()
        review = await flow.call(**flow.start)
        approval = review.output["approval_id"]
        flow.ledger.decide(approval, True)
        flow.fail = failure
        if failure == "history":
            async def unavailable(*args, **kwargs):
                raise ProviderError("history_unavailable", "Unavailable")
            monkeypatch.setattr(flow.store, "finish", unavailable)
        await flow.call(approval_id=approval)
        flow.turn()
        status = (await flow.call()).output
        expected = "failed" if failure in {"exit", "missing"} else "unknown"
        assert status["state"] == expected and not status["completed"]
        assert status["job_id"] == flow.ledger.history(flow.owner)[0]["job_id"]
        assert not (await flow.call(approval_id=approval)).ok
        assert not (await flow.call(prepare=True)).ok
        assert len(flow.jobs) == 1
    asyncio.run(run())


def test_duplicate_advances_and_cancellation_cannot_relaunch(flow):
    async def run():
        await flow.load()
        review = await flow.call(**flow.start)
        approval = review.output["approval_id"]
        flow.ledger.decide(approval, True)
        flow.fail = "block"
        task = asyncio.create_task(flow.call(approval_id=approval))
        await asyncio.wait_for(flow.entered.wait(), 3)
        assert not (await flow.call(approval_id=approval)).ok
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        flow.turn()
        result = (await flow.call()).output
        assert result["state"] == "unknown"
        assert result["job_id"] == flow.ledger.history(flow.owner)[0]["job_id"]
        assert not (await flow.call(approval_id=approval)).ok
        assert len(flow.jobs) == 1
        assert flow.ledger.inspect(approval)["state"] == "consumed"
    asyncio.run(run())


def test_run_cannot_accept_injected_code_outputs_or_another_approval(flow, monkeypatch):
    async def run():
        await flow.load()
        for change in (
            {"inputs": {}}, {"inputs": {**flow.start["inputs"], "result": "0" * 64}},
            {"argv": ["arbitrary"]}, {"outputs": {}}, {"environment": "tools"}, {"prepare": True},
            {"options": {"seed": 1}}, {"approval_id": "1" * 32},
        ):
            assert not (await flow.call(**{**flow.start, **change})).ok
        assert not flow.site.calls
        review = await flow.call(**flow.start)
        approval = review.output["approval_id"]
        assert not (await flow.call(approval_id="a" * 32)).ok
        flow.ledger.decide(approval, True)
        original = flow.site.execution.resolve

        async def different(owner, approval_id):
            language, args = await original(owner, approval_id)
            return language, {**args, "argv": ["wrong"]}

        with monkeypatch.context() as patch:
            patch.setattr(flow.site.execution, "resolve", different)
            assert not (await flow.call(approval_id=approval)).ok
        flow.context.allowed_skills = ("run-code",)
        assert not (await flow.call(approval_id=approval)).ok
        assert not (await flow.call()).ok
        assert not flow.jobs
    asyncio.run(run())


def test_installed_workflow_grants_only_referenced_top_level_commands(flow, tmp_path):
    """A shared command can have a card and no execution manifest of its own."""
    root = shutil.copytree(_PARTNERS, tmp_path / "skills")
    master = root / "normalize-data"
    (master / "normalize").rename(root / "normalize")
    manifest = master / "execution.yml"
    manifest.write_text(manifest.read_text().replace("uses: normalize-data/normalize", "uses: normalize"))
    # Leave the second step nested. This extra top-level command has no callers.
    shutil.copytree(master / "summarize", root / "summarize")

    intake = intake_execution(
        flow.settings.execution, load_skills(root), sandbox=None, gpu=None, targets=flow.settings.targets,
        provenance=flow.settings.provenance, cv=None, protected=(),
    )
    assert {"normalize-data", "normalize"} <= set(intake.skills)
    assert "summarize" not in intake.skills
    assert RUN_SKILL_WORKFLOW in {tool.ref.name for tool in intake.tools}


def test_partner_change_cannot_resume_prior_approval(flow, tmp_path):
    root = tmp_path / "partner"
    shutil.copytree(_PARTNERS, root)
    settings = replace(flow.settings, skill_roots=(root,))

    async def run():
        await flow.load("normalize-data")
        pending = await flow.call(
            workflow="normalize-data", inputs={"source": flow.start["inputs"]["model"]},
            target="compile", environment="tools",
        )
        approval = pending.output["approval_id"]
        flow.ledger.decide(approval, True)
        card = root / "normalize-data/normalize/command.yml"
        card.write_text(card.read_text().replace("timeout_seconds: 30", "timeout_seconds: 31"))
        flow.turn(settings)
        assert not (await flow.call(approval_id=approval)).ok
        assert not flow.jobs
        card.write_text("apiVersion: invalid")
        with pytest.raises(ValidationError, match="Invalid OpenShell card"):
            flow.turn(settings)
    asyncio.run(run())


def test_review_decisions_are_visible_only_to_the_correct_owner(flow):
    async def run():
        await flow.load()
        pending = (await flow.call(**flow.start)).output
        approval = pending["approval_id"]
        for owner, sha in [("other", pending["manifest_sha256"]), (flow.owner, "0" * 64)]:
            with pytest.raises(ValidationError):
                await flow.site.execution.review_status(owner, approval, sha)
        flow.ledger.decide(approval, False)
        assert (await flow.call()).output["state"] == "rejected"
        assert (await flow.call(approval_id=approval)).output["state"] == "rejected"
        assert not flow.jobs
        approval = (await flow.call(request_id="other", **flow.start)).output["approval_id"]
        flow.ledger.decide(approval, True)
        assert (await flow.call(request_id="other")).output["state"] == "approved"
        assert (await flow.call("exec_bash", approval_id=approval)).ok
        assert (await flow.call(request_id="other")).output["state"] == "unknown"
        assert len(flow.jobs) == 1
    asyncio.run(run())


def test_concurrent_starts_and_recovery_after_confirmed_completion(flow, monkeypatch):
    async def run():
        await flow.load()
        results = await asyncio.gather(flow.call(**flow.start), flow.call(**flow.start))
        ids = {r.output.get("approval_id") for r in results if r.ok} - {None}
        assert len(ids) == 1
        approval, = ids
        flow.ledger.decide(approval, True)
        save = flow.store.save_workflow

        async def interrupt(session, request, revision, state):
            await save(session, request, revision, state)
            if state["state"] == "ready":
                raise ProviderError("interrupted", "Lost response")

        with monkeypatch.context() as patch:
            patch.setattr(flow.store, "save_workflow", interrupt)
            result = await flow.call(approval_id=approval)
            assert result.failure.details["outcome"] == "unknown"
        flow.turn()
        assert (await flow.call()).output["state"] == "ready"
        pending = (await flow.call(prepare=True)).output
        assert pending["step"] == "baseline" and pending["state"] == "awaiting_approval"
        assert not (await flow.call(prepare=True)).ok
        assert len(flow.jobs) == 1
    asyncio.run(run())


def test_partner_guides_grant_no_execution_privileges(flow):
    settings = replace(flow.settings, targets=None, execution=ExecutionSettings(mode="off"))
    intake = factory._build_agents(settings, RetrievalPorts()).intake.definition
    assert intake.allowed_skills == ("normalize-data",)
    assert [ref.name for ref in intake.allowed_tools] == ["skill_load"]
    assert intake.limits.max_tool_calls > 0


@pytest.mark.parametrize("environment", [_env, unified_env])
def test_standalone_workflow_budget_covers_discovery_and_respects_explicit_caps(tmp_path, environment):
    config = environment(tmp_path)
    assert ExecutionSettings.from_environment(config).max_tool_calls == 12
    assert ExecutionSettings.from_environment({**config, "KHAI_EXECUTION_MAX_TOOL_CALLS": "2"}).max_tool_calls == 2
    assert ExecutionSettings.from_environment({}).max_tool_calls == 8


def test_intake_can_read_the_full_checklist_before_first_approval(flow):
    async def run():
        policy = ExecutionSettings.from_environment(_env(flow.site.root))
        intake = factory._build_agents(replace(flow.settings, execution=policy), RetrievalPorts()).intake
        calls = [
            ("skill_load", {"name": "model-gear"}),
            ("skill_load", {"name": "run-code"}),
            ("skill_load", {"name": "run-code", "file": "environments/SKILL.md"}),
            ("execution_environments", {}),
            ("execution_environments", {"target": "infer", "environment": "torch", "refresh": True}),
            ("skill_load", {"name": "run-code", "file": "artifacts/SKILL.md"}),
            ("skill_load", {"name": "run-code", "file": "approval/SKILL.md"}),
            ("skill_load", {"name": "model-gear", "file": "inspect/SKILL.md"}),
            ("skill_load", {"name": "model-gear", "file": "references/evidence.md"}),
            ("skill_load", {"name": "model-gear", "file": "execution.yml"}),
            ("skill_load", {"name": "model-gear", "file": "inspect/command.yml"}),
            (RUN_SKILL_WORKFLOW, flow.start),
        ]
        assert len(calls) <= intake.definition.limits.max_tool_calls
        assert len(calls) + 1 <= intake.definition.limits.max_model_turns
        flow.turn(replace(flow.settings, execution=policy))
        for tool, args in calls:
            result = await flow.call(tool, **args)
            assert result.ok, result.failure
        assert result.output["state"] == "awaiting_approval" and not flow.jobs

    asyncio.run(run())


@pytest.mark.parametrize("change", ["manifest", "target", "job", "profile", "artifact", "size", "duplicate"])
def test_inconsistent_worker_evidence_blocks_publication_to_next_step(flow, monkeypatch, change):
    execute = flow.site.execution.execute

    async def altered(*args):
        result = await execute(*args)
        if change == "manifest":
            result["manifest_sha256"] = "f" * 64
        elif change == "target":
            result["target"] = "train"
        elif change == "job":
            result["job_id"] = "1" * 32
        elif change == "profile":
            result["environment"] = "tools"
        elif change == "artifact":
            result["artifacts"][0]["artifact_id"] = "0" * 64
        elif change == "size":
            result["artifacts"][0]["size"] = -1
        else:
            result["artifacts"] *= 2
        return result

    async def run():
        monkeypatch.setattr(flow.site.execution, "execute", altered)
        await flow.load()
        approval = (await flow.call(**flow.start)).output["approval_id"]
        flow.ledger.decide(approval, True)
        result = await flow.call(approval_id=approval)
        assert result.output["state"] in ("failed", "unknown")
        assert not result.output["completed"] and "last_result" not in result.output
        assert not (await flow.call(prepare=True)).ok
        assert len(flow.jobs) == 1

    asyncio.run(run())


def test_changed_inventory_invalidates_the_entire_chain(flow, monkeypatch):
    async def run():
        await flow.load()
        approval = (await flow.call(**flow.start)).output["approval_id"]
        flow.ledger.decide(approval, True)
        monkeypatch.setattr(flow.site.execution, "inventory_sha256", "a" * 64)
        flow.turn()
        result = await flow.call(approval_id=approval)
        assert not result.ok and "inventory changed" in result.failure.message
        assert not flow.jobs and flow.ledger.inspect(approval)["state"] == "approved"

    asyncio.run(run())
