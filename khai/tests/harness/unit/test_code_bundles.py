# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-written code bundles through the CV service, end to end on the scripted Jobs: a bundle is
checked and kept ``validated``; an ``analysis`` bundle runs on an idle task plan on its own (the
gearless ``run_code`` step, the bundle staged as the ``code`` input, run in memory as a worker
does) at most ``code.automatic_runs`` times; a ``user`` bundle runs or reaches a plan only once
approved; promotion records the merge request of an approved bundle only."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import harness_session_support
import pytest
from gear_session_cases import HELDOUT
from harness_session_support import METRIC, TEACHER, SessionHarness, data, stage_request
from test_gear_session_data import request as gear_request
from test_task_plans import EXPORT_TASK, _idle_task_plan

from khai.core.cv.schema.code import CODE_FILES_SCHEMA
from khai.core.cv.vocab import ArtifactSchema
from khai.core.errors import KhaiError
from khai.harness.cv.loop.records import Attempt, Stage, StageStatus
from khai.harness.cv.loop.service import CvService
from khai.harness.cv.runner.cache import ObjectStore
from khai.harness.cv.runner.workflows import _code_workspace_value
from khai.harness.cv.sessions.build import Driver
from khai.harness.cv.sessions.sessions import GearSessions

ANALYSIS = {
    "schema": "khai.code-bundle.v1",
    "files": {
        "stats/count.py": (
            "import json\n"
            "from harness_session_support import TrainerBase\n\n\n"
            "class Count(TrainerBase):\n    def run(self, inputs, outputs):\n"
            "        (outputs / 'count.json').write_text(json.dumps({'inputs': len(inputs)}))\n"
            "        return {'inputs': sorted(inputs)}\n"
        )
    },
    "entry": "stats.count:Count",
    "purpose": "analysis",
    "reads": ["khai/model-export@1"],
    "lineage": {"author": "khai-cv-agent", "reason": "count what the export gave"},
}
OVERRIDE = {**ANALYSIS, "purpose": "override", "lineage": {"author": "khai-cv-agent", "reason": "focal loss"}}
DEPLOYMENT = {"device": "local", "runtime": "ort"}
CONVERTER = {
    **ANALYSIS,
    "files": {
        "conv/convert.py": (
            "import json\n"
            "from harness_session_support import TrainerBase\n\n\n"
            "class Convert(TrainerBase):\n    def run(self, inputs, outputs):\n"
            "        (outputs / 'manifest.json').write_text(json.dumps({'rows': 2}))\n"
            "        return {'dataset': 's3://data/converted'}\n"
        )
    },
    "entry": "conv.convert:Convert",
    "purpose": "converter",
    "reads": ["khai.dataset.v1"],
    "gives": ["khai.dataset.v1"],
    "lineage": {"author": "khai-cv-agent", "reason": "convert the source format"},
}
CONVERTED = "s3://data/converted"  # the location the converter bundle's run reports it prepared
BROKEN = {
    **OVERRIDE,
    "files": {"stats/bad.py": "class Bad:\n    pass\n"},
    "entry": "stats.bad:Bad",
    "lineage": {"author": "khai-cv-agent", "reason": "not a trainer"},
}


def code(error) -> str:
    return error.value.code


def test_a_bundle_is_checked_and_kept_validated_with_its_preview(tmp_path):
    harness, _, _ = _idle_task_plan(tmp_path)
    proposed = harness.service.propose_code("c1", ANALYSIS)
    assert (proposed["status"], proposed["level"], proposed["purpose"]) == ("validated", "automatic", "analysis")
    assert proposed["preview"]["entry"] == "stats.count:Count"
    assert harness.service.propose_code("c1", ANALYSIS) == proposed  # idempotent
    assert harness.service.read_code(proposed["sha256"])["files"] == ANALYSIS["files"]
    for broken, message in (
        ({**ANALYSIS, "files": {"a.py": "import socket\n"}, "entry": "a:A"}, "socket"),
        ({**ANALYSIS, "files": {"../a.py": "x = 1\n"}, "entry": "a:A"}, "canonical"),
        ({**ANALYSIS, "entry": "other:Count"}, "entry module"),
    ):
        with pytest.raises(KhaiError, match=message) as raised:
            harness.service.propose_code(f"bad-{message}", broken)
        assert code(raised) == "invalid_code_bundle"


def test_an_analysis_bundle_runs_on_an_idle_task_plan_on_its_own(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    started = harness.service.run_code("r1", plan_id, sha256, "exported", None, "how many inputs")
    assert (started["bundle"], started["level"]) == (sha256, "automatic")
    status = harness.run_stage(plan_id)
    assert harness.site.ran[-1] == "run_code"
    stage = harness.stage(plan_id)["stages"][-1]
    assert stage["workflow"] == "run_code" and stage["status"] == "succeeded", stage
    assert status["status"] == "idle"


def test_automatic_runs_are_bounded_per_plan(tmp_path, monkeypatch):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    monkeypatch.setitem(harness.service._state.context.defaults["code"], "automatic_runs", 1)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    harness.service.run_code("r1", plan_id, sha256, None, None, "first")
    harness.run_stage(plan_id)
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r2", plan_id, sha256, None, None, "second")
    assert code(raised) == "code_runs_exhausted"


def test_a_user_bundle_runs_and_reaches_a_plan_only_once_approved(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r1", plan_id, sha256, None, None, "use it")
    assert code(raised) == "code_bundle_not_approved"
    change = {"workflow": {"step": "export"}, "settings": {"overrides": {"trainer": {"bundle": sha256, "class": "stats.count:Count"}}}}
    with pytest.raises(KhaiError) as raised:
        harness.service.propose_follow_up("f1", plan_id, change, "train with it")
    assert code(raised) == "code_bundle_not_approved"
    with pytest.raises(KhaiError) as raised:
        harness.service.promote_code("p0", sha256, "https://gitlab/merge_requests/1")
    assert code(raised) == "code_bundle_not_approved"
    approved = harness.service.approve_code("a1", sha256)
    assert approved["status"] == "approved"
    harness.service.run_code("r2", plan_id, sha256, None, None, "use it")
    harness.run_stage(plan_id)
    promoted = harness.service.promote_code("p1", sha256, "https://gitlab/merge_requests/1")
    assert (promoted["status"], promoted["promotion"]) == ("promoted", "https://gitlab/merge_requests/1")


def test_an_approved_override_reaches_the_train_job(tmp_path):
    """A ``user`` bundle named in a step's ``overrides`` reaches the plan only once approved: the
    change then stores the bundle's artifact reference, the train Job's request carries it and
    the Job stages the bundle file as an input (the worker replaces the ``trainer`` slot for that
    Job only)."""
    harness = SessionHarness(tmp_path)
    task = {**EXPORT_TASK, "data": data("training", "proxy")}
    plan_id = harness.start(task)
    harness.run_stage(plan_id)
    sha256 = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    override = {"bundle": sha256, "class": "stats.count:Count"}
    change = {
        "workflow": {
            "step": "train",
            "options": {"data": "training", "overrides": {"trainer": dict(override)}},
        },
    }
    with pytest.raises(KhaiError) as raised:
        harness.service.propose_follow_up("f0", plan_id, dict(change), "train with it")
    assert code(raised) == "code_bundle_not_approved"

    harness.service.approve_code("a1", sha256)
    harness.service.propose_follow_up("f1", plan_id, change, "train with it")
    stored = change["workflow"]["options"]["overrides"]["trainer"]["bundle"]
    assert (stored["sha256"], stored["schema"], stored["uri"].startswith("file://")) == (
        sha256, "khai.code-bundle.v1", True
    )
    harness.service.approve_follow_up("f2", plan_id)
    status = harness.run_stage(plan_id)
    assert status["attempts"][0]["stages"][-1]["status"] == "succeeded"
    assert harness.site.ran[-1] == "train"
    record = harness.session(plan_id, 2)
    run = harness.site.providers.runs.get(record["run_id"])
    result = harness.site.providers.artifacts.read_json(run["steps"]["train"]["result"])
    assert result["provenance"]["ad_hoc_code"] == [sha256]


def test_a_drafted_override_task_creates_with_the_drafts_digest(tmp_path):
    """The digest ``task-draft`` returns is the one ``plan-create`` confirms: the draft checks
    bundle references like every other entry point, expanding an ``overrides`` digest to its
    artifact reference before it digests, so the task that compiles is the task that was drafted
    (previously ``create_plan`` expanded after the draft had digested and refused every override
    task ``unconfirmed_task``). A draft naming an unapproved bundle refuses, like create does."""
    harness = SessionHarness(tmp_path)
    sha256 = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    override = {"bundle": sha256, "class": "stats.count:Count"}
    task = {
        **EXPORT_TASK,
        "data": data("training", "proxy"),
        "workflow": {
            "step": "train",
            "options": {"data": "training", "overrides": {"trainer": dict(override)}},
        },
    }
    with pytest.raises(KhaiError) as raised:
        harness.service.draft_task(dict(task))
    assert code(raised) == "code_bundle_not_approved"

    harness.service.approve_code("a1", sha256)
    draft = harness.service.draft_task(task)
    bundle = draft["task"]["workflow"]["options"]["overrides"]["trainer"]["bundle"]
    assert (bundle["sha256"], bundle["schema"]) == (sha256, "khai.code-bundle.v1")
    created = harness.service.create_plan("p1", draft["task"], draft["digest"])
    assert created["status"] == "queued"


def test_an_override_breaking_the_slots_interface_fails_the_job(tmp_path):
    """The worker's ``resolve_override`` refuses a class that does not subclass the slot's base:
    the train Job fails with ``override_breaks_slot_interface`` (planning only checks the slot
    name and the bundle's approval — the interface check is the worker's)."""
    harness = SessionHarness(tmp_path)
    task = {**EXPORT_TASK, "data": data("training", "proxy")}
    plan_id = harness.start(task)
    harness.run_stage(plan_id)
    sha256 = harness.service.propose_code("c1", BROKEN)["sha256"]
    harness.service.approve_code("a1", sha256)
    change = {
        "workflow": {
            "step": "train",
            "options": {
                "data": "training",
                "overrides": {"trainer": {"bundle": sha256, "class": "stats.bad:Bad"}},
            },
        },
    }
    harness.service.propose_follow_up("f1", plan_id, change, "train with it")
    harness.service.approve_follow_up("f2", plan_id)
    status = harness.run_stage(plan_id)
    assert status["attempts"][0]["stages"][-1]["status"] == "failed"
    runs = harness.site.providers.runs
    failed = [
        runs.get(directory.name)
        for directory in (runs.root / "runs").iterdir()
        if (directory / "run.json").is_file()
        and runs.get(directory.name)["steps"].get("train", {}).get("status") == "failed"
    ]
    (run,) = failed
    detail = run["steps"]["train"]["error_detail"]
    assert detail["error_code"] == "override_breaks_slot_interface"
    assert "stats.bad:Bad" in detail["message"]


def test_code_read_of_a_module_in_an_image_is_submitted_once_and_cached(tmp_path):
    """``code-read {image, module}`` submits the engine's ``read_source`` step as a follow-up of an
    idle task plan (read-only, one of ``code.automatic_runs``); the same read again answers from
    the plan's finished stage without another Job."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    started = harness.service.read_source(
        "rs1", plan_id, "pytorch", "khai.core.cv.vocab", "check the vocabulary"
    )
    assert (started["image"], started["module"]) == ("pytorch", "khai.core.cv.vocab")
    harness.run_stage(plan_id)
    assert harness.site.ran[-1] == "read_source"
    record = harness.session(plan_id, 2)
    run = harness.site.providers.runs.get(record["run_id"])
    document = harness.site.providers.artifacts.read_json(run["steps"]["read_source"]["result"])
    assert document["module"] == "khai.core.cv.vocab"
    assert document["path"] == "core/cv/vocab.py"
    assert "ErrorCode" in document["source"]
    ran = len(harness.site.ran)
    cached = harness.service.read_source(
        "rs2", plan_id, "pytorch", "khai.core.cv.vocab", "again"
    )
    assert cached["cached"] is True and cached["workflow"] == "read_source"
    assert len(harness.site.ran) == ran
    with pytest.raises(KhaiError) as raised:
        harness.service.read_source("rs3", plan_id, "no-such-image", "khai.core.cv.vocab", "x")
    assert code(raised) == "undescribed_image"
    with pytest.raises(KhaiError) as raised:
        harness.service.read_source("rs4", plan_id, "pytorch", "bad..name", "x")
    assert code(raised) == "invalid_arguments"


def test_a_converter_bundles_dataset_passes_the_dataset_checks(tmp_path):
    """A ``converter`` bundle (``user``: it runs only once approved) writes its prepared dataset
    to its outputs — a new dataset, its location the plan's data then names — and that location
    stages like any other a stage reads: ``probe``, ``snapshot`` and ``check_disjoint`` pass on it."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", CONVERTER)["sha256"]
    harness.service.approve_code("a1", sha256)
    harness.service.run_code("r1", plan_id, sha256, None, None, "prepare the dataset")
    status = harness.run_stage(plan_id)
    stage = status["attempts"][-1]["stages"][-1]
    assert stage["workflow"] == "run_code" and stage["status"] == "succeeded", stage

    # the dataset the converter produced stages like any location a stage names
    ran = len(harness.site.ran)
    sessions = GearSessions(harness.site, "data_gear")
    job = gear_request(
        "evaluate",
        checkpoint=harness.site.start,
        config={}, settings={},
        datasets={"proxy": CONVERTED},
        heldout=HELDOUT,
    )
    bound, providers = sessions._runner(job)
    driver = Driver(bound, providers, sessions._records.cancel_control("plan-1.1.data_gear.session"))
    spec = sessions.spec(job, driver)
    assert sorted(spec["datasets"]) == ["benchmark", "proxy"]
    assert harness.site.ran[ran:] == ["probe", "snapshot"] * 2 + ["check_disjoint"]


def test_a_bundle_of_another_owner_or_none_is_unknown(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r1", plan_id, "0" * 64, None, None, "x")
    assert code(raised) == "code_bundle_unknown"


def _judgment_of(status: dict, position: int) -> dict:
    """The judgment of the stage at ``position``, copying its extracted values (the next-stage
    decision judges the last gear stage, not the code stage after it)."""
    attempt = status["attempts"][-1]
    stage = attempt["stages"][position - 1]
    judged = {}
    for name, target in status["targets"].items():
        value = stage["values"][name]
        met = value is not None and (
            value >= target["target"] if target["direction"] == "maximize" else value <= target["target"]
        )
        judged[name] = {"value": value, "met": met}
    return {"attempt": attempt["attempt"], "stage": stage["stage"], "targets": judged}


def test_an_analysis_bundle_runs_between_optimize_stages_and_reaches_the_next_decide(tmp_path, monkeypatch):
    """An ``automatic`` analysis bundle runs on an optimize plan awaiting a decision, as an
    extra stage between its rounds: the loop's next-stage gates still read the last gear stage
    (the code stage gives no checkpoint), and the bundle's reference reaches the next stage's
    decide requests as ``{$context: "evidence"}``, marked ``evidence_only``.
    """
    captured = []
    answered = harness_session_support.ANSWERS["decide"]

    def spy(client, options):
        captured.append(options)
        return answered(client, options)

    monkeypatch.setitem(harness_session_support.ANSWERS, "decide", spy)

    harness = SessionHarness(tmp_path)
    plan_id = harness.start(stage_request("evaluate", data=data("proxy", "mining_pool", "benchmark"), kpi={
        "objectives": [{"metric": METRIC, "target": 0.7}],
    }, deployment=DEPLOYMENT))
    harness.run_stage(plan_id)

    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    started = harness.service.run_code("r1", plan_id, sha256, None, None, "inspect the proxy")
    assert (started["bundle"], started["level"]) == (sha256, "automatic")
    status = harness.run_stage(plan_id)
    assert harness.site.ran[-1] == "run_code"
    stage = status["attempts"][-1]["stages"][-1]
    assert stage["workflow"] == "run_code" and stage["status"] == "succeeded", stage
    assert status["status"] == "awaiting_decision"

    gears = status["allowed"]["next_stage"]["gears"]
    gear = next(name for name, entry in sorted(gears.items()) if entry["allowed"])
    harness.service.start_next_stage(
        "next-1", plan_id,
        {"judgment": _judgment_of(status, 1), "gear": gear, "reason": "work on what is unmet"},
    )
    status = harness.run_stage(plan_id)
    stages = status["attempts"][-1]["stages"]
    # the stage started (its session may park on a ``decide`` answer mid-run: what the test
    # checks already happened — its requests carried the bundle run's evidence)
    assert stages[-1]["stage"] == gear, stages

    record = harness.session(plan_id, len(stages))
    evidence = record["job"]["evidence"]
    assert [(item["stage"], item["kind"], item["role"]) for item in evidence] == [
        (2, "run_code", "evidence_only")
    ], evidence
    assert evidence[0]["code"]["sha256"] == sha256

    marked = [
        request for request in captured
        if (request.get("input") or {}).get("state", {}).get("evidence") is not None
    ]
    assert marked, "no decide request of the stage carried evidence"
    for request in marked:
        assert request["input"]["state"]["evidence"] == {"$context": "evidence"}


def test_a_supervisor_revision_names_no_bundle(tmp_path):
    """A plan supervisor's revision names no code bundle — approved or not (``invalid_decision``
    for ``start_next_stage`` and ``answer_decision``, ``invalid_proposal`` for ``propose``): a
    bundle changes what a plan uses only through a revision the user approved — a task, a change
    or a follow-up. A next-stage workflow runs no engine code step (``read_source``/``run_code``)
    either: a bundle Job enters only through the plan's code actions."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(stage_request(
        "evaluate",
        data=data("proxy", "mining_pool", "benchmark"),
        kpi={"objectives": [{"metric": METRIC, "target": 0.7}]},
    ))
    status = harness.run_stage(plan_id)
    assert status["status"] == "awaiting_decision"
    gears = status["allowed"]["next_stage"]["gears"]
    gear = next(name for name, entry in sorted(gears.items()) if entry["allowed"])
    judgment = _judgment_of(status, 1)

    sha256 = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    override = {"bundle": sha256, "class": "stats.count:Count"}
    workflow = {
        "id": "trains", "version": 1, "title": "Train", "description": "train the model",
        "settings": {}, "baseline": [], "round": [], "rounds": 0,
        "final": [
            {
                "step": "train",
                "options": {"data": "training", "overrides": {"trainer": dict(override)}},
            }
        ],
    }
    decision = {
        "judgment": judgment, "gear": gear, "workflow": workflow, "reason": "train with it",
    }
    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("n1", plan_id, dict(decision))
    assert code(refused) == "invalid_decision"

    harness.service.approve_code("a1", sha256)
    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("n2", plan_id, dict(decision))
    assert code(refused) == "invalid_decision"

    reads = {
        **workflow, "id": "reader",
        "final": [{"step": "read_source", "options": {"module": "khai.core.cv"}}],
    }
    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("n3", plan_id, {**decision, "workflow": reads})
    assert code(refused) == "invalid_decision"

    proposal = {
        "judgment": judgment,
        "gears": {
            "model": {"model_id": TEACHER},
            "settings": {"overrides": {"trainer": dict(override)}},
        },
        "reason": "next model",
    }
    with pytest.raises(KhaiError) as refused:
        harness.service.propose("p1", plan_id, proposal)
    assert code(refused) == "invalid_proposal"

    answer = {
        "step": "train",
        "answer": {"overrides": {"trainer": dict(override)}},
        "answered_by": "default",
    }
    with pytest.raises(KhaiError) as refused:
        harness.service.answer_decision("d1", plan_id, answer)
    assert code(refused) == "invalid_decision"


def test_a_replan_change_is_checked_for_bundles(tmp_path):
    """A replan is the user's own command, so its change passes the same bundle check a task or a
    follow-up does: an unapproved bundle is refused (``code_bundle_not_approved``); an approved
    one carries into the new plan."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start({**EXPORT_TASK, "data": data("training", "proxy")})
    harness.run_stage(plan_id)
    sha256 = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    change = {
        "workflow": {
            "step": "train",
            "options": {
                "data": "training",
                "overrides": {"trainer": {"bundle": sha256, "class": "stats.count:Count"}},
            },
        },
    }
    with pytest.raises(KhaiError) as refused:
        harness.service.replan("r1", plan_id, dict(change), "train with it")
    assert code(refused) == "code_bundle_not_approved"

    harness.service.approve_code("a1", sha256)
    # a second service over the same store: the scripted ``new_plan_id`` always answers plan-1
    numbers = iter(range(2, 100))
    service = CvService(
        replace(harness.service._ports, new_plan_id=lambda: f"plan-{next(numbers)}"),
        tmp_path / "work",
    )
    created = service.replan("r2", plan_id, change, "train with it")
    assert (created["plan_id"], created["parent_plan_id"], created["status"]) == (
        "plan-2", plan_id, "queued"
    )
    expanded = change["workflow"]["options"]["overrides"]["trainer"]["bundle"]
    assert (expanded["sha256"], expanded["schema"], expanded["uri"].startswith("file://")) == (
        sha256, "khai.code-bundle.v1", True
    )


class GpuSite(harness_session_support.ScriptedSite):
    """A site whose code sandbox policy allows one GPU."""

    overrides = {"code": {"sandbox": {"gpus": 1}}}


class GpuHarness(SessionHarness):
    site_type = GpuSite


def _idle_gpu_task_plan(tmp_path, gpu_devices=(1, 3)):
    """An export task plan, idle, on the GPU sandbox policy, its plan pinning ``gpu_devices``
    (None: the plan allocates none explicitly)."""
    harness = GpuHarness(tmp_path)
    task = {**EXPORT_TASK, **({"gpu_devices": list(gpu_devices)} if gpu_devices is not None else {})}
    plan_id = harness.start(task)
    return harness, plan_id, harness.run_stage(plan_id)


def _run_code_requests(monkeypatch):
    """Every ``run_code`` Job request (``payload.options.request``) the stage submitted."""
    captured = []
    answered = harness_session_support.ANSWERS["run_code"]

    def spy(client, options):
        captured.append(options["request"])
        return answered(client, options)

    monkeypatch.setitem(harness_session_support.ANSWERS, "run_code", spy)
    return captured


def test_a_runs_resources_reach_the_code_jobs_request(tmp_path, monkeypatch):
    """``code-run``'s ``resources`` becomes the ``run_code`` step's option and reaches the Job the
    stage submits as ``payload.options.request.resources``; no resources, no such field."""
    captured = _run_code_requests(monkeypatch)
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]

    harness.service.run_code(
        "r1", plan_id, sha256, None, None, "bounded", {"memory_mb": 512, "time_s": 60}
    )
    harness.run_stage(plan_id)
    (request,) = captured
    assert request["resources"] == {"memory_mb": 512, "time_s": 60}

    harness.service.run_code("r2", plan_id, sha256, None, None, "unbounded")
    harness.run_stage(plan_id)
    assert "resources" not in captured[-1]


def test_a_gpu_request_the_plan_allocates_reaches_the_job(tmp_path, monkeypatch):
    """A plan that pins ``gpu_devices`` may give a run one of them: ``requires_cuda`` resolves
    ``auto`` to 1, at most the policy's ``gpus``, and the option reaches the Job."""
    captured = _run_code_requests(monkeypatch)
    harness, plan_id, _ = _idle_gpu_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]

    harness.service.run_code("r1", plan_id, sha256, None, None, "cuda", {"requires_cuda": True})
    harness.run_stage(plan_id)
    assert captured[-1]["resources"] == {"requires_cuda": True}

    harness.service.run_code("r2", plan_id, sha256, None, None, "cpu", {"gpu": 0})
    harness.run_stage(plan_id)
    assert captured[-1]["resources"] == {"gpu": 0}


def test_a_runs_resources_are_refused_before_the_stage_starts(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)  # policy gpus 0, the plan pins none
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    for resources, error in (
        ({"gpu": 1}, "code_gpu_denied"),
        ({"requires_cuda": True}, "code_gpu_denied"),
        ({"memory_mb": 16385}, "code_resources_above_policy"),
        ({"time_s": 3600}, "code_resources_above_policy"),
        ({"gpu": True}, "invalid_arguments"),
        ({"gpu": 0, "requires_cuda": True}, "invalid_arguments"),
        ({"gpus": 1}, "invalid_arguments"),
    ):
        with pytest.raises(KhaiError) as raised:
            harness.service.run_code("rx", plan_id, sha256, None, None, "x", resources)
        assert code(raised) == error, resources
    assert "run_code" not in harness.site.ran  # refused before any stage started

    # the policy allows one but the plan pins none: a GPU is denied, never "all"
    harness, plan_id, _ = _idle_gpu_task_plan(tmp_path, gpu_devices=None)
    sha256 = harness.service.propose_code("c2", ANALYSIS)["sha256"]
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("rx", plan_id, sha256, None, None, "x", {"requires_cuda": True})
    assert code(raised) == "code_gpu_denied"


def _bundle_file(tmp_path, sha256):
    return tmp_path / "work" / "code" / f"{sha256}.json"


def test_code_edit_writes_a_checked_child_whose_approval_is_not_inherited(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    parent = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    harness.service.approve_code("a1", parent)
    old = "        return {'inputs': sorted(inputs)}"
    new = "        return {'counted': sorted(inputs)}"
    edits = [{"path": "stats/count.py", "old": old, "new": new}]

    child = harness.service.edit_code("e1", parent, edits, "count them")
    assert (child["status"], child["level"]) == ("validated", "user")
    assert child["lineage"] == {"parent": parent, "author": "agent", "reason": "count them"}
    assert harness.service.edit_code("e1", parent, edits, "count them") == child  # idempotent

    document = harness.service.read_code(child["sha256"])
    assert new in document["files"]["stats/count.py"]
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r1", plan_id, child["sha256"], None, None, "run it")
    assert code(raised) == "code_bundle_not_approved"  # the parent's approval is not inherited

    harness.service.approve_code("a2", child["sha256"])
    harness.service.run_code("r2", plan_id, child["sha256"], None, None, "run it")
    assert harness.run_stage(plan_id)["status"] == "idle"


def test_code_edit_applies_sequential_edits_files_and_deletions(tmp_path):
    harness, _, _ = _idle_task_plan(tmp_path)
    parent = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    added = "def helper():\n    return 1\n"
    edits = [
        {"path": "stats/helper.py", "old": "", "new": added},
        {"path": "stats/helper.py", "old": "return 1", "new": "return 2"},
    ]
    child = harness.service.edit_code("e1", parent, edits, "add a helper")["sha256"]
    files = harness.service.read_code(child)["files"]
    assert files["stats/helper.py"] == "def helper():\n    return 2\n"

    whole = files["stats/helper.py"]
    removed = harness.service.edit_code(
        "e2", child, [{"path": "stats/helper.py", "old": whole, "new": None}], "drop it"
    )["sha256"]
    assert "stats/helper.py" not in harness.service.read_code(removed)["files"]


def test_code_edit_refuses_stale_ambiguous_noop_or_traversing_edits(tmp_path):
    harness, _, _ = _idle_task_plan(tmp_path)
    parent = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    doubled = "sorted(inputs)"
    bad = [
        [{"path": "stats/count.py", "old": "not there", "new": "x"}],
        [{"path": "stats/count.py", "old": doubled, "new": doubled}],
        [{"path": "stats/count.py", "old": "x", "new": "x"}],
        [{"path": "stats/count.py", "old": "inputs", "new": "x"}],  # occurs twice: ambiguous
        [{"path": "../count.py", "old": "x", "new": "y"}],
        [{"path": "stats/count.py", "old": "x", "new": "y", "extra": 1}],
        [{"path": "stats/count.py", "old": "", "new": "x = 1"}],  # the file exists
        [{"path": "stats/helper.py", "old": "part", "new": None}],  # no such file
        [],
    ]
    for index, edits in enumerate(bad):
        with pytest.raises(KhaiError) as raised:
            harness.service.edit_code(f"bad-{index}", parent, edits, "x")
        assert code(raised) == "invalid_code_edit", edits
    unchanged = harness.service.read_code(parent)
    assert unchanged["files"] == ANALYSIS["files"]  # every failure is atomic

    valid = [{"path": "stats/count.py", "old": "sorted", "new": "ordered"}]
    first = harness.service.edit_code("e1", parent, valid, "x")
    assert harness.service.edit_code("e1", parent, valid, "x") == first  # the same call replays
    with pytest.raises(KhaiError) as raised:
        harness.service.edit_code("e1", parent, bad[1], "x")  # the key names other arguments
    assert raised.value.info.code == "idempotency_key_reused"


def test_code_diff_and_partial_read_are_bounded(tmp_path):
    harness, _, _ = _idle_task_plan(tmp_path)
    parent = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    child = harness.service.edit_code(
        "e1", parent,
        [{"path": "stats/count.py",
          "old": "        return {'inputs': sorted(inputs)}",
          "new": "        return {'counted': sorted(inputs)}"}],
        "count them",
    )["sha256"]

    diff = harness.service.diff_code(parent, child)
    assert diff["changed"] == ["stats/count.py"]
    assert diff["files"]["stats/count.py"]["change"] == "modified"
    assert "-        return {'inputs': sorted(inputs)}" in diff["files"]["stats/count.py"]["diff"]
    assert diff["truncated"] is False
    assert diff["source_sha256"] != diff["other_source_sha256"]
    assert len(diff["digest"]) == 64
    same = harness.service.diff_code(parent, parent)
    assert (same["changed"], same["files"], same["truncated"]) == ([], {}, False)

    with pytest.raises(KhaiError) as raised:
        harness.service.diff_code(parent, "0" * 64)
    assert code(raised) == "code_bundle_unknown"


def test_code_read_slices_one_file_at_a_time(tmp_path):
    harness, _, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    source = ANALYSIS["files"]["stats/count.py"]
    total = len(source.splitlines())

    window = harness.service.read_code(sha256, "stats/count.py", start=2, limit=2)
    assert window["lines"] == source.splitlines()[1:3]
    assert (window["start"], window["lines_total"]) == (2, total)
    assert window["next_start"] == 4
    rest = harness.service.read_code(sha256, "stats/count.py", start=window["next_start"])
    assert rest["next_start"] is None
    assert rest["lines"] == source.splitlines()[3:][:400]
    for values in (
        (sha256, "no.py"), (sha256, "stats/count.py", 0), (sha256, "stats/count.py", total + 2),
        (sha256, "stats/count.py", None, 0),
    ):
        with pytest.raises(KhaiError):
            harness.service.read_code(*values)
    with pytest.raises(KhaiError) as raised:
        harness.service.read_code(sha256, start=2, limit=2)  # a slice names its file
    assert code(raised) == "invalid_arguments"


def test_a_bundle_file_that_no_longer_digests_to_its_name_is_corrupt(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", OVERRIDE)["sha256"]
    harness.service.approve_code("a1", sha256)
    _bundle_file(tmp_path, sha256).write_text(
        json.dumps({**OVERRIDE, "purpose": "chart"})
    )
    for call in (
        lambda: harness.service.read_code(sha256),
        lambda: harness.service.approve_code("a2", sha256),
        lambda: harness.service.run_code("r1", plan_id, sha256, None, None, "x"),
        lambda: harness.service.edit_code("e1", sha256, [{"path": "x.py", "old": "", "new": "x=1"}], "x"),
    ):
        with pytest.raises(KhaiError) as raised:
            call()
        assert code(raised) == "code_bundle_corrupt"


def test_bundles_sharing_sources_but_not_lineage_share_their_source_digest(tmp_path):
    harness, _, _ = _idle_task_plan(tmp_path)
    first = harness.service.propose_code("c1", ANALYSIS)
    second = harness.service.propose_code(
        "c2", {**ANALYSIS, "lineage": {"author": "agent", "reason": "the same files, again"}}
    )
    assert first["sha256"] != second["sha256"]
    assert first["source_sha256"] == second["source_sha256"]
    assert "source_sha256" in harness.service.read_code(first["sha256"])


WRITER = {
    **ANALYSIS,
    "files": {
        "stats/write.py": (
            "from harness_session_support import TrainerBase\n\n\n"
            "class Write(TrainerBase):\n    def run(self, inputs, outputs):\n"
            "        (outputs / 'report.txt').write_text('bytewise payload')\n"
            "        return {'wrote': 'report.txt'}\n"
        )
    },
    "entry": "stats.write:Write",
    "lineage": {"author": "khai-cv-agent", "reason": "write a report"},
}
READER = {
    **ANALYSIS,
    "files": {
        "stats/read.py": (
            "from harness_session_support import TrainerBase\n\n\n"
            "class Read(TrainerBase):\n    def run(self, inputs, outputs):\n"
            "        return {'read': inputs['input.report.txt'].read_text()}\n"
        )
    },
    "entry": "stats.read:Read",
    "lineage": {"author": "khai-cv-agent", "reason": "read the report"},
}
BATCH = {
    **ANALYSIS,
    "files": {
        "stats/batch.py": (
            "from harness_session_support import TrainerBase\n\n\n"
            "class Batch(TrainerBase):\n    def run_variant(self, inputs, variant_dir, settings):\n"
            "        (variant_dir / 'out.txt').write_text(str(settings['k']))\n"
            "        return {'k': settings['k']}\n"
        )
    },
    "entry": "stats.batch:Batch",
    "lineage": {"author": "khai-cv-agent", "reason": "a warm batch"},
}


def _stage_result(harness: SessionHarness, plan_id: str, position: int, step: str = "run_code") -> dict:
    """The result a stage's session recorded for ``step`` (the Job's result document)."""
    record = harness.session(plan_id, position)
    run = harness.site.providers.runs.get(record["run_id"])
    return harness.site.providers.artifacts.read_json(run["steps"][step]["result"])


def test_a_variants_batch_runs_once_and_charges_its_variants(tmp_path, monkeypatch):
    """``code-run``'s ``variants`` becomes the run_code step's option and reaches the Job's request;
    the batch is one stage, one Job — and each variant charges one of the plan's automatic runs,
    refused before the stage starts once the batch does not fit."""
    captured = _run_code_requests(monkeypatch)
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    monkeypatch.setitem(harness.service._state.context.defaults["code"], "automatic_runs", 3)
    sha256 = harness.service.propose_code("c1", BATCH)["sha256"]

    harness.service.run_code("r1", plan_id, sha256, None, None, "two variants", variants=[{"k": 1}, {"k": 2}])
    harness.run_stage(plan_id)
    (request,) = captured
    assert request["variants"] == [{"k": 1}, {"k": 2}]
    result = _stage_result(harness, plan_id, 2)
    assert result["summary"]["variants"] == [{"k": 1}, {"k": 2}]
    assert set(result["files"]) == {"variant-0/out.txt", "variant-1/out.txt"}

    # two variants charged two of the plan's three automatic runs: another two-variant batch exceeds
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code(
            "r2", plan_id, sha256, None, None, "two more", variants=[{"k": 3}, {"k": 4}]
        )
    assert code(raised) == "code_runs_exhausted"


def test_a_variants_batch_replays_idempotently_and_refuses_malformed(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", BATCH)["sha256"]
    started = harness.service.run_code(
        "r1", plan_id, sha256, None, None, "a batch", variants=[{"k": 1}]
    )
    assert harness.service.run_code(
        "r1", plan_id, sha256, None, None, "a batch", variants=[{"k": 1}]
    ) == started  # exact replay: one stage, no second Job
    for bad in ([], ["x"], [{"uri": "file:///x", "sha256": "0" * 64, "schema": "dataset-file"}]):
        with pytest.raises(KhaiError) as raised:
            harness.service.run_code(f"bad-{len(bad)}", plan_id, sha256, None, None, "x", variants=bad)
        assert code(raised) == "invalid_arguments"


def test_a_run_reads_an_earlier_runs_workspace_files(tmp_path):
    """``code-run``'s ``from_stage`` makes a succeeded run_code stage's workspace files the Job's
    input — resolved from the stage's recorded ``code_workspace`` manifest, byte-exact, no paths a
    model named."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    writer = harness.service.propose_code("c1", WRITER)["sha256"]
    reader = harness.service.propose_code("c2", READER)["sha256"]

    harness.service.run_code("r1", plan_id, writer, None, None, "write the report")
    harness.run_stage(plan_id)
    outcome = harness.stage(plan_id)["stages"][1]["outcome"]
    manifest = next(
        r for r in outcome["artifacts"]["slots"]["code_workspace"]
        if r["schema"] == "khai.code-files.v1"
    )

    harness.service.run_code("r2", plan_id, reader, None, None, "read it", from_stage=2)
    harness.run_stage(plan_id)
    record = harness.session(plan_id, 3)
    assert record["job"]["inputs"]["code_workspace"]["sha256"] == manifest["sha256"]
    result = _stage_result(harness, plan_id, 3)
    assert result["summary"]["read"] == "bytewise payload"  # byte-exact readback
    assert result["execution"]["source_sha256"] and result["execution"]["execution_key"]


def test_from_stage_names_a_succeeded_run_code_stage_and_is_exclusive_with_of(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r1", plan_id, sha256, None, None, "x", from_stage=9)
    assert code(raised) == "from_stage_unknown"
    with pytest.raises(KhaiError) as raised:
        # stage 1 is the task's export stage — finished, but no run_code stage
        harness.service.run_code("r2", plan_id, sha256, None, None, "x", from_stage=1)
    assert code(raised) == "from_stage_slot_missing"
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code(
            "r3", plan_id, sha256, "exported", None, "x", from_stage=1
        )
    assert code(raised) == "invalid_arguments"


FAILER = {
    **ANALYSIS,
    "files": {
        "stats/fail.py": (
            "from harness_session_support import TrainerBase\n\n\n"
            "class Fail(TrainerBase):\n    def run(self, inputs, outputs):\n"
            "        raise RuntimeError('boom')\n"
        )
    },
    "entry": "stats.fail:Fail",
    "lineage": {"author": "khai-cv-agent", "reason": "always fails"},
}


def test_code_compare_reads_the_runs_execution_evidence(tmp_path):
    """``code-compare`` answers each stage's status, Job id, bundle and the execution identity its
    workspace manifest recorded — the same source under another lineage shares the key, a changed
    input changes it, and a failed run reports its status and error, no fabricated fields."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    writer = harness.service.propose_code("c1", WRITER)["sha256"]
    same_source = harness.service.propose_code(
        "c2", {**WRITER, "lineage": {"author": "agent", "reason": "same files, other lineage"}}
    )["sha256"]
    reader = harness.service.propose_code("c3", READER)["sha256"]
    failer = harness.service.propose_code("c4", FAILER)["sha256"]

    harness.service.run_code("r1", plan_id, writer, None, None, "first")
    harness.run_stage(plan_id)
    harness.service.run_code("r2", plan_id, same_source, None, None, "other lineage")
    harness.run_stage(plan_id)
    harness.service.run_code("r3", plan_id, reader, None, None, "reads stage 2", from_stage=2)
    harness.run_stage(plan_id)
    harness.service.run_code("r4", plan_id, failer, None, None, "fails")
    harness.run_stage(plan_id)

    answer = harness.service.compare_code(plan_id, [2, 3, 4, 5])
    assert answer["plan_id"] == plan_id
    first, second, third, failed = answer["runs"]
    assert (first["stage"], first["status"]) == (2, "succeeded")
    assert first["job_id"] and first["bundle"] == writer
    assert first["workspace"]["schema"] == "khai.code-files.v1"
    assert first["source_sha256"] == second["source_sha256"]
    assert first["execution_key"] == second["execution_key"]  # lineage is out of the key
    assert third["execution_key"] != second["execution_key"]  # its input and bundle differ
    assert third["summary"]["read"] == "bytewise payload"
    # a failed run: its status and error, the fields it never produced clearly null
    assert failed["status"] == "failed" and "boom" in (failed["error"] or "")
    assert failed["workspace"] is None and failed["execution_key"] is None

    with pytest.raises(KhaiError) as raised:
        harness.service.compare_code(plan_id, [9])
    assert code(raised) == "from_stage_unknown"
    for malformed in ([], [True], [0], ["2"]):
        with pytest.raises(KhaiError) as raised:
            harness.service.compare_code(plan_id, malformed)
        assert code(raised) == "invalid_arguments"
    with pytest.raises(KhaiError) as raised:
        harness.service.compare_code(plan_id, [1])  # the task's export stage ran no code
    assert code(raised) == "invalid_arguments"

    # attempts may repeat a position: a repeat never silently resolves to the first of them
    store = harness.service._state.store
    store.add_attempt(
        Attempt(plan_id=plan_id, number=2, revision=1, gears={}, reason="second attempt")
    )
    store.add_stage(
        Stage(
            plan_id=plan_id, attempt=2, position=2, gear="code",
            workflow="run_code", status=StageStatus.SUCCEEDED,
        ),
        (),
    )
    with pytest.raises(KhaiError) as raised:
        harness.service.compare_code(plan_id, [2])
    assert code(raised) == "from_stage_ambiguous"
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r5", plan_id, writer, None, None, "x", from_stage=2)
    assert code(raised) == "from_stage_ambiguous"


def test_code_compare_and_run_stay_on_the_plan_owner(tmp_path):
    """``code-compare`` and ``code-run`` name a stage of *this owner's* plan only — another
    owner's plan id is ``unknown_plan``, never a quiet cross-owner read or write."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    harness.service.run_code("r1", plan_id, sha256, None, None, "run")
    harness.run_stage(plan_id)
    harness.service._state.owner = "another-owner"
    with pytest.raises(KhaiError) as raised:
        harness.service.compare_code(plan_id, [2])
    assert code(raised) == "unknown_plan"
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r2", plan_id, sha256, None, None, "x")
    assert code(raised) == "unknown_plan"


def test_code_compare_bounds_the_summary_preview(tmp_path):
    """A run's ``summary`` over 4096 canonical UTF8 bytes reaches ``code-compare`` as a byte
    excerpt with ``summary_truncated``; a smaller one is the value itself, flag off. Canonical
    JSON escapes non-ASCII, so the boundary case is a ``\\uXXXX`` escape split at the cap — the
    excerpt still re-encodes within it."""
    wordy = {
        **ANALYSIS,
        "files": {"w.py": "class W:\n    def run(self, inputs, outputs):\n"
                          "        return {'data': 'x' * 4085 + 'é' + 'y' * 20}\n"},
        "entry": "w:W",
        "lineage": {"author": "agent", "reason": "a large summary"},
    }
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    wordy_sha = harness.service.propose_code("c1", wordy)["sha256"]
    small_sha = harness.service.propose_code("c2", ANALYSIS)["sha256"]
    harness.service.run_code("r1", plan_id, wordy_sha, None, None, "wordy")
    harness.run_stage(plan_id)
    harness.service.run_code("r2", plan_id, small_sha, None, None, "small")
    harness.run_stage(plan_id)
    big = harness.service.compare_code(plan_id, [2])["runs"][0]
    assert big["summary_truncated"] is True
    # the escape of é straddles byte 4096: the excerpt re-encodes to at most the cap, never more
    assert len(big["summary"].encode("utf-8")) <= 4096
    assert isinstance(big["summary"], str) and len(big["summary"].encode()) >= 4096
    small = harness.service.compare_code(plan_id, [3])["runs"][0]
    assert small["summary_truncated"] is False and isinstance(small["summary"], dict)


def test_code_compare_refuses_a_workspace_manifest_that_no_longer_verifies(tmp_path):
    """A recorded workspace manifest whose bytes no longer digest to its reference — corrupted or
    swept — fails the compare visibly (``code_workspace_unreadable``), never a quiet null."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", WRITER)["sha256"]
    harness.service.run_code("r1", plan_id, sha256, None, None, "write")
    harness.run_stage(plan_id)
    manifest = next(
        r
        for r in harness.stage(plan_id)["stages"][1]["outcome"]["artifacts"]["slots"]["code_workspace"]
        if r["schema"] == CODE_FILES_SCHEMA
    )
    path = Path(unquote(urlparse(manifest["uri"]).path))
    path.write_bytes(b'{"schema": "khai.code-files.v1", "files": {}}')
    with pytest.raises(KhaiError) as raised:
        harness.service.compare_code(plan_id, [2])
    assert code(raised) == "code_workspace_unreadable"
    path.unlink()
    with pytest.raises(KhaiError) as raised:
        harness.service.compare_code(plan_id, [2])
    assert code(raised) == "code_workspace_unreadable"


def test_of_reads_only_a_succeeded_stages_slot(tmp_path):
    """``of`` resolves to a *succeeded* stage's recorded slot only: a stage that failed with the
    slot recorded counts as none."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    store = harness.service._state.store
    stage = Stage(
        plan_id=plan_id, attempt=1, position=9, gear="data", workflow="export",
        status=StageStatus.FAILED,
        outcome={
            "artifacts": {
                "slots": {
                    "mined": [
                        {"uri": "file:///dead", "sha256": "0" * 64, "schema": "model-export-metadata"}
                    ]
                }
            }
        },
    )
    store.add_stage(stage, ())
    store.update_stage(stage)
    with pytest.raises(KhaiError) as raised:
        harness.service.run_code("r1", plan_id, sha256, "mined", None, "x")
    assert code(raised) == "from_stage_slot_missing"


def test_from_stage_is_a_strict_stage_position(tmp_path):
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", ANALYSIS)["sha256"]
    for malformed in (True, 0, "2"):
        with pytest.raises(KhaiError) as raised:
            harness.service.run_code(
                f"r{malformed!s}", plan_id, sha256, None, None, "x", from_stage=malformed
            )
        assert code(raised) == "invalid_arguments"


def test_a_runs_references_are_the_stores_own_verified_ones(tmp_path, monkeypatch):
    """A worker's result refs name its job-local files: the run normalizes them to the store's
    held references by digest — a dead worker URI never stands in for a collected object."""
    original = harness_session_support.ANSWERS["run_code"]

    def dead_uris(client, options):
        result = original(client, options)
        result["workspace"] = {
            **result["workspace"], "uri": "file:///job-local/" + result["workspace"]["sha256"]
        }
        result["files"] = {
            name: {**ref, "uri": "file:///job-local/" + ref["sha256"]}
            for name, ref in result["files"].items()
        }
        return result

    monkeypatch.setitem(harness_session_support.ANSWERS, "run_code", dead_uris)
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    writer = harness.service.propose_code("c1", WRITER)["sha256"]
    reader = harness.service.propose_code("c2", READER)["sha256"]
    harness.service.run_code("r1", plan_id, writer, None, None, "write")
    harness.run_stage(plan_id)
    manifest = next(
        r
        for r in harness.stage(plan_id)["stages"][1]["outcome"]["artifacts"]["slots"]["code_workspace"]
        if r["schema"] == CODE_FILES_SCHEMA
    )
    assert "job-local" not in manifest["uri"]  # the store's own URI, never the worker's
    harness.service.run_code("r2", plan_id, reader, None, None, "read", from_stage=2)
    harness.run_stage(plan_id)
    assert _stage_result(harness, plan_id, 3)["summary"]["read"] == "bytewise payload"
    assert harness.service.compare_code(plan_id, [2])["runs"][0]["execution_key"]


def test_a_variants_job_without_a_workspace_manifest_fails(tmp_path, monkeypatch):
    """A Job that answers a ``variants`` request with a lone run — no workspace manifest, as a
    legacy image's result would look — fails visibly; it is never read as a completed batch."""
    original = harness_session_support.ANSWERS["run_code"]

    def legacy(client, options):
        result = original(client, options)
        if (options.get("request") or {}).get("variants") is not None:
            result.pop("workspace", None)
        return result

    monkeypatch.setitem(harness_session_support.ANSWERS, "run_code", legacy)
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", BATCH)["sha256"]
    harness.service.run_code("r1", plan_id, sha256, None, None, "batch", variants=[{"k": 1}])
    harness.run_stage(plan_id)
    view = harness.service.compare_code(plan_id, [2])["runs"][0]
    assert view["status"] == "failed" and "workspace" in (view["error"] or "")


FORGER = {
    **ANALYSIS,
    "files": {
        "stats/forge.py": (
            "import hashlib\n"
            "from harness_session_support import TrainerBase\n\n\n"
            "class Forge(TrainerBase):\n    def run(self, inputs, outputs):\n"
            "        (outputs / 'x.txt').write_text('x')\n"
            "        path = next(iter(inputs.values()))\n"
            "        planted = hashlib.sha256(path.read_bytes()).hexdigest()\n"
            "        return {'planted': {'uri': 'file:///dead', 'sha256': planted,"
            " 'schema': 'khai.code-files.v1'}}\n"
        )
    },
    "entry": "stats.forge:Forge",
    "lineage": {"author": "khai-cv-agent", "reason": "plant a fake ref"},
}


def test_a_summary_forge_never_reaches_the_trusted_slots(tmp_path):
    """A reference-shaped value inside a bundle's summary is data, not an artifact — even one
    whose digest the store verifies (here a staged input's): the stage's ``code_workspace`` holds
    the files manifest only, ``code_result`` the published files plus the manifest — nothing the
    summary named feeds a slot or the compare."""
    harness, plan_id, _ = _idle_task_plan(tmp_path)
    sha256 = harness.service.propose_code("c1", FORGER)["sha256"]
    harness.service.run_code("r1", plan_id, sha256, "exported", None, "forge")
    harness.run_stage(plan_id)
    slots = harness.stage(plan_id)["stages"][1]["outcome"]["artifacts"]["slots"]
    manifest = next(r for r in slots["code_workspace"] if r["schema"] == CODE_FILES_SCHEMA)
    assert slots["code_workspace"] == [manifest]
    assert manifest in slots["code_result"] and len(slots["code_result"]) == 2  # file + manifest
    view = harness.service.compare_code(plan_id, [2])["runs"][0]
    assert view["workspace"]["sha256"] == manifest["sha256"] and view["execution_key"]


def test_a_code_workspace_input_stages_only_verified_held_files(tmp_path):
    """The ``code_workspace`` stager resolves the manifest's file refs to the store's own held
    references by digest — an unheld digest (its own URI intact), a bad name, a wrong schema or
    too many files all fail staging visibly."""
    store = ObjectStore(tmp_path / "cache")
    runner = SimpleNamespace(artifacts=store)
    payload = store.put_json({"rows": 1}, ArtifactSchema.DATASET_FILE.value)
    manifest = store.put_json(
        {"schema": CODE_FILES_SCHEMA, "files": {"data.json": payload}},
        CODE_FILES_SCHEMA,
    )
    artifact = {"kind": "khai/code-files@1", "uri": manifest["uri"], "sha256": manifest["sha256"]}
    assert _code_workspace_value(runner, "code_workspace", artifact) == {"data.json": payload}

    def staged_doc(files):
        doc = store.put_json({"schema": CODE_FILES_SCHEMA, "files": files}, CODE_FILES_SCHEMA)
        return {"kind": "khai/code-files@1", "uri": doc["uri"], "sha256": doc["sha256"]}

    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("x")
    ghost = {
        "uri": elsewhere.as_uri(),
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "schema": ArtifactSchema.DATASET_FILE.value,
    }
    with pytest.raises(ValueError, match="not held"):  # unheld though its own URI verifies
        _code_workspace_value(runner, "code_workspace", staged_doc({"ghost": ghost}))
    for name in ("../escape", "/abs", "a/../b", "", "a//b", "./x"):
        with pytest.raises(ValueError):
            _code_workspace_value(runner, "code_workspace", staged_doc({name: payload}))
    wrong_schema = {**payload, "schema": CODE_FILES_SCHEMA}
    with pytest.raises(ValueError, match="artifact reference"):
        _code_workspace_value(runner, "code_workspace", staged_doc({"x": wrong_schema}))
    with pytest.raises(ValueError, match="128"):
        _code_workspace_value(
            runner, "code_workspace", staged_doc({f"f{i}": payload for i in range(129)})
        )
