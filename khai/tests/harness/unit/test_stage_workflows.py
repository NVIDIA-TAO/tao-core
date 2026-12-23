# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's first stage runs the workflow its request names, each as a whole plan: drafted, created,
the stage run by the real first-stage session, finished by the plan supervisor's decision. The Jobs
are scripted (``harness_session_support``), so these show the plan, the session and the engine
agree on each workflow, not that its operations work (the system tier runs those).

``deft`` and ``quantize`` name a step that is not built (``augment``, ``fit``): their plans reach
the stage and it fails with that step's ``not_implemented`` reason.
"""


import pytest
from harness_session_support import (
    METRIC,
    START_METRICS,
    TRAINED_METRICS,
    TUNED_METRICS,
    SessionHarness,
    data,
    stage_request,
)
from harness_support import judgment

from khai.core.errors import KhaiError
from khai.harness.cv.offers import ImageRouting, Offers

KPI = {"objectives": [{"metric": METRIC, "target": 0.7}]}
POLICY = {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
DEPLOYMENT = {"device": "local", "runtime": "ort"}
OWN_WORKFLOW = {
    "id": "proxy_score",
    "version": 1,
    "title": "Score on the proxy set",
    "description": "Evaluate the checkpoint once.",
    "baseline": [{"step": "evaluate", "id": "baseline", "role": "proxy"}],
    "round": [],
    "rounds": 0,
}
STAGING = ["probe", "snapshot"]  # one role staged
DISJOINT = ["check_disjoint"]  # the session's check, then the graph's


def _run(tmp_path, task):
    """The harness, the plan and its status once the first stage ended."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(task)
    return harness, plan_id, harness.run_stage(plan_id)


def _stage(harness, plan_id):
    return harness.stage(plan_id)["stages"][0]


def _next_stage(status):
    """The plan supervisor's decision to run the gear that addresses the system next."""
    return {"judgment": judgment(status), "gear": "model_gear", "reason": "compress it"}


def _finish(harness, status, kind):
    """The plan supervisor's finish of the plan of ``status``, judging its latest stage."""
    decision = {"kind": kind, "reason": "the stage ended", "judgment": judgment(status)}
    if kind == "candidate_found":
        decision["candidate"] = {"attempt": 1, "stage": decision["judgment"]["stage"]}
    return harness.service.finish("finish-1", status["plan_id"], decision)


def test_a_train_plan_trains_once_and_ends_with_the_trained_checkpoint(tmp_path):
    task = stage_request("train", data=data("training", "proxy"), kpi=KPI)

    harness, plan_id, status = _run(tmp_path, task)

    stage = _stage(harness, plan_id)
    assert stage["status"] == "succeeded", stage["steps"]
    assert harness.session(plan_id)["spec"]["workflow"] == "train"
    # a training's steps are no gear's: the stage is named after its workflow
    assert (stage["stage"], stage["workflow"]) == ("train", "train")
    # the ``train`` step is laid out by its ``layout`` decision: one decide Job while the graph is built
    assert harness.site.ran == [*STAGING * 2, *DISJOINT * 2, "decide", "evaluate", "train", "evaluate"]
    assert status["attempts"][0]["stages"][0]["values"] == {"kpi": TRAINED_METRICS[METRIC]}
    assert "no_target" not in status
    assert stage["outcome"]["artifacts"]["checkpoint"] != harness.site.start["uri"]
    assert _finish(harness, status, "candidate_found")["status"] == "candidate_found"


def test_an_evaluate_plan_scores_the_checkpoint_and_ends_unmet(tmp_path):
    task = stage_request("evaluate", data=data("proxy"), kpi=KPI)

    harness, plan_id, status = _run(tmp_path, task)

    stage = _stage(harness, plan_id)
    assert stage["status"] == "succeeded", stage["steps"]
    assert harness.session(plan_id)["spec"]["workflow"] == "evaluate"
    assert harness.site.ran == [*STAGING, *DISJOINT * 2, "evaluate"]
    assert status["attempts"][0]["stages"][0]["values"] == {"kpi": START_METRICS[METRIC]}
    assert stage["outcome"]["signals"] == {}  # no gear-specific detail: the run result as it is
    assert _finish(harness, status, "exhausted")["status"] == "exhausted"


def test_a_stage_stages_only_the_roles_its_workflow_reads_or_accepts(tmp_path):
    """``evaluate`` reads the proxy and accepts a benchmark (kept apart from it); a mining pool
    the request also gives is not staged, and no embedding is checked."""
    task = stage_request("evaluate", data=data("proxy", "mining_pool", "benchmark"), kpi=KPI)

    harness, plan_id, _ = _run(tmp_path, task)

    assert _stage(harness, plan_id)["status"] == "succeeded"
    assert sorted(harness.session(plan_id)["spec"]["datasets"]) == ["benchmark", "proxy"]
    assert harness.site.ran == [*STAGING * 2, *DISJOINT * 2, "evaluate"]


def test_a_plan_runs_a_workflow_config_of_its_own(tmp_path):
    """The config travels in the session's job; the run spec pins it by its checksum."""
    task = stage_request(OWN_WORKFLOW, data=data("proxy"), kpi=KPI)

    harness, plan_id, status = _run(tmp_path, task)

    stage = _stage(harness, plan_id)
    assert stage["status"] == "succeeded", stage["steps"]
    spec = harness.session(plan_id)["spec"]
    assert (spec["workflow"], spec["gear"]) == ("proxy_score", "proxy_score")
    assert (spec["workflow_ref"]["id"], spec["workflow_ref"]["source"]) == ("proxy_score", "custom")
    assert harness.site.ran == [*STAGING, *DISJOINT * 2, "evaluate"]
    assert status["attempts"][0]["stages"][0]["values"] == {"kpi": START_METRICS[METRIC]}


def test_an_hpo_plan_runs_its_trials_and_keeps_the_best_one(tmp_path):
    """Trial 1 trains the default configuration and misses the KPI; trial 2's proposal reaches it,
    which ends the search: its checkpoint and hyperparameters are the stage's."""
    kpi = {"objectives": [{"metric": METRIC, "target": 0.82}]}
    task = stage_request("hpo", data=data("training", "proxy"), kpi=kpi, hpo={"trials": 3})

    harness, plan_id, status = _run(tmp_path, task)

    stage = _stage(harness, plan_id)
    assert stage["status"] == "succeeded", stage["steps"]
    spec = harness.session(plan_id)["spec"]
    assert (spec["workflow"], spec["gear"]) == ("hpo", "hpo_gear")
    [record] = status["attempts"][0]["stages"]  # one stage, named after the gear of its workflow
    assert (record["stage"], record["workflow"], stage["stage"]) == ("hpo_gear", "hpo", "hpo_gear")
    assert harness.service.plan_revisions(plan_id)["spec"]["gears"]["gear"] == "hpo_gear"
    trial = ["train", "evaluate"]
    # the gears' decisions are Jobs too: while the graph is built, two layout decides per declared
    # trial (its ``propose_trial`` step and its ``train`` step), then each round's proposal decide
    # before its train and evaluate
    assert harness.site.ran == [
        *STAGING * 2,
        *DISJOINT * 2,
        *["decide"] * 6,
        "evaluate",
        *(["decide", *trial] * 2),
    ]
    assert status["attempts"][0]["stages"][0]["values"] == {"kpi": TUNED_METRICS[METRIC]}
    kept = stage["outcome"]["artifacts"]["slots"]["hyperparameters"]
    values = harness.site.providers.artifacts.read_json(kept[0])
    assert set(values) and all(path.startswith("train.") for path in values)
    assert _finish(harness, status, "candidate_found")["status"] == "candidate_found"


def test_an_export_plan_runs_the_step_alone_and_idles_with_the_exported_model(tmp_path):
    """No KPI, no deployment and no dataset read: one export Job, and the plan — a task plan,
    no KPI target — idles; ``finish`` is an optimize command a task plan refuses
    (``not_an_optimize_plan``); ``close`` completes it."""
    task = stage_request({"step": "export"}, data=data("proxy"))

    harness, plan_id, status = _run(tmp_path, task)

    stage = _stage(harness, plan_id)
    assert stage["status"] == "succeeded", stage["steps"]
    spec = harness.session(plan_id)["spec"]
    assert (spec["workflow"], spec["gear"], spec["datasets"]) == ("step_export", "step_export", {})
    assert harness.site.ran == ["export"]
    assert (status["status"], status["next"]) == ("idle", "follow_up")
    exported = stage["outcome"]["artifacts"]["slots"]["exported"]
    assert sorted(reference["schema"] for reference in exported) == [
        "model-export-metadata",
        "model-onnx",
    ]
    with pytest.raises(KhaiError) as refused:
        _finish(harness, status, "candidate_found")
    assert refused.value.code == "not_an_optimize_plan"
    assert harness.service.close("close-1", plan_id, "the export is it")["status"] == "completed"
    assert harness.service.status(plan_id)["next"] == "done"


@pytest.mark.parametrize(
    ("task", "step"),
    [
        (
            stage_request(
                "deft",
                data=data("proxy", "mining_pool", "benchmark"),
                kpi=KPI,
                deployment=DEPLOYMENT,
                deft={},
            ),
            "augment",
        ),
        (stage_request("quantize", data=data("proxy", "calibration"), kpi=KPI), "fit"),
    ],
    ids=["deft", "quantize"],
)
def test_a_plan_whose_workflow_has_a_step_not_built_fails_at_the_stage_with_its_reason(
    tmp_path, task, step
):
    """Nothing is faked: the stage fails naming the step, before any model Job, and the plan ends
    exhausted."""
    harness, plan_id, status = _run(tmp_path, task)

    stage = _stage(harness, plan_id)
    assert stage["status"] == "failed"
    assert f"Step {step}" in stage["steps"][0]["error"]
    assert "is not built yet" in stage["steps"][0]["error"]
    assert stage["steps"][0]["error_code"] == "not_implemented"
    assert not {"evaluate", "train", "export"} & set(harness.site.ran)
    assert status["attempts"][0]["stages"][0]["values"] == {"kpi": None}
    assert _finish(harness, status, "exhausted")["status"] == "exhausted"


def test_a_finish_judges_the_latest_stage_even_without_a_target(tmp_path):
    """With no target every target is met, but the judgment must still name the latest stage."""
    harness, plan_id, status = _run(
        tmp_path, stage_request("evaluate", data=data("proxy"), kpi=KPI))
    decision = {
        "kind": "candidate_found",
        "reason": "evaluated",
        "judgment": {"attempt": 1, "stage": "another", "targets": {}},
        "candidate": {"attempt": 1, "stage": "evaluate"},
    }

    with pytest.raises(KhaiError) as refused:
        harness.service.finish("finish-1", plan_id, decision)

    assert refused.value.code == "judgment_mismatch"
    assert harness.service.status(plan_id)["next"] == "decide"


def test_a_system_guard_is_a_limit_to_meet_only_with_the_requests_deployment(tmp_path):
    """A training met its KPI and has a latency guard nothing measured, but no deployment to fit
    the model to: nothing is left for a gear to work on, and the refusal says why."""
    guard = {"task": "system", "metric": "latency_ms", "max": 20}
    task = stage_request("train", data=data("training", "proxy"), kpi={**KPI, "guards": [guard]})
    harness, plan_id, status = _run(tmp_path, task)
    assert status["attempts"][0]["stages"][0]["values"] == {
        "kpi": TRAINED_METRICS[METRIC],
        "latency": None,
    }

    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("next-stage-1", plan_id, _next_stage(status))

    assert refused.value.code == "nothing_unmet_for_gear"
    assert "deployment" in refused.value.message


def test_a_step_no_image_offers_is_refused_at_the_task_draft_not_at_the_stage(tmp_path):
    """The site's images describe no ``export`` operation: the draft names the step, and no plan
    exists to reach a stage."""
    document = {
        "operations": {name: 1 for name in ("predict", "train", "evaluate")},
        "capabilities": {"models": [], "stacks": {}},
    }
    offers = Offers.from_documents({"img": document}, ImageRouting("img", ("img",), {}))
    harness = SessionHarness(tmp_path, offers)
    task = stage_request({"step": "export"}, data=data("proxy"))

    with pytest.raises(KhaiError) as refused:
        harness.service.draft_task(task)

    assert refused.value.code == "invalid_task"
    assert list(refused.value.detail["issues"]) == [
        "<root>: Workflow step_export needs export (export), which no configured image offers",
        # the measured-KPI fill names the task's primary metric, which no image here can score
        "kpi/objectives/0: retrieval_map is a metric of embedding.retrieval.v1, which no"
        " described image registers a scorer for",
    ]
    assert harness.service.status()["plans"] == []
    assert harness.site.ran == []


def test_a_plan_without_a_target_is_a_task_plan_with_no_next_stage(tmp_path):
    """No KPI target or guard resolves ``loop`` to ``task``: a task plan's stage ends it into
    ``idle`` and the optimize commands — ``start_next_stage`` here — are refused
    ``not_an_optimize_plan``."""
    harness, plan_id, status = _run(tmp_path, stage_request({"step": "export"}, data=data("proxy")))

    assert status["status"] == "idle"
    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("next-stage-1", plan_id, _next_stage(status))

    assert refused.value.code == "not_an_optimize_plan"
