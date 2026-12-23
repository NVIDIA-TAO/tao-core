# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An attempt whose stages are all gear sessions, as in the production domain: the ports are
``loop.session.session_ports`` on the scripted site (``harness_session_support``), not the scripted
domain's recipe. The first stage is the plan's request's; the next one is the gear a ``next-stage``
decision names, run through the same session step and the same session class from the first
stage's checkpoint, with the workflow the stage names.

The Jobs are scripted and nothing is faked: tao-khai builds no fitter, so a model stage's
``compress`` or ``quantize`` reaches its run and fails there with the reason of its ``fit`` step.
"""

import pytest
from harness_session_support import METRIC, SPACE, START_METRICS, SessionHarness, data, stage_request
from harness_support import judgment

from khai.core.errors import KhaiError
from khai.harness.cv.loop.session import session_ports
from khai.harness.cv.recipes import SESSION_STAGE, GearSession
from khai.harness.cv.sessions.records import SESSIONS_DIR
from khai.harness.cv.sessions.sessions import GearSessions

DATA_GEAR, MODEL_GEAR = "data_gear", "model_gear"  # the fixture documents' gears: task, system
POLICY = {"embedding_space": SPACE, "top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
DEPLOYMENT = {"device": "local", "runtime": "ort"}
LATENCY_GUARD = {"task": "system", "metric": "latency_ms", "max": 20}
# The starting checkpoint already meets this target, so the data stage ends at its baseline check.
KPI = {"objectives": [{"metric": METRIC, "target": 0.3}], "guards": [LATENCY_GUARD]}
ROLES = ("proxy", "mining_pool", "benchmark", "calibration")


def _mining_task() -> dict:
    """A mining plan with a deployment and a latency limit; the policy answers its decisions."""
    return stage_request(
        "deft_mining",
        data=data(*ROLES),
        kpi=KPI,
        deployment=DEPLOYMENT,
        decisions={"answerer": "policy"},
        deft_mining={"embedding_space": POLICY["embedding_space"]},
    )


def _after_the_data_stage(tmp_path):
    """The harness, the plan and its status once its data stage ended."""
    harness = SessionHarness(tmp_path)
    plan_id = harness.start(_mining_task())
    return harness, plan_id, harness.run_stage(plan_id)


def _next_stage(status, **named) -> dict:
    """The plan supervisor's decision to run the gear that addresses the system next."""
    return {"judgment": judgment(status), "gear": MODEL_GEAR, "reason": "fit it", **named}


def test_every_stage_has_the_one_session_step_and_a_session_backend_of_its_name(tmp_path):
    ports = session_ports(SessionHarness(tmp_path).site)

    assert ports.first is ports.following
    assert ports.at(1).steps is ports.at(2).steps is SESSION_STAGE
    [step] = SESSION_STAGE
    assert isinstance(step, GearSession)
    backends = [ports.at(place).backends(name) for place, name in ((1, DATA_GEAR), (2, MODEL_GEAR))]
    assert [(type(backend), backend.gear) for backend in backends] == [
        (GearSessions, DATA_GEAR),
        (GearSessions, MODEL_GEAR),
    ]
    assert ports.at(2).backends(DATA_GEAR) is backends[0]  # one per stage name


def test_the_data_stage_ends_with_the_checkers_verdict_of_what_is_unmet(tmp_path):
    harness, plan_id, status = _after_the_data_stage(tmp_path)

    [stage] = status["attempts"][0]["stages"]
    assert (stage["stage"], stage["workflow"], stage["status"]) == (DATA_GEAR, "deft_mining", "succeeded")
    assert stage["values"] == {"kpi": START_METRICS[METRIC], "latency": None}
    # the status view's verdict is the concerns shape (``verdict_of``); the session record keeps
    # the checker's stored verdict as it gave it
    assert stage["verdict"]["met"] is False
    [unmet] = stage["verdict"]["unmet"]
    assert (unmet["metric"], unmet["concern"]) == ("latency_ms", "system")
    record = harness.session(plan_id)
    assert (record["job"]["gear"], record["spec"]["gear"]) == (DATA_GEAR, DATA_GEAR)
    stored = record["result"]["verdict"]
    assert (stored["branch"], stored["cause"]) == ("system_unmet", "kpi_target_reached")
    assert stored["unmet"] == {"objectives": [], "guards": ["latency_ms"]}


@pytest.mark.parametrize(
    ("named", "workflow", "settings"),
    [({}, "compress", {"deployment": DEPLOYMENT}), ({"workflow": "quantize"}, "quantize", {})],
    ids=["the-gears-own", "the-decisions"],
)
def test_a_model_stage_follows_the_data_stage_and_runs_the_workflow_it_names(
    tmp_path, named, workflow, settings
):
    """The model stage is the same step on the sessions of its own name: its request names the
    gear, the workflow of the decision (else the gear's own) and the data stage's checkpoint; its
    run spec is built and stamped with the gear, with the deployment as the setting of a workflow
    that declares one. The run then fails at the ``fit`` step, which tao-khai does not build."""
    harness, plan_id, status = _after_the_data_stage(tmp_path)
    ran = len(harness.site.ran)

    started = harness.service.start_next_stage("next-stage-1", plan_id, _next_stage(status, **named))

    assert (started["attempt"], started["stage"], started["revision"]) == (1, MODEL_GEAR, 2)
    status = harness.run_stage(plan_id)
    first, second = harness.stage(plan_id)["stages"]
    assert (second["stage"], second["workflow"], second["status"]) == (MODEL_GEAR, workflow, "failed")
    record = harness.session(plan_id, 2)
    job, spec = record["job"], record["spec"]
    assert (job["gear"], job["workflow"], job["revision"]) == (MODEL_GEAR, workflow, 2)
    assert job["checkpoint"] == first["outcome"]["artifacts"]["checkpoint"]
    assert (job["deployment"], job["output"]) == (DEPLOYMENT, f"{plan_id}/revision-2/{MODEL_GEAR}")
    assert (spec["gear"], spec["workflow"]) == (MODEL_GEAR, workflow)
    assert (job["settings"], spec["settings"]) == ({}, settings)
    [step] = second["steps"]
    assert (step["step"], step["error_code"]) == ("session", "not_implemented")
    assert "Step fit" in step["error"] and "is not built yet" in step["error"]
    assert "evaluate" not in harness.site.ran[ran:]  # staged and checked; no model Job ran
    sessions = harness.site.root / SESSIONS_DIR
    assert sorted(path.name for path in sessions.iterdir()) == [DATA_GEAR, MODEL_GEAR]
    assert (status["status"], status["next"]) == ("awaiting_decision", "decide")


def test_no_stage_follows_a_stage_that_failed(tmp_path):
    harness, plan_id, status = _after_the_data_stage(tmp_path)
    harness.service.start_next_stage("next-stage-1", plan_id, _next_stage(status))
    status = harness.run_stage(plan_id)

    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("next-stage-2", plan_id, _next_stage(status))

    assert refused.value.code == "stage_not_ready"  # the model stage failed: nothing to start from
