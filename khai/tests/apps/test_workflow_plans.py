# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway on a site that runs its plans as workflows: one plan from the first word of the user to its
results, the model of the plan supervisor, and when such a gateway does not start."""

import asyncio
import json
import logging
import sqlite3

import pytest
from container_support import fast_folder
from cv_plan_support import IMAGES
from cv_request_support import ANALYSIS, cv_request, write_site_data
from script_support import call, writes_the_next_file
from workflow_app_support import (
    VISION_URL,
    ModelServers,
    made_up,
    open_application,
    serve,
    settings,
    write_site,
)
from workflow_support import until

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.profiles import credential_name
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.loop.records import LoopStatus, Plan
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.planning.manager import AUTOMATIC_PREFIX

QUESTION, YES, PAST = "Where does my model fail?", "Yes, run it.", "What did my plans reach so far?"
SCORE = {"workflow": {"intent": {"evaluate": True}}}  # the quickest plan: it only scores the start model


@pytest.fixture
def work(tmp_path):
    """The working folder of a gateway whose plans run as workflows."""
    folder, clean = fast_folder(tmp_path)
    (folder / "models").mkdir()
    write_site_data(folder / "data")
    write_site(folder)
    yield folder
    clean()


# ---- what the agents do ------------------------------------------------------------------------------------
def intake(text):
    """Intake has a plan proposed, creates it once the user says yes, and passes on what KHAI says."""
    if text.startswith(AUTOMATIC_PREFIX):
        return text.removeprefix(AUTOMATIC_PREFIX).strip()
    if text == YES:
        made = yield from call("plan_approve", idempotency_key="approve-1")
        return f"The plan {made['plan_id']} waits for its turn."
    if text == PAST:
        found = yield from call("feedback_agent", question=text)
        return found["report"]
    proposed = yield from call("cv_agent", instruction="propose", intent=text)
    waiting = yield from call("plan_proposal")
    return f"{proposed['report']} {'Do you approve this plan?' if waiting['proposal'] else ''}".strip()


def cv_agent(request):
    """The CV agent proposes this request, or says why it cannot."""

    def script(text):
        assert json.loads(text)["intent"] == QUESTION
        draft = yield from call("task_draft", task=request)
        given = yield (
            "plan_propose",
            {"task": draft["task"], "digest": draft["digest"], "idempotency_key": "propose-1"},
        )
        return "It scores your model." if given.ok else given.failure.details["error"]["code"]

    return script


def supervisor(text):
    """The plan supervisor writes the workflow file of the plan and starts it."""
    return writes_the_next_file(json.loads(text)["plan_id"])


def feedback(text):
    """The Feedback agent looks at all plans of the gateway."""
    assert json.loads(text)["question"] == PAST
    found = yield from call("plan_search", sql="SELECT status, kpi_metric, kpi_value FROM plans")
    return json.dumps(found["rows"])


def models(request):
    """The language models of a gateway whose user wants this request."""
    return ModelServers(intake=intake, cv_agent=cv_agent(request), supervisor=supervisor, feedback=feedback)


# ---- one plan, from the chat to the results ----------------------------------------------------------------
def test_a_plan_from_the_first_word_of_the_user_to_its_results(work):
    """The user asks, sees the proposal and approves it. The plan supervisor writes the workflow, and the
    worker runs its steps. The user sees what a step waits for, and hears how the plan has ended."""
    servers = models(cv_request(work / "data", roles=("proxy",), kpi=None, deployment=None, **ANALYSIS))
    with serve(work, servers) as gateway:
        docker, image = gateway.worker.docker, IMAGES["pytorch"]
        docker.images.discard(image)  # the worker has to pull it first
        docker.registry[image] = None
        docker.may_pull.clear()

        shown = gateway.say(QUESTION)
        assert f"are configured to use vision at {VISION_URL}." in shown  # KHAI itself says this
        assert shown.endswith("It scores your model. Do you approve this plan?")
        assert gateway.progress() == []
        assert gateway.say(YES).endswith("waits for its turn.")

        def waiting():
            plans = gateway.progress()
            return [(plan, one) for plan in plans for one in plan.get("steps", ()) if "waiting_for" in one]

        [(plan, step)] = until(waiting, "a step waits for its image")
        assert (plan["status"], plan["stage"], plan["running"]) == ("running", "data", ["baseline"])
        assert (step["step"], step["waiting_for"]) == ("baseline", "its image, which the worker w1 pulls")
        docker.may_pull.set()

        started, ended = until(lambda: len(gateway.told()) == 2 and gateway.told(), "the plan has ended")
        delivery = work / "state" / "work" / plan["plan_id"] / "delivery"
        assert started.startswith(f"Plan {plan['plan_id']} was submitted for execution.")
        assert ended.startswith(
            f"Plan {plan['plan_id']} has ended, because every step has run. The model reaches retrieval_map"
            " 0.500 on the proxy set. The gap analysis found 2 groups of failures."
        )
        assert ended.endswith(f"The report and the other files are in the folder {delivery}.")
        assert "planning model: 6 calls" in (delivery / "report.md").read_text()
        assert gateway.progress() == []
        assert json.loads(gateway.say(PAST)) == [
            {"status": "completed", "kpi_metric": "retrieval_map", "kpi_value": 0.5}
        ]

        key = credential_name("DEFT", VISION_URL)
        given = [one["secrets"] for one in docker.programs.values() if one["secrets"]]
        assert given == [{key: "vision-key"}]  # only the gap analysis gets one
    chat = "Bearer chat-key"
    assert servers.keys == {
        "intake": chat,
        "cv_agent": chat,
        "feedback": chat,
        "supervisor": "Bearer vision-key",
    }


def test_the_user_sets_the_model_of_the_plan_supervisor_while_the_gateway_runs(work):
    """Without one, no plan can be proposed. An approved plan keeps the one that it was approved with."""
    servers = models(cv_request(work / "data", roles=("proxy",), kpi=None, deployment=None, **SCORE))
    without = {"KHAI_DEFT_MODEL": "", "KHAI_DEFT_BASE_URL": "", "KHAI_DEFT_API_KEY": ""}
    with serve(work, servers, **without) as gateway:

        def use(model):
            values = {"model": model, "base_url": VISION_URL, "api_key": "vision-key"}
            changed = gateway.api.put("/v1/config/deft", json=values)
            assert changed.status_code == 200, changed.text

        assert gateway.say(QUESTION) == "deft_not_configured"
        use("vision")
        assert gateway.say(QUESTION).endswith("Do you approve this plan?")
        gateway.say(YES)
        [plan] = until(gateway.progress, "the plan waits for its turn")
        use("another-model")
        ended = until(lambda: len(gateway.told()) == 2 and gateway.told()[1], "the plan has ended")
        assert ended.startswith(f"Plan {plan['plan_id']} has ended, because every step has run.")

        profiles = gateway.live.profiles
        assert profiles.current[0].deft.model == "another-model"
        assert profiles.for_plan(plan["plan_id"])[0].deft.model == "vision"


# ---- when a gateway does not start, and what it leaves -----------------------------------------------------
def test_the_start_line_names_the_folders_of_workflow_plans(work, caplog):
    caplog.set_level(logging.INFO, "khai.apps.bootstrap.factory")
    with made_up(work):
        application, _ = open_application(settings(work))
        asyncio.run(application.close_resources())
    [line] = [record.khai_event_fields for record in caplog.records if record.getMessage() == "gateway.paths"]
    named = ("cv_database", "plans", "jobs", "objects", "datasets", "models")
    assert {name: line[name].removeprefix(f"{work}/") for name in named} == {
        "cv_database": "state/plans.sqlite",
        "plans": "state/work",
        "jobs": "gears/steps",
        "objects": "gears/objects",
        "datasets": "data",
        "models": "models",
    }
    with pytest.raises(sqlite3.ProgrammingError):  # the database is closed
        application.cv_plans.store.plans()


def test_a_gateway_without_a_worker_listener_does_not_start(work):
    with made_up(work), pytest.raises(ValidationError) as refused:
        open_application(settings(work, KHAI_WORKER_LISTENER_ENABLED="false"))
    assert refused.value.code == "worker_listener_disabled"
    assert "KHAI_WORKER_LISTENER_ENABLED" in refused.value.message


def test_a_gateway_does_not_start_while_plans_run_the_other_way(work):
    """The user hears what to do, and nothing has changed for that plan."""
    (work / "state").mkdir()
    store = LoopStore(work / "state" / "loop.sqlite")
    spec = {"budget": {"gpu_hours": 1}}
    with store.transaction():
        store.add_plan(Plan("plan-1", spec, LoopStatus.RUNNING, reason="", created_at=1.0))
    with made_up(work):
        with pytest.raises(ConflictError) as refused:
            open_application(settings(work))
        assert refused.value.code == "unfinished_plans"
        assert 'Write "plans": "segments" in' in refused.value.message
        assert not (work / "state" / "plans.sqlite").exists()
        assert store.plan("plan-1").status is LoopStatus.RUNNING

        write_site(work, plans="segments")
        application, _ = open_application(settings(work))
        assert application.cv_plans is None
        asyncio.run(application.close_resources())
    store.close()


def test_a_gateway_that_cannot_start_closes_its_plans(work, monkeypatch):
    closed, close = [], CvPlans.close
    monkeypatch.setattr(CvPlans, "close", lambda plans: (closed.append(plans), close(plans)))
    monkeypatch.setattr(factory, "_log_paths", lambda *_: 1 / 0)
    with made_up(work), pytest.raises(ZeroDivisionError):
        open_application(settings(work))
    assert len(closed) == 1
