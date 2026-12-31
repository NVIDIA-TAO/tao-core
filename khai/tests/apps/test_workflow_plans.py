# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway on a site that runs its plans as workflows: one plan from the first word of the user to its
results, the model of the plan supervisor, and when such a gateway does not start."""

import asyncio
import json
import logging
import re
import shlex
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest
import worker_image
from container_support import IMAGE, fast_folder
from cv_gateway_support import EXAMPLES, writes_the_next_file
from cv_plan_support import IMAGES
from cv_request_support import ANALYSIS, cv_request, image_answer, renamed, write_site_data
from old_plans_support import ANNAS, CARLS, leave_old_plans
from pipeline_support import ask, write_signs, write_skills
from script_support import call
from skill_support import with_own
from workflow_app_support import (
    VISION_URL,
    ModelServers,
    made_up,
    open_application,
    serve,
    settings,
    skills_in,
    write_site,
)
from workflow_support import until

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.profiles import credential_name
from khai.core.errors import ValidationError
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.planning.manager import AUTOMATIC_PREFIX
from khai.integrations.sandbox import confine

QUESTION, YES, PAST = "Where does my model fail?", "Yes, run it.", "What did my plans reach so far?"
HOW_GOOD, MORE = "How good is my model?", "Go on from {} and find out where the model fails."
BETTER = "Make my model better."
CHECKED = "Make my model better. Check the captions of the mined rows with label-check."
SIGNS = "Learn to read my signs."
WORK = ("train", "read", "score")  # the steps of that pipeline, and what its program calls them
SCORE = {"workflow": {"intent": {"evaluate": True}}}  # the quickest plan: it only scores the start model


@pytest.fixture
def work(tmp_path):
    """The working folder of a gateway with plans."""
    folder, clean = fast_folder(tmp_path)
    (folder / "models").mkdir()
    write_site_data(folder / "data")
    write_site(folder)
    yield folder
    clean()


# ---- what the agents do ------------------------------------------------------------------------------------
def intake(text):
    """Intake has a plan proposed, shows it with its limits, creates it once the user says yes, and passes on
    what KHAI says."""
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
    if waiting["proposal"] is None:
        return proposed["report"]
    limits = waiting["proposal"]["summary"]["execution_disclosure"]
    return f"{limits} {proposed['report']} Do you approve this plan?"


def cv_agent(request):
    """The CV agent proposes this request, or says why it cannot."""

    def script(text):
        assert json.loads(text)["intent"] in (QUESTION, HOW_GOOD, BETTER, CHECKED, SIGNS)
        draft = yield from call("task_draft", task=request)
        given = yield (
            "plan_propose",
            {"task": draft["task"], "digest": draft["digest"], "idempotency_key": "propose-1"},
        )
        return "It scores your model." if given.ok else given.failure.details["error"]["code"]

    return script


def checks_captions(request):
    """The CV agent finds the site's own step in the catalog, and asks for it."""

    def script(text):
        [step] = (yield from call("catalog"))["planning"]["extra_steps"]
        assert (step["uses"], "why_not" in step) == ("label-check", False)
        own = {"uses": step["uses"], "purpose": "Check the captions of the mined rows"}
        return (yield from cv_agent({**request, "extra_steps": [own]})(text))

    return script


def finds_a_pipeline(request):
    """The CV agent finds the site's own pipeline in the catalog, and asks for it."""

    def script(text):
        [row] = (yield from call("catalog"))["planning"]["pipelines"]
        assert (row["pipeline"], "why_not" in row) == (request["pipeline"], False)
        return (yield from cv_agent(request)(text))

    return script


def analyses_too(text):
    """The CV agent reads the ended plan that the request names, and proposes one that goes on from it."""
    before = re.search("plan-[0-9a-f]{12}", json.loads(text)["intent"]).group()
    read = yield from call("task_draft", task={}, continues=before)
    assert read["summary"]["continues"]["finished_steps"] == 1
    draft = yield from call("task_draft", task=ANALYSIS, continues=before)
    arguments = {"task": ANALYSIS, "continues": before, "digest": draft["digest"]}
    yield from call("plan_propose", **arguments, idempotency_key="propose-1")
    return "It also finds out where your model fails."


def cannot_go_on(text):
    """The CV agent hears that no plan can go on from the one that the request names."""
    before = re.search(r"plan-\w+", json.loads(text)["intent"]).group()
    error = (yield "task_draft", {"task": {}, "continues": before}).failure.details["error"]
    return f"{error['code']}: {error['details']['report']}"


def supervisor(text):
    """The plan supervisor writes the workflow file of the plan and starts it."""
    return writes_the_next_file(json.loads(text)["plan_id"])


def reviewer(text):
    """The agent of the step ``review`` counts with the script of its skill, and allows 8 rows for each failed
    query."""
    task = json.loads(text)
    files = [task["inputs"][name]["file"] for name in ("gaps", "routing", "best")]
    command = ["python3", task["skill_files"]["scripts/failures.py"], *files]
    printed = yield from call("exec_bash", script=shlex.join(command))
    counted = json.loads(printed["stdout"])
    note = f"{counted['to_mine']} failed queries, so 8 rows for each."
    yield "submit_result", {"max_samples": counted["max_samples"]["8"], "note": note}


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
        created = gateway.say(YES)
        assert created.endswith("waits for its turn.")

        def waiting():
            plans = gateway.progress()
            return [(plan, one) for plan in plans for one in plan.get("steps", ()) if image in one.get("waiting_for", "")]

        [(plan, step)] = until(waiting, "a step waits for its image")
        # KHAI itself names the plan, whatever a model writes
        assert created.startswith(f"Plan {plan['plan_id']} was created: queued for execution.\n\n")
        record = json.loads((work / "state" / "work" / plan["plan_id"] / "plan.json").read_text())
        assert [prompt["text"] for prompt in record["user_prompts"]] == [QUESTION, YES]
        assert (plan["status"], plan["stage"], plan["running"]) == ("running", "data", [])
        assert step["waiting_for"] == f"the image {image}, which KHAI pulls on the worker w1"
        assert not docker.programs  # no step starts before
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


def test_a_new_plan_goes_on_from_one_that_another_conversation_has_made(work):
    """The user knows the ended plan by its id. The new one does not score the model a second time."""

    def ended(gateway):
        """What the user hears when the plan of a conversation has ended."""
        return until(lambda: len(gateway.told()) == 2 and gateway.told(), "the plan has ended")[1]

    servers = models(cv_request(work / "data", roles=("proxy",), kpi=None, deployment=None, **SCORE))
    with serve(work, servers) as gateway:
        gateway.say(HOW_GOOD)
        first = re.search("plan-[0-9a-f]{12}", gateway.say(YES)).group()
        assert ended(gateway).startswith(f"Plan {first} has ended, because every step has run.")

        servers.scripts["cv_agent"] = analyses_too
        other = replace(gateway)
        shown = other.say(MORE.format(first))
        assert f"This new plan goes on from plan {first}, which has ended: " in shown
        assert "- Not done again: up to 1 finished step (" in shown
        assert "- Different from that plan: " in shown
        second = re.search("plan-[0-9a-f]{12}", other.say(YES)).group()
        told = ended(other)
        assert f"Finished steps that were not done again: 1 of {first} (" in told
        assert "The gap analysis found 2 groups of failures." in told
        assert gateway.progress() == other.progress() == []
        jobs = [one["spec"].argv[3] for one in gateway.worker.docker.programs.values()]
        ran = re.findall(r"/(plan-[0-9a-f]{12})-1-data\.(\w+)\.", " ".join(jobs))
        # the images are read again, because the user may have changed them
        assert ran == [(first, "proxy"), (first, "baseline"), (second, "proxy"), (second, "gap")]


def test_a_site_still_shows_the_plans_that_an_earlier_version_ran(work):
    """The same conversation lists them, and the search finds them. No new plan goes on from one of them. One
    that had not ended is over now, and the user hears why."""
    session = "11111111-2222-4333-8444-555555555555"
    with made_up(work):
        application, _ = open_application(settings(work))
        asyncio.run(application.sessions.create(session))
        asyncio.run(application.close_resources())
    leave_old_plans(work, {ANNAS: session, CARLS: session})
    report = work / "state" / "work" / ANNAS / "delivery" / "report.md"

    mine = "Which plans do I have?"

    def lists(text):
        if text != mine:
            return (yield from intake(text))
        plans = (yield from call("status"))["plans"]
        return " | ".join(f"{one['plan_id']} {one['status']}: {one['reason']}" for one in plans)

    servers = models({})
    servers.scripts.update(intake=lists, cv_agent=cannot_go_on)
    with serve(work, servers) as gateway:
        gateway.session = session
        assert gateway.say(mine) == (
            f"{ANNAS} exhausted: it is over | {CARLS} stopped: KHAI was updated while the plan was running"
        )
        assert gateway.progress() == []
        found = json.loads(gateway.say(PAST))
        assert sorted(one["status"] for one in found) == ["exhausted", "exhausted", "stopped"]
        assert gateway.say(MORE.format(ANNAS)) == f"old_plan: {report}"


def test_a_site_adds_a_step_of_its_own(work):
    """The admin copies the example into the folder with the skills, and writes its image in the front matter
    of ``data-gear``. The CV agent finds it in the catalog, and the plan supervisor reads in its skill where it
    goes."""
    skills = with_own(work / "skills", [EXAMPLES], images={"label_check": IMAGE})
    pool = work / "data" / "mining_pool" / worker_image.MANIFEST
    rows = [{**json.loads(line), "caption": "a black hat"} for line in pool.read_text().splitlines()]
    rows[0]["caption"] = "hat"  # the example wants two words
    pool.write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    one_round = {"roles": ("proxy", "mining_pool"), "deft_mining": {"iterations": 1}}
    request = cv_request(work / "data", **one_round)
    servers = models(request)
    servers.scripts["cv_agent"] = checks_captions(request)
    with skills_in(skills), serve(work, servers) as gateway:
        assert (
            'It also runs label-check, a step that this site has added: "Check the captions of the mined rows"'
            " (min_score 0.25; 1 GPU)."
        ) in gateway.say(CHECKED)
        plan_id = re.search("plan-[0-9a-f]{12}", gateway.say(YES)).group()
        told = until(lambda: len(gateway.told()) == 3 and gateway.told(), "the plan has ended")
        assert "round 1 of 1 has trained a model on 2 rows" in told[1]
        report = (work / "state" / "work" / plan_id / "delivery" / "report.md").read_text()
        assert "\n  - r1: selection: rows 2; report: removed 1, rows 3, scored_with " in report
        images = [one["spec"].image for one in gateway.worker.docker.programs.values()]
        assert images.count(IMAGE) == 1


def test_a_site_adds_a_pipeline_of_its_own(work):
    """The admin copies the pipeline and its steps into the folder with the skills. The user asks for it, sees
    what it does, and hears what it has made."""
    skills = with_own(work / "skills", [write_skills(work / "my-skills")])
    request = ask(write_signs(work / "data"))
    servers = models(request)
    servers.scripts["cv_agent"] = finds_a_pipeline(request)
    with skills_in(skills), serve(work, servers) as gateway:
        shown = gateway.say(SIGNS)
        steps = "Its steps are train, read and score."
        assert steps in shown
        assert "DEFT" not in shown  # it is none, and it makes no synthetic data
        plan_id = re.search("plan-[0-9a-f]{12}", gateway.say(YES)).group()
        started, ended = until(lambda: len(gateway.told()) == 2 and gateway.told(), "the plan has ended")
        assert started.startswith(f"Plan {plan_id} was submitted for execution.")
        assert started.endswith(f"{steps} The workers pull {IMAGE}.")
        assert ended.startswith(f"Plan {plan_id} has ended: every step has run.")
        assert "- scores: accuracy 0.667, signs 6 (all of it: results/scores.json)" in ended.splitlines()
        assert json.loads(gateway.say(PAST)) == [
            {"status": "completed", "kpi_metric": None, "kpi_value": None}
        ]
        programs = [one["spec"] for one in gateway.worker.docker.programs.values()]
        assert [(one.image, next(arg for arg in one.argv if arg in WORK)) for one in programs] == [
            (IMAGE, work) for work in WORK
        ]


def test_a_site_adds_a_model_of_its_own(work):
    """The admin names the model and its image in the front matter of ``data-gear``. The gateway asks the image by
    itself, and from then on the user can have plans with the model."""
    model, image = "our-retrieval", f"registry.example/large@sha256:{'b' * 64}"
    skills = with_own(work / "skills", images={"ours": image}, models={model: "ours"})
    servers = models(cv_request(work / "data", roles=("proxy",), kpi=None, model={"id": model}, **SCORE))
    answers, options = {image: image_answer(renamed(model))}, {"KHAI_CV_KNOWLEDGE": "true"}
    with skills_in(skills), serve(work, servers, answers=answers, **options) as gateway:
        until(lambda: not gateway.plans.models.waiting(), "the image has said what its model is like")
        assert gateway.say(HOW_GOOD).endswith("It scores your model. Do you approve this plan?")
        plan_id = re.search("plan-[0-9a-f]{12}", gateway.say(YES)).group()
        until(lambda: len(gateway.told()) == 2, "the plan has ended")
        ran = {profile.image for profile in gateway.worker.docker.profiles.values()}
        assert ran == {image, IMAGES["data_services"]}  # and not KHAI's own image for models
    assert (work / "state" / "work" / plan_id / "delivery" / "report.json").exists()

    with skills_in(skills), made_up(work):  # the next time, the gateway knows the model from the start
        application, _ = open_application(settings(work, **options))
        asyncio.run(application.close_resources())
    with closing(sqlite3.connect(work / "sessions.db")) as sessions:
        assert (model,) in sessions.execute("SELECT model FROM knowledge_records").fetchall()


@pytest.mark.skipif(not confine.supported(), reason="no Landlock: a gateway runs no scripts")
def test_an_agent_decides_how_many_rows_a_round_mines(work, monkeypatch):
    """The user reads before the approval that it may do so. It has the model of the plan supervisor, and
    counts in a sandbox of its own, which is gone when it has answered."""
    monkeypatch.setattr(tempfile, "tempdir", str(work))  # where the scripts have their folders
    one_round = {"roles": ("proxy", "mining_pool"), "deft_mining": {"iterations": 1}}
    servers = models(cv_request(work / "data", **one_round))
    servers.scripts["step"] = reviewer
    with serve(work, servers, KHAI_DEPLOY_MODE="openshell") as gateway:
        assert "Before a round mines, an agent looks at the failures." in gateway.say(BETTER)
        plan_id = re.search("plan-[0-9a-f]{12}", gateway.say(YES)).group()
        told = until(lambda: len(gateway.told()) == 3 and gateway.told(), "the plan has ended")
        assert "round 1 of 1 has trained a model on 12 rows" in told[1]  # without the agent: on 3
        report = (work / "state" / "work" / plan_id / "delivery" / "report.md").read_text()
        assert "- r1: at most 500 rows. 3 failed queries, so 8 rows for each." in report.splitlines()
        assert "planning model: 8 calls" in report  # 2 of them by this agent, as the report says:
        assert "(llm.call events tagged with the plan: the plan supervisor, the agents of its steps" in report
        [own] = (work / "khai-exec").iterdir()
        assert list(own.iterdir()) == []
    assert servers.keys["step"] == servers.keys["supervisor"] == "Bearer vision-key"


@pytest.mark.skipif(not confine.supported(), reason="no Landlock: a gateway runs no scripts")
def test_no_script_of_an_agent_reads_the_test_set_of_a_plan(work, monkeypatch):
    """The user names two folders, and the agent may look into both. Once a plan is judged by one of them, no
    script reads it any more, so that nobody can choose by it."""
    monkeypatch.setattr(tempfile, "tempdir", str(work))  # where the scripts have their folders
    look = "What is in my files?"

    def looks(text):
        if text != look:
            return (yield from intake(text))
        read = f"cd {work}/data; for role in proxy benchmark; do cat $role/*.jsonl > /dev/null && echo $role; done"
        ran = yield from call("exec_bash", script=read)
        return f"{ran['stdout'].split()} {ran['stderr'].count('Permission denied')}"

    roles = ("proxy", "benchmark")
    servers = models(cv_request(work / "data", roles=roles, kpi=None, deployment=None, **SCORE))
    servers.scripts["intake"] = looks
    with serve(work, servers, KHAI_DEPLOY_MODE="openshell") as gateway:
        gateway.say(HOW_GOOD)
        assert gateway.say(look) == "['proxy', 'benchmark'] 0"
        gateway.say(YES)
        assert gateway.say(look) == "['proxy'] 1"


@pytest.mark.skipif(not confine.supported(), reason="no Landlock: a gateway runs no scripts")
def test_the_agents_of_steps_have_the_supervisors_model_and_the_gateways_sandbox(work):
    with made_up(work):
        application, _ = open_application(settings(work, KHAI_DEPLOY_MODE="openshell"))
        agents = application.cv_plans.agents
        assert agents.model("plan-1").config.model.name == "vision"
        assert agents.sandbox() is application.sandbox and application.sandbox is not None
        asyncio.run(application.close_resources())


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
        of_steps = gateway.plans.agents.model  # what the agents of its steps would get
        names = [of_steps(one).config.model.name for one in (plan["plan_id"], "plan-new")]
        assert names == ["vision", "another-model"]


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


@pytest.mark.parametrize("credential", ["Basic dGVzdA==", ""])
def test_the_gateway_gives_a_worker_the_trace_credential_only_when_it_has_one(work, credential):
    traced = {
        "KHAI_NEMO_RELAY": "true",
        "KHAI_NEMO_RELAY_OTLP_ENDPOINT": "http://127.0.0.1:9/v1/traces",
        "AURA_OTLP_AUTHORIZATION": credential,
    }
    with made_up(work), patch.object(factory._RelayTracing, "start", AsyncMock()):
        application, _ = open_application(settings(work, **traced))
        asyncio.run(application.close_resources())
    assert ("AURA_OTLP_AUTHORIZATION" in application.worker_listener.site_credentials) is bool(credential)
    assert (application.cv_plans._tracing is not None) is bool(credential)


def test_a_gateway_without_a_worker_listener_does_not_start(work):
    with made_up(work), pytest.raises(ValidationError) as refused:
        open_application(settings(work, KHAI_WORKER_LISTENER_ENABLED="false"))
    assert refused.value.code == "worker_listener_disabled"
    assert "KHAI_WORKER_LISTENER_ENABLED" in refused.value.message


def test_a_site_cannot_keep_its_skills_where_the_scripts_of_agents_may_change_them(work):
    skills = with_own(work / "derived" / "skills")
    with skills_in(skills), made_up(work), pytest.raises(ValidationError) as refused:
        open_application(settings(work))
    assert refused.value.code == "invalid_config"
    assert "agents' scripts may change what is in" in refused.value.message


def test_a_gateway_that_cannot_start_closes_its_plans(work, monkeypatch):
    closed, close = [], CvPlans.close
    monkeypatch.setattr(CvPlans, "close", lambda plans: (closed.append(plans), close(plans)))
    monkeypatch.setattr(factory, "_log_paths", lambda *_: 1 / 0)
    with made_up(work), pytest.raises(ZeroDivisionError):
        open_application(settings(work))
    assert len(closed) == 1
