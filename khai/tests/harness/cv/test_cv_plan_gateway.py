# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a gateway puts its CV plans together (``CvPlans``): what the site's files say holds, a plan keeps the
servers that it was approved with, and a site that cannot run plans this way is refused at the start."""

import json
from dataclasses import replace

import pytest
from agent_support import Models, ScriptSandbox
from cv_gateway_support import site_config
from cv_plan_support import IMAGES, SERVERS
from cv_request_support import ANALYSIS
from plan_support import ANNA
from worker_image import OPEN_SERVER
from workflow_support import RTX, Workers, until, worker

from khai.core.errors import ValidationError
from khai.core.workflow.names import CommandKind, StepType
from khai.harness.cv.jobs import JOB_FOLDER
from khai.harness.cv.methods import VISION_MODEL
from khai.harness.cv.plan.gateway import CvPlans

WITHOUT_KEY = {"model": "another-model", "base_url": OPEN_SERVER, "api_key_env": "OTHER_KEY"}


# ---- the servers of a plan ---------------------------------------------------------------------------------
def test_a_plan_calls_the_servers_that_it_was_approved_with(cv_gateway):
    """The user changes the vision model between two plans, and the gateway starts again before either runs.
    The gateway has no key for the second server, so its worker does not ask for one."""
    gateway = cv_gateway()
    first = gateway.start(**ANALYSIS)
    gateway.site.servers.vlm_endpoint = WITHOUT_KEY
    second = gateway.start(**ANALYSIS)
    gateway.restart()

    called = []
    for plan_id in (first, second):
        assert gateway.finish(plan_id)["status"] == "completed"
        [run] = gateway.engine_store.runs(plan_id)
        job = json.loads((run.folder / "steps" / "gap" / JOB_FOLDER / "job.json").read_text())
        params = job["payload"]["options"]["methods"]["gap_analysis"]["params"]
        called.append((params["model"], params["base_url"]))
    known = SERVERS[VISION_MODEL]
    assert called == [(known.model, known.url), (WITHOUT_KEY["model"], WITHOUT_KEY["base_url"])]
    given = [one["secrets"] for one in gateway.site.docker().programs.values() if one["secrets"]]
    assert given == [{known.key: f"the value of {known.key}"}]


# ---- what the site's files say -----------------------------------------------------------------------------
def test_the_containers_and_the_folders_are_as_the_site_says(cv_gateway):
    gateway = cv_gateway(execution={"container_user": "1000:1000", "shm_size": "64g"})
    gateway.site.used = {"calls": 7, "input_tokens": 12_000, "output_tokens": 900}
    plan_id = gateway.start(**ANALYSIS)
    assert gateway.finish(plan_id)["status"] == "completed"

    containers = list(gateway.site.docker().profiles.values())
    assert {one.docker_options["user"] for one in containers} == {"1000:1000"}
    assert {one.docker_options["shm_size"] for one in containers} == {"64g"}
    assert {one.image for one in containers} == {IMAGES["pytorch"], IMAGES["data_services"]}
    seen = {mount.target: (mount.source, mount.read_only) for one in containers for mount in one.mounts}
    folder = gateway.site.folder
    assert seen["/khai/models"] == (str(folder / "models"), True)
    assert {target for target in seen if target.startswith("/khai/data")} == {
        "/khai/data/proxy",
        "/khai/data/vocab",
    }

    kept = {str(one.relative_to(folder)) for one in folder.rglob("*") if one.is_file()}
    assert {"state/plans.sqlite", "gears/files.sqlite", f"state/work/{plan_id}/plan.json"} <= kept
    assert not any("loop.sqlite" in one for one in kept)  # the database of plans that run as segments
    report = (gateway.parts.folder(plan_id) / "delivery" / "report.md").read_text()
    assert "planning model: 7 calls, 12,000 input and 900 output tokens" in report


def test_plans_go_on_by_themselves_once_the_driver_runs(cv_gateway):
    """The gateway needs nothing but this driver: the user approves, the supervisor gives the file."""
    gateway = cv_gateway()
    gateway.plans.driver.start()
    gateway.driven = True
    try:
        plan_id = gateway.start(**ANALYSIS)
        gateway.run(plan_id)
        until(lambda: gateway.status(plan_id) == "completed", "the plan ends")
    finally:
        gateway.plans.driver.stop(timeout=10)
    assert [event for event, _ in gateway.told(plan_id)][-1] == "ended"


# ---- agents of steps ---------------------------------------------------------------------------------------
def test_a_gateway_offers_agents_when_it_has_a_model_and_a_sandbox_for_them(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start()

    def offered():
        offer = gateway.plans.offer(plan_id)
        return StepType.AGENT in offer.runs, offer.sandboxes

    # a worker that makes sandboxes with GPUs may be away now: the compile step says when none is there
    assert offered() == (False, frozenset({"gpu"}))
    gateway.site.agents = Models(iter)
    assert offered() == (True, frozenset({"gpu"}))
    gateway.site.sandbox = ScriptSandbox(gateway.site.folder)
    assert offered() == (True, frozenset({"gateway", "gpu"}))
    # the step that needs the model says what is wrong with it. The plan can still be looked at
    gateway.site.agents.error = ValidationError("deft_profile_unavailable", "Its key is gone")
    assert offered() == (True, frozenset({"gateway", "gpu"}))


def test_an_agent_reads_the_sites_folders_and_nothing_that_is_closed(cv_gateway):
    gateway = cv_gateway()
    gateway.start()
    agents, folder = gateway.plans.agents, gateway.site.folder
    assert [one.source for one in agents.folders] == [folder / "data", folder / "models"]
    assert agents.way.jobs == folder / "gears" / "steps"
    assert agents.closed() == gateway.plans.closed_folders() != []


# ---- what an agent's script may not read -------------------------------------------------------------------
def test_test_sets_and_what_a_plan_scores_on_them_are_closed_to_scripts(cv_gateway):
    """The data stays closed when the plan has ended: the next one may be judged by it too."""
    gateway = cv_gateway()
    gateway.service.propose(ANNA, gateway.key(), gateway.task())
    assert gateway.plans.closed_folders() == []  # the user has approved nothing yet

    plan_id = gateway.start()
    test_set = str(gateway.site.data / "benchmark")
    assert gateway.plans.closed_folders() == [test_set]
    gateway.run(plan_id)
    steps = gateway.parts.folder(plan_id) / "1-data" / "steps"
    scores = {str(steps / name) for name in ("best-on-benchmark", "start-on-benchmark")}
    assert set(gateway.plans.closed_folders()) == {test_set, *scores}

    gateway.service.post_command(ANNA, gateway.key(), plan_id, CommandKind.STOP, "stop it")
    gateway.carry_on(plan_id)
    assert gateway.view(plan_id)["status"] == "stopped"
    assert gateway.plans.closed_folders() == [test_set]


# ---- refused at the start ----------------------------------------------------------------------------------
def without_gears(folder):
    """A configuration of the scripted tests."""
    return replace(site_config(folder), data_gear_root=None, gear_execution=None)


def without_stores(folder):
    """A site file without folders for data and models."""
    return site_config(folder, stores=False)


def with_a_time_for_each_model(folder):
    """Task defaults that give each model a time limit of its own."""
    defaults = folder / "defaults.json"
    defaults.write_text(json.dumps({"teacher": {"wall_clock_s": 3600}}))
    return replace(site_config(folder), defaults=defaults)


def with_a_number_of_gpus(folder):
    """A site file that says how many GPUs the workers have."""
    return site_config(folder, gpus=2)


@pytest.mark.parametrize(
    "configure, code, words",
    [
        (without_gears, "invalid_config", "need the data_gear section of the CV config"),
        (without_stores, "compute_mounts_need_stores", "Name them in {folder}/site.json, as its stores"),
        (with_a_time_for_each_model, "invalid_config", "Remove teacher.wall_clock_s from {folder}/defaults"),
        (with_a_number_of_gpus, "invalid_config", "Remove data_gear.gpus from {folder}/site.json"),
    ],
)
def test_a_site_that_cannot_run_plans_this_way_is_refused_at_the_start(tmp_path, configure, code, words):
    """Each of these settings would have no effect, or every plan would fail later."""
    config = configure(tmp_path)
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValidationError) as refused:
        CvPlans(config, Workers(worker("w1", RTX)), lambda: None, lambda: ())
    assert refused.value.code == code
    assert words.format(folder=tmp_path) in refused.value.message
    assert set(tmp_path.rglob("*")) == before
