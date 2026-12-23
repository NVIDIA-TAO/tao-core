# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan attempt is a list of stages of any gear, on the scripted site.

The first stage is the gear and workflow of the plan's request; each later one is a gear the plan
supervisor chose with ``next-stage`` for what the stage before it left unmet. The toy gears here
exist only as describe documents (``toy_document``): no file under ``khai/harness`` names them, and
the same code runs one as a second stage and another as a third.
"""

import contextlib
import copy
import json
from pathlib import Path

import pytest
from describe_fixtures import IMAGES, documents
from harness_support import (
    BINDINGS,
    LATENCY_GUARD,
    MODEL_B,
    PROFILE,
    SCENARIO,
    TEACHER_B,
    Harness,
    judgment,
    scenario,
    task,
)

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import BudgetExceeded, ConflictError, KhaiError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.execution.fake import ScriptedSessions
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.registries.packaged import task_profiles
from khai.harness.cv.registries.tasks import TaskRegistry
from khai.harness.cv.registries.workflows import default_workflows

FIRST_GEAR = "data_gear"  # the gear the fixture documents file the request's workflow's steps under
SYSTEM_GEAR = "model_gear"  # the gear of the fixture documents that addresses the system
TASK_GEAR = "hpo_gear"  # a gear of the fixture documents that addresses the task
MEMORY_GUARD = {"task": "system", "metric": "memory_mb", "max": 512}
# Teacher B meets accuracy and misses latency (the scripted first stage); the scripted later stage
# then meets latency, and misses a memory limit when the plan has one.
FITTED = {"student": "student-s", "metrics": {"miou": 0.91, "latency_ms": 24.0, "memory_mb": 900.0}}


def toy_document(name: str, addresses: list[str], has_workflow: bool = True) -> dict:
    """The describe document of a toy gear ``name``: its ``gear.yaml`` (what it addresses, its
    workflow unless ``has_workflow`` is false, its guide), one step and the workflow that runs it."""
    step = {
        "kind": "checker",
        "operation": None,
        "summary": f"The one step of {name}.",
        "options": {"pool": {"type": "role", "default": "proxy"}},
        "roles": ["pool"],
        "build": [
            {
                "component": "inspect.pool.remaining",
                "request": {"schema_version": 1, "pool": {"$dataset": {"$option": "pool"}}, "exclude": []},
            }
        ],
    }
    workflow = {
        "id": f"{name}_flow",
        "version": 1,
        "title": f"{name} flow",
        "description": f"Run the step of {name}.",
        "baseline": [],
        "round": [],
        "rounds": 0,
        "final": [{"step": f"{name}_step"}],
    }
    gear = {
        "name": name,
        "title": name,
        "decisions": {},
        "addresses": addresses,
        "guide": f"{name} works on {' and '.join(addresses)} limits.",
    }
    if has_workflow:
        gear["workflow"] = workflow["id"]
    entry = {"gear": gear, "steps": {f"{name}_step": step}, "workflows": {workflow["id"]: workflow}}
    return {"schema_version": 1, "capabilities": {"gears": {name: entry}}}


def _offers(**toys) -> Offers:
    """The offers of a site whose images are the describe fixtures plus one image per toy gear
    (``name=addresses``, or ``name=(addresses, has_workflow)``)."""
    described = {name: documents()[name] for name in IMAGES}
    described.update(
        {
            name: toy_document(name, *value) if isinstance(value, tuple) else toy_document(name, value)
            for name, value in toys.items()
        }
    )
    return Offers.from_documents(described, ImageRouting(IMAGES[0], tuple(described), {}))


def _task_only_offers() -> Offers:
    """The describe fixtures as a site none of whose gears addresses the system."""
    described = copy.deepcopy(documents())
    for document in described.values():
        for entry in document["capabilities"].get("gears", {}).values():
            if entry.get("gear") and "system" in entry["gear"].get("addresses", []):
                entry["gear"]["addresses"] = []
    return Offers.from_documents(described, ImageRouting(IMAGES[0], IMAGES, {}))


@contextlib.contextmanager
def stages_harness(root: Path, offers: Offers, script: dict | None = None, tasks=None):
    """A scripted-site harness whose site offers the gears of ``offers``, with their declarations
    installed for the block (as ``load_site`` installs a site's)."""
    root.mkdir(exist_ok=True)
    with install_declarations(offers.declarations()):
        defaults = load_cv_defaults()
        models = ModelRegistry(catalog_specs(), defaults=defaults)
        bindings = BindingCatalog(models, copy.deepcopy(BINDINGS), defaults=defaults)
        workflows = default_workflows(offers)
        options = {"tasks": tasks} if tasks is not None else {}
        context = CvContext(
            bindings, workflows=workflows, defaults=defaults, offers=offers, **options
        )
        yield Harness(root, script or SCENARIO, context)


def _limited(*guards: dict) -> dict:
    """The fixture task on teacher B alone, with these deployment limits."""
    kpi = {"objectives": [{"metric": "miou", "target": 0.9}], "guards": list(guards)}
    return task(model={"id": TEACHER_B}, kpi=kpi)


def _next_stage(harness, plan_id, gear, **more):
    """The plan supervisor's ``next-stage`` decision on the plan's latest stage."""
    status = harness.service.status(plan_id)
    decision = {"judgment": judgment(status), "gear": gear, "reason": "work on what is unmet", **more}
    key = f"next-stage-{gear}-{len(status['attempts'][-1]['stages'])}"
    return harness.service.start_next_stage(key, plan_id, decision)


def _stages(harness, plan_id) -> list[dict]:
    return harness.service.status(plan_id)["attempts"][-1]["stages"]


def test_approved_methods_survive_a_gear_change_and_restart(tmp_path):
    offers = _offers(toy_fit=["system"])
    requested = {**_limited(LATENCY_GUARD),
                 "methods": {"measure": {"name": "trt_latency", "params": {"timed_runs": 7}}}}
    with stages_harness(tmp_path, offers) as harness:
        plan_id = _waiting(harness, requested)
        _next_stage(harness, plan_id, "toy_fit")
        decision = harness.service.plan_revisions(plan_id)["spec"]["decision"]
        assert decision["settings"]["methods"]["measure"]["params"]["timed_runs"] == 7
    with stages_harness(tmp_path, offers) as restarted:
        decision = restarted.service.plan_revisions(plan_id)["spec"]["decision"]
        assert decision["settings"]["methods"]["measure"]["params"]["timed_runs"] == 7


def test_replan_method_change_does_not_keep_previous_algorithm_parameters(tmp_path):
    with stages_harness(tmp_path, _offers()) as harness:
        requested = {**_limited(LATENCY_GUARD),
                     "methods": {"measure": {"name": "trt_latency", "params": {"timed_runs": 7}}}}
        plan_id = harness.create(requested)
        replaced = harness.service.replan(
            "switch-method", plan_id, {"methods": {"measure": {"name": "local_gpu"}}}, "checkpoint timing",
        )
        new = harness.service.plan_revisions(replaced["plan_id"])["spec"]["source_task"]["methods"]["measure"]
        assert new["name"] == "local_gpu" and "combine" not in new["params"]


def _waiting(harness, value: dict) -> str:
    """A started plan of ``value`` whose first stage ended."""
    plan_id = harness.create(value)
    harness.reconcile_until_decision(plan_id)
    return plan_id


def _refused(harness, plan_id, gear, **more) -> KhaiError:
    with pytest.raises(KhaiError) as refused:
        _next_stage(harness, plan_id, gear, **more)
    assert harness.service.status(plan_id)["status"] == "awaiting_decision"  # nothing changed
    return refused.value


# ---- a gear that exists only as a document runs as a stage


def test_a_toy_gear_runs_as_the_second_stage_after_a_system_unmet_verdict(tmp_path):
    offers = _offers(toy_fit=["system"])
    with stages_harness(tmp_path, offers, scenario(sessions={TEACHER_B: FITTED})) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))
        [first] = _stages(harness, plan_id)
        assert (first["stage"], first["workflow"]) == (FIRST_GEAR, "deft_mining")
        assert first["verdict"]["met"] is False
        targets = harness.service.status(plan_id)["targets"]
        assert first["verdict"]["unmet"] == [
            {
                "target": "latency",
                "metric": "latency_ms",
                "concern": "system",
                "value": first["values"]["latency"],
                "bound": targets["latency"]["target"],
            }
        ]

        started = _next_stage(harness, plan_id, "toy_fit")

        assert (started["attempt"], started["stage"], started["status"]) == (1, "toy_fit", "running")
        status = harness.reconcile_until_decision(plan_id)
        second = status["attempts"][0]["stages"][1]
        assert (second["stage"], second["workflow"], second["status"]) == (
            "toy_fit",
            "toy_fit_flow",
            "succeeded",
        )
        assert second["values"] == {"kpi": 0.91, "latency": 24.0}
        assert second["verdict"] == {
            "met": True, "unmet": [], "reasons": ["every target is met"]}
        # it started from the first stage's checkpoint, as its own job, on the same attempt
        [job_id] = harness.sessions.submitted
        assert job_id == f"{plan_id}.1.toy_fit.session"
        first_detail, second_detail = harness.service.attempt_result(plan_id, 1)["stages"]
        sent = harness.sessions._jobs[job_id]["job"]
        assert sent["checkpoint"] == first_detail["outcome"]["artifacts"]["checkpoint"]
        assert second_detail["steps"][0]["output"] == f"{plan_id}/revision-2/toy_fit"
        decision = harness.service.plan_revisions(plan_id)["spec"]["decision"]
        assert (decision["action"], decision["gear"], decision["workflow"]) == (
            "next-stage",
            "toy_fit",
            "toy_fit_flow",
        )
        finish = {
            "kind": "candidate_found",
            "judgment": judgment(status),
            "candidate": {"attempt": 1, "stage": "toy_fit"},
            "reason": "the toy stage meets every target",
        }
        result = harness.service.finish("finish-1", plan_id, finish)
        assert result["candidate"]["deploy_model"] == "student-s"
        card = json.loads(Path(result["delivery"]["model_card"]).read_text())
        assert card["from"] == {"attempt": 1, "stage": "toy_fit"}


def test_a_second_toy_gear_runs_as_the_third_stage_of_the_attempt(tmp_path):
    """The same code that ran one toy gear as a second stage runs another after it: the attempt
    has three stages, each from the checkpoint of the one before."""
    offers = _offers(toy_fit=["system"], toy_shrink=["system"])
    with stages_harness(tmp_path, offers, scenario(sessions={TEACHER_B: FITTED})) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD, MEMORY_GUARD))
        _next_stage(harness, plan_id, "toy_fit")
        harness.reconcile_until_decision(plan_id)
        second = _stages(harness, plan_id)[1]
        assert second["verdict"]["met"] is False
        targets = harness.service.status(plan_id)["targets"]
        assert second["verdict"]["unmet"] == [  # latency is met now
            {
                "target": "memory",
                "metric": "memory_mb",
                "concern": "system",
                "value": second["values"]["memory"],
                "bound": targets["memory"]["target"],
            }
        ]

        _next_stage(harness, plan_id, "toy_shrink", settings={"note": "smaller"})
        harness.reconcile_until_decision(plan_id)

        stages = _stages(harness, plan_id)
        assert [(stage["stage"], stage["workflow"], stage["status"]) for stage in stages] == [
            (FIRST_GEAR, "deft_mining", "succeeded"),
            ("toy_fit", "toy_fit_flow", "succeeded"),
            ("toy_shrink", "toy_shrink_flow", "succeeded"),
        ]
        assert harness.sessions.submitted == [
            f"{plan_id}.1.toy_fit.session",
            f"{plan_id}.1.toy_shrink.session",
        ]
        details = harness.service.attempt_result(plan_id, 1)["stages"]
        third = harness.sessions._jobs[f"{plan_id}.1.toy_shrink.session"]["job"]
        assert third["checkpoint"] == details[1]["outcome"]["artifacts"]["checkpoint"]
        revisions = harness.service.plan_revisions(plan_id)["revisions"]
        assert [(item["revision"], (item["decision"] or {}).get("gear")) for item in revisions] == [
            (1, None),
            (2, "toy_fit"),
            (3, "toy_shrink"),
        ]
        settings = revisions[2]["decision"]["settings"]
        assert {key: value for key, value in settings.items() if key != "methods"} == {"note": "smaller"}
        assert settings["methods"]["mining"]["name"] == "knn_embedding"


class _JudgingGear(ScriptedSessions):
    """A scripted later stage whose result carries its run's checker verdict (``VERDICT``)."""

    VERDICT = {
        "branch": "model_gear",
        "cause": "kpi_target_reached",
        "reasons": ["limits to meet"],
        "unmet": {"objectives": [], "guards": ["latency_ms"]},
    }
    READ = {  # the verdict as the loop reads it (``verdict_of``: concerns, not the stored branch)
        "met": False,
        "unmet": [
            {
                "target": "latency",
                "metric": "latency_ms",
                "concern": "system",
                "value": None,
                "bound": LATENCY_GUARD["max"],
            }
        ],
        "reasons": ["limits to meet"],
    }

    def _result(self, job, script):
        return {**super()._result(job, script), "verdict": dict(self.VERDICT)}


def test_a_verdict_the_stage_result_carries_is_passed_through_and_read_by_what_is_unmet(tmp_path):
    """The stage's values meet every target, but its run's checker said a deployment limit is
    unmet: the loop goes by the verdict as the gear gave it (read into the concerns shape). This
    one was stored under the branch's earlier name, which reads as ``system_unmet``."""
    offers = _offers(toy_fit=["system"], toy_shrink=["system"])
    script = scenario(sessions={TEACHER_B: FITTED})
    with stages_harness(tmp_path, offers, script) as harness:
        harness.reopen(harness.execution, _JudgingGear(script))
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))
        _next_stage(harness, plan_id, "toy_fit")
        harness.reconcile_until_decision(plan_id)

        second = _stages(harness, plan_id)[1]
        assert second["values"] == {"kpi": 0.91, "latency": 24.0}
        assert second["verdict"] == _JudgingGear.READ
        started = _next_stage(harness, plan_id, "toy_shrink")

    assert (started["stage"], started["status"]) == ("toy_shrink", "running")


def test_the_status_shows_what_each_offered_gear_addresses_and_its_guide(tmp_path):
    with stages_harness(tmp_path, _offers(toy_fit=["system"])) as harness:
        plan_id = harness.create()

        gears = {gear["gear"]: gear for gear in harness.service.status(plan_id)["gears"]}

    assert sorted(gears) == ["data_gear", "hpo_gear", "model_gear", "toy_fit"]
    assert gears["toy_fit"] == {
        "gear": "toy_fit",
        "addresses": ["system"],
        "workflow": "toy_fit_flow",
        "guide": "toy_fit works on system limits.",
    }
    assert (gears["data_gear"]["addresses"], gears["data_gear"]["workflow"]) == (["task"], "deft_mining")
    assert (gears["model_gear"]["addresses"], gears["model_gear"]["workflow"]) == (["system"], "compress")
    assert (gears["hpo_gear"]["addresses"], gears["hpo_gear"]["workflow"]) == (["task"], "hpo")


def test_with_no_gear_that_addresses_what_is_unmet_the_plan_ends_naming_the_limit(tmp_path):
    """Only gears that address the task are installed: the status says which limit no installed
    gear addresses, a next stage is refused, and the exhausted plan's reason and report name it."""
    with stages_harness(tmp_path, _task_only_offers()) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))
        status = harness.service.status(plan_id)
        note = "no installed gear addresses system: latency_ms stays unmet"
        assert status["unaddressed"] == note

        refused = _refused(harness, plan_id, TASK_GEAR, workflow="hpo")
        assert refused.code == "gear_does_not_address"

        finish = {"kind": "exhausted", "judgment": judgment(status), "reason": "nothing fits the device"}
        result = harness.service.finish("finish-1", plan_id, finish)

        ended = harness.service.status(plan_id)
        assert (ended["status"], ended["reason"]) == ("exhausted", f"nothing fits the device ({note})")
        assert note in Path(result["delivery"]["report"]).read_text()


# ---- what a next stage is refused for


def test_a_next_stage_needs_the_latest_stage_to_have_succeeded(tmp_path):
    script = scenario()
    script["models"][MODEL_B]["train"] = {"error": "out of memory"}
    with stages_harness(tmp_path, _offers(), script) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))

        refused = _refused(harness, plan_id, SYSTEM_GEAR)

    assert isinstance(refused, ConflictError)
    assert refused.code == "stage_not_ready"
    assert refused.info.details == {"attempt": 1, "stage": FIRST_GEAR, "status": "failed"}


def test_a_next_stage_needs_something_unmet(tmp_path):
    script = scenario()
    script["models"][MODEL_B]["latency"] = {"metrics": {"latency_ms": 20.0}}
    with stages_harness(tmp_path, _offers(), script) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))

        refused = _refused(harness, plan_id, SYSTEM_GEAR)

    assert isinstance(refused, ValidationError)
    assert refused.code == "nothing_unmet_for_gear"
    verdict = refused.info.details["verdict"]
    assert (verdict["met"], list(verdict["unmet"])) == (True, [])
    assert list(verdict["reasons"]) == ["every target is met"]
    assert "every target is met" in refused.message


def test_a_next_stage_needs_an_offered_gear(tmp_path):
    with stages_harness(tmp_path, _offers(toy_fit=["system"])) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))

        refused = _refused(harness, plan_id, "toy_shrink")

    assert refused.code == "gear_not_offered"
    details = refused.info.details
    assert (details["gear"], list(details["offered"])) == (
        "toy_shrink",
        ["data_gear", "hpo_gear", "model_gear", "toy_fit"],
    )


def test_a_next_stage_needs_a_gear_that_addresses_what_is_unmet(tmp_path):
    """The refusal says what is unmet and what the gear addresses, both ways round."""
    script = scenario()
    script["models"][MODEL_B]["evaluate"] = {"metrics": {"miou": 0.5}}
    # the latency holds: only the task is unmet, which no system-addressing gear may work on
    script["models"][MODEL_B]["latency"] = {"metrics": {"latency_ms": 20.0}}
    offers = _offers(toy_tune=["task"], toy_fit=["system"])
    with stages_harness(tmp_path / "system", offers) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))
        system = _refused(harness, plan_id, "toy_tune")
    with stages_harness(tmp_path / "task", offers, script) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))
        on_task = _refused(harness, plan_id, "toy_fit")

    assert (system.code, on_task.code) == ("gear_does_not_address", "gear_does_not_address")
    assert system.message == (
        "toy_tune addresses task; the latest stage left system unmet (latency_ms)"
    )
    details = system.info.details
    assert (list(details["unmet"]), list(details["addresses"])) == (["system"], ["task"])
    assert on_task.message == (
        "toy_fit addresses system; the latest stage left task unmet (miou)"
    )


def test_a_metric_declared_with_its_own_concern_matches_only_a_gear_addressing_it(tmp_path):
    """``miou`` declared ``concern: data_quality`` in its task profile: an unmet ``miou`` is a
    ``data_quality`` miss — a gear addressing it runs; one addressing only the task is refused."""
    source = task_profiles()[PROFILE]
    metric = source.metrics[0].model_copy(update={"concern": "data_quality"})
    profile = source.model_copy(update={"metrics": [metric, *source.metrics[1:]]})
    tasks = TaskRegistry(profiles={PROFILE: profile})
    offers = _offers(toy_clean=["data_quality"])
    script = scenario()
    script["models"][MODEL_B]["evaluate"] = {"metrics": {"miou": 0.5}}
    with stages_harness(tmp_path, offers, script, tasks=tasks) as harness:
        plan_id = _waiting(harness, _limited())
        [first] = _stages(harness, plan_id)
        assert [item["concern"] for item in first["verdict"]["unmet"]] == ["data_quality"]

        refused = _refused(harness, plan_id, TASK_GEAR)
        started = _next_stage(harness, plan_id, "toy_clean")

    assert refused.code == "gear_does_not_address"
    assert list(refused.info.details["unmet"]) == ["data_quality"]
    assert (started["stage"], started["status"]) == ("toy_clean", "running")


def test_a_next_stage_needs_budget_left_in_the_attempt(tmp_path):
    """The first stage's five jobs used the attempt's GPU hours (600 s each)."""
    with stages_harness(tmp_path, _offers(toy_fit=["system"])) as harness:
        plan_id = _waiting(harness, {**_limited(LATENCY_GUARD), "budget": {"gpu_hours": 5 / 6}})

        refused = _refused(harness, plan_id, "toy_fit")

    assert isinstance(refused, BudgetExceeded)
    assert refused.code == "attempt_gpu_budget_exhausted"


def test_a_gear_runs_once_in_an_attempt_and_a_gear_without_a_workflow_needs_one_named(tmp_path):
    offers = _offers(toy_fit=["system"], toy_bare=(["task"], False))
    lost = {"student": "student-s", "metrics": {"miou": 0.5, "latency_ms": 24.0}}
    script = scenario(sessions={TEACHER_B: lost})
    with stages_harness(tmp_path, offers, script) as harness:
        plan_id = _waiting(harness, _limited(LATENCY_GUARD))
        _next_stage(harness, plan_id, "toy_fit")
        harness.reconcile_until_decision(plan_id)  # the toy stage lost accuracy: the task is unmet

        again = _refused(harness, plan_id, FIRST_GEAR)
        unnamed = _refused(harness, plan_id, "toy_bare")
        unknown = _refused(harness, plan_id, TASK_GEAR, workflow="no_such_flow")

    assert (again.code, unnamed.code, unknown.code) == (
        "gear_already_ran",
        "invalid_decision",
        "unknown_workflow",
    )
