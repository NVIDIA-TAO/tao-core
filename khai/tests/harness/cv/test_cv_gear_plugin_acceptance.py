# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The acceptance test of the gear plug-in rule: a gear is added and removed by installing or
removing its describe document, with no change to tao-khai's code.

One gateway (``toy_site_support.ToyGateway``) lives through the whole story, in one process, with
toy documents only. ``story`` runs it once and keeps what each step observed; every test below
asserts one of those observations.

a. Before: the site has its model image alone. The catalog lists no workflow and a plan request
   naming the toy workflow is refused, naming it.
b. Add: the toy gear's image is installed (its document into the describe store, its reference
   into the CV config). The catalog lists its workflows and each row names the gear it needs.
c. Run: a plan whose request names ``toy_story_flow`` runs it as the first stage of an attempt,
   through the one gear session. The workflow has a step built from a ``build`` list that calls
   the gear's own operation component, a step the gear's ``layout`` decision lays out, a decision
   point that parks the stage until it is answered, and a ``result`` decision that fills the
   stage result's ``details``. The same request under the policy answerer never parks.
d. A second gear: the toy system gear's image is installed. The status shows what each gear
   addresses; ``next-stage`` runs it as the second stage, from the first stage's checkpoint.
e. Remove: first the second gear, then the first. The catalog stops listing their workflows, a
   plan naming one is refused and the finished plan can still be read.
f. The rule itself: from a. to e. no file under ``khai/core``, ``khai/harness`` or ``khai/op``
   changed, and none of them contains a name the toy documents declare.

Production entry points the story goes through: ``DescribeStore.save``, ``SessionConfig.load``,
``Offers.configured``, ``load_site`` (which installs the offers' declarations), ``session_ports``
with ``GearSessions``, and ``CvService`` (``draft_task``, ``create_plan``, ``start``,
``reconcile``, ``status``, ``answer_decision``, ``start_next_stage``, ``finish``,
``attempt_result``, ``catalog``). The Jobs are scripted (see ``toy_site_support``), so this test
does not show that an operation works.

The fixtures: ``tests/fixtures/toy_gear`` and ``tests/fixtures/toy_gear_system`` hold each gear's
source (``gear/``) and the ``describe.json`` generated from it; regenerate both from ``khai/``
with ``python /tmp/khai-plugin/ACC/toy_capture.py tests/fixtures/toy_gear
tests/fixtures/toy_gear_system``. ``tests/fixtures/toy_models/describe.json`` is written by hand.
"""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from harness_support import judgment
from toy_site_support import (
    ACCURACY,
    BINDING,
    COUNTED,
    FAST,
    KPI_METRIC,
    LATENCY_METRIC,
    LEFT,
    MODELS,
    QUESTION,
    RIGHT,
    SEEN,
    SLOW,
    TOY,
    TOY_ANSWERS,
    TOY_SYSTEM,
    Ran,
    ToyGateway,
    ToyImage,
)

from khai.core.cv.vocab import Operation
from khai.core.cv.workflows.declarations import builtin
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import KhaiError
from khai.harness.cv.recipes import GEAR_RESULT_SCHEMA
from khai.harness.cv.schema import schema_issues

KHAI = Path(__file__).resolve().parents[3]  # the khai/ folder
TREES = ("core", "harness", "op")  # tao-khai's code: what adding a gear must not change
TEXT_SUFFIXES = (".py", ".yaml", ".yml", ".json", ".md")
TOY_GEAR, STORY_FLOW = "toy_gear", "toy_story_flow"
SYSTEM_GEAR, SYSTEM_FLOW = "toy_system_gear", "toy_system_flow"
SYSTEM_OPERATION = "toy_measure"  # the second gear's own operation name: tao-khai lists none such
PROFILE = "embedding.retrieval.v1"
LATENCY_LIMIT = 33.3
UNADDRESSED = "no installed gear addresses system: latency_ms stays unmet"


def task(site: Path, **fields: Any) -> dict[str, Any]:
    """A CV request for the toy workflow on the site's model: the task's KPI with a target, a
    latency limit of the deployment and a GPU budget; ``site``: the gateway's root, under whose
    data store the request's proxy sits; ``fields`` change it."""
    kpi = {
        "objectives": [{"metric": KPI_METRIC, "target": 0.9}],
        "guards": [{"task": "system", "metric": LATENCY_METRIC, "max": LATENCY_LIMIT}],
    }
    request = {
        "schema_version": 1,
        "workflow": STORY_FLOW,
        "task": PROFILE,
        "model": {"id": BINDING},
        "data": {"proxy": f"file://{site}/data/proxy"},
        "kpi": kpi,
        "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"},
        "budget": {"gpu_hours": 2},
    }
    return {**request, **fields}


def declared(image: ToyImage) -> dict[str, Any]:
    """The one gear entry of ``image``'s describe document (``capabilities.gears.<name>``)."""
    (entry,) = image.document()["capabilities"]["gears"].values()
    return entry


# --- what the story keeps of each step ---------------------------------------------------------


@dataclass(frozen=True)
class Offered:
    """What the catalog action says the site offers at one point of the story. ``rows``: its
    workflow rows by workflow id; ``listed``: the workflows its row of the site's model lists;
    ``gears``: its gears; ``refusal``: what a plan request naming ``STORY_FLOW`` is refused with
    (None: it was accepted, or not asked)."""

    rows: Mapping[str, Mapping[str, Any]]
    listed: tuple[str, ...]
    gears: tuple[Mapping[str, Any], ...]
    refusal: KhaiError | None = None


@dataclass(frozen=True)
class StageRun:
    """One stage as the story saw it end. ``status``: the plan's status view then; ``record``:
    the stage's record (``attempt_result``); ``session``: its gear session's saved record;
    ``jobs``: the Jobs the scripted backend ran for it, in order."""

    status: Mapping[str, Any]
    record: Mapping[str, Any]
    session: Mapping[str, Any]
    jobs: tuple[Ran, ...]

    def of(self, component: str) -> list[Ran]:
        """The Jobs of ``component``, in the order they ran."""
        return [job for job in self.jobs if job.component == component]

    @property
    def error(self) -> str:
        """Why the stage's one step failed."""
        return self.record["steps"][0]["error"]


@dataclass(frozen=True)
class FirstStage:
    """Chapter c. ``parked``: the status while the stage waited for the gear's decision;
    ``answered``: the stage once the decision was answered; ``policy``: the same request under
    the policy answerer; the three ``bad_*`` stages each broke one declared schema."""

    parked: Mapping[str, Any]
    answered: StageRun
    policy: StageRun
    bad_request: StageRun
    bad_result: StageRun
    bad_details: StageRun


@dataclass(frozen=True)
class SecondStage:
    """Chapter d. ``gears``: the status view's gears once the second gear is installed;
    ``routes``: the image each toy Job routes to; ``run``: the second stage; ``finished``: the
    plan's ``finish`` result; ``stages``: the finished plan's stage records."""

    gears: list[dict[str, Any]]
    routes: Mapping[str, str]
    run: StageRun
    finished: Mapping[str, Any]
    stages: list[dict[str, Any]]


@dataclass(frozen=True)
class Removed:
    """Chapter e. ``one``: the site once the second gear is removed, and ``not_offered``: why a
    next stage naming it is refused then; ``both``: the site once the first gear is removed too;
    ``status`` and ``stages``: the finished plan read after that."""

    one: Offered
    not_offered: KhaiError | None
    both: Offered
    status: Mapping[str, Any]
    stages: list[dict[str, Any]]


@dataclass(frozen=True)
class Story:
    """What every step of the story observed, and tao-khai's files before and after it
    (``{path: sha256}``)."""

    before: Offered
    added: Offered
    first: FirstStage
    second: SecondStage
    removed: Removed
    trees: tuple[Mapping[str, str], Mapping[str, str]]


# --- the story -----------------------------------------------------------------------------------


def tree_digests() -> dict[str, str]:
    """``{path below khai/: sha256}`` of every file of tao-khai's code (``TREES``), compiled
    caches aside."""
    return {
        path.relative_to(KHAI).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for tree in TREES
        for path in sorted((KHAI / tree).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def refused(call: Callable[[], Any]) -> KhaiError | None:
    """The error ``call`` is refused with; None when it is accepted."""
    try:
        call()
    except KhaiError as error:
        return error
    return None


def offered(gateway: ToyGateway) -> Offered:
    """What the catalog action says the site offers now, without asking for a plan."""
    with gateway.service() as service:
        catalog = service.catalog()
    (model,) = catalog["models"]
    rows = {row["id"]: row for row in catalog["workflows"]}
    return Offered(rows, tuple(model["workflows"]), tuple(catalog["gears"]))


def refusing(gateway: ToyGateway) -> Offered:
    """``offered`` with what a plan request naming the toy workflow is refused with."""
    seen = offered(gateway)
    with gateway.service() as service:
        refusal = refused(lambda: service.create_plan(gateway.key("create"), task(gateway.root), None))
    return replace(seen, refusal=refusal)


def stage_run(gateway: ToyGateway, plan_id: str, first_job: int) -> StageRun:
    """The plan's latest stage once it ended; ``first_job``: how many Jobs ran before it."""
    status = gateway.settle(plan_id)
    record = gateway.stages(plan_id)[-1]
    session = gateway.session_record(plan_id, record["stage"])
    return StageRun(status, record, session, tuple(gateway.ran[first_job:]))


def one_stage(gateway: ToyGateway, request: Mapping[str, Any]) -> StageRun:
    """A new plan of ``request`` run until its first stage ended."""
    first_job = len(gateway.ran)
    return stage_run(gateway, gateway.start(request), first_job)


def answered_stage(gateway: ToyGateway) -> tuple[Mapping[str, Any], StageRun]:
    """A plan of the toy workflow under the agent answerer: the status while its first stage is
    parked on the gear's decision, then the stage once the decision is answered ``RIGHT``."""
    first_job = len(gateway.ran)
    plan_id = gateway.start(task(gateway.root))
    parked = gateway.settle(plan_id)
    answer = {"step": parked["decision"]["step"], "answer": RIGHT, "answered_by": "agent"}
    with gateway.service() as service:
        service.answer_decision(gateway.key("answer"), plan_id, answer)
    return parked, stage_run(gateway, plan_id, first_job)


def broken(gateway: ToyGateway, component: str, document: Mapping[str, Any]) -> StageRun:
    """A policy-answered plan whose ``component`` Job answers ``document`` instead of the toy
    image's answer."""
    gateway.answers[component] = lambda jobs, options: dict(document)
    try:
        return one_stage(gateway, task(gateway.root, decisions={"answerer": "policy"}))
    finally:
        gateway.answers[component] = TOY_ANSWERS[component]


def first_stage(gateway: ToyGateway) -> FirstStage:
    """Chapter c: the toy workflow as the first stage of five plans."""
    parked, answered = answered_stage(gateway)
    policy = task(gateway.root, decisions={"answerer": "policy"})
    wrong_details = {"schema_version": 1, "result": {"details": {"choice": 7}}}
    return FirstStage(
        parked=parked,
        answered=answered,
        policy=one_stage(gateway, policy),
        bad_request=one_stage(gateway, {**policy, STORY_FLOW: {"minimum": -1}}),
        bad_result=broken(gateway, "toy.count", {**COUNTED, "count": "three"}),
        bad_details=broken(gateway, "toy.result", {"decision": wrong_details, "reason": "wrong"}),
    )


def routes(gateway: ToyGateway) -> dict[str, str]:
    """The image key each toy component's Job routes to, by component."""
    offers = gateway.offers()
    operations = {"toy.count": "profile", "toy.measure": SYSTEM_OPERATION}
    decisions = ("toy.choose", "toy.layout", "toy.result", "toy.fitted")
    operations.update({component: "decide" for component in decisions})
    jobs = {
        component: {"operation": operation, "payload": {"options": {"component": component}}}
        for component, operation in operations.items()
    }
    return {component: offers.image_for(job) for component, job in jobs.items()}


def second_stage(gateway: ToyGateway, plan_id: str) -> SecondStage:
    """Chapter d: the second gear installed, chosen for the plan's next stage, and the plan
    finished on that stage."""
    gateway.install(TOY_SYSTEM)
    status = gateway.status(plan_id)
    decision = {"judgment": judgment(status), "gear": SYSTEM_GEAR, "reason": "the latency limit is unmet"}
    first_job = len(gateway.ran)
    with gateway.service() as service:
        service.start_next_stage(gateway.key("next-stage"), plan_id, decision)
    run = stage_run(gateway, plan_id, first_job)
    finish = {
        "kind": "candidate_found",
        "judgment": judgment(run.status),
        "candidate": {"attempt": 1, "stage": SYSTEM_GEAR},
        "reason": "the second stage meets every target",
    }
    with gateway.service() as service:
        finished = service.finish(gateway.key("finish"), plan_id, finish)
    return SecondStage(status["gears"], routes(gateway), run, finished, gateway.stages(plan_id))


def removed(gateway: ToyGateway, plans: tuple[str, str]) -> Removed:
    """Chapter e: the second gear removed, then the first. ``plans``: the finished plan and one
    that still waits for a decision on a stage that left the latency limit unmet."""
    finished, waiting = plans
    gateway.remove(TOY_SYSTEM)
    one = offered(gateway)
    status = gateway.status(waiting)
    decision = {"judgment": judgment(status), "gear": SYSTEM_GEAR, "reason": "the latency limit is unmet"}
    with gateway.service() as service:
        key = gateway.key("next-stage")
        not_offered = refused(lambda: service.start_next_stage(key, waiting, decision))
    gateway.remove(TOY)
    both = refusing(gateway)
    return Removed(one, not_offered, both, gateway.status(finished), gateway.stages(finished))


@pytest.fixture(scope="module")
def story(tmp_path_factory: pytest.TempPathFactory) -> Story:
    """The whole story, run once in a process that has loaded no gear's declarations."""
    trees_before = tree_digests()
    with install_declarations(builtin()):
        gateway = ToyGateway(tmp_path_factory.mktemp("gateway") / "site")
        before = refusing(gateway)
        gateway.install(TOY)
        added = offered(gateway)
        first = first_stage(gateway)
        plan_id, waiting = first.answered.status["plan_id"], first.policy.status["plan_id"]
        second = second_stage(gateway, plan_id)
        gone = removed(gateway, (plan_id, waiting))
    return Story(before, added, first, second, gone, (trees_before, tree_digests()))


# --- a. before: the site knows no toy gear -----------------------------------------------------


def test_before_the_catalog_lists_no_workflow_and_no_gear(story):
    assert (story.before.rows, story.before.listed, story.before.gears) == ({}, (), ())


def test_before_a_plan_naming_the_toy_workflow_is_refused_naming_it(story):
    refused = story.before.refusal

    assert refused.code == "invalid_task"
    assert list(refused.info.details["issues"]) == [f"<root>: Unknown workflow: {STORY_FLOW}; available: "]


# --- b. add: the toy gear's document is installed -----------------------------------------------


def test_the_catalog_lists_the_workflows_of_the_installed_document(story):
    assert sorted(story.added.rows) == sorted(declared(TOY)["workflows"])
    assert STORY_FLOW in story.added.rows


def test_the_workflows_row_names_the_gear_it_needs(story):
    row = story.added.rows[STORY_FLOW]

    assert (row["gears"], row["models"]) == ([TOY_GEAR], [BINDING])


def test_the_catalog_lists_the_workflow_for_the_sites_model(story):
    assert STORY_FLOW in story.added.listed


def test_the_catalog_describes_the_installed_gear(story):
    gear = declared(TOY)["gear"]
    described = {"gear": TOY_GEAR, "addresses": ["task"]}

    assert story.added.gears == (described | {key: gear[key] for key in ("workflow", "guide")},)


# --- c. run: the toy workflow is the first stage of an attempt ------------------------------------


def test_the_first_stage_is_the_toy_gears_workflow(story):
    record = story.first.answered.record

    assert (record["stage"], record["workflow"], record["status"]) == (TOY_GEAR, STORY_FLOW, "succeeded")


def test_the_stage_runs_as_one_session_filed_under_the_gears_name(story):
    run = story.first.answered

    assert [step["step"] for step in run.record["steps"]] == ["session"]
    assert (run.session["job"]["gear"], run.session["spec"]["gear"]) == (TOY_GEAR, TOY_GEAR)
    assert (run.session["job"]["workflow"], run.session["spec"]["workflow"]) == (STORY_FLOW, STORY_FLOW)


def test_the_decision_point_parks_the_stage_on_the_gears_question(story):
    parked = story.first.parked
    point = declared(TOY)["gear"]["decisions"]["toy_choice"]

    assert (parked["status"], parked["next"]) == ("running", "gear_decision")
    asked = {key: parked["decision"][key] for key in ("point", "step", "question", "recommendation")}
    assert asked == {
        "point": "toy_choice",
        "step": "toy_decide",
        "question": QUESTION,
        "recommendation": LEFT,
    }
    assert parked["decision"]["answer_schema"] == point["answer"]


def test_the_answer_goes_to_the_same_decide_job_with_the_answer_filled(story):
    asked, answered = (job.options for job in story.first.answered.of("toy.choose"))

    assert (asked["ask"], asked["answer"]) == (True, None)
    assert answered == {**asked, "answer": RIGHT}


def test_the_session_records_who_answered_the_decision(story):
    answered = {"step": "toy_decide", "point": "toy_choice", "answered_by": "agent"}

    assert story.first.answered.session["decisions"] == [answered]


def test_the_stages_jobs_are_the_workflows(story):
    """Staging, the layout when the graph is built, the decision that parks; then, the answer
    given, the graph again and each step's Jobs, and the result decision last."""
    ran = [(job.operation, job.component, job.step) for job in story.first.answered.jobs]
    staged = [
        ("probe", None, "planning.probe"),
        ("snapshot", None, "planning.snapshot"),
        ("check_disjoint", None, "planning.check_disjoint"),
    ]
    built = [
        ("check_disjoint", None, "run.check_disjoint"),
        ("decide", "toy.layout", "run.decide.toy_layout"),
        ("decide", "toy.choose", "toy_decide"),
    ]
    stepped = [
        ("profile", "toy.count", "toy_count"),
        ("profile", "inspect.pool.remaining", "toy_layout"),
        ("profile", "inspect.pool.remaining", "toy_layout_again1"),
        ("decide", "toy.result", "run.decide.result"),
    ]

    assert ran == [*staged, *built, *built, *stepped]


def test_the_build_list_step_calls_the_gears_declared_component(story):
    """``toy_count``'s ``build`` list names ``toy.count``, which only the toy document declares:
    its Job is one of the declared operation, with a request the declared schema accepts."""
    (job,) = story.first.answered.of("toy.count")
    component = declared(TOY)["components"]["toy.count"]

    assert job.operation == component["operation"]
    assert schema_issues(component["request"], job.options["request"]) == []
    assert job.options["request"]["minimum"] == 1  # the workflow setting's default


def test_a_request_the_declared_schema_refuses_fails_the_stage_before_the_job(story):
    run = story.first.bad_request

    assert run.record["status"] == "failed"
    assert run.error == "Invalid input for step toy_count: -1 is less than the minimum of 0"
    assert run.of("toy.count") == []


def test_a_result_the_declared_schema_refuses_fails_the_stage(story):
    run = story.first.bad_result

    assert run.record["status"] == "failed"
    assert run.error == "Invalid component result: Value does not match the schema"
    # the run's recovery re-attached its unconfirmed steps (check_disjoint, layout); no later work ran
    assert run.of("toy.result") == [] and run.of("toy.fitted") == []


def test_the_layout_decision_lays_out_the_steps_jobs(story):
    """The layout returned one pool check per ``defaults.checks`` of the gear's ``gear.yaml``,
    each reading the gear's run state the layout set."""
    run = story.first.answered
    checks = declared(TOY)["gear"]["defaults"]["values"]["checks"]
    laid_out = run.of("inspect.pool.remaining")

    assert [job.options["ask"] for job in run.of("toy.layout")] == [False, False]
    assert [job.step for job in laid_out] == ["toy_layout", "toy_layout_again1"][:checks]
    assert [job.options["request"]["exclude"] for job in laid_out] == [SEEN] * checks


def test_the_result_decision_fills_the_stage_results_details(story):
    result = story.first.answered.session["result"]

    assert (result["details"], result["report"]) == ({"choice": "right"}, "counted 3 rows")
    assert story.first.answered.record["outcome"]["signals"] == {"choice": "right"}


def test_the_details_satisfy_the_gears_result_schema(story):
    details = story.first.answered.session["result"]["details"]

    assert schema_issues(declared(TOY)["gear"]["result"], details) == []


def test_details_the_gears_result_schema_refuses_fail_the_stage(story):
    run = story.first.bad_details

    assert run.record["status"] == "failed"
    assert run.error == "Invalid toy_gear session result: details: choice: 7 is not of type 'string'"


def test_the_stage_result_has_the_one_header(story):
    run = story.first.answered
    result = run.session["result"]
    header = {key: value for key, value in result.items() if key != "checkpoint"}

    assert header == {
        "schema_version": 1,
        "status": "succeeded",
        "gear": TOY_GEAR,
        "workflow": STORY_FLOW,
        "metrics": {KPI_METRIC: ACCURACY, LATENCY_METRIC: SLOW},
        "report": "counted 3 rows",
        "artifacts": {},
        "details": {"choice": "right"},
    }
    assert schema_issues(GEAR_RESULT_SCHEMA, result) == []
    assert result["checkpoint"] == run.record["outcome"]["artifacts"]["checkpoint"]


def test_under_the_policy_answerer_the_stage_never_parks(story):
    """``ask: false``: the gear answers from its own default, and that answer is the result's."""
    run = story.first.policy

    assert [(job.options["ask"], job.options["answer"]) for job in run.of("toy.choose")] == [(False, None)]
    assert (run.record["status"], run.session["result"]["details"]) == ("succeeded", {"choice": "left"})
    assert "decisions" not in run.session


# --- d. a second gear, chosen for what the first stage left unmet --------------------------------


def test_the_first_stage_leaves_the_latency_limit_unmet(story):
    (stage,) = story.first.answered.status["attempts"][0]["stages"]

    assert stage["verdict"]["met"] is False
    [unmet] = stage["verdict"]["unmet"]
    assert (unmet["metric"], unmet["concern"]) == (LATENCY_METRIC, "system")


def test_with_no_gear_for_the_system_the_status_says_what_stays_unmet(story):
    assert story.first.answered.status["unaddressed"] == UNADDRESSED


def test_the_status_shows_what_each_offered_gear_addresses_and_its_guide(story):
    shown = [
        {key: gear[key] for key in ("addresses", "workflow", "guide")} | {"gear": gear["name"]}
        for gear in (declared(TOY)["gear"], declared(TOY_SYSTEM)["gear"])
    ]

    assert [gear["addresses"] for gear in shown] == [["task"], ["system"]]
    assert story.second.gears == shown


def test_each_gears_jobs_route_to_the_image_that_declares_them(story):
    assert story.second.routes == {
        "toy.count": TOY.key,
        "toy.choose": TOY.key,
        "toy.layout": TOY.key,
        "toy.result": TOY.key,
        "toy.measure": TOY_SYSTEM.key,
        "toy.fitted": TOY_SYSTEM.key,
    }


def test_next_stage_runs_the_second_gear_as_the_second_stage(story):
    stages = story.second.run.status["attempts"][0]["stages"]

    assert [(stage["stage"], stage["workflow"], stage["status"]) for stage in stages] == [
        (TOY_GEAR, STORY_FLOW, "succeeded"),
        (SYSTEM_GEAR, SYSTEM_FLOW, "succeeded"),
    ]


def test_the_second_stage_starts_from_the_first_stages_checkpoint(story):
    """The first stage's result decision gave a checkpoint of its own; the second stage's session
    starts from it and its component's Job measures it."""
    first = story.first.answered.record["outcome"]["artifacts"]["checkpoint"]
    (job,) = story.second.run.of("toy.measure")

    assert first.endswith(job.options["request"]["checkpoint"]["sha256"])
    assert story.second.run.session["job"]["checkpoint"] == first
    assert story.first.answered.session["job"]["checkpoint"] != job.options["request"]["checkpoint"]


def test_the_second_stages_jobs_are_its_gears(story):
    ran = [(job.operation, job.component) for job in story.second.run.jobs if job.component]

    assert ran == [(SYSTEM_OPERATION, "toy.measure"), ("decide", "toy.fitted")]


def test_the_second_stage_meets_the_limit_and_reports_its_gears_details(story):
    run = story.second.run
    stage = run.status["attempts"][0]["stages"][1]

    assert stage["values"] == {"kpi": ACCURACY, "latency": FAST}
    assert (stage["verdict"]["met"], stage["verdict"]["unmet"]) == (True, [])
    assert run.session["result"]["details"] == {"fitted": True}
    assert schema_issues(declared(TOY_SYSTEM)["gear"]["result"], run.session["result"]["details"]) == []


def test_the_plan_finishes_on_the_second_gears_stage(story):
    finished = story.second.finished

    assert (finished["status"], finished["candidate"]["stage"]) == ("candidate_found", SYSTEM_GEAR)


# --- e. remove: the documents are taken away -----------------------------------------------------


def test_removing_the_second_gear_takes_it_and_its_workflow_out_of_the_catalog(story):
    assert sorted(story.removed.one.rows) == sorted(declared(TOY)["workflows"])
    assert SYSTEM_FLOW not in story.removed.one.listed
    assert [gear["gear"] for gear in story.removed.one.gears] == [TOY_GEAR]


def test_a_removed_gear_is_refused_for_a_next_stage(story):
    refused = story.removed.not_offered

    assert refused.code == "gear_not_offered"
    assert (refused.info.details["gear"], list(refused.info.details["offered"])) == (SYSTEM_GEAR, [TOY_GEAR])


def test_with_both_gears_removed_the_catalog_lists_no_workflow_and_no_gear(story):
    both = story.removed.both

    assert (both.rows, both.listed, both.gears) == ({}, (), ())


def test_with_both_gears_removed_a_plan_naming_the_toy_workflow_is_refused(story):
    refused = story.removed.both.refusal

    assert refused is not None, "the plan request was accepted"
    assert list(refused.info.details["issues"]) == [f"<root>: Unknown workflow: {STORY_FLOW}; available: "]


def test_with_both_gears_removed_the_status_offers_no_gear(story):
    assert story.removed.status["gears"] == []


def test_the_finished_plan_can_still_be_read(story):
    """Its status and its stage records are what they were before the documents went."""
    status = story.removed.status
    stages = status["attempts"][0]["stages"]

    assert status["status"] == "candidate_found"
    assert [(stage["stage"], stage["workflow"]) for stage in stages] == [
        (TOY_GEAR, STORY_FLOW),
        (SYSTEM_GEAR, SYSTEM_FLOW),
    ]
    assert story.removed.stages == story.second.stages


# --- f. the rule: tao-khai's code was not changed and names no toy gear --------------------------


# The operation names any image may offer that are also ordinary engine words — not a gear tell:
# the engine's own ``Operation`` members plus the stack operations tao-khai's text names
# (``train``, ``profile``, ...). A document operation outside these is a name to scan for.
_ENGINE_WORDS = set(Operation.values()) | {
    "analyze", "compile", "distill", "embed", "evaluate", "export", "infer", "measure", "mine",
    "predict", "profile", "pseudo_label", "quantize", "score", "train",
}


def toy_names() -> set[str]:
    """Every name the toy documents declare: each gear and package, step type, workflow,
    component, decision point, run-state name and model."""
    names: set[str] = set()
    for image in (MODELS, TOY, TOY_SYSTEM):
        capabilities = image.document()["capabilities"]
        names.update(set(capabilities["versions"]) - {"cv_contract", "khai.core"})
        names.update(set(image.document()["operations"]) - _ENGINE_WORDS)
        names.update(capabilities.get("models", []))
        for name, entry in capabilities.get("gears", {}).items():
            names.update({
                name, *entry.get("steps", {}), *entry.get("workflows", {}), *entry.get("components", {}),
            })
            names.update({*entry.get("decisions", {}), *(entry.get("gear") or {}).get("state", [])})
            names.update(decision["component"] for decision in entry.get("decisions", {}).values())
            names.update(step["layout"] for step in entry.get("steps", {}).values() if "layout" in step)
    return names


def test_the_story_changed_no_file_of_tao_khai(story):
    before, after = story.trees

    assert before, "no file was read"
    assert after == before


def test_no_file_of_tao_khai_contains_a_name_the_toy_documents_declare():
    names = toy_names()
    sources = [
        path
        for tree in TREES
        for path in sorted((KHAI / tree).rglob("*"))
        if path.suffix in TEXT_SUFFIXES and "__pycache__" not in path.parts
    ]
    found = [
        f"{path.relative_to(KHAI)}: {name}"
        for path in sources
        for name in sorted(names)
        if name in path.read_text()
    ]

    assert {TOY_GEAR, "khai_toy_gear", "toy_count", STORY_FLOW, "toy.count", SYSTEM_OPERATION} <= names
    assert found == []
