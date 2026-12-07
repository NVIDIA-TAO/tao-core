# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mining on its own, composed from the user's ask (``planner.compose``: ``mine``, ``mine_kinds``): the
workflow, its plan profile, the routing of only the named failure kinds, what the plan delivers, and the
catalog marking the steps a plan cannot run yet."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import Harness, judgment, task

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.vocab import Answerer
from khai.core.errors import KhaiError, ValidationError
from khai.core.validation import validate_json
from khai.harness.cv.data_gear import MINED_SAMPLES, _mined, mined_by_kind
from khai.harness.cv.loop import run_record
from khai.harness.cv.loop.service import _deliver_files, _mined_summary
from khai.harness.cv.planner.compose import compose
from khai.harness.cv.registries.workflows import (
    MINED_SELECTION,
    PlanProfile,
    options,
    resolve,
    resolve_workflow,
)
from khai.harness.cv.runner import ComponentDescriptor, DecisionRequired, default_registry
from khai.harness.cv.runner.gears import builder as step_builder
from khai.harness.cv.runner.gears.common.base import StepPlan
from khai.harness.cv.runner.gears.data_gear.decisions import FailureRouter, route_failures
from khai.harness.cv.runner.gears.data_gear.steps import only_kinds
from khai.harness.cv.task import PlanCompiler

MINING = {"mine": True}
DATA = {role: f"s3://data/{role}" for role in ("proxy", "mining_pool", "benchmark")}
# A recorded gap report (the Mask Grounding DINO analyzer's): nine failures of three kinds
REPORT = Path(__file__).resolve().parents[2] / "system" / "cv" / "fixtures" / "referring_analysis.json"


def mining_only(intent=MINING, **changes):
    """A request to mine without training: no deployment, a KPI metric without a target."""
    value = task(
        **{"workflow": {"intent": intent}, "data": dict(DATA), "kpi": {"objectives": [{"metric": "miou"}]}},
        **changes,
    )
    del value["deployment"]
    return value


# --- composing


def test_a_mining_ask_composes_one_round_of_gap_analysis_routing_and_mining():
    config = compose(MINING)
    workflow = resolve_workflow(config)

    assert [step["step"] for step in config["baseline"]] == ["evaluate"]
    assert [step["step"] for step in config["round"]] == ["analyze", "route", "mine"]
    assert (config["final"], workflow.rounds({})) == ([], 1)
    route, mine = config["round"][1], config["round"][2]
    assert "only_kinds" not in route and "routed_kinds" not in route  # every kind the task reports
    assert (mine["pool"], mine["query"], mine["heldout"]) == ("mining_pool", "proxy", [])
    assert set(workflow.dataset_roles) == {"proxy", "mining_pool"}
    assert workflow.optional_roles == ("benchmark",)  # accepted, and kept apart from the pool by staging
    assert config["title"] == "Gap analysis and mining (composed)"
    assert {"no_gain", "no_data_left", "needs_review"} <= set(config["stops"])
    assert compose({"mine": True, "analyze": True, "evaluate": True})["round"] == config["round"]


def test_the_kinds_the_user_names_are_the_only_ones_routed_to_mining():
    config = compose({"mine": True, "mine_kinds": ["referring.low_mask_iou"]})
    route = config["round"][1]

    assert route["only_kinds"] == route["routed_kinds"] == ["referring.low_mask_iou"]
    assert "route the referring.low_mask_iou failures to mining" in config["description"]
    assert config["id"] != compose(MINING)["id"]


@pytest.mark.parametrize(
    "intent, issue",
    [
        ({"mine": True, "train": "training"}, "deft_mining"),
        ({"evaluate": True, "mine_kinds": ["a"]}, "only with mine"),
        ({"mine": True, "mine_kinds": []}, "workflow/intent"),
        ({"mine": "yes"}, "workflow/intent"),
    ],
)
def test_a_mining_ask_that_cannot_be_composed_is_refused_with_the_reason(intent, issue):
    with pytest.raises(ValidationError) as refused:
        compose(intent)

    assert refused.value.code == "invalid_intent"
    assert any(issue in text for text in refused.value.detail["issues"])


def test_a_mining_only_plan_only_finishes_needs_nothing_and_delivers_what_it_mined():
    mining = resolve_workflow(compose(MINING)).profile()

    assert mining == PlanProfile((), ("finish",), ("gap_report", MINED_SELECTION), ("completed",))
    # mining to train on stays the DEFT loop
    assert resolve_workflow("deft_mining").profile().actions == ("propose", "model-gear", "finish")
    assert MINED_SELECTION not in resolve_workflow("deft_mining").profile().delivers


# --- planning


def test_a_mining_only_plan_needs_no_deployment_or_kpi_target(harness):
    draft = PlanCompiler(harness.context).draft(mining_only())

    assert draft["task"]["workflow"]["id"] == compose(MINING)["id"]
    loop = draft["summary"]["loop"]
    assert (loop["delivers"], loop["ends_as"]) == (["gap_report", MINED_SELECTION], ["completed"])
    assert "deployment" not in draft["summary"]["execution_constraints"]


def test_a_mining_only_plan_still_needs_its_mining_pool(harness):
    request = mining_only()
    del request["data"]["mining_pool"]

    with pytest.raises(KhaiError) as refused:
        PlanCompiler(harness.context).draft(request)

    assert "mining_pool" in str(refused.value.detail)


def test_a_mining_only_plan_may_only_finish_and_ends_completed(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create(mining_only())
    status = harness.reconcile_until_decision(plan_id)

    with pytest.raises(ValidationError) as refused:
        harness.service.finish(
            "finish-1", plan_id, {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
        )
    assert list(refused.value.detail["ends_as"]) == ["completed"]

    finished = harness.service.finish(
        "finish-2", plan_id, {"kind": "completed", "judgment": judgment(status), "reason": "mined"}
    )

    assert finished["status"] == "completed"
    assert finished["delivery"]["model"] is None  # mining trains nothing: no model is delivered


# --- routing only the named kinds


@pytest.fixture
def report():
    return json.loads(REPORT.read_text())


class Mine:
    """A model's ``mine`` (the mining path's enhancer); routing never runs it."""

    descriptor = ComponentDescriptor(
        id="mine.referring-model",
        version="1.0.0",
        kind="enhancer",
        task_profiles=("segmentation.referring.v1",),
    )

    def invoke(self, request):
        raise AssertionError("routing must not execute enhancement")


@pytest.fixture
def router():
    registry = default_registry()
    registry.register(Mine())
    return FailureRouter(registry)


MINE_CALL = {"component_id": "mine.referring-model", "version": "1.0.0", "configuration": {"max_samples": 1}}
LOW_IOU = "referring.low_mask_iou"


def request(report, ask, only=(LOW_IOU,)):
    return {
        "report": report,
        "rules": {kind: MINE_CALL for kind in only},
        "paths": {"mine": MINE_CALL},
        "ask": ask,
        "only_kinds": list(only),
    }


def test_failures_of_other_kinds_are_left_out_not_reviewed(report, router):
    result = router.invoke_with_context(request(report, ask=False), SimpleNamespace(decision=None))

    chosen = {failure["id"] for failure in report["failures"] if failure["kind"] == LOW_IOU}
    assert result["status"] == "proposed"
    assert {decision["failure_id"] for decision in result["decisions"]} == chosen
    assert all(decision["disposition"] == "propose" for decision in result["decisions"])
    # the digest is still the whole report's, as the mine step reads it
    assert result["report_digest"] == route_failures(report, {}, router.registry)["report_digest"]
    # without only_kinds the same rules leave the other kinds for review
    unfiltered = route_failures(report, {LOW_IOU: MINE_CALL}, router.registry)
    assert unfiltered["status"] == "needs_review"


def test_no_failure_of_the_named_kinds_routes_nothing_and_asks_nothing(report, router):
    report = deepcopy(report)
    report["failures"] = [failure for failure in report["failures"] if failure["kind"] != LOW_IOU]

    for ask in (False, True):
        result = router.invoke_with_context(request(report, ask=ask), SimpleNamespace(decision=None))
        assert (result["status"], result["decisions"]) == ("no_action", [])


def test_an_asking_router_asks_only_about_the_named_kinds(report, router):
    with pytest.raises(DecisionRequired) as parked:
        router.invoke_with_context(request(report, ask=True), SimpleNamespace(decision=None))
    ask = parked.value.ask
    assert ask.recommendation["routes"] == {LOW_IOU: "mine"}

    answered = SimpleNamespace(decision=ask.recommendation)
    result = router.invoke_with_context(request(report, ask=True), answered)

    assert result["status"] == "proposed"
    assert {d["failure_id"] for d in result["decisions"]} == {
        failure["id"] for failure in report["failures"] if failure["kind"] == LOW_IOU
    }


def test_the_registered_router_takes_only_kinds(report, router):
    descriptor = FailureRouter.descriptor
    schema = router.registry.describe(descriptor.id, descriptor.version)["input_schema"]

    validate_json(request(report, ask=False), schema)
    with pytest.raises(ValueError):
        validate_json({**request(report, ask=False), "only_kinds": []}, schema)


def test_the_runner_lays_out_the_mining_round_with_its_step_builders():
    """The composed round through the runner's real builders (``runner.workflows.build`` lays out each
    round so): the gap analysis of the baseline evaluation, the route step (its iteration settings at
    round 1 of 1, only the named kind) and the mine step reading both, as in a DEFT round."""
    workflow = resolve_workflow(compose({"mine": True, "mine_kinds": [LOW_IOU]}))
    spec = SimpleNamespace(
        analyzer="analyze.m", failure_kinds=(LOW_IOU, "referring.false_presence"), supports_epochs=False
    )
    plan = StepPlan(
        runner=None,
        binding=SimpleNamespace(model="m", spec=spec),
        checkpoint={"sha256": "c"},
        datasets={"proxy": {"role": "proxy"}, "mining_pool": {"role": "mining_pool"}},
        kpi={},
        scoring=None,
        snapshots={},
        answerer=Answerer.AGENT,
        defaults=load_cv_defaults(),
        part="round",
    )
    baseline = {"$from": "baseline", "path": []}
    plan.slots.update({"evaluation": baseline, "accepted": baseline})
    plan.slots["analysis_request"] = {"$from": "baseline", "path": ["analysis_request"]}
    plan.rounds, plan.round = workflow.rounds({}), 1

    for step in workflow.round:
        step_builder(step["step"])(plan, f"i1_{step['id']}", resolve(options(step), {}, workflow.settings))

    steps = {step["id"]: step for step in plan.steps}
    assert list(steps) == ["i1_gap", "i1_route_settings", "i1_route", "i1_select"]
    route = steps["i1_route"]["input"]
    assert (route["only_kinds"], list(route["rules"]), route["ask"]) == ([LOW_IOU], [LOW_IOU], True)
    assert steps["i1_route_settings"]["input"]["round"] == steps["i1_route_settings"]["input"]["rounds"] == 1
    mine = steps["i1_select"]["input"]
    assert (steps["i1_select"]["component"], mine["heldout"]) == ("mine.m", [])
    assert mine["routing"]["$from"] == "i1_route" and mine["report"]["$from"] == "i1_gap"


def test_only_kinds_must_be_kinds_the_task_reports():
    plan = SimpleNamespace(binding=SimpleNamespace(spec=SimpleNamespace(failure_kinds=("a", "b"))))

    assert (only_kinds(plan, {}), only_kinds(plan, {"only_kinds": ["b"]})) == (None, ("b",))
    with pytest.raises(KhaiError, match="does not report"):
        only_kinds(plan, {"only_kinds": ["c"]})


# --- what the plan delivers


class Artifacts:
    """A run's artifact store: JSON written to files; a reference names its file."""

    def __init__(self, root):
        self.root, self.count = root, 0

    def put_json(self, document):
        self.count += 1
        path = self.root / f"artifact-{self.count}.json"
        path.write_text(json.dumps(document))
        return {"path": str(path)}

    def path(self, ref):
        return Path(ref["path"])


def run_of(components):
    steps = [{"id": key, "component": value} for key, value in components.items()]
    return {"id": "run-1", "graph": {"steps": steps}}


def mined_run(tmp_path, report):
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text('{"sample_id": "p1"}\n{"sample_id": "p2"}\n')
    chosen = [failure for failure in report["failures"] if failure["kind"] == LOW_IOU]
    routing = route_failures(report, {LOW_IOU: MINE_CALL}, _registry(), (LOW_IOU,))
    selection = {
        "schema_version": 1,
        "count": 2,
        "sample_ids": ["p1", "p2"],
        "pool": {"path": "pool"},
        "training_manifest": {"path": str(manifest)},
        "provenance": {"method": {"name": "knn_embedding"}},
    }
    results = {"i1_gap": report, "i1_route": routing, "i1_select": selection}
    run = run_of({"i1_gap": "analyze.m", "i1_route": "route.failures", "i1_select": "mine.m"})
    return results, run, chosen, manifest


def _registry():
    registry = default_registry()
    registry.register(Mine())
    return registry


def test_the_run_saves_what_it_mined_with_its_failures_by_kind_and_the_mined_rows(tmp_path, report):
    results, run, chosen, manifest = mined_run(tmp_path, report)
    bound = SimpleNamespace(runner=SimpleNamespace(artifacts=Artifacts(tmp_path)))

    made = _mined(results, run, bound)

    assert set(made) == {MINED_SELECTION, MINED_SAMPLES}
    assert made[MINED_SAMPLES] == manifest.as_uri()
    saved = json.loads(Path(made[MINED_SELECTION].removeprefix("file://")).read_text())
    queries = {sample for failure in chosen for sample in failure["sample_ids"]}
    assert (saved["count"], saved["sample_ids"]) == (2, ["p1", "p2"])
    assert saved["by_kind"] == [{"kind": LOW_IOU, "failures": len(chosen), "query_samples": len(queries)}]
    assert _mined(results, run_of({"i1_gap": "analyze.m"}), bound) == {}  # a run that mined nothing


def test_failures_by_kind_need_both_the_report_and_the_routing(report):
    assert mined_by_kind(None, {"decisions": []}) == [] and mined_by_kind(report, None) == []


def test_the_delivery_copies_the_selection_and_the_rows_and_the_card_summarizes_them(tmp_path):
    made = tmp_path / "made"
    made.mkdir()
    by_kind = [{"kind": "k", "failures": 1, "query_samples": 1}]
    selection = {"count": 2, "sample_ids": ["p1", "p2"], "by_kind": by_kind}
    (made / "selection.json").write_text(json.dumps(selection))
    (made / "rows.jsonl").write_text("{}\n{}\n")
    artifacts = {
        "mined_selection": (made / "selection.json").as_uri(),
        "mined_samples": (made / "rows.jsonl").as_uri(),
    }

    files = _deliver_files(tmp_path / "delivery", artifacts)

    assert files == {"mined_samples": "mined_samples.jsonl", "mined_selection": "mined_selection.json"}
    assert _mined_summary(tmp_path / "delivery", files) == {
        "count": 2,
        "by_kind": selection["by_kind"],
        "selection": "mined_selection.json",
        "samples": "mined_samples.jsonl",
    }
    assert _mined_summary(tmp_path / "delivery", {}) is None


def test_the_report_says_how_many_samples_were_mined_and_where_they_are():
    final = {
        "mined": {
            "count": 7,
            "by_kind": [{"kind": LOW_IOU, "failures": 2, "query_samples": 3}],
            "selection": "mined_selection.json",
            "samples": "mined_samples.jsonl",
        },
        "files": {"gap_report": "gap_report.json", "mined_samples": "mined_samples.jsonl"},
    }

    lines = run_record._delivered_lines(final)

    assert lines == [
        f"- **Mined:** 7 pool samples for {LOW_IOU} (2 failures); listed in mined_samples.jsonl",
        "- **Files delivered:** gap_report.json, mined_samples.jsonl",
    ]
    assert run_record._delivered_lines(None) == []


def test_a_mining_only_plans_report_says_what_it_found_and_mined(tmp_path, report):
    """The run record of a mining-only plan, from what its Data Gear session recorded (its round and what it
    made: the gap report, the selection and the mined rows): the outcome's gap analysis and mining, and
    a round that searched the data pool and trained nothing."""
    harness = Harness(tmp_path)
    plan_id = harness.create(mining_only())
    status = harness.reconcile_until_decision(plan_id)
    made = tmp_path / "made"
    made.mkdir()
    (made / "analysis.json").write_text(json.dumps(report))
    by_kind = [{"kind": LOW_IOU, "failures": 3, "query_samples": 1}]
    selection = {"count": 2, "sample_ids": ["p1", "p2"], "by_kind": by_kind}
    (made / "selection.json").write_text(json.dumps(selection))
    (made / "rows.jsonl").write_text("{}\n{}\n")
    made_files = {
        "gap_report": "analysis.json",
        "mined_selection": "selection.json",
        "mined_samples": "rows.jsonl",
    }
    harness.record_session(
        plan_id, [MINING_ROUND], {name: (made / file).as_uri() for name, file in made_files.items()}
    )

    finished = harness.service.finish(
        "finish-1", plan_id, {"kind": "completed", "judgment": judgment(status), "reason": "mined"}
    )

    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    assert record["header"]["headline"]["end_is"] == run_record.START  # nothing trained
    assert record["iterations"]["r1"]["how"] == "searched the data pool"
    outcome = record["outcome"]
    assert outcome["workflow"]["steps"] == ["evaluate", "analyze", "route", "mine"]
    assert outcome["gap_analysis"]["failure_groups"] == 9
    assert outcome["mining"] == {
        "mined": 2,
        "data_role": "pool",
        "method": "knn_embedding",
        "policy": {"top_k": 5, "max_samples": 200, "min_similarity": 0.5},
        "query_samples": 1,
        "similarity": {"min": 0.6, "max": 0.9},
        "by_kind": by_kind,
        "files": {"samples": "mined_samples.jsonl", "selection": "mined_selection.json"},
    }
    text = Path(finished["delivery"]["report"]).read_text()
    assert (
        "### Mining\n\n2 data-pool samples mined by knn_embedding (top_k 5, max_samples 200, min_similarity "
        "0.500), searching from 1 failed tuning-set samples; similarity 0.600 to 0.900."
    ) in text
    assert f"| {LOW_IOU} | 3 | 1 |" in text
    assert finished["delivery"]["outcome"] == outcome  # what the plan supervisor's final report quotes


# A mining-only round as a Data Gear session records it (``runner/report.iteration_records``): it analysed,
# routed and mined, and trained and evaluated nothing.
MINING_ROUND = {
    "iteration": 1,
    "root_causes": {
        "failures": [],
        "failed_queries": 3,
        "analyzed_queries": 5,
        "failed_map": {"before": None, "after": None},
        "grouped_queries": None,
        "top_confusions": [],
    },
    "action": {
        "method": "knn_embedding",
        "min_similarity": 0.5,
        "max_samples": 200,
        "top_k": 5,
        "seeds": 1,
        "selected": 2,
        "similarity": {"min": 0.6, "max": 0.9},
        "training_rows": None,
        "epochs": None,
    },
    "effect": {"metric_before": {"miou": 0.8}, "metric_after": {}, "map_change": None, "kept": None},
    "cost": {"gpu_seconds": 600.0, "execution_seconds": 600.0},
    "decisions": [],
}


# --- the catalog


def test_the_catalog_marks_the_steps_and_workflows_a_plan_cannot_run_yet(harness):
    planning = PlanCompiler(harness.context).input_requirements()

    steps = {step["id"]: step for step in planning["steps"]}
    for unbuilt in ("augment", "generate", "auto_label", "verify"):
        assert steps[unbuilt]["built"] is False and steps[unbuilt]["not_built"]
    for built in ("evaluate", "analyze", "route", "mine", "train", "keep_best"):
        assert steps[built]["built"] is True and "not_built" not in steps[built]
    workflows = {row["id"]: row for row in planning["workflows"]}
    assert workflows["deft_mining"]["built"] is True and "not_built_steps" not in workflows["deft_mining"]
    assert workflows["deft"]["built"] is False
    assert set(workflows["deft"]["not_built_steps"]) == {"augment", "generate", "auto_label", "verify"}
    # the Model Gear's fit ladder is not built either: neither of its workflows can run yet
    assert workflows["compress"]["not_built_steps"] == ["fit", "measure_students"]
    assert workflows["quantize"]["not_built_steps"] == ["fit"]


def _deft_mine_heldout(datasets):
    """The ``heldout`` of a DEFT mine step's request built against ``datasets`` staged."""
    workflow = resolve_workflow("deft_mining")
    step = next(step for step in workflow.round if step["step"] == "mine")
    spec = SimpleNamespace(
        analyzer="analyze.m", failure_kinds=(LOW_IOU,), supports_epochs=False
    )
    plan = StepPlan(
        runner=None,
        binding=SimpleNamespace(model="m", spec=spec),
        checkpoint={"sha256": "c"},
        datasets=datasets,
        kpi={},
        scoring=None,
        snapshots={},
        answerer=Answerer.AGENT,
        defaults=load_cv_defaults(),
        part="round",
    )
    plan.slots["routing"] = {"$from": "i1_route", "path": []}
    plan.slots["report"] = {"$from": "i1_gap", "path": []}
    plan.rounds, plan.round = workflow.rounds({}), 1
    step_builder("mine")(plan, "i1_select", resolve(options(step), {}, workflow.settings))
    return plan.steps[-1]["input"]["heldout"]


def test_the_mine_step_holds_out_only_the_roles_staged():
    """A DEFT run without a benchmark still builds: the role is optional, so the mine step holds out
    only the roles staged (a missing one is skipped, not a KeyError)."""
    staged = {"proxy": {"role": "proxy"}, "mining_pool": {"role": "mining_pool"}}

    assert _deft_mine_heldout(staged) == []
    assert _deft_mine_heldout({**staged, "benchmark": {"role": "benchmark"}}) == [
        {"role": "benchmark"}
    ]
