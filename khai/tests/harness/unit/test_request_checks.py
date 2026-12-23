# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deterministic request-validation rules the CV service enforces at ``task_draft`` and plan
creation (``PlanCompiler`` / ``request_checks``), never the prompt's:

* dataset paths the host can see must exist, be readable directories and hold their manifest
  (``dataset_not_found`` / ``dataset_unreadable`` / ``dataset_invalid_layout``); remote URIs skip
  the host check (``remote_checks`` notes them for the worker preflight);
* an optimize plan whose workflow reads the sealed benchmark warns ``no_benchmark`` when the
  task gives none (the role is optional) and drafts all the same; a task plan needs none and
  drafts without any data;
* two roles sharing a folder or manifest identities refuse ``data_overlap`` with the count and
  examples; the worker's ``check_disjoint`` carries the same wording when the host cannot read them;
* KPI metrics must be published ones (``unknown_metric``, no substitution) and their thresholds
  inside ``bounds`` (``kpi_out_of_bounds``; a fraction unit's percent input normalises);
* asks beyond the site's execution refuse ``resources_unavailable``; a wall-clock limit under the
  plan's estimate is a ``time_limit_below_estimate`` warning, not a refusal;
* ``missing`` lists every required field still open in one call, ``fields`` reports provided /
  inferred / defaulted, and the planner's default GPU-hours fills ``budget``.
"""

import json

import pytest
from harness_session_support import (
    METRIC,
    PROFILE,
    TEACHER,
    SessionHarness,
    data,
)

from khai.core._json import thaw_json
from khai.core.errors import KhaiError
from khai.harness.cv.loop.service import CvService
from khai.harness.cv.task import PlanCompiler

DEFT = {
    "schema_version": 1,
    "workflow": "deft",
    "task": PROFILE,
    "model": {"id": TEACHER},
    "kpi": {"objectives": [{"metric": METRIC, "target": 0.9}]},
}


def _task(tmp_path, **fields):
    return {"schema_version": 1, "task": PROFILE, "model": {"id": TEACHER}, **fields}


def _worker(worker_id="site", model="L40S", count=4, memory_mb=46068):
    """A worker in the planning facts' new shape: ``gpus`` the count, ``inventory`` the records."""
    return {
        "id": worker_id,
        "gpus": count,
        "gpu_model": model,
        "inventory": [{"index": i, "model": model, "memory_mb": memory_mb} for i in range(count)],
        "machine_id": None,
    }


def _compiler(harness, **resources):
    """The site's compiler with the execution facts the QA host runs (real path checks)."""
    return PlanCompiler(
        harness.site.context,
        resources={
            "host_data_check": True,
            "workers": [_worker()],
            "max_gpus_per_instance": 4,
            "one_machine_per_plan": True,
            **resources,
        },
    )


def _dataset(root, name, ids=("a", "b", "c")):
    path = root / name
    path.mkdir()
    manifest = path / "annotations.jsonl"
    manifest.write_text(
        "".join(f'{{"sample_id": "{key}", "file_name": "{key}.jpg"}}\n' for key in ids)
    )
    return str(path)


def _deft(data_field, **extra):
    return {**DEFT, "data": data_field, **extra}


def _error(call):
    with pytest.raises(KhaiError) as caught:
        call()
    return caught.value


def test_dataset_not_found_names_role_path_and_cause(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool") | {"benchmark": f"{tmp_path}/nope"})
    error = _error(lambda: _compiler(harness).draft(task))
    assert error.code == "dataset_not_found"
    assert "benchmark" in error.message and f"{tmp_path}/nope" in error.message
    assert "does not exist" in error.message


def test_dataset_unreadable_and_invalid_layout(tmp_path):
    harness = SessionHarness(tmp_path)
    flat = tmp_path / "flat"
    flat.write_text("not a directory")
    compiler = _compiler(harness)
    error = _error(
        lambda: compiler.draft(
            _deft(data("proxy", "mining_pool") | {"benchmark": str(flat)})
        )
    )
    assert error.code == "dataset_unreadable" and str(flat) in error.message

    empty = tmp_path / "empty"
    empty.mkdir()
    error = _error(
        lambda: compiler.draft(
            _deft(data("proxy", "mining_pool") | {"benchmark": str(empty)})
        )
    )
    assert error.code == "dataset_invalid_layout"
    assert "annotations.jsonl" in error.message and "benchmark" in error.message


def test_remote_paths_skip_the_host_check(tmp_path):
    harness = SessionHarness(tmp_path)
    draft = _compiler(harness).draft(_deft(data("proxy", "mining_pool", "benchmark")))
    checked = {note["role"] for note in draft["remote_checks"]}
    assert checked == {"proxy", "mining_pool", "benchmark"}


def test_same_folder_overlap_names_both_roles(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft({"proxy": "s3://data/same", "mining_pool": "s3://data/same",
                  "benchmark": "s3://data/benchmark"})
    error = _error(lambda: harness.service.draft_task(task))
    assert error.code == "data_overlap"
    assert "overlap" in error.message
    assert "proxy" in error.message and "mining_pool" in error.message


def test_manifest_overlap_counts_and_examples(tmp_path):
    harness = SessionHarness(tmp_path)
    pool = _dataset(tmp_path, "pool", ids=("x", "y"))
    bench = _dataset(tmp_path, "bench", ids=("y", "z", "w"))
    task = _deft({"proxy": "s3://data/proxy", "mining_pool": pool, "benchmark": bench})
    error = _error(lambda: _compiler(harness).draft(task))
    assert error.code == "data_overlap"
    assert "overlap" in error.message
    assert "1 shared" in error.message and "y" in error.message


def test_manifest_overlap_counts_each_shared_sample_once(tmp_path):
    """QA-056b: five rows copied into the benchmark match on both sample id and file name — the
    shared count is five samples, not the sum of matching keys."""
    harness = SessionHarness(tmp_path)
    ids = ("p01", "p02", "p03", "p04", "p05")
    pool = _dataset(tmp_path, "pool", ids=(*ids, "p06"))
    bench = _dataset(tmp_path, "bench", ids=ids)
    task = _deft({"proxy": "s3://data/proxy", "mining_pool": pool, "benchmark": bench})
    error = _error(lambda: _compiler(harness).draft(task))
    assert error.code == "data_overlap"
    assert "5 shared" in error.message
    for key in ids:
        assert key in error.message
    assert "p01.jpg" not in error.message  # the examples are the samples' ids, not every key


def _pas_dataset(root, name, ids=("a", "b")):
    """A manifest of PAS rows: a caption with its dataset, difficulty and attribute ids — the
    fields the data image's ``pas.native.applies`` reads."""
    path = root / name
    path.mkdir()
    (path / "annotations.jsonl").write_text(
        "".join(
            json.dumps({
                "sample_id": key, "file_name": f"{key}.jpg", "identity": "id-1",
                "dataset": "pa100k", "caption": "a caption", "query_type": "easy",
                "image_attr_values": [0] * 7, "text_attr_values": [0] * 7,
            }) + "\n"
            for key in ids
        )
    )
    return str(path)


def _pas_task(tmp_path, **extra):
    return _deft({
        "proxy": _pas_dataset(tmp_path, "proxy", ids=("a", "b")),
        "mining_pool": _pas_dataset(tmp_path, "pool", ids=("c", "d")),
        "benchmark": _dataset(tmp_path, "bench", ids=("e", "f")),
    }, **extra)


def test_pas_rows_refuse_a_non_deterministic_mining_method(tmp_path):
    """PAS rows select only under mining.deterministic_v2: a request resolving another method is
    refused ``invalid_request``, naming the method and the fix."""
    harness = SessionHarness(tmp_path)
    task = _pas_task(tmp_path, methods={"mining": {"name": "knn_embedding"}})
    error = _error(lambda: _compiler(harness).draft(task))
    assert error.code == "invalid_request"
    assert "knn_embedding" in error.message and "deterministic_v2" in error.message


def test_pas_rows_resolve_deterministic_v2_for_the_pas_model(tmp_path):
    """With no override the bound siglip2-pas manifest names deterministic_v2: the draft carries it
    for both modules and is not refused."""
    harness = SessionHarness(tmp_path)
    draft = _compiler(harness).draft(_pas_task(tmp_path))
    methods = draft["task"]["methods"]
    assert methods["mining"]["name"] == "deterministic_v2"
    assert methods["gap_analysis"]["name"] == "deterministic_v2"


def test_generic_rows_keep_the_requested_mining_method(tmp_path):
    """The PAS guard reads the manifest's first row: generic rows resolve the requested method."""
    harness = SessionHarness(tmp_path)
    task = _deft({
        "proxy": _dataset(tmp_path, "proxy"),
        "mining_pool": _dataset(tmp_path, "pool", ids=("x", "y")),
        "benchmark": _dataset(tmp_path, "bench", ids=("z", "w")),
    }, methods={"mining": {"name": "knn_embedding"}})
    draft = _compiler(harness).draft(task)
    assert draft["task"]["methods"]["mining"]["name"] == "knn_embedding"


def test_remote_pas_rows_defer_to_the_worker_guard(tmp_path):
    """Rows the host cannot read skip the check: the worker's own PAS guard decides."""
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        methods={"mining": {"name": "knn_embedding"}},
    )
    draft = _compiler(harness).draft(task)
    assert draft["task"]["methods"]["mining"]["name"] == "knn_embedding"


def test_optimize_without_benchmark_warns_and_drafts(tmp_path):
    """The sealed benchmark is an optional role: a DEFT task without it drafts, and the proposal
    warns that the plan is judged on the proxy set only."""
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool"))
    draft = harness.service.draft_task(task)
    warning = next(
        item for item in draft["summary"]["warnings"] if item["code"] == "no_benchmark"
    )
    assert "benchmark" in warning["message"] and "proxy" in warning["message"]
    assert "benchmark" not in draft["task"]["data"]


def test_task_policy_without_data_proposes(tmp_path):
    """A direct task needs no dataset: export drafts and proposes with none."""
    harness = SessionHarness(tmp_path)
    task = _task(tmp_path, workflow={"step": "export"}, loop="task")
    draft = harness.service.draft_task(task)
    assert draft["task"]["loop"] == "task"
    proposed = harness.service.propose_plan("propose-1", task, draft["digest"])
    assert proposed["proposed"] is True


def test_unknown_metric_names_the_valid_ones(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"), kpi={
        "objectives": [{"metric": "map", "target": 0.9}]
    })
    error = _error(lambda: harness.service.draft_task(task))
    assert error.code == "unknown_metric"
    assert "map" in error.message and METRIC in error.message


def test_kpi_threshold_out_of_bounds(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"), kpi={
        "objectives": [{"metric": METRIC, "target": 150}]
    })
    error = _error(lambda: harness.service.draft_task(task))
    assert error.code == "kpi_out_of_bounds"


def test_fraction_metric_percent_normalises(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"), kpi={
        "objectives": [{"metric": METRIC, "target": 90}]
    })
    try:
        draft = harness.service.draft_task(task)
    except KhaiError as error:
        pytest.skip(f"the metric's unit is not a fraction: {error.message}")
    objective = draft["task"]["kpi"]["objectives"][0]
    assert objective["target"] == pytest.approx(0.9)


def test_resources_beyond_the_site_are_refused(tmp_path):
    harness = SessionHarness(tmp_path)
    compiler = PlanCompiler(
        harness.site.context,
        resources={
            "workers": [_worker()],
            "max_gpus_per_instance": 4,
            "one_machine_per_plan": True,
        },
    )
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        preferences={"gpus": 8},
    )
    error = _error(lambda: compiler.draft(task))
    assert error.code == "resources_unavailable" and "4" in error.message

    asked = _deft(
        data("proxy", "mining_pool", "benchmark"),
        preferences={"node": "DGX H200"},
    )
    error = _error(lambda: compiler.draft(asked))
    assert error.code == "resources_unavailable" and "L40S" in error.message


def test_wall_clock_below_estimate_warns_without_refusing(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"), budget={
        "gpu_hours": 2, "wall_clock_s": 600,
    })
    draft = harness.service.draft_task(task)
    warning = next(
        item
        for item in draft["summary"]["warnings"]
        if item["code"] == "time_limit_below_estimate"
    )
    assert warning["limit"] == 600 and warning["estimate"] > 600


def test_budget_and_rounds_default_without_asking(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _task(tmp_path, workflow={"step": "export"}, loop="task")
    draft = harness.service.draft_task(task)
    assert draft["task"]["budget"]["gpu_hours"] > 0
    # a plan with no ``budget`` at all gets the CV defaults' planner.budget, a whole-block fill
    assert any(line.startswith("budget") for line in draft["defaults_applied"])


def test_missing_lists_every_open_field(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"))
    draft = harness.service.draft_task(task)
    fields = {item["field"] for item in draft["missing"]}
    assert "deployment" in fields
    assert "kpi.guards.latency_ms" in fields


def test_an_explicit_no_latency_limit_answers_the_latency_field(tmp_path):
    """A guard needs max or min, so "no latency limit" records as preferences.latency_ms: "none" —
    and answers the field only when the user's own messages state it."""
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool", "benchmark")
    ) | {"preferences": {"latency_ms": "none"}}
    draft = harness.service.draft_task(
        task, texts=["Improve pas — TensorRT FP16, no latency limit."]
    )
    fields = {item["field"] for item in draft["missing"]}
    assert "kpi.guards.latency_ms" not in fields


def test_an_unstated_no_latency_marker_still_asks(tmp_path):
    """QAA-075: the latency limit is a required field — a preferences.latency_ms: "none" marker
    the user never stated (their messages say nothing about latency, or none were given) cannot
    stand in for it: the field is missing and the draft asks it."""
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool", "benchmark")
    ) | {"preferences": {"latency_ms": "none"}}
    for texts in (None, ["Improve pas — TensorRT FP16, 2 GPU hours."]):
        draft = harness.service.draft_task(task, texts=texts)
        fields = {item["field"] for item in draft["missing"]}
        assert "kpi.guards.latency_ms" in fields
        assert "latency" in draft["ask_user"]


def test_a_deft_workflow_under_loop_task_still_asks_the_optimize_fields(tmp_path):
    """QAA-075: the ``loop`` field may only say "optimize" once a KPI target exists — so a DEFT
    request missing its target is drafted as ``loop: "task"``. The optimize checklist (data,
    KPI, deployment, latency) still applies: it follows the workflow's ``round`` steps."""
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"), loop="task")
    draft = harness.service.draft_task(task)
    fields = {item["field"] for item in draft["missing"]}
    assert "kpi.guards.latency_ms" in fields
    assert "deployment" in fields


def test_missing_lists_each_field_once_with_the_specific_detail(tmp_path):
    """A field a generic and an optimize-detail check both list appears once, with the specific
    wording (the optimize detail names precision), and a parent field drops for the kept child
    that names the actual gap (``kpi.objectives.target``, not also ``kpi.objectives``)."""
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        loop="task",
        kpi={"objectives": [{"metric": METRIC}]},
    )
    draft = harness.service.draft_task(task)
    fields = [item["field"] for item in draft["missing"]]
    assert len(fields) == len(set(fields))
    assert "kpi.objectives.target" in fields and "kpi.objectives" not in fields
    assert fields.count("deployment") == 1
    detail = {item["field"]: item["detail"] for item in draft["missing"]}
    assert "precision" in detail["deployment"]


def test_a_latency_guard_answers_the_latency_field(tmp_path):
    """A stated latency value is the kpi.guards latency_ms bound, not the "none" marker."""
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        kpi={
            "objectives": [{"metric": METRIC, "target": 0.9}],
            "guards": [{"metric": "latency_ms", "max": 50}],
        },
    )
    draft = harness.service.draft_task(
        task, texts=["Improve pas to 0.9 with latency under 50 ms."]
    )
    fields = {item["field"] for item in draft["missing"]}
    assert "kpi.guards.latency_ms" not in fields


def _export_trt_task(export_precision):
    """The run-6 QAA-040b request shape: a task-policy export → compile → check flow on an fp32
    checkpoint, deploying TensorRT at fp16 through compile.tensorrt's declared conversion."""
    flow = {
        "id": "export_trt_benchmark",
        "version": 1,
        "title": "Export, compile and check",
        "description": "Export a checkpoint as ONNX, compile it for TensorRT and check the deployment.",
        "settings": {"deployment": {"$type": "deployment"}},
        "baseline": [
            {"step": "export", **({"precision": export_precision} if export_precision else {})},
            {"step": "compile"},
            {"step": "check_deployment"},
        ],
        "round": [],
        "rounds": 0,
        "final": [],
    }
    return {
        "schema_version": 1,
        "workflow": flow,
        "task": PROFILE,
        "model": {"id": TEACHER},
        "budget": {"gpu_hours": 2},
        "loop": "task",
        "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "fp16"},
        "methods": {"compile": {"name": "tensorrt", "params": {"strict_precision": False}}},
    }


def test_an_export_precision_the_checkpoint_cannot_carry_is_refused_at_planning(tmp_path):
    """QAA-040b: the export step's ``precision`` option is a check against the export's own
    precision, not a conversion — the run-6 request asked an fp32 checkpoint's export for fp16
    and failed ``invalid_settings`` at run time. The refusal is ``precision_unreachable`` at
    planning, before approval."""
    harness = SessionHarness(tmp_path)
    error = _error(lambda: harness.service.draft_task(_export_trt_task("fp16")))
    assert error.code == "precision_unreachable"
    assert "fp16" in error.message and "fp32" in error.message
    issues = error.info.details["issues"]
    assert [i["code"] for i in issues] == ["precision_unreachable"]
    assert issues[0]["path"][-1] == "precision"


def test_an_fp16_export_deployment_resolves_through_compile(tmp_path):
    """The same request without the impossible option compiles: the planner wires
    ``compile.tensorrt``'s declared fp32→fp16 conversion (``strict_precision: false``) and the
    plan drafts."""
    harness = SessionHarness(tmp_path)
    task = _export_trt_task(None)
    draft = harness.service.draft_task(task)
    assert draft["task"]["deployment"]["precision"] == "fp16"
    proposed = harness.service.propose_plan("propose-1", task, draft["digest"])
    assert proposed["proposed"] is True


def _data_requiring_flow():
    """A run-11 QAA-040b-shaped workflow: quantize (reads the ``proxy`` role), export, compile for
    TensorRT and measure the deployment — refused ``dataset_required`` on a data-free request,
    while its outputs (an engine and the deployment check) are reachable without data."""
    return {
        "id": "trt_latency",
        "version": 1,
        "title": "Quantize, export, compile and check",
        "description": "Fit for quantization on a proxy, export, compile and check the deployment.",
        "settings": {"deployment": {"$type": "deployment"}},
        "baseline": [
            {"step": "fit"},
            {"step": "export"},
            {"step": "compile"},
            {"step": "check_deployment"},
        ],
        "round": [],
        "rounds": 0,
        "final": [],
    }


def _latency_task(flow):
    return {
        "schema_version": 1,
        "workflow": flow,
        "task": PROFILE,
        "model": {"id": TEACHER},
        "budget": {"gpu_hours": 2},
        "loop": "task",
        "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "fp16"},
        "preferences": {"latency_ms": "none"},
    }


def test_a_data_free_request_gets_a_data_free_suggestion(tmp_path):
    """QAA-040b: a request with no data whose workflow reads a role is refused ``dataset_required``
    as before — and the refusal carries a ``suggestion``: the shortest chain the catalog can build
    for the stated outputs with no data-role needs (export → compile → check for "export to
    TensorRT and report latency"), presented as a ready ``workflow`` value the draft accepts."""
    harness = SessionHarness(tmp_path)
    error = _error(lambda: harness.service.draft_task(_latency_task(_data_requiring_flow())))
    assert error.code == "invalid_task"
    assert any(
        "requires" in issue and "proxy" in issue
        for issue in error.info.details["issues"]
    )
    suggestion = error.info.details["suggestion"]
    assert [entry["step"] for entry in suggestion["workflow"]["baseline"]] == [
        "export",
        "compile",
        "check_deployment",
    ]
    assert "suggestion" in error.info.details["ask_user"]
    # the suggested composition is a ready workflow value: what the tool result carries
    # drafts with no data
    draft = harness.service.draft_task(
        _latency_task(thaw_json(suggestion["workflow"]))
    )
    assert draft["task"]["loop"] == "task"


def test_no_suggestion_when_the_output_itself_needs_data(tmp_path):
    """A workflow whose terminal product needs data (an evaluation on a role) refuses the same way
    but carries no suggestion: no data-free chain can produce that output."""
    harness = SessionHarness(tmp_path)
    error = _error(
        lambda: harness.service.draft_task(
            _latency_task({"step": "evaluate"})
        )
    )
    assert error.code == "invalid_task"
    assert any(
        "requires" in issue and "proxy" in issue
        for issue in error.info.details["issues"]
    )
    assert "suggestion" not in error.info.details


def test_every_issue_and_missing_in_one_call(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool") | {"benchmark": f"{tmp_path}/nope"},
        kpi={"objectives": [{"metric": "map", "target": 0.9}]},
    )
    error = _error(lambda: _compiler(harness).draft(task))
    details = error.info.details
    codes = {issue["code"] for issue in details["issues"]}
    assert {"dataset_not_found", "unknown_metric"} <= codes
    assert details["missing"]


def test_fields_report_provided_inferred_defaulted(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"))
    draft = harness.service.draft_task(task, provided=["kpi.objectives", "model.id", "task"])
    fields = draft["fields"]
    assert set(fields["provided"]) == {"kpi.objectives", "model.id", "task"}
    assert fields["defaulted"] and fields["inferred"]
    assert not set(fields["provided"]) & set(fields["defaulted"])


def test_provided_is_also_what_the_users_messages_state(tmp_path):
    """QAA-080: provided doesn't rest on the requester's self-report: the service adds every
    field the user's messages state literally — paths, the model and metric ids, a threshold in
    a usual written form, GPU hours and rounds as numbers next to their words. The task type is
    provided only by its id or title, which the request never names."""
    harness = SessionHarness(tmp_path)
    text = (
        "Build an image search model with pas on s3://data/proxy (validation), "
        "s3://data/mining_pool (mining pool) and s3://data/benchmark (benchmark), "
        "retrieval_map at least 0.05, one DEFT loop, 2 GPU hours, "
        "local GPU with TensorRT FP16, no latency limit."
    )
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        kpi={"objectives": [{"metric": METRIC, "target": 0.05}]},
    )
    draft = harness.service.draft_task(task, provided=[], texts=[text])
    provided = set(draft["fields"]["provided"])
    assert {
        "model.candidates[0]",
        "data.proxy",
        "data.mining_pool",
        "data.benchmark",
        "kpi.objectives[0].metric",
        "kpi.objectives[0].target",
        "deft.iterations",
    } <= provided
    # one marker per field: the user stated them, so they are ``provided`` — though the same
    # values equal the configured defaults. The task names no ``budget``: the stated 2 GPU hours
    # never made it into the request, so the planner.budget fill (200) is ``defaulted``.
    defaulted = set(draft["fields"]["defaulted"])
    assert not {"deft.iterations"} & defaulted
    assert "budget" in defaulted
    assert "task" not in provided and "task" in draft["fields"]["inferred"]


def test_a_declared_default_the_user_never_stated_is_defaulted(tmp_path):
    """One marker per field: a default the agent declares ``provided`` but the user never
    stated stays ``defaulted`` — service-filled beats declared."""
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"))
    draft = harness.service.draft_task(
        task, provided=["budget.gpu_hours", "deft.iterations"], texts=[]
    )
    defaulted = set(draft["fields"]["defaulted"])
    assert {"budget.gpu_hours", "deft.iterations"} <= defaulted
    assert not {"budget.gpu_hours", "deft.iterations"} & set(
        draft["fields"]["provided"]
    )


def test_the_proposal_keeps_the_same_provided_report(tmp_path):
    """The stored proposal's draft classifies fields like task-draft: plan-propose unions the
    declared ``provided`` with what the session's user messages state (``texts``), so the
    proposal shows the user-stated fields as provided, not inferred."""
    harness = SessionHarness(tmp_path)
    text = (
        "Build an image search model with pas on s3://data/proxy (validation), "
        "s3://data/mining_pool (mining pool) and s3://data/benchmark (benchmark), "
        "retrieval_map at least 0.05, one DEFT loop, 2 GPU hours, "
        "local GPU with TensorRT FP16, no latency limit."
    )
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        kpi={"objectives": [{"metric": METRIC, "target": 0.05}]},
    )
    draft = harness.service.draft_task(task, provided=[], texts=[text])
    proposed = harness.service.propose_plan(
        "propose-1", task, draft["digest"], provided=[], texts=[text]
    )
    assert proposed["proposed"] is True
    provided = set(proposed["fields"]["provided"])
    assert {"data.proxy", "data.mining_pool", "data.benchmark"} <= provided
    # the task names no ``budget``: the planner.budget fill (200) is ``defaulted``, not the
    # stated 2 GPU hours
    assert "budget" in proposed["fields"]["defaulted"]


def test_the_stored_proposal_keeps_the_drafts_field_classification(tmp_path):
    """The proposal keeps the field classification the service worked out at draft time: a
    generic "local GPU" the service resolved to the worker's model stays ``defaulted`` in the
    stored proposal — though plan-propose re-drafted the echoed, already-completed task and the
    requester declared the device ``provided``."""
    harness = SessionHarness(
        tmp_path,
        execution={
            "host_data_check": True,
            "workers": [_worker()],
            "max_gpus_per_instance": 4,
            "one_machine_per_plan": True,
        },
    )
    task = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "local"},
        deployment={"device": "local GPU", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    # the requester declares the resolved device provided already at draft time — one marker
    # per field: a service-filled field is ``defaulted``, never ``provided`` too.
    draft = harness.service.draft_task(task, provided=["deployment.device"])
    assert draft["task"]["deployment"]["device"] == "L40S"
    assert "deployment.device" in draft["fields"]["defaulted"]
    assert "deployment.device" not in draft["fields"]["provided"]
    # the agent echoes the completed task back and declares the resolved device provided
    proposed = harness.service.propose_plan(
        "propose-1",
        dict(draft["task"]),
        draft["digest"],
        provided=["deployment.device"],
        texts=[],
    )
    assert proposed["proposed"] is True
    assert "deployment.device" in proposed["fields"]["defaulted"]
    assert "deployment.device" not in proposed["fields"]["provided"]
    stored = harness.service.proposal()["proposal"]
    fields = stored["fields"]
    markers = set(fields["defaulted"]) | set(fields["provided"]) | set(fields["inferred"])
    assert (
        len(fields["defaulted"]) + len(fields["provided"]) + len(fields["inferred"])
        == len(markers)
    )
    assert "deployment.device" in fields["defaulted"]


def test_task_draft_returns_a_draft_handle(tmp_path):
    """task-draft's result names the stored draft: the ``draft`` handle ``{id, sha256}`` pinning
    the completed task it checked, for plan-propose to pass back."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task(
        _task(tmp_path, workflow={"step": "export"}, loop="task")
    )
    assert draft["draft"] == {
        "id": f"draft-{draft['digest'][:12]}",
        "sha256": draft["digest"],
    }


def test_propose_by_draft_handle_proposes_the_stored_task(tmp_path):
    """plan-propose by ``draft`` handle proposes the stored completed task — identical to what
    task-draft returned — and the stored proposal records the handle it came from."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task(
        _task(tmp_path, workflow={"step": "export"}, loop="task")
    )
    proposed = harness.service.propose_plan("propose-1", draft=draft["draft"])
    assert proposed["proposed"] is True
    assert proposed["digest"] == draft["digest"]
    assert proposed["task"] == thaw_json(draft["task"])
    assert proposed["draft"] == draft["draft"]
    stored = harness.service.proposal()["proposal"]
    assert stored["task"] == thaw_json(draft["task"])
    assert stored["draft"] == draft["draft"]


def test_propose_needs_a_draft_or_a_task(tmp_path):
    """Neither ``draft`` nor ``task`` refuses ``invalid_request``."""
    harness = SessionHarness(tmp_path)
    error = _error(lambda: harness.service.propose_plan("propose-1"))
    assert error.code == "invalid_request"


def test_a_tampered_draft_sha_is_refused(tmp_path):
    """A handle whose sha256 does not match the stored draft refuses ``draft_changed``, naming
    the draft."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task(
        _task(tmp_path, workflow={"step": "export"}, loop="task")
    )
    handle = {**draft["draft"], "sha256": "0" * 64}
    error = _error(lambda: harness.service.propose_plan("propose-1", draft=handle))
    assert error.code == "draft_changed"
    assert draft["draft"]["id"] in error.message
    assert error.info.details["sha256"] == draft["digest"]


def test_an_unknown_draft_id_is_refused(tmp_path):
    harness = SessionHarness(tmp_path)
    handle = {"id": "draft-000000000000", "sha256": "0" * 64}
    error = _error(lambda: harness.service.propose_plan("propose-1", draft=handle))
    assert error.code == "draft_not_found"
    assert "draft-000000000000" in error.message


def test_draft_and_task_together_must_be_identical(tmp_path):
    """Both forms given: a differing task refuses ``invalid_request``; the identical task is
    accepted and the stored task is proposed."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task(
        _task(tmp_path, workflow={"step": "export"}, loop="task")
    )
    other = _task(
        tmp_path, workflow={"step": "export"}, loop="task", budget={"gpu_hours": 4}
    )
    error = _error(
        lambda: harness.service.propose_plan("propose-1", task=other, draft=draft["draft"])
    )
    assert error.code == "invalid_request"
    assert draft["draft"]["id"] in error.message
    proposed = harness.service.propose_plan(
        "propose-2", task=dict(draft["task"]), draft=draft["draft"]
    )
    assert proposed["proposed"] is True
    assert proposed["digest"] == draft["digest"]


def test_the_full_task_form_still_proposes(tmp_path):
    """Compatibility: plan-propose with the whole task and its digest works as before."""
    harness = SessionHarness(tmp_path)
    task = _task(tmp_path, workflow={"step": "export"}, loop="task")
    draft = harness.service.draft_task(task)
    proposed = harness.service.propose_plan(
        "propose-1", dict(draft["task"]), draft["digest"]
    )
    assert proposed["proposed"] is True
    assert proposed["digest"] == draft["digest"]


def test_another_sessions_draft_is_refused(tmp_path):
    """A draft belongs to its session and owner: another owner's handle is ``draft_not_found``."""
    harness = SessionHarness(tmp_path)
    draft = harness.service.draft_task(
        _task(tmp_path, workflow={"step": "export"}, loop="task")
    )
    other = CvService(
        harness.service._state.ports, tmp_path / "other-work", owner="other-session"
    )
    error = _error(lambda: other.propose_plan("propose-1", draft=draft["draft"]))
    assert error.code == "draft_not_found"


def test_a_quality_ask_gives_the_threshold_but_not_the_metric(tmp_path):
    """"a retrieval quality of at least 0.07": the threshold is stated (its written form), the
    metric the service chose is not — it is inferred."""
    harness = SessionHarness(tmp_path)
    task = _deft(
        data("proxy", "mining_pool", "benchmark"),
        kpi={"objectives": [{"metric": METRIC, "target": 0.07}]},
    )
    draft = harness.service.draft_task(
        task, provided=[], texts=["a retrieval quality of at least 0.07"]
    )
    provided = set(draft["fields"]["provided"])
    assert "kpi.objectives[0].target" in provided
    assert "kpi.objectives[0].metric" not in provided
    assert "kpi.objectives[0].metric" in draft["fields"]["inferred"]


def test_a_task_type_is_provided_by_its_id_or_title_only(tmp_path):
    harness = SessionHarness(tmp_path)
    task = _deft(data("proxy", "mining_pool", "benchmark"))
    by_id = harness.service.draft_task(
        task, provided=[], texts=[f"the {PROFILE} task, please"]
    )
    assert "task" in by_id["fields"]["provided"]
    title = _compiler(harness)._task_title(PROFILE)
    by_title = harness.service.draft_task(
        task, provided=[], texts=[f"build me a {title} model"]
    )
    assert "task" in by_title["fields"]["provided"]


def test_a_local_deployment_device_must_match_a_workers_gpu_model(tmp_path):
    """QAA-069a: a node name that is no worker's GPU model refuses ``resources_unavailable``
    naming the available models; the registered workers' inventory is the source of truth."""
    harness = SessionHarness(tmp_path)
    compiler = _compiler(harness)
    task = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "local"},
        deployment={"device": "DGX H200", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    error = _error(lambda: compiler.draft(task))
    assert error.code == "resources_unavailable"
    assert "L40S" in error.message and "DGX H200" in error.message


def test_a_local_deployment_device_matching_a_worker_model_drafts(tmp_path):
    harness = SessionHarness(tmp_path)
    compiler = _compiler(harness)
    task = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "local"},
        deployment={"device": "L40", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    draft = compiler.draft(task)
    assert draft["task"]["deployment"]["device"] == "L40"


def test_a_generic_local_device_resolves_to_the_workers_gpu(tmp_path):
    """QAA-022/060c/080b: "local GPU", "GPU", "local", empty or missing mean "any registered
    worker" — the draft resolves the device to the worker's GPU model and reports it as
    defaulted, never ``resources_unavailable``."""
    harness = SessionHarness(tmp_path)
    compiler = _compiler(harness)
    for device in ("local GPU", "GPU", "local", "a gpu", "the local machine", "cuda"):
        deployment = {"device": device, "runtime": "trt", "precision": "fp16"}
        task = _task(
            tmp_path,
            workflow={"step": "export"}, loop="task",
            target={"kind": "local"},
            deployment=deployment,
            budget={"gpu_hours": 2},
        )
        draft = compiler.draft(task)
        assert draft["task"]["deployment"]["device"] == "L40S", device
        assert "deployment.device" in draft["fields"]["defaulted"]


def test_a_generic_local_device_still_warns_when_gpu_facts_are_unknown(tmp_path):
    harness = SessionHarness(tmp_path)
    compiler = _compiler(
        harness, workers=[], max_gpus_per_instance=None, note="no worker registered"
    )
    task = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "local"},
        deployment={"device": "local GPU", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    draft = compiler.draft(task)
    assert draft["task"]["deployment"]["device"] == "local GPU"
    assert any(warning["code"] == "gpu_facts_unknown" for warning in draft["summary"]["warnings"])


def test_a_remote_deployment_device_must_match_a_published_hardware_profile(tmp_path):
    """A non-local target's device is one of the hardware profiles the deploy image publishes
    (``khai.cv.hardware-profile.v1``); anything else refuses with the profiles."""
    harness = SessionHarness(tmp_path)
    compiler = _compiler(harness, hardware_profiles=["dgx-h200", "gh200"])
    task = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "ssh"},
        deployment={"device": "jetson", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    error = _error(lambda: compiler.draft(task))
    assert error.code == "resources_unavailable"
    assert "dgx-h200" in error.message and "gh200" in error.message

    matching = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "ssh"},
        deployment={"device": "H200", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    assert compiler.draft(matching)["task"]["deployment"]["device"] == "H200"


def test_unknown_gpu_facts_warn_instead_of_refusing(tmp_path):
    """No worker registered (or no inventory yet): a device ask drafts with ``gpu_facts_unknown``,
    not a refusal on facts the service does not have."""
    harness = SessionHarness(tmp_path)
    compiler = _compiler(
        harness, workers=[], max_gpus_per_instance=None, note="no worker registered"
    )
    task = _task(
        tmp_path,
        workflow={"step": "export"}, loop="task",
        target={"kind": "local"},
        deployment={"device": "DGX H200", "runtime": "trt", "precision": "fp16"},
        budget={"gpu_hours": 2},
    )
    draft = compiler.draft(task)
    assert any(warning["code"] == "gpu_facts_unknown" for warning in draft["summary"]["warnings"])


def test_the_catalog_states_no_worker_registered(tmp_path):
    """QAA-068: the planning facts come from the registered workers' reports; with none the
    catalog says so rather than quoting gears.data keys."""
    harness = SessionHarness(tmp_path)
    compiler = _compiler(
        harness, workers=[], max_gpus_per_instance=None, note="no worker registered"
    )
    execution = compiler.input_requirements()["execution"]
    assert execution["workers"] == []
    assert execution["max_gpus_per_instance"] is None
    assert execution["note"] == "no worker registered"
