# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions: the one request and the one result a fine-tune loop exchanges with a session of any
gear, and their generated JSON Schema (what a host validates with when it does not use the models)."""

import pytest

from khai.core.cv.schema import SCHEMAS, GearRequest, GearResult
from khai.core.cv.validation import json_schema
from khai.core.validation import validate_json

START = {"uri": "file:///khai/objects/c", "sha256": "c" * 64, "schema": "model-checkpoint"}
DATASETS = {"proxy": {"uri": "/khai/data/proxy", "version": "v1"}, "mining_pool": {"uri": "/khai/data/pool"}}
KPI = {"objectives": [{"metric": "miou", "target": 0.45, "direction": "maximize"}]}
DEPLOYMENT = {"device": "jetson-agx-orin", "runtime": "trt", "precision": "fp16"}
REQUEST = {
    "schema_version": 1,
    "plan_id": "plan_1",
    "revision": 1,
    "gear": "toy_gear",
    "workflow": "toy_flow",
    "settings": {"iterations": 2},
    "binding": "segformer-b2",
    "checkpoint": START,
    "datasets": DATASETS,
    "kpi": KPI,
    "budget": {"gpu_hours": 4},
    "decisions": {"answerer": "agent"},
    "output": "plan_1/revision-1/toy_gear",
}
HEADER = {"schema_version": 1, "status": "succeeded", "gear": "toy_gear", "workflow": "toy_flow"}
RESULT = {**HEADER, "metrics": {}}
EXPORTED = {"uri": "file:///khai/objects/a", "sha256": "a" * 64, "schema": "model-onnx"}


@pytest.mark.parametrize(
    ("name", "model", "value"),
    [
        ("gear-request.v1", GearRequest, REQUEST),
        ("gear-result.v1", GearResult, RESULT),
        ("gear-result.v1", GearResult, {**RESULT, "metrics": {"miou": 0.4}, "checkpoint": "c"}),
    ],
)
def test_each_gear_document_is_published_and_its_json_schema_accepts_it(name, model, value):
    assert SCHEMAS[name] is model
    assert model.check(value) is value
    validate_json(value, json_schema(model))


def test_the_per_gear_documents_are_no_longer_published():
    assert [name for name in SCHEMAS if "gear" in name] == ["gear-request.v1", "gear-result.v1"]


def test_a_request_names_any_gear_and_no_field_of_one_gear():
    """The gear is a value: an unknown name is a valid request, and a field one gear used to have
    (its own settings block, a teacher) is refused."""
    assert GearRequest.parse({**REQUEST, "gear": "another_gear"}).gear == "another_gear"
    assert GearRequest.parse({**REQUEST, "methods": {}}).methods == {}
    for field in ("teacher", "data_gear", "model_gear"):
        with pytest.raises(ValueError, match=field):
            GearRequest.parse({**REQUEST, field: {}})


@pytest.mark.parametrize(
    "workflow",
    ["train", {"step": "export"}, {"id": "own", "version": 1, "baseline": [], "round": [], "rounds": 0}],
    ids=["id", "single-step", "config"],
)
def test_a_request_names_a_workflow_id_a_config_or_one_step(workflow):
    request = {**REQUEST, "workflow": workflow}

    assert GearRequest.check(request) is request
    validate_json(request, json_schema(GearRequest))


@pytest.mark.parametrize(
    "checkpoint",
    ["file:///khai/models/b2.pth", START, {"source": "ngc://nvidia/tao/segformer:1.0", "file": "b2.pth"}],
    ids=["uri", "reference", "catalog-source"],
)
def test_a_request_starts_from_a_uri_a_reference_or_a_catalog_source(checkpoint):
    request = {**REQUEST, "checkpoint": checkpoint}

    assert GearRequest.check(request) is request
    validate_json(request, json_schema(GearRequest))


def test_a_request_may_leave_out_what_has_a_default():
    """No deployment (a training, an evaluation or one step runs without one), no configuration
    override and no sealed role."""
    parsed = GearRequest.parse(REQUEST)

    assert (parsed.deployment, parsed.config, parsed.heldout) == (None, {}, {})
    assert GearRequest.parse({**REQUEST, "deployment": DEPLOYMENT}).deployment.device == "jetson-agx-orin"


@pytest.mark.parametrize(
    "datasets",
    [
        {**DATASETS, "benchmark": {"uri": "/khai/sealed/test"}},
        {"proxy": {"uri": "/khai/data/proxy", "sealed": True}},
    ],
)
def test_a_session_never_reads_the_sealed_benchmark(datasets):
    with pytest.raises(ValueError, match="sealed benchmark"):
        GearRequest.parse({**REQUEST, "datasets": datasets})
    held = {"benchmark": {"uri": "/khai/sealed/test", "sealed": True}}
    assert GearRequest.check({**REQUEST, "heldout": held})["heldout"] == held


def test_a_request_is_complete_and_takes_no_other_values():
    # ``binding`` and ``checkpoint`` are optional: a model-free session (a workflow that binds no
    # model, e.g. compile of a run input) leaves both out. ``kpi`` is too: a task plan or a
    # task-less request names no ranking metric.
    required = ("plan_id", "gear", "workflow", "settings", "budget", "output")
    for field in required:
        with pytest.raises(ValueError, match=field):
            GearRequest.parse({key: value for key, value in REQUEST.items() if key != field})
    with pytest.raises(ValueError, match="schema_version"):
        GearRequest.parse({**REQUEST, "schema_version": 2})
    with pytest.raises(ValueError, match="revision"):
        GearRequest.parse({**REQUEST, "revision": 0})


def test_a_result_carries_the_header_and_what_only_its_gear_reports_in_details():
    result = {
        **RESULT,
        "metrics": {"miou": 0.5, "latency_ms": 21.0},
        "checkpoint": "file:///khai/objects/c",
        "model_id": "segformer-b0",
        "report": "target_met: kpi_target_reached",
        "verdict": {"branch": "stop", "reasons": ["the KPI is met"]},
        "artifacts": {"exported": [EXPORTED]},
        "details": {"rounds": [{"iteration": 1}]},
    }

    assert GearResult.check(result) is result
    validate_json(result, json_schema(GearResult))
    parsed = GearResult.parse(RESULT)
    assert (parsed.checkpoint, parsed.model_id, parsed.verdict, parsed.artifacts, parsed.details) == (
        None,
        None,
        None,
        {},
        {},
    )


def test_only_a_succeeded_session_has_a_result_and_it_takes_no_field_of_one_gear():
    with pytest.raises(ValueError, match="status"):
        GearResult.parse({**RESULT, "status": "failed"})
    for field in ("rounds", "student"):
        with pytest.raises(ValueError, match=field):
            GearResult.parse({**RESULT, field: []})
    with pytest.raises(ValueError, match="artifacts"):
        GearResult.parse({**RESULT, "artifacts": {"exported": ["/khai/objects/a"]}})
