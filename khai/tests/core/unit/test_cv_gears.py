# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions: the request and result documents a fine-tune loop exchanges with a Data / Model Gear
session, and their generated JSON Schema (what a host validates with when it does not use the models)."""

import pytest

from khai.core.cv.schema import SCHEMAS, DataGearRequest, DataGearResult, ModelGearRequest, ModelGearResult
from khai.core.cv.validation import json_schema
from khai.core.validation import validate_json

TEACHER = {"model_id": "segformer", "pack": "/khai/models/segformer", "checkpoint": "/khai/models/b2.pth"}
DATASETS = {"proxy": {"uri": "/khai/data/proxy", "version": "v1"}, "mining_pool": {"uri": "/khai/data/pool"}}
KPI = {"objectives": [{"metric": "miou", "target": 0.45, "direction": "maximize"}]}
DEPLOYMENT = {"device": "jetson-agx-orin", "runtime": "trt", "precision": "fp16"}
DATA_GEAR = {
    "schema_version": 1,
    "teacher": TEACHER,
    "datasets": DATASETS,
    "kpi": KPI,
    "deployment": DEPLOYMENT,
    "data_gear": {"methods": {"mining": {"name": "knn_embedding", "params": {"top_k": 10}}}, "epochs": 2},
    "budget": {"gpu_hours": 4},
    "output": "/khai/jobs/plan_1/project_1/data_gear",
}
MODEL_GEAR = {
    "schema_version": 1,
    "teacher": TEACHER,
    "datasets": DATASETS,
    "model_gear": {"deployment": DEPLOYMENT, "search": [{"method": "catalog"}], "student_kpi": KPI},
    "budget": {"gpu_hours": 2},
    "output": "/khai/jobs/plan_1/project_2/model_gear",
}


@pytest.mark.parametrize(
    ("name", "model", "value"),
    [
        ("data-gear-request.v1", DataGearRequest, DATA_GEAR),
        ("model-gear-request.v1", ModelGearRequest, MODEL_GEAR),
        (
            "data-gear-result.v1",
            DataGearResult,
            {"status": "succeeded", "metrics": {"miou": 0.4}, "checkpoint": "c"},
        ),
        ("model-gear-result.v1", ModelGearResult, {"status": "succeeded", "metrics": {"latency_ms": 21.0}}),
    ],
)
def test_each_gear_document_is_published_and_its_json_schema_accepts_it(name, model, value):
    assert SCHEMAS[name] is model
    assert model.check(value) is value
    validate_json(value, json_schema(model))


@pytest.mark.parametrize(("model", "value"), [(DataGearRequest, DATA_GEAR), (ModelGearRequest, MODEL_GEAR)])
@pytest.mark.parametrize(
    "datasets",
    [
        {**DATASETS, "benchmark": {"uri": "/khai/sealed/test"}},
        {"proxy": {"uri": "/khai/data/proxy", "sealed": True}},
    ],
)
def test_a_session_never_reads_the_sealed_benchmark(model, value, datasets):
    with pytest.raises(ValueError, match="sealed benchmark"):
        model.parse({**value, "datasets": datasets})


def test_only_a_succeeded_or_cancelled_session_has_a_result_and_a_request_takes_no_other_values():
    with pytest.raises(ValueError, match="status"):
        DataGearResult.parse({"status": "failed", "metrics": {}, "checkpoint": "c"})
    cancelled = DataGearResult.parse({"status": "cancelled", "metrics": {"miou": 0.5}, "checkpoint": "c"})
    assert cancelled.status == "cancelled"
    with pytest.raises(ValueError, match="mining_budget"):
        DataGearRequest.parse({**DATA_GEAR, "data_gear": {"mining_budget": 200}})
    with pytest.raises(ValueError, match="schema_version"):
        DataGearRequest.parse({**DATA_GEAR, "schema_version": 2})
