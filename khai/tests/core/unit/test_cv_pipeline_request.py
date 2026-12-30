# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The form of a request for a pipeline that a site has added (``PipelineRequest``)."""

import pytest

from khai.core.cv.schema import SCHEMAS, PipelineRequest
from khai.core.cv.validation import json_schema

REQUEST = {
    "schema_version": 1,
    "pipeline": "pose-finetune",
    "values": {"data": {"images": "/data/bop"}, "epochs": 5},
    "budget": {"gpu_hours": 2, "wall_clock_s": 7200},
    "gpu_type": "RTX PRO 6000",
    "gpu_devices": [0, 2],
    "gpu_count": 2,
    "place": {"pose-train": {"worker": "lab-1"}, "pose-optimize": {"gpu_type": "Jetson Thor"}},
}


def test_a_request_with_every_field():
    assert PipelineRequest.problems(REQUEST, "request") == []


def test_only_the_pipeline_has_to_be_named():
    assert PipelineRequest.problems({"schema_version": 1, "pipeline": "pose-finetune"}, "request") == []


@pytest.mark.parametrize(
    ("change", "place"),
    [
        ({"pipeline": None}, "pipeline"),
        ({"pipeline": ""}, "pipeline"),
        ({"schema_version": 2}, "schema_version"),
        ({"values": ["epochs"]}, "values"),
        ({"budget": {"gpu_hours": 0}}, "budget.gpu_hours"),
        ({"budget": {"hours": 2}}, "budget.hours"),
        ({"budget": {"images": 5}}, "budget"),
        ({"gpu_count": 0}, "gpu_count"),
        ({"model": {"candidates": ["siglip2"]}}, "model"),
        ({"place": {"pose-train": {}}}, "place.pose-train"),
        ({"place": {"pose-train": {"image": "tools"}}}, "place.pose-train"),
    ],
)
def test_a_wrong_request_names_the_place(change, place):
    [problem] = PipelineRequest.problems({**REQUEST, "gpu_devices": None, **change}, "request")
    assert problem.startswith(f"Invalid request: {place}")


@pytest.mark.parametrize(
    ("gpus", "said"),
    [
        ({"gpu_devices": [1, 1]}, "gpu_devices must name each GPU once"),
        ({"gpu_devices": [1, 2, 3]}, "gpu_count is 2 but gpu_devices names 3 GPUs: give as many"),
    ],
)
def test_the_gpus_have_to_agree(gpus, said):
    [problem] = PipelineRequest.problems({**REQUEST, **gpus}, "request")
    assert said in problem


def test_the_schema_is_published():
    assert SCHEMAS["pipeline-request.v1"] is PipelineRequest
    schema = json_schema(PipelineRequest)
    assert schema["required"] == ["schema_version", "pipeline"]
    assert set(schema["properties"]) == set(REQUEST)
