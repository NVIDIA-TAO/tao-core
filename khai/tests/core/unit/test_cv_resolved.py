# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision values a Job carries are resolved from the given defaults, with a request's method on top."""

import json

import pytest

from khai.core.cv.__main__ import main
from khai.core.cv.defaults import load
from khai.core.cv.resolved import POOL, SCORING, Uses, job_values, method_choice, resolve, with_values
from khai.core.cv.schema.methods import PARAMS, params_model
from khai.core.cv.vocab import Method, Module
from khai.core.errors import ValidationError

OVERRIDES = {
    "methods": {"mining": {"knn_embedding": {"top_k": 7}}, "quantize": {"default": "ptq_fp16"}},
    "packs": {"scoring": {"coco": {"recall_points": 11}}},
    "planner": {"plan": {"reuse_identity": "image_id"}, "datasets": {"image_extensions": [".png"]}},
}


def test_values_are_resolved_from_the_given_defaults():
    values = resolve(load(OVERRIDES), Uses((Module.MINING, Module.QUANTIZE), (POOL, SCORING)))
    options, scoring = values["options"], values["scoring"]
    assert options["methods"]["mining"]["params"]["top_k"] == 7
    assert options["methods"]["quantize"] == {"name": "ptq_fp16", "params": {"keep_fp32": []}}
    assert options["pool"] == {"identity_policy": "image_id"}
    assert scoring["coco"]["recall_points"] == 11
    assert set(options) == {"methods", "pool"}
    assert resolve(load(), Uses()) == {}


def test_a_requests_method_and_configuration_win_over_the_defaults():
    request = {"method": {"name": "ptq_int8", "params": {"calibration_samples": 64}}}
    assert method_choice(load(), Module.QUANTIZE, request) == {
        "name": "ptq_int8",
        "params": {
            "calibration_samples": 64,
            "algorithm": "max",
            "include": [],
            "exclude": [],
            "per_channel_weights": True,
            "other_precision": "fp16",
            "keep_fp32": [],
        },
    }
    policy = {"configuration": {"top_k": 2, "embedding_space": "x"}}
    assert method_choice(load(OVERRIDES), Module.MINING, policy)["params"]["top_k"] == 2


def test_every_methods_shipped_defaults_name_every_param_it_reads():
    """A worker fills nothing in (``khai.op.resolved.checked_params``): a param whose model default is not
    None reaches the method only when the shipped defaults name it."""
    methods = load()["methods"]
    for module, names in PARAMS.items():
        for name in names:
            fields = params_model(module, name).model_fields
            required = {key for key, field in fields.items() if field.default is not None}
            unnamed = required - set(methods[module.value][name])
            assert not unnamed, (module.value, name, unnamed)


@pytest.mark.parametrize(
    "request_", [{"method": {"name": "no_such_method"}}, {"method": {"params": {"no_such_param": 1}}}]
)
def test_an_unknown_method_or_param_is_refused(request_):
    with pytest.raises(ValidationError):
        method_choice(load(), Module.MINING, request_)


def test_job_values_hold_every_modules_default_method_and_merge_into_a_job():
    values = job_values(load())
    assert set(values["options"]["methods"]) == {module.value for module in Module}
    assert values["options"]["methods"]["gap_analysis"]["name"] == Method.TASK_METRICS
    assert set(values["options"]) == {"methods", "embedding_space", "pool", "datasets"}
    assert set(values["scoring"]) == {"tolerance", "coco", "retrieval"}
    job = with_values({"options": {"component": "x"}}, {"options": {"pool": {"identity_policy": "sha256"}}})
    assert job == {"options": {"component": "x", "pool": {"identity_policy": "sha256"}}}


def test_the_values_command_prints_the_job_values_with_overrides(tmp_path, capsys):
    overrides = tmp_path / "overrides.yaml"
    overrides.write_text("packs:\n  scoring:\n    coco:\n      recall_points: 11\n")
    main(["values", "--overrides", str(overrides)])
    printed = json.loads(capsys.readouterr().out)
    assert printed == job_values(load({"packs": {"scoring": {"coco": {"recall_points": 11}}}}))
