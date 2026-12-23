# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deploy contracts two repositories read (KHAI-431): engine.json, the hardware profile, the result of a
``measure`` Job (the deployment check's measurements) and the compile step. The compiler's and the
engine measurements' own request and result classes are the deploy stack's
(its own repository holds them), and the compile and measure method params' contracts live in the deploy
and model stacks (``capabilities.methods``).
"""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from khai.core.cv.defaults import load
from khai.core.cv.resolved import method_choice
from khai.core.cv.schema.components import DeploymentCheck
from khai.core.cv.validation import json_schema
from khai.core.cv.workflows.definitions import predefined_workflows
from khai.core.cv.workflows.steps import step_gives, step_needs
from khai.core.cv.workflows.validate import check_workflow
from khai.core.validation import validate_json

SHA = "a" * 64

METHODS_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "methods"


def _measure_contracts() -> dict:
    """The described contracts of the ``measure`` methods (``capabilities.methods`` fixtures)."""
    return {
        path.stem: json.loads(path.read_text())
        for path in METHODS_FIXTURES.glob("measure.*.json")
    }


def _ref(schema, digest="a"):
    return {"uri": f"cache://{schema}", "sha256": digest * 64, "schema": schema}


CHECKPOINT = _ref("model-checkpoint-quantized", "b")
# The A100 of the D0 spike, in the TensorRT 26.03 image.
HARDWARE = {
    "gpu": "NVIDIA A100 80GB PCIe",
    "compute_capability": "8.0",
    "memory_mb": 81182,
    "driver": "580.95.05",
    "cuda": "13.0",
    "tensorrt": "10.16.0.72",
    "arch": "x86_64",
    "platform": "discrete",
}


def _with(document, path, value):
    """A copy of ``document`` with the item at ``path`` (keys and list indexes) set to ``value``."""
    copy = deepcopy(document)
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return copy


def test_a_deployment_check_types_engine_and_checkpoint_measurements_alike():
    engine = {
        "holds": True,
        "measured": {
            "latency_ms": 11.67,
            "latency_p95_ms": 11.86,
            "throughput_per_s": 684.8,
            "memory_mb": 998,
            "engine_mb": 434.2,
        },
        "target": {
            "device": "a100",
            "measured_on": "a100",
            "estimated": False,
            "runs": 100,
            "batch": 8,
            "hardware": HARDWARE,
        },
        "method": "trt_latency",
        "checkpoint": CHECKPOINT,
    }
    # hardware is the writer's own document: core carries it without typing it
    assert DeploymentCheck.parse(engine).target.hardware["compute_capability"] == "8.0"
    # measure.local_gpu (the model stack) times a checkpoint and reports its peak memory as it always did
    local = {
        "schema_version": 1,
        "holds": False,
        "measured": {"latency_ms": 3.2, "peak_memory_mb": 812.0},
        "checkpoint": CHECKPOINT,
        "method": "local_gpu",
        "target": {"device": "orin", "measured_on": "cuda", "estimated": True, "runs": 100},
    }
    DeploymentCheck.check(local)
    validate_json(local, json_schema(DeploymentCheck))
    with pytest.raises(ValueError, match="latency_ms"):
        DeploymentCheck.check(_with(engine, ("measured",), {"memory_mb": 998}))
    with pytest.raises(ValueError, match="runs"):
        DeploymentCheck.check(_with(engine, ("target", "runs"), 0))


def test_compile_builds_from_the_exported_graphs_and_compress_exports_its_student_first():
    assert step_needs({"step": "compile"}) == ["exported"]
    assert step_gives({"step": "compile"}) == ["engine"]
    compress = predefined_workflows()["compress"]
    final = [step["step"] for step in compress["final"]]
    assert final.index("export") < final.index("compile")
    check_workflow(compress)


def test_a_deployment_is_measured_on_its_engine_unless_local_gpu_is_chosen():
    methods = _measure_contracts()
    assert method_choice(load(), "measure", {}, methods=methods)["name"] == "trt_latency"
    chosen = {"method": {"name": "local_gpu"}}
    assert method_choice(load(), "measure", chosen, methods=methods) == {
        "name": "local_gpu",
        "params": {"warmup_runs": 10, "timed_runs": 100},
    }
