# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: a site (bindings over built-in catalog models) and a TaskSpec (a CV request)."""

import copy
import json
import sys
from pathlib import Path
from typing import Any

from khai.core.cv.defaults import load as load_cv_defaults
from khai.harness.cv.context import CvContext
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.schema import digest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# ``fixture_models`` resolves as a top-level package through the ``sys.path`` entry above; the
# ``khai.config`` declaration that names it is scoped by ``tests/harness/conftest.py``.

PROFILE = "segmentation.semantic.v1"
EXECUTOR = "executor-1"
TEACHER_A = "teacher-a"
TEACHER_B = "teacher-b"
WEAK = "weak-x"
MODEL_A = "segformer"
MODEL_B = "oneformer"
STUDENT = "student-s"
START = 1_000_000.0
GPU_SECONDS_PER_JOB = 600
LATENCY_BUDGET_MS = 33.3


def checkpoint(name: str) -> dict[str, str]:
    """An artifact reference to a starting checkpoint."""
    return {"uri": f"s3://ckpt/{name}.pt", "sha256": digest(name), "schema": "model-checkpoint"}


BINDINGS = [
    {"id": TEACHER_A, "model": MODEL_A, "checkpoint": checkpoint("a")},
    {"id": TEACHER_B, "model": MODEL_B, "checkpoint": checkpoint("b")},
    # Cannot be trained, so it cannot run the Data Gear.
    {"id": WEAK, "model": MODEL_A, "operations": ["evaluate", "predict"], "checkpoint": checkpoint("w")},
]
POLICY = {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
LATENCY_GUARD = {"task": "system", "metric": "latency_ms", "max": LATENCY_BUDGET_MS}

TASK = {
    "schema_version": 1,
    "workflow": "deft_mining",
    "methods": {"mining": {"name": "knn_embedding", "params": POLICY}},
    "task": PROFILE,
    "model": {"candidates": [MODEL_A, MODEL_B], "max_candidates": 3},
    "data": {role: f"s3://data/{role}" for role in ("proxy", "mining_pool", "benchmark")},
    "kpi": {"objectives": [{"metric": "miou", "target": 0.9}], "guards": [LATENCY_GUARD]},
    "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"},
    "budget": {"gpu_hours": 10},
}


def task(**changes: Any) -> dict[str, Any]:
    value = copy.deepcopy(TASK)
    value.update(changes)
    return value


def dataset_folder(root: Path, name: str) -> str:
    """A dataset folder ``root/name`` in the prepared layout (an ``annotations.jsonl`` and an ``images/``
    folder), as the planner's dataset check finds one; its path."""
    folder = root / name
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "annotations.jsonl").write_text('{"sample_id": "s1", "file_name": "s1.jpg"}\n')
    return str(folder)


# The fixture site file: local stores beside it, as onboarding writes them. It names no models: its
# bindings are the model catalog's, one per catalog model (the fixture models), with the model id.
SITE = {
    "stores": {"data": {"backend": "local", "root": "data"}, "models": {"backend": "local", "root": "models"}}
}


def write_site(path: Path) -> Path:
    """The fixture site as a khai.op config's ``site`` file (``SITE``)."""
    path.write_text(json.dumps(SITE))
    return path


def site(bindings: list[dict[str, Any]] | None = None) -> CvContext:
    """The fixture site: ``bindings`` (``BINDINGS`` by default) over the built-in catalog models."""
    defaults = load_cv_defaults()
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    catalog = BindingCatalog(models, copy.deepcopy(bindings or BINDINGS), defaults=defaults)
    return CvContext(catalog, defaults=defaults)


def teacher(model_id: str = TEACHER_B, **changes: Any) -> dict[str, Any]:
    return {"model": {"model_id": model_id}, **changes}
