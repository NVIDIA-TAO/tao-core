# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: a site (bindings over built-in catalog models), a TaskSpec (a CV request), a
scenario and a controllable clock."""

import copy
import dataclasses
import itertools
import json
import sys
from pathlib import Path
from typing import Any

from harness_cv_support import described_offers

from khai.core.cv.defaults import load as load_cv_defaults
from khai.harness.cv.context import CvContext
from khai.harness.cv.execution.fake import ScriptedExecution, ScriptedSessions
from khai.harness.cv.loop.plan_index import index_path
from khai.harness.cv.loop.records import DEFAULT_OWNER, StagePort, StagePorts
from khai.harness.cv.loop.service import CvService, ServicePorts
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.recipes import SCRIPTED_STAGE, SESSION_STAGE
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
    # Cannot be trained, so it cannot run the first stage.
    {"id": WEAK, "model": MODEL_A, "operations": ["evaluate", "predict"], "checkpoint": checkpoint("w")},
]
POLICY = {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
LATENCY_GUARD = {"task": "system", "metric": "latency_ms", "max": LATENCY_BUDGET_MS}

TASK = {
    "schema_version": 1,
    "workflow": "deft_mining",
    "deft_mining": {},
    "methods": {"mining": {"name": "knn_embedding", "params": dict(POLICY)}},
    "task": PROFILE,
    "model": {"candidates": [MODEL_A, MODEL_B], "max_candidates": 3},
    "data": {role: f"s3://data/{role}" for role in ("proxy", "mining_pool", "benchmark")},
    "kpi": {"objectives": [{"metric": "miou", "target": 0.9}], "guards": [LATENCY_GUARD]},
    "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"},
    "budget": {"gpu_hours": 10},
}

# The diagram: teacher A misses accuracy; teacher B meets accuracy but not latency; the next stage
# (a gear that addresses the system, scripted) distills B into a student that meets both.
SCENARIO = {
    "polls_to_finish": 1,
    "gpu_seconds_per_job": GPU_SECONDS_PER_JOB,
    "models": {
        MODEL_A: {
            "baseline": {"metrics": {"miou": 0.80}},
            "evaluate": {"metrics": {"miou": 0.85}},
            "latency": {"metrics": {"latency_ms": 20.0}},
        },
        MODEL_B: {
            "baseline": {"metrics": {"miou": 0.82}},
            "evaluate": {"metrics": {"miou": 0.93}},
            "latency": {"metrics": {"latency_ms": 83.0}},
        },
    },
    "sessions": {TEACHER_B: {"student": STUDENT, "metrics": {"miou": 0.91, "latency_ms": 24.0}}},
}
TASK_PROFILES = {MODEL_A: PROFILE, MODEL_B: PROFILE}


def task(**changes: Any) -> dict[str, Any]:
    value = copy.deepcopy(TASK)
    value.update(changes)
    return value


def scenario(**changes: Any) -> dict[str, Any]:
    value = copy.deepcopy(SCENARIO)
    value.update(changes)
    return value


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
    """The fixture site: ``bindings`` (``BINDINGS`` by default) over the built-in catalog models.
    It uses recorded image metadata; no gear or op package is imported."""
    defaults = load_cv_defaults()
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    catalog = BindingCatalog(models, copy.deepcopy(bindings or BINDINGS), defaults=defaults)
    return CvContext(catalog, defaults=defaults, offers=described_offers())


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> float:
        return self.now


class Harness:
    """A service over a real SQLite file, the fixture site (or ``context``) and scripted backends:
    the first stage of an attempt runs the scripted recipe's operation Jobs (``execution``), every
    later stage the scripted gear session (``sessions``)."""

    def __init__(
        self, root: Path, script: dict[str, Any] | None = None, context: CvContext | None = None
    ) -> None:
        self.root = root
        self.context = context or site()
        self.clock = Clock()
        self.script = script or SCENARIO
        self.sessions = ScriptedSessions(self.script)
        self._plan_numbers = itertools.count(1)  # plan-1, plan-2, ... across reopens
        self.reopen(ScriptedExecution(self.script, TASK_PROFILES))

    def reopen(
        self, execution: Any, sessions: Any = None, owner: str = DEFAULT_OWNER, **ports: Any
    ) -> CvService:
        """A new service on the same database, as after a process restart: ``owner``'s, with any other
        ``ServicePorts`` values in ``ports`` (the diagnosis folders)."""
        self.execution = execution
        self.sessions = sessions or self.sessions
        service_ports = ServicePorts(
            store=LoopStore(self.root / "loop.sqlite"),
            stages=StagePorts(
                first=StagePort.shared(SCRIPTED_STAGE, execution),
                following=StagePort.shared(SESSION_STAGE, self.sessions),
            ),
            context=self.context,
            clock=self.clock,
            new_plan_id=lambda: f"plan-{next(self._plan_numbers)}",
            **{"plan_index": index_path(self.root / "loop.sqlite"), **ports},
        )
        self.service = CvService(service_ports, self.root / "work", owner)
        return self.service

    def create_queued(self, value: dict[str, Any] | None = None) -> str:
        value = value or task()
        draft = self.service.draft_task(value)
        return self.service.create_plan("create-1", value, draft["digest"])["plan_id"]

    def create(self, value: dict[str, Any] | None = None) -> str:
        """Create a plan and start it, as the plan executor does."""
        plan_id = self.create_queued(value)
        self.service.start("start-1", plan_id, EXECUTOR)
        return plan_id

    def reconcile_until_decision(self, plan_id: str) -> dict[str, Any]:
        for _ in range(30):
            self.service.reconcile()
            status = self.service.status(plan_id)
            if status["next"] != "wait":
                return status
        raise AssertionError("the loop never needed a decision")

    def record_session(
        self, plan_id: str, rounds: list[Any], artifacts: dict[str, str] | None = None
    ) -> None:
        """Record the plan's one stage as a Data Gear session would, which the scripted backend does not:
        its ``rounds`` (``signals.rounds``) and what else it made (``artifacts``, name -> location); the
        service is reopened on the store, as after a restart."""
        store = LoopStore(self.root / "loop.sqlite")
        (stage,) = store.stages(plan_id)
        outcome = {
            **stage.outcome,
            "signals": {**stage.outcome["signals"], "rounds": rounds},
            "artifacts": {**stage.outcome["artifacts"], **(artifacts or {})},
        }
        with store.transaction():
            store.update_stage(dataclasses.replace(stage, outcome=outcome))
        self.reopen(self.execution)


def judgment(status: dict[str, Any]) -> dict[str, Any]:
    """The judgment of the latest stage, copying extracted values as the instructions say."""
    latest = status["attempts"][-1]["stages"][-1]
    stage_targets = status["targets"]
    judged = {}
    for name, target in stage_targets.items():
        value = latest["values"][name]
        met = value is not None and target["target"] is not None and (
            value >= target["target"] if target["direction"] == "maximize" else value <= target["target"]
        )
        judged[name] = {"value": value, "met": met}
    return {"attempt": status["attempts"][-1]["attempt"], "stage": latest["stage"], "targets": judged}


def teacher(model_id: str = TEACHER_B, **changes: Any) -> dict[str, Any]:
    return {"model": {"model_id": model_id}, **changes}
