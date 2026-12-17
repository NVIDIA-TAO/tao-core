# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear recipes: the fixed sequence of jobs each gear stage of a plan revision's gears runs.

Data Gear (the teacher): baseline evaluation on the proxy set, mining from the pool, fine-tuning,
then measuring accuracy on the proxy set and performance on the deployment target. Each step is one
khai.op operation Job (``khai.core.cv.schema.PackJob`` in, ``PackResult`` out); all scientific work
happens inside the operations.

Model Gear (the student): one job handed to the Model Gear backend with the trained teacher and
the deployment target. Student search, distillation and quantization are owned by the Model
Gear workstream; this module only defines the request and result contract.

Final benchmark: once the plan supervisor finished the plan, one job scores the delivered Data Gear
checkpoint (the winner) and the checkpoint its attempt started from (the baseline) on the sealed
benchmark (``FinalBenchmark``). The job names no dataset: its backend scores the benchmark snapshot the
attempt's Data Gear session staged and held out of mining (``data_gear``: that session's job id).
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.schema.gears import ModelGearRequest, ModelGearResult
from khai.core.cv.schema.packs import (
    CONTRACT_VERSION,
    DATASET_MANIFEST_FILE,
    IMAGES_DIR,
    PackJob,
    PackResult,
)
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import FINAL_BENCHMARK_STEP, Method, PoolSource, Role, SearchMethod
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.workflows import Workflow
from khai.harness.cv.schema import TEXT_SCHEMA, merged, require_schema
from khai.harness.cv.targets import Gear

RECIPE_VERSION = "khai.cv.gears.v1"
JOB_SCHEMA = json_schema(PackJob)
RESULT_SCHEMA = json_schema(PackResult)
DEFAULT_PROFILE = {"warmup": 10, "samples": 100}

MODEL_GEAR_REQUEST_SCHEMA = json_schema(ModelGearRequest)
_SCORED = {
    "type": "object",
    "additionalProperties": False,
    "required": ["attempt", "stage"],
    "properties": {"attempt": {"type": "integer", "minimum": 1}, "stage": {"const": Gear.DATA.value}},
}
# The final benchmark job: the scored checkpoint (``request.checkpoint``, the delivered one, and the
# stage that made it), the KPI metric it reports, the teacher's binding and the allowance its Jobs run
# on (``request.budget.gpu_hours``, apart from the plan's), with the Data Gear session (its job id)
# whose staged benchmark snapshot and starting checkpoint (the baseline) it scores.
FINAL_BENCHMARK_JOB_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "request", "plan_id", "revision", "data_gear"],
    "properties": {
        "schema_version": {"const": 1},
        "request": {
            "type": "object",
            "additionalProperties": False,
            "required": ["teacher", "metric", "checkpoint", "candidate", "budget"],
            "properties": {
                "teacher": TEXT_SCHEMA,
                "metric": TEXT_SCHEMA,
                "checkpoint": TEXT_SCHEMA,
                "candidate": _SCORED,
                "budget": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["gpu_hours"],
                    "properties": {"gpu_hours": {"type": "number", "exclusiveMinimum": 0}},
                },
                "gpu_type": TEXT_SCHEMA,
                "gpu_devices": {"type": "array", "items": {"type": "integer", "minimum": 0}},
            },
        },
        "plan_id": TEXT_SCHEMA,
        "revision": {"type": "integer", "minimum": 1},
        "data_gear": TEXT_SCHEMA,
    },
}
# Its result: the KPI metric on the benchmark for the winner and the baseline (the same value when the
# delivered checkpoint is the starting one) and how many queries the winner's score averages (``of``;
# None when its evaluation lists none).
FINAL_BENCHMARK_RESULT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "status", "metric", "winner", "baseline", "of"],
    "properties": {
        "schema_version": {"const": 1},
        "status": {"const": "succeeded"},
        "metric": TEXT_SCHEMA,
        "winner": {"type": "number"},
        "baseline": {"type": "number"},
        "of": {"type": ["integer", "null"], "minimum": 0},
    },
}
MODEL_GEAR_RESULT_SCHEMA = json_schema(ModelGearResult)
CATALOG_SEARCH = [{"method": SearchMethod.CATALOG.value}]


def location(dataset: Any) -> str:
    """A request dataset's location: a bare URI, ``{uri}``, or a mining pool's real source."""
    if isinstance(dataset, str):
        return dataset
    if "uri" in dataset:
        return dataset["uri"]
    return location(dataset.get(PoolSource.REAL.value) or next(iter(dataset.values())))


def pack_dataset(dataset: Any) -> dict[str, str]:
    """A request dataset as the operation Job sees it: ``<uri>/annotations.jsonl`` and
    ``<uri>/images``.
    """
    uri = location(dataset)
    return {"manifest": f"{uri}/{DATASET_MANIFEST_FILE}", "images": f"{uri}/{IMAGES_DIR}"}


def sealed(dataset: Any) -> bool:
    return isinstance(dataset, Mapping) and bool(dataset.get("sealed"))


def held_out(role: str, dataset: Any) -> bool:
    """A sealed role (the benchmark): never in the Data Gear's session request, only held out from mining."""
    return role == Role.BENCHMARK.value or sealed(dataset)


def staged_role(workflow: Workflow, role: str, dataset: Any) -> bool:
    """Whether a Data Gear session of ``workflow`` stages ``role``: one the workflow reads or accepts, or a
    held-out role (no role of the run may share samples with it). A role the workflow never reads is not
    staged, so it is neither snapshot nor checked against the others."""
    return role in {*workflow.dataset_roles, *workflow.optional_roles} or held_out(role, dataset)


@dataclass(frozen=True)
class StageInputs:
    """Everything a stage needs that is not produced by its own steps: the revision's gears, the
    teacher's site binding, where the stage writes, the plan and revision it runs, for the Model
    Gear the trained teacher, the site's mining method (``runner.mining.mining_method``) and the GPU
    type the plan runs on (``gpu_type``: its request's; None when it names none), the GPUs its
    containers get (``gpu_devices``: host indexes, its request's; None: every GPU) or how many
    (``gpu_count``: its request's; None: as many as ``gpu_devices``, else every GPU) and whether its
    GPU-hour budget counts each of them (``budget_counts_gpus``: a plan approved with GPU-hours as
    GPUs x hours; False for one approved before, which counts Job wall time). The final benchmark
    stage also gets what it scores (``scored``: the delivered ``candidate`` ``{attempt, stage,
    checkpoint}``, the KPI ``metric`` and the job id of the attempt's Data Gear session, ``data_gear``).
    """

    gears: Mapping[str, Any]
    binding: HostBinding
    output_root: Path
    plan_id: str
    revision: int
    trained_teacher: str | None = None
    mining_method: str = Method.KNN_EMBEDDING.value
    gpu_type: str | None = None
    gpu_devices: tuple[int, ...] | None = None
    gpu_count: int | None = None
    budget_counts_gpus: bool = False
    scored: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class StepOutput:
    """A finished step: its job's output directory and its result."""

    output: Path
    result: Mapping[str, Any]

    def file(self, field: str) -> str:
        return str(self.output / self.result[field])


class Step(ABC):
    """One recipe step; subclasses build the step's job from the inputs and earlier outputs."""

    name: str
    operation: str
    job_schema: Mapping[str, Any] = JOB_SCHEMA
    result_schema: Mapping[str, Any] = RESULT_SCHEMA
    reports_targets = False

    def job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        """The validated job for this step."""
        job = self._job(inputs, done)
        require_schema(
            self.job_schema, job, "invalid_job", f"Recipe step {self.name} built an invalid job"
        )
        return job

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        """References this step contributes to the stage outcome."""
        return {}

    @abstractmethod
    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]: ...

    def _pack_job(self, inputs: StageInputs, checkpoint: str) -> dict[str, Any]:
        binding = inputs.binding.binding
        return {
            "contract_version": CONTRACT_VERSION,
            "operation": self.operation,
            "model": binding.model,
            "pack": binding.pack,
            "checkpoint": checkpoint,
            "config": merged(binding.config, inputs.gears["data_gear"].get("config", {})),
            "output": str(inputs.output_root / self.name),
        }


def _dataset(inputs: StageInputs, role: Role) -> dict[str, str]:
    return pack_dataset(inputs.gears["datasets"][role.value])


def _start(inputs: StageInputs) -> str:
    """The teacher's starting checkpoint: its artifact's URI, or, for a catalog checkpoint source (which
    the scripted domain does not download), the source's URI."""
    checkpoint = inputs.gears["model"]["checkpoint"]
    return checkpoint.get("uri") or checkpoint["source"]


class Baseline(Step):
    name, operation = "baseline", "evaluate"

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        return {**self._pack_job(inputs, _start(inputs)), "dataset": _dataset(inputs, Role.PROXY)}


def _mining_params(inputs: StageInputs) -> dict[str, Any]:
    """The mining params the plan's request chose (none: the method's defaults)."""
    return dict(((inputs.gears.get("methods") or {}).get("mining") or {}).get("params", {}))


class Mine(Step):
    name, operation = "mine", "mine"

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        return {
            **self._pack_job(inputs, _start(inputs)),
            "dataset": _dataset(inputs, Role.PROXY),
            "pool": _dataset(inputs, Role.MINING_POOL),
            "options": {"policy": _mining_params(inputs)},
        }

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        return {"gap_report": output.file("report")} if "report" in output.result else {}


class Train(Step):
    name, operation = "train", "train"

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        training = {
            "manifest": done["mine"].file("rows"),
            "images": _dataset(inputs, Role.MINING_POOL)["images"],
        }
        job = {
            **self._pack_job(inputs, _start(inputs)),
            "training": training,
            "validation": _dataset(inputs, Role.PROXY),
        }
        if "epochs" in inputs.gears["data_gear"]:
            job["epochs"] = inputs.gears["data_gear"]["epochs"]
        return job

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        return {"checkpoint": output.file("checkpoint")}


class Evaluate(Step):
    name, operation = "evaluate", "evaluate"
    reports_targets = True

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        return {
            **self._pack_job(inputs, done["train"].file("checkpoint")),
            "dataset": _dataset(inputs, Role.PROXY),
        }


class Latency(Step):
    name, operation = "latency", "profile"
    reports_targets = True

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        deployment = inputs.gears["model_gear"].get("deployment", {})
        profile = {**DEFAULT_PROFILE, **deployment}
        return {
            **self._pack_job(inputs, done["train"].file("checkpoint")),
            "dataset": _dataset(inputs, Role.PROXY),
            "options": {"profile": profile},
        }


class ModelGearRun(Step):
    """The whole Model Gear as one session (``khai.core.cv.schema.gears.ModelGearRequest``): search,
    distill, quantize and measure a student of the trained teacher for the deployment, against the
    plan's KPI.
    """

    name, operation = "model_gear", "model_gear"
    job_schema = MODEL_GEAR_REQUEST_SCHEMA
    result_schema = MODEL_GEAR_RESULT_SCHEMA
    reports_targets = True

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        gears = inputs.gears
        datasets = {role: dataset for role, dataset in gears["datasets"].items() if not sealed(dataset)}
        teacher = {
            "model_id": gears["model"]["model_id"],
            "pack": inputs.binding.binding.pack,
            "checkpoint": inputs.trained_teacher,
        }
        model_gear = {
            "deployment": gears["model_gear"].get("deployment"),
            "search": CATALOG_SEARCH,
            "student_kpi": gears["kpi"],
        }
        return {
            "schema_version": 1,
            "teacher": teacher,
            "datasets": datasets,
            "model_gear": model_gear,
            "budget": dict(gears["budget"]),
            "output": str(inputs.output_root / self.name),
        }

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        artifacts: dict[str, Any] = {}
        if "student" in output.result:
            artifacts["student"] = output.result["student"]["model_id"]
        if "checkpoint" in output.result:
            artifacts["checkpoint"] = output.result["checkpoint"]
        return artifacts


class FinalBenchmark(Step):
    """The final benchmark stage's single step (see the module docstring); the same job for the scripted
    backend and the benchmark session (``cv/benchmark.py``)."""

    name, operation = FINAL_BENCHMARK_STEP, FINAL_BENCHMARK_STEP
    job_schema = FINAL_BENCHMARK_JOB_SCHEMA
    result_schema = FINAL_BENCHMARK_RESULT_SCHEMA

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        scored = inputs.scored or {}
        candidate = scored.get("candidate") or {}
        request = {
            "teacher": inputs.gears["model"]["model_id"],
            "metric": scored.get("metric"),
            "checkpoint": candidate.get("checkpoint"),
            "candidate": {"attempt": candidate.get("attempt"), "stage": candidate.get("stage")},
            "budget": {"gpu_hours": inputs.gears["budget"]["gpu_hours"]},
            **({"gpu_type": inputs.gpu_type} if inputs.gpu_type else {}),
            **({"gpu_devices": list(inputs.gpu_devices)} if inputs.gpu_devices else {}),
        }
        return {
            "schema_version": 1,
            "request": request,
            "plan_id": inputs.plan_id,
            "revision": inputs.revision,
            "data_gear": scored.get("data_gear"),
        }


STAGES: Mapping[Gear, tuple[Step, ...]] = {
    Gear.DATA: (Baseline(), Mine(), Train(), Evaluate(), Latency()),
    Gear.MODEL: (ModelGearRun(),),
    Gear.BENCHMARK: (FinalBenchmark(),),
}
