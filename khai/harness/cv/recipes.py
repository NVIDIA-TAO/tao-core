# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear recipes: the steps each stage of a plan revision's gears runs.

A stage that is a gear session has one step, ``GearSession`` (``SESSION_STAGE``), the same for
every stage of an attempt and for every gear: its job is the session request
(``khai.core.cv.schema.gears.GearRequest``), built from the stage's inputs; its result is the
session's (``GearResult``). What a stage runs is data: its name (the gear its workflow's steps
belong to, else the workflow's id), its workflow and its settings come from the plan (the first
stage's from the plan's request, a later stage's from its ``next-stage`` decision), and a later
stage starts from the checkpoint of the stage before it.

The scripted recipe (``SCRIPTED_STAGE``) runs an attempt's first stage as a fixed sequence of
operation Jobs instead: baseline evaluation on the proxy set, mining from the pool, fine-tuning,
then measuring accuracy on the proxy set and performance on the deployment target. Each of those
steps is one khai.op operation Job (``khai.core.cv.schema.PackJob`` in, ``PackResult`` out); all
scientific work happens inside the operations.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.schema.gears import GearRequest, GearResult
from khai.core.cv.schema.packs import (
    CONTRACT_VERSION,
    DATASET_MANIFEST_FILE,
    IMAGES_DIR,
    PackJob,
    PackResult,
)
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ErrorCode, PoolSource, Role
from khai.core.errors import KhaiError
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.methods import CONFIG_FIELD, METHODS_FIELD
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.schema import merged, require_schema

RECIPE_VERSION = "khai.cv.gears.v1"
JOB_SCHEMA = json_schema(PackJob)
RESULT_SCHEMA = json_schema(PackResult)
DEFAULT_PROFILE = {"warmup": 10, "samples": 100}

GEAR_REQUEST_SCHEMA = json_schema(GearRequest)
GEAR_RESULT_SCHEMA = json_schema(GearResult)
SESSION_STEP = "session"  # the name and operation of the one step of a stage that is a gear session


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
    """A sealed role (the benchmark): never among a session's datasets, only held out by its steps."""
    return role == Role.BENCHMARK.value or sealed(dataset)


@dataclass(frozen=True)
class StageInputs:
    """Everything a stage needs that is not produced by its own steps: the revision's gears, the
    model's site binding, where the stage writes, the plan and revision it runs, and what the
    stage is: its name (``gear``: the gear its workflow's steps belong to, else the workflow's
    id), the workflow it runs (``workflow``: for the first stage the plan's request's, an id, a
    config or one step; for a later one the id its ``next-stage`` decision gave), its ``settings``
    and the ``checkpoint`` of the stage before it in the attempt (None for the first stage, which
    starts from the model's own).
    """

    gears: Mapping[str, Any]
    binding: HostBinding
    output_root: Path
    plan_id: str
    revision: int
    gear: str
    workflow: str | Mapping[str, Any]
    settings: Mapping[str, Any] = field(default_factory=dict)  # the stage's (``gears.gears.<gear>``)
    checkpoint: Any = None
    workflow_version: int | None = None
    # the plan's earlier analysis-bundle results (``stages`` collects them, marked
    # ``evidence_only``): the stage's decide requests carry them as evidence, by reference
    evidence: tuple = ()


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

    def signals(self, output: StepOutput) -> dict[str, Any]:
        """What this step contributes to the stage outcome's signals."""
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
            "config": merged(binding.config, inputs.settings.get("config", {})),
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

    def signals(self, output: StepOutput) -> dict[str, Any]:
        return {"baseline_metrics": dict(output.result.get("metrics", {}))}


class Mine(Step):
    name, operation = "mine", "mine"

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        return {
            **self._pack_job(inputs, _start(inputs)),
            "dataset": _dataset(inputs, Role.PROXY),
            "pool": _dataset(inputs, Role.MINING_POOL),
            "options": {"methods": dict(inputs.settings.get(METHODS_FIELD, {}))},
        }

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        return {"gap_report": output.file("report")} if "report" in output.result else {}

    def signals(self, output: StepOutput) -> dict[str, Any]:
        return {"mined_samples": output.result["count"]} if "count" in output.result else {}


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
        if "epochs" in inputs.settings:
            job["epochs"] = inputs.settings["epochs"]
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
        deployment = inputs.gears.get("deployment", {})
        profile = {**DEFAULT_PROFILE, **deployment}
        return {
            **self._pack_job(inputs, done["train"].file("checkpoint")),
            "dataset": _dataset(inputs, Role.PROXY),
            "options": {"profile": profile},
        }


class GearSession(Step):
    """The single step of a stage that is a gear session, whatever the stage: the session request
    for the revision's model (``khai.core.cv.schema.gears.GearRequest``), which names the stage
    (``gear``) with its workflow and settings. The session runs the workflow from the checkpoint
    of the stage before it in the attempt, else the model's own, and its result (``GearResult``)
    carries the final metrics, the checkpoint the next stage starts from, the run's last verdict
    and what else the run gave.
    """

    name, operation = SESSION_STEP, SESSION_STEP
    job_schema = GEAR_REQUEST_SCHEMA
    result_schema = GEAR_RESULT_SCHEMA
    reports_targets = True

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        """The result header's ``checkpoint``, the id of the model it holds when that is not the
        request's binding (``student``) and what else the run gave by slot name (``slots``); each
        only when the result has it.
        """
        result = output.result
        found = {"checkpoint": result.get("checkpoint"), "student": result.get("model_id")}
        return {**{key: value for key, value in found.items() if value}, **_slots(result)}

    def signals(self, output: StepOutput) -> dict[str, Any]:
        """Every entry of the result's ``details``, under its own name, and the ``if_present``
        roles the session skipped."""
        signals = dict(output.result.get("details", {}))
        if output.result.get("skipped_datasets"):
            signals["skipped_datasets"] = dict(output.result["skipped_datasets"])
        return signals

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        gears = inputs.gears
        model = gears.get("model") or {}
        datasets = gears["datasets"].items()
        request = {
            "schema_version": SCHEMA_VERSION,
            "plan_id": inputs.plan_id,
            "revision": inputs.revision,
            "gear": inputs.gear,
            "workflow": inputs.workflow,
            **({"workflow_version": inputs.workflow_version} if inputs.workflow_version is not None else {}),
            "settings": _stage_settings(inputs.settings),
            **({"binding": model["model_id"]} if model.get("model_id") else {}),
            **(
                {"checkpoint": inputs.checkpoint or model["checkpoint"]}
                if (inputs.checkpoint or model.get("checkpoint"))
                else {}
            ),
            "config": merged(_config(gears), dict(inputs.settings.get(CONFIG_FIELD) or {})),
            **({METHODS_FIELD: inputs.settings[METHODS_FIELD]}
               if inputs.settings.get(METHODS_FIELD) else {}),
            "datasets": {role: data for role, data in datasets if not held_out(role, data)},
            "heldout": {role: data for role, data in datasets if held_out(role, data)},
            "kpi": gears["kpi"],
            "budget": dict(gears["budget"]),
            "decisions": gears["decisions"],
            "inputs": dict(gears.get("inputs") or {}),
            **({"evidence": [dict(item) for item in inputs.evidence]} if inputs.evidence else {}),
            **({"gpu_type": gears["gpu_type"]} if gears.get("gpu_type") else {}),
            **({"gpu_devices": list(gears["gpu_devices"])} if gears.get("gpu_devices") else {}),
            "output": f"{inputs.plan_id}/revision-{inputs.revision}/{inputs.gear}",
        }
        deployment = gears.get("deployment")
        if deployment is None and _requires_deployment(
            inputs.workflow, gears.get("inputs") or {}
        ):
            fail(ErrorCode.INVALID_SETTINGS, "A gear session needs the request's deployment")
        return {**request, "deployment": deployment} if deployment else request


def _requires_deployment(workflow: Any, given: Mapping[str, Any]) -> bool:
    """Whether the stage's workflow declares ``deployment`` among its profile's requirements. An
    unresolvable workflow does not block the request — the session derives nothing from it (the
    plan's own checks refused an unknown workflow already)."""
    try:
        return "deployment" in resolve_workflow(workflow, given=given).profile().requires
    except KhaiError:
        return False


def _slots(result: Mapping[str, Any]) -> dict[str, Any]:
    """``{"slots": ...}`` for a result whose run gave more than a checkpoint."""
    return {"slots": result["artifacts"]} if result.get("artifacts") else {}


def _stage_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The stage's workflow settings, without the binding's configuration overrides stored beside
    the first stage's (``_config``).
    """
    return {
        name: value for name, value in settings.items() if name not in (CONFIG_FIELD, METHODS_FIELD)
    }


def _config(gears: Mapping[str, Any]) -> dict[str, Any]:
    """The revision's overrides of the binding's configuration: the attempt's, kept with the
    settings of its first stage.
    """
    return dict(gears["gears"].get(gears["gear"], {}).get(CONFIG_FIELD, {}))


# A stage as a gear session: the one step, for every stage of an attempt.
SESSION_STAGE: tuple[Step, ...] = (GearSession(),)
# The scripted recipe of an attempt's first stage.
SCRIPTED_STAGE: tuple[Step, ...] = (Baseline(), Mine(), Train(), Evaluate(), Latency())
