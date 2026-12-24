# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gears: a plan revision's settings for one teacher through the Data Gear and, when needed, the
Model Gear.

The CV agent proposes only what may change between revisions (a gears draft: the teacher, its
Data Gear settings and its budget). The service compiles the full gears, copying the workflow,
datasets, KPI and deployment from the plan's TaskSpec (the CV request), so an agent cannot alter
them. A teacher is a binding of the catalog (``CvContext.bindings``); it starts from the binding's checkpoint
unless the draft names another artifact reference. Attempt 1's draft names the request's own checkpoint
file (``model.checkpoint``) when it gives one.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.schema.common import Ref
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.feasibility import request_checkpoint
from khai.harness.cv.planner.model_selection import TeacherSelection
from khai.harness.cv.registries.bindings import starting_checkpoint
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.schema import TEXT_SCHEMA, merged, schema_issues

CONFIG_FIELD = "config"
PRESET_FIELD = "preset"
GPU_HOURS_TOLERANCE = 1e-9
SINGLE_INSTANCE = 1  # KHAI v0.1 runs a plan on one worker instance

DRAFT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["model"],
    "properties": {
        "model": {
            "type": "object",
            "additionalProperties": False,
            "required": ["model_id"],
            # ``checkpoint``: an artifact reference to start from instead of the binding's.
            "properties": {"model_id": TEXT_SCHEMA, "checkpoint": json_schema(Ref)},
        },
        # The workflow's settings to change, plus ``config``: the binding's configuration to override.
        "data_gear": {"type": "object", "properties": {CONFIG_FIELD: {"type": "object"}}},
        "budget": {
            "type": "object",
            "additionalProperties": False,
            "required": ["gpu_hours"],
            "properties": {
                "gpu_hours": {"type": "number", "exclusiveMinimum": 0},
                # the teacher's Data Gear loop time; the site's ``teacher.wall_clock_s`` when left out
                "wall_clock_s": {"type": "number", "exclusiveMinimum": 0},
            },
        },
    },
}


@dataclass(frozen=True)
class GearsContext:
    """The plan's TaskSpec (the normalized CV request) and the GPU hours it has left for the next
    revision's gears.
    """

    task: Mapping[str, Any]
    gpu_hours_left: float


def default_draft(model_id: str) -> dict[str, Any]:
    return {"model": {"model_id": model_id}}


def render(issues: list[Mapping[str, Any]]) -> list[str]:
    """Planner issues (``{code, path?, message}``) as ``"<path>: <message>"`` lines."""
    return [
        f"{'/'.join(str(part) for part in issue.get('path') or []) or '<root>'}: {issue['message']}"
        for issue in issues
    ]


class Teachers:
    """Chooses, checks and compiles teachers among the site's bindings."""

    def __init__(
        self,
        context: CvContext,
        model_gear: Mapping[str, Any] | None = None,
        wall_clock_s: float | None = None,
    ) -> None:
        """``model_gear``: the Model Gear workflow's settings; ``wall_clock_s``: each teacher's Data
        Gear loop time unless its draft gives one (``None``: no per-teacher limit).
        """
        self._context = context
        self._selection = TeacherSelection(context)
        self._model_gear = dict(model_gear or {})
        self._wall_clock_s = wall_clock_s

    def first(self, task: Mapping[str, Any]) -> str:
        """The binding id of attempt 1: ``model.id`` when the TaskSpec names one, else the top
        selected binding.
        """
        candidates = task.get("model", {}).get("candidates", [])
        if task.get("model", {}).get("max_candidates") == 1 and len(candidates) == 1:
            return self._binding_of(candidates[0])
        return self._selection.first_teacher(task)

    def task_issues(self, task: Mapping[str, Any]) -> list[str]:
        """Why no binding can start the task; empty when one can."""
        issues = render(self._selection.task_issues(task))
        if issues:
            return issues
        issues = self._preset_issues(task)
        if issues:
            return issues
        issues = self.draft_issues(self.first_draft(task), task)
        return [f"model/{issue.removeprefix('data_gear/')}" for issue in issues]

    def first_draft(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Attempt 1's draft: the first teacher, starting from the request's own checkpoint when it names
        one (``feasibility.request_checkpoint``: the file pinned by its sha256), with the request's changes
        to its configuration over the settings of its preset (``preset``)."""
        key = self.first(task)
        draft = default_draft(key)
        own = request_checkpoint(task)
        if own is not None:
            draft["model"]["checkpoint"] = own
        config = dict(task.get("model", {}).get(CONFIG_FIELD) or {})
        name = self.preset(task)
        if name:
            config = merged(deepcopy(self._presets(key)[name]["config"]), config)
        if config:
            draft["data_gear"] = {CONFIG_FIELD: config}
        return draft

    def next_draft(self, key: str, task: Mapping[str, Any]) -> dict[str, Any]:
        """The draft of a later teacher, which starts from its own checkpoint: with the settings of the preset
        that the request names, when this teacher has it too, else of its own default one."""
        presets, draft = self._presets(key), default_draft(key)
        default = next((name for name, preset in presets.items() if preset.get("default")), None)
        preset = presets.get(task.get("model", {}).get(PRESET_FIELD)) or presets.get(default)
        if preset:
            draft["data_gear"] = {CONFIG_FIELD: deepcopy(preset["config"])}
        return draft

    def preset(self, task: Mapping[str, Any]) -> str | None:
        """The preset of the first teacher the task runs: the one it names, else the teacher's default
        preset; ``None`` when the teacher's model has no presets."""
        named = task.get("model", {}).get(PRESET_FIELD)
        if named:
            return named
        presets = self._presets(self.first(task))
        return next((name for name, preset in presets.items() if preset.get("default")), None)

    def with_default_preset(self, task: dict[str, Any]) -> list[str]:
        """Name the default preset in ``task`` when it chooses one model that has presets and names none;
        the ``"<path> = <value> (default)"`` line it filled in, if any."""
        model = task.get("model", {})
        one_model = model.get("max_candidates") == 1 and len(model.get("candidates") or []) == 1
        if not one_model or model.get(PRESET_FIELD):
            return []
        name = self.preset(task)
        if name is None:
            return []
        model[PRESET_FIELD] = name
        return [f"model.{PRESET_FIELD} = {name} (default)"]

    def _preset_issues(self, task: Mapping[str, Any]) -> list[str]:
        """Why the preset the request names cannot apply to its first teacher; empty when it can."""
        name = task.get("model", {}).get(PRESET_FIELD)
        if not name:
            return []
        key = self.first(task)
        presets = self._presets(key)
        if name in presets:
            return []
        known = ", ".join(sorted(presets)) or "none"
        return [f"model/preset: {key} has no preset {name!r} (its presets: {known})"]

    def _presets(self, key: str) -> dict[str, Any]:
        """The presets of binding ``key``'s model, by name."""
        return self._context.host(key).binding.spec.manifest.get("presets") or {}

    def draft_issues(self, draft: Any, task: Mapping[str, Any]) -> list[str]:
        """Every reason ``draft`` cannot be the teacher of ``task``, budget aside."""
        issues = schema_issues(DRAFT_SCHEMA, draft)
        if issues:
            return issues
        key = draft["model"]["model_id"]
        if key not in self._context.bindings:
            return [f"model: unknown model {key!r}"]
        own_checkpoint = "checkpoint" in draft["model"]
        issues = render(
            issue
            for issue in self._selection.teacher_issues(key, task)
            if not (own_checkpoint and issue["code"] == ErrorCode.INVALID_CHECKPOINT)
        )
        data_gear = dict(draft.get("data_gear", {}))
        config = data_gear.pop(CONFIG_FIELD, {})
        workflow = resolve_workflow(task["workflow"], self._context.workflows)
        settings = merged(task[workflow.id], data_gear)
        issues += render(workflow.settings_issues(settings, ["data_gear"]))
        manifest = self._context.host(key).binding.spec.manifest
        if "epochs" in data_gear and not manifest.get("supports_epochs"):
            issues.append(f"data_gear/epochs: {key} does not accept an epoch count")
        config_schema = manifest.get("config_schema")
        resolved = merged(self._context.host(key).binding.config, config)
        if config and config_schema:
            issues += [f"data_gear/config/{issue}" for issue in schema_issues(config_schema, resolved)]
        return issues + _instance_issues(resolved)

    def revision_issues(self, draft: Any, context: GearsContext) -> list[str]:
        """Every reason ``draft`` cannot become a revision's gears; empty when it is valid."""
        issues = self.draft_issues(draft, context.task)
        if issues:
            return issues
        if context.gpu_hours_left <= GPU_HOURS_TOLERANCE:
            return ["budget: the plan has no GPU hours left"]
        if draft.get("budget", {}).get("gpu_hours", 0) > context.gpu_hours_left + GPU_HOURS_TOLERANCE:
            return [
                f"budget/gpu_hours: at most {context.gpu_hours_left:g} GPU hours are left in the plan"
            ]
        return []

    def check(self, draft: Any, context: GearsContext) -> None:
        issues = self.revision_issues(draft, context)
        if issues:
            raise ValidationError(
                "invalid_revision", "The proposed revision cannot run", {"issues": issues}
            )

    def compile(self, draft: Mapping[str, Any], context: GearsContext) -> dict[str, Any]:
        """The full gears for a valid draft."""
        task = context.task
        host = self._context.host(draft["model"]["model_id"])
        data_gear = dict(draft.get("data_gear", {}))
        config = data_gear.pop(CONFIG_FIELD, {})
        workflow = workflow_id(task)
        model_gear: dict[str, Any] = {"settings": dict(self._model_gear)}
        if "deployment" in task:
            model_gear["deployment"] = task["deployment"]
        return {
            "model": {
                "model_id": host.id,
                "checkpoint": dict(draft["model"].get("checkpoint") or starting_checkpoint(host)),
            },
            # the request's workflow: a predefined id, or the custom config itself (the session runs it)
            "workflow": workflow if isinstance(task["workflow"], str) else dict(task["workflow"]),
            "datasets": task["data"],
            "kpi": task["kpi"],
            "data_gear": {**merged(task[workflow], data_gear), CONFIG_FIELD: config},
            "model_gear": model_gear,
            "decisions": dict(task["decisions"]),
            "budget": self._budget(draft.get("budget", {}), context),
            **({"methods": dict(task["methods"])} if task.get("methods") else {}),
        }

    def _budget(self, given: Mapping[str, Any], context: GearsContext) -> dict[str, Any]:
        """The teacher's budget: its GPU hours (else what the plan has left) and its loop time (else
        the site's per-teacher time, when there is one).
        """
        budget = {"gpu_hours": given.get("gpu_hours", context.gpu_hours_left)}
        wall_clock_s = given.get("wall_clock_s", self._wall_clock_s)
        if wall_clock_s is not None:
            budget["wall_clock_s"] = wall_clock_s
        return budget

    def _binding_of(self, model: str) -> str:
        """The site binding for a model the TaskSpec names: a binding id, else the one binding of
        that model.
        """
        if model in self._context.bindings:
            return model
        hosts = [
            host.id for _, host in sorted(self._context.bindings.items()) if host.binding.model == model
        ]
        return hosts[0] if len(hosts) == 1 else model


def _instance_issues(config: Mapping[str, Any]) -> list[str]:
    """Why a teacher's resolved ``config`` needs more than the one instance a plan runs on
    (``SINGLE_INSTANCE``): training on more than one node (``train.num_nodes``)."""
    train = config.get("train")
    nodes = train.get("num_nodes", 1) if isinstance(train, Mapping) else 1
    if not isinstance(nodes, int) or nodes <= SINGLE_INSTANCE:
        return []
    return [
        f"data_gear/config/train/num_nodes: KHAI v0.1 runs a plan on a single instance (one worker);"
        f" training on {nodes} nodes needs {nodes}"
    ]
