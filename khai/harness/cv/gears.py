# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gears: a plan revision's settings for one model through the stages of its attempt.

The plan supervisor proposes only what may change between revisions (a gears draft: the model, the
settings of its first stage and its budget). The service compiles the full gears, copying the
workflow, datasets, KPI and deployment from the plan's TaskSpec (the CV request), so an agent
cannot alter them: ``gear`` and ``workflow`` are the first stage's (the request's workflow and the
gear its steps belong to, ``first_gear``), and ``gears`` holds each gear's stage settings by gear
name (the first stage's from the request and the draft, any other gear's from the site's task
defaults). A request without a KPI gets its task's primary metric as the only objective, with no
target. A model is a binding of the catalog (``CvContext.bindings``); it starts from the binding's
checkpoint unless the draft names another artifact reference.

Which gears a plan can choose for a later stage is what the site offers (``offered_gears``): each
gear's ``gear.yaml`` mapping, with what it addresses, its default workflow and its guide.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.config.paths import config_override_issues, epochs_issues, space_issues
from khai.core.cv.schema import workflow_id
from khai.core.cv.schema.common import Ref
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ErrorCode
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import step_type
from khai.core.errors import KhaiError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.methods import (
    CONFIG_FIELD,
    METHODS_FIELD,
    merge_stage_settings,
    resolved_methods,
)
from khai.harness.cv.planner.feasibility import dataset_location_issues
from khai.harness.cv.planner.model_selection import TeacherSelection
from khai.harness.cv.registries.bindings import starting_checkpoint
from khai.harness.cv.registries.workflows import recorded_version, resolve_workflow
from khai.harness.cv.schema import TEXT_SCHEMA, merged, schema_issues

GPU_HOURS_TOLERANCE = 1e-9
SINGLE_INSTANCE = 1  # KHAI runs a plan on one worker instance

PRESET_FIELD = "preset"

DRAFT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "model": {
            "type": "object",
            "additionalProperties": False,
            "required": ["model_id"],
            # ``checkpoint``: an artifact reference to start from instead of the binding's.
            "properties": {"model_id": TEXT_SCHEMA, "checkpoint": json_schema(Ref)},
        },
        # The workflow's settings to change, plus ``config``: the binding's configuration to override.
        "settings": {"type": "object", "properties": {CONFIG_FIELD: {"type": "object"}}},
        "budget": {
            "type": "object",
            "additionalProperties": False,
            "required": ["gpu_hours"],
            "properties": {
                "gpu_hours": {"type": "number", "exclusiveMinimum": 0},
                # the model's first-stage loop time; the site's ``teacher.wall_clock_s`` when left out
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


def offered_gears(context: CvContext) -> dict[str, dict[str, Any]]:
    """Every gear the site offers, by name: its ``gear.yaml`` mapping (``addresses``, ``workflow``,
    ``guide``, ...). The described images' gears when the site has offers, else the installed
    declarations'.
    """
    if context.offers is not None:
        return context.offers.gears()
    return {
        name: entry.gear.model_dump(exclude_none=True)
        for name, entry in declarations().gears.items()
        if entry.gear is not None
    }


def first_gear(task: Mapping[str, Any], context: CvContext) -> str:
    """The gear a plan's first stage is named after: the one gear the steps of the request's
    workflow belong to (a step type's ``gear``). A workflow of steps that are no gear's (a
    training, an evaluation, one step), or of several gears' steps, is named after itself.
    """
    workflow = resolve_workflow(
        task["workflow"], context.workflows, given=task.get("inputs") or {}
    )
    gears = {step_type(step["step"]).gear for step in workflow.steps()} - {None}
    return str(next(iter(gears))) if len(gears) == 1 else workflow.id


def render(issues: list[Mapping[str, Any]]) -> list[str]:
    """Planner issues (``{code, path?, message}``) as ``"<path>: <message>"`` lines."""
    return [
        f"{'/'.join(str(part) for part in issue.get('path') or []) or '<root>'}: {issue['message']}"
        for issue in issues
    ]


class Teachers:
    """Chooses, checks and compiles an attempt's model among the site's bindings."""

    def __init__(
        self,
        context: CvContext,
        stage_settings: Mapping[str, Mapping[str, Any]] | None = None,
        wall_clock_s: float | None = None,
    ) -> None:
        """``stage_settings``: the site's settings of a later stage, by gear name;
        ``wall_clock_s``: each model's first-stage loop time unless its draft gives one (``None``:
        no per-model limit).
        """
        self._context = context
        self._selection = TeacherSelection(context)
        self._stage_settings = {name: dict(value) for name, value in (stage_settings or {}).items()}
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
        """Why no binding can start the task; empty when one can. A task without a model needs
        only reachable data when its workflow binds none (``_needs_model``); one whose workflow
        runs model-bound operations needs a model named.
        """
        if not task.get("model"):
            if self._needs_model(task):
                return ["model: the workflow runs model-bound operations; the request names no model"]
            issues = render(dataset_location_issues(self._context, task.get("data") or {}))
            if issues:
                return issues
            return self.draft_issues(self.first_draft(task), task)
        issues = render(self._selection.task_issues(task))
        if issues:
            return issues
        issues = self._preset_issues(task)
        if issues:
            return issues
        issues = self.draft_issues(self.first_draft(task), task)
        return [f"model/{issue.removeprefix('settings/')}" for issue in issues]

    def _needs_model(self, task: Mapping[str, Any]) -> bool:
        """The task's workflow spends a model-pack operation (a component ``bound: model|binding``
        in the describe declarations, ``Declarations.bound_operations``)."""
        workflow = resolve_workflow(
            task["workflow"], self._context.workflows, given=task.get("inputs") or {}
        )
        return bool(set(workflow.operations) & declarations().bound_operations())

    def first_draft(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Attempt 1's draft: the first teacher, with the request's changes to its configuration
        over the settings of its preset (``preset``). A task that names no model drafts none (its
        workflow binds none — ``task_issues`` refuses a model-bound one)."""
        if not task.get("model"):
            return {}
        key = self.first(task)
        draft = default_draft(key)
        config = dict(task.get("model", {}).get(CONFIG_FIELD) or {})
        name = self.preset(task)
        if name:
            config = merged(deepcopy(self._presets(key)[name]["config"]), config)
        if config:
            draft["settings"] = {CONFIG_FIELD: config}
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
        key = (draft.get("model") or {}).get("model_id")
        if key is None:
            if self._needs_model(task):
                return ["model: the workflow runs model-bound operations; the draft names no model"]
            issues = []
        elif key not in self._context.bindings:
            return [f"model: unknown model {key!r}"]
        else:
            own_checkpoint = "checkpoint" in draft["model"]
            issues = render(
                issue
                for issue in self._selection.teacher_issues(key, task)
                if not (own_checkpoint and issue["code"] == ErrorCode.INVALID_CHECKPOINT)
            )
        changed = dict(draft.get("settings", {}))
        config = changed.pop(CONFIG_FIELD, {})
        workflow = resolve_workflow(
            task["workflow"], self._context.workflows, given=task.get("inputs") or {}
        )
        base = {**task[workflow.id], METHODS_FIELD: task.get(METHODS_FIELD, {})}
        try:
            settings = merge_stage_settings(base, changed)
            requested = settings.pop(METHODS_FIELD, None)
            resolved_methods(self._context, requested)
        except (ValueError, KhaiError) as error:
            return [*issues, f"settings/methods: {error}"]
        issues += render(workflow.settings_issues(settings, ["settings"]))
        if key is not None:
            spec = self._context.host(key).binding.spec
            manifest = spec.manifest
            epochs = settings.get("epochs")
            config_schema = (spec.configuration or {}).get("schema")
            if epochs is not None:
                issues += [
                    f"settings/epochs: {key} {issue['message']}"
                    for issue in epochs_issues(epochs, manifest, config_schema or {})
                ]
            space = settings.get("space")
            if space is not None:
                issues += [
                    f"settings/space: {issue['message']}"
                    for issue in space_issues(space, spec.configuration or {})
                ]
            if config and config_schema:
                issues += [
                    f"settings/config/{issue['message']}"
                    for issue in config_override_issues(
                        config_schema, config, legacy=(spec.configuration or {}).get("legacy")
                    )
                ]
            resolved = merged(self._context.host(key).binding.config, config)
            issues += _instance_issues(resolved)
        return issues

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
        key = (draft.get("model") or {}).get("model_id")
        host = self._context.host(key) if key is not None else None
        changed = dict(draft.get("settings", {}))
        config = changed.pop(CONFIG_FIELD, {})
        workflow, gear = workflow_id(task), first_gear(task, self._context)
        base = {**task[workflow], METHODS_FIELD: task.get(METHODS_FIELD, {})}
        first = {**merge_stage_settings(base, changed), CONFIG_FIELD: config}
        requested = first.pop(METHODS_FIELD, None)
        if requested:
            first[METHODS_FIELD] = resolved_methods(self._context, requested)
        gears = {
            **(
                {
                    "model": {
                        "model_id": host.id,
                        "checkpoint": dict(
                            draft["model"].get("checkpoint") or starting_checkpoint(host)
                        ),
                    }
                }
                if host is not None
                else {}
            ),
            "gear": gear,
            # the request's workflow: a predefined id, or the custom config itself (the session runs it)
            "workflow": workflow if isinstance(task["workflow"], str) else dict(task["workflow"]),
            "workflow_version": recorded_version(task["workflow"], task.get("workflow_version")),
            "datasets": task["data"],
            "kpi": task.get("kpi") or self._ranking_kpi(task),
            "gears": {**self._stage_settings, gear: first},
            "decisions": dict(task["decisions"]),
            "budget": self._budget(draft.get("budget", {}), context),
        }
        if "deployment" in task:
            gears["deployment"] = task["deployment"]
        if task.get("gpu_type") is not None:
            gears["gpu_type"] = task["gpu_type"]
        if task.get("gpu_devices") is not None:
            gears["gpu_devices"] = list(task["gpu_devices"])
        if task.get("inputs"):
            gears["inputs"] = dict(task["inputs"])
        return gears

    def _ranking_kpi(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The KPI of a request that names none: its task's primary metric with no target, which
        only ranks the run's checkpoints (the plan then has no target to judge). A request that
        names no task profile either (a task plan's) keeps no KPI: nothing is judged.
        """
        profiles = task.get("task") or []
        if not profiles:
            return None
        profile = profiles[0]
        metric = self._context.tasks.describe(profile)["primary_metric"]
        direction = self._context.tasks.metric(profile, metric)["direction"]
        return {"objectives": [{"task": profile, "metric": metric, "direction": direction}]}

    def _budget(self, given: Mapping[str, Any], context: GearsContext) -> dict[str, Any]:
        """The model's budget: its GPU hours (else what the plan has left) and its loop time (else
        the site's per-model time, when there is one).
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
        "settings/config/train/num_nodes: KHAI runs a plan on a single instance (one worker);"
        f" training on {nodes} nodes needs {nodes}"
    ]
