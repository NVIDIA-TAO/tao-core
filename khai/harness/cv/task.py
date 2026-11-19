# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TaskSpec the CV agent writes from Intake's intent, and the PlanSpec compiled from it.

The TaskSpec is the CV request (``khai.core.cv.schema.Request``): the workflow and its settings, the
task profile, the model, the datasets by role, the KPI (objectives and guards), the deployment and the
budget. A partial TaskSpec may leave fields out: the site's task defaults (``cv/defaults.py``) and then
the planner's input determination (``cv/planner/input_determination.py``) fill them before any check;
the compiled plan keeps the normalized request.

``PLAN_SPEC_SCHEMA`` is the shape of every PlanSpec revision. A revision's ``gears``
(``GEARS_SCHEMA``) are the settings of its teacher (a site binding) through the Data Gear and the Model
Gear, with the teacher's GPU hours and loop time (``budget`` at the top level is the plan's total).
The compiler
builds revision 1, the original plan, with the first teacher's gears; each later revision adds the CV
agent's ``decision`` and ``revised_at``, and a ``propose`` decision brings the next teacher's gears.
Earlier gears stay in earlier revisions; each attempt names the revision it ran. A plan that replaces
another (a goal change) records ``parent_plan_id`` and ``replan_reason``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.vocab import ErrorCode, Module
from khai.core.errors import KhaiError, ValidationError
from khai.harness import __version__
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gears import CONFIG_FIELD, GearsContext, Teachers, render
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.schema import TEXT_SCHEMA, digest, merged, require_schema
from khai.harness.cv.targets import bound, targets

COMPILER_VERSION = f"khai.harness {__version__}"

_TEXT = TEXT_SCHEMA
_OBJECT = {"type": "object"}
BUDGET_SCHEMA = {
    "type": "object",
    "required": ["gpu_hours"],
    "properties": {
        "gpu_hours": {"type": "number", "exclusiveMinimum": 0},
        "wall_clock_s": {"type": "number", "exclusiveMinimum": 0},
    },
}

GEARS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "model",
        "workflow",
        "datasets",
        "kpi",
        "data_gear",
        "model_gear",
        "decisions",
        "budget",
    ],
    "properties": {
        "model": {
            "type": "object",
            "additionalProperties": False,
            "required": ["model_id", "checkpoint"],
            "properties": {"model_id": _TEXT, "checkpoint": _OBJECT},
        },
        "workflow": _TEXT,
        "datasets": _OBJECT,
        "kpi": _OBJECT,
        "data_gear": _OBJECT,
        "model_gear": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"deployment": _OBJECT, "settings": _OBJECT},
        },
        "decisions": _OBJECT,  # who answers the gears' decision points (``answerer``)
        "methods": _OBJECT,  # the methods the request chose ({module: {name, params}}), over the CV defaults
        # the teacher's GPU hours and, when the site or the proposal sets one, its loop time
        "budget": {**BUDGET_SCHEMA, "additionalProperties": False},
    },
}

# Revision 1 has no decision; every later revision records the decision that created it.
PLAN_SPEC_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "plan_id",
        "revision",
        "source_task",
        "task_digest",
        "defaults_applied",
        "gears",
        "scope",
        "budget",
        "compiled_at",
        "compiler_version",
    ],
    "properties": {
        "plan_id": _TEXT,
        "revision": {"type": "integer", "minimum": 1},
        "source_task": _OBJECT,  # the normalized CV request
        "task_digest": _TEXT,
        "defaults_applied": {"type": "array", "items": {"type": "string"}},
        "gears": GEARS_SCHEMA,
        "scope": {
            "type": "object",
            "additionalProperties": False,
            "required": ["max_teachers", "order"],
            "properties": {
                "max_teachers": {"type": "integer", "minimum": 1},
                "order": {"const": "sequential"},
            },
        },
        "budget": BUDGET_SCHEMA,
        "compiled_at": _TEXT,
        "compiler_version": _TEXT,
        "parent_plan_id": _TEXT,
        "replan_reason": _TEXT,
        "decision": _OBJECT,
        "revised_at": _TEXT,
    },
    "dependentRequired": {"parent_plan_id": ["replan_reason"], "replan_reason": ["parent_plan_id"]},
    "if": {"properties": {"revision": {"const": 1}}},
    "then": {"properties": {"decision": False, "revised_at": False}},
    "else": {"required": ["decision", "revised_at"]},
}

# The modules whose method a Data Gear runs (gap analysis, then mining near the failures).
DATA_GEAR_MODULES = (Module.GAP_ANALYSIS.value, Module.MINING.value)


INVALID_PLAN_SPEC = "invalid_plan_spec"
INVALID_PLAN_SPEC_MESSAGE = "The PlanSpec revision is invalid"


def require_plan_spec(spec: Any) -> None:
    """Raise ``invalid_plan_spec`` listing every way ``spec`` is not a valid PlanSpec revision."""
    require_schema(PLAN_SPEC_SCHEMA, spec, INVALID_PLAN_SPEC, INVALID_PLAN_SPEC_MESSAGE)


@dataclass(frozen=True)
class Replan:
    """The plan a new plan replaces, and the user's reason."""

    parent_plan_id: str
    reason: str


@dataclass(frozen=True)
class PlanHeader:
    """What the service assigns when it compiles a plan; ``replan`` when it replaces another."""

    plan_id: str
    compiled_at: str
    replan: Replan | None = None


@dataclass(frozen=True)
class _Checked:
    task: dict[str, Any]
    applied: list[str]


class PlanCompiler:
    """Completes, checks and compiles TaskSpecs into PlanSpecs against the site (``CvContext``)."""

    def __init__(self, context: CvContext, defaults: SiteDefaults | None = None) -> None:
        self._context = context
        self._defaults = defaults or SiteDefaults()
        self._completion = RequestInputDetermination(context)
        self._teachers = Teachers(
            context, self._defaults.model_gear, self._defaults.teacher_wall_clock_s
        )

    def check(self, partial: Any) -> None:
        """Raise ``invalid_task`` listing every issue that blocks compiling the completed TaskSpec."""
        self._checked(partial)

    def draft(self, partial: Any) -> dict[str, Any]:
        """Complete and check ``partial``; return the TaskSpec, its defaults, summary and digest."""
        checked = self._checked(partial)
        task = checked.task
        gears = self._first_gears(task)
        return {
            "task": task,
            "defaults_applied": checked.applied,
            "digest": digest(task),
            "summary": {
                **_summary(task, gears),
                **self._teacher_settings(gears),
                "loop": self._loop(task),
            },
            "first_gears": gears,
        }

    def compile(self, partial: Any, expected_digest: str | None, header: PlanHeader) -> dict[str, Any]:
        """The PlanSpec for the completed ``partial`` TaskSpec.

        With ``expected_digest``, refuses a task that differs from the draft with that digest.
        """
        checked = self._checked(partial)
        task = checked.task
        if expected_digest is not None and digest(task) != expected_digest:
            raise ValidationError(
                "unconfirmed_task",
                "The task differs from the draft with that digest",
                {"expected_digest": digest(task)},
            )
        spec = {
            "plan_id": header.plan_id,
            "revision": 1,
            "source_task": task,
            "task_digest": digest(task),
            "defaults_applied": checked.applied,
            "gears": self._first_gears(task),
            "scope": {"max_teachers": self._max_teachers(task), "order": "sequential"},
            "budget": task["budget"],
            "compiled_at": header.compiled_at,
            "compiler_version": COMPILER_VERSION,
        }
        if header.replan is not None:
            spec["parent_plan_id"] = header.replan.parent_plan_id
            spec["replan_reason"] = header.replan.reason
        require_plan_spec(spec)
        return spec

    def _checked(self, partial: Any) -> _Checked:
        """Complete ``partial``; raise ``invalid_task`` listing every issue that blocks compiling it."""
        site = self._defaults.complete(partial, self._context)
        if not isinstance(site.task, Mapping):
            _invalid(["<root>: the TaskSpec is a JSON object (a CV request)"], site.applied)
        try:
            completion = self._completion.complete(site.task)
        except KhaiError as error:
            if error.code != ErrorCode.INVALID_ARGUMENTS:
                raise
            _invalid(render(error.info.details["issues"]), site.applied)
        task, applied = completion.request, site.applied + completion.applied
        issues = _loop_issues(task) or self._teachers.task_issues(task)
        if issues:
            _invalid(issues, applied)
        return _Checked(task, applied)

    def _first_gears(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Revision 1's gears: the first teacher, with the whole plan budget."""
        draft = self._teachers.first_draft(task)
        return self._teachers.compile(draft, GearsContext(task, task["budget"]["gpu_hours"]))

    def _teacher_settings(self, gears: Mapping[str, Any]) -> dict[str, Any]:
        """What the first teacher's Data Gear runs with, for the user to check and change: its CV
        ``methods`` (each one's ``name`` and ``source``: the ``request``, the ``model``'s own or khai's
        ``default``) and the configuration its catalog shows (``model_config``, by path)."""
        host = self._context.host(gears["model"]["model_id"])
        manifest = host.binding.spec.manifest
        sources = {
            "request": {module: spec["name"] for module, spec in (gears.get("methods") or {}).items()},
            "model": manifest.get("methods") or {},
            "default": {module: own["default"] for module, own in self._context.defaults["methods"].items()},
        }
        methods = {}
        for module in DATA_GEAR_MODULES:
            source = next(name for name, chosen in sources.items() if module in chosen)
            methods[module] = {"name": sources[source][module], "source": source}
        config = merged(host.binding.config, gears["data_gear"].get(CONFIG_FIELD, {}))
        return {
            "methods": methods,
            "model_config": {path: _at(config, path) for path in manifest.get("shown_config") or []},
        }

    def _loop(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The loop the user approves: the Data Gear workflow each teacher runs, its steps, its
        maximum DEFT iterations (``rounds``), how many teachers the plan may try and each teacher's
        loop time in seconds (``teacher_wall_clock_s``, when the site sets one)."""
        workflow = resolve_workflow(task["workflow"], self._context.workflows)
        settings = task.get(workflow_id(task), {})
        loop = {
            "workflow": workflow.title,
            "steps": workflow.description,
            "rounds": workflow.rounds(settings),
            "max_teachers": self._max_teachers(task),
        }
        if self._defaults.teacher_wall_clock_s is not None:
            loop["teacher_wall_clock_s"] = self._defaults.teacher_wall_clock_s
        return loop

    def _max_teachers(self, task: Mapping[str, Any]) -> int:
        given = task["model"].get("max_candidates")
        return given if given is not None else self._context.defaults["planner"]["selection"]["k"]


def _invalid(issues: list[str], applied: list[str]) -> None:
    raise ValidationError(
        "invalid_task", "The task cannot be planned", {"issues": issues, "defaults_applied": applied}
    )


def _loop_issues(task: Mapping[str, Any]) -> list[str]:
    """What the fine-tune loop needs beyond a valid request: a GPU budget, a KPI target to judge, a
    deployment (a Data Gear session request has one), and a different dataset for every role.
    """
    issues = []
    if not (task.get("budget") or {}).get("gpu_hours"):
        issues.append("budget/gpu_hours: the plan needs a GPU-hour budget")
    if not task.get("deployment"):
        issues.append("deployment: the plan needs a deployment target (device and runtime)")
    objectives = (task.get("kpi") or {}).get("objectives", [])
    if not any(objective.get("target") is not None for objective in objectives):
        issues.append("kpi/objectives: at least one objective needs a target")
    uris = [dataset["uri"] for dataset in task["data"].values() if isinstance(dataset.get("uri"), str)]
    if len(set(uris)) != len(uris):
        issues.append("data: every role must use a different dataset")
    return issues


def _summary(task: Mapping[str, Any], gears: Mapping[str, Any]) -> dict[str, Any]:
    summary = {
        "task": f"{', '.join(task['task'])} ({workflow_id(task)})",
        "teacher": gears["model"]["model_id"],
        "targets": {
            name: f"{target['metric']} {bound(target['direction'])} {target['target']}"
            for name, target in targets(gears).items()
        },
        "datasets": {role: _location(dataset) for role, dataset in task["data"].items()},
        "budget": _budget_text(task),
    }
    if "deployment" in task:
        deployment = task["deployment"]
        summary["deployment"] = (
            f"{deployment['device']} ({deployment['runtime']}, "
            f"{deployment.get('precision', 'runtime default')})"
        )
    return summary


def _at(config: Mapping[str, Any], path: str) -> Any:
    """The value at a dotted ``path`` of ``config`` (``None`` when it is not there)."""
    value: Any = config
    for key in path.split("."):
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def _location(dataset: Any) -> Any:
    """A dataset's location (a mining pool split by source keeps its sources)."""
    if isinstance(dataset, str):
        return dataset
    if "uri" in dataset:
        return dataset["uri"]
    return {source: _location(entry) for source, entry in dataset.items()}


def _budget_text(task: Mapping[str, Any]) -> str:
    budget = task["budget"]
    parts = [f"{budget['gpu_hours']} GPU hours"]
    if budget.get("wall_clock_s"):
        parts.append(f"{budget['wall_clock_s']:g} seconds")
    return ", ".join(parts)
