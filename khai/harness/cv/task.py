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

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.defaults import with_methods
from khai.core.cv.schema import workflow_id
from khai.core.cv.vocab import ErrorCode, Gear, Module
from khai.core.cv.workflows.steps import steps
from khai.core.errors import KhaiError, ValidationError
from khai.harness import __version__
from khai.harness.cv.approval import execution_disclosure
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gears import CONFIG_FIELD, GearsContext, Teachers, render
from khai.harness.cv.planner.compose import INTENT_SCHEMA
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.registries.workflows import Workflow, resolve_workflow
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
        "workflow": {"anyOf": [_TEXT, _OBJECT]},  # a predefined id, or a custom config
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
        "execution_constraints": _OBJECT,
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
    """Completes, checks and compiles TaskSpecs into PlanSpecs against the site (``CvContext``).

    ``vlm_check`` (the composition root's: ``model, base_url`` -> None, raising a ``KhaiError`` that
    says why the model cannot be used there) checks each VLM model a TaskSpec's methods choose when it
    is drafted, at the gateway endpoint the method asks, with that endpoint's key; None: drafts check
    none."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults | None = None,
        vlm_check: Callable[[str, str], None] | None = None,
    ) -> None:
        self._context = context
        self._defaults = defaults or SiteDefaults()
        self._vlm_check = vlm_check
        self._completion = RequestInputDetermination(context)
        self._teachers = Teachers(context, self._defaults.model_gear, self._defaults.teacher_wall_clock_s)

    def input_requirements(self, task_profile: str | None = None) -> dict[str, Any]:
        """Discover configured planning inputs without needing an already valid TaskSpec.

        Exposes only planning values, not method credentials or arbitrary site configuration.
        A profile selects its actual defaults; unknown/missing profile supplies global defaults.
        """
        partial = {"task": task_profile} if task_profile else {}
        completed = self._defaults.complete(partial, self._context).task
        fields = ("schema_version", "workflow", "deployment", "budget")
        defaults = {key: completed[key] for key in fields if key in completed}
        workflow = completed.get("workflow")
        if isinstance(workflow, str):
            key = workflow_id(completed)
            if key in completed:
                defaults[key] = completed[key]
        required = []
        for field in ("deployment.device", "deployment.runtime", "budget.gpu_hours"):
            if _at(completed, field) is None:
                required.append(field)
        return {
            "defaults": defaults,
            "required_without_default": required,
            "workflows": [
                {
                    "id": name,
                    "title": self._context.workflows.get(name).title,
                    "description": self._context.workflows.get(name).description,
                    "settings_schema": self._context.workflows.get(name).settings_schema(),
                    "plan": self._context.workflows.describe(name)["plan"],
                }
                for name in self._context.workflows.ids()
            ],
            # a workflow composed from the user's ask: ``workflow: {intent: {...}}`` (``planner.compose``),
            # made of the step types a plan's Data Gear runs (the common ones and the Data Gear's)
            "workflow_intent": INTENT_SCHEMA,
            "steps": [
                kind.describe(name)
                for name, kind in sorted(steps().items())
                if kind.gear in (None, Gear.DATA_GEAR)
            ],
            "data_locations": "Use user-supplied paths or URIs unchanged; never invent a scheme.",
        }

    def check(self, partial: Any) -> None:
        """Raise ``invalid_task`` listing every issue that blocks compiling the completed TaskSpec."""
        self._checked(partial)

    def draft(self, partial: Any) -> dict[str, Any]:
        """Complete and check ``partial``, each VLM model its methods choose included
        (``_check_vlms``); return the TaskSpec, its defaults, summary and digest."""
        checked = self._checked(partial)
        task = checked.task
        self._check_vlms(task, checked.applied)
        gears = self._first_gears(task)
        constraints = self.execution_constraints(task)
        return {
            "task": task,
            "defaults_applied": checked.applied,
            "digest": digest(task),
            "summary": {
                **_summary(task, gears),
                **self._preset_summary(task),
                **self._teacher_settings(gears),
                "deft_model": (self._context.vlm_endpoint or {}).get("model"),
                "deft_base_url": (self._context.vlm_endpoint or {}).get("base_url"),
                "loop": self._loop(task),
                "execution_constraints": constraints,
                "execution_disclosure": execution_disclosure(constraints),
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
            "execution_constraints": self.execution_constraints(task),
        }
        if header.replan is not None:
            spec["parent_plan_id"] = header.replan.parent_plan_id
            spec["replan_reason"] = header.replan.reason
        require_plan_spec(spec)
        return spec

    def execution_constraints(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Approval facts from a checked TaskSpec, not evidence of worker admission or delivery."""
        return _execution_constraints(task, self._loop(task))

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
        issues = _loop_issues(task, resolve_workflow(task["workflow"], self._context.workflows))
        issues = issues or self._teachers.task_issues(task)
        if issues:
            _invalid(issues, applied)
        applied += self._teachers.with_default_preset(task)
        return _Checked(task, applied)

    def _check_vlms(self, task: Mapping[str, Any], applied: list[str]) -> None:
        """``invalid_task`` naming each VLM model the task's methods choose (``CvContext.vlm``: the
        ``request``'s, not the gateway's own) that fails ``vlm_check`` at the endpoint it asks, with
        the check's reason."""
        if self._vlm_check is None:
            return
        issues = []
        for module, method in (task.get("methods") or {}).items():
            vlm = self._context.vlm(module, method)
            if vlm is None or vlm["source"] != "request":
                continue
            try:
                self._vlm_check(vlm["model"], vlm["base_url"])
            except KhaiError as error:
                issues.append(f"methods/{module}/params/model: {error.message}")
        if issues:
            _invalid(issues, applied)

    def _first_gears(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Revision 1's gears: the first teacher, with the whole plan budget."""
        draft = self._teachers.first_draft(task)
        return self._teachers.compile(draft, GearsContext(task, task["budget"]["gpu_hours"]))

    def resolved(self, gears: Mapping[str, Any]) -> dict[str, Any]:
        """What the teacher of ``gears`` runs with beyond its gears, resolved from the site's CV
        defaults now (a plan's record keeps it): its Data Gear ``methods``, each one's ``name``,
        ``source``, ``vlm`` (``_teacher_methods``) and complete ``params`` (the defaults' with the
        request's on top, ``with_methods``), and its whole ``config`` (the catalog's, with the
        request's changes)."""
        methods = self._teacher_methods(gears)
        requested = gears.get("methods") or {}
        chosen = {
            module: {"name": spec["name"], "params": (requested.get(module) or {}).get("params") or {}}
            for module, spec in methods.items()
        }
        complete = with_methods(self._context.defaults, chosen)["methods"]
        return {
            "methods": {
                module: {**spec, "params": complete[module][spec["name"]]} for module, spec in methods.items()
            },
            "config": self._teacher_config(gears),
        }

    def _preset_summary(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The first teacher's preset (``model_preset``), the request's or its model's default, when its
        model has presets."""
        name = self._teachers.preset(task)
        return {"model_preset": name} if name else {}

    def _teacher_settings(self, gears: Mapping[str, Any]) -> dict[str, Any]:
        """What the first teacher's Data Gear runs with, for the user to check and change: its CV
        ``methods`` (``_teacher_methods``) and the configuration its catalog shows (``model_config``,
        by path)."""
        manifest = self._context.host(gears["model"]["model_id"]).binding.spec.manifest
        config = self._teacher_config(gears)
        return {
            "methods": self._teacher_methods(gears),
            "model_config": {path: _at(config, path) for path in manifest.get("shown_config") or []},
        }

    def _teacher_methods(self, gears: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """The CV method of each Data Gear module of the teacher of ``gears``: its ``name`` and
        ``source`` (the ``request``, the ``model``'s own or khai's ``default``), and for one that asks a
        VLM its ``vlm`` (``CvContext.vlm``: the model, its endpoint and whether the ``request``, the
        ``gateway`` or the ``default`` chose it)."""
        manifest = self._context.host(gears["model"]["model_id"]).binding.spec.manifest
        requested = gears.get("methods") or {}
        sources = {
            "request": {module: spec["name"] for module, spec in requested.items()},
            "model": manifest.get("methods") or {},
            "default": {module: own["default"] for module, own in self._context.defaults["methods"].items()},
        }
        methods = {}
        for module in DATA_GEAR_MODULES:
            source = next(name for name, chosen in sources.items() if module in chosen)
            methods[module] = {"name": sources[source][module], "source": source}
            vlm = self._context.vlm(module, requested.get(module) or methods[module])
            if vlm is not None:
                methods[module]["vlm"] = vlm
        return methods

    def _teacher_config(self, gears: Mapping[str, Any]) -> dict[str, Any]:
        """The configuration of the teacher of ``gears``: its catalog's, with the request's changes."""
        host = self._context.host(gears["model"]["model_id"])
        return merged(host.binding.config, gears["data_gear"].get(CONFIG_FIELD, {}))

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
            "rounds_are_maximum": True,
            "early_stop_reasons": list(workflow.stops),
            "max_teachers": self._max_teachers(task),
            # what the plan delivers and how it may end (``Workflow.profile``)
            "delivers": list(workflow.profile().delivers),
            "ends_as": list(workflow.profile().ends_as),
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


def _loop_issues(task: Mapping[str, Any], workflow: Workflow) -> list[str]:
    """What the plan needs beyond a valid request: a GPU budget, a different dataset for every role and
    what its workflow's profile requires (``Workflow.profile``): a deployment and a KPI target to judge
    for the DEFT loop, a KPI target for a workflow that keeps the better checkpoint.
    """
    issues = []
    requires = workflow.profile().requires
    if not (task.get("budget") or {}).get("gpu_hours"):
        issues.append("budget/gpu_hours: the plan needs a GPU-hour budget")
    if "deployment" in requires and not task.get("deployment"):
        issues.append("deployment: the plan needs a deployment target (device and runtime)")
    objectives = (task.get("kpi") or {}).get("objectives", [])
    if "kpi_target" in requires and not any(o.get("target") is not None for o in objectives):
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
            if target["target"] is not None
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


def _execution_constraints(task: Mapping[str, Any], loop: Mapping[str, Any]) -> dict[str, Any]:
    """Approval facts derived from the checked task; targets are not promised outcomes."""
    return {
        "budget": {
            "limit_hours": task["budget"]["gpu_hours"],
            "accounting": "active_job_elapsed_time",
            "multiplied_by_gpu_count": False,
            "idle_between_jobs_counted": False,
            "action_at_limit": "request_stop_and_block_new_jobs",
            "enforcement_status": "unverified",
            "enforcement_reason": "worker_enforcement_not_observed",
            "exact_cutoff_guaranteed": False,
            "stop_latency": "Detection and confirmed worker shutdown can overshoot the limit.",
        },
        "rounds": {
            "basis": "initial_approved_task",
            "maximum": loop["rounds"],
            "all_rounds_guaranteed": False,
            "early_stop_reasons": loop["early_stop_reasons"],
        },
        **(
            {
                "deployment": {
                    "target": dict(task["deployment"]),
                    "model_gear": "conditional_on_stage_results_policy_and_remaining_budget",
                    "artifact_guaranteed": False,
                    "evidence_required": (
                        "Delivered artifact and measured validation results, not target settings."
                    ),
                }
            }
            if task.get("deployment")
            else {}
        ),
    }
