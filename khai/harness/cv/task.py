# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TaskSpec the CV agent writes from Intake's intent, and the PlanSpec compiled from it.

The TaskSpec is the CV request (``khai.core.cv.schema.Request``): the workflow and its settings, the
task profile, the model, the datasets by role, the KPI (objectives and guards), the deployment and the
budget. A partial TaskSpec may leave fields out: the site's task defaults (``cv/defaults.py``) and then
the planner's input determination (``cv/planner/input_determination.py``) fill them before any check;
the compiled plan keeps the normalized request.

``PLAN_SPEC_SCHEMA`` is the shape of every PlanSpec revision. A revision's ``gears``
(``GEARS_SCHEMA``) are the settings of its model (a site binding) through the stages of its attempt:
the first stage's ``gear`` and ``workflow``, each gear's stage settings by gear name (``gears``), the
request's ``deployment`` and the model's GPU hours and loop time (``budget`` at the top level is the
plan's total). The compiler
builds revision 1, the original plan, with the first model's gears; each later revision adds the plan
supervisor's ``decision`` and ``revised_at``, and a ``propose`` decision brings the next model's gears.
Earlier gears stay in earlier revisions; each attempt names the revision it ran. A plan that replaces
another (a goal change) records ``parent_plan_id`` and ``replan_reason``.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from khai.core.contracts.workers import (
    gpu_types,
    has_gpu_devices,
    has_gpu_type,
    machine_identity,
    same_machine,
)
from khai.core.cv.resolved import (
    default_method,
    method_choices,
    method_levels,
    methods_table,
)
from khai.core.cv.schema import workflow_id
from khai.core.cv.vocab import ComponentKind, ErrorCode
from khai.core.cv.workflows.declarations import declarations
from khai.core.errors import ConflictError, KhaiError, ValidationError
from khai.harness import __version__
from khai.harness.cv import request_checks, task_provenance
from khai.harness.cv.approval import duration_text, execution_disclosure
from khai.harness.cv.context import ASTRA_METHOD, GAP_MODULE, CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.errors import fail
from khai.harness.cv.gears import CONFIG_FIELD, GearsContext, Teachers, render
from khai.harness.cv.methods import METHODS_FIELD, effective_methods
from khai.harness.cv.planner.compose import INTENT_SCHEMA
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.steps.layout import method_defaults
from khai.harness.cv.schema import TEXT_SCHEMA, digest, merged, require_schema
from khai.harness.cv.targets import bound, targets
from khai.harness.cv.vlm_check import loopback_hint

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
        "gear",
        "workflow",
        "datasets",
        "kpi",
        "gears",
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
        # ``inputs``: the request's staged run inputs (``Request.inputs``), by slot name
        "inputs": _OBJECT,
        "gear": _TEXT,  # the first stage's gear (``gears.first_gear``)
        "workflow_version": {"type": "integer", "minimum": 1},
        "workflow": {"anyOf": [_TEXT, _OBJECT]},  # a predefined id, or a custom config
        "datasets": _OBJECT,
        # ``kpi``: the plan's KPI (``None`` for a task plan that judges nothing)
        "kpi": {"type": ["object", "null"]},
        "deployment": _OBJECT,  # the request's, when it has one
        # the GPUs the plan's gear sessions run on (the request's or the draft's pick), when it
        # names them: the type every session's worker must have, and the host GPU indexes
        "gpu_type": _TEXT,
        "gpu_devices": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        # each gear's stage settings by gear name; the first stage's also hold ``config``
        "gears": {"type": "object", "additionalProperties": _OBJECT},
        "decisions": _OBJECT,  # who answers the gears' decision points (``answerer``)
        # the model's GPU hours and, when the site or the proposal sets one, its loop time
        "budget": {**BUDGET_SCHEMA, "additionalProperties": False},
    },
}

# The user requests a plan came from (``loop/request_trace.py``): their message ids (``request:<id>``),
# oldest first, the one whose turn proposed it and the one whose turn approved it, the change commands a
# replan came from and where the plan's whole request trace is (relative to the plan's folder).
TRACE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["requests", "file"],
    "properties": {
        "requests": {"type": "array", "items": _TEXT},
        "proposed_in": _TEXT,
        "approved_in": _TEXT,
        "commands": {"type": "array", "items": _TEXT},
        "file": _TEXT,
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
        # ``loop``: the plan's policy (``Request.loop``, resolved at compile); absent in a spec
        # written before it, which reads as ``optimize``
        "loop": {"enum": ["optimize", "task"]},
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
        "trace": TRACE_SCHEMA,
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


INVALID_PLAN_SPEC = "invalid_plan_spec"
INVALID_PLAN_SPEC_MESSAGE = "The PlanSpec revision is invalid"

# The modules whose method the plan's first stage runs (gap analysis, then mining near the failures).
DATA_GEAR_MODULES = ("gap_analysis", "mining")


def require_plan_spec(spec: Any) -> None:
    """Raise ``invalid_plan_spec`` listing every way ``spec`` is not a valid PlanSpec revision."""
    require_schema(PLAN_SPEC_SCHEMA, spec, INVALID_PLAN_SPEC, INVALID_PLAN_SPEC_MESSAGE)


@dataclass(frozen=True)
class Replan:
    """The plan a new plan replaces, and the user's reason."""

    parent_plan_id: str
    reason: str


# A plan's maximum runtime (``budget.wall_clock_s``: its wall time from its start, after which the plan is
# stopped) must be more than ``MIN_RUNTIME_S``. One of at most ``SHORT_RUNTIME_S`` is kept, with a
# warning (``SHORT_RUNTIME``) that it may be too short for the plan and a suggestion of at least
# ``SUGGESTED_RUNTIME_S``.
MIN_RUNTIME_S = 60.0
SHORT_RUNTIME_S = 1800.0
SUGGESTED_RUNTIME_S = 3600.0
SHORT_RUNTIME = "short_runtime"
LOOPBACK_VLM = "vlm_endpoint_loopback"  # the gap analysis' VLM URL names the machine itself
# Whose a plan's maximum runtime is (``execution_constraints.runtime.source``): the request's, or a
# default's (the site's task defaults, else the CV defaults' ``planner.budget``).
FROM_REQUEST, FROM_DEFAULT = "request", "default"


@dataclass(frozen=True)
class PlanHeader:
    """What the service assigns when it compiles a plan; ``replan`` when it replaces another, ``trace``
    the user requests it came from (``TRACE_SCHEMA``)."""

    plan_id: str
    compiled_at: str
    replan: Replan | None = None
    trace: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class _Checked:
    task: dict[str, Any]
    workflow: Any
    applied: list[str]
    missing: list[dict[str, str]]
    warnings: list[dict[str, Any]]
    fields: dict[str, list[str]]
    remote_checks: list[dict[str, Any]]
    runtime_source: str = FROM_REQUEST  # whose the maximum runtime is


class PlanCompiler:
    """Completes, checks and compiles TaskSpecs into PlanSpecs against the site (``CvContext``).

    ``vlm_check`` (the composition root's: ``model`` -> None, raising a ``KhaiError`` that says why
    the model cannot be used) checks each VLM model a TaskSpec's methods choose when it is drafted,
    at the gateway's LLM endpoint; None: drafts check none."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults | None = None,
        vlm_check: Callable[[str, str], None] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> None:
        self._context = context
        self._vlm_check = vlm_check
        self._resources = resources
        self._host_data_check = bool((resources or {}).get("host_data_check"))
        self._defaults = defaults or SiteDefaults()
        self._completion = RequestInputDetermination(context)
        self._teachers = Teachers(context, self._defaults.gears, self._defaults.teacher_wall_clock_s)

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
        workers = [
            {"id": worker.get("id"), "gpus": worker.get("gpus"), "gpu_model": worker.get("gpu_model")}
            for worker in (self._resources or {}).get("workers") or []
        ]
        return {
            "defaults": defaults,
            "required_without_default": required,
            "required_for_optimize": [
                "data.proxy", "data.mining_pool", "data.benchmark",
                "kpi.objectives.metric", "kpi.objectives.target",
                "deployment (device, runtime, precision — or an explicit 'no deployment target')",
                "kpi.guards latency limit (a value or an explicit 'none')",
            ],
            "execution": {
                "workers": workers,
                "max_gpus_per_instance": (self._resources or {}).get("max_gpus_per_instance"),
                **(
                    {"note": (self._resources or {})["note"]}
                    if (self._resources or {}).get("note")
                    else {}
                ),
                "one_machine_per_plan": True,
            },
            "provenance": "task_draft takes `provided`: the field paths the user stated; "
            "the draft reports provided / inferred / defaulted per field.",
            # the site's workflows and the step types an agent composes one from are the catalog's
            # own top-level ``workflows`` and ``steps`` rows (``service.catalog``), with the
            # settings schema and plan on each row — not repeated here
            "workflow_intent": INTENT_SCHEMA,
            "data_locations": "Use user-supplied paths or URIs unchanged; never invent a scheme.",
            # the workers with a recorded GPU inventory (``worker_facts``): a plan's ``gpu_type`` must be
            # one of theirs, and a plan without one runs on the first's (``_with_gpu_type``)
            **(
                {"workers": [_worker_row(worker) for worker in self._recorded_workers()]}
                if self._recorded_workers()
                else {}
            ),
        }

    def check(self, partial: Any) -> None:
        """Raise ``invalid_task`` listing every issue that blocks compiling the completed TaskSpec."""
        self._blocking(self._checked(partial))

    def draft(self, partial: Any, provided: Any = None, texts: Any = None) -> dict[str, Any]:
        """Complete and check ``partial``, each VLM model its methods choose included
        (``_check_vlms``); return the TaskSpec, its defaults, summary and digest. ``provided`` is the
        requester's list of the field paths the user stated, unioned with what ``texts`` (their
        messages) literally state; the draft reports which fields were provided, inferred or
        defaulted (``fields``), the required fields still open (``missing``) and non-blocking
        ``warnings``."""
        checked = self._checked(partial, provided, texts)
        task = checked.task
        self._check_vlms(task, checked.applied)
        gears = self._first_gears(task)
        self._refuse_unbuilt(task, checked.workflow, gears)
        constraints = self.execution_constraints(task, checked.runtime_source)
        return {
            "task": task,
            "defaults_applied": checked.applied,
            "missing": checked.missing,
            "ask_user": request_checks.ask_user(checked.missing, ()),
            "fields": checked.fields,
            "remote_checks": checked.remote_checks,
            "digest": digest(task),
            "summary": {
                **_summary(task, gears),
                **({"warnings": checked.warnings} if checked.warnings else {}),
                **self._preset_summary(task),
                "deft_model": (self._context.vlm_endpoint or {}).get("model"),
                "deft_base_url": (self._context.vlm_endpoint or {}).get("base_url"),
                **self._teacher_settings(partial, gears),
                "loop": self._loop(task),
                "execution_constraints": constraints,
                "execution_disclosure": execution_disclosure(constraints),
                **({"gpu": self._gpu_summary(task)} if self._resources is not None else {}),
            },
            "first_gears": gears,
        }

    def compile(self, partial: Any, expected_digest: str | None, header: PlanHeader) -> dict[str, Any]:
        """The PlanSpec for the completed ``partial`` TaskSpec.

        With ``expected_digest``, refuses a task that differs from the draft with that digest.
        """
        checked = self._checked(partial)
        self._blocking(checked)
        task = checked.task
        if expected_digest is not None and digest(task) != expected_digest:
            raise ValidationError(
                "unconfirmed_task",
                "The task differs from the draft with that digest",
                {"expected_digest": digest(task)},
            )
        gears = self._first_gears(task)
        self._refuse_unbuilt(task, checked.workflow, gears)
        spec = {
            "plan_id": header.plan_id,
            "revision": 1,
            "source_task": task,
            "task_digest": digest(task),
            "defaults_applied": checked.applied,
            "gears": gears,
            "loop": task["loop"],
            "scope": {"max_teachers": self._max_teachers(task), "order": "sequential"},
            "budget": task["budget"],
            "compiled_at": header.compiled_at,
            "compiler_version": COMPILER_VERSION,
            "execution_constraints": self.execution_constraints(task, checked.runtime_source),
        }
        if header.trace is not None:
            spec["trace"] = dict(header.trace)
        if header.replan is not None:
            spec["parent_plan_id"] = header.replan.parent_plan_id
            spec["replan_reason"] = header.replan.reason
        require_plan_spec(spec)
        return spec

    def execution_constraints(
        self, task: Mapping[str, Any], runtime_source: str = FROM_REQUEST
    ) -> dict[str, Any]:
        """Approval facts from a checked TaskSpec, not evidence of worker admission or delivery
        (``runtime_source``: whose its maximum runtime is, ``FROM_REQUEST`` or ``FROM_DEFAULT``)."""
        return _execution_constraints(task, self._loop(task), runtime_source)

    def _checked(self, partial: Any, provided: Any = None, texts: Any = None) -> _Checked:
        """Complete ``partial``; raise ``invalid_task`` listing every issue that blocks compiling it,
        or the first hard rule's own code with every issue and open field in its details.
        The maximum runtime is the request's (``runtime_source``) when ``partial`` gives one."""
        given = (partial.get("budget") if isinstance(partial, Mapping) else None) or {}
        runtime_source = (
            FROM_REQUEST if isinstance(given, Mapping) and given.get("wall_clock_s") is not None
            else FROM_DEFAULT
        )
        site = self._defaults.complete(partial, self._context)
        if not isinstance(site.task, Mapping):
            _invalid(["<root>: the TaskSpec is a JSON object (a CV request)"], site.applied)
        try:
            completion = self._completion.complete(site.task)
        except KhaiError as error:
            if error.code != ErrorCode.INVALID_ARGUMENTS:
                raise
            issues = list(error.info.details["issues"])
            # The checks that need no completed request still run, so one call reports
            # every contradiction.
            issues += (
                request_checks.data_path_issues(site.task, self._host_data_check)[0]
                if isinstance(site.task, Mapping)
                else []
            )
            issues += (
                request_checks.overlap_issues(site.task, self._host_data_check)
                if isinstance(site.task, Mapping)
                else []
            )
            first = issues[0] if issues else {}
            code = getattr(first.get("code"), "value", first.get("code"))
            missing = []
            partial_workflow = None
            try:
                partial_workflow = resolve_workflow(
                    site.task["workflow"], self._context.workflows,
                    given=site.task.get("inputs") or {},
                )
                missing = request_checks.missing_fields(site.task, partial_workflow, texts)
            except (KhaiError, KeyError, ValueError, AttributeError):
                pass
            suggestion = None
            if (
                partial_workflow is not None
                and not site.task.get("data")
                and any(
                    getattr(issue.get("code"), "value", issue.get("code"))
                    == ErrorCode.DATASET_REQUIRED.value
                    for issue in issues
                )
            ):
                suggestion = request_checks.data_free_workflow(
                    site.task, partial_workflow
                )
            details = {"issues": issues, "defaults_applied": site.applied}
            if missing:
                details["missing"] = missing
            if suggestion:
                details["suggestion"] = suggestion
            details["ask_user"] = request_checks.ask_user(missing, issues, suggestion)
            if code in request_checks.REFUSAL_CODES:
                raise ValidationError(code, first["message"], details)
            raise ValidationError(
                "invalid_task",
                "The task cannot be planned",
                {**details, "issues": render(issues)},
            )
        task, applied = completion.request, site.applied + completion.applied
        workflow = resolve_workflow(
            task["workflow"], self._context.workflows, given=task.get("inputs") or {}
        )
        workflow.check_version(task.get("workflow_version") or workflow.version)
        task["workflow_version"] = workflow.version
        task["loop"] = _resolved_loop(task)
        self._fill_planner_defaults(task, workflow, applied)
        device_default = request_checks.resolve_worker_device(task, self._resources)
        if device_default:
            applied.append(device_default)
        missing = request_checks.missing_fields(task, workflow, texts)
        issues = (
            request_checks.data_path_issues(task, self._host_data_check)[0]
            + request_checks.overlap_issues(task, self._host_data_check)
            + request_checks.pas_method_issues(task, self._context, self._host_data_check)
            + _runtime_issues(task)
            + request_checks.kpi_issues(task, self._context, applied)
            + request_checks.resource_issues(task, self._resources)
            + request_checks.model_task_issues(task, self._context)
        )
        if issues:
            first = issues[0]
            raise ValidationError(
                first["code"],
                first["message"],
                {
                    "issues": issues + [
                        {"code": "invalid_task", "message": line}
                        for line in self._teachers.task_issues(task)
                    ],
                    "missing": missing,
                    "defaults_applied": applied,
                    "ask_user": request_checks.ask_user(missing, issues),
                },
            )
        teacher_issues = self._teachers.task_issues(task)
        if teacher_issues:
            raise ValidationError(
                "invalid_task",
                "The task cannot be planned",
                {
                    "issues": teacher_issues,
                    "missing": missing,
                    "defaults_applied": applied,
                    "ask_user": request_checks.ask_user(missing, teacher_issues),
                },
            )
        applied += self._teachers.with_default_preset(task)
        applied += self._with_gpu_type(task)
        return _Checked(
            task,
            workflow,
            applied,
            missing,
            request_checks.warnings(task, workflow)
            + _runtime_warnings(task)
            + _vlm_warnings(
                task,
                workflow,
                self._context,
                _teacher_host(self._context, self._first_gears(task)),
                self._remote_workers(task),
            )
            + request_checks.resource_warnings(task, self._resources),
            task_provenance.provenance(
                task,
                applied,
                provided,
                self._defaults.defaults_table(task, self._context),
                texts=texts,
                title_of=self._task_title,
            ),
            request_checks.data_path_issues(task, self._host_data_check)[1],
            runtime_source,
        )

    def detected_provided(self, task: Mapping[str, Any], texts: Any) -> list[str]:
        """The fields of ``task`` whose values the user's messages (``texts``) state literally
        (``task_provenance.detected_provided`` with this context's task titles)."""
        return task_provenance.detected_provided(task, texts, self._task_title)

    def _task_title(self, task_id: Any) -> str | None:
        try:
            return (self._context.tasks.describe(task_id) or {}).get("title")
        except KhaiError:
            return None

    def _blocking(self, checked: _Checked) -> None:
        """``invalid_task`` while a value the plan compiles from is still open — what the workflow's
        plan profile requires (``Workflow.profile``): a deployment and a KPI target to judge for the
        DEFT loop, a KPI target for a workflow that keeps the better checkpoint. Everything else the
        plan needs is reported to the requester through ``missing`` or refused by its own rule."""
        task, workflow = checked.task, checked.workflow
        requires = workflow.profile().requires
        issues = []
        # an impossible pair: a task plan never finishes, so a workflow whose steps judge a
        # candidate (``keep: better``, a KPI check) could never end one (``Workflow.profile``)
        if task["loop"] == "task" and workflow.profile().ends_as != ("completed",):
            issues.append(
                f"{workflow_id(task)}: a workflow that judges a candidate "
                f"({', '.join(workflow.profile().ends_as)}) needs an optimize plan: name a KPI "
                "target or guard, or compose it without keep: better"
            )
        if not (task.get("budget") or {}).get("gpu_hours"):
            issues.append("budget/gpu_hours: the plan needs a GPU-hour budget")
        if "deployment" in requires and not task.get("deployment"):
            issues.append("deployment: the plan needs a deployment target (device and runtime)")
        objectives = (task.get("kpi") or {}).get("objectives", [])
        targeted = any(objective.get("target") is not None for objective in objectives)
        if "kpi_target" in requires and not targeted:
            issues.append("kpi/objectives: at least one objective needs a target")
        if issues:
            _invalid(issues, checked.applied)

    def _fill_planner_defaults(self, task: dict[str, Any], workflow: Any, applied: list[str]) -> None:
        """The configured planner defaults the request leaves open: a finite ``budget.gpu_hours``
        (``planner.defaults.budget``) and the loop's rounds, each recorded in ``applied``."""
        planner = self._context.defaults.get("planner", {})
        defaults = planner.get("defaults", {}) if isinstance(planner, Mapping) else {}
        budget = task.setdefault("budget", {})
        hours = request_checks.planner_gpu_hours(self._context) or 0
        if not budget.get("gpu_hours") and isinstance(hours, (int, float)) and hours > 0:
            budget["gpu_hours"] = hours
            applied.append(f"budget.gpu_hours = {hours} (planner default)")
        rounds = defaults.get("rounds", request_checks.PLANNER_DEFAULT_ROUNDS)
        key = workflow_id(task)
        settings = task.get(key)
        accepted = workflow.settings if isinstance(workflow.settings, Mapping) else {}
        name = next((n for n in ("iterations", "rounds") if n in accepted), None)
        if (
            name is not None
            and isinstance(settings, dict)
            and "rounds" not in settings
            and "iterations" not in settings
            and isinstance(rounds, int)
            and rounds > 0
        ):
            settings[name] = rounds
            applied.append(f"{key}.{name} = {rounds} (planner default)")

    def _check_vlms(self, request: Any, applied: list[str]) -> None:
        """``invalid_task`` naming each VLM model the request's methods choose (``CvContext.vlm``: the
        ``request``'s, not the gateway's own) that fails ``vlm_check`` at the endpoint it asks, with
        the check's reason."""
        if self._vlm_check is None or not isinstance(request, Mapping):
            return
        issues = []
        for module, method in (request.get(METHODS_FIELD) or {}).items():
            vlm = self._context.vlm(module, method)
            if vlm is None or vlm["source"] != "request":
                continue
            try:
                self._vlm_check(vlm["model"], vlm["base_url"])
            except KhaiError as error:
                issues.append(f"methods/{module}/params/model: {error.message}")
        if issues:
            _invalid(issues, applied)

    def _recorded_workers(self) -> list[Mapping[str, Any]]:
        """The workers with a recorded readiness report (``resources.workers``), each ``{id, inventory,
        machine_id}``: the site's GPU facts as their last check recorded them, for the draft's GPU
        checks — a plan's ``gpu_type`` must be one of theirs."""
        return list((self._resources or {}).get("workers") or [])

    def _with_gpu_type(self, task: dict[str, Any]) -> list[str]:
        """Check the task's GPU type against the recorded worker inventories (``_recorded_workers``),
        or give it one: the type of the first recorded worker's first GPU, which the returned
        ``defaults_applied`` line names. ``gpu_type_unavailable`` for a type no recorded worker has
        (``gpu_matches``), its details listing each GPU type they have and where (``available``);
        ``no_gpu_worker`` when recorded workers exist but none lists a GPU. A task that names its
        GPUs (``gpu_devices``, host indexes) needs a recorded worker with a GPU of the type at each;
        without a type it gets the type of its first GPU there (``_with_devices_type``);
        ``gpu_devices_unavailable`` otherwise. Nothing without recorded workers — the GPU facts are
        then unknown, which the draft's ``gpu_facts_unknown`` warning already says."""
        workers = self._recorded_workers()
        if not workers:
            return []
        listing = [worker for worker in workers if worker.get("inventory")]
        if not listing:
            unlisted = {worker["id"]: worker.get("gpu_probe_error") for worker in workers}
            raise ConflictError(
                "no_gpu_worker",
                "No worker registered with the gateway lists a GPU, so the plan's GPU type cannot be"
                + (" checked" if task.get("gpu_type") else " chosen")
                + (f" (registered without one: {', '.join(sorted(unlisted))})" if unlisted else "")
                + ". Start a worker with a GPU, then ask again",
                {"gpu_type": task.get("gpu_type"), "workers": unlisted},
            )
        wanted, devices = task.get("gpu_type"), task.get("gpu_devices")
        if wanted is None and devices:
            return self._with_devices_type(task, listing, devices)
        if wanted is None:
            first = listing[0]
            task["gpu_type"] = gpu_types(first["inventory"])[0]
            return [
                f"gpu_type: {task['gpu_type']} (worker {first['id']}'s: the first worker with a"
                " recorded GPU inventory)"
            ]
        if not any(has_gpu_type(worker["inventory"], wanted) for worker in listing):
            available = _available_gpus(listing)
            raise ValidationError(
                "gpu_type_unavailable",
                f"No worker registered with the gateway has {wanted} GPUs; the GPUs registered now: "
                + "; ".join(f"{item['gpu_type']} ({', '.join(item['workers'])})" for item in available),
                {"gpu_type": wanted, "available": available},
            )
        if devices and not any(
            has_gpu_devices(worker["inventory"], devices, wanted) for worker in listing
        ):
            _devices_unavailable(devices, wanted, listing)
        return []

    def _with_devices_type(
        self, task: dict[str, Any], listing: list[Mapping[str, Any]], devices: list[int]
    ) -> list[str]:
        """Give a task that names its GPUs (``gpu_devices``) but no GPU type the type of its first GPU on
        the first recorded worker with a GPU at each of its indexes, all of that type;
        ``gpu_devices_unavailable`` when no recorded worker has them."""
        for worker in listing:
            named = {gpu.get("index"): gpu.get("model") for gpu in worker["inventory"]}
            if devices[0] in named and has_gpu_devices(worker["inventory"], devices, named[devices[0]]):
                task["gpu_type"] = named[devices[0]]
                return [
                    f"gpu_type: {task['gpu_type']} (the type of GPUs {_indexes(devices)} on worker"
                    f" {worker['id']}, the first worker with a recorded inventory listing them)"
                ]
        _devices_unavailable(devices, None, listing)

    def _remote_workers(self, task: Mapping[str, Any]) -> list[str] | None:
        """The recorded workers the plan may run on (``_gpu_summary``'s, or every one without a GPU
        type) that are not on the gateway's machine (``same_machine``: their recorded ``machine_id``),
        by id; None when the workers are not known (none recorded, or none eligible): a loopback VLM
        URL then gets the warning."""
        workers = (self._resources or {}).get("workers")
        if workers is None:
            return None
        wanted, devices = task.get("gpu_type"), task.get("gpu_devices")
        candidates = [
            worker
            for worker in workers
            if not wanted
            or (
                worker.get("inventory")
                and has_gpu_type(worker["inventory"], wanted)
                and (not devices or has_gpu_devices(worker["inventory"], devices, wanted))
            )
        ]
        if not candidates:
            return None
        here = machine_identity()
        return [worker["id"] for worker in candidates if not same_machine(worker, here)]

    def _gpu_summary(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The draft's GPU: its type and the recorded workers with a GPU of it (each gear session of the
        plan runs on one of them); with ``gpu_devices``, the GPU indexes the plan's containers get
        (``devices``) and only the workers that have them."""
        wanted, devices = task.get("gpu_type"), task.get("gpu_devices")
        workers = [
            worker["id"]
            for worker in self._recorded_workers()
            if wanted
            and worker.get("inventory")
            and has_gpu_type(worker["inventory"], wanted)
            and (not devices or has_gpu_devices(worker["inventory"], devices, wanted))
        ]
        return {"type": wanted, "workers": workers, **({"devices": list(devices)} if devices else {})}

    def _first_gears(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Revision 1's gears: the first model, with the whole plan budget."""
        draft = self._teachers.first_draft(task)
        return self._teachers.compile(draft, GearsContext(task, task["budget"]["gpu_hours"]))

    def _refuse_unbuilt(
        self, task: Mapping[str, Any], workflow: Any, gears: Mapping[str, Any]
    ) -> None:
        """Refuse ``method_not_built`` a task whose workflow's resolved step methods no
        configured image offers as built: its Jobs could never be routed (``image_for``
        takes no image whose method is a registered skeleton), so the plan fails at draft
        or proposal instead of mid-run. The methods resolve like a run's
        (``method_defaults``: the request's own choice, the site's, the bound model
        manifest's, a ``default_for`` match, the declaring gear's, ``module_default``).
        """
        offers = self._context.planning_offers()
        if offers is None:
            return
        host = _teacher_host(self._context, gears)
        plan = SimpleNamespace(
            defaults=self._context.defaults,
            choices={
                module: spec
                for module, spec in (task.get(METHODS_FIELD) or {}).items()
                if isinstance(spec, Mapping)
            },
            binding=host.binding if host is not None else None,
            methods=offers.methods(),
        )
        unbuilt = offers.unbuilt_methods(workflow.config, method_defaults(plan))
        if unbuilt:
            detail = ", ".join(
                f"{name} ({method})" for name, method in sorted(unbuilt.items())
            )
            raise ValidationError(
                "method_not_built",
                f"Workflow {workflow.id} needs {detail}, which no configured image"
                " offers as built",
                {"steps": unbuilt},
            )

    def resolved(self, gears: Mapping[str, Any]) -> dict[str, Any]:
        """What the teacher of ``gears`` runs with beyond its gears, resolved from the site's CV
        defaults now (a plan's record keeps it): its Data Gear ``methods``, each one's ``name``,
        ``source``, ``vlm`` (``_teacher_methods``) and complete ``params`` (the resolved choices
        the compiled stage carries), and its whole ``config`` (the catalog's, with the request's
        changes)."""
        requested = (gears["gears"].get(gears["gear"]) or {}).get(METHODS_FIELD) or {}
        methods = self._teacher_methods(gears, requested)
        chosen = {
            module: {"name": spec["name"], "params": (requested.get(module) or {}).get("params") or {}}
            for module, spec in methods.items()
        }
        offers = self._context.planning_offers()
        if offers is not None:
            complete = method_choices(self._context.defaults, chosen, offers.methods())
        else:  # no describe store: the record resolves to the deployment's values alone
            table = methods_table(self._context.method_defaults())
            complete = {
                module: {
                    "name": spec["name"],
                    "params": {
                        **((table.get(module) or {}).get(spec["name"]) or {}),
                        **(spec.get("params") or {}),
                    },
                }
                for module, spec in chosen.items()
            }
        return {
            "methods": {
                module: {**spec, "params": complete[module]["params"]}
                for module, spec in methods.items()
            },
            "config": self._teacher_config(gears),
        }

    def _preset_summary(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The first teacher's preset (``model_preset``), the request's or its model's default, when its
        model has presets."""
        name = self._teachers.preset(task)
        return {"model_preset": name} if name else {}

    def _teacher_settings(self, request: Any, gears: Mapping[str, Any]) -> dict[str, Any]:
        """What the first teacher's first stage runs with, for the user to check and change: its CV
        ``methods`` (``_teacher_methods``) and the configuration its catalog shows
        (``model_config``, by path).

        ``request`` is the partial the requester wrote: its ``methods`` are only the ones the user
        named (the completed TaskSpec carries every filled module, its sources lost).
        """
        named = request.get(METHODS_FIELD) if isinstance(request, Mapping) else None
        host = _teacher_host(self._context, gears)
        manifest = host.binding.spec.manifest if host is not None else {}
        config = self._teacher_config(gears)
        return {
            "methods": self._teacher_methods(gears, named or {}),
            "model_config": {
                path: _at(config, path) for path in manifest.get("shown_config") or []
            },
        }

    def _teacher_methods(
        self, gears: Mapping[str, Any], named: Mapping[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """The CV method of each Data Gear module of the teacher of ``gears``: its ``name`` and
        ``source`` (``default_method``'s: the ``request``, the ``site``'s, the ``model``'s own,
        a described ``method`` or khai's ``default``), and for one that
        asks a VLM its ``vlm`` (``CvContext.vlm``: the model, its endpoint and whether the
        ``request``, the ``gateway`` or the ``default`` chose it). ``named`` is the request's own
        ``methods``."""
        host = _teacher_host(self._context, gears)
        manifest = host.binding.spec.manifest if host is not None else {}
        named_names = {
            module: spec["name"]
            for module, spec in named.items()
            if isinstance(spec, Mapping) and "name" in spec
        }
        offers = self._context.planning_offers()
        described = offers.methods() if offers is not None else {}
        levels = method_levels(self._context.defaults)
        methods = {}
        for module in DATA_GEAR_MODULES:
            name, source = default_method(
                module,
                {
                    "request": named_names.get(module),
                    "site": levels.get(module, {}).get("site"),
                    "model": (manifest.get("methods") or {}).get(module),
                    "model_facts": manifest,
                    "gear": levels.get(module, {}).get("gear"),
                },
                described,
            )
            if name is None:
                continue
            methods[module] = {"name": name, "source": source}
            own = named.get(module)
            merged = (
                {**methods[module], **own} if isinstance(own, Mapping) else methods[module]
            )
            vlm = self._context.vlm(module, merged)
            if vlm is not None:
                methods[module]["vlm"] = vlm
        return methods

    def _teacher_config(self, gears: Mapping[str, Any]) -> dict[str, Any]:
        """The configuration of the teacher of ``gears``: its catalog's, with the request's changes."""
        host = _teacher_host(self._context, gears)
        stage = gears["gears"].get(gears["gear"]) or {}
        return merged(host.binding.config if host is not None else {}, stage.get(CONFIG_FIELD, {}))

    def _loop(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The loop the user approves: the workflow each model's first stage runs, its steps, its
        maximum iterations (``rounds``), how many models the plan may try (``max_teachers``) and
        each model's loop time in seconds (``teacher_wall_clock_s``, when the site sets one)."""
        workflow = resolve_workflow(
            task["workflow"], self._context.workflows, given=task.get("inputs") or {}
        )
        settings = task.get(workflow_id(task), {})
        loop = {
            "workflow": workflow.title,
            "workflow_version": workflow.version,
            "steps": workflow.description,
            "rounds": workflow.rounds(settings),
            "rounds_are_maximum": True,
            "early_stop_reasons": list(workflow.stops),
            "max_teachers": self._max_teachers(task),
            # what the plan delivers and how it may end (``Workflow.profile``)
            "delivers": list(workflow.profile().delivers),
            "ends_as": list(workflow.profile().ends_as),
        }
        declared = declarations()
        components = declared.components()
        types = declared.step_types()
        overrides = {}
        for step in workflow.steps():
            for entry in types[step["step"]][1].get("build") or ():
                method = (entry.get("request") or {}).get("method")
                component = entry.get("component")
                if not (isinstance(method, Mapping) and isinstance(method.get("name"), str)
                        and isinstance(component, str)):
                    continue
                for module in (components.get(component, {}).get("uses") or {}).get("methods", []):
                    declared_methods = overrides.setdefault(component, {}).setdefault(module, [])
                    if method not in declared_methods:
                        declared_methods.append(dict(method))
        if overrides:
            loop["component_methods"] = overrides
        if self._defaults.teacher_wall_clock_s is not None:
            loop["teacher_wall_clock_s"] = self._defaults.teacher_wall_clock_s
        return loop

    def _max_teachers(self, task: Mapping[str, Any]) -> int:
        given = task["model"].get("max_candidates")
        return given if given is not None else self._context.defaults["planner"]["selection"]["k"]


def _worker_row(worker: Mapping[str, Any]) -> dict[str, Any]:
    """A recorded worker (``worker_facts``: ``{id, inventory, machine_id}``) as the catalog lists it:
    its id and GPUs."""
    return {
        "worker_id": worker["id"],
        "gpus": [
            _gpu_row(gpu)
            for gpu in sorted(worker.get("inventory") or (), key=lambda gpu: gpu.get("index", 0))
        ],
    }


def _gpu_row(gpu: Mapping[str, Any]) -> dict[str, Any]:
    """A GPU as the catalog and the refusals show it: its index, name and memory (GiB; ``shared_memory``:
    the system's, which the CPU shares)."""
    memory_mb = gpu.get("memory_mb")
    return {
        "index": gpu.get("index"),
        "name": gpu.get("model"),
        "memory_gib": None if memory_mb is None else round(memory_mb / 1024, 1),
        "shared_memory": bool(gpu.get("shared_memory")),
    }


def _available_gpus(workers: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each GPU type the workers have, in the order they were recorded: its name, memory, and each worker
    with it and how many of those GPUs it has (``workers``, ``gpu_count``)."""
    found: dict[str, dict[str, Any]] = {}
    for worker in workers:
        for gpu in sorted(worker["inventory"], key=lambda gpu: gpu.get("index", 0)):
            row = _gpu_row(gpu)
            item = found.setdefault(
                gpu.get("model"),
                {
                    "gpu_type": gpu.get("model"),
                    "memory_gib": row["memory_gib"],
                    "shared_memory": bool(gpu.get("shared_memory")),
                    "workers": [],
                    "gpu_count": {},
                },
            )
            if worker["id"] not in item["workers"]:
                item["workers"].append(worker["id"])
            item["gpu_count"][worker["id"]] = item["gpu_count"].get(worker["id"], 0) + 1
    return list(found.values())


def _indexes(devices: Any) -> str:
    return ", ".join(str(index) for index in devices)


def _devices_unavailable(
    devices: Any, gpu_type: str | None, workers: list[Mapping[str, Any]]
) -> None:
    """``gpu_devices_unavailable``: no recorded worker has a GPU at each of ``devices`` (each of
    ``gpu_type`` when given); its details list each worker's GPUs by index (``available``)."""
    of_type = f" {gpu_type}" if gpu_type else ""
    available = {
        worker["id"]: [
            _gpu_row(gpu) for gpu in sorted(worker["inventory"], key=lambda gpu: gpu.get("index", 0))
        ]
        for worker in workers
    }
    raise ValidationError(
        "gpu_devices_unavailable",
        f"No worker registered with the gateway has{of_type} GPUs at indexes {_indexes(devices)}; the GPUs"
        " registered now: "
        + "; ".join(
            f"{worker_id}: " + ", ".join(f"{gpu['index']} {gpu['name']}" for gpu in gpus)
            for worker_id, gpus in available.items()
        ),
        {"gpu_devices": list(devices), "gpu_type": gpu_type, "available": available},
    )


def _vlm_warnings(
    task: Mapping[str, Any], workflow: Any, context: CvContext, host: Any, remote: Any = None
) -> list[dict[str, Any]]:
    """``vlm_endpoint_loopback`` when the workflow runs the gap analysis (its ``analyzer`` steps) with
    Astra's VLM checks, their endpoint (the resolved method's ``base_url``, the gateway's DEFT VLM when
    the request names none) names the gateway's machine (``localhost``, a loopback address), and the
    plan may run on a worker on another machine (``remote``: those workers' ids; None when not known):
    the gap analysis runs in a gear container, which reaches its own worker's machine, so the session's
    VLM check (``ExecutionSite.check_vlm``) would fail there before the gear starts. None when every
    worker the plan may run on is on the gateway's machine: its Jobs get the URL as their containers
    reach it (``ExecutionSite.reachable``)."""
    if ComponentKind.ANALYZER not in workflow.component_kinds:
        return []
    methods = effective_methods(context, task.get(METHODS_FIELD), host)
    gap = methods.get(GAP_MODULE) or {}
    if gap.get("name") != ASTRA_METHOD or (gap.get("params") or {}).get("verify") is False:
        return []
    params = {**context._method_params(GAP_MODULE, ASTRA_METHOD), **(gap.get("params") or {})}
    base_url = str(params.get("base_url") or (context.vlm_endpoint or {}).get("base_url") or "")
    if remote is not None and not remote:
        return []
    hint = loopback_hint(base_url, remote or ())
    if not hint:
        return []
    return [
        {
            "code": LOOPBACK_VLM,
            "message": f"The gap analysis' VLM endpoint cannot be reached from the gear containers:{hint}.",
            "details": {"base_url": base_url},
        }
    ]


def _invalid(issues: list[str], applied: list[str]) -> None:
    raise ValidationError(
        "invalid_task", "The task cannot be planned", {"issues": issues, "defaults_applied": applied}
    )


def _kpi_targeted(task: Mapping[str, Any]) -> bool:
    """The request's KPI asks for something: an objective with a target, or a guard."""
    kpi = task.get("kpi") or {}
    return any(
        objective.get("target") is not None for objective in kpi.get("objectives", [])
    ) or bool(kpi.get("guards"))


def _resolved_loop(task: Mapping[str, Any]) -> str:
    """The plan's loop policy: the request's ``loop``, else ``optimize`` when the KPI asks for
    something, else ``task``. An explicit ``optimize`` needs a KPI target or guard
    (``optimize_needs_target``)."""
    loop = task.get("loop")
    if loop == "optimize" and not _kpi_targeted(task):
        fail(
            ErrorCode.OPTIMIZE_NEEDS_TARGET,
            "loop: an optimize plan needs a KPI objective with a target or a guard; "
            "name one, or run it as a task",
            path=["loop"],
        )
    return loop or ("optimize" if _kpi_targeted(task) else "task")


def _teacher_host(context: CvContext, gears: Mapping[str, Any]) -> Any:
    """The attempt's bound model host; ``None`` for a plan whose request names no model."""
    model_id = (gears.get("model") or {}).get("model_id")
    return context.host(model_id) if model_id is not None else None


def _summary(task: Mapping[str, Any], gears: Mapping[str, Any]) -> dict[str, Any]:
    summary = {
        "task": f"{', '.join(task['task'])} ({workflow_id(task)})",
        "teacher": (gears.get("model") or {}).get("model_id"),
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
        parts.append(f"a maximum runtime of {duration_text(budget['wall_clock_s'])}")
    return ", ".join(parts)


def _runtime_issues(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``invalid_task`` when the task's maximum runtime is at most ``MIN_RUNTIME_S``: no plan could run
    in it."""
    wall_clock_s = (task.get("budget") or {}).get("wall_clock_s")
    if wall_clock_s is None or wall_clock_s > MIN_RUNTIME_S:
        return []
    return [
        {
            "code": "invalid_task",
            "path": ["budget", "wall_clock_s"],
            "message": (
                "budget/wall_clock_s: the plan's maximum runtime must be more than"
                f" {duration_text(MIN_RUNTIME_S)}; it is {duration_text(wall_clock_s)}."
            ),
        }
    ]


def _runtime_warnings(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A maximum runtime of at most ``SHORT_RUNTIME_S`` may be too short to run the plan
    (``SHORT_RUNTIME``), with at least ``SUGGESTED_RUNTIME_S`` suggested."""
    wall_clock_s = (task.get("budget") or {}).get("wall_clock_s")
    if wall_clock_s is None or wall_clock_s > SHORT_RUNTIME_S:
        return []
    return [
        {
            "code": SHORT_RUNTIME,
            "message": (
                f"The maximum runtime of {duration_text(wall_clock_s)} may be too short to run the plan:"
                " it is stopped when the time is up, whatever it has reached by then. A maximum runtime"
                f" of at least {duration_text(SUGGESTED_RUNTIME_S)} is suggested."
            ),
            "details": {"wall_clock_s": wall_clock_s, "suggested_wall_clock_s": SUGGESTED_RUNTIME_S},
        }
    ]


def _execution_constraints(
    task: Mapping[str, Any], loop: Mapping[str, Any], runtime_source: str = FROM_REQUEST
) -> dict[str, Any]:
    """Approval facts derived from the checked task; targets are not promised outcomes. The maximum
    runtime (``runtime``, when the task has one) is counted from the plan's start and stops the plan
    once used up; ``source`` says whose it is (``runtime_source``)."""
    wall_clock_s = task["budget"].get("wall_clock_s")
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
                "runtime": {
                    "limit_seconds": wall_clock_s,
                    "limit_hours": wall_clock_s / 3600,
                    "source": runtime_source,
                    "counted_from": "plan_start",
                    "action_at_limit": "request_stop_and_block_new_jobs",
                    "exact_cutoff_guaranteed": False,
                    "stop_latency": "Detection and confirmed worker shutdown can overshoot the limit.",
                }
            }
            if wall_clock_s is not None
            else {}
        ),
        **(
            {
                "deployment": {
                    "target": dict(task["deployment"]),
                    "system_gear": "conditional_on_stage_results_policy_and_remaining_budget",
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
