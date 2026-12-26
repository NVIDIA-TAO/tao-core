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
another (a goal change) records ``parent_plan_id`` and ``replan_reason``. Every plan records the user
requests it came from (``trace``: their message ids, ``workflow/plans/trace.py``).
"""

import posixpath
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol

from khai.core.contracts.worker_channels import (
    WorkerRegistration,
    gpu_indexes,
    gpu_types,
    has_gpu_count,
    has_gpu_devices,
    has_gpu_type,
    machine_identity,
    same_machine,
)
from khai.core.cv.defaults import with_methods
from khai.core.cv.schema import Deployment, workflow_id
from khai.core.cv.vocab import ComponentKind, ErrorCode, Gear, Method, Module
from khai.core.cv.workflows.steps import steps
from khai.core.errors import ConflictError, KhaiError, ValidationError
from khai.harness import __version__
from khai.harness.cv.approval import duration_text, execution_disclosure
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import DATA_ROOT_FIELD, SiteDefaults
from khai.harness.cv.gears import CONFIG_FIELD, GearsContext, Teachers, render
from khai.harness.cv.planner.compose import INTENT_SCHEMA
from khai.harness.cv.planner.feasibility import dataset_folder_facts, dataset_issues
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.workflows import Workflow, resolve_workflow
from khai.harness.cv.runner.gears import builder as step_builder
from khai.harness.cv.runner.gears.common.base import not_built_reason
from khai.harness.cv.schema import TEXT_SCHEMA, digest, merged, require_schema
from khai.harness.cv.targets import bound, targets
from khai.harness.cv.vlm_check import loopback_hint

COMPILER_VERSION = f"khai.harness {__version__}"
# What only the user or a configured default gives a plan: ``input_requirements`` lists those no default
# gives (``required_without_default``), and an ``invalid_task`` refusal those its task still lacks.
USER_INPUTS = ("deployment.device", "deployment.runtime", "budget.gpu_hours")

# What a DEFT round that generates does with zimage_t2i_v2, the model stack's pas-sdg run (its skill's
# workflow), and what a round generates for (the failure router's ``round_choice``), as the proposal shows
# them.
PAS_SDG_STEPS = (
    "plan: a quota of images for each failure group the round generates for (an attribute value, such as "
    "shoe type=sandals), with 1-3 target values in each image's text prompt",
    "generate: the text-to-image model draws a person for each prompt",
    "detect and crop: a person detector (NVIDIA TAO PeopleNet, on the CPU) crops the person and drops an "
    "image with no person, a cut-off head or feet, or a second person",
    "degrade: each crop takes the height, JPEG quality and sharpness of a random real crop in the method's "
    "calibration table (measured on PAS benchmark crops)",
    "verify: the verifier names the person's attributes; the DEFT VLM answers follow-up questions for dress "
    "and cropped jacket",
    "keep: an image is kept only when the verifier confirms two of its target values (its one, when it has "
    "one); each kept image becomes three captioned training rows (easy, medium, hard) labelled with the "
    "verifier's attributes",
)
GENERATION_RULE = (
    "After its gap analysis a round may mine the data pool and generate synthetic images. The gap "
    "analysis' VLM advises mine or generate for each failure group seen in an earlier round (a group seen "
    "for the first time is mined, so the first round only mines); the round generates for the groups "
    "advised generate that the method can make and mines the failed searches of every other group. "
    "Training uses every sample mined or generated so far."
)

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

# The user requests a plan came from (``workflow/plans/trace.py``): their message ids (``request:<id>``),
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

# The modules whose method a Data Gear runs (gap analysis, then mining near the failures).
DATA_GEAR_MODULES = (Module.GAP_ANALYSIS.value, Module.MINING.value)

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
# Where a plan's held-out benchmark comes from (``execution_constraints.benchmark.source``): a location the
# request gave (its own path, or under the data root it gave), the site's default data root, or none. KHAI
# never splits a dataset to make one (``split``: ``none``).
USER_PROVIDED, SITE_DEFAULT, NO_BENCHMARK = "user_provided", "site_default", "none"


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
    """What the service assigns when it compiles a plan; ``replan`` when it replaces another, ``trace``
    the user requests it came from (``TRACE_SCHEMA``)."""

    plan_id: str
    compiled_at: str
    replan: Replan | None = None
    trace: Mapping[str, Any] | None = None


class ExtrasCheck(Protocol):
    """Fills in and checks what a request says of the gears after the Data Gear (``gears``) and of the steps
    of the site's own skills (``extra_steps``), for a site that can run them
    (``khai.harness.cv.plan.request``)."""

    def __call__(
        self, task: dict[str, Any], workflow: Workflow, host: HostBinding, gpus: int | None
    ) -> tuple[list[str], list[str]]:
        """Complete ``task`` itself. ``host``: the model that the plan starts with; ``gpus``: how many GPUs
        its steps get, None when nobody knows. Gives a line for each value filled in, and every problem."""
        ...


@dataclass(frozen=True)
class _Checked:
    task: dict[str, Any]
    applied: list[str]
    runtime_source: str = FROM_REQUEST  # whose the maximum runtime is (``FROM_REQUEST``, ``FROM_DEFAULT``)
    benchmark_source: str = NO_BENCHMARK  # where its benchmark is from (``USER_PROVIDED``, ``SITE_DEFAULT``)


class PlanCompiler:
    """Completes, checks and compiles TaskSpecs into PlanSpecs against the site (``CvContext``).

    ``vlm_check`` (the composition root's: ``model, base_url`` -> None, raising a ``KhaiError`` that
    says why the model cannot be used there) checks each VLM model a TaskSpec's methods choose when it
    is drafted, at the gateway endpoint the method asks, with that endpoint's key; None: drafts check
    none.

    ``workers`` (the composition root's: the workers registered with the gateway now, in the order they
    registered, each with the GPUs it reported) gives every TaskSpec its GPU type (``gpu_type``,
    ``_with_gpu_type``): one a registered worker has, else ``gpu_type_unavailable``; without one, the
    first registered worker's; ``no_gpu_worker`` when no registered worker lists a GPU. None: no GPU
    type is checked or chosen.

    ``fixed_gpus``: a request that says nothing of the number of GPUs gets it now, once and for all
    (``_gpu_count``), for the workflow engine, which books that many for each step on whatever worker is
    free. Without it, such a plan gets every GPU of the worker that each of its gear sessions starts on.

    ``extras``: completes and checks the gears after the Data Gear and the steps of the site's own skills.
    None: a plan cannot have any."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults | None = None,
        vlm_check: Callable[[str, str], None] | None = None,
        workers: Callable[[], Sequence[WorkerRegistration]] | None = None,
        *,
        fixed_gpus: bool = False,
        extras: ExtrasCheck | None = None,
    ) -> None:
        self._context = context
        self._fixed_gpus, self._extras = fixed_gpus, extras
        self._defaults = defaults or SiteDefaults()
        self._vlm_check = vlm_check
        self._workers = workers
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
        limits = self._context.defaults["limits"]
        return {
            "defaults": defaults,
            "required_without_default": [field for field in USER_INPUTS if _at(completed, field) is None],
            # the largest GPU-hour budget (GPUs x hours) and maximum runtime a plan may be given
            "limits": {
                "max_gpu_hours": limits["max_gpu_hours"],
                "max_wall_clock_s": limits["max_wall_clock_s"],
            },
            "workflows": [
                {
                    "id": name,
                    "title": self._context.workflows.get(name).title,
                    "description": self._context.workflows.get(name).description,
                    "settings_schema": self._context.workflows.get(name).settings_schema(),
                    "plan": self._context.workflows.describe(name)["plan"],
                    **_buildable(self._context.workflows.get(name)),
                }
                for name in self._context.workflows.ids()
            ],
            # a workflow composed from the user's ask: ``workflow: {intent: {...}}`` (``planner.compose``),
            # made of the step types a plan's Data Gear runs (the common ones and the Data Gear's); a step
            # that is not ``built`` fails a plan that uses it (``not_implemented``) before any Job runs
            "workflow_intent": INTENT_SCHEMA,
            "steps": [
                _step_row(name, kind)
                for name, kind in sorted(steps().items())
                if kind.gear in (None, Gear.DATA_GEAR)
            ],
            "data_locations": "Use user-supplied paths or URIs unchanged; never invent a scheme.",
            # the workers registered now, each with its GPUs: a plan's ``gpu_type`` must be one of theirs,
            # and a plan without one runs on the first's (``_with_gpu_type``)
            **({"workers": [_worker_row(worker) for worker in self._workers()]} if self._workers else {}),
        }

    def check(self, partial: Any) -> None:
        """Raise ``invalid_task`` listing every issue that blocks compiling the completed TaskSpec."""
        self._checked(partial)

    def draft(self, partial: Any) -> dict[str, Any]:
        """Complete and check ``partial``, each VLM model its methods choose included
        (``_vlm_issues``); return the TaskSpec, its defaults, summary and digest. The summary's
        ``warnings`` (``_warnings``, left out when there is none) are what the user is told before
        approving and do not block the plan, such as a maximum runtime that may be too short
        (``short_runtime``) or no benchmark (``no_benchmark``)."""
        checked = self._checked(partial, vlms=True)
        task = checked.task
        gears = self._first_gears(task)
        constraints = self.execution_constraints(task, checked.runtime_source, checked.benchmark_source)
        workflow = resolve_workflow(task["workflow"], self._context.workflows)
        remote = self._remote_workers(task)
        warnings = [*_warnings(task, workflow), *_vlm_warnings(task, workflow, self._context, remote)]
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
                "synthetic_data": self._synthetic_data(workflow, gears),
                "loop": self._loop(task),
                "execution_constraints": constraints,
                "execution_disclosure": execution_disclosure(constraints),
                **({"gpu": self._gpu_summary(task)} if self._workers else {}),
                **({"warnings": warnings} if warnings else {}),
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
            "execution_constraints": self.execution_constraints(
                task, checked.runtime_source, checked.benchmark_source
            ),
        }
        if header.trace is not None:
            spec["trace"] = dict(header.trace)
        if header.replan is not None:
            spec["parent_plan_id"] = header.replan.parent_plan_id
            spec["replan_reason"] = header.replan.reason
        require_plan_spec(spec)
        return spec

    def execution_constraints(
        self,
        task: Mapping[str, Any],
        runtime_source: str = FROM_REQUEST,
        benchmark_source: str | None = None,
    ) -> dict[str, Any]:
        """Approval facts from a checked TaskSpec, not evidence of worker admission or delivery
        (``runtime_source``: whose its maximum runtime is, ``FROM_REQUEST`` or ``FROM_DEFAULT``), with the
        GPUs its GPU-hour budget counts (``_gpu_count``) and, with ``benchmark_source``, where its benchmark
        comes from (``benchmark``: ``source``, ``USER_PROVIDED``, ``SITE_DEFAULT`` or ``NO_BENCHMARK``, and
        ``split``: ``none``, KHAI never splits a dataset into one; QAA-192, US-068 AC11)."""
        constraints = _execution_constraints(task, self._loop(task), self._gpu_count(task), runtime_source)
        if benchmark_source is not None:
            constraints["benchmark"] = {"source": benchmark_source, "split": "none"}
        return constraints

    def _checked(self, partial: Any, *, vlms: bool = False) -> _Checked:
        """Complete ``partial``; raise ``invalid_task`` listing every issue that blocks compiling it, so
        one refusal names everything the user must give or change. A request that does not validate
        stops at its own issues (the later checks read the validated request), each invalid field
        listed; a valid one gets its loop issues (``_loop_issues``), its datasets'
        (``feasibility.dataset_issues``: a folder that is not there is reported whatever else is wrong),
        its teacher issues, its GPU type's (``_with_gpu_type``) and, with ``vlms``, its VLM models'
        (``_vlm_issues``) together. A
        deployment target without the device or runtime no default gave is one of those issues, not a
        stop. The refusal's ``required_without_default`` lists the ``USER_INPUTS`` the completed task
        still lacks (its deployment's only when its workflow needs one). A GPU type refusal with no
        other issue keeps its own code (``gpu_type_unavailable``, ``gpu_devices_unavailable``,
        ``no_gpu_worker``). The maximum runtime is the request's (``runtime_source``) when ``partial``
        gives one."""
        given = (partial.get("budget") if isinstance(partial, Mapping) else None) or {}
        runtime_given = isinstance(given, Mapping) and given.get("wall_clock_s") is not None
        runtime_source = FROM_REQUEST if runtime_given else FROM_DEFAULT
        asked = partial if isinstance(partial, Mapping) else {}
        own_data = asked.get("data") if isinstance(asked.get("data"), Mapping) else {}
        benchmark_given = own_data.get("benchmark") is not None or bool(asked.get(DATA_ROOT_FIELD))
        site = self._defaults.complete(partial, self._context)
        if not isinstance(site.task, Mapping):
            _invalid(["<root>: the TaskSpec is a JSON object (a CV request)"], site.applied)
        required = self._required_without_default(site.task)
        request, deployment, issues = _without_incomplete_deployment(site.task)
        try:
            completion = self._completion.complete(request)
        except KhaiError as error:
            if error.code != ErrorCode.INVALID_ARGUMENTS:
                raise
            _invalid(issues + render(error.info.details["issues"]), site.applied, required)
        task, applied = completion.request, site.applied + completion.applied
        if deployment is not None:
            task["deployment"] = deployment  # its missing fields are issues already
        workflow = resolve_workflow(task["workflow"], self._context.workflows)
        issues += _loop_issues(task, workflow, self._context.defaults["limits"])
        data_issues = render(dataset_issues(self._context, task.get("data") or {}, workflow))
        teacher_issues = self._teachers.task_issues(task)
        issues += data_issues + [issue for issue in teacher_issues if issue not in data_issues]
        if not teacher_issues:
            applied += self._teachers.with_default_preset(task)
        refused_gpu = None
        try:
            applied += self._with_gpu_type(task)
        except KhaiError as error:
            refused_gpu = error
        if not teacher_issues and refused_gpu is None:
            filled, extra_issues = self._with_extras(task, workflow)
            applied, issues = applied + filled, issues + extra_issues
        if vlms:
            issues += self._vlm_issues(task)
        if refused_gpu is not None and not issues:
            raise refused_gpu
        issues += self._instance_size(issues)
        if issues:
            if refused_gpu is not None:
                issues.append(f"{_gpu_path(refused_gpu)}: {refused_gpu.message}")
            _invalid(issues, applied, required, refused_gpu)
        if not (task.get("data") or {}).get("benchmark"):
            benchmark_source = NO_BENCHMARK
        else:
            benchmark_source = USER_PROVIDED if benchmark_given else SITE_DEFAULT
        return _Checked(task, applied, runtime_source, benchmark_source)

    def _with_extras(self, task: dict[str, Any], workflow: Workflow) -> tuple[list[str], list[str]]:
        """Complete and check the gears that the plan may run after its Data Gear, and the steps of the
        site's own skills: a line for each value filled in, and every issue."""
        if self._extras is not None:
            host = self._context.host(self._teachers.first(task))
            return self._extras(task, workflow, host, self._gpu_count(task)["count"])
        site = 'a site that runs its plans as workflows ("plans": "workflows" in its site.json)'
        can = {
            "gears": "other gears than the Data Gear",
            "extra_steps": "steps of its own skills",
        }
        return [], [f"{name}: only {site} can run {what}" for name, what in can.items() if name in task]

    def _required_without_default(self, task: Mapping[str, Any]) -> list[str]:
        """The ``USER_INPUTS`` that ``task`` (filled from the defaults) still lacks; its deployment's
        only when its workflow needs a deployment target (``Workflow.profile``) or it gives one."""
        try:
            workflow = resolve_workflow(task.get("workflow"), self._context.workflows)
        except KhaiError:
            workflow = None
        wants_deployment = (
            workflow is None or "deployment" in workflow.profile().requires or "deployment" in task
        )
        return [
            field
            for field in USER_INPUTS
            if _at(task, field) is None and (wants_deployment or not field.startswith("deployment."))
        ]

    def _with_gpu_type(self, task: dict[str, Any]) -> list[str]:
        """Check the task's GPU type against the workers registered now (``workers``), or give it one:
        the GPU of the first worker registered (in registration order) that lists one, which the returned
        ``defaults_applied`` line names. ``gpu_type_unavailable`` for a type no registered worker has
        (``gpu_matches``), its details listing each GPU type they have and where (``available``);
        ``no_gpu_worker`` when no registered worker lists a GPU. A task that names its GPUs
        (``gpu_devices``, host indexes) needs a registered worker with a GPU of the type at each;
        without a type it gets the type of its first GPU there (``_with_devices_type``);
        ``gpu_devices_unavailable`` otherwise. Nothing without ``workers``."""
        if self._workers is None:
            return []
        workers = tuple(self._workers())
        listing = [worker for worker in workers if worker.gpus]
        if not listing:
            unlisted = {worker.worker_id: worker.gpu_error for worker in workers}
            raise ConflictError(
                "no_gpu_worker",
                "No worker registered with the gateway lists a GPU, so the plan's GPU type cannot be"
                + (" checked" if task.get("gpu_type") else " chosen")
                + (f" (registered without one: {', '.join(sorted(unlisted))})" if unlisted else "")
                + ". Start a worker with a GPU, then ask again",
                {"gpu_type": task.get("gpu_type"), "workers": unlisted},
            )
        wanted, devices, count = task.get("gpu_type"), task.get("gpu_devices"), task.get("gpu_count")
        if wanted is None and devices:
            return self._with_devices_type(task, listing, devices)
        if wanted is None and count:
            return self._with_count_type(task, listing, count)
        if wanted is None:
            first = listing[0]
            task["gpu_type"] = gpu_types(first)[0]
            return [
                f"gpu_type: {task['gpu_type']} (worker {first.worker_id}'s: the first worker registered"
                " with the gateway that lists its GPUs)"
            ]
        if not any(has_gpu_type(worker, wanted) for worker in listing):
            available = _available_gpus(listing)
            raise ValidationError(
                "gpu_type_unavailable",
                f"No worker registered with the gateway has {wanted} GPUs; the GPUs registered now: "
                + "; ".join(f"{item['gpu_type']} ({', '.join(item['workers'])})" for item in available),
                {"gpu_type": wanted, "available": available},
            )
        if devices and not any(has_gpu_devices(worker, devices, wanted) for worker in listing):
            _devices_unavailable(devices, wanted, listing)
        if count and not any(has_gpu_count(worker, count, wanted) for worker in listing):
            _count_unavailable(count, wanted, listing)
        return []

    def _with_count_type(
        self, task: dict[str, Any], listing: Sequence[WorkerRegistration], count: int
    ) -> list[str]:
        """Give a task that asks for ``gpu_count`` GPUs but names no GPU type the type of the first GPU
        type, in index order, of which the first registered worker with at least that many has them;
        ``gpu_count_unavailable`` when no registered worker has that many GPUs of one type."""
        for worker in listing:
            for name in gpu_types(worker):
                if len(gpu_indexes(worker, name)) >= count:
                    task["gpu_type"] = name
                    return [
                        f"gpu_type: {name} (worker {worker.worker_id}'s: the first worker registered"
                        f" with {count} GPUs of one type)"
                    ]
        _count_unavailable(count, None, listing)
        return []

    def _instance_size(self, issues: Sequence[str]) -> list[str]:
        """With an issue that the plan needs more than one instance (``train/num_nodes``), the most GPUs
        one instance has: the registered worker with the most GPUs; nothing without ``workers``."""
        if self._workers is None or not any("/train/num_nodes:" in issue for issue in issues):
            return []
        listing = [worker for worker in self._workers() if worker.gpus]
        if not listing:
            return []
        largest = max(listing, key=lambda worker: len(worker.gpus))
        return [
            f"gpu_count: a plan runs on one instance with at most {len(largest.gpus)} GPUs per instance"
            f" (worker {largest.worker_id}: {_gpu_names(largest)}); ask for up to {len(largest.gpus)}"
            " GPUs on one instance instead"
        ]

    def _gpu_count(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The GPUs the plan's gear containers get, which its GPU-hour budget counts: ``count`` and
        ``basis``: the request's ``gpu_count`` (``gpu_count``), as many as its ``gpu_devices``
        (``gpu_devices``), else every GPU of the worker it runs on (``every_gpu_of_worker``: the GPUs of
        the first registered worker with its GPU type now, None without ``workers``; a gear session
        counts those of the worker it starts on). With ``fixed_gpus`` it is the number of GPUs of the plan's
        type that this first worker has (``gpus_of_first_worker``), whatever worker a step runs on."""
        if task.get("gpu_count"):
            return {"count": task["gpu_count"], "basis": "gpu_count"}
        if task.get("gpu_devices"):
            return {"count": len(task["gpu_devices"]), "basis": "gpu_devices"}
        wanted = task.get("gpu_type")
        first = next(
            (
                worker
                for worker in (self._workers() if self._workers else ())
                if worker.gpus and (not wanted or has_gpu_type(worker, wanted))
            ),
            None,
        )
        if first is not None and self._fixed_gpus:
            count, basis = len(gpu_indexes(first, wanted)), "gpus_of_first_worker"
        else:
            count, basis = len(first.gpus) if first is not None else None, "every_gpu_of_worker"
        return {
            "count": count,
            "basis": basis,
            **({"worker": first.worker_id} if first is not None else {}),
        }

    def _with_devices_type(
        self, task: dict[str, Any], listing: Sequence[WorkerRegistration], devices: Sequence[int]
    ) -> list[str]:
        """Give a task that names its GPUs (``gpu_devices``) but no GPU type the type of its first GPU on
        the first registered worker with a GPU at each of its indexes, all of that type;
        ``gpu_devices_unavailable`` when no registered worker has them."""
        for worker in listing:
            named = {gpu.index: gpu.name for gpu in worker.gpus}
            if devices[0] in named and has_gpu_devices(worker, devices, named[devices[0]]):
                task["gpu_type"] = named[devices[0]]
                return [
                    f"gpu_type: {task['gpu_type']} (the type of GPUs {_indexes(devices)} on worker"
                    f" {worker.worker_id}, the first worker registered with them)"
                ]
        _devices_unavailable(devices, None, listing)
        return []

    def _remote_workers(self, task: Mapping[str, Any]) -> list[str] | None:
        """The registered workers the plan may run on (``_gpu_summary``'s, or every one without a GPU
        type) that are not on the gateway's machine (``same_machine``), by id; None when the workers
        are not known (no ``workers``, or none registered): a loopback VLM URL then gets the warning."""
        if self._workers is None:
            return None
        candidates = [worker for worker in self._workers() if not task.get("gpu_type") or _fits(worker, task)]
        if not candidates:
            return None
        here = machine_identity()
        return [worker.worker_id for worker in candidates if not same_machine(worker, here)]

    def _gpu_summary(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The draft's GPU: its type and the registered workers with a GPU of it (each gear session of the
        plan runs on the first of them registered when it starts); with ``gpu_devices``, the GPU indexes
        the plan's containers get (``devices``), with ``gpu_count`` how many, and only the workers that
        have them; the GPUs the GPU-hour budget counts (``count``, ``count_basis``: ``_gpu_count``)."""
        wanted, devices = task.get("gpu_type"), task.get("gpu_devices")
        workers = [worker.worker_id for worker in self._workers() if wanted and _fits(worker, task)]
        counted = self._gpu_count(task)
        return {
            "type": wanted,
            "workers": workers,
            **({"devices": list(devices)} if devices else {}),
            "count": counted["count"],
            "count_basis": counted["basis"],
        }

    def _vlm_issues(self, task: Mapping[str, Any]) -> list[str]:
        """An issue naming each VLM model the task's methods choose (``CvContext.vlm``: the
        ``request``'s, not the gateway's own) that fails ``vlm_check`` at the endpoint it asks, with
        the check's reason."""
        if self._vlm_check is None:
            return []
        issues = []
        for module, method in (task.get("methods") or {}).items():
            vlm = self._context.vlm(module, method)
            if vlm is None or vlm["source"] != "request":
                continue
            try:
                self._vlm_check(vlm["model"], vlm["base_url"])
            except KhaiError as error:
                issues.append(f"methods/{module}/params/model: {error.message}")
        return issues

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

    def _synthetic_data(self, workflow: Workflow, gears: Mapping[str, Any]) -> dict[str, Any]:
        """Whether the plan's DEFT rounds may generate synthetic data besides mining (``used``), for the
        proposal. When they may: the first teacher's synthetic ``method`` and whose choice it is (``source``:
        the ``request`` or the ``model``'s own), its ``algorithm``, the ``text_to_image_model`` and the
        ``verifier`` a round that generates calls (``/model sdg``: each one's ``model`` and ``base_url``,
        never a key; the verifier is a ``chat VLM`` when it has a model, else a ``PAS verify service``), the
        ``follow_up_vlm`` (the DEFT VLM, for dress and cropped jacket; None without one: those are not made),
        how much a round makes (``per_round``) and ``when`` a round generates. When they may not, the
        ``reason``: a workflow without rounds, no synthetic method that can generate, or no ``/model sdg``.
        """
        module, model = Module.SYNTHETIC.value, gears["model"]["model_id"]
        requested = (gears.get("methods") or {}).get(module)
        own = self._context.host(model).binding.spec.manifest.get("methods") or {}
        name = requested["name"] if requested is not None else own.get(module)
        if "propose" not in workflow.profile().actions:
            reason = f"the workflow {workflow.title} has no DEFT rounds"
            return {"used": False, "method": name, "reason": reason}
        if name is None:
            reason = f"neither the request nor the model {model} names a synthetic method"
        elif name != Method.ZIMAGE_T2I_V2:
            reason = f"its synthetic method {name} cannot generate for a DEFT round (only zimage_t2i_v2 can)"
        elif not self._context.sdg_endpoint:
            reason = "no text-to-image model and verifier are set (/model → sdg sets them)"
        else:
            reason = None
        if reason is not None:
            return {"used": False, "method": name, "reason": f"{reason}, so every round mines the data pool"}
        chosen = with_methods(self._context.defaults, {module: requested or {"name": name}})
        params = chosen["methods"][module][name]
        generator, verifier = self._context.sdg_endpoint["generator"], self._context.sdg_endpoint["verifier"]
        vlm = self._context.vlm_endpoint
        if params.get("candidates"):
            limit = f"at most {params['candidates']} candidate images (a pilot run)"
        else:
            limit = f"until {params['milestone']} images are accepted"
        per_round = f"{limit}, aiming at {params['count']} images for each failure group it generates for"
        kind = "chat VLM" if verifier.get("model") else "PAS verify service"
        return {
            "used": True,
            "method": name,
            "source": "request" if requested is not None else "model",
            "algorithm": list(PAS_SDG_STEPS),
            "text_to_image_model": _service(generator),
            "verifier": {**_service(verifier), "kind": kind},
            "follow_up_vlm": _service(vlm) if vlm else None,
            "per_round": per_round,
            "when": GENERATION_RULE,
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


def _step_row(name: str, kind: Any) -> dict[str, Any]:
    """A catalog step type with whether a plan can run it (``built``) and, when it cannot, what it still
    needs (``not_built``): a plan whose workflow uses an unbuilt step fails before any Job runs."""
    reason = not_built_reason(step_builder(name))
    return {**kind.describe(name), "built": reason is None, **({"not_built": reason} if reason else {})}


def _buildable(workflow: Workflow) -> dict[str, Any]:
    """Whether every step of ``workflow`` is built (``built``) and, when not, its ``not_built_steps``."""
    missing = sorted(
        {step["step"] for step in workflow.steps() if not_built_reason(step_builder(step["step"]))}
    )
    return {"built": not missing, **({"not_built_steps": missing} if missing else {})}


def _worker_row(worker: WorkerRegistration) -> dict[str, Any]:
    """A registered worker as the catalog lists it: its id and GPUs (or why it lists none)."""
    return {
        "worker_id": worker.worker_id,
        "gpus": [_gpu_row(gpu) for gpu in sorted(worker.gpus, key=lambda gpu: gpu.index)],
        **({"gpu_error": worker.gpu_error} if worker.gpu_error else {}),
    }


def _gpu_row(gpu: Any) -> dict[str, Any]:
    """A GPU as the catalog and the refusals show it: its index, name and memory (GiB; ``shared_memory``:
    the system's, which the CPU shares)."""
    memory = None if gpu.memory_mib is None else round(gpu.memory_mib / 1024, 1)
    return {"index": gpu.index, "name": gpu.name, "memory_gib": memory, "shared_memory": gpu.shared_memory}


def _available_gpus(workers: Sequence[WorkerRegistration]) -> list[dict[str, Any]]:
    """Each GPU type the workers have, in the order they registered: its name, memory, and each worker
    with it and how many of those GPUs it has (``workers``, ``gpu_count``)."""
    found: dict[str, dict[str, Any]] = {}
    for worker in workers:
        for gpu in sorted(worker.gpus, key=lambda gpu: gpu.index):
            row = _gpu_row(gpu)
            item = found.setdefault(
                gpu.name,
                {
                    "gpu_type": gpu.name,
                    "memory_gib": row["memory_gib"],
                    "shared_memory": gpu.shared_memory,
                    "workers": [],
                    "gpu_count": {},
                },
            )
            if worker.worker_id not in item["workers"]:
                item["workers"].append(worker.worker_id)
            item["gpu_count"][worker.worker_id] = item["gpu_count"].get(worker.worker_id, 0) + 1
    return list(found.values())


def _indexes(devices: Sequence[int]) -> str:
    return ", ".join(str(index) for index in devices)


def _fits(worker: WorkerRegistration, task: Mapping[str, Any]) -> bool:
    """Whether ``worker`` has a GPU of the task's type and, with them, its ``gpu_devices`` of the type
    and at least ``gpu_count`` GPUs of the type."""
    wanted, devices, count = task.get("gpu_type"), task.get("gpu_devices"), task.get("gpu_count")
    return (
        has_gpu_type(worker, wanted)
        and (not devices or has_gpu_devices(worker, devices, wanted))
        and (not count or has_gpu_count(worker, count, wanted))
    )


def _gpu_names(worker: WorkerRegistration) -> str:
    """The worker's GPUs as ``<count> x <name>`` for each name, in index order."""
    return ", ".join(f"{len(gpu_indexes(worker, name))} x {name}" for name in gpu_types(worker))


def _count_unavailable(count: int, gpu_type: str | None, workers: Sequence[WorkerRegistration]) -> None:
    """``gpu_count_unavailable``: no registered worker has ``count`` GPUs (of ``gpu_type`` when given) on
    one instance; its message and details give the most one has (``max_gpus_per_instance``) and each
    worker's GPUs (``available``)."""
    of_type = f" {gpu_type}" if gpu_type else ""
    most = max(
        (
            len(gpu_indexes(worker, gpu_type if gpu_type else name))
            for worker in workers
            for name in gpu_types(worker)
        ),
        default=0,
    )
    available = {worker.worker_id: [_gpu_row(gpu) for gpu in sorted(worker.gpus, key=lambda gpu: gpu.index)]
                 for worker in workers}
    raise ValidationError(
        "gpu_count_unavailable",
        f"No worker registered with the gateway has {count}{of_type} GPUs: a plan runs on one instance,"
        f" which has at most {most}{of_type} GPUs per instance now; the GPUs registered now: "
        + "; ".join(f"{worker.worker_id}: {_gpu_names(worker)}" for worker in workers),
        {"gpu_count": count, "gpu_type": gpu_type, "max_gpus_per_instance": most, "available": available},
    )


def _devices_unavailable(
    devices: Sequence[int], gpu_type: str | None, workers: Sequence[WorkerRegistration]
) -> None:
    """``gpu_devices_unavailable``: no registered worker has a GPU at each of ``devices`` (each of
    ``gpu_type`` when given); its details list each worker's GPUs by index (``available``)."""
    of_type = f" {gpu_type}" if gpu_type else ""
    available = {worker.worker_id: [_gpu_row(gpu) for gpu in sorted(worker.gpus, key=lambda gpu: gpu.index)]
                 for worker in workers}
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


def _invalid(
    issues: list[str],
    applied: list[str],
    required: Sequence[str] = (),
    refused_gpu: KhaiError | None = None,
) -> None:
    """``invalid_task`` with every issue, the defaults applied, the ``USER_INPUTS`` no default gave
    (``required_without_default``, when any) and the GPU type refusal among the issues (``gpu``: its
    ``code`` and details, such as the GPU types registered now), when there is one."""
    details: dict[str, Any] = {"issues": issues, "defaults_applied": applied}
    if required:
        details["required_without_default"] = list(required)
    if refused_gpu is not None:
        details["gpu"] = {"code": refused_gpu.code, **refused_gpu.detail}
    raise ValidationError("invalid_task", "The task cannot be planned", details)


def _gpu_path(error: KhaiError) -> str:
    """The TaskSpec field a GPU type refusal is about."""
    return "gpu_devices" if error.code == "gpu_devices_unavailable" else "gpu_type"


def _without_incomplete_deployment(
    task: Mapping[str, Any],
) -> tuple[Mapping[str, Any], dict[str, Any] | None, list[str]]:
    """``task`` without its deployment target when that lacks a field of ``USER_INPUTS`` (the defaults
    already filled what they could), that target, and an issue for each missing field and each other
    invalid field of the target: the user must give them, so the refusal names them with the task's
    other issues instead of stopping at the schema. ``task``, ``None`` and no issue when its deployment
    target is complete or absent."""
    deployment = task.get("deployment")
    if not isinstance(deployment, Mapping):
        return task, None, []
    missing = [
        field.removeprefix("deployment.")
        for field in USER_INPUTS
        if field.startswith("deployment.") and deployment.get(field.removeprefix("deployment.")) is None
    ]
    if not missing:
        return task, None, []
    issues = [
        f"deployment.{name}: the deployment target needs a {name}, and no default is configured"
        for name in missing
    ]
    issues += [
        f"deployment: {problem}"
        for problem in Deployment.problems(deployment, "deployment")
        if not any(problem.startswith(f"Invalid deployment: {name}: ") for name in missing)
    ]
    rest = {key: value for key, value in task.items() if key != "deployment"}
    return rest, dict(deployment), issues


def _loop_issues(task: Mapping[str, Any], workflow: Workflow, limits: Mapping[str, Any]) -> list[str]:
    """What the plan needs beyond a valid request: a GPU budget of at most the site's
    ``limits.max_gpu_hours``, a maximum runtime of more than ``MIN_RUNTIME_S`` and at most
    ``limits.max_wall_clock_s`` when it has one, its own dataset location for every role (equal or nested
    locations overlap) and what its workflow's profile requires (``Workflow.profile``): a deployment
    and a KPI target to judge for the DEFT loop, a KPI target for a workflow that keeps the better
    checkpoint.
    """
    issues = []
    requires = workflow.profile().requires
    gpu_hours = (task.get("budget") or {}).get("gpu_hours")
    if not gpu_hours:
        issues.append("budget/gpu_hours: the plan needs a GPU-hour budget")
    elif gpu_hours > limits["max_gpu_hours"]:
        issues.append(
            f"budget/gpu_hours: the plan's GPU-hour budget (GPUs x hours) must be at most "
            f"{limits['max_gpu_hours']:g} GPU-hours (this site's maximum); it is {gpu_hours:g}"
        )
    wall_clock_s = (task.get("budget") or {}).get("wall_clock_s")
    if wall_clock_s is not None and wall_clock_s <= MIN_RUNTIME_S:
        issues.append(
            f"budget/wall_clock_s: the plan's maximum runtime must be more than "
            f"{duration_text(MIN_RUNTIME_S)}; it is {duration_text(wall_clock_s)}"
        )
    elif wall_clock_s is not None and wall_clock_s > limits["max_wall_clock_s"]:
        issues.append(
            f"budget/wall_clock_s: the plan's maximum runtime must be at most "
            f"{duration_text(limits['max_wall_clock_s'])} (this site's maximum); it is "
            f"{duration_text(wall_clock_s)}"
        )
    if "deployment" in requires and not task.get("deployment"):
        issues.append("deployment: the plan needs a deployment target (device and runtime)")
    objectives = (task.get("kpi") or {}).get("objectives", [])
    if "kpi_target" in requires and not any(o.get("target") is not None for o in objectives):
        issues.append("kpi/objectives: at least one objective needs a target")
    locations = {
        role: _data_path(dataset["uri"])
        for role, dataset in task["data"].items()
        if isinstance(dataset.get("uri"), str)
    }
    roles = list(locations)
    for index, left in enumerate(roles):
        for right in roles[index + 1 :]:
            first, second = locations[left], locations[right]
            if first == second:
                issues.append(
                    f"data: {left} and {right} overlap: both use {first}; "
                    "give each role its own dataset"
                )
            elif PurePosixPath(first).is_relative_to(second):
                issues.append(
                    f"data: {left} and {right} overlap: {first} is inside {second}; "
                    "give each role its own dataset"
                )
            elif PurePosixPath(second).is_relative_to(first):
                issues.append(
                    f"data: {left} and {right} overlap: {second} is inside {first}; "
                    "give each role its own dataset"
                )
    return issues


_NO_BENCHMARK_WARNING = {
    "code": "no_benchmark",
    "message": (
        "No benchmark (held-out test set) given: the plan is judged on the proxy (validation) set "
        "only, and no samples are kept apart as a test set. Give a benchmark location to add one, "
        "or approve to run without it."
    ),
}


def _benchmark_warnings(task: Mapping[str, Any], workflow: Workflow) -> list[dict[str, Any]]:
    """What the proposal must state before approval: ``no_benchmark`` when a step of the workflow
    reads the benchmark (a held-out role, which ``optional_roles`` leaves optional) and the task gives
    none, or ``benchmark_if_present`` when it is given conditionally."""
    if "benchmark" not in workflow.dataset_roles:
        return []
    benchmark = task["data"].get("benchmark")
    if benchmark is None:
        return [dict(_NO_BENCHMARK_WARNING)]
    if isinstance(benchmark, Mapping) and benchmark.get("if_present"):
        return [
            {
                "code": "benchmark_if_present",
                "message": (
                    f"The benchmark is taken from {benchmark['uri']} if that folder exists when the "
                    "plan starts; without it the plan is judged on the proxy (validation) set only "
                    "and no samples are kept apart as a test set."
                ),
            }
        ]
    return []


def _data_path(uri: str) -> str:
    """A dataset location for the overlap check: a ``file://`` prefix stripped, the path normalized."""
    path = uri.removeprefix("file://")
    scheme, separator, rest = path.partition("://")
    return (
        f"{scheme}{separator}{posixpath.normpath(rest)}" if separator else posixpath.normpath(path)
    )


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
    facts = dataset_folder_facts(task["data"])
    if facts:  # what each dataset folder the gateway reads holds: its source, sample count and size
        summary["dataset_facts"] = facts
    if (task.get("model") or {}).get("checkpoint"):  # the request's own file, not the model's catalog one
        start = gears["model"]["checkpoint"]
        summary["start_checkpoint"] = {"uri": start["uri"], "sha256": start["sha256"]}
    if "deployment" in task:
        deployment = task["deployment"]
        summary["deployment"] = (
            f"{deployment['device']} ({deployment['runtime']}, "
            f"{deployment.get('precision', 'runtime default')})"
        )
    return summary


def _service(endpoint: Mapping[str, Any]) -> dict[str, Any]:
    """A service as the proposal shows it: its ``model`` and ``base_url``, never its key."""
    return {key: endpoint[key] for key in ("model", "base_url") if endpoint.get(key)}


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
    parts = [f"{budget['gpu_hours']} GPU hours (GPUs x hours)"]
    if budget.get("wall_clock_s"):
        parts.append(f"a maximum runtime of {duration_text(budget['wall_clock_s'])}")
    return ", ".join(parts)


def _warnings(task: Mapping[str, Any], workflow: Workflow) -> list[dict[str, Any]]:
    """What the user is told before approving that does not block the plan (each a ``code`` and
    ``message``, some with ``details``): the runtime's (``_runtime_warnings``), then the benchmark's
    (``_benchmark_warnings``)."""
    return [*_runtime_warnings(task), *_benchmark_warnings(task, workflow)]


def _vlm_warnings(
    task: Mapping[str, Any], workflow: Workflow, context: CvContext, remote: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """``vlm_endpoint_loopback`` when the workflow runs the gap analysis (its ``analyzer`` steps) with
    Astra's VLM checks, their endpoint (the gateway's DEFT VLM, else the method's) names the gateway's
    machine (``localhost``, a loopback address), and the plan may run on a worker on another machine
    (``remote``: those workers' ids; None when not known): the gap analysis runs in a gear container,
    which reaches its own worker's machine, so the Data Gear's VLM check (``GearSite.check_vlm``) would
    fail there before the gear starts. None when every worker the plan may run on is on the gateway's
    machine: its Jobs get the URL as their containers reach it (``GearSite._reachable``)."""
    if ComponentKind.ANALYZER.value not in workflow.component_kinds:
        return []
    gap = with_methods(context.defaults, task.get("methods") or {})["methods"][Module.GAP_ANALYSIS.value]
    if gap["default"] != Method.ASTRA_ATTRIBUTE or gap[Method.ASTRA_ATTRIBUTE.value].get("verify") is False:
        return []
    base_url = str((context.vlm_endpoint or gap[Method.ASTRA_ATTRIBUTE.value]).get("base_url") or "")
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


def _runtime_warnings(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A maximum runtime of at most ``SHORT_RUNTIME_S`` may be too short to run the plan
    (``SHORT_RUNTIME``), with at least ``SUGGESTED_RUNTIME_S`` suggested."""
    wall_clock_s = task["budget"].get("wall_clock_s")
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
    task: Mapping[str, Any],
    loop: Mapping[str, Any],
    gpus: Mapping[str, Any],
    runtime_source: str = FROM_REQUEST,
) -> dict[str, Any]:
    """Approval facts derived from the checked task; targets are not promised outcomes. The GPU-hour
    budget counts active Job time times the GPUs the plan's containers get (``gpus``: their ``count``,
    None when not known yet, and its ``basis``). The maximum runtime (``runtime``, when the task has
    one) is counted from the plan's start and stops the plan once used up; ``source`` says whose it is
    (``runtime_source``)."""
    wall_clock_s = task["budget"].get("wall_clock_s")
    return {
        "budget": {
            "limit_hours": task["budget"]["gpu_hours"],
            "accounting": "active_job_elapsed_time_x_gpu_count",
            "multiplied_by_gpu_count": True,
            "gpu_count": gpus["count"],
            "gpu_count_basis": gpus["basis"],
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
