# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Site task defaults: fill a partial TaskSpec (a partial CV request) so one intent can start a plan
without questions.

The defaults come from a JSON file named in the khai.op config; each section is a partial CV request
(``khai.core.cv.schema.Requirements``)::

    {"request": {"workflow": "<workflow id>",
                 "<workflow id>": {"iterations": 2},
                 "methods": {"mining": {"name": "knn_embedding",
                                        "params": {"top_k": 5, "max_samples": 200,
                                                   "similarity_threshold": 0.5}}},
                 "budget": {"gpu_hours": 10},
                 "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "fp16"}},
     "profiles": {"<task profile>": {"kpi": {"objectives": [{"metric": "...", "target": 0.7}],
                                             "guards": [{"task": "system", "metric": "latency_ms",
                                                         "max": 33}]}}}}

``teacher`` (optional) holds what each model's attempt gets: ``wall_clock_s``, the time its first
stage's loop may run (after it the loop starts no new iteration, the running one finishes, and the
plan supervisor may propose the next model); a proposal may give a model its own.

``gears`` (optional) holds, by gear name, the settings a later stage of that gear runs with (its
workflow's settings: a search space, search rounds, candidates per round, ...) in every plan; a
``next-stage`` decision may change them, and the deployment comes from the TaskSpec.

Completion only adds what the partial TaskSpec leaves out, the task profile's section first, then
``request``, then the CV defaults' ``planner.budget`` (a plan's GPU hours, 200 when nothing else
gives them); a value the user gave is never
replaced (a mapping is filled key by key, except the ``data``, ``model``, ``task`` and ``workflow``
blocks, which are filled only when left out; any other value is kept whole). Each filled value is
reported, so the agent can tell the user what it assumed. A partial TaskSpec may also give
``data_root``, which expands into one dataset per role the task's workflow reads at
``<data_root>/<role>``, may leave ``task`` out when ``model.id`` names a site binding, and may give
its workflow as an intent (``workflow: {intent: {...}}``): the config ``planner.compose`` composes
from it replaces it before anything else reads it.
"""

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.schema.workflow import is_single_step
from khai.core.cv.workflows.definitions import workflow_names
from khai.core.errors import KhaiError, ValidationError
from khai.harness.cv import request_checks
from khai.harness.cv.context import CvContext
from khai.harness.cv.gears import offered_gears
from khai.harness.cv.planner.compose import INTENT_FIELD, INTENT_SCHEMA, compose, is_intent
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.schema import read_json, require_schema

DATA_ROOT_FIELD = "data_root"
# Request blocks a default fills only when the TaskSpec leaves them out, never key by key.
WHOLE_BLOCKS = ("data", "model", "task", "workflow")
PARTIAL_REQUEST_SCHEMA = {"type": "object"}  # checked as a request once completed

DEFAULTS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "request": PARTIAL_REQUEST_SCHEMA,
        "profiles": {"type": "object", "additionalProperties": PARTIAL_REQUEST_SCHEMA},
        # by gear name: the settings a later stage of that gear runs with
        "gears": {"type": "object", "additionalProperties": {"type": "object"}},
        "teacher": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"wall_clock_s": {"type": "number", "exclusiveMinimum": 0}},
        },
    },
}


@dataclass(frozen=True)
class Completion:
    """The completed task and one ``"<path> = <value> (<why>)"`` line per value that was filled in."""

    task: Any
    applied: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SiteDefaults:
    """Configured task defaults, followed by the context's declared Data Gear workflow."""

    values: Mapping[str, Any] = field(default_factory=dict)

    @property
    def gears(self) -> dict[str, dict[str, Any]]:
        """The settings a later stage of each gear runs with, by gear name."""
        return {name: dict(settings) for name, settings in self.values.get("gears", {}).items()}

    @property
    def teacher_wall_clock_s(self) -> float | None:
        """Each model's first-stage loop time in seconds (``None``: only the plan's budget)."""
        return self.values.get("teacher", {}).get("wall_clock_s")

    @classmethod
    def load(cls, path: Path) -> "SiteDefaults":
        raw = read_json(path, "task defaults")
        require_schema(DEFAULTS_SCHEMA, raw, "invalid_config", "The task defaults are invalid")
        return cls(raw)

    def complete(self, partial: Any, context: CvContext) -> Completion:
        """Fill what ``partial`` leaves out; a ``partial`` that is not an object is returned as is."""
        if not isinstance(partial, Mapping):
            return Completion(partial)
        task = copy.deepcopy(dict(partial))
        applied: list[str] = []
        root = task.pop(DATA_ROOT_FIELD, None)
        _compose_workflow(task, applied)
        _infer_task(task, context, applied)
        _infer_metrics(task, context, applied)
        profile = self.values.get("profiles", {}).get(_primary_task(task), {})
        request = self.values.get("request", {})
        # Resolve the selected workflow before filtering its settings; retain the same
        # explicit > profile > site > context precedence for both identity and settings.
        declared = next(
            (
                gear.get("workflow")
                for gear in offered_gears(context).values()
                if "task" in (gear.get("addresses") or ())
            ),
            None,
        )
        for source, why in (
            (profile, f"default for {_primary_task(task)}"),
            (request, "default"),
            ({"workflow": declared} if declared else {}, "the data gear's declared workflow"),
        ):
            if "workflow" in source:
                _fill(task, {"workflow": source["workflow"]}, why, applied)
        _expand_data_root(task, root, context, applied)
        _fill(task, profile, f"default for {_primary_task(task)}", applied)
        _fill(task, request, "default", applied)
        planner = context.defaults.get("planner") if isinstance(context.defaults, Mapping) else None
        if isinstance(planner, Mapping) and isinstance(planner.get("budget"), Mapping):
            _fill(task, {"budget": dict(planner["budget"])}, "planner.budget", applied)
        _fill(task, {"schema_version": 1}, "request schema", applied)
        _measured_kpi(task, context, applied)
        return Completion(task, applied)

    def defaults_table(self, task: Mapping[str, Any], context: CvContext) -> dict[str, Any]:
        """The configured default value of each field of the completed ``task``, flattened to
        field paths: this site's profile and request defaults (the other workflows' settings
        excluded, as ``complete`` fills them) plus the planner's ``budget.gpu_hours`` and the
        loop's rounds (``planner.defaults``, or the planner's own constants). A field whose value
        equals its entry is a default the requester restated, not an inference."""
        values: dict[str, Any] = {}
        for source in (
            self.values.get("profiles", {}).get(_primary_task(task), {}),
            self.values.get("request", {}),
        ):
            if isinstance(source, Mapping):
                values.update(_flatten(_other_workflows(task, source)))
        planner = context.defaults.get("planner", {}) if isinstance(context.defaults, Mapping) else {}
        defaults = planner.get("defaults", {}) if isinstance(planner, Mapping) else {}
        hours = request_checks.planner_gpu_hours(context)
        if hours is not None:
            values["budget.gpu_hours"] = hours
        rounds = defaults.get("rounds", request_checks.PLANNER_DEFAULT_ROUNDS)
        if isinstance(rounds, int) and not isinstance(rounds, bool) and rounds > 0:
            key = workflow_id(task)
            for name in ("iterations", "rounds"):
                values[f"{key}.{name}"] = rounds
        return values


def _flatten(value: Any, path: str = "") -> dict[str, Any]:
    """``{dotted path: leaf}`` of every leaf in ``value`` (a list leaf stays whole)."""
    if isinstance(value, Mapping):
        found: dict[str, Any] = {}
        for key, item in value.items():
            found.update(_flatten(item, f"{path}.{key}" if path else str(key)))
        return found
    return {path: value} if path else {}


def _other_workflows(task: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    """``defaults`` without the settings blocks of workflows other than the task's own."""
    names = workflow_names()
    workflow = task.get("workflow", defaults.get("workflow"))
    chosen = names.get(workflow) if isinstance(workflow, str) else None
    return {key: value for key, value in defaults.items() if key not in names or names[key] == chosen}


def _compose_workflow(task: dict[str, Any], applied: list[str]) -> None:
    """The workflow config composed from the request's intent (``planner.compose``), when it gives one.
    ``invalid_intent`` for a workflow object that is neither an intent alone nor a config with its text
    ``id`` (``_misshapen_workflow``), naming the shape it meant."""
    issue = _misshapen_workflow(task.get("workflow"))
    if issue:
        raise ValidationError("invalid_intent", "The workflow cannot be read", {"issues": [issue]})
    if not is_intent(task.get("workflow")):
        return
    config = compose(task["workflow"][INTENT_FIELD], inputs=task.get("inputs") or {})
    task["workflow"] = config
    _note(
        applied,
        "workflow",
        {"id": config["id"], "description": config["description"]},
        "composed from the intent",
    )


def _misshapen_workflow(workflow: Any) -> str | None:
    """What is wrong with a ``workflow`` object an agent wrote, or None: it is ``{"intent": {...}}``
    alone, or a workflow config with its text ``id``; a text workflow (a predefined id) is not checked
    here. The issue names the shape it meant: an intent with other fields beside it, intent fields not
    wrapped in ``intent``, or a settings block put inside the workflow. A single-step request
    (``{"step": ..., "options": ...}``) is a workflow of its own."""
    if not isinstance(workflow, Mapping) or is_intent(workflow) or is_single_step(workflow):
        return None
    if isinstance(workflow.get("id"), str) and workflow["id"].strip():
        return None
    keys = sorted(map(str, workflow))
    if INTENT_FIELD in workflow:
        others = ", ".join(key for key in keys if key != INTENT_FIELD)
        return (
            f"workflow: an intent is {{\"intent\": {{...}}}} alone; move {others} out of the workflow"
            " (settings such as iterations or epochs go in the intent's own fields, or, for a predefined"
            " workflow, in a top-level block named after it)"
        )
    intent_fields = set(INTENT_SCHEMA["properties"])
    if set(workflow) <= intent_fields:
        return f"workflow: wrap the steps in intent: {{\"intent\": {{{', '.join(keys)}: ...}}}}"
    names = workflow_names()
    blocks = [key for key in keys if key in names]
    if blocks:
        return (
            f"workflow: give the predefined workflow's id as text (workflow: {names[blocks[0]]}) and put"
            f" its settings in a top-level block named after it ({names[blocks[0]]}: {{...}}), not inside"
            " the workflow"
        )
    predefined = ", ".join(sorted(set(names.values())))
    return (
        f"workflow: an object with {', '.join(keys) or 'no fields'} is neither an intent"
        f" ({{\"intent\": {{...}}}} alone) nor a workflow config with its text id; give a predefined"
        f" workflow's id as text (one of {predefined}) or one of those shapes"
    )


def _expand_data_root(
    task: dict[str, Any], root: Any, context: CvContext, applied: list[str]
) -> None:
    """``<root>/<role>`` for each dataset role the task's workflow reads that ``data`` leaves out:
    required roles are filled plainly; an optional role is filled ``if_present`` (its folder is used
    when the plan's staging finds it, otherwise the role is left out). A role no step reads is not
    filled, so its folder need not exist. A workflow the site cannot resolve fills nothing; the
    planner reports it."""
    if not isinstance(root, str):
        return
    try:
        workflow = resolve_workflow(task["workflow"], context.workflows)
    except KhaiError:
        return
    data = task.setdefault("data", {})
    if not isinstance(data, dict):
        return
    for role in workflow.required_roles:
        if role not in data:
            data[role] = f"{root.rstrip('/')}/{role}"
            _note(applied, f"data.{role}", data[role], "from the data root")
    for role in set(workflow.dataset_roles) & set(workflow.optional_roles):
        if role not in data:
            data[role] = {"uri": f"{root.rstrip('/')}/{role}", "if_present": True}
            _note(applied, f"data.{role}", data[role]["uri"], "from the data root, used if present")


def _infer_task(task: dict[str, Any], context: CvContext, applied: list[str]) -> None:
    """``task`` from the site binding ``model.id`` names, when the TaskSpec leaves it out."""
    model = task.get("model")
    key = model.get("id") if isinstance(model, Mapping) else None
    if "task" in task or not isinstance(key, str) or key not in context.bindings:
        return
    task["task"] = context.host(key).binding.profile
    _note(applied, "task", task["task"], f"the task of {key}")


def _infer_metrics(task: dict[str, Any], context: CvContext, applied: list[str]) -> None:
    """Each KPI objective's ``metric``, the primary metric of its task, when the TaskSpec gives the
    objective without one (a target with no metric named)."""
    kpi = task.get("kpi")
    if not isinstance(kpi, dict):
        return
    if "objectives" in kpi:
        objectives = kpi["objectives"] if isinstance(kpi["objectives"], list) else []
        entries = [(f"kpi.objectives[{index}]", objective) for index, objective in enumerate(objectives)]
    else:
        entries = [("kpi", kpi)] if "target" in kpi else []
    for path, objective in entries:
        if not isinstance(objective, dict) or "metric" in objective:
            continue
        owner = objective.get("task") or _primary_task(task)
        if not isinstance(owner, str) or owner not in context.tasks.ids():
            continue
        objective["metric"] = context.tasks.describe(owner)["primary_metric"]
        _note(applied, f"{path}.metric", objective["metric"], f"the primary metric of {owner}")


def _primary_task(task: Mapping[str, Any]) -> Any:
    value = task.get("task")
    return value[0] if isinstance(value, list) and value else value


def _measured_kpi(task: dict[str, Any], context: CvContext, applied: list[str]) -> None:
    """A KPI of the task's primary metric with no target, when neither the TaskSpec nor a default
    gives one: the plan reports what it measures (a target is asked for only when the workflow
    judges a candidate)."""
    owner = _primary_task(task)
    if task.get("kpi") is not None or not isinstance(owner, str) or owner not in context.tasks.ids():
        return
    metric = context.tasks.describe(owner)["primary_metric"]
    task["kpi"] = {"objectives": [{"metric": metric}]}
    _note(applied, "kpi.objectives[0].metric", metric, f"the primary metric of {owner}, no target given")


def _fill(task: dict[str, Any], defaults: Mapping[str, Any], why: str, applied: list[str]) -> None:
    for path, value in _missing(task, _other_workflows(task, defaults)):
        _note(applied, path, value, why)


def _missing(target: dict[str, Any], defaults: Mapping[str, Any], path: str = "") -> list[tuple[str, Any]]:
    """Copy into ``target`` every default it lacks; ``(path, value)`` of each one copied. A
    ``WHOLE_BLOCKS`` block the TaskSpec gives is kept as it is.
    """
    filled = []
    for key, value in defaults.items():
        where = f"{path}.{key}" if path else key
        if key not in target:
            target[key] = copy.deepcopy(value)
            filled.append((where, value))
        elif path or key not in WHOLE_BLOCKS:
            filled += _merge_missing(target[key], value, where)
    return filled


def _merge_missing(given: Any, default: Any, path: str) -> list[tuple[str, Any]]:
    if isinstance(given, dict) and isinstance(default, Mapping):
        if path == "methods":
            default = {
                module: spec for module, spec in default.items()
                if module not in given
                or not isinstance(spec, Mapping)
                or not isinstance(given[module], Mapping)
                or not given[module].get("name")
                or given[module].get("name") == spec.get("name")
            }
        return _missing(given, default, path)
    return []


def _note(applied: list[str], path: str, value: Any, why: str) -> None:
    applied.append(f"{path} = {json.dumps(value)} ({why})")
