# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonicalize a CV request: ``normalize`` validates it and returns the canonical form the planner and
the runner consume. It lives above ``schema`` — it needs the shipped defaults (``defaults.load``) and the
predefined workflow names (``workflows.definitions``), which schema modules cannot import without a cycle.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv import kpi as M
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema.request import Request, canonical_role, workflow_id
from khai.core.cv.vocab import Answerer, Role, TargetKind
from khai.core.cv.workflows.definitions import workflow_names

_MODEL_GEAR = "model"  # under ``gears``: small copies of the best model (``schema.request.ModelGear``)


def normalize(request: Mapping[str, Any], *, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate a request and return it in canonical form (a copy).

    Canonical form: role names canonical; ``task`` a list; ``model.candidates`` a list (``model.id`` becomes
    the one candidate, ``max_candidates`` 1, its ``config`` kept); ``kpi`` in the objectives form with
    each objective's ``task``; a predefined ``workflow`` named by its id (not an alias) and its settings
    block named after that id (``{}`` when omitted; a custom workflow's block keeps its config's id;
    ``workflow_id`` names it); ``methods``, ``decisions`` and ``target`` always given (``methods`` ``{}``
    when the request chooses none: every module runs its default method), so requests that leave them
    out and requests that spell out their defaults have the same fields. The canonical form is itself a
    valid request, so normalizing it again changes nothing. ``max_candidates`` and ``orientation`` stay
    unset unless given, so the planner's defaults apply; a ``null`` model, KPI, deployment or extra gear
    counts as omitted, but for ``gears.model``, where it says that the user wants no Model Gear. So does an
    empty list of extra steps.
    ``defaults`` are the caller's loaded khai.op defaults (the shipped ones when omitted). Raises
    ``ValueError`` naming the first invalid field.
    """
    Request.check(request, "request")
    value = deepcopy(dict(request))
    max_candidates = (defaults or load_defaults())["limits"]["candidates"]
    workflow, settings = _pop_settings_block(value)
    custom = isinstance(value["workflow"], dict)
    if custom or workflow in workflow_names().values():  # an unknown workflow is left for the planner
        value["workflow"] = value["workflow"] if custom else workflow
        value[workflow] = settings
    value["data"] = _canonical_data(value["data"])
    value["task"] = [value["task"]] if isinstance(value["task"], str) else value["task"]
    value["model"] = _canonical_model(value.get("model") or {}, max_candidates)
    if value.get("kpi") is None:
        value.pop("kpi", None)
    else:
        value["kpi"] = _canonical_kpi(value["kpi"], value["task"][0])
    if value.get("deployment") is None:
        value.pop("deployment", None)
    gears = _canonical_gears(value.pop("gears", None) or {})
    if gears:
        value["gears"] = gears
    if not value.get("extra_steps"):
        value.pop("extra_steps", None)
    value.setdefault("methods", {})
    value.setdefault("decisions", {"answerer": Answerer.AGENT.value})
    value.setdefault("target", {"kind": TargetKind.LOCAL.value})
    return value


def _pop_settings_block(request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Remove the workflow's settings block (named after its id or one of its aliases; ``{}`` if absent) and
    return the workflow id with it; ``ValueError`` for another workflow's block or for two blocks.
    """
    custom = request["workflow"]["id"] if isinstance(request["workflow"], dict) else None
    names = workflow_names()
    workflow = workflow_id(request)
    blocks = [key for key in request if key in names or key == custom]
    belongs = (lambda key: key == custom) if custom else (lambda key: names[key] == workflow)
    stray = [key for key in blocks if not belongs(key)]
    if stray:
        raise ValueError(
            f"Settings block {stray[0]!r} does not belong to workflow {workflow!r};"
            f" put the settings under {workflow!r}"
        )
    if len(blocks) > 1:
        raise ValueError(f"Settings for workflow {workflow!r} are given twice ({', '.join(blocks)})")
    return workflow, request.pop(blocks[0]) if blocks else {}


def _canonical_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """Datasets by canonical role, each a mapping (a bare URI becomes ``{uri}``); the benchmark is sealed."""
    canonical = {}
    for key, dataset in data.items():
        role = canonical_role(key)
        if role in canonical:
            raise ValueError(f"Dataset role {role} is given twice ({key})")
        canonical[role] = {"uri": dataset} if isinstance(dataset, str) else dataset
    if Role.BENCHMARK in canonical:
        canonical[Role.BENCHMARK.value]["sealed"] = True
    return canonical


def _canonical_model(model: Mapping[str, Any], max_candidates: int) -> dict[str, Any]:
    """The model block with ``model.id`` as the one candidate (a ``null`` field counts as omitted);
    ``ValueError`` when ``max_candidates`` exceeds the limit.
    """
    canonical = {key: value for key, value in model.items() if value is not None}
    if "id" in canonical:
        canonical["candidates"] = [canonical.pop("id")]
        canonical["max_candidates"] = 1
    if canonical.get("max_candidates", 1) > max_candidates:
        raise ValueError(f"model.max_candidates is at most {max_candidates}")
    return canonical


def _canonical_gears(gears: Mapping[str, Any]) -> dict[str, Any]:
    """The extra gears that the request names, each with the settings that it gives. (A ``null`` inside a
    search space means something: this setting is not searched.) Only the Model Gear stays when it is
    ``null``: a plan with a limit on speed or memory has it unless the user says so."""
    given = {
        name: {key: value for key, value in settings.items() if value is not None}
        for name, settings in gears.items()
        if settings is not None
    }
    if _MODEL_GEAR in gears and gears[_MODEL_GEAR] is None:
        given[_MODEL_GEAR] = None
    return given


def _canonical_kpi(kpi: Mapping[str, Any], primary_task: str) -> dict[str, Any]:
    """The KPI in the objectives form, each objective with its task (``primary_task`` by default), each metric
    once.
    """
    canonical = M.normalize(kpi)
    for objective in canonical["objectives"]:
        objective.setdefault("task", primary_task)
    metrics = [(o["task"], o["metric"]) for o in canonical["objectives"]]
    if len(set(metrics)) != len(metrics):
        raise ValueError("Each KPI metric may appear once")
    return canonical
