# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CV request (``khai.cv.request.v1``): what a user writes as ``request.yaml`` or the CV agent produces as
the TaskSpec payload. One file selects a workflow and everything it needs; the harness planner completes
and checks it (``khai.harness.cv.planner``), and its plan runs one revision (one gear) at a time.

    schema_version: 1
    workflow: deft            # a predefined workflow (khai/core/cv/workflows/), or your own config
    deft:                     # that workflow's settings, in a block named after its id (only this block)
      iterations: 3
      selection_policy: {embedding_space: siglip2.image.v1, top_k: 10, max_samples: 100,
                         similarity_threshold: 0.3}
    task: segmentation.semantic.v1   # the task profile; a list when one model serves several tasks
    model: {id: segformer, checkpoint: hf://nvidia/segformer-b2-ade}
    # model: {candidates: [segformer, oneformer], max_candidates: 2}   # ... or let the planner pick
    data: {proxy: /data/val, benchmark: /data/test, mining_pool: {real: /data/pool}}
    kpi:                      # met = every objective reached and every guard held
      objectives: [{metric: miou, target: 0.45}]
      guards: [{task: system, metric: latency_ms, max: 40}]
    budget: {gpu_hours: 20, wall_clock_s: 172800}

Your own workflow: put its config (``khai.cv.workflow.v1``) under ``workflow:`` and its settings under a block
named after its ``id``; it must not reuse a predefined id. Role names other documents use (``validation``,
``val``, ``proxy_kpi``, ``mining``, ``pool``, ``test``, ``train``) are accepted and normalized
(``vocab.ROLE_ALIASES``).
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, model_validator

from khai.core.cv import kpi as M
from khai.core.cv.schema.common import Budget, Document, Object, OpenDocument, Text
from khai.core.cv.schema.workflow import Deployment
from khai.core.cv.vocab import ROLE_ALIASES, Answerer, Orientation, PoolSource, Role, TargetKind


def canonical_role(role: str) -> str:
    """The canonical role for ``role`` or one of its aliases; ``ValueError`` for anything else."""
    role = ROLE_ALIASES.get(role, role)
    try:
        return Role(role).value
    except ValueError:
        raise ValueError(f"Unknown dataset role {role!r}; roles are {', '.join(Role.values())}") from None


class Dataset(Document):
    """A dataset location, with its optional format, version and seal (a bare URI means ``{uri}``)."""

    uri: Text
    format: Optional[str] = None
    version: Optional[str] = None
    sealed: Optional[bool] = None


DatasetEntry = Union[Text, Dataset]
Pool = Annotated[dict[PoolSource, DatasetEntry], Field(min_length=1)]


class Candidates(OpenDocument):
    """Model candidate ids, optionally from one registry release."""

    ids: list[str]
    registry_release: Optional[str] = None


class Model(Document):
    """The ``model`` block: one ``id``, or ``candidates`` the planner picks from (at most
    ``max_candidates``, ranked by ``orientation``; unset, both come from ``planner.selection``).
    """

    id: Optional[Text] = None
    candidates: Optional[Union[list[str], Candidates]] = None
    max_candidates: Optional[int] = Field(None, ge=1)  # bounded by limits.candidates (checked by normalize)
    orientation: Optional[Orientation] = None
    checkpoint: Optional[Text] = None
    variant: Optional[str] = None

    @model_validator(mode="after")
    def _one_way_to_choose(self):
        """A ``model`` block gives ``id`` or ``candidates``, not both; ``ValueError`` otherwise."""
        if self.id is not None and self.candidates is not None:
            raise ValueError("give model.id or model.candidates, not both")
        return self


class Objective(Document):
    """One KPI objective as a request writes it (``task`` defaults to the request's first task)."""

    task: Optional[Text] = None
    metric: Text
    target: Optional[float] = None


class Kpi(Document):
    """The ``kpi`` block: one or more objectives plus optional guards."""

    objectives: list[Objective] = Field(min_length=1)
    guards: list[M.Guard] = []


class Target(Document):
    """Where the request runs (``local`` when omitted), with an optional ``host`` and ``workspace``."""

    kind: TargetKind
    host: Optional[str] = None
    workspace: Optional[str] = None


class Decisions(OpenDocument):
    """Who answers the in-gear decision points (``answerer``; the agent by default, the rule's answer is
    its recommendation).
    """

    answerer: Answerer = Answerer.AGENT


class Requirements(Document):
    """What a user asked for so far: every field of a CV request, each optional (a partial request; the
    harness planner's input determination completes it). A settings block named after the workflow (or
    one of its aliases) may sit at the top level.
    """

    model_config = {"extra": "allow"}

    workflow: Optional[Union[Text, Object]] = None  # a predefined workflow id, or a workflow config
    task: Optional[Union[Text, list[Text]]] = None
    targets: Optional[list[str]] = None  # classes / prompts
    input: Optional[Object] = None  # {modality, format}
    model: Optional[Model] = None
    data: Optional[Annotated[dict[str, Union[DatasetEntry, Pool]], Field(min_length=1)]] = None
    kpi: Optional[Union[Kpi, Objective]] = None
    scoring: Optional[dict[str, Object]] = None  # {task_id: options}, validated by each task profile
    budget: Optional[Budget] = None
    deployment: Optional[Deployment] = None  # where the deployable model runs
    target: Optional[Target] = None
    preferences: Optional[Object] = None
    decisions: Optional[Decisions] = None
    description: Optional[str] = None

    @model_validator(mode="after")
    def _known_blocks(self):
        """Every extra top-level field is a mapping named after a predefined workflow (id or alias) or the
        custom workflow's ``id``, and only the mining pool is split by source; ``ValueError`` otherwise.
        """
        from khai.core.cv.workflows.definitions import workflow_names

        custom = self.workflow.get("id") if isinstance(self.workflow, dict) else None
        allowed = {*workflow_names(), *([custom] if custom else [])}
        for key, value in (self.model_extra or {}).items():
            if key not in allowed:
                raise ValueError(f"unknown field {key!r} (a settings block must be named after a workflow)")
            if not isinstance(value, dict):
                raise ValueError(f"settings block {key!r} must be a mapping")
        for key, value in (self.data or {}).items():
            role = canonical_role(key)
            split_by_source = isinstance(value, dict) and set(value) <= set(PoolSource.values())
            if split_by_source and role != Role.MINING_POOL:
                raise ValueError(
                    f"data.{key}: only the mining pool is split into {', '.join(PoolSource.values())}"
                )
        return self


class Request(Requirements):
    """A CV request (``request.v1``, the TaskSpec payload): the requirements with the workflow, task and
    datasets given. A user writes it (``request.yaml``) or the CV agent does; the harness planner validates
    and completes it, and the host runner stages its datasets.
    """

    schema_version: Literal[1]
    workflow: Union[Text, Object]  # checked by the planner
    task: Union[Text, list[Text]]
    data: dict[str, Union[DatasetEntry, Pool]] = Field(min_length=1)


def normalize(request: Mapping[str, Any], *, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate a request and return it in canonical form (a copy).

    Canonical form: role names canonical; ``task`` a list; ``model.candidates`` a list (``model.id`` becomes
    the one candidate); ``kpi`` in the objectives form with each objective's ``task``; a predefined
    ``workflow`` named by its id (not an alias) and its settings block named after that id (``{}`` when
    omitted; a custom workflow's block keeps its config's id; ``workflow_id`` names it). The canonical form is
    itself a valid request, so normalizing it again changes nothing. ``max_candidates`` and ``orientation``
    stay unset unless given, so the planner's defaults apply; a ``null`` model or KPI counts as omitted.
    ``defaults`` are the caller's loaded khai.cv defaults (the shipped ones when omitted). Raises
    ``ValueError`` naming the first invalid field.
    """
    from khai.core.cv.defaults import load as load_defaults
    from khai.core.cv.workflows.definitions import workflow_names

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
    value.setdefault("decisions", {"answerer": Answerer.AGENT.value})
    value.setdefault("target", {"kind": TargetKind.LOCAL.value})
    return value


def workflow_id(request: Mapping[str, Any]) -> str:
    """The id of a request's workflow: a predefined workflow's id for its id or alias, or a custom config's
    id.
    """
    from khai.core.cv.workflows.definitions import workflow_names

    if isinstance(request["workflow"], Mapping):
        return request["workflow"]["id"]
    return workflow_names().get(request["workflow"], request["workflow"])


def _pop_settings_block(request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Remove the workflow's settings block (named after its id or one of its aliases; ``{}`` if absent) and
    return the workflow id with it; ``ValueError`` for another workflow's block or for two blocks.
    """
    from khai.core.cv.workflows.definitions import workflow_names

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
