# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV request (``khai.cv.request.v1``): what a user writes as ``request.yaml`` or the CV agent produces as
the TaskSpec payload. One file selects a workflow and everything it needs; the harness planner completes
and checks it (``khai.harness.cv.planner``), and its plan runs one revision (one gear) at a time.

    schema_version: 1
    workflow: deft            # a predefined workflow (khai.core/cv/workflows/), or your own config
    deft:                     # that workflow's settings, in a block named after its id (only this block)
      iterations: 3
    methods:                  # optional: the methods the user chose, each over defaults.py ``methods:``
      mining: {name: knn_embedding, params: {max_samples: 500}}   # params left out stay the defaults'
      gap_analysis: {name: astra_attribute}
    task: segmentation.semantic.v1   # the task profile; a list when one model serves several tasks
    model: {id: segformer, checkpoint: /models/segformer-b2-ade.pth}   # checkpoint: optional, a local file
    # model: {candidates: [segformer, oneformer], max_candidates: 2}   # ... or let the planner pick
    data: {proxy: /data/val, benchmark: /data/test, mining_pool: {real: /data/pool}}
    kpi:                      # met = every objective reached and every guard held
      objectives: [{metric: miou, target: 0.45}]
      guards: [{task: system, metric: latency_ms, max: 40}]
    budget: {gpu_hours: 20, wall_clock_s: 172800}
    gpu_devices: [0, 1]       # optional: the worker GPUs (host indexes) the gears use; all when left out
    # gpu_count: 2            # ... or how many GPUs of the worker they use (with gpu_devices: as many)
    gears: {hpo: {trials: 8}, model: {precisions: [fp16]}}   # optional: what the plan may do after its Data
                              # Gear (``ExtraGears``)
    extra_steps:              # optional: steps of the site's own skills, run too (``ExtraStep``)
      - {uses: label-check, purpose: Check the captions of the mined rows before training}

Your own workflow: put its config (``khai.cv.workflow.v1``) under ``workflow:`` and its settings under a block
named after its ``id``; it must not reuse a predefined id. Role names other documents use (``validation``,
``val``, ``proxy_kpi``, ``mining``, ``pool``, ``test``, ``train``) are accepted and normalized
(``vocab.ROLE_ALIASES``).
"""

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import yaml
from pydantic import Field, model_validator

from khai.core.cv import kpi as M
from khai.core.cv.schema.common import (
    Count,
    Document,
    HyperparameterSpace,
    Object,
    OpenDocument,
    Positive,
    RequestBudget,
    Text,
)
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.schema.workflow import Deployment
from khai.core.cv.vocab import (
    ROLE_ALIASES,
    Answerer,
    Gear,
    HpoMethod,
    Module,
    Orientation,
    PoolSource,
    QuantizedPrecision,
    Role,
    TargetKind,
)

_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "workflows"


@lru_cache(maxsize=1)
def _workflow_names() -> dict[str, str]:
    """Every predefined workflow id and alias -> its id: the names a request's settings block may use.
    Read from the catalog's YAML identities as data (``defaults._check_workflow_names`` does the same) —
    schema cannot import ``workflows.definitions`` without a cycle.
    """
    names = {}
    for gear in ("common", *Gear.values()):
        for path in sorted(_WORKFLOWS_DIR.glob(f"{gear}/*.yaml")):
            config = yaml.safe_load(path.read_text())
            names[config["id"]] = config["id"]
            for alias in config.get("aliases", []):
                names[alias] = config["id"]
    return names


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
    # use this location only if it exists when the plan stages its data; otherwise the role is left out
    # (allowed only for a role the workflow marks optional)
    if_present: Optional[bool] = None


DatasetEntry = Union[Text, Dataset]
Pool = Annotated[dict[PoolSource, DatasetEntry], Field(min_length=1)]
# A GPU type: words of a GPU's name (``khai.core.contracts.worker_channels.gpu_matches``)
GpuType = Annotated[str, Field(min_length=1, max_length=128, pattern=r"[A-Za-z0-9]")]
# Host GPU indexes (``nvidia-smi``'s) a plan's gear containers get: distinct, at most ``MAX_GPU_DEVICES``.
MAX_GPU_DEVICES = 64
GpuDevices = Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1, max_length=MAX_GPU_DEVICES)]
# How many GPUs of one worker a plan's gear containers get (a single instance: at most ``MAX_GPU_DEVICES``).
GpuCount = Annotated[int, Field(ge=1, le=MAX_GPU_DEVICES)]


class Candidates(OpenDocument):
    """Model candidate ids, optionally from one registry release."""

    ids: list[str]
    registry_release: Optional[str] = None


class Model(Document):
    """The ``model`` block: one ``id``, or ``candidates`` the planner picks from (at most
    ``max_candidates``, ranked by ``orientation``; unset, both come from ``planner.selection``).
    ``config`` changes the configuration of one model: the ``id``'s. ``preset`` names one of that model's
    presets (its manifest's ``presets``): its settings apply over the model's defaults and under ``config``.
    """

    id: Optional[Text] = None
    candidates: Optional[Union[list[str], Candidates]] = None
    max_candidates: Optional[int] = Field(None, ge=1)  # bounded by limits.candidates (checked by normalize)
    orientation: Optional[Orientation] = None
    checkpoint: Optional[Text] = None
    variant: Optional[str] = None
    config: Optional[Object] = None  # the user's changes to the ``id`` model's configuration
    preset: Optional[Text] = None  # a named preset of the ``id`` model's configuration

    @model_validator(mode="after")
    def _one_way_to_choose(self):
        """A ``model`` block gives ``id`` or ``candidates``, not both, and ``config`` or ``preset`` only with
        ``id`` or its canonical form (``normalize``: the id as the one candidate, ``max_candidates``
        1), so a normalized request stays valid; ``ValueError`` otherwise."""
        if self.id is not None and self.candidates is not None:
            raise ValueError("give model.id or model.candidates, not both")
        one_model = self.id is not None or (
            isinstance(self.candidates, list) and len(self.candidates) == 1 and self.max_candidates == 1
        )
        if self.config is not None and not one_model:
            raise ValueError("model.config changes one model's configuration: give model.id")
        if self.preset is not None and not one_model:
            raise ValueError("model.preset names one model's preset: give model.id")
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


MAX_TRIALS = 50


class HpoGear(Document):
    """The search for better training settings (HPO). Each trial trains the start model on the same data, with
    other settings, and the best model of all trials is kept. What is left out is filled in from the site's
    defaults (``planner.gears.hpo``)."""

    trials: Optional[int] = Field(None, ge=1, le=MAX_TRIALS)
    method: Optional[HpoMethod] = None  # how the settings of a trial are chosen
    seed: Optional[Count] = None  # the same seed always gives the same trials
    default_first: Optional[bool] = None  # the first trial has the settings of the plan, unchanged
    # changes of the model's own search space: which settings are searched, and between which values
    space: Optional[HyperparameterSpace] = None
    gpus_per_trial: Optional[GpuCount] = None  # left out: as many as the plan's other steps get
    epochs: Optional[Positive] = None  # left out: as many as in the Data Gear, unless the search has them


class ModelGear(Document):
    """Small copies of the best model (the Model Gear): one for each precision, from the most accurate one on.
    Each copy is built as an engine for the request's ``deployment`` and measured on that GPU. The first copy
    that meets the target and every limit is the result. What is left out is filled in from the site's
    defaults (``planner.gears.model``)."""

    precisions: Optional[Annotated[list[QuantizedPrecision], Field(min_length=1)]] = None

    @model_validator(mode="after")
    def _each_once(self):
        """A precision is named once; ``ValueError`` otherwise."""
        if self.precisions is not None and len(set(self.precisions)) != len(self.precisions):
            raise ValueError("precisions must name each precision once")
        return self


class ExtraGears(Document):
    """What a plan may do after its Data Gear, each gear with its settings (``{}``: the defaults). The plan
    supervisor looks at the results and decides whether a gear is worth it.

    A plan with a limit on the speed or the memory of the model gets the Model Gear by itself, because only a
    copy that is built for its GPU can be measured. ``model: null`` says that the user does not want it."""

    hpo: Optional[HpoGear] = None
    model: Optional[ModelGear] = None


class ExtraStep(Document):
    """A step of the site's own skills that the plan also runs, because the user asks for it. The user
    approves it with the plan: what it is for, and every setting. A setting that is left out gets the default
    of its step card."""

    uses: Text  # its step card: ``label-check``, or ``<skill>/<step>`` when the skill has several
    # what the user wants it for, and when: "Check the captions of the mined rows before training"
    purpose: Annotated[str, Field(min_length=1, max_length=500)]
    settings: Optional[Object] = None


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
    # {module: {name, params}}: the methods the user chose, each over defaults.py ``methods:`` (params left
    # out stay the defaults'); checked by the planner
    methods: Optional[dict[Module, MethodSpec]] = None
    budget: Optional[RequestBudget] = None
    deployment: Optional[Deployment] = None  # where the deployable model runs
    # The GPU type the plan runs on: words of the GPU's name (``A100`` for ``NVIDIA A100 80GB PCIe``). A
    # draft refuses one no registered worker has, and gives a request without one the GPU of the first
    # worker registered with the gateway; the plan's gear sessions run on a worker with a GPU of the type.
    gpu_type: Optional[GpuType] = None
    # The GPUs of the plan's worker its gear containers get, by host index (``nvidia-smi``'s: ``[0, 1]``);
    # every GPU when left out. A draft refuses indexes no registered worker has with GPUs of the plan's
    # type; the containers see them as GPUs 0..n-1 and the binding's ``num_gpus``/``gpu_ids`` follow.
    gpu_devices: Optional[GpuDevices] = None
    # How many GPUs of the plan's worker (one instance) its gear containers get: the first ``gpu_count`` of
    # its type there, chosen when a gear session starts on it; with ``gpu_devices``, as many as it names. A
    # draft refuses a count no registered worker has of the plan's type. Left out: ``gpu_devices``' count,
    # else every GPU of the worker. The GPU-hour budget counts each of these GPUs (GPUs x hours).
    gpu_count: Optional[GpuCount] = None
    # Only for a site that runs its plans as workflows (``khai.harness.cv.plan``)
    gears: Optional[ExtraGears] = None
    extra_steps: Optional[list[ExtraStep]] = None  # an empty list: none
    target: Optional[Target] = None
    preferences: Optional[Object] = None
    decisions: Optional[Decisions] = None
    description: Optional[str] = None

    @model_validator(mode="after")
    def _known_blocks(self):
        """A workflow config has a text ``id``; every extra top-level field is a mapping named after a
        predefined workflow (id or alias) or the custom workflow's ``id``, and only the mining pool is
        split by source; ``ValueError`` otherwise.
        """
        custom = self.workflow.get("id") if isinstance(self.workflow, dict) else None
        if isinstance(self.workflow, dict) and (not isinstance(custom, str) or not custom.strip()):
            predefined = ", ".join(sorted(set(_workflow_names().values())))
            raise ValueError(
                "workflow: give a predefined workflow's id as text (one of "
                f"{predefined}) with its settings in a top-level block named after it (for example"
                " workflow: deft and deft: {...}), or your own workflow config with its text 'id'"
            )
        allowed = {*_workflow_names(), *([custom] if custom else [])}
        for key, value in (self.model_extra or {}).items():
            if key not in allowed:
                raise ValueError(f"unknown field {key!r} (a settings block must be named after a workflow)")
            if not isinstance(value, dict):
                raise ValueError(f"settings block {key!r} must be a mapping")
        if self.gpu_devices is not None and len(set(self.gpu_devices)) != len(self.gpu_devices):
            raise ValueError("gpu_devices must name each GPU once")
        steps = [step.uses for step in self.extra_steps or ()]
        if len(set(steps)) != len(steps):
            raise ValueError("extra_steps must name each step once")
        named = len(self.gpu_devices) if self.gpu_devices is not None else None
        if named is not None and self.gpu_count is not None and named != self.gpu_count:
            raise ValueError(
                f"gpu_count is {self.gpu_count} but gpu_devices names {named} GPUs: give as many"
            )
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


def workflow_id(request: Mapping[str, Any]) -> str:
    """The id of a request's workflow: a predefined workflow's id for its id or alias, or a custom config's
    id.
    """
    if isinstance(request["workflow"], Mapping):
        return request["workflow"]["id"]
    return _workflow_names().get(request["workflow"], request["workflow"])
