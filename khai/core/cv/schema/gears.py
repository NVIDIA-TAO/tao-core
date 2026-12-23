# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions: what the fine-tune loop (khai.harness) sends a gear session, and what it reads back when
the session succeeded. One request and one result for every gear: the gear's name is a value of the
request, and what only one gear reports travels in the result's ``details``.

A session runs a whole stage for one model as one Job: the workflow its request names, on the site's model
binding, from a starting checkpoint. The loop only starts it, polls it and reads its result; the session
keeps its own state. Datasets are the unsealed roles only; the sealed roles travel beside them
(``heldout``) so a step can exclude their samples, and are read by the final benchmark Job alone.

Published as ``gear-request.v1`` and ``gear-result.v1`` (``SCHEMAS``).
"""

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import AfterValidator

from khai.core.cv.document import Versioned
from khai.core.cv.kpi import Kpi
from khai.core.cv.schema.common import Budget, Object, Positive, Ref, Text
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.schema.packs import CheckpointSource
from khai.core.cv.schema.request import Dataset, Decisions, GpuDevices, GpuType, InputArtifact
from khai.core.cv.schema.workflow import Deployment
from khai.core.cv.vocab import Role, RunResultStatus


def unsealed(datasets: dict[Role, Dataset]) -> dict[Role, Dataset]:
    """``datasets`` when none is the sealed benchmark; ``ValueError`` naming the sealed ones otherwise."""
    sealed = sorted(str(role) for role, data in datasets.items() if role == Role.BENCHMARK or data.sealed)
    if sealed:
        raise ValueError(f"a gear session never reads the sealed benchmark: {', '.join(sealed)}")
    return datasets


# A session's datasets by role (none sealed); empty for a workflow that reads no data.
Datasets = Annotated[dict[Role, Dataset], AfterValidator(unsealed)]


class GearRequest(Versioned):
    """Start one gear session (``gear-request.v1``): ``workflow`` (a predefined id, a workflow config or one
    step, as a CV request names it) of ``gear`` on the site's model ``binding``, from ``checkpoint`` (a
    file URI, an artifact reference or a catalog source), for revision ``revision`` of plan ``plan_id``.
    ``binding`` and ``checkpoint`` are left out for a model-free session; ``inputs`` are the request's
    staged run inputs by slot name.

    ``settings`` are the workflow's own: its ``settings`` schema checks them and refuses a name it does not
    declare. ``config`` overrides the binding's configuration. ``deployment`` is where the deployable model
    runs: the session fills every workflow setting of the deployment type from it. ``heldout`` are the
    sealed roles: never read by the session's steps, only excluded by them. ``decisions`` says who answers
    the decision points the run parks on; ``budget`` is the whole session's.
    """

    plan_id: Text
    revision: Positive
    gear: Text
    workflow: Union[Text, Object]
    workflow_version: Optional[Positive] = None
    settings: Object
    # ``binding`` and ``checkpoint``: the site's model binding and the checkpoint to start from;
    # ``None`` for a model-free session (a workflow that binds no model, e.g. compile a run input).
    binding: Optional[Text] = None
    checkpoint: Optional[Union[Text, Ref, CheckpointSource]] = None
    config: Object = {}
    methods: Optional[dict[Text, MethodSpec]] = None
    datasets: Datasets
    heldout: dict[Role, Dataset] = {}
    # ``kpi``: normalized (``kpi.normalize``): objectives with their direction, and the guards;
    # ``None`` for a task plan's session, which runs no optimize loop and judges nothing
    kpi: Optional[Kpi] = None
    deployment: Optional[Deployment] = None
    # ``inputs``: the request's staged run inputs, by slot name (``Request.inputs``).
    inputs: dict[Text, InputArtifact] = {}
    # ``evidence``: the plan's earlier analysis-bundle results (each ``{stage, kind, role,
    # artifacts}``, ``role`` ``evidence_only``): the run's decide requests carry them as
    # evidence, by reference — never a plan input the session stages.
    evidence: Optional[list[Object]] = None
    budget: Budget
    decisions: Decisions
    # ``gpu_type``: the plan's — the session runs on a worker with a GPU of the type; ``gpu_devices``:
    # the plan's — the worker GPUs (host indexes) its containers get (all when None).
    gpu_type: Optional[GpuType] = None
    gpu_devices: Optional[GpuDevices] = None
    output: Text


class GearResult(Versioned):
    """A succeeded gear session (``gear-result.v1``); a failed or cancelled one reports through the Job's
    status instead. ``gear`` and ``workflow`` (its id) are the request's. ``metrics`` are the final
    measurements, flat (the KPI metrics and the deployment measurements such as ``latency_ms``; none when
    the workflow evaluates nothing). ``checkpoint``: the model the session delivers (the starting one when
    the workflow trains none). ``model_id``: the catalog id of the model that checkpoint holds when it is
    not the request's binding; left out when the bound model is delivered. ``verdict``: the KPI & Config
    checker's last verdict of the run, as the checker gave it. ``artifacts``: what else the run gave, as
    artifact references by slot name (what each of the workflow's ``final`` steps gave, and the kept
    trial's ``hyperparameters`` of a search). ``details``: what only this gear reports, checked against
    the ``result`` schema of the gear's ``gear.yaml`` when it declares one.
    """

    status: Literal[RunResultStatus.SUCCEEDED.value]
    gear: Text
    workflow: Text
    metrics: dict[str, float]
    checkpoint: Optional[Text] = None
    model_id: Optional[Text] = None
    report: Optional[Text] = None
    verdict: Optional[dict[str, Any]] = None
    artifacts: dict[Text, list[Ref]] = {}
    # the ``if_present`` roles the session left out because their location was not there
    skipped_datasets: dict[Text, Text] = {}
    details: Object = {}
