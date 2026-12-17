# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gear sessions: what the fine-tune loop (khai.harness) sends a Data Gear or a Model Gear session, and what
it reads back when the session succeeded (or, for the Data Gear, was cancelled after it measured a
checkpoint).

A session runs a whole gear for one teacher as one Job: the Data Gear's DEFT rounds (evaluate, mine, train,
measure until the KPI is met, the rounds stop improving or the budget runs out), or the Model Gear's student
search, distillation and quantization. The loop only starts it, polls it and reads its result; the session
keeps its own state. A request carries every value the session decides with: method params are sent complete
(their defaults are ``defaults.py`` ``methods:``). Datasets are the unsealed roles
only; the sealed benchmark is read by the final benchmark Job alone.

Published as ``data-gear-request.v1``, ``data-gear-result.v1``, ``model-gear-request.v1`` and
``model-gear-result.v1`` (``SCHEMAS``).
"""

from typing import Annotated, Literal, Optional, Union

from pydantic import AfterValidator, Field

from khai.core.cv.document import Versioned
from khai.core.cv.kpi import Kpi
from khai.core.cv.schema.common import Budget, Document, Identifier, Object, Positive, Text
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.schema.request import Dataset, GpuCount, GpuDevices, GpuType
from khai.core.cv.schema.workflow import Deployment, SearchSpace
from khai.core.cv.vocab import Module, Role, RunResultStatus


def unsealed(datasets: dict[Role, Dataset]) -> dict[Role, Dataset]:
    """``datasets`` when none is the sealed benchmark; ``ValueError`` naming the sealed ones otherwise."""
    sealed = sorted(str(role) for role, data in datasets.items() if role == Role.BENCHMARK or data.sealed)
    if sealed:
        raise ValueError(f"a gear session never reads the sealed benchmark: {', '.join(sealed)}")
    return datasets


# A session's datasets by role: at least one, none sealed.
Datasets = Annotated[dict[Role, Dataset], Field(min_length=1), AfterValidator(unsealed)]


class Teacher(Document):
    """The model a session starts from: its catalog id, its pack location and the checkpoint it loads."""

    model_id: Text
    pack: Text
    checkpoint: Text


class DataGearSettings(Document):
    """The plan revision's Data Gear choices: the workflow it runs (the plan's: a predefined id or a
    workflow config; ``deft_mining`` when left out), one method per module (``mining``, ``gap_analysis``,
    ``measure``, ...), the pack's training epochs when it accepts them, and the pack's own configuration
    (checked against its manifest's ``config_schema``).
    """

    workflow: Optional[Union[Identifier, Object]] = None
    methods: dict[Module, MethodSpec] = {}
    epochs: Optional[Positive] = None
    config: Object = {}


class DataGearRequest(Versioned):
    """Start one Data Gear session (``data-gear-request.v1``): the workflow's steps on ``teacher`` with the
    unsealed ``datasets`` (for DEFT: rounds until ``kpi`` is met, the rounds stop improving or ``budget`` runs
    out).
    """

    teacher: Teacher
    datasets: Datasets
    kpi: Kpi  # normalized (``kpi.normalize``): objectives with their direction, and the guards
    deployment: Optional[Deployment] = None  # needed by a workflow that checks the deployment
    data_gear: DataGearSettings
    budget: Budget  # the whole session's
    output: Text
    gpu_type: Optional[GpuType] = None  # the plan's: the session runs on a worker with a GPU of the type
    gpu_devices: Optional[GpuDevices] = None  # the plan's: the worker GPUs its containers get (all when None)
    gpu_count: Optional[GpuCount] = None  # the plan's: how many of the worker's GPUs its containers get


class DataGearResult(Document):
    """A succeeded Data Gear session (``data-gear-result.v1``): the trained teacher and its final measurements
    (the KPI metrics, and the deployment measurements such as ``latency_ms`` and ``memory_mb``). A session
    cancelled after its run measured a checkpoint (a budget or a stop ended it early) reports, as
    ``cancelled``, the best checkpoint of the steps it completed and its measurements, so the best so far is
    kept; a failed session, or one cancelled before it measured anything, reports through the Job's status
    instead.
    """

    status: Literal[RunResultStatus.SUCCEEDED.value, RunResultStatus.CANCELLED.value]
    metrics: dict[str, float]
    checkpoint: Text
    # the KPI metrics of the checkpoint the session started from, measured before any round
    baseline_metrics: dict[str, float] = {}
    rounds: list[Object] = []  # the session's history, one entry per round
    # the ``if_present`` roles the session left out because their location was not there
    skipped_datasets: dict[Text, Text] = {}
    report: Optional[Text] = None
    # what the session made besides the checkpoint, by name -> location: the last training's files
    # (``training/<file>``: its log and state), the gap report (``gap_report``) and, for a workflow that
    # mines without training, what it mined (``mined_selection``) and the mined pool rows (``mined_samples``)
    artifacts: dict[Text, Text] = {}


class ModelGearSettings(Document):
    """The plan revision's Model Gear choices: where the student runs, how candidates are searched and the KPI
    the student must reach.
    """

    deployment: Deployment
    search: list[SearchSpace] = Field(min_length=1)
    student_kpi: Kpi


class ModelGearRequest(Versioned):
    """Start one Model Gear session from the trained teacher (``model-gear-request.v1``)."""

    teacher: Teacher
    datasets: Datasets
    model_gear: ModelGearSettings
    budget: Budget
    output: Text
    gpu_type: Optional[GpuType] = None  # the plan's: the session runs on a worker with a GPU of the type
    gpu_devices: Optional[GpuDevices] = None  # the plan's: the worker GPUs its containers get (all when None)
    gpu_count: Optional[GpuCount] = None  # the plan's: how many of the worker's GPUs its containers get


class Student(Document):
    """The student a Model Gear session chose, by its ``model_id``."""

    model_id: Text


class ModelGearResult(Document):
    """A succeeded Model Gear session (``model-gear-result.v1``): the chosen student with its measurements and
    checkpoint; no student when none was found within the budget.
    """

    status: Literal[RunResultStatus.SUCCEEDED.value]
    metrics: dict[str, float]
    student: Optional[Student] = None
    checkpoint: Optional[Text] = None
    report: Optional[Text] = None
