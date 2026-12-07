# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow configs (``khai.cv.workflow.v1``): configuration, not code.

A workflow is one run's loop, of one gear: an optional ``gate``, a ``baseline`` once, then up to
``rounds`` repetitions of ``round``, and ``final`` steps that close the loop. A stop in the gate ends the
run; a stop in the baseline or a round ends the rounds and the final steps still run. Each entry names a
step type from ``khai.core/cv/workflows/steps/<gear>.yaml`` and sets its options; ``{$setting: name}`` binds
an option to a workflow setting so a request tunes steps without a new workflow. Steps pass results
through slots; a config is valid only if every slot a step needs was given earlier, and only if its steps
belong to one gear plus the common steps.

Validation: ``Workflow.check(config)`` validates the shape; the catalog rules (step types, options,
setting references, slot wiring, one gear) are ``khai.core.cv.workflows.validate.check_workflow``, which
the workflows layer calls after the shape check — schema cannot import the catalog without a cycle.
The predefined configs are ``khai.core/cv/workflows/<gear>/<id>.yaml``. ``SettingRef``, ``Deployment``,
``SearchSpace`` and ``SelectionPolicy`` live in ``schema.common`` — the step catalog names them without
importing this module.
"""

from typing import Optional, Union

from pydantic import Field

from khai.core.cv.schema.common import (
    SETTING_KEY,  # noqa: F401 - re-exported: ``workflows.steps`` names it here
    Count,
    Deployment,  # noqa: F401 - re-exported: requests and step catalogs name it here
    Document,
    HyperparameterSpace,  # noqa: F401 - re-exported: requests and step catalogs name it here
    Identifier,
    Object,
    SearchSpace,  # noqa: F401 - re-exported: step catalogs name it here
    SelectionPolicy,  # noqa: F401 - re-exported: step catalogs name it here
    SettingRef,
    Sha256,
    Text,
)
from khai.core.cv.vocab import Role, StopReason, WorkflowSource

__all__ = [
    "Deployment",
    "HyperparameterSpace",
    "Rounds",
    "RoundFailures",
    "SearchSpace",
    "SelectionPolicy",
    "SETTING_KEY",
    "SettingRef",
    "Step",
    "Workflow",
    "WorkflowRef",
]


class Step(Document):
    """One entry of a section: a catalog step type, an optional id, and its options (checked against the
    catalog).
    """

    model_config = {"extra": "allow"}
    step: Text
    id: Optional[Identifier] = None


Rounds = Union[int, SettingRef]


class RoundFailures(Document):
    """How many failed rounds a workflow tolerates before the run fails (``round_failed`` events count
    them).
    """

    max: Union[Count, SettingRef]


class Workflow(Document):
    """A workflow config (``khai.cv.workflow.v1``): its identity, settings and sections (``gate``,
    ``baseline``, ``round`` up to ``rounds`` times, ``final``). A predefined one or a request's own; the host
    runner compiles it into a ``StepGraph``.
    """

    id: Identifier
    version: int = Field(ge=1)
    title: Text
    description: Text
    aliases: list[str] = []
    optional_roles: list[Role] = []  # roles the planner accepts but does not require; a step may read one only as a held-out role to exclude
    settings: Object = {}  # the request block's settings: JSON Schema properties, or {$type: <type>}
    required_settings: list[str] = []
    gate: list[Step] = []
    baseline: list[Step]
    round: list[Step]
    rounds: Rounds
    round_failures: Optional[RoundFailures] = None  # failed rounds tolerated before the run fails
    final: list[Step] = []
    stops: list[StopReason] = []  # the stop reasons it can end with, for readers and the catalog


class WorkflowRef(Document):
    """How a run spec names the workflow it runs. The checksum is the identity: ``sha256`` is the digest of
    the config (canonical JSON). A predefined workflow resolves from the runner's own files and must
    match; a custom config is stored once, in the plan's goal (its request's ``workflow``). The planner
    pins it in the ``RunSpec``; the
    runner resolves the workflow by it before compiling.
    """

    id: Identifier
    version: int = Field(ge=1)
    sha256: Sha256
    source: WorkflowSource
