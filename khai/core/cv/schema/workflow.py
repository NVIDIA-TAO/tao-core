# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow configs (``khai.cv.workflow.v1``): configuration, not code.

A workflow is one run's loop, of one gear: an optional ``gate``, a ``baseline`` once, then up to
``rounds`` repetitions of ``round``, and ``final`` steps that close the loop. A stop in the gate ends the
run; a stop in the baseline or a round ends the rounds and the final steps still run. Each entry names a
step type from the installed gear declarations and sets its options; ``{$setting: name}`` binds an
option to a workflow setting so a request tunes steps without a new workflow. Steps pass results
through slots; a config is valid only if every slot a step needs was given earlier.

Validation: ``Workflow.check(config)`` validates the shape; the catalog rules (step types, options,
setting references, slot wiring) are ``khai.core.cv.workflows.validate.check_workflow``, which the
workflows layer calls after the shape check — schema cannot import the catalog without a cycle. The
predefined configs are the installed declarations' ``workflows`` (the gears ship them).
``SettingRef``, ``Deployment`` and ``SearchSpace`` live in ``schema.common`` —
the step catalog names them without importing this module.
"""

from collections.abc import Mapping
from typing import Any, Optional, Union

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
    "SETTING_KEY",
    "SettingRef",
    "Step",
    "Workflow",
    "WorkflowRef",
    "is_single_step",
    "single_step_config",
    "single_step_id",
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
    # roles the planner accepts but does not require; a step may read one only as a held-out role to exclude
    optional_roles: list[Role] = []
    settings: Object = {}  # the request block's settings: JSON Schema properties, or {$type: <type>}
    required_settings: list[str] = []
    gate: list[Step] = []
    baseline: list[Step]
    round: list[Step]
    rounds: Rounds
    round_failures: Optional[RoundFailures] = None  # failed rounds tolerated before the run fails
    final: list[Step] = []
    stops: list[StopReason] = []  # the stop reasons it can end with, for readers and the catalog
    result: Optional[Text] = None  # the decision component that gives the stage result of an ended run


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


def is_single_step(reference: Any) -> bool:
    """Whether ``reference`` is the single-step request form ``{"step": ..., "options": {...}}`` —
    a mapping with a ``step`` and no ``id`` (a workflow config always names its ``id``).
    """
    return isinstance(reference, Mapping) and "step" in reference and "id" not in reference


def single_step_id(step: str) -> str:
    """The id of the workflow a single-step request expands to (``step_<step type>``)."""
    return f"step_{step}"


def single_step_config(reference: Mapping[str, Any]) -> dict[str, Any]:
    """The ``khai.cv.workflow.v1`` config a single-step request expands to: empty ``baseline`` and
    ``round``, ``rounds: 0``, the step alone in ``final`` with its ``options``. ``ValueError`` for a
    form other than ``{"step", "options"}``.
    """
    extra = set(reference) - {"step", "options"}
    if extra:
        raise ValueError(f"A single-step request takes only step and options, not {sorted(extra)}")
    options = reference.get("options") or {}
    if not isinstance(options, Mapping):
        raise ValueError("A single-step request's options must be a mapping")
    step = reference["step"]
    return {
        "id": single_step_id(str(step)),
        "version": 1,
        "title": f"Single step: {step}",
        "description": f"Run the {step} step alone.",
        "baseline": [],
        "round": [],
        "rounds": 0,
        "final": [{"step": step, **options}],
    }
