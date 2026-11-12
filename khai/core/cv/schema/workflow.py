# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow configs (``khai.cv.workflow.v1``): configuration, not code.

A workflow is one run's loop, of one gear: an optional ``gate``, a ``baseline`` once, then up to
``rounds`` repetitions of ``round``, and ``final`` steps that close the loop. A stop in the gate ends the
run; a stop in the baseline or a round ends the rounds and the final steps still run. Each entry names a
step type from ``khai/core/cv/workflows/data/steps.yaml`` and sets its options; ``{$setting: name}`` binds an
option to a workflow setting so a request tunes steps without a new workflow. Steps pass results
through slots; a config is valid only if every slot a step needs was given earlier.

Validation (``Workflow.check(config)``): the shape, then every step against the catalog, setting references
and slot wiring. The predefined configs are ``khai/core/cv/workflows/<id>.yaml``.
"""

from collections.abc import Mapping
from typing import Any, Optional, Union

from pydantic import Field

from khai.core.cv.schema.common import Document, Identifier, Object, Sha256, Text
from khai.core.cv.vocab import Precision, Role, Runtime, SearchMethod, StopReason, WorkflowSource

SETTING_KEY = "$setting"  # the one key of a setting reference


class SettingRef(Document):
    """``{$setting: name}``: the value of a workflow setting (or its default)."""

    setting: Text = Field(alias=SETTING_KEY)


class Deployment(Document):
    """Where the deployable model runs (a request's ``deployment`` block); latency / memory limits are KPI
    guards.
    """

    device: Text
    runtime: Runtime
    precision: Optional[Precision] = None
    batch: Optional[int] = Field(None, ge=1)


class SearchSpace(Document):
    """What the NAS controller may search. ``catalog``: ``candidates`` (catalog model / variant ids; default:
    the smaller members of the teacher's family). ``weight_sharing`` / ``agentic`` need ``experimental:
    true``.
    """

    method: SearchMethod
    candidates: Optional[list[Text]] = None
    options: Optional[Object] = None
    experimental: Optional[bool] = None


class SelectionPolicy(Document):
    """How mining picks pool samples near the failures (embedding neighbours in one pinned space).
    ``embedding_space`` left out: the one space the proxy and the pool rows carry, pinned when the plan is
    compiled.
    """

    embedding_space: Optional[Text] = None
    top_k: int = Field(ge=1)
    max_samples: int = Field(ge=1)
    similarity_threshold: float = Field(ge=-1, le=1)


class Step(Document):
    """One entry of a section: a catalog step type, an optional id, and its options (checked against the
    catalog).
    """

    model_config = {"extra": "allow"}
    step: Text
    id: Optional[Identifier] = None


Rounds = Union[int, SettingRef]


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
    optional_roles: list[Role] = []  # accepted by the planner, not read by the steps
    settings: Object = {}  # the request block's settings: JSON Schema properties, or {$type: <type>}
    required_settings: list[str] = []
    gate: list[Step] = []
    baseline: list[Step]
    round: list[Step]
    rounds: Rounds
    final: list[Step] = []
    stops: list[StopReason] = []  # the stop reasons it can end with, for readers and the catalog

    @classmethod
    def check(cls, value: Mapping[str, Any], name: str | None = None) -> Mapping[str, Any]:
        """The shape, then the catalog rules (``khai.core.cv.workflows.definitions.check_workflow``)."""
        super().check(value, name)
        from khai.core.cv.workflows.definitions import check_workflow

        check_workflow(value)
        return value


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
