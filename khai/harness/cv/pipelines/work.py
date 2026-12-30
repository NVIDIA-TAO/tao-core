# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a plan for a pipeline is to do, read from its draft or from the approved plan."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.errors import SchemaVersionError
from khai.core.workflow.names import StepType
from khai.harness.cv.plan.spec import IMAGES

SPEC_VERSION = 2  # of ``Plan.spec`` for a pipeline. In version 1, a pipeline also had a ``version``
PIPELINE = "pipeline"  # the field that a request, a draft and a plan for a pipeline have, and no other
QUESTIONS, FILES = "questions", "files"
COMPOSED = "composed"  # in the constraints of a plan whose supervisor writes the workflow file


@dataclass(frozen=True)
class PipelineWork:
    """The work of one plan. ``request``: the request with everything filled in. ``pipeline``: the pipeline as
    the user has approved it: its ``name``, ``description`` and ``fingerprint``, and the names of
    its ``questions``. ``files``: how the plan pins the files among the answers (``Answers.files``).
    ``constraints``: the limits and the steps, as the proposal shows them. For a composed pipeline the steps
    are its step cards."""

    request: Mapping[str, Any]
    pipeline: Mapping[str, Any]
    files: Mapping[str, Mapping[str, Any]]
    constraints: Mapping[str, Any]

    @classmethod
    def of_draft(cls, draft: Mapping[str, Any]) -> "PipelineWork":
        """The work that a draft or a proposal asks for."""
        constraints = draft["summary"]["execution_constraints"]
        return cls(draft["task"], draft[PIPELINE], draft[FILES], constraints)

    @classmethod
    def of_plan(cls, spec: Mapping[str, Any]) -> "PipelineWork":
        """The work of an approved plan. ``SchemaVersionError`` for one that a newer KHAI has written."""
        version = spec["schema_version"]
        if version > SPEC_VERSION:
            raise SchemaVersionError(
                "unsupported_schema_version",
                f"A newer KHAI has written the plan {spec['plan_id']} (version {version}, this one reads"
                f" {SPEC_VERSION})",
            )
        return cls(spec["source_task"], spec[PIPELINE], spec[FILES], spec["execution_constraints"])

    @property
    def name(self) -> str:
        """The name of the pipeline."""
        return self.pipeline["name"]

    @property
    def is_composed(self) -> bool:
        """Whether the plan supervisor writes the workflow file."""
        return bool(self.constraints.get(COMPOSED))

    @property
    def answers(self) -> dict[str, Any]:
        """The answer to each question by its whole name, such as ``data.images``; None: it stays open."""
        found = {}
        for question in self.pipeline[QUESTIONS]:
            group, _, inner = question.partition(".")
            value = (self.request.get("values") or {}).get(group)
            found[question] = (value or {}).get(inner) if inner else value
        return found

    @property
    def gpus(self) -> int:
        """How many GPUs a step with ``gpu: plan`` gets; 0: no step uses one."""
        return self.constraints["budget"]["gpu_count"]

    @property
    def on_workers(self) -> list[str]:
        """The steps that a worker does: the programs, and the agents whose scripts get a GPU."""
        steps = self.constraints["steps"].items()
        return [name for name, one in steps if one["type"] == StepType.DOCKER.value or one["gpus"]]

    @property
    def gpu_limit(self) -> int | None:
        """How many GPUs the steps may have at the same time, as the user has said it; None: they have not."""
        devices = self.request.get("gpu_devices")
        return len(devices) if devices else self.request.get("gpu_count")


__all__ = ["COMPOSED", "FILES", "IMAGES", "PIPELINE", "PipelineWork", "QUESTIONS", "SPEC_VERSION"]
