# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fingerprints: whether two steps do the same work.

A saved result is used again when nothing that made it has changed: the card's task with its image, the
settings, the inputs and the number of GPUs. Where a file is does not count, only what is in it, so an
artifact is compared by its checksum and never by its address.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.validation import digest
from khai.core.workflow.files import LockedStep
from khai.core.workflow.names import StepType
from khai.core.workflow.references import fill_known
from khai.harness.workflow.objects import is_artifact


def content(value: Any) -> Any:
    """``value`` without the addresses of its artifacts."""
    if isinstance(value, Mapping):
        skipped = "uri" if is_artifact(value) else None
        return {name: content(child) for name, child in value.items() if name != skipped}
    if isinstance(value, (list, tuple)):
        return [content(child) for child in value]
    return value


def step_fingerprint(
    step: LockedStep, inputs: Mapping[str, Any], settings: Mapping[str, Any], loop: Mapping[str, Any]
) -> str:
    """The fingerprint of one try's work. ``runtime`` settings are no part of it, because they cannot change
    the result. The skill's files are, when they are what runs: the scripts beside a ``command:`` and the
    instructions of an agent step."""
    task = fill_known(step.task, {"inputs": inputs, "with": settings, "loop": loop})
    own_files = step.type is StepType.AGENT or "command" in step.task
    return digest(
        {
            "uses": step.uses,
            "task": content(task),
            "outputs": step.outputs,
            "inputs": content(inputs),
            "with": content(settings),
            "gpus": step.gpus,
            "skill": step.skill["fingerprint"] if own_files else None,
        }
    )


__all__ = ["content", "step_fingerprint"]
