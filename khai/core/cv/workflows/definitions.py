# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the predefined workflow configs of the installed declarations (``declarations().workflows()``)
and name them for requests. The settings and catalog rules they pass live in ``workflows.validate``;
its public names are re-exported here for callers that already import them from this module.

A workflow may use step types of other repos (one gear's steps beside the model's base steps,
or one gear's steps declared by two images). It is predefined only when every step type it uses
is declared; ``incomplete_workflows`` names the others and what they lack.
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from typing import Any

from khai.core.cv.vocab import Part
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import steps
from khai.core.cv.workflows.validate import (
    check_workflow,
    is_setting,  # noqa: F401 - re-exported for callers of this module
    resolve,  # noqa: F401 - re-exported for callers of this module
    settings_properties,  # noqa: F401 - re-exported for callers of this module
    settings_schema,  # noqa: F401 - re-exported for callers of this module
    typed_settings,  # noqa: F401 - re-exported for callers of this module
)

UNDECLARED_STEP = "a step type no image declares"  # what a workflow lacks for such a step


def undeclared_steps(config: Mapping[str, Any]) -> tuple[str, ...]:
    """The step types a workflow config uses that the installed step catalog does not declare,
    sorted.
    """
    used = {
        entry["step"]
        for part in Part
        for entry in config.get(part.value) or []
        if isinstance(entry, Mapping) and isinstance(entry.get("step"), str)
    }
    return tuple(sorted(used - set(steps())))


def incomplete_workflows() -> dict[str, tuple[str, ...]]:
    """The declared workflows that use a step type no installed declaration declares: id -> those
    step types. Such a workflow is not predefined — it cannot be checked or compiled until the
    repo that declares its missing step types is described too.
    """
    lacking = {}
    for workflow_id, config in declarations().workflows().items():
        missing = undeclared_steps(config)
        if missing:
            lacking[workflow_id] = missing
    return lacking


@lru_cache(maxsize=1)
def _predefined() -> dict[str, dict[str, Any]]:
    """The installed declarations' predefined workflow configs by id (``declarations().workflows()``)
    whose step types are all declared, each checked against the step catalog (``check_workflow``);
    read once per installed value.
    """
    workflows = {}
    for workflow_id, config in declarations().workflows().items():
        if undeclared_steps(config):
            continue
        check_workflow(config, f"workflow {workflow_id}")
        workflows[workflow_id] = config
    return workflows


def predefined_workflows() -> dict[str, dict[str, Any]]:
    """The predefined workflow configs, by id (validated; fresh copies)."""
    return deepcopy(_predefined())


def workflow_names() -> dict[str, str]:
    """Every predefined workflow id and alias -> its id (the names a request's settings block may use)."""
    return {name: key for key, config in _predefined().items() for name in (key, *config.get("aliases", []))}
