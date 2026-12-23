# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's step library: how a step type of the installed declarations becomes Jobs. No rule
of a gear lives here: a step type carries a ``build`` list (``steps.build``) or names a ``layout``
decision (``steps.layout``: the gear's image returns the list while the graph is built), and a
gear's decisions are ``decide`` Jobs (``runner.decisions.RemoteDecision``). Beside the two
builders the package holds what the engine itself owns: the plan a builder writes to (``plan``),
the KPI & Config checker (``checker``), keep-best (``keep_best``) and decision parking
(``parking``).

``builder(step_type)`` has those two paths only. A step type whose declaration has neither (or
that no installed document declares) is not built: compiling a workflow that uses it fails
``not_implemented`` naming the step, before any Job runs.
"""

from khai.core.cv.workflows.steps import NOT_BUILT
from khai.core.cv.workflows.steps import steps as declared_steps
from khai.harness.cv.runner.steps import build, layout
from khai.harness.cv.runner.steps.plan import (
    BoundRunner,
    EndedRun,
    NoResult,
    RunInputs,
    StepPlan,
    not_built,
    not_built_reason,
)


def builder(step_type):
    """The builder of ``step_type``: its declaration's ``build`` list (``steps.build``) or its
    ``layout`` decision (``steps.layout``: the gear's image returns the list); a ``not_built``
    builder, which fails ``not_implemented`` naming the step, for a step type with neither.
    """
    declared = declared_steps().get(step_type)
    if declared is not None and declared.build is not None:
        return build.builder(step_type, declared)
    if declared is not None and declared.layout is not None:
        return layout.builder(step_type, declared)
    return not_built(step_type, NOT_BUILT)


__all__ = [
    "NOT_BUILT",
    "BoundRunner",
    "EndedRun",
    "NoResult",
    "RunInputs",
    "StepPlan",
    "builder",
    "not_built_reason",
]
