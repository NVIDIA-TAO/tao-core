# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV runner: runs one gear session (one gear's run of one teacher) on the harness host. It stages the
request's data, lays out the workflow's steps, runs them through components and decides from numbers;
every step that touches data or a model is one Job through ComputeController (``operations``), run by
khai.op in the operation container (the harness decides, khai.op computes).

One role per folder:

* ``workflows/``   a workflow config (one loop: gate, baseline, rounds, final) → the step graph
* ``steps/``       request builders, one per step type, in the file of its gear (``data_gear``,
                   ``model_gear``)
* ``decisions/``   the runner's rules, by gear: ``common`` (KPI, keep-best, root cause), ``data_gear``
                   (routing), ``model_gear`` (fit ladder, NAS controller)
* ``engine/``      ``Runner``: runs a graph through registered components, with receipts, recovery and
                   control
* ``operations``   the one place work becomes a Job: submit, reconcile, poll, cancel, collect; the
                   gear site (``cv/gear_session.py``) runs each Job on the worker through
                   ComputeController
* ``compose``      the composition root: every component a graph can name (Jobs + the runner's decisions)
* entry points     ``staging``: the request's data staged and checked before the first Job;
                   ``run_spec``: a revision's run spec into its graph and run; ``check``: the image check
* records          ``results`` (the RunResult), ``workspace`` (file-backed stores),
                   ``cache`` (artifacts)

The gateway's compute (the worker's ComputeController) arrives injected; the runner never
imports the planner, the apps or the integrations, and never numpy or torch.
"""

from khai.harness.cv.errors import DecisionAsk, DecisionRequired
from khai.harness.cv.registries.models import ModelBinding, ModelRegistry
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.registries.workflows import (
    Workflow,
    WorkflowRegistry,
    default_workflows,
)
from khai.harness.cv.runner.compose import (
    default_models,
    default_registry,
    register_model,
    register_operations,
)
from khai.harness.cv.runner.engine import (
    InvocationContext,
    RecoveryRequired,
    Resources,
    Runner,
    output_of,
)
from khai.harness.cv.runner.engine.components import (
    Component,
    ComponentDescriptor,
    ComponentRegistry,
)
from khai.harness.cv.runner.gears.common.decisions import Comparator
from khai.harness.cv.runner.run_spec import benchmark_graph
from khai.harness.cv.runner.workflows import build

__all__ = [
    "DecisionAsk",
    "DecisionRequired",
    "default_models",
    "default_registry",
    "register_model",
    "register_operations",
    "Component",
    "ComponentDescriptor",
    "ComponentRegistry",
    "ModelBinding",
    "ModelRegistry",
    "TaskRegistry",
    "default_tasks",
    "InvocationContext",
    "Runner",
    "RecoveryRequired",
    "Resources",
    "output_of",
    "Comparator",
    "Workflow",
    "WorkflowRegistry",
    "build",
    "default_workflows",
    "benchmark_graph",
]
