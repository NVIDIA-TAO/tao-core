# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV runner: runs one gear session (one gear's run of one teacher) on the harness host. It stages the
request's data, lays out the workflow's steps, runs them through components and decides from numbers;
every step that touches data or a model is one Job through ComputeController (``operations``), run by
khai.op in the operation container (the harness decides, khai.op computes).

One role per folder:

* ``workflows/``   a workflow config (one loop: gate, baseline, rounds, final) → the step graph
* ``steps/``       how a step type becomes Jobs: its declared ``build`` list (``build``) or its
                   gear's ``layout`` decision (``layout``), on the plan of ``plan``; and the
                   engine's own decisions: the KPI & Config checker (``checker``), keep-best
                   (``keep_best``), decision parking (``parking``)
* ``decisions``    a gear's decision as a component: one ``decide`` Job in the gear's image
* ``engine/``      ``Runner``: runs a graph through registered components, with receipts, recovery and
                   control
* ``operations``   the one place work becomes a Job: submit, reconcile, poll, cancel, collect; the
                   gear site (``cv/site/site.py``) runs each Job on the worker through
                   ComputeController
* ``compose``      the composition root: every component a graph can name (Jobs, the engine's own
                   decisions and what the installed gear documents declare)
* entry points     ``staging``: the request's data staged and checked before the first Job;
                   ``run_spec``: a revision's run spec into its graph and run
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
from khai.harness.cv.runner.run_spec import benchmark_graph
from khai.harness.cv.runner.steps.checker import Comparator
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
