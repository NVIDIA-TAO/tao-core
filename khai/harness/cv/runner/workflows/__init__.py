# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiling workflows: configuration over the one runner loop (D56). The predefined configs are one YAML
file each in khai.core (``khai/core/cv/workflows/``); a run spec may name a custom one by
``workflow_ref``, whose config travels once in the plan's request and is compiled the same way.

    deft.yaml         data gear: evaluate, check -> [check pool, predict, analyze, route, mine, augment,
                      generate, auto_label, verify, train, evaluate, keep best, check] x rounds
    deft_mining.yaml  deft on its built path, mining the only fix (no augment, generate, auto_label,
                      verify); the default data-gear workflow (``planner.workflows.data_gear``)
    train.yaml        evaluate -> [train on the training set, evaluate, keep best] x 1
    evaluate.yaml     evaluate
    compress.yaml     model gear: gate (fit the teacher) · evaluate · [search, measure, distill, score,
                      pareto] x rounds · final (distill, fit, compile, score the student)

A workflow is one run's loop, of one gear: an optional ``gate``, a ``baseline`` once, up to ``rounds``
repetitions of ``round`` and ``final`` steps. A stop in the gate ends the run; a stop in the baseline or
a round ends the rounds and the final steps still run (the engine skips the rest). A config composes step
types from the catalog (``khai/core/cv/workflows/data/steps.yaml``) and binds their options to settings;
the step library (``khai.harness.cv.runner.steps``) builds each one. ``build`` is the one entry point: it
validates the settings against the config, checks the inputs once (checkpoint, dataset formats, role
separation, each step's own preconditions), then lays out the sections as the runner's step graph. No
workflow has code of its own.
"""

import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any

from khai.core.cv.vocab import ErrorCode, Part, Slot
from khai.core.validation import validate_json
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    options,
    resolve,
    resolve_ref,
)
from khai.harness.cv.runner.decisions.common import resolve_kpi
from khai.harness.cv.runner.steps import PREPARE, STEPS, StepPlan


def check_settings(workflow, settings):
    """Settings against the workflow's schema; integers must be integers (JSON Schema would accept 2.0
    or true). Fails ``invalid_settings``.
    """
    try:
        validate_json(settings, workflow.settings_schema())
    except ValueError as error:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"{workflow.id} settings: {error}",
            remediation=f"See the settings of {workflow.id}: khai-cv workflows",
        )
    for key, value in settings.items():
        if workflow.settings.get(key, {}).get("type") == "integer" and type(value) is not int:
            fail(ErrorCode.INVALID_SETTINGS, f"{workflow.id} setting {key} must be an integer")


def for_spec(spec, defaults, workflows=None, configs=None):
    """The registry a run spec's workflow resolves in, verified by the spec's ``workflow_ref``
    checksum.

    Predefined: the runner's own file, which must match the pinned checksum. Custom: its config from
    ``configs`` (the plan's workflow configs, from its request), checked like a predefined one. A spec
    without a ref (hand-written, research) runs the predefined workflow it names.
    """
    ref = spec.get("workflow_ref")
    if ref is None:
        return workflows or default_workflows()
    if ref["id"] != spec["workflow"]:
        fail(
            ErrorCode.WORKFLOW_MISMATCH,
            f"Run spec names workflow {spec['workflow']} but its ref is {ref['id']}",
        )
    return WorkflowRegistry([resolve_ref(ref, configs, workflows, defaults=defaults)])


@dataclass(frozen=True)
class WorkflowSources:
    """Where a run spec's workflow comes from: a registry (default: the predefined workflows) and the
    plan's custom workflow configs, from its request (sha256 -> config).
    """

    workflows: WorkflowRegistry | None = None
    configs: Mapping[str, Any] | None = None


ROUND_STEP = re.compile(r"^i(?P<number>[1-9][0-9]*)_")  # a round step's id: i<round>_<name>


def round_step_id(number: int, name: str) -> str:
    """The id of round ``number``'s step ``name`` in a run's graph."""
    return f"i{number}_{name}"


def _step_name(step: Mapping[str, Any]) -> str:
    """A step's id in the graph: its own ``id``, else its step type."""
    return step.get("id", step["step"])


def _round_step_name(number: int, step: Mapping[str, Any]) -> str:
    """A round step's id in the graph: its name, prefixed with its round."""
    return round_step_id(number, _step_name(step))


def round_of(step_id: str) -> int | None:
    """The round a graph step belongs to (``round_step_id``), or None outside the rounds."""
    match = ROUND_STEP.match(step_id)
    return int(match["number"]) if match else None


def build(bound, inputs, workflows=None):
    """The validated step graph of one workflow run (``bound``: ``steps.BoundRunner``; ``inputs``:
    ``steps.RunInputs``). Deterministic: same inputs -> same graph.

    Checks first, in order: the settings, the dataset roles (``missing_datasets``), the KPI, the cached
    checkpoint, one ``check_disjoint`` Job over the roles (so the runner needs an ExecutionPort) and each
    step's own preconditions (``steps.PREPARE``). Then each section is laid out with its part.
    """
    runner, binding = bound.runner, bound.binding
    workflow = (workflows or default_workflows()).get(inputs.workflow)
    settings, datasets, checkpoint = dict(inputs.settings or {}), inputs.datasets, inputs.checkpoint
    check_settings(workflow, settings)
    missing = set(workflow.dataset_roles) - set(datasets)
    if missing:
        fail(
            ErrorCode.MISSING_DATASETS,
            f"Workflow {workflow.id} requires dataset roles {sorted(missing)}",
        )
    roles = {role: ref for role, ref in datasets.items() if role in workflow.dataset_roles}

    kpi = resolve_kpi(binding, inputs.kpi)  # checked before any data is read
    runner.artifacts.path(checkpoint)
    if runner.operations is None:
        raise ValueError(
            "Building a workflow checks its datasets as a Job: compose the runner with an ExecutionPort"
        )
    # A worker reads the data
    snapshots = runner.operations.datasets().check_disjoint(roles, binding.format)
    plan = StepPlan(
        runner,
        binding,
        checkpoint=checkpoint,
        datasets=roles,
        kpi=kpi,
        scoring=inputs.scoring,
        snapshots=snapshots,
        answerer=inputs.answerer,
        defaults=runner.defaults,
        settings=settings,
        patience=inputs.patience,
    )
    for step in workflow.steps():  # each step's own preconditions, before any model job
        if step["step"] in PREPARE:
            PREPARE[step["step"]](plan, resolve(options(step), settings, workflow.settings))

    def lay_out(section, part, name):
        """Add ``section``'s steps to the graph in ``part``, each with the id ``name(step)``."""
        plan.part = part
        for step in section:
            STEPS[step["step"]](plan, name(step), resolve(options(step), settings, workflow.settings))

    plan.rounds = workflow.rounds(settings)
    lay_out(workflow.gate, Part.GATE, _step_name)
    lay_out(workflow.baseline, Part.BASELINE, _step_name)
    if Slot.EVALUATION in plan.slots:
        # After a baseline its evaluation is accepted
        plan.slots[Slot.ACCEPTED] = plan.slots[Slot.EVALUATION]
    for number in range(1, plan.rounds + 1):
        plan.round = number
        lay_out(workflow.round, Part.ROUND, partial(_round_step_name, number))
    lay_out(workflow.final, Part.FINAL, _step_name)
    graph = deepcopy({"schema_version": SCHEMA_VERSION, "steps": plan.steps})
    runner.validate(graph)
    return graph


__all__ = [
    "WorkflowSources",
    "build",
    "check_settings",
    "for_spec",
    "round_of",
    "round_step_id",
]
