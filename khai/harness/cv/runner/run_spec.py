# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One revision's run spec: one gear's run of one teacher (``khai.core.cv.schema.RunSpec``: its
workflow and settings, binding, starting checkpoint, staged datasets, KPI, scoring and budget), turned
into the runner's step graph and run.

Division of work (SDD A.4; "the plan decides what may run, the runner decides which allowed step comes
next"): the CV agent's fine-tune loop owns the plan and its revisions and starts one gear session per
teacher; the session stages the data and runs the revision's spec here. The runner turns the spec into
steps (compiling its workflow config, ``khai.core/cv/workflows/<id>.yaml``), executes them as Jobs
through the ExecutionPort with crash-safe receipts (``engine``, ``operations``), decides each round
from the observations (``decisions``) and reports events and a RunResult (``results``). DEFT lays out
all allowed rounds when the run starts and the policies decide at run time (routing, KPI stop, pool
exhausted, no candidates, no gain for ``decisions.no_gain_patience`` rounds in a row, the loop's time
used up, needs review), so a round can end the loop early.

``localize`` re-points a run spec's artifact references at the locally cached copies; ``bind_model``
binds its model from the khai.core catalog.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.schema import RunSpec
from khai.core.cv.schema.request import Decisions
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    FINAL_BENCHMARK_STEP,
    ErrorCode,
    FinalCheckpoint,
    Role,
    operation_component,
)
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.models import EVALUATE_OPERATION, BindingRequest, ModelBinding
from khai.harness.cv.runner.cache import is_reference
from khai.harness.cv.runner.compose import register_model
from khai.harness.cv.runner.engine import RunLimits
from khai.harness.cv.runner.steps import BoundRunner, RunInputs
from khai.harness.cv.runner.workflows import WorkflowSources, build, for_spec

NO_GAIN_PATIENCE = "no_gain_patience"  # the run's decisions field


@dataclass(frozen=True)
class Evaluation:
    """What one sealed evaluation scores: a checkpoint on a dataset, with the plan's task scoring
    options (identical for every candidate).
    """

    checkpoint: Any
    dataset: Any
    scoring: Any = None


def evaluation_request(evaluation: Evaluation, role: str) -> dict[str, Any]:
    """The request of one evaluate step on the dataset of ``role``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": evaluation.checkpoint,
        "dataset": evaluation.dataset,
        "dataset_role": role,
        **({"scoring": evaluation.scoring} if evaluation.scoring is not None else {}),
    }


def localize(value: Any, objects: str | Path) -> Any:
    """Re-point every artifact reference to ``objects/<sha256>`` when that object is cached locally."""
    if is_reference(value):
        local = Path(objects) / value["sha256"]
        return {**value, "uri": local.resolve().as_uri()} if local.is_file() else value
    if isinstance(value, dict):
        return {k: localize(v, objects) for k, v in value.items()}
    if isinstance(value, list):
        return [localize(v, objects) for v in value]
    return value


def bind_model(
    registry: Any, spec: Mapping[str, Any], packs: Mapping[str, str] | None = None
) -> ModelBinding:
    """Bind the run spec's model and register its operations. The pack is the spec's
    (``model.pack``), a research pack from ``packs`` by model id, or the image's built-in copy.
    """
    model = spec.get("model") or {}
    model_id = model.get("id") or spec["binding"]
    pack = model.get("pack") or (packs or {}).get(model_id)
    return register_model(registry, BindingRequest(model_id, pack, model.get("config", {})))


def run_graph(
    bound: BoundRunner, spec: Mapping[str, Any], sources: WorkflowSources = WorkflowSources()
) -> dict[str, Any]:
    """The validated step graph for one run spec (``workflows.build``; fails ``invalid_run_spec`` when
    the spec breaks its contract). Deterministic: same spec + binding -> same graph.

    ``sources.configs``: the plan's custom workflow configs, from its request (sha256 -> config);
    needed only for custom workflows.
    """
    try:
        RunSpec.check(spec, "run spec")
    except ValueError as error:
        fail(ErrorCode.INVALID_RUN_SPEC, str(error))
    inputs = RunInputs(
        spec["workflow"],
        spec.get("checkpoint"),
        spec.get("datasets") or {},
        Decisions.parse(spec.get("decisions") or {}).answerer,
        spec.get("kpi"),
        (spec.get("scoring") or {}).get(
            bound.binding.profile if bound.binding is not None else None
        ),
        deepcopy(spec.get("settings", {})),
        no_gain_patience(spec.get("decisions") or {}),
        spec.get("methods"),
        spec.get("config"),
        spec.get("inputs") or {},
        spec.get("evidence") or (),
    )
    return build(
        bound, inputs, for_spec(spec, bound.runner.defaults, sources.workflows, sources.configs)
    )


def benchmark_graph(bound: BoundRunner, evaluations: Mapping[str, Evaluation]) -> dict[str, Any]:
    """The sealed evaluations on the benchmark (test) role (D88; their Jobs run in stage
    ``final_benchmark``), one per checkpoint (``evaluations``: by ``vocab.FinalCheckpoint``; the
    winner's step is ``final_benchmark``, another's ``final_benchmark_<label>``). Not a workflow: whoever
    owns the plan runs it once per plan.
    """
    component = operation_component(EVALUATE_OPERATION, bound.binding.model)
    steps = [
        {
            "id": FINAL_BENCHMARK_STEP
            if label == FinalCheckpoint.WINNER
            else f"{FINAL_BENCHMARK_STEP}_{label}",
            "component": component,
            "version": COMPONENT_VERSION,
            "input": evaluation_request(evaluation, Role.BENCHMARK),
        }
        for label, evaluation in evaluations.items()
    ]
    graph = {"schema_version": SCHEMA_VERSION, "steps": steps}
    bound.runner.validate(graph)
    return graph


def no_gain_patience(decisions: Mapping[str, Any]) -> int:
    """How many rounds in a row may end without a kept checkpoint before the loop stops
    (``decisions.no_gain_patience``; 1 when left out: the first such round stops it). Fails
    ``invalid_run_spec`` unless it is a positive integer.
    """
    patience = decisions.get(NO_GAIN_PATIENCE, 1)
    if type(patience) is not int or patience < 1:
        fail(
            ErrorCode.INVALID_RUN_SPEC,
            f"decisions.{NO_GAIN_PATIENCE} must be a positive integer, not {patience!r}",
        )
    return patience


def run_key(spec: Mapping[str, Any]) -> str:
    """The idempotency key of the one run a plan revision has."""
    return f"{spec['plan_id']}.r{spec['revision']}"


def run_revision(
    bound: BoundRunner, spec: Mapping[str, Any], sources: WorkflowSources = WorkflowSources()
) -> dict[str, Any]:
    """Create the one run of the revision's ``spec``, or find it when it exists (keyed by plan and
    revision), and advance it in the foreground. Returns the run record. The spec's
    ``budget.wall_clock_s`` (the teacher's wall time) bounds the run's loop: after it, no new round
    starts. ``sources``: where the spec's workflow comes from (``run_graph``); a custom workflow's
    config, which the spec pins by ``workflow_ref``.
    """
    if spec.get("plan_id") is None or spec.get("revision") is None:
        fail(
            ErrorCode.INVALID_RUN_SPEC,
            "A revision's run spec names its plan_id and revision",
        )
    return bound.runner.resume(revision_run_id(bound, spec, sources))


def revision_run_id(
    bound: BoundRunner, spec: Mapping[str, Any], sources: WorkflowSources = WorkflowSources()
) -> str:
    """The id of the revision's one run (keyed by plan and revision), created when it does not exist."""
    limits = RunLimits(loop_seconds=(spec.get("budget") or {}).get("wall_clock_s"))
    return bound.runner.create(run_graph(bound, spec, sources), limits, idempotency_key=run_key(spec))


__all__ = [
    "Evaluation",
    "benchmark_graph",
    "bind_model",
    "evaluation_request",
    "localize",
    "revision_run_id",
    "run_graph",
    "run_key",
    "run_revision",
]
