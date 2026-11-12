# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data-gear step builders (``gear: data`` in khai.core ``workflows/data/steps.yaml``): each turns one
configured step into a component call, reading and giving named slots. They build requests; the work is
khai.cv's and the decisions are ``runner/decisions``.

* ``evaluate``, ``predict``, ``train``   the bound model's operations (``khai-op``); a train step
                                        on mined samples trains on every iteration's selection
* ``analyze``                           the task's gap analyzer on saved predictions
* ``check_pool``, ``mine``              pool check and mining with the site's method (Jobs; the
                                        work is khai.cv's)
* ``route``, ``keep_best``, ``check``   runner decisions (``decisions/data_gear/routing``,
                                        ``decisions/common/checkpoints``, ``decisions/common/checker``:
                                        the KPI & Config checker picks the next branch); ``route``
                                        first settles the iteration's settings
* ``augment``, ``generate``,            the other routing paths and the enrichment of each path's
  ``auto_label``, ``verify``            output: not built yet, so building a workflow that uses them
                                        fails (``not_implemented``)
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    Answerer,
    ComponentId,
    ErrorCode,
    Operation,
    RoutingStatus,
    Slot,
    StopCause,
    operation_component,
)
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.runner.decisions.common.checker import CHECKER, branch_stops, kpi_stop
from khai.harness.cv.runner.decisions.data_gear.iteration import SETTINGS_COMPONENT
from khai.harness.cv.runner.engine import output_of, stop_when
from khai.harness.cv.runner.mining import has_prompts, hybrid_params, is_hybrid, mining_method
from khai.harness.cv.runner.selections import ACCUMULATE_COMPONENT
from khai.harness.cv.runner.steps.base import not_built


@dataclass(frozen=True)
class Evaluation:
    """What one evaluate step scores: a checkpoint on a dataset, with the plan's task scoring options
    (identical for every candidate).
    """

    checkpoint: Any
    dataset: Any
    scoring: Any = None


def evaluation_request(evaluation, role):
    """The request of one evaluate step on the dataset of ``role``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": evaluation.checkpoint,
        "dataset": evaluation.dataset,
        "dataset_role": role,
        **({"scoring": evaluation.scoring} if evaluation.scoring is not None else {}),
    }


def evaluate(plan, step_id, options):
    """Evaluate a checkpoint on a role; stop at the KPI when ``stop_at_kpi``."""
    stop = kpi_stop(plan.kpi) if options["stop_at_kpi"] else []
    plan.add(
        step_id,
        (
            operation_component(Operation.EVALUATE, plan.binding.model),
            evaluation_request(
                Evaluation(plan.slots[options["of"]], plan.dataset(options["role"]), plan.scoring),
                options["role"],
            ),
        ),
        stop,
    )
    plan.give(Slot.EVALUATION, step_id)


def predict(plan, step_id, options):
    """Save the bound model's predictions of a checkpoint on a role."""
    plan.add(
        step_id,
        (
            operation_component(Operation.PREDICT, plan.binding.model),
            {
                "schema_version": SCHEMA_VERSION,
                "checkpoint": plan.slots[options["of"]],
                "dataset": plan.dataset(options["role"]),
                **({"scoring": plan.scoring} if plan.scoring is not None else {}),
            },
        ),
    )
    plan.give(Slot.ANALYSIS_REQUEST, step_id, "analysis_request")


def prepare_train(plan, options):
    """Check the bound model trains as configured (epochs per experiment only where it supports them)."""
    binding = plan.binding
    if Operation.TRAIN not in binding.spec.operations:
        raise ValueError(f"Model {binding.model} does not implement train")
    if options.get("epochs") is not None and not binding.spec.supports_epochs:
        raise ValueError(
            f"Model {binding.model} does not support per-experiment epochs; "
            "configure them in its binding"
        )


def train(plan, step_id, options):
    """Train from the checkpoint slot on a role, or on every sample mined so far (this iteration's
    selection joined with the earlier ones by an accumulate step).
    """
    request = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": plan.slots[Slot.CHECKPOINT],
        "validation": plan.dataset(options["validate_on"]),
        **_epochs(plan, options),
    }
    if options["data"] == Slot.SELECTION:
        request.update(
            pool=plan.dataset(options["pool"]), selection=_accumulated(plan, f"{step_id}_accumulate")
        )
    else:
        request.update(training=plan.dataset(options["data"]))
    plan.add(step_id, (operation_component(Operation.TRAIN, plan.binding.model), request))
    plan.give(Slot.CANDIDATE, step_id, "checkpoint")
    if options["data"] == Slot.SELECTION:  # the new samples only: earlier ones are listed already
        selection = plan.slots[Slot.SELECTION]
        plan.trained.append(output_of(selection["$from"], *selection["path"], "sample_ids"))


ACCUMULATED_SLOT = "accumulated_selection"  # every sample mined so far (the harness's own slot)


def _accumulated(plan, step_id):
    """Add the step that joins the earlier iterations' selections with this one's
    (``runner/selections``); the reference to the joined selection.
    """
    request = {
        "schema_version": SCHEMA_VERSION,
        "previous": plan.slots.get(ACCUMULATED_SLOT),
        "selection": plan.slots[Slot.SELECTION],
    }
    plan.add(step_id, (ACCUMULATE_COMPONENT, request))
    plan.slots[ACCUMULATED_SLOT] = output_of(step_id)
    return output_of(step_id)


def _epochs(plan, options):
    """The train request's ``epochs``: the iteration's settings when settled, else the workflow's."""
    if options.get("epochs") is None:
        return {}
    settings = plan.slots.get(SETTINGS_SLOT)
    return {"epochs": output_of(settings["$from"], "epochs") if settings else options["epochs"]}


def analyze(plan, step_id, options):
    """Run the task's gap analyzer on the saved predictions."""
    plan.add(step_id, (plan.binding.spec.analyzer, plan.slots[Slot.ANALYSIS_REQUEST]))
    plan.give(Slot.REPORT, step_id)


def check_pool(plan, step_id, options):
    """Check the mining pool, excluding what was already trained on."""
    plan.add(
        step_id,
        (
            ComponentId.POOL_CHECKER,
            {
                "schema_version": SCHEMA_VERSION,
                "pool": plan.dataset(options["pool"]),
                "exclude": list(plan.trained),
            },
        ),
        [stop_when(["count"], 0, StopCause.ANNOTATED_POOL_EXHAUSTED)],
    )


def routed_kinds(plan, options):
    """The failure kinds the route step routes without a decision: ``routed_kinds``, or every kind the
    task reports.
    """
    known = plan.binding.spec.failure_kinds
    chosen = options.get("routed_kinds")
    if chosen is None:
        return tuple(known)
    unknown = sorted(set(chosen) - set(known))
    if unknown:
        fail(
            ErrorCode.INVALID_WORKFLOW,
            f"routed_kinds names failure kinds the task does not report: {unknown}",
            remediation=f"Choose from {sorted(known)}",
        )
    return tuple(chosen)


SETTINGS_SLOT = "iteration_settings"  # the iteration's settings step (the harness's own slot)


def iteration_settings(plan, step_id, options):
    """Add the step that settles this iteration's mining params and epochs
    (``decisions/data_gear/iteration``); the reference to its mine ``configuration``.
    """
    previous = plan.slots.get(SETTINGS_SLOT)
    selection = plan.slots.get(Slot.SELECTION)
    evidence = {
        "report": plan.slots[Slot.REPORT],
        "evaluation": plan.slots.get(Slot.EVALUATION),
        "accepted": plan.slots.get(Slot.ACCEPTED),
        "kept": list(plan.kept),
        "selected": output_of(selection["$from"], *selection["path"], "count") if selection else None,
    }
    epochs = plan.settings.get("epochs") if plan.binding.spec.supports_epochs else None
    request = {
        "schema_version": SCHEMA_VERSION,
        "round": plan.round,
        "rounds": plan.rounds,
        "method": mining_method(plan.defaults),
        "configuration": _policy(plan, options),
        **({"epochs": epochs} if epochs is not None else {}),
        "previous": previous,
        "evidence": {key: value for key, value in evidence.items() if value is not None},
        "ask": plan.answerer != Answerer.POLICY,
    }
    plan.add(step_id, (SETTINGS_COMPONENT, request))
    plan.slots[SETTINGS_SLOT] = output_of(step_id)
    return output_of(step_id, "configuration")


def route(plan, step_id, options):
    """Route each failure kind: ``routed_kinds`` (every kind by default) to the mining path's fix; any
    other kind parks a ``routing`` decision (``ask``) or stops the loop. ``paths``: the fix each
    configured path applies (only mining is built). The mining fix uses the iteration's settings.
    """
    mining = {
        "component_id": _miner(plan),
        "version": COMPONENT_VERSION,
        "configuration": iteration_settings(plan, f"{step_id}_settings", options),
    }
    rules = {kind: deepcopy(mining) for kind in routed_kinds(plan, options)}
    component = ComponentId.FAILURE_ROUTER
    request = {
        "report": plan.slots[Slot.REPORT],
        "rules": rules,
        "paths": {Operation.MINE.value: mining},
        "ask": plan.answerer != Answerer.POLICY,
    }
    stops = [
        stop_when(["status"], RoutingStatus.NEEDS_REVIEW, StopCause.ROUTING_REQUIRES_REVIEW),
        stop_when(["status"], RoutingStatus.NO_ACTION, StopCause.NO_PROXY_FAILURES),
    ]
    plan.add(step_id, (component, request), stops)
    plan.give(Slot.ROUTING, step_id)


def prepare_mine(plan, options):
    """For the neighbour selector, every query and pool sample has an embedding in the policy's
    space, all of one dimension, before any job (checked by a ``check_embeddings`` Job, which reads
    the embeddings). ``hybrid_mining`` needs none.
    """
    if is_hybrid(plan.defaults):
        return
    plan.runner.operations.datasets().check_embeddings(
        (plan.dataset(options["query"]), plan.dataset(options["pool"])),
        options["policy"]["embedding_space"],
    )


def mine(plan, step_id, options):
    """Mine the pool near the routed failures with the site's mining method (``runner/mining``):
    the neighbour selector, or the bound model's ``mine`` from the accepted checkpoint; stop when
    nothing unused is left.
    """
    if is_hybrid(plan.defaults):
        seeds = {"checkpoint": plan.slots[Slot.CHECKPOINT]}
    else:
        seeds = {"report": plan.slots[Slot.REPORT], "routing": plan.slots[Slot.ROUTING]}
    plan.add(
        step_id,
        (
            _miner(plan),
            {
                "schema_version": SCHEMA_VERSION,
                **seeds,
                "proxy": plan.dataset(options["query"]),
                "pool": plan.dataset(options["pool"]),
                "heldout": [plan.dataset(role) for role in options["heldout"]],
                "configuration": _configuration(plan, options),
                "exclude": list(plan.trained),
            },
        ),
        [stop_when(["count"], 0, StopCause.NO_UNUSED_TRAINING_CANDIDATES)],
    )
    plan.give(Slot.SELECTION, step_id)


def _miner(plan):
    """The bound model's ``mine`` for ``hybrid_mining``, else the neighbour selector."""
    if is_hybrid(plan.defaults):
        return operation_component(Operation.MINE, plan.binding.model)
    return ComponentId.NEIGHBOR_SELECTOR


def _policy(plan, options):
    """The workflow's ``selection_policy``, or complete ``hybrid_mining`` params."""
    if is_hybrid(plan.defaults):
        return hybrid_params(plan.defaults, options["policy"], has_prompts(plan.binding.config))
    return options["policy"]


def _configuration(plan, options):
    """The iteration's settings when a route step settled them, else the workflow's."""
    settings = plan.slots.get(SETTINGS_SLOT)
    return output_of(settings["$from"], "configuration") if settings else _policy(plan, options)


def keep_best(plan, step_id, options):
    """Keep the better of the accepted and the candidate checkpoint."""
    plan.add(
        step_id,
        (
            ComponentId.CHECKPOINT_SELECTOR,
            {
                "schema_version": SCHEMA_VERSION,
                "previous": plan.slots[Slot.ACCEPTED],
                "candidate": plan.slots[Slot.EVALUATION],
                "kpi": plan.kpi,
            },
        ),
    )
    plan.give(Slot.CHECKPOINT, step_id, "checkpoint")
    plan.give(Slot.ACCEPTED, step_id, "evaluation")
    plan.kept.append(output_of(step_id, "accepted"))


def check(plan, step_id, options):
    """The KPI & Config checker on the latest evaluation: a verdict with a cause ends the run's
    loop (its branch is the run's outcome); ``data_gear`` without a cause lets the next round run.
    """
    progress = {
        "round": plan.round,
        "rounds": plan.rounds,
        "kept": list(plan.kept),
        "patience": plan.patience,
    }
    if Slot.SELECTION in plan.slots:
        selection = plan.slots[Slot.SELECTION]  # the round's latest selection (a step in the same round)
        progress["selected"] = output_of(selection["$from"], *selection["path"], "count")
    plan.add(
        step_id,
        (
            CHECKER,
            {
                "schema_version": SCHEMA_VERSION,
                "evaluation": plan.slots[Slot.EVALUATION],
                "kpi": plan.kpi,
                "progress": progress,
                "ask": plan.answerer != Answerer.POLICY,
                **(
                    {"deployment": options["deployment"]}
                    if options.get("deployment") is not None
                    else {}
                ),
            },
        ),
        branch_stops(),
    )


augment = not_built(
    "augment", "the mining & augmentation path needs augment.guided_augment and its component"
)
generate = not_built("generate", "the data generation path needs a qualified synthetic-data component")
auto_label = not_built("auto_label", "labelling each path's output needs a labeler component")
verify = not_built("verify", "VLM verification needs verify.vlm_verify and its component")
