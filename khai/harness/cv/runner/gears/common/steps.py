# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Common step builders (khai.core ``cv/workflows/steps/common.yaml``): the steps every gear's
workflow may use. Each turns one configured step into a component call, reading and giving named
slots. They build requests; the work is khai.op's.

* ``evaluate``, ``predict``, ``train``   the bound model's operations (``khai-op``); a train step
                                        on mined samples trains on what its gear's
                                        ``selection_source`` returns
* ``keep_best``                         the keep-best checkpoint decision
                                        (``gears/common/decisions/checkpoints``)
"""

from dataclasses import dataclass
from typing import Any

from khai.core.cv.vocab import (
    ComponentId,
    Operation,
    Slot,
    operation_component,
)
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.gears.common.base import EMBEDDINGS_SLOT, SETTINGS_SLOT
from khai.harness.cv.runner.gears.common.decisions.checker import kpi_stop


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
    plan.slots.pop(EMBEDDINGS_SLOT, None)  # a prediction's analysis carries no embeddings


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
    """Train from the ``of`` slot (the checkpoint by default; ``start`` re-trains the revision's
    starting weights) on a role, or on every sample mined so far (this iteration's
    selection joined with the earlier ones by an accumulate step). ``tuning`` applies a trial's
    ``hyperparameters`` (flat dot path -> value).
    """
    request = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": plan.slots[options["of"]],
        "validation": plan.dataset(options["validate_on"]),
        **_epochs(plan, options),
        **(
            {"hyperparameters": plan.slots[options["tuning"]]}
            if options.get("tuning") is not None
            else {}
        ),
    }
    if options["data"] == Slot.SELECTION:
        request.update(
            pool=plan.dataset(options["pool"]), selection=_training_selection(plan, step_id)
        )
    else:
        request.update(training=plan.dataset(options["data"]))
    plan.add(step_id, (operation_component(Operation.TRAIN, plan.binding.model), request))
    plan.give(Slot.CANDIDATE, step_id, "checkpoint")
    if options["data"] == Slot.SELECTION:  # the new samples only: earlier ones are listed already
        selection = plan.slots[Slot.SELECTION]
        plan.trained.append(output_of(selection["$from"], *selection["path"], "sample_ids"))


def _training_selection(plan, step_id):
    """The selection to train on: the selection slot, or what the gear's ``selection_source``
    joins it with.
    """
    if plan.selection_source is None:
        return plan.slots[Slot.SELECTION]
    return plan.selection_source(plan, step_id)


def _epochs(plan, options):
    """The train request's ``epochs``: the iteration's settings when settled, else the workflow's."""
    if options.get("epochs") is None:
        return {}
    settings = plan.slots.get(SETTINGS_SLOT)
    return {"epochs": output_of(settings["$from"], "epochs") if settings else options["epochs"]}


def keep_best(plan, step_id, options):
    """Keep the better of the accepted and the candidate checkpoint; the next round analyzes the kept
    one's evaluation (its ``analysis_request`` and proxy embeddings), so the proxy is not scored again.
    """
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
    plan.give(Slot.ANALYSIS_REQUEST, step_id, "evaluation", "analysis_request")
    plan.give(EMBEDDINGS_SLOT, step_id, "evaluation", "embeddings")
    plan.kept.append(output_of(step_id, "accepted"))
