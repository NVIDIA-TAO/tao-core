# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HPO-gear step builders (khai-core ``cv/workflows/steps/hpo_gear.yaml``): ``propose_trial`` calls the
trial proposer with the resolved search space, the method and the finished trials, and gives the
``hyperparameters`` slot to the round's train step.
"""


from khai.core.cv.config.tuning import default_space, merge_space
from khai.core.cv.schema.workflow import HyperparameterSpace
from khai.core.cv.vocab import ComponentId, ErrorCode, HpoMethod, Operation, Slot
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.gears.hpo_gear.decisions.sampler import grid_size


def _null_ref(step_id, *path):
    """An ``output_of`` reference that resolves to ``null`` when the step has no result."""
    ref = output_of(step_id, *path)
    ref["else"] = None
    return ref


def prepare_propose_trial(plan, options):
    """Resolve the run's search space before any Job: the model's default space (from its manifest
    ``config_schema``) with the workflow's ``space`` changes applied. ``invalid_settings`` when the
    space is invalid, when a grid cannot fill the trials, or when the workflow also fixes the
    epochs a searched path would tune.
    """
    schema = (plan.binding.spec.manifest or {}).get("config_schema")
    if not schema:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"The bound model {plan.binding.model} declares no config_schema to search",
            remediation="Run HPO with a model whose manifest carries a config_schema",
        )
    try:
        space = default_space(schema)
        if options.get("space") is not None:
            space = merge_space(space, HyperparameterSpace.model_validate(options["space"]), schema)
    except ValueError as error:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"Invalid search space: {error}",
            remediation=(
                "Fix the workflow's space setting (paths, bounds and the model's"
                " own field types)"
            ),
        )
    tuned_epochs = any(
        step_type == Operation.TRAIN
        and opts.get("tuning") is not None
        and opts.get("epochs") is not None
        for step_type, opts in plan.step_options
    )
    if tuned_epochs and any(
        path.rsplit(".", 1)[-1] in ("epochs", "num_epochs") for path in space.params
    ):
        fail(
            ErrorCode.INVALID_SETTINGS,
            "The workflow fixes train epochs while the search space also tunes them",
            remediation="Drop the workflow's epochs setting or remove the epochs param from the space",
        )
    hpo = plan.defaults["runner"]["hpo"]
    if options.get("method") == HpoMethod.GRID:
        points = grid_size(
            space.model_dump(mode="json", exclude_unset=True, exclude_none=True),
            space.grid_points or hpo["grid_points"],
        )
        needed = plan.rounds - (1 if options.get("default_first", True) else 0)
        if points < needed:
            fail(
                ErrorCode.INVALID_SETTINGS,
                f"A grid of {points} configurations cannot fill {needed} trials",
                remediation="Widen the space, raise grid_points or lower the trials setting",
            )
    plan.hpo_space = space


def propose_trial(plan, step_id, options):
    """Propose this round's configuration: the resolved space, method and seed, plus the finished
    trials (``history``) so the sampler never repeats a configuration.
    """
    if plan.round > 1:
        plan.trial_history.append(
            {
                "hyperparameters": _null_ref(
                    plan.sources[Slot.HYPERPARAMETERS], "hyperparameters"
                ),
                "evaluation": _null_ref(plan.sources[Slot.EVALUATION]),
            }
        )
    space, hpo = plan.hpo_space, plan.defaults["runner"]["hpo"]
    plan.add(
        step_id,
        (
            ComponentId.TRIAL_PROPOSER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "space": space.model_dump(mode="json", exclude_unset=True, exclude_none=True),
                "method": options["method"],
                "seed": options["seed"],
                "trial": plan.round,
                "trials": plan.rounds,
                "default_first": options["default_first"],
                "base_config": plan.binding.config,
                "grid_points": space.grid_points or hpo["grid_points"],
                "sample_attempts": space.sample_attempts or hpo["sample_attempts"],
                "history": list(plan.trial_history),
            },
        ),
    )
    plan.give(Slot.HYPERPARAMETERS, step_id, "hyperparameters")
