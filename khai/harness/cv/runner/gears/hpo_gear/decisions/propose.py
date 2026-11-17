# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``trial-proposer`` component: the default trial first, then ``random`` re-draws (deduplicated,
host-validated, up to ``sample_attempts``) or the ``grid`` point of the trial's index.
"""

from khai.core.cv.config.models import loader
from khai.core.cv.config.tuning import trial_config
from khai.core.cv.vocab import HpoMethod
from khai.harness.cv.runner.gears.hpo_gear.decisions.sampler import (
    check_values,
    draw,
    grid_at,
)


def _validate(request, values):
    """The proposal as a full config: the built-in model's ``ExperimentConfig`` when the request's
    model is one (cross-field validators run); otherwise the space's own types and bounds.
    """
    if request["model"] in loader.model_ids():
        trial_config(request["model"], request["base_config"], values)
    else:
        check_values(request["space"], values)


def propose(request):
    """One trial's proposal. ``ValueError`` when no valid configuration is left (a tolerated failed
    round under the workflow's ``round_failures``).
    """
    trial, method = request["trial"], request["method"]
    if request["default_first"] and trial == 1:
        return {"trial": trial, "hyperparameters": {}, "default": True, "attempts": 1}
    tried = {tuple(sorted((h.get("hyperparameters") or {}).items())) for h in request["history"]}
    if method == HpoMethod.GRID:
        index = trial - 1 - (1 if request["default_first"] else 0)
        values = grid_at(request["space"], request["grid_points"], index)
        _validate(request, values)
        return {"trial": trial, "hyperparameters": values, "default": False, "attempts": 1}
    for attempt in range(1, request["sample_attempts"] + 1):
        values = draw(request["space"], request["seed"], trial, attempt)
        if tuple(sorted(values.items())) in tried:
            continue
        try:
            _validate(request, values)
        except ValueError:
            continue
        return {"trial": trial, "hyperparameters": values, "default": False, "attempts": attempt}
    raise ValueError(
        f"No valid proposal for trial {trial} in {request['sample_attempts']} attempts"
    )
