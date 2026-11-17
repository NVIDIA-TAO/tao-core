# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HPO gear: sequential hyperparameter search (the ``hpo`` workflow). ``propose_trial`` asks the
registered trial proposer for the next configuration and gives it to the round's train step as
``hyperparameters``; each trial trains the start checkpoint and the best is kept.
"""

from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, ComponentKind, Gear
from khai.harness.cv.runner.gears.hpo_gear.decisions import propose
from khai.harness.cv.runner.gears.hpo_gear.steps import prepare_propose_trial, propose_trial

GEAR = Gear.HPO_GEAR
STEPS = {"propose_trial": propose_trial}
PREPARE = {"propose_trial": prepare_propose_trial}
DEFAULTS = {}  # the hpo gear has no coded decision points


def register(registry) -> None:
    """Register the hpo gear's in-process component (the trial proposer)."""
    registry.register_function(
        ComponentDescriptor(
            id=ComponentId.TRIAL_PROPOSER,
            version=COMPONENT_VERSION,
            kind=ComponentKind.TRIAL_PROPOSER,
            description="Propose the next HPO trial's hyperparameters",
        ),
        propose,
    )


__all__ = ["DEFAULTS", "GEAR", "PREPARE", "STEPS", "register"]
