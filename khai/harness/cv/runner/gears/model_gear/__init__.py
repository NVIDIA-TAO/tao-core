# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model gear: the compression steps and the fit-ladder / NAS decisions (``steps``, ``decisions``),
and the deployment steps (``deploy``: check the deployment, score and compile the students), which
run as Jobs on the deploy worker and add no decisions."""

from khai.core.cv.vocab import DecisionPoint, Gear
from khai.harness.cv.runner.gears.model_gear.decisions.ladder import first_rung, recommend
from khai.harness.cv.runner.gears.model_gear.decisions.nas import register_model_gear
from khai.harness.cv.runner.gears.model_gear.decisions.nas.pareto import choose, shortfall
from khai.harness.cv.runner.gears.model_gear.decisions.nas.space import catalog_candidates
from khai.harness.cv.runner.gears.model_gear.decisions.nas.strategies import propose
from khai.harness.cv.runner.gears.model_gear.deploy import (
    check_deployment,
    compile_student,
    measure_students,
    student_eval,
)
from khai.harness.cv.runner.gears.model_gear.steps import (
    distill,
    export,
    fit,
    keep_pareto,
    quantize,
    search_student,
)

GEAR = Gear.MODEL_GEAR
STEPS = {
    "fit": fit,
    "search_student": search_student,
    "distill": distill,
    "keep_pareto": keep_pareto,
    "quantize": quantize,
    "export": export,
    "check_deployment": check_deployment,
    "measure_students": measure_students,
    "student_eval": student_eval,
    "compile": compile_student,
}
PREPARE = {}
DEFAULTS = {
    DecisionPoint.NEXT_FIT_ACTION: recommend,
    DecisionPoint.STUDENT_PRECISION: first_rung,
    DecisionPoint.SEARCH_SPACE: catalog_candidates,
    DecisionPoint.STUDENTS: propose,
    DecisionPoint.PARETO_PICK: choose,
    DecisionPoint.STUDENT_SHORTFALL: shortfall,
}


def register(registry) -> None:
    """Register the model gear's in-process decision components (the NAS controller; the deployment
    steps run as Jobs and register nothing)."""
    register_model_gear(registry)


__all__ = [
    "DEFAULTS",
    "GEAR",
    "PREPARE",
    "STEPS",
    "check_deployment",
    "compile_student",
    "measure_students",
    "register",
    "student_eval",
]
