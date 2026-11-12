# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step library: one builder per step type of the step catalog (khai.core
``cv/workflows/data/steps.yaml``), in the file of the step's gear (``gear:`` in the catalog). A builder
turns one configured step into a component call, reading and giving named slots; it builds requests only
(work: khai.cv; decisions: ``runner/decisions``).

* ``data_gear``    evaluate · predict · train · analyze · check_pool · route · mine · keep_best · check
                   (not built yet: augment · generate · auto_label · verify)
* ``model_gear``   check_deployment · search_student · distill · student_eval · keep_pareto · quantize ·
                   compile (not built yet: fit · measure_students)

``PREPARE`` holds the checks a step needs before any model job runs. A new step type is a catalog entry
plus a builder in its gear's file; until its work exists the builder is ``not_built`` (building a
workflow that uses it fails, naming it).
"""

from khai.harness.cv.runner.steps.base import BoundRunner, RunInputs, StepPlan
from khai.harness.cv.runner.steps.data_gear import (
    Evaluation,
    analyze,
    augment,
    auto_label,
    check,
    check_pool,
    evaluate,
    evaluation_request,
    generate,
    keep_best,
    mine,
    predict,
    prepare_mine,
    prepare_train,
    route,
    train,
    verify,
)
from khai.harness.cv.runner.steps.model_gear import (
    check_deployment,
    compile_student,
    distill,
    fit,
    keep_pareto,
    measure_students,
    quantize,
    search_student,
    student_eval,
)

STEPS = {
    "evaluate": evaluate,
    "predict": predict,
    "train": train,
    "analyze": analyze,
    "check_pool": check_pool,
    "route": route,
    "mine": mine,
    "keep_best": keep_best,
    "check": check,
    "augment": augment,
    "generate": generate,
    "auto_label": auto_label,
    "verify": verify,
    "fit": fit,
    "measure_students": measure_students,
    "check_deployment": check_deployment,
    "search_student": search_student,
    "distill": distill,
    "student_eval": student_eval,
    "keep_pareto": keep_pareto,
    "quantize": quantize,
    "compile": compile_student,
}
PREPARE = {"train": prepare_train, "mine": prepare_mine}

__all__ = [
    "PREPARE",
    "STEPS",
    "BoundRunner",
    "Evaluation",
    "RunInputs",
    "StepPlan",
    "evaluation_request",
]
