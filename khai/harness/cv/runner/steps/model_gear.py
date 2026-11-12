# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-architecture gear steps (SDD Model Gear): fit ladder, NAS controller, measurement, distillation,
student score, Pareto pick, quantize, compile.

The teacher is the run spec's ``checkpoint`` slot (the best of the data-gear run it continues, or the
model the user brought). Decisions (``search_student`` with the rule strategy, ``keep_pareto``) are pure
and run in the runner (``khai.harness.cv.runner.decisions.model_gear.nas``); the rest run as Jobs, the
packs' ops in khai.cv. Option defaults come from the step catalog.

``check_deployment`` measures a checkpoint through the worker's ``measure`` method
(``measure.local_gpu``: timed on the worker's device). ``fit`` (the ladder's rungs on the target; its
decision ``decisions/model_gear/ladder`` is built) and ``measure_students`` (profile candidates before
training) have no component yet, so building a workflow that uses them fails (``not_implemented``).
``search_student`` checks its search method when the workflow is built.
"""

from khai.core.cv.vocab import ComponentId, Slot, StopCause
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.runner.decisions.model_gear.nas import check_method
from khai.harness.cv.runner.engine import output_of, stop_when
from khai.harness.cv.runner.steps.base import not_built


def check_deployment(plan, step_id, options):
    """Measure a checkpoint where it runs: the bound model (pack and configuration, so the worker can
    load it), timed on samples of ``options["role"]``; its result says whether the KPI's guards hold
    on the measurements.
    """
    binding = plan.binding
    plan.add(
        step_id,
        (
            ComponentId.DEPLOYMENT_CHECKER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": binding.model,
                "pack": binding.pack,
                "config": binding.config,
                "checkpoint": plan.slots[options["of"]],
                "dataset": plan.dataset(options["role"]),
                "dataset_role": options["role"],
                "deployment": options["deployment"],
                "guards": (plan.kpi or {}).get("guards", []),
            },
        ),
        [stop_when(["holds"], True, StopCause.DEPLOYMENT_MET)],
    )


fit = not_built(
    "fit",
    "the fit ladder's rungs (quantize.ptq_fp16 / ptq_int8 / mixed_precision / qkd, measured on "
    "the target) need a fitter component",
)
measure_students = not_built(
    "measure_students",
    "profiling candidates on the target before training needs a measure component for students",
)


def search_student(plan, step_id, options):
    """Propose the round's students for the teacher (the checkpoint slot) in the configured space, given
    the scores of earlier rounds (``search_history``); the students slot reads them. The space's method
    is checked first.
    """
    check_method(options["space"])
    plan.add(
        step_id,
        (
            ComponentId.STUDENT_SEARCHER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "base": plan.slots[Slot.CHECKPOINT],
                "space": options["space"],
                "candidates": options["candidates"],
                "id_chars": plan.defaults["limits"]["student_id_chars"],
                "strategy": options["strategy"],
                "history": list(plan.search_history),
            },
        ),
    )
    plan.give(Slot.STUDENTS, step_id, "students")


def distill(plan, step_id, options):
    """Distill the teacher (the checkpoint slot) into the students or student of the ``of`` slot on the
    pool, validating on ``validate_on``; the ``of`` slot then reads the distilled ones.
    """
    of = options["of"]
    plan.add(
        step_id,
        (
            ComponentId.DISTILLER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "teacher": plan.slots[Slot.CHECKPOINT],
                of: plan.slots[of],
                "mode": options["mode"],
                "qkd": bool(options.get("qkd")),
                "pool": plan.dataset(options["pool"]),
                "trained": list(plan.trained),
                "validation": plan.dataset(options["validate_on"]),
                **({"epochs": options["epochs"]} if options.get("epochs") is not None else {}),
            },
        ),
    )
    plan.give(of, step_id, of)


def student_eval(plan, step_id, options):
    """Score the students or student of the ``of`` slot on ``role`` against the KPI, measured where they
    deploy; the scores slot reads them, and a search round's scores join ``search_history``.
    """
    of = options["of"]
    plan.add(
        step_id,
        (
            ComponentId.STUDENT_EVALUATOR,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                of: plan.slots[of],
                "dataset": plan.dataset(options["role"]),
                "dataset_role": options["role"],
                "deployment": options["deployment"],
                "kpi": plan.kpi,
                **({"scoring": plan.scoring} if plan.scoring is not None else {}),
            },
        ),
    )
    plan.give(Slot.SCORES, step_id, "scores")
    if of == Slot.STUDENTS:
        plan.search_history.append(output_of(step_id, "scores"))


def keep_pareto(plan, step_id, options):
    """Keep the Pareto-best students of the scores and the search history; the student slot reads the
    pick, and the rounds stop (``pareto_converged``) once the front stops improving for ``patience``
    rounds.
    """
    plan.add(
        step_id,
        (
            ComponentId.PARETO_SELECTOR,
            {
                "schema_version": SCHEMA_VERSION,
                "scores": plan.slots[Slot.SCORES],
                "history": list(plan.search_history[:-1]),
                "kpi": plan.kpi,
                "patience": options["patience"],
            },
        ),
        [stop_when(["improved"], False, StopCause.PARETO_CONVERGED)],
    )
    plan.give(Slot.STUDENT, step_id, "student")


def quantize(plan, step_id, options):
    """Quantize the chosen student to ``precision``, calibrating on ``calibrate_on``; the student slot
    then reads the quantized one.
    """
    plan.add(
        step_id,
        (
            ComponentId.QUANTIZER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "student": plan.slots[Slot.STUDENT],
                "precision": options["precision"],
                "calibration": plan.dataset(options["calibrate_on"]),
            },
        ),
    )
    plan.give(Slot.STUDENT, step_id, "student")


def compile_student(plan, step_id, options):
    """Compile the chosen student for its deployment target; the engine slot reads the result."""
    plan.add(
        step_id,
        (
            ComponentId.COMPILER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "student": plan.slots[Slot.STUDENT],
                "deployment": options["deployment"],
            },
        ),
    )
    plan.give(Slot.ENGINE, step_id, "engine")
