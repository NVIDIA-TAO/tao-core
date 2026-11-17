# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's deployment steps (``gears/model_gear/deploy.py``, from tao-deploy): the package
exports them, the steps' homes in the catalog, and one step laid out per built builder. The gear
packages' import boundary and import order are checked by ``test_cv_runner_gears``."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

import khai.core.cv
from khai.core.cv.defaults import load
from khai.core.cv.schema import kind_schemas
from khai.core.cv.schema.components import CompileRequest
from khai.core.cv.vocab import Answerer, ComponentId, ComponentKind, Gear, Slot, StopCause
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.runner import gears
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.engine.graph import resolve
from khai.harness.cv.runner.gears import StepPlan
from khai.harness.cv.runner.gears import model_gear as gear

DEPLOY_STEPS = {"check_deployment", "compile", "measure_students", "student_eval"}
DEPLOYMENT = {"device": "a100", "runtime": "trt", "precision": "int8"}
# The export step's result (``components.Exported``) the compile step reads through the exported slot.
EXPORTED = {
    "schema_version": 1,
    "metadata": {"uri": "cache://export.json", "sha256": "a" * 64, "schema": "model-export-metadata"},
    "files": [{"uri": "cache://vision.onnx", "sha256": "d" * 64, "schema": "model-onnx"}],
    "provenance": {},
}


class PackageTests(unittest.TestCase):
    def test_the_package_exports_the_deployment_steps(self):
        self.assertIs(gear.GEAR, Gear.MODEL_GEAR)
        self.assertLessEqual(DEPLOY_STEPS, set(gear.STEPS))
        self.assertFalse(DEPLOY_STEPS & set(gear.PREPARE))
        self.assertTrue(callable(gear.register))

    def test_every_step_type_is_in_the_model_gear_catalog(self):
        steps_dir = Path(khai.core.cv.__file__).parent / "workflows" / "steps"
        catalog = yaml.safe_load((steps_dir / "model_gear.yaml").read_text())
        for key in gear.STEPS:
            self.assertIn(key, catalog, key)

    def test_the_package_registers_with_the_runner(self):
        loaded = [package.__name__ for package in gears.packages()]
        self.assertIn("khai.harness.cv.runner.gears.model_gear", loaded)
        self.assertIs(gears.steps()["compile"], gear.compile_student)


def _plan(**kw):
    """A StepPlan like the harness tests build one, with the slots the deploy steps read."""
    binding = SimpleNamespace(
        model="siglip2-pas", pack="packs/siglip2", config={}, profile="embedding.retrieval.v1"
    )
    plan = StepPlan(
        None, binding,
        checkpoint={"$from": "teacher"},
        datasets={role: {"role": role} for role in ("benchmark", "proxy")},
        kpi=kw.get("kpi"), scoring=kw.get("scoring"), snapshots={},
        answerer=Answerer.POLICY, defaults=load({"methods": {}}), settings={},
    )
    plan.slots["checkpoint"] = {"from": "teacher"}
    plan.slots[Slot.STUDENT] = {"$from": "students"}
    plan.slots[Slot.EXPORTED] = output_of("export_student")
    return plan


class StepTests(unittest.TestCase):
    def test_measure_students_fails_not_implemented_naming_the_step(self):
        with self.assertRaises(KhaiError) as raised:
            gear.measure_students(_plan(), "m", {})
        self.assertEqual(raised.exception.code, "not_implemented")
        self.assertIn("measure_students", str(raised.exception))

    def test_check_deployment_lays_out_the_deployment_checker_with_its_stop(self):
        plan = _plan(kpi={"guards": ["latency < 10"]})
        options = {"of": "checkpoint", "role": "benchmark", "deployment": {"device": "trt"}}
        gear.check_deployment(plan, "check", options)
        step = plan.steps[-1]
        self.assertEqual(step["component"], ComponentId.DEPLOYMENT_CHECKER)
        request = step["input"]
        self.assertEqual((request["model"], request["checkpoint"]), ("siglip2-pas", {"from": "teacher"}))
        self.assertEqual(request["guards"], ["latency < 10"])
        stop, = step["stop_if"]
        self.assertEqual(
            (stop["path"], stop["value"], stop["reason"]), (["holds"], True, StopCause.DEPLOYMENT_MET)
        )

    def test_student_eval_gives_the_scores_slot(self):
        plan = _plan()
        gear.student_eval(plan, "score", {"of": Slot.STUDENT, "role": "benchmark", "deployment": {}})
        self.assertEqual(plan.slots[Slot.SCORES]["$from"], "score")
        self.assertEqual(plan.slots[Slot.SCORES]["path"], ["scores"])

    def test_compile_student_builds_from_the_export_and_gives_the_engine_slot(self):
        plan = _plan()
        gear.compile_student(plan, "build", {"deployment": DEPLOYMENT})
        step = plan.steps[-1]
        self.assertEqual(step["component"], ComponentId.COMPILER)
        request = resolve(step["input"], {"export_student": EXPORTED})
        self.assertEqual(
            request,
            {"schema_version": 1, "model": "siglip2-pas", "exported": EXPORTED, "deployment": DEPLOYMENT},
        )
        CompileRequest.check(request)  # the compiler kind's request
        validate_json(request, kind_schemas(ComponentKind.COMPILER)[0])
        self.assertEqual(plan.slots[Slot.ENGINE], output_of("build"))  # the whole result (``Compiled``)
