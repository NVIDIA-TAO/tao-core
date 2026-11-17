# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's deployment measurement on a real GPU: a torch pack (the khai.op pack template
under its own id) bound to ``device: cuda`` is evaluated, then timed by the worker's
``measure.local_gpu`` through ``check_deployment`` (a Job through ComputeController). The run reports
the measured latency and peak GPU memory as its ``system`` metrics, and the latency guard decides its
KPI status. Skipped without ``KHAI_TEST_CV_IMAGE`` or a CUDA GPU on the test worker (run it on the GPU
machine)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pytest
from compute_jobs import CV_IMAGE, NO_CV_IMAGE, in_worker
from cv_support import MEASURED_EVAL, deft_runner, local_defaults, mgd_datasets

from khai.core.cv.schema import PackManifest
from khai.core.cv.vocab import Answerer
from khai.harness.cv.registries.models import BindingRequest, ModelSpec
from khai.harness.cv.registries.workflows import WorkflowRegistry, load_workflow
from khai.harness.cv.runner import build, default_models, default_registry, register_model
from khai.harness.cv.runner.gears import BoundRunner, RunInputs
from khai.harness.cv.runner.gears.common.decisions.checker import resolve_kpi
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.workspace import WorkspaceProviders

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

DEPLOYMENT = {"device": "orin", "runtime": "trt"}
# The tiny template answers far below a second
GUARD = {"task": "system", "metric": "latency_ms", "max": 1000}
CUDA = "import torch; print(torch.cuda.is_available())"
TEMPLATE = (
    "import shutil; from khai.op import plugins; "
    "template = next(p.packs_root for p in plugins.active() if p.packs_root) / '_template'; "
    "shutil.copytree(template, OUT + '/template'); print('copied')"
)
INITIAL = "import torch; torch.save({'score': torch.zeros(1)}, OUT + '/initial.pth'); print('saved')"


@unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
class GpuMeasureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        if in_worker(self.root, CUDA)[0] != "True":
            self.skipTest("needs a CUDA GPU on the test worker (run on the GPU machine)")
        pack = self.root / "packs/tiny_referring"
        copied, outputs = in_worker(self.root, TEMPLATE)
        self.assertEqual(copied, "copied")
        shutil.copytree(outputs / "template", pack)
        manifest = {
            **json.loads((pack / "manifest.json").read_text()),
            "id": "tiny-referring",
            "title": "Tiny",
        }
        (pack / "manifest.json").write_text(json.dumps(manifest))
        models = default_models()
        # A pack outside the model catalog: its manifest is its model spec (data only; its code runs in Jobs)
        models.register(ModelSpec.from_manifest(PackManifest.check(manifest, "tiny manifest"), models.tasks))
        self.registry = default_registry()
        request = BindingRequest("tiny-referring", pack, {"device": "cuda"}, timeout_seconds=300)
        self.binding = register_model(self.registry, request, models)

    def tearDown(self):
        self.directory.cleanup()

    def test_the_worker_times_the_model_on_the_gpu_and_the_guard_reads_it(self):
        kpi = {"objectives": [{"metric": "mean_expression_iou", "target": 0.0}], "guards": [GUARD]}
        initial = self.root / "initial.pth"
        # The template's state, saved by torch on the worker
        saved, outputs = in_worker(self.root, INITIAL)
        self.assertEqual(saved, "saved")
        shutil.copyfile(outputs / "initial.pth", initial)
        with deft_runner(self.registry, self.root / "state") as runner:
            datasets = mgd_datasets(
                WorkspaceProviders(self.root / "state", defaults=local_defaults()),
                self.root / "data",
                self.binding.format,
            )
            checkpoint = runner.artifacts.put_file(initial, "model-checkpoint")
            inputs = RunInputs(
                MEASURED_EVAL["id"],
                checkpoint,
                datasets,
                Answerer.POLICY,
                kpi,
                settings={"deployment": {**DEPLOYMENT, "device": "cuda"}},  # measured on the target
            )
            workflows = WorkflowRegistry([load_workflow(MEASURED_EVAL)])
            run = runner.run(build(BoundRunner(runner, self.binding), inputs, workflows))
            self.assertIn(run["status"], {"succeeded", "stopped"}, run)
            check = runner.result(run["id"], "latency")
            scope = ResultScope(
                {}, self.binding.profile, resolve_kpi(self.binding, kpi), defaults=local_defaults()
            )
            result = run_result(runner.result(run["id"]), run, scope)
        self.assertEqual((check["target"]["measured_on"], check["target"]["estimated"]), ("cuda", False))
        self.assertTrue(check["holds"])
        measured = result["metrics"]["system"]
        self.assertGreater(measured["latency_ms"], 0)
        self.assertGreater(measured["peak_memory_mb"], 0)  # CUDA memory was used
        self.assertEqual(result["kpi_status"], "met")


if __name__ == "__main__":
    unittest.main()
