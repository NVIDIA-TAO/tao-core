# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's deployment measurement on a real GPU: a torch pack (the khai.op pack template
under its own id) bound to ``device: cuda`` is evaluated, then timed by the worker's
``measure.local_gpu`` through ``check_deployment`` (a ``khai-op`` Job on the local backend). The run
reports the measured latency and peak GPU memory as its ``system`` metrics, and the latency guard
decides its KPI status. Skipped without ``KHAI_OP`` or a CUDA GPU in its environment (run it on the
GPU machine)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pytest
from cv_support import KHAI_OP, MEASURED_EVAL, deft_runner, in_worker, local_defaults, mgd_datasets

from khai.core.cv.vocab import Answerer
from khai.harness.cv.registries.bindings import register_external_packs
from khai.harness.cv.registries.models import BindingRequest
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
    "from khai.op import plugins; "
    "print(next(p.packs_root for p in plugins.active() if p.packs_root) / '_template')"
)


@unittest.skipUnless(
    KHAI_OP and in_worker(CUDA) == "True", "needs KHAI_OP with a CUDA GPU (run on the GPU machine)"
)
class GpuMeasureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        pack = self.root / "packs/tiny_referring"
        shutil.copytree(in_worker(TEMPLATE), pack)
        manifest = {
            **json.loads((pack / "manifest.json").read_text()),
            "id": "tiny-referring",
            "title": "Tiny",
        }
        (pack / "manifest.json").write_text(json.dumps(manifest))
        binding = {"model": "tiny-referring", "pack": str(pack), "config": {"device": "cuda"}}
        models = default_models()
        register_external_packs(models, [binding])
        self.registry = default_registry()
        request = BindingRequest("tiny-referring", pack, {"device": "cuda"}, timeout_seconds=300)
        self.binding = register_model(self.registry, request, models)

    def tearDown(self):
        self.directory.cleanup()

    def test_the_worker_times_the_model_on_the_gpu_and_the_guard_reads_it(self):
        kpi = {"objectives": [{"metric": "mean_expression_iou", "target": 0.0}], "guards": [GUARD]}
        initial = self.root / "initial.pth"
        # The template's state
        in_worker(f"import torch; torch.save({{'score': torch.zeros(1)}}, {str(initial)!r})")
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
