# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-step requests (``workflow: {"step": ..., "options": {...}}``): the expansion to a one-step
workflow config (``schema.workflow.single_step_config``), its compilation to a one-step graph, the
catalog rules that still apply, and the planner's refusal of a step no configured image offers."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from describe_fixtures import model_registry

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.request import normalize
from khai.core.cv.schema.workflow import is_single_step, single_step_config
from khai.core.cv.vocab import Answerer, ErrorCode
from khai.core.errors import KhaiError
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows, resolve_workflow
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine import Runner, RunnerOptions
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.steps.plan import RunInputs
from khai.harness.cv.runner.workflows import build
from khai.harness.cv.runner.workspace import WorkspaceProviders

MODEL = "siglip2-pas"


def artifact(root: Path, name: str) -> dict:
    """A verified local artifact reference for a file under ``root``."""
    path = root / name
    path.write_bytes(name.encode())
    return {
        "uri": f"file://{path}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "schema": "model-checkpoint",
    }


def step_request(step, **options):
    return {"schema_version": 1, "workflow": {"step": step, "options": options}, "task": TASK,
            "model": {"id": MODEL}, "data": {"proxy": "data/proxy"},
            "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.5}]}}


TASK = "embedding.retrieval.v1"


class SingleStepFormTests(unittest.TestCase):
    def test_is_single_step_names_only_the_step_form(self):
        self.assertTrue(is_single_step({"step": "export"}))
        self.assertTrue(is_single_step({"step": "infer", "options": {}}))
        self.assertFalse(is_single_step({"id": "evaluate", "step": "evaluate"}))  # a config
        self.assertFalse(is_single_step("evaluate"))
        self.assertFalse(is_single_step({"step": "export", "id": "x"}))

    def test_single_step_config_is_a_one_step_workflow(self):
        config = single_step_config({"step": "infer", "options": {"of": "candidate"}})
        self.assertEqual(config["id"], "step_infer")
        self.assertEqual(config["baseline"], [])
        self.assertEqual(config["round"], [])
        self.assertEqual(config["rounds"], 0)
        self.assertEqual(config["final"], [{"step": "infer", "of": "candidate"}])
        with self.assertRaises(ValueError):
            single_step_config({"step": "infer", "options": {}, "extra": 1})
        with self.assertRaises(ValueError):
            single_step_config({"step": "infer", "options": ["not", "a", "map"]})

    def test_normalize_keeps_the_form_and_names_its_settings_block(self):
        request = normalize(step_request("export"))
        self.assertEqual(request["workflow"], {"step": "export", "options": {}})
        self.assertEqual(request["step_export"], {})
        self.assertEqual(request["workflow_id"] if "workflow_id" in request else "step_export",
                         "step_export")


class ResolveTests(unittest.TestCase):
    def test_export_and_infer_resolve_to_one_step_workflows(self):
        for step in ("export", "infer"):
            with self.subTest(step=step):
                workflow = resolve_workflow({"step": step}, default_workflows())
                self.assertEqual(workflow.id, f"step_{step}")
                self.assertEqual(workflow.baseline, ())
                self.assertEqual(workflow.round, ())
                self.assertEqual(workflow.rounds({}), 0)
                self.assertEqual([s["step"] for s in workflow.final], [step])
                self.assertEqual(list(workflow.dataset_roles), ["proxy"] if step == "infer" else [])

    def test_a_step_whose_needs_are_not_met_is_refused(self):
        # keep_best needs the accepted evaluation and evaluation slots an earlier step gives
        with self.assertRaises(KhaiError) as raised:
            resolve_workflow({"step": "keep_best"}, default_workflows())
        self.assertEqual(raised.exception.code, ErrorCode.INVALID_WORKFLOW)

    def test_an_unknown_step_type_is_refused(self):
        with self.assertRaises(KhaiError) as raised:
            resolve_workflow({"step": "no_such_step"}, default_workflows())
        self.assertEqual(raised.exception.code, ErrorCode.INVALID_WORKFLOW)


class GraphTests(unittest.TestCase):
    """``build`` compiles a single-step workflow to a one-step graph (the runner's real validation,
    a fake ExecutionPort for the ``check_disjoint`` Job ``build`` submits over the roles it reads)."""

    def setUp(self):
        self.holder = tempfile.TemporaryDirectory()
        self.addCleanup(self.holder.cleanup)
        self.root = Path(self.holder.name)
        # the model's catalog entry and configuration come from the describe fixtures'
        # ``capabilities`` (the offers path), so no gear package is installed
        self.defaults = load_defaults()
        self.models = model_registry()
        self.binding = self.models.bind(BindingRequest(model=MODEL))
        self.registry = default_registry(self.models)
        register_model(self.registry, BindingRequest(model=MODEL), self.models)
        self.checked = []  # the roles of every check_disjoint Job a build submitted

        def check_disjoint(roles, data_format, task_profiles=()):
            self.checked.append(sorted(roles))
            return {}

        operations = SimpleNamespace(datasets=lambda: SimpleNamespace(check_disjoint=check_disjoint))
        self.runner = Runner(
            self.registry,
            WorkspaceProviders(self.root / "state", defaults=self.defaults),
            RunnerOptions(operations=operations, defaults=self.defaults),
        )
        self.workflows = WorkflowRegistry(
            [resolve_workflow({"step": step}, default_workflows()) for step in ("export", "infer")]
        )
        self.checkpoint = artifact(self.root, "checkpoint.bin")
        self.dataset = artifact(self.root, "proxy.bin")

    def graph(self, step):
        inputs = RunInputs(
            f"step_{step}",
            self.checkpoint,
            {"proxy": self.dataset} if step == "infer" else {},
            Answerer.POLICY,
        )
        return build(BoundRunner(self.runner, self.binding), inputs, self.workflows)

    def test_export_compiles_to_one_export_step(self):
        graph = self.graph("export")
        self.assertEqual([s["id"] for s in graph["steps"]], ["export"])
        self.assertEqual(graph["steps"][0]["component"], f"export.{MODEL}")
        self.assertEqual(graph["steps"][0]["input"]["checkpoint"], self.checkpoint)

    def test_a_step_that_reads_no_dataset_checks_none_as_a_job(self):
        self.graph("export")
        self.assertEqual(self.checked, [])
        self.graph("infer")
        self.assertEqual(self.checked, [["proxy"]])

    def test_infer_compiles_to_one_infer_step(self):
        graph = self.graph("infer")
        self.assertEqual([s["id"] for s in graph["steps"]], ["infer"])
        self.assertEqual(graph["steps"][0]["component"], f"infer.{MODEL}")
        self.assertEqual(graph["steps"][0]["input"]["dataset"], self.dataset)


if __name__ == "__main__":
    unittest.main()
