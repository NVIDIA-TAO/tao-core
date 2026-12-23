# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The toy gear (``tests/fixtures/toy_gear/describe.json``, the document ``khai-op describe``
publishes for ``tests/fixtures/toy_gear/gear/``): a describe document and nothing else — step
types whose ``build`` lists the generic builder (``runner.steps.build``) lays out, a component the
gear declares itself (``components.yaml``: ``toy.count``, run as a ``profile`` Job) and two
workflows. Installed as declarations each workflow compiles to a one-Job graph and the graph runs
against the scripted compute backend (every submitted Job succeeds with a fixed report); the
declared component's request and result are checked against the schemas the gear declared. No
file under ``khai/core``, ``khai/harness`` or ``khai/op`` knows the toy gear exists.
"""

import contextlib
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from describe_fixtures import declarations as fixture_declarations
from describe_fixtures import model_registry
from harness_cv_support import local_defaults, revision_operations

from khai.core.cv.container import JobState, JobStatus
from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import ValidationError
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows, resolve_workflow
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.declared import OPERATION_KIND
from khai.harness.cv.runner.engine import Runner, RunnerOptions
from khai.harness.cv.runner.operations import job_id
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.steps.plan import RunInputs
from khai.harness.cv.runner.workflows import build
from khai.harness.cv.runner.workspace import WorkspaceProviders

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "toy_gear" / "describe.json"
MODEL = "siglip2-pas"
COUNTED = {"schema_version": 1, "count": 3, "identity_policy": "sample_id"}


def toy_declarations() -> dict:
    """The declarations of the toy describe document joined over the described images' catalog (as
    the host's ``Offers.declarations()`` joins every described image's gears)."""
    document = json.loads(FIXTURE.read_text())
    # The real data image supplies the pool checker in this mixed fixture site.
    document["capabilities"]["gears"]["toy_gear"]["components"].pop("inspect.pool.remaining", None)
    gears = dict(fixture_declarations().gears)
    gears.update(document["capabilities"]["gears"])
    return {"gears": gears}


def dataset_reference(root: Path, role: str) -> dict[str, str]:
    """A snapshot reference for ``role``: a real bundle manifest and its files the artifact cache
    reads (the scripted backend answers the Jobs that would read their content)."""
    folder = root / "data" / role
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "annotations.jsonl"
    manifest_path.write_text('{"samples": []}\n')

    def ref(path: Path, schema: str) -> dict[str, str]:
        return {
            "uri": f"file://{path}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "schema": schema,
        }

    bundle = {
        "manifest": "annotations.jsonl",
        "files": {"annotations.jsonl": ref(manifest_path, "jsonl")},
    }
    bundle_path = folder / "bundle.json"
    bundle_path.write_text(json.dumps(bundle))
    return ref(bundle_path, "dataset")


class Jobs:
    """The scripted compute backend: every submitted Job succeeds at once; ``outputs`` serves the
    ``manifest.json`` + ``result.json`` + report the worker would have written (``profile``: the
    report a ``profile`` Job answers)."""

    def __init__(self, root: Path, profile: dict = COUNTED) -> None:
        self.root = Path(root)
        self.profile = profile
        self.requests = []

    def submit(self, request, control=None):
        self.requests.append(request)
        outputs = self.root / "job-outputs" / job_id(request)
        outputs.mkdir(parents=True, exist_ok=True)
        report_doc = self.profile if request["operation"] == "profile" else {}
        report = json.dumps(report_doc).encode()
        result = json.dumps(
            {
                "contract_version": 1,
                "operation": request["operation"],
                "model": request.get("model", ""),
                "task_profile": "",
                "status": "succeeded",
                "report": "report.json",
            }
        ).encode()
        files = {"report.json": report, "result.json": result}
        entries = [
            {
                "path": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "schema": "json",
                "size": len(data),
            }
            for name, data in files.items()
        ]
        files["manifest.json"] = json.dumps({"files": entries}).encode()
        for name, data in files.items():
            (outputs / name).write_bytes(data)

    def status(self, request):
        done = {job_id(record) for record in self.requests}
        return JobStatus(JobState.SUCCEEDED) if job_id(request) in done else None

    def cancel(self, request):
        pass

    def stage(self, request, files):
        pass

    def outputs(self, request):
        return self.root / "job-outputs" / job_id(request)


class ToyGearTests(unittest.TestCase):
    """The toy gear's declarations install, compile and run with no tao-khai change."""

    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        # the model's catalog entry and configuration come from the describe fixtures'
        # ``capabilities`` (the offers path), so no gear package is installed
        self.stack.enter_context(install_declarations(toy_declarations()))
        self.holder = tempfile.TemporaryDirectory()
        self.addCleanup(self.holder.cleanup)
        self.root = Path(self.holder.name)
        models = model_registry()
        registry = default_registry(models)
        self.binding = register_model(registry, BindingRequest(model=MODEL), models)
        self.jobs = Jobs(self.root / "compute")
        providers = WorkspaceProviders(self.root / "state", defaults=local_defaults())
        operations = revision_operations(providers, self.jobs, ("plan_toy", 1))
        self.runner = Runner(
            registry,
            providers,
            RunnerOptions(operations=operations, defaults=local_defaults()),
        )
        self.addCleanup(self.runner.close)
        (self.root / "initial.pth").write_bytes(b"toy gear checkpoint\n")
        self.checkpoint = self.runner.artifacts.put_file(
            self.root / "initial.pth", "model-checkpoint"
        )
        self.registry = registry
        self.workflows = WorkflowRegistry(
            [
                resolve_workflow(workflow, default_workflows())
                for workflow in ("toy_flow", "toy_count_flow")
            ]
        )

    def test_the_toy_workflow_compiles_to_one_job_step(self):
        graph = self._graph()
        self.assertEqual([step["id"] for step in graph["steps"]], ["toy_check"])
        self.assertEqual(graph["steps"][0]["component"], "inspect.pool.remaining")

    def test_the_toy_workflow_runs_against_the_scripted_backend(self):
        graph = self._graph()
        key = self.runner.create(graph)
        run = self.runner.resume(key)
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(run["steps"]["toy_check"]["status"], "completed")
        # the check_disjoint planning Job and the step's pool-check Job both ran
        self.assertEqual(len(self.jobs.requests), 2)
        self.assertEqual(
            {request["operation"] for request in self.jobs.requests},
            {"check_disjoint", "profile"},
        )

    def test_the_declared_component_is_registered_from_the_document(self):
        described = self.registry.describe("toy.count")
        declared = json.loads(FIXTURE.read_text())["capabilities"]["gears"]["toy_gear"]
        self.assertEqual(described["kind"], OPERATION_KIND)
        self.assertEqual(described["input_schema"], declared["components"]["toy.count"]["request"])
        self.assertEqual(described["output_schema"], declared["components"]["toy.count"]["result"])

    def test_the_declared_component_runs_as_a_job_of_its_operation(self):
        graph = self._graph("toy_count_flow")
        self.assertEqual(graph["steps"][0]["component"], "toy.count")
        run = self.runner.resume(self.runner.create(graph))
        self.assertEqual(run["status"], "succeeded")
        job = next(r for r in self.jobs.requests if r["operation"] == "profile")
        options = job["payload"]["options"]
        self.assertEqual(options["component"], "toy.count")
        self.assertEqual(options["request"]["minimum"], 1)
        self.assertIn("pool", options)  # ``uses.values: [pool]``: the Job carries the pool policy
        result = self.runner.artifacts.read_json(run["steps"]["toy_count"]["result"])
        self.assertEqual(result, COUNTED)

    def test_a_request_outside_the_declared_schema_is_refused_before_any_job(self):
        with self.assertRaisesRegex(ValueError, "Invalid input for step toy_count: -1 is less"):
            self._graph("toy_count_flow", {"minimum": -1})
        self.assertNotIn("profile", {request["operation"] for request in self.jobs.requests})

    def test_a_result_outside_the_declared_schema_is_refused(self):
        self.jobs.profile = {**COUNTED, "count": "three"}
        key = self.runner.create(self._graph("toy_count_flow"))
        with self.assertRaisesRegex(ValidationError, "Invalid component result"):
            self.runner.resume(key)

    def _graph(self, workflow="toy_flow", settings=None):
        inputs = RunInputs(
            workflow=workflow,
            checkpoint=self.checkpoint,
            datasets={"proxy": dataset_reference(self.root, "proxy")},
            answerer=Answerer.POLICY,
            settings=settings or {},
        )
        return build(BoundRunner(self.runner, self.binding), inputs, self.workflows)


if __name__ == "__main__":
    unittest.main()
