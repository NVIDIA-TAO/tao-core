# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's operation request identity: job ids, execution projects and run-result revisions, and a
Job's arguments as its log line shows them. The client tests that run real Jobs live in the system tier
(``tests/system``)."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from describe_fixtures import documents as describe_documents
from harness_cv_support import local_defaults

from khai.core.cv.container import JobState, JobStatus, Stage
from khai.core.cv.payloads import SERVICE_TYPE
from khai.core.cv.resolved import Uses
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.schema.service_job import service_job
from khai.core.cv.vocab import ArtifactSchema
from khai.core.errors import ValidationError
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.runner.operations import (
    LOGGED_LIST_ITEMS,
    LOGGED_STRING_CHARS,
    LOGGED_VALUE_CHARS,
    Job,
    OperationClient,
    OperationComponent,
    OperationScope,
    Submission,
    Target,
    job_id,
    job_timings,
    loggable,
)
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.op.datasets import dataset_rows

SLEEPER_PAYLOAD = {
    "contract_version": 1,
    "operation": "probe",
    "model": "",
    "pack": "",
    "checkpoint": "",
    "config": {},
    "output": ".",
    "options": {"uri": "/nowhere"},
}


class LoggableTests(unittest.TestCase):
    """A Job's arguments in its log line: bounded, secrets masked, every top-level key kept."""

    def test_small_arguments_are_logged_as_they_are(self):
        self.assertEqual(loggable(SLEEPER_PAYLOAD), SLEEPER_PAYLOAD)

    def test_long_strings_and_lists_are_cut_and_secrets_masked(self):
        logged = loggable(
            {
                "options": {
                    "rows": list(range(LOGGED_LIST_ITEMS + 5)),
                    "note": "x" * (LOGGED_STRING_CHARS + 100),
                    "header": "Authorization: Bearer abc.def",
                    "uri": "https://store.example/data.tar?X-Amz-Signature=abc",
                }
            }
        )["options"]
        self.assertEqual(logged["rows"], [*range(LOGGED_LIST_ITEMS), "<5 more items>"])
        self.assertEqual(logged["note"], "x" * LOGGED_STRING_CHARS + f"…<{LOGGED_STRING_CHARS + 100} chars>")
        self.assertEqual(logged["header"], "Authorization: [redacted]")  # the token too, not just "Bearer"
        self.assertEqual(logged["uri"], "https://store.example/data.tar?[redacted]")

    def test_a_nested_value_still_too_long_is_replaced_by_its_size_and_the_top_keeps_its_keys(self):
        request = {str(key): "z" * LOGGED_STRING_CHARS for key in range(LOGGED_LIST_ITEMS)}
        request |= {f"more{key}": "z" * LOGGED_STRING_CHARS for key in range(2 * LOGGED_LIST_ITEMS)}
        size = len(json.dumps(request))
        self.assertGreater(size, LOGGED_VALUE_CHARS)
        logged = loggable({"operation": "analyze", "options": {"request": request, "component": "gap"}})
        self.assertEqual(logged["operation"], "analyze")
        self.assertEqual(logged["options"], {"request": f"<{size} chars>", "component": "gap"})


class JobIdTests(unittest.TestCase):
    def test_the_job_id_is_derived_from_the_key(self):
        request = {"plan_id": "p", "project_id": "r3", "idempotency_key": "a" * 64}
        self.assertEqual(job_id(request), f"p.r3.{'a' * 32}")


class JobRequestTests(unittest.TestCase):
    """A scope's revision becomes the Job's execution project (its compute container) and names it."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def request(self, revision, stage):
        providers = WorkspaceProviders(Path(self.directory.name), defaults=local_defaults())
        client = OperationClient(None, providers, local_defaults())
        scope = OperationScope("plan_ops", revision, "run_ops", stage)
        request, _ = client.request(Submission(scope, "step"), Job(SLEEPER_PAYLOAD))
        return request

    def test_a_revision_3_job_runs_in_its_execution_project(self):
        for stage, container in ((Stage.RUN, "r3"), (Stage.FINAL_BENCHMARK, "r3-final_benchmark")):
            with self.subTest(stage=stage.value):
                request = self.request(3, stage)
                self.assertEqual(request["project_id"], container)
                self.assertTrue(job_id(request).startswith(f"plan_ops.{container}."))

    def test_a_model_free_payload_keeps_the_existing_jobs_identity_on_legacy_transport(self):
        defaults = local_defaults()
        providers = WorkspaceProviders(Path(self.directory.name), defaults=defaults)
        client = OperationClient(None, providers, defaults)
        submission = Submission(OperationScope("plan", 1, "run", Stage.PLANNING), "inspect")
        payload = service_job("inspect", {"limit": 3})
        new = Job(payload, payload_type=SERVICE_TYPE)
        legacy = Job({
            "contract_version": 1, "operation": "inspect", "options": {"limit": 3},
            "model": "", "pack": "", "checkpoint": "", "config": {}, "output": ".",
        })
        self.assertEqual(client.request(submission, new), client.request(submission, legacy))

    def test_a_different_revision_is_a_different_job(self):
        self.assertNotEqual(job_id(self.request(3, Stage.RUN)), job_id(self.request(4, Stage.RUN)))


class RunResultIdentityTests(unittest.TestCase):
    def test_a_run_result_carries_the_spec_revision(self):
        run = {"id": "run-1", "status": "succeeded", "graph": {"steps": []}, "steps": {}}
        result = run_result(
            {}, run, ResultScope({"revision": 3}, "task.v1", None, defaults=local_defaults())
        )
        self.assertEqual(result["revision"], 3)


class TrialResultTests(unittest.TestCase):
    """An HPO run's ``RunResult`` carries the winning trial's ``hyperparameters``."""

    @staticmethod
    def _run(results, components):
        return {
            "id": "run-1",
            "status": "succeeded",
            "reason": "graph_completed",
            "graph": {
                "steps": [
                    {"id": key, "part": "round", "component": components[key]}
                    for key in results
                ]
            },
            "steps": {key: {"status": "completed"} for key in results},
        }

    @staticmethod
    def _scope():
        return ResultScope({}, "task", None, defaults=local_defaults())

    def test_the_winning_trials_values_land_in_the_run_result(self):
        winner = {"sha256": "a" * 64, "uri": "u://a", "schema": "checkpoint"}
        loser = {"sha256": "b" * 64, "uri": "u://b", "schema": "checkpoint"}
        results = {
            "i1_train": {
                "checkpoint": winner,
                "provenance": {"hyperparameters": {"lr": 0.001}},
            },
            "i1_evaluate": {
                "metrics": {"iou": 0.9},
                "provenance": {"dataset_role": "proxy", "checkpoint": winner},
            },
            "i2_train": {"checkpoint": loser, "provenance": {"hyperparameters": {"lr": 0.01}}},
            "i2_evaluate": {
                "metrics": {"iou": 0.5},
                "provenance": {"dataset_role": "proxy", "checkpoint": loser},
            },
        }
        components = {
            "i1_train": "train.mask-grounding-dino",
            "i1_evaluate": "evaluate.mask-grounding-dino",
            "i2_train": "train.mask-grounding-dino",
            "i2_evaluate": "evaluate.mask-grounding-dino",
        }
        result = run_result(results, self._run(results, components), self._scope())
        self.assertEqual(result["hyperparameters"], {"lr": 0.01})

    def test_a_later_keep_best_result_is_not_mistaken_for_the_winner(self):
        winner = {"sha256": "a" * 64, "uri": "u://a", "schema": "checkpoint"}
        results = {
            "i1_train": {
                "checkpoint": winner,
                "provenance": {"hyperparameters": {"lr": 0.001}},
            },
            "i1_evaluate": {
                "metrics": {"iou": 0.9},
                "provenance": {"dataset_role": "proxy", "checkpoint": winner},
            },
            # keep_best echoes the winning checkpoint but is not a train step
            "i1_best": {"checkpoint": winner, "accepted": True},
        }
        components = {
            "i1_train": "train.m",
            "i1_evaluate": "evaluate.m",
            "i1_best": "selector.m",
        }
        result = run_result(results, self._run(results, components), self._scope())
        self.assertEqual(result["hyperparameters"], {"lr": 0.001})


class JobTimingsTests(unittest.TestCase):
    """A run's Job phase timings, summed by step id from its submission records."""

    def _record(self, work: Path, run_id: str, step: str, name: str, saved: dict) -> None:
        folder = work / run_id / "operations"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(
            json.dumps({"request": {"step_id": step}, **saved})
        )

    def test_ended_jobs_timings_sum_by_step(self):
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            timing = {
                "queued_ms": 4,
                "staged_ms": 10,
                "started_ms": 20,
                "ran_ms": 900,
                "published_ms": 30,
                "request_bytes": 100,
                "result_bytes": 50,
            }
            self._record(work, "run", "train", "a", {"timing": timing})
            self._record(
                work, "run", "train", "b", {"timing": {**timing, "ran_ms": 300, "published_ms": None}}
            )
            self._record(work, "run", "evaluate", "c", {"timing": {"queued_ms": 2}})
            self._record(work, "run", "evaluate", "d", {})  # ended before timings existed
            self._record(work, "other-run", "train", "e", {"timing": {"ran_ms": 1}})

            self.assertEqual(
                job_timings(work, "run"),
                {
                    "train": {
                        "jobs": 2,
                        "phases": {
                            "queued_ms": 8,
                            "staged_ms": 20,
                            "started_ms": 40,
                            "ran_ms": 1200,
                            "published_ms": 30,
                        },
                        "request_bytes": 200,
                        "result_bytes": 100,
                    },
                    "evaluate": {
                        "jobs": 1,
                        "phases": {"queued_ms": 2},
                        "request_bytes": 0,
                        "result_bytes": 0,
                    },
                },
            )


if __name__ == "__main__":
    unittest.main()


class TaskContractStagingTests(unittest.TestCase):
    """A Job naming ``options.task_profiles`` gets the contract document (kind
    ``khai/task-contract@1``) staged as an input when the image it routes to does not publish
    that task; an image publishing it under the same digest stages nothing."""

    TASK = "embedding.retrieval.v1"

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def offers(self, routed):
        """The pytorch fixture and a document with no ``capabilities.tasks`` (a gear-free image),
        ``predict`` Jobs routed to ``routed``."""
        documents = describe_documents()
        documents["data"] = {"operations": {"predict": 1}, "capabilities": {"models": []}}
        return Offers.from_documents(
            documents, ImageRouting("pytorch", tuple(documents), {"predict": routed})
        )

    def request(self, routed):
        providers = WorkspaceProviders(Path(self.directory.name), defaults=local_defaults())
        compute = SimpleNamespace(offers=lambda: self.offers(routed))
        client = OperationClient(compute, providers, local_defaults())
        payload = {
            "contract_version": 1,
            "operation": "predict",
            "model": "",
            "pack": "",
            "checkpoint": "",
            "config": {},
            "output": ".",
            "options": {"task_profiles": [self.TASK], "uri": "/nowhere"},
        }
        scope = OperationScope("plan_ops", 1, "run_ops", Stage.RUN)
        return client.request(Submission(scope, "step"), Job(payload))

    def test_a_job_on_an_image_publishing_the_task_stages_nothing(self):
        request, _ = self.request("pytorch")
        self.assertNotIn("task_contract", request["payload"])
        self.assertEqual(
            [entry["schema"] for entry in request["inputs"]].count("khai.cv.task-contract.v1"), 0
        )

    def test_a_job_on_an_image_without_the_task_stages_its_contract(self):
        request, stageable = self.request("data")
        contract = request["payload"]["task_contract"]
        self.assertEqual(contract["path"], contract["sha256"])
        self.assertEqual(len(contract["sha256"]), 64)
        self.assertIn(
            {"sha256": contract["sha256"], "schema": "khai.cv.task-contract.v1"},
            request["inputs"],
        )
        self.assertIn(contract["sha256"], stageable)

    def test_a_dataset_service_job_names_the_bound_task_and_stages_its_contract(self):
        """The dataset Jobs staging submits (a ``snapshot`` is the example) carry the bound task
        in ``options.task_profiles`` so an image that does not publish it gets the contract —
        its ``snapshot``/``check_disjoint`` resolve the format's layout from it."""
        documents = {**describe_documents()}  # a copy: the fixture documents are shared
        documents["data_services"] = {
            "operations": {"snapshot": 1},
            "capabilities": {"models": []},
        }
        offers = Offers.from_documents(
            documents,
            ImageRouting("pytorch", tuple(documents), {"snapshot": "data_services"}),
        )
        providers = WorkspaceProviders(Path(self.directory.name), defaults=local_defaults())
        compute = SimpleNamespace(offers=lambda: offers)
        client = OperationClient(compute, providers, local_defaults())
        payload = service_job(
            "snapshot",
            {
                "location": "/nowhere",
                "role": "proxy",
                "format": "retrieval.identities",
                "task_profiles": [self.TASK],
            },
        )
        scope = OperationScope("plan_ops", 1, "run_ops", Stage.PLANNING)
        request, stageable = client.request(
            Submission(scope, "step"), Job(payload, payload_type=SERVICE_TYPE)
        )
        contract = request["payload"]["task_contract"]
        self.assertEqual(contract["path"], contract["sha256"])
        self.assertIn(
            {"sha256": contract["sha256"], "schema": "khai.cv.task-contract.v1"},
            request["inputs"],
        )
        self.assertIn(contract["sha256"], stageable)

    def test_a_declared_components_job_names_the_runs_bound_task(self):
        """A declared (unbound) operation component — ``inspect.pool.remaining``'s ``profile`` Job —
        binds no task of its own: the run's bound task reaches its Job through the run context's
        ``binding.task_profile``, so its service Jobs still stage the contract."""
        descriptor = ComponentDescriptor(
            id="inspect.pool.remaining", version="1", kind="declared-operation"
        )
        component = OperationComponent(descriptor, Target("profile", uses=Uses((), ())))
        artifacts = SimpleNamespace(
            references=lambda request: (),
            read_json=lambda ref: {"binding": {"task_profile": self.TASK}},
        )
        ran = []
        outcome = SimpleNamespace(document=lambda cache: {"ok": True})
        operations = SimpleNamespace(
            defaults=local_defaults(),
            methods={},
            run=lambda job: ran.append(job) or outcome,
        )
        context = SimpleNamespace(
            operations=operations,
            artifacts=artifacts,
            run_context={"sha256": "0" * 64},
            methods={},
            config={},
        )
        component.invoke_with_context({}, context)
        self.assertEqual(ran[0].payload["options"]["task_profiles"], [self.TASK])

    def test_two_missing_contracts_are_refused_the_job_carries_one(self):
        providers = WorkspaceProviders(Path(self.directory.name), defaults=local_defaults())
        compute = SimpleNamespace(offers=lambda: self.offers("data"))
        client = OperationClient(compute, providers, local_defaults())
        payload = {
            "contract_version": 1,
            "operation": "predict",
            "model": "",
            "pack": "",
            "checkpoint": "",
            "config": {},
            "output": ".",
            "options": {
                "task_profiles": [self.TASK, "segmentation.semantic.v1"], "uri": "/nowhere"
            },
        }
        scope = OperationScope("plan_ops", 1, "run_ops", Stage.RUN)
        with self.assertRaises(ValidationError) as caught:
            client.request(Submission(scope, "step"), Job(payload))
        self.assertEqual(caught.exception.code, "invalid_arguments")
        self.assertIn("one task_contract", str(caught.exception))


class UnlabeledDatasetTests(unittest.TestCase):
    """A Job naming ``options.request.unlabeled_dataset`` stages a derived snapshot whose manifest
    rows carry only the identities a prediction needs — never the annotations: a sealed
    benchmark's labels leave the staged inputs and reach ``evaluate_predictions`` Jobs only."""

    def test_an_inference_jobs_dataset_stages_stripped_of_its_annotations(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        providers = WorkspaceProviders(Path(directory.name), defaults=local_defaults())
        artifacts = providers.artifacts
        manifest = artifacts.put_stream(
            io.BytesIO(
                (
                    json.dumps(
                        {
                            "sample_id": "s0",
                            "file_name": "a.png",
                            "target": [1.0, 2.0],  # the label
                            "boxes": [[0, 0, 4, 4]],
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {
                            "sample_id": "s1",
                            "file_name": "b.png",
                            "group_id": "g0",
                            "grounding": {
                                "expression_id": "e1",
                                "sent_id": "x",
                                "expression": "the cat",
                                "regions": [{"bbox": [0, 0, 1, 1]}],  # the label
                            },
                        }
                    )
                    + "\n"
                ).encode()
            ),
            ArtifactSchema.DATASET_FILE,
        )
        image = artifacts.put_stream(io.BytesIO(b"png-bytes"), ArtifactSchema.DATASET_FILE)
        bundle = artifacts.put_json(
            {
                "schema": "khai.dataset.v1",
                "role": "benchmark",
                "format": "detection.grounding.v1",
                "manifest": "annotations.jsonl",
                "files": {"annotations.jsonl": manifest, "images/a.png": image},
            },
            ArtifactSchema.DATASET,
        )
        compute = SimpleNamespace(offers=lambda: None)
        client = OperationClient(compute, providers, local_defaults())
        payload = {
            "contract_version": 1,
            "operation": "predict",
            "model": "",
            "pack": "",
            "checkpoint": "",
            "config": {},
            "output": ".",
            "options": {"request": {"unlabeled_dataset": bundle}, "uri": "/nowhere"},
        }
        scope = OperationScope("plan_ops", 1, "run_ops", Stage.RUN)
        # the bundle is a Job input: its manifest and images stage as the reference's nested files
        request, _ = client.request(Submission(scope, "step"), Job(payload, (bundle,)))

        derived = request["payload"]["options"]["request"]["unlabeled_dataset"]
        self.assertNotEqual(derived["sha256"], bundle["sha256"])
        document = artifacts.read_json(derived)
        rows = [
            json.loads(line)
            for line in artifacts.path(document["files"]["annotations.jsonl"])
            .read_text()
            .splitlines()
            if line.strip()
        ]
        # identities and the expression stay, every annotation is gone
        self.assertEqual(
            rows,
            [
                {"sample_id": "s0", "file_name": "a.png"},
                {
                    "sample_id": "s1",
                    "file_name": "b.png",
                    "group_id": "g0",
                    "grounding": {
                        "expression_id": "e1",
                        "sent_id": "x",
                        "expression": "the cat",
                    },
                },
            ],
        )
        staged = {entry["sha256"] for entry in request["inputs"]}
        self.assertNotIn(bundle["sha256"], staged)  # the sealed bundle itself
        self.assertNotIn(manifest["sha256"], staged)  # the labeled manifest
        self.assertIn(document["files"]["annotations.jsonl"]["sha256"], staged)
        self.assertIn(image["sha256"], staged)  # inference reads the images

    def test_the_derived_snapshot_indexes_without_annotations(self):
        """The derived (``unlabeled``) snapshot still reads with ``dataset_rows``: its rows carry
        only the identities a prediction needs, so a row is checked against the unlabeled form,
        not the task's annotation schema (``retrieval.identities`` requires the ``identity``
        label an inference Job must never see)."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        providers = WorkspaceProviders(Path(directory.name), defaults=local_defaults())
        artifacts = providers.artifacts
        manifest = artifacts.put_stream(
            io.BytesIO(
                (
                    json.dumps(
                        {
                            "sample_id": "q0",
                            "file_name": "a.png",
                            "identity": "p1",  # the label an inference Job never sees
                            "role": "query",
                            "caption": "a person",
                            "embedding": [0.0, 1.0],
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {
                            "sample_id": "g0",
                            "file_name": "b.png",
                            "identity": "p1",
                            "role": "gallery",
                        }
                    )
                    + "\n"
                ).encode()
            ),
            ArtifactSchema.DATASET_FILE,
        )
        image_a = artifacts.put_stream(io.BytesIO(b"a"), ArtifactSchema.DATASET_FILE)
        image_b = artifacts.put_stream(io.BytesIO(b"b"), ArtifactSchema.DATASET_FILE)
        bundle = artifacts.put_json(
            {
                "schema": "khai.dataset.v1",
                "role": "proxy",
                "format": "retrieval.identities",
                "manifest": "annotations.jsonl",
                "files": {
                    "annotations.jsonl": manifest,
                    "images/a.png": image_a,
                    "images/b.png": image_b,
                },
            },
            ArtifactSchema.DATASET,
        )
        compute = SimpleNamespace(offers=lambda: None)
        client = OperationClient(compute, providers, local_defaults())
        payload = {
            "contract_version": 1,
            "operation": "predict",
            "model": "",
            "pack": "",
            "checkpoint": "",
            "config": {},
            "output": ".",
            "options": {"request": {"unlabeled_dataset": bundle}, "uri": "/nowhere"},
        }
        scope = OperationScope("plan_ops", 1, "run_ops", Stage.RUN)
        request, _ = client.request(
            Submission(scope, "step"), Job(payload, (bundle,))
        )
        derived = request["payload"]["options"]["request"]["unlabeled_dataset"]
        document = artifacts.read_json(derived)
        self.assertIs(document["unlabeled"], True)
        _, indexed, _ = dataset_rows(artifacts, derived, "proxy")
        self.assertEqual(set(indexed), {"q0", "g0"})
        for row in indexed.values():
            self.assertNotIn("identity", row)


class KilledJobTests(unittest.TestCase):
    def test_a_job_its_host_killed_fails_its_step_with_job_killed_and_what_to_do(self):
        """Not its work's failure and not retried by itself: the plan fails and the user resumes it."""
        request = {"plan_id": "plan-a", "project_id": "r1.run", "idempotency_key": "a" * 64}
        status = JobStatus(JobState.FAILED, "job_killed: its host killed it", 0.0, "job_killed")
        error = OperationClient.__new__(OperationClient)._failed(request, status)
        self.assertEqual((error.info.code, error.info.retryable), ("job_killed", False))
        self.assertIn("its host killed it", error.info.message)
        self.assertIn("resume the plan", error.info.details["remediation"])

    def test_a_job_its_worker_stopped_fails_its_step_with_its_code_and_is_not_retried_by_itself(self):
        """The worker stopped it when its accounting database failed: the plan fails and resumes by itself."""
        request = {"plan_id": "plan-a", "project_id": "r1.run", "idempotency_key": "a" * 64}
        code = "worker_accounting_unavailable"
        status = JobStatus(JobState.FAILED, f"{code}: the worker stopped it", 0.0, code)
        error = OperationClient.__new__(OperationClient)._failed(request, status)
        self.assertEqual((error.info.code, error.info.retryable), (code, False))
        self.assertIn("resumes by itself", error.info.details["remediation"])
