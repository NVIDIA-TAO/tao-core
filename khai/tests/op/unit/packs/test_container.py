# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The operation container (``khai.op.container``): per-Job directories under injected mount
roots, progress, cooperative cancel and deadline, usage, the path roots, ``describe`` and ``idle``."""
import io
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from khai.core.cv import container as core_container
from khai.core.cv.catalog.reader import task_digest, task_profiles
from khai.core.cv.container import (
    CANCEL_FILE,
    CONTRACT_VERSION,
    IMAGE_DIGEST_ENV,
    MANIFEST_FILE,
    PROGRESS_FILE,
    RESULT_FILE,
    Exit,
    JobFailure,
    JobRequest,
    Root,
    Stage,
)
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema.metrics import definition_digest
from khai.core.cv.schema.packs import WORKER_MODULE, PackJob, PackResult
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op import api, container, flows, plugins, progress
from khai.op import tasks as op_tasks
from khai.op.datasets import get_format
from khai.op.decisions import Decision
from khai.op.plugins import StackPlugin
from khai.op.tasks.installed import _INSTALLED

TOY_GEAR = Path(__file__).resolve().parents[3] / "fixtures" / "toy_gear"
# The toy gear's ``toy_choice`` decision as its image registers it: describe() takes the point's
# input and output schemas from the registered decision, so the fixture's document needs it.
TOY_CHOOSE = Decision(
    component="toy.choose",
    point="toy_choice",
    input_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "subject"],
        "properties": {"schema_version": {"const": 1}, "subject": {"type": "string", "minLength": 1}},
    },
    output_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "choice"],
        "properties": {
            "schema_version": {"const": 1},
            "choice": {"type": "string", "enum": ["left", "right"]},
        },
    },
    decide=lambda call: {"schema_version": 1, "choice": "left"},
)
SERVICE_JOB = {"contract_version": 1, "operation": "profile", "model": "", "pack": "", "checkpoint": "", "config": {},
               "output": ".", "options": {}}
NO_GPUS = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": ""}


class FakeOperation:
    """A dataset service stand-in: writes one object, then ticks ``steps`` times; writes the Job's cancel file at
    ``cancel_at`` (None: never)."""

    def __init__(self, steps, cancel_at=None):
        self.steps, self.cancel_at, self.ticks = steps, cancel_at, 0

    def __call__(self, options, artifacts):
        artifacts.put_json({"partial": True}, "khai.cv.result.v1")
        for step in progress.current().each("fake", range(self.steps)):
            self.ticks += 1
            if step == self.cancel_at:
                (progress.current().cancel).touch()
        return {"steps": self.steps}


class ContainerTests(unittest.TestCase):
    def setUp(self):
        # a fake stack providing the operations the container tests exercise (profile service, evaluate/train/mine/compile);
        # its ``config_package`` is the harness suites' fixture models — the describe document's catalog and
        # configurations need a declared model configuration. With a gear package installed its own
        # ``config_package`` already declares models (and the fixture ids would collide), so the fixture
        # models are added only when no active plug-in declares configurations
        fixture_models = None if any(plugin.config_package for plugin in plugins.active()) else "fixture_models"
        fake = StackPlugin(name="fake", operations=frozenset({"profile", "evaluate", "train",
                                                            "mine", "compile"}),
                           packs_root=None, config_package=fixture_models,
                               khai_api={"op": 1, "core": 1},
                           register=lambda tables: None)
        self._installed = plugins.installed(fake)
        self._installed.__enter__()
        self.addCleanup(self._installed.__exit__, None, None, None)
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.values = {**container.settings(), "cancel_poll_s": 0,
                       "roots": {name: str(self.root / "khai" / name) for name in Root.values()}}
        environment = mock.patch.dict(os.environ, NO_GPUS)
        environment.start()
        self.addCleanup(environment.stop)

    def tearDown(self):
        self.directory.cleanup()

    def job(self, payload, name="job_1", **fields):
        """A Job directory under the jobs root, as the host lays it out: ``job.json``, ``inputs/`` and ``outputs/``."""
        directory = Path(self.values["roots"][Root.JOBS]) / "plan_1" / "project_1" / name
        (directory / "inputs").mkdir(parents=True)
        request = {"schema_version": 1, "operation": payload["operation"], "payload_type": OPERATION_TYPE, "payload": payload,
                   "plan_id": "plan_1", "project_id": "project_1", "run_id": "run_1", "step_id": name, "stage": Stage.RUN.value,
                   "idempotency_key": name, **fields}
        (directory / "job.json").write_text(json.dumps(JobRequest.check(request, "job")))
        return container.JobPaths(directory / "job.json", directory / "inputs", directory / "outputs")

    def run_fake(self, paths, operation):
        with mock.patch.dict(plugins.registries().services, {"profile": operation}):
            return container.run(paths, self.values)

    @staticmethod
    def lines(paths):
        return [json.loads(line) for line in (paths.directory / PROGRESS_FILE).read_text().splitlines()]

    def test_a_service_job_installs_the_task_contract_its_inputs_stage(self):
        """A service Job's ``task_contract`` (kind ``khai/task-contract@1``) installs its profile
        before the service runs: ``snapshot``/``check_disjoint`` resolve a format's layout from the
        live task table, so a task this image does not declare must arrive with the Job."""
        document = task_profiles()["segmentation.semantic.v1"].model_dump(mode="json")
        document["id"] = "fixture.staged.v1"
        document["annotation"]["data_format"] = "fixture.staged"
        sha256 = task_digest(TaskProfile.parse(document))
        seen = {}

        def reads_format(options, artifacts):
            seen["tasks"] = list(get_format("fixture.staged").task_profiles)
            return {"ok": True}

        paths = self.job({**SERVICE_JOB, "task_contract": {"sha256": sha256, "path": sha256}})
        (paths.inputs / sha256).write_text(json.dumps(document))
        self.addCleanup(_INSTALLED.pop, "fixture.staged.v1", None)
        self.addCleanup(op_tasks._BUILT.pop, "fixture.staged.v1", None)
        self.assertEqual(self.run_fake(paths, reads_format), Exit.SUCCEEDED)
        self.assertEqual(seen["tasks"], ["fixture.staged.v1"])

    def test_a_job_runs_in_its_own_directory_and_reports_progress_usage_and_the_image(self):
        paths, operation = self.job(SERVICE_JOB), FakeOperation(steps=3)
        with mock.patch.dict(os.environ, {IMAGE_DIGEST_ENV: "sha256:" + "a" * 64}):
            self.assertEqual(self.run_fake(paths, operation), Exit.SUCCEEDED)
        result = PackResult.check(json.loads((paths.outputs / RESULT_FILE).read_text()))
        self.assertEqual((result["status"], result["container_contract"], result["image"]), ("succeeded", CONTRACT_VERSION, "sha256:" + "a" * 64))
        self.assertEqual(result["usage"]["gpu_seconds"], 0)
        self.assertEqual([(line["phase"], line["step"], line["message"]) for line in self.lines(paths)],
                         [("fake", 0, None), ("fake", 2, None), ("end", None, "succeeded")])   # the last step is held to the end
        manifest = json.loads((paths.outputs / MANIFEST_FILE).read_text())
        self.assertEqual((manifest["idempotency_key"], manifest["exit_code"]), ("job_1", 0))
        self.assertEqual(self.run_fake(paths, operation), Exit.SUCCEEDED)        # the same key: not run again
        self.assertEqual(operation.ticks, 3)

    def test_a_cancel_file_mid_flow_ends_the_job_cancelled_with_a_partial_result(self):
        paths, operation = self.job(SERVICE_JOB), FakeOperation(steps=5, cancel_at=1)
        self.assertEqual(self.run_fake(paths, operation), Exit.CANCELLED)
        self.assertEqual(operation.ticks, 2)                                       # stopped at the tick after the cancel
        failure = JobFailure.parse(json.loads((paths.outputs / RESULT_FILE).read_text()))
        self.assertEqual((failure.status, failure.error["code"], failure.error["category"]), ("cancelled", "cancelled", "cancelled"))
        manifest = json.loads((paths.outputs / MANIFEST_FILE).read_text())
        self.assertEqual(manifest["exit_code"], Exit.CANCELLED)
        self.assertTrue(any(entry["path"].startswith("objects/") for entry in manifest["files"]))   # complete outputs
        self.assertEqual(self.lines(paths)[-1]["message"], "cancelled")
        (paths.directory / CANCEL_FILE).unlink()                                    # a cancelled key runs again
        self.assertEqual(self.run_fake(paths, FakeOperation(steps=2)), Exit.SUCCEEDED)

    def test_a_past_deadline_cancels_before_any_work(self):
        paths, operation = self.job(SERVICE_JOB, deadline="2000-01-01T00:00:00Z", progress_every_s=1), FakeOperation(steps=2)
        self.assertEqual(self.run_fake(paths, operation), Exit.CANCELLED)
        self.assertEqual(operation.ticks, 0)
        self.assertEqual(json.loads((paths.outputs / RESULT_FILE).read_text())["error"]["code"], "deadline_passed")

    def test_a_path_outside_the_roots_and_the_job_directory_is_a_usage_error(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        pack = self.root / "pack"
        pack.mkdir(parents=True, exist_ok=True)
        (pack / "manifest.json").write_text(json.dumps({"id": "probe", "entry": "pack.py:Pack", "tasks": ["segmentation.referring.v1"],
                                                       "requirements": {"device": "cpu"}, "defaults": {}}))
        native = {**SERVICE_JOB, "operation": "evaluate", "model": "my-model", "pack": str(pack),
                  "checkpoint": str(Path(outside.name) / "model.pth"),
                  "dataset": {"manifest": "data.jsonl", "images": "images"}}
        paths = self.job(native)
        self.assertEqual(container.run(paths, self.values), Exit.USAGE)
        error = JobFailure.parse(json.loads((paths.outputs / RESULT_FILE).read_text())).error
        self.assertEqual(error["code"], "invalid_arguments")
        self.assertIn("outside the mounted roots", error["message"])
        models = Path(self.values["roots"][Root.MODELS])
        inside = container.native_job({**native, "checkpoint": str(models / "a" / "model.pth")}, paths)   # data: in --inputs
        container.require_inside(inside, container.places(paths, JobRequest.parse(json.loads(paths.job.read_text())), self.values["roots"]))

    def test_the_keys_the_engine_injects_do_not_fail_the_jobs_pack_validation(self):
        pack = self.root / "pack"
        pack.mkdir(parents=True, exist_ok=True)
        models = Path(self.values["roots"][Root.MODELS])
        (models / "a").mkdir(parents=True)
        (models / "a" / "model.pth").write_text("x")
        native = {**SERVICE_JOB, "operation": "evaluate", "model": "my-model", "pack": str(pack),
                  "checkpoint": "a/model.pth", "output": "."}
        resolved = container.native_job(native, self.job(native))
        self.assertIn("inputs_dir", resolved)
        PackJob.check(flows.pack_payload(resolved), "job")   # the check open_pack applies; engine keys are its own

    def test_a_payload_may_carry_the_staged_task_contract_and_scorer_bundle_references(self):
        # the host stages each by digest next to the Job's inputs and names it in the payload
        # ({sha256, path}); a Job's PackJob check must not refuse either key.
        sha = "a" * 64
        PackJob.check({**SERVICE_JOB, "operation": "evaluate_predictions",
                       "task_contract": {"sha256": sha, "path": sha},
                       "scorer_bundle": {"sha256": sha, "path": sha}}, "job")

    def test_the_operations_log_records_also_go_to_the_jobs_stderr_for_its_worker(self):
        paths, operation, stderr = self.job(SERVICE_JOB), FakeOperation(steps=1), io.StringIO()
        with mock.patch.object(sys, "__stderr__", stderr):
            self.assertEqual(self.run_fake(paths, operation), Exit.SUCCEEDED)
        echoed = stderr.getvalue().splitlines()
        self.assertIn("INFO khai.op.container: operation profile (run), key job_1", echoed)
        self.assertEqual(echoed[-1], "INFO khai.op.container: exit 0")
        logged = (paths.outputs / container.LOG_FILE).read_text().splitlines()
        self.assertEqual([line.split(": ", 1)[1] for line in echoed], logged)  # the same records as operation.log
        self.assertFalse(any(isinstance(item, logging.StreamHandler) and item.stream is stderr
                             for item in logging.getLogger().handlers))  # removed once the Job ended

    def test_khai_stack_refuses_operations_outside_the_active_plugins_before_any_work(self):
        paths = self.job({**SERVICE_JOB, "operation": "train"})
        # a "data" stack that provides only profile: train is outside the active plugins
        data = StackPlugin(name="data", operations=frozenset({"profile"}), packs_root=None,
                               khai_api={"op": 1, "core": 1},
                           register=lambda tables: None)
        with plugins.installed(data), mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "data"}):
            plugins.reset()
            try:
                code = container.run(paths, self.values)
            finally:
                plugins.reset()
        self.assertNotEqual(code, Exit.SUCCEEDED)
        error = JobFailure.parse(json.loads((paths.outputs / RESULT_FILE).read_text())).error
        self.assertEqual(error["code"], "unsupported_operation")
        self.assertIn("train", error["message"])
        self.assertIn("data", error["message"])
        self.assertFalse((paths.outputs / "checkpoint").exists())
        objects = paths.outputs / "objects"
        produced = list(objects.iterdir()) if objects.exists() else []
        self.assertEqual(produced, [])   # nothing was produced

    def test_khai_stack_accepts_the_active_stacks_operations_and_refuses_the_rest(self):
        train = self.job({**SERVICE_JOB, "operation": "train"}, name="job_train")
        mine = self.job({**SERVICE_JOB, "operation": "mine",
                         "options": {"component": "dataset.annotated-neighbor-selector", "request": {}}},
                        name="job_mine")
        compile_ = self.job({**SERVICE_JOB, "operation": "compile"}, name="job_compile")
        data = StackPlugin(name="data", operations=frozenset({"profile"}), packs_root=None,
                               khai_api={"op": 1, "core": 1},
                           register=lambda tables: None)
        model_ops = frozenset({"train", "mine"})
        model = StackPlugin(name="model", operations=model_ops, packs_root=None,
                                khai_api={"op": 1, "core": 1},
                            register=lambda tables: None)
        env = {plugins.KHAI_STACK_ENV: "model,data"}
        with plugins.installed(data), plugins.installed(model), mock.patch.dict(os.environ, env):
            plugins.reset()
            try:
                train_code, mine_code, compile_code = (container.run(paths, self.values)
                                                       for paths in (train, mine, compile_))
            finally:
                plugins.reset()
        for paths, code in ((train, train_code), (mine, mine_code)):
            self.assertNotEqual(code, Exit.SUCCEEDED)                          # these Jobs have no real pack; they fail inside
            error = JobFailure.parse(json.loads((paths.outputs / RESULT_FILE).read_text())).error
            self.assertNotEqual(error["code"], "unsupported_operation")        # but they are NOT refused: they ran
        self.assertNotEqual(compile_code, Exit.SUCCEEDED)
        error = JobFailure.parse(json.loads((compile_.outputs / RESULT_FILE).read_text())).error
        self.assertEqual(error["code"], "unsupported_operation")
        self.assertEqual(compile_code, Exit.FAILED)                            # unsupported_operation maps to a failed Job

    def test_sealed_data_is_a_root_only_for_a_final_benchmark_job(self):
        paths, sealed = self.job(SERVICE_JOB), Path(self.values["roots"][Root.SEALED])
        for stage, allowed in ((Stage.RUN, False), (Stage.FINAL_BENCHMARK, True)):
            request = JobRequest.parse({**json.loads(paths.job.read_text()), "stage": stage.value})
            self.assertEqual(sealed in container.places(paths, request, self.values["roots"]), allowed)

    def test_an_unreadable_request_is_a_usage_error_with_a_typed_result(self):
        paths = self.job(SERVICE_JOB)
        paths.job.write_text(json.dumps({"operation": "profile"}))
        self.assertEqual(container.run(paths, self.values), Exit.USAGE)
        self.assertEqual(json.loads((paths.outputs / RESULT_FILE).read_text())["status"], "failed")

    def test_gpu_seconds_count_the_visible_gpus(self):
        for environment, gpus in (({"CUDA_VISIBLE_DEVICES": "0,1"}, 2), ({"CUDA_VISIBLE_DEVICES": "-1"}, 0),
                                  ({"NVIDIA_VISIBLE_DEVICES": "GPU-a"}, 1), ({"NVIDIA_VISIBLE_DEVICES": "void"}, 0)):
            with self.subTest(environment=environment), mock.patch.dict(os.environ, environment):
                if "CUDA_VISIBLE_DEVICES" not in environment:
                    os.environ.pop("CUDA_VISIBLE_DEVICES")
                self.assertEqual(container.visible_gpus(), gpus)

    def test_describe_lists_idle_and_contract_two(self):
        described = container.describe()
        self.assertEqual(described["container_contract"], CONTRACT_VERSION)
        self.assertEqual(list(described["verbs"]), ["check", "describe", "idle", "run"])
        self.assertEqual(set(described["capabilities"]["job_states"]), {"succeeded", "failed", "unknown"})
        catalog = described["capabilities"]["catalog"]
        self.assertTrue(catalog)  # the declared models' catalog (fixture or gear models)
        for entry in catalog.values():
            self.assertTrue(entry["operations"])
        self.assertEqual(
            set(described["capabilities"]["configurations"]), set(catalog)
        )

    def test_describe_gives_the_same_bytes_whatever_order_the_plug_ins_load(self):
        # ``entry_points()`` order is not stable across images: the document's key order must not
        # follow it, so the same image describes to the same bytes.
        first = StackPlugin(name="aaa_first", operations=frozenset({"evaluate"}),
                                khai_api={"op": 1, "core": 1},
                            packs_root=None, register=lambda tables: None)
        second = StackPlugin(name="zzz_second", operations=frozenset({"train"}),
                                 khai_api={"op": 1, "core": 1},
                             packs_root=None, register=lambda tables: None)
        with plugins.installed(first), plugins.installed(second):
            forward = json.dumps(container.describe())
        with plugins.installed(second), plugins.installed(first):
            backward = json.dumps(container.describe())
        self.assertEqual(forward, backward)

    def test_describe_sorts_the_keys_of_every_mapping_and_keeps_each_list_in_order(self):
        def unsorted(value, path="document"):
            if isinstance(value, dict):
                own = [path] if list(value) != sorted(value) else []
                return own + [found for key, item in value.items() for found in unsorted(item, f"{path}.{key}")]
            if isinstance(value, list):
                return [found for index, item in enumerate(value) for found in unsorted(item, f"{path}[{index}]")]
            return []

        described = container.describe()
        self.assertEqual(unsorted(described), [])
        catalog = described["capabilities"]["catalog"]
        self.assertTrue(catalog)  # fixture or gear models: whichever pack declares them
        operations = next(iter(catalog.values()))["operations"]
        self.assertNotEqual(operations, sorted(operations))  # a list is the manifest's own order

    def test_describe_publishes_each_models_configuration(self):
        # each catalog model's configuration is its ``{"schema", "defaults", "tunable"}`` — fixture
        # or gear models (the siglip2-pas golden is the offers-path test's, gear-free)
        configurations = container.describe()["capabilities"]["configurations"]
        self.assertTrue(configurations)
        for entry in configurations.values():
            self.assertTrue(entry["schema"])
            self.assertTrue(entry["defaults"])
            self.assertIsInstance(entry["tunable"], dict)

    def test_describe_publishes_the_plug_ins_gear_declarations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gear.yaml").write_text('name: toy_gear\ntitle: Toy gear\n')
            (root / "steps.yaml").write_text(
                "toy_step:\n  kind: checker\n  operation: null\n  summary: A toy step.\n"
            )
            (root / "workflows").mkdir()
            (root / "workflows" / "toy.yaml").write_text('id: toy\nversion: 1\ntitle: Toy\n')
            plugin = StackPlugin(name="toy", operations=frozenset(), packs_root=None,
                                     khai_api={"op": 1, "core": 1},
                                 register=lambda tables: None, gear_root=root)
            with plugins.installed(plugin):
                gears = container.describe()["capabilities"]["gears"]
        self.assertEqual(
            gears["toy_gear"],
            {"gear": {"name": "toy_gear", "title": "Toy gear"},
             "steps": {"toy_step": {"kind": "checker", "operation": None, "summary": "A toy step."}},
             "components": {},
             "workflows": {"toy": {"id": "toy", "version": 1, "title": "Toy"}},
             "decisions": {}},
        )

    def test_describe_publishes_the_toy_gears_folder_as_its_fixture_document(self):
        # tests/fixtures/toy_gear/describe.json is what describe() publishes for the toy gear's
        # gear/ folder: its components.yaml travels under capabilities.gears.<name>.components,
        # and its decisions need the components an active plug-in registers (``toy.choose``)
        plugin = StackPlugin(name="toy", operations=frozenset(), packs_root=None,
                             register=lambda tables: tables.decisions.add(TOY_CHOOSE),
                                 khai_api={"op": 1, "core": 1},
                             gear_root=TOY_GEAR / "gear")
        # KHAI_STACK scopes the active stacks to the toy plug-in (the environment's own gear
        # packages stay installed but inactive); the patch exits before the plug-in does, so its
        # teardown reload does not look for a stack that just left.
        with plugins.installed(plugin), \
                mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "toy"}):
            plugins.active.cache_clear()  # re-read KHAI_STACK for this block
            gears = container.describe()["capabilities"]["gears"]
        fixture = json.loads((TOY_GEAR / "describe.json").read_text())["capabilities"]["gears"]
        self.assertEqual(gears, fixture)
        self.assertEqual(gears["toy_gear"]["components"]["toy.count"]["operation"], "profile")

    def test_describe_refuses_a_components_file_the_check_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "components.yaml").write_text("toy.count:\n  operation: profile\n")
            plugin = StackPlugin(name="toy", operations=frozenset(), packs_root=None,
                                     khai_api={"op": 1, "core": 1},
                                 register=lambda tables: None, gear_root=root)
            with plugins.installed(plugin), self.assertRaises(ValidationError) as caught:
                container.describe()
        self.assertEqual(caught.exception.code, ErrorCode.SCHEMA.value)
        self.assertIn("component toy.count", str(caught.exception))

    def test_describe_publishes_each_declared_task_contract_with_its_digest(self):
        # ``capabilities.tasks``: the task profiles the declaring stacks' ``tasks`` packages hold,
        # each with the ``task_digest`` the host checks a Job's staged contract against
        published = container.describe()["capabilities"]["tasks"]
        profiles = task_profiles()
        self.assertEqual(set(published), set(profiles))
        self.assertTrue(published)  # fixture or gear tasks: whichever spec declares them
        for task_id, entry in published.items():
            profile = profiles[task_id]
            self.assertEqual(entry["sha256"], task_digest(profile))
            self.assertEqual(entry["contract"], profile.model_dump(mode="json"))

    def test_describe_publishes_task_and_gear_metrics_with_their_digests(self):
        # ``capabilities.metrics``: every metric of the declared task contracts plus the metrics a
        # declaring gear declares (``gear.yaml`` ``metrics:`` / ``metrics.yaml``)
        published = container.describe()["capabilities"]["metrics"]
        task_metrics = {
            metric.id: metric
            for profile in task_profiles().values()
            for metric in profile.metrics
        }
        for metric_id, metric in task_metrics.items():
            self.assertEqual(published[metric_id]["sha256"], definition_digest(metric))
            self.assertEqual(published[metric_id]["definition"], metric.model_dump(mode="json"))

    def test_describe_publishes_each_declaring_stacks_registered_scorers(self):
        # ``capabilities.scoring``: the task ids this image's declaring stacks register a scorer
        # for, as ``<module>:<qualname>`` (10e adds the scorer's code bundle to the Job)
        published = container.describe()["capabilities"]["scoring"]
        packages = tuple(
            plugin.register.__module__.partition(".")[0] for plugin in plugins.declaring()
        )
        expected = {
            profile: scorer
            for profile, scorer in plugins.registries().scorers.items()
            if any(scorer.__module__ == package or scorer.__module__.startswith(package + ".")
                   for package in packages)
        }
        self.assertEqual(set(published), set(expected))
        for task_id, scorer in expected.items():
            self.assertEqual(
                published[task_id]["scorer"], f"{scorer.__module__}:{scorer.__qualname__}"
            )

    def test_describe_refuses_one_metric_id_under_two_definitions(self):
        # a gear metric colliding with a declared task metric under a different definition is a
        # schema error, not a silent second entry
        profile = task_profiles()["segmentation.semantic.v1"]
        metric = next(m for m in profile.metrics if m.id == "miou")
        conflicting = {**metric.model_dump(mode="json"), "unit": "pixels"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gear.yaml").write_text('name: toy_gear\ntitle: Toy gear\n')
            (root / "metrics.yaml").write_text(
                yaml.safe_dump([conflicting])
            )
            plugin = StackPlugin(name="toy", operations=frozenset(), packs_root=None,
                                     khai_api={"op": 1, "core": 1},
                                 register=lambda tables: None, gear_root=root)
            with plugins.installed(plugin), self.assertRaises(ValidationError) as caught:
                container.describe()
        self.assertEqual(caught.exception.code, ErrorCode.SCHEMA.value)
        self.assertIn("miou", str(caught.exception))


class IdleTests(unittest.TestCase):
    def test_idle_prints_a_ready_line_touches_its_heartbeat_and_exits_cleanly_on_sigterm(self):
        with tempfile.TemporaryDirectory() as directory:
            heartbeat = Path(directory) / "alive"
            worker = subprocess.Popen([sys.executable, "-m", WORKER_MODULE, "idle", "--heartbeat", str(heartbeat)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                ready = json.loads(worker.stdout.readline())
                self.assertEqual((ready["ready"], ready["contract"]), (True, CONTRACT_VERSION))
                self.assertTrue(heartbeat.is_file())
                worker.send_signal(signal.SIGTERM)
                self.assertEqual(worker.wait(timeout=30), Exit.SUCCEEDED, worker.stderr.read())
            finally:
                worker.kill()
                worker.communicate()


if __name__ == "__main__":
    unittest.main()


def test_the_core_container_contract_carries_the_same_op_major():
    """``core_container.OP_API_MAJOR`` is the host-side copy of ``api.API_VERSION[0]`` (harness reads the
    image contract's constants, never khai.op): bump both together."""
    assert core_container.OP_API_MAJOR == api.API_VERSION[0]
