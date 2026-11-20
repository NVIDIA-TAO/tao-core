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
from khai.core.cv.schema.packs import WORKER_MODULE, PackResult
from khai.core.cv.vocab import Operation
from khai.op import container, plugins, progress
from khai.op.plugins import StackPlugin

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
        # a fake stack providing the operations the container tests exercise (profile service, evaluate/train/mine/compile)
        fake = StackPlugin(name="fake", operations=frozenset({Operation.PROFILE, Operation.EVALUATE, Operation.TRAIN,
                                                            Operation.MINE, Operation.COMPILE}),
                           packs_root=None, register=lambda tables: None)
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
        with mock.patch.dict(plugins.registries().services, {Operation.PROFILE: operation}):
            return container.run(paths, self.values)

    @staticmethod
    def lines(paths):
        return [json.loads(line) for line in (paths.directory / PROGRESS_FILE).read_text().splitlines()]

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
        data = StackPlugin(name="data", operations=frozenset({Operation.PROFILE}), packs_root=None,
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
        data = StackPlugin(name="data", operations=frozenset({Operation.PROFILE}), packs_root=None,
                           register=lambda tables: None)
        model_ops = frozenset({Operation.TRAIN, Operation.MINE})
        model = StackPlugin(name="model", operations=model_ops, packs_root=None,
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
        self.assertEqual(list(described["verbs"]), ["run", "idle", "check", "describe"])
        self.assertEqual(set(described["capabilities"]["job_states"]), {"succeeded", "failed", "unknown"})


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
