# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stack may offer an operation under a name of its own (one ``vocab.Operation`` does not list):
``khai-op describe`` reports it, ``khai-op run`` accepts a Job of it and runs the component the Job
names, and a name no active stack offers is refused ``unsupported_operation``.
"""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

from khai.core.cv.container import RESULT_FILE, Exit, JobRequest, Root, Stage
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.vocab import Operation
from khai.op import container, plugins
from khai.op.plugins import StackPlugin

OWN = "toy_measure"  # the stack's own operation name
COMPONENT = "toy.measure"
MEASURED = {"schema_version": 1, "latency_ms": 24.0}
NO_GPUS = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": ""}


class Measure:
    """The stack's component: it answers every request with ``MEASURED``."""

    descriptor = ComponentDescriptor(id=COMPONENT, version="1.0.0", kind="measurement")

    def invoke(self, request):
        return dict(MEASURED)


def toy_stack() -> StackPlugin:
    """A stack that offers ``OWN`` and registers the component its Jobs run."""
    return StackPlugin(name="toy", operations=frozenset({OWN}), packs_root=None,
                           khai_api={"op": 1, "core": 1},
                       register=lambda tables: tables.components.append(lambda job: [Measure()]))


@contextmanager
def only_the_toy_stack():
    """The toy stack as the one active plug-in (gear packages installed here stay inactive)."""
    # the patch exits before the plug-in does, so its teardown reload looks for no stack that left
    with plugins.installed(toy_stack()), mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "toy", **NO_GPUS}):
        plugins.reset()
        try:
            yield
        finally:
            plugins.reset()


def run_job(root: Path, operation: str) -> tuple[Exit, dict]:
    """Run one Job of ``operation`` that names the toy component; its exit code and ``result.json``."""
    values = {**container.settings(), "cancel_poll_s": 0,
              "roots": {name: str(root / "khai" / name) for name in Root.values()}}
    payload = {"contract_version": 1, "operation": operation, "model": "", "pack": "", "checkpoint": "",
               "config": {}, "output": ".", "options": {"component": COMPONENT, "request": {}}}
    directory = Path(values["roots"][Root.JOBS]) / "plan_1" / "project_1" / operation
    (directory / "inputs").mkdir(parents=True)
    request = {"schema_version": 1, "operation": operation, "payload_type": OPERATION_TYPE, "payload": payload,
               "plan_id": "plan_1", "project_id": "project_1", "run_id": "run_1", "step_id": operation,
               "stage": Stage.RUN.value, "idempotency_key": operation}
    (directory / "job.json").write_text(json.dumps(JobRequest.check(request, "job")))
    paths = container.JobPaths(directory / "job.json", directory / "inputs", directory / "outputs")
    code = container.run(paths, values)
    return code, json.loads((paths.outputs / RESULT_FILE).read_text())


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path.resolve()


def test_the_name_is_not_a_base_operation():
    assert OWN not in Operation.values()


def test_describe_reports_the_stacks_own_operation():
    with only_the_toy_stack():
        described = container.describe()

    # every image with a stack runs code bundles and scorer bundles
    assert described["operations"] == {OWN: 1, "run_code": 1, "read_source": 1, "evaluate_predictions": 1}
    assert described["capabilities"]["stacks"] == {"toy": {OWN: []}}


def test_a_job_of_the_stacks_own_operation_runs_its_component(root):
    with only_the_toy_stack():
        code, result = run_job(root, OWN)
        report = json.loads((root / "khai" / Root.JOBS / "plan_1" / "project_1" / OWN / "outputs"
                             / result["report"]).read_text())

    assert (code, result["status"], result["operation"]) == (Exit.SUCCEEDED, "succeeded", OWN)
    assert report == MEASURED


def test_an_operation_no_active_stack_offers_is_refused_naming_it(root):
    with only_the_toy_stack():
        code, result = run_job(root, "toy_levitate")

    assert code != Exit.SUCCEEDED
    assert result["error"]["code"] == "unsupported_operation"
    assert "toy_levitate" in result["error"]["message"] and "toy" in result["error"]["message"]
