# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fourth image's layout preparation through describe, routing, verified staging and the worker."""

import json
import shutil

import pytest
from describe_fixtures import documents

from khai.core.cv.container import Exit, JobState, JobStatus, Stage
from khai.core.cv.defaults import load
from khai.core.cv.payloads import SERVICE_TYPE
from khai.core.cv.schema.service_job import service_job
from khai.core.cv.workflows.declarations import StepNames, check_layout, installed
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.runner.operations import DatasetOperations, OperationClient, OperationScope
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.op import container, plugins
from khai.op.plugins import StackPlugin


class LocalWorker:
    def __init__(self, folder, offers):
        self.offers = offers
        self.paths = container.JobPaths(folder / "job.json", folder / "inputs", folder / "outputs")
        self.paths.inputs.mkdir(parents=True)
        self.completed = False

    def stage(self, request, files):
        for digest, path in files.items():
            shutil.copyfile(path, self.paths.inputs / digest)
        self.paths.job.write_text(json.dumps(request))

    def submit(self, request, control):
        assert self.offers.image_for(request) == "tiles"
        assert container.run(self.paths, container.settings()) == Exit.SUCCEEDED
        self.completed = True

    def status(self, request):
        return JobStatus(JobState.SUCCEEDED) if self.completed else None

    def outputs(self, request):
        return self.paths.outputs


def test_a_fourth_image_declares_and_runs_its_own_preparation(tmp_path, monkeypatch):
    folder = tmp_path / "gear"
    folder.mkdir()
    schema = {
        "type": "object",
        "required": ["source"],
        "additionalProperties": False,
        "properties": {"source": {"type": "object"}},
    }
    (folder / "preparations.yaml").write_text(json.dumps({"tile_index": schema}))

    def register(tables):
        tables.services["tile_index"] = lambda options, artifacts: artifacts.read_json(options["source"])

    plugin = StackPlugin("tiles", frozenset({"tile_index"}), None, register, gear_root=folder,
                         khai_api={"op": 1, "core": 1})
    defaults = load()
    workspace = WorkspaceProviders(tmp_path / "workspace", defaults=defaults)
    source = workspace.artifacts.put_json({"count": 3})
    prepare = {
        "schema_version": 1,
        "build": [],
        "prepare": [{"operation": "tile_index", "options": {"source": source}}],
    }
    names = StepNames(frozenset(), frozenset())
    images = {name: documents()[name] for name in ("pytorch", "data_services", "deploy")}
    with plugins.installed(plugin), monkeypatch.context() as environment:
        environment.setenv(plugins.KHAI_STACK_ENV, "tiles")
        environment.setenv("CUDA_VISIBLE_DEVICES", "")
        plugins.reset()
        images["tiles"] = container.describe()
        offers = Offers.from_documents(images, ImageRouting("pytorch", tuple(images)))
        with installed(offers.declarations()):
            worker = LocalWorker(tmp_path / "worker", offers)
            client = OperationClient(worker, workspace, defaults)
            services = DatasetOperations(client, OperationScope("p", 1, "r", Stage.PLANNING))
            job = check_layout(prepare, names).prepare[0]
            with pytest.raises(ValueError, match="tile_index: invalid options"):
                services.service(job.operation, {"other": source})
            assert services.service(job.operation, job.options) == {"count": 3}
            assert worker.completed

            # A reader can also consume the explicitly typed payload with only this stack installed.
            typed = LocalWorker(tmp_path / "typed", offers)
            request = json.loads(worker.paths.job.read_text())
            request.update(
                payload_type=SERVICE_TYPE,
                payload=service_job(job.operation, job.options),
                idempotency_key="b" * 64,
            )
            typed.stage(request, {source["sha256"]: workspace.artifacts.path(source)})
            assert container.run(typed.paths, container.settings()) == Exit.SUCCEEDED
            result = json.loads((typed.paths.outputs / "result.json").read_text())
            assert json.loads((typed.paths.outputs / result["report"]).read_text()) == {"count": 3}
    del images["tiles"]
    remaining = Offers.from_documents(images, ImageRouting("pytorch", tuple(images)))
    with (
        installed(remaining.declarations()),
        pytest.raises(ValueError, match="tile_index.*declared by an image"),
    ):
        check_layout(prepare, names)
