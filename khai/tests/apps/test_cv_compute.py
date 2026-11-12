# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gear sessions' compute in the gateway: built from the khai-cv config's ``data_gear.execution``
and called on the gateway's loop."""

import json
import unittest

from fastapi.testclient import TestClient

from khai.core.errors import ProviderError
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
from khai.integrations.compute.backends.registered import RegisteredCompute

from khai.apps.bootstrap.factory import _gear_execution
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from apps_support import TemporaryDirectoryMixin, make_config, open_application

IMAGE = "registry.example/khai-op@sha256:" + "a" * 64


class ComputeCompositionTests(TemporaryDirectoryMixin, unittest.TestCase):
    def test_the_gateway_reads_the_execution_of_the_khai_cv_config(self):
        execution = {"images": {"op": IMAGE}, "default_image": "op", "worker_id": "worker-1"}
        config = {
            "db": "state/loop.sqlite",
            "workspace": "state/work",
            "site": "site.json",
            "domain": "production",
            "data_gear": {"root": "gears", "execution": execution},
            "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
        }
        path = self.directory / "khai-cv.json"
        path.write_text(json.dumps(config))
        gear = _gear_execution(KhaiCvToolSettings(config_path=path))
        self.assertEqual((gear.worker_id, gear.root), ("worker-1", self.directory / "gears" / "compute"))
        self.assertIsNone(_gear_execution(None))
        self.assertIsNone(_gear_execution(KhaiCvToolSettings(config_path=self.directory / "missing.json")))

    def test_the_gateway_runs_the_compute_calls_on_its_loop(self):
        application = open_application(make_config(self.directory))
        controller = object()

        async def connect():
            return controller

        async def echo(connected):
            return connected

        compute = RegisteredCompute(connect)
        app = create_app(SessionService(application.sessions), cv_compute=compute)
        with TestClient(app, base_url="http://127.0.0.1"):
            self.assertIs(compute.call(echo, 5), controller)
        with self.assertRaises(ProviderError):
            compute.call(echo, 1)


if __name__ == "__main__":
    unittest.main()
