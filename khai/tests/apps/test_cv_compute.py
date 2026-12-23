# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gear sessions' compute in the gateway: built from the khai-cv config's ``data_gear.execution``
and called on the gateway's loop."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from khai.core.errors import ProviderError
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
from khai.integrations.compute.backends.registered import RegisteredCompute

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.factory import _gear_execution, _prefetch_cv_describes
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
            "gears": {"data": {"root": "gears", "execution": execution}},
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


class DescribePrefetchTests(unittest.TestCase):
    """``open``'s describe prefetch (``_prefetch_cv_describes``): a daemon thread starts the
    site's background describe fetch once the compute backend reports ``wait_started`` — the
    open never waits for it — and is skipped without a CV config, a compute backend, or a
    store-less site context; a failure is logged, never raised."""

    def setUp(self):
        self.config = SimpleNamespace(site=Path("site.json"))
        self.calls = []
        self.patches = [
            mock.patch.object(factory.SessionConfig, "load", return_value=self.config),
            mock.patch.object(factory, "load_site"),
            mock.patch.object(factory, "gear_site"),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.context = SimpleNamespace(stores=object())
        factory.load_site.return_value = self.context
        self.site = SimpleNamespace(
            start_describe_fetch_for_planning=mock.Mock(return_value=True)
        )
        factory.gear_site.return_value = self.site
        self.cv = KhaiCvToolSettings(config_path=Path("khai-cv.json"))
        self.compute = SimpleNamespace(wait_started=mock.Mock(return_value=True))

    def test_the_prefetch_starts_the_fetch_once_the_compute_runs(self):
        prefetch = _prefetch_cv_describes(self.cv, compute=self.compute)
        prefetch.join(timeout=30)
        factory.load_site.assert_called_once_with(self.config.site, bindings=False)
        factory.gear_site.assert_called_once_with(self.config, self.context, self.compute)
        self.compute.wait_started.assert_called_once_with(factory.PREFETCH_START_SECONDS)
        self.site.start_describe_fetch_for_planning.assert_called_once_with()

    def test_no_cv_or_compute_starts_nothing(self):
        self.assertIsNone(_prefetch_cv_describes(None, compute=self.compute))
        self.assertIsNone(_prefetch_cv_describes(self.cv, compute=None))
        factory.SessionConfig.load.assert_not_called()

    def test_a_storeless_context_starts_nothing(self):
        factory.load_site.return_value = SimpleNamespace(stores=None)
        self.assertIsNone(_prefetch_cv_describes(self.cv, compute=self.compute))
        factory.gear_site.assert_not_called()

    def test_a_compute_that_never_starts_fetches_nothing(self):
        self.compute.wait_started.return_value = False
        prefetch = _prefetch_cv_describes(self.cv, compute=self.compute)
        prefetch.join(timeout=30)
        self.site.start_describe_fetch_for_planning.assert_not_called()

    def test_a_prefetch_error_never_fails_the_open(self):
        factory.SessionConfig.load.side_effect = RuntimeError("site unreadable")
        self.assertIsNone(_prefetch_cv_describes(self.cv, compute=self.compute))
        factory.SessionConfig.load.side_effect = None
        factory.gear_site.side_effect = RuntimeError("compute unavailable")
        self.assertIsNone(_prefetch_cv_describes(self.cv, compute=self.compute))
        factory.gear_site.side_effect = None
        self.site.start_describe_fetch_for_planning.side_effect = RuntimeError("race")
        _prefetch_cv_describes(self.cv, compute=self.compute).join(timeout=30)


if __name__ == "__main__":
    unittest.main()
