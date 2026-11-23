# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan runtime the factory composes: the plan supervisor and the gear agent; and the start line
that says where the gateway keeps its state."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from apps_support import make_config
from khai.harness.agents.agent_tasks import DefaultAnswers
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings

from khai.apps.bootstrap.factory import _Agents, _log_paths, _plan_runtime
from khai.apps.config.cv import BUILTIN_CV_CONFIG, PlanRuntimeSettings


class GatewayPathsTests(unittest.TestCase):
    """``gateway.paths``: each database, folder and store the gateway keeps its state in, once at start."""

    def test_the_start_line_names_the_databases_the_work_folders_and_the_sites_stores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "work"
            work.mkdir()
            stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
            (work / "site.json").write_text(json.dumps({"stores": stores}))
            cv = KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG, work_dir=work, log_dir=work / "logs" / "gateway")
            config = replace(make_config(root), cv=cv)
            with self.assertLogs("khai.apps.bootstrap.factory", "INFO") as logs:
                _log_paths(config, SimpleNamespace(root=work / "gears" / "compute"))
            (line,) = [record.khai_event_fields for record in logs.records if record.getMessage() == "gateway.paths"]
            gears = work / "gears"
            self.assertEqual(
                line,
                {
                    "database": str(root / "khai.db"),
                    "work_dir": str(work),
                    "logs": str(work / "logs" / "gateway"),
                    "cv_config": str(BUILTIN_CV_CONFIG),
                    "cv_database": str(work / "state" / "loop.sqlite"),
                    "plans": str(work / "state" / "work"),
                    "site": str(work / "site.json"),
                    "jobs": str(gears / "compute" / "jobs"),
                    "runner": str(gears / "runner"),
                    "gear_sessions": str(gears / "sessions"),
                    "datasets": str((work / "data").resolve()),
                    "models": str((work / "models").resolve()),
                    "compute_journal": str(gears / "compute" / "journal"),
                },
            )

    def test_without_the_cv_service_only_the_conversation_database_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertLogs("khai.apps.bootstrap.factory", "INFO") as logs:
                _log_paths(make_config(Path(folder)), None)
        (line,) = [record.khai_event_fields for record in logs.records if record.getMessage() == "gateway.paths"]
        self.assertEqual(line, {"database": str(Path(folder) / "khai.db")})


class PlanWiringTests(unittest.TestCase):
    def setUp(self):
        self.cv = KhaiCvToolSettings(config_path=Path("khai-cv.json"))

    def test_the_executor_answers_gear_decisions_with_the_gear_agent(self):
        gear = DefaultAnswers()
        agents = _Agents(intake=object(), supervisor=object(), gear=gear)

        runtime = _plan_runtime(self.cv, agents, PlanRuntimeSettings(poll_seconds=5))

        self.assertIs(runtime.executor._tasks, gear)

    def test_the_plans_actions_run_on_the_injected_compute_backend_and_model_store(self):
        compute, store, check = object(), object(), object()
        endpoint = {"model": "vlm", "base_url": "https://llm.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
        vlm = {"model": "qwen3-vl", "base_url": "http://10.0.0.5:8000/v1", "api_key_env": "KHAI_VLM_API_KEY"}
        credentials = {"KHAI_LLM_API_KEY": "https://llm.example/v1", "KHAI_VLM_API_KEY": "http://10.0.0.5:8000/v1"}
        cv = KhaiCvToolSettings(
            config_path=Path("khai-cv.json"),
            work_dir=Path("/work"),
            compute=compute,
            model_store=store,
            llm_endpoint=endpoint,
            vlm_endpoint=vlm,
            credentials=credentials,
            vlm_check=check,
        )
        agents = _Agents(intake=object(), supervisor=object())
        calls = []

        with mock.patch("khai.apps.bootstrap.factory.run_action", lambda *args, **kw: calls.append(kw)):
            runtime = _plan_runtime(cv, agents, PlanRuntimeSettings(poll_seconds=5))
            runtime.scheduler._backend.queue()

        self.assertEqual(
            calls,
            [
                {
                    "compute": compute,
                    "model_store": store,
                    "base": Path("/work"),
                    "telemetry": None,
                    "llm_endpoint": endpoint,
                    "vlm_endpoint": vlm,
                    "credentials": credentials,
                    "vlm_check": check,
                }
            ],
        )

    def test_no_plan_runtime_without_a_plan_supervisor_or_when_it_is_off(self):
        self.assertIsNone(_plan_runtime(self.cv, _Agents(intake=object()), PlanRuntimeSettings()))
        agents = _Agents(intake=object(), supervisor=object())
        self.assertIsNone(_plan_runtime(self.cv, agents, PlanRuntimeSettings(poll_seconds=0)))


if __name__ == "__main__":
    unittest.main()
