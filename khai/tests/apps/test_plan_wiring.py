# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan runtime the factory composes: the plan supervisor and the gear agent."""

import unittest
from pathlib import Path
from unittest import mock

from khai.harness.agents.agent_tasks import DefaultAnswers
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings

from khai.apps.bootstrap.factory import _Agents, _plan_runtime
from khai.apps.config.cv import PlanRuntimeSettings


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
        cv = KhaiCvToolSettings(
            config_path=Path("khai-cv.json"),
            work_dir=Path("/work"),
            compute=compute,
            model_store=store,
            llm_endpoint=endpoint,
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
