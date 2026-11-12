# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AppConfig and its ServerConfig, DatabaseConfig children, validated at the environment boundary."""

import unittest
from pathlib import Path

from khai.core.errors import ValidationError

from khai.apps.config.app import DUMMY_USER_ID, AppConfig
from khai.apps.config.database import DEFAULT_DATABASE_PATH, DatabaseConfig
from khai.apps.config.gpu_smoke import DEFAULT_GPU_SMOKE_DIR, GpuSmokeConfig
from khai.apps.config.llm import LLMSettings
from khai.apps.config.logs import LogFormat, LogSettings
from khai.apps.config.server import ServerConfig

AGENT = {"KHAI_GATEWAY_AGENT_NAME": "intake", "KHAI_GATEWAY_AGENT_VERSION": "2"}


class AppConfigTests(unittest.TestCase):
    def test_defaults_and_overrides_are_split_across_the_children(self):
        config = AppConfig.from_environment(
            {**AGENT, "KHAI_DATABASE_PATH": "/tmp/x.db", "KHAI_USER_ID": "ignored", "KHAI_GATEWAY_PORT": "9000"}
        )
        self.assertEqual(config.database.path, Path("/tmp/x.db"))
        self.assertEqual((config.scope.user_id, config.scope.workspace_id), (DUMMY_USER_ID, "default"))
        self.assertEqual((config.gateway_agent.name, config.gateway_agent.version), ("intake", "2"))
        self.assertEqual((config.server.host, config.server.port), ("127.0.0.1", 9000))
        self.assertIsNone(config.llm)

    def test_children_default_when_nothing_is_set(self):
        config = AppConfig.from_environment(AGENT)
        self.assertEqual(config.server, ServerConfig())
        self.assertEqual(config.database, DatabaseConfig())
        self.assertEqual(config.database.path, DEFAULT_DATABASE_PATH)

    def test_llm_child_is_present_only_when_a_model_is_configured(self):
        model = {
            "KHAI_LLM_MODEL": "m",
            "KHAI_LLM_MAX_CONTEXT_TOKENS": "8000",
            "KHAI_LLM_MAX_OUTPUT_TOKENS": "512",
            "KHAI_LLM_BASE_URL": "https://models.example/v1",
            "KHAI_CHAT_SYSTEM_PROMPT": "Be helpful.",
        }
        self.assertIsInstance(AppConfig.from_environment({**AGENT, **model}).llm, LLMSettings)

    def test_gateway_agent_has_no_default(self):
        with self.assertRaises(ValidationError) as caught:
            AppConfig.from_environment({"KHAI_GATEWAY_AGENT_NAME": "intake"})
        self.assertEqual(caught.exception.code, "missing_gateway_agent")

    def test_child_validation_errors_surface_through_the_app_config(self):
        for host in ("0.0.0.0", "10.1.2.3", "example.com", "localhost"):
            with self.subTest(host=host), self.assertRaises(ValidationError) as caught:
                AppConfig.from_environment({**AGENT, "KHAI_GATEWAY_HOST": host})
            self.assertEqual(caught.exception.code, "gateway_host_not_loopback")
        for port in ("abc", "0", "70000"):
            with self.subTest(port=port), self.assertRaises(ValidationError):
                AppConfig.from_environment({**AGENT, "KHAI_GATEWAY_PORT": port})

    def test_retired_settings_are_refused_with_their_replacement(self):
        for name, replacement in (
            ("KHAI_WORKER_LISTENER_HOST", "KHAI_WORKER_LISTENER_ADDRESS"),
            ("KHAI_GPU_SMOKE_TEST", "khai smoke-test gpu"),
            ("KHAI_GPU_SMOKE_WORKER_DATA_ROOT", "data_dir"),
        ):
            with self.subTest(name=name), self.assertRaises(ValidationError) as caught:
                AppConfig.from_environment({**AGENT, name: "anything"})
            self.assertEqual(caught.exception.code, "retired_setting")
            self.assertIn(replacement, caught.exception.info.message)
            self.assertNotIn("anything", caught.exception.info.message)

    def test_children_must_be_typed(self):
        base = AppConfig.from_environment(AGENT)
        for bad in ({"server": "127.0.0.1:8650"}, {"database": "/tmp/x.db"}, {"gpu_smoke": "/tmp/smoke"}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                AppConfig(scope=base.scope, gateway_agent=base.gateway_agent, **bad)


class ServerConfigTests(unittest.TestCase):
    def test_base_url_formats_ipv4_and_ipv6(self):
        self.assertEqual(ServerConfig().base_url, "http://127.0.0.1:8650")
        self.assertEqual(ServerConfig(host="::1", port=9).base_url, "http://[::1]:9")

    def test_client_commands_can_build_it_without_any_other_setting(self):
        self.assertEqual(ServerConfig.from_environment({"KHAI_GATEWAY_PORT": "9001"}).port, 9001)

    def test_non_loopback_host_is_rejected(self):
        with self.assertRaises(ValidationError):
            ServerConfig.from_environment({"KHAI_GATEWAY_HOST": "192.168.1.5"})


class GpuSmokeConfigTests(unittest.TestCase):
    def test_the_state_directory_defaults_and_expands_the_home_directory(self):
        self.assertEqual(AppConfig.from_environment(AGENT).gpu_smoke.state_dir, DEFAULT_GPU_SMOKE_DIR)
        config = GpuSmokeConfig.from_environment({"KHAI_GPU_SMOKE_DIR": "~/smoke"})
        self.assertEqual(config.state_dir, Path.home() / "smoke")

    def test_a_relative_state_directory_is_rejected(self):
        with self.assertRaises(ValidationError):
            GpuSmokeConfig.from_environment({"KHAI_GPU_SMOKE_DIR": "relative/smoke"})


class DatabaseConfigTests(unittest.TestCase):
    def test_path_comes_from_the_environment_and_expands_the_home_directory(self):
        config = DatabaseConfig.from_environment({"KHAI_DATABASE_PATH": "~/khai-test.db"})
        self.assertEqual(config.path, Path.home() / "khai-test.db")

    def test_invalid_values_are_rejected(self):
        for kwargs in ({"path": "not-a-path"}, {"busy_timeout_seconds": 0}, {"busy_timeout_seconds": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                DatabaseConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()


class LogSettingsTests(unittest.TestCase):
    def test_defaults_are_text_at_info(self):
        self.assertEqual(AppConfig.from_environment(AGENT).logging, LogSettings())
        self.assertEqual((LogSettings().level, LogSettings().format), ("INFO", LogFormat.TEXT))

    def test_level_format_and_per_logger_levels_are_read(self):
        settings = LogSettings.from_environment(
            {
                "KHAI_LOG_LEVEL": "warning",
                "KHAI_LOG_FORMAT": "JSON",
                "KHAI_LOG_LEVELS": " khai.harness.planning=debug , uvicorn.access=WARNING,",
            }
        )
        self.assertEqual((settings.level, settings.format), ("WARNING", LogFormat.JSON))
        self.assertEqual(settings.levels, {"khai.harness.planning": "DEBUG", "uvicorn.access": "WARNING"})

    def test_invalid_settings_are_refused(self):
        for environment in (
            {"KHAI_LOG_LEVEL": "loud"},
            {"KHAI_LOG_FORMAT": "xml"},
            {"KHAI_LOG_LEVELS": "khai.harness"},
            {"KHAI_LOG_LEVELS": "=DEBUG"},
            {"KHAI_LOG_LEVELS": "khai.harness=loud"},
        ):
            with self.subTest(environment=environment), self.assertRaises(ValidationError) as caught:
                LogSettings.from_environment(environment)
            self.assertEqual(caught.exception.code, "invalid_log_setting")


class AgentLimitSettingsTests(unittest.TestCase):
    MODEL = {
        **AGENT,
        "KHAI_LLM_MODEL": "m",
        "KHAI_LLM_MAX_CONTEXT_TOKENS": "8000",
        "KHAI_LLM_MAX_OUTPUT_TOKENS": "512",
        "KHAI_LLM_BASE_URL": "https://models.example/v1",
        "KHAI_CHAT_SYSTEM_PROMPT": "Be helpful.",
    }

    def cv(self, **extra):
        return {**self.MODEL, "KHAI_CV_CONFIG": "/x/khai-cv.json", **extra}

    def test_defaults(self):
        config = AppConfig.from_environment(self.cv())
        self.assertEqual((config.llm.context_reserve_tokens, config.llm.turn_timeout_seconds), (4096, 1200.0))
        self.assertEqual(
            (config.cv.run_timeout_seconds, config.cv.turn_timeout_seconds, config.cv.max_handoffs),
            (600.0, 1200.0, 2),
        )
        self.assertTrue(config.cv_knowledge)

    def test_values_are_read(self):
        config = AppConfig.from_environment(
            self.cv(
                KHAI_LLM_CONTEXT_RESERVE_TOKENS="1000",
                KHAI_CHAT_TURN_TIMEOUT_SECONDS="90",
                KHAI_CV_RUN_TIMEOUT_SECONDS="60",
                KHAI_CHAT_MAX_HANDOFFS="0",
                KHAI_CV_KNOWLEDGE="false",
            )
        )
        self.assertEqual(config.llm.context_reserve_tokens, 1000)
        self.assertEqual((config.cv.turn_timeout_seconds, config.cv.run_timeout_seconds), (90.0, 60.0))
        self.assertEqual(config.cv.max_handoffs, 0)
        self.assertFalse(config.cv_knowledge)

    def test_invalid_values_are_refused(self):
        for extra in (
            {"KHAI_LLM_CONTEXT_RESERVE_TOKENS": "7600"},  # 512 output + 7600 leaves no input room
            {"KHAI_LLM_CONTEXT_RESERVE_TOKENS": "-1"},
            {"KHAI_CHAT_TURN_TIMEOUT_SECONDS": "0"},
            {"KHAI_CV_RUN_TIMEOUT_SECONDS": "abc"},
            {"KHAI_CHAT_MAX_HANDOFFS": "-1"},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValidationError):
                AppConfig.from_environment(self.cv(**extra))
