# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AppConfig and its ServerConfig, DatabaseConfig children, validated at the environment boundary."""

import io
import json
import logging
import tempfile
import unittest
from fnmatch import fnmatch
from pathlib import Path
from unittest import mock

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None

from khai.core.errors import ValidationError
from khai.harness.agents.intake import INTAKE_AGENT
from khai.harness.cv.loop.session import SessionConfig, service_session

from khai.apps.bootstrap.logs import ACCESS_LOGGER, PollAccessFilter, configure_logging
from khai.apps.config.app import DUMMY_USER_ID, AppConfig
from khai.apps.config.cv import BUILTIN_CV_CONFIG
from khai.apps.config.database import DEFAULT_DATABASE_PATH, DatabaseConfig
from khai.apps.config.gpu_smoke import DEFAULT_GPU_SMOKE_DIR, GpuSmokeConfig
from khai.apps.config.llm import LLMSettings
from khai.apps.config.logs import LogFormat, LogSettings
from khai.apps.config.server import ServerConfig

AGENT = {}


class AppConfigTests(unittest.TestCase):
    def test_defaults_and_overrides_are_split_across_the_children(self):
        config = AppConfig.from_environment(
            {**AGENT, "KHAI_DATABASE_PATH": "/tmp/x.db", "KHAI_USER_ID": "ignored", "KHAI_GATEWAY_PORT": "9000"}
        )
        self.assertEqual(config.database.path, Path("/tmp/x.db"))
        self.assertEqual((config.scope.user_id, config.scope.workspace_id), (DUMMY_USER_ID, "default"))
        self.assertEqual((config.gateway_agent.name, config.gateway_agent.version), ("intake", "1"))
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
        }
        self.assertIsInstance(AppConfig.from_environment({**AGENT, **model}).llm, LLMSettings)

    def test_the_gateway_agent_is_intake(self):
        self.assertEqual(AppConfig.from_environment({}).gateway_agent, INTAKE_AGENT)
        self.assertEqual((INTAKE_AGENT.name, INTAKE_AGENT.version), ("intake", "1"))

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
            ("KHAI_CV_CONFIG", "KHAI_WORK_DIR"),
            ("KHAI_CHAT_SYSTEM_PROMPT", "INTAKE_BASE_PROMPT"),
            ("KHAI_GATEWAY_AGENT_NAME", "INTAKE_AGENT"),
            ("KHAI_GATEWAY_AGENT_VERSION", "INTAKE_AGENT"),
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


class PollAccessLogTests(unittest.TestCase):
    """The access line of the chat's messages poll is written only at DEBUG."""

    POLL = "/v1/sessions/27bb60e6-0a5e-4303-90c1-66f7035f5dfb/messages"

    LOGGERS = ("", "uvicorn", ACCESS_LOGGER)  # the access line's way to the root handler

    def setUp(self):
        saved = [(name, *self._state(logging.getLogger(name))) for name in self.LOGGERS]
        self.addCleanup(self._restore, saved)
        uvicorn = logging.getLogger("uvicorn")  # as the gateway leaves it (uvicorn without a log config)
        uvicorn.setLevel(logging.NOTSET)
        uvicorn.handlers[:], uvicorn.filters[:], uvicorn.propagate, uvicorn.disabled = [], [], True, False
        self.stream = io.StringIO()

    @staticmethod
    def _state(logger):
        return logger.level, list(logger.handlers), list(logger.filters), logger.propagate, logger.disabled

    @staticmethod
    def _restore(saved):
        for name, level, handlers, filters, propagate, disabled in saved:
            logger = logging.getLogger(name)
            logger.setLevel(level)
            logger.handlers[:], logger.filters[:], logger.propagate, logger.disabled = handlers, filters, propagate, disabled

    def _written(self, settings, *requests):
        with mock.patch("sys.stderr", self.stream):
            configure_logging(settings)
        for method, path, status in requests:
            logging.getLogger(ACCESS_LOGGER).info(
                '%s - "%s %s HTTP/%s" %d', "127.0.0.1:59446", method, path, "1.1", status
            )
        return self.stream.getvalue()

    def test_a_successful_poll_is_left_out_at_info(self):
        written = self._written(
            LogSettings(),
            ("GET", self.POLL, 200),
            ("GET", self.POLL + "?after=m-1", 304),
            ("GET", "/v1/sessions/s-1/progress", 200),  # the live status of the session's plans
            ("POST", "/v1/sessions/s-1/chat/stream", 200),
            ("GET", "/v1/sessions/s-1", 200),
        )
        self.assertNotIn("/messages", written)
        self.assertNotIn("/progress", written)
        self.assertIn('"POST /v1/sessions/s-1/chat/stream HTTP/1.1" 200', written)
        self.assertIn('"GET /v1/sessions/s-1 HTTP/1.1" 200', written)

    def test_a_failed_poll_and_other_methods_on_the_route_are_still_logged(self):
        written = self._written(
            LogSettings(), ("GET", "/v1/sessions/gone/messages", 404), ("DELETE", self.POLL, 204)
        )
        self.assertIn('"GET /v1/sessions/gone/messages HTTP/1.1" 404', written)
        self.assertIn(f'"DELETE {self.POLL} HTTP/1.1" 204', written)
        self.assertNotIn("DEBUG", written)

    def test_debug_on_the_access_logger_brings_polls_back_as_debug_lines(self):
        written = self._written(LogSettings(levels={ACCESS_LOGGER: "DEBUG"}), ("GET", self.POLL, 200))
        self.assertIn(f'DEBUG uvicorn.access [MainThread] 127.0.0.1:59446 - "GET {self.POLL} HTTP/1.1" 200', written)

    def test_configuring_again_installs_the_filter_once(self):
        self._written(LogSettings())
        self._written(LogSettings(levels={ACCESS_LOGGER: "WARNING"}))
        access = logging.getLogger(ACCESS_LOGGER)
        self.assertEqual(sum(isinstance(item, PollAccessFilter) for item in access.filters), 1)
        self.assertEqual(access.level, logging.WARNING)

    def test_access_lines_reach_the_handler_whatever_the_logger_was_set_to_before(self):
        access = logging.getLogger(ACCESS_LOGGER)  # as uvicorn's own logging config leaves it
        access.propagate, access.handlers[:] = False, [logging.NullHandler()]
        access.setLevel(logging.WARNING)
        written = self._written(LogSettings(), ("GET", "/v1/sessions/s-1", 200))
        self.assertIn('"GET /v1/sessions/s-1 HTTP/1.1" 200', written)
        self.assertEqual((access.propagate, access.handlers, access.level), (True, [], logging.NOTSET))


class AgentLimitSettingsTests(unittest.TestCase):
    MODEL = {
        **AGENT,
        "KHAI_LLM_MODEL": "m",
        "KHAI_LLM_MAX_CONTEXT_TOKENS": "8000",
        "KHAI_LLM_MAX_OUTPUT_TOKENS": "512",
        "KHAI_LLM_BASE_URL": "https://models.example/v1",
    }

    def cv(self, **extra):
        return {**self.MODEL, "KHAI_WORK_DIR": "/x/work", **extra}

    def test_the_built_in_config_resolves_against_the_working_folder(self):
        config = AppConfig.from_environment(self.cv())
        self.assertEqual((config.cv.config_path, config.cv.work_dir), (BUILTIN_CV_CONFIG, Path("/x/work")))
        # scripts/lib/common.sh writes the gateway's logs there; a diagnosis searches them
        self.assertEqual(config.cv.log_dir, Path("/x/work/logs/gateway"))
        self.assertIsNone(AppConfig.from_environment(self.MODEL).cv)  # no working folder: no CV tools

    def test_model_call_retries_default_to_five_and_are_read_from_the_environment(self):
        self.assertEqual(AppConfig.from_environment(self.MODEL).llm.max_retries, 5)
        self.assertEqual(AppConfig.from_environment({**self.MODEL, "KHAI_LLM_MAX_RETRIES": "0"}).llm.max_retries, 0)
        for value in ("-1", "many"):
            with self.subTest(value=value), self.assertRaises(ValidationError) as caught:
                AppConfig.from_environment({**self.MODEL, "KHAI_LLM_MAX_RETRIES": value})
            self.assertEqual(caught.exception.code, "invalid_llm_setting")

    def test_intakes_reasoning_effort_defaults_to_high_and_is_read_from_the_environment(self):
        self.assertEqual(AppConfig.from_environment(self.MODEL).llm.effort, "high")
        self.assertEqual(AppConfig.from_environment({**self.MODEL, "KHAI_LLM_EFFORT": ""}).llm.effort, "high")
        self.assertEqual(AppConfig.from_environment({**self.MODEL, "KHAI_LLM_EFFORT": "Low"}).llm.effort, "low")
        with self.assertRaises(ValidationError) as caught:
            AppConfig.from_environment({**self.MODEL, "KHAI_LLM_EFFORT": "medium"})
        self.assertEqual(caught.exception.code, "invalid_llm_setting")

    def test_a_working_folder_needs_no_chat_model(self):
        config = AppConfig.from_environment({**AGENT, "KHAI_WORK_DIR": "/x/work"})
        self.assertIsNone(config.llm)
        self.assertEqual(config.cv.work_dir, Path("/x/work"))  # the GPU smoke test and gear compute use it

    def test_a_relative_working_folder_is_refused(self):
        with self.assertRaises(ValidationError) as caught:
            AppConfig.from_environment(self.cv(KHAI_WORK_DIR="work"))
        self.assertEqual(caught.exception.code, "invalid_cv_setting")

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


class BuiltInCvConfigTests(unittest.TestCase):
    """apps/config/cv-site.json: the gear images and their routing; its files are in the working folder."""

    def test_every_path_is_in_the_working_folder_and_no_operation_is_routed_by_hand(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            config = SessionConfig.load(BUILTIN_CV_CONFIG, work)
        self.assertEqual(config.domain, "production")
        self.assertIsNone(config.scenario)  # the real docker backend plays no scenario
        self.assertIsNone(config.backend_state)
        for path in (config.db, config.workspace, config.site, config.gear_root):
            self.assertTrue(path.is_relative_to(work), path)
        execution = config.gear_execution
        self.assertEqual(set(execution.images), {"pytorch", "deploy", "data_services"})
        # no operation table: each Job routes by the images' describe documents (Offers.image_for)
        self.assertEqual(dict(execution.operation_images), {})
        self.assertIsNone(execution.container_user)  # per machine: the working folder's site.json sets it

    def test_the_working_folders_site_file_sets_this_machines_values(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            site = {
                "bindings": [],
                "gears": {"data": {"gpus": 2, "execution": {"container_user": "1000:1001"}}},
            }
            (work / "site.json").write_text(json.dumps(site), encoding="utf-8")
            config = SessionConfig.load(BUILTIN_CV_CONFIG, work)
        self.assertEqual((config.gpus, config.gear_execution.container_user), (2, "1000:1001"))
        self.assertEqual(config.gear_execution.shm_size, "8g")  # the built-in value stays

    def test_an_old_data_gear_site_section_still_reads(self):
        """An old site file's ``data_gear`` section is ``gears.data`` under its deprecated previous name."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            site = {"bindings": [],
                    "data_gear": {"gpus": 2, "execution": {"container_user": "1000:1001"}}}
            (work / "site.json").write_text(json.dumps(site), encoding="utf-8")
            config = SessionConfig.load(BUILTIN_CV_CONFIG, work)
        self.assertEqual((config.gpus, config.gear_execution.container_user), (2, "1000:1001"))

    def test_old_and_new_site_sections_with_different_values_are_refused(self):
        """``data_gear`` and ``gears.data`` in one site file must agree, else ``invalid_config``."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            site = {"bindings": [],
                    "data_gear": {"gpus": 2}, "gears": {"data": {"gpus": 3}}}
            (work / "site.json").write_text(json.dumps(site), encoding="utf-8")
            with self.assertRaises(ValidationError) as raised:
                SessionConfig.load(BUILTIN_CV_CONFIG, work)
        self.assertEqual(raised.exception.code, "invalid_config")
        self.assertIn("data_gear", str(raised.exception))

    def test_an_old_data_gear_config_section_still_reads(self):
        """An old config's ``data_gear`` section is ``gears.data`` under its deprecated previous name."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            raw = json.loads(BUILTIN_CV_CONFIG.read_text(encoding="utf-8"))
            raw["data_gear"] = raw.pop("gears")["data"]
            (work / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            config = SessionConfig.load(work / "config.json", work)
        self.assertEqual(set(config.gear_execution.images),
                         {"pytorch", "deploy", "data_services"})

    def test_old_and_new_config_sections_with_different_values_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            raw = json.loads(BUILTIN_CV_CONFIG.read_text(encoding="utf-8"))
            raw["data_gear"] = {**raw["gears"]["data"], "gpus": 4}
            (work / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValidationError) as raised:
                SessionConfig.load(work / "config.json", work)
        self.assertEqual(raised.exception.code, "invalid_config")

    def test_the_real_default_needs_the_production_domain(self):
        """``backend: docker`` on another domain is refused: it would silently run scripted."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            raw = json.loads(BUILTIN_CV_CONFIG.read_text(encoding="utf-8"))
            raw["domain"] = "scripted"
            (work / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValidationError) as raised:
                SessionConfig.load(work / "config.json", work)
        self.assertEqual(raised.exception.code, "invalid_config")
        self.assertIn("production", str(raised.exception))

    def test_the_scripted_backend_still_needs_its_scenario_and_state(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            raw = json.loads(BUILTIN_CV_CONFIG.read_text(encoding="utf-8"))
            raw["execution"] = {"backend": "scripted"}
            (work / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValidationError) as raised:
                SessionConfig.load(work / "config.json", work)
        self.assertEqual(raised.exception.code, "invalid_config")
        self.assertIn("scenario", str(raised.exception))

    def test_the_real_default_without_a_worker_fails_startup_with_the_remediation(self):
        """No worker listener: opening the service refuses ``compute_backend_unavailable`` with
        what to enable, rather than falling back to a scripted run."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "site.json").write_text('{"bindings": []}', encoding="utf-8")
            config = SessionConfig.load(BUILTIN_CV_CONFIG, work)
            with self.assertRaises(ValidationError) as raised:
                with service_session(config, "owner", compute=None):
                    pass
        self.assertEqual(raised.exception.code, "compute_backend_unavailable")
        self.assertIn("worker listener", str(raised.exception))

    @unittest.skipIf(tomllib is None, "reading pyproject.toml needs Python 3.11")
    def test_the_package_ships_it(self):
        pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
        patterns = pyproject["tool"]["setuptools"]["package-data"]["khai.apps"]
        self.assertTrue(any(fnmatch(f"config/{BUILTIN_CV_CONFIG.name}", pattern) for pattern in patterns), patterns)
