# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Env-file parsing and application, and the LLM settings read from the environment."""

import unittest
from pathlib import Path

from khai.core.errors import ValidationError

from khai.apps.config.dotenv import apply_dotenv, load_dotenv_file, parse_dotenv
from khai.apps.config.app import AppConfig
from khai.apps.config.llm import LLMSettings, NemoRelaySettings
from apps_support import TemporaryDirectoryMixin

LLM = {
    "KHAI_LLM_MODEL": "gpt-test",
    "KHAI_LLM_MAX_CONTEXT_TOKENS": "8000",
    "KHAI_LLM_MAX_OUTPUT_TOKENS": "512",
    "KHAI_LLM_BASE_URL": "https://models.example/v1",
}


class DotenvTests(TemporaryDirectoryMixin, unittest.TestCase):
    def test_parses_comments_export_quotes_and_inline_comments(self):
        text = "\n".join(
            [
                "# a comment",
                "",
                "PLAIN=value",
                "export EXPORTED=yes",
                'DOUBLE="has spaces # not a comment"',
                "SINGLE='quoted'",
                "INLINE=value # trailing comment",
                "EMPTY=",
                "SPACED = padded ",
                "URL=https://host/path#fragment",
            ]
        )
        self.assertEqual(
            parse_dotenv(text),
            {
                "PLAIN": "value",
                "EXPORTED": "yes",
                "DOUBLE": "has spaces # not a comment",
                "SINGLE": "quoted",
                "INLINE": "value",
                "EMPTY": "",
                "SPACED": "padded",
                "URL": "https://host/path#fragment",
            },
        )

    def test_malformed_lines_report_only_the_line_number_never_the_content(self):
        for bad in ("NOEQUALS", "1BAD=x", "has space=x", "=novalue"):
            with self.subTest(line=bad), self.assertRaises(ValidationError) as caught:
                parse_dotenv(f"GOOD=1\n{bad}")
            self.assertEqual(caught.exception.code, "invalid_env_file")
            self.assertEqual(caught.exception.detail["line"], 2)
            self.assertNotIn(bad, caught.exception.message)

    def test_secret_values_never_appear_in_parse_errors(self):
        with self.assertRaises(ValidationError) as caught:
            parse_dotenv("sk-super-secret-value")
        self.assertNotIn("sk-super", str(caught.exception) + str(caught.exception.detail))

    def test_apply_does_not_override_existing_variables(self):
        environ = {"KEEP": "real"}
        apply_dotenv({"KEEP": "from-file", "NEW": "added"}, environ)
        self.assertEqual(environ, {"KEEP": "real", "NEW": "added"})

    def test_file_loading_and_unreadable_file(self):
        path = self.directory / ".env"
        path.write_text("OPENAI_API_KEY=abc\n", encoding="utf-8")
        self.assertEqual(load_dotenv_file(path), {"OPENAI_API_KEY": "abc"})
        with self.assertRaises(ValidationError) as caught:
            load_dotenv_file(Path(self.directory / "missing.env"))
        self.assertEqual(caught.exception.code, "env_file_unreadable")
        self.assertNotIn(str(self.directory), caught.exception.message)


class LLMSettingsTests(unittest.TestCase):
    def test_unset_model_disables_chat(self):
        self.assertIsNone(LLMSettings.from_environment({}))
        self.assertIsNone(LLMSettings.from_environment({"KHAI_LLM_MODEL": "  "}))

    def test_minimal_settings_use_documented_defaults(self):
        settings = LLMSettings.from_environment(LLM)
        self.assertEqual((settings.model_name, settings.max_context_tokens, settings.max_output_tokens),
                         ("gpt-test", 8000, 512))
        self.assertEqual(settings.api_key_env_var, "KHAI_LLM_API_KEY")
        self.assertEqual(settings.base_url, "https://models.example/v1")
        self.assertFalse(settings.allow_http)
        self.assertEqual(settings.timeout_seconds, 240)

    def test_every_setting_can_be_overridden(self):
        settings = LLMSettings.from_environment(
            {
                **LLM,
                "KHAI_LLM_BASE_URL": "http://localhost:8000/v1",
                "KHAI_LLM_API_KEY_ENV": "MY_KEY",
                "KHAI_LLM_TIMEOUT_SECONDS": "5.5",
                "KHAI_LLM_OUTPUT_TOKEN_PARAMETER": "max_tokens",
                "KHAI_CHAT_HISTORY_MESSAGES": "6",
            }
        )
        self.assertEqual(
            (settings.base_url, settings.api_key_env_var, settings.timeout_seconds, settings.output_token_parameter),
            ("http://localhost:8000/v1", "MY_KEY", 5.5, "max_tokens"),
        )
        self.assertEqual((settings.allow_http, settings.history_messages), (True, 6))

    def test_the_endpoint_is_required_and_explicit_limits_are_validated(self):
        required = ("KHAI_LLM_BASE_URL",)
        for missing in required:
            with self.subTest(missing=missing), self.assertRaises(ValidationError) as caught:
                LLMSettings.from_environment({k: v for k, v in LLM.items() if k != missing})
            self.assertEqual(caught.exception.code, "missing_llm_setting")
        with self.assertRaises(ValidationError):
            LLMSettings.from_environment({**LLM, "KHAI_LLM_BASE_URL": ""})
        invalid = [
            {"KHAI_LLM_MAX_CONTEXT_TOKENS": ""},
            {"KHAI_LLM_MAX_OUTPUT_TOKENS": "  "},
            {"KHAI_LLM_MAX_CONTEXT_TOKENS": "abc"},
            {"KHAI_LLM_MAX_OUTPUT_TOKENS": "0"},
            {"KHAI_LLM_MAX_OUTPUT_TOKENS": "8000"},
            {"KHAI_LLM_TIMEOUT_SECONDS": "nan"},
            {"KHAI_LLM_TIMEOUT_SECONDS": "-1"},
            {"KHAI_LLM_OUTPUT_TOKEN_PARAMETER": "max_new_tokens"},
            {"KHAI_CHAT_HISTORY_MESSAGES": "-1"},
                    ]
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValidationError):
                LLMSettings.from_environment({**LLM, **override})

    def test_allow_http_false_refuses_a_plain_http_endpoint_and_unset_allows_it(self):
        """QAB-165: KHAI_LLM_ALLOW_HTTP=false refuses a plain-http harness endpoint; left unset (or true),
        a local http endpoint keeps working; https is never refused."""
        local = {**LLM, "KHAI_LLM_BASE_URL": "http://127.0.0.1:8000/v1"}
        for refuse in ("false", "0", "no", " FALSE "):
            with self.subTest(value=refuse), self.assertRaises(ValidationError) as caught:
                LLMSettings.from_environment({**local, "KHAI_LLM_ALLOW_HTTP": refuse})
            self.assertEqual(caught.exception.code, "insecure_provider_endpoint")
            with self.assertRaises(ValidationError) as caught:
                AppConfig.from_environment({**local, "KHAI_LLM_ALLOW_HTTP": refuse})
            self.assertEqual(caught.exception.code, "insecure_provider_endpoint")
        for allow in ({}, {"KHAI_LLM_ALLOW_HTTP": ""}, {"KHAI_LLM_ALLOW_HTTP": "true"}):
            with self.subTest(allow=allow):
                self.assertTrue(LLMSettings.from_environment({**local, **allow}).allow_http)
        secure = LLMSettings.from_environment({**LLM, "KHAI_LLM_ALLOW_HTTP": "false"})
        self.assertFalse(secure.allow_http)
        with self.assertRaises(ValidationError) as caught:
            LLMSettings.from_environment({**local, "KHAI_LLM_ALLOW_HTTP": "maybe"})
        self.assertEqual(caught.exception.code, "invalid_llm_setting")

    def test_trace_headers_are_an_explicit_opt_in(self):
        """KHAI_LLM_TRACE_HEADERS=true turns on the correlation headers for a tracing gateway; unset,
        empty or false leaves them off; anything else is refused."""
        for on in ("true", "1", "yes", " TRUE "):
            with self.subTest(value=on):
                self.assertTrue(LLMSettings.from_environment({**LLM, "KHAI_LLM_TRACE_HEADERS": on}).trace_headers)
        for off in ({}, {"KHAI_LLM_TRACE_HEADERS": ""}, {"KHAI_LLM_TRACE_HEADERS": "false"}):
            with self.subTest(off=off):
                self.assertFalse(LLMSettings.from_environment({**LLM, **off}).trace_headers)
        with self.assertRaises(ValidationError) as caught:
            LLMSettings.from_environment({**LLM, "KHAI_LLM_TRACE_HEADERS": "maybe"})
        self.assertEqual(caught.exception.code, "invalid_llm_setting")

    def test_nemo_relay_is_an_explicit_opt_in_with_its_own_settings(self):
        """KHAI_NEMO_RELAY=true asks the gateway to run NeMo Relay in front of KHAI_LLM_BASE_URL, which
        stays the real endpoint; the CLI, OTLP endpoint and service name have defaults or are checked."""
        for off in ({}, {"KHAI_NEMO_RELAY": ""}, {"KHAI_NEMO_RELAY": "false"}):
            with self.subTest(off=off):
                self.assertIsNone(LLMSettings.from_environment({**LLM, **off}).nemo_relay)
        llm = LLMSettings.from_environment({**LLM, "KHAI_NEMO_RELAY": "true"})
        self.assertEqual(llm.base_url, LLM["KHAI_LLM_BASE_URL"])
        self.assertEqual(llm.nemo_relay, NemoRelaySettings())
        self.assertEqual((llm.nemo_relay.binary, llm.nemo_relay.otlp_endpoint, llm.nemo_relay.service_name),
                         ("nemo-relay", None, "khai"))
        configured = LLMSettings.from_environment({
            **LLM, "KHAI_NEMO_RELAY": "1", "KHAI_NEMO_RELAY_BIN": "/opt/relay/nemo-relay",
            "KHAI_NEMO_RELAY_OTLP_ENDPOINT": "https://traces.example/v1/traces",
            "KHAI_NEMO_RELAY_SERVICE_NAME": "tao-core-khai",
        }).nemo_relay
        self.assertEqual(configured, NemoRelaySettings(
            binary="/opt/relay/nemo-relay", otlp_endpoint="https://traces.example/v1/traces", service_name="tao-core-khai",
        ))
        for bad in (
            {"KHAI_NEMO_RELAY": "maybe"},
            {"KHAI_NEMO_RELAY": "true", "KHAI_NEMO_RELAY_OTLP_ENDPOINT": "https://user:pw@traces.example/"},
            {"KHAI_NEMO_RELAY": "true", "KHAI_NEMO_RELAY_SERVICE_NAME": "two words"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError) as caught:
                LLMSettings.from_environment({**LLM, **bad})
            self.assertEqual(caught.exception.code, "invalid_llm_setting")

    def test_app_config_carries_llm_settings_only_when_configured(self):
        agent = {}
        self.assertIsNone(AppConfig.from_environment(agent).llm)
        self.assertEqual(AppConfig.from_environment({**agent, **LLM}).llm.model_name, "gpt-test")

    def test_the_api_key_itself_is_never_part_of_settings(self):
        settings = LLMSettings.from_environment(
            {**LLM, "KHAI_LLM_API_KEY": "sk-secret", **VLM, "KHAI_VLM_API_KEY": "vlm-secret"}
        )
        self.assertNotIn("sk-secret", repr(settings))
        self.assertNotIn("vlm-secret", repr(settings))


VLM = {"KHAI_VLM_BASE_URL": "https://vlm.example/v1", "KHAI_VLM_MODEL": "qwen3-vl"}


class VlmSettingsTests(unittest.TestCase):
    """The gap analysis' own VLM endpoint (KHAI_VLM_*), which onboarding asks."""

    def test_without_one_the_gap_analysis_has_no_endpoint_of_its_own(self):
        for environment in (LLM, {**LLM, "KHAI_VLM_BASE_URL": " ", "KHAI_VLM_MODEL": "", "KHAI_VLM_API_KEY": "k"}):
            with self.subTest(environment=environment):
                settings = LLMSettings.from_environment(environment)
                self.assertIsNone(settings.deft)

    def test_its_endpoint_model_and_whether_its_key_has_a_value_are_read(self):
        settings = LLMSettings.from_environment({**LLM, **VLM, "KHAI_VLM_API_KEY": "vlm-secret"})
        self.assertEqual(
            (settings.deft.base_url, settings.deft.model, settings.deft.api_key_set, settings.deft.allow_http),
            ("https://vlm.example/v1", "qwen3-vl", True, False),
        )
        # An endpoint that needs no key: its key may be empty (or missing).
        for empty in ({"KHAI_VLM_API_KEY": ""}, {"KHAI_VLM_API_KEY": "  "}, {}):
            with self.subTest(key=empty):
                self.assertFalse(LLMSettings.from_environment({**LLM, **VLM, **empty}).deft.api_key_set)

    def test_new_profile_never_inherits_a_secret_from_a_legacy_endpoint(self):
        env = {**LLM, **VLM, "KHAI_VLM_API_KEY": "old-secret",
               "KHAI_DEFT_MODEL": "plan", "KHAI_DEFT_BASE_URL": "https://plan.example/v1"}
        profile = LLMSettings.from_environment(env).deft
        self.assertEqual(profile.api_key_env_var, "KHAI_DEFT_API_KEY")
        self.assertFalse(profile.api_key_set)
        self.assertNotIn("old-secret", repr(profile))
        with self.assertRaises(ValidationError):
            LLMSettings.from_environment({**env, "KHAI_DEFT_MODEL": ""})

    def test_a_plain_http_endpoint_uses_the_url_scheme(self):
        local = {**LLM, "KHAI_VLM_BASE_URL": "http://10.0.0.5:8000/v1", "KHAI_VLM_MODEL": "qwen3-vl"}
        allowed = LLMSettings.from_environment(local)
        self.assertEqual((allowed.deft.base_url, allowed.deft.allow_http), ("http://10.0.0.5:8000/v1", True))

    def test_an_endpoint_without_its_model_or_one_that_is_no_http_url_is_refused(self):
        refused = [
            ({"KHAI_VLM_BASE_URL": "https://vlm.example/v1"}, "missing_llm_setting"),
            ({"KHAI_VLM_MODEL": "qwen3-vl"}, "missing_llm_setting"),
            ({**VLM, "KHAI_VLM_BASE_URL": "ftp://vlm.example/v1"}, "invalid_llm_setting"),
            ({**VLM, "KHAI_VLM_BASE_URL": "https://user:pass@vlm.example/v1"}, "invalid_llm_setting"),
            ({**VLM, "KHAI_VLM_BASE_URL": "https://vlm.example/v1?key=1"}, "invalid_llm_setting"),
            ({**VLM, "KHAI_VLM_BASE_URL": "vlm.example/v1"}, "invalid_llm_setting"),
            ({**VLM, "KHAI_LLM_API_KEY_ENV": "KHAI_VLM_API_KEY"}, "invalid_llm_setting"),
        ]
        for override, code in refused:
            with self.subTest(override=override), self.assertRaises(ValidationError) as caught:
                LLMSettings.from_environment({**LLM, **override})
            self.assertEqual(caught.exception.code, code)

    def test_deft_can_be_configured_before_enabling_chat(self):
        self.assertIsNone(LLMSettings.from_environment(VLM))


if __name__ == "__main__":
    unittest.main()
