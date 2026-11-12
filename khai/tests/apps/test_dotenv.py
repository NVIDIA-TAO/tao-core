# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Env-file parsing and application, and the LLM settings read from the environment."""

import unittest
from pathlib import Path

from khai.core.errors import ValidationError

from khai.apps.config.dotenv import apply_dotenv, load_dotenv_file, parse_dotenv
from khai.apps.config.app import AppConfig
from khai.apps.config.llm import LLMSettings
from apps_support import TemporaryDirectoryMixin

LLM = {
    "KHAI_LLM_MODEL": "gpt-test",
    "KHAI_LLM_MAX_CONTEXT_TOKENS": "8000",
    "KHAI_LLM_MAX_OUTPUT_TOKENS": "512",
    "KHAI_LLM_BASE_URL": "https://models.example/v1",
    "KHAI_CHAT_SYSTEM_PROMPT": "Be helpful.",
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
        self.assertEqual(settings.system_prompt, "Be helpful.")
        self.assertFalse(settings.allow_http)

    def test_every_setting_can_be_overridden(self):
        settings = LLMSettings.from_environment(
            {
                **LLM,
                "KHAI_LLM_BASE_URL": "http://localhost:8000/v1",
                "KHAI_LLM_API_KEY_ENV": "MY_KEY",
                "KHAI_LLM_TIMEOUT_SECONDS": "5.5",
                "KHAI_LLM_OUTPUT_TOKEN_PARAMETER": "max_tokens",
                "KHAI_LLM_ALLOW_HTTP": "true",
                "KHAI_CHAT_SYSTEM_PROMPT": "Be brief.",
                "KHAI_CHAT_HISTORY_MESSAGES": "6",
            }
        )
        self.assertEqual(
            (settings.base_url, settings.api_key_env_var, settings.timeout_seconds, settings.output_token_parameter),
            ("http://localhost:8000/v1", "MY_KEY", 5.5, "max_tokens"),
        )
        self.assertEqual((settings.allow_http, settings.system_prompt, settings.history_messages), (True, "Be brief.", 6))

    def test_endpoint_and_prompt_are_required_and_explicit_limits_are_validated(self):
        required = (
            "KHAI_LLM_BASE_URL",
            "KHAI_CHAT_SYSTEM_PROMPT",
        )
        for missing in required:
            with self.subTest(missing=missing), self.assertRaises(ValidationError) as caught:
                LLMSettings.from_environment({k: v for k, v in LLM.items() if k != missing})
            self.assertEqual(caught.exception.code, "missing_llm_setting")
        with self.assertRaises(ValidationError):
            LLMSettings.from_environment({**LLM, "KHAI_CHAT_SYSTEM_PROMPT": "  "})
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

    def test_app_config_carries_llm_settings_only_when_configured(self):
        agent = {"KHAI_GATEWAY_AGENT_NAME": "intake", "KHAI_GATEWAY_AGENT_VERSION": "1"}
        self.assertIsNone(AppConfig.from_environment(agent).llm)
        self.assertEqual(AppConfig.from_environment({**agent, **LLM}).llm.model_name, "gpt-test")

    def test_the_api_key_itself_is_never_part_of_settings(self):
        settings = LLMSettings.from_environment({**LLM, "KHAI_LLM_API_KEY": "sk-secret"})
        self.assertNotIn("sk-secret", repr(settings))


if __name__ == "__main__":
    unittest.main()
