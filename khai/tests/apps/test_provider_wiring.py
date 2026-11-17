# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The real OpenAI-compatible provider, composed by the factory, against a local fake endpoint."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar
from unittest import mock

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope
from khai.harness.agents.intake import INTAKE_BASE_PROMPT

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.config.app import AppConfig
from khai.apps.config.database import DatabaseConfig
from khai.apps.config.llm import LLMSettings
from apps_support import TemporaryDirectoryMixin, drain

API_KEY = "sk-test-key-123"


class FakeOpenAI(BaseHTTPRequestHandler):
    requests: ClassVar[list] = []
    model_requests: ClassVar[list] = []
    model_metadata: ClassVar[dict] = {}
    status = 200
    reply = "pong"

    def do_GET(self):
        FakeOpenAI.model_requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization")}
        )
        body = json.dumps({"data": [{"id": "fake-model", **FakeOpenAI.model_metadata}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        FakeOpenAI.requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "body": json.loads(self.rfile.read(length))}
        )
        if FakeOpenAI.status != 200:
            payload = {"error": {"message": f"boom {API_KEY}"}}
        else:
            payload = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "fake-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": FakeOpenAI.reply}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }
        body = json.dumps(payload).encode()
        self.send_response(FakeOpenAI.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ProviderWiringTests(TemporaryDirectoryMixin, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        FakeOpenAI.requests, FakeOpenAI.status, FakeOpenAI.reply = [], 200, "pong"
        FakeOpenAI.model_requests, FakeOpenAI.model_metadata = [], {}
        self.server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    async def open_chat(self, **overrides):
        settings = LLMSettings(
            model_name="fake-model",
            max_context_tokens=overrides.pop("max_context_tokens", 8000),
            max_output_tokens=overrides.pop("max_output_tokens", 256),
            base_url=f"http://127.0.0.1:{self.server.server_port}/v1",
            api_key_env_var="KHAI_TEST_API_KEY",
            allow_http=True,
            **overrides,
        )
        config = AppConfig(
            scope=AccessScope(user_id="dummy-user", workspace_id="ws"),
            gateway_agent=AgentRef(name="intake", version="1"),
            database=DatabaseConfig(path=self.directory / "khai.db"),
            llm=settings,
        )
        self.config = config
        application = await ApplicationFactory(config).open()
        await application.sessions.create("s1")
        return application

    async def test_turn_reaches_the_endpoint_with_the_key_model_and_prompt_and_is_saved(self):
        with mock.patch.dict("os.environ", {"KHAI_TEST_API_KEY": API_KEY}):
            application = await self.open_chat()
            handle = await application.chat.start_turn("s1", "ping")
            events = await drain(handle)

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(events[1][1]["content"], "pong")
        (request,) = FakeOpenAI.requests
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["auth"], f"Bearer {API_KEY}")
        self.assertEqual(request["body"]["model"], "fake-model")
        self.assertEqual(request["body"]["max_completion_tokens"], 256)
        roles = [(m["role"], m["content"]) for m in request["body"]["messages"]]
        self.assertEqual([role for role, _ in roles], ["system", "user"])
        self.assertTrue(roles[0][1].startswith(INTAKE_BASE_PROMPT))
        self.assertIn("Plans are not available yet", roles[0][1])
        self.assertEqual(roles[1][1], "ping")
        reopened = await ApplicationFactory(self.config).open()
        session = await reopened.sessions.restore("s1")
        self.assertEqual([(m.role.value, m.content) for m in session.transcript], [("user", "ping"), ("assistant", "pong")])

    async def test_missing_api_key_is_a_recorded_error_that_never_reaches_the_network(self):
        with mock.patch.dict("os.environ", {}, clear=False) as environ:
            environ.pop("KHAI_TEST_API_KEY", None)
            application = await self.open_chat()
            events = await drain(await application.chat.start_turn("s1", "ping"))

        self.assertEqual(events[1][0], "error")
        self.assertEqual(events[1][1]["error"]["code"], "credential_unavailable")
        self.assertEqual(FakeOpenAI.requests, [])
        self.assertEqual(FakeOpenAI.model_requests, [])

    async def test_discovered_limits_reach_the_provider_and_effective_application_config(self):
        FakeOpenAI.model_metadata = {
            "context_length": 32000,
            "top_provider": {"context_length": 16000, "max_completion_tokens": 512},
        }
        with mock.patch.dict("os.environ", {"KHAI_TEST_API_KEY": API_KEY}):
            application = await self.open_chat(max_context_tokens=None, max_output_tokens=None)
            self.addAsyncCleanup(application.close_resources)
            events = await drain(await application.chat.start_turn("s1", "ping"))

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(
            FakeOpenAI.model_requests,
            [{"path": "/v1/models", "auth": f"Bearer {API_KEY}"}],
        )
        self.assertEqual(application.config.llm.max_context_tokens, 16000)
        self.assertEqual(application.config.llm.max_output_tokens, 512)
        self.assertEqual(application.config.llm.context_reserve_tokens, 4096)
        self.assertEqual(FakeOpenAI.requests[0]["body"]["max_completion_tokens"], 512)

    async def test_context_only_catalog_combines_with_manual_output_cap(self):
        FakeOpenAI.model_metadata = {"max_model_len": 16000}
        with mock.patch.dict("os.environ", {"KHAI_TEST_API_KEY": API_KEY}):
            application = await self.open_chat(max_context_tokens=None)
            self.addAsyncCleanup(application.close_resources)
            events = await drain(await application.chat.start_turn("s1", "ping"))

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(application.config.llm.max_context_tokens, 16000)
        self.assertEqual(application.config.llm.max_output_tokens, 256)
        self.assertEqual(FakeOpenAI.requests[0]["body"]["max_completion_tokens"], 256)

    async def test_the_endpoints_smaller_limits_lower_the_configured_ones(self):
        FakeOpenAI.model_metadata = {
            "context_length": 32000,
            "top_provider": {"context_length": 16000, "max_completion_tokens": 512},
        }
        with mock.patch.dict("os.environ", {"KHAI_TEST_API_KEY": API_KEY}):
            # .env.example's limits
            application = await self.open_chat(max_context_tokens=128000, max_output_tokens=1024)
            self.addAsyncCleanup(application.close_resources)
            events = await drain(await application.chat.start_turn("s1", "ping"))

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(FakeOpenAI.model_requests, [{"path": "/v1/models", "auth": f"Bearer {API_KEY}"}])
        self.assertEqual((application.config.llm.max_context_tokens, application.config.llm.max_output_tokens), (16000, 512))
        self.assertEqual(FakeOpenAI.requests[0]["body"]["max_completion_tokens"], 512)

    async def test_the_endpoints_larger_limits_leave_the_configured_ones(self):
        FakeOpenAI.model_metadata = {"context_length": 32000, "top_provider": {"max_completion_tokens": 4096}}
        with mock.patch.dict("os.environ", {"KHAI_TEST_API_KEY": API_KEY}):
            application = await self.open_chat()
            self.addAsyncCleanup(application.close_resources)
            events = await drain(await application.chat.start_turn("s1", "ping"))

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual((application.config.llm.max_context_tokens, application.config.llm.max_output_tokens), (8000, 256))
        self.assertEqual(FakeOpenAI.requests[0]["body"]["max_completion_tokens"], 256)

    async def test_provider_http_failure_is_recorded_without_leaking_the_key(self):
        FakeOpenAI.status = 500
        with mock.patch.dict("os.environ", {"KHAI_TEST_API_KEY": API_KEY}):
            application = await self.open_chat()
            events = await drain(await application.chat.start_turn("s1", "ping"))

        self.assertEqual([name for name, _ in events], ["accepted", "error", "done"])
        session = await application.sessions.restore("s1")
        stored = json.dumps([m.content for m in session.transcript]) + json.dumps(events[1][1])
        self.assertNotIn(API_KEY, stored)
        self.assertEqual(session.transcript[-1].role.value, "assistant")

    async def test_chat_is_absent_without_llm_settings(self):
        config = AppConfig(
            scope=AccessScope(user_id="dummy-user", workspace_id="ws"),
            gateway_agent=AgentRef(name="intake", version="1"),
            database=DatabaseConfig(path=self.directory / "plain.db"),
        )
        self.assertIsNone((await ApplicationFactory(config).open()).chat)


if __name__ == "__main__":
    unittest.main()
