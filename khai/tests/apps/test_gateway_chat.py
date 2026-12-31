# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat over the gateway: REST request/response and server-sent events, against real SQLite."""

import asyncio
import json
import unittest

from khai.core.contracts.llm import FinishReason, LLMTurn
from khai.core.errors import ProviderError

from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from apps_support import (
    ScriptedLLM,
    TemporaryDirectoryMixin,
    make_chat_service,
    make_config,
    open_application,
    sent_texts,
)


def parse_sse(text: str) -> list:
    """Parse a complete event stream into (event, data) pairs."""
    events = []
    for frame in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


class GatewayChatTests(TemporaryDirectoryMixin, unittest.TestCase):
    def build(self, llm, *, chat=True):
        from fastapi.testclient import TestClient

        self.config = make_config(self.directory)
        self.application = open_application(self.config)
        self.chat_service = make_chat_service(self.application, llm) if chat else None
        app = create_app(SessionService(self.application.sessions), self.chat_service)
        client = TestClient(app, base_url="http://127.0.0.1")
        client.__enter__()  # runs lifespan, so shutdown cancels turns cleanly
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def new_session(self, client) -> str:
        return client.post("/v1/sessions").json()["session_id"]

    def history(self, client, session_id):
        body = client.get(f"/v1/sessions/{session_id}/messages").json()
        return [(m["role"], m["content"]) for m in body["messages"]]

    def test_rest_chat_returns_the_reply_and_saves_both_messages(self):
        client = self.build(ScriptedLLM())
        session_id = self.new_session(client)

        response = client.post(f"/v1/sessions/{session_id}/chat", json={"text": "hello"})

        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["api_version"], 1)
        self.assertEqual(body["reply"]["content"], "echo: hello")
        self.assertEqual(body["user_message"]["content"], "hello")
        self.assertEqual(self.history(client, session_id), [("user", "hello"), ("assistant", "echo: hello")])

    def test_chat_masks_credentials_before_the_model_and_in_both_public_directions(self):
        reply = LLMTurn(text="result token=not-for-chat", finish_reason=FinishReason.END_TURN)
        llm = ScriptedLLM(turns=[reply, reply])
        client = self.build(llm)
        session_id = self.new_session(client)
        for suffix in ("", "/stream"):
            response = client.post(
                f"/v1/sessions/{session_id}/chat{suffix}",
                json={"text": 'inspect --password "a private phrase" https://data/file?sig=signed'},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("result token=[redacted]", response.text)
            self.assertNotIn("not-for-chat", response.text)
            self.assertEqual(sent_texts(llm.requests[-1])[-1],
                             "inspect --password [redacted] https://data/file?[redacted]")
        self.assertEqual(self.history(client, session_id), [
            ("user", "inspect --password [redacted] https://data/file?[redacted]"),
            ("assistant", "result token=[redacted]"),
        ] * 2)

    def test_sse_chat_streams_accepted_message_done_and_saves_both_messages(self):
        client = self.build(ScriptedLLM())
        session_id = self.new_session(client)

        with client.stream("POST", f"/v1/sessions/{session_id}/chat/stream", json={"text": "hello"}) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            self.assertEqual(response.headers["cache-control"], "no-cache")
            events = parse_sse("".join(response.iter_text()))

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        for _, data in events:
            self.assertEqual((data["api_version"], data["session_id"]), (1, session_id))
        self.assertEqual(events[1][1]["content"], "echo: hello")
        self.assertEqual(events[2][1]["status"], "completed")
        self.assertEqual(self.history(client, session_id), [("user", "hello"), ("assistant", "echo: hello")])

    def test_a_long_turn_streams_keepalive_comments_until_its_reply(self):
        # A turn silent past the CLI's read timeout looked like an unreachable gateway and closed the chat.
        from unittest import mock

        class SlowLLM(ScriptedLLM):
            async def generate(self, request):
                await asyncio.sleep(0.3)
                return await super().generate(request)

        client = self.build(SlowLLM())
        session_id = self.new_session(client)

        with mock.patch("khai.apps.gateway.app.CHAT_KEEPALIVE_SECONDS", 0.05):
            with client.stream("POST", f"/v1/sessions/{session_id}/chat/stream", json={"text": "hello"}) as response:
                frames = "".join(response.iter_text()).strip().split("\n\n")

        self.assertIn(": keepalive", frames)
        events = parse_sse("\n\n".join(frame for frame in frames if not frame.startswith(":")))
        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(events[1][1]["content"], "echo: hello")

    def test_conversation_continues_across_requests_and_transports(self):
        llm = ScriptedLLM()
        client = self.build(llm)
        session_id = self.new_session(client)
        client.post(f"/v1/sessions/{session_id}/chat", json={"text": "one"})
        with client.stream("POST", f"/v1/sessions/{session_id}/chat/stream", json={"text": "two"}) as response:
            "".join(response.iter_text())
        client.post(f"/v1/sessions/{session_id}/chat", json={"text": "three"})

        self.assertEqual(
            sent_texts(llm.requests[2]),
            ["one", "echo: one", "two", "echo: two", "three"],
        )
        self.assertEqual(len(self.history(client, session_id)), 6)

    def test_model_failure_over_rest_is_an_error_envelope_and_is_still_saved(self):
        llm = ScriptedLLM(failures=[ProviderError("provider_timeout", "timeout password=private", retryable=True)])
        client = self.build(llm)
        session_id = self.new_session(client)

        response = client.post(f"/v1/sessions/{session_id}/chat", json={"text": "hello"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "provider_timeout")
        self.assertTrue(response.json()["error"]["retryable"])
        self.assertEqual(response.json()["error"]["message"], "timeout password=[redacted]")
        saved = self.history(client, session_id)
        self.assertEqual([role for role, _ in saved], ["user", "assistant"])
        self.assertIn("provider_timeout", saved[1][1])
        self.assertNotIn("private", saved[1][1])

    def test_unusable_model_output_over_rest_is_a_bad_gateway_not_a_client_error(self):
        empty = LLMTurn(text=" ", finish_reason=FinishReason.END_TURN)
        client = self.build(ScriptedLLM(turns=[empty]))
        session_id = self.new_session(client)
        response = client.post(f"/v1/sessions/{session_id}/chat", json={"text": "hello"})
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (502, "empty_model_reply"))

    def test_model_failure_over_sse_is_an_error_event_inside_a_200_stream(self):
        llm = ScriptedLLM(failures=[ProviderError("provider_timeout", "timeout token=private")])
        client = self.build(llm)
        session_id = self.new_session(client)

        with client.stream("POST", f"/v1/sessions/{session_id}/chat/stream", json={"text": "hello"}) as response:
            status = response.status_code
            events = parse_sse("".join(response.iter_text()))

        self.assertEqual(status, 200)
        self.assertEqual([name for name, _ in events], ["accepted", "error", "done"])
        self.assertEqual(events[1][1]["error"]["code"], "provider_timeout")
        self.assertEqual(events[1][1]["error"]["message"], "timeout token=[redacted]")
        self.assertEqual(events[2][1]["status"], "failed")

    def test_invalid_requests_get_normal_http_errors_before_any_stream_opens(self):
        client = self.build(ScriptedLLM())
        session_id = self.new_session(client)
        for suffix in ("chat", "chat/stream"):
            with self.subTest(suffix=suffix):
                unknown = client.post(f"/v1/sessions/missing/{suffix}", json={"text": "hi"})
                self.assertEqual((unknown.status_code, unknown.json()["error"]["code"]), (404, "session_not_found"))
                empty = client.post(f"/v1/sessions/{session_id}/{suffix}", json={"text": "  "})
                self.assertEqual((empty.status_code, empty.json()["error"]["code"]), (422, "empty_request"))
                malformed = client.post(f"/v1/sessions/{session_id}/{suffix}", json={"wrong": 1})
                self.assertEqual((malformed.status_code, malformed.json()["error"]["code"]), (422, "invalid_request"))
        self.assertEqual(self.history(client, session_id), [])

    def test_chat_is_not_implemented_when_no_model_is_configured(self):
        client = self.build(ScriptedLLM(), chat=False)
        session_id = self.new_session(client)
        for suffix in ("chat", "chat/stream"):
            with self.subTest(suffix=suffix):
                response = client.post(f"/v1/sessions/{session_id}/{suffix}", json={"text": "hi"})
                self.assertEqual((response.status_code, response.json()["error"]["code"]), (501, "chat_not_configured"))

    def test_second_turn_while_one_is_running_is_a_conflict(self):
        gate = asyncio.Event()
        client = self.build(ScriptedLLM(gate=gate))
        session_id = self.new_session(client)

        async def start_slow_turn():
            handle = await self.chat_service.start_turn(session_id, "slow")
            await asyncio.sleep(0)
            return handle

        async def finish(handle):
            gate.set()
            return await handle.result()

        running = client.portal.call(start_slow_turn)
        response = client.post(f"/v1/sessions/{session_id}/chat", json={"text": "impatient"})
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (409, "turn_in_progress"))
        client.portal.call(finish, running)
        self.assertEqual(self.history(client, session_id), [("user", "slow"), ("assistant", "echo: slow")])


if __name__ == "__main__":
    unittest.main()
