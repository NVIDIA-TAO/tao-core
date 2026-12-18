# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI chat loop over real server-sent events, plus SSE client parsing edge cases."""

import io
import unittest
from unittest import mock

from khai.core.errors import ProviderError

from khai.apps.cli.main import main
from apps_support import (
    ScriptedLLM,
    TemporaryDirectoryMixin,
    make_chat_service,
    make_config,
    open_application,
    sent_texts,
)
from test_cli import serve


class ChatCliTests(TemporaryDirectoryMixin, unittest.TestCase):
    def start(self, llm, *, chat=True):
        from khai.apps.gateway.app import create_app
        from khai.apps.gateway.service import SessionService

        self.config = make_config(self.directory)
        self.application = open_application(self.config)
        service = make_chat_service(self.application, llm) if chat else None
        server = serve(create_app(SessionService(self.application.sessions), service))
        self.port = server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)

    def run_cli(self, *argv, typed=()):
        out, err = io.StringIO(), io.StringIO()
        # No developer .env or published gateway address may redirect the CLI from this test's gateway.
        environment = {
            "HOME": str(self.directory),
            "KHAI_ENV_FILE": str(self.directory / "absent.env"),
            "KHAI_GATEWAY_PORT": str(self.port),
        }
        with mock.patch("builtins.input", side_effect=list(typed)):
            code = main(list(argv), environment=environment, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def session_ids(self):
        out = self.run_cli("session", "list")[1]
        return [line.split()[0] for line in out.splitlines()]

    def history(self, session_id):
        return self.run_cli("session", "resume", session_id, "--no-chat")[1]

    def test_new_session_enters_chat_and_saves_each_turn(self):
        self.start(ScriptedLLM())

        code, out, err = self.run_cli("session", "new", typed=["hello", "how are you", "/exit"])

        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        session_id = lines[0]
        self.assertIn("khai> echo: hello", out)
        self.assertIn("khai> echo: how are you", out)
        self.assertEqual(self.session_ids(), [session_id])
        saved = self.history(session_id)
        for expected in ("you> hello", "khai> echo: hello", "you> how are you", "khai> echo: how are you"):
            self.assertIn(expected, saved)

    def test_a_pasted_paragraph_is_one_turn(self):
        """The lines of a paste arrive at once (more input waiting after each): they are sent as one
        message, blank lines kept, not one turn per line."""
        self.start(ScriptedLLM())
        pasted = ["Fine-tune a model on pas-v3.1-light in these dirs:", "", "* as", "* asdasd"]
        waiting = iter([True, True, True, False, False])  # after each line read; then "/exit" is typed

        with mock.patch("khai.apps.cli.render._pending_input", side_effect=lambda: next(waiting)):
            code, out, err = self.run_cli("session", "new", typed=[*pasted, "/exit"])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count("khai> echo:"), 1)
        # The one reply echoes the whole paragraph (its list rendered as bullets).
        self.assertIn("khai> echo: " + pasted[0] + "\n\n  - as\n  - asdasd\n", out)

    def test_no_chat_flag_only_creates_the_session(self):
        self.start(ScriptedLLM())
        code, out, _ = self.run_cli("session", "new", "--no-chat")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.split()), 1)

    def test_show_commands_reports_no_execution_for_a_text_only_answer(self):
        self.start(ScriptedLLM())
        session = self.run_cli("session", "new", "--no-chat")[1].strip()
        code, out, err = self.run_cli("session", "resume", session, "--show-commands", typed=["hi", "/exit"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Intake did not call a Python or Bash tool this turn.", out)
        self.assertIn("khai> echo: hi", out)

    def test_resume_shows_history_then_continues_the_same_conversation(self):
        llm = ScriptedLLM()
        self.start(llm)
        session_id = self.run_cli("session", "new", typed=["first", "/exit"])[1].splitlines()[0]

        code, out, _ = self.run_cli("session", "resume", session_id[:8], typed=["second", "/exit"])

        self.assertEqual(code, 0)
        self.assertLess(out.index("you> first"), out.index("khai> echo: second"))
        self.assertEqual(
            sent_texts(llm.requests[1]),
            ["first", "echo: first", "second"],
        )
        self.assertEqual(self.history(session_id).count("you>"), 2)

    def test_blank_lines_are_ignored_and_eof_leaves_cleanly(self):
        llm = ScriptedLLM()
        self.start(llm)
        code, out, _ = self.run_cli("session", "new", typed=["", "   ", "hi", EOFError()])
        self.assertEqual(code, 0)
        self.assertEqual(len(llm.requests), 1)
        self.assertIn("khai> echo: hi", out)

    def test_ctrl_c_leaves_cleanly(self):
        self.start(ScriptedLLM())
        code, _, _ = self.run_cli("session", "new", typed=[KeyboardInterrupt()])
        self.assertEqual(code, 0)

    def test_failed_turn_prints_the_error_and_the_chat_continues(self):
        llm = ScriptedLLM(failures=[ProviderError("provider_timeout", "Model request timed out", retryable=True)])
        self.start(llm)

        code, out, err = self.run_cli("session", "new", typed=["first", "second", "/exit"])

        self.assertEqual(code, 0)
        self.assertIn("error [provider_timeout]: Model request timed out", err)
        self.assertIn("khai> echo: second", out)
        session_id = out.splitlines()[0]
        saved = self.history(session_id)
        self.assertIn("provider_timeout", saved)
        self.assertIn("khai> echo: second", saved)

    def test_chat_without_a_configured_model_reports_it_and_exits_nonzero(self):
        self.start(ScriptedLLM(), chat=False)
        code, out, err = self.run_cli("session", "new", typed=["hello"])
        self.assertEqual(code, 1)
        self.assertIn("chat_not_configured", err)
        self.assertEqual(len(self.session_ids()), 1)  # the session itself was still created
        self.assertNotIn("khai>", out)

    def test_unknown_session_is_reported_when_resuming(self):
        self.start(ScriptedLLM())
        code, _, err = self.run_cli("session", "resume", "nope", typed=["hi"])
        self.assertEqual(code, 1)
        self.assertIn("session_not_found", err)


class GatewayStartupTests(TemporaryDirectoryMixin, unittest.TestCase):
    """`khai gateway serve` reads .env, builds chat from it and warns about a missing key."""

    def serve(self, env_text, environment=None, real_environment=False):
        env_file = self.directory / ".env"
        env_file.write_text(env_text, encoding="utf-8")
        environment = {
            "HOME": str(self.directory),
            "KHAI_ENV_FILE": str(env_file),
            "KHAI_DATABASE_PATH": str(self.directory / "data" / "khai.db"),
            **(environment or {}),
        }
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("uvicorn.run") as run, mock.patch.dict("os.environ", {}, clear=False) as process:
            process.pop("KHAI_TEST_KEY", None)
            if real_environment:
                process.update(environment)
                environment = None  # main() then serves the real process environment
            code = main(["gateway", "serve"], environment=environment, stdout=out, stderr=err)
            key_after = process.get("KHAI_TEST_KEY")
        return code, err.getvalue(), run, key_after

    BASE = (
        "KHAI_GATEWAY_PORT=8650\n"
        "KHAI_LLM_MODEL=gpt-test\nKHAI_LLM_MAX_CONTEXT_TOKENS=8000\nKHAI_LLM_MAX_OUTPUT_TOKENS=512\n"
        "KHAI_LLM_API_KEY_ENV=KHAI_TEST_KEY\n"
        "KHAI_LLM_BASE_URL=https://models.example/v1\n"
    )

    def test_settings_come_from_the_env_file_and_chat_routes_are_served(self):
        code, err, run, key = self.serve(self.BASE + "KHAI_TEST_KEY=from-file\n")
        self.assertEqual(code, 0)
        self.assertNotIn("warning", err)
        self.assertIn("info: loaded settings from", err)
        self.assertNotIn("from-file", err)
        self.assertIsNone(key)  # an injected environment is never mutated
        app = run.call_args.args[0]
        self.assertIn("/v1/sessions/{session_id}/chat/stream", {route.path for route in app.routes})
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")

    def test_serving_the_real_environment_adds_file_values_for_the_provider_to_read(self):
        code, _, _, key = self.serve(self.BASE + "KHAI_TEST_KEY=from-file\n", real_environment=True)
        self.assertEqual((code, key), (0, "from-file"))
        code, _, _, key = self.serve(
            self.BASE + "KHAI_TEST_KEY=from-file\n", {"KHAI_TEST_KEY": "from-process"}, real_environment=True
        )
        self.assertEqual(key, "from-process")

    def test_empty_api_key_allows_anonymous_inference(self):
        code, err, _, _ = self.serve(self.BASE)
        self.assertEqual(code, 0)
        self.assertNotIn("warning", err)

    def test_real_environment_overrides_the_env_file(self):
        code, err, run, _ = self.serve(self.BASE + "KHAI_GATEWAY_PORT=9001\n", {"KHAI_GATEWAY_PORT": "9002"})
        self.assertEqual(run.call_args.kwargs["port"], 9002)

    def test_without_a_model_the_gateway_serves_sessions_but_not_chat(self):
        code, err, run, _ = self.serve("KHAI_GATEWAY_PORT=8650\n")
        self.assertEqual(code, 0)
        self.assertNotIn("warning", err)
        app = run.call_args.args[0]
        self.assertIn("/v1/sessions", {route.path for route in app.routes})

    def test_a_malformed_env_file_fails_without_echoing_its_content(self):
        code, err, run, _ = self.serve("KHAI_GATEWAY_PORT=8650\nsk-this-is-a-secret\n")
        self.assertEqual(code, 1)
        self.assertIn("invalid_env_file", err)
        self.assertNotIn("sk-this-is-a-secret", err)
        run.assert_not_called()


class ServerSentEventClientTests(unittest.TestCase):
    """GatewayClient.chat_stream against canned byte streams; no server needed."""

    def stream(self, body: bytes, status: int = 200):
        import httpx

        from khai.apps.cli.client import GatewayClient

        transport = httpx.MockTransport(lambda request: httpx.Response(status, content=body))
        return GatewayClient("http://gateway.test", transport=transport)

    @staticmethod
    def frame(name, **data):
        import json

        return f"event: {name}\ndata: {json.dumps({'api_version': 1, **data})}\n\n".encode()

    def test_events_are_yielded_in_order(self):
        body = self.frame("accepted") + self.frame("message", content="hi") + self.frame("done", status="completed")
        events = list(self.stream(body).chat_stream("s", "x"))
        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(events[1][1]["content"], "hi")

    def test_stream_without_done_is_an_error_not_a_silent_success(self):
        from khai.apps.cli.client import GatewayError

        for body in (b"", self.frame("accepted"), self.frame("accepted") + self.frame("message", content="hi")):
            with self.subTest(body=body[:20]), self.assertRaises(GatewayError) as caught:
                list(self.stream(body).chat_stream("s", "x"))
            self.assertEqual(caught.exception.code, "stream_interrupted")

    def test_a_silent_stream_is_no_answer_and_leaves_the_chat_open(self):
        # A read timeout is a gateway that answers nothing, not one that cannot be reached.
        import httpx

        from khai.apps.cli.client import GatewayClient, GatewayError
        from khai.apps.cli.main import _FATAL_CHAT_ERRORS

        def handler(request):
            raise httpx.ReadTimeout("timed out", request=request)

        client = GatewayClient("http://gateway.test", transport=httpx.MockTransport(handler))
        with self.assertRaises(GatewayError) as caught:
            list(client.chat_stream("s", "x"))
        self.assertEqual(caught.exception.code, "gateway_no_answer")
        self.assertIn("/history", caught.exception.message)
        self.assertNotIn("gateway_no_answer", _FATAL_CHAT_ERRORS)

    def test_bad_events_are_rejected(self):
        from khai.apps.cli.client import GatewayError

        cases = {
            "invalid_response": b"event: message\ndata: not json\n\n",
            "unsupported_api_version": b'event: message\ndata: {"api_version": 2}\n\n',
        }
        for code, body in cases.items():
            with self.subTest(code=code), self.assertRaises(GatewayError) as caught:
                list(self.stream(body).chat_stream("s", "x"))
            self.assertEqual(caught.exception.code, code)

    def test_http_errors_before_the_stream_use_the_error_envelope(self):
        import json

        from khai.apps.cli.client import GatewayError

        body = json.dumps({"api_version": 1, "error": {"code": "session_not_found", "message": "gone"}}).encode()
        with self.assertRaises(GatewayError) as caught:
            list(self.stream(body, status=404).chat_stream("s", "x"))
        self.assertEqual((caught.exception.code, caught.exception.status), ("session_not_found", 404))

    def test_session_ids_are_escaped_in_the_stream_path(self):
        import httpx

        from khai.apps.cli.client import GatewayClient

        seen = []

        def handler(request):
            seen.append(request.url.raw_path.decode())
            return httpx.Response(200, content=self.frame("done", status="completed"))

        list(GatewayClient("http://gateway.test", transport=httpx.MockTransport(handler)).chat_stream("a/b", "x"))
        self.assertEqual(seen, ["/v1/sessions/a%2Fb/chat/stream"])


if __name__ == "__main__":
    unittest.main()
