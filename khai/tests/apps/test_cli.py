# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI commands end to end: argparse -> httpx -> uvicorn -> gateway -> SQLite."""

import asyncio
import contextlib
import io
import threading
import time
import unittest
from unittest import mock

from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import SessionKey

from khai.apps.cli.main import main
from khai.apps.config.app import DUMMY_USER_ID
from apps_support import TemporaryDirectoryMixin, make_config, open_application

STARTUP_TIMEOUT_SECONDS = 10


@contextlib.contextmanager
def serve(app):
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while not server.started:
        if time.monotonic() > deadline:
            raise TimeoutError("gateway did not start")
        time.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(timeout=STARTUP_TIMEOUT_SECONDS)


class FakePlanActions:
    """A ``plan_actions`` fake for the served gateway: records ``(owner, action, values)`` calls
    and answers each action with its mapping entry (a value or a callable of the values)."""

    def __init__(self, results):
        self.calls = []
        self.results = results

    async def __call__(self, owner, action, values):
        self.calls.append((owner, action, dict(values)))
        result = self.results[action]
        return result(values) if callable(result) else result


class CliTests(TemporaryDirectoryMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        from khai.apps.gateway.app import create_app
        from khai.apps.gateway.service import SessionService

        self.config = make_config(self.directory)
        self.application = open_application(self.config)
        server = serve(create_app(SessionService(self.application.sessions)))
        self.port = server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)

    def isolated(self):
        """No developer .env, and no gateway address another workspace published, can redirect the
        CLI from this test's gateway (a published address wins over the environment)."""
        return {"HOME": str(self.directory), "KHAI_ENV_FILE": str(self.directory / "absent.env")}

    def run_cli(self, *argv, port=None):
        environment = {**self.isolated(), "KHAI_GATEWAY_PORT": str(port or self.port)}
        out, err = io.StringIO(), io.StringIO()
        code = main(list(argv), environment=environment, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def new_session(self) -> str:
        code, out, _ = self.run_cli("session", "new", "--no-chat")
        self.assertEqual(code, 0)
        return out.strip()

    def key(self, session_id):
        return SessionKey(session_id=session_id, scope=self.config.scope)

    def test_new_list_and_show_by_unique_prefix(self):
        session_id = self.new_session()
        _, listing, _ = self.run_cli("session", "list")
        self.assertIn(session_id, listing)
        code, shown, _ = self.run_cli("session", "show", session_id[:8])
        self.assertEqual(code, 0)
        self.assertIn(f"session {session_id}", shown)
        self.assertIn("messages: 0", shown)

    def test_ambiguous_and_unknown_prefixes_fail(self):
        ids = [self.new_session() for _ in range(2)]
        common = ""
        for a, b in zip(*ids):
            if a != b:
                break
            common += a
        code, _, err = self.run_cli("session", "show", common)
        self.assertEqual(code, 1)
        self.assertIn("ambiguous_session", err)
        code, _, err = self.run_cli("session", "show", "zzzz-not-a-session")
        self.assertEqual(code, 1)
        self.assertIn("session_not_found", err)

    def test_resume_prints_history_without_touching_plans(self):
        session_id = self.new_session()
        asyncio.run(
            self.application.sessions.accept(
                UserRequest(request_id="r1", task_id="t1", session=self.key(session_id), text="train a model")
            )
        )
        code, out, _ = self.run_cli("session", "resume", session_id, "--no-chat")
        self.assertEqual(code, 0)
        self.assertIn("you> train a model", out)
        self.assertNotIn("plan", out)

    def test_show_names_the_dummy_user(self):
        session_id = self.new_session()
        _, out, _ = self.run_cli("session", "show", session_id)
        self.assertIn(f"user {DUMMY_USER_ID}", out)
        self.assertIn("messages: 0", out)

    def test_plan_commands_report_that_plans_are_unavailable(self):
        session_id = self.new_session()
        for command in (
            ("plan", "list", session_id),
            ("plan", "show", session_id, "plan-1"),
            ("plan", "report", session_id, "plan-1"),
            ("plan", "stop", session_id, "plan-1", "--reason", "stop"),
        ):
            with self.subTest(command=command):
                code, out, err = self.run_cli(*command)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("plans_unavailable", err)

    def test_plan_list_show_report_and_stop(self):
        from khai.apps.gateway.app import create_app
        from khai.apps.gateway.service import SessionService

        actions = FakePlanActions(
            {
                "status": lambda values: (
                    {
                        "plans": [
                            {"plan_id": "plan-1", "status": "executing", "next": "command"}
                        ]
                    }
                    if "plan_id" not in values
                    else {
                        "plan_id": values["plan_id"],
                        "status": "executing",
                        "revision": 2,
                        "reason": "accuracy not met",
                        "next": "command",
                    }
                ),
                "report": lambda values: {
                    "plan_id": values["plan_id"],
                    "state": "final",
                    "markdown": "# KHAI run plan-1: the model meets the target\n",
                    "record": {"header": {"record_state": "final"}},
                },
                "plan-command": lambda values: {
                    "command_id": "command-1",
                    "plan_id": values["plan_id"],
                    "kind": values["kind"],
                    "status": "pending",
                },
            }
        )
        server = serve(
            create_app(
                SessionService(self.application.sessions, plan_actions=actions)
            )
        )
        with server as port:
            session_id = self.new_session()

            code, out, _ = self.run_cli("plan", "list", session_id, port=port)
            self.assertEqual(code, 0)
            self.assertIn("plan-1  executing  next: command", out)

            code, out, _ = self.run_cli("plan", "show", session_id, "plan-1", port=port)
            self.assertEqual(code, 0)
            self.assertIn("plan plan-1  executing  revision 2", out)
            self.assertIn("reason: accuracy not met", out)

            code, out, _ = self.run_cli("plan", "report", session_id, "plan-1", port=port)
            self.assertEqual(code, 0)
            self.assertEqual(out, "# KHAI run plan-1: the model meets the target\n")

            code, out, _ = self.run_cli(
                "plan",
                "stop",
                session_id,
                "plan-1",
                "--reason",
                "no longer needed",
                "--request-id",
                "req-9",
                port=port,
            )
            self.assertEqual(code, 0)
            self.assertIn("command command-1  pending", out)
        self.assertEqual(
            actions.calls[-1],
            (
                session_id,
                "plan-command",
                {
                    "plan_id": "plan-1",
                    "kind": "stop",
                    "text": "no longer needed",
                    "idempotency_key": "rest-req-9",
                },
            ),
        )

    def test_plan_queue_shows_the_sessions_plans_with_their_place_and_estimated_wait(self):
        from khai.apps.gateway.app import create_app
        from khai.apps.gateway.service import SessionService

        session_id = self.new_session()
        code, out, _ = self.run_cli("plan", "queue", session_id)  # this gateway runs no plans
        self.assertEqual((code, out), (0, "No plan of this session is running or queued.\n"))

        class Plans:  # what the plan threads last saw (``PlanRuntime.progress``)
            def progress(self, owner):
                place = {"position": 2, "queue_length": 2, "estimated_at": time.time()}
                return {
                    "queued": [
                        {"plan_id": "plan-9b1c", "owner": owner, "estimated_wait_seconds": 3600, **place}
                    ]
                }

        server = serve(create_app(SessionService(self.application.sessions), plans=Plans()))
        port = server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)
        code, out, _ = self.run_cli("plan", "queue", session_id, port=port)
        self.assertEqual(code, 0)
        self.assertRegex(
            out,
            r"^- Plan plan-9b1c is queued - 2 of 2 in the queue - starts in about (59m 5\ds|1h 00m)\n$",
        )

    def test_delete_requires_confirmation_unless_yes(self):
        session_id = self.new_session()
        with mock.patch("builtins.input", return_value="n"):
            code, out, _ = self.run_cli("session", "delete", session_id)
        self.assertEqual((code, out.strip()), (1, "cancelled"))
        self.assertIn(session_id, self.run_cli("session", "list")[1])

        with mock.patch("builtins.input", return_value="y"):
            code, out, _ = self.run_cli("session", "delete", session_id)
        self.assertEqual((code, out.strip()), (0, f"deleted {session_id}"))
        self.assertNotIn(session_id, self.run_cli("session", "list")[1])

        other = self.new_session()
        self.assertEqual(self.run_cli("session", "delete", other, "--yes")[0], 0)

    def test_delete_without_a_terminal_cancels_instead_of_crashing(self):
        session_id = self.new_session()
        with mock.patch("builtins.input", side_effect=EOFError):
            code, out, _ = self.run_cli("session", "delete", session_id)
        self.assertEqual((code, out.strip()), (1, "cancelled"))
        self.assertIn(session_id, self.run_cli("session", "list")[1])

    def test_gateway_serve_validates_configuration_before_starting(self):
        out, err = io.StringIO(), io.StringIO()
        base = {
            "HOME": str(self.directory),
            "KHAI_ENV_FILE": str(self.directory / "no-such.env"),
        }
        for environment, expected in (
            ({**base, "KHAI_GATEWAY_AGENT_NAME": "intake"}, "retired_setting"),
            ({**base, "KHAI_GATEWAY_HOST": "0.0.0.0"}, "gateway_host_not_loopback"),
            ({**base, "KHAI_GATEWAY_PORT": "nope"}, "invalid_config"),
        ):
            with self.subTest(expected=expected):
                err.truncate(0)
                err.seek(0)
                self.assertEqual(main(["gateway", "serve"], environment=environment, stdout=out, stderr=err), 1)
                self.assertIn(expected, err.getvalue())

    def run_cli_with_env_file(self, env_text, *argv, environment=None):
        env_file = self.directory / ".env"
        env_file.write_text(env_text, encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        code = main(
            list(argv),
            environment={**self.isolated(), "KHAI_ENV_FILE": str(env_file), **(environment or {})},
            stdout=out,
            stderr=err,
        )
        return code, out.getvalue(), err.getvalue()

    def test_client_finds_the_gateway_address_in_the_env_file(self):
        session_id = self.new_session()
        code, out, _ = self.run_cli_with_env_file(f"KHAI_GATEWAY_PORT={self.port}\n", "session", "list")
        self.assertEqual(code, 0)
        self.assertIn(session_id, out)

    def test_real_environment_overrides_the_env_files_gateway_address(self):
        code, _, err = self.run_cli_with_env_file(
            f"KHAI_GATEWAY_PORT={self.port}\n", "session", "list", environment={"KHAI_GATEWAY_PORT": "1"}
        )
        self.assertEqual(code, 1)
        self.assertIn("gateway_unreachable", err)

    def test_client_ignores_every_other_env_file_setting(self):
        # Only the two address variables are read from the file; the model key and other
        # settings in it are neither used nor printed by client commands.
        text = f"KHAI_GATEWAY_PORT={self.port}\nKHAI_LLM_API_KEY=sk-secret\nKHAI_LLM_MODEL=x\nKHAI_TOKEN_PORT=1\n"
        code, _, err = self.run_cli_with_env_file(text, "session", "list")
        self.assertEqual(code, 0)
        self.assertNotIn("sk-secret", err)

    def test_malformed_env_file_is_reported_by_client_commands_too(self):
        code, _, err = self.run_cli_with_env_file("not a valid line\n", "session", "list")
        self.assertEqual(code, 1)
        self.assertIn("invalid_env_file", err)
        self.assertNotIn("not a valid line", err)

    def test_unreachable_gateway_is_reported(self):
        import socket

        # Reserve a free port, then close the socket so nothing listens on it.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            free_port = probe.getsockname()[1]
        code, _, err = self.run_cli("session", "list", port=free_port)
        self.assertEqual(code, 1)
        self.assertIn("gateway_unreachable", err)



class ClientContractTests(unittest.TestCase):
    """GatewayClient against canned transports; no server needed."""

    def client(self, handler):
        import httpx

        from khai.apps.cli.client import GatewayClient

        return GatewayClient("http://gateway.test", transport=httpx.MockTransport(handler))

    def test_unsupported_or_missing_api_version_is_rejected(self):
        import httpx

        from khai.apps.cli.client import GatewayError

        for body in ({"api_version": 2, "sessions": []}, {"sessions": []}):
            with self.subTest(body=body):
                client = self.client(lambda request, body=body: httpx.Response(200, json=body))
                with self.assertRaises(GatewayError) as caught:
                    client.list_sessions()
                self.assertEqual(caught.exception.code, "unsupported_api_version")

    def test_user_supplied_ids_are_escaped_in_paths(self):
        import httpx

        seen = []

        def handler(request):
            seen.append(request.url.raw_path.decode())
            return httpx.Response(200, json={"api_version": 1})

        self.client(handler).get_plan("a/b?c", "../x")
        self.client(handler).get_plan_report("a/b?c", "../x")
        self.client(handler).stop_plan("a/b?c", "../x", reason="stop", request_id="r")
        self.assertEqual(
            seen,
            [
                "/v1/sessions/a%2Fb%3Fc/plans/..%2Fx",
                "/v1/sessions/a%2Fb%3Fc/plans/..%2Fx/report",
                "/v1/sessions/a%2Fb%3Fc/plans/..%2Fx/stop",
            ],
        )

    def test_missing_optional_dependency_is_reported_not_raised(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict("sys.modules", {"httpx": None}):
            code = main(["session", "list"], environment={}, stdout=out, stderr=err)
        self.assertEqual(code, 1)
        self.assertIn("missing_dependency", err.getvalue())

    def test_malformed_or_unversioned_responses_become_gateway_errors(self):
        import httpx

        from khai.apps.cli.client import GatewayError

        cases = (
            (httpx.Response(200, text="not json"), "invalid_response"),
            (httpx.Response(200, json=["a list"]), "invalid_response"),
            (httpx.Response(500, text="<html>boom</html>"), "gateway_error"),
            (httpx.Response(500, json={"api_version": 1, "error": {"code": "x"}}), "gateway_error"),
            (httpx.Response(500, json={"error": {"code": "x", "message": "m"}}), "unsupported_api_version"),
            (httpx.Response(500, json={"api_version": 2, "error": {"code": "x", "message": "m"}}),
             "unsupported_api_version"),
            (httpx.Response(404, json={"api_version": 1, "error": {"code": "c", "message": "m"}}), "c"),
        )
        for response, code in cases:
            with self.subTest(code=code, status=response.status_code):
                client = self.client(lambda request, response=response: response)
                with self.assertRaises(GatewayError) as caught:
                    client.list_sessions()
                self.assertEqual(caught.exception.code, code)

    def test_unrelated_missing_modules_are_not_blamed_on_the_http_dependencies(self):
        with mock.patch("khai.apps.cli.main._COMMANDS", {("session", "list"): mock.Mock(
                side_effect=ModuleNotFoundError("boom", name="khai.harness"))}):
            with self.assertRaises(ModuleNotFoundError):
                main(["session", "list"], environment={},
                     stdout=io.StringIO(), stderr=io.StringIO())


if __name__ == "__main__":
    unittest.main()
