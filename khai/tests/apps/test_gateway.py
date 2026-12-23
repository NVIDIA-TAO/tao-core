# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gateway REST behavior against the real SQLite session store."""

import asyncio
import stat
import unittest
from dataclasses import replace
from datetime import datetime
from unittest import mock

import khai

from khai.core.contracts.requests import UserRequest
from khai.core.errors import NotFoundError
from khai.core.contracts.scope import SessionKey

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.apps.config.app import DUMMY_USER_ID, AppConfig
from khai.apps.config.database import DatabaseConfig
from apps_support import TemporaryDirectoryMixin, make_config, open_application


class GatewayTests(TemporaryDirectoryMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient

        self.config = make_config(self.directory)
        self.application = open_application(self.config)
        self.client = TestClient(
            create_app(SessionService(self.application.sessions)), base_url="http://127.0.0.1"
        )
        self.addCleanup(self.client.close)

    def create_session(self) -> str:
        response = self.client.post("/v1/sessions")
        self.assertEqual(response.status_code, 201)
        return response.json()["session_id"]

    def key(self, session_id: str) -> SessionKey:
        return SessionKey(session_id=session_id, scope=self.config.scope)

    def test_create_get_and_list_newest_first_with_paging(self):
        first, second, third = (self.create_session() for _ in range(3))
        self.assertEqual(len({first, second, third}), 3)
        shown = self.client.get(f"/v1/sessions/{first}").json()
        self.assertEqual((shown["session_id"], shown["message_count"]), (first, 0))
        self.assertNotIn("plan_ids", shown)

        seen, cursor = [], None
        while True:
            params = {"limit": 2, **({"cursor": cursor} if cursor else {})}
            page = self.client.get("/v1/sessions", params=params).json()
            seen += [item["session_id"] for item in page["sessions"]]
            cursor = page["next_cursor"]
            if cursor is None:
                break
        self.assertEqual(sorted(seen), sorted([first, second, third]))
        self.assertEqual(len(seen), 3)

    def test_gateway_root_opens_docs_for_the_served_api(self):
        ui = self.client.get("/")
        self.assertEqual((ui.status_code, ui.url.path), (200, "/docs"))
        self.assertIn("/openapi.json", ui.text)
        redoc = self.client.get("/redoc")
        self.assertEqual(redoc.status_code, 200)
        self.assertIn("/openapi.json", redoc.text)

        schema = self.client.get("/openapi.json").json()
        self.assertEqual(
            schema["info"]["version"].split(".", 1)[0],
            str(self.client.get("/v1/user").json()["api_version"]),
        )
        paths = schema["paths"]
        self.assertNotIn("/", paths)
        self.assertIn("post", paths["/v1/sessions"])
        for endpoint in ("/v1/sessions/{session_id}/chat/stream", "/v1/smoke-tests/gpu"):
            self.assertEqual(set(paths[endpoint]["post"]["responses"]["200"]["content"]), {"text/event-stream"})

    def test_list_rejects_out_of_range_limit(self):
        for limit in (0, 201):
            with self.subTest(limit=limit):
                response = self.client.get("/v1/sessions", params={"limit": limit})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "invalid_page_size")

    def test_sessions_and_history_survive_reopening_the_database(self):
        session_id = self.create_session()
        request = UserRequest(request_id="r1", task_id="t1", session=self.key(session_id), text="hello there")
        asyncio.run(self.application.sessions.accept(request))

        reopened = asyncio.run(ApplicationFactory(self.config).open())
        from fastapi.testclient import TestClient

        with TestClient(create_app(SessionService(reopened.sessions)), base_url="http://127.0.0.1") as client:
            messages = client.get(f"/v1/sessions/{session_id}/messages").json()["messages"]
            listed = client.get("/v1/sessions").json()["sessions"]
        self.assertEqual([(m["role"], m["content"]) for m in messages], [("user", "hello there")])
        self.assertEqual([item["session_id"] for item in listed], [session_id])

    def test_unknown_session_is_not_found_for_every_route(self):
        for method, path, options in (
            ("get", "/v1/sessions/missing", {}),
            ("get", "/v1/sessions/missing/messages", {}),
            ("get", "/v1/sessions/missing/plans", {}),
            ("get", "/v1/sessions/missing/plans/p", {}),
            ("get", "/v1/sessions/missing/plans/p/report", {}),
            (
                "post",
                "/v1/sessions/missing/plans/p/stop",
                {"json": {"reason": "stop", "request_id": "req-1"}},
            ),
            ("delete", "/v1/sessions/missing", {}),
        ):
            with self.subTest(path=path, method=method):
                response = getattr(self.client, method)(path, **options)
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.json()["error"]["code"], "session_not_found")

    def test_delete_removes_an_empty_session(self):
        session_id = self.create_session()
        self.assertEqual(self.client.delete(f"/v1/sessions/{session_id}").status_code, 204)
        self.assertEqual(self.client.get(f"/v1/sessions/{session_id}").status_code, 404)

    def test_errors_use_the_versioned_envelope_for_validation_and_routing(self):
        cases = (
            (self.client.get("/v1/sessions", params={"limit": "abc"}), 422, "invalid_request"),
            (self.client.get("/v1/sessions/missing"), 404, "session_not_found"),
            (self.client.get("/v1/no-such-route"), 404, "http_error"),
        )
        for response, status, code in cases:
            with self.subTest(code=code):
                body = response.json()
                self.assertEqual(response.status_code, status)
                self.assertEqual((body["api_version"], body["error"]["code"]), (1, code))
                self.assertEqual(set(body["error"]), {"code", "message", "retryable"})

    def test_every_request_acts_as_the_single_dummy_user(self):
        user = self.client.get("/v1/user").json()
        self.assertEqual((user["api_version"], user["user_id"]), (1, DUMMY_USER_ID))
        session_id = self.create_session()
        self.assertEqual(self.client.get(f"/v1/sessions/{session_id}").json()["user_id"], DUMMY_USER_ID)
        self.assertEqual(self.config.scope.user_id, DUMMY_USER_ID)

    def plan_client(self, actions, on_plans_changed=None):
        """A gateway whose plan routes run the recording ``actions`` fake."""
        from fastapi.testclient import TestClient

        return TestClient(
            create_app(
                SessionService(
                    self.application.sessions,
                    plan_actions=actions,
                    on_plans_changed=on_plans_changed,
                )
            ),
            base_url="http://127.0.0.1",
        )

    def test_plan_list_show_and_report_run_the_khai_cv_actions_as_the_session(self):
        actions = FakePlanActions(
            {
                "status": lambda values: (
                    {"plans": [{"plan_id": "plan-1", "status": "executing"}]}
                    if "plan_id" not in values
                    else {"plan_id": values["plan_id"], "status": "executing", "next": "command"}
                ),
                "report": lambda values: {
                    "plan_id": values["plan_id"],
                    "state": "running",
                    "markdown": "# KHAI run\n",
                    "record": {"header": {"record_state": "running"}},
                },
            }
        )
        with self.plan_client(actions) as client:
            session_id = self.create_session()

            listed = client.get(f"/v1/sessions/{session_id}/plans")
            self.assertEqual(listed.status_code, 200)
            self.assertEqual(
                listed.json(),
                {
                    "api_version": 1,
                    "session_id": session_id,
                    "plans": [{"plan_id": "plan-1", "status": "executing"}],
                },
            )

            shown = client.get(f"/v1/sessions/{session_id}/plans/plan-1")
            self.assertEqual(shown.status_code, 200)
            self.assertEqual(
                shown.json()["plan"],
                {"plan_id": "plan-1", "status": "executing", "next": "command"},
            )

            report = client.get(f"/v1/sessions/{session_id}/plans/plan-1/report")
            self.assertEqual(report.status_code, 200)
            self.assertEqual(
                report.json(),
                {
                    "api_version": 1,
                    "session_id": session_id,
                    "plan_id": "plan-1",
                    "state": "running",
                    "markdown": "# KHAI run\n",
                    "record": {"header": {"record_state": "running"}},
                },
            )
        self.assertEqual(
            actions.calls,
            [
                (session_id, "status", {}),
                (session_id, "status", {"plan_id": "plan-1"}),
                (session_id, "report", {"plan_id": "plan-1"}),
            ],
        )

    def test_stopping_a_plan_posts_a_stop_command_and_wakes_the_scheduler(self):
        actions = FakePlanActions(
            {
                "plan-command": lambda values: {
                    "command_id": "command-1",
                    "plan_id": values["plan_id"],
                    "kind": values["kind"],
                    "status": "pending",
                }
            }
        )
        woken = []
        with self.plan_client(actions, on_plans_changed=lambda: woken.append(1)) as client:
            session_id = self.create_session()
            response = client.post(
                f"/v1/sessions/{session_id}/plans/plan-1/stop",
                json={"reason": "no longer needed", "request_id": "req-1"},
            )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(
            response.json(),
            {
                "api_version": 1,
                "session_id": session_id,
                "command_id": "command-1",
                "plan_id": "plan-1",
                "kind": "stop",
                "status": "pending",
            },
        )
        self.assertEqual(
            actions.calls,
            [
                (
                    session_id,
                    "plan-command",
                    {
                        "plan_id": "plan-1",
                        "kind": "stop",
                        "text": "no longer needed",
                        "idempotency_key": "rest-req-1",
                    },
                )
            ],
        )
        self.assertEqual(woken, [1])

    def test_stopping_a_plan_needs_a_reason_and_a_request_id(self):
        session_id = self.create_session()
        for body in (
            {},
            {"reason": "", "request_id": "req-1"},
            {"reason": "no longer needed"},
            {"reason": "no longer needed", "request_id": ""},
        ):
            with self.subTest(body=body):
                response = self.client.post(
                    f"/v1/sessions/{session_id}/plans/plan-1/stop", json=body
                )
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "invalid_request")

    def test_plan_routes_do_not_call_the_actions_for_an_unknown_session(self):
        actions = FakePlanActions({})
        with self.plan_client(actions) as client:
            for method, path, options in (
                ("get", "/v1/sessions/missing/plans", {}),
                ("get", "/v1/sessions/missing/plans/plan-1", {}),
                ("get", "/v1/sessions/missing/plans/plan-1/report", {}),
                (
                    "post",
                    "/v1/sessions/missing/plans/plan-1/stop",
                    {"json": {"reason": "stop", "request_id": "req-1"}},
                ),
            ):
                with self.subTest(path=path):
                    response = getattr(client, method)(path, **options)
                    self.assertEqual(response.status_code, 404)
                    self.assertEqual(response.json()["error"]["code"], "session_not_found")
        self.assertEqual(actions.calls, [])

    def test_a_plan_action_error_maps_to_its_http_status(self):
        actions = FakePlanActions({}, error=NotFoundError("unknown_plan", "No plan plan-1"))
        with self.plan_client(actions) as client:
            session_id = self.create_session()
            response = client.get(f"/v1/sessions/{session_id}/plans/plan-1")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "unknown_plan")

    def test_a_gateway_without_khai_cv_settings_has_no_plans(self):
        session_id = self.create_session()
        session = asyncio.run(self.application.sessions.restore(session_id))
        asyncio.run(
            self.application.sessions.stores.sessions.save(
                replace(session, plan_ids=("plan-1",)), session.version
            )
        )
        for path in (
            f"/v1/sessions/{session_id}/plans",
            f"/v1/sessions/{session_id}/plans/plan-1",
            f"/v1/sessions/{session_id}/plans/plan-1/report",
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 501)
                self.assertEqual(response.json()["error"]["code"], "plans_unavailable")
                self.assertEqual(response.json()["api_version"], 1)
        response = self.client.post(
            f"/v1/sessions/{session_id}/plans/plan-1/stop",
            json={"reason": "stop", "request_id": "req-1"},
        )
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (501, "plans_unavailable"))

    def test_requests_for_non_loopback_hosts_are_refused(self):
        for host in ("evil.example", "evil.example:8650", "10.0.0.5", ""):
            with self.subTest(host=host):
                response = self.client.get("/v1/sessions", headers={"Host": host})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "invalid_host")
        for host in ("127.0.0.1:8650", "localhost:8650", "localhost", "[::1]:8650", "[::1]"):
            with self.subTest(host=host):
                self.assertEqual(self.client.get("/v1/sessions", headers={"Host": host}).status_code, 200)

    def test_database_directory_is_created_private(self):
        nested = self.directory / "new-home" / "khai.db"
        base = make_config(self.directory)
        config = AppConfig(
            scope=base.scope, gateway_agent=base.gateway_agent, database=DatabaseConfig(path=nested)
        )
        open_application(config)
        self.assertEqual(stat.S_IMODE(nested.parent.stat().st_mode), 0o700)

    def test_success_bodies_carry_api_version(self):
        session_id = self.create_session()
        for path in ("", f"/{session_id}", f"/{session_id}/messages", f"/{session_id}/plans"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(f"/v1/sessions{path}").json()["api_version"], 1)

    def test_the_openapi_version_is_the_envelope_api_version(self):
        document = self.client.get("/openapi.json").json()

        self.assertRegex(document["info"]["version"], r"^\d+\.\d+\.\d+\S*$")
        major = int(document["info"]["version"].split(".", 1)[0])
        self.assertEqual(major, self.client.get("/v1/user").json()["api_version"])
        self.assertEqual(document["info"]["x-khai-version"], khai.__version__)
        for path in document["paths"]:
            with self.subTest(path=path):
                self.assertTrue(path.startswith(f"/v{major}/"), path)


class FakePlanActions:
    """A ``plan_actions`` fake: records ``(owner, action, values)`` calls and answers each
    action with its mapping entry (a value or a callable of the values) or raises ``error``."""

    def __init__(self, results, error=None):
        self.calls = []
        self.results = results
        self.error = error

    async def __call__(self, owner, action, values):
        self.calls.append((owner, action, dict(values)))
        if self.error is not None:
            raise self.error
        result = self.results[action]
        return result(values) if callable(result) else result


class FakePlanRuntime:
    """What the plan threads last saw of each owner's plans (``PlanRuntime.progress``)."""

    def __init__(self, progress):
        self._progress, self.asked = progress, []

    def progress(self, owner):
        self.asked.append(owner)
        return self._progress


RUNNING = {
    "plan_id": "plan-7f3a",
    "status": "running",
    "next": "wait",
    "started_at": "2026-11-20T18:00:00Z",
    "budget": {"max_teachers": 3, "teachers_used": 2, "seconds_left": 3000},
    "active": {
        "attempt": 2,
        "stage": "data",
        "steps": [{"step": "data_gear", "status": "submitted"}],
        "progress": {
            "state": "running",
            "run": "running",
            "steps_done": 4,
            "steps_total": 9,
            "round": 1,
            "running": ["i1_gap"],
            "next": "i1_route",
        },
    },
}


class PlanProgressTests(unittest.TestCase):
    def view(self, progress, now):
        from khai.apps.gateway.service import plan_progress

        runtime = FakePlanRuntime(progress)
        return plan_progress(runtime, "s-1", now=now), runtime.asked

    def test_each_executing_queued_and_resuming_plan_of_the_session_is_shown(self):
        started = datetime.fromisoformat("2026-11-20T18:00:00+00:00").timestamp()  # RUNNING's started_at
        progress = {
            "executing": [{"status": RUNNING, "read_at": started + 840}],
            "queued": [{"plan_id": "plan-9b1c", "owner": "s-1"}],
            "resuming": [
                {"plan_id": "plan-2e8d", "owner": "s-1", "resume_at": "2026-11-20T18:20:00Z", "due": False}
            ],
        }
        view, asked = self.view(progress, now=started + 842)
        self.assertEqual(asked, ["s-1"])
        self.assertEqual(view["session_id"], "s-1")
        self.assertEqual(
            view["plans"],
            [
                {
                    "plan_id": "plan-7f3a",
                    "status": "running",
                    "next": "wait",
                    "elapsed_seconds": 842,
                    "attempt": 2,
                    "max_attempts": 3,
                    "stage": "data",
                    "phase": None,
                    "steps_done": 4,
                    "steps_total": 9,
                    "running": ["i1_gap"],
                    "next_step": "i1_route",
                    "round": 1,
                    "seconds_left": 3000,
                    "updated_at": "2026-11-20T18:14:00+00:00",
                },
                {"plan_id": "plan-9b1c", "status": "queued"},
                {"plan_id": "plan-2e8d", "status": "failed", "resume_at": "2026-11-20T18:20:00Z"},
            ],
        )

    def test_a_plan_whose_run_is_prepared_shows_its_phase(self):
        preparing = {
            **RUNNING,
            "active": {"attempt": 1, "stage": "data", "progress": {"phase": "staging the data"}},
        }
        view, _ = self.view({"executing": [{"status": preparing, "read_at": 0.0}]}, now=0.0)
        (plan,) = view["plans"]
        self.assertEqual(
            (plan["phase"], plan["steps_total"], plan["running"]), ("staging the data", None, [])
        )

    def test_the_route_serves_the_plan_runtimes_view_and_nothing_without_one(self):
        from fastapi.testclient import TestClient

        runtime = FakePlanRuntime({"executing": [], "queued": [{"plan_id": "plan-9b1c", "owner": "s-1"}]})
        with TestClient(create_app(mock.Mock(), plans=runtime), base_url="http://127.0.0.1") as client:
            body = client.get("/v1/sessions/s-1/progress").json()
        self.assertEqual(
            body,
            {"api_version": 1, "session_id": "s-1", "plans": [{"plan_id": "plan-9b1c", "status": "queued"}]},
        )
        with TestClient(create_app(mock.Mock()), base_url="http://127.0.0.1") as client:
            self.assertEqual(client.get("/v1/sessions/s-1/progress").json()["plans"], [])


if __name__ == "__main__":
    unittest.main()


def test_live_progress_and_cli_disclose_every_default_decision():
    from khai.apps.gateway.service import _executing_view
    from khai.apps.cli.render import live_lines
    from khai.harness.agents.decision_provenance import summarize

    decisions = [
        {
            "attempt": 1,
            "stage": "data",
            "step": f"routing{number}",
            "answered_by": "default",
            "provenance": {
                "schema_version": 1,
                "source": "default",
                "fallback_policy": "use_default",
                "reason": {"code": "provider_timeout"},
            },
        }
        for number in range(1, 5)
    ]
    summary = summarize(decisions)
    view = _executing_view({"plan_id": "p", "status": "running", "decision_provenance": summary}, 0, 0)
    assert view["decision_provenance"] == summary
    assert "4 gear decision(s) used deterministic defaults" in view["decision_disclosure"]
    rendered = "\n".join(live_lines([view], frame="*", dot="-"))
    assert "provider_timeout" in rendered and "0 used LLM answers" in rendered
    assert all(f"routing{number}" in rendered for number in range(1, 5))


def test_progress_preserves_configured_constraints_without_inventing_worker_verification():
    from types import SimpleNamespace
    from khai.apps.gateway.service import plan_progress
    from khai.apps.cli.render import live_lines

    constraints = {
        "budget": {
            "limit_hours": 2,
            "enforcement_status": "unverified",
            "reason": "worker_enforcement_not_observed",
        },
        "rounds": {"maximum": 5, "all_rounds_guaranteed": False},
        "deployment": {"artifact_guaranteed": False},
    }
    notice = "Up to 5 rounds; early stop may occur. Budget configured; worker enforcement unverified. Deployment is conditional."
    fields = {"execution_constraints": constraints, "execution_disclosure": notice}
    runtime = SimpleNamespace(
        progress=lambda _: {
            "queued": [{"plan_id": "queued", **fields}],
            "executing": [{"status": {"plan_id": "running", "status": "running", **fields}, "read_at": 0}],
        }
    )
    plans = plan_progress(runtime, "session", now=0)["plans"]
    assert len(plans) == 2
    for plan in plans:
        assert plan["execution_constraints"] == constraints and plan["execution_disclosure"] == notice
        assert notice in "\n".join(live_lines([plan], frame="*", dot="-"))


class QueuePlaceTests(unittest.TestCase):
    def test_a_queued_plan_shows_its_place_and_the_estimated_wait_left(self):
        from khai.apps.gateway.service import plan_progress

        queued = [
            {"plan_id": "p1", "owner": "s-1", "position": 2, "queue_length": 3,
             "estimated_wait_seconds": 600, "estimated_at": 1000.0},
            {"plan_id": "p2", "owner": "s-1", "position": 3, "queue_length": 3,
             "estimated_wait_seconds": None, "estimated_at": 1000.0},
        ]
        plans = plan_progress(FakePlanRuntime({"queued": queued}), "s-1", now=1100.0)["plans"]
        self.assertEqual(
            [(p["plan_id"], p["position"], p["queue_length"], p["estimated_wait_seconds"]) for p in plans],
            [("p1", 2, 3, 500), ("p2", 3, 3, None)],
        )
        late = plan_progress(FakePlanRuntime({"queued": queued}), "s-1", now=5000.0)["plans"]
        self.assertEqual(late[0]["estimated_wait_seconds"], 0)
