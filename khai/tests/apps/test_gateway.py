# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gateway REST behavior against the real SQLite session store."""

import asyncio
import stat
import unittest

from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import SessionKey
from khai.harness.sessions.lifecycle import SessionReferences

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

    def test_list_rejects_out_of_range_limit(self):
        for limit in (0, 201):
            with self.subTest(limit=limit):
                response = self.client.get("/v1/sessions", params={"limit": limit})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "invalid_page_size")

    def test_sessions_and_history_survive_reopening_the_database(self):
        session_id = self.create_session()
        request = UserRequest(
            request_id="r1", task_id="t1", session=self.key(session_id), text="hello there"
        )
        asyncio.run(self.application.sessions.accept(request))

        reopened = asyncio.run(ApplicationFactory(self.config).open())
        from fastapi.testclient import TestClient

        with TestClient(
            create_app(SessionService(reopened.sessions)), base_url="http://127.0.0.1"
        ) as client:
            messages = client.get(f"/v1/sessions/{session_id}/messages").json()["messages"]
            listed = client.get("/v1/sessions").json()["sessions"]
        self.assertEqual([(m["role"], m["content"]) for m in messages], [("user", "hello there")])
        self.assertEqual([item["session_id"] for item in listed], [session_id])

    def test_unknown_session_is_not_found_for_every_route(self):
        for method, path in (
            ("get", "/v1/sessions/missing"),
            ("get", "/v1/sessions/missing/messages"),
            ("get", "/v1/sessions/missing/plans"),
            ("get", "/v1/sessions/missing/plans/p"),
            ("delete", "/v1/sessions/missing"),
        ):
            with self.subTest(path=path, method=method):
                response = getattr(self.client, method)(path)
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

    def test_plan_routes_report_not_implemented_even_when_the_store_holds_references(self):
        session_id = self.create_session()
        asyncio.run(
            self.application.sessions.add_references(
                self.key(session_id), SessionReferences(plan_ids=("plan-1",))
            )
        )
        for path in (f"/v1/sessions/{session_id}/plans", f"/v1/sessions/{session_id}/plans/plan-1"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 501)
                self.assertEqual(response.json()["error"]["code"], "plans_not_implemented")
                self.assertEqual(response.json()["api_version"], 1)

    def test_plan_routes_still_report_unknown_sessions(self):
        response = self.client.get("/v1/sessions/missing/plans")
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (404, "session_not_found"))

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


if __name__ == "__main__":
    unittest.main()
