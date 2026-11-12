# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 endpoint credentials held by the gateway: the REST routes, the client, the CLI and settings."""

import io
import json
import unittest

from khai.core.errors import ValidationError
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry

from khai.apps.cli.main import main
from khai.apps.config.worker_listener import WorkerListenerConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from apps_support import TemporaryDirectoryMixin, make_config, open_application

SECRET = "endpoint-secret-value"


def endpoint_body(**changes):
    return {
        "endpoint_url": "http://10.86.83.44:8333",
        "access_key_id": "SEAWEEDKEY1234",
        "secret_access_key": SECRET,
        **changes,
    }


class StorageEndpointRouteTests(TemporaryDirectoryMixin, unittest.TestCase):
    def build(self, registry):
        from fastapi.testclient import TestClient

        application = open_application(make_config(self.directory))
        app = create_app(SessionService(application.sessions), storage_endpoints=registry)
        client = TestClient(app, base_url="http://127.0.0.1")
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def test_endpoints_are_added_listed_and_removed_without_showing_secrets(self):
        registry = S3EndpointRegistry()
        client = self.build(registry)

        first = client.put("/v1/storage/endpoints", json=endpoint_body())
        second = client.put(
            "/v1/storage/endpoints",
            json=endpoint_body(endpoint_url="HTTPS://S3.Example.com/", region="eu-west-1", default=True),
        )
        listed = client.get("/v1/storage/endpoints")
        removed = client.delete("/v1/storage/endpoints", params={"endpoint_url": "https://s3.example.com"})
        after = client.get("/v1/storage/endpoints").json()["endpoints"]

        self.assertEqual(first.status_code, 200)
        self.assertEqual(
            first.json()["endpoint"],
            {
                "endpoint_url": "http://10.86.83.44:8333",
                "region": "us-east-1",
                "access_key_id": "…1234",
                "default": True,
            },
        )
        self.assertEqual(second.json()["endpoint"]["endpoint_url"], "https://s3.example.com")
        self.assertEqual(
            [(item["endpoint_url"], item["default"]) for item in listed.json()["endpoints"]],
            [("http://10.86.83.44:8333", False), ("https://s3.example.com", True)],
        )
        self.assertEqual(removed.status_code, 204)
        self.assertEqual([item["endpoint_url"] for item in after], ["http://10.86.83.44:8333"])
        self.assertIsNone(registry.default_endpoint)
        for response in (first, second, listed):
            self.assertNotIn(SECRET, response.text)
            self.assertNotIn("SEAWEEDKEY", response.text)

    def test_invalid_or_unknown_endpoints_are_refused_without_echoing_values(self):
        client = self.build(S3EndpointRegistry())
        cases = [
            (client.put("/v1/storage/endpoints", json=endpoint_body(endpoint_url="ftp://host")), 422),
            (client.put("/v1/storage/endpoints", json=endpoint_body(region="Not A Region")), 422),
            (client.put("/v1/storage/endpoints", json={"endpoint_url": "http://host:1"}), 422),
            (client.delete("/v1/storage/endpoints", params={"endpoint_url": "http://unknown:1"}), 404),
            (client.delete("/v1/storage/endpoints"), 422),
        ]
        codes = [response.json()["error"]["code"] for response, _ in cases]
        self.assertEqual([response.status_code for response, _ in cases], [status for _, status in cases])
        self.assertEqual(
            codes,
            [
                "invalid_storage_config",
                "invalid_storage_config",
                "invalid_request",
                "storage_endpoint_unknown",
                "invalid_request",
            ],
        )
        self.assertIn("Invalid S3 endpoint_url: use an http:// or https:// URL", cases[0][0].text)
        self.assertNotIn(SECRET, "".join(response.text for response, _ in cases))

    def test_without_a_registry_the_routes_are_unavailable(self):
        response = self.build(None).get("/v1/storage/endpoints")
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (409, "storage_endpoints_unavailable"))


class FakeEndpointClient:
    def __init__(self, endpoints=()):
        self.endpoints = list(endpoints)
        self.calls = []

    def put_storage_endpoint(self, endpoint):
        self.calls.append(("put", endpoint))
        return {"endpoint": {"endpoint_url": endpoint["endpoint_url"], "region": "us-east-1", "access_key_id": "…1234", "default": endpoint["default"]}}

    def list_storage_endpoints(self):
        return {"endpoints": self.endpoints}

    def remove_storage_endpoint(self, endpoint_url):
        self.calls.append(("remove", endpoint_url))

    def close(self):
        pass


class StorageEndpointCommandTests(unittest.TestCase):
    def run_command(self, client, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = main(
            ["storage", "endpoint", *argv],
            environment={},
            client_factory=lambda settings: client,
            stdout=out,
            stderr=err,
        )
        return code, out.getvalue(), err.getvalue()

    def test_add_sends_the_credentials_once_and_prints_no_secret(self):
        client = FakeEndpointClient()
        code, out, _ = self.run_command(
            client,
            "add",
            "--endpoint",
            "http://10.86.83.44:8333",
            "--access-key-id",
            "SEAWEEDKEY1234",
            "--secret-access-key",
            SECRET,
            "--default",
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "added http://10.86.83.44:8333  region us-east-1  key …1234  default\n")
        self.assertEqual(
            client.calls,
            [
                (
                    "put",
                    {
                        "endpoint_url": "http://10.86.83.44:8333",
                        "access_key_id": "SEAWEEDKEY1234",
                        "secret_access_key": SECRET,
                        "region": None,
                        "default": True,
                    },
                )
            ],
        )

    def test_list_and_remove(self):
        listed = {"endpoint_url": "https://s3.example.com", "region": "eu-west-1", "access_key_id": "…9999", "default": False}
        client = FakeEndpointClient([listed])
        self.assertEqual(self.run_command(client, "list")[1], "https://s3.example.com  region eu-west-1  key …9999\n")
        self.assertIn("no S3 endpoints", self.run_command(FakeEndpointClient(), "list")[2])
        code, out, _ = self.run_command(client, "remove", "--endpoint", "https://s3.example.com")
        self.assertEqual((code, out), (0, "removed https://s3.example.com\n"))
        self.assertEqual(client.calls, [("remove", "https://s3.example.com")])


class StorageEndpointClientTests(unittest.TestCase):
    def test_requests_use_the_endpoint_routes(self):
        import httpx

        from khai.apps.cli.client import GatewayClient

        seen = []

        def handler(request):
            seen.append((request.method, request.url.path, dict(request.url.params), request.content))
            if request.method == "DELETE":
                return httpx.Response(204)
            return httpx.Response(200, json={"api_version": 1, "endpoints": [], "endpoint": {}})

        client = GatewayClient("http://gateway.test", transport=httpx.MockTransport(handler))
        client.put_storage_endpoint(endpoint_body())
        client.list_storage_endpoints()
        client.remove_storage_endpoint("http://10.86.83.44:8333")

        self.assertEqual([(method, path) for method, path, _, _ in seen], [("PUT", "/v1/storage/endpoints"), ("GET", "/v1/storage/endpoints"), ("DELETE", "/v1/storage/endpoints")])
        self.assertEqual(json.loads(seen[0][3]), endpoint_body())
        self.assertEqual(seen[2][2], {"endpoint_url": "http://10.86.83.44:8333"})


class ObjectUrlExpirySettingTests(unittest.TestCase):
    def test_the_lifetime_of_signed_urls_is_configurable_and_bounded(self):
        self.assertEqual(WorkerListenerConfig.from_environment({}).object_url_expiry_seconds, 900)
        configured = WorkerListenerConfig.from_environment({"KHAI_OBJECT_URL_EXPIRY_SECONDS": "120"})
        self.assertEqual(configured.object_url_expiry_seconds, 120)
        for value in ("abc", "59", "604801", "1.5"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                WorkerListenerConfig.from_environment({"KHAI_OBJECT_URL_EXPIRY_SECONDS": value})


if __name__ == "__main__":
    unittest.main()
