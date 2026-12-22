# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only a fixed probe may cross the operator CLI boundary for a registered target inventory."""

import io
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from khai.apps.cli.client import GatewayClient
from khai.apps.cli.main import main
from khai.apps.gateway.app import create_app
from khai.integrations.sandbox.targets import TargetExecution
from khai.integrations.sandbox.worker_inventory import load_inventory

_URL = "http://127.0.0.1"
_PROBE = "/v1/execution/targets/probe"


@pytest.fixture(params=["openshell-targets", "openshell"])
def site(tmp_path, request):
    root = tmp_path / "operator"
    root.mkdir(mode=0o700)
    inventory = {
        "schema": "khai.targets.v3",
        "workers": {"node": {
            "target_id": "node", "certificate_sha256": "a"*64, "architecture": "x86_64",
            "gpu_devices": {}, "environments": {"test": "image@sha256:" + "b"*64},
        }},
        "targets": {"cpu": {"worker": "node", "resource": "cpu", "environments": ["test"]}},
    }
    if request.param == "openshell":
        inventory["schema"] = "khai.workers.v1"
        inventory["workers"]["node"]["runtime"] = "openshell-target"
        path = root / "workers.json"
        path.write_text(json.dumps(inventory))
        path.chmod(0o600)
        settings = {"KHAI_EXECUTION_ROOT": str(root), "KHAI_EXECUTION_MODE": request.param}
        return TargetExecution(root, inventory=load_inventory(root)), settings
    path = root / "targets.json"
    path.write_text(json.dumps(inventory))
    path.chmod(0o600)
    environment = {"KHAI_EXECUTION_TARGET_ROOT": str(root), "KHAI_EXECUTION_MODE": "openshell-targets"}
    return TargetExecution(root), environment


def test_cli_uses_live_inventory_for_probes_and_closes_client_on_failure(site):
    gateway, environment = site
    gateway._registration = Mock(return_value=Mock(worker_id="node", gpus=()))
    gateway._transfer = AsyncMock(return_value={
        "exit_code": 0, "cleanup": "confirmed", "stdout": json.dumps({"architecture": "x86_64", "cuda": False}),
    })
    clients = []

    with TestClient(create_app(Mock(), targets=gateway), base_url=_URL) as http:
        def forward(request):
            assert request.method == "POST" and request.url.path == _PROBE and not request.url.query
            assert json.loads(request.content) == {
                "inventory_sha256": gateway.inventory_sha256, "target": "cpu", "environment": "test",
            }
            return http.post(request.url.path, json=json.loads(request.content))

        def connect(_):
            client = GatewayClient(_URL, transport=httpx.MockTransport(forward))
            clients.append(client)
            return client

        args = ["execution", "target", "probe", "--target", "cpu", "--environment", "test"]
        for count in (1, 2):
            out = io.StringIO()
            assert main(args, environment=environment, client_factory=connect, stdout=out) == 0
            cpu = json.loads(out.getvalue())["cpu"]
            assert cpu["available"] and not cpu["cached"]
            assert clients[-1]._http.is_closed and gateway._transfer.await_count == count
            assert gateway._transfer.await_args.args[1]["interpreter"] == "probe"
        gateway.describe = AsyncMock(side_effect=AssertionError("Probe must not run after inventory change"))
        fingerprint = gateway.inventory_sha256
        gateway.inventory_sha256 = "f"*64

        def stale(request):
            assert json.loads(request.content)["inventory_sha256"] == fingerprint
            return http.post(request.url.path, json=json.loads(request.content))

        client = GatewayClient(_URL, transport=httpx.MockTransport(stale))
        err = io.StringIO()
        assert main(args, environment=environment, client_factory=lambda _: client, stderr=err) == 1
        assert "inventory_mismatch" in err.getvalue() and client._http.is_closed
        gateway.describe.assert_not_awaited()


def test_gateway_rejects_operator_actions_owners_and_extra_fields(site):
    gateway, _ = site
    gateway.describe = AsyncMock(return_value={"cpu": {"available": True}})
    body = {"inventory_sha256": gateway.inventory_sha256}
    with TestClient(create_app(Mock(), targets=gateway), base_url=_URL) as client:
        assert client.post(_PROBE, json={}).status_code == 422
        for key in ("owner", "action", "script", "approval_id", "artifacts", "refresh"):
            assert client.post(_PROBE, json={**body, key: "untrusted"}).status_code == 422
        assert client.post(_PROBE, json={**body, "target": 1}).status_code == 422
        assert client.get(_PROBE).status_code == 405
        assert client.post("/v1/execution/targets/approve", json=body).status_code == 404
        gateway.describe.assert_not_awaited()
        assert client.post(_PROBE, json=body).json() == {
            "api_version": 1, "targets": {"cpu": {"available": True}},
        }
        gateway.describe.assert_awaited_once_with("operator", target=None, environment=None, refresh=True)
    gateway.registered = False
    for targets in (None, gateway):
        with TestClient(create_app(Mock(), targets=targets), base_url=_URL) as client:
            assert client.post(_PROBE, json=body).status_code == 404


def test_registered_ledger_work_stays_local(site):
    gateway, environment = site
    record = gateway.store.request("owner", {"target": "cpu", "argv": ["test"]})

    def offline(*args):
        out = io.StringIO()
        assert main(
            ["execution", "target", *args], environment=environment, stdout=out,
            client_factory=lambda _: pytest.fail("The gateway cannot issue decisions"),
        ) == 0
        return json.loads(out.getvalue())

    assert offline("review", record)["state"] == "pending"
    assert offline("deny", record)["state"] == "rejected"
    assert offline("history", "owner") == []


@pytest.mark.parametrize("transport", ["ws", "bogus", ""])
def test_cli_refuses_wrong_transport_before_probe(site, transport):
    _, environment = site
    client = Mock(side_effect=AssertionError("must not contact a gateway"))
    err = io.StringIO()
    status = main(
        ["execution", "target", "probe"], environment={**environment, "KHAI_WORKER_TRANSPORT": transport},
        client_factory=client, stderr=err,
    )
    assert status == 1 and "KHAI_WORKER_TRANSPORT" in err.getvalue()
    client.assert_not_called()
