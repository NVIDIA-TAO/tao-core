# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Data Gear's VLM check: the probe the gear container runs (against a local endpoint), the
endpoint a Data Gear session checks, the check run once the containers open, and the proposal's
warning about a VLM URL that names the machine itself.

Ported from release tao-khai 15ae54ce, onto our recorded-readiness model: which workers are on the
gateway's machine is read from the recorded ``machine_id`` of their last readiness check
(``workers.json``), not the registration.
"""

import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pytest
from harness_session_support import ScriptedSite
from harness_support import site, task

from khai.harness.cv.sessions.records import OPENING_VLM
from khai.harness.cv.sessions.sessions import GearSessions
from khai.harness.cv.task import LOOPBACK_VLM, PlanCompiler
from khai.harness.cv.vlm_check import (
    EXIT_BUSY,
    EXIT_KEY,
    EXIT_UNREACHABLE,
    VLM_CHECK_BASE_URL,
    VLM_CHECK_KEY_ENV,
    VLM_CHECK_MODEL,
    VLM_CHECK_TIMEOUT,
    VLM_PROBE,
    container_url,
    loopback_url,
    vlm_check_reason,
)

KEY = "KHAI_DEFT_API_KEY"
A100 = "NVIDIA A100 80GB PCIe"


class Endpoint:
    """A Responses endpoint on this machine answering each POST with ``status`` and ``body``."""

    def __init__(self, status=200, body=None):
        self.status, self.body, self.requests = (
            status,
            body or {"status": "completed", "output": []},
            [],
        )
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                endpoint.requests.append(
                    (self.path, dict(self.headers), json.loads(self.rfile.read(length)))
                )
                payload = json.dumps(endpoint.body).encode()
                self.send_response(endpoint.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint():
    served = Endpoint()
    yield served
    served.close()


def probe(base_url, key=None):
    """Run the probe as the gear container does: its environment, the key under ``KEY`` when given."""
    environment = {
        "PATH": os.environ["PATH"],
        VLM_CHECK_BASE_URL: base_url,
        VLM_CHECK_MODEL: "qwen-vl",
        VLM_CHECK_KEY_ENV: KEY if key else "",
        VLM_CHECK_TIMEOUT: "10",
        **({KEY: key} if key else {}),
    }
    return subprocess.run(
        [sys.executable, "-c", VLM_PROBE],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )


# --- the probe


def test_the_probe_asks_the_responses_api_with_an_image_and_the_key(endpoint):
    ran = probe(endpoint.base_url, key="secret-key")

    assert ran.returncode == 0, ran.stdout
    ((path, headers, body),) = endpoint.requests
    assert path == "/v1/responses"
    assert headers["Authorization"] == "Bearer secret-key"
    assert body["model"] == "qwen-vl"
    assert [part["type"] for part in body["input"][0]["content"]] == [
        "input_text",
        "input_image",
    ]
    assert "secret-key" not in ran.stdout


def test_the_probe_sends_no_key_when_the_endpoint_has_none(endpoint):
    assert probe(endpoint.base_url).returncode == 0
    assert "Authorization" not in endpoint.requests[0][1]


@pytest.mark.parametrize(
    "status,code", [(401, EXIT_KEY), (403, EXIT_KEY), (404, 14), (429, EXIT_BUSY), (503, EXIT_BUSY)]
)
def test_the_probe_says_how_the_endpoint_refused(endpoint, status, code):
    endpoint.status, endpoint.body = status, {"error": {"message": "nope"}}

    ran = probe(endpoint.base_url)

    assert ran.returncode == code
    assert f"HTTP {status} from {endpoint.base_url}/responses" in ran.stdout


def test_the_probe_refuses_an_answer_that_is_not_a_responses_result(endpoint):
    endpoint.body = {"error": "bad model"}
    assert probe(endpoint.base_url).returncode == 15


def test_an_endpoint_nothing_listens_at_is_unreachable():
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
    ran = probe(f"http://127.0.0.1:{port}/v1")

    assert ran.returncode == EXIT_UNREACHABLE
    assert "cannot reach" in ran.stdout


# --- the report


@pytest.mark.parametrize(
    "url,loopback",
    [
        ("http://localhost:8000/v1", True),
        ("http://127.0.0.1:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://10.63.177.208:8000/v1", False),
        ("https://inference-api.nvidia.com/v1", False),
    ],
)
def test_a_url_naming_the_machine_itself_is_loopback(url, loopback):
    assert loopback_url(url) is loopback


def test_an_unreachable_loopback_endpoint_on_another_machine_says_what_to_set_instead():
    url = "http://localhost:8000/v1"
    reason = vlm_check_reason(
        EXIT_UNREACHABLE, url, "container_exit (exit code 11)", worker_id="w2"
    )

    assert reason.startswith(
        "the endpoint cannot be reached from the gear container (http://localhost:8000/v1)"
    )
    assert "names the gateway's machine" in reason
    assert "worker w2 is not on the gateway's machine" in reason
    assert "/model deft" in reason
    assert "names the gateway's machine" not in vlm_check_reason(EXIT_KEY, url, "x")


def test_an_unreachable_loopback_endpoint_asked_from_the_gateways_machine_says_what_to_check():
    reached = "http://host.docker.internal:8000/v1"
    reason = vlm_check_reason(EXIT_UNREACHABLE, "http://localhost:8000/v1", "x", reached=reached)

    assert "(http://localhost:8000/v1, asked as http://host.docker.internal:8000/v1)" in reason
    assert "listen on all interfaces (0.0.0.0)" in reason
    assert "/model deft" not in reason


@pytest.mark.parametrize(
    "url,reached",
    [
        ("http://localhost:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://127.0.0.1:8000/v1/", "http://host.docker.internal:8000/v1/"),
        ("https://[::1]/v1?x=1", "https://host.docker.internal/v1?x=1"),
        ("http://10.63.177.208:8000/v1", "http://10.63.177.208:8000/v1"),
        ("https://inference-api.nvidia.com/v1", "https://inference-api.nvidia.com/v1"),
    ],
)
def test_a_loopback_url_is_sent_as_the_host_a_container_reaches(url, reached):
    assert container_url(url) == reached


# --- the endpoint a Data Gear session checks


def sessions(tmp_path, gear="data_gear"):
    return GearSessions(ScriptedSite(tmp_path / "gears"), gear)


ASTRA = {
    "name": "astra_attribute",
    "params": {"model": "m", "base_url": "http://h:1/v1", "api_key_env": KEY},
}


def test_a_data_gear_running_astra_checks_its_vlm(tmp_path):
    endpoint = sessions(tmp_path).vlm_endpoint({"methods": {"gap_analysis": ASTRA}})
    assert endpoint == {"model": "m", "base_url": "http://h:1/v1", "api_key_env": KEY}


def test_a_data_gear_without_astras_vlm_checks_checks_none(tmp_path):
    off = {**ASTRA, "params": {**ASTRA["params"], "verify": False}}
    assert sessions(tmp_path).vlm_endpoint({"methods": {"gap_analysis": off}}) is None
    other = {"name": "task_metrics", "params": {}}
    assert sessions(tmp_path).vlm_endpoint({"methods": {"gap_analysis": other}}) is None


def test_another_gears_session_checks_no_vlm(tmp_path):
    assert sessions(tmp_path, gear="model_gear").vlm_endpoint(
        {"methods": {"gap_analysis": ASTRA}}
    ) is None


def test_the_vlm_is_checked_once_the_containers_are_open(tmp_path):
    gear = sessions(tmp_path)
    gear._save(
        "s1",
        {
            "job": {
                "plan_id": "plan-1",
                "revision": 1,
                "methods": {"gap_analysis": ASTRA},
            },
            "state": "submitted",
        },
    )
    phases = []

    def opened(plan_id, project_id):
        phases.append("open")
        return gear._site

    def checked(plan_id, project_id, endpoint):
        phases.append(("vlm", gear._load("s1")["opening"], plan_id, endpoint["base_url"]))

    with (
        mock.patch.object(gear._site, "open", opened),
        mock.patch.object(gear._site, "check_vlm", checked),
    ):
        record = gear._opened("s1", gear._load("s1"))

    assert phases == ["open", ("vlm", OPENING_VLM, "plan-1", "http://h:1/v1")]
    assert "opening" not in record


# --- the proposal


HERE = "a" * 64


def recorded(worker_id, machine_id, model=A100):
    """A worker as ``worker_facts`` lists it: one GPU of ``model`` and its recorded ``machine_id``."""
    return {
        "id": worker_id,
        "gpus": 1,
        "gpu_model": model,
        "inventory": [{"index": 0, "model": model, "memory_mb": 81920}],
        "machine_id": machine_id,
    }


def loopback_warnings(workers):
    """The draft's ``vlm_endpoint_loopback`` warnings, with ``workers`` the recorded readiness facts
    (None: nothing recorded — which machine a worker is on is then unknown)."""
    context = site()
    value = task(
        methods={
            **task()["methods"],
            "gap_analysis": {
                "name": "astra_attribute",
                "params": {"base_url": "http://localhost:8000/v1"},
            },
        },
        deployment={"device": "local GPU", "runtime": "trt", "precision": "int8"},
    )
    resources = None if workers is None else {"workers": workers}
    with mock.patch("khai.harness.cv.task.machine_identity", return_value=HERE):
        draft = PlanCompiler(context, resources=resources).draft(value)
    return [item for item in draft["summary"].get("warnings", []) if item["code"] == LOOPBACK_VLM]


def test_a_localhost_vlm_needs_no_warning_when_every_worker_is_on_the_gateways_machine():
    assert loopback_warnings([recorded("w1", HERE)]) == []


def test_a_localhost_vlm_warns_naming_the_workers_on_other_machines():
    workers = [recorded("w1", HERE), recorded("w2", "b" * 64), recorded("w3", None)]
    (warning,) = loopback_warnings(workers)
    assert "workers w2, w3 are not on the gateway's machine" in warning["message"]


def test_a_proposal_whose_gap_analysis_vlm_is_localhost_warns_before_approval():
    warnings = loopback_warnings(None)  # no worker's machine is known

    (warning,) = warnings
    assert warning["details"] == {"base_url": "http://localhost:8000/v1"}
    assert "cannot be reached from the gear containers" in warning["message"]
    assert "did not say which machine it is on" in warning["message"]


def test_a_proposal_whose_vlm_is_not_loopback_warns_nothing():
    context = site()
    value = task(
        methods={
            **task()["methods"],
            "gap_analysis": {
                "name": "astra_attribute",
                "params": {"base_url": "http://10.63.177.208:8000/v1"},
            },
        },
    )
    warnings = PlanCompiler(context).draft(value)["summary"].get("warnings", [])
    assert LOOPBACK_VLM not in [item["code"] for item in warnings]
