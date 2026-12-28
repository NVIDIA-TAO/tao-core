# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NeMo Relay launcher (KHAI_NEMO_RELAY=true), with a stand-in for the Relay CLI."""

import http.server
import json
import logging
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from khai.integrations.llm import relay
from khai.integrations.llm.relay import (
    AUTHORIZATION_ENV,
    NemoRelay,
    check_credential,
    credential_shape_problem,
    plugin_configuration,
)

# Stands in for `nemo-relay ... gateway start`: records its arguments and plugin path, then listens.
FAKE_RELAY = """\
import json, os, socket, sys, time
args = sys.argv[1:]
host, port = args[args.index("--bind") + 1].rsplit(":", 1)
record = {"args": args, "plugins": os.environ.get("NEMO_RELAY_PLUGIN_CONFIG_PATH")}
with open(os.environ["FAKE_RELAY_RECORD"], "a") as handle:
    handle.write(json.dumps(record) + "\\n")
if os.environ.get("FAKE_RELAY_EXIT"):
    sys.exit(3)
server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((host, int(port)))
server.listen()
while True:
    time.sleep(1)
"""


@pytest.fixture
def fake(tmp_path):
    script = tmp_path / "fake_relay.py"
    script.write_text(FAKE_RELAY)
    binary = tmp_path / "nemo-relay"
    binary.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    binary.chmod(0o755)
    record = tmp_path / "record.jsonl"
    return binary, record, {"FAKE_RELAY_RECORD": str(record), "PATH": "/usr/bin:/bin"}


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_one_gateway_per_upstream_is_started_reused_and_stopped(tmp_path, fake):
    binary, record, environment = fake
    relay = NemoRelay(tmp_path / "relay", environment=environment)
    try:
        first = relay.route("https://inference.example/v1/", binary=str(binary))
        assert first is not None and first.startswith("http://127.0.0.1:") and first.endswith("/v1")
        assert relay.route("https://inference.example/v1/", binary=str(binary)) == first
        other = relay.route("http://127.0.0.1:8000/v1", binary=str(binary))
        assert other not in (None, first)
        started = records(record)
        assert len(started) == 2
        args = started[0]["args"]
        assert args[args.index("--openai-base-url") + 1] == "https://inference.example/v1/"
        assert args[-2:] == ["gateway", "start"]
        assert first == f"http://{args[args.index('--bind') + 1]}/v1"
        plugins = Path(started[0]["plugins"])
        assert plugins == tmp_path / "relay" / "plugins.toml"
        assert plugins.stat().st_mode & 0o777 == 0o600
        assert (tmp_path / "relay").stat().st_mode & 0o777 == 0o700
        assert "opentelemetry" not in plugins.read_text()
        processes = [process for process, _ in relay._gateways.values()]
    finally:
        relay.close()
    assert all(process.poll() is not None for process in processes)
    assert relay.route("https://inference.example/v1/", binary=str(binary)) is None  # closed


def test_the_endpoint_is_used_directly_when_relay_cannot_serve_it(tmp_path, fake, caplog):
    binary, record, environment = fake
    caplog.set_level(logging.WARNING)
    relay = NemoRelay(tmp_path / "relay", environment=environment, start_timeout=5)
    assert relay.route("https://inference.example/v1", binary=str(tmp_path / "missing")) is None
    assert "did not start" in caplog.text
    assert relay.route("http://gpu-host.example:8000/v1", binary=str(binary)) is None
    assert "https or loopback" in caplog.text
    assert records(record) == []
    failing = NemoRelay(tmp_path / "failing", environment={**environment, "FAKE_RELAY_EXIT": "1"})
    assert failing.route("https://inference.example/v1", binary=str(binary)) is None
    assert "exited with status 3" in caplog.text
    relay.close()
    failing.close()


def test_spans_are_exported_only_with_a_credential_that_never_reaches_a_file(tmp_path, fake, caplog):
    binary, _, environment = fake
    caplog.set_level(logging.WARNING)
    otlp = "https://traces.example/v1/traces"

    def unexpected(*_):
        pytest.fail("no credential to check")

    without = NemoRelay(tmp_path / "without", environment=environment, checker=unexpected)
    try:
        routed = without.route("https://inference.example/v1", binary=str(binary), otlp_endpoint=otlp)
        assert routed is not None
    finally:
        without.close()
    assert "opentelemetry" not in (tmp_path / "without" / "plugins.toml").read_text()
    assert f"{AUTHORIZATION_ENV} is not set" in caplog.text

    checked = []

    def rejected(endpoint, authorization):
        checked.append((endpoint, authorization))
        return "rejected"

    secret = "Basic c2VjcmV0LWtleQ=="
    keyed = NemoRelay(
        tmp_path / "keyed", environment={**environment, AUTHORIZATION_ENV: secret}, checker=rejected
    )
    try:
        assert keyed.route(
            "https://inference.example/v1", binary=str(binary), otlp_endpoint=otlp, service_name="khai-test"
        ) is not None
    finally:
        keyed.close()
    assert checked == [(otlp, secret)]
    assert "refused" in caplog.text
    text = (tmp_path / "keyed" / "plugins.toml").read_text()
    assert 'type = "openinference"' in text and f'endpoint = "{otlp}"' in text
    assert 'service_name = "khai-test"' in text and f'authorization = "{AUTHORIZATION_ENV}"' in text
    for path in (tmp_path / "keyed").rglob("*"):
        if path.is_file():
            assert "c2VjcmV0" not in path.read_text(errors="replace")
    assert "c2VjcmV0" not in caplog.text


def test_a_whole_headers_line_is_named_without_its_value(tmp_path, fake, caplog):
    """AURA shows its credential as `Authorization=Basic …,x-langfuse-ingestion-version=4`. Copied
    whole into AURA_OTLP_AUTHORIZATION, the backend refuses it and Relay only logs an export failure,
    so the gateway says at startup what is wrong with the value, without the value."""
    assert credential_shape_problem("Basic c2VjcmV0") is None
    assert credential_shape_problem("Bearer token-1") is None
    assert "comma" in credential_shape_problem("Basic c2VjcmV0,x-langfuse-ingestion-version=4")
    assert "Authorization=" in credential_shape_problem("Authorization=Basic c2VjcmV0")
    binary, _, environment = fake
    caplog.set_level(logging.WARNING)
    for value in ("Basic c2VjcmV0,x-langfuse-ingestion-version=4", "Authorization=Basic c2VjcmV0"):
        caplog.clear()
        relay = NemoRelay(
            tmp_path / str(len(value)), environment={**environment, AUTHORIZATION_ENV: value},
            checker=lambda *_: "accepted",
        )
        try:
            relay.route("https://inference.example/v1", binary=str(binary), otlp_endpoint="https://traces.example/v1")
        finally:
            relay.close()
        assert f"{AUTHORIZATION_ENV} is not a header value" in caplog.text
        assert "c2VjcmV0" not in caplog.text
    caplog.clear()
    good = {**environment, AUTHORIZATION_ENV: "Basic c2VjcmV0"}
    relay = NemoRelay(tmp_path / "good", environment=good, checker=lambda *_: "accepted")
    try:
        relay.route("https://inference.example/v1", binary=str(binary), otlp_endpoint="https://traces.example/v1")
    finally:
        relay.close()
    assert "not a header value" not in caplog.text


def test_plugin_configuration_is_valid_toml():
    tomllib = pytest.importorskip("tomllib")
    plain = tomllib.loads(plugin_configuration(Path("/tmp/logs"), None, "khai"))
    config = plain["components"][0]["config"]
    assert config["enable_full_payloads"] is True and "opentelemetry" not in config
    sink = {"type": "file", "output_directory": "/tmp/logs", "filename": "events.jsonl"}
    assert config["atof"]["sinks"][0] == sink
    text = plugin_configuration(Path("/tmp/logs"), "https://traces.example/v1/traces", "khai")
    endpoint = tomllib.loads(text)["components"][0]["config"]["opentelemetry"]["endpoints"][0]
    assert endpoint["type"] == "openinference"
    assert endpoint["header_env"] == {"authorization": AUTHORIZATION_ENV}


def test_credential_check_tells_a_refused_key_from_other_answers():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(401 if self.headers.get("Authorization") == "Basic bad" else 400)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/traces"
    try:
        assert check_credential(url, "Basic bad") == "rejected"
        assert check_credential(url, "Basic good") == "accepted"
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["Basic bad", "Basic good"]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = probe.getsockname()[1]
    assert check_credential(f"http://127.0.0.1:{closed}/v1/traces", "Basic good", timeout=2) == "unreachable"


def test_gateways_stop_together_and_a_stuck_one_is_killed(monkeypatch):
    """Every Relay gets SIGTERM at once (each flushes its exports), and one wait bounds them all."""
    monkeypatch.setattr(relay, "STOP_TIMEOUT_SECONDS", 1.0)
    stuck = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(flush=True); time.sleep(60)"
    )
    processes = [
        subprocess.Popen([sys.executable, "-c", stuck], stdout=subprocess.PIPE) for _ in range(3)
    ]
    for process in processes:
        process.stdout.readline()  # the handler is set
    gentle = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    started = time.monotonic()
    relay._stop(*processes, gentle)
    assert time.monotonic() - started < 3  # one shared wait, not one per process
    assert gentle.returncode == -15  # stopped by SIGTERM
    assert all(process.returncode == -9 for process in processes)  # killed after the wait
    for process in processes:
        process.stdout.close()


def test_in_process_plugin_configuration_uses_the_given_environment_and_follows_its_settings(tmp_path):
    """plugin_config (KHAI_NEMO_RELAY_MODE=sdk) checks the credential from the environment NemoRelay was
    given, not the process's, and rewrites the file when the export settings change."""
    checked = []

    def checker(endpoint, authorization):
        checked.append((endpoint, authorization))
        return "accepted"

    nemo = NemoRelay(tmp_path / "relay", environment={AUTHORIZATION_ENV: "Basic test"}, checker=checker)
    first = nemo.plugin_config("https://traces.example/v1/traces", "khai")
    assert first is not None and "traces.example" in first.read_text()
    assert checked == [("https://traces.example/v1/traces", "Basic test")]
    assert nemo.plugin_config("https://traces.example/v1/traces", "khai") == first and len(checked) == 1
    local = nemo.plugin_config(None, "khai")
    assert local is not None and "traces.example" not in local.read_text()
