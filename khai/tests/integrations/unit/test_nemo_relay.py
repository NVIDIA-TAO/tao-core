# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NeMo Relay plugin configuration KHAI writes, and its checks of the export credential."""

import http.server
import logging
import socket
import threading
from pathlib import Path

import pytest

from khai.integrations.llm.relay import (
    AUTHORIZATION_ENV,
    check_credential,
    credential_shape_problem,
    plugin_configuration,
    write_plugin_configuration,
)

OTLP = "https://traces.example/v1/traces"


def test_the_configuration_is_owner_only_and_records_locally_without_an_endpoint(tmp_path):
    directory = tmp_path / "relay"
    path = write_plugin_configuration(directory, None, "khai", environment={})
    assert path == directory / "plugins.toml"
    assert path.stat().st_mode & 0o777 == 0o600
    assert directory.stat().st_mode & 0o777 == 0o700
    assert (directory / "logs").stat().st_mode & 0o777 == 0o700
    assert "opentelemetry" not in path.read_text()


def test_an_unwritable_folder_only_turns_tracing_off(tmp_path, caplog):
    (tmp_path / "file").write_text("")
    assert write_plugin_configuration(tmp_path / "file" / "relay", None, "khai", environment={}) is None
    assert "KHAI runs without tracing" in caplog.text


def test_spans_are_exported_only_with_a_credential_that_never_reaches_a_file(tmp_path, caplog):
    caplog.set_level(logging.WARNING)

    def unexpected(*_):
        pytest.fail("no credential to check")

    without = write_plugin_configuration(
        tmp_path / "without", OTLP, "khai", environment={}, checker=unexpected
    )
    assert without is not None and "opentelemetry" not in without.read_text()
    assert f"{AUTHORIZATION_ENV} is not set" in caplog.text

    checked = []

    def rejected(endpoint, authorization):
        checked.append((endpoint, authorization))
        return "rejected"

    secret = "Basic c2VjcmV0LWtleQ=="
    keyed = write_plugin_configuration(
        tmp_path / "keyed", OTLP, "khai-test", environment={AUTHORIZATION_ENV: secret}, checker=rejected
    )
    assert checked == [(OTLP, secret)]
    assert "refused" in caplog.text
    text = keyed.read_text()
    assert 'type = "openinference"' in text and f'endpoint = "{OTLP}"' in text
    assert 'service_name = "khai-test"' in text and f'authorization = "{AUTHORIZATION_ENV}"' in text
    assert "c2VjcmV0" not in text and "c2VjcmV0" not in caplog.text


def test_a_whole_headers_line_is_named_without_its_value(tmp_path, caplog):
    """AURA shows its credential as `Authorization=Basic …,x-langfuse-ingestion-version=4`. Copied
    whole into AURA_OTLP_AUTHORIZATION, the backend refuses it and Relay only logs an export failure,
    so the gateway says at startup what is wrong with the value, without the value."""
    assert credential_shape_problem("Basic c2VjcmV0") is None
    assert credential_shape_problem("Bearer token-1") is None
    assert "comma" in credential_shape_problem("Basic c2VjcmV0,x-langfuse-ingestion-version=4")
    assert "Authorization=" in credential_shape_problem("Authorization=Basic c2VjcmV0")
    caplog.set_level(logging.WARNING)

    def write(value):
        caplog.clear()
        write_plugin_configuration(
            tmp_path, OTLP, "khai", environment={AUTHORIZATION_ENV: value}, checker=lambda *_: "accepted"
        )

    for value in ("Basic c2VjcmV0,x-langfuse-ingestion-version=4", "Authorization=Basic c2VjcmV0"):
        write(value)
        assert f"{AUTHORIZATION_ENV} is not a header value" in caplog.text
        assert "c2VjcmV0" not in caplog.text
    write("Basic c2VjcmV0")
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


def test_an_endpoint_that_does_not_speak_http_is_only_warned_about(tmp_path, caplog):
    with socket.create_server(("127.0.0.1", 0)) as server:
        def answer():
            connection, _ = server.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(b"-ERR unknown command\r\n")

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.getsockname()[1]}/v1/traces"
        path = write_plugin_configuration(
            tmp_path, endpoint, "khai", environment={"AURA_OTLP_AUTHORIZATION": "Basic good"}
        )
        thread.join(5)
    assert path is not None and path.exists()
    assert f"{endpoint} did not answer" in caplog.text
