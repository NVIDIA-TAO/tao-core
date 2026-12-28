# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run NeMo Relay in front of a model endpoint for the gateway (``KHAI_NEMO_RELAY=true``).

A Relay gateway forwards to the one OpenAI-compatible upstream it was started with, so the gateway
starts one per endpoint: ``nemo-relay --bind 127.0.0.1:<free port> --openai-base-url <endpoint>
gateway start``, with a plugin configuration written here (``NEMO_RELAY_PLUGIN_CONFIG_PATH``). Relay
records each call to ``<directory>/logs/events.jsonl`` and, with an OTLP endpoint, exports
OpenInference spans; the Authorization value for that export stays in the environment
(``AURA_OTLP_AUTHORIZATION``), never in a file KHAI writes.

Relay is optional: when it is not installed, does not start, or cannot forward to the endpoint, the
caller uses the endpoint directly and a warning says why. The processes stop with ``close``.
"""

import json
import logging
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

_LOGGER = logging.getLogger(__name__)

AUTHORIZATION_ENV = "AURA_OTLP_AUTHORIZATION"
START_TIMEOUT_SECONDS = 15.0
# Relay sends a session's root span (its name, session id and service) only when it stops, so give
# its last OTLP export time to finish before the process is killed.
STOP_TIMEOUT_SECONDS = 15.0
CHECK_TIMEOUT_SECONDS = 5.0
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def plugin_configuration(log_directory: Path, otlp_endpoint: str | None, service_name: str) -> str:
    """Relay's plugin configuration: the ATOF event file with full payloads, plus an OpenInference
    OTLP export when ``otlp_endpoint`` is given. It names the credential's variable, not its value."""
    lines = [
        "version = 1",
        "",
        "[[components]]",
        'kind = "observability"',
        "enabled = true",
        "",
        "[components.config]",
        "version = 4",
        "enable_full_payloads = true",
        "",
        "[components.config.atof]",
        "enabled = true",
        "",
        "[[components.config.atof.sinks]]",
        'type = "file"',
        f"output_directory = {json.dumps(str(log_directory))}",
        'filename = "events.jsonl"',
    ]
    if otlp_endpoint is not None:
        lines += [
            "",
            "[components.config.opentelemetry]",
            "enabled = true",
            "",
            "[[components.config.opentelemetry.endpoints]]",
            'type = "openinference"',
            f"endpoint = {json.dumps(otlp_endpoint)}",
            'transport = "http_binary"',
            f"service_name = {json.dumps(service_name)}",
            "",
            "[components.config.opentelemetry.endpoints.headers]",
            'x-langfuse-ingestion-version = "4"',
            "",
            "[components.config.opentelemetry.endpoints.header_env]",
            f'authorization = "{AUTHORIZATION_ENV}"',
        ]
    return "\n".join(lines) + "\n"


def credential_shape_problem(authorization: str) -> str | None:
    """Why ``authorization`` cannot be an ``Authorization`` header value, or None. AURA shows its
    credential as a whole OTLP headers line (``Authorization=Basic …,x-langfuse-ingestion-version=4``);
    copied whole, the backend refuses it and Relay drops every span without saying why. The value is
    never part of the answer."""
    if authorization.lower().startswith("authorization="):
        return "it starts with 'Authorization=', which is the header's name"
    if "," in authorization:
        return "it holds a comma, so more than one header (the part after it is another header)"
    return None


def check_credential(endpoint: str, authorization: str, timeout: float = CHECK_TIMEOUT_SECONDS) -> str:
    """Post an empty span batch: ``"rejected"`` on 401 or 403, ``"accepted"`` on any other answer,
    ``"unreachable"`` when none came. Relay drops every span without an error when the endpoint
    refuses its credential, so this is the only place that can say so."""
    request = urllib.request.Request(
        endpoint,
        data=b'{"resourceSpans":[]}',
        method="POST",
        headers={
            "Authorization": authorization,
            "Content-Type": "application/json",
            "x-langfuse-ingestion-version": "4",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            return "accepted"
    except urllib.error.HTTPError as error:
        return "rejected" if error.code in (401, 403) else "accepted"
    except (OSError, ValueError):
        return "unreachable"


class NemoRelay:
    """The Relay gateways this process started, one per upstream endpoint; safe to share across threads."""

    def __init__(
        self,
        directory: Path,
        *,
        environment: Mapping[str, str] | None = None,
        start_timeout: float = START_TIMEOUT_SECONDS,
        checker=check_credential,
    ) -> None:
        self._directory = Path(directory)
        self._environment = environment
        self._start_timeout = start_timeout
        self._checker = checker
        self._lock = threading.Lock()
        self._gateways: dict[str, tuple[subprocess.Popen, str]] = {}
        self._plugins: Path | None = None
        self._plugin_settings: tuple[str | None, str] | None = None
        self._closed = False

    def route(
        self, upstream: str, *, binary: str, otlp_endpoint: str | None = None, service_name: str = "khai"
    ) -> str | None:
        """The base URL that reaches ``upstream`` through Relay, starting a gateway for it with the
        ``binary`` CLI if needed; None when Relay cannot serve it (logged), so the caller calls
        ``upstream`` directly. The first call's export settings (``otlp_endpoint``, ``service_name``)
        hold for the gateways started later."""
        with self._lock:
            if self._closed:
                return None
            running = self._gateways.get(upstream)
            if running is not None and running[0].poll() is None:
                return running[1]
            url = urlsplit(upstream)
            if url.scheme == "http" and url.hostname not in LOOPBACK_HOSTS:
                _LOGGER.warning(
                    "NeMo Relay forwards to https or loopback endpoints only; calling %s directly", upstream
                )
                return None
            environment = dict(os.environ if self._environment is None else self._environment)
            try:
                plugins = self._plugin_file(environment, otlp_endpoint, service_name)
                process, base_url = self._start(binary, upstream, plugins, environment)
            except (OSError, RuntimeError) as error:
                _LOGGER.warning("NeMo Relay did not start (%s); calling %s directly", error, upstream)
                return None
            self._gateways[upstream] = (process, base_url)
            _LOGGER.info("NeMo Relay at %s forwards to %s; calls are recorded in %s", base_url, upstream,
                         self._directory / "logs" / "events.jsonl")
            return base_url

    def close(self) -> None:
        """Stop every gateway this object started: all at once, so they share one wait."""
        with self._lock:
            self._closed = True
            gateways, self._gateways = list(self._gateways.values()), {}
        _stop(*(process for process, _ in gateways))

    def plugin_config(self, otlp_endpoint: str | None, service_name: str) -> Path | None:
        """The plugin configuration for in-process tracing (``relay_sdk``), rewritten when the export
        settings change; None (logged) when it cannot be written."""
        with self._lock:
            if self._plugins is not None and (
                self._plugin_settings != (otlp_endpoint, service_name) or not self._plugins.exists()
            ):
                self._plugins = None
            try:
                environment = os.environ if self._environment is None else self._environment
                path = self._plugin_file(dict(environment), otlp_endpoint, service_name)
            except OSError as error:
                _LOGGER.warning(
                    "NeMo Relay plugin configuration not written (%s); KHAI runs without tracing", error
                )
                return None
            self._plugin_settings = (otlp_endpoint, service_name)
            return path

    def _plugin_file(self, environment: Mapping[str, str], otlp: str | None, service_name: str) -> Path:
        """Write the plugin configuration once, owner-only, and say whether spans can be exported."""
        if self._plugins is not None:
            return self._plugins
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        logs = self._directory / "logs"
        logs.mkdir(mode=0o700, exist_ok=True)
        if otlp is not None:
            authorization = environment.get(AUTHORIZATION_ENV, "").strip()
            if not authorization:
                _LOGGER.warning(
                    "NeMo Relay records calls locally only: %s is not set, so nothing is exported to %s",
                    AUTHORIZATION_ENV, otlp,
                )
                otlp = None
            else:
                problem = credential_shape_problem(authorization)
                if problem is not None:
                    _LOGGER.warning(
                        "%s is not a header value: %s. Set it to the value alone, such as 'Basic …', "
                        "the part of the backend's headers line after 'Authorization=' and before the "
                        "first comma; until then Relay drops every span it exports to %s",
                        AUTHORIZATION_ENV, problem, otlp,
                    )
                outcome = self._checker(otlp, authorization)
                if outcome == "rejected":
                    _LOGGER.warning(
                        "%s refused the %s credential: Relay will drop every span it exports there",
                        otlp, AUTHORIZATION_ENV,
                    )
                elif outcome == "unreachable":
                    _LOGGER.warning("%s did not answer; spans may not reach it", otlp)
        path = self._directory / "plugins.toml"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(plugin_configuration(logs, otlp, service_name))
        path.chmod(0o600)
        self._plugins = path
        return path

    def _start(
        self, binary: str, upstream: str, plugins: Path, environment: dict[str, str]
    ) -> tuple[subprocess.Popen, str]:
        port = _free_port()
        environment["NEMO_RELAY_PLUGIN_CONFIG_PATH"] = str(plugins)
        command = [
            binary, "--bind", f"127.0.0.1:{port}", "--openai-base-url", upstream,
            "--log-level", "error", "gateway", "start",
        ]
        log = self._directory / "relay.log"
        descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "ab") as output:
            process = subprocess.Popen(  # noqa: S603 - the configured Relay CLI, no shell
                command, stdin=subprocess.DEVNULL, stdout=output, stderr=output, env=environment
            )
        deadline = time.monotonic() + self._start_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"it exited with status {process.returncode}, see {log}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    return process, f"http://127.0.0.1:{port}/v1"
            except OSError:
                time.sleep(0.1)
        _stop(process)
        raise RuntimeError(f"it did not listen within {self._start_timeout:g} s, see {log}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _stop(*processes: subprocess.Popen) -> None:
    """Ask each process to stop (Relay then flushes its exports), and kill any still running after
    ``STOP_TIMEOUT_SECONDS``."""
    running = [process for process in processes if process.poll() is None]
    for process in running:
        process.terminate()
    deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
    for process in running:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
