# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NeMo Relay's plugin configuration for KHAI's in-process tracing (``KHAI_NEMO_RELAY=true``,
``khai.integrations.llm.relay_sdk``).

Relay records each agent run, tool call and model call to ``<directory>/logs/events.jsonl`` and, with
an OTLP endpoint, exports OpenInference spans. The Authorization value for that export stays in the
environment (``AURA_OTLP_AUTHORIZATION``), never in a file KHAI writes.
"""

import http.client
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

AUTHORIZATION_ENV = "AURA_OTLP_AUTHORIZATION"
CHECK_TIMEOUT_SECONDS = 5.0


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
    ``"unreachable"`` when none came, or one that is not HTTP. Relay drops every span without an error
    when the endpoint refuses its credential, so this is the only place that can say so."""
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
    except (OSError, ValueError, http.client.HTTPException):
        return "unreachable"


def write_plugin_configuration(
    directory: Path,
    otlp_endpoint: str | None,
    service_name: str,
    *,
    environment: Mapping[str, str] | None = None,
    checker=check_credential,
) -> Path | None:
    """Write ``<directory>/plugins.toml``, owner-only, and say (logged) whether spans can be exported;
    None (logged) when it cannot be written. Without a credential in ``environment`` (default: the
    process's), Relay records locally only."""
    environment = os.environ if environment is None else environment
    if otlp_endpoint is not None and not _can_export(otlp_endpoint, environment, checker):
        otlp_endpoint = None
    logs = directory / "logs"
    path = directory / "plugins.toml"
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        logs.mkdir(mode=0o700, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(plugin_configuration(logs, otlp_endpoint, service_name))
        path.chmod(0o600)
    except OSError as error:
        _LOGGER.warning("NeMo Relay plugin configuration not written (%s); KHAI runs without tracing", error)
        return None
    return path


def _can_export(endpoint: str, environment: Mapping[str, str], checker) -> bool:
    """False without a credential; a credential the backend may refuse is only warned about."""
    authorization = environment.get(AUTHORIZATION_ENV, "").strip()
    if not authorization:
        _LOGGER.warning(
            "NeMo Relay records calls locally only: %s is not set, so nothing is exported to %s",
            AUTHORIZATION_ENV, endpoint,
        )
        return False
    problem = credential_shape_problem(authorization)
    if problem is not None:
        _LOGGER.warning(
            "%s is not a header value: %s. Set it to the value alone, such as 'Basic …', "
            "the part of the backend's headers line after 'Authorization=' and before the "
            "first comma; until then Relay drops every span it exports to %s",
            AUTHORIZATION_ENV, problem, endpoint,
        )
    outcome = checker(endpoint, authorization)
    if outcome == "rejected":
        _LOGGER.warning(
            "%s refused the %s credential: Relay will drop every span it exports there",
            endpoint, AUTHORIZATION_ENV,
        )
    elif outcome == "unreachable":
        _LOGGER.warning("%s did not answer; spans may not reach it", endpoint)
    return True
