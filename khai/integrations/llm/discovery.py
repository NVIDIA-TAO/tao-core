# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded token-limit discovery from the configured endpoint's model catalog.

OpenAI compatibility does not guarantee capability metadata. Only documented
vLLM/NIM and OpenRouter fields are read; absent limits remain unknown. Discovery
never sends a completion, changes models, downloads metadata elsewhere, or
interprets a context window as an independent output limit.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from khai.core.errors import CapabilityError, ProviderError, ValidationError

if TYPE_CHECKING:
    import httpx


@dataclass(frozen=True, kw_only=True)
class ModelDiscoveryConfig:
    """Use the same model, endpoint and credential reference as generation."""

    model_name: str
    base_url: str
    api_key_env_var: str
    timeout_seconds: float
    max_response_bytes: int
    allow_http: bool = False

    def __post_init__(self) -> None:
        for name in ("model_name", "base_url", "api_key_env_var"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValidationError("invalid_discovery_config", f"{name} must be non-empty text")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env_var) is None:
            raise ValidationError(
                "invalid_discovery_config", "Credential reference must name an environment variable"
            )
        if type(self.allow_http) is not bool:
            raise ValidationError("invalid_discovery_config", "HTTP opt-in must be a boolean")
        if any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in self.base_url
        ):
            raise ValidationError(
                "invalid_discovery_config", "Endpoint must not contain whitespace or controls"
            )
        try:
            parsed = urlsplit(self.base_url)
            valid = (
                parsed.scheme in ("http", "https")
                and parsed.hostname
                and parsed.port != 0
                and parsed.username is None
                and parsed.password is None
                and not parsed.query
                and not parsed.fragment
                and "?" not in self.base_url
                and "#" not in self.base_url
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValidationError("invalid_discovery_config", "Endpoint must be an absolute HTTP(S) URL")
        if parsed.scheme == "http" and not self.allow_http:
            raise ValidationError("insecure_provider_endpoint", "Plain HTTP requires explicit opt-in")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValidationError("invalid_discovery_config", "Timeout must be finite and positive")
        if type(self.max_response_bytes) is not int or self.max_response_bytes <= 0:
            raise ValidationError(
                "invalid_discovery_config", "Response limit must be a positive integer"
            )


@dataclass(frozen=True, kw_only=True)
class DiscoveredModelLimits:
    """Reported ceilings, not a promise about every provider route or deployment."""

    max_context_tokens: int | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_context_tokens", "max_output_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValidationError(
                    "invalid_model_metadata", "Reported token limits must be positive integers"
                )


async def discover_model_limits(
    config: ModelDiscoveryConfig, client: httpx.AsyncClient | None = None
) -> DiscoveredModelLimits:
    """Read GET base_url/models once and match the exact configured model ID.

    A missing catalog (404/405/501) or fields returns unknown limits. Authentication,
    transport and malformed metadata fail explicitly. Caller-owned clients remain
    open; redirects are refused even when enabled on a supplied client. No global
    cache is used because deployments and routing limits can change.
    """
    if not isinstance(config, ModelDiscoveryConfig):
        raise ValidationError("invalid_discovery_config", "Expected ModelDiscoveryConfig")
    credential = os.environ.get(config.api_key_env_var)
    if (
        not credential
        or not credential.isascii()
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in credential
        )
    ):
        raise ProviderError("credential_unavailable", "Configured provider credential is unavailable")
    failure = None
    try:
        import httpx
    except ImportError:
        failure = ProviderError(
            "provider_dependency_unavailable", "Install khai[openai] for model discovery"
        )
    if failure is not None:
        raise failure
    try:
        if client is not None:
            return await asyncio.wait_for(_fetch(client, config, credential), config.timeout_seconds)
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as owned:
            return await asyncio.wait_for(_fetch(owned, config, credential), config.timeout_seconds)
    except (httpx.TimeoutException, asyncio.TimeoutError):
        failure = ProviderError(
            "model_discovery_timeout", "Model limit discovery timed out", retryable=True
        )
    except httpx.InvalidURL:
        failure = ProviderError(
            "invalid_discovery_endpoint", "Configured model endpoint cannot be used for discovery"
        )
    except httpx.HTTPError:
        failure = ProviderError(
            "model_discovery_transport_error", "Model limit discovery failed", retryable=True
        )
    # Transport exceptions may contain credentials, endpoint paths or response text.
    raise failure


async def _fetch(
    client: httpx.AsyncClient, config: ModelDiscoveryConfig, credential: str
) -> DiscoveredModelLimits:
    async with client.stream(
        "GET",
        config.base_url.rstrip("/") + "/models",
        headers={"Authorization": "Bearer " + credential, "Accept": "application/json"},
        timeout=config.timeout_seconds,
        follow_redirects=False,
    ) as response:
        if response.status_code in (404, 405, 501):
            return DiscoveredModelLimits()
        if not 200 <= response.status_code < 300:
            raise ProviderError(
                "model_discovery_http_error",
                "Model endpoint did not return its catalog",
                {"status_code": response.status_code},
                retryable=response.status_code in (408, 429) or response.status_code >= 500,
            )
        content = bytearray()
        async for chunk in response.aiter_bytes(64 * 1024):
            if len(content) + len(chunk) > config.max_response_bytes:
                raise ProviderError(
                    "model_discovery_response_too_large", "Model catalog exceeds the response limit"
                )
            content.extend(chunk)
    return _decode(content, config.model_name)


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("Non-finite value")


def _decode(content: bytearray, model_name: str) -> DiscoveredModelLimits:
    failed = False
    try:
        document = json.loads(content, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError):
        failed = True
    if failed or type(document) is not dict or type(document.get("data")) is not list:
        raise ProviderError("invalid_model_metadata", "Model catalog is not a valid JSON model list")
    records = document["data"]
    if any(type(record) is not dict for record in records):
        raise ProviderError("invalid_model_metadata", "Model catalog contains invalid entries")
    matches = [record for record in records if record.get("id") == model_name]
    if not matches:
        raise CapabilityError(
            "model_discovery_model_not_found",
            "Configured model is absent from the catalog; configure its token limits explicitly",
        )
    if len(matches) != 1:
        raise ProviderError("invalid_model_metadata", "Model catalog contains duplicate matching IDs")
    record = matches[0]
    top = record.get("top_provider")
    if top is None:
        top = {}
    if type(top) is not dict:
        raise ProviderError("invalid_model_metadata", "Model provider metadata must be an object")
    # OpenRouter reports aggregate and top-provider context. The smaller reported
    # bound avoids exceeding either. max_model_len is vLLM/NIM's deployment limit.
    contexts = [
        _limit(record, "max_model_len"),
        _limit(record, "context_length"),
        _limit(top, "context_length"),
    ]
    known_contexts = [value for value in contexts if value is not None]
    return DiscoveredModelLimits(
        max_context_tokens=min(known_contexts) if known_contexts else None,
        max_output_tokens=_limit(top, "max_completion_tokens"),
    )


def _limit(record: dict[str, object], key: str) -> int | None:
    value = record.get(key)
    if value is not None and (type(value) is not int or value <= 0):
        raise ProviderError("invalid_model_metadata", "Reported token limits must be positive integers")
    return value
