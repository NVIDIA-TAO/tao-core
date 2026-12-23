# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded token-limit discovery from the configured endpoint's model catalog, and the check of a
VLM model at that endpoint.

OpenAI compatibility does not guarantee capability metadata. Only documented
vLLM/NIM and OpenRouter fields are read; absent limits remain unknown. Discovery
never sends a completion, changes models, downloads metadata elsewhere, or
interprets a context window as an independent output limit.

``check_responses_model`` checks a VLM model the CV planner is asked to use: the catalog lists it,
and it answers one small request shaped like the Astra gap analysis' own (a text and an image
through the Responses API). It is the only call here that sends a completion.

A config without a credential reference (``api_key_env_var`` None) is for an endpoint that needs no
key: its requests carry no ``Authorization`` header.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError

if TYPE_CHECKING:
    import httpx  # optional: openai

# The check's request: what the Astra gap analysis sends its VLM, cut to its shape (one user message
# with a text and an image, through the Responses API), with a 32x32 gray PNG and the API's smallest
# output cap. Its answer is not read: an answer at all shows the endpoint, the model and the key work.
# The image names its ``detail`` ("auto", the API's default), which the API reference requires and
# some OpenAI-compatible servers enforce: a vLLM build refuses an image without it (HTTP 400).
PROBE_IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR42u3NQQEAAAQEMCS/"
    "6Erw2wqsk9SnqWcCgUAgEAgEAoHgygK+PQHAs0oJIwAAAABJRU5ErkJggg=="
)
PROBE_OUTPUT_TOKENS = 16
_CLOSE_MATCHES = 3


@dataclass(frozen=True, kw_only=True)
class ModelDiscoveryConfig:
    """Use the same model, endpoint and credential reference as generation. ``api_key_env_var`` None:
    the endpoint needs no key, and no ``Authorization`` header is sent."""

    model_name: str
    base_url: str
    api_key_env_var: str | None
    timeout_seconds: float
    max_response_bytes: int
    allow_http: bool = False

    def __post_init__(self) -> None:
        for name in ("model_name", "base_url"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValidationError("invalid_discovery_config", f"{name} must be non-empty text")
        if self.api_key_env_var is not None and (
            type(self.api_key_env_var) is not str
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env_var) is None
        ):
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
    config: ModelDiscoveryConfig, client: httpx.AsyncClient | None = None, *, credential: str | None = None
) -> DiscoveredModelLimits:
    """Read GET base_url/models once and match the exact configured model ID.

    A missing catalog (404/405/501) or fields returns unknown limits. Authentication,
    transport and malformed metadata fail explicitly. Caller-owned clients remain
    open; redirects are refused even when enabled on a supplied client. No global
    cache is used because deployments and routing limits can change.
    """
    if not isinstance(config, ModelDiscoveryConfig):
        raise ValidationError("invalid_discovery_config", "Expected ModelDiscoveryConfig")
    credential = _credential(config) if credential is None else credential or None
    httpx = _httpx()
    failure = None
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


async def check_responses_model(
    config: ModelDiscoveryConfig, client: httpx.AsyncClient | None = None
) -> None:
    """Check that the endpoint serves ``config.model_name`` the request the Astra gap analysis sends
    its VLM, with the configured key (none without a credential reference): ``GET base_url/models``
    lists the model (an endpoint without a catalog, 404/405/501, skips this), then one
    ``POST base_url/responses`` with a text and an image (``PROBE_IMAGE``, at most
    ``PROBE_OUTPUT_TOKENS`` output tokens) is answered as the Responses API answers.

    Each failure names the endpoint and the model, never the key or the endpoint's own words:
    ``credential_unavailable`` (the key's variable is unset), ``vlm_credential_refused`` (401/403),
    ``vlm_model_not_found`` (not in the catalog; ``details.close_matches``: up to three listed
    models like it), ``vlm_responses_unavailable`` (``/responses`` answers 404 or not as the Responses
    API, or either path redirects: redirects are not followed), ``vlm_request_refused`` (another 4xx:
    the model refuses the request, or its answer reports an error) and the retryable
    ``vlm_check_unavailable`` (a timeout, a transport failure, 408, 429 or 5xx). The whole check is
    bounded by ``config.timeout_seconds``; a caller-owned client remains open.
    """
    if not isinstance(config, ModelDiscoveryConfig):
        raise ValidationError("invalid_discovery_config", "Expected ModelDiscoveryConfig")
    credential = _credential(config)
    httpx = _httpx()
    where = config.base_url.rstrip("/")
    failure = None
    try:
        if client is not None:
            return await asyncio.wait_for(_check(client, config, credential), config.timeout_seconds)
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as owned:
            return await asyncio.wait_for(_check(owned, config, credential), config.timeout_seconds)
    except (httpx.TimeoutException, asyncio.TimeoutError):
        failure = ProviderError(
            "vlm_check_unavailable",
            f"{where} did not answer the check of model {config.model_name!r} within"
            f" {config.timeout_seconds:g} seconds; try again",
            retryable=True,
        )
    except httpx.InvalidURL:
        failure = ProviderError(
            "invalid_discovery_endpoint", "Configured model endpoint cannot be used for the check"
        )
    except httpx.HTTPError:
        failure = ProviderError(
            "vlm_check_unavailable",
            f"{where} could not be reached to check model {config.model_name!r}; try again",
            retryable=True,
        )
    # Transport exceptions may contain credentials, endpoint paths or response text.
    raise failure


async def _check(client: httpx.AsyncClient, config: ModelDiscoveryConfig, credential: str | None) -> None:
    """The model in the catalog, then its answer to the probe request (``check_responses_model``)."""
    where, model = config.base_url.rstrip("/"), config.model_name
    listed, failure = None, None
    try:
        content = await _catalog(client, config, credential)
        listed = None if content is None else [record.get("id") for record in _records(content)]
    except ProviderError as error:
        status = error.detail.get("status_code")
        unreadable = f"{where}/models did not return a model list that can be read"
        failure = (
            _check_failure(config, status, "/models")
            if type(status) is int
            else ProviderError("vlm_check_unavailable", unreadable)
        )
    if failure is not None:  # raised outside the handler, without the catalog's own error
        raise failure
    if listed is not None and model not in listed:
        close = _close_matches(model, [name for name in listed if type(name) is str])
        raise CapabilityError(
            "vlm_model_not_found",
            f"{where} serves no model {model!r}" + (f"; close matches: {', '.join(close)}" if close else ""),
            {"close_matches": close},
        )
    async with client.stream(
        "POST",
        where + "/responses",
        json=_probe(model),
        headers=_headers(credential),
        timeout=config.timeout_seconds,
        follow_redirects=False,
    ) as response:
        if not 200 <= response.status_code < 300:
            raise _check_failure(config, response.status_code, "/responses")
        content = await _bounded(response, config.max_response_bytes, "/responses")
    try:
        document = json.loads(content, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError):
        document = None
    if type(document) is not dict or not (document.get("object") == "response" or "output" in document):
        raise CapabilityError(
            "vlm_responses_unavailable",
            f"{where}/responses did not answer model {model!r} as the Responses API does",
        )
    if document.get("status") == "failed" or document.get("error"):
        raise CapabilityError(
            "vlm_request_refused",
            f"Model {model!r} answered the request the gap analysis sends it (a text and an image through"
            f" {where}/responses) with an error",
        )


def _probe(model: str) -> dict[str, Any]:
    """The check's request body: the shape of the Astra gap analysis' request to its VLM."""
    content = [
        {"type": "input_text", "text": "Is this image gray? Answer yes or no."},
        {"type": "input_image", "image_url": PROBE_IMAGE, "detail": "auto"},
    ]
    message = {"role": "user", "content": content}
    return {"model": model, "max_output_tokens": PROBE_OUTPUT_TOKENS, "input": [message]}


def _check_failure(config: ModelDiscoveryConfig, status: int, path: str) -> KhaiError:
    """The check's failure for an HTTP ``status`` from ``path`` (``/models`` or ``/responses``)."""
    where, model, details = config.base_url.rstrip("/"), config.model_name, {"status_code": status}
    if status in (401, 403):
        sent = (
            f"the gateway's key ({config.api_key_env_var})"
            if config.api_key_env_var is not None
            else "a request without a key (the endpoint's key is empty)"
        )
        return ProviderError("vlm_credential_refused", f"{where} refused {sent}: HTTP {status}", details)
    if status in (408, 429) or status >= 500:
        return ProviderError(
            "vlm_check_unavailable",
            f"{where}{path} could not check model {model!r} now (HTTP {status}); try again",
            details,
            retryable=True,
        )
    if 300 <= status < 400:
        return CapabilityError(
            "vlm_responses_unavailable",
            f"{where}{path} answered with a redirect (HTTP {status}), which the check does not follow:"
            " set the endpoint's own base URL",
            details,
        )
    if path == "/models":
        return ProviderError(
            "vlm_check_unavailable", f"{where}/models did not return its model list: HTTP {status}", details
        )
    if status == 404:
        return CapabilityError(
            "vlm_responses_unavailable",
            f"{where}/responses did not answer model {model!r} (HTTP 404): the endpoint has no Responses"
            " API for it",
            details,
        )
    return CapabilityError(
        "vlm_request_refused",
        f"Model {model!r} refused the request the gap analysis sends it (a text and an image through"
        f" {where}/responses): HTTP {status}",
        details,
    )


def _close_matches(model: str, names: list[str]) -> list[str]:
    """Up to ``_CLOSE_MATCHES`` of ``names`` like ``model``: those it names without their provider
    prefix first (``gemini-3.5-flash`` for ``gcp/google/gemini-3.5-flash``), then the most similar."""
    tail = "/" + model.lower()
    prefixed = [name for name in names if name.lower().endswith(tail)]
    similar = difflib.get_close_matches(model, names, n=_CLOSE_MATCHES, cutoff=0.6)
    return list(dict.fromkeys(prefixed + similar))[:_CLOSE_MATCHES]


def _credential(config: ModelDiscoveryConfig) -> str | None:
    """The key in ``config.api_key_env_var`` (None without a credential reference: no key is sent);
    ``credential_unavailable`` when it is unset or not a header value."""
    if config.api_key_env_var is None:
        return None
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
    return credential


def _headers(credential: str | None) -> dict[str, str]:
    """A request's headers: JSON, with the key as a bearer token when there is one."""
    headers = {"Accept": "application/json"}
    if credential is not None:
        headers["Authorization"] = "Bearer " + credential
    return headers


def _httpx() -> Any:
    """The optional HTTP dependency; ``provider_dependency_unavailable`` without it."""
    failure = None
    try:
        import httpx  # optional: openai
    except ImportError:
        failure = ProviderError(
            "provider_dependency_unavailable", "Install khai[openai] for model discovery"
        )
    if failure is not None:
        raise failure
    return httpx


async def _fetch(
    client: httpx.AsyncClient, config: ModelDiscoveryConfig, credential: str | None
) -> DiscoveredModelLimits:
    content = await _catalog(client, config, credential)
    return DiscoveredModelLimits() if content is None else _decode(content, config.model_name)


async def _catalog(
    client: httpx.AsyncClient, config: ModelDiscoveryConfig, credential: str | None
) -> bytearray | None:
    """``GET base_url/models``'s body; None when the endpoint has no catalog (404/405/501)."""
    async with client.stream(
        "GET",
        config.base_url.rstrip("/") + "/models",
        headers=_headers(credential),
        timeout=config.timeout_seconds,
        follow_redirects=False,
    ) as response:
        if response.status_code in (404, 405, 501):
            return None
        if not 200 <= response.status_code < 300:
            raise ProviderError(
                "model_discovery_http_error",
                "Model endpoint did not return its catalog",
                {"status_code": response.status_code},
                retryable=response.status_code in (408, 429) or response.status_code >= 500,
            )
        return await _bounded(response, config.max_response_bytes, "/models")


async def _bounded(response: httpx.Response, limit: int, path: str) -> bytearray:
    """The body of ``response``, refused once it exceeds ``limit`` bytes (decompressed)."""
    content = bytearray()
    async for chunk in response.aiter_bytes(64 * 1024):
        if len(content) + len(chunk) > limit:
            if path == "/models":
                raise ProviderError(
                    "model_discovery_response_too_large", "Model catalog exceeds the response limit"
                )
            raise ProviderError("vlm_check_unavailable", f"The {path} answer exceeds the response limit")
        content.extend(chunk)
    return content


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("Non-finite value")


def _records(content: bytearray) -> list[dict[str, object]]:
    """The catalog's model records; ``invalid_model_metadata`` unless it is a JSON list of objects."""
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
    return records


def _decode(content: bytearray, model_name: str) -> DiscoveredModelLimits:
    records = _records(content)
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
