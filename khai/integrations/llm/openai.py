# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, non-streaming Chat Completions adapter with explicit configuration."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from khai.core.contracts.llm import (
    FinishReason,
    LLMRequest,
    LLMTurn,
    Message,
    ModelCapabilities,
    ModelRef,
    Role,
    TokenUsage,
)
from khai.core.contracts.tools import ProviderToolInput, ToolCall, ToolInputStatus
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.llm.diagnostics import PROVIDER_CODES, safe_failure_details
from khai.core.llm.retry import parse_retry_after
from khai.core.telemetry import TelemetryRecorder, observe, tracer_of
from khai.core.validation import require_non_empty

if TYPE_CHECKING:
    import httpx

_RETRYABLE_STATUS_CODES = frozenset({408, 429})
_SERVER_ERROR_STATUS = 500
_SUCCESS_STATUS_MIN = 200
_SUCCESS_STATUS_MAX = 300
_RESPONSE_CHUNK_BYTES = 64 * 1024
_ENV_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# A trace header's value: an identifier or label only (no spaces, no control characters, bounded), so a
# value can never split a header or carry text. A value that does not match is left out.
_TRACE_VALUE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_FINISH_REASONS = {
    "stop": FinishReason.END_TURN,
    "length": FinishReason.MAX_TOKENS,
    "content_filter": FinishReason.CONTENT_FILTER,
    "stop_sequence": FinishReason.STOP_SEQUENCE,
}


class OutputTokenParameter(str, Enum):
    """Explicit endpoint dialect; never retry with another parameter silently."""

    MAX_COMPLETION_TOKENS = "max_completion_tokens"
    MAX_TOKENS = "max_tokens"


@dataclass(frozen=True, kw_only=True)
class OpenAICompatibleConfig:
    """Pinned model/capabilities and an environment-variable credential reference.

    ``trace_headers``: send each request's correlation (``trace_headers``) as HTTP headers, so a tracing
    gateway in front of the endpoint, such as NeMo Relay, can group the calls by session and record which
    agent and plan made each one. Off by default: the endpoint then gets only ``Accept`` and
    ``Authorization``.
    """

    model: ModelRef
    capabilities: ModelCapabilities
    base_url: str
    api_key_env_var: str | None
    timeout_seconds: float
    max_response_bytes: int
    output_token_parameter: OutputTokenParameter
    allow_http: bool = False
    use_responses: bool = False  # DEFT supervisor
    trace_headers: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, ModelRef) or not isinstance(self.capabilities, ModelCapabilities):
            raise ValidationError("invalid_provider_config", "Expected typed model and capabilities")
        require_non_empty("base_url", self.base_url)
        if self.api_key_env_var is not None:
            require_non_empty("api_key_env_var", self.api_key_env_var)
            if _ENV_NAME_PATTERN.fullmatch(self.api_key_env_var) is None:
                raise ValidationError(
                    "invalid_provider_config", "Credential reference must be an environment name"
                )
        if type(self.allow_http) is not bool:
            raise ValidationError("invalid_provider_config", "HTTP opt-in must be a boolean")
        if type(self.trace_headers) is not bool:
            raise ValidationError("invalid_provider_config", "Trace headers opt-in must be a boolean")
        self._validate_url()
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValidationError("invalid_provider_config", "Timeout must be finite and positive")
        if type(self.max_response_bytes) is not int or self.max_response_bytes <= 0:
            raise ValidationError("invalid_provider_config", "Response limit must be a positive integer")
        if type(self.output_token_parameter) is not OutputTokenParameter:
            raise ValidationError("invalid_provider_config", "Output-token dialect must be explicit")
        if self.capabilities.supports_images:
            raise CapabilityError("unsupported_images", "This adapter does not implement image transport")

    def _validate_url(self) -> None:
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
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValidationError("invalid_provider_config", "Endpoint must be an absolute HTTP(S) URL")
        if parsed.scheme == "http" and not self.allow_http:
            raise ValidationError("insecure_provider_endpoint", "Plain HTTP requires explicit opt-in")


class OpenAICompatibleProvider:
    """Implement LLMPort without fallback, retries, persistent secrets, or hidden state.

    A supplied AsyncClient remains caller-owned. Otherwise each call owns and
    closes its client, including on cancellation. Importing this module does not
    require the optional HTTP dependency or read credentials.
    """

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        client: httpx.AsyncClient | None = None,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        if not isinstance(config, OpenAICompatibleConfig):
            raise ValidationError("invalid_provider_config", "Expected OpenAICompatibleConfig")
        self._telemetry = telemetry
        self._config = config
        self._client = client

    def capabilities(self, model: ModelRef) -> ModelCapabilities:
        """Return configured capabilities only for the exact pinned model binding."""
        if model != self._config.model:
            raise CapabilityError("unknown_model_binding", "Model is not configured for this provider")
        return self._config.capabilities

    async def generate(self, request: LLMRequest) -> LLMTurn:
        """Return one turn and record actual provider usage, never message content."""
        with observe(
            self._telemetry,
            "llm.call",
            component="model_provider",
            category="llm",
            attributes={
                "provider": request.model.model.provider,
                "model": request.model.model.name,
                "reasoning_effort": request.model.reasoning_effort,
                "model_request_id": request.request_id,
            },
        ) as observation:
            observation.measurements.update(
                input_tokens=None,
                output_tokens=None,
                cached_input_tokens=None,
                reasoning_output_tokens=None,
                ttft_ms=None,
            )
            try:
                turn = await self._generate(request)
            except ProviderError as error:
                status = error.detail.get("status_code")
                observation.measurements["http_status_code"] = status if type(status) is int else None
                observation.attributes["retryable"] = error.info.retryable
                details = safe_failure_details(error.detail)
                details.pop("status_code", None)  # numeric status is already a measurement
                if "outcome" in details:
                    details["provider_outcome"] = details.pop("outcome")
                observation.attributes.update(details)
                raise
            observation.measurements.update(
                input_tokens=turn.usage.input_tokens,
                output_tokens=turn.usage.output_tokens,
                cached_input_tokens=turn.usage.cached_input_tokens,
                reasoning_output_tokens=turn.usage.reasoning_output_tokens,
                tool_calls=len(turn.tool_calls),
            )
            observation.attributes.update(
                finish_reason=turn.finish_reason.value,
                effective_model=turn.effective_model.name if turn.effective_model else None,
                effective_reasoning_effort=turn.effective_reasoning_effort,
            )
            return turn

    async def _generate(self, request: LLMRequest) -> LLMTurn:
        """Return one complete response; cancellation propagates through HTTP cleanup."""
        failure = None
        try:
            request.require_supported_by(self.capabilities(request.model.model))
            for message in request.messages:
                if message.continuation is not None:
                    raise CapabilityError(
                        "unsupported_continuation",
                        "This adapter cannot replay provider reasoning payloads",
                    )
                if message.images:
                    raise CapabilityError(
                        "unsupported_images", "This adapter does not implement image transport"
                    )
        except (CapabilityError, ValidationError) as error:
            failure = type(error)(
                error.code, error.message, {"phase": "before_dispatch", "outcome": "not_started"}
            )
        if failure is not None:
            raise failure
        payload = (
            _responses_payload(request)
            if self._config.use_responses
            else _request_payload(request, self._config.output_token_parameter)
        )
        key_env = self._config.api_key_env_var
        credential = os.environ.get(key_env) if key_env is not None else None
        if key_env is not None and (
            not credential
            or not credential.isascii()
            or any(character.isspace() or ord(character) < 32 for character in credential)
        ):
            raise ProviderError(
                "credential_unavailable",
                "Configured provider credential is unavailable",
                {"phase": "before_dispatch", "outcome": "not_started"},
            )
        extra = trace_headers(request.request_id, self._telemetry) if self._config.trace_headers else {}
        return await self._send(payload, credential, extra)

    async def _send(
        self, payload: dict[str, Any], credential: str | None, extra: dict[str, str] | None = None
    ) -> LLMTurn:
        dependency_failure = None
        try:
            import httpx
        except ImportError:
            dependency_failure = ProviderError(
                "provider_dependency_unavailable",
                "Install the configured HTTP provider dependency",
                {"phase": "before_dispatch", "outcome": "not_started"},
            )
        if dependency_failure is not None:
            raise dependency_failure
        failure = None
        try:
            submission = (payload, credential, extra or {})
            if self._client is not None:
                return await self._post(self._client, submission)
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
                return await self._post(client, submission)
        except (httpx.TimeoutException, asyncio.TimeoutError):
            failure = ProviderError(
                "provider_timeout",
                "Model request timed out",
                {"phase": "transport", "outcome": "unknown"},
                retryable=True,
            )
        except httpx.HTTPError:
            failure = ProviderError(
                "provider_transport_error",
                "Model transport failed",
                {"phase": "transport", "outcome": "unknown"},
                retryable=True,
            )
        # Raise outside the handlers: raw transport exceptions may contain URLs or credentials.
        raise failure

    async def _post(
        self, client: httpx.AsyncClient, submission: tuple[dict[str, Any], str | None, dict[str, str]]
    ) -> LLMTurn:
        async def read() -> bytearray:
            return await asyncio.wait_for(
                self._read_response(client, submission), timeout=self._config.timeout_seconds
            )

        payload, _credential, extra = submission
        ids, _labels = self._telemetry.context() if self._telemetry is not None else ({}, {})
        content = await tracer_of(self._telemetry).llm_call(
            payload, extra, read, responses_api=self._config.use_responses,
            session_id=ids.get("session_id") or ids.get("plan_id"),
        )
        return _decode_turn(content, self._config.model, responses=self._config.use_responses)

    async def _read_response(
        self, client: httpx.AsyncClient, submission: tuple[dict[str, Any], str | None, dict[str, str]]
    ) -> bytearray:
        payload, credential, extra = submission
        path = "/responses" if self._config.use_responses else "/chat/completions"
        endpoint = self._config.base_url.rstrip("/") + path
        headers = {**extra, "Accept": "application/json"}
        if credential is not None:
            headers["Authorization"] = "Bearer " + credential
        async with client.stream(
            "POST",
            endpoint,
            json=payload,
            headers=headers,
            timeout=self._config.timeout_seconds,
            follow_redirects=False,
        ) as response:
            success = _SUCCESS_STATUS_MIN <= response.status_code < _SUCCESS_STATUS_MAX
            content = bytearray()
            async for chunk in response.aiter_bytes(_RESPONSE_CHUNK_BYTES):
                if len(content) + len(chunk) > self._config.max_response_bytes:
                    if not success:
                        # Error bodies are advisory: never retain arbitrary or oversized diagnostics.
                        content.clear()
                        break
                    raise ProviderError(
                        "provider_response_too_large",
                        "Model response exceeds configured limit",
                        {"phase": "response_body", "outcome": "response_received"},
                    )
                content.extend(chunk)
            if not success:
                raise _http_failure(response.status_code, content, response.headers.get("Retry-After"))

        return content


def trace_headers(request_id: str, telemetry: TelemetryRecorder | None) -> dict[str, str]:
    """The correlation headers of one model request, for a tracing gateway in front of the endpoint.

    ``x-nemo-relay-session-id`` (the chat session, else the plan) and ``x-nemo-relay-request-id`` (the
    model request, the same on every retry of it) are NeMo Relay's correlation headers: its gateway
    groups the call under that session. The ``x-khai-*`` headers name the KHAI session, chat turn
    (``turn-id``), plan, agent invocation, agent, purpose and task the call was made for; a gateway that
    records request headers, as NeMo Relay does, keeps them with the call. The values come from the
    telemetry correlation bound where the call was made (``TelemetryRecorder.context``): identifiers and
    labels only, never content or credentials. A value that is not a plain identifier
    (``_TRACE_VALUE_PATTERN``) and every value without a telemetry recorder are left out.
    """
    ids, labels = telemetry.context() if telemetry is not None else ({}, {})

    def safe(*values: Any) -> str | None:
        """The first value that is a plain identifier."""
        return next((v for v in values if type(v) is str and _TRACE_VALUE_PATTERN.fullmatch(v)), None)

    candidates = {
        "x-nemo-relay-session-id": safe(ids.get("session_id"), ids.get("plan_id")),
        "x-nemo-relay-request-id": safe(request_id),
        "x-khai-session-id": safe(ids.get("session_id")),
        "x-khai-turn-id": safe(ids.get("request_id")),
        "x-khai-plan-id": safe(ids.get("plan_id")),
        "x-khai-invocation-id": safe(ids.get("invocation_id")),
        "x-khai-agent": safe(labels.get("agent_name"), ids.get("agent_id")),
        "x-khai-purpose": safe(labels.get("purpose")),
        "x-khai-task": safe(labels.get("task_name")),
    }
    return {name: value for name, value in candidates.items() if value is not None}


def _http_failure(status: int, content: bytearray, retry_after: str | None) -> ProviderError:
    """Expose only allowlisted semantic codes, never arbitrary provider messages."""
    code = None
    diagnostic = {}
    try:
        document = json.loads(content)
        error = document.get("error") if type(document) is dict else None
        if type(error) is dict:
            diagnostic = safe_failure_details(
                {
                    "provider_code": error.get("code"),
                    "provider_type": error.get("type"),
                    "provider_parameter": error.get("param"),
                }
            )
        candidate = error.get("code") if type(error) is dict else None
        if type(candidate) is str and candidate in PROVIDER_CODES:
            code = candidate
        elif type(error) is dict and error.get("type") == "insufficient_quota":
            code = "insufficient_quota"
    except (ValueError, TypeError, RecursionError):
        pass
    unknown = status == 408 or status >= _SERVER_ERROR_STATUS
    details = {
        **diagnostic,
        "status_code": status,
        "phase": "response_headers",
        "outcome": "unknown" if unknown else "rejected",
    }
    if code is not None:
        details["provider_code"] = code
    seconds = parse_retry_after(retry_after)  # seconds or an HTTP date, at most a day
    if seconds is not None:
        details["retry_after_seconds"] = seconds
    retryable = status in _RETRYABLE_STATUS_CODES or status >= _SERVER_ERROR_STATUS
    if code in {
        "insufficient_quota",
        "context_length_exceeded",
        "invalid_api_key",
        "model_not_found",
        "unsupported_parameter",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }:
        retryable = False
    return ProviderError(
        "provider_http_error", "Model endpoint did not return a completion", details, retryable=retryable
    )


def _request_payload(request: LLMRequest, token_parameter: OutputTokenParameter) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": request.model.model.name,
        "messages": [_encode_message(message) for message in request.messages],
        token_parameter.value: request.model.max_output_tokens,
        "stream": False,
    }
    if request.model.reasoning_effort is not None:
        payload["reasoning_effort"] = request.model.reasoning_effort
    if request.model.thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": request.model.thinking}
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.to_dict()["input_schema"],
                },
            }
            for tool in request.tools
        ]
    if request.response_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "agent_result", "schema": request.to_dict()["response_schema"]},
        }
    return payload


def _responses_payload(request: LLMRequest) -> dict[str, Any]:
    """Encode plan turns, including the function calls and outputs from earlier rounds."""
    items: list[dict[str, Any]] = []
    for message in request.messages:
        encoded = _encode_message(message)
        if message.role is Role.TOOL:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": encoded["content"],
                }
            )
            continue
        if message.content:
            items.append({"role": message.role.value, "content": message.content})
        for call in encoded.get("tool_calls", ()):
            items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
    payload = {
        "model": request.model.model.name,
        "input": items,
        "max_output_tokens": request.model.max_output_tokens,
        "store": False,
    }
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.to_dict()["input_schema"],
                "strict": False,
            }
            for tool in request.tools
        ]
    if request.response_schema is not None:
        payload["text"] = {
            "format": {
                "type": "json_schema",
                "name": "agent_result",
                "schema": request.to_dict()["response_schema"],
            }
        }
    if request.model.reasoning_effort is not None:
        payload["reasoning"] = {"effort": request.model.reasoning_effort}
    if request.model.thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": request.model.thinking}
    return payload


def _encode_message(message: Message) -> dict[str, Any]:
    encoded: dict[str, Any] = {"role": message.role.value, "content": message.content}
    if message.role is Role.TOOL:
        encoded["tool_call_id"] = message.tool_call_id
        if message.tool_result is not None:
            encoded["content"] = json.dumps(
                {"ok": message.tool_result.ok, "result": message.tool_result.to_dict()},
                allow_nan=False,
                separators=(",", ":"),
            )
    if message.tool_calls:
        encoded["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.raw_arguments
                    if call.arguments is None
                    else json.dumps(call.to_dict()["arguments"], allow_nan=False, separators=(",", ":")),
                },
            }
            for call in message.tool_calls
        ]
    return encoded


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError("Duplicate JSON key")
        document[key] = value
    return document


def _reject_nonfinite(value: str) -> None:
    raise ValueError("Non-finite JSON value")


def _decode_turn(content: bytearray, binding: ModelRef, *, responses: bool = False) -> LLMTurn:
    failure = None
    try:
        document = json.loads(
            content, object_pairs_hook=_unique_json_object, parse_constant=_reject_nonfinite
        )
        return _parse_response(document, binding) if responses else _parse_turn(document, binding)
    except CapabilityError as error:
        failure = CapabilityError(
            error.code, error.message, {"phase": "response_decode", "outcome": "response_received"}
        )
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        failure = ProviderError(
            "invalid_provider_response",
            "Model response does not match the supported protocol",
            {"phase": "response_decode", "outcome": "response_received"},
        )
    raise failure


def _parse_response(document: Any, binding: ModelRef) -> LLMTurn:
    """Decode assistant text, function calls and usage. Reasoning stays private to the provider."""
    if not isinstance(document, dict) or document.get("error"):
        raise ValueError("Expected a Responses result")
    if document.get("status", "completed") != "completed":
        raise ValueError("Expected a completed Responses result")
    parts = []
    calls = []
    for item in document.get("output", []):
        if not isinstance(item, dict):
            raise ValueError("Expected a Responses output item")
        if item["type"] == "function_call":
            if item.get("status", "completed") != "completed":
                raise ValueError("Incomplete function call")
            calls.append(
                ToolCall.from_provider_input(
                    ProviderToolInput(
                        call_id=item["call_id"],
                        name=item["name"],
                        raw_arguments=item["arguments"],
                        status=ToolInputStatus.COMPLETE,
                    )
                )
            )
            continue
        if item["type"] == "reasoning":
            continue
        if item["type"] != "message" or item.get("role", "assistant") != "assistant":
            raise ValueError("Expected an assistant message")
        for part in item["content"]:
            if not isinstance(part, dict) or part.get("type") != "output_text":
                raise ValueError("Expected assistant output text")
            parts.append(part["text"])
    text = "".join(parts) if parts else document.get("output_text", "")
    if not isinstance(text, str) or not (text or calls):
        raise ValueError("Expected text from the decision model")
    reported = document.get("model")
    return LLMTurn(
        text=text,
        finish_reason=FinishReason.TOOL_USE if calls else FinishReason.END_TURN,
        tool_calls=tuple(calls),
        effective_model=ModelRef(provider=binding.provider, name=reported) if reported is not None else None,
        usage=_parse_usage(document.get("usage"), responses=True),
        provider_finish_reason=document.get("status"),
    )


def _parse_turn(document: dict[str, Any], binding: ModelRef) -> LLMTurn:
    if type(document) is not dict:
        raise ValueError("Expected response object")
    choices = document["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected one completion")
    choice = choices[0]
    if type(choice) is not dict:
        raise ValueError("Expected choice object")
    message = choice["message"]
    if type(message) is not dict:
        raise ValueError("Expected message object")
    if message.get("role") != "assistant":
        raise ValueError("Expected assistant role")
    # The model's reasoning (``reasoning_content``, ``reasoning``, ``thinking``, e.g. Qwen3 on vLLM) is
    # dropped: it is never kept, logged or sent back on a later turn, as for Responses reasoning items.
    if message.get("function_call") is not None:
        raise CapabilityError(
            "unsupported_legacy_function", "Legacy function-call translation is not implemented"
        )
    provider_reason = choice["finish_reason"]
    require_non_empty("provider_finish_reason", provider_reason)
    calls = _parse_calls(message.get("tool_calls"), provider_reason)
    text = message.get("content")
    refusal = message.get("refusal")
    if text is None:
        text = ""
    if type(text) is not str or (refusal is not None and type(refusal) is not str):
        raise ValueError("Expected textual content")
    if calls and refusal:
        raise ValueError("Refusal and tool execution are incompatible")
    if calls:
        reason = FinishReason.TOOL_USE
    elif provider_reason == "tool_calls":
        raise ValueError("Missing requested calls")
    elif refusal:
        reason = FinishReason.REFUSAL
        text = refusal if not text else text
    else:
        reason = _FINISH_REASONS.get(provider_reason, FinishReason.OTHER)
    reported_model = document.get("model")
    effective = None
    if reported_model is not None:
        effective = ModelRef(provider=binding.provider, name=reported_model)
    return LLMTurn(
        text=text,
        finish_reason=reason,
        tool_calls=calls,
        usage=_parse_usage(document.get("usage")),
        effective_model=effective,
        # Standard Chat Completions does not report the effective reasoning setting.
        # An undocumented top-level echo does not prove which setting was applied.
        effective_reasoning_effort=None,
        provider_finish_reason=provider_reason,
    )


def _parse_calls(records: list[dict[str, Any]] | None, finish_reason: str) -> tuple[ToolCall, ...]:
    if records is None:
        return ()
    if type(records) is not list:
        raise ValueError("Expected tool call array")
    status = ToolInputStatus.COMPLETE if finish_reason == "tool_calls" else ToolInputStatus.INTERRUPTED
    calls = []
    for record in records:
        if type(record) is not dict:
            raise ValueError("Expected tool call object")
        if record["type"] != "function":
            raise ValueError("Unsupported tool call")
        function = record["function"]
        if type(function) is not dict:
            raise ValueError("Expected function object")
        calls.append(
            ToolCall.from_provider_input(
                ProviderToolInput(
                    call_id=record["id"],
                    name=function["name"],
                    raw_arguments=function["arguments"],
                    status=status,
                )
            )
        )
    return tuple(calls)


def _token_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _parse_usage(record: dict[str, Any] | None, *, responses: bool = False) -> TokenUsage:
    """Unknown optional accounting never destroys an otherwise valid completion."""
    if type(record) is not dict:
        return TokenUsage()
    input_field, output_field = (
        ("input_tokens", "output_tokens") if responses else ("prompt_tokens", "completion_tokens")
    )
    prompt_details = record.get(f"{input_field}_details")
    completion_details = record.get(f"{output_field}_details")
    prompt_details = prompt_details if type(prompt_details) is dict else {}
    completion_details = completion_details if type(completion_details) is dict else {}
    inputs = _token_count(record.get(input_field))
    outputs = _token_count(record.get(output_field))
    cached = _token_count(prompt_details.get("cached_tokens"))
    reasoning = _token_count(completion_details.get("reasoning_tokens"))
    if inputs is not None and cached is not None and cached > inputs:
        cached = None
    if outputs is not None and reasoning is not None and reasoning > outputs:
        reasoning = None
    return TokenUsage(
        input_tokens=inputs,
        output_tokens=outputs,
        cached_input_tokens=cached,
        reasoning_output_tokens=reasoning,
    )
