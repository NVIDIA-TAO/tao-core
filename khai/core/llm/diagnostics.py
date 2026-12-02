# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allowlisted model-failure diagnostics safe for durable records and user disclosure."""

from collections.abc import Mapping
from typing import Any

from khai.core.errors import KhaiError

PROVIDER_CODES = frozenset(
    {
        "insufficient_quota",
        "rate_limit_exceeded",
        "context_length_exceeded",
        "invalid_api_key",
        "model_not_found",
        "unsupported_parameter",
        "invalid_request_error",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
        "slow_down",
        "server_is_overloaded",
    }
)
PROVIDER_TYPES = PROVIDER_CODES | frozenset(
    {
        "authentication_error",
        "permission_error",
        "server_error",
        "api_error",
        "not_found_error",
    }
)
PROVIDER_PARAMETERS = frozenset(
    {
        "n",
        "model",
        "messages",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
        "tools",
        "tool_choice",
        "response_format",
        "temperature",
        "top_p",
        "stop",
    }
)
FAILURE_CODES = frozenset(
    {
        "provider_http_error",
        "vlm_endpoint_unknown",
        "provider_timeout",
        "provider_transport_error",
        "credential_unavailable",
        "provider_dependency_unavailable",
        "provider_response_too_large",
        "invalid_provider_response",
        "unsupported_continuation",
        "unsupported_images",
        "unknown_model_binding",
        "unsupported_reasoning_payload",
        "unsupported_legacy_function",
        "unsupported_model_setting",
        "unsupported_message_role",
        "unsupported_image_type",
        "invalid_answer",
        "TimeoutError",
        "OSError",
        "model_error",
        "agent_not_configured",
    }
)
SAFE_DETAIL_VALUES = {
    "provider_code": PROVIDER_CODES,
    "provider_type": PROVIDER_TYPES,
    "provider_parameter": PROVIDER_PARAMETERS,
    "phase": frozenset(
        {"before_dispatch", "transport", "response_headers", "response_body", "response_decode"}
    ),
    "outcome": frozenset({"not_started", "unknown", "rejected", "response_received"}),
}


def safe_failure_details(details: Mapping[str, Any]) -> dict[str, Any]:
    """Copy known semantic values only; never copy messages, bodies, URLs or arbitrary strings."""
    result: dict[str, Any] = {}
    for key, allowed in SAFE_DETAIL_VALUES.items():
        value = details.get(key)
        if type(value) is str and value in allowed:
            result[key] = value
    status = details.get("status_code")
    if type(status) is int and 100 <= status <= 599:
        result["status_code"] = status
    return result


def failure_reason(error: BaseException) -> dict[str, Any]:
    """A stable reason for a fallback, independent of a provider's untrusted diagnostic text."""
    code = error.code if isinstance(error, KhaiError) else type(error).__name__
    reason: dict[str, Any] = {"code": code if code in FAILURE_CODES else "model_error"}
    if isinstance(error, KhaiError):
        reason.update(safe_failure_details(error.detail), retryable=error.info.retryable)
    return reason
