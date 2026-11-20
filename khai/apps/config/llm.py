# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLMSettings: explicit model-provider settings for the chat agent (child of AppConfig)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from khai.core.errors import ValidationError

from khai.apps.config.compaction import CompactionSettings

DEFAULT_LLM_API_KEY_ENV_VAR = "KHAI_LLM_API_KEY"
DEFAULT_LLM_TIMEOUT_SECONDS = 60.0
DEFAULT_LLM_MAX_RESPONSE_BYTES = 1_000_000
DEFAULT_LLM_OUTPUT_TOKEN_PARAMETER = "max_completion_tokens"
DEFAULT_HISTORY_MESSAGES = 40
DEFAULT_CONTEXT_RESERVE_TOKENS = 4096
DEFAULT_TURN_TIMEOUT_SECONDS = 1200.0
DEFAULT_LLM_MAX_RETRIES = 5  # khai.core.llm.retry DEFAULT_MAX_RETRIES


@dataclass(frozen=True, kw_only=True)
class LLMSettings:
    """Explicit model-provider settings for the chat agent; the API key itself is never stored.

    ``api_key_env_var`` names the environment variable holding the key. The model and endpoint
    have no defaults (Intake's base prompt is its own, ``INTAKE_BASE_PROMPT``). Missing token limits are resolved from endpoint
    metadata at startup; explicit values always take precedence.
    ``context_reserve_tokens`` is kept free in every request besides the output (room for the next
    round's tool results); ``turn_timeout_seconds`` bounds a whole chat turn. ``max_retries``
    (``KHAI_LLM_MAX_RETRIES``) is how often an agent's rate-limited model call is retried, with
    exponential backoff or the endpoint's ``Retry-After`` (``khai.core.llm.retry``), before it fails.
    """

    model_name: str
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None
    base_url: str
    api_key_env_var: str = DEFAULT_LLM_API_KEY_ENV_VAR
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    max_response_bytes: int = DEFAULT_LLM_MAX_RESPONSE_BYTES
    output_token_parameter: str = DEFAULT_LLM_OUTPUT_TOKEN_PARAMETER
    allow_http: bool = False
    history_messages: int = DEFAULT_HISTORY_MESSAGES
    context_reserve_tokens: int = DEFAULT_CONTEXT_RESERVE_TOKENS
    turn_timeout_seconds: float = DEFAULT_TURN_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_LLM_MAX_RETRIES
    compaction: CompactionSettings | None = None

    def __post_init__(self) -> None:
        for name in ("model_name", "base_url", "api_key_env_var"):
            if type(getattr(self, name)) is not str or not getattr(self, name).strip():
                raise ValidationError("invalid_llm_setting", f"{name} must be non-empty text")
        for name in ("max_context_tokens", "max_output_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValidationError("invalid_llm_setting", f"{name} must be a positive integer")
        if type(self.max_response_bytes) is not int or self.max_response_bytes <= 0:
            raise ValidationError(
                "invalid_llm_setting", "max_response_bytes must be a positive integer"
            )
        if type(self.context_reserve_tokens) is not int or self.context_reserve_tokens < 0:
            raise ValidationError("invalid_llm_setting", "context_reserve_tokens must be zero or more")
        if (
            self.max_context_tokens is not None
            and self.max_output_tokens is not None
            and self.max_output_tokens + self.context_reserve_tokens >= self.max_context_tokens
        ):
            raise ValidationError(
                "invalid_llm_setting",
                "max_output_tokens plus context_reserve_tokens must leave room in max_context_tokens",
            )
        for name in ("timeout_seconds", "turn_timeout_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValidationError("invalid_llm_setting", f"{name} must be finite and positive")
        if type(self.history_messages) is not int or self.history_messages < 0:
            raise ValidationError("invalid_llm_setting", "history_messages must be zero or more")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValidationError("invalid_llm_setting", "KHAI_LLM_MAX_RETRIES must be zero or more")
        if self.output_token_parameter not in ("max_completion_tokens", "max_tokens"):
            raise ValidationError(
                "invalid_llm_setting", "output_token_parameter must be max_completion_tokens or max_tokens"
            )
        if type(self.allow_http) is not bool:
            raise ValidationError("invalid_llm_setting", "allow_http must be a boolean")
        if self.compaction is not None:
            if not isinstance(self.compaction, CompactionSettings):
                raise ValidationError("invalid_llm_setting", "compaction must be typed settings")
            if (
                self.max_output_tokens is not None
                and self.compaction.max_output_tokens > self.max_output_tokens
            ):
                raise ValidationError(
                    "invalid_compaction_setting",
                    "Summary output limit exceeds KHAI_LLM_MAX_OUTPUT_TOKENS",
                )

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "LLMSettings | None":
        """Read KHAI_LLM_* variables; return None when KHAI_LLM_MODEL is unset (chat disabled)."""
        compaction = CompactionSettings.from_environment(environment)
        model = environment.get("KHAI_LLM_MODEL", "").strip()
        if not model:
            if compaction is not None:
                raise ValidationError("missing_llm_setting", "Compaction requires KHAI_LLM_MODEL")
            return None
        return cls(
            model_name=model,
            max_context_tokens=_optional_int(environment, "KHAI_LLM_MAX_CONTEXT_TOKENS"),
            max_output_tokens=_optional_int(environment, "KHAI_LLM_MAX_OUTPUT_TOKENS"),
            base_url=_required_text(environment, "KHAI_LLM_BASE_URL"),
            api_key_env_var=environment.get("KHAI_LLM_API_KEY_ENV", DEFAULT_LLM_API_KEY_ENV_VAR),
            timeout_seconds=_float_from(environment, "KHAI_LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS),
            output_token_parameter=environment.get(
                "KHAI_LLM_OUTPUT_TOKEN_PARAMETER", DEFAULT_LLM_OUTPUT_TOKEN_PARAMETER
            ),
            allow_http=environment.get("KHAI_LLM_ALLOW_HTTP", "").strip().lower() in ("1", "true", "yes"),
            history_messages=_int_from(environment, "KHAI_CHAT_HISTORY_MESSAGES", DEFAULT_HISTORY_MESSAGES),
            context_reserve_tokens=_int_from(
                environment, "KHAI_LLM_CONTEXT_RESERVE_TOKENS", DEFAULT_CONTEXT_RESERVE_TOKENS
            ),
            turn_timeout_seconds=_float_from(
                environment, "KHAI_CHAT_TURN_TIMEOUT_SECONDS", DEFAULT_TURN_TIMEOUT_SECONDS
            ),
            max_retries=_int_from(environment, "KHAI_LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES),
            compaction=compaction,
        )


def _int_from(environment: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(environment.get(name, default))
    except ValueError:
        raise ValidationError("invalid_llm_setting", f"{name} must be an integer") from None


def _float_from(environment: Mapping[str, str], name: str, default: float) -> float:
    try:
        return float(environment.get(name, default))
    except ValueError:
        raise ValidationError("invalid_llm_setting", f"{name} must be a number") from None


def _required_text(environment: Mapping[str, str], name: str) -> str:
    if not environment.get(name, "").strip():
        raise ValidationError("missing_llm_setting", f"Set {name} when KHAI_LLM_MODEL is set")
    return environment[name]


def _optional_int(environment: Mapping[str, str], name: str) -> int | None:
    if name not in environment:
        return None
    return _int_from(environment, name, 0)
