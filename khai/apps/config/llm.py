# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLMSettings: explicit model-provider settings for the chat agent and the gap analysis' VLM (child of
AppConfig)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from khai.core.errors import ValidationError

from khai.apps.config.compaction import CompactionSettings

DEFAULT_LLM_API_KEY_ENV_VAR = "KHAI_LLM_API_KEY"
# The gap analysis' VLM endpoint's key: the gateway reads it from this variable, which may be empty (an
# endpoint that needs no key), and its gear Jobs name it as their ``api_key_env``.
VLM_API_KEY_ENV_VAR = "KHAI_VLM_API_KEY"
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

    ``vlm_base_url`` and ``vlm_model`` (``KHAI_VLM_BASE_URL``, ``KHAI_VLM_MODEL``; both or neither) are
    the gap analysis' own VLM endpoint, which onboarding asks: the Astra gap analysis asks it by
    default instead of this model, and a plan may ask either endpoint. Its key is in
    ``VLM_API_KEY_ENV_VAR``, which may be empty for an endpoint that needs none: ``vlm_api_key_set``
    says whether it has a value (the key itself is never stored), and without one the endpoint is
    asked without a key. ``vlm_allow_http`` (``KHAI_VLM_ALLOW_HTTP``) lets that endpoint be plain
    ``http://``.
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
    vlm_base_url: str | None = None
    vlm_model: str | None = None
    vlm_api_key_set: bool = False
    vlm_allow_http: bool = False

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
        self._check_vlm()

    def _check_vlm(self) -> None:
        """The gap analysis' VLM endpoint: a base URL and a model, or neither."""
        for name in ("vlm_api_key_set", "vlm_allow_http"):
            if type(getattr(self, name)) is not bool:
                raise ValidationError("invalid_llm_setting", f"{name} must be a boolean")
        given = [name for name in ("vlm_base_url", "vlm_model") if getattr(self, name) is not None]
        if not given:
            return
        for name in given:
            if type(getattr(self, name)) is not str or not getattr(self, name).strip():
                raise ValidationError("invalid_llm_setting", f"{name} must be non-empty text")
        if len(given) == 1:
            raise ValidationError(
                "missing_llm_setting",
                "The gap analysis' VLM endpoint needs both KHAI_VLM_BASE_URL and KHAI_VLM_MODEL"
                " (leave both empty to use the chat model's endpoint)",
            )
        if self.api_key_env_var == VLM_API_KEY_ENV_VAR:
            raise ValidationError(
                "invalid_llm_setting", f"KHAI_LLM_API_KEY_ENV cannot name {VLM_API_KEY_ENV_VAR}, the VLM's key"
            )
        if not _is_endpoint(self.vlm_base_url):
            raise ValidationError(
                "invalid_llm_setting",
                "KHAI_VLM_BASE_URL must be an absolute http(s) URL without credentials, query or fragment",
            )
        if urlsplit(self.vlm_base_url).scheme == "http" and not self.vlm_allow_http:
            raise ValidationError(
                "insecure_provider_endpoint",
                "KHAI_VLM_BASE_URL is plain http://: set KHAI_VLM_ALLOW_HTTP=true to send the gap analysis'"
                " requests (its images and key) unencrypted",
            )

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "LLMSettings | None":
        """Read KHAI_LLM_* and KHAI_VLM_* variables; return None when KHAI_LLM_MODEL is unset (chat
        disabled). An empty KHAI_VLM_BASE_URL and KHAI_VLM_MODEL mean no VLM endpoint of its own."""
        compaction = CompactionSettings.from_environment(environment)
        model = environment.get("KHAI_LLM_MODEL", "").strip()
        vlm = {name: environment.get(name, "").strip() or None for name in ("KHAI_VLM_BASE_URL", "KHAI_VLM_MODEL")}
        if not model:
            if compaction is not None:
                raise ValidationError("missing_llm_setting", "Compaction requires KHAI_LLM_MODEL")
            if any(vlm.values()):
                raise ValidationError(
                    "missing_llm_setting",
                    "The gap analysis' VLM (KHAI_VLM_BASE_URL, KHAI_VLM_MODEL) requires KHAI_LLM_MODEL: plans"
                    " are made in the chat",
                )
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
            vlm_base_url=vlm["KHAI_VLM_BASE_URL"],
            vlm_model=vlm["KHAI_VLM_MODEL"],
            vlm_api_key_set=bool(environment.get(VLM_API_KEY_ENV_VAR, "").strip()),
            vlm_allow_http=environment.get("KHAI_VLM_ALLOW_HTTP", "").strip().lower() in ("1", "true", "yes"),
        )


def _is_endpoint(value: str) -> bool:
    """An absolute http(s) URL without credentials, query, fragment, whitespace or control characters."""
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value):
        return False
    if "?" in value or "#" in value:
        return False
    try:
        url = urlsplit(value)
        return url.scheme in ("http", "https") and bool(url.hostname) and url.port != 0 and url.username is None
    except ValueError:
        return False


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
