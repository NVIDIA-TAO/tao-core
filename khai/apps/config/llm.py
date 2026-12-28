# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLMSettings: explicit model-provider settings for the harness and plan agents (child of
AppConfig)."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from khai.core.errors import ValidationError

from khai.apps.config.compaction import CompactionSettings

DEFAULT_LLM_API_KEY_ENV_VAR = "KHAI_LLM_API_KEY"
# Intake's reasoning effort (KHAI_LLM_EFFORT, the CLI's /effort; harness.agents.intake.EFFORTS).
LLM_EFFORTS = ("high", "low")
DEFAULT_LLM_EFFORT = "high"
# The gateway and Astra workers resolve the plan credential through this reference.
DEFT_API_KEY_ENV_VAR = "KHAI_DEFT_API_KEY"
DEFAULT_LLM_TIMEOUT_SECONDS = 240.0
DEFAULT_LLM_MAX_RESPONSE_BYTES = 1_000_000
DEFAULT_LLM_OUTPUT_TOKEN_PARAMETER = "max_completion_tokens"
DEFAULT_HISTORY_MESSAGES = 40
DEFAULT_CONTEXT_RESERVE_TOKENS = 4096
DEFAULT_TURN_TIMEOUT_SECONDS = 1200.0
DEFAULT_LLM_MAX_RETRIES = 5  # khai.core.llm.retry DEFAULT_MAX_RETRIES
# KHAI_NEMO_RELAY=true: the gateway runs NeMo Relay in front of the harness endpoint (NemoRelaySettings).
DEFAULT_NEMO_RELAY_BINARY = "nemo-relay"
DEFAULT_NEMO_RELAY_SERVICE_NAME = "khai"


@dataclass(frozen=True, kw_only=True)
class NemoRelaySettings:
    """``KHAI_NEMO_RELAY=true``: the gateway starts a NeMo Relay gateway on a loopback port, with the
    harness endpoint (``KHAI_LLM_BASE_URL``) as its upstream, and sends the harness's model calls
    through it with their correlation headers (``khai.integrations.llm.relay``).

    ``binary`` (``KHAI_NEMO_RELAY_BIN``) is the Relay CLI. ``otlp_endpoint``
    (``KHAI_NEMO_RELAY_OTLP_ENDPOINT``), when set, makes Relay also export OpenInference spans there,
    named ``service_name`` (``KHAI_NEMO_RELAY_SERVICE_NAME``), with the ``Authorization`` value Relay
    reads from ``AURA_OTLP_AUTHORIZATION``. All are read at each start and never saved to config.yaml.
    """

    binary: str = DEFAULT_NEMO_RELAY_BINARY
    otlp_endpoint: str | None = None
    service_name: str = DEFAULT_NEMO_RELAY_SERVICE_NAME
    # KHAI_NEMO_RELAY_MODE: "gateway" (the proxy above) or "sdk" (khai.integrations.llm.relay_sdk:
    # KHAI's own scopes, tool and model spans through Relay's Python API, no proxy).
    mode: str = "gateway"

    def __post_init__(self) -> None:
        if type(self.binary) is not str or not self.binary.strip():
            raise ValidationError("invalid_llm_setting", "KHAI_NEMO_RELAY_BIN must be non-empty")
        if self.otlp_endpoint is not None and not _is_endpoint(self.otlp_endpoint):
            raise ValidationError(
                "invalid_llm_setting",
                "KHAI_NEMO_RELAY_OTLP_ENDPOINT must be an http(s) URL without credentials, query or fragment",
            )
        if type(self.service_name) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", self.service_name):
            raise ValidationError(
                "invalid_llm_setting", "KHAI_NEMO_RELAY_SERVICE_NAME must be letters, digits, '.', '_' or '-'"
            )
        if self.mode not in ("gateway", "sdk"):
            raise ValidationError("invalid_llm_setting", "KHAI_NEMO_RELAY_MODE must be gateway or sdk")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "NemoRelaySettings | None":
        """None unless ``KHAI_NEMO_RELAY`` is true."""
        if not _optional_flag(environment, "KHAI_NEMO_RELAY"):
            return None
        return cls(
            binary=environment.get("KHAI_NEMO_RELAY_BIN", "").strip() or DEFAULT_NEMO_RELAY_BINARY,
            otlp_endpoint=environment.get("KHAI_NEMO_RELAY_OTLP_ENDPOINT", "").strip() or None,
            service_name=environment.get("KHAI_NEMO_RELAY_SERVICE_NAME", "").strip() or DEFAULT_NEMO_RELAY_SERVICE_NAME,
            mode=environment.get("KHAI_NEMO_RELAY_MODE", "").strip().lower() or "gateway",
        )


@dataclass(frozen=True, kw_only=True)
class DeftModelSettings:
    """Plan supervisor and Astra share this inference identity. Only the key reference is stored."""

    model: str
    base_url: str
    api_key_env_var: str = DEFT_API_KEY_ENV_VAR
    api_key_set: bool = False
    allow_http: bool = False

    def __post_init__(self) -> None:
        if self.api_key_env_var not in (DEFT_API_KEY_ENV_VAR, "KHAI_VLM_API_KEY") and not re.fullmatch(
            r"KHAI_DEFT_KEY_[0-9a-f]{64}", self.api_key_env_var
        ):
            raise ValidationError("invalid_llm_setting", "Invalid DEFT credential reference")
        if type(self.allow_http) is not bool or type(self.api_key_set) is not bool:
            raise ValidationError("invalid_llm_setting", "DEFT credential and HTTP flags must be boolean")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("invalid_llm_setting", "KHAI_DEFT_MODEL must be non-empty")
        if not _is_endpoint(self.base_url):
            raise ValidationError(
                "invalid_llm_setting",
                "KHAI_DEFT_BASE_URL must be an http(s) URL without credentials, query or fragment",
            )
        object.__setattr__(self, "allow_http", urlsplit(self.base_url).scheme == "http")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "DeftModelSettings | None":
        # Select one complete namespace. Never borrow a legacy key for a new endpoint.
        prefix = (
            "KHAI_DEFT_"
            if any(
                environment.get("KHAI_DEFT_" + suffix, "").strip()
                for suffix in ("MODEL", "BASE_URL", "API_KEY")
            )
            else "KHAI_VLM_"
        )
        model, url = (environment.get(prefix + suffix, "").strip() for suffix in ("MODEL", "BASE_URL"))
        if not model and not url:
            return None
        if not model or not url:
            raise ValidationError("missing_llm_setting", f"Set both {prefix}MODEL and {prefix}BASE_URL")
        key = prefix + "API_KEY"
        return cls(
            model=model,
            base_url=url,
            api_key_env_var=key,
            api_key_set=bool(environment.get(key, "").strip()),
        )

    def method_params(self) -> dict[str, str]:
        return {"model": self.model, "base_url": self.base_url, "api_key_env": self.api_key_env_var}


# /model sdg: the synthetic-data services, each field's user-config key.
SDG_KEYS = {
    "base_url": "KHAI_SDG_BASE_URL",
    "model": "KHAI_SDG_MODEL",
    "api_key": "KHAI_SDG_API_KEY",
    "verifier_base_url": "KHAI_SDG_VERIFIER_BASE_URL",
    "verifier_model": "KHAI_SDG_VERIFIER_MODEL",
    "verifier_api_key": "KHAI_SDG_VERIFIER_API_KEY",
}


@dataclass(frozen=True, kw_only=True)
class SdgEndpointSettings:
    """One synthetic-data service: its URL, the model it serves (for the verifier: None for a PAS verify
    service, a chat VLM's model otherwise) and the reference of its key (``api_key_set``: whether there is
    one; none: it is called without a key)."""

    base_url: str
    model: str | None = None
    api_key_env_var: str
    api_key_set: bool = False

    def __post_init__(self) -> None:
        if not _is_endpoint(self.base_url):
            raise ValidationError(
                "invalid_llm_setting", "An SDG endpoint must be an http(s) URL without credentials, query or fragment"
            )
        if self.model is not None and (type(self.model) is not str or not self.model.strip()):
            raise ValidationError("invalid_llm_setting", "KHAI_SDG_MODEL must be non-empty")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env_var) or type(self.api_key_set) is not bool:
            raise ValidationError("invalid_llm_setting", "Invalid SDG credential reference")

    def method_params(self) -> dict[str, str]:
        """The endpoint as the synthetic method's params name it (``schema.methods.synthetic.Endpoint``)."""
        return {
            "base_url": self.base_url,
            **({"model": self.model} if self.model else {}),
            **({"api_key_env": self.api_key_env_var} if self.api_key_set else {}),
        }


@dataclass(frozen=True, kw_only=True)
class SdgSettings:
    """The services a DEFT round generates synthetic data with (``/model sdg``): the text-to-image
    ``generator`` (an OpenAI images API, such as ``vllm serve Tongyi-MAI/Z-Image-Turbo --omni``) and the
    PAS attribute ``verifier`` that labels each generated person: a PAS verify service (``/v1/verify_pas``),
    or, with its model set, a chat VLM asked for the attributes. Only the key references are stored."""

    generator: SdgEndpointSettings
    verifier: SdgEndpointSettings

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "SdgSettings | None":
        """The services of ``KHAI_SDG_*`` (``SDG_KEYS``); None when neither endpoint is set."""
        url, model, verifier = (
            environment.get(SDG_KEYS[name], "").strip() for name in ("base_url", "model", "verifier_base_url")
        )
        if not url and not verifier:
            return None
        if not url or not model or not verifier:
            raise ValidationError(
                "missing_llm_setting",
                "Set KHAI_SDG_BASE_URL, KHAI_SDG_MODEL and KHAI_SDG_VERIFIER_BASE_URL (/model sdg)",
            )
        generator_key, verifier_key = SDG_KEYS["api_key"], SDG_KEYS["verifier_api_key"]
        verifier_model = environment.get(SDG_KEYS["verifier_model"], "").strip()
        return cls(
            generator=SdgEndpointSettings(
                base_url=url,
                model=model,
                api_key_env_var=generator_key,
                api_key_set=bool(environment.get(generator_key, "").strip()),
            ),
            verifier=SdgEndpointSettings(
                base_url=verifier,
                model=verifier_model or None,
                api_key_env_var=verifier_key,
                api_key_set=bool(environment.get(verifier_key, "").strip()),
            ),
        )

    def method_params(self) -> dict[str, dict[str, str]]:
        """The services as the synthetic method's params name them (``generator``, ``verifier``)."""
        return {"generator": self.generator.method_params(), "verifier": self.verifier.method_params()}

    def credentials(self) -> dict[str, str]:
        """The key references a generate Job may get, each with the only URL it may be sent to."""
        return {
            endpoint.api_key_env_var: endpoint.base_url
            for endpoint in (self.generator, self.verifier)
            if endpoint.api_key_set
        }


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

    ``effort`` (``KHAI_LLM_EFFORT``, ``high`` by default) is Intake's reasoning effort: ``low`` turns
    a thinking model's reasoning off for Intake's turns.

    ``allow_http`` (``KHAI_LLM_ALLOW_HTTP``): unset, a plain ``http://`` base URL is used as given;
    ``false`` refuses one (``insecure_provider_endpoint``), so the gateway does not start with it.
    After validation it says whether the base URL is plain http.

    ``trace_headers`` (``KHAI_LLM_TRACE_HEADERS``, off by default): both the harness and the DEFT
    provider send each model request's correlation as HTTP headers (session, turn, plan, agent; see
    ``khai.integrations.llm.openai.trace_headers``), for a tracing gateway such as NeMo Relay set as
    the base URL. Read at each start, never saved to config.yaml.

    ``nemo_relay`` (``KHAI_NEMO_RELAY=true``, off by default): the gateway runs NeMo Relay in front of
    ``base_url`` and sends the harness's model calls through it with their correlation headers, so
    ``base_url`` stays the real endpoint (``NemoRelaySettings``). The DEFT and SDG profiles call their
    endpoints directly.

    The optional DEFT profile owns inference for plan execution; the optional SDG profile (``sdg``)
    names the services a DEFT round generates synthetic data with.
    """

    model_name: str
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None
    base_url: str
    api_key_env_var: str = DEFAULT_LLM_API_KEY_ENV_VAR
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    max_response_bytes: int = DEFAULT_LLM_MAX_RESPONSE_BYTES
    output_token_parameter: str = DEFAULT_LLM_OUTPUT_TOKEN_PARAMETER
    # None (KHAI_LLM_ALLOW_HTTP unset): a plain-http base URL is allowed. False (KHAI_LLM_ALLOW_HTTP=false):
    # it is refused (``insecure_provider_endpoint``). Normalized to whether the URL is plain http.
    allow_http: bool | None = None
    anonymous: bool = False
    history_messages: int = DEFAULT_HISTORY_MESSAGES
    context_reserve_tokens: int = DEFAULT_CONTEXT_RESERVE_TOKENS
    turn_timeout_seconds: float = DEFAULT_TURN_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_LLM_MAX_RETRIES
    trace_headers: bool = False
    nemo_relay: NemoRelaySettings | None = None
    compaction: CompactionSettings | None = None
    deft: DeftModelSettings | None = None
    effort: str = DEFAULT_LLM_EFFORT
    sdg: SdgSettings | None = None

    def __post_init__(self) -> None:
        for name in ("model_name", "base_url", "api_key_env_var"):
            if type(getattr(self, name)) is not str or not getattr(self, name).strip():
                raise ValidationError("invalid_llm_setting", f"{name} must be non-empty text")
        if not _is_endpoint(self.base_url):
            raise ValidationError("invalid_llm_setting", "KHAI_LLM_BASE_URL must be an http(s) URL without credentials, query or fragment")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env_var):
            raise ValidationError("invalid_llm_setting", "Invalid harness credential variable name")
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
        if self.effort not in LLM_EFFORTS:
            raise ValidationError("invalid_llm_setting", "KHAI_LLM_EFFORT must be high or low")
        if self.output_token_parameter not in ("max_completion_tokens", "max_tokens"):
            raise ValidationError(
                "invalid_llm_setting", "output_token_parameter must be max_completion_tokens or max_tokens"
            )
        if self.allow_http is not None and type(self.allow_http) is not bool:
            raise ValidationError("invalid_llm_setting", "allow_http must be a boolean")
        if type(self.trace_headers) is not bool:
            raise ValidationError("invalid_llm_setting", "trace_headers must be a boolean")
        if self.nemo_relay is not None and not isinstance(self.nemo_relay, NemoRelaySettings):
            raise ValidationError("invalid_llm_setting", "nemo_relay must be NemoRelaySettings")
        plain_http = urlsplit(self.base_url).scheme == "http"
        if plain_http and self.allow_http is False:
            raise ValidationError(
                "insecure_provider_endpoint",
                "KHAI_LLM_BASE_URL is plain http:// and KHAI_LLM_ALLOW_HTTP=false refuses it: give an https://"
                " endpoint, or unset KHAI_LLM_ALLOW_HTTP to allow plain http",
            )
        object.__setattr__(self, "allow_http", plain_http)
        if self.compaction is not None:
            if not isinstance(self.compaction, CompactionSettings):
                raise ValidationError("invalid_llm_setting", "compaction must be typed settings")
            if (
                self.max_output_tokens is not None
                and self.compaction.max_output_tokens is not None
                and self.compaction.max_output_tokens > self.max_output_tokens
            ):
                raise ValidationError(
                    "invalid_compaction_setting",
                    "Summary output limit exceeds KHAI_LLM_MAX_OUTPUT_TOKENS",
                )
        if self.deft is not None and not isinstance(self.deft, DeftModelSettings):
            raise ValidationError("invalid_llm_setting", "Expected a DEFT profile")
        if self.sdg is not None and not isinstance(self.sdg, SdgSettings):
            raise ValidationError("invalid_llm_setting", "Expected an SDG profile")
        if self.api_key_env_var in (DEFT_API_KEY_ENV_VAR, "KHAI_VLM_API_KEY"):
            raise ValidationError("invalid_llm_setting", "The harness and DEFT credentials require separate references")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "LLMSettings | None":
        """Read harness and DEFT model settings, keeping credentials in the process environment."""
        compaction = CompactionSettings.from_environment(environment)
        model = environment.get("KHAI_LLM_MODEL", "").strip()
        deft = DeftModelSettings.from_environment(environment)
        if not model:  # no model: no compaction either, unless KHAI_CONTEXT_COMPACTION asks for it
            if compaction is not None and "KHAI_CONTEXT_COMPACTION" in environment:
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
            allow_http=_optional_flag(environment, "KHAI_LLM_ALLOW_HTTP"),
            anonymous=not bool(environment.get(environment.get("KHAI_LLM_API_KEY_ENV", DEFAULT_LLM_API_KEY_ENV_VAR))),
            history_messages=_int_from(environment, "KHAI_CHAT_HISTORY_MESSAGES", DEFAULT_HISTORY_MESSAGES),
            context_reserve_tokens=_int_from(
                environment, "KHAI_LLM_CONTEXT_RESERVE_TOKENS", DEFAULT_CONTEXT_RESERVE_TOKENS
            ),
            turn_timeout_seconds=_float_from(
                environment, "KHAI_CHAT_TURN_TIMEOUT_SECONDS", DEFAULT_TURN_TIMEOUT_SECONDS
            ),
            max_retries=_int_from(environment, "KHAI_LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES),
            trace_headers=_optional_flag(environment, "KHAI_LLM_TRACE_HEADERS") or False,
            nemo_relay=NemoRelaySettings.from_environment(environment),
            compaction=compaction,
            deft=deft,
            effort=(environment.get("KHAI_LLM_EFFORT") or DEFAULT_LLM_EFFORT).strip().lower(),
            sdg=SdgSettings.from_environment(environment),
        )


def _is_endpoint(value: str) -> bool:
    """An absolute http(s) URL without credentials, query, fragment, whitespace or control characters."""
    if not isinstance(value, str) or any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        return False
    if "?" in value or "#" in value:
        return False
    try:
        url = urlsplit(value)
        return (
            url.scheme in ("http", "https") and bool(url.hostname) and url.port != 0 and url.username is None
        )
    except ValueError:
        return False


def _optional_flag(environment: Mapping[str, str], name: str) -> bool | None:
    """A yes/no setting: None when it is unset or empty, else true (``1``, ``true``, ``yes``, ``on``) or
    false (``0``, ``false``, ``no``, ``off``); any other value is ``invalid_llm_setting``."""
    value = environment.get(name, "").strip().lower()
    if not value:
        return None
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValidationError("invalid_llm_setting", f"{name} must be true or false")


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
