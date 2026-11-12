# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve missing model limits before composing agents or opening application resources."""

from dataclasses import replace

from khai.core.errors import CapabilityError, ProviderError, ValidationError

from khai.apps.config.llm import LLMSettings

_LIMIT_SETTINGS = (
    ("max_context_tokens", "KHAI_LLM_MAX_CONTEXT_TOKENS"),
    ("max_output_tokens", "KHAI_LLM_MAX_OUTPUT_TOKENS"),
)


async def resolve_llm_settings(settings: LLMSettings) -> LLMSettings:
    """Discover only absent limits, preserve overrides, and validate the effective settings.

    Fully specified settings need no discovery request or credentials at startup. Failure
    to discover a required limit is actionable; no output cap or model is guessed.
    """
    missing = [(field, name) for field, name in _LIMIT_SETTINGS if getattr(settings, field) is None]
    if not missing:
        return settings
    from khai.integrations.llm.discovery import (
        ModelDiscoveryConfig,
        discover_model_limits,
    )

    try:
        discovered = await discover_model_limits(
            ModelDiscoveryConfig(
                model_name=settings.model_name,
                base_url=settings.base_url,
                api_key_env_var=settings.api_key_env_var,
                timeout_seconds=settings.timeout_seconds,
                max_response_bytes=settings.max_response_bytes,
                allow_http=settings.allow_http,
            )
        )
    except (CapabilityError, ProviderError) as error:
        names = ", ".join(name for _, name in missing)
        raise type(error)(
            error.code,
            f"{error.message} Set {names} manually or correct the model discovery configuration.",
            error.detail,
            retryable=error.info.retryable,
        ) from None

    unresolved = [name for field, name in missing if getattr(discovered, field) is None]
    if unresolved:
        raise ValidationError(
            "missing_llm_setting",
            "Model metadata did not provide required limits; set " + ", ".join(unresolved),
        )
    # Dataclass validation checks the combined manual/discovered limits, reserve and
    # compaction summary cap before any model capabilities or agents are constructed.
    return replace(settings, **{field: getattr(discovered, field) for field, _ in missing})
