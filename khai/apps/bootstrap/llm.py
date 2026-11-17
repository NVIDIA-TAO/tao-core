# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the effective model limits before composing agents or opening application resources."""

import logging
from dataclasses import replace

from khai.core.errors import CapabilityError, ProviderError, ValidationError

from khai.apps.config.llm import LLMSettings

_LOGGER = logging.getLogger(__name__)

_LIMIT_SETTINGS = (
    ("max_context_tokens", "KHAI_LLM_MAX_CONTEXT_TOKENS"),
    ("max_output_tokens", "KHAI_LLM_MAX_OUTPUT_TOKENS"),
)


async def resolve_llm_settings(settings: LLMSettings) -> LLMSettings:
    """The settings with their effective limits, after one discovery request to the endpoint.

    A configured limit is a ceiling: the limit the endpoint reports for the model replaces it only
    when smaller, and a limit the endpoint does not report stays as configured. A limit that is not
    configured must be reported. When discovery fails and both limits are configured, startup
    continues with them and logs a warning; otherwise the typed failure names the settings to
    configure. No output cap or model is guessed.
    """
    from khai.integrations.llm.discovery import (
        ModelDiscoveryConfig,
        discover_model_limits,
    )

    missing = [(field, name) for field, name in _LIMIT_SETTINGS if getattr(settings, field) is None]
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
        if not missing:
            _LOGGER.warning(
                "Model limit discovery failed (%s: %s); using the configured %s",
                error.code,
                error.message,
                " and ".join(name for _, name in _LIMIT_SETTINGS),
            )
            return settings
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
    limits = {}
    for field, _ in _LIMIT_SETTINGS:
        configured, reported = getattr(settings, field), getattr(discovered, field)
        limits[field] = reported if configured is None else min(configured, reported or configured)
    # Dataclass validation checks the effective limits, reserve and compaction summary cap
    # before any model capabilities or agents are constructed.
    return replace(settings, **limits)
