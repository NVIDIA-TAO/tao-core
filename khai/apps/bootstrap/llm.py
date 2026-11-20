# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the effective model limits before composing agents or opening application resources,
and check the VLM models plans choose at the same endpoint."""

import asyncio
import logging
import math
import time
from collections.abc import Callable
from dataclasses import replace

from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError

from khai.apps.config.llm import LLMSettings

_LOGGER = logging.getLogger(__name__)

_LIMIT_SETTINGS = (
    ("max_context_tokens", "KHAI_LLM_MAX_CONTEXT_TOKENS"),
    ("max_output_tokens", "KHAI_LLM_MAX_OUTPUT_TOKENS"),
)
# How long a VLM model that passed its check is not checked again: one proposal's drafts, and the
# user's next changes to it, cost one check.
VLM_CHECK_PASSED_SECONDS = 600.0


def vlm_check(settings: LLMSettings, clock: Callable[[], float] = time.monotonic) -> Callable[[str], None]:
    """The CV planner's check of a VLM model a plan's request chooses, at the gateway's own LLM
    endpoint with its key (``khai.integrations.llm.discovery.check_responses_model``):
    ``check(model)`` raises the check's failure. It runs on the action's worker thread, which has no
    event loop. A model that passed is not checked again for ``VLM_CHECK_PASSED_SECONDS``; a failure
    is never kept, so the next draft checks again."""
    passed: dict[str, float] = {}

    def check(model: str) -> None:
        from khai.integrations.llm.discovery import ModelDiscoveryConfig, check_responses_model

        if clock() - passed.get(model, -math.inf) < VLM_CHECK_PASSED_SECONDS:
            return
        config = ModelDiscoveryConfig(
            model_name=model,
            base_url=settings.base_url,
            api_key_env_var=settings.api_key_env_var,
            timeout_seconds=settings.timeout_seconds,
            max_response_bytes=settings.max_response_bytes,
            allow_http=settings.allow_http,
        )
        try:
            asyncio.run(check_responses_model(config))
        except KhaiError as error:
            _LOGGER.warning("VLM model %r failed its check at %s: %s", model, settings.base_url, error.code)
            raise
        passed[model] = clock()
        _LOGGER.info("VLM model %r passed its check at %s", model, settings.base_url)

    return check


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
