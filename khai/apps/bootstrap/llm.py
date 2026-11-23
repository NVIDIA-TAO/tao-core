# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the effective model limits before composing agents or opening application resources,
and check the VLM models plans choose at the gateway's inference endpoints."""

import asyncio
import logging
import math
import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError

from khai.apps.config.llm import VLM_API_KEY_ENV_VAR, LLMSettings

if TYPE_CHECKING:
    from khai.integrations.llm.discovery import ModelDiscoveryConfig

_LOGGER = logging.getLogger(__name__)

_LIMIT_SETTINGS = (
    ("max_context_tokens", "KHAI_LLM_MAX_CONTEXT_TOKENS"),
    ("max_output_tokens", "KHAI_LLM_MAX_OUTPUT_TOKENS"),
)
# How long a VLM model that passed its check is not checked again: one proposal's drafts, and the
# user's next changes to it, cost one check.
VLM_CHECK_PASSED_SECONDS = 600.0


def vlm_check(
    settings: LLMSettings, clock: Callable[[], float] = time.monotonic
) -> Callable[[str, str], None]:
    """The CV planner's check of a VLM model a plan's request chooses at one of the gateway's
    inference endpoints (``khai.integrations.llm.discovery.check_responses_model``):
    ``check(model, base_url)`` raises the check's failure. The endpoint's own key goes with it
    (``_check_config``): the gap analysis' VLM endpoint (KHAI_VLM_BASE_URL) with KHAI_VLM_API_KEY, or
    none when that is empty; the chat model's (KHAI_LLM_BASE_URL) with its key. Any other base URL
    fails with ``vlm_endpoint_unknown``. It runs on the action's worker thread, which has no event
    loop. A model that passed at an endpoint is not checked there again for
    ``VLM_CHECK_PASSED_SECONDS``; a failure is never kept, so the next draft checks again."""
    passed: dict[tuple[str, str], float] = {}

    def check(model: str, base_url: str) -> None:
        from khai.integrations.llm.discovery import check_responses_model

        config = _check_config(settings, model, base_url)
        if clock() - passed.get((config.base_url, model), -math.inf) < VLM_CHECK_PASSED_SECONDS:
            return
        try:
            asyncio.run(check_responses_model(config))
        except KhaiError as error:
            _LOGGER.warning("VLM model %r failed its check at %s: %s", model, config.base_url, error.code)
            raise
        passed[(config.base_url, model)] = clock()
        _LOGGER.info("VLM model %r passed its check at %s", model, config.base_url)

    return check


def _check_config(settings: LLMSettings, model: str, base_url: str) -> "ModelDiscoveryConfig":
    """The check of ``model`` at the gateway endpoint whose base URL is ``base_url`` (a trailing slash
    aside), with that endpoint's key, HTTP opt-in and the LLM's limits: the gap analysis' VLM endpoint
    first, then the chat model's. ``vlm_endpoint_unknown`` for another base URL: the gateway has no
    key for it."""
    from khai.integrations.llm.discovery import ModelDiscoveryConfig

    endpoints = [(settings.base_url, settings.api_key_env_var, settings.allow_http)]
    if settings.vlm_base_url is not None:
        key = VLM_API_KEY_ENV_VAR if settings.vlm_api_key_set else None
        endpoints.insert(0, (settings.vlm_base_url, key, settings.vlm_allow_http))
    for url, key, allow_http in endpoints:
        if url.rstrip("/") == base_url.rstrip("/"):
            return ModelDiscoveryConfig(
                model_name=model,
                base_url=url,
                api_key_env_var=key,
                timeout_seconds=settings.timeout_seconds,
                max_response_bytes=settings.max_response_bytes,
                allow_http=allow_http,
            )
    raise CapabilityError(
        "vlm_endpoint_unknown",
        f"The VLM check failed: unknown inference endpoint {base_url}. The gateway's endpoints are"
        f" {' and '.join(url for url, _, _ in endpoints)}: choose one of them, or run onboarding again to"
        " set this endpoint and its key",
        {"base_url": base_url},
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
