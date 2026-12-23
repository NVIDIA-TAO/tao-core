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

from khai.apps.config.llm import LLMSettings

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
    """Check Astra against the DEFT profile, caching successful Responses probes for a bounded time."""
    passed: dict[tuple[str, str], float] = {}

    def check(model: str, base_url: str) -> None:
        from khai.integrations.llm.discovery import check_responses_model  # optional: the probe's provider stack

        config = vlm_config(settings, model, base_url)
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


def vlm_config(settings: LLMSettings, model: str, base_url: str) -> "ModelDiscoveryConfig":
    """Probe Astra only at the configured plan endpoint and with the plan credential."""
    from khai.integrations.llm.discovery import ModelDiscoveryConfig  # optional: the probe's provider stack

    profile = settings.deft
    if profile is None or model != profile.model or base_url.rstrip("/") != profile.base_url.rstrip("/"):
        raise CapabilityError(
            "vlm_endpoint_unknown", "Astra requires the model and endpoint configured for DEFT"
        )
    return ModelDiscoveryConfig(
        model_name=profile.model,
        base_url=profile.base_url,
        api_key_env_var=profile.api_key_env_var if profile.api_key_set else None,
        timeout_seconds=settings.timeout_seconds,
        max_response_bytes=settings.max_response_bytes,
        allow_http=profile.allow_http,
    )


def _fitted_output(output: int, context: int, reserve: int) -> int:
    """``output``, lowered (logged as a warning) to half of what ``context`` leaves after ``reserve``
    when output plus reserve would not fit: a model served with a small context (``--max-model-len``)
    still starts, its requests keeping room for their input. A context no larger than the reserve is
    left for the settings' own check to refuse."""
    room = context - reserve
    if output + reserve < context or room <= 1:
        return output
    fitted = room // 2
    _LOGGER.warning(
        "KHAI_LLM_MAX_OUTPUT_TOKENS lowered from %d to %d: the model's %d-token context must also hold"
        " KHAI_LLM_CONTEXT_RESERVE_TOKENS (%d) and the request's input",
        output,
        fitted,
        context,
        reserve,
    )
    return fitted


async def resolve_llm_settings(settings: LLMSettings, *, credential: str | None = None) -> LLMSettings:
    """The settings with their effective limits, after one discovery request to the endpoint.

    A configured limit is a ceiling: the limit the endpoint reports for the model replaces it only
    when smaller, and a limit the endpoint does not report stays as configured. A limit that is not
    configured must be reported. When discovery fails and both limits are configured, startup
    continues with them and logs a warning; otherwise the typed failure names the settings to
    configure. No output cap or model is guessed.
    """
    from khai.integrations.llm.discovery import (  # optional: the probe's provider stack
        ModelDiscoveryConfig,
        discover_model_limits,
    )

    missing = [(field, name) for field, name in _LIMIT_SETTINGS if getattr(settings, field) is None]
    try:
        discovered = await discover_model_limits(
            ModelDiscoveryConfig(
                model_name=settings.model_name,
                base_url=settings.base_url,
                api_key_env_var=None if settings.anonymous else settings.api_key_env_var,
                timeout_seconds=settings.timeout_seconds,
                max_response_bytes=settings.max_response_bytes,
                allow_http=settings.allow_http,
            ),
            **({"credential": credential} if credential is not None else {}),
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
    limits["max_output_tokens"] = _fitted_output(
        limits["max_output_tokens"], limits["max_context_tokens"], settings.context_reserve_tokens
    )
    # Dataclass validation checks the effective limits, reserve and compaction summary cap
    # before any model capabilities or agents are constructed.
    return replace(settings, **limits)
