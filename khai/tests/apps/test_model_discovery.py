# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Startup asks the endpoint for the model's limits: configured limits are ceilings that smaller
reported ones lower, and a limit that is not configured must be reported."""

import asyncio
import logging
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.integrations.llm.discovery import DiscoveredModelLimits, ModelDiscoveryConfig

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.bootstrap.llm import VLM_CHECK_PASSED_SECONDS, resolve_llm_settings, vlm_check
from khai.apps.config.compaction import CompactionSettings
from khai.apps.config.llm import DeftModelSettings, LLMSettings
from apps_support import make_config

DISCOVER = "khai.integrations.llm.discovery.discover_model_limits"
ENVIRONMENT = {
    "KHAI_LLM_MODEL": "configured-model",
    "KHAI_LLM_BASE_URL": "https://models.example/v1",
}
DEFAULTS = {"max_context_tokens": 1_000_000, "max_output_tokens": 16384}  # .env.example's
FAILURES = [
    ProviderError("credential_unavailable", "Configured provider credential is unavailable"),
    ProviderError("model_discovery_http_error", "Catalog unavailable", {"status_code": 401}),
    ProviderError("model_discovery_timeout", "Discovery timed out", retryable=True),
    ProviderError("invalid_model_metadata", "Reported token limits must be positive integers"),
    ProviderError("provider_dependency_unavailable", "Install khai[openai] for model discovery"),
    CapabilityError("model_discovery_model_not_found", "Configured model is absent"),
]


def settings(**overrides):
    return LLMSettings(
        model_name="configured-model",
        base_url="https://models.example/v1",
        **overrides,
    )


@pytest.mark.parametrize(
    "environment, expected",
    [
        ({}, (None, None)),
        ({"KHAI_LLM_MAX_CONTEXT_TOKENS": "16000"}, (16000, None)),
        ({"KHAI_LLM_MAX_OUTPUT_TOKENS": "1024"}, (None, 1024)),
    ],
)
def test_absent_environment_limits_remain_unknown_until_startup(environment, expected):
    configured = LLMSettings.from_environment({**ENVIRONMENT, **environment})
    assert (configured.max_context_tokens, configured.max_output_tokens) == expected
    assert configured.context_reserve_tokens == 4096


@pytest.mark.parametrize("field", ["max_context_tokens", "max_output_tokens"])
@pytest.mark.parametrize("invalid", [True, False, 0, -1, "1024", 1.5])
def test_explicit_dataclass_limits_must_be_positive_integers(field, invalid):
    with pytest.raises(ValidationError, match=field):
        settings(**{field: invalid})


@pytest.mark.parametrize("name", ["KHAI_LLM_MAX_CONTEXT_TOKENS", "KHAI_LLM_MAX_OUTPUT_TOKENS"])
@pytest.mark.parametrize("invalid", ["", " ", "0", "-1", "unknown", "1.5"])
def test_explicit_environment_limits_never_trigger_discovery(name, invalid):
    with patch(DISCOVER) as discover, pytest.raises(ValidationError):
        LLMSettings.from_environment({**ENVIRONMENT, name: invalid})
    discover.assert_not_called()


@pytest.mark.parametrize(
    "manual, reported, expected",
    [
        ({}, (16000, 2048), (16000, 2048)),
        ({"max_context_tokens": 12000}, (16000, 2048), (12000, 2048)),
        ({"max_output_tokens": 1024}, (16000, 2048), (16000, 1024)),
        ({"max_output_tokens": 1024}, (16000, None), (16000, 1024)),
        ({"max_context_tokens": 12000}, (None, 2048), (12000, 2048)),
        (DEFAULTS, (16000, 512), (16000, 512)),
        (DEFAULTS, (1_048_576, 8192), (1_000_000, 8192)),
        (DEFAULTS, (1_048_576, 32768), (1_000_000, 16384)),
        (DEFAULTS, (None, None), (1_000_000, 16384)),
    ],
)
def test_each_limit_is_the_smaller_of_the_configured_and_reported_one(manual, reported, expected):
    configured = settings(**manual, api_key_env_var="CUSTOM_MODEL_KEY", timeout_seconds=7)
    result = DiscoveredModelLimits(max_context_tokens=reported[0], max_output_tokens=reported[1])
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result) as discover:
        resolved = asyncio.run(resolve_llm_settings(configured))
    assert (resolved.max_context_tokens, resolved.max_output_tokens) == expected
    assert resolved.context_reserve_tokens == 4096
    assert resolved.model_name == configured.model_name
    assert resolved.base_url == configured.base_url
    discover.assert_awaited_once_with(
        ModelDiscoveryConfig(
            model_name=configured.model_name,
            base_url=configured.base_url,
            api_key_env_var="CUSTOM_MODEL_KEY",
            timeout_seconds=7,
            max_response_bytes=configured.max_response_bytes,
            allow_http=False,
        )
    )


@pytest.mark.parametrize("failure", FAILURES)
def test_failed_discovery_keeps_both_configured_limits_and_warns(failure, caplog):
    configured = settings(**DEFAULTS)
    with patch(DISCOVER, side_effect=failure), caplog.at_level(logging.WARNING, "khai.apps.bootstrap.llm"):
        assert asyncio.run(resolve_llm_settings(configured)) is configured
    assert failure.code in caplog.text
    assert "KHAI_LLM_MAX_CONTEXT_TOKENS and KHAI_LLM_MAX_OUTPUT_TOKENS" in caplog.text


def test_without_a_credential_at_startup_the_configured_limits_stay_and_nothing_is_requested():
    configured = settings(**DEFAULTS)
    with patch.dict("os.environ", {}, clear=True), patch("httpx.AsyncClient") as client:
        assert asyncio.run(resolve_llm_settings(configured)) is configured
    client.assert_not_called()


@pytest.mark.parametrize(
    "manual, reported, missing",
    [
        ({}, (None, None), ("KHAI_LLM_MAX_CONTEXT_TOKENS", "KHAI_LLM_MAX_OUTPUT_TOKENS")),
        ({}, (16000, None), ("KHAI_LLM_MAX_OUTPUT_TOKENS",)),
        ({}, (None, 1024), ("KHAI_LLM_MAX_CONTEXT_TOKENS",)),
        ({"max_context_tokens": 16000}, (None, None), ("KHAI_LLM_MAX_OUTPUT_TOKENS",)),
        ({"max_output_tokens": 1024}, (None, None), ("KHAI_LLM_MAX_CONTEXT_TOKENS",)),
    ],
)
def test_incomplete_metadata_names_only_the_still_missing_settings(manual, reported, missing):
    result = DiscoveredModelLimits(max_context_tokens=reported[0], max_output_tokens=reported[1])
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result), pytest.raises(ValidationError) as caught:
        asyncio.run(resolve_llm_settings(settings(**manual)))
    assert caught.value.code == "missing_llm_setting"
    for name in ("KHAI_LLM_MAX_CONTEXT_TOKENS", "KHAI_LLM_MAX_OUTPUT_TOKENS"):
        assert (name in caught.value.message) == (name in missing)


@pytest.mark.parametrize("context", [4096, 4097])
def test_a_context_no_larger_than_the_reserve_is_refused(context):
    result = DiscoveredModelLimits(max_context_tokens=context, max_output_tokens=1024)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result), pytest.raises(ValidationError):
        asyncio.run(resolve_llm_settings(settings()))


@pytest.mark.parametrize(
    "context, output, fitted", [(5120, 1024, 512), (16000, 16000, 5952), (16384, None, 6144)]
)
def test_an_output_limit_the_context_cannot_hold_is_lowered_to_fit(caplog, context, output, fitted):
    """The default output limit (16384) on a model served with a small context still starts: half of
    what the context leaves after the reserve, with a warning naming the setting."""
    result = DiscoveredModelLimits(max_context_tokens=context, max_output_tokens=output)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result):
        resolved = asyncio.run(resolve_llm_settings(settings(**DEFAULTS)))
    assert (resolved.max_context_tokens, resolved.max_output_tokens) == (context, fitted)
    assert "KHAI_LLM_MAX_OUTPUT_TOKENS lowered" in caplog.text


def test_an_output_limit_that_fits_is_kept(caplog):
    result = DiscoveredModelLimits(max_context_tokens=32768, max_output_tokens=None)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result):
        resolved = asyncio.run(resolve_llm_settings(settings(**DEFAULTS)))
    assert resolved.max_output_tokens == 16384
    assert "lowered" not in caplog.text


def test_explicit_reserve_is_preserved_and_checked_against_discovered_limits():
    result = DiscoveredModelLimits(max_context_tokens=4096, max_output_tokens=1024)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result):
        resolved = asyncio.run(resolve_llm_settings(settings(context_reserve_tokens=0)))
    assert resolved.context_reserve_tokens == 0


def test_discovered_output_limit_lowers_the_default_summary_cap():
    configured = settings(compaction=CompactionSettings())
    result = DiscoveredModelLimits(max_context_tokens=16000, max_output_tokens=512)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result):
        resolved = asyncio.run(resolve_llm_settings(configured))
    assert resolved.max_output_tokens == resolved.compaction.max_output_tokens == 512


def test_discovered_output_limit_refuses_a_configured_summary_cap_above_it():
    configured = settings(compaction=CompactionSettings(max_output_tokens=900))
    result = DiscoveredModelLimits(max_context_tokens=16000, max_output_tokens=512)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result), pytest.raises(ValidationError) as caught:
        asyncio.run(resolve_llm_settings(configured))
    assert caught.value.code == "invalid_compaction_setting"


def test_discovered_output_limit_accepts_equal_default_summary_cap():
    configured = settings(compaction=CompactionSettings())
    result = DiscoveredModelLimits(max_context_tokens=16000, max_output_tokens=1024)
    with patch(DISCOVER, new_callable=AsyncMock, return_value=result):
        resolved = asyncio.run(resolve_llm_settings(configured))
    assert resolved.max_output_tokens == resolved.compaction.max_output_tokens == 1024


@pytest.mark.parametrize("failure", FAILURES)
def test_discovery_errors_preserve_safe_typed_details_and_name_missing_settings(failure):
    with patch(DISCOVER, side_effect=failure), pytest.raises(type(failure)) as caught:
        asyncio.run(resolve_llm_settings(settings(max_context_tokens=16000)))
    assert caught.value.code == failure.code
    assert caught.value.detail == failure.detail
    assert caught.value.info.retryable == failure.info.retryable
    assert "KHAI_LLM_MAX_OUTPUT_TOKENS" in caught.value.message
    assert "KHAI_LLM_MAX_CONTEXT_TOKENS" not in caught.value.message


def test_cancelled_discovery_propagates_without_opening_application_resources(tmp_path):
    config = replace(make_config(tmp_path), llm=settings())
    with patch(DISCOVER, side_effect=asyncio.CancelledError), patch(
        "khai.apps.bootstrap.factory.SQLiteAgentStore.open", new_callable=AsyncMock
    ) as open_store, pytest.raises(asyncio.CancelledError):
        asyncio.run(ApplicationFactory(config).open())
    open_store.assert_not_awaited()


def test_failed_discovery_does_not_open_application_resources(tmp_path):
    config = replace(make_config(tmp_path), llm=settings())
    with patch(DISCOVER, return_value=DiscoveredModelLimits()), patch(
        "khai.apps.bootstrap.factory.SQLiteAgentStore.open", new_callable=AsyncMock
    ) as open_store, pytest.raises(ValidationError):
        asyncio.run(ApplicationFactory(config).open())
    open_store.assert_not_awaited()


def test_factory_binds_resolved_limits_and_exposes_effective_configuration(tmp_path):
    configured = settings(max_output_tokens=512)
    config = replace(make_config(tmp_path), llm=configured)
    result = DiscoveredModelLimits(max_context_tokens=16000)
    with patch(DISCOVER, return_value=result) as discover:
        application = asyncio.run(ApplicationFactory(config).open())
    try:
        discover.assert_awaited_once()
        assert application.config.llm.max_context_tokens == 16000
        assert application.config.llm.max_output_tokens == 512
        assert application.config.llm.context_reserve_tokens == 4096
        assert config.llm.max_context_tokens is None
        definition = application.chat._agent.definition
        assert definition.model.max_output_tokens == 512
        assert definition.limits.max_context_tokens == 16000
        assert definition.limits.context_reserve_tokens == 4096
    finally:
        asyncio.run(application.close_resources())


# The check of a VLM model a plan's request chooses (``vlm_check``).

CHECK = "khai.integrations.llm.discovery.check_responses_model"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_the_vlm_check_asks_the_gateways_endpoint_with_its_key_and_remembers_a_model_that_passed():
    clock = Clock()
    check = vlm_check(settings(deft=DeftModelSettings(model="user-vlm", base_url="https://models.example/v1", api_key_set=True), timeout_seconds=7), clock)
    with patch(CHECK, new_callable=AsyncMock) as probe:
        check("user-vlm", "https://models.example/v1")
        check("user-vlm", "https://models.example/v1/")  # remembered: no second request
        clock.now += VLM_CHECK_PASSED_SECONDS
        check("user-vlm", "https://models.example/v1")  # remembered no longer
    assert probe.await_count == 2
    sent = probe.await_args.args[0]
    assert sent == ModelDiscoveryConfig(
        model_name="user-vlm",
        base_url="https://models.example/v1",
        api_key_env_var="KHAI_DEFT_API_KEY",
        timeout_seconds=7,
        max_response_bytes=settings().max_response_bytes,
    )


def test_a_vlm_model_that_fails_its_check_raises_the_failure_and_is_checked_again(caplog):
    check = vlm_check(settings(deft=DeftModelSettings(model="x", base_url="https://models.example/v1")), Clock())
    failure = CapabilityError("vlm_model_not_found", "https://models.example/v1 serves no model 'x'")
    with patch(CHECK, new_callable=AsyncMock, side_effect=failure) as probe, caplog.at_level(logging.WARNING):
        for _ in range(2):
            with pytest.raises(CapabilityError) as caught:
                check("x", "https://models.example/v1")
            assert caught.value is failure
    assert probe.await_count == 2
    assert "vlm_model_not_found" in caplog.text


@pytest.mark.parametrize("keyed", [True, False])
def test_astra_accepts_only_the_deft_endpoint_model_and_key(keyed):
    profile = DeftModelSettings(model="vision", base_url="https://deft.example/v1", api_key_set=keyed)
    check = vlm_check(settings(deft=profile), Clock())
    with patch(CHECK, new_callable=AsyncMock) as probe:
        for model, url in [("other", profile.base_url), (profile.model, "https://chat.example/v1")]:
            with pytest.raises(CapabilityError) as error:
                check(model, url)
            assert error.value.code == "vlm_endpoint_unknown"
        probe.assert_not_awaited()
        check(profile.model, profile.base_url + "/")
        config = probe.await_args.args[0]
        assert config.api_key_env_var == ("KHAI_DEFT_API_KEY" if keyed else None)
