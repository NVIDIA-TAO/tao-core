# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SDG profile (``/model sdg``): the image generator and PAS verifier a DEFT round generates synthetic
data with, read from ``KHAI_SDG_*``, and their keys: scoped to their URLs when a profile is bound,
published to the gateway's worker listener, and kept for the plans that were approved with them."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from khai.apps.bootstrap.profiles import PlanProfiles, credential_name
from khai.apps.config.llm import LLMSettings, SdgSettings
from khai.core.errors import ValidationError

GENERATOR, VERIFIER = "http://127.0.0.1:8091/v1", "https://pas.example/v1"
OTHER_VERIFIER = "https://other.example/v1"
SDG = {
    "KHAI_SDG_BASE_URL": GENERATOR,
    "KHAI_SDG_MODEL": "Tongyi-MAI/Z-Image-Turbo",
    "KHAI_SDG_API_KEY": "",
    "KHAI_SDG_VERIFIER_BASE_URL": VERIFIER,
    "KHAI_SDG_VERIFIER_API_KEY": "verifier-key",
}
LLM = {"KHAI_LLM_MODEL": "chat", "KHAI_LLM_BASE_URL": "http://chat/v1", "KHAI_LLM_API_KEY": ""}


@pytest.fixture
def profiles(tmp_path):
    """The model profiles of a gateway in ``tmp_path``, with an environment of their own."""
    with patch.dict(os.environ):
        yield open_profiles(tmp_path)


def open_profiles(folder):
    profiles = PlanProfiles(SimpleNamespace(path=folder / "config.yaml"))
    profiles.listener = SimpleNamespace(credentials=frozenset())
    return profiles


def use(profiles, user):
    """The gateway goes on with these settings of the user; its model settings, bound to them."""
    user = {**LLM, **user}
    bound = profiles.bind(LLMSettings.from_environment(user))
    profiles.publish_credentials(bound, user, profiles.archive_credentials(bound, user))
    return bound


def published(profiles):
    """The key of each service that the gateway gives to workers, by the name of its environment variable."""
    return {name: os.environ[name] for name in profiles.listener.credentials}


def test_no_sdg_endpoint_is_no_profile():
    assert SdgSettings.from_environment({}) is None
    assert SdgSettings.from_environment({key: " " for key in SDG}) is None
    assert LLMSettings.from_environment(LLM).sdg is None


def test_the_profile_names_each_service_and_only_the_keys_it_has():
    sdg = SdgSettings.from_environment(SDG)

    assert sdg.method_params() == {
        "generator": {"base_url": GENERATOR, "model": "Tongyi-MAI/Z-Image-Turbo"},
        "verifier": {"base_url": VERIFIER, "api_key_env": "KHAI_SDG_VERIFIER_API_KEY"},
    }
    assert sdg.credentials() == {"KHAI_SDG_VERIFIER_API_KEY": VERIFIER}
    assert LLMSettings.from_environment({**LLM, **SDG}).sdg == sdg


def test_a_verifier_with_a_model_is_a_chat_vlm_the_generate_job_asks_for_the_attributes():
    sdg = SdgSettings.from_environment({**SDG, "KHAI_SDG_VERIFIER_MODEL": " azure/openai/gpt-6-astra "})

    assert sdg.method_params()["verifier"] == {
        "base_url": VERIFIER,
        "model": "azure/openai/gpt-6-astra",
        "api_key_env": "KHAI_SDG_VERIFIER_API_KEY",
    }


@pytest.mark.parametrize("missing", ["KHAI_SDG_BASE_URL", "KHAI_SDG_MODEL", "KHAI_SDG_VERIFIER_BASE_URL"])
def test_a_partial_profile_is_refused_saying_what_to_set(missing):
    with pytest.raises(ValidationError, match="/model sdg") as refused:
        SdgSettings.from_environment({**SDG, missing: ""})
    assert refused.value.code == "missing_llm_setting"


@pytest.mark.parametrize("url", ["ftp://images", "http://user@images/v1", "http://images/v1?key=1"])
def test_an_endpoint_that_is_not_a_plain_http_url_is_refused(url):
    with pytest.raises(ValidationError) as refused:
        SdgSettings.from_environment({**SDG, "KHAI_SDG_BASE_URL": url})
    assert refused.value.code == "invalid_llm_setting"


def test_a_bound_profile_scopes_each_key_to_its_url_and_publishes_only_the_keys_set(profiles):
    bound = use(profiles, SDG)

    generator, verifier = credential_name("SDG", GENERATOR), credential_name("SDG", VERIFIER)
    assert (bound.sdg.generator.api_key_env_var, bound.sdg.verifier.api_key_env_var) == (generator, verifier)
    assert (os.environ[generator], os.environ[verifier]) == ("", "verifier-key")
    assert bound.sdg.credentials() == {verifier: VERIFIER}
    # the generator has no key: the worker listener hands workers the verifier's only
    assert published(profiles) == {verifier: "verifier-key"}


def test_the_key_of_an_earlier_service_stays_for_the_plans_that_were_approved_with_it(profiles, tmp_path):
    use(profiles, SDG)
    later = {
        **SDG,
        "KHAI_SDG_VERIFIER_BASE_URL": OTHER_VERIFIER,
        "KHAI_SDG_VERIFIER_API_KEY": "other-key",
    }
    bound = use(profiles, later)

    old, new = credential_name("SDG", VERIFIER), credential_name("SDG", OTHER_VERIFIER)
    assert bound.sdg.credentials() == {new: OTHER_VERIFIER}  # what a new plan gets
    assert published(profiles) == {old: "verifier-key", new: "other-key"}

    del os.environ[old], os.environ[new]  # the gateway starts again, in another process
    restarted = open_profiles(tmp_path)
    use(restarted, later)
    assert published(restarted) == {old: "verifier-key", new: "other-key"}


def test_removing_the_services_forgets_all_their_keys(profiles):
    """Also on a gateway without a DEFT profile."""
    use(profiles, SDG)
    use(profiles, {**SDG, "KHAI_SDG_VERIFIER_BASE_URL": OTHER_VERIFIER})
    assert "verifier-key" in profiles.file.read_text()

    assert use(profiles, {}).sdg is None
    assert published(profiles) == {}
    assert not [name for name in os.environ if name.startswith("KHAI_SDG_KEY_")]
    assert "verifier-key" not in profiles.file.read_text()
