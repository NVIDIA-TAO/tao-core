# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both gap-analysis methods that call Astra's VLM (``VLM_GAP_METHODS``: astra_attribute, astra_discover) get
the DEFT profile's endpoint pinned, checked from inside the containers and guarded against a changed profile
alike."""

from types import SimpleNamespace

import pytest

from khai.core.cv.defaults import load
from khai.core.errors import ValidationError
from khai.harness.cv.gear_session import VLM_GAP_METHODS, GearSite, astra_endpoint, pin_vlm

PROFILE = {"model": "deft-vlm", "base_url": "https://vlm.example/v1", "api_key_env": "KHAI_DEFT_KEY"}


def context(profile=PROFILE):
    return SimpleNamespace(defaults=load(), vlm_endpoint=profile)


@pytest.mark.parametrize("name", ["astra_attribute", "astra_discover"])
def test_the_deft_profile_is_pinned_into_either_astra_method_and_its_values_kept(name):
    methods = {"gap_analysis": {"name": name, "params": {"workers": 3}}}
    assert pin_vlm(context(), methods) == PROFILE
    assert methods["gap_analysis"] == {"name": name, "params": {"workers": 3, **PROFILE}}


def test_without_a_gateway_profile_astra_discover_pins_its_own_defaults_endpoint():
    methods = {"gap_analysis": {"name": "astra_discover"}}
    pinned = pin_vlm(context(None), methods)
    assert pinned["model"] == load()["methods"]["gap_analysis"]["astra_discover"]["model"]
    assert methods["gap_analysis"]["params"]["base_url"] == pinned["base_url"]


def test_a_gap_analysis_without_a_vlm_is_left_alone():
    methods = {"gap_analysis": {"name": "task_metrics"}}
    pin_vlm(context(), methods)
    assert methods == {"gap_analysis": {"name": "task_metrics"}}
    assert astra_endpoint(load(), methods) is None


def test_the_containers_check_the_endpoint_of_either_astra_method():
    discover = astra_endpoint(load(), {"gap_analysis": {"name": "astra_discover", "params": PROFILE}})
    assert discover == PROFILE
    unverified = {"gap_analysis": {"name": "astra_attribute", "params": {"verify": False}}}
    assert astra_endpoint(load(), unverified) is None   # as before: Astra without its VLM checks needs none
    assert set(VLM_GAP_METHODS) == {"astra_attribute", "astra_discover"}


@pytest.mark.parametrize("name", ["astra_attribute", "astra_discover"])
def test_a_saved_job_of_either_astra_method_on_another_deft_profile_is_refused(name):
    site = SimpleNamespace(context=context(), credentials={})
    old = {"gap_analysis": {"name": name, "params": {**PROFILE, "model": "old"}}}
    request = {"payload": {"options": {"methods": old}}}
    with pytest.raises(ValidationError) as refused:
        GearSite._credentials(site, request)
    assert refused.value.code == "deft_profile_changed"
    same = {"payload": {"options": {"methods": {"gap_analysis": {"name": name, "params": dict(PROFILE)}}}}}
    assert GearSite._credentials(site, same) == ()
