# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gap analysis methods that ask the vision model (``VLM_GAP_METHODS``: astra_attribute, astra_discover)
get the endpoint of the DEFT profile pinned alike, and read the same vocabulary."""

from types import SimpleNamespace

import pytest

from khai.core.cv.defaults import load
from khai.harness.cv.context import VISION_MODEL, VLM_GAP_METHODS
from khai.harness.cv.methods import VOCABULARY_METHODS, called_servers, pin_vlm

PROFILE = {"model": "deft-vlm", "base_url": "https://vlm.example/v1", "api_key_env": "KHAI_DEFT_KEY"}


def context(profile=PROFILE):
    return SimpleNamespace(defaults=load(), vlm_endpoint=profile)


@pytest.mark.parametrize("name", ["astra_attribute", "astra_discover"])
def test_the_deft_profile_is_pinned_into_either_astra_method_and_its_values_kept(name):
    methods = {"gap_analysis": {"name": name, "params": {"workers": 3}}}
    assert pin_vlm(context(), methods) == PROFILE
    assert methods["gap_analysis"] == {"name": name, "params": {"workers": 3, **PROFILE}}
    assert type(methods["gap_analysis"]["name"]) is str
    assert set(called_servers("gap_analysis", methods["gap_analysis"]["params"])) == {VISION_MODEL}


def test_without_a_gateway_profile_astra_discover_pins_its_own_defaults_endpoint():
    methods = {"gap_analysis": {"name": "astra_discover"}}
    pinned = pin_vlm(context(None), methods)
    assert pinned["model"] == load()["methods"]["gap_analysis"]["astra_discover"]["model"]
    assert methods["gap_analysis"]["params"]["base_url"] == pinned["base_url"]


def test_a_gap_analysis_without_a_vlm_is_left_alone():
    methods = {"gap_analysis": {"name": "task_metrics"}}
    pin_vlm(context(), methods)
    assert methods == {"gap_analysis": {"name": "task_metrics"}}


def test_both_astra_methods_read_the_vocabulary_of_the_data_set():
    assert set(VLM_GAP_METHODS) == {"astra_attribute", "astra_discover"}
    assert set(VLM_GAP_METHODS) < set(VOCABULARY_METHODS)
