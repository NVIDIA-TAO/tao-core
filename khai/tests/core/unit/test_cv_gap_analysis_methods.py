# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gap_analysis method params (``schema/methods/gap_analysis.py``) over their deployment defaults:
astra_discover."""

import pytest

from khai.core.cv.defaults import load, method_params, with_methods
from khai.core.cv.schema.methods.gap_analysis import PARAMS, AstraDiscover
from khai.core.cv.vocab import Method, Module


def test_astra_discover_is_a_gap_analysis_method_with_valid_defaults():
    params = method_params(Module.GAP_ANALYSIS, Method.ASTRA_DISCOVER)
    AstraDiscover.check(params)
    assert PARAMS[Method.ASTRA_DISCOVER] is AstraDiscover
    assert (params["min_types"] <= params["max_types"], params["show_label_hints"]) == (True, False)
    # the same VLM endpoint as astra_attribute's: one DEFT profile serves both
    astra = method_params(Module.GAP_ANALYSIS, Method.ASTRA_ATTRIBUTE)
    assert {key: params[key] for key in ("model", "base_url", "api_key_env")} == {
        key: astra[key] for key in ("model", "base_url", "api_key_env")}


def test_a_request_chooses_astra_discover_and_overrides_its_values():
    methods = {Module.GAP_ANALYSIS: {"name": Method.ASTRA_DISCOVER, "params": {"samples": 1200}}}
    gap = with_methods(load(), methods)["methods"]["gap_analysis"]
    discover = gap["astra_discover"]
    assert (gap["default"], discover["samples"], discover["min_types"]) == ("astra_discover", 1200, 4)


@pytest.mark.parametrize(
    "change", [{"samples": 0}, {"label_share_for_review": 1.5}, {"text_max_output_tokens": 0}]
)
def test_invalid_astra_discover_values_are_refused(change):
    with pytest.raises(ValueError):
        AstraDiscover.check({**method_params(Module.GAP_ANALYSIS, Method.ASTRA_DISCOVER), **change})
