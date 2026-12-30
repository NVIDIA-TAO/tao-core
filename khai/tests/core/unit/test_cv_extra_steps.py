# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request says about steps of the site's own skills (``extra_steps``)."""

import pytest

from khai.core.cv.request import normalize

REQUEST = {
    "schema_version": 1,
    "workflow": "deft",
    "deft": {"iterations": 2},
    "task": "segmentation.semantic.v1",
    "data": {"proxy": "/v", "mining_pool": "/p"},
}
CHECK = {"uses": "label-check", "purpose": "Check the captions of the mined rows"}


def with_steps(*steps):
    """The canonical form of a request with these steps."""
    return normalize({**REQUEST, "extra_steps": list(steps)})


def test_a_step_keeps_what_the_request_gives_and_nothing_else():
    given = [CHECK, {"uses": "words/count", "purpose": "Count", "settings": {"least": 0.3, "of": {"a": [1]}}}]
    canonical = with_steps(*given)
    assert canonical["extra_steps"] == given
    assert normalize(canonical) == canonical


@pytest.mark.parametrize("steps", [None, []])
def test_a_request_without_such_a_step_has_no_such_block(steps):
    """An empty list is how a change of a plan takes all of them out."""
    assert "extra_steps" not in normalize({**REQUEST, "extra_steps": steps})
    assert "extra_steps" not in normalize(REQUEST)


@pytest.mark.parametrize(
    "steps, text",
    [
        ([{"uses": "label-check"}], "purpose"),
        ([{**CHECK, "purpose": ""}], "purpose"),
        ([{**CHECK, "purpose": "x" * 501}], "purpose"),
        ([{"purpose": "Check"}], "uses"),
        ([{**CHECK, "after": "mine"}], "after"),
        ([{**CHECK, "settings": [1]}], "settings"),
        ([CHECK, {**CHECK, "purpose": "Again"}], "extra_steps must name each step once"),
    ],
)
def test_a_wrong_step_is_refused(steps, text):
    with pytest.raises(ValueError, match=text):
        with_steps(*steps)
