# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Names of container images, and what a worker says of one that it pulls."""

import pytest

from khai.core.contracts.images import ImageState, PullState, is_image, is_pinned, untagged
from khai.core.errors import ValidationError

DIGEST = "@sha256:" + "a" * 64
TOOL = "ghcr.io/team/tool:v1.0"


@pytest.mark.parametrize(
    ("image", "pinned", "bare"),
    [
        (TOOL, False, "ghcr.io/team/tool"),
        ("ubuntu", False, "ubuntu"),
        ("localhost:5000/tool", False, "localhost:5000/tool"),
        ("localhost:5000/tool:1", False, "localhost:5000/tool"),
        ("localhost:5000/tool" + DIGEST, True, "localhost:5000/tool" + DIGEST),
        (TOOL + DIGEST, True, "ghcr.io/team/tool" + DIGEST),
    ],
)
def test_names_of_images(image, pinned, bare):
    assert is_image(image) and is_pinned(image) is pinned and untagged(image) == bare


@pytest.mark.parametrize("text", [None, 5, "", " a", "a b", "-a", "a\n", "a@sha256:12", "a@md5:" + "a" * 32])
def test_what_names_no_image(text):
    assert not is_image(text) and not is_pinned(text)


@pytest.mark.parametrize(
    "state",
    [
        ImageState(image=TOOL, state=PullState.PULLING),
        ImageState(image=TOOL, state=PullState.READY, pinned="ghcr.io/team/tool" + DIGEST),
        ImageState(image=TOOL, state=PullState.FAILED, error="the registry has no such image"),
    ],
)
def test_the_state_of_an_image_round_trips(state):
    assert ImageState.from_dict(state.to_dict()) == state


@pytest.mark.parametrize(
    "fields",
    [
        {"state": PullState.READY},
        {"state": PullState.READY, "pinned": TOOL},
        {"state": PullState.READY, "pinned": "ghcr.io/team/tool" + DIGEST, "error": "why"},
        {"state": PullState.PULLING, "pinned": "ghcr.io/team/tool" + DIGEST},
        {"state": PullState.FAILED},
        {"state": PullState.FAILED, "error": " "},
        {"state": PullState.FAILED, "error": "x" * 2049},
        {"state": PullState.PULLING, "image": "no image"},
    ],
)
def test_a_state_that_contradicts_itself_is_refused(fields):
    with pytest.raises(ValidationError):
        ImageState(**{"image": TOOL, **fields})
