# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model metadata ``sources``: where a model's base weights and starting checkpoint come from."""

import pytest

from khai.core.cv.schema.packs import ModelSources

WEIGHTS = {
    "config": "model.snapshot",
    "variant": "model.variant",
    "variants": {"siglip2-base-patch16-224": "hf://google/siglip2-base-patch16-224@main"},
}


def test_ngc_and_hugging_face_sources_are_accepted():
    for source in ("ngc://nvidia/tao/siglip2_pas:v2.0", "ngc://nvidia/model:1.0", "hf://org/repo@refs/pr/1"):
        ModelSources.check({"weights": WEIGHTS, "checkpoint": {"source": source, "file": "model.pth"}})


@pytest.mark.parametrize(
    "sources",
    [
        {"checkpoint": {"source": "s3://bucket/model.pth"}},
        {"checkpoint": {"source": "hf://org/repo"}},  # no revision
        {"checkpoint": {"source": "ngc://nvidia/tao/model"}},  # no version
        {"weights": {**WEIGHTS, "variants": {}}},
        {"weights": {**WEIGHTS, "config": "model..snapshot"}},
        {"checkpoint": {"source": "ngc://nvidia/m:1"}, "extra": 1},
    ],
)
def test_malformed_sources_are_refused(sources):
    with pytest.raises(ValueError):
        ModelSources.check(sources)
