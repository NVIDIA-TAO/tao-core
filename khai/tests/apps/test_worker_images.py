# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A worker starts the images that this gateway uses without any setting."""

import json
from pathlib import Path

import khai.apps.config
from khai.integrations.compute.workers.settings import KHAI_IMAGES, untagged


def test_every_worker_may_start_khais_own_images_and_no_others():
    config = json.loads((Path(khai.apps.config.__file__).parent / "khai-cv.json").read_text())
    images = config["data_gear"]["execution"]["images"].values()
    assert sorted(untagged(image).partition("@")[0] for image in images) == sorted(KHAI_IMAGES)
