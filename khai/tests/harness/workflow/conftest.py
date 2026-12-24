# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the workflow engine's tests."""

import pytest
from container_support import Bench, Machine, fast_folder
from workflow_support import RTX


@pytest.fixture
def bench(tmp_path):
    """Makes benches (``container_support.Bench``) with one worker unless told otherwise, and closes them
    after the test."""
    opened = []

    def make(*machines, **options):
        folder, clean = fast_folder(tmp_path)
        opened.append((Bench(folder, *(machines or (Machine("w1", RTX),)), **options), clean))
        return opened[-1][0]

    yield make
    for one, clean in opened:
        one.close()
        clean()
