# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the workflow engine's tests."""

import pytest
from container_support import benches


@pytest.fixture
def bench(tmp_path):
    """Makes benches (``container_support.Bench``) with one worker unless told otherwise, and closes them
    after the test."""
    with benches(tmp_path) as make:
        yield make
