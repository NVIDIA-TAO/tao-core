# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A workflow build against the real gear steps: an unbuilt step fails naming it (needs every gear)."""

import pytest
from cv_support import mgd_fixture
from test_cv_runner_workflow_steps import deft

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError
from khai.harness.cv.runner import gears
from khai.harness.cv.runner.gears import BoundRunner


def test_building_a_workflow_with_an_unbuilt_step_fails_naming_it(monkeypatch, tmp_path):
    runner, binding, inputs = mgd_fixture(tmp_path)
    try:
        monkeypatch.delitem(gears.steps(), "mine")
        with pytest.raises(KhaiError) as raised:
            deft(BoundRunner(runner, binding), inputs)
        assert raised.value.code == ErrorCode.NOT_IMPLEMENTED
        assert "mine" in str(raised.value)
    finally:
        runner.close()
