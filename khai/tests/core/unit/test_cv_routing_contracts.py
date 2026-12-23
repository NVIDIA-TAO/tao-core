# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No decision answers among the run files (the routing contract is its gear's own)."""

from khai.core.cv.runs import FILES


def test_decision_answers_are_not_run_files():
    assert not [path for path in FILES if "answers" in path]
