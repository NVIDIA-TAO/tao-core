# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The small parts of KHAI's sentences."""

import pytest

from khai.harness.workflow.words import how_many, listed


@pytest.mark.parametrize(
    ("number", "thing", "text"),
    [
        (0, "GPU", "0 GPUs"),
        (1, "GPU", "1 GPU"),
        (2, "GPU", "2 GPUs"),
        (1, "entry", "1 entry"),
        (3, "entry", "3 entries"),
        (1200, "row", "1,200 rows"),
    ],
)
def test_a_number_of_things(number, thing, text):
    assert how_many(number, thing) == text


@pytest.mark.parametrize(
    ("things", "text"),
    [([], "nothing"), (["a"], "a"), (["a", "b"], "a and b"), (iter(["a", 2, "c"]), "a, 2 and c")],
)
def test_a_list_of_things(things, text):
    assert listed(things) == text
