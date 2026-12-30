# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a report shows of a step that KHAI knows nothing about (``khai.harness.cv.report.steps``)."""

import pytest
from workflow_support import lock, step

from khai.core.workflow.files import parse_lock
from khai.harness.cv.report.steps import SHORT, gave_text, in_short, plain

ROWS = {"count": 6, "sample_ids": ["p1"], "training_manifest": {"uri": "file:///rows", "sha256": "a" * 64}}


def shown(value, **rule):
    """What is shown of one output with this rule on its step card."""
    document = lock(step("clean", outputs={"out": {"required": False, **rule}}))
    [found] = parse_lock(document).steps
    return in_short(found, {"out": value})


@pytest.mark.parametrize(
    ("value", "rule", "found"),
    [
        (ROWS, {"format": "khai.selection"}, {"rows": 6}),
        ({**ROWS, "count": 0}, {"format": "khai.selection"}, {"rows": 0}),
        ({"count": 6, "removed": 2}, {"type": "json"}, {"count": 6, "removed": 2}),
        ("two rows", {"type": "string"}, "two rows"),
        (0, {"type": "integer"}, 0),
        (False, {"type": "boolean"}, False),
    ],
)
def test_a_value_is_shown_as_it_is_and_of_rows_only_how_many(value, rule, found):
    assert shown(value, **rule) == {"out": found}


@pytest.mark.parametrize(
    ("value", "rule"),
    [
        ({"uri": "file:///model", "sha256": "a" * 64}, {"format": "model-checkpoint"}),
        ("/khai/work/images", {"format": "folder"}),
        (None, {"type": "string"}),
        ("a" * SHORT, {"type": "string"}),  # with its quotes it is longer
    ],
    ids=["a file", "a folder", "nothing", "a long text"],
)
def test_files_and_long_values_stay_in_the_folder_of_the_step(value, rule):
    assert shown(value, **rule) == {}


def test_the_longest_text_that_is_shown():
    text = "a" * (SHORT - 2)
    assert shown(text, type="string") == {"out": text}


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.123456, "0.123"),
        (999.4, "999"),
        (1000.0, "1,000"),  # and not 1e+03
        (-1234567.8, "-1,234,568"),
        (12345, "12345"),
        (True, "true"),
        (None, "null"),
        ("two\n  lines", "two lines"),
        ([1, "ä"], '[1, "ä"]'),
        ({"a": 1}, '{"a": 1}'),
    ],
)
def test_a_value_in_one_line(value, text):
    assert plain(value) == text


def test_the_outputs_of_a_step_in_one_line():
    assert gave_text({"rows": {"kept": 6, "share": 0.75}, "note": "all\nright"}) == (
        "rows: kept 6, share 0.75; note: all right"
    )
    assert gave_text({"rows": {}}) == "rows: {}"
    assert gave_text({}) == "done"
