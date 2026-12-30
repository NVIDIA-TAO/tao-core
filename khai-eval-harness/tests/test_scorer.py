# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scorer on a gallery small enough to rank by hand."""

import math

import pytest

from khai_eval.errors import GraderError
from khai_eval.scorer import per_query, score


def image(name, attributes, accessories=(), dataset="A"):
    return {"sample_id": name, "dataset": dataset, "role": "gallery", "query_type": "easy", "caption": name,
            "image_attr_values": attributes, "image_accessory_ids": list(accessories),
            "text_attr_values": attributes, "text_accessory_ids": []}


def query(name, attributes, accessories=(), dataset="A", caption=None):
    return {"sample_id": name, "dataset": dataset, "role": "query", "query_type": "easy",
            "caption": caption or name, "text_attr_values": attributes, "text_accessory_ids": list(accessories),
            "image_attr_values": [9, 9], "image_accessory_ids": []}


def at(degrees):
    return [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]


# Seen from a query at 0 degrees, the ranking is a, b, c, d.
IMAGES = [image("a", [1, 1]), image("b", [1, 2], [5]), image("c", [2, 2]), image("d", [1, 3], [5, 6])]
PLACES = {"a": at(10), "b": at(20), "c": at(30), "d": at(40)}


def one(asked, **more):
    return per_query([*IMAGES, asked], {**PLACES, asked["sample_id"]: at(0), **more})


def test_average_precision_counts_every_relevant_image():
    # Relevant: a, b, d at ranks 1, 2, 4. The -1 means "the caption does not say".
    assert one(query("q", [1, -1]))["q"] == (pytest.approx((1 + 1 + 3 / 4) / 3), True, True)


def test_accessories_must_all_be_on_the_image_and_zero_is_padding():
    assert one(query("q", [1, -1], [5, 0]))["q"] == (pytest.approx((1 / 2 + 2 / 4) / 2), False, True)
    assert one(query("q", [1, -1], [5, 6]))["q"] == (pytest.approx(1 / 4), False, True)


def test_a_query_without_a_relevant_image_is_left_out():
    assert one(query("q", [7, 7])) == {}
    with pytest.raises(GraderError, match="no query"):
        score([*IMAGES, query("q", [7, 7])], {**PLACES, "q": at(0)})


def test_rows_with_one_caption_are_one_query_with_all_their_images():
    rows = [*IMAGES, query("q1", [1, 1], caption="same"), query("q2", [2, 2], caption="same")]
    found = per_query(rows, {**PLACES, "q1": at(0), "q2": at(90)})
    assert found == {"q1": (pytest.approx((1 + 2 / 3) / 2), True, True)}  # a and c, ranked for q1


def test_a_query_never_ranks_another_dataset():
    rows = [*IMAGES, image("x", [1, 1], dataset="B"), query("q", [1, 1])]
    assert per_query(rows, {**PLACES, "x": at(0), "q": at(0)})["q"][0] == 1.0


def test_equal_scores_are_ordered_by_sample_id_not_by_file_order():
    rows = [image("z", [1, 1]), image("y", [2, 2]), query("q", [1, 1])]
    assert per_query(rows, {"z": at(5), "y": at(5), "q": at(0)})["q"] == (0.5, False, True)


def test_a_row_does_not_find_itself():
    rows = [{**image("self", [1, 1]), "role": "both"}, image("other", [1, 1])]
    assert per_query(rows, {"self": at(0), "other": at(50)})["self"][0] == 1.0
    assert per_query(rows[:1], {"self": at(0)}) == {}


@pytest.mark.parametrize("bad, message", [
    (None, "no embedding"), ([0.0, 0.0], "zero or not finite"), ([float("nan"), 1.0], "zero or not finite"),
    ([1.0, 0.0, 0.0], "one length"), ("text", "number vectors"),
])
def test_a_broken_embedding_is_an_error_not_a_low_score(bad, message):
    places = {**PLACES, "q": at(0), "c": bad}
    if bad is None:
        del places["c"]
    with pytest.raises(GraderError, match=message):
        score([*IMAGES, query("q", [1, 1])], places)
