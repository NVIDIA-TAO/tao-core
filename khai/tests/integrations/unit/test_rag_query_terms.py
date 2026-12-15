# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from khai.integrations.knowledge.index import MAX_QUERY_TERMS, _terms


def test_a_paragraph_query_keeps_its_first_distinct_terms():
    words = [f"w{n}" for n in range(MAX_QUERY_TERMS + 40)]
    query = _terms(" ".join(words + words[:10]))
    assert query.split(" OR ") == [f'"{w}"' for w in words[:MAX_QUERY_TERMS]]


def test_terms_are_literal_and_an_empty_query_has_none():
    assert _terms('cats AND "dogs" NEAR(x)') == '"cats" OR "and" OR "dogs" OR "near" OR "x"'
    assert _terms("  ...  ") is None
