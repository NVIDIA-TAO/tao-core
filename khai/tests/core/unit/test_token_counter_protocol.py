# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared request counting remains an injected passive protocol."""

from khai.core.llm.context import TokenCounter


def test_counter_protocol_is_structural_without_optional_provider_imports():
    class Counter:
        def count(self, request):
            return 10

    assert isinstance(Counter(), TokenCounter)
    assert not isinstance(object(), TokenCounter)
