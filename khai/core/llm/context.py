# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Passive whole-request token-counting boundary; tokenizer implementations are injected."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.llm import LLMRequest


@runtime_checkable
class TokenCounter(Protocol):
    """Count the explicitly configured model's complete input encoding.

    Include instruction/message framing, tool and response schemas and supported
    replay/image content. Reject unsupported encodings instead of guessing a
    character ratio, choosing another tokenizer/template or downloading resources.
    Count input tokens only; the caller reserves output/safety capacity separately.
    """

    def count(self, request: LLMRequest) -> int:
        """Return a positive count or a safe typed error without a model/network call."""
        ...
