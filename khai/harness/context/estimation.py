# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free, model-independent sizing for approximate context budgets."""

import json
import math
import re
from typing import Any

from khai.core.contracts.llm import LLMRequest
from khai.core.errors import CapabilityError, ValidationError

# Unicode words, digit runs, underscores, punctuation and whitespace remain separate.
_PARTS = re.compile(r"[^\W\d_]+|\d+|_+|[^\w\s]+|\s+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+")


class EstimatedTokenCounter:
    """Estimate model-facing text with a small explicit framing allowance.

    Text sizing covers instructions, messages, tool schemas/calls/results and the
    response schema. It excludes local request IDs, model controls and unused wire
    metadata. Three tokens per message follows the public LangChain counting convention.
    A three-token reply prefix and extra tool/schema framing
    is an explicit approximate allowance, not an assertion about a provider template.

    This is neither a tokenizer nor a guaranteed upper bound. It is a local harness
    sizing option, separate from core's model-qualified TokenCounter contract.
    It performs no I/O, downloads, model lookup, calibration or content logging.
    """

    algorithm = "model-content-lexical-v2"

    def count(self, request: LLMRequest) -> int:
        """Return a positive rough input-token estimate without selecting a model."""
        if not isinstance(request, LLMRequest):
            raise ValidationError("invalid_model_request", "Expected LLMRequest")
        if any(message.images or message.continuation is not None for message in request.messages):
            raise CapabilityError(
                "unsupported_token_estimation",
                "Images and provider continuation require a compatible supplied counter",
            )
        try:
            texts, framing = _model_input(request)
            return framing + sum(_text_tokens(text) for text in texts)
        except UnicodeEncodeError:
            raise ValidationError(
                "invalid_model_request", "Token estimation requires valid UTF-8 text"
            ) from None


def _text_tokens(text: str) -> int:
    """Estimate text density with public-tokenizer-checked, model-independent rules.

    ASCII words use a four-character baseline with a token per word/camel segment.
    Digits count individually, as in the benchmark's public tokenizers. Other text
    retains a UTF-8 byte allowance. No text is normalized or changed for the model.
    See docs/token-estimation.md for reference data, tradeoffs and reproduction.
    """
    text.encode("utf-8")  # Reject invalid Unicode even in a whitespace-only segment.
    total = 0.0
    for match in _PARTS.finditer(text):
        part = match.group()
        if part.isascii() and part.isalpha():
            total += sum(max(1, len(piece) / 4) for piece in _CAMEL.findall(part))
        elif part.isdecimal():
            total += len(part)
        elif part.isspace():
            # Leading spaces commonly merge with a word; retain line/indent allowance.
            total += part.count("\n") + max(0, len(part) - part.count("\n") - 1) / 4
        elif part.isascii():
            total += max(1, len(part) / 2)
        else:
            total += len(part.encode("utf-8")) / 3
    return math.ceil(total)


def _json_text(value: Any, *, ascii_escapes: bool = False) -> str:
    """Serialize model-facing JSON, rejecting invalid Unicode before escaping it."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    text.encode("utf-8")
    if ascii_escapes:
        return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text


def _model_input(request: LLMRequest) -> tuple[tuple[str, ...], int]:
    """Project semantic input pieces without treating HTTP/control JSON as tokens.

    Tool argument/result JSON follows the existing text-adapter representation,
    including its ASCII escaping. Result wire metadata remains included because
    that adapter sends it as model-visible content. Other providers can frame these
    pieces differently; the projection is an estimate, not a replacement serializer.
    """
    texts: list[str] = []
    framing = 3 + 3 * len(request.messages)
    for message in request.messages:
        texts.append(message.role.value)
        if message.tool_result is None:
            texts.append(message.content)
        else:
            texts.append(
                _json_text(
                    {"ok": message.tool_result.ok, "result": message.tool_result.to_dict()},
                    ascii_escapes=True,
                )
            )
        if message.tool_call_id is not None:
            texts.append(message.tool_call_id)
        for call in message.tool_calls:
            framing += 3  # Function-call wrapper beyond the name, ID and arguments.
            arguments = (
                call.raw_arguments
                if call.arguments is None
                else _json_text(call.to_dict()["arguments"], ascii_escapes=True)
            )
            assert arguments is not None  # ToolCall validates malformed/raw argument pairing.
            texts.extend((call.call_id, call.name, arguments))
    for tool in request.tools:
        framing += 6  # Function-definition wrapper beyond its model-visible fields.
        texts.extend((tool.name, tool.description, _json_text(tool.to_dict()["input_schema"])))
    if request.response_schema is not None:
        framing += 6  # Structured-output wrapper; provider-specific names are not inferred.
        texts.append(_json_text(request.to_dict()["response_schema"]))
    return tuple(texts), framing
