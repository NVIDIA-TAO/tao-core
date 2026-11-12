# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit local tokenizer adapter; no model downloads or heuristic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.contracts.llm import LLMRequest, ModelRef
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.integrations.llm.openai import OutputTokenParameter, _request_payload


@dataclass(frozen=True, kw_only=True)
class LocalTokenizerConfig:
    """A model binding and operator-qualified local tokenizer/template artifacts."""

    model: ModelRef
    tokenizer_path: Path
    chat_template_path: Path

    def __post_init__(self) -> None:
        if not isinstance(self.model, ModelRef):
            raise ValidationError("invalid_tokenizer_config", "Expected an explicit model binding")
        if not isinstance(self.tokenizer_path, Path) or not isinstance(self.chat_template_path, Path):
            raise ValidationError(
                "invalid_tokenizer_config", "Tokenizer and template paths must be explicit"
            )


class HuggingFaceTokenCounter:
    """Count complete requests using explicitly loaded local model artifacts.

    The application must qualify the tokenizer and template against its serving
    endpoint. Counting a configured template does not prove an arbitrary server
    uses the same framing. Images and opaque replay are deliberately unsupported.
    """

    def __init__(
        self, config: LocalTokenizerConfig, tokenizer: Any, template: str, variables: set[str]
    ) -> None:
        self._config = config
        self._tokenizer = tokenizer
        self._template = template
        self._variables = frozenset(variables)

    @classmethod
    def load(cls, config: LocalTokenizerConfig) -> HuggingFaceTokenCounter:
        """Load local files only; imports and constructors do no implicit work."""
        if not isinstance(config, LocalTokenizerConfig):
            raise ValidationError("invalid_tokenizer_config", "Expected LocalTokenizerConfig")
        failure = None
        try:
            from jinja2 import Environment, meta
            from transformers import AutoTokenizer
        except ImportError:
            failure = ProviderError(
                "tokenizer_dependency_unavailable", "Install the local tokenizer extra"
            )
        if failure is not None:
            raise failure
        try:
            if not config.tokenizer_path.is_dir() or not config.chat_template_path.is_file():
                raise ValueError("Missing local artifacts")
            template = config.chat_template_path.read_text(encoding="utf-8")
            variables = meta.find_undeclared_variables(Environment().parse(template))
            if not template.strip() or "messages" not in variables:
                raise ValueError("Template must frame messages")
            tokenizer = AutoTokenizer.from_pretrained(
                str(config.tokenizer_path), local_files_only=True, trust_remote_code=False
            )
        except Exception:
            failure = ProviderError(
                "tokenizer_load_failed", "Configured local tokenizer or template is invalid"
            )
        if failure is not None:
            raise failure
        return cls(config, tokenizer, template, variables)

    def count(self, request: LLMRequest) -> int:
        """Count framed input, tools and response schema, or reject unsupported input."""
        if not isinstance(request, LLMRequest):
            raise ValidationError("invalid_model_request", "Expected LLMRequest")
        if request.model.model != self._config.model:
            raise CapabilityError(
                "unknown_tokenizer_binding", "No tokenizer is configured for this model"
            )
        if any(message.images or message.continuation is not None for message in request.messages):
            raise CapabilityError(
                "unsupported_tokenizer_content", "Images and provider replay need a qualified counter"
            )
        payload = _request_payload(request, OutputTokenParameter.MAX_COMPLETION_TOKENS)
        for key in ("tools", "response_format"):
            if key in payload and key not in self._variables:
                raise CapabilityError(
                    "unsupported_tokenizer_template", "Template does not account for request schemas"
                )
        options: dict[str, Any] = {
            "chat_template": self._template,
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": False,
        }
        for key in ("tools", "response_format"):
            if key in payload:
                options[key] = payload[key]
        failure = None
        try:
            tokens = self._tokenizer.apply_chat_template(payload["messages"], **options)
            if (
                type(tokens) is not list
                or not tokens
                or any(type(token) is not int or token < 0 for token in tokens)
            ):
                raise ValueError("Tokenizer must return token IDs")
        except Exception:
            failure = ProviderError(
                "tokenizer_count_failed", "Local tokenizer could not count this request"
            )
        if failure is not None:
            raise failure
        return len(tokens)
