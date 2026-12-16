# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral model settings, multimodal messages and model turns."""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolResult
from khai.core.errors import CapabilityError, ValidationError
from khai.core.validation import require_non_empty, validate_schema


class Role(str, Enum):
    """Provider-neutral message roles; adapters preserve their instruction semantics."""

    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, kw_only=True)
class ModelRef(WireRecord):
    provider: str
    name: str
    endpoint_ref: str | None = None

    def _validate(self) -> None:
        require_non_empty("provider", self.provider)
        require_non_empty("name", self.name)
        if self.endpoint_ref is not None:
            require_non_empty("endpoint_ref", self.endpoint_ref)


@dataclass(frozen=True, kw_only=True)
class ModelCapabilities(WireRecord):
    max_context_tokens: int
    max_output_tokens: int
    supports_tools: bool = False
    supports_images: bool = False
    supports_structured_output: bool = False
    reasoning_efforts: frozenset[str] = frozenset()
    image_media_types: frozenset[str] = frozenset()
    supported_roles: frozenset[Role] = frozenset({Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.TOOL})

    def _validate(self) -> None:
        if self.max_context_tokens <= 0 or self.max_output_tokens <= 0:
            raise ValidationError("invalid_limits", "Model token limits must be positive")
        if not self.supported_roles:
            raise ValidationError(
                "invalid_capabilities", "Model must declare at least one supported message role"
            )
        for effort in self.reasoning_efforts:
            require_non_empty("reasoning_efforts", effort)
        for media_type in self.image_media_types:
            _require_image_media_type(media_type)
        if self.image_media_types and not self.supports_images:
            raise ValidationError("invalid_capabilities", "Image formats require image capability")


@dataclass(frozen=True, kw_only=True)
class AgentModelConfig(WireRecord):
    """None effort means provider default; effort names have no universal scale.

    ``thinking`` False asks a thinking model to answer without reasoning first (Chat Completions
    ``chat_template_kwargs.enable_thinking``, e.g. Qwen3 on vLLM); None leaves the server's default.
    """

    model: ModelRef
    max_output_tokens: int
    reasoning_effort: str | None = None
    thinking: bool | None = None

    def _validate(self) -> None:
        if self.max_output_tokens <= 0:
            raise ValidationError("invalid_limits", "Output token limit must be positive")
        if self.reasoning_effort is not None:
            require_non_empty("reasoning_effort", self.reasoning_effort)

    def require_supported_by(self, capabilities: ModelCapabilities) -> None:
        """Reject unsupported explicit settings without silently substituting them."""
        if self.max_output_tokens > capabilities.max_output_tokens:
            raise CapabilityError("unsupported_model_setting", "Output token limit exceeds model capability")
        if self.reasoning_effort is not None and self.reasoning_effort not in capabilities.reasoning_efforts:
            raise CapabilityError("unsupported_model_setting", "Reasoning effort is not supported")


class FinishReason(str, Enum):
    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    CONTENT_FILTER = "content_filter"
    STOP_SEQUENCE = "stop_sequence"
    OTHER = "other"


@dataclass(frozen=True, kw_only=True)
class ProviderContinuation(WireRecord):
    """Opaque ordered replay payload, bound to a provider/model/endpoint identity.

    A provider stores its complete replay representation when block order or
    signatures matter. Consumers must not edit it, extract it for retrieval,
    or send it to a different model. This record performs no authentication.
    """

    model: ModelRef
    payload: Mapping[str, Any] = field(repr=False)

    def _validate(self) -> None:
        if not self.payload:
            raise ValidationError("empty_continuation", "Provider continuation payload must not be empty")


def _require_image_media_type(media_type: str) -> None:
    if re.fullmatch(r"image/[a-z0-9][a-z0-9.+-]*", media_type) is None:
        raise ValidationError("invalid_media_type", "Expected an image MIME type without parameters")


@dataclass(frozen=True, kw_only=True)
class ImageContent(WireRecord):
    """Image MIME syntax is checked here; format support is checked by providers."""

    artifact: ArtifactRef
    media_type: str

    def _validate(self) -> None:
        _require_image_media_type(self.media_type)


@dataclass(frozen=True, kw_only=True)
class Message(WireRecord):
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    images: tuple[ImageContent, ...] = ()
    tool_result: ToolResult | None = None
    finish_reason: FinishReason | None = None
    provider_finish_reason: str | None = None
    continuation: ProviderContinuation | None = None

    def _validate(self) -> None:
        self._validate_role_fields()
        self._validate_outcome()
        self._validate_tool_result()
        if self.images and self.role not in (Role.USER, Role.TOOL):
            raise ValidationError("invalid_message", "Image inputs require a user or tool message")
        evidence = (
            self.content.strip(),
            self.tool_calls,
            self.images,
            self.tool_result,
            self.finish_reason,
            self.continuation,
        )
        if not any(evidence):
            raise ValidationError("empty_message", "A message needs content or a recorded assistant outcome")
        ids = [call.call_id for call in self.tool_calls]
        if len(ids) != len(set(ids)):
            raise ValidationError("duplicate_tool_call", "Tool call IDs must be unique within a turn")

    def _validate_role_fields(self) -> None:
        if self.tool_calls and self.role is not Role.ASSISTANT:
            raise ValidationError("invalid_message", "Only assistant messages carry tool calls")
        if (self.role is Role.TOOL) != (self.tool_call_id is not None):
            raise ValidationError("invalid_message", "Only tool messages require a tool call ID")
        if self.tool_call_id is not None:
            require_non_empty("tool_call_id", self.tool_call_id)
        assistant_fields = (self.finish_reason, self.provider_finish_reason, self.continuation)
        if self.role is not Role.ASSISTANT and any(value is not None for value in assistant_fields):
            raise ValidationError("invalid_message", "Only assistant messages carry provider outcomes")

    def _validate_outcome(self) -> None:
        if self.provider_finish_reason is not None:
            require_non_empty("provider_finish_reason", self.provider_finish_reason)
            if self.finish_reason is None:
                raise ValidationError("invalid_message", "A provider reason needs a normalized finish reason")
        if self.finish_reason is not None:
            _require_turn_shape(self.tool_calls, self.finish_reason)

    def _validate_tool_result(self) -> None:
        if self.tool_result is None:
            return
        if self.role is not Role.TOOL or self.tool_call_id != self.tool_result.call_id:
            raise ValidationError("invalid_message", "Tool result must match the tool message call ID")
        if self.content or self.images:
            raise ValidationError("ambiguous_tool_result", "Structured tool results cannot duplicate content")

    @property
    def is_error(self) -> bool:
        """Expose failure semantics without making providers parse display text."""
        return self.tool_result is not None and not self.tool_result.ok

    @classmethod
    def from_tool_result(cls, result: ToolResult) -> "Message":
        """Preserve the typed result; providers encode it for their own API."""
        return cls(role=Role.TOOL, tool_call_id=result.call_id, tool_result=result)


def _require_turn_shape(calls: tuple[ToolCall, ...], reason: FinishReason) -> None:
    if bool(calls) != (reason is FinishReason.TOOL_USE):
        raise ValidationError("invalid_turn", "Tool calls and finish reason must agree")


def pending_tool_calls(messages: tuple[Message, ...]) -> tuple[ToolCall, ...]:
    """Validate call/result ordering and return unresolved calls in emission order."""
    pending: dict[str, ToolCall] = {}
    seen: set[str] = set()
    for message in messages:
        if message.role is Role.TOOL:
            if message.tool_call_id not in pending:
                raise ValidationError("orphan_tool_result", "Tool result has no pending call")
            del pending[message.tool_call_id]
            continue
        if pending:
            raise ValidationError("missing_tool_result", "Complete pending tool calls before continuing")
        for call in message.tool_calls:
            if call.call_id in seen:
                raise ValidationError(
                    "duplicate_tool_call", "Tool call IDs must be unique in a request history"
                )
            seen.add(call.call_id)
            pending[call.call_id] = call
    return tuple(pending.values())


def require_continuation_binding(messages: tuple[Message, ...], model: ModelRef) -> None:
    """Require the original requested binding; reported effective names are metadata."""
    for message in messages:
        if message.continuation is not None and message.continuation.model != model:
            raise CapabilityError(
                "continuation_model_mismatch", "Provider continuation belongs to another model"
            )


REQUIRE_TOOL = "required"  # ``LLMRequest.tool_choice``: the model must call one of the tools


@dataclass(frozen=True, kw_only=True)
class LLMRequest(WireRecord):
    """Assembled input for one model call, distinct from a user-submitted UserRequest."""

    request_id: str
    model: AgentModelConfig
    messages: tuple[Message, ...]
    tools: tuple[ToolDefinition, ...] = ()
    response_schema: Mapping[str, Any] | None = None
    # None: the provider's default (the model may answer without a tool). ``REQUIRE_TOOL``: the
    # model must call one of ``tools``. A tool's name: the model must call that tool.
    tool_choice: str | None = None

    def _validate(self) -> None:
        require_non_empty("request_id", self.request_id)
        if not self.messages:
            raise ValidationError("empty_context", "Model input needs at least one message")
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValidationError("duplicate_tool", "Model-visible tool names must be unique")
        if self.tool_choice is not None and (
            not self.tools or (self.tool_choice != REQUIRE_TOOL and self.tool_choice not in names)
        ):
            raise ValidationError("invalid_tool_choice", "A tool choice must name one of the request's tools")
        if pending_tool_calls(self.messages):
            raise ValidationError("missing_tool_result", "Model input contains unresolved tool calls")
        require_continuation_binding(self.messages, self.model.model)
        if self.response_schema is not None:
            validate_schema(self.response_schema)

    def require_supported_by(self, capabilities: ModelCapabilities) -> None:
        """Validate provider features before dispatch; context token counting is external."""
        self.model.require_supported_by(capabilities)
        unsupported_roles = {message.role for message in self.messages} - capabilities.supported_roles
        if unsupported_roles:
            raise CapabilityError(
                "unsupported_message_role",
                "Model does not support the requested message roles",
                {"roles": sorted(role.value for role in unsupported_roles)},
            )
        if self.tools and not capabilities.supports_tools:
            raise CapabilityError("unsupported_model_setting", "Model does not support tools")
        if any(message.images for message in self.messages) and not capabilities.supports_images:
            raise CapabilityError("unsupported_model_setting", "Model does not support images")
        for message in self.messages:
            for image in message.images:
                if capabilities.image_media_types and image.media_type not in capabilities.image_media_types:
                    raise CapabilityError(
                        "unsupported_image_type", "Image format is not supported by this model"
                    )
        if self.response_schema is not None and not capabilities.supports_structured_output:
            raise CapabilityError("unsupported_model_setting", "Model does not support structured output")


@dataclass(frozen=True, kw_only=True)
class TokenUsage(WireRecord):
    """Unknown counts remain None; cached/reasoning counts are subsets, not extra totals."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_output_tokens: int | None = None

    def _validate(self) -> None:
        counts = (
            self.input_tokens,
            self.output_tokens,
            self.cached_input_tokens,
            self.reasoning_output_tokens,
        )
        if any(count is not None and count < 0 for count in counts):
            raise ValidationError("invalid_usage", "Token counts cannot be negative")
        if self.cached_input_tokens is not None and self.input_tokens is not None:
            if self.cached_input_tokens > self.input_tokens:
                raise ValidationError("invalid_usage", "Cached tokens exceed input tokens")
        if self.reasoning_output_tokens is not None and self.output_tokens is not None:
            if self.reasoning_output_tokens > self.output_tokens:
                raise ValidationError("invalid_usage", "Reasoning tokens exceed output tokens")

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, kw_only=True)
class LLMTurn(WireRecord):
    """Normalized response; effective settings are provider-reported, never inferred."""

    text: str
    finish_reason: FinishReason
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    effective_model: ModelRef | None = None
    effective_reasoning_effort: str | None = None
    provider_finish_reason: str | None = None
    continuation: ProviderContinuation | None = None

    def _validate(self) -> None:
        _require_turn_shape(self.tool_calls, self.finish_reason)
        ids = [call.call_id for call in self.tool_calls]
        if len(ids) != len(set(ids)):
            raise ValidationError("duplicate_tool_call", "Tool call IDs must be unique within a turn")
        if self.effective_reasoning_effort is not None:
            require_non_empty("effective_reasoning_effort", self.effective_reasoning_effort)

        if self.provider_finish_reason is not None:
            require_non_empty("provider_finish_reason", self.provider_finish_reason)

    def as_message(self) -> Message:
        """Preserve the assistant's tool-call identities in conversation history."""
        return Message(
            role=Role.ASSISTANT,
            content=self.text,
            tool_calls=self.tool_calls,
            finish_reason=self.finish_reason,
            provider_finish_reason=self.provider_finish_reason,
            continuation=self.continuation,
        )
