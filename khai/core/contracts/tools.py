# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool metadata, model requests and normalized results; no executable handlers."""

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from khai.core._json import freeze_json
from khai.core.contracts._wire import WireRecord
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty, validate_schema


class ToolInputStatus(str, Enum):
    COMPLETE = "complete"
    EMPTY = "empty"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, kw_only=True)
class ProviderToolInput(WireRecord):
    """Provider-normalized completion evidence, not an inference from blank text.

    EMPTY means the adapter confirmed a completed no-input block. The dispatcher
    still validates {} against the registered schema before any execution.
    """

    call_id: str
    name: str
    raw_arguments: str = field(repr=False)
    status: ToolInputStatus

    def _validate(self) -> None:
        require_non_empty("call_id", self.call_id)
        require_non_empty("name", self.name)
        if self.status is ToolInputStatus.EMPTY and self.raw_arguments.strip():
            raise ValidationError("invalid_tool_input", "Confirmed empty input cannot contain arguments")


@dataclass(frozen=True, kw_only=True)
class ToolDefinition(WireRecord):
    name: str
    version: str
    description: str
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any] | None = None

    def _validate(self) -> None:
        for name in ("name", "version", "description"):
            require_non_empty(name, getattr(self, name))
        if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", self.name) is None:
            raise ValidationError("invalid_tool_name", "Tool definition name violates the portability policy")
        validate_schema(self.input_schema)
        if self.input_schema.get("type") != "object":
            raise ValidationError("invalid_tool_schema", "Tool inputs must declare an object schema")
        if self.output_schema is not None:
            validate_schema(self.output_schema)


@dataclass(frozen=True, kw_only=True)
class ToolCall(WireRecord):
    """Parsed arguments or a non-executable parse failure, retaining the model call ID."""

    call_id: str
    name: str
    arguments: Mapping[str, Any] | None = field(default_factory=dict)
    raw_arguments: str | None = field(default=None, repr=False)
    parse_error: str | None = None

    def _validate(self) -> None:
        require_non_empty("call_id", self.call_id)
        require_non_empty("name", self.name)
        malformed = self.arguments is None
        if malformed != (self.raw_arguments is not None and self.parse_error is not None):
            raise ValidationError("invalid_tool_call", "Malformed calls need raw arguments and a parse error")
        if not malformed and (self.raw_arguments is not None or self.parse_error is not None):
            raise ValidationError("invalid_tool_call", "Parsed calls cannot carry a parse failure")
        if self.parse_error is not None:
            require_non_empty("parse_error", self.parse_error)

    @classmethod
    def from_raw_arguments(cls, call_id: str, name: str, raw_arguments: str) -> "ToolCall":
        """Parse a completed argument stream; preserve invalid input without executing it.

        Raw arguments may contain sensitive user data. Keep them out of normal
        logs and return only the safe parse_error code to the model.
        """
        if type(raw_arguments) is not str:
            raise ValidationError("invalid_arguments", "Raw arguments must be text")
        try:
            arguments = json.loads(raw_arguments, object_pairs_hook=_unique_object)
            if not isinstance(arguments, dict):
                raise ValueError("Expected an object")
            freeze_json(arguments)
        except (ValueError, RecursionError):
            return cls(
                call_id=call_id,
                name=name,
                arguments=None,
                raw_arguments=raw_arguments,
                parse_error="invalid_arguments_json",
            )
        return cls(call_id=call_id, name=name, arguments=arguments)

    @classmethod
    def from_provider_input(cls, input: ProviderToolInput) -> "ToolCall":
        """Normalize confirmed empty calls; never execute interrupted argument streams."""
        if input.status is ToolInputStatus.EMPTY:
            return cls(call_id=input.call_id, name=input.name, arguments={})
        if input.status is ToolInputStatus.INTERRUPTED:
            return cls(
                call_id=input.call_id,
                name=input.name,
                arguments=None,
                raw_arguments=input.raw_arguments,
                parse_error="incomplete_arguments",
            )
        return cls.from_raw_arguments(input.call_id, input.name, input.raw_arguments)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate argument key")
        result[key] = value
    return result


class ToolFailureKind(str, Enum):
    NOT_ALLOWED = "not_allowed"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"
    INTERNAL = "internal"
    CANCELLED = "cancelled"


@dataclass(frozen=True, kw_only=True)
class ToolFailure(WireRecord):
    """Safe failure evidence; retryability never authorizes automatic side-effect replay."""

    kind: ToolFailureKind
    message: str
    retryable: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def _validate(self) -> None:
        require_non_empty("message", self.message)


@dataclass(frozen=True, kw_only=True)
class ToolResult(WireRecord):
    """Exactly one output object or failure, correlated to the originating call."""

    call_id: str
    output: Mapping[str, Any] | None = None
    failure: ToolFailure | None = None

    def _validate(self) -> None:
        require_non_empty("call_id", self.call_id)
        if (self.output is None) == (self.failure is None):
            raise ValidationError("invalid_tool_result", "Provide exactly one tool output or failure")

    @property
    def ok(self) -> bool:
        return self.failure is None

    @classmethod
    def succeeded(cls, call_id: str, output: Mapping[str, Any]) -> "ToolResult":
        """Construct a successful result; scalar/null results use a named output field."""
        return cls(call_id=call_id, output=output)

    @classmethod
    def failed(cls, call_id: str, failure: ToolFailure) -> "ToolResult":
        """Construct a failed result without manufacturing a successful output."""
        return cls(call_id=call_id, failure=failure)
