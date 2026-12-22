# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit immutable agent configuration and exact-version resolution.

The application builds one ``AgentDefinition`` per agent (Intake, the CV agent, the plan
supervisor) and resolves them by exact reference (``AgentCatalog``); the agents, the context
builder and the tool loop read everything from it. A definition holds no provider client and no
executable handler.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.validation import digest, require_non_empty, validate_json, validate_schema
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.context.summaries import CompactionPolicy

if TYPE_CHECKING:
    from khai.harness.tools.dispatcher import ToolDispatcher

_TOOL_NAME_PATTERN = re.compile(r"[a-zA-Z0-9_-]{1,64}")


@dataclass(frozen=True, kw_only=True)
class ToolRef:
    """Identify the exact registered implementation allowed for an agent."""

    name: str
    version: str

    def __post_init__(self) -> None:
        require_non_empty("name", self.name)
        require_non_empty("version", self.version)
        if _TOOL_NAME_PATTERN.fullmatch(self.name) is None:
            raise ValidationError("invalid_tool_name", "Tool name violates the portability policy")


def _require_count(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValidationError("invalid_limits", "Expected an integer execution limit", {"field": name})


def _require_timeout(name: str, value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValidationError("invalid_limits", "Expected a finite positive timeout", {"field": name})


@dataclass(frozen=True, kw_only=True)
class ExecutionLimits:
    """Per-invocation budgets; context reserve excludes model output tokens.

    ``max_model_turns`` model calls and ``max_tool_calls`` tool calls per invocation, each model
    call within ``model_timeout_seconds``, each tool call within ``tool_timeout_seconds`` (unless
    its binding sets less) and the whole invocation within ``invocation_timeout_seconds``.
    ``max_handoffs`` sub-agent runs per invocation. A model request may use ``max_context_tokens``
    in all, of which the model's output and ``context_reserve_tokens`` (room for the next round's
    tool results) are kept free. Zero tool/handoff limits explicitly disable those operations.
    A tool result over ``long_tool_result_tokens`` (a rough count: a quarter of its characters) is
    summarized once the agent has read it whole, and later requests carry the summary instead
    (``khai.harness.context.tool_results``; failures and ``skill_load`` results stay whole). None
    keeps every result whole.
    """

    max_model_turns: int
    max_tool_calls: int
    max_handoffs: int
    max_context_tokens: int
    context_reserve_tokens: int
    model_timeout_seconds: float
    tool_timeout_seconds: float
    invocation_timeout_seconds: float
    long_tool_result_tokens: int | None = 2_000

    def __post_init__(self) -> None:
        _require_count("max_model_turns", self.max_model_turns, 1)
        _require_count("max_tool_calls", self.max_tool_calls, 0)
        _require_count("max_handoffs", self.max_handoffs, 0)
        _require_count("max_context_tokens", self.max_context_tokens, 1)
        _require_count("context_reserve_tokens", self.context_reserve_tokens, 0)
        if self.context_reserve_tokens >= self.max_context_tokens:
            raise ValidationError("invalid_limits", "Context reserve must leave input capacity")
        if self.long_tool_result_tokens is not None:
            _require_count("long_tool_result_tokens", self.long_tool_result_tokens, 1)
        for name in ("model_timeout_seconds", "tool_timeout_seconds", "invocation_timeout_seconds"):
            _require_timeout(name, getattr(self, name))
            object.__setattr__(self, name, float(getattr(self, name)))


def _freeze_schema_value(value: Any) -> Any:
    """Copy finite JSON into immutable containers without a core-private import."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValidationError("invalid_schema", "Schema object keys must be strings")
        return MappingProxyType({key: _freeze_schema_value(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_schema_value(item) for item in value)
    raise ValidationError("invalid_schema", "Schema must contain only finite JSON values")


@dataclass(frozen=True, kw_only=True)
class AgentDefinition:
    """Configure an agent without executing providers, tools, or handoffs.

    The application chooses identities, prompts, model settings and gateway
    routing. Configuration contains no provider clients or executable handlers.

    ``task_name`` names the agent's invocations (default: the agent's name). Only the ``gateway``
    agent (Intake) sees the public conversation (its last ``history_messages``) and user memory;
    internal agents get their structured task only, checked against ``input_schema``.

    An agent answers with a text, unless it has a ``final_tool`` (one of its ``allowed_tools``): then a
    successful call of that tool is its answer, and no text is.
    """

    ref: AgentRef
    instructions: str
    instruction_role: Role
    model: AgentModelConfig
    limits: ExecutionLimits
    allowed_tools: tuple[ToolRef, ...] = ()
    allowed_skills: tuple[str, ...] = ()
    handoff_targets: tuple[AgentRef, ...] = ()
    input_schema: Mapping[str, Any] | None = field(default=None, repr=False)
    output_schema: Mapping[str, Any] | None = field(default=None, repr=False)
    retrieval: RetrievalPolicy | None = None
    task_name: str = ""
    gateway: bool = False
    history_messages: int = 0
    compaction: CompactionPolicy | None = None
    final_tool: str | None = None

    def __post_init__(self) -> None:
        _require_instance("ref", self.ref, AgentRef)
        require_non_empty("instructions", self.instructions)
        if type(self.instruction_role) is not Role or self.instruction_role not in (
            Role.SYSTEM,
            Role.DEVELOPER,
        ):
            raise ValidationError(
                "invalid_instruction_role", "Instructions require system or developer role"
            )
        _require_instance("model", self.model, AgentModelConfig)
        _require_instance("limits", self.limits, ExecutionLimits)
        if (
            self.model.max_output_tokens + self.limits.context_reserve_tokens
            >= self.limits.max_context_tokens
        ):
            raise ValidationError(
                "invalid_context_capacity", "Model output and safety reserve must leave input capacity"
            )
        _require_tuple("allowed_tools", self.allowed_tools, ToolRef)
        _require_tuple("allowed_skills", self.allowed_skills, str)
        _require_tuple("handoff_targets", self.handoff_targets, AgentRef)
        names = [tool.name for tool in self.allowed_tools]
        if len(names) != len(set(names)):
            raise ValidationError(
                "duplicate_tool_name", "An agent may expose only one version of each tool"
            )
        if self.final_tool is not None and self.final_tool not in names:
            raise ValidationError(
                "invalid_final_tool", "The final tool must be one of the tools that the agent may call"
            )
        if len(self.handoff_targets) != len(set(self.handoff_targets)):
            raise ValidationError(
                "duplicate_handoff_target", "Handoff targets must be unique exact references"
            )

        if self.compaction is not None:
            _require_instance("compaction", self.compaction, CompactionPolicy)
        if self.retrieval is not None:
            _require_instance("retrieval", self.retrieval, RetrievalPolicy)
        for name in ("input_schema", "output_schema"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, Mapping):
                raise ValidationError("invalid_schema", "Agent schema must be an object")
            try:
                schema = _freeze_schema_value(value)
            except RecursionError as error:
                raise ValidationError("invalid_schema", "Output schema must be acyclic JSON") from error
            validate_schema(schema)
            if schema.get("type") != "object":
                raise ValidationError(
                    f"invalid_{name}", "Agent input/output schemas must declare an object"
                )
            object.__setattr__(self, name, schema)
        if not self.task_name:
            object.__setattr__(self, "task_name", self.ref.name)
        _require_count("history_messages", self.history_messages, 0)
        if self.history_messages and not self.gateway:
            raise ValidationError(
                "internal_agent_history", "Only the gateway agent receives the conversation"
            )

    def require_input(self, value: Mapping[str, Any]) -> None:
        """Validate structured task input without selecting domain semantics.

        Concrete agents supply their own schema. The framework does not infer a
        TaskSpec, confirm it for the user, or compile a CV plan here.
        """
        if self.input_schema is not None:
            validate_json(value, self.input_schema)

    @property
    def input_budget(self) -> int:
        """Tokens a request may use for its input: the context less the output and the reserve."""
        return (
            self.limits.max_context_tokens
            - self.model.max_output_tokens
            - self.limits.context_reserve_tokens
        )

    def fingerprint(self, dispatcher: ToolDispatcher) -> str:
        """Identify everything behind the agent's replies: the definition and its tool bindings."""
        return digest(
            {
                "agent": self.ref.to_dict(),
                "task_name": self.task_name,
                "instructions": self.instructions,
                "instruction_role": self.instruction_role.value,
                "model": self.model.to_dict(),
                "limits": asdict(self.limits),
                "tools": dispatcher.binding_fingerprint(self.allowed_tools),
                **({"allowed_skills": self.allowed_skills} if self.allowed_skills else {}),
                "handoff_targets": [target.to_dict() for target in self.handoff_targets],
                "input_schema": _thaw(self.input_schema),
                "output_schema": _thaw(self.output_schema),
                "gateway": self.gateway,
                "history_messages": self.history_messages,
                "compaction": None if self.compaction is None else asdict(self.compaction),
                "retrieval": None
                if self.retrieval is None
                else asdict(self.retrieval, dict_factory=_plain),
                # left out when there is none: the agents of older checkpoints had no such field
                **({} if self.final_tool is None else {"final_tool": self.final_tool}),
            }
        )


def _require_instance(name: str, value: Any, expected: type) -> None:
    if not isinstance(value, expected):
        raise ValidationError("invalid_definition", "Unexpected configuration type", {"field": name})


def _require_tuple(name: str, value: Any, expected: type) -> None:
    if type(value) is not tuple or any(not isinstance(item, expected) for item in value):
        raise ValidationError(
            "invalid_definition", "Expected a tuple of typed references", {"field": name}
        )


def _thaw(value: Any) -> Any:
    """A frozen schema as plain JSON (for the fingerprint)."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _plain(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """``asdict`` with enum members as their values and tuples as lists (JSON for the digest)."""
    return {
        key: value.value
        if isinstance(value, Enum)
        else list(value)
        if isinstance(value, tuple)
        else value
        for key, value in items
    }


@dataclass(frozen=True, kw_only=True)
class AgentCatalog:
    """Resolve reviewed immutable definitions by exact name and version."""

    definitions: tuple[AgentDefinition, ...]
    _by_ref: Mapping[AgentRef, AgentDefinition] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_tuple("definitions", self.definitions, AgentDefinition)
        definitions: dict[AgentRef, AgentDefinition] = {}
        for definition in self.definitions:
            if definition.ref in definitions:
                raise ConflictError("duplicate_agent", "An exact agent reference is already registered")
            definitions[definition.ref] = definition
        object.__setattr__(self, "_by_ref", MappingProxyType(definitions))

    def resolve(self, ref: AgentRef) -> AgentDefinition:
        """Reject unknown versions rather than silently selecting another agent."""
        _require_instance("ref", ref, AgentRef)
        try:
            return self._by_ref[ref]
        except KeyError as error:
            raise NotFoundError("unknown_agent", "Agent definition is not registered") from error
